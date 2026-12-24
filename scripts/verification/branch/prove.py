#!/usr/bin/env python3
"""Search for a branch-and-bound proof that `verify -- certificate` accepts.

The input is the bound system of each region of a property, as `verify -- certificate --system`
writes it, and optionally the leaves of a complete verifier (`record_leaves.py` for α,β-CROWN). The
output is the proof: the cuts of every leaf, the slope of every unstable ReLU and the multiplier of
every cut, optimized on the relaxation that the checker recomputes in exact arithmetic. A leaf whose
bound is not positive is split further, so the search also runs without leaves, or finishes those
that a verifier closed by another bound.

    scripts/lake.sh exe verify -- certificate --network net.json --property p.vnnlib --system s
    python3 scripts/verification/branch/prove.py --system s --output proof.json --device cuda
    scripts/lake.sh exe verify -- certificate --network net.json --property p.vnnlib \
        --proof proof.json

Networks of few inputs are split at the inputs, with every box computed again on each leaf, and the
others at the phases of ReLUs, with multipliers for the cuts (Wang et al. 2021, arXiv:2103.06624).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bounds import System  # noqa: E402

# The bits after the point of a coefficient: a sweep cuts it to a multiple of the weights' unit.
FRACTION_BITS = 24


class SearchLimit(Exception):
    """The search ran out of time, leaves or splits."""


@dataclass
class Domain:
    """A part of the region: its cuts `(unknown, upper, bound)`, with bounds in units of the
    boxes, and the parameters its bound starts from."""

    cuts: list[tuple[int, int, int]]
    slopes: Tensor | None = None
    multipliers: Tensor | None = None
    choice: int | None = None
    bound: float = -float("inf")
    split: tuple | None = None


class ReLUNodes:
    """Where the ReLUs of the system and their arguments sit in the graph."""

    def __init__(self, system: System):
        self.place: dict[int, tuple[int, int]] = {}
        self.argument_place: dict[int, tuple[int, int]] = {}
        self.nodes: list[tuple[int, int, np.ndarray]] = []
        for node in range(system.nodes):
            reads, codes = system.reads(node), system.codes(node)
            if len(reads) != 1 or not len(codes):
                continue
            read = system.codes(reads[0])
            if len(read) != len(codes):
                continue
            unknowns = codes // 2
            matches = (codes % 2 == 0) & (read % 2 == 0)
            matches[matches] = system.kind[unknowns[matches]] - 2 == read[matches] // 2
            entries = np.flatnonzero(matches)
            if not len(entries):
                continue
            self.nodes.append((node, int(reads[0]), entries))
            for entry in entries.tolist():
                self.place.setdefault(int(unknowns[entry]), (node, entry))
                self.argument_place.setdefault(int(read[entry] // 2), (int(reads[0]), entry))


def to_bytes(slopes: Tensor) -> np.ndarray:
    """The byte of each slope: `b` for the share `(b + b / 128) / 256`."""
    share = (slopes * 256).round().clamp(0, 256).to(torch.int64)
    return torch.where(share <= 128, share.clamp(max=127), share - 1).to(torch.uint8).cpu().numpy()


def rounded(slopes: Tensor) -> Tensor:
    """The slopes that `to_bytes` stores."""
    share = (slopes * 256).round().clamp(0, 256)
    return torch.where(share == 128, 127.0, share) / 256


class Slopes:
    """Slopes of the unstable ReLUs of some segments, one row of parameters per bound."""

    def __init__(self, system: System, lo: Tensor, hi: Tensor, before: int):
        """The ReLUs of the segments before `before` whose arguments have both signs in the box
        (the first row of `lo` and `hi`)."""
        self.system = system
        self.columns: dict[int, tuple[slice, Tensor]] = {}
        unknowns, position = [], 0
        for index in range(before):
            segment = system.segments[index]
            if segment.kind != "relu":
                continue
            low, high = lo[0, segment.arguments], hi[0, segment.arguments]
            local = torch.nonzero((low < 0) & (high > 0)).flatten()
            if len(local):
                self.columns[index] = (slice(position, position + len(local)), local)
                unknowns.append(local + segment.start)
                position += len(local)
        self.count = position
        self.unknowns = torch.cat(unknowns) if unknowns else torch.empty(0, dtype=torch.int64)
        self.start = torch.empty(0, dtype=system.dtype, device=system.device)
        if position:
            arguments = torch.from_numpy(system.kind - 2).to(system.device)[self.unknowns]
            self.start = (-lo[0, arguments] < hi[0, arguments]).to(system.dtype)
            self.arguments = arguments

    def reader(self, values: Tensor):
        """The function from segments to slopes that `System.sweep` reads."""
        def slopes(position: int) -> Tensor | None:
            if position not in self.columns:
                return None
            part, local = self.columns[position]
            segment = self.system.segments[position]
            full = values.new_zeros(len(values), segment.stop - segment.start)
            return full.index_copy(1, local, values[:, part])
        return slopes


class Prover:
    """The search on the system of one region."""

    def __init__(self, system: System, options: argparse.Namespace, deadline: float):
        self.system, self.options, self.deadline = system, options, deadline
        self.relus = ReLUNodes(system)
        self.bytes = bytearray()
        self.tables: list[dict] = []
        self.lo, self.hi = system.lo[None].clone(), system.hi[None].clone()
        self.unit = 2.0 ** system.box_bits
        self.coefficient = 2.0 ** (system.weight_bits + FRACTION_BITS)
        inputs = np.flatnonzero(system.kind == 0)
        self.inputs = inputs[(system.hi - system.lo).cpu().numpy()[inputs] > 0]
        self.input_place: dict[int, tuple[int, int]] = {}
        for node in range(system.nodes):
            if len(system.reads(node)) == 0:
                for entry, code in enumerate(system.codes(node).tolist()):
                    if code % 2 == 0:
                        self.input_place.setdefault(code // 2, (node, entry))
        self.by_input = options.split == "input" or (
            options.split == "auto" and len(self.inputs) <= options.input_limit
            and all(int(k) in self.input_place for k in self.inputs))

    def check_time(self) -> None:
        if time.monotonic() > self.deadline:
            raise SearchLimit("time")

    # ---- Boxes ----

    def root(self) -> None:
        """Tighten the boxes of the region, and record the slopes of the bounds."""
        system, done = self.system, 0
        for position, segment in enumerate(system.segments):
            if segment.kind != "relu":
                continue
            system.refresh(self.lo, self.hi, done, position)
            done = position
            arguments = segment.arguments.unique()
            low, high = self.lo[0, arguments], self.hi[0, arguments]
            named = torch.tensor([int(j) in self.relus.argument_place for j in arguments],
                                 device=system.device)
            targets = arguments[(low < 0) & (high > 0) & named]
            for chunk in targets.split(self.options.rows // 2):
                self.check_time()
                self._tighten(position, chunk)
        system.refresh(self.lo, self.hi, done, len(system.segments))

    def _tighten(self, position: int, targets: Tensor) -> None:
        system = self.system
        count = len(targets)
        slopes = Slopes(system, self.lo, self.hi, position)
        rows = system.unit_rows(torch.cat([targets, targets]))
        for a in rows.values():
            a[count:] *= -1
        zero = torch.zeros(2 * count, device=system.device, dtype=system.dtype)
        with torch.no_grad():
            best = system.sweep(rows, zero, self.lo, self.hi)
        if slopes.count and self.options.root_iterations:
            values = slopes.start.expand(2 * count, -1).clone()
            final, kept = self._ascend(
                lambda v, _: system.sweep(rows, zero, self.lo, self.hi, slopes.reader(v)),
                values, None, self.options.root_iterations)
            with torch.no_grad():
                bounds = system.sweep(rows, zero, self.lo, self.hi,
                                      slopes.reader(rounded(kept)))
            better = bounds > best
            best = torch.where(better, bounds, best)
            for upper in (False, True):
                chosen = torch.nonzero(better[count * upper:count * (1 + upper)]).flatten()
                if len(chosen):
                    self._root_tables(targets[chosen], upper, slopes,
                                      kept[chosen + count * upper])
        self.lo[0, targets] = torch.maximum(self.lo[0, targets], best[:count])
        self.hi[0, targets] = torch.minimum(self.hi[0, targets], -best[count:])

    def _root_tables(self, targets: Tensor, upper: bool, slopes: Slopes, values: Tensor) -> None:
        groups: dict[int, list[tuple[int, int]]] = {}
        for row, unknown in enumerate(targets.tolist()):
            node, entry = self.relus.argument_place[unknown]
            groups.setdefault(node, []).append((row, entry))
        for node, members in groups.items():
            rows = [row for row, _ in members]
            self.tables += self.write_tables(
                {"node": node}, upper, [entry for _, entry in members], slopes,
                values[torch.tensor(rows, device=values.device)])

    def write_tables(self, bounded: dict, upper: bool, rows: list[int], slopes: Slopes,
                     values: Tensor) -> list[dict]:
        """The slope tables of some bounds, with their bytes appended to the slope file."""
        places: dict[int, list[tuple[int, int]]] = {}
        for column, unknown in enumerate(slopes.unknowns.tolist()):
            place = self.relus.place.get(unknown)
            if place is not None:
                places.setdefault(place[0], []).append((column, place[1]))
        data, tables = to_bytes(values), []
        for node, members in places.items():
            tables.append({**bounded, "upper": upper, "rows": rows, "relu": node,
                           "columns": [entry for _, entry in members], "offset": len(self.bytes)})
            self.bytes += data[:, [column for column, _ in members]].tobytes()
        return tables

    # ---- Bounds ----

    def _ascend(self, function, slopes: Tensor, multipliers: Tensor | None, iterations: int,
                enough: float | None = None) -> tuple[Tensor, Tensor] | tuple[Tensor, tuple]:
        """The best bounds that gradient ascent finds, with their parameters. It stops early when
        every bound exceeds `enough`."""
        parameters = [slopes.detach().clone().requires_grad_(True)]
        if multipliers is not None:
            parameters.append(multipliers.detach().clone().requires_grad_(True))
        optimizer = torch.optim.Adam(
            [{"params": [p], "lr": rate} for p, rate in zip(
                parameters, (self.options.slope_rate, self.options.multiplier_rate))])
        best, kept = None, [p.detach().clone() for p in parameters]
        for step in range(iterations + 1):
            bounds = function(parameters[0], parameters[1] if multipliers is not None else None)
            with torch.no_grad():
                if best is None:
                    best = bounds.detach().clone()
                else:
                    better = bounds > best
                    best = torch.where(better, bounds, best)
                    for k, p in zip(kept, parameters):
                        k[better] = p[better]
                # Bounds that read no slope and no multiplier have no derivative.
                if step == iterations or not bounds.requires_grad or (
                        enough is not None and bool((best > enough).all())):
                    break
            optimizer.zero_grad()
            active = bounds if enough is None else bounds[bounds <= enough]
            (-active.sum()).backward()
            optimizer.step()
            with torch.no_grad():
                parameters[0].clamp_(0, 1)
                if multipliers is not None:
                    parameters[1].clamp_(min=0)
            for group in optimizer.param_groups:
                group["lr"] *= self.options.decay ** min(1.0, 100 / iterations)
        return best, (kept[0] if multipliers is None else (kept[0], kept[1]))

    def boxes(self, domains: list[Domain]) -> tuple[Tensor, Tensor]:
        """The boxes of some domains: the root's with the cuts, computed again for input splits."""
        lo, hi = self.lo.expand(len(domains), -1).clone(), self.hi.expand(len(domains), -1).clone()
        rows, unknowns, uppers, bounds = [], [], [], []
        for row, domain in enumerate(domains):
            for unknown, upper, bound in domain.cuts:
                rows.append(row), unknowns.append(unknown)
                uppers.append(upper), bounds.append(bound / self.unit)
        if rows:
            device = self.system.device
            rows, unknowns = torch.tensor(rows, device=device), torch.tensor(unknowns,
                                                                             device=device)
            upper = torch.tensor(uppers, device=device, dtype=torch.bool)
            value = torch.tensor(bounds, device=device, dtype=self.system.dtype)
            size = self.system.size
            index = rows * size + unknowns
            lo.view(-1).scatter_reduce_(0, index[~upper], value[~upper], "amax")
            hi.view(-1).scatter_reduce_(0, index[upper], value[upper], "amin")
        if self.by_input:
            self._rebox(lo, hi)
        return lo, hi

    @torch.no_grad()
    def _rebox(self, lo: Tensor, hi: Tensor) -> None:
        system, done = self.system, 0
        for position, segment in enumerate(system.segments):
            if segment.kind != "relu":
                continue
            system.refresh(lo, hi, done, position)
            done = position
            arguments = segment.arguments.unique()
            pairs = torch.nonzero((lo[:, arguments] < 0) & (hi[:, arguments] > 0))
            for chunk in pairs.split(self.options.rows):
                owners, targets = chunk[:, 0], arguments[chunk[:, 1]]
                rows = system.unit_rows(targets)
                zero = torch.zeros(len(chunk), device=system.device, dtype=system.dtype)
                low = system.sweep(rows, zero, lo[owners], hi[owners])
                high = -system.sweep({k: -a for k, a in rows.items()}, zero, lo[owners], hi[owners])
                lo[owners, targets] = torch.maximum(lo[owners, targets], low)
                hi[owners, targets] = torch.minimum(hi[owners, targets], high)
        system.refresh(lo, hi, done, len(system.segments))

    def _cut_tensors(self, domains: list[Domain]):
        """The cuts of the domains, padded: the unknown, the sign of its coefficient and the
        constant per unit of the multiplier."""
        width = max((len(d.cuts) for d in domains), default=0)
        unknown = np.zeros((len(domains), width), dtype=np.int64)
        sign, constant = np.zeros((2, len(domains), width))
        for row, domain in enumerate(domains):
            for column, (k, upper, bound) in enumerate(domain.cuts):
                unknown[row, column] = k
                sign[row, column] = 1.0 if upper else -1.0
                constant[row, column] = -sign[row, column] * bound / self.unit
        device, dtype = self.system.device, self.system.dtype
        return (torch.from_numpy(unknown).to(device), torch.from_numpy(sign).to(device, dtype),
                torch.from_numpy(constant).to(device, dtype))

    def _goal_bound(self, targets: Tensor, lo: Tensor, hi: Tensor, slopes, cuts=None,
                    multipliers: Tensor | None = None, keep=None) -> Tensor:
        """The bounds of one goal per row, with the multipliers of the row's cuts."""
        system = self.system
        rows = system.unit_rows(targets)
        constant = torch.zeros(len(targets), device=system.device, dtype=system.dtype)
        if multipliers is not None and multipliers.shape[1]:
            unknown, sign, value = cuts
            constant = constant + (multipliers * value).sum(1)
            owners = torch.searchsorted(self._starts, unknown, right=True) - 1
            for owner in owners[sign != 0].unique().tolist():
                segment = system.segments[owner]
                row, column = torch.nonzero((owners == owner) & (sign != 0), as_tuple=True)
                a = torch.zeros(len(targets), segment.stop - segment.start, device=system.device,
                                dtype=system.dtype)
                a = a.index_put((row, unknown[row, column] - segment.start),
                                multipliers[row, column] * sign[row, column], accumulate=True)
                rows[owner] = rows[owner] + a if owner in rows else a
        return system.sweep(rows, constant, lo, hi, slopes, keep)

    # ---- The search ----

    def prove(self, goal: int, cover: list[list[tuple[int, int, int]]] | None) -> list[dict]:
        """The leaves of a proof that the region has no point of the unsafe conjunction `goal`. The
        search starts from the parts `cover` of the region."""
        self._starts = torch.from_numpy(self.system.starts).to(self.system.device)
        self.slopes = Slopes(self.system, self.lo, self.hi, len(self.system.segments))
        alternatives = torch.from_numpy(self.system.goals[goal]).to(self.system.device)
        pending = [Domain(cuts) for cuts in (cover or [[]])]
        # Domains without a ReLU left to split. Their best bound is that of a linear program, which
        # the multipliers approach by a long ascent. An input is split where that is not enough.
        whole: list[Domain] = []
        leaves: list[dict] = []
        size = self.options.batch
        while pending or whole:
            self.check_time()
            if len(leaves) + len(pending) + len(whole) > self.options.max_leaves:
                raise SearchLimit("leaves")
            last = not pending
            if self.by_input:
                batch, pending = pending[-size:], pending[:-size]
                self._bound_inputs(batch, goal, alternatives)
            elif pending:
                batch, pending = pending[-size:], pending[:-size]
                self._bound_phases(batch, goal, alternatives, self.options.iterations
                                   if any(d.cuts for d in batch) else self.options.goal_iterations)
            else:
                batch, whole = whole[-size:], whole[:-size]
                self._bound_phases(batch, goal, alternatives, self.options.whole_iterations,
                                   whole=True)
            for domain in batch:
                if domain.bound > self.options.margin:
                    leaves.append(self._leaf(domain, goal))
                    continue
                self.worst = min(self.worst, domain.bound)
                if domain.split is not None:
                    pending += self._children(domain)
                elif self.by_input or last:
                    raise SearchLimit("splits")
                else:
                    whole.append(domain)
            if self.options.verbose:
                print(f"goal {goal}: {len(leaves)} leaves, {len(pending)} open", file=sys.stderr)
        return leaves

    worst = float("inf")

    def _leaf(self, domain: Domain, goal: int) -> dict:
        place = self.relus.argument_place
        leaf: dict = {"cuts": [[*(place.get(k) or self.input_place[k]), upper, bound]
                               for k, upper, bound in domain.cuts],
                      "choice": [domain.choice, []]}
        if self.by_input:
            leaf["rebox"] = bool(domain.cuts)
        else:
            leaf["choice"][1] = [int(w * self.coefficient) for w in
                                 domain.multipliers[:len(domain.cuts)].tolist()]
            if self.slopes.count:
                leaf["slopes"] = self.write_tables({"conjunction": goal}, False, [domain.choice],
                                                   self.slopes, domain.slopes[None])
        return leaf

    def _children(self, domain: Domain) -> list[Domain]:
        unknown, bound = domain.split
        extended = None if domain.multipliers is None else torch.cat(
            [domain.multipliers[:len(domain.cuts)], domain.multipliers.new_zeros(1)])
        return [Domain(domain.cuts + [(unknown, upper, bound)], domain.slopes, extended,
                       domain.choice, domain.bound) for upper in (0, 1)]

    @torch.no_grad()
    def _bound_inputs(self, domains: list[Domain], goal: int, alternatives: Tensor) -> None:
        """Bound the domains with the slopes of CROWN, and choose the input to split in each."""
        lo, hi = self.boxes(domains)
        count, width = len(domains), len(alternatives)
        keep: dict[int, Tensor] = {}
        owners = torch.arange(count, device=lo.device).repeat_interleave(width)
        zero = torch.zeros(count * width, device=lo.device, dtype=lo.dtype)
        bounds = self.system.sweep(self.system.unit_rows(alternatives.repeat(count)), zero,
                                   lo[owners], hi[owners], None, keep)
        best, choice = bounds.view(count, width).max(1)
        rows = torch.arange(count, device=lo.device) * width + choice
        splits = self._input_splits(lo, hi, {k: a[rows] for k, a in keep.items()})
        for domain, bound, option, split in zip(domains, best.tolist(), choice.tolist(), splits):
            domain.bound, domain.choice, domain.split = bound, option, split

    def _input_splits(self, lo: Tensor, hi: Tensor, keep: dict[int, Tensor]
                      ) -> list[tuple[int, int] | None]:
        """The input to split at its middle in each box: the one that contributes most to the bound
        with the coefficients `keep`, or none where the inputs are points."""
        inputs = torch.from_numpy(self.inputs).to(lo.device)
        widths = hi[:, inputs] - lo[:, inputs]
        weight = torch.zeros_like(widths)
        for position, a in keep.items():
            segment = self.system.segments[position]
            if segment.kind == "box":
                inside = (inputs >= segment.start) & (inputs < segment.stop)
                weight[:, inside] = a[:, inputs[inside] - segment.start].abs()
        # One without a coefficient still widens the boxes in between, so each weighs at least a
        # tenth of the largest.
        score = (weight + 0.1 * weight.amax(1, keepdim=True) + 1e-30) * widths
        chosen = score.argmax(1, keepdim=True)
        middle = torch.floor((lo[:, inputs] + hi[:, inputs]) / 2 * self.unit).gather(1, chosen)
        width = widths.gather(1, chosen) * self.unit
        return [(int(self.inputs[k]), int(value)) if wide >= 2 else None for k, value, wide in
                zip(chosen[:, 0].tolist(), middle[:, 0].tolist(), width[:, 0].tolist())]

    def _bound_phases(self, domains: list[Domain], goal: int, alternatives: Tensor,
                      iterations: int, whole: bool = False) -> None:
        """Bound the domains by an ascent, and choose the ReLU to split in those still open, or the
        input where the domains have no ReLU left (`whole`)."""
        lo, hi = self.boxes(domains)
        cuts = self._cut_tensors(domains)
        count, device, dtype = len(domains), self.system.device, self.system.dtype
        width = cuts[0].shape[1]
        values = torch.stack([self.slopes.start if d.slopes is None else d.slopes
                              for d in domains])
        multipliers = torch.zeros(count, width, device=device, dtype=dtype)
        for row, domain in enumerate(domains):
            if domain.multipliers is not None:
                multipliers[row, :len(domain.multipliers)] = domain.multipliers
        if domains[0].choice is None or any(d.choice is None for d in domains):
            with torch.no_grad():
                bounds = torch.stack([
                    self._goal_bound(k.expand(count), lo, hi, self.slopes.reader(values), cuts,
                                     multipliers) for k in alternatives])
            for domain, choice in zip(domains, bounds.argmax(0).tolist()):
                domain.choice = choice
        targets = alternatives[torch.tensor([d.choice for d in domains], device=device)]
        # The multipliers are ascended in units of the row's largest coefficient at a ReLU.
        keep: dict[int, Tensor] = {}
        with torch.no_grad():
            self._goal_bound(targets, lo, hi, self.slopes.reader(values), cuts, multipliers, keep)
            scale = torch.full((count, 1), 1e-6, device=device, dtype=dtype)
            for a in keep.values():
                scale = torch.maximum(scale, a.abs().amax(1, keepdim=True))
        _, (values, multipliers) = self._ascend(
            lambda v, m: self._goal_bound(targets, lo, hi, self.slopes.reader(v), cuts, scale * m),
            values, multipliers / scale, iterations, 2 * self.options.margin)
        multipliers = scale * multipliers
        values = rounded(values)
        multipliers = (multipliers * self.coefficient).floor() / self.coefficient
        keep.clear()
        with torch.no_grad():
            bounds = self._goal_bound(targets, lo, hi, self.slopes.reader(values), cuts,
                                      multipliers, keep)
            open_rows = torch.nonzero(bounds <= self.options.margin).flatten()
            if whole:
                splits = dict(enumerate(self._input_splits(lo, hi, keep)))
            else:
                splits = self._phase_splits(open_rows, targets, lo, hi, values, cuts, multipliers,
                                            keep, bounds) if len(open_rows) else {}
        for row, (domain, bound) in enumerate(zip(domains, bounds.tolist())):
            domain.bound, domain.slopes, domain.multipliers = bound, values[row], multipliers[row]
            domain.split = splits.get(row)

    def _phase_splits(self, rows: Tensor, targets: Tensor, lo: Tensor, hi: Tensor, values: Tensor,
                      cuts, multipliers: Tensor, keep: dict[int, Tensor],
                      bounds: Tensor) -> dict[int, tuple[int, int]]:
        """The ReLU to split for each row: of those whose relaxation costs the bound most, the one
        whose worse side improves most."""
        score = torch.zeros(len(rows), self.slopes.count, device=lo.device, dtype=lo.dtype)
        for position, (part, local) in self.slopes.columns.items():
            if position not in keep:
                continue
            segment = self.system.segments[position]
            a = keep[position][rows][:, local]
            arguments = segment.arguments[local]
            low, high = lo[rows][:, arguments], hi[rows][:, arguments]
            unstable = (low < 0) & (high > 0)
            slope = values[rows][:, part]
            cost = -a.clamp(max=0) * high * -low / (high - low).clamp(min=1e-30) \
                + a.clamp(min=0) * torch.maximum(high * (1 - slope), -low * slope) / 2
            score[:, part] = torch.where(unstable, cost, 0.0)
        named = torch.tensor([int(j) in self.relus.argument_place
                              for j in self.slopes.arguments.tolist()], device=lo.device)
        score = torch.where(named, score, 0.0)
        count = min(self.options.candidates, self.slopes.count)
        if count == 0:
            return {}
        top, columns = score.topk(count, 1)
        pairs = torch.nonzero(top > 0)
        worse = torch.full(top.shape, -float("inf"), device=lo.device, dtype=lo.dtype)
        for chunk in pairs.split(max(1, self.options.rows // 2)):
            owner = rows[chunk[:, 0]]
            argument = self.slopes.arguments[columns[chunk[:, 0], chunk[:, 1]]]
            index = torch.arange(len(chunk), device=lo.device)
            sides = []
            for upper in (0, 1):
                low, high = lo[owner], hi[owner]
                (high if upper else low)[index, argument] = 0.0
                sides.append(self._goal_bound(
                    targets[owner], low, high, self.slopes.reader(values[owner]),
                    tuple(c[owner] for c in cuts), multipliers[owner]))
            smaller = torch.minimum(*sides)
            worse[chunk[:, 0], chunk[:, 1]] = smaller + 1e-3 * torch.maximum(*sides)
        # Where no side improves, the cost of the relaxation decides.
        gain = worse - 1.001 * bounds[rows][:, None]
        decided = torch.where(gain.amax(1, keepdim=True) > 1e-9, gain, top)
        best = decided.masked_fill(top <= 0, -float("inf")).argmax(1)
        found = {}
        for i, row in enumerate(rows.tolist()):
            if float(top[i, best[i]]) > 0:
                found[row] = (int(self.slopes.arguments[columns[i, best[i]]]), 0)
        return found


def regions(prefix: str) -> list[str]:
    """The prefixes of the systems of the regions, in order."""
    found = []
    while Path(f"{prefix}.{len(found)}.json").exists():
        found.append(f"{prefix}.{len(found)}")
    if not found:
        raise SystemExit(f"no system at {prefix}.0.json")
    return found


def parser() -> argparse.ArgumentParser:
    """The command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--system", required=True, help="prefix of `verify -- certificate --system`")
    p.add_argument("--output", required=True, help="the proof; its slopes go to <output>.slopes")
    p.add_argument("--leaves", help="leaves of a complete verifier (record_leaves.py)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--single", action="store_true", help="search in binary32 instead of binary64")
    p.add_argument("--split", choices=("auto", "input", "phase"), default="auto")
    p.add_argument("--input-limit", type=int, default=20,
                   help="inputs up to which `auto` splits the inputs")
    p.add_argument("--time-limit", type=float, default=3600, help="seconds")
    p.add_argument("--max-leaves", type=int, default=100000, help="leaves per conjunction")
    p.add_argument("--margin", type=float, default=1e-4, help="least bound of an accepted leaf")
    p.add_argument("--batch", type=int, default=256, help="domains bounded together")
    p.add_argument("--rows", type=int, default=2048, help="rows of one sweep without gradients")
    p.add_argument("--root-iterations", type=int, default=20)
    p.add_argument("--goal-iterations", type=int, default=100)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--whole-iterations", type=int, default=1000,
                   help="steps where no ReLU is left to split")
    p.add_argument("--slope-rate", type=float, default=0.1)
    p.add_argument("--multiplier-rate", type=float, default=0.05)
    p.add_argument("--decay", type=float, default=0.98)
    p.add_argument("--candidates", type=int, default=5, help="ReLUs to try before a split")
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> int:
    options = parser().parse_args()
    begun = time.monotonic()
    record = json.loads(Path(options.leaves).read_text()) if options.leaves else {"leaves": []}
    out, slopes, summary = [], bytearray(), {"status": "proved", "leaves": 0}
    for index, prefix in enumerate(regions(options.system)):
        system = System(prefix, options.device, torch.float32 if options.single else torch.float64)
        prover = Prover(system, options, begun + options.time_limit)
        prover.bytes = slopes
        try:
            prover.root()
            covers = seeds(prover, record) if record["leaves"] else {}
            trees = [prover.prove(goal, covers.get(goal)) for goal in range(len(system.goals))]
        except SearchLimit as limit:
            summary.update(status="limit", limit=str(limit), region=index, worst=prover.worst)
            break
        out.append({"slopes": prover.tables, "trees": trees})
        summary["leaves"] += sum(map(len, trees))
        scales = {"box": system.box_bits, "weight": system.weight_bits,
                  "coefficient": system.weight_bits + FRACTION_BITS}
    summary["seconds"] = round(time.monotonic() - begun, 3)
    if summary["status"] == "proved":
        Path(options.output).write_text(json.dumps(
            {"format": "torchlean.branch-proof", "version": 1, "scales": scales, "regions": out},
            separators=(",", ":")))
        Path(options.output + ".slopes").write_bytes(slopes)
    print(json.dumps(summary))
    return 0 if summary["status"] == "proved" else 1


def matching_goal(system: System, leaf: dict) -> int | None:
    """The unsafe conjunction whose inequalities have the rows of a recorded leaf."""
    places = {int(code) // 2: entry for entry, code in enumerate(system.codes(system.output))
              if code % 2 == 0}
    rows = np.unique(np.array(leaf["c"], dtype=np.float64), axis=0)
    for goal, unknowns in enumerate(system.goals):
        found = np.zeros((len(unknowns), rows.shape[1]))
        for row, unknown in enumerate(unknowns.tolist()):
            read, weights = ([unknown], [1.0]) if unknown in places else system.row(unknown)
            for k, weight in zip(read, weights):
                if int(k) in places:
                    found[row, places[int(k)]] = weight
        found = np.unique(found, axis=0)
        if found.shape == rows.shape and np.allclose(found, rows, atol=1e-6):
            return goal
    return None


def partition_phases(leaves: list[dict[int, int]]) -> list[list[tuple[int, int, int]]]:
    """Parts that cover the region, by the splits of the leaves: each lies in one leaf, or meets
    none."""
    parts, stack = [], [([], leaves)]
    while stack:
        path, leaves = stack.pop()
        if not leaves or not all(leaves):
            parts.append(path)
            continue
        unknown = Counter(k for leaf in leaves for k in leaf).most_common(1)[0][0]
        for upper in (0, 1):
            stack.append((path + [(unknown, upper, 0)],
                          [{k: side for k, side in leaf.items() if k != unknown}
                           for leaf in leaves if leaf.get(unknown, upper) == upper]))
    return parts


def partition_boxes(inputs: np.ndarray, root: tuple[np.ndarray, np.ndarray], lows: np.ndarray,
                    highs: np.ndarray) -> list[list[tuple[int, int, int]]]:
    """Parts that cover the box `root`, by planes through faces of the boxes: each lies in one of
    them, or meets none."""
    parts, stack = [], [([], *root, lows, highs)]
    while stack:
        path, low, high, lows, highs = stack.pop()
        meets = ((lows < high) & (highs > low)).all(1)
        lows, highs = lows[meets], highs[meets]
        if not len(lows) or ((lows <= low) & (highs >= high)).all(1).any():
            parts.append(path)
            continue
        faces = [(int(k), int(value)) for ends in (lows[0], highs[0])
                 for k, value in enumerate(ends) if low[k] < value < high[k]]
        k, value = min(faces, key=lambda f: int(
            ((lows[:, f[0]] < f[1]) & (highs[:, f[0]] > f[1])).sum()))
        above, below = low.copy(), high.copy()
        above[k] = below[k] = value
        stack.append((path + [(int(inputs[k]), 0, value)], above, high, lows, highs))
        stack.append((path + [(int(inputs[k]), 1, value)], low, below, lows, highs))
    return parts


def seeds(prover: Prover, record: dict) -> dict[int, list[list[tuple[int, int, int]]]]:
    """For each unsafe conjunction, a cover of the region that follows the recorded leaves."""
    system = prover.system
    groups: dict[int, list[dict]] = {}
    goals: dict[str, int | None] = {}
    for leaf in record["leaves"]:
        key = json.dumps(leaf["c"])
        if key not in goals:
            goals[key] = matching_goal(system, leaf)
        if goals[key] is not None:
            groups.setdefault(goals[key], []).append(leaf)
    covers = {}
    if prover.by_input:
        node = next(node for node in range(system.nodes) if len(system.reads(node)) == 0
                    and prover.input_place[int(prover.inputs[0])][0] == node)
        entries = [prover.input_place[int(k)][1] for k in prover.inputs]
        ends = [np.round(x.cpu().numpy()[prover.inputs] * prover.unit).astype(np.int64)
                for x in (system.lo, system.hi)]
        for goal, leaves in groups.items():
            boxes = np.array([leaf["box"] for leaf in leaves if "box" in leaf
                              and len(leaf["box"][0]) == len(system.codes(node))])
            if not len(boxes):
                continue
            boxes = np.round(boxes[:, :, entries] * prover.unit).astype(np.int64)
            covers[goal] = partition_boxes(prover.inputs, tuple(ends), boxes[:, 0], boxes[:, 1])
        return covers
    nodes = prover.relus.nodes
    sizes = [len(system.codes(node)) for node, _, _ in nodes]
    if record["layers"] != sizes:
        print(f"the leaves split layers of {record['layers']} entries and the graph has {sizes}: "
              "searching without them", file=sys.stderr)
        return covers
    arguments = [system.codes(read) for _, read, _ in nodes]
    for goal, leaves in groups.items():
        covers[goal] = partition_phases(
            [{int(arguments[layer][entry]) // 2: 1 - active
              for layer, entry, active in leaf["phases"] if arguments[layer][entry] % 2 == 0}
             for leaf in leaves if "phases" in leaf])
    return covers


if __name__ == "__main__":
    sys.exit(main())
