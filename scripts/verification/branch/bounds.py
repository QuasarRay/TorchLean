"""Batched backward bounds on the system that `verify -- certificate --system` writes.

The checker of `TorchLean.Verify.Certificate.Branch` bounds a system of affine and ReLU unknowns by
exact backward sweeps. `System` reads the same arrays, and `System.sweep` runs the same relaxation
in floating point on a batch of rows, on any PyTorch device and with gradients, so the slopes and
multipliers it finds are for the very rows that the checker sums. Nothing here is trusted: the
checker recomputes every bound.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class _Product(torch.autograd.Function):
    """`x @ W` for a fixed matrix, given as `W` and its transpose."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, transpose: Tensor) -> Tensor:
        ctx.weight = weight
        return (transpose @ x.T).T

    @staticmethod
    def backward(ctx, grad: Tensor):
        return (ctx.weight @ grad.T).T, None, None


class Matrix:
    """The weights from one segment of unknowns to an earlier one, dense where that is smaller."""

    def __init__(self, rows, columns, values, shape, device, dtype):
        index = torch.from_numpy(np.stack([rows, columns])).to(device)
        entries = torch.from_numpy(values).to(device, dtype)
        coo = torch.sparse_coo_tensor(index, entries, shape).coalesce()
        self.dense = 8 * coo._nnz() > shape[0] * shape[1]
        if self.dense:
            self.weight = coo.to_dense()
            self.absolute = self.weight.abs()
        else:
            self.weight = coo.to_sparse_csr()
            self.transpose = coo.T.coalesce().to_sparse_csr()
            self.absolute = torch.sparse_csr_tensor(
                self.weight.crow_indices(), self.weight.col_indices(), self.weight.values().abs(),
                shape)

    def pull(self, x: Tensor) -> Tensor:
        """`x @ W`, coefficients of the segment to coefficients of the earlier one."""
        if self.dense:
            return x @ self.weight
        return _Product.apply(x, self.weight, self.transpose)

    def interval(self, middle: Tensor, radius: Tensor) -> tuple[Tensor, Tensor]:
        """The middle and the radius of `W x` for `x` in boxes, one per row."""
        return (self.weight @ middle.T).T, (self.absolute @ radius.T).T


@dataclass
class Segment:
    """Consecutive unknowns with equations of one kind, none of which reads another."""

    start: int
    stop: int
    kind: str
    """`box`, `affine` or `relu`."""
    matrices: list[tuple[int, Matrix]] = field(default_factory=list)
    """For affine rows, the earlier segments they read, with the weights."""
    arguments: Tensor | None = None
    """For ReLUs, the unknown that each reads."""


class System:
    """The system of a region, in units where a box end is a real number."""

    def __init__(self, prefix: str, device: str = "cpu", dtype: torch.dtype = torch.float64):
        header = json.loads(Path(f"{prefix}.json").read_text())
        words = np.fromfile(f"{prefix}.bin", dtype="<i8")
        arrays, position = {}, 0
        for name, length in header["arrays"]:
            arrays[name] = words[position:position + length]
            position += length
        self.device, self.dtype = torch.device(device), dtype
        self.box_bits, self.weight_bits = header["box"], header["weight"]
        self.output = header["output"]
        self.errors = {node: reason for node, reason in header["errors"]}
        unit = 2.0 ** -header["box"]
        self.kind = arrays["kind"]
        self.size = len(self.kind)
        self.lo, self.hi, self.const_lo, self.const_hi = (
            torch.from_numpy(arrays[name] * unit).to(self.device, dtype)
            for name in ("lo", "hi", "constLo", "constHi"))
        self._offsets, self._codes = arrays["offsets"], arrays["codes"]
        self._read_offsets, self._reads = arrays["readOffsets"], arrays["reads"]
        bounds = arrays["goalOffsets"]
        self.goals = [arrays["goals"][a:b] for a, b in zip(bounds, bounds[1:])]
        self.nodes = len(self._offsets) - 1
        self._start, self._key = arrays["start"], arrays["key"]
        self._weight = arrays["mag"] * np.where(arrays["key"] % 2 == 0, 1.0, -1.0) \
            * 2.0 ** -header["weight"]
        self.segments = self._segment()

    def codes(self, node: int) -> np.ndarray:
        """The codes of the entries of a node: `2 k` for unknown `k`, odd for a constant."""
        return self._codes[self._offsets[node]:self._offsets[node + 1]]

    def reads(self, node: int) -> np.ndarray:
        """The nodes that a node reads."""
        return self._reads[self._read_offsets[node]:self._read_offsets[node + 1]]

    def row(self, unknown: int) -> tuple[np.ndarray, np.ndarray]:
        """The unknowns and the weights of an affine row."""
        entries = slice(self._start[unknown], self._start[unknown + 1])
        return self._key[entries] // 2, self._weight[entries]

    def _segment(self) -> list[Segment]:
        kinds = np.minimum(self.kind, 2)
        lengths = np.diff(self._start)
        # The last unknown that each equation reads.
        last = np.full(self.size, -1, dtype=np.int64)
        relu = self.kind >= 2
        last[relu] = self.kind[relu] - 2
        filled = np.flatnonzero(lengths > 0)
        if len(filled):
            last[filled] = np.maximum.reduceat(self._key // 2, self._start[filled])
        starts = [0] if self.size else []
        changes = set(np.flatnonzero(np.diff(kinds)) + 1)
        reading = np.flatnonzero(last >= 0)
        candidates = sorted(changes.union(reading.tolist()))
        for k in candidates:
            if k in changes or last[k] >= starts[-1]:
                if k > starts[-1]:
                    starts.append(int(k))
        self.starts = np.array(starts, dtype=np.int64)
        segments = []
        for start, stop in zip(starts, starts[1:] + [self.size]):
            segment = Segment(start, stop, ("box", "affine", "relu")[kinds[start]])
            if segment.kind == "relu":
                segment.arguments = torch.from_numpy(self.kind[start:stop] - 2).to(self.device)
            elif segment.kind == "affine":
                entries = slice(self._start[start], self._start[stop])
                rows = np.repeat(np.arange(stop - start), lengths[start:stop])
                columns, weights = self._key[entries] // 2, self._weight[entries]
                owners = np.searchsorted(self.starts, columns, side="right") - 1
                for owner in np.unique(owners):
                    chosen = owners == owner
                    first = starts[owner]
                    width = (starts + [self.size])[owner + 1] - first
                    segment.matrices.append((int(owner), Matrix(
                        rows[chosen], columns[chosen] - first, weights[chosen],
                        (stop - start, width), self.device, self.dtype)))
            segments.append(segment)
        return segments

    def segment_of(self, unknown: int) -> int:
        """The position of the segment of an unknown."""
        return int(np.searchsorted(self.starts, unknown, side="right") - 1)

    # ---- Boxes ----

    def refresh(self, lo: Tensor, hi: Tensor, first: int, last: int) -> None:
        """Meet the boxes of the segments from `first` to `last` with their equations, in place.
        The boxes are batches of rows of all unknowns."""
        for segment in self.segments[first:last]:
            part = slice(segment.start, segment.stop)
            if segment.kind == "relu":
                low, high = (x[:, segment.arguments].clamp(min=0) for x in (lo, hi))
            elif segment.kind == "affine":
                low = self.const_lo[part].expand(len(lo), -1).clone()
                high = self.const_hi[part].expand(len(lo), -1).clone()
                for owner, matrix in segment.matrices:
                    source = self.segments[owner]
                    a, b = (x[:, source.start:source.stop] for x in (lo, hi))
                    middle, radius = matrix.interval((a + b) / 2, (b - a) / 2)
                    low += middle - radius
                    high += middle + radius
            else:
                continue
            lo[:, part] = torch.maximum(lo[:, part], low)
            hi[:, part] = torch.minimum(hi[:, part], high)

    # ---- Sweeps ----

    def sweep(self, coefficients: dict[int, Tensor], constant: Tensor, lo: Tensor, hi: Tensor,
              slopes=None, keep: dict[int, Tensor] | None = None) -> Tensor:
        """Lower bounds of `constant + Σ coefficients · X` over the boxes, one per row.

        `coefficients` holds a tensor of rows for some segments. `lo` and `hi` have one row, or one
        per row of the coefficients. `slopes` gives for a ReLU segment the slopes of the lines below
        its ReLUs, or none for those of CROWN. `keep` receives the coefficients of every segment of
        ReLUs or boxes."""
        pending = dict(coefficients)
        bound = constant
        while pending:
            position = max(pending)
            a = pending.pop(position)
            segment = self.segments[position]
            part = slice(segment.start, segment.stop)
            # By subtraction, so that a coefficient of zero has the derivative of one side, not the
            # sum of both.
            positive = a.clamp(min=0)
            negative = a - positive
            if keep is not None and segment.kind != "affine":
                keep[position] = a
            if segment.kind == "box":
                bound = bound + (positive * lo[:, part] + negative * hi[:, part]).sum(1)
            elif segment.kind == "affine":
                bound = bound + positive @ self.const_lo[part] + negative @ self.const_hi[part]
                for owner, matrix in segment.matrices:
                    pulled = matrix.pull(a)
                    pending[owner] = pending[owner] + pulled if owner in pending else pulled
            else:
                low, high = lo[:, segment.arguments], hi[:, segment.arguments]
                below = slopes(position) if slopes is not None else None
                if below is None:
                    below = (-low < high).to(self.dtype)
                chord = high / (high - low).clamp(min=1e-30)
                unstable = (low < 0) & (high > 0)
                active = (low >= 0).to(self.dtype)
                passed = positive * torch.where(unstable, below, active) \
                    + negative * torch.where(unstable, chord, active)
                bound = bound - (negative * torch.where(unstable, chord * low, 0.0)).sum(1)
                self._scatter(pending, segment.arguments, passed)
        return bound

    def _scatter(self, pending: dict[int, Tensor], unknowns: Tensor, values: Tensor) -> None:
        """Add columns of coefficients at the given unknowns."""
        low, high = int(unknowns.min()), int(unknowns.max())
        for owner in range(self.segment_of(low), self.segment_of(high) + 1):
            segment = self.segments[owner]
            width = segment.stop - segment.start
            inside = (unknowns >= segment.start) & (unknowns < segment.stop)
            if bool(inside.all()):
                columns, part = unknowns - segment.start, values
            elif bool(inside.any()):
                columns, part = unknowns[inside] - segment.start, values[:, inside]
            else:
                continue
            base = pending.get(owner)
            if base is None:
                base = values.new_zeros(len(values), width)
            pending[owner] = base.index_add(1, columns, part)

    def unit_rows(self, unknowns: Tensor, sign: float = 1.0) -> dict[int, Tensor]:
        """One row per unknown, `sign` at that unknown."""
        pending: dict[int, Tensor] = {}
        owners = torch.from_numpy(
            np.searchsorted(self.starts, unknowns.cpu().numpy(), side="right") - 1)
        for owner in owners.unique().tolist():
            segment = self.segments[owner]
            rows = torch.nonzero(owners == owner).flatten().to(self.device)
            a = torch.zeros(len(unknowns), segment.stop - segment.start, device=self.device,
                            dtype=self.dtype)
            a[rows, unknowns[rows] - segment.start] = sign
            pending[owner] = a
        return pending
