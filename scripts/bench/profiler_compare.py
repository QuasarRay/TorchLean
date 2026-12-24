#!/usr/bin/env python3
"""Tabulate profiler overhead measurements and compare TorchLean's profiler with torch's, or set
a TorchLean run's device work beside its PyTorch twin's.

  profiler_compare.py FILE... [--md OUT.md] [--json OUT.json]

A FILE that is a TorchLean summary (`summary-N.json` of a run under
`TORCHLEAN_PROFILE_KERNELS=1`) or a twin's summary (`twin.json` of `profiler_torch.py trace`) is a
side of a device-work comparison: each TorchLean summary is set beside each twin, in four tables of
per-step figures from the `step` rows' totals over their steps (kernels, their device time, copies
by direction with their bytes, memsets, host waits, graph launches, host time), the phases, the
node families (operator and backward rows, their names compared without case or underscores, so
TorchLean's `crossEntropy` meets torch's `cross_entropy`) and the kernel families of the kernel
tables. A phase's figures are the work queued while it ran, its operators' included; a node
family's are the work its own spans queued; all of them per step.

Each FILE is the JSON of `torchlean profile_overhead --out FILE` or of
`scripts/bench/profiler_torch.py --out FILE`: blocks of steps, each under one mode, with the
time of every step. Files of the same tool, version, platform, device, form and block length are
one measurement: their blocks are merged, so that repetitions run as separate processes (each with
its own `--first-rep`), alternating between the two tools, read as one run. A repetition number
may appear in only one file of a measurement.

Modes that a file marks `same_as` another (TorchLean's device timings on the CPU, where no session
takes marks or synchronizes) run the same code as that one: their blocks are pooled into its row,
and the row gives the range of the pooled modes' medians, which measures the noise of the machine.

For each measurement and row the script gives, over its blocks:

- the median step time (the median over blocks of each block's median) and the median 95th
  percentile;
- the overhead, paired by repetition: each block's median step time minus that of the unprofiled
  block `none` of its repetition, in microseconds per step and in percent, as the median over the
  blocks and their range;
- the events recorded per recorded step, and the overhead per event (each block's paired overhead
  over its events per step), the figure that compares profilers recording different events;
- the end-to-end cost per event: the block's loop time over that of its repetition's unprofiled
  loop, plus the time outside its steps (starting, stopping and summarizing the captures,
  `total_ns - loop_ns`) and the export time, over the events it stored;
- the time outside the steps, the export time and bytes per event when the file has them, and the
  issues;
- under a schedule, the median step time of each action (skip, warmup, record, save), which shows
  what opening and saving a capture costs the step that does it.

Then, for every TorchLean measurement and torch measurement of the same device, a table of the
pairs of modes in `PAIRS`, which record comparable things. The output is Markdown, printed and
written with `--md`; `--json` writes the same numbers. The numbers hold for the measured runs only.
"""

import argparse
import json
import sys

# Modes of the two tools that record comparable things: what they record, the TorchLean mode and
# the torch modes, the first one the torch file has being used. torch's defaults (`profile()` with
# no arguments) are the CPU and CUDA activities on a CUDA device and the CPU activity otherwise.
PAIRS = [
    ("host spans of every step, phase and operator, with shapes", "host", ["cpu-shapes"]),
    ("the defaults of each", "phase", ["cuda", "cpu"]),
    ("device time of every operator, against CUPTI's kernel records", "op", ["cuda"]),
    ("everything each records", "op", ["cuda-full", "cpu-full"]),
    ("a schedule of wait 1, warmup 1, active 3", "scheduled", ["scheduled"]),
]

# What makes two files one measurement.
KEY = ("tool", "lean", "torch", "target", "device", "replay", "form", "steps")


def nearest_rank(xs, p):
    """The `p`-th percentile of a nonempty list by nearest rank, as `profile_overhead` takes it."""
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, -(-p * len(s) // 100) - 1))]


def median(xs):
    """The median of a nonempty list by nearest rank: the lower middle one for an even length."""
    return nearest_rank(xs, 50)


def merge(docs):
    """The measurements of `docs`, a list of (path, doc): the docs with equal `KEY` fields merged,
    in the order of their first file, with their paths. Raises `ValueError` when a repetition
    number appears in two files of one measurement."""
    groups = {}
    for path, doc in docs:
        key = tuple(json.dumps(doc.get(k)) for k in KEY)
        if key not in groups:
            groups[key] = ([path], dict(doc, blocks=list(doc["blocks"]),
                                        modes=list(doc["modes"])))
            continue
        paths, into = groups[key]
        seen = {b["rep"] for b in into["blocks"]}
        clash = seen & {b["rep"] for b in doc["blocks"]}
        if clash:
            raise ValueError("{}: repetition {} is in another file too".format(path, min(clash)))
        paths.append(path)
        into["blocks"] += doc["blocks"]
        into["reps"] += doc["reps"]
        names = {m["name"] for m in into["modes"]}
        into["modes"] += [m for m in doc["modes"] if m["name"] not in names]
    return [(paths, doc) for paths, doc in groups.values()]


def spread(xs):
    """The median, minimum and maximum of a list, or `None` for an empty one."""
    return (median(xs), min(xs), max(xs)) if xs else None


def mode_stats(doc):
    """The statistics of every row of one measurement, by name, in the file's order, and the row of
    every mode name (a pooled mode's row is that of the mode it is `same_as`)."""
    blocks = doc["blocks"]
    row = {m["name"]: m.get("same_as", m["name"]) for m in doc["modes"]}
    base = {b["rep"]: b for b in blocks if b["mode"] == "none"}
    stats = {}
    for m in doc["modes"]:
        name = row[m["name"]]
        if name != m["name"]:
            continue
        members = [n for n, r in row.items() if r == name]
        bs = [b for b in blocks if row.get(b["mode"]) == name]
        if not bs:
            continue
        medians = [median(b["step_ns"]) for b in bs]
        recorded = sum(b["recorded_steps"] for b in bs)
        events = sum(b["events"] for b in bs)
        over, pct, per, e2e = [], [], [], []
        for b in bs:
            n = base.get(b["rep"])
            if n is None or b is n:
                continue
            nm = median(n["step_ns"])
            d = median(b["step_ns"]) - nm
            over.append(d)
            pct.append(100 * d / nm)
            if b["recorded_steps"] and b["events"]:
                per.append(d / (b["events"] / b["recorded_steps"]))
                extra = (b["loop_ns"] - n["loop_ns"] * len(b["step_ns"]) / len(n["step_ns"]) +
                         b["total_ns"] - b["loop_ns"] + b.get("export_ns", 0))
                e2e.append(extra / b["events"])
        s = {
            "about": m["about"],
            "modes": members,
            "blocks": len(bs),
            "median_ns": median(medians),
            "p95_ns": median([nearest_rank(b["step_ns"], 95) for b in bs]),
            "events_per_step": events / recorded if recorded else 0.0,
            "outside_ns": median([b["total_ns"] - b["loop_ns"] for b in bs]),
            "issues": sum(b["issues"] for b in bs),
            "overhead_ns": spread(over),
            "overhead_pct": spread(pct),
            "overhead_ns_per_event": spread(per),
            "end_to_end_ns_per_event": spread(e2e),
        }
        if len(members) > 1:
            s["member_medians_ns"] = {
                k: median([median(b["step_ns"]) for b in bs if b["mode"] == k])
                for k in members if any(b["mode"] == k for b in bs)}
        exported = [b for b in bs if "export_ns" in b]
        if exported and events:
            s["export_ns_per_event"] = (sum(b["export_ns"] for b in exported) /
                                        sum(b["events"] for b in exported))
            s["export_bytes_per_event"] = (sum(b["export_bytes"] for b in exported) /
                                           sum(b["events"] for b in exported))
        if any("actions" in b for b in bs):
            by = {}
            for b in bs:
                for a, t in zip(b.get("actions", []), b["step_ns"]):
                    by.setdefault(a, []).append(t)
            s["by_action_ns"] = {a: median(ts) for a, ts in by.items()}
        stats[name] = s
    return stats, row


def label(doc):
    """A short name for a measurement: its tool, version, device and workload form."""
    version = doc.get("lean") if doc["tool"] == "torchlean" else doc.get("torch")
    extra = " replay" if doc.get("replay") else ""
    form = " " + doc["form"] if "form" in doc else ""
    return "{} {} on {}{}{}".format(doc["tool"], version, doc["device"], extra, form)


def us(ns):
    """Nanoseconds as microseconds with two decimals, or a dash."""
    return "-" if ns is None else "{:.2f}".format(ns / 1000)


def cell(sp, fmt):
    """A spread as `median (min to max)` in the format `fmt`, or a dash."""
    if sp is None:
        return "-"
    m, lo, hi = (fmt(x) for x in sp)
    return m if lo == hi else "{} ({} to {})".format(m, lo, hi)


def as_us(x):
    """Nanoseconds as microseconds, signed, with one decimal."""
    return "{:.1f}".format(x / 1000)


def as_pct(x):
    """A percentage with one decimal."""
    return "{:.1f}%".format(x)


def as_ns(x):
    """Nanoseconds, rounded."""
    return "{:.0f}".format(x)


def mode_table(doc, stats):
    """The Markdown table of one measurement."""
    lines = [
        "### {}".format(label(doc)),
        "",
        "{} steps per block, {} repetitions; {}. Overhead columns: the median over blocks, and "
        "the range, of each block against its repetition's unprofiled block.".format(
            doc["steps"], doc["reps"], doc["workload"]),
        "",
        "| mode | blocks | median µs | p95 µs | overhead µs | overhead | events/step | ns/event "
        "| end-to-end ns/event | outside ms | export ns/event | export B/event | issues |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in stats.items():
        cells = [
            " = ".join(s["modes"]), s["blocks"], us(s["median_ns"]), us(s["p95_ns"]),
            cell(s["overhead_ns"], as_us), cell(s["overhead_pct"], as_pct),
            "{:.1f}".format(s["events_per_step"]) if s["events_per_step"] else "-",
            cell(s["overhead_ns_per_event"], as_ns), cell(s["end_to_end_ns_per_event"], as_ns),
            "{:.2f}".format(s["outside_ns"] / 1e6),
            "{:.0f}".format(s["export_ns_per_event"]) if "export_ns_per_event" in s else "-",
            "{:.0f}".format(s["export_bytes_per_event"]) if "export_bytes_per_event" in s
            else "-",
            s["issues"]]
        lines.append("| {} |".format(" | ".join(str(c) for c in cells)))
    for name, s in stats.items():
        if "member_medians_ns" in s:
            parts = ", ".join("{} {} µs".format(k, us(t))
                              for k, t in s["member_medians_ns"].items())
            lines += ["", "`{}` run the same code here; their median step times: {}.".format(
                " = ".join(s["modes"]), parts)]
        if "by_action_ns" in s:
            parts = ", ".join("{} {} µs".format(a, us(t)) for a, t in s["by_action_ns"].items())
            lines += ["", "Median step time by action under `{}`: {}.".format(name, parts)]
    return "\n".join(lines)


def pair_table(lean, lrow, ldoc, torch, tdoc):
    """The Markdown table of the paired modes of a TorchLean and a torch measurement."""
    lines = [
        "### {} against {}".format(label(ldoc), label(tdoc)),
        "",
        "| what | TorchLean mode | µs/step | overhead | ns/event | end-to-end ns/event "
        "| torch mode | µs/step | overhead | ns/event | end-to-end ns/event |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for what, lm, tms in PAIRS:
        tm = next((m for m in tms if m in torch), None)
        lm = lrow.get(lm)
        if lm not in lean or tm is None:
            continue
        cells = []
        for s in (lean[lm], torch[tm]):
            cells += [cell(s["overhead_ns"], as_us), cell(s["overhead_pct"], as_pct),
                      cell(s["overhead_ns_per_event"], as_ns),
                      cell(s["end_to_end_ns_per_event"], as_ns)]
        lines.append("| {} | `{}` | {} | {} | {} | {} | `{}` | {} | {} | {} | {} |".format(
            what, " = ".join(lean[lm]["modes"]), *cells[:4], tm, *cells[4:]))
    base = "| unprofiled step | `none` | {} µs | | | | `none` | {} µs | | | |".format(
        us(lean["none"]["median_ns"]) if "none" in lean else "-",
        us(torch["none"]["median_ns"]) if "none" in torch else "-")
    lines.insert(4, base)
    return "\n".join(lines)


# ## Device work beside the twin's

STEP_FIGURES = [("kernels", "kernels"), ("kernel time", "kernel_ns"), ("copies to the device",
                "h2d_copies"), ("bytes to the device", "h2d_bytes"), ("copies from it",
                "d2h_copies"), ("bytes from it", "d2h_bytes"), ("copies on it", "d2d_copies"),
                ("bytes on it", "d2d_bytes"), ("memsets", "memsets"), ("host waits", "syncs"),
                ("time waited", "sync_ns"), ("graph launches", "graph_launches"),
                ("kernels in graphs", "graph_kernels")]


def is_side(doc):
    """Whether `doc` is a side of a device-work comparison."""
    return doc.get("schema") in ("torchlean-profiler-summary-1", "torchlean-profiler-twin-1")


def side_label(path, doc):
    """A short name for a side."""
    if doc.get("schema") == "torchlean-profiler-twin-1":
        return "torch {} ({})".format(doc.get("torch", "?"), path)
    return "TorchLean {} ({})".format(doc.get("build", {}).get("lean", "?"), path)


def figures(doc):
    """The per-step figures of a side: steps, the totals of its step rows over them, and its
    phases, node families and kernel families, each with its own spans' counters summed."""
    rows = doc.get("rows", [])
    steps_rows = [r for r in rows if r["kind"] == "step"]
    steps = sum(r["calls"] for r in steps_rows)
    per = max(1, steps)
    step = {k: sum(r.get("total_" + k, 0) for r in steps_rows) / per for _, k in STEP_FIGURES}
    step["host_ns"] = sum(r["total_ns"] for r in steps_rows) / per

    def group(kinds, name, prefix=""):
        out = {}
        for r in rows:
            if r["kind"] not in kinds:
                continue
            g = out.setdefault((r["kind"], name(r["name"])), {"calls": 0})
            g["calls"] += r["calls"]
            for _, k in STEP_FIGURES:
                g[k] = g.get(k, 0) + r.get(prefix + k, 0)
        return out

    normal = lambda n: n.lower().replace("_", "")
    families = {}
    for k in doc.get("kernels", []):
        f = families.setdefault(k["family"], [0, 0])
        f[0] += k["calls"]
        f[1] += k["device_ns"]
    return {"steps": steps, "per": per, "step": step, "phases": group({"phase"}, str, "total_"),
            "nodes": group({"op", "backward"}, normal), "families": families}


def number(x, unit=""):
    """A per-step figure: nanoseconds as milliseconds, bytes as megabytes, else one decimal."""
    if unit == "ns":
        return "{:.3f} ms".format(x / 1e6)
    if unit == "bytes":
        return "{:.3f} MB".format(x / 1e6)
    return "{:.1f}".format(x)


def unit_of(key):
    return "ns" if key.endswith("_ns") else ("bytes" if key.endswith("_bytes") else "")


def device_tables(lpath, lean, tpath, twin):
    """The Markdown tables of a TorchLean side and a twin side, per step."""
    a, b = figures(lean), figures(twin)
    la, lb = side_label(lpath, lean), side_label(tpath, twin)
    out = ["### {} beside {}".format(la, lb), "",
           "{} and {} steps; every figure is per step: a phase's is the work queued while it "
           "ran, a node family's the work its own spans queued.".format(a["steps"], b["steps"]),
           "",
           "| per step | TorchLean | torch |", "|---|---|---|",
           "| host time | {} | {} |".format(number(a["step"]["host_ns"], "ns"),
                                          number(b["step"]["host_ns"], "ns"))]
    for title, k in STEP_FIGURES:
        out.append("| {} | {} | {} |".format(title, number(a["step"][k], unit_of(k)),
                                             number(b["step"][k], unit_of(k))))
    out += ["", "| phase | TorchLean kernels | kernel time | torch kernels | kernel time |",
            "|---|---|---|---|---|"]
    for name in sorted({n for _, n in a["phases"]} | {n for _, n in b["phases"]}):
        cells = []
        for f in (a, b):
            g = f["phases"].get(("phase", name))
            cells += ["-", "-"] if g is None else [number(g["kernels"] / f["per"]),
                                                    number(g["kernel_ns"] / f["per"], "ns")]
        out.append("| {} | {} |".format(name, " | ".join(cells)))
    out += ["", "| node family | TorchLean calls | kernels/call | kernel time | torch calls "
            "| kernels/call | kernel time |", "|---|---|---|---|---|---|---|"]
    keys = sorted(set(a["nodes"]) | set(b["nodes"]),
                  key=lambda k: -max(a["nodes"].get(k, {}).get("kernel_ns", 0),
                                     b["nodes"].get(k, {}).get("kernel_ns", 0)))
    for key in keys:
        cells = []
        for f in (a, b):
            g = f["nodes"].get(key)
            if g is None or not g["calls"]:
                cells += ["-", "-", "-"]
            else:
                cells += [number(g["calls"] / f["per"]), number(g["kernels"] / g["calls"]),
                          number(g["kernel_ns"] / f["per"], "ns")]
        if any(c not in ("-", "0.0", "0.000 ms") for c in cells[1:3] + cells[4:6]):
            out.append("| {} {} | {} |".format(key[0], key[1], " | ".join(cells)))
    out += ["", "| kernel family | TorchLean kernels | kernel time | torch kernels | kernel time |",
            "|---|---|---|---|---|"]
    for fam in sorted(set(a["families"]) | set(b["families"]),
                      key=lambda f: -max(a["families"].get(f, [0, 0])[1],
                                         b["families"].get(f, [0, 0])[1])):
        cells = []
        for f in (a, b):
            calls, ns = f["families"].get(fam, [0, 0])
            cells += [number(calls / f["per"]), number(ns / f["per"], "ns")]
        out.append("| {} | {} |".format(fam, " | ".join(cells)))
    return "\n".join(out)


def main():
    """Read the files, print the tables and write them where asked."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--md")
    ap.add_argument("--json")
    args = ap.parse_args()
    docs = []
    sides = []
    for path in args.files:
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            print("profiler_compare: cannot read {}: {}".format(path, e), file=sys.stderr)
            return 2
        if is_side(doc):
            sides.append((path, doc))
            continue
        if doc.get("tool") not in ("torchlean", "torch") or "blocks" not in doc:
            print("profiler_compare: {} is neither an overhead measurement nor a summary of "
                  "device work".format(path), file=sys.stderr)
            return 2
        docs.append((path, doc))
    try:
        merged = merge(docs)
    except ValueError as e:
        print("profiler_compare: {}".format(e), file=sys.stderr)
        return 2
    docs = [(paths, doc) + mode_stats(doc) for paths, doc in merged]
    sections = [mode_table(doc, stats) for _, doc, stats, _ in docs]
    leans = [(p, d) for p, d in sides if d["schema"] == "torchlean-profiler-summary-1"]
    twins = [(p, d) for p, d in sides if d["schema"] == "torchlean-profiler-twin-1"]
    if sides and not (leans and twins):
        print("profiler_compare: a device-work comparison needs a TorchLean summary and a "
              "twin's summary", file=sys.stderr)
        return 2
    sections += [device_tables(lp, ld, tp, td) for lp, ld in leans for tp, td in twins]
    for _, ldoc, lean, lrow in docs:
        for _, tdoc, torch, _ in docs:
            if (ldoc["tool"], tdoc["tool"]) == ("torchlean", "torch") and \
                    ldoc["device"] == tdoc["device"]:
                sections.append(pair_table(lean, lrow, ldoc, torch, tdoc))
    text = "\n\n".join(sections) + "\n"
    print(text, end="")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(text)
    if args.json:
        def plain(f):
            return dict(f, phases={k[1]: v for k, v in f["phases"].items()},
                        nodes={" ".join(k): v for k, v in f["nodes"].items()})
        out = [{"files": p, "label": label(d), "modes": s} for p, d, s, _ in docs]
        out += [{"device_work": {"files": [lp, tp], "torchlean": plain(figures(ld)),
                                 "torch": plain(figures(td))}}
                for lp, ld in leans for tp, td in twins]
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
