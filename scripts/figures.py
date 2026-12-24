#!/usr/bin/env python3
"""Draw the plots of the site and the docs, and the tables of times of the performance page, from
`home_page/assets/data/bench.json`.

  figures.py                                  draw every plot and write the tables of times
  figures.py --check                          exit with status 1 if a file differs, writing nothing
  figures.py --import-apps OUT COMMIT         first save the times of a `scripts/bench/apps.py run`
  figures.py --import-steps OUT COMMIT        first save the steps of a `scripts/bench/steps.py run`
  figures.py --import-ops FILE COMMIT         first save the output of `scripts/docs/op_coverage.lean`
  figures.py --import-coverage FILE COMMIT    first save the output of `scripts/docs/import_coverage.py`

The data file holds one row per measurement: its kind (`program`, `training`, `sum` or
`certificate`), its name and size, the framework, the device, the time, and the commit, date and
command it was measured with. The kinds `operator` and `import` are the counts of the op table and
of the importers. An import replaces the rows that it has again and leaves the others. The file
holds the times of one processor and one GPU, which it names, and a run on another is refused,
unless `--machine` says that this run's machine takes its place: then every row of the old one is
deleted. The depths of the sum orders are computed here from their definitions, and the counts of
trusted declarations are read from `docs/TRUST_BOUNDARIES.md`.

The plots at scale (the size `huge` of the programs and the cases `SCALE` of the training steps) and
their place on the performance page exist once the file has such rows.

Needs matplotlib. The SVGs keep their text as text and carry no date, so equal data gives equal
files.
"""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "home_page/assets/data/bench.json"
SITE = "home_page/assets/media/figures"
DOCS = "docs/figures"

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, LIGHT = "#0d366b", "#86b6ef"
SIZES = ("small", "medium", "large", "huge")

# Every framework with its name, color and mark, the same in every plot.
FRAMEWORKS = {
    "torchlean": ("TorchLean", BLUE, "o", 10), "torch": ("PyTorch", ORANGE, "o", 8),
    "torch-compile": ("torch.compile", AQUA, "D", 7), "jax": ("JAX", "#eda100", "s", 7.5),
    "tensorflow": ("TensorFlow", "#e87ba4", "^", 8.5), "numpy": ("NumPy, SciPy", "#008300", "v", 8.5),
    "cupy": ("CuPy", "#6250d6", "P", 9), "networkx": ("NetworkX", "#e34948", "X", 9),
}

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "torchlean", "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 11,
    "axes.edgecolor": BASELINE, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": BASELINE, "ytick.color": BASELINE, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "xtick.labelsize": 10, "ytick.labelsize": 11,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 9,
    "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.5, "legend.frameon": False,
    "legend.fontsize": 10, "legend.labelcolor": INK2,
})

PROGRAMS = {
    "sort": "Sort", "nbody": "N-body step", "fft": "Real FFT", "gemm": "Matrix product",
    "bmm": "Batched product", "montecarlo": "Monte Carlo", "heat": "Heat equation",
    "blur": "Gaussian blur", "pagerank": "PageRank", "scan": "Running sum", "solve": "Dense solve",
}

# The training steps of `scripts/bench/steps.py`, those of the first plot and those at scale.
TRAINING = {
    "mlp": "MLP on MNIST", "lenet5": "LeNet-5 on MNIST", "charcnn": "Character CNN on AG News",
    "gat": "GAT on Cora", "gcn": "GCN on Cora", "gpt-small": "GPT, 2 blocks of width 128",
    "gpt-medium": "GPT, 4 blocks of width 256", "vit": "ViT, 2 blocks of width 128",
    "cnn": "CNN, 3 convolutions", "gru": "GRU, width 128, 32 steps",
    "encoder": "Encoder, 4 blocks of width 256", "resnet20": "ResNet-20",
}
SCALE = {
    "resnet50": "ResNet-50, batch 64", "resnet50-256": "ResNet-50, batch 256",
    "vit-b16": "ViT-B/16, batch 64", "vit-b16-256": "ViT-B/16, batch 256",
    "gpt2": "GPT-2, batch 8", "gpt2-32": "GPT-2, batch 32", "gpt2-medium": "GPT-2 medium, batch 8",
    "gpt2-large": "GPT-2 large, batch 8",
}


# ---- data ----

def rows(data, kind, **keys):
    return [r for r in data["rows"]
            if r["kind"] == kind and all(r.get(k) == v for k, v in keys.items())]


def times(data, kind, field="ms", **keys):
    """The times of the rows, by name and size."""
    return {(r["name"], r.get("size")): r[field] for r in rows(data, kind, **keys)}


def merge(data, kind, new, *names):
    """Put the rows `new` in the place of those of the same kind with the same values at `names`."""
    key = lambda r: tuple(r.get(k) for k in names)
    merged = {key(r): r for r in rows(data, kind)}
    merged.update({key(r): r for r in new})
    data["rows"] = list(merged.values()) + [r for r in data["rows"] if r["kind"] != kind]
    return len(new)


def records(out, pattern):
    for path in sorted(Path(out).glob(pattern)):
        for line in path.read_text().splitlines():
            yield json.loads(line)


def admit(data, found, machine):
    """Refuse the records `found` of an import if they are of two processors or two GPUs, or of
    another one than the file's, unless `machine` says that it takes the old one's place: then the
    old one's rows are deleted."""
    for side in ("cpu", "gpu"):
        names = {r.get("hardware") for r in found if (r["device"] == "cuda") == (side == "gpu")}
        named = data["about"][side]
        if len(names) > 1:
            sys.exit(f"one run on several machines: {', '.join(map(str, names))}")
        if names <= {named.split(",")[0]}:
            continue
        hardware = names.pop()
        if not machine:
            sys.exit(f"measured on {hardware}, and the data file holds the times of {named}: "
                     "--machine replaces them")
        data["about"][side] = hardware + (", 8 cores, 8 threads" if side == "cpu" else "")
        data["rows"] = [r for r in data["rows"] if r["kind"] not in ("program", "training", "sum")
                        or (r["device"] == "cuda") != (side == "gpu")]


def note_version(data, record):
    if record["framework"] in FRAMEWORKS and isinstance(record.get("version"), str):
        data["about"]["versions"][record["framework"]] = record["version"]


def import_apps(data, out, commit, machine):
    """Save the program rows that the `apps.py` run at `out` measured."""
    new = []
    found = [r for r in records(out, "results-[cg]pu.jsonl")
             if r.get("times_ns") and not r.get("note", "").startswith("gap")]
    admit(data, found, machine)
    for r in found:
        note_version(data, r)
        framework = r["framework"]
        if framework == "torchlean" and r["device"] == "cuda":
            framework = "torchlean-eager"
        new.append({
            "kind": "program", "name": r["workload"], "size": r["size"],
            "framework": framework.removesuffix("-replay"), "device": r["device"],
            "ms": float(f"{statistics.median(r['times_ns']) / 1e6:.4g}"),
            "runs": len(r["times_ns"]), "commit": commit, "date": r["utc"][:10],
            "command": r["command"]})
    return merge(data, "program", new, "name", "size", "framework", "device")


def import_steps(data, out, commit, machine):
    """Save the training rows that the `steps.py` run at `out` measured: the median over the rounds
    of each one's median step, and the largest peak of memory. A case that failed in every round
    keeps its error."""
    runs = {}
    every = list(records(out, "results-steps.jsonl"))
    admit(data, every, machine)
    for r in every:
        note_version(data, r)
        runs.setdefault((r["case"], r["framework"]), []).append(r)
    new = []
    for (case, framework), found in runs.items():
        steps = [statistics.median(r["stepNs"]) / 1e6 if r.get("stepNs") else r["step_ms_median"]
                 for r in found if r.get("stepNs") or r.get("step_ms_median")]
        row = {"kind": "training", "name": case, "framework": framework, "device": "cuda"}
        if steps:
            row.update(ms=float(f"{statistics.median(steps):.4g}"), runs=len(steps))
            peaks = [r["peakBytes"] for r in found if r.get("peakBytes")]
            if peaks:
                row["peak_gib"] = float(f"{max(peaks) / 2 ** 30:.4g}")
        else:
            row["error"] = found[-1].get("error", "no step")[-200:]
        new.append(dict(row, commit=commit, date=found[-1]["utc"][:10], command=found[-1]["command"]))
    return merge(data, "training", new, "name", "framework")


def import_ops(data, path, commit, _):
    """Save the rows of the op table, and the families in the table's order."""
    table = json.loads(Path(path).read_text())
    data["about"]["families"] = table["kinds"]
    data["rows"] = [r for r in data["rows"] if r["kind"] != "operator"]
    return merge(data, "operator", [
        {"kind": "operator", "name": r["tag"], "family": r["kind"], "forms": r["forms"],
         "routes": r["routes"], "commit": commit}
        for r in table["rows"]], "name")


def import_coverage(data, path, commit, _):
    r = json.loads(Path(path).read_text())
    return merge(data, "import", [dict({"kind": "import", "name": r.pop("source")}, **r,
                                       commit=commit)], "name")


def save(data):
    lines = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in data["rows"])
    about = json.dumps(data["about"], ensure_ascii=False, indent=1).replace("\n", "\n ")
    DATA.write_text(f'{{\n "about": {about},\n "rows": [\n{lines}\n ]\n}}\n')


# ---- drawing ----

def times_label(x, _=None):
    return f"{x:g}×"


def plain(x, _=None):
    return f"{x:,.10g}"


def log_axis(axis, ticks, label=plain):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(label))


def digits(x, count):
    """`x` with `count` significant digits, trailing zeros kept."""
    return f"{x:,.{max(0, count - 1 - math.floor(math.log10(x)))}f}"


def ratio_label(x):
    return f"{digits(x, 2 if x < 100 else 3)}×"


LOOPS = {"marker": "o", "color": SURFACE, "markeredgecolor": BLUE, "markeredgewidth": 2,
         "markersize": 7.5}


def legend(fig, names, y, shown=None):
    """The frameworks `names` under the plot, in two rows if there are more than six, where `loops`
    are TorchLean's Lean loops."""
    columns = len(names) if len(names) <= 6 else -(-len(names) // 2)
    names = [n for k in range(columns) for n in names[k::columns]]  # a legend fills by columns
    shown = {"loops": "TorchLean, Lean loops"} | (shown or {})
    handles = [plt.Line2D([], [], linestyle="", **LOOPS) if n == "loops" else
               plt.Line2D([], [], marker=FRAMEWORKS[n][2], linestyle="", color=FRAMEWORKS[n][1],
                          markersize=FRAMEWORKS[n][3]) for n in names]
    fig.legend(handles, [shown.get(n) or FRAMEWORKS[n][0] for n in names], loc="lower center",
               ncols=columns, bbox_to_anchor=(0.5, y), handletextpad=0.1, columnspacing=1.3)


def ratio_axis(ax, count, low, high):
    """A log axis of times over PyTorch's, whose own line is at 1, with `count` rows."""
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    steps = (1, 2, 5) if high / low < 150 else (1,)
    log_axis(ax.xaxis, [t for t in (a * 10.0 ** k for k in range(-4, 5) for a in steps)
                        if low <= t <= high], times_label)
    ax.grid(axis="x")
    for y in range(0, count, 2):
        ax.axhspan(y - 0.5, y + 0.5, color="#f3f2ee", zorder=0)
    ax.axvline(1, color=ORANGE, linewidth=1.6, zorder=1)
    ax.text(1, -0.75, "PyTorch", ha="center", va="bottom", fontsize=9.5, color=INK2)
    ax.set_ylim(count - 0.4, -0.7)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def ratio_marks(ax, y, ratios, tracks):
    """The marks of one row, each framework on its own track, so that equal times stay apart."""
    for k, f in enumerate(tracks):
        if f in ratios:
            at = y + 0.68 * ((k + 0.5) / len(tracks) - 0.5)
            style = LOOPS if f == "loops" else dict(
                zip(("color", "marker", "markersize"), FRAMEWORKS[f][1:]))
            style = style | {"markersize": 0.85 * style["markersize"], "markeredgewidth":
                             1.8 if f == "loops" else 0.8}
            ax.plot(ratios[f], at, linestyle="", zorder=3 + len(tracks) - k, **style)


def program_times(data, size=None):
    """The times of the programs in milliseconds by framework, name and size, on the GPU and on the
    CPU, where `loops` and `torchlean` are TorchLean on its Lean loops and on LibTorch, and the
    times of PyTorch and of TorchLean on LibTorch are the faster of eight threads and one."""
    at = lambda f, d: {k: ms for k, ms in times(data, "program", framework=f, device=d).items()
                       if size in (None, k[1])}
    gpu = {f: at(f, "cuda") for f in FRAMEWORKS}
    cpu = {f: at(f, "libtorch" if f == "torchlean" else "cpu") for f in FRAMEWORKS}
    for f, device in (("torch", "cpu"), ("torchlean", "libtorch")):
        single = at(f + "1", device)
        cpu[f] = {k: min(ms, single.get(k, ms)) for k, ms in cpu[f].items()}
    return gpu, cpu | {"loops": at("torchlean", "cpu")}


def programs(data, size="large"):
    """The time of each program divided by PyTorch's at one size, one panel per device, one mark per
    framework."""
    gpu, cpu = program_times(data, size)
    ours = lambda n: gpu["torchlean"].get((n, size), math.inf) / gpu["torch"].get((n, size), 1)
    names = sorted((n for n in PROGRAMS if (n, size) in gpu["torch"] or (n, size) in cpu["torch"]),
                   key=ours)
    card = re.split("[ -]", data["about"]["gpu"].removeprefix("NVIDIA "))[0]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 0.5 * len(names) + 1.9), sharey=True)
    for ax, title, found, columns in (
            (axes[0], f"GPU, one {card}", gpu, {"torchlean": "TorchLean"}),
            (axes[1], "CPU, 8 cores", cpu, {"torchlean": "On\nLibTorch", "loops": "Lean\nloops"})):
        ratios = {f: {n: ms[(n, size)] / found["torch"][(n, size)] for n in names
                      if (n, size) in ms and (n, size) in found["torch"]}
                  for f, ms in found.items()}
        every = [v for by in ratios.values() for v in by.values()] or [1]
        low, high = min(0.5, *every) / 1.35, max(2, *every) * 1.35
        ratio_axis(ax, len(names), low, high)
        tracks = [f for f in ("torchlean", "loops", *FRAMEWORKS) if f != "torch" and found.get(f)]
        tracks = list(dict.fromkeys(tracks))
        for y, name in enumerate(names):
            ratio_marks(ax, y, {f: ratios[f][name] for f in tracks if name in ratios[f]}, tracks)
            for k, f in enumerate(columns):
                text = ratio_label(ratios[f][name]) if name in ratios[f] else "–"
                ax.text(1.2 + 0.24 * k, y, text, ha="right",
                        va="center", fontsize=10, transform=ax.get_yaxis_transform(),
                        color=INK if name in ratios[f] else MUTED)
        for k, head in enumerate(columns.values()):
            ax.text(1.2 + 0.24 * k, -0.75, head, ha="right",
                    va="bottom", fontsize=9.5, fontweight="bold",
                    transform=ax.get_yaxis_transform())
        ax.set_title(title, pad=22)
    axes[0].set_yticks(range(len(names)), [PROGRAMS[n] for n in names])
    fig.supxlabel("Time divided by PyTorch's (log scale, left of the line is faster)",
                  fontsize=11, color=INK2, y=0.09)
    present = [f for f in FRAMEWORKS if gpu[f] or cpu[f]]
    legend(fig, present[:1] + ["loops"] * bool(cpu["loops"]) + present[1:], -0.005)
    fig.subplots_adjust(left=0.125, right=0.835, top=0.89, bottom=0.18, wspace=0.33)
    return fig


def training(data, cases=TRAINING):
    """The time of a training step divided by PyTorch's in eager mode, one mark per framework, with
    the times written out, and at scale the peaks of memory."""
    found = {f: {r["name"]: r for r in rows(data, "training", framework=f)} for f in FRAMEWORKS}
    found = {f: by for f, by in found.items() if any(n in cases for n in by)}
    ratio = lambda f, n: found[f][n]["ms"] / found["torch"][n]["ms"]
    has = lambda f, n: "ms" in found.get(f, {}).get(n, {})
    names = [n for n in cases if has("torch", n)]
    names.sort(key=lambda n: ratio("torchlean", n) if has("torchlean", n) else math.inf)
    memory = cases is SCALE
    # In inches: the plot starts at 2.3 and is `across` wide, and the columns are 0.8 apart.
    width, height, across = 13.2 if memory else 10.4, 0.44 * len(names) + 1.8, 3.7 if memory else 4.6
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=2.3 / width, right=(2.3 + across) / width, top=1 - 0.65 / height,
                        bottom=0.95 / height)
    every = [ratio(f, n) for f in found for n in names if has(f, n)]
    ratio_axis(ax, len(names), min(0.45, *every) / 1.15, max(2, *every) * 1.15)
    columns = [(f, "ms", 1 + 0.8 * (k + 1) / across) for k, f in enumerate(found)]
    if memory:
        columns += [(f, "peak_gib", 1 + (0.8 * (len(found) + k + 1) + 0.3) / across)
                    for k, f in enumerate(found)]
    for y, name in enumerate(names):
        ratio_marks(ax, y, {f: ratio(f, name) for f in found if has(f, name)},
                    [f for f in found if f != "torch"])
        for f, field, x in columns:
            value = found[f].get(name, {}).get(field)
            ax.text(x, y, digits(value, 3) if value else "–", va="center", ha="right", fontsize=10,
                    transform=ax.get_yaxis_transform(),
                    color=(INK if f == "torchlean" else INK2) if value else MUTED)
    for f, field, x in columns:
        ax.text(x, -0.75, FRAMEWORKS[f][0].replace("torch.compile", "compiled"), va="bottom",
                ha="right", fontsize=9.5, fontweight="bold", transform=ax.get_yaxis_transform())
    for k, head in enumerate(("milliseconds a step", "peak memory, GiB") if memory else
                             ("milliseconds a step",)):
        ax.text(columns[k * len(found)][2] - 0.65 / across, -1.35, head, va="bottom", ha="left",
                fontsize=9.5, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(names)), [cases[n] for n in names])
    ax.set_xlabel("Step time divided by PyTorch eager's (log scale, left of the line is faster)")
    legend(fig, list(found), -0.005, {"torch": "PyTorch, eager", "torch-compile": "PyTorch, torch.compile"})
    return fig


def kernels(data):
    """Running sum, sort and PageRank on the GPU against the number of entries."""
    panels = [("scan", "Running sum", "entries", 5), ("sort", "Sort", "entries", 5),
              ("pagerank", "PageRank", "nodes", 4)]
    gpu, _ = program_times(data)
    present = [f for f in FRAMEWORKS if gpu[f]]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0), sharey=True)
    every = []
    for ax, (name, title, unit, least) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        for z, f in enumerate(reversed(present)):
            _, color, mark, large = FRAMEWORKS[f]
            found = [(10 ** (least + k), gpu[f][(name, s)]) for k, s in enumerate(SIZES)
                     if (name, s) in gpu[f]]
            every += [ms for _, ms in found]
            if found:
                ax.plot(*zip(*found), mark + "-", color=color, linewidth=2 if f == "torchlean" else 1.4,
                        markersize=0.85 * large, zorder=3 + z)
            if found and f == "torchlean":
                (x, ms), others = found[-1], [v[(name, SIZES[len(found) - 1])] for g, v in gpu.items()
                                              if (name, SIZES[len(found) - 1]) in v]
                above = ms >= max(others)
                ax.annotate(f"{digits(ms, 3)} ms", (x, ms), xytext=(0, 9 if above else -9),
                            textcoords="offset points", ha="center", fontsize=10, color=INK2,
                            va="bottom" if above else "top")
        ax.grid(axis="y")
        ax.set_title(title)
        ax.set_xlabel(unit)
        last = max(k for k, s in enumerate(SIZES) if any((name, s) in v for v in gpu.values()))
        counts = [10 ** (least + k) for k in range(last + 1)]
        ax.set_xlim(counts[0] / 1.7, counts[-1] * 2.6)
        log_axis(ax.xaxis, counts, lambda x, _: "10" + "⁴⁵⁶⁷⁸"[round(math.log10(x)) - 4])
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(min(every) / 1.5, max(every) * 2)
    log_axis(axes[0].yaxis, [t for t in (0.1, 1, 10, 100) if t < max(every) * 2])
    axes[0].set_ylabel("milliseconds (log scale)")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    legend(fig, present, -0.005)
    return fig


ROUTES = ((("lean",), "Lean loops (CPU)"),
          (("libtorch.cuda", "libtorch.libtorch"), "LibTorch (GPU and CPU)"),
          (("generated.cuda", "generated.libtorch"), "Generated kernels (GPU and CPU)"))
EVIDENCE = (("sharedDefinition", "runs the definition itself", DARK),
            ("testSuite", "tested against the definition", BLUE),
            ("trustedBoundary", "trusted, with its contract stated", LIGHT))


def operators(data):
    """How many operators of the op table each route runs, by family and evidence. An operator whose
    forms differ in evidence counts under the weakest, and one that the route doesn't run in all of
    its forms is hatched. `custom` is left out: it stands for the operators that a user declares."""
    table = [r for r in rows(data, "operator") if r["family"] != "custom"]
    order = [e for e, _, _ in EVIDENCE]
    families = [f for f in data["about"]["families"] if any(r["family"] == f for r in table)]
    size = lambda f: sum(r["family"] == f for r in table)
    families.sort(key=size, reverse=True)
    most = max(map(size, families))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 0.33 * (len(families) + 1) + 1.8), sharey=True)
    for ax, (routes, title) in zip(axes, ROUTES):
        states = {}
        for r in table:
            found = [r["routes"].get(route) for route in routes]
            if any(f != found[0] for f in found):
                sys.exit(f"{r['name']}: the routes {routes} differ, and the plot has one bar for them")
            if found[0]:
                states[r["name"]] = (max(found[0]["evidence"], key=order.index),
                                     found[0]["forms"] < r["forms"])
        for y, family in enumerate(families):
            ax.barh(y, size(family), height=0.62, color="#eeede8", zorder=1)
            start = 0
            for evidence, _, color in EVIDENCE:
                for partial in (False, True):
                    count = sum(r["family"] == family and states.get(r["name"]) == (evidence, partial)
                                for r in table)
                    if count:
                        ax.barh(y, count, left=start, height=0.62, color=color, zorder=2,
                                edgecolor=SURFACE, linewidth=1, hatch="////" if partial else None)
                    start += count
            ax.annotate(f"{start}" if start == size(family) else f"{start} of {size(family)}",
                        (size(family), y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9.5, color=INK if start else MUTED)
        some = sum(partial for _, partial in states.values())
        ax.set_title(title, pad=36)
        ax.text(0, -0.75, f"{len(states)} of {len(table)} operators"
                + (f",\n{some} of them in some forms only" if some else "\n"),
                fontsize=9.5, color=INK2, va="bottom", linespacing=1.3)
        ax.set_xlim(0, most * 1.32)
        ax.xaxis.set_visible(False)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(families)), [FAMILIES.get(f, f.capitalize()) for f in families])
    axes[0].set_ylim(len(families) - 0.5, -0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in EVIDENCE] + \
        [plt.Rectangle((0, 0), 1, 1, facecolor=MUTED, edgecolor=SURFACE, hatch="////"),
         plt.Rectangle((0, 0), 1, 1, color="#eeede8")]
    fig.legend(handles, [t for _, t, _ in EVIDENCE] + ["in some forms only", "not on this route"],
               loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.005), columnspacing=1.5)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.86, bottom=0.095, wspace=0.06)
    return fig


FAMILIES = {"matmul": "Matrix product", "conv": "Convolution", "norm": "Normalization",
            "reduce": "Reduction", "scan": "Running reduction", "fft": "Fourier transform",
            "random": "Random draws", "movement": "Data movement", "select": "Sort and select",
            "function": "Math functions", "cast": "Conversion"}
SOURCES = {"aten": ("PyTorch", "core ATen operators"), "jax": ("JAX", "primitives"),
           "stablehlo": ("StableHLO", "operations"), "onnx": ("ONNX", "operators")}


def importers(data):
    """How many operators of each source the importers take, as shares of the source's own list."""
    found = {r["name"]: r for r in rows(data, "import")}
    fig, ax = plt.subplots(figsize=(9.6, 2.9))
    for y, (name, (source, unit)) in enumerate(SOURCES.items()):
        r = found[name]
        version = r["version"].split("+")[0]
        ax.text(-0.015, y - 0.02, source, ha="right", va="bottom", fontsize=12, fontweight="bold")
        ax.text(-0.015, y + 0.04, f"{unit}, " + ("jaxlib " if name == "stablehlo" else "") + version,
                ha="right", va="top", fontsize=9, color=INK2)
        start = 0
        rest = r["total"] - r["taken"] - r["between"]
        for count, color, ink in ((r["taken"], BLUE, "#ffffff"), (r["between"], "#b9b7ae", INK),
                                  (rest, "#e1e0d9", INK)):
            share = count / r["total"]
            if count:
                ax.barh(y, share, left=start, height=0.56, color=color, edgecolor=SURFACE, linewidth=2)
                text = f"{count} of {r['total']}" if color == BLUE else str(count)
                ax.text(start + (0.012 if color == BLUE else share / 2), y, text, va="center",
                        ha="left" if color == BLUE else "center", fontsize=11, color=ink)
            start += share
    ax.set_xlim(0, 1)
    ax.set_ylim(len(SOURCES) - 0.6, -0.5)
    ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, "#b9b7ae", "#e1e0d9")]
    fig.legend(handles, ["imported", "communicate between devices, refused by name",
                         "others, refused by name"], loc="lower center", ncols=3,
               bbox_to_anchor=(0.6, 0.0))
    fig.subplots_adjust(left=0.27, right=0.995, top=0.99, bottom=0.12)
    return fig


def clog2(n):
    return (n - 1).bit_length() if n > 1 else 0


def grid_depth(m, w=256, c=65535):
    """`Tensor.ReduceOrder.gridPruneDepth`: the depth of the CUDA tree over `m` entries."""
    if m == 0:
        return 0
    blocks = min(-(-m // w), c)
    stride = w * blocks
    return -(-m // stride) - 1 + clog2(min(m, w)) + (0 if blocks <= 1 else grid_depth(blocks, w, c))


def depth(_):
    """The depth that the error bound of a sum charges, against the number of entries."""
    counts = sorted({round(2 ** (k / 4)) for k in range(4, 121)})
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(counts, [n - 1 for n in counts], color=ORANGE)
    ax.plot(counts, [clog2(n) for n in counts], color=AQUA, linewidth=5, solid_capstyle="round")
    ax.plot(counts, [grid_depth(n) for n in counts], color=BLUE)
    marked = 4099
    for value, color, text, shift in ((marked - 1, ORANGE, f"{marked - 1:,}", (-8, 6)),
                                      (grid_depth(marked), BLUE, str(grid_depth(marked)), (0, 10))):
        ax.plot(marked, value, "o", color=color, zorder=4)
        ax.annotate(text, (marked, value), xytext=shift, textcoords="offset points",
                    ha="right" if shift[0] else "center", fontsize=11, fontweight="bold")
    last = counts[-1]
    for value, text in ((last - 1, "Left fold"), (grid_depth(last), "CUDA tree"),
                        (clog2(last), "Pairwise")):
        ax.annotate(text, (last, value), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=11, annotation_clip=False)
    ax.grid(axis="y")
    ax.set_xlim(2, last)
    ax.set_ylim(1, 2e9)
    exponent = lambda x, _: {0: "1", 1: "10"}.get(round(math.log10(x)), "10" + str(
        round(math.log10(x))).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")))
    log_axis(ax.xaxis, [10 ** k for k in range(1, 10)], exponent)
    log_axis(ax.yaxis, [10 ** k for k in range(0, 10, 3)], exponent)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("entries of the sum")
    ax.set_ylabel("depth in the error bound")
    fig.tight_layout()
    return fig


def certificates(data):
    """The time to check each certificate, over the reals and in binary32, and the time in which
    α,β-CROWN proved the property."""
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    ax.set_xscale("log")
    ax.set_yscale("log")
    real = {r["name"]: r for r in rows(data, "certificate", arithmetic="real")}
    narrow = {r["name"]: r for r in rows(data, "certificate", arithmetic="float32")}
    proved = {r["name"]: r for r in rows(data, "certificate", arithmetic="search")}
    for name, r in real.items():
        ends = [found[name]["s"] for found in (real, narrow, proved) if name in found]
        ax.plot([r["unknowns"]] * 2, [min(ends), max(ends)], color=BASELINE, linewidth=1.5)
    for found, color, mark, label in (
            (real, BLUE, "o", "TorchLean checks it over the reals"),
            (narrow, ORANGE, "o", "TorchLean checks it in binary32"),
            (proved, AQUA, "D", "α,β-CROWN proves the property, on an A100")):
        ax.plot([real[n]["unknowns"] for n in found], [r["s"] for r in found.values()], mark,
                color=color, markersize=9 if mark == "o" else 6.5, label=label, zorder=3)
    for name, text, shift, align in (
            ("cifar100_tinyimagenet_resnet", "CIFAR-100 ResNet", (0, 11), "center"),
            ("reach_prob_density/robot", "robot, 79,111 regions", (10, 0), "left"),
            ("nn4sys", "learned index, 1,200 regions", (10, 3), "left"),
            ("acasxu", "ACAS Xu", (-9, 0), "right"),
            ("rl_benchmarks", "cart-pole", (9, -3), "left"),
            ("collins_rul_cnn", "remaining useful life CNN", (9, -3), "left")):
        top = max(real[name]["s"], narrow[name]["s"])
        at = top if align == "center" or shift[1] >= 0 else min(real[name]["s"], narrow[name]["s"])
        ax.annotate(text, (real[name]["unknowns"], at), xytext=shift, textcoords="offset points",
                    ha=align, va="bottom" if align == "center" else "center", fontsize=10,
                    color=INK2)
    ax.grid(axis="y")
    ax.set_xlim(150, 700000)
    ax.set_ylim(0.012, 600)
    log_axis(ax.xaxis, [1e3, 1e4, 1e5])
    log_axis(ax.yaxis, [0.1, 1, 10, 100])
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("unknowns of the network's system (log scale)")
    ax.set_ylabel("seconds (log scale)")
    ax.legend(loc="lower right", handletextpad=0.2)
    fig.tight_layout()
    return fig


TRUST = {
    "device": "Our CUDA and HIP kernels", "runtime": "Buffers, tasks and the runtime",
    "transfer": "Copies between memories", "host": "C loops on the CPU",
    "system": "The operating system", "replay": "Recorded device calls",
    "generated": "Kernels generated from Lean", "evaluator": "Lean's evaluator in a command",
}


def trust(_):
    """The number of declarations that Lean does not check, by reason."""
    text = (ROOT / "docs/TRUST_BOUNDARIES.md").read_text()
    counts = {k: int(n) for k, n in re.findall(r"^### `(\w+)` \((\d+)\)$", text, re.M)}
    names = sorted(counts, key=counts.get, reverse=True)
    fig, ax = plt.subplots(figsize=(8.4, 0.38 * len(names) + 0.5))
    ax.barh(range(len(names)), [counts[n] for n in names], height=0.6, color=BLUE)
    for y, name in enumerate(names):
        ax.annotate(str(counts[name]), (counts[name], y), xytext=(6, 0), va="center",
                    textcoords="offset points", fontsize=11)
    ax.set_yticks(range(len(names)), [f"{TRUST.get(n, n)}  ({n})" for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    return fig


PAGE = "home_page/performance/index.md"
NOTE = "(scripts/figures.py writes this part)"


def between(page, name, text):
    """`page` with `text` between the comments that name the part `name`."""
    start, end = f"<!-- {name}:start {NOTE} -->", f"<!-- {name}:end -->"
    head, rest = page.split(start)
    return head + start + "\n" + (f"\n{text}\n\n" if text else "") + end + rest.split(end)[1]


def table(found, names, sizes):
    """The times of `found` in milliseconds, sizes separated by slashes, one column for every
    framework with a time."""
    found = {head: ms for head, ms in found.items() if ms}
    lines = ["| Program | " + " | ".join(found) + " |", "| --- |" + " ---: |" * len(found)]
    for name in names:
        cells = [" / ".join(digits(ms[(name, s)], 3) if (name, s) in ms else "–" for s in sizes)
                 if any((name, s) in ms for s in sizes) else "–" for ms in found.values()]
        lines.append(f"| {PROGRAMS[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


UNMEASURED = """GPT-2, ViT-B/16 and ResNet-50 at their published sizes aren't in the plot yet, and neither are the
programs one size up. [`scripts/bench/scale`](https://github.com/lean-dojo/TorchLean/tree/main/scripts/bench/scale)
has the commands that time them in every framework and add them to this page."""


def figure(number, name, alt, caption):
    return (f'<figure class="media-slab">\n  <img src="{{{{ \'/assets/media/figures/{name}\' | '
            f'relative_url }}}}" alt="{alt}" loading="lazy"/>\n  <figcaption>Figure {number}. '
            f'{caption}</figcaption>\n</figure>')


def page(data):
    """The performance page with its tables of times and, once there are such rows, its plots at
    scale."""
    text = (ROOT / PAGE).read_text()
    gpu, cpu = program_times(data)
    sizes = [s for s in SIZES if rows(data, "program", size=s)]
    label = lambda f: FRAMEWORKS[f][0]
    tables = []
    for title, found in (("On the GPU", {label(f): ms for f, ms in gpu.items()}),
                         ("On the CPU", {"Lean loops": cpu["loops"], "TorchLean, LibTorch": cpu["torchlean"],
                                         **{label(f): ms for f, ms in cpu.items()
                                            if f not in ("loops", "torchlean", "networkx")}})):
        tables.append(f"**{title}**\n\n" + table(found, PROGRAMS, sizes))
    if cpu["networkx"]:
        tables.append("NetworkX takes " + " / ".join(
            digits(cpu["networkx"][("pagerank", s)], 3) if ("pagerank", s) in cpu["networkx"] else "–"
            for s in sizes) + " on PageRank.")
    text = between(text, "programs", "\n\n".join(tables))
    number = len(re.findall(r"<figcaption>Figure ", text.split("<!-- scale:start")[0]))
    parts = []
    if at_scale(data, "training"):
        parts.append(figure(number + 1, "training-scale.svg", "Step time over PyTorch eager's, and "
                            "peak memory, of each model in TorchLean, PyTorch and JAX.",
                            "Training steps of models at their published sizes, with "
                            "the peak of the GPU's memory."))
    if at_scale(data, "program"):
        parts.append(figure(number + 1 + len(parts), "programs-scale.svg", "Time of each program over "
                            "PyTorch's at its largest size, on the GPU and on the CPU.",
                            "The programs one size up."))
    return between(text, "scale", "\n\n".join(parts) or UNMEASURED)


def baseline(data, cases):
    """PyTorch's times of the training steps `cases`, which the plot divides by."""
    return [r for r in rows(data, "training", framework="torch") if r["name"] in cases and "ms" in r]


def at_scale(data, kind):
    return (rows(data, "program", size="huge", framework="torch") if kind == "program" else
            baseline(data, SCALE))


PLOTS = {
    f"{SITE}/programs.svg": programs,
    f"{SITE}/training.svg": training,
    f"{SITE}/kernels-scan-sort.svg": kernels,
    f"{SITE}/certificate-times.svg": certificates,
    f"{SITE}/operators.svg": operators,
    f"{SITE}/importers.svg": importers,
    f"{DOCS}/sum-depth.svg": depth,
    f"{DOCS}/trust-ledger.svg": trust,
}
AT_SCALE = {
    f"{SITE}/programs-scale.svg": ("program", lambda data: programs(data, "huge")),
    f"{SITE}/training-scale.svg": ("training", lambda data: training(data, SCALE)),
}
IMPORTS = {"apps": import_apps, "steps": import_steps, "ops": import_ops, "coverage": import_coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    for name in IMPORTS:
        parser.add_argument(f"--import-{name}", nargs=2, action="append", default=[],
                            metavar=("FROM", "COMMIT"))
    parser.add_argument("--machine", action="store_true",
                        help="this run's processor and GPU replace those of the data file")
    args = parser.parse_args()
    data = json.loads(DATA.read_text())
    for name, load in IMPORTS.items():
        for source, commit in getattr(args, f"import_{name}"):
            print(f"{load(data, source, commit, args.machine)} rows saved from {source}")
            save(data)
    files = {PAGE: page(data)}
    plots = PLOTS | {path: draw for path, (kind, draw) in AT_SCALE.items() if at_scale(data, kind)}
    if not baseline(data, TRAINING):
        print("training.svg is not drawn: the data file has no time of PyTorch to divide by")
        del plots[f"{SITE}/training.svg"]
    for path, draw in plots.items():
        fig = draw(data)
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "figure.svg"
            fig.savefig(out, metadata={"Date": None, "Creator": None})
            files[path] = "\n".join(line.rstrip() for line in out.read_text().splitlines()) + "\n"
        plt.close(fig)
    stale = []
    for path, text in files.items():
        target = ROOT / path
        if not target.exists() or target.read_text() != text:
            stale.append(path)
            if not args.check:
                target.write_text(text)
    for path in stale:
        print(("differs: " if args.check else "wrote ") + path)
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
