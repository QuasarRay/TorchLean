#!/usr/bin/env python3
"""Measure torch.profiler's overhead on the training step that `profile_overhead` measures, or
trace a PyTorch program's device work per step, phase and operator with TorchLean's tracer.

  profiler_torch.py [--device cpu|cuda] [--form per-sample|batched] [--steps N] [--reps N]
                    [--warmup N] [--settle N] [--first-rep N] [--modes a,b,...] [--threads N]
                    [--export] [--out FILE]
  profiler_torch.py trace [--tracer LIB] [--skip N] [--steps N] --out DIR [-- SCRIPT [ARGS...]]

`trace` runs the PyTorch program SCRIPT with ARGS in this process under TorchLean's CUDA tracer,
the library csrc/cupti/tracer.c builds (`--tracer`, default `TORCHLEAN_TRACER`), the same one the
profiler of a TorchLean run loads under `TORCHLEAN_PROFILE_KERNELS=1`. Each `optimizer.step()`
ends a step; the tracer records the steps after the first `--skip` (default 0), `--steps` of them
(default all), and then the program stops. Spans are kept on the host clock of the records:
the step, its phases (`backward` around each `backward()` call, `forward` from the step's start or
the last `backward` to the next one, and `update` around `optimizer.step()`, so that a step of one
pass per sample has a `forward` and a `backward` per sample, as TorchLean's batch step has), one
operator span per outermost torch function the program
calls (a `TorchFunctionMode`), named by the function, and one backward span per autograd node
such a call created, named by the call, on the thread that runs it. The totals of a span of the
program's thread hold the work queued on every thread while it was open, the autograd engine's
included. Each record goes to the
innermost span of its thread around the call that queued it, or of the program's thread when its
thread has none there, as TorchLean's profiler gives them (`TorchLean.Profiler.owners`). It writes
`DIR/twin.json` (schema `torchlean-profiler-twin-1`: rows by kind and name with the counters of
TorchLean's summaries, each step's counters, the kernel table and the records outside every
span), which
`profiler_compare.py` sets beside a TorchLean summary, and prints a short report. Without SCRIPT
it traces the step above on CUDA (`--form`, default per sample), the twin of
`torchlean profile_train --device cuda --kernels`: by default steps 2 to 4, the steps that
command's schedule records.

The step is the quickstart MLP of TorchLean (Linear 2-8, ReLU, Linear 8-1), trained with Adam at
learning rate 0.03 on the mean squared error of the 25 grid samples of `profile_train`. With
`--form per-sample`, the default, a step copies the batch from host memory and runs one forward
and backward pass per sample, accumulating the mean gradient, as TorchLean's batch step does; with
`--form batched` it runs one forward and backward pass over the batch.

Blocks of `--steps` steps run under one mode each (`modes`): without the profiler, or under
`torch.profiler.profile` with the activities and options the mode names. Each repetition runs
every mode once, starting one mode later than the repetition before, after unprofiled warmup steps
and with `--settle` unprofiled steps before every block; `--first-rep N` numbers the repetitions
from `N`, so that repetitions run as separate processes alternating with `profile_overhead`'s
rotate as one run's do. For every block the script keeps the time of each step (the step and
`prof.step()`), the time of the loop (with a final device synchronization on CUDA), the time of
the whole block (starting and stopping the profiler and `key_averages()`, the rows of the table,
included), the profiler's events, how many of them are on the device, and the recorded steps,
and with `--export` the time and bytes of `export_chrome_trace` into a fresh temporary directory,
removed afterwards (not under a schedule, whose captures are handed to `on_trace_ready` during the
steps). On CUDA one step is profiled with
the CUDA activity before anything else (`prime`), and a block with the CUDA activity that records
no device event counts as an issue. It writes the same JSON as `torchlean profile_overhead --out
FILE`, which `profiler_compare.py` reads.

No trace handler for TensorBoard, no server and no compiled code are used: the profiler records in
process and the results stay in memory until the script writes them.
"""

import argparse
import bisect
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerAction, ProfilerActivity, profile, schedule

SCHEDULE = {"wait": 1, "warmup": 1, "active": 3}


def modes(cuda):
    """The modes as (name, description, keyword arguments of `profile`), unprofiled first.

    The CUDA activity (CUPTI's kernel and memcpy records) is offered only on a CUDA device.
    """
    cpu = [ProfilerActivity.CPU]
    both = cpu + [ProfilerActivity.CUDA]
    rows = [
        ("none", "no profiler", None),
        ("cpu", "CPU activity", {"activities": cpu}),
        ("cpu-shapes", "CPU activity, record_shapes", {"activities": cpu, "record_shapes": True}),
        ("cpu-full", "CPU activity, record_shapes, profile_memory, with_flops",
         {"activities": cpu, "record_shapes": True, "profile_memory": True, "with_flops": True}),
    ]
    if cuda:
        rows += [
            ("cuda", "CPU and CUDA activities", {"activities": both}),
            ("cuda-full", "CPU and CUDA activities, record_shapes, profile_memory, with_flops",
             {"activities": both, "record_shapes": True, "profile_memory": True,
              "with_flops": True}),
        ]
    default = both if cuda else cpu
    rows.append(("scheduled",
                 "{} activities, record_shapes, schedule(wait=1, warmup=1, active=3)".format(
                     "CPU and CUDA" if cuda else "CPU"),
                 {"activities": default, "record_shapes": True}))
    return rows


def grid():
    """The 25 inputs and targets of `profile_train`: x = (i / 5 / 2 - 1, i % 5 / 2 - 1)."""
    xs = [[(i // 5) / 2 - 1, (i % 5) / 2 - 1] for i in range(25)]

    def target(x):
        relu = lambda v: max(v, 0.0)
        return [0.8 * relu(x[0] + x[1]) - 0.4 * relu(x[1] - x[0]) + 0.2]

    return (torch.tensor(xs, dtype=torch.float32),
            torch.tensor([target(x) for x in xs], dtype=torch.float32))


def make_step(device, form):
    """The training step: a function of no arguments, with its model and optimizer."""
    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.ReLU(),
                                torch.nn.Linear(8, 1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    xs, ys = grid()
    n = xs.shape[0]

    def per_sample():
        x, y = xs.to(device), ys.to(device)
        opt.zero_grad(set_to_none=True)
        for k in range(n):
            loss = torch.nn.functional.mse_loss(model(x[k]), y[k]) / n
            loss.backward()
        opt.step()

    def batched():
        x, y = xs.to(device), ys.to(device)
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()

    return per_sample if form == "per-sample" else batched


def median(xs):
    """The median of a nonempty list by nearest rank, as `profile_overhead` takes it."""
    s = sorted(xs)
    return s[max(0, (len(s) + 1) // 2 - 1)]


def action_name(a):
    """The name of a schedule's action, as `profile_overhead` writes it."""
    return {ProfilerAction.NONE: "skip", ProfilerAction.WARMUP: "warmup",
            ProfilerAction.RECORD: "record", ProfilerAction.RECORD_AND_SAVE: "save"}[a]


def counts(events):
    """The number of events and the number of them on a CUDA device (kernels, copies)."""
    return len(events), sum(e.device_type == torch.autograd.DeviceType.CUDA for e in events)


def prime(step):
    """Profile one step with the CUDA activity before anything else is profiled.

    The first profiling session of a process decides whether Kineto starts CUPTI: after a session
    with the CPU activity alone, later sessions with the CUDA activity record no CUDA event
    (torch 2.13.0+cu130). Every block with the CUDA activity checks that it recorded some.
    """
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        step()
        torch.cuda.synchronize()


def block(step, mode, rep, steps, export, cuda):
    """Run `step` `steps` times under `mode`, repetition `rep`, and measure the block."""
    name, _, kwargs = mode
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    times = []
    out = {"mode": name, "rep": rep, "issues": 0}
    captures = []

    def loop(prof):
        start = time.monotonic_ns()
        for _ in range(steps):
            before = time.monotonic_ns()
            step()
            if prof is not None:
                prof.step()
            times.append(time.monotonic_ns() - before)
        sync()
        return time.monotonic_ns() - start

    sync()
    start = time.monotonic_ns()
    if kwargs is None:
        out["loop_ns"] = loop(None)
        prof = None
    else:
        kw = dict(kwargs)
        if name == "scheduled":
            sched = schedule(**SCHEDULE)
            kw["schedule"] = sched
            kw["on_trace_ready"] = lambda p: captures.append(
                (len(p.key_averages()), counts(p.events())))
            actions = [action_name(sched(k)) for k in range(steps)]
            out["actions"] = actions
        prof = profile(**kw)
        prof.start()
        out["loop_ns"] = loop(prof)
        prof.stop()
        if name != "scheduled":
            prof.key_averages()
    out["total_ns"] = time.monotonic_ns() - start
    out["step_ns"] = times
    if prof is None:
        out.update(events=0, device_events=0, recorded_steps=0, captures=0)
    elif name == "scheduled":
        out.update(events=sum(e for _, (e, _) in captures),
                   device_events=sum(d for _, (_, d) in captures),
                   recorded_steps=sum(a in ("record", "save") for a in out["actions"]),
                   captures=len(captures))
    else:
        events, device = counts(prof.events())
        out.update(events=events, device_events=device, recorded_steps=steps, captures=1)
        if export:
            d = tempfile.mkdtemp(prefix="profiler-torch-")
            try:
                path = os.path.join(d, "trace.json")
                t = time.monotonic_ns()
                prof.export_chrome_trace(path)
                out["export_ns"] = time.monotonic_ns() - t
                out["export_bytes"] = os.path.getsize(path)
            finally:
                shutil.rmtree(d)
    if kwargs is not None and ProfilerActivity.CUDA in kwargs["activities"] and \
            out["device_events"] == 0:
        out["issues"] += 1
    return out


def main():
    """Parse the flags, measure every selected mode and write the JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--form", choices=["per-sample", "batched"], default="per-sample")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--settle", type=int, default=5)
    ap.add_argument("--first-rep", type=int, default=0,
                    help="the number of the first repetition, which sets its first mode")
    ap.add_argument("--modes", help="modes to run, separated by commas (none always runs)")
    ap.add_argument("--threads", type=int, default=1, help="torch's intra-op threads (at most 8)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not 1 <= args.threads <= 8:
        ap.error("--threads must be between 1 and 8")
    if args.steps < 1 or args.reps < 1 or args.first_rep < 0:
        ap.error("--steps and --reps must be positive and --first-rep not negative")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        ap.error("no CUDA device is visible")
    torch.set_num_threads(args.threads)
    ms = modes(cuda)
    if args.modes:
        names = args.modes.split(",")
        unknown = [n for n in names if n not in {m[0] for m in ms}]
        if unknown:
            ap.error("no mode {}".format(", ".join(unknown)))
        ms = [m for m in ms if m[0] == "none" or m[0] in names]
    step = make_step(torch.device("cuda:0" if cuda else "cpu"), args.form)
    if cuda:
        prime(step)
    for _ in range(args.warmup):
        step()
    blocks = []
    for rep in range(args.first_rep, args.first_rep + args.reps):
        k = rep % len(ms)
        for mode in ms[k:] + ms[:k]:
            for _ in range(args.settle):
                step()
            blocks.append(block(step, mode, rep, args.steps, args.export, cuda))
    base = median(median(b["step_ns"]) for b in blocks
                             if b["mode"] == "none")
    print("mode         median µs   overhead   events/step")
    for name, _, _ in ms:
        bs = [b for b in blocks if b["mode"] == name]
        med = median(median(b["step_ns"]) for b in bs)
        rec = sum(b["recorded_steps"] for b in bs)
        per = "-" if rec == 0 else str(sum(b["events"] for b in bs) // rec)
        print("{:12} {:9.2f}   {:7.1f}%   {}".format(name, med / 1000,
                                                    100 * (med - base) / base, per))
    if args.out:
        doc = {
            "tool": "torch", "torch": torch.__version__, "python": platform.python_version(),
            "target": platform.machine() + "-" + sys.platform,
            "device": args.device, "replay": False, "form": args.form, "threads": args.threads,
            "workload": "quickstart MLP 2-8-1, Adam, {} step of 25 samples".format(args.form),
            "steps": args.steps, "reps": args.reps, "warmup": args.warmup,
            "settle": args.settle, "first_rep": args.first_rep,
            "modes": [{"name": n, "about": a} for n, a, _ in ms],
            "blocks": blocks,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
            f.write("\n")
        print("{} blocks written to {}".format(len(blocks), args.out))


# ## Tracing a PyTorch program (`trace`)

# The counters a record adds, by kind, as `TorchLean.Profiler.Activity.counters` gives them.
COPY_COUNTERS = {"h2d": ("h2d_copies", "h2d_bytes"), "d2h": ("d2h_copies", "d2h_bytes"),
                 "d2d": ("d2d_copies", "d2d_bytes"), "h2h": ("h2h_copies", "h2h_bytes")}


def parse_trace(text):
    """The tracer's name, its dropped records and its records, from the text of
    csrc/cupti/tracer.c: a header line, then twelve tab-separated fields per record."""
    lines = [l for l in text.split("\n") if l]
    head = lines[0].split("\t")
    if len(head) != 3 or head[0] != "#torchlean-trace-1" or not head[2].startswith("dropped="):
        raise ValueError("not a TorchLean trace: {!r}".format(lines[0][:60]))
    records = []
    for number, line in enumerate(lines[1:], 2):
        f = line.split("\t")
        if len(f) != 12 or f[0] not in "KCSYG":
            raise ValueError("line {}: not a record".format(number))
        word = lambda w: "" if w == "-" else w
        records.append({
            "kind": f[0], "device": int(f[1]), "stream": int(f[2]), "start": int(f[3]),
            "stop": int(f[4]), "bytes": int(f[5]), "detail": word(f[6]), "graph": int(f[7]),
            "thread": int(f[8]), "issued": int(f[9]), "family": word(f[10]), "name": word(f[11])})
    return head[1], int(head[2][len("dropped="):]), records


def record_counters(r):
    """The nonzero counters of one record."""
    n = max(0, r["stop"] - r["start"])
    if r["kind"] == "K":
        c = {"kernels": 1, "kernel_ns": n, "graph_kernels": 1 if r["graph"] else 0}
    elif r["kind"] == "C":
        count, size = COPY_COUNTERS.get(r["detail"], COPY_COUNTERS["d2d"])
        c = {count: 1, size: r["bytes"], "copy_ns": n}
    elif r["kind"] == "S":
        c = {"memsets": 1, "memset_bytes": r["bytes"]}
    elif r["kind"] == "Y":
        c = {} if r["detail"] == "wait" else {"syncs": 1, "sync_ns": n}
    else:
        c = {"graph_launches": 1}
    return {k: v for k, v in c.items() if v}


def add_into(total, counters):
    """`counters` added into the dictionary `total`."""
    for k, v in counters.items():
        total[k] = total.get(k, 0) + v


class Spans:
    """The host spans of a traced program: (thread, start, stop, kind, name)."""

    def __init__(self):
        self.spans = []
        self.on = False

    def add(self, thread, start, stop, kind, name):
        if self.on:
            self.spans.append((thread, start, stop, kind, name))


def nest(spans):
    """For each span, the index of the innermost span of its thread that holds it (None for none)
    and its depth."""
    parent = [None] * len(spans)
    depth = [0] * len(spans)
    by_thread = {}
    for i, s in enumerate(spans):
        by_thread.setdefault(s[0], []).append(i)
    for idx in by_thread.values():
        idx.sort(key=lambda i: (spans[i][1], -spans[i][2]))
        stack = []
        for i in idx:
            while stack and spans[stack[-1]][2] <= spans[i][1]:
                stack.pop()
            if stack:
                parent[i] = stack[-1]
            depth[i] = len(stack)
            stack.append(i)
    return parent, depth


def owners(spans, records, main):
    """For each record, the innermost span of its thread open when it was queued, else the
    innermost span of the program's thread `main` open then, else None; as
    `TorchLean.Profiler.owners`."""
    out = [None] * len(records)

    def sweep(thread, pending):
        idx = sorted((i for i, s in enumerate(spans) if s[0] == thread),
                     key=lambda i: (spans[i][1], -spans[i][2]))
        stack, k = [], 0
        for r in sorted(pending, key=lambda r: records[r]["issued"]):
            t = records[r]["issued"]
            while k < len(idx) and spans[idx[k]][1] <= t:
                while stack and spans[stack[-1]][2] <= spans[idx[k]][1]:
                    stack.pop()
                stack.append(idx[k])
                k += 1
            while stack and spans[stack[-1]][2] <= t:
                stack.pop()
            if stack and spans[stack[-1]][1] <= t < spans[stack[-1]][2]:
                out[r] = stack[-1]

    by_thread = {}
    for i, r in enumerate(records):
        by_thread.setdefault(r["thread"], []).append(i)
    for thread, pending in by_thread.items():
        sweep(thread, pending)
    sweep(main, [i for i, r in enumerate(records) if out[i] is None and r["thread"] != main])
    return out


def twin_document(spans, records, tracer, dropped, main):
    """The twin's summary: rows by kind and name with the host times and the counters of their
    spans' own records (self) and of their subtrees (total), the kernel table and the counters of
    the records outside every span."""
    parent, depth = nest(spans)
    own = owners(spans, records, main)
    mine = [dict() for _ in spans]
    outside = {}
    for r, o in zip(records, own):
        add_into(mine[o] if o is not None else outside, record_counters(r))
    total = [dict(m) for m in mine]
    child_ns = [0] * len(spans)
    # Children before parents: the deepest first.
    for i in sorted(range(len(spans)), key=lambda i: -depth[i]):
        p = parent[i]
        if p is not None:
            add_into(total[p], total[i])
            child_ns[p] += spans[i][2] - spans[i][1]
    # A span of the program's thread holds the work queued on any thread while it was open, such
    # as the autograd engine's: its total counts every record given to a span in its interval.
    given = sorted((records[r]["issued"], r) for r, o in enumerate(own) if o is not None)
    times = [t for t, _ in given]
    for i, (thread, start, stop, _, _) in enumerate(spans):
        if thread != main:
            continue
        window = {}
        for _, r in given[bisect.bisect_left(times, start):bisect.bisect_left(times, stop)]:
            add_into(window, record_counters(records[r]))
        total[i] = window
    rows = {}
    for i, (_, start, stop, kind, name) in enumerate(spans):
        row = rows.setdefault((kind, name), {"kind": kind, "name": name, "tags": {}, "calls": 0,
                                             "self_ns": 0, "total_ns": 0})
        row["calls"] += 1
        row["total_ns"] += stop - start
        row["self_ns"] += max(0, stop - start - child_ns[i])
        for k, v in mine[i].items():
            row[k] = row.get(k, 0) + v
        for k, v in total[i].items():
            row["total_" + k] = row.get("total_" + k, 0) + v
    kernels = {}
    for r, o in zip(records, own):
        if r["kind"] != "K":
            continue
        key = (spans[o][3], spans[o][4]) if o is not None else None
        k = kernels.setdefault((key, r["name"]), {"kernel": r["name"], "family": r["family"],
                                                  "calls": 0, "device_ns": 0, "graph_calls": 0})
        if key is None:
            k["outside"] = True
        else:
            k.update(kind=key[0], name=key[1], tags={})
        k["calls"] += 1
        k["device_ns"] += r["stop"] - r["start"]
        k["graph_calls"] += 1 if r["graph"] else 0
    steps = sorted((i for i, sp in enumerate(spans) if sp[3] == "step"), key=lambda i: spans[i][1])
    return {
        "schema": "torchlean-profiler-twin-1", "tool": "torch", "torch": torch.__version__,
        "python": platform.python_version(), "tracer": tracer, "dropped": dropped,
        "records": len(records),
        "per_step": [dict(total[i], host_ns=spans[i][2] - spans[i][1]) for i in steps],
        "rows": sorted(rows.values(), key=lambda r: -r.get("kernel_ns", 0)),
        "kernels": sorted(kernels.values(), key=lambda k: -k["device_ns"]),
        "outside": outside,
    }


def twin_text(doc):
    """A short report of the twin's summary: per step, then the rows with the most kernel time."""
    steps = [r for r in doc["rows"] if r["kind"] == "step"]
    n = max(1, sum(r["calls"] for r in steps))
    get = lambda r, k: r.get("total_" + k, 0)
    names = ("kernels", "kernel_ns", "h2d_copies", "h2d_bytes", "d2h_copies", "d2d_copies",
             "syncs")
    step = {k: sum(get(r, k) for r in steps) / n for k in names}
    lines = ["device work of {} steps: {} records from {} ({} dropped)".format(
                 n, doc["records"], doc["tracer"], doc["dropped"]),
             "per step: {:.1f} kernels ({:.3f} ms on the device), {:.1f} copies to the device "
             "({:.2f} MB), {:.1f} from it, {:.1f} on it, {:.1f} host waits".format(
                 step["kernels"], step["kernel_ns"] / 1e6, step["h2d_copies"],
                 step["h2d_bytes"] / 1e6, step["d2h_copies"], step["d2d_copies"], step["syncs"]),
             "", "{:30} {:>10} {:>12} {:>14}".format("row", "calls/step", "kernels/call",
                                                      "kernel ms/step")]
    for r in doc["rows"][:15]:
        if not r.get("kernels"):
            continue
        lines.append("{:30} {:>10.1f} {:>12.1f} {:>14.3f}".format(
            (r["kind"] + " " + r["name"])[:30], r["calls"] / n, r["kernels"] / r["calls"],
            r.get("kernel_ns", 0) / n / 1e6))
    return "\n".join(lines)


class Done(Exception):
    """Raised from the optimizer's hook once the last traced step ends."""


def op_name(func):
    """A torch function's name as the twin's rows show it, without surrounding underscores."""
    name = getattr(func, "__name__", None) or str(func)
    return name.strip("_") or name


def trace_main(argv):
    """Run `trace`: parse its flags, trace the program and write the twin's summary."""
    ap = argparse.ArgumentParser(prog="profiler_torch.py trace",
                                 description="Trace a PyTorch program with TorchLean's tracer.")
    ap.add_argument("--tracer", default=os.environ.get("TORCHLEAN_TRACER", ""))
    ap.add_argument("--skip", type=int, default=None, help="steps before the traced ones")
    ap.add_argument("--steps", type=int, default=None, help="steps to trace, 0 for all")
    ap.add_argument("--form", choices=["per-sample", "batched"], default="per-sample")
    ap.add_argument("--out", required=True)
    ap.add_argument("program", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    program = args.program[1:] if args.program[:1] == ["--"] else args.program
    # The built-in step's defaults are the steps `profile_train`'s schedule records.
    if args.skip is None:
        args.skip = 0 if program else 2
    if args.steps is None:
        args.steps = 0 if program else 3
    if not args.tracer:
        ap.error("no tracer: pass --tracer or set TORCHLEAN_TRACER")
    import ctypes
    import runpy
    import threading
    from torch.overrides import TorchFunctionMode
    from torch.optim.optimizer import (register_optimizer_step_post_hook,
                                       register_optimizer_step_pre_hook)
    lib = ctypes.CDLL(args.tracer)
    lib.torchlean_trace_take.restype = ctypes.c_void_p
    lib.torchlean_trace_take.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    lib.torchlean_trace_free.argtypes = [ctypes.c_void_p]
    lib.torchlean_trace_error.restype = ctypes.c_char_p
    main_thread = threading.get_native_id()
    rec = Spans()
    state = {"step_start": 0, "mark": 0, "steps": 0, "traced": 0, "update": 0, "backward": None,
             "hooked": set(), "keep": [], "pending": {}}

    def start_tracing():
        if lib.torchlean_trace_start() != 0:
            raise RuntimeError("tracer: " + lib.torchlean_trace_error().decode())
        rec.on = True

    def hook(out, name):
        """Spans for the autograd nodes the call `name` created, on the thread that runs them."""
        stack = [t.grad_fn for t in (out if isinstance(out, (tuple, list)) else [out])
                 if isinstance(t, torch.Tensor) and t.grad_fn is not None]
        while stack:
            node = stack.pop()
            if node is None or id(node) in state["hooked"] or \
                    type(node).__name__ == "AccumulateGrad":
                continue
            state["hooked"].add(id(node))
            state["keep"].append(node)

            def pre(grad_outputs, key=id(node)):
                state["pending"][key] = time.monotonic_ns()

            def post(grad_inputs, grad_outputs, key=id(node), label=name):
                started = state["pending"].pop(key, None)
                if started is not None:
                    rec.add(threading.get_native_id(), started, time.monotonic_ns(), "backward",
                            label)

            node.register_prehook(pre)
            node.register_hook(post)
            stack.extend(f for f, _ in node.next_functions)

    class Ops(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if not rec.on:
                return func(*args, **kwargs)
            name = op_name(func)
            start = time.monotonic_ns()
            out = func(*args, **kwargs)
            stop = time.monotonic_ns()
            if name == "backward":
                # The forward phase runs from the step's start or the last backward to this one.
                rec.add(main_thread, state["mark"], start, "phase", "forward")
                rec.add(main_thread, start, stop, "phase", "backward")
                state["mark"] = stop
                state["backward"] = True
            else:
                rec.add(threading.get_native_id(), start, stop, "op", name)
                hook(out, name)
            return out

    def pre_step(optimizer, a, k):
        state["update"] = time.monotonic_ns()

    def post_step(optimizer, a, k):
        now = time.monotonic_ns()
        if rec.on:
            rec.add(main_thread, state["update"], now, "phase", "update")
            if state["backward"] is None:
                rec.add(main_thread, state["mark"], state["update"], "phase", "forward")
            rec.add(main_thread, state["step_start"], now, "step", "step")
            state["traced"] += 1
        state["steps"] += 1
        state["backward"] = None
        state["hooked"].clear()
        state["keep"].clear()
        if not rec.on and state["steps"] == args.skip:
            start_tracing()
        state["step_start"] = state["mark"] = time.monotonic_ns()
        if args.steps and state["traced"] >= args.steps:
            raise Done()

    register_optimizer_step_pre_hook(pre_step)
    register_optimizer_step_post_hook(post_step)
    if args.skip == 0:
        start_tracing()
        state["step_start"] = state["mark"] = time.monotonic_ns()
    try:
        with Ops():
            if program:
                sys.argv = list(program)
                runpy.run_path(program[0], run_name="__main__")
            else:
                step = make_step(torch.device("cuda:0"), args.form)
                for _ in range(args.skip + args.steps):
                    step()
    except Done:
        pass
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    length = ctypes.c_size_t()
    pointer = lib.torchlean_trace_take(ctypes.byref(length))
    text = ctypes.string_at(pointer, length.value).decode()
    lib.torchlean_trace_free(pointer)
    lib.torchlean_trace_stop()
    tracer, dropped, records = parse_trace(text)
    doc = twin_document(rec.spans, records, tracer, dropped, main_thread)
    doc.update(script=program[0] if program else "the quickstart MLP, {}".format(args.form),
               args=program[1:], skip=args.skip, steps=state["traced"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "twin.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(twin_text(doc), file=sys.__stdout__)
    print("twin summary written to {}".format(os.path.join(args.out, "twin.json")),
          file=sys.__stdout__)


if __name__ == "__main__":
    if sys.argv[1:2] == ["trace"]:
        trace_main(sys.argv[2:])
    else:
        main()
