# The cost model

How long will a step take on this GPU, or on this CPU? And of two kernels that both honor a
node's spec, which one is cheaper? `TorchLean/NN/Cost` answers both with one law and a dozen
constants per chip. The constants are fitted from micro-benchmarks by `torchlean cost fit` and
written to a file, never by hand, and `torchlean cost report` sets the prediction beside what a
profiled run measured.

## The law

A node's work is a count per term (`Cost.Term`): its FLOPs at its format, the bytes of its
ports, the kernels it launches one by one, the kernels it runs inside a replayed graph, its ATen
calls, and the host's nodes, native calls, waits for the device, bytes staged to and from it and
heartbeats (the small allocations of its Lean work, `IO.getNumHeartbeats`).
A chip is one constant per term, the seconds a unit costs, with FLOPs at the peak rate of the
node's format. The time of a node is

```text
time = max(FLOPs / peak[format], bytes / bandwidth)
     + launches × launch latency + graph kernels × their latency + ATen calls × dispatch cost
     + nodes × host cost + native calls × call cost + waits × wait cost + staged bytes / host rate
     + heartbeats × heartbeat cost
```

and a graph's time is the sum over its nodes in the order they run. There is no table of numbers
per operator. The FLOPs come from the op family's formula in the op table (`Op.work`), the bytes
from the ports' shapes at the width of FloatLib's format descriptor (`Port.bytes`,
`FloatFormat.bitWidth`), and what a device adds from counters: the capsule dispatch counts ATen
calls (`csrc/libtorch/stable.h`, read through `LibTorch.nativeCounter`), the profiler counts nodes,
native calls, staged bytes and heartbeats, and on CUDA its tracer counts kernels and waits.

The law is stated once, over any ordered semiring, and evaluated at `Float`. Proved in
`TorchLean/NN/Cost/Law.lean`: more of any count never predicts less time (`time_mono`), and one
node doing the work of several is never predicted slower than the nodes apart (`time_add_le`,
`time_sum_le_total`), so fusing nodes, which keeps their work and drops launches, is predicted no
slower. The parts a report prints add up to the prediction (`parts_sum`). That a chip follows the
law is measured, not proved.

## Fitting a chip

```sh
scripts/lake.sh -Kcuda=true exe torchlean cost fit --device cuda --out chip-cuda.json
scripts/lake.sh exe torchlean cost fit --device cpu --out chip-cpu.json
```

The micro-benchmarks are small programs on the public trainer and on eager sessions, so they run
on any device and at any run precision and arithmetic: a matrix product per format, grown until a
step takes 10 ms on a GPU and 50 ms on the CPU; a copy (a one-wide layer on many rows) and an
upload (an input sent to the device every step), grown the same way; host steps (the one-wide
layer on one row, and a small classifier under cross-entropy, whose loss makes many native
calls); chains of kernels (ReLUs) and of views (reshapes), in a training step and as nodes of an
eager session; reads of a device value, each a wait; and, on a device that replays, the kernel
chain replayed as one graph. Each is timed first and counted under the profiler after, because a
device's tracer, once started, slows the rest of its process down. The fit is a nonnegative
least squares on the relative errors, with each node's maximum decided by the constants and
refitted until the choices stop changing (`Cost.fit`). `--samples FILE` keeps the samples, and
`--from FILE` fits a chip from kept samples without measuring again. On CUDA the four native
formats are fitted, on the CPU binary32 and binary64 in the native arithmetic and in FloatLib's
`ieee`. `--formats` and `--arithmetics` choose others.

The chip file has the device, the chip's name, `flops_per_s` per format, one field per other term
(a rate per second or a latency in nanoseconds), and the fit's error on its own samples. A term no
sample measured is zero and listed as unfitted. A new device is a new file.

## Predicting a run

Profile the run with the node counts on, and on CUDA the tracer, then report:

```sh
TORCHLEAN_PROFILE=prof TORCHLEAN_PROFILE_COUNTS=1 TORCHLEAN_PROFILE_KERNELS=1 \
  scripts/lake.sh -Kcuda=true exe torchlean bench_step --arch mlp ...
scripts/lake.sh exe torchlean cost report --chip chip-cuda.json prof/trace-0.json --measured-ms 4.6
```

The report reads the trace (`Cost.readTrace`, `Cost.steps`): every operator and backward span
inside a step is a node, a backward node counts twice its forward's FLOPs and bytes, and the
step's own readings give the overheads no node carries. It prints the median predicted step, the
profiled step, the unprofiled step when `--measured-ms` gives it, the error, the parts of the step
by term and the nodes that take the most time. A profiled step is slower than an unprofiled one,
since every span costs a little, but it counts the same work, so compare the prediction with the
unprofiled time.

## How close it gets

One fit on an A100 (21 samples, 2.2% rms error on its own samples), then seven training
benchmarks run once without the profiler and once under it for the counts:

| benchmark | measured step | predicted | error |
| --- | ---: | ---: | ---: |
| MNIST MLP | 2.86 ms | 3.21 ms | +12% |
| LeNet-5 | 3.75 ms | 4.23 ms | +13% |
| character CNN | 32.5 ms | 26.1 ms | -20% |
| GAT on Cora | 12.6 ms | 13.5 ms | +7% |
| GCN on Cora | 5.31 ms | 5.69 ms | +7% |
| GCN, replayed | 1.95 ms | 2.28 ms | +17% |
| CNN 32-64-128 | 3.75 ms | 4.60 ms | +23% |
| CNN, replayed | 1.88 ms | 1.72 ms | -8% |
| transformer, 2 blocks of width 128 | 8.01 ms | 10.6 ms | +32% |
| transformer, replayed | 2.90 ms | 2.62 ms | -9% |

Nine of the ten are within 25%. The transformer's eager step makes 806 ATen calls for 399 kernels,
many of them cheaper than the calls the probes make, and the law charges them all the same.

The CPU evaluator does worse. On the steps of a small MLP, a small CNN and a GPT-2 block at
binary32, binary64 and FloatLib's binary32, the MLP and CNN land between -36% and +44%, and the
GPT-2 block between -55% and -81%: its attention pullback costs 16 to 29 times its forward on the
evaluator, work that the op table's FLOPs and the heartbeats only partly see. These are one run
each, on a shared machine, not a guarantee.

`cost predict --chip chip.json DOC.json` predicts a capture document's graph from the op table
and its shapes alone, without running it. It counts no launches or calls, which only a run of a
device knows.

## Ranking kernels

`Cost.rank table ok cost` orders the rows of a kernel table that a node admits: proved before
proved for a model before checked, then by predicted time, the table's order among equals.
`Cost.pick` takes the first. Proved in `TorchLean/NN/Cost/Rank.lean`: the ranking is exactly the
admitted rows (`rank_perm`, `mem_rank`), the evidence never gets stronger down it
(`rank_evidence`), the time never goes down among rows of the same evidence (`rank_cost`), and
the first row has the evidence `KernelTable.pick` takes (`pick_evidence`), so speed never wins
over a proof. Runs under a spec and `#explain` call it with their chip's predictions; the default
execution path does not.

## Off by default

The ATen counter costs one relaxed atomic load per call while it is off, and it is off unless the
profiler's native meter or a fit turns it on. Nothing else here runs unless a program calls it.
The counter is listed in [TRUST_BOUNDARIES.md](TRUST_BOUNDARIES.md#profiler-measurements).
