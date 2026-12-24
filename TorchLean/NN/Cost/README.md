# `TorchLean/NN/Cost`

One law predicts how long a node takes, from what it does and the constants of the chip it runs
on:

```text
time = max(FLOPs / peak at the format, bytes / bandwidth)
     + launches × launch latency + kernels in a replayed graph × their latency
     + ATen calls × dispatch cost
     + host nodes, native calls, waits, staged bytes and heartbeats × their host costs
```

A graph takes the sum over its nodes in the order they run. No number belongs to an operator: the
counts come from the op table and the shapes (`Op.work`, `Port.bytes` at the width of FloatLib's
format descriptor) and, for what a device adds, from the counters of the capsule dispatch and the
profiler. A device's constants are a chip file that `torchlean cost fit` writes from
micro-benchmarks. Every device is one such file, the CPU evaluator and a GPU alike.

| module | what it holds |
| --- | --- |
| [`Law.lean`](Law.lean) | the terms, the law, and what is proved about it: monotone in the counts, fusing nodes never predicted slower |
| [`Chip.lean`](Chip.lean) | formats, chips and their files |
| [`Work.lean`](Work.lean) | the work of an operator, a hub graph and a run, and their predictions |
| [`Fit.lean`](Fit.lean) | fitting a chip to measured samples, and the samples' files |
| [`Rank.lean`](Rank.lean) | a kernel table's admitted rows by evidence, then by predicted time |
| [`Trace.lean`](Trace.lean) | the counted work of each step of a profiled run |
| [`Report.lean`](Report.lean) | predicted against measured |

The commands are in [`TorchLeanExamples/Bench/Cost`](../../../TorchLeanExamples/Bench/Cost), and
[`docs/COST.md`](../../../docs/COST.md) shows how to fit a chip, predict a run and read the
result. Nothing here runs on the default execution path: the ATen counter is off until the
profiler's native meter or a fit turns it on.
