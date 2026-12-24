import VersoManual
-- Everything the live blocks evaluate: the law, chips, fits and the ranking of kernel tables.
import TorchLean.NN.Cost.Fit
import TorchLean.NN.Cost.Rank
import TorchLean.NN.Cost.Report
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

open TorchLean TorchLean.Cost

/-! Guide page: the cost model, one law fitted per chip and set against measured runs. -/

#doc (Manual) "The Cost Model" =>
%%%
tag := "cost-model"
file := "The-Cost-Model"
%%%

How long will a training step take on this GPU? And of two kernels that both honor a node's spec,
which is cheaper? TorchLean answers both with one law and about a dozen constants per chip, in
{srcDir "TorchLean/NN/Cost"}[`TorchLean/NN/Cost`]. The constants are fitted from micro-benchmarks
by `torchlean cost fit`, and `torchlean cost report` puts the prediction next to what a profiled
run measured.

# The Law

A node's work is a count per {name}`Cost.Term`: FLOPs at its format, bytes of its ports, kernels
launched one by one, kernels inside a replayed graph, ATen calls, and the host's nodes, native
calls, waits, staged bytes and heartbeats (the small allocations of its Lean work). A
{name}`Cost.Chip` gives the seconds each unit costs, with FLOPs at the peak rate of the node's
format. Then {name}`Cost.time` is the compute or the memory traffic, whichever is longer, plus
every overhead:

```lean (name := costLaw)
-- A chip of 10 FLOPs and 100 bytes a second, two
-- seconds a launch.
def toy : Chip :=
  { device := "toy", name := "toy"
    peaks := [("binary32", 10)]
    seconds := fun t => match t with
      | .bytes => 0.01 | .launches => 2 | _ => 0 }

-- 50 FLOPs, 200 bytes and one launch.
def node : Terms Nat := fun t => match t with
  | .flops => 50 | .bytes => 200 | .launches => 1 | _ => 0

#eval show Except String
    (Float × List (String × Float)) from do
  let θ ← toy.theta "binary32"
  return (time θ node.toFloat,
    (parts θ node.toFloat).filter fun (_, x) => x > 0)
```

```leanOutput costLaw
Except.ok (7.000000, [("compute", 5.000000), ("launches", 2.000000)])
```

The FLOPs come from the op table ({name}`Op.work`), the bytes from the ports' shapes at the width
of FloatLib's format descriptor ({name}`Port.bytes`), and the rest from counters of a run. No
number in the law belongs to an operator. What is proved about it, over any ordered semiring:

- {name}`Cost.time_mono`: more of any count never predicts less time.
- {name}`Cost.time_add_le` and {name}`Cost.time_sum_le_total`: one node doing the work of several
  is never predicted slower than the nodes apart, so fusing nodes is predicted no slower.
- {name}`Cost.parts_sum`: the parts a report prints add up to the prediction.

# Fitting a Chip

`cost fit` runs small programs on the device, each chosen so one term dominates: a matrix
product per format, a copy and an upload, grown until they dominate; host steps of the public
trainer; chains of ReLUs and of reshapes, in a training step and as nodes of an eager session;
reads of a device value; and on a GPU the ReLU chain replayed as one graph. Each is timed first
and counted under the profiler after, since a device's tracer, once started, slows its process
down. {name}`Cost.fit` finds the nonnegative constants with the smallest relative errors:

```terminal
scripts/lake.sh -Kcuda=true exe torchlean cost fit --device cuda --out chip-cuda.json
scripts/lake.sh exe torchlean cost fit --device cpu --out chip-cpu.json
```

Every device is one such file. The law is the same code for the CPU evaluator and for a GPU, and a
new device needs no code, only its fit.

# Predicting a Run

A run profiled with `TORCHLEAN_PROFILE=DIR TORCHLEAN_PROFILE_COUNTS=1` (and on CUDA
`TORCHLEAN_PROFILE_KERNELS=1` for the tracer's kernel counts) gives every node its counts.
{name}`Cost.steps` reads them back from the trace, a backward node counting twice its forward's
FLOPs and bytes, and `cost report` prints the predicted step beside the measured one:

```terminal
scripts/lake.sh exe torchlean cost report --chip chip-cuda.json DIR/trace-0.json --measured-ms 4.6
```

Profiling slows a step down but counts the same work, so the comparison that matters is with the
step measured without the profiler, which `--measured-ms` gives.

# Ranking Kernels

{name}`Cost.rank` orders the rows of a kernel table that a node admits: by evidence first, then by
predicted time. Here a checked kernel is predicted fastest, and both proved ones still come first:

```lean (name := costRank)
def row (name : String) (e : Backend.KernelEvidence) :
    Backend.KernelRow :=
  { name, serves := fun _ => true, honors := fun _ => .any,
    evidence := e }

def table : Backend.KernelTable :=
  [row "checked" (.checked "the vendor's kernel"),
   row "proved-slow" (.proved True trivial),
   row "proved-fast" (.proved True trivial)]

def predicted (k : Backend.KernelRow) : Option Nat :=
  [("checked", 100), ("proved-slow", 900),
   ("proved-fast", 300)].lookup k.name

#eval (rank table (fun _ => true) predicted).map (·.name)
```

```leanOutput costRank
["proved-fast", "proved-slow", "checked"]
```

{name}`Cost.rank_evidence` says the evidence never gets stronger down the ranking, and
{name}`Cost.pick_evidence` that the first row has the evidence {name}`Backend.KernelTable.pick`
takes, so a prediction never trades a proof for speed.

# Proved, Measured and Trusted

The law's properties and the ranking's are proved. The constants of a chip and every prediction
are measurements and models of measurements. The ATen counter of the capsule dispatch is trusted
measurement code, off unless the profiler or a fit turns it on, listed in
{src "docs/TRUST_BOUNDARIES.md"}[`docs/TRUST_BOUNDARIES.md`]; {src "docs/COST.md"}[`docs/COST.md`]
has the commands and the file format.
