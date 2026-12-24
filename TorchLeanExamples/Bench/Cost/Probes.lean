/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Fit
public import TorchLean.NN.Cost.Trace
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.IR.Replay
public import TorchLean.NN.Profiler.Run
public import TorchLean.NN.Profiler.LibTorch
public import TorchLeanExamples.Bench.Step.Synthetic

/-!
# The micro-benchmarks of a chip's fit

Each probe is a step of a small program, on any device the trainer and the eager sessions run on
(`Backend.Device`), at any run precision and arithmetic, so that one term of the cost law
dominates its time:

- `gemm`: a training step of one `linear n n` layer on `n` rows, three matrix products, at each
  format of the fit, `n` grown until a step takes `Plan.gemmSeconds`;
- `copy`: a training step of one `linear 1 1` layer on `n` rows, every node elementwise, `n` grown
  until a step takes `Plan.copySeconds`;
- `upload`: `n` values sent to the device once a step, an input of an eager session;
- `host`: a training step of the `linear 1 1` layer on one row, host work alone;
- `classify`: a training step of a `linear 4 4` layer under cross-entropy, whose loss makes many
  native calls;
- `kernels` and `views`: the host step with `k` ReLUs or `k` reshapes after the layer;
- `replay`: the `kernels` step replayed as one captured graph, on a device with replay;
- `nodes`: `4 k` ReLUs, and `4 k` reshapes, of one entry on an eager session, each node alone: one
  kernel launch on a device, and a node that launches nothing;
- `reads`: `k` reads of one device value on the host, each a wait for the device.

A probe is measured in two phases (`Plan.samples`). First every probe is timed: two warm-up steps,
then steps each from the clock before it to the clock after the device has finished it, at least
`Run.timed` of them and at least `Run.seconds` long, whose median is the sample's time (`timeOf`);
this is also how a grown probe's size is chosen, and only the chosen size is a sample. Then every
probe is counted: `Run.counted` steps under the profiler, with the native counters on every node
(`Config.nodeCounters`) and, on a device with a tracer and `Run.tracer`, its kernels, the last
step's counted work (`Cost.steps`) being the sample's (`workOf`). Counting comes last because a
tracer, once started, slows the later steps of its process down.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Cost

open TorchLean
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (bfloat16 binary16 binary32 binary64)
open scoped TorchLean.nn.Sequential
open TorchLeanExamples.Bench.Step.Synthetic

/-- Wait for the device: the GPU's queue drained; nothing to wait for on the CPU. -/
def sync : Backend.Device → IO Unit
  | .cuda => LibTorch.synchronize
  | .cpu | .libTorch => pure ()

/-- How a probe runs. -/
structure Run where
  /-- The device. -/
  device : Backend.Device
  /-- The run precision. -/
  precision : Precision := binary32
  /-- The arithmetic. -/
  arithmetic : Arithmetic := Arithmetic.native
  /-- Whether the step is replayed as a captured graph. -/
  replay : Bool := false
  /-- Steps counted under the profiler. -/
  counted : Nat := 3
  /-- Steps timed, at least. -/
  timed : Nat := 10
  /-- Seconds timed, at least, within `100 * timed` steps. -/
  seconds : Float := 0.5
  /-- Whether the device's tracer counts its kernels. -/
  tracer : Bool := false

/-- The format the probe computes in. -/
def Run.format (r : Run) : Cost.Format := .ofPrecision r.precision r.arithmetic

/-- A probe ready to run: its name, how it runs, and its `n`th step, a span of kind `step`. -/
structure Probe where
  /-- The sample's name. -/
  name : String
  /-- How it runs. -/
  run : Run
  /-- Its `n`th step. -/
  step : Nat → IO Unit

/-- The median of a nonempty array of nanoseconds. -/
def medianNs (xs : Array Nat) : Nat :=
  let s := xs.qsort (· < ·)
  s.getD (s.size / 2) 0

/-- **The time of a probe**: two warm-up steps, then the median seconds of the timed steps. -/
def timeOf (p : Probe) : IO Float := do
  let r := p.run
  for i in [0:2] do p.step i
  sync r.device
  let mut times : Array Nat := #[]
  let start ← IO.monoNanosNow
  repeat
    let elapsed := ((← IO.monoNanosNow) - start).toFloat / 1e9
    if times.size ≥ r.timed && (elapsed ≥ r.seconds || times.size ≥ 100 * r.timed) then break
    let t0 ← IO.monoNanosNow
    p.step (2 + times.size)
    sync r.device
    times := times.push ((← IO.monoNanosNow) - t0)
  return (medianNs times).toFloat / 1e9

/-- **The work of a probe**: that of the last of `Run.counted` steps under the profiler. -/
def workOf (p : Probe) : IO Cost.Work := do
  let r := p.run
  let config : Profiler.Config :=
    { groupBy := [], shapes := false, memory := false, device := Profiler.DeviceTiming.host
      kernels := r.tracer, nodeCounters := true }
  let ((), reports) ← Profiler.run config do
    for i in [0:r.counted] do p.step (1000000 + i)
    sync r.device
  let events := reports.foldl (fun acc report => acc ++ report.events) #[]
  let some last := (Cost.steps events r.arithmetic r.format).getLast?
    | throw <| IO.userError s!"cost probe {p.name}: the profiler recorded no step"
  return last.work

/-- **Measure a probe**: its time, then its work. -/
def measure (p : Probe) : IO Cost.Sample := do
  let seconds ← timeOf p
  return { name := p.name, work := ← workOf p, seconds }

/-- The probe of training `trainer` on the one batch of `data`, each step a step span of its own
(`Trainer.Stepper`). -/
def trained {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat} (r : Run)
    (name : String) (trainer : TorchLean.Trainer σ τ target indices)
    (data : Data.Dataset σ target.shape target.classes indices) : IO Probe := do
  let session ← trainer.open
  let bound ← session.bind data
  let some batch := (if h : 0 < bound.size then some #[(⟨0, h⟩ : Fin bound.size)] else none)
    | throw <| IO.userError s!"cost probe {name}: the bound dataset is empty"
  return { name, run := r, step := fun _ => bound.step batch }

/-- The probe of `action` on an eager session, each step a span of kind `step`. -/
def stepped (r : Run) (name : String) (action : IO Unit) : Probe :=
  { name, run := r
    step := fun i => Profiler.stage Profiler.Kind.step "step" (r.device == Backend.Device.cuda)
      action (step := some i) }

/-- The trainer of the probes: mean squared error and plain SGD on the run's device, precision,
arithmetic and replay. -/
def trainer {σ τ : Shape} (r : Run) (model : nn.Builder (nn.Sequential σ τ)) :
    TorchLean.Trainer σ τ :=
  Trainer.create model
    { objective := autograd.Model.Loss.mse, optimizer := optim.sgd { lr := 0.001 }
      backend := Backend.Selection.maintained r.device
      precision := r.precision, arithmetic := r.arithmetic, replay := r.replay }

/-- The dataset of one batch of inputs and targets of the given shapes. -/
def batchOf (σ τ : Shape) : Data.Dataset σ τ none none :=
  single (classes := none) { input := symmetricTensor 1, target := unitTensor 2 }

/-- `gemm`: one `linear n n` layer on `n` rows. -/
def gemm (r : Run) (n : Nat) : IO Probe :=
  trained r s!"gemm {r.format.key} n={n}" (trainer r (nn.linear n n (batchShape := [n])))
    (batchOf [n, n] [n, n])

/-- `copy`: one `linear 1 1` layer on `n` rows. -/
def copy (r : Run) (n : Nat) : IO Probe :=
  trained r s!"copy {r.format.key} n={n}" (trainer r (nn.linear 1 1 (batchShape := [n])))
    (batchOf [n, 1] [n, 1])

/-- An eager session of binary32 on the run's device, without gradients. -/
def session (r : Run) : IO (Session Float32) :=
  Session.create (α := Float32) { backend := Backend.Selection.maintained r.device }
    (gradEnabled := false)

/-- `upload`: `n` binary32 values sent to the device once a step. -/
def upload (r : Run) (n : Nat) : IO Probe := do
  let s ← session r
  let x : Tensor Float32 [n] := Tensor.ofFlatFn fun i => (uniform 1 i.val).toFloat32
  return stepped r s!"upload n={n}" (discard <| s.input x)

/-- `host`: one `linear 1 1` layer on one row. -/
def host (r : Run) : IO Probe :=
  trained r s!"host {r.format.key}" (trainer r (nn.linear 1 1 (batchShape := [1])))
    (batchOf [1, 1] [1, 1])

/-- `classify`: one `linear 4 4` layer on four rows under cross-entropy against one-hot rows. -/
def classify (r : Run) : IO Probe :=
  trained r s!"classify {r.format.key}"
    (Trainer.create (nn.linear 4 4 (batchShape := [4]))
      { objective := autograd.Model.Loss.crossEntropy 1, optimizer := optim.sgd { lr := 0.001 }
        backend := Backend.Selection.maintained r.device, precision := r.precision
        arithmetic := r.arithmetic, replay := r.replay })
    (single (classes := none) { input := symmetricTensor 1, target := oneHotTensor 4 classLabel })

/-- One `linear 1 1` layer on one row followed by `k` copies of the layer `layer`. -/
def chain (k : Nat) (layer : nn.Builder (nn.Sequential [1, 1] [1, 1])) :
    nn.Builder (nn.Sequential [1, 1] [1, 1]) := do
  let mut model ← nn.linear 1 1 (batchShape := [1])
  for _ in [0:k] do
    model := model >>> (← layer)
  return model

/-- `kernels`: the host step with `k` ReLUs. -/
def launchChain (r : Run) (k : Nat) : IO Probe :=
  trained r s!"kernels {r.format.key} k={k}{if r.replay then " replayed" else ""}"
    (trainer r (chain k (nn.op Op.relu))) (batchOf [1, 1] [1, 1])

/-- `views`: the host step with `k` reshapes. -/
def viewChain (r : Run) (k : Nat) : IO Probe :=
  trained r s!"views {r.format.key} k={k}"
    (trainer r (chain k (nn.op (Op.reshape (s := [1, 1]) (t := [1, 1]) rfl))))
    (batchOf [1, 1] [1, 1])

/-- The hub graph of `k` applications of the operator `o` of one entry, one after another. -/
def nodeChain (o : IR.Operator) (k : Nat) : IR.Graph :=
  { nodes := #[IR.Node.input 0 ⟨.value, [1]⟩] ++ (Array.range k).map fun j => .op o #[⟨j, 0⟩]
    outputs := #[⟨k, 0⟩] }

/-- `nodes`: the graph of `k` applications of `o` replayed on an eager session (`IR.Replay.run`),
each node alone. -/
def nodes (r : Run) (name : String) (o : IR.Operator) (k : Nat) : IO Probe := do
  let s ← session r
  let x ← s.input (Tensor.ofFlatFn (s := [1]) fun _ => (0.5 : Float32))
  let g := nodeChain o k
  let input : IR.Replay.Value (SessionM Float32) Float32 := ⟨⟨.value, [1]⟩, x⟩
  return stepped r s!"nodes {name} k={k}" do
    match ← (IR.Replay.run g.nodes {} #[] #[input] inferInstance).run s with
    | .error e => throw <| IO.userError s!"cost probe nodes {name}: {e}"
    | .ok _ => pure ()

/-- `reads`: `k` reads of one entry of the device on the host. -/
def reads (r : Run) (k : Nat) : IO Probe := do
  let s ← session r
  let x ← s.input (Tensor.ofFlatFn (s := [1]) fun _ => (0.5 : Float32))
  return stepped r s!"reads k={k}" do
    for _ in [0:k] do discard <| s.getValue x

/-- The first probe of `probe` at the sizes `sizes` whose step takes at least `seconds`, else the
probe at the last size, with its time. -/
def grown (sizes : List Nat) (seconds : Float) (probe : Nat → IO Probe) :
    IO (Option (Probe × Float)) := do
  let mut last := none
  for n in sizes do
    let p ← probe n
    let t ← timeOf p
    last := some (p, t)
    if t ≥ seconds then break
  return last

/-- What a fit measures on a device. -/
structure Plan where
  /-- The device. -/
  device : Backend.Device
  /-- The formats of the matrix products: run precisions with their arithmetic. -/
  formats : List (Precision × Arithmetic)
  /-- The sizes the matrix products grow through. -/
  gemmSizes : List Nat
  /-- The step time the matrix products grow to. -/
  gemmSeconds : Float := 0.01
  /-- The sizes the copies grow through. -/
  copySizes : List Nat
  /-- The step time the copies grow to. -/
  copySeconds : Float := 0.005
  /-- The sizes the uploads grow through. -/
  uploadSizes : List Nat
  /-- The lengths of the chains. -/
  chains : List Nat := [4, 16]
  /-- Whether the device replays captured graphs. -/
  replays : Bool := false
  /-- Whether the device's tracer counts its kernels. -/
  tracer : Bool := false

/-- The plan of a device: on CUDA the four native formats, replays and the tracer, and the same
formats and sizes without the two under `libTorch`; on the CPU binary32 and binary64, native and in
FloatLib's software arithmetic, at smaller sizes. -/
def Plan.default : Backend.Device → Plan
  | .cpu =>
    { device := Backend.Device.cpu
      formats := [(binary32, Arithmetic.native), (binary64, Arithmetic.native),
        (binary32, Arithmetic.ieee), (binary64, Arithmetic.ieee)]
      gemmSizes := [16, 32, 64, 128], gemmSeconds := 0.05
      copySizes := [1 <<< 10, 1 <<< 12, 1 <<< 14, 1 <<< 16], copySeconds := 0.02
      uploadSizes := [1 <<< 16] }
  | device =>
    { device
      formats := [(binary32, Arithmetic.native), (binary64, Arithmetic.native),
        (binary16, Arithmetic.native), (bfloat16, Arithmetic.native)]
      gemmSizes := [512, 1024, 2048, 4096], copySizes := [1 <<< 20, 1 <<< 22, 1 <<< 24]
      uploadSizes := [1 <<< 18, 1 <<< 20, 1 <<< 22]
      replays := device == Backend.Device.cuda, tracer := device == Backend.Device.cuda }

/-- **The samples of a plan**: the matrix product at every format, the copy and the upload at
their grown sizes, the host steps at binary32 and binary64 and under cross-entropy, and for each
chain length the chains of kernels and views and their replay, the chains of nodes and the reads,
all timed first and counted after (module docstring). -/
def Plan.samples (p : Plan) : IO (List Cost.Sample) := do
  let base : Run := { device := p.device, tracer := p.tracer }
  let mut timed : Array (Probe × Float) := #[]
  for (precision, arithmetic) in p.formats do
    if let some s ← grown p.gemmSizes p.gemmSeconds (gemm { base with precision, arithmetic }) then
      timed := timed.push s
  if let some s ← grown p.copySizes p.copySeconds (copy base) then timed := timed.push s
  if let some s ← grown p.uploadSizes p.copySeconds (upload base) then timed := timed.push s
  let mut fixed : Array Probe :=
    #[← host base, ← host { base with precision := binary64 }, ← classify base]
  for k in p.chains do
    fixed := fixed ++ #[← launchChain base k, ← viewChain base k,
      ← nodes base "relu" ⟨_, _, Op.relu (s := [1])⟩ (4 * k),
      ← nodes base "reshape" ⟨_, _, Op.reshape (s := [1]) (t := [1]) rfl⟩ (4 * k),
      ← reads base k]
    if p.replays then fixed := fixed.push (← launchChain { base with replay := true } k)
  for q in fixed do timed := timed.push (q, ← timeOf q)
  timed.toList.mapM fun (q, seconds) => do
    return { name := q.name, work := ← workOf q, seconds }

end TorchLeanExamples.Bench.Cost
