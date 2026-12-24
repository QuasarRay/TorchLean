/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Work
public import TorchLean.CUDA.LibTorch.Buffer

/-!
# The work of a profiled run

`Cost.steps` reads what the profiler recorded (`TorchLean.Profiler`, its events in memory or its
per-node export, the trace file `trace-N.json`, through `Cost.readTrace`) as the counted work of
each training step: every operator and backward span inside the step is a node, and the step's
own readings give the overheads no node carries.

- An operator span gives its FLOPs and transcendentals (`Op.work`) and the bytes of its ports, as
  `Profiler.op` records them, and one host node.
- A backward span is the pullback of the operator span that produced its tape node in the same
  step. It counts twice that operator's FLOPs and bytes, the usual estimate of a reverse sweep
  (the two products of a matrix product's pullback are each its forward's size), and one host
  node. A backward span with no operator span, such as a leaf's, counts one host node.
- A node inside another node is part of it and is not counted again.
- A node's heartbeats are its span's, the Lean work of the node and of everything inside it.
- The overheads of a span (`overheadsOf`) come from its own readings, those of its children
  taken out (`Profiler.selfCounters`): the kernels it launched one by one and inside graph
  launches when the device's tracer recorded (`Config.kernels`), else the generated kernels and
  the ATen calls that launch one, as the capsule dispatch counts them; its ATen calls; its native
  calls; its waits for the device (the tracer's synchronizations, else the device values the host
  read); and the bytes staged to and from the device. Operator and backward spans carry
  readings under `Config.nodeCounters`; the step's readings and heartbeats, less those of its
  nodes, are the rest.
- A node's format is the mixed-precision format it computes in when it has one, else the format
  of its native dtype under the run's arithmetic, else the run's default format (for a scalar
  with no native dtype, such as FloatLib's software formats on the CPU).

Steps are the spans of kind `step`. Spans outside every step, such as a model's setup, are not
counted.
-/

@[expose] public section

namespace TorchLean
namespace Cost

open Lean Profiler

/-- The reading of counter `c`, zero when absent or negative. -/
def reading (cs : Counters) (c : Counter) : Nat := ((cs.lookup c).getD 0).toNat

/-- **The overheads of a span's readings** (module docstring). -/
def overheadsOf (cs : Counters) : Terms Nat := fun t =>
  let has (c : Counter) := (cs.lookup c).isSome
  match t with
  | .launches => if has .kernels then reading cs .kernels - reading cs .graphKernels
      else reading cs .launches + reading cs .atenLaunches
  | .graphKernels => reading cs .graphKernels
  | .atenCalls => reading cs .atenCalls
  | .calls => reading cs .nativeCalls
  | .syncs => if has .syncs then reading cs .syncs else reading cs .hostReads
  | .staged => reading cs .uploadBytes + reading cs .downloadBytes
  | _ => 0

/-- The format of a span tagged `tags` under the run's arithmetic `arithmetic`, `default` when its
tags name no native format. -/
def formatOf (tags : Tags) (arithmetic : Arithmetic) (default : Format) : Format :=
  let precision? := match tags.lookup .precision with
    | some p => (Precision.parse p).toOption
    | none => (tags.lookup .dtype).bind fun d =>
        ([LibTorch.DType.float32, .float64, .float16, .bfloat16].find? (·.name == d)).bind
          (·.precision?)
  match precision? with
  | some p => Format.ofPrecision p arithmetic
  | none => default

/-- One training step of a profiled run: the step's index, its host time and its counted work. -/
structure Step where
  /-- The step's index in the run (`Event.step`), or its position among the steps. -/
  index : Nat
  /-- The host nanoseconds the step took while profiled. -/
  hostNs : Nat
  /-- Its tags, such as whether it replayed. -/
  tags : Tags := []
  /-- Its counted work. -/
  work : Work

/-- Whether the span is a node: an operator or backward span. -/
def isNode (e : Event Key) : Bool := e.key.kind == .op || e.key.kind == .backward

/-- The step span that encloses the span `e` on its thread, by the spans `byId` of each thread and
index, within `fuel` parents, with whether a node encloses `e` below that step (`nested` for the
spans already passed). -/
def stepOf (byId : Std.HashMap (UInt64 × Nat) (Event Key)) :
    Nat → Event Key → Bool → Option (Nat × Bool)
  | 0, _, _ => none
  | fuel + 1, e, nested =>
    match e.parent.bind fun p => byId[(e.thread, p)]? with
    | none => none
    | some p =>
      if p.key.kind == .step then some (p.index, nested)
      else stepOf byId fuel p (nested || isNode p)

/-- **The steps of a profiled run** from its events, under the run's arithmetic and default
format (module docstring). -/
def steps (events : Array (Event Key)) (arithmetic : Arithmetic := .native)
    (default : Format := .ofPrecision .binary32) : List Step := Id.run do
  let es := events.toList.map Event.settle
  let byId : Std.HashMap (UInt64 × Nat) (Event Key) :=
    es.foldl (fun m e => m.insert (e.thread, e.index) e) {}
  let inner := childCounters es
  let own (e : Event Key) : Counters := selfCounters e.counters (inner.getD (e.thread, e.index) [])
  let stepSpans := es.filter (·.key.kind == .step)
  let placed := es.filterMap fun e =>
    if !isNode e then none else
      match stepOf byId es.length e false with
      | some (s, false) => some ((e.thread, s), e)
      | _ => none
  let forward : Std.HashMap ((UInt64 × Nat) × Nat) (Event Key) :=
    placed.foldl (fun m (s, e) => match e.key.kind, e.node with
      | .op, some n => if m.contains (s, n) then m else m.insert (s, n) e
      | _, _ => m) {}
  let opCounts (e : Event Key) : Terms Nat
    | .flops => e.flops.getD 0 + reading e.counters .transcendentals
    | .bytes => reading e.counters .inputBytes + reading e.counters .outputBytes
    | .nodes => 1
    | .heartbeats => e.beats
    | t => overheadsOf (own e) t
  let node (s : UInt64 × Nat) (e : Event Key) : Node :=
    let fwd? := if e.key.kind == .backward then e.node.bind fun n => forward[(s, n)]? else some e
    let fmt := formatOf ((fwd?.map (·.key.tags)).getD e.key.tags) arithmetic default
    let counts : Terms Nat := fun t => match t, fwd? with
      | .flops, some f => (if e.key.kind == .backward then 2 else 1) * opCounts f .flops
      | .bytes, some f => (if e.key.kind == .backward then 2 else 1) * opCounts f .bytes
      | .flops, none | .bytes, none => 0
      | .nodes, _ => 1
      | .heartbeats, _ => e.beats
      | t, _ => overheadsOf (own e) t
    { name := e.key.name, format := fmt.key, counts }
  let byStep : Std.HashMap (UInt64 × Nat) (Array Node) :=
    placed.foldl (fun m (s, e) => m.insert s ((m.getD s #[]).push (node s e))) {}
  let mut out := #[]
  for (st, position) in stepSpans.zipIdx do
    let key := (st.thread, st.index)
    let nodes := (byStep.getD key #[]).toList
    let total : Terms Nat := fun t =>
      if t == .heartbeats then st.beats else overheadsOf st.counters t
    let attributed : Terms Nat := (nodes.map (·.counts)).sum
    let rest : Terms Nat := fun t => if t == .flops || t == .bytes || t == .nodes then 0
      else total t - attributed t
    out := out.push { index := st.step.getD position, hostNs := st.host.length, tags := st.key.tags
                      work := { nodes, rest } }
  return out.toList

/-! ## The trace file -/

/-- Microseconds written as exact decimals (`Profiler.Codec.micros`) in nanoseconds. -/
def readMicros (path : String) : Json → Except String Nat
  | .num ⟨m, e⟩ =>
    if m < 0 || e > 3 then throw s!"{path}: expected nonnegative microseconds, found {m}e-{e}"
    else pure (m.toNat * 10 ^ (3 - e))
  | j => throw s!"{path}: expected a number, found {Codec.brief j}"

/-- **The events of a profiler trace** (`Report.trace`, schema `torchlean-profiler-trace-1`): its
host spans, each with its key, tags, index, parent, step, node, FLOPs and counters. The device
tracks and the tracer's records, which the spans' counters already sum, are skipped. -/
def readTrace (j : Json) : Except String (Array (Event Key)) := do
  let schema := (j.getObjValD "otherData").getObjValD "schema"
  unless schema == .str "torchlean-profiler-trace-1" do
    throw s!"$.otherData.schema: expected `torchlean-profiler-trace-1`, found {Codec.brief schema}"
  let items ← Codec.readArray "$.traceEvents" (j.getObjValD "traceEvents")
  let mut out := #[]
  for (item, i) in items.toList.zipIdx do
    let path := s!"$.traceEvents[{i}]"
    unless item.getObjValD "ph" == .str "X" do continue
    let .ok (.obj args) := item.getObjVal? "args" | continue
    let .ok (.str cat) := item.getObjVal? "cat" | continue
    let some kind := ofName Kind.all Kind.name cat | continue
    let tid ← Codec.readNat s!"{path}.tid" (item.getObjValD "tid")
    let name ← Codec.readString s!"{path}.name" (item.getObjValD "name")
    let start ← readMicros s!"{path}.ts" (item.getObjValD "ts")
    let length ← readMicros s!"{path}.dur" (item.getObjValD "dur")
    let nat (k : String) : Except String (Option Nat) :=
      (args.get? k).mapM (Codec.readNat s!"{path}.args.{k}")
    let some index ← nat "index" | throw s!"{path}.args.index: missing field"
    let self := (← nat "self_ns").getD length
    let tags := Dim.all.filterMap fun d => match args.get? d.name with
      | some (.str v) => some (d, v)
      | _ => none
    out := out.push
      { key := { kind, name, tags }, index, parent := ← nat "parent", thread := tid.toUInt64
        host := ⟨start, start + length⟩, childTime := length - self, droppedTime := 0
        beats := (← nat "beats").getD 0
        childBeats := (← nat "beats").getD 0 - (← nat "self_beats").getD 0, step := ← nat "step"
        node := ← nat "node", flops := ← nat "flops"
        counters := ← Codec.readCounters s!"{path}.args" args }
  return out

/-- Read the trace file at `path` (`readTrace`). -/
def loadTrace (path : System.FilePath) : IO (Array (Event Key)) := do
  match Json.parse (← IO.FS.readFile path) >>= readTrace with
  | .ok es => pure es
  | .error e => throw <| IO.userError s!"{path}: {e}"

end Cost
end TorchLean
