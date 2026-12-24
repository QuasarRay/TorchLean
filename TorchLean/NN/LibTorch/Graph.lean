/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.IR.Eval
public import TorchLean.NN.IR.Fuse.Region
public import TorchLean.NN.LibTorch.Kernel
public import TorchLean.NN.LibTorch.Transfer

import Batteries.Lean.LawfulMonad

/-!
# Resident execution of IR graphs

`TorchLean.IR.Graph.runBuffers` runs a graph of registered operators (`TorchLean.IR.Graph`) over a
scalar type `α` on resident buffers stored as the CUDA tape stores `α`
(`TensorTransfer.devicePlan?`): native buffers of its dtype, or the packed words of its configured
binary format. Each operator node runs its operator's entry in `LibTorch.OpKernel.ofOp`, the
implementation the CUDA tape records with, on a tape of its own whose leaves are the node's inputs
held in buffers, and the tape is dropped afterwards. A value or detached input is a buffer, and a
frozen, index, Boolean or integer input is a buffer or host data (`IR.Resident`): a value read at a
frozen port stays a buffer, a Boolean output of a comparison stays the buffer of `1` and `0` its
entry wrote, and a frozen constant is the host `Float` the CUDA tape passes
(`TensorTransfer.readFloatTensor`). So index tensors and masks flow between nodes, masks on the
device. `Graph.runBuffers` keeps every output of every node; `Graph.runOutputs` returns the graph's
outputs and drops each node's buffers after their last use (`Graph.releases`), and
`Graph.runOutputs_eq` proves that it returns what `runBuffers` gives at the outputs. A custom
operation runs its checked program, compiled by the runtime compiler (NVRTC, or hipRTC in a ROCm
build): in binary32 and binary64 as one direct-read kernel, one thread per output entry, whose
reads the bound analysis certifies (`Kernel.CUDA.direct`), and otherwise with a bounds record. An
input node reads its supplied value and a constant node places its payload constant at its port.
`Graph.runFused` plans the graph's regions first (`Graph.fuse`): each operator with an entry
computes in place the producers that it alone reads, so a region is one custom node and one
kernel, and the planned graph evaluates as the graph does (`Graph.eval_fuse`).

Before any node is launched, the graph passes `Graph.check`, `α` has a device plan, the runner
requires a native CUDA runtime, and every node is checked. Each input is found, accepted by its
node's port and, in a buffer, of the port's length and stored in the plan's format. Each constant is
read at its port. Each custom program is found and in the plan's format, has one reference per input
shape and has its CUDA source generated. Each other operator has an entry, one that runs configured
formats when the plan stores packed words, and each buffered output shape fits the `UInt32` ABI. An
entry's own recording checks (folded sizes, spatial ranks, the dtypes it runs) and runtime
compilation run when the node runs, after earlier nodes. Every buffer a node returns has its port's
length and the plan's format, checked before later nodes read it.

Softmax runs the tape's entry: the axis moved to the last place, the row maximum subtracted, the
exponentials summed and divided. Like the other pure native primitives, it aborts on a native
exception (the convolution's forward and the uploads of running statistics return their native
failures as errors). Matrix products run the tape's program of broadcasts, views and one batched
product.

The runners are forward only. They keep no differentiation tape of the graph, run no backward pass
and derive no VJP for a custom operation, and no theorem here says what a native kernel computes:
`Graph.runOutputs_eq` relates the two runners whatever the kernels return. Buffers and their view
aliases are reference counted: `runOutputs` drops its own references to a node's outputs, and
neither runner releases a borrowed input or a view alias by hand.
-/

public section

/-! ## Graphs of registered operators -/

namespace TorchLean.IR

open LibTorch

/-- A value of the resident runner at port `p`, as the CUDA entries take it: a device buffer at a
value or detached port, and a device buffer or host data (`Port.FrozenArg`) at a frozen, index,
Boolean or integer port. -/
abbrev Resident.Carrier : Port → Type :=
  Port.Slot (fun _ => Buffer) (Port.FrozenArg (fun _ => Buffer) (Tensor Float ·)) (fun _ => Buffer)
    fun β _ s => Port.FrozenArg (fun _ => Buffer) (Tensor β ·) s

/-- A value of the resident runner with its port. -/
abbrev Resident := Σ p : Port, Resident.Carrier p

/-- The device of a resident value, `none` for host data. -/
private def Resident.device? : Resident → Option UInt32
  | ⟨⟨.value, _⟩, buf⟩ | ⟨⟨.detached, _⟩, buf⟩ => some buf.device
  | ⟨⟨.frozen, _⟩, .ref buf⟩ | ⟨⟨.index _, _⟩, .ref buf⟩ | ⟨⟨.bool, _⟩, .ref buf⟩
  | ⟨⟨.integer _ _, _⟩, .ref buf⟩ => some buf.device
  | _ => none

/-- Whether the values of port `p` live in device buffers. -/
private def Resident.buffered (p : Port) : Bool :=
  match p.kind with
  | .value | .detached => true
  | _ => false

/-- The buffers of `plan` in a message. -/
private def Resident.describe {α : Type} : BufferPlan α → String
  | .native dtype => s!"a {(dtype.precision?.map toString).getD "native"} buffer"
  | .encoded .. => "the configured words of the graph's format"

/-- A value's buffer checked against its port and the graph's plan: its length is the port shape's
size and fits the `UInt32` ABI, and it is stored in the plan's format. `what` names the value in
the message, and host values need no check. -/
private def Resident.checkBuffer {α : Type} (plan : BufferPlan α) (what : String) :
    Resident → Except String Unit
  | ⟨⟨.value, s⟩, buf⟩ | ⟨⟨.detached, s⟩, buf⟩ => do
      discard <| (SomeBuffer.validate { shape := s, buffer := buf }).mapError fun message =>
          s!"{what}: {message}"
      unless Buffer.storedFormat buf == ({ dtype := plan.dtype, encoding := plan.format? } :
          BufferFormat) do
        throw s!"{what} must be {describe plan}"
  | _ => pure ()

/-- Value `v` read at port `p`, as `Port.read` reads an operator's input: the same port, or a value
buffer where a detached or frozen port of its shape is expected, kept on the device. -/
private def Resident.read :
    (p : Port) → Resident → IO (Resident.Carrier p)
  | ⟨.frozen, s⟩, ⟨⟨.value, t⟩, buf⟩ => do
      unless t = s do throw (IO.userError s!"IR native: a value of shape {t} where {s} is expected")
      pure (.ref buf)
  | ⟨.detached, s⟩, ⟨⟨.value, t⟩, buf⟩ =>
      if t = s then pure buf
      else throw (IO.userError s!"IR native: a value of shape {t} where {s} is expected")
  | p, ⟨q, x⟩ =>
      if h : q = p then pure (h ▸ x)
      else throw (IO.userError s!"IR native: a value at port {repr q} where {repr p} is expected")

/-- A payload constant at port `p` as a resident value: uploaded as the CUDA tape stores `α` at a
value or detached port, host `Float` data as the CUDA tape passes it at a frozen port, host data at
an index, Boolean or integer port. -/
private def Resident.place {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    (p : Port) → p.Carrier α → IO (Resident.Carrier p)
  | ⟨.value, _⟩, x | ⟨.detached, _⟩, x => do pure (← TensorTransfer.toSomeBuffer x).buffer
  | ⟨.frozen, _⟩, x => .data <$> TensorTransfer.readFloatTensor x
  | ⟨.index _, _⟩, x | ⟨.bool, _⟩, x | ⟨.integer _ _, _⟩, x => pure (.data x)

/-- The value at reference `r` among the outputs of earlier nodes (`Ref.read`). -/
def Resident.readRef (values : Array (List Resident)) (r : Ref) : IO Resident :=
  IO.ofExcept ((r.read values).mapError fun _ => s!"IR native: no output {r.out} of node {r.node}")

/-- A frozen or data input held in a buffer as a leaf of the node's tape with the contents of its
port (`SomeBuffer.contents`), host data as it is. -/
private def Resident.leafOf {D : Shape → Type} {s : Shape} (tape : Tape SomeBuffer)
    (contents : Contents) :
    Port.FrozenArg (fun _ => Buffer) D s → Tape SomeBuffer × Port.FrozenArg (fun _ => Nat) D s
  | .data x => (tape, .data x)
  | .ref buf =>
    let (tape, id) := tape.leaf { shape := s, buffer := buf, contents } (requiresGrad := false)
    (tape, .ref id)

/-- The entry arguments of the input ports `ps` from the values `vs`, one per port, on the node's
tape: every input held in a buffer is a leaf of it, host data is passed as it is. -/
private def Resident.bind :
    (ps : List Port) → List Resident → Tape SomeBuffer →
    IO (Tape SomeBuffer × Tape.Args (Tensor Float ·) ps)
  | [], [], tape => pure (tape, ())
  | ⟨.value, s⟩ :: ps, v :: vs, tape => do
      let buf ← read ⟨.value, s⟩ v
      let (tape, id) := tape.leaf { shape := s, buffer := buf } (requiresGrad := false)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (id, rest))
  | ⟨.detached, s⟩ :: ps, v :: vs, tape => do
      let buf ← read ⟨.detached, s⟩ v
      let (tape, id) := tape.leaf { shape := s, buffer := buf } (requiresGrad := false)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (id, rest))
  | ⟨.frozen, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape .value (← read ⟨.frozen, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.index bounds, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape .index (← read ⟨.index bounds, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.bool, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape .bool (← read ⟨.bool, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.integer signed width, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape .value (← read ⟨.integer signed width, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | _, _, _ => throw (IO.userError "IR native: one input per port is expected")

/-- The buffer of a value output `id` of the node's tape, whose recorded shape must be `s`. -/
private def Resident.output (tape : Tape SomeBuffer) (s : Shape) (id : Nat) :
    Except String Buffer := do
  let some value := tape.getValue? id | throw s!"no value at tape node {id}"
  unless value.shape = s do throw s!"a value of shape {value.shape} where {s} is declared"
  pure value.buffer

/-- A data output of an entry as a resident value: the buffer of its tape node, or host data. -/
private def Resident.dataOf {β : Type} [Storage β] {s : Shape} (tape : Tape SomeBuffer) :
    Port.FrozenArg (fun _ => Nat) (Tensor β ·) s →
      Except String (Port.FrozenArg (fun _ => Buffer) (Tensor β ·) s)
  | .data x => pure (.data x)
  | .ref id => .ref <$> output tape s id

/-- The outputs of an entry at the ports `ps` as resident values: the buffer of each value
output's tape node, and of an index, Boolean or integer output its node's buffer or its host data.
A frozen or detached output, which no operator has (`Port.Outs`), is an error. -/
private def Resident.collect (tape : Tape SomeBuffer) :
    (ps : List Port) → Tape.Outs ps → Except String (List Resident)
  | [], () => pure []
  | ⟨.value, s⟩ :: ps, (id, ys) => do
      pure (⟨⟨.value, s⟩, ← output tape s id⟩ :: (← collect tape ps ys))
  | ⟨.frozen, _⟩ :: _, _ | ⟨.detached, _⟩ :: _, _ => throw "a frozen or detached output"
  | ⟨.index bounds, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.index bounds, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))
  | ⟨.bool, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.bool, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))
  | ⟨.integer signed width, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.integer signed width, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))

/-- Whether a program in `format` reads and writes the buffers of `plan`: a native program the
native buffers of its precision, a configured one the packed words of its format. -/
private def Resident.runsOn {α : Type} : BufferPlan α → Kernel.ScalarFormat → Bool
  | .native dtype, .native format => format.precision.dtype == dtype
  | .encoded _ format, .binary binary => binary == format
  | _, _ => false

/-- The expression of `program` in the native format `format`: each constant decoded into the
format (`Kernel.Expr.map`). Decoding carries the program's arithmetic to the format's
(`Kernel.Scalar.isHom_arithmetic`), so each entry of this expression is the decoded entry of the
program on the decoded reads (`Kernel.Expr.evalAt_map`). -/
private def Resident.nativeExpr {α : Type} (program : Kernel.Program α) :
    (format : Kernel.CUDA.Format) → Kernel.Expr format.Value [.index] .scalar
  | .binary32 => program.expression.map fun x =>
      (Kernel.ScalarFormat.native .binary32).decode (program.scalar.toBits x).toNat
  | .binary64 => program.expression.map fun x =>
      (Kernel.ScalarFormat.native .binary64).decode (program.scalar.toBits x).toNat

/-- The kernel of a custom program in its native format `format`, at `out`'s entries over inputs
of the sizes of `shapes`, as a kernel family of one member (`Families.Family`): one thread per
output entry with direct reads (`Kernel.CUDA.direct`), which the bound analysis certifies, so it
runs with no bounds record. Its key is its source, so two programs share a kernel only where they
share its text. `none` where the bound analysis does not bound a read or the program reads no
input. -/
private def Resident.direct? {α : Type} (program : Kernel.Program α) (format : Kernel.CUDA.Format)
    (shapes : List Shape) (out : Shape) : Option (Families.Family Unit) :=
  let need := (shapes.map fun s => s.size.toUInt64).toArray
  if shapes.isEmpty then none else
  match Kernel.CUDA.direct format (nativeExpr program format) out.size need true with
  | .ok kernel => some
      { name := "custom", key := fun _ => kernel.text
        float32 := fun _ => .ofExpression inferInstance (nativeExpr program .binary32)
        float64 := fun _ => .ofExpression inferInstance (nativeExpr program .binary64)
        count := fun _ => out.size, need := fun _ => need }
  | .error _ => none

/-- The action of the custom operation at node `id` reading `refs`, on the values they read: the
payload's checked program, in the format of the graph's buffers, on one input buffer per input
shape. In a native format it is one direct-read kernel (`Resident.direct?`), generated here and
kept by the native code under its source; in a configured format, or where the bound analysis
does not bound a read, it is the launch of its source with a bounds record (`Kernel.Launch`),
generated here. Either kernel is compiled by the runtime compiler when it first runs. -/
private def Resident.custom {α : Type} [Storage α] (plan : BufferPlan α)
    (payload : Payload α) (id : Nat) (refs : Array Ref) (name : String) (shapes : List Shape)
    (out : Shape) : Except String (List Resident → IO (List Resident)) := do
  let some program := payload.custom? id | throw s!"custom {name}: missing checked body"
  unless runsOn plan program.scalar.precision do
    throw s!"custom {name}: the program's scalar format is not the graph's buffers' format"
  unless refs.size = shapes.length do
    throw s!"custom {name}: expected {shapes.length} inputs"
  let inputs := fun (args : List Resident) =>
    (args.zip shapes).mapM fun (v, s) => read ⟨.value, s⟩ v
  let direct := match program.scalar.precision with
    | .native format => direct? program format shapes out
    | .binary _ => none
  match direct with
  | some family =>
    pure fun args => do
      let some outputs := family.run () (← inputs args).toArray |
        throw (IO.userError s!"custom {name}: its inputs are not native buffers of one dtype")
      let some buf := outputs[0]? | throw (IO.userError s!"custom {name}: no output")
      pure [⟨⟨.value, out⟩, buf⟩]
  | none =>
    let launch ← (Kernel.Launch.ofScalar program.scalar refs.size program.expression).mapError
      fun message => s!"custom {name}: {message}"
    pure fun args => do
      let buf ← IO.ofExcept (launch.runBuffers (← inputs args).toArray out.size.toUInt64)
      pure [⟨⟨.value, out⟩, buf⟩]

/-- The action of node `n` at id `id` on the values its references read (`Node.reads`), checked
before any node runs: an input is supplied, a constant placed from the payload, a custom operation
runs its checked program (its CUDA source generated here, compiled by the runtime compiler when it
runs) and any other operator its entry in `LibTorch.OpKernel.ofOp` on a tape of its own, dropped
afterwards. -/
private def Resident.prepare {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (plan : BufferPlan α)
    (payload : Payload α) (inputs : Array Resident) (id : Nat) (n : Node) :
    Except String (List Resident → IO (List Resident)) := do
  for p in n.outs do
    if buffered p then
      discard <| (SomeBuffer.numelU32 p.shape).mapError fun message =>
        s!"IR native: node {id}: {message}"
  match n with
  | .input index p =>
      let some v := inputs[index]? | throw s!"IR native: node {id}: missing input {index}"
      unless p.isCompatibleWithSource v.1 do
        throw s!"IR native: node {id}: input {index} at port {repr v.1} where {repr p} is expected"
      (checkBuffer plan s!"input {index}" v).mapError fun message =>
        s!"IR native: node {id}: {message}"
      pure fun _ => do pure [⟨p, ← read p v⟩]
  | .const p =>
      let some v := payload.const? id | throw s!"IR native: node {id}: missing constant"
      let x ← (p.read v).mapError fun message => s!"IR native: node {id}: {message}"
      pure fun _ => do pure [⟨p, ← place p x⟩]
  | .op ⟨_, _, .custom name shapes out⟩ refs =>
      (custom plan payload id refs name shapes out).mapError fun message =>
        s!"IR native: node {id}: {message}"
  | .op ⟨ins, outs, op⟩ _ =>
      let tag := op.tag
      let some entry := LibTorch.OpKernel.ofOp op |
        throw s!"IR native: node {id}: no CUDA entry for {tag}"
      if plan.format?.isSome && !entry.configuredFormats then
        throw s!"IR native: node {id}: configured GPU arithmetic does not support {tag}"
      pure fun vs => do
        let (tape, args) ← bind ins vs .empty
        let (tape, result) ← entry.record tape tag (pure plan.dtype) args
        let ys ← IO.ofExcept (result.mapError fun message => s!"IR native: node {id}: {message}")
        IO.ofExcept ((collect tape outs ys).mapError fun message =>
          s!"IR native: node {id}: {message}")

/-- Step `id` of a resident run, node `s.1` with its action `s.2`: the action on the values the
node's references read among the outputs so far, its outputs checked against their ports and the
plan before later nodes read them. -/
private def Resident.step {α : Type} (plan : BufferPlan α) (values : Array (List Resident))
    (id : Nat) (s : Node × (List Resident → IO (List Resident))) : IO (List Resident) := do
  let outputs ← s.2 (← s.1.reads.toList.mapM (readRef values))
  for (v, k) in outputs.zipIdx do
    IO.ofExcept ((checkBuffer plan s!"output {k}" v).mapError fun message =>
      s!"IR native: node {id}: {message}")
  pure outputs

/-- A step reads the outputs so far only through its node's references. -/
private theorem Resident.step_congr {α : Type} (plan : BufferPlan α)
    {e e' : Array (List Resident)} {id : Nat} {s : Node × (List Resident → IO (List Resident))}
    (h : ∀ r ∈ s.1.reads, r.read e = r.read e') : step plan e id s = step plan e' id s := by
  unfold step
  rw [mapM_congr (l := s.1.reads.toList) (g := readRef e') fun r hr => by
    unfold readRef
    rw [h r (Array.mem_toList_iff.1 hr)]]

/-- The plan of a resident run of `g` and each node's action, after the checks the module
documentation lists: `Graph.check`, a device plan for `α`, LibTorch's runtime on the device of the
first buffer among the inputs, or on the thread's when there is none, and every node prepared
(`Resident.prepare`) before any runs. Each action runs with that device selected, so a constant is
placed beside the inputs. -/
private def Graph.prepareBuffers {α : Type} [Storage α] [Context α] [TensorTransfer α] (g : Graph)
    (payload : Payload α) (inputs : Array Resident) :
    IO (BufferPlan α × List (List Resident → IO (List Resident))) := do
  IO.ofExcept g.check
  let some plan := TensorTransfer.devicePlan? α |
    throw (IO.userError "IR native: the scalar type has no device buffers; run the graph on CPU")
  let device ← match inputs.findSome? Resident.device? with
    | some device => pure device
    | none => currentDevice
  requireNativeRuntime (host := device == LibTorch.host)
  let actions ← IO.ofExcept (g.nodes.toList.zipIdx.mapM fun (n, id) =>
    Resident.prepare plan payload inputs id n)
  pure (plan, actions.map fun act values => withDevice device (act values))

/-- Execute the graph over `α` on resident buffers stored as the CUDA tape stores `α`
(`TensorTransfer.devicePlan?`), returning every output of every node. The checks the module
documentation lists run before the first node, and every buffer a node returns is checked against
its port and the plan before later nodes read it. -/
def Graph.runBuffers {α : Type} [Storage α] [Context α] [TensorTransfer α] (g : Graph)
    (payload : Payload α)
    (inputs : Array Resident) : IO (Array (List Resident)) := do
  let prepared ← g.prepareBuffers payload inputs
  runFrom (Resident.step prepared.1) #[] (g.nodes.toList.zip prepared.2)

/-- Execute the graph as `Graph.runBuffers` does and return the values of its outputs, each node's
outputs released after their last use (`Graph.releases`, from `IR.lastUse`): the table drops a
node's buffers after the last node that reads them, so device memory follows the values still to be
read rather than the depth of the graph, and a buffer an output reads stays. It returns what
`runBuffers` gives at the outputs (`Graph.runOutputs_eq`). -/
def Graph.runOutputs {α : Type} [Storage α] [Context α] [TensorTransfer α] (g : Graph)
    (payload : Payload α) (inputs : Array Resident) : IO (List Resident) := do
  let prepared ← g.prepareBuffers payload inputs
  let values ← runLive (Resident.step prepared.1) g.releases #[] (g.nodes.toList.zip prepared.2)
  g.outputs.toList.mapM (Resident.readRef values)

/-- **Releasing buffers keeps the outputs.** For every graph, payload and inputs, `Graph.runOutputs`
returns what reading the graph's outputs after `Graph.runBuffers` returns, the same values or the
same error: no node reads an entry released before it and no output reads a released entry
(`Graph.not_released`), and a step reads the outputs so far only through its node's references. -/
theorem Graph.runOutputs_eq {α : Type} [Storage α] [Context α] [TensorTransfer α] (g : Graph)
    (payload : Payload α) (inputs : Array Resident) :
    g.runOutputs payload inputs =
      (do g.outputs.toList.mapM (Resident.readRef (← g.runBuffers payload inputs))) := by
  unfold Graph.runOutputs Graph.runBuffers
  simp only [bind_assoc]
  refine congrArg (g.prepareBuffers payload inputs >>= ·) (funext fun prepared => ?_)
  have hsafe := g.not_released
  refine (runFrom_bind_eq_runLive (step := Resident.step prepared.1) (plan := g.releases)
    (reads := fun s : Node × (List Resident → IO (List Resident)) => s.1.reads)
    (fun _ _ _ _ _ h => Resident.step_congr prepared.1 h) _ #[] #[] rfl (fun _ _ => rfl) ?_ _ _
    ?_).symm
  · intro t s hs r hr
    have hn : g.nodes[t]? = some s.1 := by
      rw [← Array.getElem?_toList]
      exact (List.getElem?_zip_eq_some.1 hs).1
    simpa using hsafe.1 t s.1 hn r hr
  · intro v v' _ hv
    refine mapM_congr fun r hr => ?_
    unfold Resident.readRef Ref.read
    rw [hv r.node (hsafe.2 r (Array.mem_toList_iff.1 hr) _)]

/-- Execute the graph with its regions fused: plan them (`Graph.fuse`, each operator with an entry
computing in place the producers that it alone reads, up to `depth` levels deep) and run the planned
graph as `Graph.runOutputs` does, each region one custom node and so, in a native format, one
direct-read kernel. `agrees` says that the scalar's kernel arithmetic computes its own operations,
as `Float32`'s and `Float`'s do (`IR.Fuse.agrees_float32`, `IR.Fuse.agrees_float`), and so the
planned graph evaluates as the graph does (`Graph.eval_fuse`). -/
def Graph.runFused {α : Type} [Storage α] [Context α] [TensorTransfer α] [scalar : Kernel.Scalar α]
    [Op.Capabilities α] (g : Graph) (payload : Payload α) (agrees : Fuse.Agrees scalar.arithmetic)
    (inputs : Array Resident) (depth : Nat := 16) : IO (List Resident) :=
  let planned := g.fuse payload agrees depth
  planned.1.runOutputs planned.2 inputs

end TorchLean.IR
