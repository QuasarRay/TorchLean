/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Imported
public import TorchLean.NN.ScalarTrainer.EagerOps

/-!
# Running a capture document's program on an eager session

`runOnSession α encode config document` runs the program of a capture document on its arguments
on an eager session of any device (`Session.Config.backend`: the CPU, or CUDA through LibTorch), at
the host float `α`, `Float32` or `Float`, and reads back the outputs of every step as words. The
program is read as a model (`IR.Imported.ofDocument`: every step a node of one graph at one scalar,
node `j` being step `j`), its arguments and its lifted constants are uploaded as the session's
inputs through `encode`, and every node is recorded on the session's tape through the `Ops`
interface (`IR.Replay.run`), so each operator runs on the capsule the session's profile selects for
it. Nothing here differs between devices: the device is the session's.

`StepWords` holds what a run gives back: the element types, shapes and words of each step's outputs,
and the program's outputs as the tensors of a capture document (`IR.tensorToJson`), value outputs in
the element type `d` of the program's scalar. An output at an index port has no words: a step with
one gives back none, and a program that returns one is refused.
-/

@[expose] public section

namespace TorchLean.IR

open Lean

/-- What a run on a session gives back: the element types, shapes and words of the outputs of every
step, in step order, `none` at a step with an output of index tuples, which has no words, and the
program's outputs as the JSON of tensors. -/
structure StepWords where
  /-- The element types, shapes and words of each step's outputs, `none` where one has no words. -/
  steps : Array (Option (List (DType × Shape × Array Nat)))
  /-- The program's outputs as the tensors of a capture document. -/
  outputs : Json

section Session

variable (α : Type) [Storage α] [Context α] [TensorTransfer α] [Numeric.HostFloat α]
  [Op.Capabilities α]

/-- The interchange words of a tensor of the host float `α`. -/
def hostWords {s : Shape} (t : Tensor α s) : Array Nat :=
  (Tensor.toArray t).map fun x => (Numeric.Word.toBits x).toNat

/-- The element type, shape and words of one value of a replay on a session: a value or a
detached tensor at the element type `d` of the session's scalar, Booleans as `0` and `1`, integer
words as their unsigned words; a frozen argument as the value it holds. An index tuple has no
words. -/
def slotWords (session : Session α) (d : DType) :
    (p : Port) → Replay.Slot (SessionM α) α p → IO (DType × Shape × Array Nat)
  | ⟨.value, s⟩, x => return (d, s, hostWords α (← session.getValue x))
  | ⟨.detached, s⟩, x => return (d, s, hostWords α (← session.getValue x))
  | ⟨.frozen, s⟩, .ref x => return (d, s, hostWords α (← session.getValue x))
  | ⟨.frozen, s⟩, .data x => return (d, s, hostWords α (← x.read session))
  | ⟨.bool, s⟩, x => do
      let t ← x.read session
      return (.bool, s, (Tensor.toArray t).map fun b => if b then 1 else 0)
  | ⟨.integer signed width, s⟩, x => do
      let t ← x.read session
      return (.integer signed (some width), s, (Tensor.toArray t).map (·.toNat))
  | ⟨.index _, _⟩, _ => throw <| IO.userError "run: an index output has no words"

/-- A replay value of the session from an argument of the reference runtime: a tensor of the
scalar uploaded as an input through `encode`, a Boolean or integer tensor as data. -/
def argumentValue (session : Session α) (encode : Float → α) (v : Program.Value .reference) :
    IO (Replay.Value (SessionM α) α) := do
  match v.type.port.kind with
  | .value | .frozen | .detached =>
      let ⟨s, x⟩ ← IO.ofExcept (Imported.floats v)
      return ⟨⟨.value, s⟩, ← session.input (Tensor.map encode x)⟩
  | .bool | .integer .. =>
      match ← IO.ofExcept (v.toErased none : Except String Native) with
      | ⟨⟨.bool, s⟩, x⟩ => return ⟨⟨.bool, s⟩, Ops.dataConst x⟩
      | ⟨⟨.integer signed width, s⟩, x⟩ => return ⟨⟨.integer signed width, s⟩, Ops.dataConst x⟩
      | _ => throw <| IO.userError "run: an argument of no tensor port"
  | .index _ => throw <| IO.userError "run: an index argument has no form on a session"

/-- **Run the program of a capture document on an eager session**: the session of `config` at
`α` without gradients, the document's arguments and lifted constants uploaded through `encode`,
every node recorded through `IR.Replay.run`, and the outputs of every step read back at the
element type `d` of the program's scalar. `nospecialize` keeps the replay from being compiled
once for each scalar. -/
@[nospecialize]
def runOnSession (encode : Float → α) (config : Session.Config) (d : DType) (document : Json) :
    IO StepWords := do
  let m ← IO.ofExcept (Imported.ofDocument document)
  let args ← IO.ofExcept (loadArguments .reference document)
  let session ← Session.create (α := α) config (gradEnabled := false)
  let xs ← args.toList.mapM (argumentValue α session encode)
  let state ← m.state.mapM fun e => do
    return (⟨⟨.value, e.shape⟩, ← session.input (Tensor.map encode e.value)⟩ :
      Replay.Value (SessionM α) α)
  let values ← match ← (Replay.run m.graph.nodes (m.payload α) #[] (xs ++ state).toArray
      inferInstance).run session with
    | .error e => throw <| IO.userError s!"run: {e}"
    | .ok values => pure values
  let words (v : Replay.Value (SessionM α) α) := slotWords α session d v.1 v.2
  let steps ← values.mapM fun outs => do
    let some outs := outs.mapM id
      | throw <| IO.userError "run: a step has an output without a value"
    if outs.any (·.1.kind matches .index _) then pure none else some <$> outs.mapM words
  let outputs ← m.graph.outputs.mapM fun r => do
    let some v := Replay.lookup values r
      | throw <| IO.userError s!"run: the output {r.node}.{r.out} has no value"
    let (e, s, w) ← words v
    pure (tensorToJson e s w)
  return { steps, outputs := .arr outputs }

end Session

end TorchLean.IR
