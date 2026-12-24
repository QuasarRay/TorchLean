/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.NN.IR.Replay
public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.NN.Program.Ops.Pure

/-!
# Imported programs as models

A capture document whose program's steps are operator-graph nodes and conversions reads as a model
in two forms. `Imported.bundle` reads it as a bundle at `Float` (`IR.LoweredGraph Float`), the form
CROWN and the exporter read: the program's graph at one scalar (`IR.Program.lowerSteps`, every step
at that one scalar, so a conversion between two value ports of one shape is the identity), its data
inputs renumbered first, in order, each input that the document's `"state"` lists read as a
constant of the state, with the entry's slot, role, name and initial value (the ONNX importer lists
the floating initializers, as `torchlean.onnx` describes), every other constant at a port of the
scalar as its `Float` tensor, and the Boolean, integer and index constants as they are. Initial
values are read from the words of the document or of its tensors file (`IR.Tensors`), as `Float`
tensors, exactly for binary16, bfloat16, binary32 and binary64 values. `Imported.ofDocument` is the
bundle's lifted form (`IR.LoweredGraph.lift`, an `IR.Imported`): the graph with the state, and each
other constant of the scalar as a buffer named `constant j`, as graph inputs after the data inputs,
so that the graph holds no constant of a scalar and runs at every scalar. State that no step reads
has no node in the bundle and is left out.

`Imported.run` runs the lifted graph on given inputs and state through any interpreter of the `Ops`
interface (`IR.Replay.run`): the checked pure interpreter, the eager CPU tape, or the eager CUDA
tape, where every node is recorded and the session's reverse sweep differentiates it, with the
scalar's capability record where the caller knows the scalar.
`Imported.layer σ τ` is the `nn.Layer` of a model with one data input, a value of shape `σ`, and one
output, a value of shape `τ`: its state is the model's state, and its forward is `run` at the
layer's scalar. So `nn.Sequential.fromLayer` of it trains with `Trainer.create` and the session's
optimizers, on the CPU, and on CUDA where every operator of the graph has a CUDA entry
(`LibTorch.OpKernel.ofOp`). `Imported.eval` runs the graph under the checked pure interpreter on
inputs at any value, Boolean, integer or index port, such as token ids.

What runs is the program's graph at the interpreter's scalar, every step at that one scalar, not at
the step's own element type: a binary32 program run at `Float` computes in binary64. A node whose
operator needs a capability of the scalar (`Op.need`: `erf` and the exact GELU need `Erf`) that the
record does not hold, and a custom operator, are errors of `run` (`Replay.node`); `eval` passes the
scalar's record, and `layer`, whose forward pass is generic in the scalar (`nn.Layer.forward`), the
record without capabilities.

`Imported.runLive` is `run` by the replay that releases each node's outputs after their last use
(`IR.Replay.runLive` with `IR.Graph.releases`), and `Imported.run_bind_eq_runLive` proves it
continues as `run` does under every lawful interpreter. `Imported.evalLive`, `eval` by `runLive`, is
`eval`'s compiled form (`Imported.eval_eq_evalLive`, by `@[csimp]`), so evaluating an imported model
on the CPU keeps only the values still to be read.

`Imported.eval_eq_ok_iff`, a corollary of the replay theorem `IR.Replay.run_rel`, proves that `eval`
at a scalar without differentiation metadata succeeds exactly where `IR.Graph.eval` of the graph
succeeds, with the same outputs, none at a frozen or detached port. With `IR.LoweredGraph.run_lift`,
`Imported.eval_lift` proves that a lifted bundle evaluates on its own initial state as the bundle's
graph does, where every read of one slot gives one tensor and the payload has no custom program.
`Imported.value?_bundle` and `Imported.custom?_bundle` prove both of every bundle of a document, so
`Imported.eval_ofDocument` has no such premise. For a program whose steps are all operator-graph
nodes at one scalar `d`, the graph is the one of `IR.Program.graph?`
(`IR.Program.lowerSteps_of_graph?`), whose run at `d` is the program's (`IR.Program.run_graph?_ok`).
-/

@[expose] public section

namespace TorchLean.IR

open Lean

namespace Imported

/-- The shapes of the state, in order. -/
def stateShapes (m : Imported) : List Shape := m.state.map (·.shape)

/-- The initial values of a list of state tensors. -/
def values (l : List State) : TensorPack Float (l.map (·.shape)) :=
  (Pack.fill State.value).reindex State.shape

/-- The roles of a list of state tensors. -/
def roles (l : List State) : StateRoles (l.map (·.shape)) :=
  (Pack.fill State.role).reindex State.shape

/-- The port of output `r` of the graph: the port of an input or constant node, or the port of
the operator's output. -/
def port? (m : Imported) (r : Ref) : Option Port :=
  (m.graph.nodes[r.node]?).bind fun n => n.outs[r.out]?

variable {α : Type} [Storage α] [Context α] {mm : Type → Type} [Monad mm] [Ops mm α]

/-- References of the interpreter as replay values at value ports. -/
def refs : {ss : List Shape} → Pack (Ops.Ref (m := mm) (α := α)) ss → List (Replay.Value mm α)
  | [], .nil => []
  | s :: _, .cons x xs => ⟨⟨.value, s⟩, x⟩ :: refs xs

/-- The graph's outputs on the data inputs `inputs` and the state `state`, in order, run through
the interpreter `mm` (`Replay.run`) with the scalar's capability record `caps`, by default the
record without capabilities, or the first error. -/
def run (m : Imported) (inputs state : List (Replay.Value mm α))
    (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    mm (Except String (List (Replay.Value mm α))) := do
  match ← Replay.run m.graph.nodes (m.payload α) #[] (inputs ++ state).toArray caps with
  | .error e => pure (.error e)
  | .ok values =>
      pure (match m.graph.outputs.toList.mapM (Replay.lookup values) with
        | some ys => .ok ys
        | none => .error "imported program: an output has no value")

/-- `run` by a replay that releases each node's outputs after their last use
(`Replay.runLive` with `Graph.releases`): under an interpreter whose references are values, such
as the checked pure one, memory follows the values still to be read (`run_bind_eq_runLive`). -/
def runLive (m : Imported) (inputs state : List (Replay.Value mm α))
    (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    mm (Except String (List (Replay.Value mm α))) := do
  match ← Replay.runLive m.graph.nodes (m.payload α) m.graph.releases (inputs ++ state).toArray
      caps m.graph.nodes.size #[] with
  | .error e => pure (.error e)
  | .ok values =>
      pure (match m.graph.outputs.toList.mapM (Replay.lookup values) with
        | some ys => .ok ys
        | none => .error "imported program: an output has no value")

/-- **Releasing keeps an imported run.** Under every lawful interpreter, `runLive` continues into
every continuation as `run` does. -/
theorem run_bind_eq_runLive [LawfulMonad mm] (m : Imported)
    (inputs state : List (Replay.Value mm α))
    (caps : Op.Capabilities α) {γ : Type} (K : Except String (List (Replay.Value mm α)) → mm γ) :
    (m.run inputs state caps >>= K) = (m.runLive inputs state caps >>= K) := by
  obtain ⟨hsteps, houts⟩ := m.graph.not_released
  simp only [run, runLive, bind_assoc]
  refine Replay.run_bind_eq_runLive hsteps _ #[] #[] (by simp) rfl (fun _ _ => rfl) _ _
    (fun _ => rfl) (fun v v' _ hv => ?_)
  have : m.graph.outputs.toList.mapM (Replay.lookup v) =
      m.graph.outputs.toList.mapM (Replay.lookup v') :=
    mapM_congr fun r hr => by
      simp only [Replay.lookup, hv r.node (houts r (Array.mem_toList_iff.1 hr) _)]
  simp only [this]

/-- The forward pass of `layer`: `run` on the input and the state, the one output read at a
value port of shape `τ`. An error is reported through `Ops.fail`, and the result is then zeros. -/
def forward (m : Imported) (σ τ : Shape)
    (args : Pack (Ops.Ref (m := mm) (α := α)) (m.stateShapes ++ [σ])) :
    mm (Ops.Ref (m := mm) (α := α) τ) := do
  let (ps, x) := Pack.unsnoc (F := Ops.Ref (m := mm) (α := α)) (ss := m.stateShapes) (τ := σ) args
  let result ← m.run [⟨⟨.value, σ⟩, x⟩] (refs ps)
  match result with
  | .ok [⟨⟨.value, t⟩, y⟩] =>
      if h : t = τ then pure (Ops.Ref.cast h y) else do
        Ops.fail (m := mm) (α := α) s!"imported program: the output has shape {t}, not {τ}"
        nn.functional.full (m := mm) (α := α) τ 0
  | .ok _ => do
      Ops.fail (m := mm) (α := α) "imported program: a layer has one output, a value"
      nn.functional.full (m := mm) (α := α) τ 0
  | .error e => do
      Ops.fail (m := mm) (α := α) e
      nn.functional.full (m := mm) (α := α) τ 0

/-- The program as a layer from a value of shape `σ` to a value of shape `τ`: its state is the
imported state, with its roles and initial values, and its forward is `run` on the input and
the state (`Imported.forward`). An imported program whose data inputs are not one value of shape
`σ`, or whose outputs are not one value of shape `τ`, is refused, and so is one with an operator
that needs a capability of the scalar (`Op.need`, such as `erf` for the exact GELU) or has no rule
(`Op.isRuleAdmissible`): a layer runs at every scalar with the record without capabilities, where
such an operator would fail at every call. `IR.Imported.eval` runs those at a scalar that has the
capability. -/
def layer (m : Imported) (σ τ : Shape) : Except String (nn.Layer σ τ) := do
  unless m.inputs == [.value σ] do
    throw s!"imported program: a layer from {σ} needs one data input, a value of shape {σ}"
  unless m.graph.outputs.size == 1 && (m.graph.outputs[0]?.bind m.port?) == some (.value τ) do
    throw s!"imported program: a layer to {τ} needs one output, a value of shape {τ}"
  for (node, j) in m.graph.nodes.zipIdx do
    if let .op ⟨_, _, o⟩ _ := node then
      unless o.need = .none do
        throw s!"imported program: node {j} ({o.tag}) needs a capability of the scalar \
          ({repr o.need}), which a layer, run at every scalar, does not have; \
          `IR.Imported.eval` runs the program at a scalar that has it"
      unless o.isRuleAdmissible do
        throw s!"imported program: node {j} ({o.tag}) has no rule to run"
  pure {
    kind := "IR.Imported"
    stateShapes := m.stateShapes
    init := .ofTensors (values m.state)
    roles := roles m.state
    forward := fun _ {α} _ _ {mm} _ _ =>
      CurriedRef.curry (Ref := Ops.Ref (m := mm) (α := α)) (ss := m.stateShapes ++ [σ])
        (β := mm (Ops.Ref (m := mm) (α := α) τ)) (forward m σ τ) }

/-- An erased value at a value, index, Boolean or integer port as a value of the checked pure
interpreter (`Ops (Except String) α`), whose references and data are tensors. -/
def toPure : ErasedValue α → Except String (Replay.Value (Except String) α)
  | ⟨⟨.value, s⟩, x⟩ => pure ⟨⟨.value, s⟩, (x : Tensor α s)⟩
  | ⟨⟨.index bounds, s⟩, x⟩ => pure ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => pure ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => pure ⟨⟨.integer signed width, s⟩, x⟩
  | _ => throw "imported program: a frozen or detached input"

/-- A value of the checked pure interpreter at a value, index, Boolean or integer port as an
erased value. -/
def ofPure : Replay.Value (Except String) α → Except String (ErasedValue α)
  | ⟨⟨.value, s⟩, x⟩ => pure ⟨⟨.value, s⟩, (x : Tensor α s)⟩
  | ⟨⟨.index bounds, s⟩, x⟩ => pure ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => pure ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => pure ⟨⟨.integer signed width, s⟩, x⟩
  | _ => throw "imported program: a frozen or detached output"

/-- The graph's outputs at the scalar `α` under the checked pure interpreter, on the data inputs
`inputs` (at their ports) and the state `state` (values, in order): `run` at
`Ops (Except String) α` with the scalar's capabilities (`Op.Capabilities α`), which fails at an
operator with no rule or an argument outside its rule's domain. -/
def eval [caps : Op.Capabilities α] (m : Imported) (inputs : List (ErasedValue α))
    (state : List (Σ s : Shape, Tensor α s)) : Except String (List (ErasedValue α)) := do
  let xs ← inputs.mapM toPure
  let ys ← (← m.run (mm := Except String) xs (state.map fun ⟨s, x⟩ =>
    (⟨⟨.value, s⟩, x⟩ : Replay.Value (Except String) α)) caps)
  ys.mapM ofPure

/-- `eval` by `runLive`, its compiled form (`eval_eq_evalLive`). -/
def evalLive [caps : Op.Capabilities α] (m : Imported) (inputs : List (ErasedValue α))
    (state : List (Σ s : Shape, Tensor α s)) : Except String (List (ErasedValue α)) := do
  let xs ← inputs.mapM toPure
  let ys ← (← m.runLive (mm := Except String) xs (state.map fun ⟨s, x⟩ =>
    (⟨⟨.value, s⟩, x⟩ : Replay.Value (Except String) α)) caps)
  ys.mapM ofPure

/-- **Evaluating with releases is evaluating.** For every imported model, inputs and state,
`evalLive` returns what `eval` returns, so it is `eval`'s compiled form. -/
@[csimp] theorem eval_eq_evalLive : @eval = @evalLive := by
  funext α _ _ caps m inputs state
  simp only [eval, evalLive]
  refine congrArg (inputs.mapM toPure >>= ·) (funext fun xs => ?_)
  exact run_bind_eq_runLive m xs _ caps _

section Theorems

open Replay

/-- An input that `toPure` reads is the erasure of its value. -/
theorem toPure_erase {v : ErasedValue α} {w : Replay.Value (Except String) α}
    (h : toPure v = .ok w) : w.erase = v := by
  rcases v with ⟨⟨k, s⟩, x⟩
  cases k <;> (try cases ‹Port.Role›) <;>
    simp [toPure, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
    (subst h; rfl)

/-- `toPure` reads every input at a value, index, Boolean or integer port. -/
theorem toPure_isOk {v : ErasedValue α} (h : v.1.kind ≠ .frozen ∧ v.1.kind ≠ .detached) :
    ∃ w, toPure v = .ok w := by
  rcases v with ⟨⟨k, s⟩, x⟩
  cases k <;> (try cases ‹Port.Role›) <;> simp_all [toPure, pure, Except.pure]

/-- `ofPure` reads a value exactly at a port other than a frozen or detached one, as its erasure. -/
theorem ofPure_eq_ok {w : Replay.Value (Except String) α} {y : ErasedValue α} :
    ofPure w = .ok y ↔ w.erase = y ∧ y.1.kind ≠ .frozen ∧ y.1.kind ≠ .detached := by
  rcases w with ⟨⟨k, s⟩, x⟩
  cases k <;> (try cases ‹Port.Role›) <;>
    simp [ofPure, Value.erase, eraseSlot, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
  all_goals (rintro rfl; simp [Port.Kind.frozen, Port.Kind.detached, Port.Kind.value])

/-- `ofPure` reads a list of values exactly where none is at a frozen or detached port, as their
erasures. -/
theorem mapM_ofPure_eq_ok {ws : List (Replay.Value (Except String) α)} {ys : List (ErasedValue α)} :
    ws.mapM ofPure = .ok ys ↔
      ws.map Value.erase = ys ∧ ∀ y ∈ ys, y.1.kind ≠ .frozen ∧ y.1.kind ≠ .detached := by
  rw [List.mapM_eq_ok_iff_forall₂]
  induction ws generalizing ys with
  | nil => cases ys <;> simp
  | cons w ws ih =>
      cases ys with
      | nil => simp
      | cons y ys =>
          rw [List.forall₂_cons, ofPure_eq_ok, ih]
          simp only [List.map_cons, List.cons.injEq, List.mem_cons, forall_eq_or_imp]
          tauto

/-- **Imported models evaluate as their graphs.** At a scalar without differentiation metadata
(`Algebraic.detach?` is `none`), on data inputs at no frozen or detached port and any state, `eval`
succeeds with `ys` exactly where `Graph.eval` of the graph with the native constants succeeds on the
data inputs followed by the state, with outputs `ys`, none of them at a frozen or detached port. -/
theorem eval_eq_ok_iff (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    (m : Imported) {inputs : List (ErasedValue α)}
    (hin : ∀ v ∈ inputs, v.1.kind ≠ .frozen ∧ v.1.kind ≠ .detached)
    (state : List (Σ s : Shape, Tensor α s)) (ys : List (ErasedValue α)) :
    m.eval inputs state = .ok ys ↔
      m.graph.eval (m.payload α) (inputs ++ state.map fun x => ⟨.value x.1, x.2⟩) = .ok ys ∧
        ∀ y ∈ ys, y.1.kind ≠ .frozen ∧ y.1.kind ≠ .detached := by
  obtain ⟨xs, hxs⟩ : ∃ xs, inputs.mapM toPure = .ok xs := by
    obtain ⟨xs, hxs⟩ := List.exists_mapM_eq_ok_iff.2 fun v hv => toPure_isOk (hin v hv)
    exact ⟨xs, hxs⟩
  have hxe : xs.map Value.erase = inputs := by
    have := List.mapM_eq_ok_iff_forall₂.1 hxs
    clear hxs hin
    induction this with
    | nil => rfl
    | cons h _ ih => simp [toPure_erase h, ih]
  have hall : (xs ++ state.map fun x => (⟨⟨.value, x.1⟩, x.2⟩ : Replay.Value (Except String) α)
      ).toArray.toList.map Value.erase = inputs ++ state.map fun x => ⟨.value x.1, x.2⟩ := by
    simp [hxe, Value.erase, eraseSlot]
  obtain ⟨h₁, h₂⟩ := Replay.run_rel hdetach (g := m.graph) (payload := m.payload α)
    (fun _ _ _ _ _ _ => rfl)
    (xs ++ state.map fun x => (⟨⟨.value, x.1⟩, x.2⟩ : Replay.Value (Except String) α)).toArray
  rw [hall] at h₁ h₂
  unfold eval run Graph.eval
  simp only [hxs, bind, Except.bind]
  constructor
  · intro h
    revert h₁ h
    cases Replay.run m.graph.nodes (m.payload α) #[]
      (xs ++ state.map fun x => (⟨⟨.value, x.1⟩, x.2⟩ : Replay.Value (Except String) α)).toArray
      caps with
    | error e => simp
    | ok r =>
      cases r with
      | error e => simp [pure, Except.pure]
      | ok V =>
        intro h₁ h
        obtain ⟨W, hW, hrel⟩ := h₁ V rfl
        have hlr := mapM_lookup_rel (rel_iff.2 hrel) m.graph.outputs.toList
        simp only [pure, Except.pure] at h
        cases hl : List.mapM (lookup V) m.graph.outputs.toList with
        | none => simp [hl] at h
        | some ys' =>
          rw [hl] at hlr
          simp only [hl] at h
          obtain ⟨hys, hk⟩ := mapM_ofPure_eq_ok.1 h
          have hread : m.graph.outputs.toList.mapM (fun r => Ref.read W r) =
              .ok (ys'.map Value.erase) := by
            revert hlr
            cases m.graph.outputs.toList.mapM (fun r => Ref.read W r) <;> simp [Except.toOption]
            intro h; rw [h]
          refine ⟨?_, hk⟩
          rw [hW]
          simp only [hread, hys]
  · rintro ⟨h, hk⟩
    revert h
    cases hW : m.graph.run (m.payload α) (inputs ++ state.map fun x => ⟨.value x.1, x.2⟩) with
    | error e => simp
    | ok W =>
      intro h
      obtain ⟨V, hV, hrel⟩ := h₂ W hW
      have hlr := mapM_lookup_rel (rel_iff.2 hrel) m.graph.outputs.toList
      simp only at h
      rw [h] at hlr
      obtain ⟨ys', hl, hys⟩ : ∃ ys', m.graph.outputs.toList.mapM (lookup V) = some ys' ∧
          ys'.map Value.erase = ys := by
        revert hlr
        cases m.graph.outputs.toList.mapM (lookup V) <;> simp [Except.toOption]
      rw [hV]
      simp only [pure, Except.pure, hl]
      exact mapM_ofPure_eq_ok.2 ⟨hys, hk⟩

end Theorems

/-- The `Float` tensor of a value of the reference runtime: each entry converted to binary64
(`Machine.castTensor`, exact from binary16, bfloat16 and binary32) and read from its words. -/
def floats (v : Program.Value .reference) : Except String (Σ s : Shape, Tensor Float s) := do
  let ⟨d, s, x⟩ ← v.entries
  let (y, _) ← Program.Machine.castTensor .reference d (DType.binary .binary64) .nearest x
  let entries :=
    @Tensor.toArray _ (Program.Machine.reference.entryStorage (DType.binary .binary64)) s y
  let bits ← entries.mapM fun e =>
    Reference.write (DType.binary .binary64)
      (cast (Program.entry_reference (DType.binary .binary64)) e)
  let values := bits.map fun w => Float.ofBits w.toUInt64
  if h : values.size = Shape.size s then pure ⟨s, Tensor.ofArray values h⟩
  else throw "imported program: a value has the wrong number of entries"

/-- A tensor of a capture document, in the form `loadValue` reads, as a `Float` tensor. A binary32
or binary64 tensor that is an entry of `tensors` with words of its own format's width is read from
the entry's bytes, one machine word per element, and every other tensor through `loadValue` and
`floats`. -/
def loadFloats (value : Json) (tensors : Tensors := ∅) :
    Except String (Σ s : Shape, Tensor Float s) := do
  let type ← tensorType value
  let direct := type.scalar == some (.binary .binary32) || type.scalar == some (.binary .binary64)
  match ← value.getObjVal? "bits", direct with
  | .str name, true => do
      let e ← tensors.entry "tensor.bits" type name
      let s := type.port.shape
      let width := e.dtype.bits / 8
      unless e.data.size = width * Shape.size s do
        throw s!"imported program: the tensor {name} has {e.data.size} bytes, not \
          {width * Shape.size s}"
      pure ⟨s, Tensor.ofFlatFn fun i =>
        if width = 4 then (Float32.ofBits (Bytes.uint32LE e.data (4 * i.val))).toFloat
        else Float.ofBits (Bytes.uint64LE e.data (8 * i.val))⟩
  | _, _ => do floats (← loadValue .reference value tensors)

/-- The names of the steps of a capture document's artifact (`IR.Names`), none where it has none. -/
def documentNames (document : Json) : Except String Names :=
  match (document.getObjValD "artifact").getObjVal? "names" with
  | .ok json => Names.ofJson json
  | .error _ => pure {}

/-- What step `j` of a program gives a bundle, its operator-graph node being `n`: the node of the
bundle's graph, its constant, and its read of the state. An input that `state` lists is a constant
read of its slot, the entry's position, and any other input is its position in `data`. -/
def bundleStep (P : Program.Payload .reference) (state : List (Nat × State)) (data : List Nat) :
    Node × Nat → Except String (Node × Option (ErasedValue Float) × Option StateRead)
  | (.input k port, j) =>
      match state.findIdx? (·.1 == k) with
      | some slot => do
          let some (_, e) := state[slot]? | throw "imported program: no state entry"
          unless port.shape = e.shape ∧ port.kind.isScalar = true do
            throw s!"imported program: state {e.name} is read at another port"
          pure (.const port, some ⟨⟨.value, e.shape⟩, e.value⟩,
            some { node := j, slot, role := e.role, name := e.name })
      | none => pure (.input (data.idxOf k) port, none, none)
  | (.const port, j) => do
      let some v := P.const? j | throw s!"imported program: constant {j} has no value"
      if port.kind.isScalar then
        let ⟨s, x⟩ ← floats v
        pure (.const port, some ⟨⟨.value, s⟩, x⟩, none)
      else
        let native : Native ← v.toErased none
        pure (.const port, native.at Float, none)
  | (n, _) => pure (n, none, none)

/-- The bundle of a capture document at `Float` (`IR.load`, then `IR.Program.lowerSteps`), with the
state its `"state"` lists (`stateInputs`), each tensor read from the document or from `tensors`, the
entries of its tensors file. The inputs not listed are the data inputs, renumbered in order. An
input that the state lists is a constant of the state, with the entry's slot (its position in the
list), role, name and value. A constant at a value, frozen or detached port holds its `Float`
tensor, and every other constant its native value. Node `j` of the graph is step `j` of the program
(`bundleStep`), so the artifact's names are the graph's. A program with a step that has no node at
one scalar, a listed input that is not read at a port of the scalar of the entry's shape, a data
input not read by exactly one input step, or a constant without a value is refused. -/
def bundle (document : Json) (tensors : Tensors := ∅) : Except String (LoweredGraph Float) := do
  let (p, P) ← IR.load document (tensors := tensors)
  let steps ← p.lowerSteps
  let state ← (← stateInputs document p.arity).mapM fun e => do
    let ⟨shape, value⟩ ← loadFloats e.value tensors
    pure (e.input, ({ name := e.name, shape, role := e.role, value } : State))
  let data := (List.range p.arity).filter (· ∉ state.map (·.1))
  -- Node `j` is step `j`, so the artifact's names (`IR.Names`) are the graph's.
  let names ← documentNames document
  let parts ← steps.toList.zipIdx.mapM (bundleStep P state data)
  unless parts.countP (fun s => s.1 matches .input ..) = data.length do
    throw "imported program: each data input is read by one input step"
  let nodes := (parts.map (·.1)).toArray
  let consts := (parts.map (·.2.1)).toArray
  pure { graph := { nodes, outputs := p.outputs }, payload := { const? := fun j => consts[j]?.join
  },
         state := (parts.filterMap (·.2.2)).toArray, names }

/-- A step that reads the state is a constant node at a port of the scalar, at its own position,
whose constant is the tensor of the slot it reads. -/
private theorem bundleStep_read {P : Program.Payload .reference} {state : List (Nat × State)}
    {data : List Nat} {n m : Node} {j : Nat} {c : Option (ErasedValue Float)} {r : StateRead}
    (h : bundleStep P state data (n, j) = .ok (m, c, some r)) :
    r.node = j ∧ ∃ port k e, state[r.slot]? = some (k, e) ∧ m = .const port ∧
      port.shape = e.shape ∧ port.kind.isScalar = true ∧ c = some ⟨⟨.value, e.shape⟩, e.value⟩ := by
  cases n with
  | input k port =>
      simp only [bundleStep] at h
      split at h
      · rename_i slot _
        split at h
        · rename_i k' e he
          split at h
          · rename_i hp
            simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq]
              at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact ⟨rfl, port, k', e, he, rfl, hp.1, hp.2, rfl⟩
          · simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
        · simp [throw, throwThe, MonadExceptOf.throw] at h
      · simp [pure, Except.pure] at h
  | const port =>
      simp only [bundleStep] at h
      split at h
      · split at h
        · obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
          simp [pure, Except.pure] at h
        · obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
          simp [pure, Except.pure] at h
      · simp [throw, throwThe, MonadExceptOf.throw] at h
  | op => simp [bundleStep, pure, Except.pure] at h

/-- The payload of a bundle of a document holds no custom program. -/
theorem custom?_bundle {document : Json} {tensors : Tensors} {b : LoweredGraph Float}
    (h : bundle document tensors = .ok b) (j : Nat) : b.payload.custom? j = none := by
  unfold bundle at h
  obtain ⟨⟨p, P⟩, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨steps, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨entries, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨state, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨names, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨parts, -, h⟩ := Except.bind_eq_ok_iff.1 h
  split at h
  · cases h
    rfl
  · cases h

/-- **Every read of one slot of a document's state gives one tensor**, the slot's initial value. -/
theorem value?_bundle {document : Json} {tensors : Tensors} {b : LoweredGraph Float}
    (h : bundle document tensors = .ok b) :
    ∀ r ∈ b.state, ∀ r' ∈ b.state, r.slot = r'.slot → b.value? r.node = b.value? r'.node := by
  unfold bundle at h
  obtain ⟨⟨p, P⟩, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨steps, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨entries, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨state, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨names, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨parts, hparts, h⟩ := Except.bind_eq_ok_iff.1 h
  split at h
  swap
  · cases h
  cases h
  -- A read of the bundle's state gives the initial value of its slot.
  have key : ∀ r ∈ parts.filterMap (·.2.2), ∃ k e, state[r.slot]? = some (k, e) ∧
      LoweredGraph.value? (α := Float)
        { graph := { nodes := (parts.map (·.1)).toArray, outputs := p.outputs },
          payload := { const? := fun j => (parts.map (·.2.1)).toArray[j]?.join },
          state := (parts.filterMap (·.2.2)).toArray, names } r.node =
        some ⟨e.shape, e.value⟩ := by
    intro r hr
    obtain ⟨⟨m, c, o⟩, hmem, ho⟩ := List.mem_filterMap.1 hr
    obtain rfl : o = some r := ho
    obtain ⟨i, hi, hget⟩ := List.getElem_of_mem hmem
    have hrel := List.forall₂_getElem? (List.mapM_eq_ok_iff_forall₂.1 hparts) i
    rw [List.getElem?_eq_getElem hi, hget, List.getElem?_zipIdx] at hrel
    cases hs : steps.toList[i]? with
    | none => rw [hs] at hrel; cases hrel
    | some n =>
        rw [hs] at hrel
        simp only [Option.map_some, Nat.zero_add] at hrel
        cases hrel with
        | some hstep =>
            obtain ⟨hnode, port, k, e, he, rfl, hshape, hkind, rfl⟩ := bundleStep_read hstep
            refine ⟨k, e, he, ?_⟩
            have hat : parts[i]? = some (.const port, some ⟨⟨.value, e.shape⟩, e.value⟩, some r) :=
            by
              rw [List.getElem?_eq_getElem hi, hget]
            simp only [LoweredGraph.value?, hnode, List.getElem?_toArray, List.getElem?_map, hat,
              Option.map_some, Option.join_some]
            obtain ⟨kind, s⟩ := port
            simp only at hshape hkind
            subst hshape
            rcases kind with (_ | _ | _) | _ | _ | _ <;>
              simp [Port.Kind.isScalar] at hkind <;>
              simp [Port.read, Port.scalarTensor?, pure, Except.pure, Except.toOption]
  intro r hr r' hr' hslot
  obtain ⟨k, e, he, hv⟩ := key r (by simpa using hr)
  obtain ⟨k', e', he', hv'⟩ := key r' (by simpa using hr')
  rw [hslot, he'] at he
  cases he
  rw [hv, hv']

/-- The imported program of a capture document (`bundle`), in its lifted form
(`LoweredGraph.lift`): its graph with the state, and each other constant of the scalar as a buffer
named `constant j`, as graph inputs after the data inputs. -/
def ofDocument (document : Json) (tensors : Tensors := ∅) : Except String Imported := do
  (← bundle document tensors).lift

/-- **A lifted bundle evaluates as the bundle's graph.** Where `b.lift = .ok m`, every read of one
slot gives one tensor and the payload holds no custom program, on data inputs `xs` at no frozen or
detached port, one per data input, `m.eval` at `Float` on its own initial state succeeds with `ys`
exactly where `Graph.eval` of the bundle's graph with its payload does, with outputs `ys`, none of
them at a frozen or detached port. -/
theorem eval_lift {b : LoweredGraph Float} {m : Imported} (h : b.lift = .ok m)
    (hcustom : ∀ j, b.payload.custom? j = none)
    (hslot : ∀ r ∈ b.state, ∀ r' ∈ b.state, r.slot = r'.slot → b.value? r.node = b.value? r'.node)
    {xs : List (ErasedValue Float)} (hxs : xs.length = b.graph.arity)
    (hin : ∀ v ∈ xs, v.1.kind ≠ .frozen ∧ v.1.kind ≠ .detached) (ys : List (ErasedValue Float)) :
    m.eval xs (m.state.map fun e => ⟨e.shape, e.value⟩) = .ok ys ↔
      b.graph.eval b.payload xs = .ok ys ∧ ∀ y ∈ ys, y.1.kind ≠ .frozen ∧ y.1.kind ≠ .detached := by
  rw [eval_eq_ok_iff rfl m hin]
  have hout : m.graph.outputs = b.graph.outputs := by
    unfold LoweredGraph.lift at h
    obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
    cases h
    rfl
  have hrun := LoweredGraph.run_lift h hcustom hslot hxs
  simp only [List.map_map, Function.comp_def]
  refine and_congr_left fun _ => ?_
  unfold Graph.eval
  rw [hout]
  constructor
  · intro he
    obtain ⟨W, hW, he⟩ := Except.bind_eq_ok_iff.1 he
    exact Except.bind_eq_ok_iff.2 ⟨W, (hrun W).1 hW, he⟩
  · intro he
    obtain ⟨W, hW, he⟩ := Except.bind_eq_ok_iff.1 he
    exact Except.bind_eq_ok_iff.2 ⟨W, (hrun W).2 hW, he⟩

/-- **An imported document evaluates as its graph.** Where the document's bundle is `b` and its
lifted form is `m`, on data inputs `xs` at no frozen or detached port, one per data input, `m.eval`
at `Float` on its own initial state succeeds with `ys` exactly where the evaluation of the bundle's
graph does, none of `ys` at a frozen or detached port. -/
theorem eval_ofDocument {document : Json} {tensors : Tensors} {b : LoweredGraph Float} {m :
Imported}
    (hb : bundle document tensors = .ok b) (h : ofDocument document tensors = .ok m)
    {xs : List (ErasedValue Float)} (hxs : xs.length = b.graph.arity)
    (hin : ∀ v ∈ xs, v.1.kind ≠ .frozen ∧ v.1.kind ≠ .detached) (ys : List (ErasedValue Float)) :
    m.eval xs (m.state.map fun e => ⟨e.shape, e.value⟩) = .ok ys ↔
      b.graph.eval b.payload xs = .ok ys ∧ ∀ y ∈ ys, y.1.kind ≠ .frozen ∧ y.1.kind ≠ .detached := by
  simp only [ofDocument, hb, bind, Except.bind] at h
  exact eval_lift h (custom?_bundle hb) (value?_bundle hb) hxs hin ys

end Imported

end TorchLean.IR
