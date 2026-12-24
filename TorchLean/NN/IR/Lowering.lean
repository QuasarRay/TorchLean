/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Record
public import TorchLean.NN.Sequential

/-!
# Lowering to the verifier IR

`lowerForward` runs a `TorchLean.Program` with the recording interpreter `RecordM`, then builds the
graph of registered operators of the recorded typed graph and checks its structure
(`TorchLean.IR.Graph.check`). A successful result is executable and can be handed to the verifier
passes on graphs of registered operators (`TorchLean.CROWN.Op`), which may reject transfers they do
not support. Its graph returns the recorded graph's typed value at the output on every input
(`lowerForward_eq_ok`), and no theorem relates it to the source program.

The result is a `TorchLean.IR.LoweredGraph`: the graph, its payload, the reference of every recorded
value, the constant nodes that read the model's parameters, each with its slot and role, and the
names of the nodes (`TorchLean.IR.Names`). A program names its steps by running parts of itself
inside named regions (`Ops.scoped`): every node recorded inside a region gets the region's name, and
the constant nodes of a recording with names get the role of the slot they read (`params` for a
trainable or frozen one, `buffers` for a buffer). A recording that opened no region has no names.
`nn.Sequential.forwardNamed` is a model's forward with each layer in the region of its index, the
path PyTorch's `nn.Sequential` gives its children, written by `Names.segment` in digits the kernel
computes in every module; under every interpreter without named regions it is `forward`
(`forwardStateNamed_eq`), and `lowerSequential` lowers it. `LoweredGraph.lift` reads it
with the parameters as graph inputs (`TorchLean.IR.Imported`), in which it runs at every scalar and
trains as an `nn.Layer` (`Imported.layer`). The graph input is node `0`, and the graph has one
output, the lowered output.
-/

@[expose] public section


namespace TorchLean.IR

open TorchLean.Tensor

/-- **The path segment of layer `i`** of a sequence, its decimal digits, as `toString i` writes
them: PyTorch's name of the `i`-th child of an `nn.Sequential`. The digits are computed by
structural recursion from a literal table, so the kernel evaluates them in every module. -/
def Names.segment (i : Nat) : String :=
  String.ofList (go (i + 1) i [])
where
  /-- The decimal digits of `n` before `acc`, most significant first, at most `fuel` of them. -/
  go : (fuel n : Nat) → List Char → List Char
    | 0, _, acc => acc
    | fuel + 1, n, acc =>
      let acc := "0123456789".toList.getD (n % 10) '0' :: acc
      if n < 10 then acc else go fuel (n / 10) acc

/-- The role a constant that reads a slot of a model's state has among the names: `params` for a
trainable or frozen parameter, `buffers` for a buffer. -/
def Names.Role.ofState : StateRole → Names.Role
  | .trainable | .frozen => .params
  | .buffer => .buffers

/-- The names of a lowered recording of `positions` typed values that closed the regions `spans`:
each node gets the regions of the first value it holds that some region names, and each constant
that reads the model's state the role of its slot. A recording that closed no region has none. -/
def LoweredGraph.recordedNames {α : Type} [Storage α] (b : LoweredGraph α) (positions : Nat)
    (spans : Array (Nat × Nat × Names.Frame)) : Names :=
  if spans.isEmpty then {} else
    let named := (Names.ofSpans positions spans).along b.graph.nodes.size positions fun i =>
      (b.refs[i]?.getD ⟨0, 0⟩).node
    b.state.foldl (init := named) fun n read => n.setRole read.node (Names.Role.ofState read.role)

/--
Lower a TorchLean forward model with one distinguished input, supplied as its last argument: the
graph of registered operators of the typed graph that `recordForward` records, after the structural
check `IR.Graph.check`, with the constant nodes that read the parameter slots, each with its role
in `roles` (`nn.Sequential.roles` gives a model's roles; each is frozen by default).

Success means that every encountered operation was supported and that the graph passed the check.
The nodes recorded inside the program's named regions (`Ops.scoped`) carry their names
(`LoweredGraph.recordedNames`).
The lowered graph returns the recorded typed graph's value at the output (`lowerForward_eq_ok`),
and no theorem relates it to the source program. Bounds that `TorchLean.CROWN.Op` computes on
the lowered graph therefore certify the recorded graph, not the model's pure meaning.
-/
@[noinline, nospecialize]
def lowerForward
    {α : Type} [Storage α] [Context α]
    {paramShapes : List Shape} {inShape outShape : Shape}
    (model : Program α (paramShapes ++ [inShape]) outShape)
    (params : TensorPack α paramShapes) (roles : StateRoles paramShapes := .all .frozen) :
    Except String (LoweredGraph α) :=
  match recordForward model params roles with
  | .error e => .error e
  | .ok ⟨st, out⟩ =>
      let r := st.graph.toLoweredGraph (fun _ t => t) #[out.1]
      match r.graph.check with
      | .error e => .error s!"TorchLean→IR: produced an ill-formed graph: {e}"
      | .ok () =>
          let b : LoweredGraph α := { r with state := st.reads.map fun read =>
            { read with node := (r.refs[read.node]?.getD ⟨0, 0⟩).node } }
          .ok { b with names := b.recordedNames st.portArray.size st.spans }

/-- A successful lowering is the graph of registered operators of the graph that `recordForward`
records, and it returns that graph's typed value at the output, for every input. -/
theorem lowerForward_eq_ok
    {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {paramShapes : List Shape} {inShape outShape : Shape}
    {model : Program α (paramShapes ++ [inShape]) outShape}
    {params : TensorPack α paramShapes} {roles : StateRoles paramShapes} {lowered : LoweredGraph α}
    (h : lowerForward model params roles = .ok lowered) :
    ∃ r, recordForward model params roles = .ok r ∧
      lowered.graph = (r.1.graph.toLoweredGraph (fun _ t => t) #[r.2.1]).graph ∧
      lowered.payload = (r.1.graph.toLoweredGraph (fun _ t => t) #[r.2.1]).payload ∧
      ∀ x : Tensor α inShape, lowered.graph.eval lowered.payload [⟨.value inShape, x⟩] =
        .ok [⟨r.1.ports.get r.2.1, Port.Values.get (r.1.graph.eval (fun _ t => t) x) r.2.1⟩] := by
  unfold lowerForward at h
  split at h
  · cases h
  · rename_i st out hr
    dsimp only at h
    split at h
    · cases h
    · injection h with h
      subst h
      exact ⟨⟨st, out⟩, hr, rfl, rfl, fun x => OpGraph.eval_toLoweredGraph _ st.graph #[out.1] x⟩

end TorchLean.IR

namespace TorchLean.nn.Sequential

open TorchLean.Tensor Ops

/-- `forwardState` with the `i`-th layer inside the named region of the layer path segment
`IR.Names.segment (start + i)`, its decimal digits (`Ops.scoped`): the names PyTorch's
`nn.Sequential` gives its children when `start` is `0`. -/
def forwardStateNamed {σ τ : Shape} (model : Sequential σ τ) (start : Nat) {α : Type}
    [TorchLean.Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mode : Mode) (ps : Pack (Ref (m := m) (α := α)) (stateShapes model))
    (x : Ref (m := m) (α := α) σ) : m (Ref (m := m) (α := α) τ) :=
  match model with
  | .id _ => pure x
  | .cons l rest =>
      let (psL, psR) :=
        Pack.split (F := Ref (m := m) (α := α))
          (ss₁ := l.stateShapes) (ss₂ := stateShapes rest) ps
      do
        let y ← Ops.scoped (m := m) (α := α) (.layer (IR.Names.segment start))
          (l.forwardRef (α := α) (m := m) mode psL x)
        l.bufferEffect.observe l.roles mode psL x
        forwardStateNamed rest (start + 1) (α := α) (m := m) mode psR y

/-- Under every interpreter without named regions, the named forward is the forward. -/
theorem forwardStateNamed_eq {σ τ : Shape} (model : Sequential σ τ) (start : Nat) {α : Type}
    [TorchLean.Storage α] [Context α] {m : Type → Type} [Monad m] [self : Ops (m := m) (α := α)]
    (h : self.scope? = none) (mode : Mode) (ps : Pack (Ref (m := m) (α := α)) (stateShapes model))
    (x : Ref (m := m) (α := α) σ) :
    forwardStateNamed model start mode ps x = forwardState model mode ps x := by
  induction model generalizing start with
  | id => rfl
  | cons l rest ih =>
      simp only [forwardStateNamed, forwardState, Ops.scoped_of_none h]
      congr 1; funext y; congr 1; funext _; exact ih _ _ _

/-- The forward of `model` with each layer inside the named region of its index
(`forwardStateNamed` from `0`), as a program on the model's state and its input. Under every
interpreter without named regions it is `forward` (`forwardStateNamed_eq`); the verifier recorder
names each layer's nodes by its index (`TorchLean.IR.lowerSequential`). -/
def forwardNamed {σ τ : Shape} (model : Sequential σ τ) (mode : Mode := .eval)
    {α : Type} [TorchLean.Storage α] [Context α] :
    Program α (stateShapes model ++ [σ]) τ :=
  fun {m} _ _ =>
    CurriedRef.curry (Ref := Ref (m := m) (α := α))
      (ss := stateShapes model ++ [σ]) (β := m (Ref (m := m) (α := α) τ)) (fun args => do
        let (ps, x) := Pack.unsnoc (F := Ref (m := m) (α := α)) (ss := stateShapes model)
          (τ := σ) args
        forwardStateNamed model 0 (α := α) (m := m) mode ps x)

end TorchLean.nn.Sequential

namespace TorchLean.IR

/-- Lower a sequential model at `params` (`lowerForward` of `nn.Sequential.forwardNamed`), with
the model's own roles: every node of layer `i` has the layer path `i`, and every constant that
reads the model's state the role of its slot. -/
def lowerSequential {α : Type} [Storage α] [Context α] {σ τ : Shape} (model : nn.Sequential σ τ)
    (params : TensorPack α (nn.Sequential.stateShapes model)) (mode : nn.Mode := .eval) :
    Except String (LoweredGraph α) :=
  lowerForward (model.forwardNamed mode) params model.roles

end TorchLean.IR
