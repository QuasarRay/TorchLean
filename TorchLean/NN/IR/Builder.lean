/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval

/-!
# Building graphs of registered operators

`Graph.Builder` collects the nodes of an `IR.Graph` in evaluation order, and a node's id is
its position. `input`, `const` and `op` append a graph input, a constant (whose value is the
payload's constant at the node's id) and a registered operator on a list of references. Each
returns the reference of every declared output of the appended node, so later nodes can read every
output of an operator with several outputs. `constValue` appends a constant node and records its
value at the node's id in an array of constants (`Payload.setConst`), so a graph and its constants
are built together and the payload reads them by index (`Payload.withConsts`): looking up a
constant takes constant time however many there are.

Appending checks nothing. `build` returns the graph with its outputs only after the structural check
`Graph.check` accepts it, and `check_build` states that a built graph passes the check. `Graph.mlp`
builds a graph and its payload from a stack of linear layers, with an activation after every layer
but the last, and `Graph.check_mlp` states that it passes the check. Nothing here checks the
payload, the input numbering, or the runtime element types and buffer representations of the ports.
-/

@[expose] public section

namespace TorchLean.IR

/-- `consts` with `some v` at index `n`, every index it adds before `n` holding `none`. -/
def Payload.setConst {β : Type} (consts : Array (Option β)) (n : Nat) (v : β) :
    Array (Option β) :=
  if n < consts.size then consts.set! n (some v)
  else (consts ++ Array.replicate (n - consts.size) none).push (some v)

/-- Entry `m` of `setConst consts n v` is `v` at `m = n` and entry `m` of `consts` elsewhere. -/
@[simp] theorem Payload.getElem?_setConst {β : Type} (consts : Array (Option β)) (n m : Nat)
    (v : β) : ((setConst consts n v)[m]?).join = if m = n then some v else (consts[m]?).join := by
  unfold setConst
  split
  · rename_i h
    simp only [Array.set!, Array.getElem?_setIfInBounds, h, ↓reduceIte]
    by_cases hm : m = n
    · subst hm; simp
    · simp [Ne.symm hm, hm]
  · rename_i h
    rw [Array.getElem?_push]
    simp only [Array.size_append, Array.size_replicate]
    by_cases hm : m = n
    · subst hm
      simp [show consts.size + (m - consts.size) = m by omega]
    · have hmn : m ≠ consts.size + (n - consts.size) := by omega
      simp only [hmn, hm, ↓reduceIte]
      rw [Array.getElem?_append]
      split
      · rfl
      · rw [Array.getElem?_replicate]
        split <;> simp [Array.getElem?_eq_none (by omega : consts.size ≤ m)]

/-- The payload `P` with the constants `consts`, by node id, in front: the constant of node `j` is
entry `j` of `consts` where that entry holds one, and `P`'s otherwise. -/
def Payload.withConsts {α : Type} [Storage α] (P : Payload α)
    (consts : Array (Option (ErasedValue α))) : Payload α :=
  { P with const? := fun j => (consts[j]?.join).or (P.const? j) }

/-- The constant of node `j` in `P.withConsts consts`. -/
@[simp] theorem Payload.const?_withConsts {α : Type} [Storage α] (P : Payload α)
    (consts : Array (Option (ErasedValue α))) (j : Nat) :
    (P.withConsts consts).const? j = (consts[j]?.join).or (P.const? j) := rfl

/-- `withConsts` keeps the custom programs. -/
@[simp] theorem Payload.custom?_withConsts {α : Type} [Storage α] (P : Payload α)
    (consts : Array (Option (ErasedValue α))) :
    (P.withConsts consts).custom? = P.custom? := rfl

/-- The nodes of a graph of registered operators under construction, in evaluation order. -/
structure Graph.Builder where
  /-- The nodes so far. A node's id is its position. -/
  nodes : Array Node := #[]

namespace Graph.Builder

/-- Append node `n` and return the reference of each of its outputs, in order. -/
def add (b : Builder) (n : Node) : Builder × List Ref :=
  (⟨b.nodes.push n⟩, (List.range n.outs.length).map fun k => ⟨b.nodes.size, k⟩)

/-- Append graph input `index`, read at port `p`, and return its reference. -/
def input (b : Builder) (index : Nat) (p : Port) : Builder × Ref :=
  (⟨b.nodes.push (.input index p)⟩, ⟨b.nodes.size, 0⟩)

/-- Append a constant node at port `p`, whose value is the payload's constant at the node's id, and
return its reference. -/
def const (b : Builder) (p : Port) : Builder × Ref :=
  (⟨b.nodes.push (.const p)⟩, ⟨b.nodes.size, 0⟩)

/-- Append a constant node holding `v` and return the constants `consts` with `v` at the node's
id (`Payload.setConst`), with the node's reference. -/
def constValue {α : Type} [Storage α] (b : Builder) (consts : Array (Option (ErasedValue α)))
    (v : ErasedValue α) : Builder × Array (Option (ErasedValue α)) × Ref :=
  (⟨b.nodes.push (.const v.1)⟩, Payload.setConst consts b.nodes.size v, ⟨b.nodes.size, 0⟩)

/-- Append operator `o` on the references `refs`, unchecked, and return the reference of each of its
outputs, in order. -/
def op {ins outs : List Port} (b : Builder) (o : Op ins outs) (refs : List Ref) :
    Builder × List Ref :=
  b.add (.op ⟨ins, outs, o⟩ refs.toArray)

/-- The graph of the nodes with the outputs `outputs`, if the structural check `Graph.check`
accepts it, and the check's first error otherwise. -/
def build (b : Builder) (outputs : Array Ref) : Except String Graph := do
  let g : Graph := ⟨b.nodes, outputs⟩
  g.check
  pure g

/-- A built graph passes the structural check. -/
theorem check_build {b : Builder} {outputs : Array Ref} {g : Graph}
    (h : b.build outputs = .ok g) : g.check = .ok () := by
  unfold build at h
  cases hc : (⟨b.nodes, outputs⟩ : Graph).check with
  | error e => simp [hc, bind, Except.bind] at h
  | ok u =>
      simp only [hc, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
      subst h
      cases u
      exact hc

/-- A built graph has the builder's nodes and the given outputs. -/
theorem build_eq {b : Builder} {outputs : Array Ref} {g : Graph}
    (h : b.build outputs = .ok g) : g = ⟨b.nodes, outputs⟩ := by
  unfold build at h
  cases hc : (⟨b.nodes, outputs⟩ : Graph).check with
  | error e => simp [hc, bind, Except.bind] at h
  | ok u =>
      simp only [hc, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
      exact h.symm

/-- A builder builds the graph of its nodes with the outputs `outputs` when that graph is well
formed. -/
theorem build_ok {b : Builder} {outputs : Array Ref} {g : Graph}
    (hg : (⟨b.nodes, outputs⟩ : Graph) = g) (h : g.WellFormed) : b.build outputs = .ok g := by
  subst hg
  exact Except.bind_eq_ok_iff.2 ⟨(), Graph.check_ok_iff.2 h, rfl⟩

end Graph.Builder

/-- The graph of the linear layers `layers`, in order, with the operator `activation n` on the `n`
outputs of every layer but the last, and its payload: graph input `0` of the first layer's input
width, then per layer its weight and bias as constants and `Op.linear`. The graph's one output is
the last layer's. An error if `layers` is empty or `Graph.check` rejects the graph
(`Graph.check_mlp`), e.g. when a layer's input width is not the previous layer's output width. -/
def Graph.mlp {α : Type} [Storage α] (activation : Nat → Operator)
    (layers : Array (SomeLinear α)) : Except String (Graph × Payload α) := do
  let some first := layers[0]?
    | throw "expected at least one layer"
  let (b, x) := ({} : Graph.Builder).input 0 (.value [first.inDim])
  let (b, C, y) := layers.zipIdx.foldl (init := (b, (#[] : Array (Option (ErasedValue α))), x))
    fun (b, C, x) (l, i) =>
      let (b, C, w) := b.constValue C ⟨.value [l.outDim, l.inDim], l.layer.weight⟩
      let (b, C, c) := b.constValue C ⟨.value [l.outDim], l.layer.bias⟩
      let (b, ys) := b.op
        (Op.linear (lead := []) (inDim := l.inDim) (outDim := l.outDim)) [w, c, x]
      let y := ys.headD x
      if i + 1 < layers.size then
        let (b, zs) := b.add (.op (activation l.outDim) #[y])
        (b, C, zs.headD y)
      else (b, C, y)
  pure (← b.build #[y], ({} : Payload α).withConsts C)

/-- A graph `Graph.mlp` returns passes the structural check. -/
theorem Graph.check_mlp {α : Type} [Storage α] {activation : Nat → Operator}
    {layers : Array (SomeLinear α)} {g : Graph} {P : Payload α}
    (h : Graph.mlp activation layers = .ok (g, P)) : g.check = .ok () := by
  unfold Graph.mlp at h
  split at h
  · dsimp only at h
    obtain ⟨g', hb, hg⟩ := Except.bind_eq_ok_iff.1 h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hg
    exact hg.1 ▸ Graph.Builder.check_build hb
  · simp [throw, throwThe, MonadExceptOf.throw] at h

end TorchLean.IR
