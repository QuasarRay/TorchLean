/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Replay
public import TorchLean.NN.ScalarTrainer.GraphOps
public import TorchLean.NN.TypedGraph.GraphM.FDeriv

/-!
# The typed view of a graph

`Graph.typedWith g P inputs out τ` is the typed graph (`TorchLean.TypedGraph`) that the replay of
the IR graph `g` with the payload `P` records in the typed graph builder: `Replay.run` through the
builder's `Ops` instance (`TorchLean.NN.ScalarTrainer.GraphOps`), from the graph inputs `inputs`,
lowered by `TypedGraph.lower` with output `out` of `g`, a value of shape `τ`, as its output
(`Typed.build`). The scalar's capability record is the one that `Graph.eval` reads. `Graph.typed g P
Γ τ out` takes the inputs `Γ` of the typed graph as the graph inputs, each a value
(`Typed.valueInputs`). The typed view fails where the replay does: at a custom node, at an operator
that the scalar has no rule for, has no forward-mode rule or has an output other than one value
(the typed graph builder records only those), at a reference to no earlier output or an input at
another port, and where output `out` is not a value of shape `τ`. Recording skips the rules'
value-domain checks, which `Graph.eval` runs.

Two theorems, for every graph:

* `Graph.typedWith_forward`: at a scalar without differentiation metadata (`Algebraic.detach?` is
  `none`), where the typed view is `G` and `Graph.eval` succeeds on graph inputs that the replay's
  inputs hold in the context of the inputs `x` at the environment `d`, output `out` of the
  evaluation is `G.forward x d`. `Graph.typed_forward` is its case for value inputs, on the inputs
  as erased values (`Typed.erasedInputs`).
* `Graph.typedWith_smooth`: over `ℝ`, where every operator node whose one output is a value is
  smooth (`Graph.Smooth`, `Op.Smooth`) and every operator node reads its inputs with their tangents
  (`Graph.ReadsLive`: no detached input port, and every frozen input port reads a constant node at
  a frozen port), the typed view is a smooth graph: the replay keeps smoothness
  (`Typed.build_keepsSmooth`, `TypedGraph.GraphM.KeepsSmooth`). So the reverse-mode theorems of the
  typed graphs apply to IR graphs: `Graph.typedWith_vjp_eq_fderiv` (the reverse pass is the adjoint
  of the derivative of the output), `Graph.typedWith_backpropVec_eq_fderiv` (the same for the
  whole trace), and `Graph.typed_vjp_eq_fderiv`, stated on `Graph.eval` at `ℝ`: where it succeeds
  at every input with output `F x`, the reverse pass is the adjoint of the derivative of `F`.

The proof relates the replay to `Graph.run` node by node (`Typed.node_rel`, `Typed.run_rel`). A
replayed value holds an erased value in the context of a builder state, the inputs and then the
value of every recorded node (`Typed.ctxOf`, `Typed.erase`), and recording a node only appends to
that context, so what a value holds stays held. The value of a recorded operator node is its rule's
forward map on the arguments it resolves, which hold what `Graph.eval` decodes
(`Typed.args_rel`).
-/

@[expose] public section

namespace TorchLean.IR

namespace Typed

open TypedGraph TypedGraph.GraphM

variable {α Δ : Type} [Storage α] {Γ : List Shape}

section Context

variable [Context α]

/-- The typed graph builder over the inputs `Γ` and the environment `Δ`, in which a graph is
replayed. -/
abbrev M (α Δ : Type) [Storage α] (Γ : List Shape) : Type → Type :=
  WithData α Δ Γ

/-- A value of the replay into the typed graph builder with its port: a variable of the builder at
a value or detached port, a variable or data of the environment at a frozen port, data of the
environment at an index, Boolean or integer port. -/
abbrev Value (α Δ : Type) [Storage α] [Context α] (Γ : List Shape) : Type :=
  Replay.Value (M α Δ Γ) α

end Context

/-- The tensor that the variable `v` names in a context whose entries, inputs then nodes, are
`ctx`: the entry at its id, where it has the variable's shape. -/
def varTensor (ctx : Array (SomeTensor α)) {s : Shape} (v : Var s) : Option (Tensor α s) :=
  ctx[v.id]?.bind fun t => if h : t.shape = s then some (t.cast h) else none

/-- The variable at position `i` of a context names the entry there. -/
theorem varTensor_ofTensor {ctx : Array (SomeTensor α)} {s : Shape} {v : Var s} {t : Tensor α s}
    (h : ctx[v.id]? = some (SomeTensor.ofTensor t)) : varTensor ctx v = some t := by
  simp [varTensor, h, SomeTensor.cast_self]

/-- A variable names a tensor of a context exactly where the entry at its id is that tensor. -/
theorem varTensor_eq_some {ctx : Array (SomeTensor α)} {s : Shape} {v : Var s} {t : Tensor α s} :
    varTensor ctx v = some t ↔ ctx[v.id]? = some (SomeTensor.ofTensor t) := by
  refine ⟨fun h => ?_, varTensor_ofTensor⟩
  unfold varTensor at h
  cases hc : ctx[v.id]? with
  | none => simp [hc] at h
  | some u =>
      rw [hc] at h
      by_cases hs : u.shape = s
      · simp only [Option.bind_some, hs, ↓reduceDIte, Option.some.injEq] at h
        subst h
        exact congrArg some (SomeTensor.ofTensor_cast u hs).symm
      · simp [hs] at h

/-- What a variable names in a context, it names in every extension of the context. -/
theorem varTensor_append {ctx : Array (SomeTensor α)} {s : Shape} {v : Var s} {t : Tensor α s}
    (h : varTensor ctx v = some t) (more : Array (SomeTensor α)) :
    varTensor (ctx ++ more) v = some t := by
  rw [varTensor_eq_some] at h ⊢
  rw [Array.getElem?_append_left (Array.getElem?_eq_some_iff.1 h).1, h]

/-- The entry of an erased pack at the position of a typed index is the tensor there. -/
theorem erase_getElem? {shapes : List Shape} (xs : TensorPack α shapes) {s : Shape}
    (i : Idx shapes s) :
    (TensorPack.erase xs)[i.pos.val]? = some (SomeTensor.ofTensor (TensorPack.getIdx xs i)) := by
  rw [Array.getElem?_eq_getElem (by rw [TensorPack.size_erase]; exact i.pos.isLt),
    TensorPack.get_erase xs i.pos]
  simp only [TensorPack.getIdx, SomeTensor.ofTensor_castShape]

/-- A variable that resolves to the index `i` of the context names the tensor of the pack there. -/
theorem varTensor_of_toIdx {ss : SnocList Shape} {shapes : ContextShapes Γ ss}
    (xs : TensorPack α (Γ ++ ss)) {s : Shape} {v : Var s} {i : Idx (Γ ++ ss) s}
    (h : Var.toIdx shapes v = .ok i) :
    varTensor (TensorPack.erase xs) v = some (TensorPack.getIdx xs i) := by
  have hid : i.pos.val = v.id := by
    unfold Var.toIdx at h
    dsimp only at h
    split_ifs at h
    cases h
    rfl
  apply varTensor_ofTensor
  rw [← hid]
  exact erase_getElem? xs i

variable [Context α]

/-- The erased value that a value of the replay holds in a context whose entries are `ctx`, at the
environment `d`: the tensor its variable names (`varTensor`), or its data at `d`, at its port. -/
def erase (ctx : Array (SomeTensor α)) (d : Δ) : Value α Δ Γ → Option (ErasedValue α)
  | ⟨⟨.value, s⟩, v⟩ => (varTensor ctx v).map fun t => ⟨.value s, t⟩
  | ⟨⟨.frozen, s⟩, .data f⟩ => some ⟨.frozen s, f d⟩
  | ⟨⟨.frozen, s⟩, .ref v⟩ => (varTensor ctx v).map fun t => ⟨.frozen s, t⟩
  | ⟨⟨.detached, s⟩, v⟩ => (varTensor ctx v).map fun t => ⟨.detached s, t⟩
  | ⟨⟨.index bounds, s⟩, f⟩ => some ⟨.index bounds s, f d⟩
  | ⟨⟨.bool, s⟩, f⟩ => some ⟨.bool s, f d⟩
  | ⟨⟨.integer signed width, s⟩, f⟩ => some ⟨.integer signed width s, f d⟩

/-- What a value holds in a context, it holds in every extension of the context. -/
theorem erase_append {ctx : Array (SomeTensor α)} {d : Δ} {v : Value α Δ Γ}
    {w : ErasedValue α} (h : erase ctx d v = some w) (more : Array (SomeTensor α)) :
    erase (ctx ++ more) d v = some w := by
  rcases v with ⟨⟨k, s⟩, x⟩
  cases k with
  | scalar r =>
      cases r with
      | value =>
          simp only [erase, Option.map_eq_some_iff] at h ⊢
          obtain ⟨t, ht, rfl⟩ := h
          exact ⟨t, varTensor_append ht more, rfl⟩
      | frozen =>
          cases x with
          | data f => exact h
          | ref x =>
              simp only [erase, Option.map_eq_some_iff] at h ⊢
              obtain ⟨t, ht, rfl⟩ := h
              exact ⟨t, varTensor_append ht more, rfl⟩
      | detached =>
          simp only [erase, Option.map_eq_some_iff] at h ⊢
          obtain ⟨t, ht, rfl⟩ := h
          exact ⟨t, varTensor_append ht more, rfl⟩
  | index => exact h
  | bool => exact h
  | integer => exact h

/-- A value of the replay holds an erased value at its own port. -/
theorem erase_port {ctx : Array (SomeTensor α)} {d : Δ} {p : Port} {x : Replay.Slot (M α Δ Γ) α p}
    {w : ErasedValue α} (h : erase ctx d ⟨p, x⟩ = some w) : ∃ y, w = ⟨p, y⟩ := by
  rcases p with ⟨k, s⟩
  cases k with
  | scalar r =>
      cases r with
      | value =>
          simp only [erase, Option.map_eq_some_iff] at h
          obtain ⟨t, -, rfl⟩ := h
          exact ⟨t, rfl⟩
      | frozen =>
          cases x with
          | data f => exact ⟨f d, (Option.some.inj h).symm⟩
          | ref x =>
              simp only [erase, Option.map_eq_some_iff] at h
              obtain ⟨t, -, rfl⟩ := h
              exact ⟨t, rfl⟩
      | detached =>
          simp only [erase, Option.map_eq_some_iff] at h
          obtain ⟨t, -, rfl⟩ := h
          exact ⟨t, rfl⟩
  | index => exact ⟨x d, (Option.some.inj h).symm⟩
  | bool => exact ⟨x d, (Option.some.inj h).symm⟩
  | integer => exact ⟨x d, (Option.some.inj h).symm⟩

/-- A value of the replay that holds `w` reads at port `p` exactly where `w` does, and the slot it
reads holds the tensor that `w` reads as. -/
theorem read_rel {ctx : Array (SomeTensor α)} {d : Δ} {v : Value α Δ Γ} {w : ErasedValue α}
    (hv : erase ctx d v = some w) {p : Port} {x : Replay.Slot (M α Δ Γ) α p}
    (hx : Replay.read p v = some x) :
    ∃ y, Port.read p w = .ok y ∧ erase ctx d ⟨p, x⟩ = some ⟨p, y⟩ := by
  rcases p with ⟨k, s⟩
  rcases v with ⟨⟨k', t⟩, v⟩
  cases k <;> (try cases ‹Port.Role›) <;> cases k' <;> (try cases ‹Port.Role›) <;>
    simp only [Replay.read] at hx
  all_goals first
    | (simp at hx; done)
    | (split at hx
       · rename_i h
         cases h
         cases hx
         obtain ⟨y, rfl⟩ := erase_port hv
         first
           | exact ⟨y, Port.read_self _ _, hv⟩
           | (refine ⟨y, by simp [Port.read, pure, Except.pure], ?_⟩
              simpa [erase] using hv)
       · simp at hx)

/-- The slot of a value of the replay that holds the tensor `y` at port `p`, resolved against the
context of a pack `xs` whose entries are `ctx`, reads as `y`, at a scalar without differentiation
metadata, where `ResolvedArgs.read` detaches frozen and detached inputs. -/
theorem slot_rel (hdetach : Algebraic.detach? (α := α) = none) {d : Δ} {ss : SnocList Shape}
    {shapes : ContextShapes Γ ss} {xs : TensorPack α (Γ ++ ss)} {p : Port}
    {x : Replay.Slot (M α Δ Γ) α p} {y : p.Carrier α}
    (hx : erase (TensorPack.erase xs) d ⟨p, x⟩ = some ⟨p, y⟩)
    {ps : List Port} {rest : Args α Δ ps} {r : ResolvedArgs α Δ (Γ ++ ss) (p :: ps)}
    (hr : resolve shapes (p :: ps) (x, rest) = .ok r) :
    (ResolvedArgs.read (.ofPack xs) d (p :: ps) r).1 = y := by
  rw [resolve_cons] at hr
  obtain ⟨r₁, hr₁, hr⟩ := Except.bind_eq_ok_iff.1 hr
  obtain ⟨r₂, -, hr⟩ := Except.bind_eq_ok_iff.1 hr
  cases hr
  simp only [ResolvedArgs.read]
  replace hr := hr₁
  have hd : ∀ {s : Shape} (z : Tensor α s), Tensor.detach z = z := fun z => by
    simp only [Tensor.detach, hdetach]
  rcases p with ⟨k, s⟩
  cases k with
  | scalar role =>
      cases role with
      | value =>
          simp only [Port.Slot.mapM] at hr
          simp only [erase, Option.map_eq_some_iff, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
          obtain ⟨t, ht, rfl⟩ := hx
          rw [varTensor_of_toIdx xs hr] at ht
          exact Option.some.inj ht
      | frozen =>
          cases x with
          | data f =>
              simp only [Port.Slot.mapM, pure, Except.pure] at hr
              cases hr
              simp only [erase, Option.some.injEq, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
              simp only [hd]
              exact hx
          | ref v =>
              simp only [Port.Slot.mapM, bind, Except.bind, pure, Except.pure] at hr
              cases hi : Var.toIdx shapes v with
              | error e => simp [hi] at hr
              | ok i =>
                  simp only [hi, Except.ok.injEq] at hr
                  subst hr
                  simp only [erase, Option.map_eq_some_iff, Sigma.mk.inj_iff, heq_eq_eq,
                    true_and] at hx
                  obtain ⟨t, ht, rfl⟩ := hx
                  rw [varTensor_of_toIdx xs hi] at ht
                  simp only [hd, Tape.TensorLookup.read_ofPack]
                  exact Option.some.inj ht
      | detached =>
          simp only [Port.Slot.mapM] at hr
          simp only [erase, Option.map_eq_some_iff, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
          obtain ⟨t, ht, rfl⟩ := hx
          rw [varTensor_of_toIdx xs hr] at ht
          simp only [hd, Tape.TensorLookup.read_ofPack]
          exact Option.some.inj ht
  | index =>
      simp only [Port.Slot.mapM, pure, Except.pure] at hr
      cases hr
      simp only [erase, Option.some.injEq, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
      exact hx
  | bool =>
      simp only [Port.Slot.mapM, pure, Except.pure] at hr
      cases hr
      simp only [erase, Option.some.injEq, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
      exact hx
  | integer =>
      simp only [Port.Slot.mapM, pure, Except.pure] at hr
      cases hr
      simp only [erase, Option.some.injEq, Sigma.mk.inj_iff, heq_eq_eq, true_and] at hx
      exact hx

/-- Values of the replay that hold erased values `ws` read as the arguments of the ports `ps`, and,
resolved against the context of a pack `xs` whose entries are `ctx`, give the values that the ports
decode `ws` to, at a scalar without differentiation metadata. -/
theorem args_rel (hdetach : Algebraic.detach? (α := α) = none) {d : Δ} {ss : SnocList Shape}
    {shapes : ContextShapes Γ ss} {xs : TensorPack α (Γ ++ ss)} :
    ∀ (ps : List Port) (vs : List (Value α Δ Γ)) (ws : List (ErasedValue α)),
      List.Forall₂ (fun v w => erase (TensorPack.erase xs) d v = some w) vs ws →
      ∀ a, Replay.args ps vs = some a → ∀ r, resolve shapes ps a = .ok r →
        Port.Values.ofErased ps ws = .ok (ResolvedArgs.read (.ofPack xs) d ps r)
  | [], [], [], .nil, a, _, r, _ => rfl
  | [], _ :: _, _, _, a, ha, _, _ => by simp [Replay.args] at ha
  | _ :: _, [], _, _, a, ha, _, _ => by simp [Replay.args] at ha
  | p :: ps, v :: vs, w :: ws, .cons hvw hvws, a, ha, r, hr => by
      simp only [Replay.args, bind, Option.bind] at ha
      cases hx : Replay.read p v with
      | none => simp [hx] at ha
      | some x =>
          simp only [hx] at ha
          cases hrest : Replay.args ps vs with
          | none => simp [hrest] at ha
          | some rest =>
              simp only [hrest, pure] at ha
              obtain rfl := Option.some.inj ha
              obtain ⟨y, hy, hxy⟩ := read_rel hvw hx
              have h₀ := slot_rel hdetach hxy hr
              rw [resolve_cons] at hr
              obtain ⟨r₁, hr₁, hr⟩ := Except.bind_eq_ok_iff.1 hr
              obtain ⟨r₂, hr₂, hr⟩ := Except.bind_eq_ok_iff.1 hr
              cases hr
              have ih := args_rel hdetach ps vs ws hvws rest hrest r₂ hr₂
              simp only [Port.Values.ofErased, hy, ih, bind, Except.bind, pure, Except.pure]
              exact congrArg Except.ok (Prod.ext h₀.symm rfl)

/-- The entries of the context of a builder state on the inputs `x` at the environment `d`: the
inputs, then the value of every recorded node. -/
def ctxOf (st : StateWith α Δ Γ) (x : TensorPack α Γ) (d : Δ) : Array (SomeTensor α) :=
  TensorPack.erase (st.data.eval x d)

omit [Context α] in
/-- The context of a state has one entry per input and recorded node. -/
theorem size_ctxOf (st : StateWith α Δ Γ) (x : TensorPack α Γ) (d : Δ) :
    (ctxOf st x d).size = Γ.length + st.nodeShapes.length := by
  rw [ctxOf, TensorPack.size_erase, List.length_append, SnocList.length_toList]

omit [Context α] in
/-- Recording a node appends its value on the context to the context. -/
theorem ctxOf_snoc (st : StateWith α Δ Γ) {s : Shape} (n : Tape.NodeData α Δ (Γ ++ st.nodeShapes) s)
    (x : TensorPack α Γ) (d : Δ) :
    ctxOf ({ nodeShapes := st.nodeShapes.snoc s
             data := .snoc st.data n
             randomCounter := st.randomCounter
             shapes := st.shapes.push s } : StateWith α Δ Γ) x d =
      ctxOf st x d ++ #[SomeTensor.ofTensor (n.forward (st.data.eval x d) d)] := by
  simp only [ctxOf, Tape.GraphData.eval, TensorPack.erase_cast, TensorPack.erase_snoc,
    Array.push_eq_append]


/-- Outputs of the replay that agree row by row with evaluated ones in a context: each replayed
output is present and holds the evaluated one there. -/
def RowsRel (ctx : Array (SomeTensor α)) (d : Δ) (V : Array (List (Option (Value α Δ Γ))))
    (W : Array (List (ErasedValue α))) : Prop :=
  List.Forall₂ (List.Forall₂ fun o w => o.bind (erase ctx d) = some w) V.toList W.toList

/-- Outputs that agree in a context agree in every extension of it. -/
theorem RowsRel.append {ctx : Array (SomeTensor α)} {d : Δ}
    {V : Array (List (Option (Value α Δ Γ)))} {W : Array (List (ErasedValue α))}
    (h : RowsRel ctx d V W) (more : Array (SomeTensor α)) : RowsRel (ctx ++ more) d V W :=
  h.imp fun _ _ => List.Forall₂.imp fun o _ hw => by
    cases o with
    | none => simp at hw
    | some v => exact erase_append hw more

omit [Context α] in
/-- A step of a builder followed by a continuation succeeds where both do, in turn. -/
theorem run_bind_ok {β γ : Type} {m : M α Δ Γ β} {f : β → M α Δ Γ γ} {st st'' : StateWith α Δ Γ}
    {c : γ} (h : (m >>= f).run st = .ok (c, st'')) :
    ∃ b st', m.run st = .ok (b, st') ∧ (f b).run st' = .ok (c, st'') := by
  rw [StateT.run_bind] at h
  cases hm : m.run st with
  | error e => rw [hm] at h; cases h
  | ok p => rw [hm] at h; exact ⟨p.1, p.2, rfl, h⟩

/-- Placing a tensor at a port records a constant node at a value or detached port and records
nothing at the other ports, and the placed value holds the tensor at the port. -/
theorem place_run {p : Port} {t : p.Carrier α} {st st' : StateWith α Δ Γ} {w : Value α Δ Γ}
    (h : (Replay.place (m := M α Δ Γ) p t).run st = .ok (w, st')) (x : TensorPack α Γ) (d : Δ) :
    (∃ more, ctxOf st' x d = ctxOf st x d ++ more) ∧ erase (ctxOf st' x d) d w = some ⟨p, t⟩ := by
  rcases p with ⟨k, s⟩
  have hconst : ∀ {t : Tensor α s} {v : Var s} {st' : StateWith α Δ Γ},
      (GraphM.const (Δ := Δ) (Γ := Γ) t).run st = .ok (v, st') →
      (∃ more, ctxOf st' x d = ctxOf st x d ++ more) ∧
        ctxOf st' x d = ctxOf st x d ++ #[SomeTensor.ofTensor t] ∧
        v.id = (ctxOf st x d).size := by
    intro t v st' h
    rw [GraphM.const, push_run] at h
    cases h
    refine ⟨⟨_, ctxOf_snoc st (constNode t) x d⟩, ctxOf_snoc st (constNode t) x d, ?_⟩
    rw [size_ctxOf]
  cases k with
  | scalar r =>
      cases r with
      | value =>
          obtain ⟨v, st₁, h₁, h₂⟩ := run_bind_ok h
          cases h₂
          obtain ⟨hext, hctx, hid⟩ := hconst h₁
          refine ⟨hext, ?_⟩
          simp only [erase, Option.map_eq_some_iff]
          refine ⟨t, varTensor_ofTensor ?_, rfl⟩
          rw [hctx, hid]
          simp
      | frozen =>
          cases h
          exact ⟨⟨#[], by simp⟩, rfl⟩
      | detached =>
          obtain ⟨v, st₁, h₁, h₂⟩ := run_bind_ok h
          cases h₂
          obtain ⟨hext, hctx, hid⟩ := hconst h₁
          refine ⟨hext, ?_⟩
          simp only [erase, Option.map_eq_some_iff]
          refine ⟨t, varTensor_ofTensor ?_, rfl⟩
          rw [hctx, hid]
          simp
  | index => cases h; exact ⟨⟨#[], by simp⟩, rfl⟩
  | bool => cases h; exact ⟨⟨#[], by simp⟩, rfl⟩
  | integer => cases h; exact ⟨⟨#[], by simp⟩, rfl⟩

/-- **One node of the replay in the typed graph builder.** Where the replay of node `n` succeeds
with the capability record `caps`, `n` is a graph input read at its port, which records nothing; a
constant of the payload placed at its port (`Replay.place`); or an admissible operator with one
value output whose rule at `caps` has a forward-mode rule, recorded as the node of its rule on the
resolved arguments (`GraphM.opNode`), whose variable is the one output. -/
theorem node_run [caps : Op.Capabilities α] {P : Payload α}
    {V : Array (List (Option (Value α Δ Γ)))} {j : Nat} {inputs : Array (Value α Δ Γ)} {n : Node}
    {st st' : StateWith α Δ Γ} {outs : List (Option (Value α Δ Γ))}
    (h : (Replay.node P V j inputs caps n).run st = .ok (.ok outs, st')) :
    (∃ k p v x, n = .input k p ∧ inputs[k]? = some v ∧ Replay.read p v = some x ∧
      outs = [some ⟨p, x⟩] ∧ st' = st) ∨
    (∃ p c t w, n = .const p ∧ P.const? j = some c ∧ p.read c = .ok t ∧
      (Replay.place (m := M α Δ Γ) p t).run st = .ok (w, st') ∧ outs = [some w]) ∨
    (∃ (ins : List Port) (s : Shape) (op : Op ins [.value s]) (refs : Array Ref)
      (vs : List (Value α Δ Γ)) (a : GraphM.Args α Δ ins) (rule : Op.Rule α ins [.value s])
      (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α [.value s])
      (units : Port.Tangents α []) (xs : GraphM.ResolvedArgs α Δ (Γ ++ st.nodeShapes) ins),
      n = .op ⟨ins, [.value s], op⟩ refs ∧ refs.toList.mapM (Replay.lookup V) = some vs ∧
      Replay.args ins vs = some a ∧ op.isRuleAdmissible = true ∧ op.rule? = some rule ∧
      rule.jvp? = some jvp ∧ GraphM.resolve st.shapes ins a = .ok xs ∧
      outs = [some ⟨⟨.value, s⟩, (⟨Γ.length + st.nodeShapes.length⟩ : Var s)⟩] ∧
      st' = { nodeShapes := st.nodeShapes.snoc s
              data := .snoc st.data (GraphM.opNode rule jvp units xs)
              randomCounter := st.randomCounter
              shapes := st.shapes.push s }) := by
  cases n with
  | input k p =>
      left
      simp only [Replay.node] at h
      cases hv : inputs[k]? with
      | none => simp [hv, StateT.run, pure, StateT.pure, Except.pure] at h
      | some v =>
          simp only [hv] at h
          cases hx : Replay.read p v with
          | none => simp [hx, StateT.run, pure, StateT.pure, Except.pure] at h
          | some x =>
              simp only [hx, StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
                Prod.mk.injEq] at h
              obtain ⟨rfl, rfl⟩ := h
              exact ⟨k, p, v, x, rfl, hv, hx, rfl, rfl⟩
  | const p =>
      right; left
      simp only [Replay.node] at h
      cases hc : P.const? j with
      | none => simp [hc, StateT.run, pure, StateT.pure, Except.pure] at h
      | some c =>
          simp only [hc] at h
          cases ht : p.read c with
          | error e => simp [ht, StateT.run, pure, StateT.pure, Except.pure] at h
          | ok t =>
              simp only [ht] at h
              obtain ⟨w, st₁, h₁, h₂⟩ := run_bind_ok h
              simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
                Prod.mk.injEq] at h₂
              obtain ⟨rfl, rfl⟩ := h₂
              exact ⟨p, c, t, w, rfl, rfl, ht, h₁, rfl⟩
  | op o refs =>
      right; right
      rcases o with ⟨ins, outs', op⟩
      simp only [Replay.node] at h
      cases hm : refs.toList.mapM (Replay.lookup V) with
      | none => simp [hm, StateT.run, pure, StateT.pure, Except.pure] at h
      | some vs =>
        simp only [hm] at h
        cases ha : Replay.args ins vs with
        | none => simp [ha, StateT.run, pure, StateT.pure, Except.pure] at h
        | some a =>
          simp only [ha] at h
          cases hra : op.isRuleAdmissible with
          | false => simp [hra, StateT.run, pure, StateT.pure, Except.pure] at h
          | true =>
            simp only [hra, Bool.not_true, Bool.false_eq_true, ite_false] at h
            by_cases havail : op.need.Available caps
            · simp only [Replay.supported?, havail, ↓reduceDIte] at h
              obtain ⟨gs, st₁, h₁, h₂⟩ := run_bind_ok h
              simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
                Prod.mk.injEq] at h₂
              obtain ⟨rfl, rfl⟩ := h₂
              change (GraphM.applyAll (Γ := Γ) (supported := ⟨caps, havail⟩) op a).run st =
                _ at h₁
              rcases outs' with _ | ⟨⟨k, s⟩, _ | ⟨q, qs⟩⟩
              · simp [GraphM.applyAll, StateT.run, StateT.lift, MonadExcept.throw, throwThe,
                  MonadExceptOf.throw, bind, Except.bind] at h₁
              · cases k with
                | scalar r =>
                    cases r with
                    | value =>
                        change ((fun v => (v, ())) <$> GraphM.apply (Γ := Γ)
                          (supported := ⟨caps, havail⟩) op a).run st = _ at h₁
                        rw [StateT.run_map] at h₁
                        cases happ : (GraphM.apply (Γ := Γ) (supported := ⟨caps, havail⟩) op
                            a).run st with
                        | error e => simp [happ] at h₁
                        | ok p =>
                          rcases p with ⟨v, st₂⟩
                          rw [happ] at h₁
                          cases h₁
                          obtain ⟨rule, jvp, units, xs, -, hspec, hjvp, hres, rfl, rfl⟩ :=
                            GraphM.apply_run_ok (supported := ⟨caps, havail⟩) op a happ
                          exact ⟨ins, s, op, refs, vs, a, rule, jvp, units, xs, rfl, hm, ha, hra,
                            hspec, hjvp, hres, rfl, rfl⟩
                    | frozen => simp [GraphM.applyAll, StateT.run, StateT.lift,
                        MonadExcept.throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h₁
                    | detached => simp [GraphM.applyAll, StateT.run, StateT.lift,
                        MonadExcept.throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h₁
                | index => simp [GraphM.applyAll, StateT.run, StateT.lift, MonadExcept.throw,
                    throwThe, MonadExceptOf.throw, bind, Except.bind] at h₁
                | bool => simp [GraphM.applyAll, StateT.run, StateT.lift, MonadExcept.throw,
                    throwThe, MonadExceptOf.throw, bind, Except.bind] at h₁
                | integer => simp [GraphM.applyAll, StateT.run, StateT.lift, MonadExcept.throw,
                    throwThe, MonadExceptOf.throw, bind, Except.bind] at h₁
              · simp [GraphM.applyAll, StateT.run, StateT.lift, MonadExcept.throw, throwThe,
                  MonadExceptOf.throw, bind, Except.bind] at h₁
            · simp [Replay.supported?, havail, StateT.run, pure, StateT.pure,
                Except.pure] at h

/-- **One recorded operator node, evaluated.** For an operator node that the replay recorded on the
values `vs` it read from replayed outputs `V` (`node_run`), where `Graph.eval`'s evaluation of the
node succeeds after outputs `W` that `V` hold in the context of a state, at a scalar without
differentiation metadata: the references read values that decode to the arguments that the
recorded node reads in that context, and the one output is the value output of the rule's forward
map on them. -/
theorem node_op_eval (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {P : Payload α} {x : TensorPack α Γ} {d : Δ} {ws : List (ErasedValue α)}
    {V : Array (List (Option (Value α Δ Γ)))} {W : Array (List (ErasedValue α))}
    {st : StateWith α Δ Γ} (hVW : RowsRel (ctxOf st x d) d V W) {ins : List Port} {s : Shape}
    {op : Op ins [.value s]} {refs : Array Ref} {vs : List (Value α Δ Γ)}
    {a : GraphM.Args α Δ ins} {rule : Op.Rule α ins [.value s]}
    {xs : GraphM.ResolvedArgs α Δ (Γ ++ st.nodeShapes) ins}
    (hm : refs.toList.mapM (Replay.lookup V) = some vs) (ha : Replay.args ins vs = some a)
    (hra : op.isRuleAdmissible = true) (hspec : op.rule? = some rule)
    (hres : GraphM.resolve st.shapes ins a = .ok xs) {j : Nat} {ys : List (ErasedValue α)}
    (heval : (Node.op ⟨ins, [.value s], op⟩ refs).eval P ws W j = .ok ys) :
    ∃ values, refs.toList.mapM (·.read W) = .ok values ∧
      Port.Values.ofErased ins values =
        .ok (GraphM.ResolvedArgs.read (.ofPack (st.data.eval x d)) d ins xs) ∧
      ys = [⟨.value s,
        (rule.forward (GraphM.ResolvedArgs.read (.ofPack (st.data.eval x d)) d ins xs)).1⟩] := by
  simp only [Node.eval] at heval
  rw [evalOp.eq_2 _ _ _ _ _ _ _ (IR.not_custom_of_isRuleAdmissible hra)] at heval
  obtain ⟨values, xs', rule', -, hin', hx', hr, -, rfl⟩ := Op.invoke_eq_ok heval
  obtain rfl : rule' = rule := Option.some.inj (hr.symm.trans hspec)
  have hvs := Replay.mapM_lookup_forall₂ hVW refs.toList hm hin'
  have hxs := args_rel hdetach (shapes := st.shapes) (xs := st.data.eval x d) ins vs values hvs
    a ha xs hres
  rw [hx'] at hxs
  obtain rfl := Except.ok.inj hxs
  exact ⟨values, hin', hx', rfl⟩

/-- **One node of the typed view.** From a state whose context holds the graph inputs `ws` in the
replay's inputs and the evaluated outputs `W` in the replayed ones `V`, at a scalar without
differentiation metadata and with the scalar's capability record, where the replay of node `n` in
the typed graph builder and its evaluation both succeed, the replay extends the context and its
outputs hold the evaluated ones there. -/
theorem node_rel (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {P : Payload α} {x : TensorPack α Γ} {d : Δ} {inputs : Array (Value α Δ Γ)}
    {ws : List (ErasedValue α)} {V : Array (List (Option (Value α Δ Γ)))}
    {W : Array (List (ErasedValue α))} {st : StateWith α Δ Γ}
    (hin : List.Forall₂ (fun v w => erase (ctxOf st x d) d v = some w) inputs.toList ws)
    (hVW : RowsRel (ctxOf st x d) d V W) (j : Nat) (n : Node)
    {outs : List (Option (Value α Δ Γ))} {st' : StateWith α Δ Γ}
    (hrun : (Replay.node P V j inputs caps n).run st = .ok (.ok outs, st'))
    {ys : List (ErasedValue α)} (heval : n.eval P ws W j = .ok ys) :
    (∃ more, ctxOf st' x d = ctxOf st x d ++ more) ∧
      List.Forall₂ (fun o w => o.bind (erase (ctxOf st' x d) d) = some w) outs ys := by
  rcases node_run hrun with ⟨k, p, v, xv, rfl, hv, hx, rfl, rfl⟩ |
    ⟨p, c, t, w, rfl, hc, ht, h₁, rfl⟩ |
    ⟨ins, s, op, refs, vs, a, rule, jvp, units, xs, rfl, hm, ha, hra, hspec, -, hres, rfl, rfl⟩
  · have hk := List.forall₂_getElem? hin k
    rw [Array.getElem?_toList, hv] at hk
    simp only [Node.eval] at heval
    cases hw : ws[k]? with
    | none => rw [hw] at hk; cases hk
    | some w =>
        rw [hw] at hk
        have hvw : erase (ctxOf st' x d) d v = some w := by cases hk; assumption
        obtain ⟨y, hy, hxy⟩ := read_rel hvw hx
        simp only [hw, hy, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at heval
        subst heval
        exact ⟨⟨#[], by simp⟩, .cons (by simpa using hxy) .nil⟩
  · simp only [Node.eval, hc, ht, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at heval
    subst heval
    obtain ⟨hext, hw⟩ := place_run h₁ x d
    exact ⟨hext, .cons (by simpa using hw) .nil⟩
  · obtain ⟨-, -, -, rfl⟩ := node_op_eval hdetach hVW hm ha hra hspec hres heval
    refine ⟨⟨_, ctxOf_snoc st _ x d⟩, ?_⟩
    rw [ctxOf_snoc]
    refine .cons ?_ .nil
    simp only [Option.bind_some, erase, Option.map_eq_some_iff]
    refine ⟨_, varTensor_ofTensor ?_, rfl⟩
    rw [← size_ctxOf st x d]
    simp [GraphM.opNode_forward]

/-- **The typed view, node by node.** From a state whose context holds the graph inputs `ws` in the
replay's inputs and the evaluated outputs `W` in the replayed ones `V`, one per node before node
`V.size`, at a scalar without differentiation metadata and with the scalar's capability record,
where the replay of the remaining nodes in the typed graph builder and their evaluation both
succeed, the replayed outputs hold the evaluated ones in the final context. -/
theorem run_rel (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {nodes : Array Node} {P : Payload α} {x : TensorPack α Γ} {d : Δ}
    {inputs : Array (Value α Δ Γ)} {ws : List (ErasedValue α)} :
    ∀ (k : Nat) (V : Array (List (Option (Value α Δ Γ)))) (W : Array (List (ErasedValue α)))
      (st : StateWith α Δ Γ), nodes.size - V.size = k → V.size = W.size →
      List.Forall₂ (fun v w => erase (ctxOf st x d) d v = some w) inputs.toList ws →
      RowsRel (ctxOf st x d) d V W →
      ∀ {V' : Array (List (Option (Value α Δ Γ)))} {st' : StateWith α Δ Γ},
        (Replay.run nodes P V inputs caps).run st = .ok (.ok V', st') →
      ∀ {W' : Array (List (ErasedValue α))},
        runFrom (Node.eval P ws) W (nodes.toList.drop V.size) = .ok W' →
        RowsRel (ctxOf st' x d) d V' W'
  | 0, V, W, st, hk, _, _, hVW, V', st', hrun, W', heval => by
      rw [Replay.run_of_le _ _ _ _ _ (by omega)] at hrun
      simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
        Prod.mk.injEq] at hrun
      obtain ⟨rfl, rfl⟩ := hrun
      rw [List.drop_eq_nil_of_le (by simp; omega), runFrom_nil] at heval
      cases heval
      exact hVW
  | k + 1, V, W, st, hk, hsize, hin, hVW, V', st', hrun, W', heval => by
      have hlt : V.size < nodes.size := by omega
      rw [Replay.run_of_lt _ _ _ _ _ hlt] at hrun
      obtain ⟨r, st₁, h₁, h₂⟩ := run_bind_ok hrun
      cases r with
      | error e =>
          simp [StateT.run, pure, StateT.pure, Except.pure] at h₂
      | ok outs =>
          have hdrop := List.drop_eq_getElem_cons (l := nodes.toList) (i := V.size)
            (by simpa using hlt)
          rw [hdrop, runFrom_cons] at heval
          obtain ⟨ys, hys, heval⟩ := Except.bind_eq_ok_iff.1 heval
          rw [← hsize] at hys
          obtain ⟨⟨more, hmore⟩, hout⟩ :=
            node_rel hdetach hin hVW V.size _ h₁ (by simpa using hys)
          refine run_rel hdetach k (V.push outs) (W.push ys) st₁ (by simp; omega)
            (by simp [hsize]) ?_ ?_ h₂ (by simpa using heval)
          · rw [hmore]
            exact hin.imp fun _ _ h => erase_append h more
          · simpa only [RowsRel, Array.toList_push] using
              List.rel_append (hVW.append more |> (hmore ▸ ·)) (.cons hout .nil)

/-- The builder of the typed view: replay the nodes of `g` with the payload `P`, the graph inputs
`inputs` and the capability record `caps` in the typed graph builder (`Replay.run` through the
builder's `Ops` instance), and return the variable of output `out`, a value of shape `τ`. -/
def build (g : Graph) (P : Payload α) (inputs : Array (Value α Δ Γ)) (out : Nat) (τ : Shape)
    (caps : Op.Capabilities α) : M α Δ Γ (Var τ) := do
  match ← Replay.run g.nodes P #[] inputs caps with
  | .error e => throw e
  | .ok values =>
      match (g.outputs[out]?).bind (Replay.lookup values) with
      | some ⟨⟨.value, t⟩, v⟩ =>
          if t = τ then pure ⟨(v : Var t).id⟩
          else throw s!"typed view: output {out} has shape {t}, not {τ}"
      | _ => throw s!"typed view: output {out} is not a value"

/-- The graph inputs of a typed graph over `Γ` as values of the replay: input `i` at the value port
of its shape. -/
def valueInputs (Γ : List Shape) : Array (Value α Δ Γ) :=
  (List.ofFn fun i : Fin Γ.length =>
    (⟨.value Γ[i], ({ id := i } : Var Γ[i])⟩ : Value α Δ Γ)).toArray

omit [Context α] in
/-- The inputs `x` as erased values, each at the value port of its shape. -/
def erasedInputs (x : TensorPack α Γ) : List (ErasedValue α) :=
  (TensorPack.erase x).toList.map fun t => ⟨.value t.shape, t.tensor⟩

/-- The value inputs hold the inputs `x`, in the context of the inputs. -/
theorem valueInputs_rel (x : TensorPack α Γ) (d : Δ) :
    List.Forall₂ (fun v w => erase (TensorPack.erase x) d v = some w)
      (valueInputs (Δ := Δ) Γ).toList (erasedInputs x) := by
  rw [List.forall₂_iff_get]
  refine ⟨by simp [valueInputs, erasedInputs], fun i h₁ h₂ => ?_⟩
  have hi : i < Γ.length := by simpa [valueInputs] using h₁
  have he := TensorPack.get_erase x ⟨i, hi⟩
  simp only [valueInputs, erasedInputs, List.get_eq_getElem,
    List.getElem_ofFn, List.getElem_map, Array.getElem_toList, erase, Option.map_eq_some_iff]
  refine ⟨Pack.get x ⟨i, hi⟩, varTensor_ofTensor ?_, ?_⟩
  · rw [Array.getElem?_eq_getElem (by rw [TensorPack.size_erase]; exact hi)]
    exact congrArg some he
  · exact (congrArg (fun t : SomeTensor α => (⟨.value t.shape, t.tensor⟩ : ErasedValue α)) he).symm

omit [Context α] in
/-- The context of the empty builder state is the inputs. -/
theorem ctxOf_empty (x : TensorPack α Γ) (d : Δ) :
    ctxOf (GraphM.empty : StateWith α Δ Γ) x d = TensorPack.erase x := by
  simp [ctxOf, GraphM.empty, Tape.GraphData.eval, TensorPack.erase_cast]

end Typed

open TypedGraph TypedGraph.GraphM in
/-- **The typed view of a graph** on the graph inputs `inputs`: the typed graph that the replay of
`g` with the payload `P` in the typed graph builder records (`Typed.build`, `TypedGraph.lower`),
with output `out` of `g`, a value of shape `τ`, as its output. It fails where the replay fails:
at a custom node, at an operator that the scalar has no rule for at the record `caps`, has no
forward-mode rule or has an output other than one value, at a reference to no earlier output, and
where output `out` is not a value of shape `τ`. -/
def Graph.typedWith {α Δ : Type} [Storage α] [Context α] {Γ : List Shape} (g : Graph)
    (P : Payload α) (inputs : Array (Typed.Value α Δ Γ)) (out : Nat) (τ : Shape)
    [caps : Op.Capabilities α] : Result (TypedGraph α Γ τ Δ) :=
  TypedGraph.lower (Typed.build g P inputs out τ caps)

/-- The typed view of a graph whose graph inputs are the inputs `Γ` of the typed graph, each a
value (`Typed.valueInputs`). -/
def Graph.typed {α Δ : Type} [Storage α] [Context α] (g : Graph) (P : Payload α)
    (Γ : List Shape) (τ : Shape) (out : Nat := 0) [Op.Capabilities α] :
    Result (TypedGraph α Γ τ Δ) :=
  g.typedWith P (Typed.valueInputs Γ) out τ

section Forward

open TypedGraph TypedGraph.GraphM

variable {α Δ : Type} [Storage α] [Context α] {Γ : List Shape}

/-- **The forward of the typed view is `Graph.eval`.** At a scalar without differentiation metadata
(`Algebraic.detach?` is `none`) and with the scalar's capability record, where the typed view of
`g` on the graph inputs `inputs` is the typed graph `G` and `Graph.eval` of `g` succeeds on graph
inputs `ws` that `inputs` hold in the context of the inputs `x` at the environment `d`, output
`out` of the evaluation is the value `G.forward x d`. -/
theorem Graph.typedWith_forward (hdetach : Algebraic.detach? (α := α) = none)
    [caps : Op.Capabilities α] {g : Graph} {P : Payload α} {inputs : Array (Typed.Value α Δ Γ)}
    {out : Nat} {τ : Shape} {G : TypedGraph α Γ τ Δ} (hG : g.typedWith P inputs out τ = .ok G)
    (x : TensorPack α Γ) (d : Δ) {ws : List (ErasedValue α)}
    (hws : List.Forall₂ (fun v w => Typed.erase (TensorPack.erase x) d v = some w)
      inputs.toList ws)
    {ys : List (ErasedValue α)} (heval : g.eval P ws = .ok ys) :
    ys[out]? = some ⟨.value τ, G.forward x d⟩ := by
  unfold Graph.typedWith TypedGraph.lower at hG
  obtain ⟨⟨outVar, st⟩, hrun, hG⟩ := Except.bind_eq_ok_iff.1 hG
  obtain ⟨output, hidx, hG⟩ := Except.bind_eq_ok_iff.1 hG
  cases hG
  obtain ⟨r, st₁, h₁, h₂⟩ := Typed.run_bind_ok hrun
  cases r with
  | error e =>
      simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | ok V =>
  obtain ⟨W, hW, hys⟩ := Except.bind_eq_ok_iff.1 heval
  have hrel := Typed.run_rel hdetach g.nodes.size #[] #[] GraphM.empty (by simp) rfl
    (by rw [Typed.ctxOf_empty]; exact hws) .nil h₁ (by simpa [Graph.run] using hW)
  cases ho : g.outputs[out]? with
  | none =>
      simp [ho, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | some r =>
  have hl := Replay.lookup_bind_rel hrel r
  have hy := List.forall₂_getElem? (List.mapM_eq_ok_iff_forall₂.1 hys) out
  rw [Array.getElem?_toList, ho] at hy
  cases hy' : ys[out]? with
  | none => rw [hy'] at hy; cases hy
  | some y =>
  rw [hy'] at hy
  have hry : r.read W = .ok y := by cases hy; assumption
  rw [hry] at hl
  cases hv : Replay.lookup V r with
  | none => rw [hv] at hl; simp [Except.toOption] at hl
  | some val =>
  rw [hv] at hl
  simp only [ho, hv, Option.bind_some] at h₂
  rcases val with ⟨⟨k, t⟩, v⟩
  cases k with
  | scalar role =>
      cases role with
      | value =>
          by_cases ht : t = τ
          · subst ht
            simp only [↓reduceIte, StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
              Prod.mk.injEq] at h₂
            obtain ⟨rfl, rfl⟩ := h₂
            simp only [Option.bind_some, Typed.erase, Except.toOption, Option.map_eq_some_iff]
              at hl
            obtain ⟨z, hz, rfl⟩ := hl
            unfold Typed.ctxOf at hz
            have hz' := Typed.varTensor_of_toIdx (Tape.GraphData.eval st₁.data x d) hidx
            change Typed.varTensor _ v = _ at hz'
            rw [hz] at hz'
            rw [Option.some.inj hz']
            rfl
          · simp [ht, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift,
              bind, Except.bind] at h₂
      | frozen =>
          simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
            Except.bind] at h₂
      | detached =>
          simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
            Except.bind] at h₂
  | index =>
      simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | bool =>
      simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | integer =>
      simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂

/-- **The forward of the typed view is `Graph.eval`**, for value inputs: where the typed view of
`g` over the inputs `Γ` is `G` and `Graph.eval` of `g` on the inputs `x`, each at the value port of
its shape (`Typed.erasedInputs`), succeeds, output `out` of the evaluation is `G.forward x d`. -/
theorem Graph.typed_forward (hdetach : Algebraic.detach? (α := α) = none)
    [Op.Capabilities α] {g : Graph} {P : Payload α} {τ : Shape} {out : Nat}
    {G : TypedGraph α Γ τ Δ} (hG : g.typed P Γ τ out = .ok G) (x : TensorPack α Γ) (d : Δ)
    {ys : List (ErasedValue α)} (heval : g.eval P (Typed.erasedInputs x) = .ok ys) :
    ys[out]? = some ⟨.value τ, G.forward x d⟩ :=
  Graph.typedWith_forward hdetach hG x d (Typed.valueInputs_rel x d) heval

end Forward


section Smooth

open TypedGraph TypedGraph.GraphM

variable {Δ : Type} {Γ : List Shape}

/-- Every operator node of `g` whose one output is a value is smooth over `ℝ` (`Op.Smooth`). -/
def Graph.Smooth (g : Graph) : Prop :=
  ∀ (j : Nat) (ins : List Port) (s : Shape) (op : Op ins [.value s]) (refs : Array Ref),
    g.nodes[j]? = some (Node.op ⟨ins, [.value s], op⟩ refs) → op.Smooth

/-- Every operator node of `g` reads its inputs from the context with their tangents: no input port
is detached, and every frozen input port reads the output of a constant node at a frozen port. -/
def Graph.ReadsLive (g : Graph) : Prop :=
  ∀ (j : Nat) (o : Operator) (refs : Array Ref), g.nodes[j]? = some (Node.op o refs) →
    ∀ (i : Nat) (p : Port) (r : Ref),
    o.1[i]? = some p → refs[i]? = some r → p.kind ≠ .detached ∧
      (p.kind = .frozen → r.out = 0 ∧ ∃ s, g.nodes[r.node]? = some (Node.const ⟨.frozen, s⟩))

namespace Typed

/-- The replayed outputs of every constant node of `g` at a frozen port are fixed data. -/
def FrozenData (g : Graph) (V : Array (List (Option (Value ℝ Δ Γ)))) : Prop :=
  ∀ (i : Nat) (s : Shape) (row : List (Option (Value ℝ Δ Γ))),
    g.nodes[i]? = some (Node.const ⟨.frozen, s⟩) → V[i]? = some row →
    ∃ f : Δ → Tensor ℝ s, row = [some ⟨⟨.frozen, s⟩, Port.FrozenArg.data f⟩]

/-- Fixed data stays fixed data when the outputs of the next node are appended, where that node,
if a constant at a frozen port, returns fixed data. -/
theorem FrozenData.push {g : Graph} {V : Array (List (Option (Value ℝ Δ Γ)))}
    (hV : FrozenData g V) {outs : List (Option (Value ℝ Δ Γ))}
    (h : ∀ s, g.nodes[V.size]? = some (Node.const ⟨.frozen, s⟩) →
      ∃ f : Δ → Tensor ℝ s, outs = [some ⟨⟨.frozen, s⟩, Port.FrozenArg.data f⟩]) :
    FrozenData g (V.push outs) := by
  intro i s row hi hrow
  rw [Array.getElem?_push] at hrow
  split_ifs at hrow with heq
  · subst heq
    obtain rfl := Option.some.inj hrow
    exact h s hi
  · exact hV i s row hi hrow

/-- Where every operator input port that is frozen reads a constant node at a frozen port and none
is detached, the arguments that a replay reads from outputs with fixed data at those nodes read
only value ports from the context. -/
theorem readsOnlyValues_args {g : Graph} {V : Array (List (Option (Value ℝ Δ Γ)))}
    (hV : FrozenData g V) :
    ∀ (ps : List Port) (refs : List Ref) (vs : List (Value ℝ Δ Γ)) a,
      (∀ (i : Nat) (p : Port) (r : Ref), ps[i]? = some p → refs[i]? = some r →
        p.kind ≠ .detached ∧
        (p.kind = .frozen → r.out = 0 ∧ ∃ s, g.nodes[r.node]? = some (Node.const ⟨.frozen, s⟩))) →
      refs.mapM (Replay.lookup V) = some vs → Replay.args ps vs = some a →
        Port.Args.ReadsOnlyValues ps a
  | [], _, [], _, _, _, _ => trivial
  | [], _, _ :: _, _, _, _, ha => by simp [Replay.args] at ha
  | _ :: _, _, [], _, _, _, ha => by simp [Replay.args] at ha
  | _ :: _, [], _ :: _, _, _, hm, _ => by simp at hm
  | p :: ps, r :: refs, v :: vs, a, h, hm, ha => by
      rw [List.mapM_cons] at hm
      obtain ⟨v', hv, hm⟩ := Option.bind_eq_some_iff.1 hm
      obtain ⟨vs', hvs, hm⟩ := Option.bind_eq_some_iff.1 hm
      simp only [pure, Option.some.injEq, List.cons.injEq] at hm
      obtain ⟨rfl, rfl⟩ := hm
      simp only [Replay.args, bind, Option.bind] at ha
      cases hx : Replay.read p v' with
      | none => simp [hx] at ha
      | some x =>
          simp only [hx] at ha
          cases hrest : Replay.args ps vs' with
          | none => simp [hrest] at ha
          | some rest =>
              simp only [hrest, pure] at ha
              obtain rfl := Option.some.inj ha
              refine ⟨?_, readsOnlyValues_args hV ps refs vs' rest
                (fun i p r hp hr => h (i + 1) p r hp hr) hvs hrest⟩
              obtain ⟨hdet, hfro⟩ := h 0 p r rfl rfl
              rcases p with ⟨k, s⟩
              cases k with
              | scalar role =>
                  cases role with
                  | value => trivial
                  | detached => exact (hdet rfl).elim
                  | frozen =>
                      obtain ⟨hout, s', hnode⟩ := hfro rfl
                      unfold Replay.lookup at hv
                      cases hrow : V[r.node]? with
                      | none => simp [hrow] at hv
                      | some row =>
                          obtain ⟨f, rfl⟩ := hV r.node s' row hnode hrow
                          simp [hrow, hout] at hv
                          subst hv
                          simp only [Replay.read] at hx
                          split at hx
                          · rename_i hp
                            cases hp
                            cases hx
                            trivial
                          · simp at hx
              | index => trivial
              | bool => trivial
              | integer => trivial

/-- Placing a tensor records at most a constant node, so it keeps smoothness. -/
theorem place_keepsSmooth (p : Port) (t : p.Carrier ℝ) :
    KeepsSmooth (Replay.place (m := M ℝ Δ Γ) p t) := by
  rcases p with ⟨k, s⟩
  cases k with
  | scalar role =>
      cases role with
      | value => exact (KeepsSmooth.const (Δ := Δ) (Γ := Γ) t).bind fun _ => KeepsSmooth.pure _
      | frozen => exact KeepsSmooth.pure _
      | detached => exact (KeepsSmooth.const (Δ := Δ) (Γ := Γ) t).bind fun _ => KeepsSmooth.pure _
  | index => exact KeepsSmooth.pure _
  | bool => exact KeepsSmooth.pure _
  | integer => exact KeepsSmooth.pure _

/-- The replay of a node of a graph whose operators are smooth (`Graph.Smooth`) and read live
inputs (`Graph.ReadsLive`), from outputs with fixed data at the frozen constants, keeps
smoothness. -/
theorem node_keepsSmooth {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive) (P : Payload ℝ)
    (inputs : Array (Value ℝ Δ Γ)) (caps : Op.Capabilities ℝ)
    {V : Array (List (Option (Value ℝ Δ Γ)))} (hV : FrozenData g V) {j : Nat} {n : Node}
    (hn : g.nodes[j]? = some n) : KeepsSmooth (Replay.node P V j inputs caps n) := by
  cases n with
  | input k p =>
      simp only [Replay.node]
      split
      · exact KeepsSmooth.pure _
      · split <;> exact KeepsSmooth.pure _
  | const p =>
      simp only [Replay.node]
      split
      · exact KeepsSmooth.pure _
      · split
        · exact KeepsSmooth.pure _
        · exact (place_keepsSmooth _ _).bind fun _ => KeepsSmooth.pure _
  | op o refs =>
      rcases o with ⟨ins, outs, op⟩
      simp only [Replay.node]
      cases hm : refs.toList.mapM (Replay.lookup V) with
      | none => exact KeepsSmooth.pure _
      | some vs =>
          simp only
          cases ha : Replay.args ins vs with
          | none => exact KeepsSmooth.pure _
          | some a =>
              simp only
              split
              · exact KeepsSmooth.pure _
              · split
                · exact KeepsSmooth.pure _
                · rename_i sup _
                  refine KeepsSmooth.bind ?_ fun _ => KeepsSmooth.pure _
                  change KeepsSmooth (GraphM.applyAll (Γ := Γ) (supported := sup) op a)
                  have hreads := readsOnlyValues_args hV ins refs.toList vs a
                    (fun i p r hp hr' => hr j ⟨ins, outs, op⟩ refs hn i p r hp
                      (by simpa using hr')) hm ha
                  rcases outs with _ | ⟨⟨k, s⟩, _ | ⟨q, qs⟩⟩
                  · exact KeepsSmooth.throw _
                  · cases k with
                    | scalar role =>
                        cases role with
                        | value =>
                            let _ : Op.Supported ℝ op := sup
                            exact KeepsSmooth.map _
                              (KeepsSmooth.apply_smooth op a hreads (hs j ins s op refs hn))
                        | frozen => exact KeepsSmooth.throw _
                        | detached => exact KeepsSmooth.throw _
                    | index => exact KeepsSmooth.throw _
                    | bool => exact KeepsSmooth.throw _
                    | integer => exact KeepsSmooth.throw _
                  · cases k <;> (try cases ‹Port.Role›) <;> exact KeepsSmooth.throw _

/-- A constant node at a frozen port replays as fixed data. -/
theorem node_frozen {P : Payload ℝ} {V : Array (List (Option (Value ℝ Δ Γ)))} {j : Nat}
    {inputs : Array (Value ℝ Δ Γ)} {caps : Op.Capabilities ℝ} {s : Shape}
    {st st' : StateWith ℝ Δ Γ} {outs : List (Option (Value ℝ Δ Γ))}
    (h : (Replay.node P V j inputs caps (.const ⟨.frozen, s⟩)).run st = .ok (.ok outs, st')) :
    ∃ f : Δ → Tensor ℝ s, outs = [some ⟨⟨.frozen, s⟩, Port.FrozenArg.data f⟩] := by
  simp only [Replay.node] at h
  cases hc : P.const? j with
  | none => simp [hc, StateT.run, pure, StateT.pure, Except.pure] at h
  | some c =>
      simp only [hc] at h
      cases ht : Port.read ⟨.frozen, s⟩ c with
      | error e => simp [ht, StateT.run, pure, StateT.pure, Except.pure] at h
      | ok t =>
          simp only [ht] at h
          obtain ⟨w, st₁, h₁, h₂⟩ := run_bind_ok h
          simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
            Prod.mk.injEq] at h₂
          obtain ⟨rfl, rfl⟩ := h₂
          simp only [Replay.place, StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
            Prod.mk.injEq] at h₁
          obtain ⟨rfl, rfl⟩ := h₁
          exact ⟨_, rfl⟩

/-- The replay of the nodes of a graph whose operators are smooth and read live inputs, from
outputs with fixed data at the frozen constants, keeps smoothness. -/
theorem run_smooth {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive) (P : Payload ℝ)
    (inputs : Array (Value ℝ Δ Γ)) (caps : Op.Capabilities ℝ) :
    ∀ (k : Nat) (V : Array (List (Option (Value ℝ Δ Γ)))) (st : StateWith ℝ Δ Γ),
      g.nodes.size - V.size = k → FrozenData g V → st.data.Smooth →
      ∀ res st', (Replay.run g.nodes P V inputs caps).run st = .ok (res, st') →
        st'.data.Smooth
  | 0, V, st, hk, _, hst, res, st', h => by
      rw [Replay.run_of_le _ _ _ _ _ (by omega)] at h
      simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
        Prod.mk.injEq] at h
      obtain ⟨-, rfl⟩ := h
      exact hst
  | k + 1, V, st, hk, hV, hst, res, st', h => by
      have hlt : V.size < g.nodes.size := by omega
      have hn : g.nodes[V.size]? = some g.nodes[V.size] := Array.getElem?_eq_getElem hlt
      rw [Replay.run_of_lt _ _ _ _ _ hlt] at h
      obtain ⟨r, st₁, h₁, h₂⟩ := run_bind_ok h
      have hst₁ := node_keepsSmooth hs hr P inputs caps hV hn st r st₁ hst h₁
      cases r with
      | error e =>
          simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
            Prod.mk.injEq] at h₂
          obtain ⟨-, rfl⟩ := h₂
          exact hst₁
      | ok outs =>
          refine run_smooth hs hr P inputs caps k (V.push outs) st₁ (by simp; omega)
            (hV.push fun s hs' => ?_) hst₁ res st' h₂
          rw [hn] at hs'
          rw [Option.some.inj hs'] at h₁
          exact node_frozen h₁

/-- The builder of the typed view of a graph whose operators are smooth and read live inputs keeps
smoothness. -/
theorem build_keepsSmooth {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive) (P : Payload ℝ)
    (inputs : Array (Value ℝ Δ Γ)) (out : Nat) (τ : Shape) (caps : Op.Capabilities ℝ) :
    KeepsSmooth (build g P inputs out τ caps) := by
  refine KeepsSmooth.bind (fun st res st' hst h =>
    run_smooth hs hr P inputs caps _ #[] st rfl (fun _ _ _ _ h => by simp at h) hst res st' h)
    fun r => ?_
  cases r with
  | error e => exact KeepsSmooth.throw _
  | ok V =>
      simp only
      split
      · split
        · exact KeepsSmooth.pure _
        · exact KeepsSmooth.throw _
      · exact KeepsSmooth.throw _

end Typed

open TypedGraph.GraphM in
/-- **The typed view keeps smoothness.** The typed view of a graph whose operators are smooth
(`Graph.Smooth`) and read live inputs (`Graph.ReadsLive`) is smooth: every node has its pullback
at every environment and context. -/
theorem Graph.typedWith_smooth {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive)
    {P : Payload ℝ} {inputs : Array (Typed.Value ℝ Δ Γ)} {out : Nat}
    {τ : Shape} {G : TypedGraph ℝ Γ τ Δ} (hG : g.typedWith P inputs out τ = .ok G) :
    G.nodes.Smooth :=
  TypedGraph.GraphM.KeepsSmooth.lower_smooth
    (Typed.build_keepsSmooth hs hr P inputs out τ inferInstance) hG

/-- The reverse pass of the typed view of a graph whose operators are smooth and read live inputs
is the adjoint of the derivative of its output, at every input, environment and seed
(`TypedGraph.vjp_eq_fderiv_of_keepsSmooth`). -/
theorem Graph.typedWith_vjp_eq_fderiv {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive)
    {P : Payload ℝ} {inputs : Array (Typed.Value ℝ Δ Γ)} {out : Nat}
    {τ : Shape} {G : TypedGraph ℝ Γ τ Δ} (hG : g.typedWith P inputs out τ = .ok G)
    (x : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ τ) :
    TensorPack.toVec (G.vjp x data seed) =
      (fderiv ℝ (fun y => Tensor.toVec (G.forward (TensorPack.ofVec y) data))
        (TensorPack.toVec x)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_keepsSmooth
    (Typed.build_keepsSmooth hs hr P inputs out τ inferInstance) hG
    x data seed

/-- The reverse pass of the whole trace of the typed view of a graph whose operators are smooth and
read live inputs, at a seed over the inputs and every recorded node, is the adjoint of the
derivative of the trace's evaluation (`TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth`). -/
theorem Graph.typedWith_backpropVec_eq_fderiv {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive)
    {P : Payload ℝ} {inputs : Array (Typed.Value ℝ Δ Γ)} {out : Nat}
    {τ : Shape} {G : TypedGraph ℝ Γ τ Δ} (hG : g.typedWith P inputs out τ = .ok G) (data : Δ)
    (xV : CtxVec Γ) (seedV : CtxVec (Γ ++ G.nodeShapes)) :
    G.nodes.backpropVec data xV seedV = (fderiv ℝ (G.nodes.evalVec data) xV).adjoint seedV :=
  TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth
    (Typed.build_keepsSmooth hs hr P inputs out τ inferInstance) hG data xV seedV

/-- **Reverse mode for IR graphs, stated on `Graph.eval`.** For a graph whose operators are smooth
and read live inputs, with value inputs, where `Graph.eval` at `ℝ` succeeds at every input with
output `out` the value `F x`, the reverse pass of the typed view is the adjoint of the derivative
of `F`. -/
theorem Graph.typed_vjp_eq_fderiv {g : Graph} (hs : g.Smooth) (hr : g.ReadsLive)
    {P : Payload ℝ} {τ : Shape} {out : Nat} {G : TypedGraph ℝ Γ τ Δ}
    (hG : g.typed P Γ τ out = .ok G) {F : TensorPack ℝ Γ → Tensor ℝ τ}
    (hF : ∀ x, ∃ ys, g.eval P (Typed.erasedInputs x) = .ok ys ∧
      ys[out]? = some ⟨.value τ, F x⟩)
    (x : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ τ) :
    TensorPack.toVec (G.vjp x data seed) =
      (fderiv ℝ (fun y => Tensor.toVec (F (TensorPack.ofVec y))) (TensorPack.toVec x)).adjoint
        (Tensor.toVec seed) := by
  have hFG : F = fun y => G.forward y data := funext fun y => by
    obtain ⟨ys, hys, hout⟩ := hF y
    have h := Graph.typed_forward rfl hG y data hys
    rw [hout] at h
    simpa using h
  rw [hFG]
  exact Graph.typedWith_vjp_eq_fderiv hs hr hG x data seed

end Smooth

end TorchLean.IR
