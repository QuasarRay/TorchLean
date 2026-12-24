/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Typed
public import TorchLean.NN.IR.TangentEval
public import TorchLean.NN.TypedGraph.WithData.Checked

/-!
# The tangent graph against the typed view

`Graph.tangent_jvp` relates a whole tangent graph (`IR.Graph.tangent`) to the forward mode of the
typed view (`IR.Graph.typed`): for every graph `G` whose typed view `GT` exists, at a scalar without
differentiation metadata, where the tangent rule of every operator node agrees with its forward-mode
rule (`Tangent.RuleAgrees`) and the seeds are at input nodes, each reading the tangent of its input
(or absent where that tangent is zero), the tangent output of an output of `G` reads `GT.jvp x dx d`
in the run of the tangent graph on `x`. `Graph.tangent_eq_fderiv` is its case over `ℝ`: where every
node of the typed view has its derivative at the point it runs (`Tape.GraphData.FDerivCorrectAt`),
the tangent output is the derivative of `Graph.eval`'s output along `dx`
(`TypedGraph.jvp_eq_fderiv`, `Graph.typed_forward`). `Tangent.ruleAgrees_add`, ... give the
agreement over `ℝ` of `add`, `sub`, `neg`, `mul`, `log`, `sin`, `cos`, `reciprocal` and
`straightThrough`.

The proof (`Typed.run_tangent`) runs the replay of the typed view, the steps of the tangent graph
and the run of its nodes side by side, node by node. A replayed value at a value port is a variable
of the typed context, and its tangent is the entry of the JVP of the typed context there
(`Typed.dctxOf`); the tangent reference of its node reads that tangent among the outputs of the
tangent graph, or there is none and it is zero (`Typed.TangentRel`). At an input node the seed reads
it; a constant has a zero tangent; at an operator node the recorded node's JVP is the forward-mode
rule on the tangents of its inputs (`Typed.tangents_rel`), which the nodes that `Tangent.rule`
appends compute where the rule agrees.
-/

@[expose] public section

namespace TorchLean.IR.Typed
open TypedGraph TypedGraph.GraphM

variable {α Δ : Type} [Storage α] {Γ : List Shape}

/-- The tangents of the context of a builder state at the inputs `x` along the tangents `dx`, at
the environment `d`: the tangents `dx` of the inputs, then the JVP of every recorded node. -/
def dctxOf (st : StateWith α Δ Γ) (x dx : TensorPack α Γ) (d : Δ) : Array (SomeTensor α) :=
  TensorPack.erase (st.data.jvpCtx x dx d)

/-- Recording a node appends its JVP to the tangents of the context. -/
theorem dctxOf_snoc (st : StateWith α Δ Γ) {s : Shape}
    (n : Tape.NodeData α Δ (Γ ++ st.nodeShapes) s) (x dx : TensorPack α Γ) (d : Δ) :
    dctxOf ({ nodeShapes := st.nodeShapes.snoc s
              data := .snoc st.data n
              randomCounter := st.randomCounter
              shapes := st.shapes.push s } : StateWith α Δ Γ) x dx d =
      dctxOf st x dx d ++
        #[SomeTensor.ofTensor (n.jvp (st.data.eval x d) (st.data.jvpCtx x dx d) d)] := by
  simp only [dctxOf, Tape.GraphData.jvpCtx, TensorPack.erase_cast, TensorPack.erase_snoc,
    Array.push_eq_append]

/-- The tangents of the context of the empty builder state are the tangents of the inputs. -/
theorem dctxOf_empty (x dx : TensorPack α Γ) (d : Δ) :
    dctxOf (GraphM.empty : StateWith α Δ Γ) x dx d = TensorPack.erase dx := by
  simp [dctxOf, GraphM.empty, Tape.GraphData.jvpCtx, TensorPack.erase_cast]

variable [Context α]

/-- The tangent `t` of the tangent graph (`none` for a zero tangent) agrees with a replayed row of
outputs in the tangents `dctx` of the context: where the row is one value at a value port, `t`
reads among the outputs `E` the tangent that `dctx` holds at the value's variable, or there is
none and that tangent is zero. -/
def TangentRel (dctx : Array (SomeTensor α)) (E : Array (List (ErasedValue α)))
    (row : List (Option (Value α Δ Γ))) (t : Option Ref) : Prop :=
  ∀ (s : Shape) (v : Var s), row = [some ⟨⟨.value, s⟩, v⟩] →
    ∃ u, varTensor dctx v = some u ∧ Tangent.TangentAt E s u t

/-- A tangent that agrees with a row in the tangents of a context agrees in every extension. -/
theorem TangentRel.append {dctx : Array (SomeTensor α)} {E : Array (List (ErasedValue α))}
    {row : List (Option (Value α Δ Γ))} {t : Option Ref} (h : TangentRel dctx E row t)
    (more : Array (SomeTensor α)) : TangentRel (dctx ++ more) E row t := fun s v hr => by
  obtain ⟨u, hu, ht⟩ := h s v hr
  exact ⟨u, varTensor_append hu more, ht⟩

/-- **The tangents of a replayed operator's inputs.** Where the tangents `ts` of the tangent graph
agree with the replayed rows `V`, one value each, in the tangents of the context of the pack
`dctx`, the tangent references that `Tangent.step` reads for an operator's inputs (the tangent of
the node each reference names at a value port, none at another port) read the tangents that the
recorded node's JVP reads (`GraphM.ResolvedArgs.tangents`). -/
theorem tangents_rel {ss : SnocList Shape} {shapes : ContextShapes Γ ss}
    {dctx : TensorPack α (Γ ++ ss)} {V : Array (List (Option (Value α Δ Γ)))}
    {ts : Array (Option Ref)} {E : Array (List (ErasedValue α))}
    (hsingle : ∀ (j : Nat) row, V[j]? = some row → ∃ o, row = [some o])
    (hT : ∀ (j : Nat) row t, V[j]? = some row → ts[j]? = some t →
      TangentRel (TensorPack.erase dctx) E row t)
    (hsize : ts.size = V.size) :
    ∀ (ps : List Port) (refs : List Ref) (vs : List (Value α Δ Γ)) (a : GraphM.Args α Δ ps)
      (r : GraphM.ResolvedArgs α Δ (Γ ++ ss) ps),
      refs.mapM (Replay.lookup V) = some vs → Replay.args ps vs = some a →
      GraphM.resolve shapes ps a = .ok r →
      Tangent.TangentsRead E ps ((ps.zip refs).map fun pr =>
          if pr.1.kind = .value then (ts[pr.2.node]?).join else none)
        (GraphM.ResolvedArgs.tangents (.ofPack dctx) ps r)
  | [], [], [], _, _, _, _, _ => trivial
  | [], [], _ :: _, _, _, hm, _, _ => by simp at hm
  | [], _ :: _, _, _, _, hm, ha, _ => by
      rw [List.mapM_cons] at hm
      obtain ⟨v, -, hm⟩ := Option.bind_eq_some_iff.1 hm
      obtain ⟨vs, -, hm⟩ := Option.bind_eq_some_iff.1 hm
      cases hm
      simp [Replay.args] at ha
  | _ :: _, [], _, _, _, hm, ha, _ => by
      simp only [List.mapM_nil, pure, Option.some.injEq] at hm
      subst hm
      simp [Replay.args] at ha
  | _ :: _, _ :: _, [], _, _, hm, ha, _ => by simp [Replay.args] at ha
  | p :: ps, ref :: refs, v :: vs, a, r, hm, ha, hr => by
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
          rw [resolve_cons] at hr
          obtain ⟨r₁, hr₁, hr⟩ := Except.bind_eq_ok_iff.1 hr
          obtain ⟨r₂, hr₂, hr⟩ := Except.bind_eq_ok_iff.1 hr
          cases hr
          refine ⟨?_, tangents_rel hsingle hT hsize ps refs vs' rest r₂ hvs hrest hr₂⟩
          rcases p with ⟨k, s⟩
          cases k with
          | scalar role =>
              cases role with
              | value =>
                  -- the value read at a value port is the variable of its row
                  obtain ⟨rfl⟩ : v' = ⟨⟨.value, s⟩, x⟩ := by
                    rcases v' with ⟨q, y⟩
                    simp only [Replay.read] at hx
                    split at hx
                    · rename_i h; cases h; cases hx; rfl
                    · simp at hx
                  unfold Replay.lookup at hv
                  cases hrow : V[ref.node]? with
                  | none => simp [hrow] at hv
                  | some row =>
                      obtain ⟨o, rfl⟩ := hsingle ref.node row hrow
                      have hlt : ref.node < ts.size := by
                        rw [hsize]; exact (Array.getElem?_eq_some_iff.1 hrow).1
                      cases hout : ref.out with
                      | succ n => simp [hrow, hout] at hv
                      | zero =>
                          simp only [hrow, hout, Option.bind_some, List.getElem?_cons_zero,
                            Option.join_some, Option.some.injEq] at hv
                          subst hv
                          obtain ⟨u, hu, ht⟩ := hT ref.node _ ts[ref.node] hrow
                            (Array.getElem?_eq_getElem hlt) s x rfl
                          simp only [Port.Slot.mapM] at hr₁
                          rw [varTensor_of_toIdx dctx hr₁] at hu
                          obtain rfl := Option.some.inj hu
                          simp only [Tangent.TangentRead, Array.getElem?_eq_getElem hlt,
                            Option.join_some, ↓reduceIte]
                          show Tangent.TangentAt E s ((Tape.TensorLookup.ofPack dctx).read r₁) _
                          rw [Tape.TensorLookup.read_ofPack]
                          exact ht
              | frozen => simp [Tangent.TangentRead]
              | detached => simp [Tangent.TangentRead]
          | index => simp [Tangent.TangentRead]
          | bool => simp [Tangent.TangentRead]
          | integer => simp [Tangent.TangentRead]

omit [Context α] in
/-- The tangents of the context of a state have one entry per input and recorded node. -/
theorem size_dctxOf (st : StateWith α Δ Γ) (x dx : TensorPack α Γ) (d : Δ) :
    (dctxOf st x dx d).size = Γ.length + st.nodeShapes.length := by
  rw [dctxOf, TensorPack.size_erase, List.length_append, SnocList.length_toList]

omit [Context α] in
/-- A variable of an input names, in a context that starts with the tangents `dx` of the inputs,
the tangent that `dx` erases to there (`erasedInputs`). -/
theorem varTensor_input {dx : TensorPack α Γ} {more : Array (SomeTensor α)} {s : Shape}
    {v : Var s} (hk : v.id < Γ.length) (hs : Γ[v.id] = s) :
    ∃ u, varTensor (TensorPack.erase dx ++ more) v = some u ∧
      (erasedInputs dx)[v.id]? = some ⟨.value s, u⟩ := by
  have hsz : v.id < (TensorPack.erase dx).size := by rw [TensorPack.size_erase]; exact hk
  have he := TensorPack.get_erase dx ⟨v.id, hk⟩
  have hshape : ((TensorPack.erase dx)[v.id]'hsz).shape = s := by
    simp only [he, SomeTensor.shape_ofTensor]; exact hs
  refine ⟨((TensorPack.erase dx)[v.id]'hsz).cast hshape, ?_, ?_⟩
  · apply varTensor_append
    simp [varTensor, Array.getElem?_eq_getElem hsz, hshape]
  · simp only [erasedInputs, List.getElem?_map, Array.getElem?_toList,
      Array.getElem?_eq_getElem hsz, Option.map_some, Option.some.injEq]
    generalize (TensorPack.erase dx)[v.id]'hsz = t at hshape ⊢
    subst hshape
    simp [SomeTensor.cast_self]

/-- A tangent that agrees with a row among the first `n` outputs agrees among the first `n'`, for
`n ≤ n'`. -/
theorem TangentRel.extract_mono {dctx : Array (SomeTensor α)} {E : Array (List (ErasedValue α))}
    {n n' : Nat} {row : List (Option (Value α Δ Γ))} {t : Option Ref}
    (h : TangentRel dctx (E.extract 0 n) row t) (hn : n ≤ n') :
    TangentRel dctx (E.extract 0 n') row t := fun s v hr => by
  obtain ⟨u, hu, ht⟩ := h s v hr
  exact ⟨u, hu, Tangent.TangentAt.extract_mono ht hn⟩

/-- Placing a tensor at a port extends the tangents of the context, and the placed value has a
zero tangent there. -/
theorem place_tangent {p : Port} {t : p.Carrier α} {st st' : StateWith α Δ Γ} {w : Value α Δ Γ}
    (h : (Replay.place (m := M α Δ Γ) p t).run st = .ok (w, st')) (x dx : TensorPack α Γ)
    (d : Δ) (E : Array (List (ErasedValue α))) :
    (∃ more, dctxOf st' x dx d = dctxOf st x dx d ++ more) ∧
      TangentRel (dctxOf st' x dx d) E [some w] none := by
  rcases p with ⟨k, s⟩
  have hconst : ∀ {t : Tensor α s} {v : Var s} {st' : StateWith α Δ Γ},
      (GraphM.const (Δ := Δ) (Γ := Γ) t).run st = .ok (v, st') →
      dctxOf st' x dx d = dctxOf st x dx d ++ #[SomeTensor.ofTensor (Tensor.full s 0)] ∧
        v.id = (dctxOf st x dx d).size := by
    intro t v st' h
    rw [GraphM.const, push_run] at h
    cases h
    refine ⟨dctxOf_snoc st (constNode t) x dx d, ?_⟩
    rw [size_dctxOf]
  cases k with
  | scalar r =>
      cases r with
      | value =>
          obtain ⟨v, st₁, h₁, h₂⟩ := run_bind_ok h
          cases h₂
          obtain ⟨hctx, hid⟩ := hconst h₁
          refine ⟨⟨_, hctx⟩, fun s' v' hr => ?_⟩
          simp only [List.cons.injEq, Option.some.injEq, Sigma.mk.inj_iff, Port.mk.injEq,
            and_true] at hr
          obtain ⟨⟨-, rfl⟩, hv⟩ := hr
          obtain rfl := eq_of_heq hv
          exact ⟨Tensor.full _ 0, varTensor_ofTensor (by rw [hctx, hid]; simp), rfl⟩
      | frozen =>
          cases h
          refine ⟨⟨#[], by simp⟩, fun s' v' hr => ?_⟩
          simp at hr
      | detached =>
          obtain ⟨v, st₁, h₁, h₂⟩ := run_bind_ok h
          cases h₂
          obtain ⟨hctx, -⟩ := hconst h₁
          refine ⟨⟨_, hctx⟩, fun s' v' hr => ?_⟩
          simp at hr
  | index => cases h; exact ⟨⟨#[], by simp⟩, fun s' v' hr => by simp at hr⟩
  | bool => cases h; exact ⟨⟨#[], by simp⟩, fun s' v' hr => by simp at hr⟩
  | integer => cases h; exact ⟨⟨#[], by simp⟩, fun s' v' hr => by simp at hr⟩

/-- A value of the replay that reads at a value port of shape `s` is a variable of that shape at a
value port, read as itself. -/
theorem read_value {s t : Shape} {y : Var t} {v : Var s}
    (h : Replay.read (m := M α Δ Γ) (α := α) ⟨.value, s⟩ ⟨⟨.value, t⟩, y⟩ = some v) :
    t = s ∧ v.id = y.id := by
  simp only [Replay.read] at h
  split at h
  · rename_i hq
    obtain rfl := (Port.mk.inj hq).2
    simp only [Option.some.injEq] at h
    subst h
    exact ⟨rfl, rfl⟩
  · simp at h

/-- **The tangent graph against the typed view, node by node.** Take a graph `G` whose operator
nodes have rules that agree with their forward-mode rules (`Tangent.RuleAgrees`), seeds at its
input nodes only, each seed of a value input reading the tangent `dx` has there among the outputs
`E` (or none where that tangent is zero), and `E` the outputs of a run of the nodes of `stF`, a
state that keeps the start of the tangent graph (`G`'s nodes and the payload `P`), with its
payload, on the inputs `x`. From a replay state whose context holds the inputs and `E`'s outputs in
the replayed rows `V`, and a tangent state `stT` whose tangents agree with those rows in the
tangents of the context, along the inputs' tangents `dx`, where the replay of the remaining nodes
in the typed graph builder succeeds and the remaining steps of the tangent graph reach `stN`, a
state that `stF` keeps, the final rows hold the outputs of `G`'s nodes in `E`, one value each, and
the tangent of each node in `stN` agrees with its row in the tangents of the final context. -/
theorem run_tangent (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {G : Graph} {P : Payload α} {seed : Nat → Option Ref} {jets : Bool}
    {x dx : TensorPack α Γ} {d : Δ} {stF stN : Tangent.State α} {E : Array (List (ErasedValue α))}
    (hE : runFrom (Node.eval stF.payload (erasedInputs x)) #[] stF.builder.nodes.toList = .ok E)
    (hinit : ({ builder := ⟨G.nodes⟩, base := P, jets } : Tangent.State α).Extends stF)
    (hN : stN.Extends stF)
    (hrules : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
      ∃ (ins : List Port) (s : Shape) (op : Op ins [.value s]), o = ⟨ins, [.value s], op⟩ ∧
        Tangent.RuleAgrees (α := α) op)
    (hseed : ∀ (j k : Nat) (s : Shape) (u : Tensor α s),
      G.nodes[j]? = some (.input k (.value s)) → (erasedInputs dx)[k]? = some ⟨.value s, u⟩ →
        Tangent.TangentAt E s u (seed j))
    (hunseeded : ∀ j : Nat, (∀ k p, G.nodes[j]? ≠ some (.input k p)) → seed j = none) :
    ∀ (n : Nat) (V : Array (List (Option (Value α Δ Γ)))) (st : StateWith α Δ Γ)
      (stT : Tangent.State α),
      G.nodes.size - V.size = n → V.size ≤ G.nodes.size → stT.tangents.size = V.size →
      ({ builder := ⟨G.nodes⟩, base := P, jets } : Tangent.State α).Extends stT →
      List.Forall₂ (fun v w => erase (ctxOf st x d) d v = some w)
        (valueInputs (Δ := Δ) Γ).toList (erasedInputs x) →
      RowsRel (ctxOf st x d) d V (E.extract 0 V.size) →
      (∀ (j : Nat) row, V[j]? = some row → ∃ o, row = [some o]) →
      (∃ more, dctxOf st x dx d = TensorPack.erase dx ++ more) →
      (∀ (j : Nat) row t, V[j]? = some row → stT.tangents[j]? = some t →
        TangentRel (dctxOf st x dx d) (E.extract 0 stT.builder.nodes.size) row t) →
      (List.range' V.size n).foldlM (Tangent.step G seed) stT = .ok stN →
      ∀ {V' : Array (List (Option (Value α Δ Γ)))} {st' : StateWith α Δ Γ},
        (Replay.run G.nodes P V (valueInputs Γ) caps).run st = .ok (.ok V', st') →
        RowsRel (ctxOf st' x d) d V' (E.extract 0 G.nodes.size) ∧
        (∀ (j : Nat) row, V'[j]? = some row → ∃ o, row = [some o]) ∧
        (∀ (j : Nat) row t, V'[j]? = some row → stN.tangents[j]? = some t →
          TangentRel (dctxOf st' x dx d) (E.extract 0 stN.builder.nodes.size) row t)
  | 0, V, st, stT, hk, hle, _, _, _, hVW, hsingle, _, hT, hfold, V', st', hrun => by
      rw [Replay.run_of_le _ _ _ _ _ (by omega)] at hrun
      simp only [StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
        Prod.mk.injEq] at hrun
      obtain ⟨rfl, rfl⟩ := hrun
      simp only [List.range'_zero, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hfold
      subst hfold
      have hV : V.size = G.nodes.size := by omega
      exact ⟨hV ▸ hVW, hsingle, hT⟩
  | n + 1, V, st, stT, hk, hle, hts, hinitT, hin, hVW, hsingle, hdx, hT, hfold, V', st',
      hrun => by
      have hlt : V.size < G.nodes.size := by omega
      -- the structure of every remaining step
      have hkeeps : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
          ∀ (st₀ st₁ : Tangent.State α) y xs dxs t, Tangent.rule st₀ y o xs dxs = .ok (st₁, t) →
            st₀.Extends st₁ ∧ st₁.tangents = st₀.tangents := by
        intro j o refs hn st₀ st₁ y xs dxs t hr
        obtain ⟨ins, s, op, rfl, hop⟩ := hrules j o refs hn
        exact hop.1 st₀ st₁ y xs dxs t hr
      rw [List.range'_succ, List.foldlM_cons] at hfold
      obtain ⟨stT₁, hstep, hfold⟩ := Except.bind_eq_ok_iff.1 hfold
      have hT₁N := (Tangent.foldlM_step_extends hkeeps n (V.size + 1) stT₁ stN hfold).1
      have hT₁F := hT₁N.trans hN
      obtain ⟨hTT₁, -⟩ := Tangent.step_extends (hkeeps V.size) hstep
      -- the replay of node `V.size`
      have hn : G.nodes[V.size]? = some G.nodes[V.size] := Array.getElem?_eq_getElem hlt
      rw [Replay.run_of_lt _ _ _ _ _ hlt] at hrun
      obtain ⟨r, st₁, h₁, h₂⟩ := run_bind_ok hrun
      cases r with
      | error e => simp [StateT.run, pure, StateT.pure, Except.pure] at h₂
      | ok outs =>
      -- the evaluation of node `V.size` among the outputs `E`
      have hFsize : G.nodes.size ≤ stF.builder.nodes.size := hinit.size_le
      have hEsize : E.size = stF.builder.nodes.size := by
        simpa using (runFrom_prefix _ #[] E hE).1
      obtain ⟨ys, hys, hEk⟩ := runFrom_eval_extract hE (k := V.size) (by simp; omega)
      have hnode : stF.builder.nodes.toList[V.size]'(by simp; omega) = G.nodes[V.size] := by
        have := hinit.getElem? (i := V.size) (by simpa using hlt)
        simp only [Array.getElem?_eq_getElem (show V.size < stF.builder.nodes.size by omega),
          Array.getElem?_eq_getElem hlt, Option.some.injEq] at this
        simpa using this
      rw [hnode, Node.eval_payload (Q := P) (hinit.payload V.size (by simpa using hlt))
        hinit.custom] at hys
      obtain ⟨⟨more, hmore⟩, hout⟩ := node_rel hdetach hin hVW V.size _ h₁ hys
      have hW₁ : (E.extract 0 V.size).push ys = E.extract 0 (V.size + 1) := by
        rw [← Option.some.inj ((Array.getElem?_eq_getElem (by omega)).symm.trans hEk),
          Array.push_extract_getElem (by omega)]
        simp
      have hnT : stT.builder.nodes.size ≤ stT₁.builder.nodes.size := hTT₁.size_le
      -- the tangent of node `V.size`, and what the next state keeps
      have key : ∃ t, stT₁.tangents = stT.tangents.push t ∧
          (∃ more', dctxOf st₁ x dx d = dctxOf st x dx d ++ more') ∧
          (∃ o, outs = [some o]) ∧
          TangentRel (dctxOf st₁ x dx d) (E.extract 0 stT₁.builder.nodes.size) outs t := by
        rcases node_run h₁ with ⟨k, p, v, xv, hk', hv, hx, rfl, rfl⟩ |
          ⟨p, c, tc, w, hk', hc, ht, hpl, rfl⟩ |
          ⟨ins, s, op, refs, vs, a, R, jvp, units, xs, hk', hm, ha, hra, hspec, hjvp, hres, rfl,
            rfl⟩
        · -- a graph input
          have hseedk : ∀ r, seed V.size = some r → stT₁ =
              { stT with tangents := stT.tangents.push (some r) } ∧
              r.node < stT.builder.nodes.size := by
            intro r hr
            rcases Tangent.step_ok hstep with ⟨r', hr', hlt', rfl⟩ | ⟨-, o, refs, -, -, ho, -⟩ |
              ⟨hs, -, -⟩
            · rw [hr] at hr'; cases hr'; exact ⟨rfl, hlt'⟩
            · rw [hn, hk'] at ho; cases ho
            · rw [hr] at hs; cases hs
          have hnone : seed V.size = none →
              stT₁ = { stT with tangents := stT.tangents.push none } := by
            intro hr
            rcases Tangent.step_ok hstep with ⟨r', hr', -, -⟩ | ⟨-, o, refs, -, -, ho, -⟩ |
              ⟨-, -, rfl⟩
            · rw [hr] at hr'; cases hr'
            · rw [hn, hk'] at ho; cases ho
            · rfl
          have hpush : stT₁.tangents = stT.tangents.push (seed V.size) ∧
              stT₁.builder = stT.builder := by
            cases hr : seed V.size with
            | none => rw [hnone hr]; exact ⟨rfl, rfl⟩
            | some r => rw [(hseedk r hr).1]; exact ⟨rfl, rfl⟩
          refine ⟨seed V.size, hpush.1, ⟨#[], by simp⟩, ⟨_, rfl⟩, fun s' v' hr => ?_⟩
          rw [hpush.2]
          simp only [List.cons.injEq, Option.some.injEq, and_true] at hr
          obtain ⟨rfl, hxv⟩ := Sigma.mk.inj_iff.1 hr
          obtain rfl := eq_of_heq hxv
          -- the input's variable is that of graph input `k`, of shape `s'`
          have hlen : k < (valueInputs (α := α) (Δ := Δ) Γ).size :=
            (Array.getElem?_eq_some_iff.1 hv).1
          have hkΓ : k < Γ.length := by simpa [valueInputs] using hlen
          have hvv : v = ⟨⟨.value, Γ[k]⟩, ({ id := k } : Var Γ[k])⟩ := by
            have := (Array.getElem?_eq_some_iff.1 hv).2
            simp only [valueInputs, List.getElem_toArray, List.getElem_ofFn] at this
            exact this.symm
          subst hvv
          obtain ⟨hs, hid⟩ := read_value hx
          have hid' : xv.id = k := hid
          obtain ⟨more', hdx'⟩ := hdx
          obtain ⟨u, hu, hdxk⟩ := varTensor_input (dx := dx) (more := more') (v := xv)
            (by rw [hid']; exact hkΓ) (by simp only [hid']; exact hs)
          refine ⟨u, by rw [hdx']; exact hu, ?_⟩
          rw [hid'] at hdxk
          have hs' := hseed V.size k s' u (by rw [hn, hk']) hdxk
          cases hr : seed V.size with
          | none => rw [hr] at hs'; exact hs'
          | some r =>
              rw [hr] at hs'
              have hrl := (hseedk r hr).2
              simp only [Tangent.TangentAt] at hs' ⊢
              rw [Ref.read_extract_of_lt (by omega)]
              exact hs'
        · -- a constant
          have hpush : stT₁ = { stT with tangents := stT.tangents.push none } := by
            have hs : seed V.size = none := hunseeded V.size fun k p h => by
              rw [hn, hk'] at h; cases h
            rcases Tangent.step_ok hstep with ⟨r', hr', -, -⟩ | ⟨-, o, refs, -, -, ho, -⟩ |
              ⟨-, -, rfl⟩
            · rw [hs] at hr'; cases hr'
            · rw [hn, hk'] at ho; cases ho
            · rfl
          obtain ⟨hext, hrel⟩ := place_tangent hpl x dx d (E.extract 0 stT₁.builder.nodes.size)
          exact ⟨none, by rw [hpush], hext, ⟨_, rfl⟩, hrel⟩
        · -- an operator
          have hs : seed V.size = none := hunseeded V.size fun k p h => by
            rw [hn, hk'] at h; cases h
          rcases Tangent.step_ok hstep with ⟨r', hr', -, -⟩ |
            ⟨-, o, refs', stT₂, t, ho, hrule, rfl⟩ | ⟨-, hno, -⟩
          · rw [hs] at hr'; cases hr'
          · rw [hn, hk'] at ho
            simp only [Option.some.injEq, Node.op.injEq] at ho
            obtain ⟨rfl, rfl⟩ := ho
            obtain ⟨ins', s', op', ho', hagree⟩ := hrules V.size _ refs (by rw [hn, hk'])
            simp only [Sigma.mk.inj_iff] at ho'
            obtain ⟨rfl, hh⟩ := ho'
            simp only [heq_eq_eq, Sigma.mk.inj_iff, List.cons.injEq, Port.mk.injEq, and_true,
              true_and] at hh
            obtain ⟨rfl, hop⟩ := hh
            obtain rfl := eq_of_heq hop
            obtain ⟨hTT₂, htan₂⟩ := hagree.1 _ _ _ _ _ _ hrule
            have hsem := hagree.2
            rw [hk'] at hys
            obtain ⟨values, hvals, hu, rfl⟩ := node_op_eval hdetach hVW hm ha hra hspec hres hys
            have hT₂F : stT₂.Extends stF := ⟨hT₁F.1, hT₁F.2, hT₁F.3⟩
            have hsizeT : stT.builder.nodes.size ≤ E.size := by
              rw [hEsize]; exact (hTT₂.trans hT₂F).size_le
            have hkT : V.size < stT.builder.nodes.size := by
              have := hinitT.size_le; simp at this; omega
            have hagree := hsem R jvp hspec hjvp stT stT₂ ⟨V.size, 0⟩ refs.toList _ t hrule
              stF.payload (erasedInputs x) (E.extract 0 stT.builder.nodes.size)
              (E.extract 0 stT₂.builder.nodes.size) values _ _
              (by simp; omega)
              (fun i _ hi => hT₂F.payload i hi)
              (mapM_read_extract_mono (by omega) _ hvals) hu
              (by
                simp only [Ref.read]
                rw [Array.getElem?_extract]
                simp only [show V.size < min stT.builder.nodes.size E.size - 0 by omega,
                  ↓reduceIte, Nat.zero_add, hEk]
                rfl)
              (tangents_rel (dctx := st.data.jvpCtx x dx d) hsingle hT hts ins refs.toList vs a
                xs hm ha hres)
              (by
                rw [Tangent.appended_eq hTT₂ hT₂F]
                have := runFrom_extract hE (n := stT.builder.nodes.size)
                  (m := stT₂.builder.nodes.size - stT.builder.nodes.size)
                  (by have := hT₂F.size_le; simp; omega)
                rwa [Nat.add_sub_cancel' hTT₂.size_le] at this)
            refine ⟨t, by rw [← htan₂], ⟨_, dctxOf_snoc st _ x dx d⟩, ⟨_, rfl⟩, fun s' v' hr => ?_⟩
            simp only [List.cons.injEq, Option.some.injEq, Sigma.mk.inj_iff, Port.mk.injEq,
              and_true, true_and] at hr
            obtain ⟨rfl, hv⟩ := hr
            obtain rfl := eq_of_heq hv
            refine ⟨_, varTensor_ofTensor ?_, hagree⟩
            rw [dctxOf_snoc, ← size_dctxOf st x dx d]
            simp [GraphM.opNode_jvp]
          · exact absurd (by rw [hn, hk']) (hno _ refs)
      obtain ⟨t, htan, ⟨more', hmore'⟩, hsingle₁, hrel⟩ := key
      have hts₁ : stT₁.tangents.size = (V.push outs).size := by
        rw [htan, Array.size_push, Array.size_push, hts]
      refine run_tangent hdetach hE hinit hN hrules hseed hunseeded n (V.push outs) st₁ stT₁
        (by simp; omega) (by simp; omega) hts₁ (hinitT.trans hTT₁) ?_ ?_ ?_ ?_ ?_
        (by rw [Array.size_push]; exact hfold) h₂
      · rw [hmore]; exact hin.imp fun _ _ h => erase_append h more
      · rw [Array.size_push, ← hW₁]
        simpa only [RowsRel, Array.toList_push] using
          List.rel_append (hVW.append more |> (hmore ▸ ·)) (.cons hout .nil)
      · intro j row hrow
        rw [Array.getElem?_push] at hrow
        split_ifs at hrow
        · obtain rfl := Option.some.inj hrow; exact hsingle₁
        · exact hsingle j row hrow
      · obtain ⟨m, hm⟩ := hdx
        exact ⟨m ++ more', by rw [hmore', hm, Array.append_assoc]⟩
      · intro j row t' hrow ht'
        rw [Array.getElem?_push] at hrow
        rw [htan, Array.getElem?_push, hts] at ht'
        by_cases hj : j = V.size
        · simp only [hj, ↓reduceIte, Option.some.injEq] at hrow ht'
          subst hrow ht'
          exact hrel
        · simp only [hj, ↓reduceIte] at hrow ht'
          rw [hmore']
          exact TangentRel.extract_mono ((hT j row t' hrow ht').append more') hnT

end TorchLean.IR.Typed

namespace TorchLean.IR

open TypedGraph TypedGraph.GraphM

/-- **The tangent graph computes the JVP of the typed view.** Take a graph `G` whose typed view
over the inputs `Γ`, with output `out` of `G` a value of shape `τ`, is `GT`, at a scalar without
differentiation metadata, and its tangent graph `g` with payload `P'`, where the tangent rule of
every operator node agrees with its forward-mode rule (`Tangent.RuleAgrees`). Seed only input
nodes: at a value input `k` the seed reads, in the run `E` of `g` on the inputs `x`, the tangent
`dx` has at `k` (`Typed.erasedInputs`), or there is no seed and that tangent is zero. Then the
tangent output of `out` (output `G.outputs.size + out` of `g`) reads `GT.jvp x dx d` there. -/
theorem Graph.tangent_jvp {α Δ : Type} [Storage α] [Context α] {Γ : List Shape}
    (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {G : Graph} {P : Payload α} {τ : Shape} {out : Nat} {GT : TypedGraph α Γ τ Δ}
    (hT : G.typed P Γ τ out = .ok GT) {seed : Nat → Option Ref} {jets : Bool} {g : Graph}
    {P' : Payload α} {ts : Array (Option Ref)} (htan : G.tangent P seed jets = .ok (g, P', ts))
    (hrules : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
      ∃ (ins : List Port) (s : Shape) (op : Op ins [.value s]), o = ⟨ins, [.value s], op⟩ ∧
        Tangent.RuleAgrees (α := α) op)
    (x dx : TensorPack α Γ) (d : Δ) {E : Array (List (ErasedValue α))}
    (hE : g.run P' (Typed.erasedInputs x) = .ok E)
    (hseed : ∀ (j k : Nat) (s : Shape) (u : Tensor α s),
      G.nodes[j]? = some (.input k (.value s)) →
        (Typed.erasedInputs dx)[k]? = some ⟨.value s, u⟩ → Tangent.TangentAt E s u (seed j))
    (hunseeded : ∀ j : Nat, (∀ k p, G.nodes[j]? ≠ some (.input k p)) → seed j = none) :
    ∃ o, g.outputs[G.outputs.size + out]? = some o ∧
      o.read E = .ok ⟨.value τ, GT.jvp x dx d⟩ := by
  -- the tangent graph: the node steps, the output steps, the built graph
  unfold Graph.tangent at htan
  obtain ⟨stN, hfold, htan⟩ := Except.bind_eq_ok_iff.1 htan
  obtain ⟨⟨stF, outs⟩, houts, htan⟩ := Except.bind_eq_ok_iff.1 htan
  obtain ⟨g', hbuild, htan⟩ := Except.bind_eq_ok_iff.1 htan
  simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at htan
  obtain ⟨rfl, rfl, rfl⟩ := htan
  obtain rfl := Graph.Builder.build_eq hbuild
  have hE' : runFrom (Node.eval stF.payload (Typed.erasedInputs x)) #[]
      stF.builder.nodes.toList = .ok E := hE
  have hkeeps : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
      ∀ (st₀ st₁ : Tangent.State α) y xs dxs t, Tangent.rule st₀ y o xs dxs = .ok (st₁, t) →
        st₀.Extends st₁ ∧ st₁.tangents = st₀.tangents := by
    intro j o refs hn st₀ st₁ y xs dxs t hr
    obtain ⟨ins, s, op, rfl, hop⟩ := hrules j o refs hn
    exact hop.1 st₀ st₁ y xs dxs t hr
  rw [List.range_eq_range'] at hfold
  obtain ⟨hIN, hsizeN, -⟩ := Tangent.foldlM_step_extends hkeeps _ 0 _ stN hfold
  rw [← Array.foldlM_toList] at houts
  obtain ⟨hNF, htanF, hsizeO, -, hreadO⟩ :=
    Tangent.foldlM_output hE' G.outputs.toList stN stF #[] outs houts (Tangent.State.Extends.refl _)
  have hinit := hIN.trans hNF
  -- the typed view: the replay and its output
  unfold Graph.typed Graph.typedWith TypedGraph.lower at hT
  obtain ⟨⟨outVar, st⟩, hrun, hT⟩ := Except.bind_eq_ok_iff.1 hT
  obtain ⟨output, hidx, hT⟩ := Except.bind_eq_ok_iff.1 hT
  cases hT
  obtain ⟨r, st₁, h₁, h₂⟩ := Typed.run_bind_ok hrun
  cases r with
  | error e =>
      simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | ok V =>
  obtain ⟨hrows, hsingle, hrel⟩ := Typed.run_tangent hdetach hE' hinit hNF hrules hseed
    hunseeded G.nodes.size #[] GraphM.empty
    { builder := ⟨G.nodes⟩, base := P, jets } rfl (Nat.zero_le _) rfl
    (Tangent.State.Extends.refl _) (by rw [Typed.ctxOf_empty]; exact Typed.valueInputs_rel x d)
    (by simp [Typed.RowsRel]) (fun _ _ h => by simp at h)
    ⟨#[], by rw [Typed.dctxOf_empty, Array.append_empty]⟩ (fun _ _ _ h => by simp at h)
    hfold h₁
  cases ho : G.outputs[out]? with
  | none =>
      simp [ho, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift, bind,
        Except.bind] at h₂
  | some r =>
  cases hv : Replay.lookup V r with
  | none =>
      simp [ho, hv, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift,
        bind, Except.bind] at h₂
  | some val =>
  simp only [ho, hv, Option.bind_some] at h₂
  rcases val with ⟨⟨k, t⟩, v⟩
  -- the output is a value of shape `τ`
  have hval : k = .value ∧ t = τ := by
    revert h₂
    cases k with
    | scalar role =>
        cases role with
        | value =>
            by_cases ht : t = τ
            · exact fun _ => ⟨rfl, ht⟩
            · simp [ht, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw, StateT.lift,
                bind, Except.bind]
        | frozen | detached => simp [StateT.run, MonadExcept.throw, throwThe,
            MonadExceptOf.throw, StateT.lift, bind, Except.bind]
    | index | bool | integer => simp [StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw,
        StateT.lift, bind, Except.bind]
  obtain ⟨rfl, ht⟩ := hval
  subst t
  simp only [↓reduceIte, StateT.run, pure, StateT.pure, Except.pure, Except.ok.injEq,
    Prod.mk.injEq] at h₂
  obtain ⟨rfl, rfl⟩ := h₂
  -- the row of the output's node is that one value
  have hEsize : E.size = stF.builder.nodes.size := by
    simpa using (runFrom_prefix _ #[] E hE').1
  have hNle : G.nodes.size ≤ stF.builder.nodes.size := by simpa using hinit.size_le
  have hVsize : V.size = G.nodes.size := by
    have := hrows.length_eq
    simp only [Array.length_toList, Array.size_extract] at this
    omega
  unfold Replay.lookup at hv
  cases hrow : V[r.node]? with
  | none => simp [hrow] at hv
  | some row =>
  obtain ⟨o, rfl⟩ := hsingle r.node row hrow
  have hout0 : r.out = 0 := by
    cases h : r.out with
    | zero => rfl
    | succ n => simp [hrow, h] at hv
  simp only [hrow, hout0, Option.bind_some, List.getElem?_cons_zero, Option.join_some,
    Option.some.injEq] at hv
  subst hv
  have hlt : r.node < G.nodes.size := hVsize ▸ (Array.getElem?_eq_some_iff.1 hrow).1
  -- the tangent of the output's node is the JVP of the typed view
  have hts : r.node < stN.tangents.size := by rw [hsizeN]; simpa using hlt
  obtain ⟨u, hu, htu⟩ := hrel r.node _ stN.tangents[r.node] hrow (Array.getElem?_eq_getElem hts)
    τ v rfl
  have hjvp : u = TensorPack.getIdx (Tape.GraphData.jvpCtx st₁.data x dx d) output := by
    have hz := Typed.varTensor_of_toIdx (Tape.GraphData.jvpCtx st₁.data x dx d) hidx
    change Typed.varTensor _ v = _ at hz
    unfold Typed.dctxOf at hu
    rw [hu] at hz
    exact Option.some.inj hz
  -- the output's node declares the value port of shape `τ`
  have hport : (G.nodes[r.node]?).bind (·.outs[r.out]?) = some (.value τ) := by
    obtain ⟨ys, hys, hEk⟩ := runFrom_eval_extract hE' (k := r.node) (by simp; omega)
    have hports := Node.eval_ports hys
    have hnode : stF.builder.nodes.toList[r.node]'(by simp; omega) = G.nodes[r.node] := by
      have := hinit.getElem? (i := r.node) (by simpa using hlt)
      simp only [Array.getElem?_eq_getElem (show r.node < stF.builder.nodes.size by omega),
        Array.getElem?_eq_getElem hlt, Option.some.injEq] at this
      simpa using this
    rw [hnode] at hports
    have hW := List.forall₂_getElem? hrows r.node
    rw [Array.getElem?_toList, Array.getElem?_toList, hrow, Array.getElem?_extract] at hW
    simp only [show r.node < min G.nodes.size E.size - 0 by omega, ↓reduceIte, Nat.zero_add,
      hEk] at hW
    cases hW with
    | some hW =>
        cases hW with
        | cons hw hnil =>
            cases hnil
            rename_i w
            obtain ⟨y, rfl⟩ := Typed.erase_port (by simpa using hw)
            rw [Array.getElem?_eq_getElem hlt, hout0]
            simp only [Option.bind_some]
            rw [← hports]
            rfl
  obtain ⟨o', ho', hro'⟩ := hreadO out r τ u (by simpa using ho) hport
    (by rw [Array.getElem?_eq_getElem hts]; exact Tangent.TangentAt.of_extract htu)
  refine ⟨o', ?_, ?_⟩
  · rw [Array.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
    simpa using ho'
  · rw [hjvp] at hro'
    exact hro'


/-- **Over `ℝ`, the tangent graph computes the derivative.** Under the hypotheses of
`Graph.tangent_jvp` at `ℝ`, where every node of the typed view has its derivative at the point it
runs from `x` (`Tape.GraphData.FDerivCorrectAt`) and `Graph.eval` of `G` succeeds at every input
with output `out` the value `F y`, the tangent output of `out` reads a tensor whose flattening is
the derivative of `F` at `x` along `dx`. -/
theorem Graph.tangent_eq_fderiv {Δ : Type} {Γ : List Shape} {G : Graph} {P : Payload ℝ}
    {τ : Shape} {out : Nat} {GT : TypedGraph ℝ Γ τ Δ} (hT : G.typed P Γ τ out = .ok GT)
    {seed : Nat → Option Ref} {jets : Bool} {g : Graph} {P' : Payload ℝ}
    {ts : Array (Option Ref)} (htan : G.tangent P seed jets = .ok (g, P', ts))
    (hrules : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
      ∃ (ins : List Port) (s : Shape) (op : Op ins [.value s]), o = ⟨ins, [.value s], op⟩ ∧
        Tangent.RuleAgrees (α := ℝ) op)
    (x dx : TensorPack ℝ Γ) (d : Δ) {E : Array (List (ErasedValue ℝ))}
    (hE : g.run P' (Typed.erasedInputs x) = .ok E)
    (hseed : ∀ (j k : Nat) (s : Shape) (u : Tensor ℝ s),
      G.nodes[j]? = some (.input k (.value s)) →
        (Typed.erasedInputs dx)[k]? = some ⟨.value s, u⟩ → Tangent.TangentAt E s u (seed j))
    (hunseeded : ∀ j : Nat, (∀ k p, G.nodes[j]? ≠ some (.input k p)) → seed j = none)
    (hcorrect : Tape.GraphData.FDerivCorrectAt GT.nodes d (TensorPack.toVec x))
    {F : TensorPack ℝ Γ → Tensor ℝ τ}
    (hF : ∀ y, ∃ ys, G.eval P (Typed.erasedInputs y) = .ok ys ∧
      ys[out]? = some ⟨.value τ, F y⟩) :
    ∃ o t, g.outputs[G.outputs.size + out]? = some o ∧ o.read E = .ok ⟨.value τ, t⟩ ∧
      Tensor.toVec t = fderiv ℝ (fun y => Tensor.toVec (F (TensorPack.ofVec y)))
        (TensorPack.toVec x) (TensorPack.toVec dx) := by
  obtain ⟨o, ho, hro⟩ := Graph.tangent_jvp rfl hT htan hrules x dx d hE hseed hunseeded
  have hFG : F = fun y => GT.forward y d := funext fun y => by
    obtain ⟨ys, hys, hout⟩ := hF y
    have h := Graph.typed_forward rfl hT y d hys
    rw [hout] at h
    simpa using h
  refine ⟨o, _, ho, hro, ?_⟩
  rw [hFG]
  exact TypedGraph.jvp_eq_fderiv GT x dx d hcorrect

end TorchLean.IR
