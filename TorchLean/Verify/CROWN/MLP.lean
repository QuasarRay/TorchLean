/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN
public import TorchLean.Verify.CROWN.Activation.ReLU
public import TorchLean.Verify.CROWN.Op.Alpha
public import TorchLean.Verify.CROWN.Op.BackwardRun
public import TorchLean.Verify.Monotonicity.Graph
public import TorchLean.NN.IR.Builder
public import TorchLean.NN.Models.MLP
public import TorchLean.NN.Models.MLP.Sequential
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Verify.CROWN.FlatBox.Real

/-!
# Interval bounds of the two-layer MLP

The interval bound propagation `MLP.boundIBP l1 l2` of the library MLP `MLP.forward l1 l2`
(`TorchLean.NN.Models.MLP`), the model that `nn.mlp inDim outDim { hiddenWidths := [hidDim] }`
evaluates to: the box of the first layer (`Linear.evalOnBox`, which is `IBP.linear` with the bias as
a point box), its ReLU (`FlatBox.relu`) and the box of the second layer.

It is the interval pass of graphs, `Op.runIBP`, on the MLP's graph. `MLP.graph` is the chain of a
dense layer, ReLU and a dense layer (`Monotonicity.Certificate.graph`), and `MLP.payload l1 l2`
holds the weights and biases of `l1` and `l2`. At every scalar without NaNs, `MLP.runIBP_graph`
proves that the pass gives `MLP.boundIBP l1 l2 xB` at the graph's output on an ordered input box
`xB`. Over `ℝ`, `MLP.boundIBP_sound` follows from the soundness of the pass (`Op.runIBP_encloses`)
and the run of the graph (`Monotonicity.Certificate.run_graph`): `MLP.boundIBP l1 l2 xB` contains
`MLP.forward l1 l2 x` for every `x` in `xB`. The other passes on graphs of registered operators and
their soundness theorems, including α-CROWN with and without ReLU phases, are in
`TorchLean.CROWN.Op`.

`boundIBP` is the interval bound propagation of Gowal et al. (2018), Sec. 3.
Their Eq. (6) carries an affine layer in center-radius form, `μ' = W μ + b` and `r' = |W| r`.
`IBP.linear` uses the endpoint form, the smaller of `w * lo` and `w * hi` for each weight on the
lower side, which gives the same box over `ℝ` and lets each product round in one known direction.
The ReLU step is their Eq. (7), `[max lo 0, max hi 0]`, and both biases enter as point boxes.

Main declarations: `MLP.boundIBP`, `MLP.runIBP_graph`, `MLP.boundIBP_sound`.

References:
- CROWN: Zhang et al.,
  "Efficient Neural Network Robustness Certification with General Activation Functions",
  NeurIPS 2018, arXiv:1811.00866, Sec. 3.2 (the ReLU line of `ReLU.relaxUpperScalar_sound`).
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920.
- IBP: Gowal et al., "On the Effectiveness of Interval Bound Propagation for Training Verifiably
  Robust Models", 2018, arXiv:1810.12715, Sec. 3, Eqs. (6) and (7).
-/

@[expose] public section


namespace TorchLean.CROWN

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Output box of `MLP.forward l1 l2` over the input box `xB` by interval propagation alone: the box of
the first layer with its bias as a point box (`Linear.evalOnBox`), its ReLU and the box of the
second layer.

It is cheaper than the CROWN box of a graph output (`CROWN.Op.outputBoxCROWN?`) and usually looser.
It is what the interval pass of graphs gives on the MLP's graph (`MLP.runIBP_graph`), and over `ℝ`,
`MLP.boundIBP_sound` proves that it contains `MLP.forward l1 l2 x` for every `x` in `xB`.
-/
def MLP.boundIBP {inDim hidDim outDim : Nat} [BoundOps α]
  (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim)
  (xB : Box α (.dim inDim .scalar)) : Box α (.dim outDim .scalar) :=
  l2.evalOnBox (FlatBox.relu ⟨hidDim, l1.evalOnBox xB⟩).box

/-- The layers of `MLP.forward` as a chain of the monotonicity checker: a dense layer
`inDim → hidDim`, ReLU and a dense layer `hidDim → outDim`. The graph of a chain and the payload of
its parameters read only the shapes of its rational layers, which are zero here. -/
def MLP.chain (inDim hidDim outDim : Nat) : Monotonicity.Certificate [inDim] [outDim] :=
  .comp (.linear ⟨Tensor.full _ 0, Tensor.full _ 0⟩)
    (.comp (.relu [hidDim]) (.linear ⟨Tensor.full _ 0, Tensor.full _ 0⟩))

/-- The graph of `MLP.forward`: graph input `0` at node `0`, the weight, the bias and `Op.linear` of
the first layer at nodes `1` to `3`, `Op.relu` at node `4`, those of the second layer at nodes `5`
to `7`, and output `0` of node `7` as the graph's output. -/
abbrev MLP.graph (inDim hidDim outDim : Nat) : IR.Graph :=
  (MLP.chain inDim hidDim outDim).graph

/-- The constants of `MLP.graph`: the weights and biases of `l1` and `l2` (`MLP.state`). -/
abbrev MLP.payload {inDim hidDim outDim : Nat} (l1 : Linear α inDim hidDim)
    (l2 : Linear α hidDim outDim) : IR.Payload α :=
  (MLP.chain inDim hidDim outDim).payloadOf (MLP.state l1 l2)

section Pass

variable [BoundOps α]

/-- One row of `FlatBox.linear?` on a box of the layer's input width is the layer's box. -/
private theorem linear?_one {n m : Nat} (l : Linear α n m) (B : Box α [n]) :
    FlatBox.linear? ⟨n, m, l⟩ 1 ⟨n, B⟩ = some ⟨m, l.evalOnBox B⟩ := by
  have key : ∀ (k : Nat) (hk : k = m) (lo hi : Tensor α [k]),
      (∀ i : Fin k, lo.getScalar i = (l.evalOnBox B).lo.getScalar (Fin.cast hk i)) →
      (∀ i : Fin k, hi.getScalar i = (l.evalOnBox B).hi.getScalar (Fin.cast hk i)) →
      (⟨k, lo, hi⟩ : FlatBox α) = ⟨m, l.evalOnBox B⟩ := by
    intro k hk lo hi hlo hhi
    subst hk
    have hl : lo = (l.evalOnBox B).lo := Tensor.ext_vector fun i => hlo i
    have hh : hi = (l.evalOnBox B).hi := Tensor.ext_vector fun i => hhi i
    subst hl hh
    rfl
  have hrow : FlatBox.row ⟨n, B⟩ n 0 = B := by
    obtain ⟨lo, hi⟩ := B
    simp only [FlatBox.row, Nat.zero_mul, Nat.zero_add]
    congr 1 <;> exact Tensor.ext_vector fun j => by
      rw [Tensor.getScalar_ofFn, getAtOrZero_eq_getScalar]
  have hcast : ∀ i : Fin (1 * m), i.modNat = Fin.cast (Nat.one_mul _) i := fun i =>
    Fin.ext (Nat.mod_eq_of_lt (by simpa using i.isLt))
  have hdiv : ∀ i : Fin (1 * m), i.divNat = 0 := fun _ => Subsingleton.elim _ _
  simp only [FlatBox.linear?, Nat.one_mul, ↓reduceIte, FlatBox.ofRows, Option.some.injEq]
  refine key _ (Nat.one_mul _) _ _ (fun i => ?_) (fun i => ?_) <;>
    simp only [Tensor.getScalar_ofFn, Array.getElem_ofFn, hdiv, Fin.val_zero, hrow, hcast]

variable [NonlinearBoundOps α]

/-- At every scalar without NaNs, the interval pass of graphs (`Op.runIBP`) on `MLP.graph`, with the
weights and biases of `l1` and `l2` and the seed `xB` at the graph input, gives at the output node
`7` the box `MLP.boundIBP l1 l2 xB`, when `xB` has ordered endpoints (`Box.isOrdered`, which the
pass checks of a seed). -/
theorem MLP.runIBP_graph (hnan : ∀ a : α, Algebraic.isNaN a = false) {inDim hidDim outDim : Nat}
    (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim) (xB : Box α [inDim])
    (hxB : Box.isOrdered xB.lo xB.hi = true) :
    ((Op.runIBP (MLP.graph inDim hidDim outDim) (MLP.payload l1 l2)
        (Op.inputSeeds (MLP.graph inDim hidDim outDim) [⟨inDim, xB⟩]))[7]?).join =
      some ⟨outDim, MLP.boundIBP l1 l2 xB⟩ := by
  let G := MLP.graph inDim hidDim outDim
  let P := MLP.payload l1 l2
  let f := Op.step? G P (Op.ibp? G P) (Op.inputSeeds G [⟨inDim, xB⟩])
  have hkeep : ∀ o : Option (FlatBox α),
      o.filter (fun B => B.box.lo.all (!Algebraic.isNaN ·) && B.box.hi.all (!Algebraic.isNaN ·)) =
        o := by
    intro o
    cases o with
    | none => rfl
    | some B => simp [Option.filter, Tensor.all_eq_true_iff, Tensor.forall_iff, hnan]
  have hn0 : G.nodes[0]? = some (.input 0 (.value [inDim])) := rfl
  have hn1 : G.nodes[1]? = some (.const (.value [hidDim, inDim])) := rfl
  have hn2 : G.nodes[2]? = some (.const (.value [hidDim])) := rfl
  have hn3 : G.nodes[3]? = some (.op ⟨_, _, Op.linear (lead := []) (inDim := inDim)
      (outDim := hidDim)⟩ #[⟨1, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩]) := rfl
  have hn4 : G.nodes[4]? = some (.op ⟨_, _, Op.relu (s := [hidDim])⟩ #[⟨3, 0⟩]) := rfl
  have hn5 : G.nodes[5]? = some (.const (.value [outDim, hidDim])) := rfl
  have hn6 : G.nodes[6]? = some (.const (.value [outDim])) := rfl
  have hn7 : G.nodes[7]? = some (.op ⟨_, _, Op.linear (lead := []) (inDim := hidDim)
      (outDim := outDim)⟩ #[⟨5, 0⟩, ⟨6, 0⟩, ⟨4, 0⟩]) := rfl
  have hc1 : P.const? 1 = some ⟨.value [hidDim, inDim], l1.weight⟩ := rfl
  have hc2 : P.const? 2 = some ⟨.value [hidDim], l1.bias⟩ := rfl
  have hc5 : P.const? 5 = some ⟨.value [outDim, hidDim], l2.weight⟩ := rfl
  have hc6 : P.const? 6 = some ⟨.value [outDim], l2.bias⟩ := rfl
  have e0 : f (Op.tabulate f 0) 0 = some ⟨inDim, xB⟩ := by
    show Op.step? G P (Op.ibp? G P) (Op.inputSeeds G [⟨inDim, xB⟩]) (Op.tabulate f 0) 0 = _
    simp [Op.step?, hkeep, hn0, Op.inputSeeds, Op.isInputBox, hxB, Port.Kind.isScalar]
  have e3 : f (Op.tabulate f 3) 3 = some ⟨hidDim, l1.evalOnBox xB⟩ := by
    have h0 : Op.box? (Op.tabulate f 3) ⟨0, 0⟩ = some ⟨inDim, xB⟩ := by
      simp only [Op.box?, ↓reduceIte, Op.tabulate_getElem?_self (show 0 < 3 by omega), e0,
        Option.join_some]
    have hk : (Op.intervalRule ⟨_, _, Op.linear (lead := []) (inDim := inDim)
        (outDim := hidDim)⟩).kind = .shared := rfl
    have hc : (Op.intervalRule ⟨_, _, Op.linear (lead := []) (inDim := inDim)
        (outDim := hidDim)⟩).consts = 2 := rfl
    have hW : Op.constAt? G P ⟨1, 0⟩ (.value [hidDim, inDim]) = some l1.weight := by
      simp [Op.constAt?, Op.constValue?, hn1, hc1, Port.read_self, Except.toOption]
    have hb : Op.constAt? G P ⟨2, 0⟩ (.value [hidDim]) = some l1.bias := by
      simp [Op.constAt?, Op.constValue?, hn2, hc2, Port.read_self, Except.toOption]
    show Op.step? G P (Op.ibp? G P) (Op.inputSeeds G [⟨inDim, xB⟩]) (Op.tabulate f 3) 3 = _
    rw [Op.step?, hkeep, hn3]
    dsimp only
    simp only [show (#[(⟨1, 0⟩ : IR.Ref), ⟨2, 0⟩, ⟨0, 0⟩].all fun x => x.out == 0) = true by simp,
      ↓reduceIte]
    rw [Op.ibp?_eq_shared? hk]
    simp only [Op.shared?, Op.readBoxes, Op.sharedTransfer, hc]
    simp [h0, hW, hb, show Shape.size ([] : Shape) = 1 from rfl, linear?_one]
  have e4 : f (Op.tabulate f 4) 4 = some (FlatBox.relu ⟨hidDim, l1.evalOnBox xB⟩) := by
    have h3 : Op.box? (Op.tabulate f 4) ⟨3, 0⟩ = some ⟨hidDim, l1.evalOnBox xB⟩ := by
      simp only [Op.box?, ↓reduceIte, Op.tabulate_getElem?_self (show 3 < 4 by omega), e3,
        Option.join_some]
    have hk : (Op.intervalRule ⟨_, _, Op.relu (s := [hidDim])⟩).kind = .shared := rfl
    have hc : (Op.intervalRule ⟨_, _, Op.relu (s := [hidDim])⟩).consts = 0 := rfl
    show Op.step? G P (Op.ibp? G P) (Op.inputSeeds G [⟨inDim, xB⟩]) (Op.tabulate f 4) 4 = _
    rw [Op.step?, hkeep, hn4]
    dsimp only
    simp only [show (#[(⟨3, 0⟩ : IR.Ref)].all fun x => x.out == 0) = true by simp, ↓reduceIte]
    rw [Op.ibp?_eq_shared? hk]
    simp only [Op.shared?, Op.readBoxes, Op.sharedTransfer, hc]
    simp [h3]
  have e7 : f (Op.tabulate f 7) 7 = some ⟨outDim, MLP.boundIBP l1 l2 xB⟩ := by
    have h4 : Op.box? (Op.tabulate f 7) ⟨4, 0⟩ =
        some ⟨hidDim, (FlatBox.relu ⟨hidDim, l1.evalOnBox xB⟩).box⟩ := by
      simp only [Op.box?, ↓reduceIte, Op.tabulate_getElem?_self (show 4 < 7 by omega), e4,
        Option.join_some]
      rfl
    have hk : (Op.intervalRule ⟨_, _, Op.linear (lead := []) (inDim := hidDim)
        (outDim := outDim)⟩).kind = .shared := rfl
    have hc : (Op.intervalRule ⟨_, _, Op.linear (lead := []) (inDim := hidDim)
        (outDim := outDim)⟩).consts = 2 := rfl
    have hW : Op.constAt? G P ⟨5, 0⟩ (.value [outDim, hidDim]) = some l2.weight := by
      simp [Op.constAt?, Op.constValue?, hn5, hc5, Port.read_self, Except.toOption]
    have hb : Op.constAt? G P ⟨6, 0⟩ (.value [outDim]) = some l2.bias := by
      simp [Op.constAt?, Op.constValue?, hn6, hc6, Port.read_self, Except.toOption]
    show Op.step? G P (Op.ibp? G P) (Op.inputSeeds G [⟨inDim, xB⟩]) (Op.tabulate f 7) 7 = _
    rw [Op.step?, hkeep, hn7]
    dsimp only
    simp only [show (#[(⟨5, 0⟩ : IR.Ref), ⟨6, 0⟩, ⟨4, 0⟩].all fun x => x.out == 0) = true by simp,
      ↓reduceIte]
    rw [Op.ibp?_eq_shared? hk]
    simp only [Op.shared?, Op.readBoxes, Op.sharedTransfer, hc]
    simp [h4, hW, hb, show Shape.size ([] : Shape) = 1 from rfl]
    exact linear?_one _ _
  show ((Op.tabulate f G.nodes.size)[7]?).join = _
  rw [show G.nodes.size = 8 from rfl, Op.tabulate_getElem?_self (by omega), e7]
  rfl

end Pass

/-- At `ℝ` a box that contains a point has ordered endpoints. -/
private theorem isOrdered_of_contains {n : Nat} {B : Box ℝ [n]} {x : Tensor ℝ [n]}
    (h : Box.Contains (α := ℝ) B x) : Box.isOrdered B.lo B.hi = true := by
  simp only [Box.isOrdered, Tensor.all_eq_true_iff, Tensor.forall_iff]
  rintro ⟨i, ⟨⟩⟩
  have hi := h i
  simp only [Tensor.le, Tensor.zipWith_apply, id, Context.isAtMost_iff]
  exact le_trans hi.1 hi.2

/-- Over `ℝ`, `MLP.boundIBP l1 l2 xB` contains `MLP.forward l1 l2 x` for every `x` in `xB`: the run
of `MLP.graph` on `MLP.payload l1 l2` and `x` returns `MLP.forward l1 l2 x`
(`Monotonicity.Certificate.run_graph`), and the box of the interval pass at its output, which is
`MLP.boundIBP l1 l2 xB` (`MLP.runIBP_graph`), encloses it (`Op.runIBP_encloses`). -/
theorem MLP.boundIBP_sound {inDim hidDim outDim : Nat}
  (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim)
  (xB : Box ℝ (.dim inDim .scalar))
  (x : Tensor ℝ [inDim])
  (hx : Box.Contains (α:=ℝ) xB x) :
  Box.Contains (α:=ℝ) (MLP.boundIBP (α:=ℝ) l1 l2 xB) (MLP.forward (α:=ℝ) l1 l2 x) := by
  obtain ⟨values, hrun, -, hout⟩ := (MLP.chain inDim hidDim outDim).run_graph (MLP.state l1 l2) x
  have hin : ∀ v, [(⟨.value [inDim], x⟩ : ErasedValue ℝ)][0]? = some v →
      ∃ t, Op.flatOf v = some t ∧ Op.Directed.Encloses ⟨inDim, xB⟩ t := by
    intro v hv
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hv
    subst hv
    refine ⟨_, Op.flatOf_value x, ?_⟩
    simp only [Op.Directed.Encloses, Directed.RowEncloses]
    refine ⟨(Shape.size_vector inDim).symm, fun i => ?_⟩
    have hi : i.val < inDim := by simpa [Graph.flatOfSome] using i.isLt
    rw [Op.getAtOrZero_flatOfSome_vector, getAtOrZero_eq_getScalar _ ⟨i.val, hi⟩,
      getAtOrZero_eq_getScalar _ ⟨i.val, hi⟩, getAtOrZero_eq_getScalar _ ⟨i.val, hi⟩]
    exact hx ⟨i.val, hi⟩
  obtain ⟨t, ht, henc⟩ := Op.runIBP_encloses hrun (Op.Directed.realPayload_self _) hin 7 _
    (MLP.runIBP_graph (fun a => Context.isNaN_real a) l1 l2 xB (isOrdered_of_contains hx))
  have hv := Op.Alpha.runValue?_of_read
    (Monotonicity.Certificate.output_out (MLP.chain inDim hidDim outDim) 1 ⟨0, 0⟩ rfl) hout
  change Op.runValue? values 7 = _ at hv
  rw [hv, Op.flatOf_value, Option.some.injEq] at ht
  subst ht
  simp only [Op.Directed.Encloses, Directed.RowEncloses] at henc
  intro i
  obtain ⟨hlo, hhi⟩ := henc.2 ⟨i.val, by simp [Graph.flatOfSome]⟩
  rw [Op.getAtOrZero_flatOfSome_vector, getAtOrZero_eq_getScalar _ i,
    getAtOrZero_eq_getScalar _ i] at hlo hhi
  exact ⟨hlo, hhi⟩

end TorchLean.CROWN
