/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Rational.Forward

/-!
# Exact checks of supplied affine bounds

`checkUpper` decides over `ℚ` that every row of an affine form is nonpositive, or negative, on a
box, from the upper ends of its interval evaluation (`checkUpper_sound`). `dominates b e xB` decides
that the bounds `b` contain the bounds `e` at every point of the box `xB`, by `checkUpper` on the
two differences of their forms (`dominates_sound`).

`checkTable` checks a table of supplied affine bounds on any graph of registered operators, node by
node, without recomputing it: each present entry must dominate, over the input box, the forward
step at its node (`Op.alphaStep?`) on the entries before it and on the boxes their forms give there
(`Op.concretize`). The step is the forward pass's, with every operator it has a rule for, so a
table from any producer is accepted when it is at least as loose as what one exact step makes of its
own entries. `checkTable_sound` proves that every entry of an accepted table, read as reals,
encloses its node's flat value at every real input of the box in a successful real run on the real
payload: `Op.encloses_of_contained`, through the cast of the step to `ℝ` (`alphaStep?_real`).
-/

@[expose] public section

namespace TorchLean.Certificate.Rational

open Tensor
open CROWN Graph
open CROWN.Op
open scoped RationalAlgebraic

/-- Whether the upper endpoint of every row of `upper` over the box `input` is negative when
`strict` is set and nonpositive otherwise. -/
def checkUpper {n m : Nat} (strict : Bool) (upper : Linear ℚ n m)
    (input : Box ℚ [n]) : Bool :=
  let bounds := IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩
  (List.finRange m).all fun i =>
    if strict then decide (bounds.hi.getScalar i < 0)
    else decide (bounds.hi.getScalar i ≤ 0)

/-- Interval bounds of an exact affine form over the input box enclose its real evaluation. -/
theorem affine_interval_encloses {n m : Nat} (a : Linear ℚ n m)
    (input : Box ℚ [n]) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i]) :
    ∀ i, (realTensor (IBP.linear a.weight input ⟨a.bias, a.bias⟩).lo).getScalar i ≤
      (Linear.forward (realAffine a) x).getScalar i ∧
      (Linear.forward (realAffine a) x).getScalar i ≤
        (realTensor (IBP.linear a.weight input ⟨a.bias, a.bias⟩).hi).getScalar i := by
  have h := IBP.linear_sound_real
    (realTensor a.weight) (realBox input) (Box.point (realTensor a.bias))
    x (realTensor a.bias) ((encloses_iff_getScalar (x := x)).mp hx) (Box.contains_point_self _)
  have hm := realBox_linear a.weight input ⟨a.bias, a.bias⟩
  have hlo := congrArg Box.lo hm
  have hhi := congrArg Box.hi hm
  simp only [realBox] at hlo hhi
  intro i
  have hi := h i
  change (IBP.linear (realTensor a.weight) (realBox input)
      (Box.point (realTensor a.bias))).lo.getScalar i ≤ _ ∧
    _ ≤ (IBP.linear (realTensor a.weight) (realBox input)
      (Box.point (realTensor a.bias))).hi.getScalar i at hi
  simp only [realBox, Box.point] at hi
  rw [← hlo, ← hhi] at hi
  exact hi

/-- Every accepted upper form is nonpositive throughout the real input box, and negative when
`strict` is set. -/
theorem checkUpper_sound {n m : Nat} (strict : Bool) (upper : Linear ℚ n m)
    (input : Box ℚ [n]) (h : checkUpper strict upper input = true)
    (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i]) (i : Fin m) :
    if strict then (Linear.forward (realAffine upper) x).getScalar i < 0
    else (Linear.forward (realAffine upper) x).getScalar i ≤ 0 := by
  have hi := (affine_interval_encloses upper input x hx i).2
  simp only [realTensor_getScalar] at hi
  have hcheck := (List.all_eq_true.mp h) i (List.mem_finRange i)
  cases strict with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hcheck ⊢
      have hr : (((IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩).hi.getScalar i : ℚ)
        : ℝ) ≤ 0 := by exact_mod_cast of_decide_eq_true hcheck
      exact hi.trans hr
  | true =>
      simp only [↓reduceIte] at hcheck ⊢
      have hr : (((IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩).hi.getScalar i : ℚ)
        : ℝ) < 0 := by exact_mod_cast of_decide_eq_true hcheck
      exact hi.trans_lt hr

/-- The difference `left - right` of two affine forms, coefficient by coefficient. -/
def affineDifference {n m : Nat} (left right : Linear ℚ n m) : Linear ℚ n m :=
  ⟨left.weight - right.weight, left.bias - right.bias⟩

/-- Evaluation of a difference of affine forms is the real difference of their evaluations. -/
theorem affineDifference_eval {n m : Nat} (left right : Linear ℚ n m)
    (x : Tensor ℝ [n]) (i : Fin m) :
    (Linear.forward (realAffine (affineDifference left right)) x).getScalar i =
      (Linear.forward (realAffine left) x).getScalar i -
        (Linear.forward (realAffine right) x).getScalar i := by
  simp only [Linear.forward, getScalar_add,
    Tensor.getScalar_contract_matvec_eq_sum, realAffine_eq,
    realTensor_get2, realTensor_getScalar, affineDifference]
  simp [get2_eq_apply, getScalar_eq_apply, Tensor.sub_def,
    sub_mul, Finset.sum_sub_distrib]
  ring

/-- Flat bounds of input width `n` and output width `m` as typed bounds, and none at other
widths. -/
def boundsOf? : FlatAffineBounds ℚ → (n m : Nat) → Option (AffineBounds ℚ n m)
  | ⟨n', m', a⟩, n, m => if h : n' = n ∧ m' = m then some (h.2 ▸ h.1 ▸ a) else none

/-- Bounds that `boundsOf?` reads are the flat bounds of those widths. -/
theorem boundsOf?_eq {b : FlatAffineBounds ℚ} {n m : Nat} {out : AffineBounds ℚ n m}
    (h : boundsOf? b n m = some out) : b = ⟨n, m, out⟩ := by
  obtain ⟨n', m', a⟩ := b
  simp only [boundsOf?] at h
  split at h
  · rename_i hd
    obtain ⟨rfl, rfl⟩ := hd
    cases h
    rfl
  · cases h

/-- Whether the bounds `b` contain the bounds `e` at every point of the box `xB`: `e` and the box
have the widths of `b` (`boundsOf?`), and the lower form of `b` minus that of `e` and the upper form
of `e` minus that of `b` are nonpositive on the box (`checkUpper`). -/
def dominates (b e : FlatAffineBounds ℚ) (xB : FlatBox ℚ) : Bool :=
  match boundsOf? e b.inDim b.outDim with
  | some e' =>
      if h : xB.dim = b.inDim then
        checkUpper false (affineDifference b.affine.lo e'.lo)
            (xB.box.cast (congrArg (fun k => [k]) h)) &&
          checkUpper false (affineDifference e'.hi b.affine.hi)
            (xB.box.cast (congrArg (fun k => [k]) h))
      else false
  | none => false

/-- Bounds `b` that dominate `e` over the box `xB` enclose, at every real input of the box, every
flat value that `e` encloses there, both read as reals. -/
theorem dominates_sound {b e : FlatAffineBounds ℚ} {xB : FlatBox ℚ}
    (h : dominates b e xB = true) {ctx : AffineContext} (x : Tensor ℝ [ctx.inputDim])
    (hx : Directed.RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i]) (v : FlatTensor ℝ)
    (hv : EnclosesAtInput ctx x (realAffineBounds e) v) :
    EnclosesAtInput ctx x (realAffineBounds b) v := by
  unfold dominates at h
  split at h
  · rename_i e' he
    obtain rfl := boundsOf?_eq he
    split at h
    · rename_i hd
      obtain ⟨n, m, b⟩ := b
      obtain ⟨d, box⟩ := xB
      change d = n at hd
      subst hd
      simp only [Bool.and_eq_true] at h
      obtain ⟨hin, hrow⟩ := hv
      change d = ctx.inputDim at hin
      subst hin
      have hbox : Directed.RowEncloses ⟨ctx.inputDim, realTensor box.lo, realTensor box.hi⟩
          ctx.inputDim fun i => getAtOrZero x [i] :=
        (rowEncloses_realFlatBox ⟨ctx.inputDim, box⟩ _ _).mpr hx
      refine ⟨rfl, hrow.1, fun i => ?_⟩
      obtain ⟨hlo, hhi⟩ := hrow.2 i
      have hd : m = v.shape := hrow.1
      have him : i.val < m := by rw [hd]; exact i.isLt
      have hl := checkUpper_sound false _ _ h.1 x hbox ⟨i.val, him⟩
      have hu := checkUpper_sound false _ _ h.2 x hbox ⟨i.val, him⟩
      simp only [Bool.false_eq_true, ↓reduceIte, affineDifference_eval] at hl hu
      rw [← getAtOrZero_eq_getScalar, ← getAtOrZero_eq_getScalar] at hl hu
      exact ⟨(sub_nonpos.mp hl).trans hlo, hhi.trans (sub_nonpos.mp hu)⟩
    · cases h
  · cases h

/-- Whether every present entry of the table `cert` dominates over the box `xB` (`dominates`) the
forward step at its node: `Op.alphaStep?` with the slopes `alpha`, the phases `phases` and the
upper lines of `chord`, on the entries of `cert` before the node and on the boxes `Op.concretize`
gives from them and from `ibp`. An entry whose step gives no bounds fails. -/
def checkTable (G : IR.Graph) (P : IR.Payload ℚ) (ibp : Array (Option (FlatBox ℚ)))
    (alpha : Array (Option (FlatTensor ℚ))) (phases : Array (Option (Array ReLU.Phase)))
    (chord : Option (ℚ → ℚ)) (ctx : AffineContext) (xB : FlatBox ℚ)
    (cert : Array (Option (FlatAffineBounds ℚ))) : Bool :=
  (List.range cert.size).all fun id =>
    match (cert[id]?).join with
    | none => true
    | some b =>
        match alphaStep? G P (concretize ibp (cert.extract 0 id) xB) alpha phases chord
            (cert.extract 0 id) ctx id with
        | some e => dominates b e xB
        | none => false

/-- Every entry of a table that `checkTable` accepts, read as reals, encloses at every real input
`x` of the box `xB` the flat value of its node in a successful real run on the real payload, when
the boxes of `ibp` enclose the run, the designated input has flat value `x` and every slope
function of `chord` keeps nonnegative slopes nonnegative. -/
theorem checkTable_sound (G : IR.Graph) (P : IR.Payload ℚ) (ibp : Array (Option (FlatBox ℚ)))
    (alpha : Array (Option (FlatTensor ℚ))) (phases : Array (Option (Array ReLU.Phase)))
    {chord : Option (ℚ → ℚ)} (hchord : ∀ ρ ∈ chord, ∀ s : ℚ, 0 ≤ s → 0 ≤ ρ s)
    (ctx : AffineContext) (xB : FlatBox ℚ) (cert : Array (Option (FlatAffineBounds ℚ)))
    (h : checkTable G P ibp alpha phases chord ctx xB cert = true)
    (x : Tensor ℝ [ctx.inputDim]) (inputs : List (ErasedValue ℝ))
    (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℚ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Op.Directed.Encloses B v)
    (hxB : Directed.RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i])
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run (realPayload P) inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℚ) (v : FlatTensor ℝ), (cert[id]?).join = some b →
      runValue? values id = some v → EnclosesAtInput ctx x (realAffineBounds b) v := by
  have hall := List.all_eq_true.mp h
  have key := encloses_of_contained G (realPayload P) (realBoxes ibp)
    (realTable realFlatTensor alpha) phases (chordNonneg_map hchord)
    (realTable realAffineBounds cert) ctx x (realFlatBox xB) inputs values
    (fun id bR _ hbR => ?_)
    (fun j B w hB hw => ?_) ((rowEncloses_realFlatBox xB _ _).mpr hxB) hx hrun
  · intro id b v hb hv
    exact key id (realAffineBounds b) v (by rw [join_realTable, hb]; rfl) hv
  · rw [join_realTable] at hbR
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hbR
    have hid : id < cert.size := by
      by_contra hge
      rw [Array.getElem?_eq_none (by omega)] at hb
      cases hb
    have hc := hall id (List.mem_range.mpr hid)
    simp only [hb] at hc
    split at hc
    · rename_i e he
      refine ⟨realAffineBounds e, ?_, fun v hv => dominates_sound hc x hxB v hv⟩
      rw [← Array.map_extract, ← concretize_real, ← alphaStep?_real, he]
      rfl
    · cases hc
  · rw [join_realTable] at hB
    obtain ⟨B', hB', rfl⟩ := Option.map_eq_some_iff.mp hB
    exact (rowEncloses_realFlatBox B' _ _).mpr (hibp j B' w hB' hw)

end TorchLean.Certificate.Rational
