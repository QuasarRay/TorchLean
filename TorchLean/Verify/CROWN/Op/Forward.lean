/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Alpha
public import TorchLean.Verify.CROWN.Op.BackwardRun

/-!
# The forward pass with intermediate bounds from its forms, over `ℝ`

The forward mode of auto_LiRPA bounds the input of a ReLU by evaluating that input's forms on the
input box (Xu et al. 2020, Algorithm 1). `Op.runForward` does this on every graph of registered
operators: the step at a node is `alphaStep?` on the entries before it, reading at every earlier
node the box `Op.concretize` gives, its forms evaluated on the input box `xB` and met with the box
of an interval table `ibp`. Over `ℝ`, when the boxes of `ibp` enclose a successful real run, `xB`
encloses the input point `x` and the designated input has flat value `x`, every bound of the pass
encloses at `x` its node's flat value (`runForward_encloses`).

`encloses_of_contained` is the same statement for any table whose present entries contain, at `x`,
what the step gives at their node from the entries before it: a table checked entry by entry
against the step encloses the run, so a certificate's supplied bounds are checked by one step per
node and never recomputed as a whole (`Certificate.Rational.checkTable`). Both rest on
`step_encloses`, the step at one node, and `concretize_encloses`, the boxes it reads.
-/

@[expose] public section

namespace TorchLean.CROWN.Op

open Tensor
open Graph
open CROWN.Directed

noncomputable section

/-- Bounds that enclose `v` at the input `x` (`EnclosesAtInput`) have the input width of the forms
and `v`'s width, and their rows enclose the coordinates of `v` at the coordinates of `x`
(`AffineRowsEnclose`). -/
theorem affineRowsEnclose_of_enclosesAtInput {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {b : FlatAffineBounds ℝ} {v : FlatTensor ℝ} (h : EnclosesAtInput ctx x b v) :
    b.inDim = ctx.inputDim ∧ b.outDim = v.shape ∧
      AffineRowsEnclose b (fun i => getAtOrZero x [i]) fun i => getAtOrZero v.tensor [i] := by
  obtain ⟨hin, hdim, hrow⟩ := h
  refine ⟨hin, hdim, fun i => ?_⟩
  obtain ⟨hlo, hhi⟩ := hrow ⟨i.val, hdim ▸ i.isLt⟩
  have hx (j : Fin b.inDim) :
      (Tensor.castDim (α := ℝ) hin.symm x).getScalar j = getAtOrZero x [j.val] := by
    rw [← getAtOrZero_eq_getScalar, getAtOrZero_castDim]
  have hform (a : Linear ℝ b.inDim b.outDim) :
      getAtOrZero (Linear.forward (α := ℝ) a (Tensor.castDim (α := ℝ) hin.symm x)) [i.val] =
        (∑ j : Fin b.inDim, Tensor.get2 a.weight i j * getAtOrZero x [j.val]) +
          a.bias.getScalar i := by
    rw [getAtOrZero_eq_getScalar _ i]
    simp only [Linear.forward, getScalar_add, Tensor.getScalar_contract_matvec_eq_sum, hx]
  exact ⟨(hform b.affine.lo).symm.trans_le hlo, hhi.trans_eq (hform b.affine.hi)⟩

/-- The boxes `concretize ibp prev xB` enclose the flat values of a successful real run when the
boxes of `ibp` do, every entry of `prev` encloses its node's flat value at `x`, and `xB` encloses
`x`: an entry's forms evaluated on `xB` enclose the value (`evalOnFlatBox_encloses`), and so does
their meet with a box that encloses it (`meetOption_encloses`). -/
theorem concretize_encloses {ibp : Array (Option (FlatBox ℝ))}
    {prev : Array (Option (FlatAffineBounds ℝ))} {xB : FlatBox ℝ} {ctx : AffineContext}
    {x : Tensor ℝ [ctx.inputDim]} {values : Array (List (ErasedValue ℝ))}
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hprev : ∀ j (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ), (prev[j]?).join = some b →
      runValue? values j = some v → EnclosesAtInput ctx x b v)
    (hxB : RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i]) :
    ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), ((concretize ibp prev xB)[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v := by
  intro id B v hB hv
  unfold concretize at hB
  rw [Array.getElem?_ofFn] at hB
  split at hB
  · rename_i hid
    simp only [Option.join_some] at hB
    split at hB
    · rename_i b hb
      split at hB
      · rename_i h
        obtain rfl := Option.some.inj hB
        obtain ⟨hin, hdim, hrows⟩ := affineRowsEnclose_of_enclosesAtInput (hprev id b v hb hv)
        have hxb : RowEncloses xB b.inDim fun i => getAtOrZero x [i] := by
          rw [hin]
          exact hxB
        have he' : RowEncloses ⟨b.outDim, b.evalOnFlatBox xB h⟩ v.shape
            fun i => getAtOrZero v.tensor [i] :=
          Op.Directed.rowEncloses_width hdim
            (FlatAffineBounds.evalOnFlatBox_encloses b xB _ _ hxb hrows)
        exact meetOption_encloses he' fun J hJ => hibp id J v hJ hv
      · exact hibp id B v hB hv
    · exact hibp id B v hB hv
  · simp at hB

/-- The step of the forward pass with intermediate bounds at one node of a successful real run:
when the boxes of `ibp` enclose the run's flat values, `xB` encloses `x`, the designated input has
flat value `x` and every entry of `prev` encloses its node's flat value at `x`, every bound that
`alphaStep?` gives node `id` from `prev` and the boxes `concretize ibp prev xB` encloses the
node's flat value at `x`, for every `chord` that keeps slopes nonnegative. -/
theorem step_encloses (G : IR.Graph) (P : IR.Payload ℝ) (ibp : Array (Option (FlatBox ℝ)))
    (alpha : Array (Option (FlatTensor ℝ))) (phases : Array (Option (Array ReLU.Phase)))
    {chord : Option (ℝ → ℝ)} (hchord : ReLU.ChordNonneg chord)
    (prev : Array (Option (FlatAffineBounds ℝ))) (ctx : AffineContext)
    (x : Tensor ℝ [ctx.inputDim]) (xB : FlatBox ℝ)
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hxB : RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i])
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values)
    (hprev : ∀ j (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ), (prev[j]?).join = some b →
      runValue? values j = some v → EnclosesAtInput ctx x b v)
    {id : Nat} (hid : id < G.nodes.size) (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ)
    (hb : alphaStep? G P (concretize ibp prev xB) alpha phases chord prev ctx id = some b)
    (hv : runValue? values id = some v) : EnclosesAtInput ctx x b v :=
  Alpha.transfer_of_run G P _ alpha phases hchord prev ctx x inputs values
    (concretize_encloses hibp hprev hxB) hx hrun id hid
    (fun _ _ _ r _ _ br vr hbr hvr => hprev r.node br vr hbr hvr) b v hb hv

/-- Every bound of the forward pass with intermediate bounds (`runForward`) encloses at `x` the
flat value of its node in a successful real run, when the boxes of `ibp` enclose the run's flat
values, `xB` encloses `x` and the designated input has flat value `x`, for every `chord` that keeps
slopes nonnegative. -/
theorem runForward_encloses (G : IR.Graph) (P : IR.Payload ℝ) (ibp : Array (Option (FlatBox ℝ)))
    (alpha : Array (Option (FlatTensor ℝ))) (phases : Array (Option (Array ReLU.Phase)))
    {chord : Option (ℝ → ℝ)} (hchord : ReLU.ChordNonneg chord) (ctx : AffineContext)
    (x : Tensor ℝ [ctx.inputDim]) (xB : FlatBox ℝ)
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hxB : RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i])
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ),
      ((runForward (context := inferInstance) G P ibp alpha phases chord ctx xB)[id]?).join =
        some b →
      runValue? values id = some v → EnclosesAtInput ctx x b v := by
  intro id b v hb hv
  refine tabulate_induction (step := fun prev id =>
      alphaStep? G P (concretize ibp prev xB) alpha phases chord prev ctx id)
    (fun j b => ∀ v, runValue? values j = some v → EnclosesAtInput ctx x b v)
    (fun k ih b hb v hv => ?_) G.nodes.size id b hb v hv
  have hk : k < G.nodes.size := by
    rw [← IR.Graph.run_size hrun]
    by_contra hge
    rw [runValue?, Array.getElem?_eq_none (by omega)] at hv
    cases hv
  exact step_encloses G P ibp alpha phases hchord _ ctx x xB inputs values hibp hxB hx hrun
    (fun j bj vj hbj hvj => ih j bj hbj vj hvj) hk b v hb hv

/-- Every entry of a table `cert` encloses at `x` the flat value of its node in a successful real
run, when each present entry `b` encloses at `x` every flat value that the bound `e` of the step at
its node encloses: `alphaStep?` on the entries of `cert` before the node and on the boxes
`concretize` gives from them and from `ibp`. The boxes of `ibp` must enclose the run, `xB` must
enclose `x` and the designated input must have flat value `x`. Equality `b = e` at every node is a
replay; an entry that contains its step is checked without recomputing the table. -/
theorem encloses_of_contained (G : IR.Graph) (P : IR.Payload ℝ)
    (ibp : Array (Option (FlatBox ℝ))) (alpha : Array (Option (FlatTensor ℝ)))
    (phases : Array (Option (Array ReLU.Phase))) {chord : Option (ℝ → ℝ)}
    (hchord : ReLU.ChordNonneg chord) (cert : Array (Option (FlatAffineBounds ℝ)))
    (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim]) (xB : FlatBox ℝ)
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hcert : ∀ id (b : FlatAffineBounds ℝ), id < G.nodes.size → (cert[id]?).join = some b →
      ∃ e, alphaStep? G P (concretize ibp (cert.extract 0 id) xB) alpha phases chord
          (cert.extract 0 id) ctx id = some e ∧
        ∀ v, EnclosesAtInput ctx x e v → EnclosesAtInput ctx x b v)
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hxB : RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i])
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ), (cert[id]?).join = some b →
      runValue? values id = some v → EnclosesAtInput ctx x b v := by
  intro id
  induction id using Nat.strong_induction_on with
  | _ k ih =>
    intro b v hb hv
    have hk : k < G.nodes.size := by
      rw [← IR.Graph.run_size hrun]
      by_contra hge
      rw [runValue?, Array.getElem?_eq_none (by omega)] at hv
      cases hv
    obtain ⟨e, he, hbe⟩ := hcert k b hk hb
    refine hbe v (step_encloses G P ibp alpha phases hchord _ ctx x xB inputs values hibp hxB hx
      hrun (fun j bj vj hbj hvj => ?_) hk e v he hv)
    rw [Array.getElem?_extract] at hbj
    split at hbj
    · rename_i hj
      exact ih j (by omega) bj vj (by simpa using hbj) hvj
    · simp at hbj

end

end TorchLean.CROWN.Op
