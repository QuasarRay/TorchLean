/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Equivalence.Index

/-!
# Checked rearrangement equivalence

Extensional equivalence of checked rearrangement plans, and compact row-major certificates.
-/

@[expose] public section

namespace TorchLean.Einops

variable {kind : TransformKind}

open Shape.Coord

namespace Transform

open Shape (Coord)

/--
Extensional equivalence of two checked rearrangements with equal physical
input and output shapes.

The shape equalities transport the second plan's coordinates into the first
plan's coordinate types. Requiring equality at every output coordinate makes
the definition independent of axis spelling, ellipsis use, and grouping.
-/
def Equivalent
    (first second : Transform .rearrange)
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape) :
    Prop :=
  ∀ outputCoordinate : Coord first.plan.outputShape,
    first.rearrangeEquiv outputCoordinate =
      cast (congrArg Coord hInputShape.symm)
        (second.rearrangeEquiv
          (cast (congrArg Coord hOutputShape) outputCoordinate))

/-- Extensional rearrange equivalence is symmetric. -/
theorem Equivalent.symm
    {first second : Transform .rearrange}
    {hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape}
    {hOutputShape : first.plan.outputShape = second.plan.outputShape}
    (hEquivalent :
      first.Equivalent second
        hInputShape hOutputShape) :
    second.Equivalent first
      hInputShape.symm hOutputShape.symm := by
  intro outputCoordinate
  have hTransported :=
    congrArg (cast (congrArg Coord hInputShape))
      (hEquivalent
        (cast (congrArg Coord hOutputShape.symm) outputCoordinate))
  simpa using hTransported.symm

/-- Extensional rearrange equivalence is transitive. -/
theorem Equivalent.trans
    {first second third : Transform .rearrange}
    {hFirstSecondInput :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape}
    {hSecondThirdInput :
      second.plan.normalized.inputShape =
        third.plan.normalized.inputShape}
    {hFirstSecondOutput :
      first.plan.outputShape = second.plan.outputShape}
    {hSecondThirdOutput :
      second.plan.outputShape = third.plan.outputShape}
    (hFirstSecond :
      first.Equivalent second
        hFirstSecondInput hFirstSecondOutput)
    (hSecondThird :
      second.Equivalent third
        hSecondThirdInput hSecondThirdOutput) :
    first.Equivalent third
      (hFirstSecondInput.trans hSecondThirdInput)
      (hFirstSecondOutput.trans hSecondThirdOutput) := by
  intro outputCoordinate
  rw [hFirstSecond outputCoordinate,
    hSecondThird
      (cast (congrArg Coord hFirstSecondOutput) outputCoordinate)]
  simp

/--
Linearizing the general checked output-to-input coordinate projection gives
the compact row-major index calculation.

Unlike `rearrangeEquiv_linearize`, this theorem requires only that
every input axis occurs in the output. It therefore covers both permutations
and expands that introduce arbitrarily many new axes.
-/
theorem inputOfOutput_linearize
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    (Coord.linearize
      (checked.inputOfOutput hAxes <|
        Coord.unlinearize outputIndex)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes outputIndex.val := by
  rw [Transform.inputOfOutput,
    outputCoordEquiv_eq_reshape,
    inputCoordEquiv_eq_reshape]
  let elementaryOutputIndex :
      Fin
        (Shape.size
          (checked.plan.normalized.outputAxes.map
            checked.plan.axisLength)) :=
    finCongr checked.elementary_output_size_eq.symm outputIndex
  simp only [Equiv.trans_apply, Equiv.symm_trans_apply,
    Equiv.symm_symm]
  rw [Coord.linearize_reshapeEquiv_val]
  rw [reshapeEquiv_unlinearize]
  simpa only [elementaryOutputIndex, finCongr_apply_coe] using
    Rearrangement.linearize_select checked.plan.axisLength
      checked.plan.normalized.inputAxes
      checked.plan.normalized.outputAxes hAxes elementaryOutputIndex

/--
Linearize the general checked output-to-input projection at an arbitrary
output coordinate.
-/
@[simp] theorem inputOfOutput_linearize_coord
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (Coord.linearize
      (checked.inputOfOutput hAxes outputCoordinate)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes
        (Coord.linearize outputCoordinate).val := by
  simpa only [Coord.unlinearize_linearize] using
    checked.inputOfOutput_linearize hAxes
      (Coord.linearize outputCoordinate)

/--
Linearizing the checked rearrangement coordinate map gives the compact
natural-number calculation `Rearrangement.linearIndex`.

This theorem is the trust boundary for proof automation: the tactic may
reduce the compact calculation, while the kernel checks here that it denotes
the independent coordinate semantics.
-/
theorem rearrangeEquiv_linearize
    (checked : Einops.Transform .rearrange)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    (Coord.linearize
      (checked.rearrangeEquiv <|
        Coord.unlinearize outputIndex)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes outputIndex.val := by
  rw [Transform.rearrangeEquiv_apply]
  exact checked.inputOfOutput_linearize
    checked.input_subset_of_rearrange
    outputIndex

/--
Linearize a checked rearrangement at an arbitrary output coordinate.

The coordinate form composes: repeated rewriting turns a chain of checked equivalences into
nested `Rearrangement.linearIndex` calculations.
-/
theorem rearrangeEquiv_linearize_coord
    (checked : Einops.Transform .rearrange)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (Coord.linearize
      (checked.rearrangeEquiv outputCoordinate)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes
        (Coord.linearize outputCoordinate).val := by
  simpa only [Coord.unlinearize_linearize] using
    checked.rearrangeEquiv_linearize
      (Coord.linearize outputCoordinate)

end Transform

end TorchLean.Einops
