/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Ops.Transform
public import TorchLean.Tensor.Reduce

/-!
# The einops mean at a scalar with a `Context`

Where the elaborator finds a `Context`, as at `Float32` or at a scalar variable `α` with
`[Context α]`, `reduce x "..." by mean` elaborates to the mean on the operator table
(`OpTable.mean`). On nonempty fibers `OpTable.mean_eq_denoteOrderedReduce_of_pos` rewrites it to
`Semantics.denoteOrderedReduce (· + ·) 0 (fun total n => TorchLean.Algebraic.divNat total n)`: the
row-major sum of each fiber, divided once by the fiber size as `Tensor.mean` divides. The two
theorems of this module assume a nonempty fiber, which the elaborator certifies for `mean`. On an
empty fiber that denotation divides `0` by `0`, where `Tensor.mean` divides by one.

* `Semantics.denoteOrderedReduce_divNat_eq_mean`: under `LawfulContext` this mean is
  `Reduction.mean`.
* `Semantics.denoteOrderedReduce_divNat_eq_castShape_mean`: a reduction of every axis is
  `Tensor.mean` over every axis, cast to the checked output shape.
-/

@[expose] public section

namespace TorchLean.Einops

namespace Semantics

open Shape (Coord)

/-- Under `LawfulContext`, the ordered reduction that adds each fiber with the `Context` addition
from the `Context` zero and divides once with `Algebraic.divNat` is `Reduction.mean` on nonempty
fibers. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_divNat_eq_mean {α : Type}
    [Storage α] [Field α] [LinearOrder α] [IsStrictOrderedRing α] {context : Context α}
    [@LawfulContext α context.toAlgebraic _ _ _]
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce
        (fun total value => @HAdd.hAdd α α α (@instHAdd α context.toAdd) total value)
        (@OfNat.ofNat α 0 (@Zero.toOfNat0 α context.toZero))
        (fun total cardinality => context.divNat total cardinality)
        checked inputTensor =
      denoteReduceNonempty Reduction.mean checked hPositive inputTensor := by
  rw [LawfulContext.toAdd_eq (context := context), LawfulContext.toZero_eq (context := context)]
  simp only [LawfulContext.divNat_eq]
  exact denoteOrderedReduce_mean checked hPositive inputTensor

/-- With no output axis, entry `j` of the fiber of a reduction is the input entry of row-major
index `j`. -/
theorem fiberEntry_of_outputAxes_nil {α : Type} [Storage α] (checked : Transform .reduce)
    (hAll : checked.plan.normalized.outputAxes = [])
    (hSizes : Shape.size checked.reductionShape = Shape.size checked.plan.normalized.inputShape)
    (inputTensor : checked.InputTensor α) (outputCoordinate : Coord checked.plan.outputShape)
    (j : Fin (Shape.size checked.reductionShape)) :
    OpTable.fiberEntry checked inputTensor outputCoordinate j =
      inputTensor.getFlat (Fin.cast hSizes j) := by
  have hReduced : checked.reductionShape =
      checked.plan.normalized.inputAxes.map checked.plan.axisLength := by
    simp [Transform.reductionShape, Transform.reducedAxes, hAll]
  have hMerged : OpTable.merged checked.plan.axisLength
      (Coord.reshapeEquiv checked.elementary_output_size_eq outputCoordinate)
      (Coord.unlinearize j) = Coord.reindexEq hReduced (Coord.unlinearize j) := by
    apply Coord.ext_index
    intro k hk
    have hk' : k < checked.plan.normalized.inputAxes.length :=
      lt_of_lt_of_eq hk (OpTable.rank_map _ _)
    have hIdx : (OpTable.dropped checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes).idxOf checked.plan.normalized.inputAxes[k] = k := by
      simp only [OpTable.dropped, hAll, List.contains_nil, Bool.not_false, List.filter_true]
      exact checked.plan.valid_normalized.inputAxes_nodup.idxOf_getElem k hk'
    have hNot : checked.plan.normalized.inputAxes[k] ∉ checked.plan.normalized.outputAxes := by
      rw [hAll]
      exact List.not_mem_nil
    rw [OpTable.index_merged _ _ _ hk', ite_eq_right hNot, hIdx, Coord.index_reindexEq]
    rfl
  rw [OpTable.fiberEntry, hMerged, ← OpTable.unlinearize_cast,
    Tensor.reshape_apply_reshapeEquiv]
  change inputTensor.getFlat (Coord.linearize _) = _
  congr 1
  apply Fin.ext
  rw [Coord.linearize_reshapeEquiv_val, Coord.linearize_unlinearize]
  rfl

/-- An ordered reduction of every axis with a nonempty fiber that adds from `0` and divides once
with `Algebraic.divNat` is `Tensor.mean` over every axis, cast to the checked output shape. -/
theorem denoteOrderedReduce_divNat_eq_castShape_mean {α : Type} [Storage α] [Context α]
    (checked : Transform .reduce)
    (hAll : checked.plan.normalized.outputAxes = [])
    (hPositive : 0 < checked.reductionFiberSize)
    {keepdim : Bool}
    (hShape : Shape.reduce checked.plan.normalized.inputShape
        (List.finRange (Shape.rank checked.plan.normalized.inputShape)) keepdim =
      checked.plan.outputShape)
    (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce (· + ·) 0 (fun total cardinality => Algebraic.divNat total cardinality)
        checked inputTensor =
      Tensor.castShape (Tensor.mean inputTensor (List.finRange _) keepdim) hShape := by
  have hReduced : checked.reducedAxes = checked.plan.normalized.inputAxes := by
    simp [Transform.reducedAxes, hAll]
  have hFiber : checked.reductionFiberSize = Shape.size checked.plan.normalized.inputShape := by
    rw [checked.input_size_eq_elementary, ← Transform.reductionShape_size,
      Transform.reductionShape, hReduced]
  have hSizes : Shape.size checked.reductionShape =
      Shape.size checked.plan.normalized.inputShape := by
    rw [Transform.reductionShape_size, hFiber]
  rw [← OpTable.reduceFold_eq_denoteOrderedReduce]
  apply Tensor.ext
  intro outputCoordinate
  rw [Tensor.castShape_apply]
  simp only [OpTable.reduceFold, Tensor.get_ofCoordFn, Tensor.mean, Tensor.map_apply,
    Tensor.reduce_sum_finRange_apply, Shape.selectAxes_finRange]
  congr 1
  · rw [← Fin.foldl_eq_foldl_finRange, Tensor.foldl_eq_fin_foldl, Fin.foldl_congr hSizes]
    congr 1
    funext total j
    rw [fiberEntry_of_outputAxes_nil checked hAll hSizes]
    rfl
  · rw [ite_eq_right (by omega), hFiber]

end Semantics

end TorchLean.Einops
