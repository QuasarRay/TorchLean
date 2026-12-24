/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Transform.Geometry

/-!
# Reduction semantics

Independent unordered and row-major ordered denotations for checked
reductions, together with their aggregation and differential laws.

The unordered denotation applies a multiset function to each fiber. The
ordered one folds the fiber values in row-major order, which fixes the
evaluation order of IEEE floating-point and other nonassociative operations.
-/

@[expose] public section

namespace TorchLean.Einops

open scoped BigOperators

universe u v w

namespace Semantics

open Shape (Coord)

/--
Independent reduction denotation: apply `aggregate` to the multiset of input
values in each fiber of the checked input-to-output coordinate map.

Using a multiset makes permutation invariance part of the function's type and
allows the output scalar type to differ from the input scalar type.
-/
def denoteReduce {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : Multiset α → β)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor β :=
  Tensor.reduceFibers aggregate
    (checked.outputOfInput <|
      checked.output_subset_of_reduce)
    inputTensor

/--
Independent denotation for a reducer that is defined only on nonempty fibers.

The positive fiber-size premise is shape-level evidence that every aggregate
application receives at least one value.
-/
def denoteReduceNonempty {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : (values : Multiset α) → values ≠ 0 → β)
    (checked : Transform .reduce)
    (hNonempty : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor β :=
  Tensor.reduceFibersNonempty aggregate
    (checked.outputOfInput <|
      checked.output_subset_of_reduce)
    (checked.reduce_fiber_card_pos hNonempty)
    inputTensor

/--
Values in one reduction fiber, listed in physical row-major order.

The coordinate equivalence supplies the same fiber used by `denoteReduce`,
while `List.ofFn` fixes an order that remains meaningful for IEEE floating
point operations and other nonassociative scalar functions.
-/
noncomputable def orderedReductionValues {α : Type u} [Storage α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) : List α :=
  List.ofFn fun flatIndex : Fin (Shape.size checked.reductionShape) =>
    inputTensor <|
      ((checked.reductionFiberEquiv outputCoordinate).symm <|
        AxisTuple.coordEquiv checked.plan.axisLength checked.reducedAxes <|
          Coord.unlinearize flatIndex).1

/-- The ordered fiber list has the checked reduction-fiber cardinality. -/
@[simp] theorem orderedReductionValues_length {α : Type u}
    [Storage α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (orderedReductionValues checked inputTensor outputCoordinate).length =
      checked.reductionFiberSize := by
  simp [orderedReductionValues]

/-- A positive checked fiber size makes every ordered fiber list nonempty. -/
theorem orderedReductionValues_ne_nil {α : Type u}
    [Storage α]
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    orderedReductionValues checked inputTensor outputCoordinate ≠ [] :=
  List.ne_nil_of_length_pos <| by
    rw [orderedReductionValues_length]
    exact hPositive

/-- The ordered fiber list lists the multiset of the fiber: both denotations read the same
entries. -/
theorem coe_orderedReductionValues {α : Type u} [Storage α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (orderedReductionValues checked inputTensor outputCoordinate : Multiset α) =
      Tensor.Fiber.values (checked.outputOfInput checked.output_subset_of_reduce)
        outputCoordinate inputTensor := by
  let e : Fin (Shape.size checked.reductionShape) ≃
      Tensor.Fiber (checked.outputOfInput checked.output_subset_of_reduce) outputCoordinate :=
    ((Coord.equivFin checked.reductionShape).symm.trans
      (AxisTuple.coordEquiv checked.plan.axisLength checked.reducedAxes)).trans
      (checked.reductionFiberEquiv outputCoordinate).symm
  rw [orderedReductionValues, ← Fin.univ_val_map, Tensor.Fiber.values,
    ← Multiset.map_univ_val_equiv e, Multiset.map_map]
  rfl

/--
Ordered reduction denotation that starts from a given initial accumulator.

The list fold visits removed-axis coordinates in row-major order. The finalizer
also receives the checked fiber cardinality, which supports operations such as
mean without recounting the list.
-/
noncomputable def denoteOrderedReduce
    {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) (initial : β) (finish : β → Nat → γ)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor γ :=
  Tensor.ofCoordFn fun outputCoordinate =>
    finish
      ((orderedReductionValues checked inputTensor outputCoordinate).foldl
        step initial)
      checked.reductionFiberSize

/--
Ordered reduction denotation initialized from the first fiber value.

Using scalar minimum or maximum as `step` fixes its evaluation order without
inventing sentinel values. Positivity of the checked fiber size proves that
the first value exists, and the remaining row-major values are folded from
left to right. Exceptional-value behavior comes from the chosen scalar
operation.
-/
noncomputable def denoteOrderedReduceNonempty {α : Type u}
    [Storage α]
    (step : α → α → α)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  Tensor.ofCoordFn fun outputCoordinate =>
    let values :=
      orderedReductionValues checked inputTensor outputCoordinate
    values.tail.foldl step <|
      values.head <|
        orderedReductionValues_ne_nil checked hPositive inputTensor
          outputCoordinate

/--
An ordered reduction whose step does not depend on the order of the entries is the unordered
reduction by every aggregate that is its fold followed by its finalizer at the cardinality.
-/
theorem denoteOrderedReduce_eq_denoteReduce
    {α : Type u} {β : Type v} {γ : Type w} [Storage α] [Storage γ]
    (step : β → α → β) [RightCommutative step] (initial : β) (finish : β → Nat → γ)
    (aggregate : Multiset α → γ)
    (hAggregate : ∀ values,
      aggregate values = finish (Multiset.foldl step initial values) values.card)
    (checked : Transform .reduce) (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce step initial finish checked inputTensor =
      denoteReduce aggregate checked inputTensor := by
  ext outputCoordinate
  simp only [denoteOrderedReduce, denoteReduce, Tensor.reduceFibers, Tensor.get_ofCoordFn]
  rw [← coe_orderedReductionValues, hAggregate, Multiset.coe_foldl, Multiset.coe_card,
    orderedReductionValues_length]

/--
The nonempty form of `denoteOrderedReduce_eq_denoteReduce`: on nonempty fibers an ordered
reduction with an order-independent step is the reduction by every aggregate of nonempty
multisets that is its fold followed by its finalizer at the cardinality.
-/
theorem denoteOrderedReduce_eq_denoteReduceNonempty
    {α : Type u} {β : Type v} {γ : Type w} [Storage α] [Storage γ]
    (step : β → α → β) [RightCommutative step] (initial : β) (finish : β → Nat → γ)
    (aggregate : (values : Multiset α) → values ≠ 0 → γ)
    (hAggregate : ∀ values hValues,
      aggregate values hValues = finish (Multiset.foldl step initial values) values.card)
    (checked : Transform .reduce) (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce step initial finish checked inputTensor =
      denoteReduceNonempty aggregate checked hPositive inputTensor := by
  ext outputCoordinate
  simp only [denoteOrderedReduce, denoteReduceNonempty, Tensor.reduceFibersNonempty,
    Tensor.get_ofCoordFn]
  have hValues :
      (orderedReductionValues checked inputTensor outputCoordinate : Multiset α) ≠ 0 :=
    (Multiset.coe_eq_zero _).not.mpr
      (orderedReductionValues_ne_nil checked hPositive inputTensor outputCoordinate)
  rw [Tensor.nonemptyAggregate_congr aggregate
      (coe_orderedReductionValues checked inputTensor outputCoordinate).symm _ hValues,
    hAggregate, Multiset.coe_foldl, Multiset.coe_card, orderedReductionValues_length]

/-- With a commutative addition, the sum folded in row-major order is the unordered sum. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_sum {α : Type u} [Storage α]
    [AddCommMonoid α] (checked : Transform .reduce) (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce (· + ·) 0 (fun total _ => total) checked inputTensor =
      denoteReduce Multiset.sum checked inputTensor :=
  denoteOrderedReduce_eq_denoteReduce (fun total value => total + value) 0
    (fun total _ => total) Multiset.sum (fun values => Multiset.sum_eq_foldl values)
    checked inputTensor

/-- With a commutative multiplication, the product folded in row-major order is the unordered
product. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_prod {α : Type u} [Storage α]
    [CommMonoid α] (checked : Transform .reduce) (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce (· * ·) 1 (fun total _ => total) checked inputTensor =
      denoteReduce Multiset.prod checked inputTensor :=
  denoteOrderedReduce_eq_denoteReduce (fun total value => total * value) 1
    (fun total _ => total) Multiset.prod (fun values => Multiset.prod_eq_foldl values)
    checked inputTensor

/-- The Boolean disjunction folded in row-major order from `false` is `Reduction.any`. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_any (checked : Transform .reduce)
    (inputTensor : checked.InputTensor Bool) :
    denoteOrderedReduce Bool.or false (fun total _ => total) checked inputTensor =
      denoteReduce Reduction.any checked inputTensor :=
  denoteOrderedReduce_eq_denoteReduce Bool.or false (fun total _ => total) Reduction.any
    (fun values => Multiset.fold_eq_foldl Bool.or false values) checked inputTensor

/-- The Boolean conjunction folded in row-major order from `true` is `Reduction.all`. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_all (checked : Transform .reduce)
    (inputTensor : checked.InputTensor Bool) :
    denoteOrderedReduce Bool.and true (fun total _ => total) checked inputTensor =
      denoteReduce Reduction.all checked inputTensor :=
  denoteOrderedReduce_eq_denoteReduce Bool.and true (fun total _ => total) Reduction.all
    (fun values => Multiset.fold_eq_foldl Bool.and true values) checked inputTensor

/-- On nonempty fibers, the sum folded in row-major order and divided once by the fiber size is
the exact mean, at a division ring of characteristic zero. -/
@[grind =, einops =, einops_simps] theorem denoteOrderedReduce_mean {α : Type u} [Storage α]
    [DivisionRing α] [CharZero α] (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize) (inputTensor : checked.InputTensor α) :
    denoteOrderedReduce (· + ·) 0 (fun total cardinality => total / (cardinality : α))
        checked inputTensor =
      denoteReduceNonempty Reduction.mean checked hPositive inputTensor :=
  denoteOrderedReduce_eq_denoteReduceNonempty (fun total value => total + value) 0
    (fun total cardinality => total / (cardinality : α)) Reduction.mean
    (fun values _ => by simp only [Reduction.mean, Multiset.sum_eq_foldl])
    checked hPositive inputTensor

/--
A sum reduction is the finite sum of `inputTensor` over any explicit reconstruction of complete
input coordinates from the retained output coordinate and removed-axis coordinates.

The premises state exactly that the reconstruction stays in the requested output fiber
(`retainsOutput`) and recovers every supplied removed-axis tuple (`recoversReduction`).
-/
theorem denoteReduce_sum_apply {α : Type u}
    [Storage α] [AddCommMonoid α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape)
    (inputCoordinate :
      AxisTuple checked.plan.axisLength
          (checked.plan.normalized.inputAxes.filter fun axis =>
            !checked.plan.normalized.outputAxes.contains axis) →
        Coord checked.plan.normalized.inputShape)
    (retainsOutput :
      ∀ reducedCoordinate,
        checked.outputOfInput
            checked.output_subset_of_reduce
            (inputCoordinate reducedCoordinate) =
          outputCoordinate)
    (recoversReduction :
      ∀ reducedCoordinate,
        AxisTuple.select checked.reducedAxes_subset_inputAxes
            (checked.inputCoordEquiv
              (inputCoordinate reducedCoordinate)) =
          reducedCoordinate) :
    denoteReduce Multiset.sum checked inputTensor outputCoordinate =
      ∑ reducedCoordinate, inputTensor (inputCoordinate reducedCoordinate) := by
  simp only [denoteReduce, Tensor.reduceFibers, Tensor.get_ofCoordFn]
  change
    (∑ inputCoordinate :
        Tensor.Fiber
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputCoordinate,
      inputTensor inputCoordinate.1) =
      ∑ reducedCoordinate, inputTensor (inputCoordinate reducedCoordinate)
  refine Fintype.sum_equiv
    (checked.reductionFiberEquiv outputCoordinate) _ _ ?_
  intro fiberCoordinate
  let reducedCoordinate :=
    checked.reductionFiberEquiv outputCoordinate fiberCoordinate
  let candidate :
      Tensor.Fiber
        (checked.outputOfInput <|
          checked.output_subset_of_reduce)
        outputCoordinate :=
    ⟨inputCoordinate reducedCoordinate, retainsOutput reducedCoordinate⟩
  have candidateReduction :
      checked.reductionFiberEquiv outputCoordinate candidate =
        reducedCoordinate := by
    rw [checked.reductionFiberEquiv_apply outputCoordinate]
    simpa only [candidate] using recoversReduction reducedCoordinate
  have candidate_eq_fiberCoordinate : candidate = fiberCoordinate := by
    apply
      (checked.reductionFiberEquiv outputCoordinate).injective
    rw [candidateReduction]
  simpa only [candidate, reducedCoordinate] using
    congrArg (fun coordinate => inputTensor coordinate.1)
      candidate_eq_fiberCoordinate.symm

/--
Sum reduction preserves the total additive sum of all tensor entries.

The output fibers partition the finite input-coordinate space, including
when that space is empty.
-/
@[grind =, einops =, einops_simps] theorem sum_denoteReduce_sum {α : Type u} [Storage α]
    [AddCommMonoid α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α) :
    (∑ outputCoordinate,
        denoteReduce Multiset.sum checked inputTensor outputCoordinate) =
      ∑ inputCoordinate, inputTensor inputCoordinate :=
  Tensor.sum_push
    (checked.outputOfInput <|
      checked.output_subset_of_reduce)
    inputTensor

/--
The adjoint of sum reduction under the finite tensor pairing is pullback
along the retained-coordinate projection.

At the tensor level this pullback broadcasts each output cotangent across all
input coordinates in its reduction fiber, which is the algebraic core of the
sum-reduction VJP.
-/
@[grind =, einops =, einops_simps] theorem dot_denoteReduce_sum {R : Type u} [Storage R]
    [NonUnitalNonAssocSemiring R]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor R)
    (outputTensor : checked.OutputTensor R) :
    Tensor.dotProduct
        (denoteReduce Multiset.sum checked inputTensor) outputTensor =
      Tensor.dotProduct inputTensor
        (Tensor.pull
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputTensor) :=
  Tensor.dotProduct_push_eq_dotProduct_pull
    (checked.outputOfInput <|
      checked.output_subset_of_reduce)
    inputTensor outputTensor

/--
If `aggregate` returns one of its inputs, the equal-share weights of a checked reduction with
positive fiber size sum to one in every fiber.

`Reduction.min_mem` and `Reduction.max_mem` supply this premise, so `n` coordinates tied at the
minimum or maximum each receive weight `1 / n`.
-/
theorem sum_tieWeight_eq_one
    {R : Type u} [Storage R] [DivisionRing R] [CharZero R] [DecidableEq R]
    (aggregate : (values : Multiset R) → values ≠ 0 → R)
    (aggregate_mem :
      ∀ (values : Multiset R) (hValues : values ≠ 0),
        aggregate values hValues ∈ values)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor R)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (∑ inputCoordinate :
        Tensor.Fiber
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputCoordinate,
      Tensor.Tie.weight aggregate
        (checked.outputOfInput <|
          checked.output_subset_of_reduce)
        (checked.reduce_fiber_card_pos hPositive)
        inputTensor outputCoordinate inputCoordinate) =
      1 :=
  Tensor.Tie.sum_weight aggregate aggregate_mem
    (checked.outputOfInput <|
      checked.output_subset_of_reduce)
    (checked.reduce_fiber_card_pos hPositive)
    inputTensor outputCoordinate

/--
The VJP of a checked mean reduction broadcasts the output cotangent and
scales it by the reciprocal of the reduction-fiber size.

The denominator is the product of the removed axis lengths certified by the
checked pattern. Positivity rules out an empty mean, and `CharZero` keeps this
positive natural number nonzero in the scalar division ring.
-/
@[einops_simps] theorem dot_denoteReduceNonempty_mean {R : Type u} [Storage R]
    [DivisionRing R] [CharZero R]
    (checked : Transform .reduce)
    (hNonempty : 0 < checked.reductionFiberSize)
    (inputTangent : checked.InputTensor R)
    (outputCotangent : checked.OutputTensor R) :
    Tensor.dotProduct
        (denoteReduceNonempty Reduction.mean checked hNonempty
          inputTangent)
        outputCotangent =
      Tensor.dotProduct inputTangent
        (Tensor.map
          (fun value =>
            (checked.reductionFiberSize : R)⁻¹ * value)
          (Tensor.pull
            (checked.outputOfInput <|
              checked.output_subset_of_reduce)
            outputCotangent)) := by
  let reductionProjection :=
    checked.outputOfInput <|
      checked.output_subset_of_reduce
  let fiberNonempty :
      ∀ outputCoordinate,
        0 < Fintype.card (Tensor.Fiber reductionProjection outputCoordinate) :=
    checked.reduce_fiber_card_pos hNonempty
  rw [show
    denoteReduceNonempty Reduction.mean checked hNonempty inputTangent =
      Tensor.reduceFibersNonempty Reduction.mean reductionProjection
        fiberNonempty inputTangent by
    rfl]
  rw [Tensor.Mean.dotProduct_reduceFibersNonempty_eq_dotProduct_vjp]
  congr 1
  ext inputCoordinate
  simp only [Tensor.Mean.backward, Tensor.get_ofCoordFn, Tensor.map_apply,
    Tensor.pull_apply]
  rw [checked.reduce_fiber_card (reductionProjection inputCoordinate)]

end Semantics

end TorchLean.Einops
