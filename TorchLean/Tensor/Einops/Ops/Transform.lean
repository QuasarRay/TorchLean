/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Ops.Axes
public import TorchLean.Tensor.Einops.Lowering.Rearrange

/-!
# Rearrange, expand and reduce on the operator table

Each checked transformation is a short program of operators of the table (`TorchLean.Op`), written
here with their `Tensor` functions, the forwards of their rules. The input is reshaped to its
elementary axes (`Tensor.reshape`, which moves no entry) and the result is reshaped from them to
the output groups. A permute or broadcast that would move nothing is left out (`permuteAxes`,
`broadcastAxes`), so a rearrange that only regroups axes is two reshapes. These programs are what
the `rearrange`, `expand` and `reduce` syntax elaborates to.

* `rearrange`: reshape, `Tensor.permute` into the output order, reshape.
  `rearrange_eq_denoteRearrange` proves it equal to `Semantics.denoteRearrange`.
* `expand`: reshape, `Tensor.permute` into the order of the input axes in the output,
  `Tensor.broadcast` to the output axes, reshape. `expand_eq_denoteExpand` proves it equal to
  `Semantics.denoteExpand`.
* `reduce op`: reshape, `Tensor.reduce op` over the removed axes in the order `order`,
  `Tensor.permute` of the kept axes into the output order, reshape. In the left fold it is the
  ordered denotation of the reduction: `reduce_eq_denoteOrderedReduce` for an `op` with a seed
  (a sum from zero, a product from one) and `reduce_eq_denoteOrderedReduceNonempty` for one
  without (a maximum or minimum, from the first entry of each fiber). With a commutative addition
  or multiplication it is the unordered sum or product (`reduce_sum`, `reduce_prod`).
* `mean`: the same program with `Tensor.mean`. `mean_eq_denoteOrderedReduce` proves it equal to
  the ordered sum divided by the fiber size with `Algebraic.divNat` (by one for an empty fiber).

The table has operators only at scalars in `Type` and only for the reductions of
`Tensor.ReduceOp`. The other einops reductions run a fold over the entries of each fiber, read from
the input reshaped to its elementary axes in row-major order of the removed axes (`fiberEntry`):
`reduceFold` and `reduceNonemptyFold` for a fold with or without a seed at any scalar type (the
Boolean `any` and `all`, a scalar without the table's instance, a scalar in a higher universe, the
mean at a division ring), and `reduceWith` for a multiset aggregate, which may change the scalar
type. Each is proved equal to its denotation (`reduceFold_eq_denoteOrderedReduce`,
`reduceNonemptyFold_eq_denoteOrderedReduceNonempty`, `reduceWith_eq_denoteReduce`).

Every theorem holds for every scalar type, rank and checked plan; rearrange, expand and the folds
at every universe.
-/

@[expose] public section

namespace TorchLean.Einops.OpTable

open Shape (Coord)

universe u v w

section Movement

variable {α : Type u} [Storage α]

/-! ## Rearrange -/

/-- A checked rearrange on the operator table: reshape to the elementary input axes, permute them
into the output order, and reshape to the output groups. -/
@[inline] def rearrange (checked : Transform .rearrange) (x : checked.InputTensor α) :
    checked.OutputTensor α :=
  Tensor.reshape
    (permuteAxes checked.plan.axisLength checked.plan.valid_normalized.inputAxes_nodup
      checked.outputAxes_perm_of_rearrange (Tensor.reshape x _ checked.input_size_eq_elementary))
    _ checked.elementary_output_size_eq

/-- The rearrange program equals the coordinate denotation, for every scalar type and checked
rearrange. -/
@[grind =, einops =, einops_simps] theorem rearrange_eq_denoteRearrange
    (checked : Transform .rearrange) (x : checked.InputTensor α) :
    rearrange checked x = Semantics.denoteRearrange checked x := by
  rw [← Lowering.rearrange_eq_denoteRearrange, rearrange, permuteAxes_eq]
  rfl

/-- The rearrange program is the three-stage `Lowering.rearrange`, so the index theorems of
`TorchLean.Tensor.Einops.Equivalence.Lowering` apply to it. -/
theorem rearrange_eq_lowering (checked : Transform .rearrange) (x : checked.InputTensor α) :
    rearrange checked x = Lowering.rearrange checked x := by
  rw [rearrange_eq_denoteRearrange, Lowering.rearrange_eq_denoteRearrange]

/-! ## Expand -/

/-- A checked expand on the operator table: reshape to the elementary input axes, permute them into
their order in the output, broadcast to the elementary output axes, and reshape to the output
groups. -/
@[inline] def expand (checked : Transform .expand) (x : checked.InputTensor α) :
    checked.OutputTensor α :=
  Tensor.reshape
    (broadcastAxes checked.plan.axisLength List.filter_sublist
      checked.plan.valid_normalized.outputAxes_nodup
      (permuteAxes checked.plan.axisLength checked.plan.valid_normalized.inputAxes_nodup
        (perm_kept checked.plan.valid_normalized.outputAxes_nodup
          checked.plan.valid_normalized.inputAxes_nodup checked.input_subset_of_expand).symm
        (Tensor.reshape x _ checked.input_size_eq_elementary)))
    _ checked.elementary_output_size_eq

/-- The expand program equals the coordinate denotation, for every scalar type and checked
expand. -/
@[grind =, einops =, einops_simps] theorem expand_eq_denoteExpand (checked : Transform .expand)
    (x : checked.InputTensor α) :
    expand checked x = Semantics.denoteExpand checked x := by
  apply Tensor.ext
  intro oc
  rw [expand, Tensor.reshape_apply_reshapeEquiv, broadcastAxes_eq, Tensor.pull_apply,
    permuteAxes_eq, Tensor.pull_apply, Tensor.reshape_apply_reshapeEquiv,
    Semantics.denoteExpand_apply, view_view, Transform.inputOfOutput,
    checked.inputCoordEquiv_eq_reshape, checked.outputCoordEquiv_eq_reshape]
  rfl

end Movement

/-! ## The fibers of a reduction -/

section Fibers

variable {α : Type u} [Storage α]

/-- Entry `j` of the fiber of the output coordinate `oc` of a checked reduction, numbered in
row-major order of the removed axes: the input, reshaped to its elementary axes, at the coordinate
merged from `oc` and the removed coordinate of row-major index `j`. -/
def fiberEntry (checked : Transform .reduce) (x : checked.InputTensor α)
    (oc : Coord checked.plan.outputShape) (j : Fin (Shape.size checked.reductionShape)) : α :=
  Tensor.reshape x _ checked.input_size_eq_elementary
    (merged checked.plan.axisLength (Coord.reshapeEquiv checked.elementary_output_size_eq oc)
      (Coord.unlinearize j))

/-- The entries of a fiber in row-major order are the ordered fiber values of the semantics. -/
theorem ofFn_fiberEntry (checked : Transform .reduce) (x : checked.InputTensor α)
    (oc : Coord checked.plan.outputShape) :
    List.ofFn (fiberEntry checked x oc) = Semantics.orderedReductionValues checked x oc := by
  unfold Semantics.orderedReductionValues
  refine List.ofFn_inj.mpr (funext fun j => ?_)
  rw [fiberEntry, Tensor.reshape_apply_reshapeEquiv, Transform.reductionFiberEquiv_symm_apply,
    checked.inputCoordEquiv_eq_reshape, checked.outputCoordEquiv_eq_reshape]
  rfl

/-- A positive fiber size is a positive number of fiber coordinates. -/
theorem size_reductionShape_pos (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize) : 0 < Shape.size checked.reductionShape := by
  rwa [Transform.reductionShape_size]

/-- A checked reduction by a fold: entry `oc` folds `step` from `initial` over the entries of its
fiber in row-major order (`fiberEntry`) and applies `finish` to the result and the fiber size. The
einops route of the folds that the operator table has no operator for. -/
def reduceFold {β : Type v} {γ : Type w} [Storage γ] (step : β → α → β) (initial : β)
    (finish : β → Nat → γ) (checked : Transform .reduce) (x : checked.InputTensor α) :
    checked.OutputTensor γ :=
  Tensor.ofCoordFn fun oc =>
    finish ((List.finRange (Shape.size checked.reductionShape)).foldl
      (fun acc j => step acc (fiberEntry checked x oc j)) initial) checked.reductionFiberSize

/-- The fiber fold is the ordered reduction denotation, for every step, seed, finalizer, scalar
type and checked reduction. -/
@[grind =, einops =, einops_simps] theorem reduceFold_eq_denoteOrderedReduce {β : Type v}
    {γ : Type w} [Storage γ] (step : β → α → β) (initial : β) (finish : β → Nat → γ)
    (checked : Transform .reduce) (x : checked.InputTensor α) :
    reduceFold step initial finish checked x =
      Semantics.denoteOrderedReduce step initial finish checked x := by
  apply Tensor.ext
  intro oc
  rw [reduceFold, Semantics.denoteOrderedReduce, Tensor.get_ofCoordFn, Tensor.get_ofCoordFn,
    ← ofFn_fiberEntry, List.ofFn_eq_map, List.foldl_map]

/-- A checked reduction by a fold without a seed, on nonempty fibers: entry `oc` folds `step` over
the entries of its fiber after the first, from the first, in row-major order. -/
def reduceNonemptyFold (step : α → α → α) (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize) (x : checked.InputTensor α) :
    checked.OutputTensor α :=
  Tensor.ofCoordFn fun oc =>
    (List.finRange (Shape.size checked.reductionShape - 1)).foldl
      (fun acc (j : Fin (Shape.size checked.reductionShape - 1)) =>
        step acc (fiberEntry checked x oc ⟨j + 1, Nat.add_lt_of_lt_sub j.2⟩))
      (fiberEntry checked x oc ⟨0, size_reductionShape_pos checked hPositive⟩)

/-- Folding the entries after the first from the first is folding the tail of the list of entries
from its head. -/
theorem foldl_finRange_succ {β : Type u} {n : Nat} (hn : 0 < n) (step : β → β → β)
    (value : Fin n → β) :
    (List.finRange (n - 1)).foldl
        (fun acc (j : Fin (n - 1)) => step acc (value ⟨j + 1, Nat.add_lt_of_lt_sub j.2⟩))
        (value ⟨0, hn⟩) =
      (List.ofFn value).tail.foldl step
        ((List.ofFn value).head (List.ne_nil_of_length_pos (by simpa using hn))) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hn)
  have htail : (List.ofFn value).tail = List.ofFn fun i => value i.succ := by
    rw [List.ofFn_succ]
    rfl
  rw [htail, List.head_ofFn, List.ofFn_eq_map (f := fun i => value i.succ), List.foldl_map]
  rfl

/-- Equal nonempty lists fold from their heads to the same value. -/
theorem foldl_tail_head_congr {β : Type u} (step : β → β → β) {l l' : List β} (h : l = l')
    (hl : l ≠ []) (hl' : l' ≠ []) :
    l.tail.foldl step (l.head hl) = l'.tail.foldl step (l'.head hl') := by
  subst h
  rfl

/-- The fold over nonempty fibers is the ordered nonempty denotation, for every step, scalar type
and checked reduction with nonempty fibers. -/
@[grind =, einops =, einops_simps] theorem reduceNonemptyFold_eq_denoteOrderedReduceNonempty
    (step : α → α → α) (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize) (x : checked.InputTensor α) :
    reduceNonemptyFold step checked hPositive x =
      Semantics.denoteOrderedReduceNonempty step checked hPositive x := by
  apply Tensor.ext
  intro oc
  rw [reduceNonemptyFold, Semantics.denoteOrderedReduceNonempty, Tensor.get_ofCoordFn,
    Tensor.get_ofCoordFn, foldl_finRange_succ]
  exact foldl_tail_head_congr step (ofFn_fiberEntry checked x oc) _ _

/-- A checked reduction by a multiset aggregate: entry `oc` applies `aggregate` to the multiset of
the entries of its fiber. The aggregate may change the scalar type. -/
def reduceWith {β : Type v} [Storage β] (aggregate : Multiset α → β)
    (checked : Transform .reduce) (x : checked.InputTensor α) : checked.OutputTensor β :=
  Tensor.ofCoordFn fun oc => aggregate (List.ofFn (fiberEntry checked x oc) : Multiset α)

/-- The reduction by a multiset aggregate is the unordered denotation, for every aggregate, scalar
type and checked reduction. -/
@[grind =, einops =, einops_simps] theorem reduceWith_eq_denoteReduce {β : Type v} [Storage β]
    (aggregate : Multiset α → β) (checked : Transform .reduce) (x : checked.InputTensor α) :
    reduceWith aggregate checked x = Semantics.denoteReduce aggregate checked x := by
  apply Tensor.ext
  intro oc
  rw [reduceWith, Semantics.denoteReduce, Tensor.reduceFibers, Tensor.get_ofCoordFn,
    Tensor.get_ofCoordFn, ofFn_fiberEntry, Semantics.coe_orderedReductionValues]

end Fibers

/-! ## Reduce on the table -/

section Table

variable {α : Type} [Storage α]

/-- A positive fiber size makes every removed axis nonempty, the premise of a reduction without a
seed. -/
theorem extent_pos_of_reductionFiberSize_pos (checked : Transform .reduce)
    (h : 0 < checked.reductionFiberSize) :
    ∀ d ∈ positions checked.plan.axisLength checked.plan.normalized.inputAxes
        (fun a => !checked.plan.normalized.outputAxes.contains a),
      0 < Shape.extent (checked.plan.normalized.inputAxes.map checked.plan.axisLength) d := by
  intro d hd
  have hmem : Shape.extent _ d ∈ checked.reductionShape := by
    rw [Transform.reductionShape, Transform.reducedAxes, ← map_extent_positions]
    exact List.mem_map_of_mem hd
  exact List.prod_pos_iff_forall_pos_nat.mp h _ hmem

/-- A checked reduction on the operator table: reshape to the elementary input axes, reduce with
`op` over the removed axes in the order `order` (`Tensor.reduce`), permute the kept axes into the
output order, and reshape to the output groups. `h` gives an `op` without a seed nonempty fibers. -/
@[inline] def reduce (op : Tensor.ReduceOp) [Tensor.ReduceOp.Scalar op α]
    (checked : Transform .reduce)
    (x : checked.InputTensor α)
    (h : (Tensor.ReduceOp.Scalar.seed (op := op) (α := α)).isNone →
      0 < checked.reductionFiberSize)
    (order : Tensor.ReduceOrder := .leftFold) : checked.OutputTensor α :=
  Tensor.reshape
    (reduceAxes checked.plan.axisLength checked.plan.valid_normalized.inputAxes_nodup
      checked.plan.valid_normalized.outputAxes_nodup checked.output_subset_of_reduce op
      (Tensor.reshape x _ checked.input_size_eq_elementary)
      (fun hs => extent_pos_of_reductionFiberSize_pos checked (h hs)) order)
    _ checked.elementary_output_size_eq

/-- The removed axes of a reduction have the shape of its fibers. -/
theorem size_selectAxes_eq (checked : Transform .reduce) :
    Shape.size (Shape.selectAxes (checked.plan.normalized.inputAxes.map checked.plan.axisLength)
      (positions checked.plan.axisLength checked.plan.normalized.inputAxes
        fun a => !checked.plan.normalized.outputAxes.contains a)) =
      Shape.size checked.reductionShape := by
  rw [selectAxes_positions]
  rfl

/-- In the left fold, the reduction program with an `op` whose seed is `s` is the fiber fold of the
step of `op` from `s`. -/
theorem reduce_eq_reduceFold (op : Tensor.ReduceOp) [Tensor.ReduceOp.Scalar op α]
    (checked : Transform .reduce) (x : checked.InputTensor α) (h) {s : α}
    (hs : Tensor.ReduceOp.Scalar.seed (op := op) (α := α) = some s) :
    reduce op checked x h =
      reduceFold (Tensor.ReduceOp.Scalar.step (op := op)) s (fun total _ => total) checked x := by
  apply Tensor.ext
  intro oc
  rw [reduce, Tensor.reshape_apply_reshapeEquiv, reduceAxes_apply, reduceFold,
    Tensor.get_ofCoordFn]
  unfold Tensor.reduce
  rw [Tensor.get_ofCoordFn]
  split
  · rename_i s' hs'
    obtain rfl : s' = s := Option.some_injective _ (hs'.symm.trans hs)
    simp only [reduceSource_positions _ checked.plan.valid_normalized.inputAxes_nodup,
      fiberEntry, ← unlinearize_cast]
    apply TorchLean.List.foldl_finRange_cast (size_selectAxes_eq checked)
    intro _ _
    rfl
  · rename_i hs'
    rw [hs] at hs'
    cases hs'

/-- In the left fold, the reduction program with an `op` without a seed is the fiber fold of the
step of `op` from the first entry of each nonempty fiber. -/
theorem reduce_eq_reduceNonemptyFold (op : Tensor.ReduceOp) [Tensor.ReduceOp.Scalar op α]
    (checked : Transform .reduce) (x : checked.InputTensor α) (h)
    (hs : Tensor.ReduceOp.Scalar.seed (op := op) (α := α) = none)
    (hpos : 0 < checked.reductionFiberSize) :
    reduce op checked x h =
      reduceNonemptyFold (Tensor.ReduceOp.Scalar.step (op := op)) checked hpos x := by
  apply Tensor.ext
  intro oc
  rw [reduce, Tensor.reshape_apply_reshapeEquiv, reduceAxes_apply, reduceNonemptyFold,
    Tensor.get_ofCoordFn]
  unfold Tensor.reduce
  rw [Tensor.get_ofCoordFn]
  split
  · rename_i s' hs'
    rw [hs] at hs'
    cases hs'
  · dsimp only
    simp only [reduceSource_positions _ checked.plan.valid_normalized.inputAxes_nodup,
      fiberEntry, ← unlinearize_cast]
    apply TorchLean.List.foldl_finRange_cast (congrArg (· - 1) (size_selectAxes_eq checked))
    intro _ _
    rfl

/-- In the left fold, the reduction program with an `op` whose seed is `s` is the ordered
denotation folding the step of `op` from `s`, for every scalar type and checked reduction. -/
theorem reduce_eq_denoteOrderedReduce (op : Tensor.ReduceOp) [Tensor.ReduceOp.Scalar op α]
    (checked : Transform .reduce) (x : checked.InputTensor α) (h) {s : α}
    (hs : Tensor.ReduceOp.Scalar.seed (op := op) (α := α) = some s) :
    reduce op checked x h = Semantics.denoteOrderedReduce (Tensor.ReduceOp.Scalar.step (op := op)) s
      (fun total _ => total) checked x := by
  rw [reduce_eq_reduceFold op checked x h hs, reduceFold_eq_denoteOrderedReduce]

/-- In the left fold, the reduction program with an `op` without a seed is the ordered denotation
folding the step of `op` from the first entry of each fiber, for every checked reduction with
nonempty fibers. -/
theorem reduce_eq_denoteOrderedReduceNonempty (op : Tensor.ReduceOp)
    [Tensor.ReduceOp.Scalar op α] (checked : Transform .reduce) (x : checked.InputTensor α) (h)
    (hs : Tensor.ReduceOp.Scalar.seed (op := op) (α := α) = none)
    (hpos : 0 < checked.reductionFiberSize) :
    reduce op checked x h =
      Semantics.denoteOrderedReduceNonempty (Tensor.ReduceOp.Scalar.step (op := op)) checked hpos
        x := by
  rw [reduce_eq_reduceNonemptyFold op checked x h hs hpos,
    reduceNonemptyFold_eq_denoteOrderedReduceNonempty]

/-- With a commutative addition, the sum program is the unordered sum of each fiber. -/
@[grind =, einops =, einops_simps] theorem reduce_sum [AddCommMonoid α]
    (checked : Transform .reduce) (x : checked.InputTensor α) (h) :
    reduce .sum checked x h = Semantics.denoteReduce Multiset.sum checked x := by
  rw [reduce_eq_denoteOrderedReduce .sum checked x h rfl]
  exact Semantics.denoteOrderedReduce_sum checked x

/-- With a commutative multiplication, the product program is the unordered product of each
fiber. -/
@[grind =, einops =, einops_simps] theorem reduce_prod [CommMonoid α]
    (checked : Transform .reduce) (x : checked.InputTensor α) (h) :
    reduce .prod checked x h = Semantics.denoteReduce Multiset.prod checked x := by
  rw [reduce_eq_denoteOrderedReduce .prod checked x h rfl]
  exact Semantics.denoteOrderedReduce_prod checked x

/-! ## Mean -/

/-- A checked mean on the operator table: reshape to the elementary input axes, `Tensor.mean` over
the removed axes in the order `order`, permute the kept axes into the output order, and reshape to
the output groups. -/
@[inline] def mean [Algebraic α] (checked : Transform .reduce) (x : checked.InputTensor α)
    (order : Tensor.ReduceOrder := .leftFold) : checked.OutputTensor α :=
  Tensor.reshape
    (permuteAxes checked.plan.axisLength (checked.plan.valid_normalized.inputAxes_nodup.filter _)
      (perm_kept checked.plan.valid_normalized.inputAxes_nodup
        checked.plan.valid_normalized.outputAxes_nodup checked.output_subset_of_reduce)
      (Tensor.castShape
        (Tensor.mean (Tensor.reshape x _ checked.input_size_eq_elementary)
          (positions checked.plan.axisLength checked.plan.normalized.inputAxes
            fun a => !checked.plan.normalized.outputAxes.contains a) false order)
        (reduce_positions _ _ fun a => checked.plan.normalized.outputAxes.contains a)))
    _ checked.elementary_output_size_eq

/-- The mean program is the sum program with each entry divided by the fiber size with
`Algebraic.divNat`, and by one for an empty fiber. -/
theorem mean_eq_map_reduce [Algebraic α] (checked : Transform .reduce)
    (x : checked.InputTensor α) (order : Tensor.ReduceOrder) :
    mean checked x order =
      Tensor.map (fun total => Algebraic.divNat total
          (if checked.reductionFiberSize = 0 then 1 else checked.reductionFiberSize))
        (reduce .sum checked x (by simp) order) := by
  apply Tensor.ext
  intro oc
  have hsize : Shape.size (Shape.selectAxes
      (checked.plan.normalized.inputAxes.map checked.plan.axisLength)
      (positions checked.plan.axisLength checked.plan.normalized.inputAxes
        fun a => !checked.plan.normalized.outputAxes.contains a)) =
      checked.reductionFiberSize := by
    rw [selectAxes_positions, ← Transform.reductionShape_size]
    rfl
  rw [Tensor.map_apply, mean, reduce, Tensor.reshape_apply_reshapeEquiv,
    Tensor.reshape_apply_reshapeEquiv, reduceAxes, permuteAxes_eq, permuteAxes_eq,
    Tensor.pull_apply, Tensor.pull_apply, Tensor.castShape_apply_reindex,
    Tensor.castShape_apply_reindex, Tensor.mean, Tensor.map_apply, hsize]

/-- The mean program is the ordered sum divided by the fiber size with `Algebraic.divNat`, and by
one for an empty fiber, for every scalar type with `Algebraic` and every checked reduction. -/
theorem mean_eq_denoteOrderedReduce [Algebraic α] (checked : Transform .reduce)
    (x : checked.InputTensor α) :
    mean checked x =
      Semantics.denoteOrderedReduce (· + ·) 0
        (fun total count => Algebraic.divNat total (if count = 0 then 1 else count)) checked x := by
  rw [mean_eq_map_reduce, reduce_eq_denoteOrderedReduce .sum checked x _ rfl]
  apply Tensor.ext
  intro oc
  simp only [Semantics.denoteOrderedReduce, Tensor.map_apply, Tensor.get_ofCoordFn]
  rfl

/-- On nonempty fibers the mean program is the ordered sum divided once by the fiber size with
`Algebraic.divNat`. -/
theorem mean_eq_denoteOrderedReduce_of_pos [Algebraic α] (checked : Transform .reduce)
    (x : checked.InputTensor α) (hpos : 0 < checked.reductionFiberSize) :
    mean checked x =
      Semantics.denoteOrderedReduce (· + ·) 0
        (fun total count => Algebraic.divNat total count) checked x := by
  rw [mean_eq_denoteOrderedReduce]
  apply Tensor.ext
  intro oc
  simp [Semantics.denoteOrderedReduce, Nat.pos_iff_ne_zero.mp hpos]

end Table

end TorchLean.Einops.OpTable
