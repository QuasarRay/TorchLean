/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Tensor.Reduce.TreeError

import Mathlib.Algebra.BigOperators.Fin

/-!
# Ordered sums from a zero start value

An order that covers its entries (`Tensor.ReduceOrder.Covers`) has the start value at one leaf; a
kernel whose lanes or blocks each start from zero, as a padded tree does, has it at several, and
then the order does not cover the entries. Every order still reads each entry once
(`Tensor.ReduceOrder.filterMap_leaves_tree_perm`), and when the start value reads as zero that is
enough, over any carrier:

- `eval_add_tree_eq_sum`: over any order, a reading of the leaves into a commutative monoid that
  is zero at the start value sums to the sum over the entries, whatever the number of start
  leaves. Over an order that covers the entries, a reading sums to its value at the start value
  plus the sum over the entries (`eval_add_tree_eq_add_sum`). Both read the sum of
  `ReduceOrder.sum_map_leaves_tree`, which counts each start leaf.
- `abs_fold_sub_sum_le`: an ordered sum over any carrier `β` read by `r`, from a start value with
  `r start = 0`, with an addition whose local error is `v · (|x| + |y|) + ε` wherever its result
  satisfies a predicate `ok`, is within `((1 + v)^d - 1) · Σ |xᵢ| + n · (1 + v)^d · ε` of
  `Σ xᵢ` when the result satisfies `ok`, `d` the depth and `n` the count of nodes of the order's
  tree. No coverage premise is needed.

At every IEEE 754 format of FloatLib's configured binary family, where adding a zero rounds
nothing, `TorchLean.IEEE754.abs_fold_add_sub_sum_le` bounds the same sum at the depth of the tree
with its start leaves dropped (`pruneDepth`, `TorchLean/Tensor/Reduce/Relational.lean`), which is
no larger.

## Verifying a kernel

Write the kernel's tree as an order, with `ofTree` if no composition gives it, and the start value
at every leaf where a lane or a block starts from zero. Prove that the kernel computes the order's
fold from zero, prove the local error of its addition, and `abs_fold_sub_sum_le` bounds it by the
depth of that tree.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Tensor.ReduceOrder

/-- Over any order, a reading of the leaves into a commutative monoid that is zero at the start
value sums to the sum of its values at the entries. -/
theorem eval_add_tree_eq_sum {M : Type*} [AddCommMonoid M] (order : ReduceOrder) (n : Nat)
    (g : Option (Fin n) → M) (hg : g none = 0) :
    (order.tree n).eval (· + ·) g = ∑ i, g (some i) := by
  rw [ReductionTree.eval_add_eq_sum, sum_map_leaves_tree, hg, nsmul_zero, zero_add,
    Fin.sum_univ_def]

/-- Over an order that covers `n` entries, a reading of the leaves into a commutative monoid sums
to its value at the start value plus its values at the entries. -/
theorem eval_add_tree_eq_add_sum {M : Type*} [AddCommMonoid M] {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (g : Option (Fin n) → M) :
    (order.tree n).eval (· + ·) g = g none + ∑ i, g (some i) := by
  rw [ReductionTree.eval_add_eq_sum, sum_map_leaves_tree, covers_iff_count_none.1 hcov, one_nsmul,
    Fin.sum_univ_def]

/-- An ordered sum from a start value that reads as zero, in any order, with an addition whose
local error is `v · (|x| + |y|) + ε` wherever its result satisfies `ok`, is within
`((1 + v)^d - 1) · Σ |xᵢ| + n · (1 + v)^d · ε` of the sum of the entries when the result
satisfies `ok`, `d` the depth and `n` the count of nodes of the order's tree. -/
theorem abs_fold_sub_sum_le {β : Type*} (order : ReduceOrder) (n : Nat) (add : β → β → β)
    (start : β) (value : Fin n → β) (r : β → ℝ) (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v)
    (hε : 0 ≤ ε) (hstart : r start = 0)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ v * (|r x| + |r y|) + ε)
    (hresult : ok (order.fold n add start value)) :
    |r (order.fold n add start value) - ∑ i, r (value i)| ≤
      ((1 + v) ^ (order.tree n).depth - 1) * ∑ i, |r (value i)| +
        (order.tree n).nodeCount * (1 + v) ^ (order.tree n).depth * ε := by
  have h := TorchLean.ReductionTree.abs_eval_sub_le (order.tree n) add (·.elim start value) r ok hv
    hε hadd hresult
  rw [ReductionTree.sumAbs, eval_add_tree_eq_sum order n _ (by simp [hstart]),
    eval_add_tree_eq_sum order n _ (by simp [hstart])] at h
  exact h

end TorchLean.Tensor.ReduceOrder
