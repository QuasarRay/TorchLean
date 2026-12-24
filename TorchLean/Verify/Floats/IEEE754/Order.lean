/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Verify.Floats.IEEE754.Reductions

import TorchLean.Tensor.Reduce.ZeroStart

/-!
# The rounding error of an ordered sum

A sum in a reduction order, `Tensor.ReduceOrder.fold` with executable addition, evaluates the
order's tree (`fold_add_eq_evalSum`). In every format of FloatLib's configured binary family on
an IEEE descriptor:

- `abs_fold_add_sub_le`: for every order that covers the `n` entries, a finite ordered sum is
  within `((1 + u) ^ d - 1) · A` of the start value plus every entry, where `d` is the depth of
  the order's tree, `u = Model.unitRoundoffAt format` and `A` is the sum of the absolute values of
  the start value and the entries. It is `IEEE754.evalSum_enclosure_depth` on that tree.
- `abs_fold_pairwise_sub_le`: for `pairwise` the depth is at most `⌈log₂ n⌉ + 1`. The left fold
  has depth `n`, the exponent of `evalSum_enclosure`.
- `abs_fold_pairwise_sub_sum_le`: from a zero start the root of `pairwise` adds exactly, so a
  finite pairwise sum is within `((1 + u) ^ ⌈log₂ n⌉ - 1) · Σ |xᵢ|` of the sum of its entries, the
  bound (2.5) of Blanchard, Higham and Mary (2020) for the balanced tree over the entries.

Every entry of `Tensor.reduce .sum`, `Tensor.contract`, `Tensor.poolSum` and `Tensor.cumsum` in
an order `order` is such a fold from zero (`reduce_sum_apply_eq_fold`, `contract_apply_eq_fold`,
`poolSum_eq_fold` and `cumsum_eq_scan` in `TorchLean/Tensor/Reduce/Order.lean`), and so is
`Tensor.sum`, the one entry of the sum over every axis, so the bound holds entrywise for each of
them. The leaves of a contraction are its rounded products, so there the bound is relative to the
exact sum of those products, as for the leaf map `mulLeaf`. Products, maxima and minima have no
bound here.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics (ReductionTree)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange
open Tensor (ReduceOrder)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

omit [ExecFloat.ModelCodec plan (Model format) code] in
/-- An ordered sum evaluates the order's tree, with the start value at `none` and entry `i` at
`some i`. -/
theorem fold_add_eq_evalSum [ExecFloat.Add (Configured.Family format code plan)]
    (order : ReduceOrder) (n : Nat) (start : Value) (value : Fin n → Value) :
    order.fold n (· + ·) start value = evalSum (·.elim start value) (order.tree n) :=
  rfl

/-- A finite ordered sum in an IEEE format, in an order that covers `n` entries with a tree of
depth `d`, is within `((1 + u) ^ d - 1) · A` of the start value plus every entry, with `A` the sum
of their absolute values. -/
theorem abs_fold_add_sub_le [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (order.fold n (· + ·) start value)).toReal -
        ((toModel start).toReal + ∑ i, (toModel (value i)).toReal)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        (|(toModel start).toReal| + ∑ i, |(toModel (value i)).toReal|) := by
  rw [fold_add_eq_evalSum] at hresult ⊢
  have bound := evalSum_enclosure_depth _ (finiteSum_of_isFinite_evalSum _ hresult hformat) hformat
  rw [exactSum, ReduceOrder.eval_add_tree_eq_add_sum hcov, sumAbs, ReductionTree.sumAbs,
    ReduceOrder.eval_add_tree_eq_add_sum hcov] at bound
  exact bound

/-- A finite pairwise sum of `n` entries in an IEEE format is within
`((1 + u) ^ (⌈log₂ n⌉ + 1) - 1) · A` of the start value plus every entry. -/
theorem abs_fold_pairwise_sub_le [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (n : Nat) (start : Value)
    (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (ReduceOrder.pairwise.fold n (· + ·) start value)).toReal -
        ((toModel start).toReal + ∑ i, (toModel (value i)).toReal)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (Nat.clog 2 n + 1) - 1) *
        (|(toModel start).toReal| + ∑ i, |(toModel (value i)).toReal|) :=
  (abs_fold_add_sub_le (ReduceOrder.covers_pairwise n) start value hresult hformat).trans
    (mul_le_mul_of_nonneg_right
      (sub_le_sub_right (pow_le_pow_right₀
        (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le)
        (ReduceOrder.depth_pairwise_le n)) 1)
      (by positivity))

/-- A finite pairwise sum of `n` entries from zero in an IEEE format is within
`((1 + u) ^ ⌈log₂ n⌉ - 1) · Σ |xᵢ|` of the sum of the entries. The tree adds the start value at
its root, and adding a finite value to zero is exact, so the exponent is the depth of the balanced
tree over the entries: the bound (2.5) of Blanchard, Higham and Mary (2020). -/
theorem abs_fold_pairwise_sub_sum_le [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (n : Nat) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) 0 value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (ReduceOrder.pairwise.fold n (· + ·) 0 value)).toReal -
        ∑ i, (toModel (value i)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 n - 1) *
        ∑ i, |(toModel (value i)).toReal| := by
  cases n with
  | zero =>
    have h0 : ReduceOrder.pairwise.fold 0 (· + ·) (0 : Value) value = 0 := rfl
    rw [h0]
    simp
  | succ m =>
    let leaf : Option (Fin (m + 1)) → Value := (·.elim 0 value)
    let balanced := ReduceOrder.span (ReduceOrder.position (m + 1)) 0 m
    have hfold : ReduceOrder.pairwise.fold (m + 1) (· + ·) 0 value =
        ExecFloat.add 0 (evalSum leaf balanced) := rfl
    have hfinite := finiteSum_of_isFinite_evalSum (leaf := leaf)
      (ReductionTree.node (.leaf none) balanced) hresult hformat
    have hbalanced : FiniteSum leaf balanced := hfinite.2.1
    have hleaves : balanced.leaves = (List.finRange (m + 1)).map some := by
      rw [ReduceOrder.leaves_span, ← List.range_eq_range', ReduceOrder.map_position_range]
    have bound := evalSum_enclosure_depth balanced hbalanced hformat
    have hexact : exactSum leaf balanced = ∑ i, (toModel (value i)).toReal := by
      rw [exactSum, ReductionTree.eval_add_eq_sum, hleaves, List.map_map, Fin.sum_univ_def]
      rfl
    have habs : sumAbs leaf balanced = ∑ i, |(toModel (value i)).toReal| := by
      rw [sumAbs, ReductionTree.sumAbs, ReductionTree.eval_add_eq_sum, hleaves, List.map_map,
        Fin.sum_univ_def]
      rfl
    have hdepth : balanced.depth ≤ Nat.clog 2 (m + 1) :=
      ReduceOrder.depth_span_le _ 0 m _ (Nat.le_pow_clog Nat.one_lt_two _)
    have hroot : (toModel (ReduceOrder.pairwise.fold (m + 1) (· + ·) 0 value)).toReal =
        (toModel (evalSum leaf balanced)).toReal := by
      rw [hfold]
      exact ExecFloat.Binary.toReal_add_of_isZero_left ExecFloat.Binary.isZero_zero
        (isFinite_evalSum balanced hbalanced) hformat
    rw [hroot, ← hexact, ← habs]
    refine bound.trans (mul_le_mul_of_nonneg_right (sub_le_sub_right (pow_le_pow_right₀
      (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le) hdepth) 1) ?_)
    rw [habs]
    exact Finset.sum_nonneg fun i _ => abs_nonneg _

end TorchLean.IEEE754
