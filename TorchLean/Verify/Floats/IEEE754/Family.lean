/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Family
public import TorchLean.Tensor.Reduce.Prune
public import TorchLean.Verify.Floats.IEEE754.Order
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.SignedSemantics.Commutation

/-!
# The rounding error of every order of a sum, bounded once

A spec that leaves the order of a sum free allows every result of the reduction family
`Tensor.ReduceOrder.family`. In every format of FloatLib's configured binary family on an IEEE
descriptor, with `u = Model.unitRoundoffAt format`, every finite member of the family of `n` entries
is within `(1 + u)^n - 1` times the sum of the absolute values of its leaves of the exact sum,
whatever the order: the start value and the entries for the covering orders, the entries alone for
every order from a zero.

- `abs_fold_add_sub_le_count`: an order that covers the `n` entries, at exponent `n`
  (`abs_fold_add_sub_le` at the depth of the order's tree, which is at most `n`);
- `laws_add`: rounded addition on finite values obeys `Tensor.ReduceOrder.SumLaws`: a finite sum
  has finite operands, a zero operand leaves the other one's value, the operands commute, and the
  value of a sum depends only on the values of its operands;
- `isFinite_of_isFinite_fold_add`: a finite sum has finite entries, in every order;
- `abs_fold_add_sub_sum_le`: any order from a start value whose real value is zero, at the depth of
  the order's tree without its start leaves (`Tensor.ReduceOrder.pruneDepth`), whatever the number
  of leaves that read the start value (`Tensor.ReduceOrder.abs_fold_sub_sum_le_prune` at
  `laws_add`): at most `n - 1`, the left fold's, `⌈log₂ n⌉` at `pairwise`, and at most
  `gridPruneDepth` at a grid, such as the CUDA sum `cudaTree`, where its lanes and blocks start from
  zero;
- `abs_fold_add_sub_sum_le_count`: the same at exponent `n`, the family's worst case
  (`Tensor.ReduceOrder.abs_fold_sub_sum_le_count` at `laws_add`);
- `family_within_sum` and `family_within_sum_zero`: the same two bounds as refinements of the
  family, over finite results, into the exact sum, at FloatLib's level `Level.within`, under the
  premise `SumBudget n A` that the entries read as `x` and `Σ |xᵢ| ≤ A`. Every input meets it at
  its own readings (`SumBudget.self`).

Finiteness is asked of the result only: a finite rounded sum has finite operands at every node. The
exponent `n` is the worst case over the family: the left fold has depth `n`.

To bound a kernel, write its tree as an order (with `ofTree` if no composition gives it, and the
start value at every leaf where a lane or a block starts from zero), prove that the kernel computes
the order's fold from zero, and `abs_fold_add_sub_sum_le` bounds it at the depth of that tree with
its start leaves dropped, with no coverage premise.

The entries of `Tensor.reduce .sum`, of the sum inside `Tensor.mean`, of `Tensor.contract`, of the
matrix products, of the sum and average pools and of `Tensor.cumsum` are, in any order, folds of
this kind from zero (`reduce_sum_apply_eq_fold`, `contract_apply_eq_fold`,
`matmul_apply_eq_fold`, `pool_sum_apply_eq_fold`, `pool_avg_apply_eq_fold` and `cumsum_eq_scan`),
so `family_within_sum_zero` bounds each of their entries with no theorem per operator.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics.Refine (Spec Refines Level.within)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange
open Tensor (ReduceOrder)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Bounds at exponent `n` -/

/-- **One bound for every covering order**: a finite sum of `n` entries from `start` in an order
that covers them is within `((1 + u)^n - 1) (|start| + Σ |xᵢ|)` of `start + Σ xᵢ`
(`abs_fold_add_sub_le` with `ReduceOrder.depth_tree_le_of_covers`). -/
theorem abs_fold_add_sub_le_count [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (order.fold n (· + ·) start value)).toReal -
        ((toModel start).toReal + ∑ i, (toModel (value i)).toReal)| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) *
        (|(toModel start).toReal| + ∑ i, |(toModel (value i)).toReal|) :=
  (abs_fold_add_sub_le hcov start value hresult hformat).trans
    (mul_le_mul_of_nonneg_right
      (sub_le_sub_right (pow_le_pow_right₀
        (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le)
        (ReduceOrder.depth_tree_le_of_covers hcov)) 1)
      (add_nonneg (abs_nonneg _) (Finset.sum_nonneg fun _ _ => abs_nonneg _)))

/-- Adding a finite zero to a finite value gives a finite value with the value of the other
operand. -/
private theorem add_zero_left {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hx0 : Model.toReal x = 0) (hy : Model.isFinite y = true) :
    Model.isFinite (Model.add x y) = true ∧ Model.toReal (Model.add x y) = Model.toReal y := by
  have hfin := Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite x y hfmt hx hy
    (by rw [hx0, zero_add]; exact Model.abs_toReal_le_posMaxFinite_of_isFinite y hy)
  exact ⟨hfin, by rw [Model.toReal_add_eq_roundAt x y hfmt hfin, hx0, zero_add,
    Model.roundAt_toReal_eq y hy]⟩

private theorem add_zero_right {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true) (hy0 : Model.toReal y = 0) :
    Model.isFinite (Model.add x y) = true ∧ Model.toReal (Model.add x y) = Model.toReal x := by
  have hfin := Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite x y hfmt hx hy
    (by rw [hy0, add_zero]; exact Model.abs_toReal_le_posMaxFinite_of_isFinite x hx)
  exact ⟨hfin, by rw [Model.toReal_add_eq_roundAt x y hfmt hfin, hy0, add_zero,
    Model.roundAt_toReal_eq x hx]⟩

/-- The value of a finite rounded sum depends only on the values of its operands: equal nonzero
finite values are the same word, and a zero operand leaves the other one's value. -/
private theorem model_add_congr {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {a a' b b' : Model fmt} (h : Model.isFinite (Model.add a b) = true)
    (ha' : Model.isFinite a' = true) (hb' : Model.isFinite b' = true)
    (hva : Model.toReal a' = Model.toReal a) (hvb : Model.toReal b' = Model.toReal b) :
    Model.isFinite (Model.add a' b') = true ∧
      Model.toReal (Model.add a' b') = Model.toReal (Model.add a b) := by
  obtain ⟨hfa, hfb⟩ := Model.isFinite_of_isFinite_add hfmt h
  by_cases h0 : Model.toReal a = 0
  · have e := add_zero_left hfmt hfa h0 hfb
    have e' := add_zero_left hfmt ha' (hva.trans h0) hb'
    exact ⟨e'.1, by rw [e'.2, e.2, hvb]⟩
  by_cases h1 : Model.toReal b = 0
  · have e := add_zero_right hfmt hfa hfb h1
    have e' := add_zero_right hfmt ha' hb' (hvb.trans h1)
    exact ⟨e'.1, by rw [e'.2, e.2, hva]⟩
  rw [Model.eq_of_toReal_eq_of_nonzero hva (by rw [hva]; exact h0),
    Model.eq_of_toReal_eq_of_nonzero hvb (by rw [hvb]; exact h1)]
  exact ⟨h, rfl⟩

private theorem model_add_comm {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {a b : Model fmt}
    (h : Model.isFinite (Model.add a b) = true) :
    Model.isFinite (Model.add b a) = true ∧
      Model.toReal (Model.add b a) = Model.toReal (Model.add a b) := by
  have hfa := (Model.isFinite_of_isFinite_add hfmt h).1
  rw [Model.add_comm_of_not_isNaN b a (by simp [Model.isNaN_eq_false_of_isFinite_eq_true a hfa])]
  exact ⟨h, rfl⟩

section Laws

variable [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

private theorem toModel_add (x y : Value) :
    toModel (x + y) = Model.add (toModel x) (toModel y) :=
  ExecFloat.Binary.toModel_add x y .nearest

/-- **Rounded addition keeps the value of a sum when its tree is rearranged**: on finite values of
an IEEE format, configured addition obeys `Tensor.ReduceOrder.SumLaws` with the reading `toReal`
and the predicate `isFinite`. -/
theorem laws_add (hformat : format.isIEEE = true := by ieee_format) :
    ReduceOrder.SumLaws (· + · : Value → Value → Value) (fun x => (toModel x).toReal)
      (isFinite · = true) where
  ok_add x y h := ExecFloat.Binary.isFinite_of_isFinite_add h hformat
  zero_add x y hx hx0 hy := by
    have e := add_zero_left hformat hx hx0 hy
    rw [← toModel_add] at e
    exact e
  comm x y h := by
    have e := model_add_comm hformat (a := toModel x) (b := toModel y)
      (by rw [← toModel_add]; exact h)
    rw [← toModel_add, ← toModel_add] at e
    exact e
  congr x y x' y' h hx' hy' ex ey := by
    have e := model_add_congr hformat (a := toModel x) (b := toModel y)
      (by rw [← toModel_add]; exact h)
      hx' hy' ex ey
    rw [← toModel_add, ← toModel_add] at e
    exact e

/-- **A finite sum has finite entries**, in every order from any start value: every order reads
every entry, and a finite rounded sum has finite operands. -/
theorem isFinite_of_isFinite_fold_add (order : ReduceOrder) (n : Nat) {start : Value}
    (value : Fin n → Value) (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) (i : Fin n) : isFinite (value i) = true :=
  ReduceOrder.ok_of_ok_fold (ok := (isFinite · = true)) (value := value)
    (fun _ _ h => ExecFloat.Binary.isFinite_of_isFinite_add h hformat) order n hresult i

/-- **Every order from a zero, at the depth without its start leaves**: a finite sum of `n` entries
in any order from a start value whose real value is zero is within `((1 + u)^d - 1) Σ |xᵢ|` of
`Σ xᵢ`, `d` the order's `pruneDepth`, whatever the number of leaves that read the start value: an
addition of a zero rounds nothing (`laws_add`). -/
theorem abs_fold_add_sub_sum_le (order : ReduceOrder) (n : Nat) {start : Value}
    (hzero : (toModel start).toReal = 0) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (order.fold n (· + ·) start value)).toReal - ∑ i, (toModel (value i)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ order.pruneDepth n - 1) *
        ∑ i, |(toModel (value i)).toReal| := by
  have h := ReduceOrder.abs_fold_sub_sum_le_prune (laws_add hformat) order n hzero value
    (Model.unitRoundoffAt_pos format).le le_rfl
    (fun _ _ hxy => (add_local hxy hformat).2.2.trans (add_zero _).ge) hresult
  simpa only [mul_zero, add_zero] using h

/-- **Every order from a zero, at exponent `n`**: a finite sum of `n` entries in any order from a
start value whose real value is zero is within `((1 + u)^n - 1) Σ |xᵢ|` of `Σ xᵢ`, whatever the
number of leaves that read the start value (`Tensor.ReduceOrder.abs_fold_sub_sum_le_count` at
`laws_add`). A finite result reads only finite leaves, so the start value needs no finiteness
premise. `abs_fold_add_sub_sum_le` gives the exponent of the depth of the order's tree without its
start leaves instead. -/
theorem abs_fold_add_sub_sum_le_count (order : ReduceOrder) (n : Nat) {start : Value}
    (hzero : (toModel start).toReal = 0) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (order.fold n (· + ·) start value)).toReal - ∑ i, (toModel (value i)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) * ∑ i, |(toModel (value i)).toReal| := by
  have h := ReduceOrder.abs_fold_sub_sum_le_count (laws_add hformat) order n hzero value
    (Model.unitRoundoffAt_pos format).le le_rfl
    (fun _ _ hxy => (add_local hxy hformat).2.2.trans (add_zero _).ge) hresult
  simpa only [mul_zero, add_zero] using h

end Laws

/-! ## The family bounds as refinements -/

/-- The premises of the family bounds: the entries read as `x`, and `Σ |xᵢ| ≤ A`. -/
def SumBudget (n : Nat) (A : ℝ) (value : Fin n → Value) (x : Fin n → ℝ) : Prop :=
  (∀ i, (toModel (value i)).toReal = x i) ∧ ∑ i, |x i| ≤ A

/-- Every input meets `SumBudget` at its own readings, so the family bounds hold at every input. -/
theorem SumBudget.self (n : Nat) (value : Fin n → Value) :
    SumBudget n (∑ i, |(toModel (value i)).toReal|) value fun i => (toModel (value i)).toReal :=
  ⟨fun _ => rfl, le_rfl⟩

variable [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

private theorem coefficient_nonneg (n : Nat) :
    0 ≤ (1 + Model.unitRoundoffAt format) ^ n - 1 :=
  sub_nonneg.2 (one_le_pow₀ (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le))

/-- **The covering family of a sum, bounded once.** Every finite result an order covering the `n`
entries computes from `start` is within `((1 + u)^n - 1) (|start| + A)` of `start + Σ xᵢ`, at
every input that reads as `x` with `Σ |xᵢ| ≤ A`. Finiteness is asked of the result, not of every
order, so the premise holds at every input (`SumBudget.self`). -/
theorem family_within_sum (n : Nat) (start : Value) (A : ℝ)
    (hformat : format.isIEEE = true := by ieee_format) :
    Refines (SumBudget n A)
      (Level.within (fun y : Value => (toModel y).toReal)
        (((1 + Model.unitRoundoffAt format) ^ n - 1) * (|(toModel start).toReal| + A)))
      (fun value y => ReduceOrder.family (·.Covers n) n (· + ·) start value y ∧ isFinite y = true)
      (Spec.fn fun x : Fin n → ℝ => (toModel start).toReal + ∑ i, x i) := by
  refine Refines.to_fn_iff.2 fun value x ⟨hx, hA⟩ y ⟨⟨o, hcov, hy⟩, hfin⟩ => ?_
  subst hy
  have h := abs_fold_add_sub_le_count hcov start value hfin hformat
  simp only [hx] at h
  rw [Level.within, Real.dist_eq]
  exact h.trans (mul_le_mul_of_nonneg_left (add_le_add_right hA _) (coefficient_nonneg n))

/-- **Every order from a zero, bounded once.** Every finite result any order computes from a
start value whose real value is zero, whatever the number of leaves that read it, is within
`((1 + u)^n - 1) A` of `Σ xᵢ`, at every input that reads as `x` with `Σ |xᵢ| ≤ A`. -/
theorem family_within_sum_zero (n : Nat) {start : Value} (hzero : (toModel start).toReal = 0)
    (A : ℝ) (hformat : format.isIEEE = true := by ieee_format) :
    Refines (SumBudget n A)
      (Level.within (fun y : Value => (toModel y).toReal)
        (((1 + Model.unitRoundoffAt format) ^ n - 1) * A))
      (fun value y => ReduceOrder.family (fun _ => True) n (· + ·) start value y ∧
        isFinite y = true)
      (Spec.fn fun x : Fin n → ℝ => ∑ i, x i) := by
  refine Refines.to_fn_iff.2 fun value x ⟨hx, hA⟩ y ⟨⟨o, _, hy⟩, hfin⟩ => ?_
  subst hy
  have h := abs_fold_add_sub_sum_le_count o n hzero value hfin hformat
  simp only [hx] at h
  rw [Level.within, Real.dist_eq]
  exact h.trans (mul_le_mul_of_nonneg_left hA (coefficient_nonneg n))

end TorchLean.IEEE754
