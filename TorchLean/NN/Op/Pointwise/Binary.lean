/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic
public import TorchLean.NN.Op.Generate

/-!
# Derivative certificates of the binary pointwise operators

`add`, `sub` and `mul` everywhere and true `div` where every entry of the denominator is nonzero
have, on the L2 product of their two inputs, the sum of the slope maps of their partial slopes as
derivative, and their pairs of pullbacks are the adjoint (`pointwise₂_backward_eq_adjoint`). In one
input with the other fixed, true `div` in its first input for every denominator, `safeDiv` in its
first input (its divisor is a frozen port), and `maximum` and `minimum` in either input away from
ties have their slope maps as derivatives. Each is registered with `op_cert` at every shape and
stated by `pointwise_certs` (`TorchLean.NN.Op.Generate`) from the operator, its slopes and the
scalar law.
-/

@[expose] public section

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

pointwise_certs
  | add_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) : Op.add (s := s) (x, y), fun _ => 1,
      fun _ => 1 :=
      fun _ => (hasFDerivAt_fst.add hasFDerivAt_snd).congr_fderiv (by simp only [one_smul])
  | sub_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) : Op.sub (s := s) (x, y), fun _ => 1,
      fun _ => -1 := fun _ => (hasFDerivAt_fst.sub hasFDerivAt_snd).congr_fderiv
        (ContinuousLinearMap.ext fun q => by
          simp only [IsSubApply.sub_apply, IsAddApply.add_apply, IsSMulApply.smul_apply,
            ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul]
          ring)
      using Tensor.neg
  /-- `mul` has the sum of the slope maps of its two inputs, each the other input, as derivative on
  their L2 product, and its pair of pullbacks is the adjoint of the derivative. -/
  | mul_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) : Op.mul (s := s) (x, y), fun c => y c,
      fun c => x c := fun _ => (hasFDerivAt_fst.mul hasFDerivAt_snd).congr_fderiv (add_comm _ _)
  /-- Where every entry of the denominator is nonzero, true division (`div .none`) has the sum of
  the slope maps of its two inputs as derivative on their L2 product, and its pair of pullbacks
  is the adjoint of the derivative. -/
  | div_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) (hy : ∀ c, y c ≠ 0) :
      Op.div (s := s) .none (x, y), fun c => (y c)⁻¹, fun c => -(x c / y c ^ 2) := fun c => by
        have h := (hasFDerivAt_fst (𝕜 := ℝ) (p := (x c, y c))).mul
          ((hasDerivAt_inv (hy c)).comp_hasFDerivAt (x c, y c) (hasFDerivAt_snd (𝕜 := ℝ)))
        refine (h.congr_fderiv (ContinuousLinearMap.ext fun q => ?_)).congr_of_eventuallyEq
          (Filter.Eventually.of_forall fun q => div_eq_mul_inv q.1 q.2)
        simp only [IsAddApply.add_apply, IsSMulApply.smul_apply, ContinuousLinearMap.coe_fst',
          ContinuousLinearMap.coe_snd', smul_eq_mul, Function.comp_apply]
        ring
      using Tensor.neg, Tensor.mulDivSquare_apply, Context.mulDivSquare_real
  /-- With its second input fixed, true division (`div .none`) has its slope map as
  derivative in the first input, and its pullback to the first input is the adjoint of the
  derivative, for every real denominator, zero entries included (real division by zero is zero).
  The rounded divisions are certified by `div_rounding_backward_eq_adjoint`. -/
  | div_dividend_backward_eq_adjoint (x y δ : Tensor ℝ s) :
      Op.div (s := s) .none (x, y), fun c => (y c)⁻¹ :=
      fun c => ((hasDerivAt_id' (x c)).div_const (y c)).congr_deriv (one_div _)
  /-- With `ε` the default epsilon, the shifted division `x / (y + ε)` has the slope map of
  `(y + ε)⁻¹` as derivative in its first input, and its pullback is the adjoint of the derivative.
  The divisor `y` is a frozen port and has no pullback. -/
  | safeDiv_backward_eq_adjoint (x y δ : Tensor ℝ s) :
      Op.safeDiv (s := s) (x, y), fun c => (y c + Algebraic.defaultEpsilon)⁻¹ :=
      fun c => ((hasDerivAt_id' (x c)).div_const _).congr_deriv (one_div _)

/-- At each entry the pullback of `minimum` to its first input multiplies the cotangent by one where
the first input is smaller, zero where it is larger and one half at a tie. -/
theorem minimum_backward_apply (x y δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      (if x c < y c then 1 else if y c < x c then 0 else 1 / 2) * δ c := by
  have hb : (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
      Tensor.zipWith3 (fun a b seed => if b > a then seed else if a > b then (0 : ℝ)
        else (Rat.cast (1 / 2 : Rat) : ℝ) * seed) x y δ := rfl
  rw [hb]
  simp [ite_mul]

/-- At each entry the pullback of `maximum` to its first input multiplies the cotangent by one where
the first input is larger, zero where it is smaller and one half at a tie. -/
theorem maximum_backward_apply (x y δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      (if y c < x c then 1 else if x c < y c then 0 else 1 / 2) * δ c := by
  have hb : (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
      Tensor.zipWith3 (fun a b seed => if a > b then seed else if b > a then (0 : ℝ)
        else (Rat.cast (1 / 2 : Rat) : ℝ) * seed) x y δ := rfl
  rw [hb]
  simp [ite_mul]

/-- At a tie the pullback of `minimum` to its first input keeps half the cotangent. -/
theorem minimum_backward_apply_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      1 / 2 * δ c := by
  rw [minimum_backward_apply]
  simp [h]

/-- At a tie the pullback of `maximum` to its first input keeps half the cotangent. -/
theorem maximum_backward_apply_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      1 / 2 * δ c := by
  rw [maximum_backward_apply]
  simp [h]

pointwise_certs
  /-- With its second input fixed, away from ties, `minimum` has its slope map as derivative in the
  first input, and its pullback to the first input is the adjoint of the derivative. -/
  | minimum_left_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
      Op.minimum (s := s) (x, y), fun c => if x c < y c then 1 else 0 :=
      fun c => (hasDerivAt_const_min_of_ne (hxy c).symm).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun z => min_comm z (y c))
      using Tensor.minimum_apply, Context.minimum_real with _, fun c =>
        (minimum_backward_apply x y δ c).trans <| by
          rcases (hxy c).lt_or_gt with h | h
          · rw [ite_eq_left h, ite_eq_left h]
          · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le)]
  /-- With its second input fixed, away from ties, `maximum` has its slope map as derivative in the
  first input, and its pullback to the first input is the adjoint of the derivative. -/
  | maximum_left_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
      Op.maximum (s := s) (x, y), fun c => if y c < x c then 1 else 0 :=
      fun c => (hasDerivAt_const_max_of_ne (hxy c).symm).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun z => max_comm z (y c))
      using Tensor.maximum_apply, Context.maximum_real with _, fun c =>
        (maximum_backward_apply x y δ c).trans <| by
          rcases (hxy c).lt_or_gt with h | h
          · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le)]
          · rw [ite_eq_left h, ite_eq_left h]
  /-- With its first input fixed, away from ties, `maximum` has its slope map as derivative in the
  second input, and its pullback to the second input is the adjoint of the derivative. -/
  | maximum_right_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
      Op.maximum (s := s) (x, y) at y, fun c => if x c < y c then 1 else 0 :=
      fun c => hasDerivAt_const_max_of_ne (hxy c)
      using Tensor.maximum_apply, Context.maximum_real with _, fun c => by
        show (Tensor.zipWith3 _ y x δ : Tensor ℝ s) c = _
        simp only [Tensor.zipWith3_apply]
        rcases (hxy c).lt_or_gt with h | h
        · rw [ite_eq_left h, ite_eq_left h, one_mul]
        · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le),
            zero_mul]
  /-- With its first input fixed, away from ties, `minimum` has its slope map as derivative in the
  second input, and its pullback to the second input is the adjoint of the derivative. -/
  | minimum_right_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
      Op.minimum (s := s) (x, y) at y, fun c => if y c < x c then 1 else 0 :=
      fun c => hasDerivAt_const_min_of_ne (hxy c)
      using Tensor.minimum_apply, Context.minimum_real with _, fun c => by
        show (Tensor.zipWith3 _ y x δ : Tensor ℝ s) c = _
        simp only [Tensor.zipWith3_apply]
        rcases (hxy c).lt_or_gt with h | h
        · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le),
            zero_mul]
        · rw [ite_eq_left h, ite_eq_left h, one_mul]

end TorchLean.Op
