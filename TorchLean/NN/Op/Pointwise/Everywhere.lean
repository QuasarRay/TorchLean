/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic
public import TorchLean.NN.Op.Generate

/-!
# Derivative certificates of the pointwise operators without a domain condition

`exp`, `exp2`, `expm1`, `sin`, `cos`, `neg`, `square`, `sinh`, `cosh`, `sigmoid`, `tanh`, `silu`,
the tanh and the exact `gelu`, `asinh`, `atan`, `erf`, `scale` and `nanToNum` have their slope maps
as derivatives at every input, with a frozen coefficient or replacement value held fixed, and their
pullbacks are the adjoints of the derivatives (`pointwise_backward_eq_adjoint`). Each is registered
with `op_cert` at every shape. `pointwise_certs` (`TorchLean.NN.Op.Generate`) states each from its
operator, its slope and the scalar law of its derivative, one entry per certificate.
`TorchLean.NN.Op.Pointwise.Basic` lists all the certificates of the pointwise operators.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

pointwise_certs
  | exp_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.exp (s := s) x, fun c => Real.exp (x c) :=
      fun c => Real.hasDerivAt_exp (x c) using Tensor.exp
  | sin_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.sin (s := s) x, fun c => Real.cos (x c) :=
      fun c => Real.hasDerivAt_sin (x c) using Tensor.sin, Tensor.cos
  | cos_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.cos (s := s) x, fun c => -Real.sin (x c) :=
      fun c => Real.hasDerivAt_cos (x c) using Tensor.cos, Tensor.neg, Tensor.sin
  | neg_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.neg (s := s) x, fun _ => -1 :=
      fun c => hasDerivAt_neg (x c) using Tensor.neg
  | square_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.square (s := s) x, fun c => 2 * x c :=
      fun c => hasDerivAt_mul_self (x c) with _, Tensor.squareBackward_real x δ
  | sinh_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.sinh (s := s) x,
      fun c => MathFunctions.cosh (x c) := fun c => Real.hasDerivAt_sinh (x c) using Tensor.sinh
  | cosh_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.cosh (s := s) x,
      fun c => MathFunctions.sinh (x c) := fun c => Real.hasDerivAt_cosh (x c) using Tensor.cosh
  | sigmoid_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.sigmoid (s := s) x,
      fun c => TorchLean.Numeric.sigmoidDeriv (x c) := fun c => Context.hasDerivAt_sigmoid (x c)
      using Tensor.sigmoidBackward
  | tanh_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.tanh (s := s) x,
      fun c => TorchLean.Numeric.tanhDeriv (x c) := fun c => Activation.hasDerivAt_tanh (x c)
      using Tensor.tanhBackward
  | silu_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.silu (s := s) x,
      fun c => Activation.siluDeriv (x c) := fun c => Activation.hasDerivAt_silu (x c)
  /-- The tanh approximation of `gelu` has its slope map as derivative, and its pullback is the
  adjoint of the derivative. -/
  | gelu_tanh_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.gelu (s := s) .tanh x,
      fun c => Activation.geluTanhDeriv (x c) := fun c => Activation.hasDerivAt_geluTanh (x c)
      using Tensor.gelu, GELUApproximation.Formula.value, Tensor.geluBackward,
        GELUApproximation.Formula.pullback
  /-- The exact `gelu` has its slope map as derivative, and its pullback is the adjoint of the
  derivative. -/
  | gelu_none_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.gelu (s := s) .none x,
      fun c => (1 + TorchLean.erf (x c / √2)) / 2 + x c * Real.exp (-x c ^ 2 / 2) / √(2 * Real.pi)
      from by
    have hhalf : ((1 / 2 : ℚ) : ℝ) = 1 / 2 := by norm_num
    have hroot : √(1 / 2 : ℝ) = (√2)⁻¹ := by rw [one_div, Real.sqrt_inv]
    refine pointwise_backward_eq_adjoint _
        (fun _ z => z / 2 * (1 + TorchLean.erf (z / √2)))
      (fun c => (1 + TorchLean.erf (x c / √2)) / 2 + x c *
          Real.exp (-x c ^ 2 / 2) / √(2 * Real.pi))
      x δ _ (fun y c => ?_) (fun c => hasDerivAt_geluErf (x c)) (fun c => ?_)
    · show (Tensor.gelu y) c = _
      simp only [Tensor.gelu, Tensor.map_apply, GELUApproximation.Formula.value, Context.geluErf]
      show y c * ((1 / 2 : ℚ) : ℝ) * (1 + TorchLean.erf (y c * √((1 / 2 : ℚ) : ℝ))) =
        y c / 2 * (1 + TorchLean.erf (y c / √2))
      rw [hhalf, hroot, ← div_eq_mul_inv]
      ring
    · show (Tensor.geluBackward x δ) c = _
      simp only [Tensor.geluBackward, Tensor.zipWith_apply, GELUApproximation.Formula.pullback]
      show δ c *
          (((1 / 2 : ℚ) : ℝ) * (1 + TorchLean.erf (x c * √((1 / 2 : ℚ) : ℝ))) +
        x c * ((1 + 1) / √Real.pi * √((1 / 2 : ℚ) : ℝ) * ((1 / 2 : ℚ) : ℝ) *
          Real.exp (x c * x c * -((1 / 2 : ℚ) : ℝ)))) = _
      have h2 : (√2 : ℝ) ≠ 0 := by positivity
      have hpi : √Real.pi ≠ 0 := (Real.sqrt_pos.mpr Real.pi_pos).ne'
      rw [hhalf, show x c * √(1 / 2 : ℝ) = x c / √2 by rw [hroot, div_eq_mul_inv], hroot,
        show x c * x c * -(1 / 2 : ℝ) = -x c ^ 2 / 2 by ring,
        Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2) Real.pi]
      field_simp
      ring
  | asinh_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.asinh (s := s) x,
      fun c => (√(1 + x c ^ 2))⁻¹ := fun c => (Tensor.asinhBackward_real x δ c).1
      using Tensor.asinh with _, fun c => (Tensor.asinhBackward_real x δ c).2
  | erf_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.erf (s := s) x,
      fun c => 2 / √Real.pi * Real.exp (-x c ^ 2) := fun c => (Tensor.erfBackward_real x δ c).1
      using Tensor.erf with _, fun c => (Tensor.erfBackward_real x δ c).2
  | exp2_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.exp2 (s := s) x,
      fun c => (2 : ℝ) ^ x c * Real.log 2 :=
      fun c => (Real.hasStrictDerivAt_const_rpow (by norm_num) (x c)).hasDerivAt
      using Tensor.exp2_apply with _, fun c => by
        show (Tensor.exp2Backward x δ) c = _
        simp only [Tensor.exp2Backward, Tensor.zipWith_apply]
        show δ c * (2 : ℝ) ^ x c * Real.log (1 + 1) = _
        rw [one_add_one_eq_two]
        ring
  | expm1_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.expm1 (s := s) x, fun c => Real.exp (x c) :=
      fun c => (Real.hasDerivAt_exp (x c)).sub_const 1
      using Tensor.expm1_apply, Context.expm1_eq_exp_sub_one
  | atan_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.atan (s := s) x, fun c => (1 + x c ^ 2)⁻¹ :=
      fun c => Real.hasDerivAt_arctan' (x c) using Tensor.atan_apply with _, fun c => by
        show (Tensor.atanBackward x δ) c = _
        simp only [Tensor.atanBackward, Tensor.zipWith_apply]
        show (if x c * x c + 1 - (x c * x c + 1) == 0 then δ c / (x c * x c + 1)
          else δ c / x c / x c) = _
        rw [ite_eq_left (by simp)]
        ring
  /-- With its coefficient fixed, `scale` has its slope map as derivative, and its pullback is the
  adjoint of the derivative. -/
  | scale_backward_eq_adjoint (x δ : Tensor ℝ s) (coefficient : Tensor ℝ []) :
      Op.scale (s := s) (x, coefficient), fun _ => coefficient.item :=
      fun c => hasDerivAt_mul_const coefficient.item using Tensor.scale
  /-- With its replacement values fixed, `nanToNum` has its slope map as derivative, and its
  pullback is the adjoint of the derivative. -/
  | nanToNum_backward_eq_adjoint (x δ : Tensor ℝ s) (nan posinf neginf : Tensor ℝ []) :
      Op.nanToNum (s := s) (x, nan, posinf, neginf), fun _ => 1 := fun c => hasDerivAt_id' (x c)
      using Tensor.nanToNum_apply, Context.nanToNum_real with _, fun c => by
        show (Tensor.nanToNumBackward x δ) c = _
        simp [Tensor.nanToNumBackward]

end TorchLean.Op
