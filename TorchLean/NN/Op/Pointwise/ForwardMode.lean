/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic
public import TorchLean.NN.Op.Generate

/-!
# The forward-mode rules of the pointwise operators

At every input, the forward-mode rule `jvp?` of `relu`, `sigmoid`, `tanh`, `exp`, `square`, `log`,
`abs`, `reciprocal`, `sqrt` in both modes and `div` is adjoint to the pullback, registered as an
`algebraic` certificate (`relu_jvp_adjoint`, `sigmoid_jvp_adjoint`, `tanh_jvp_adjoint`,
`exp_jvp_adjoint`, `square_jvp_adjoint`, `log_jvp_adjoint`, `abs_jvp_adjoint`,
`reciprocal_jvp_adjoint`, `sqrt_jvp_adjoint`, `sqrt_clampNegative_jvp_adjoint`, `div_jvp_adjoint`).
`jvp_adjoints` (`TorchLean.NN.Op.Generate`) states each from its operator. The forward-mode rules
of one input apply the pullback's map to the tangent, which multiplies each entry by a slope, and
a map that multiplies the tangent and the cotangent by the same slopes is self-adjoint
(`dot_slope_comm`). From their slopes the command proves the rules of `relu`, `sigmoid`, `tanh`,
`exp`, `square`, `log`, `abs` and `reciprocal`; the two roots and `div` are proved by hand after
`from`. A tape node of these arms takes that rule as its JVP and needs a derivative certificate only
where it claims a derivative.
-/

@[expose] public section

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

section ForwardMode

open Tensor (dotProduct)

/-- A tangent map and a pullback that multiply the tangent and the cotangent entrywise by the same
slopes `d` are adjoint. -/
theorem dot_slope_comm (d : s.Coord → ℝ) (dx δ A B : Tensor ℝ s) (hA : ∀ c, A c = d c * dx c)
    (hB : ∀ c, B c = d c * δ c) : Tensor.dotProduct A δ = Tensor.dotProduct dx B := by
  simp only [Tensor.dotProduct, hA, hB]
  exact Finset.sum_congr rfl fun c _ => by ring

jvp_adjoints
  | relu_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.relu (s := s) x dx δ,
      fun c => Activation.reluDeriv (x c)
  | sigmoid_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.sigmoid (s := s) x dx δ,
      fun c => TorchLean.Numeric.sigmoidDeriv (x c) using Tensor.sigmoidBackward
  | tanh_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.tanh (s := s) x dx δ,
      fun c => TorchLean.Numeric.tanhDeriv (x c) using Tensor.tanhBackward
  | exp_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.exp (s := s) x dx δ, fun c => Real.exp (x c)
  | square_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.square (s := s) x dx δ, fun c => 2 * x c
      with Tensor.squareBackward_real x dx, Tensor.squareBackward_real x δ
  | log_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.log (s := s) x dx δ, fun c => (x c)⁻¹
  | abs_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.abs (s := s) x dx δ, fun c => Real.sign (x c)
      using Tensor.sign_apply, Context.sign_real
  | reciprocal_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.reciprocal (s := s) x dx δ,
      fun c => -((x c) ^ 2)⁻¹ using Tensor.neg
  /-- The forward-mode rule of `sqrt unclamped` is adjoint to its pullback, at every real
  input. -/
  | sqrt_jvp_adjoint (x dx δ : Tensor ℝ s) : Op.sqrt (s := s) .unclamped x dx δ from by
    intro rule
    show Tensor.dotProduct (Tensor.zipWith _ x dx) δ = Tensor.dotProduct dx (Tensor.zipWith _ x δ)
    simp only [Tensor.dotProduct, Tensor.zipWith_apply]
    refine Finset.sum_congr rfl fun c _ => ?_
    show dx c / (((2 : ℕ) : ℝ) * |√(x c)|) * δ c = dx c * (δ c / (((2 : ℕ) : ℝ) * |√(x c)|))
    ring
  /-- The forward-mode rule of `sqrt clampNegative` is adjoint to its pullback, at every real
  input. -/
  | sqrt_clampNegative_jvp_adjoint (x dx δ : Tensor ℝ s) :
      Op.sqrt (s := s) .clampNegative x dx δ from by
    intro rule
    show Tensor.dotProduct (Tensor.zipWith _ x dx) δ = Tensor.dotProduct dx (Tensor.zipWith _ x δ)
    simp only [Tensor.dotProduct, Tensor.zipWith_apply]
    refine Finset.sum_congr rfl fun c _ => ?_
    show (if x c > 0 then dx c / (((2 : ℕ) : ℝ) * √(x c)) else 0 * dx c) * δ c =
      dx c * (if x c > 0 then δ c / (((2 : ℕ) : ℝ) * √(x c)) else 0 * δ c)
    split_ifs <;> ring
  /-- The forward-mode rule of true division is adjoint to its pair of pullbacks, at every pair of
  real inputs. -/
  | div_jvp_adjoint (x y dx dy δ : Tensor ℝ s) : Op.div (s := s) .none (x, y) (dx, dy) δ from by
    intro rule
    show Tensor.dotProduct (dx / y - Tensor.mulDivSquare dy x (Tensor.full s 1) y) δ =
      Tensor.dotProduct dx (δ / y) +
        Tensor.dotProduct dy (Tensor.neg (Tensor.mulDivSquare δ x (Tensor.full s 1) y))
    simp only [Tensor.dotProduct, Tensor.div_def, Tensor.sub_def, Tensor.zipWith_apply,
      Tensor.mulDivSquare_apply, Tensor.full_apply, Tensor.neg, Tensor.map_apply,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [Context.mulDivSquare_real]
    ring

end ForwardMode

end TorchLean.Op
