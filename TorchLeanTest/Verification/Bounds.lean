/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Activation.Lines
public import TorchLean.Verify.Floats.IEEE754.TwoSum

/-!
# Instances of the bounds of activations and of TwoSum

The premises of the tangent lines of an S-shaped function
(`TorchLean.Verify.CROWN.Activation.Lines`) and of the exactness of TwoSum
(`TorchLean.Verify.Floats.IEEE754.TwoSum`) hold where they are used: at the sigmoid and the
hyperbolic tangent, and at every two finite binary32 values.
-/

@[expose] public section

namespace TorchLeanTest.Verification.Bounds

open TorchLean TorchLean.IEEE754
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Floats.ExecFloat.Binary (isFinite toReal)

/-- The tangent at `1`, moved up to the graph at `-3`, is above the sigmoid from `-3` on. -/
example {y : ℝ} (hy : -3 ≤ y) :
    Real.sigmoid y ≤ deriv Real.sigmoid 1 * y +
      max (Real.sigmoid (-3) - deriv Real.sigmoid 1 * (-3))
        (Real.sigmoid 1 - deriv Real.sigmoid 1 * 1) :=
  CROWN.sigmoid_shape.le_line (by norm_num) (by norm_num) hy

/-- The tangent at `-1`, moved down to the graph at `2`, is below the hyperbolic tangent up to
`2`. -/
example {y : ℝ} (hy : y ≤ 2) :
    deriv Real.tanh (-1) * y + min (Real.tanh 2 - deriv Real.tanh (-1) * 2)
      (Real.tanh (-1) - deriv Real.tanh (-1) * (-1)) ≤ Real.tanh y :=
  CROWN.tanh_shape.line_le (by norm_num) (by norm_num) hy

/-- TwoSum returns the rounding error of the sum of any two finite binary32 values. -/
example {a b : IR.Binary.Scalar .binary32} (ha : isFinite a = true) (hb : isFinite b = true) :
    let s := Model.roundAt .binary32 (toReal a + toReal b)
    let z := Model.roundAt .binary32 (s - toReal a)
    Model.roundAt .binary32 (Model.roundAt .binary32 (toReal a - Model.roundAt .binary32 (s - z)) +
      Model.roundAt .binary32 (toReal b - z)) = toReal a + toReal b - s :=
  twoSum_exact (by rw [unit_binary32]; norm_num) (representable ha) (representable hb)

end TorchLeanTest.Verification.Bounds
