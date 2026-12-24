/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.Roundoff.Analysis
public import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise
import TorchLean.Verify.Roundoff.Grid

/-!
# Operators with an exact result

The rounding bounds of the operators are the coverage theorems
`TorchLean.Roundoff.<declaration>.<route>_<kind>`. Two results are exact at inputs where those
theorems only bound an error. A finite nonzero tensor divided by itself is exactly one, also at a
subnormal entry whose reciprocal overflows (`div_self_exact`). `expm1` of a finite input below the
unit roundoff in magnitude returns that input (`expm1_exact`).
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange
open Model.Transcendentals FloatLib.Numerics

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- In an IEEE format a tensor divided by itself is finite and exactly one at each finite nonzero
entry. The quotient is rounded once and every format represents one, so nothing is assumed of a
reciprocal: at the binary32 subnormal `2^-140` the quotient is one, where the reciprocal `2^140`
overflows. With the seed equal to the denominator this is the numerator pullback of
`TorchLean.Op.div`. -/
theorem div_self_exact {shape : Shape} (x : Tensor Value shape) (i : shape.Coord)
    (hformat : format.isIEEE = true) (hx : ExecFloat.Binary.isFinite (x i) = true)
    (hzero : ExecFloat.Binary.toReal (x i) ≠ 0) :
    ExecFloat.Binary.isFinite ((x / x) i) = true ∧ ExecFloat.Binary.toReal ((x / x) i) = 1 := by
  have hz : ExecFloat.Binary.isZero (x i) = false := by
    cases h : ExecFloat.Binary.isZero (x i)
    · rfl
    · exact absurd ((ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hx).mp h) hzero
  have hbound : |ExecFloat.Binary.toReal (x i) / ExecFloat.Binary.toReal (x i)| ≤
      Model.toReal (Model.posMaxFinite format) := by
    rw [div_self hzero, abs_one]
    exact Model.one_le_toReal_posMaxFinite format
  rw [Tensor.div_apply]
  unfold ExecFloat.Binary.toReal ExecFloat.Binary.isFinite ExecFloat.Binary.isZero at *
  rw [ExecFloat.Binary.toModel_hDiv]
  refine ⟨Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hformat hx hx hz hbound, ?_⟩
  rw [Model.toReal_div_eq_roundAt_of_abs_div_le_posMaxFinite _ _ hformat hx hx hz hbound,
    div_self hzero, Model.roundAt_one]

/-- On an IEEE descriptor `expm1` returns its input below the unit roundoff `u`: at a finite `x`
with `|x| < u` its result is finite and decodes to `x`, the rounding of `exp x - 1`
(`Grid.roundAt_expm1`), which is within half an ulp of `exp x - 1` and differs from it unless
`x = 0`. This covers the binary32 input `-2^-25`, where `exp x` rounds to one and the
subtraction of one then returns zero. -/
theorem expm1_exact (x : Value) (hformat : format.isIEEE = true)
    (hx : ExecFloat.Binary.isFinite x = true)
    (hsmall : |ExecFloat.Binary.toReal x| < Model.unitRoundoffAt format) :
    ExecFloat.Binary.isFinite (Context.expm1 x) = true ∧
      ExecFloat.Binary.toReal (Context.expm1 x) = ExecFloat.Binary.toReal x ∧
      |ExecFloat.Binary.toReal (Context.expm1 x) - (Real.exp (ExecFloat.Binary.toReal x) - 1)| ≤
        Model.halfUlpAt format (Real.exp (ExecFloat.Binary.toReal x) - 1) := by
  have hbound (hrange : Real.exp (ExecFloat.Binary.toReal x) - 1 <
      Certified.overflowThreshold format) :
      |ExecFloat.Binary.toReal (Context.expm1 x) - (Real.exp (ExecFloat.Binary.toReal x) - 1)| ≤
        Model.halfUlpAt format (Real.exp (ExecFloat.Binary.toReal x) - 1) := by
    clear hsmall
    roundoff
  have hu := Grid.unitRoundoff_le (fmt := format)
  have hexp := Real.abs_exp_sub_one_le (x := ExecFloat.Binary.toReal x) (by linarith)
  have hrange : Real.exp (ExecFloat.Binary.toReal x) - 1 < Certified.overflowThreshold format := by
    linarith [le_abs_self (Real.exp (ExecFloat.Binary.toReal x) - 1),
      CorrectlyRounded.one_lt_overflowThreshold hformat]
  refine ⟨?_, ?_, hbound hrange⟩ <;> rw [ConfiguredBinary.expm1_of_isIEEE hformat]
  · exact ExecFloat.Binary.CorrectlyRounded.isFinite_expm1 hx hrange hformat
  · exact (ExecFloat.Binary.CorrectlyRounded.toReal_expm1_eq_roundAt hx hrange hformat).trans
      (Grid.roundAt_expm1 (Model.toReal_genericFormat_of_isFinite _ hx) hsmall)

end TorchLean.Roundoff
