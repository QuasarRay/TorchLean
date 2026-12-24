/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Softmax.Correctness
public import TorchLean.Verify.Roundoff.Analysis

/-!
# The log-softmax gradient at the binary32 logits `[0, -20]`

At the binary32 logits `[0, -20]` and the upstream gradient `[1, 0]`, entry `0` of the log-softmax
VJP is `9282611 / 2 ^ 52`, and the conventional `seed 0 - exp (y 0) * sum seed` rounds it to zero
(`log_softmax_gradient_binary32`, by kernel evaluation). Over the reals the entry is
`exp (-20) / (1 + exp (-20))` (`logSoftmaxBackward_real_gradient`). The binary32 entry is within
`10^-16` and within a relative `10^-7` of it, and positive (`logSoftmaxBackward_accuracy_binary32`).
The bounds of the log-softmax VJP at every shape and axis are the coverage theorems
`TorchLean.Roundoff.Tensor.logSoftmaxBackward.value_mixedError` and its companions.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange
open Model.Transcendentals FloatLib.Numerics

/-- At the binary32 logits `[0, -20]` and the upstream gradient `[1, 0]`, entry `0` of the
log-softmax VJP is `9282611 / 2 ^ 52`, and the conventional `seed 0 - exp (y 0) * sum seed` rounds
it to zero. Kernel evaluation of both computations proves the two values. -/
theorem log_softmax_gradient_binary32 :
    let input : Tensor Binary32 [2] := Tensor.ofFn fun i => if i = 0 then 0 else -20
    let seed : Tensor Binary32 [2] := Tensor.ofFn fun i => if i = 0 then 1 else 0
    let y := Tensor.logSoftmax input ⟨0, Nat.one_pos⟩
    ExecFloat.Binary.toRat?
        ((Tensor.logSoftmaxBackward y seed ⟨0, Nat.one_pos⟩).getScalar 0) =
      some (9282611 / 2 ^ 52) ∧
    ExecFloat.Binary.toRat?
        (seed.getScalar 0 - MathFunctions.exp (y.getScalar 0) * Tensor.sum seed) = some 0 := by
  decide +kernel

/-- `Real.exp (-20)` lies between `206115361 / 10 ^ 17` and `206115366 / 10 ^ 17`, by FloatLib's
degree-ten enclosure. Only the two rational endpoint comparisons are evaluated, and the exponential
stays a real. -/
private theorem exp_neg_twenty_bounds :
    (206115361 / 10 ^ 17 : ℝ) ≤ Real.exp (-20) ∧
      Real.exp (-20) ≤ (206115366 / 10 ^ 17 : ℝ) := by
  have enclosed := Enclosure.contains_exp (-20 : Rat) 10
  have lower : (206115361 / 10 ^ 17 : Rat) ≤ (Enclosure.exp (-20) 10).lo := by
    decide +kernel
  have upper : (Enclosure.exp (-20) 10).hi ≤ (206115366 / 10 ^ 17 : Rat) := by
    decide +kernel
  have lowerReal : (206115361 / 10 ^ 17 : ℝ) ≤
      ((Enclosure.exp (-20) 10).lo : ℝ) := by
    simpa only [Rat.cast_div, Rat.cast_pow, Rat.cast_ofNat] using
      (Rat.cast_le (K := ℝ)).mpr lower
  have upperReal : ((Enclosure.exp (-20) 10).hi : ℝ) ≤
      (206115366 / 10 ^ 17 : ℝ) := by
    simpa only [Rat.cast_div, Rat.cast_pow, Rat.cast_ofNat] using
      (Rat.cast_le (K := ℝ)).mpr upper
  norm_num only [Rat.cast_neg, Rat.cast_ofNat] at enclosed
  exact ⟨lowerReal.trans enclosed.1, enclosed.2.trans upperReal⟩

/-- Over the reals, entry `0` of the log-softmax VJP at the logits `[0, -20]` and the upstream
gradient `[1, 0]` is `exp (-20) / (1 + exp (-20))`. The proof reads the coordinate formula of the
VJP (`Vec.logSoftmaxBackward_apply`). -/
theorem logSoftmaxBackward_real_gradient :
    let input : Tensor ℝ [2] := Tensor.ofFn fun i => if i = 0 then 0 else -20
    let seed : Tensor ℝ [2] := Tensor.ofFn fun i => if i = 0 then 1 else 0
    (Tensor.logSoftmaxBackward (Tensor.logSoftmax input ⟨0, Nat.one_pos⟩) seed
      ⟨0, Nat.one_pos⟩).getScalar 0 =
      Real.exp (-20) / (1 + Real.exp (-20)) := by
  intro input seed
  have connected := congrArg (fun value : Vec 2 => value 0)
    (Tensor.vectorToVec_logSoftmaxBackward input seed)
  have coordinate : (Tensor.logSoftmaxBackward (Tensor.logSoftmax input ⟨0, Nat.one_pos⟩) seed
      ⟨0, Nat.one_pos⟩).getScalar 0 =
      1 - 1 / (1 + Real.exp (-20)) := by
    simpa [Vec.logSoftmaxBackward_apply, Vec.softmax_apply, Vec.sumExp, Fin.sum_univ_two,
      input, seed] using connected
  rw [coordinate]
  have denominator : (1 + Real.exp (-20)) ≠ 0 := by positivity
  field_simp
  ring

/-- Entry `0` of the binary32 log-softmax VJP at the logits `[0, -20]` and the upstream gradient
`[1, 0]` is within `10^-16` and within a relative `10^-7` of the real gradient
`exp (-20) / (1 + exp (-20))` (`logSoftmaxBackward_real_gradient`), and it is positive. The zero
that the conventional subtraction gives meets none of the three, though it is within `10^-7` of the
real gradient. -/
theorem logSoftmaxBackward_accuracy_binary32 :
    let input : Tensor Binary32 [2] := Tensor.ofFn fun i => if i = 0 then 0 else -20
    let seed : Tensor Binary32 [2] := Tensor.ofFn fun i => if i = 0 then 1 else 0
    let actual := ExecFloat.Binary.toReal
      ((Tensor.logSoftmaxBackward (Tensor.logSoftmax input ⟨0, Nat.one_pos⟩) seed
        ⟨0, Nat.one_pos⟩).getScalar 0)
    let reference := Real.exp (-20) / (1 + Real.exp (-20))
    |actual - reference| ≤ (1 / 10 ^ 16 : ℝ) ∧
      |actual - reference| ≤ (1 / 10 ^ 7 : ℝ) * |reference| ∧ 0 < actual := by
  intro input seed actual reference
  have encoded : ExecFloat.Binary.toRat?
      ((Tensor.logSoftmaxBackward (Tensor.logSoftmax input ⟨0, Nat.one_pos⟩) seed
        ⟨0, Nat.one_pos⟩).getScalar 0) =
      some (9282611 / 2 ^ 52) :=
    log_softmax_gradient_binary32.1
  have observed : actual = (9282611 / 2 ^ 52 : ℝ) := by
    have decoded := ExecFloat.Binary.toReal_of_toRat?_eq_some encoded
    norm_num only at decoded ⊢
    exact decoded
  have exponential := exp_neg_twenty_bounds
  have denominator : 0 < 1 + Real.exp (-20) := by positivity
  have referenceBounds :
      (206115361 / 10 ^ 17 : ℝ) / (1 + 206115361 / 10 ^ 17) ≤ reference ∧
        reference ≤ (206115366 / 10 ^ 17 : ℝ) / (1 + 206115366 / 10 ^ 17) := by
    constructor
    · apply (div_le_div_iff₀ (by norm_num) denominator).mpr
      nlinarith [exponential.1]
    · apply (div_le_div_iff₀ denominator (by norm_num)).mpr
      nlinarith [exponential.2]
  have lowerReference : (1 / 10 ^ 9 : ℝ) < reference := by
    exact lt_of_lt_of_le (by norm_num) referenceBounds.1
  have absoluteError : |actual - reference| ≤ (1 / 10 ^ 16 : ℝ) := by
    rw [observed]
    apply abs_le.mpr
    constructor
    · have upper := referenceBounds.2.trans
        (show (206115366 / 10 ^ 17 : ℝ) / (1 + 206115366 / 10 ^ 17) ≤
          (9282611 / 2 ^ 52 : ℝ) + 1 / 10 ^ 16 by norm_num)
      linarith
    · have lower :=
        (show (9282611 / 2 ^ 52 : ℝ) - 1 / 10 ^ 16 ≤
          (206115361 / 10 ^ 17 : ℝ) / (1 + 206115361 / 10 ^ 17) by norm_num).trans
          referenceBounds.1
      linarith
  have referencePositive : 0 < reference := lt_trans (by norm_num) lowerReference
  refine ⟨absoluteError, ?_, ?_⟩
  · rw [abs_of_pos referencePositive]
    exact absoluteError.trans (by linarith)
  · exact positive_of_error_lt absoluteError (by linarith)

end TorchLean.Roundoff
