/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.Roundoff.Analysis.CrossEntropy

/-!
# The cross-entropy gradient at two rows of zero bfloat16 logits

For two rows of two zero bfloat16 logits, each labeled class zero, entry `(0, 0)` of the
mean-reduced cross-entropy gradient decodes to `-1 / 4` (`batch_two_zeros_bfloat16_eq`, by kernel
evaluation). It is finite and has no error against the exact gradient, in the form in which
`batch_gradient_mixedError` of `TorchLean.Verify.Roundoff.Analysis.CrossEntropy` bounds every
batch (`batch_two_zeros_bfloat16`).
-/

public section

namespace TorchLean.Roundoff.CrossEntropy
open TorchLean.Options.Words

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open Tensor

-- The section variables of `TorchLean.Verify.Roundoff.Analysis.CrossEntropy`. The statements
-- below use none of them, but the codec is a local instance while they elaborate, so they elaborate
-- to the same terms as in that module.
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

/-- For two rows of two zero bfloat16 logits, each labeled class zero, entry `(0, 0)` of the
mean-reduced cross-entropy gradient decodes to `(1 / 2 - 1) / 2 = -1 / 4`. The kernel evaluates
`Tensor.crossEntropyBackwardInput` at this input. -/
theorem batch_two_zeros_bfloat16_eq :
    let logits : Tensor BFloat16 [2, 2] := Tensor.stackLeading fun _ => Tensor.ofFn fun _ => 0
    let target : Tensor BFloat16 [2, 2] :=
      Tensor.stackLeading fun _ => Tensor.ofFn fun k => if k = 0 then 1 else 0
    ExecFloat.Binary.toRat?
        (Tensor.get2 (Tensor.crossEntropyBackwardInput Loss.CrossEntropy.InputKind.logits logits
          target ⟨1, by exact Nat.one_lt_succ_succ _⟩) 0 0) = some (-1 / 4) := by
  decide +kernel

/-- The entry of `batch_two_zeros_bfloat16_eq` is finite and has no error against the exact
gradient `-1 / 4`, in the form in which `batch_gradient_mixedError` bounds it. -/
theorem batch_two_zeros_bfloat16 :
    let logits : Tensor BFloat16 [2, 2] := Tensor.stackLeading fun _ => Tensor.ofFn fun _ => 0
    let target : Tensor BFloat16 [2, 2] :=
      Tensor.stackLeading fun _ => Tensor.ofFn fun k => if k = 0 then 1 else 0
    let entry := Tensor.get2 (Tensor.crossEntropyBackwardInput Loss.CrossEntropy.InputKind.logits
      logits target ⟨1, by exact Nat.one_lt_succ_succ _⟩) 0 0
    ExecFloat.Binary.isFinite entry = true ∧
      MixedError (ExecFloat.Binary.toReal entry) (-1 / 4) 0 0 := by
  intro logits target entry
  have decoded := ExecFloat.Binary.toReal_of_toRat?_eq_some batch_two_zeros_bfloat16_eq
  refine ⟨by decide +kernel, MixedError.of_eq ?_⟩
  norm_num only at decoded ⊢
  exact decoded

end TorchLean.Roundoff.CrossEntropy
