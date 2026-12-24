/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise

/-!
# The fused multiply-add rules of `roundoff`

A finite fused multiply-add of configured values is within half an ulp of the exact `x y + z` and
has the mixed error of one rounding, with the finite result as the only premise. FloatLib proves
both for `ExecFloat.Binary.fma`. The examples state them for its selected kernel `ExecFloat.fma`,
for the reference `Configured.Spec.fma` and for an entry of the elementwise operator, in every IEEE
format, storage plan and code.
-/

namespace TorchLeanTest.Verification.RoundoffRules

open TorchLean FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toReal isFinite)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

example {x y z : Value} (hformat : format.isIEEE = true)
    (hfinite : isFinite (ExecFloat.fma x y z) = true) :
    |toReal (ExecFloat.fma x y z) - (toReal x * toReal y + toReal z)| ≤
      Model.halfUlpAt format (toReal x * toReal y + toReal z) :=
  ExecFloat.Binary.abs_toReal_fma_sub_le hfinite hformat

example {x y z : Value} (hformat : format.isIEEE = true)
    (hfinite : isFinite (ExecFloat.fma x y z) = true) :
    MixedError (toReal (ExecFloat.fma x y z)) (toReal x * toReal y + toReal z)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.fma_rounding hfinite hformat

example (x y z : Value) : Configured.Spec.fma x y z = ExecFloat.fma x y z :=
  Roundoff.configuredSpecFma_eq_fma x y z

example [Storage Value] {s : Shape} (x y z : Tensor Value s) (index : s.Coord)
    (hformat : format.isIEEE = true)
    (hfinite : isFinite (ExecFloat.fma (x.get index) (y.get index) (z.get index)) = true) :
    let output := (Tensor.zipWith3 FMA.fma x y z).get index
    let reference := toReal (x.get index) * toReal (y.get index) + toReal (z.get index)
    isFinite output = true ∧
      MixedError (toReal output) reference
        (Model.unitRoundoffAt format) (Model.underflowErrorAt format) := by
  have entry : (Tensor.zipWith3 FMA.fma x y z).get index =
      ExecFloat.Binary.fma (x.get index) (y.get index) (z.get index) := by
    simp [FMA.fma]
  dsimp only
  rw [entry]
  exact ⟨hfinite, ExecFloat.Binary.fma_rounding hfinite hformat⟩

end TorchLeanTest.Verification.RoundoffRules
