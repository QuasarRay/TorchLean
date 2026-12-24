/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Conformance
public import TorchLean.Verify.Witness
-- The kernel unfolds only the definitions whose bodies the module imports, and the run checks
-- reach core definitions whose modules do not expose their bodies: `Nat.fold`,
-- `Std.Legacy.Range.forIn'`, and `Array.all` and `Array.zip`, which the comparison of witnessed
-- outputs within some steps runs.
import all Init.Data.Array.Basic
import all Init.Data.Nat.Fold
import all Init.Data.Range.Basic

/-!
# The order and trace cases of the conformance kit, in the kernel

`TorchLean.Conformance.order` and `TorchLean.Conformance.traced` are runs written as Lean terms.
The first is a binary32 sum whose program says left fold and whose claimed output is the pairwise
sum, with the pairwise order witnessed under the covering orders. The second is an `exp` and then a
sum, with the `exp` outputs one step up witnessed and one step allowed at the `exp` step. The
compiled checker certifies their documents (`torchlean_check --kit`). Here `decide +kernel`
evaluates the same run check (`Conformance.Claim.check`, `Witness.check`) in Lean's kernel, and
`certified` gives the statement that the claimed outputs are outputs the program allows on its
arguments (`Certified`, `Witness.Certified`). The kernel is the only trusted checker: no compiled
code and no `native_decide`, and no JSON is read. The library states the cases without these proofs,
so no build of the checker or of the default targets waits for them.
-/

@[expose] public section

namespace TorchLeanTest.Verification.Kernel

open TorchLean

/-- The claimed outputs of the run `c` are outputs its program allows on its arguments under its
choices (`Witness.Certified`). -/
def Certified (c : Conformance.Claim) : Prop :=
  Witness.Certified c.choices c.program c.payload c.bitwise c.arguments c.outputs

/-- **A run whose check passes is certified** (`Witness.certificate`, sound by
`Witness.check_sound`), whatever produced its outputs and witness. -/
theorem certified {c : Conformance.Claim} (h : c.check.isOk = true) : Certified c :=
  (Witness.certificate c.choices c.program c.payload c.bitwise).sound c.arguments c.outputs
    c.witness h

/-- **The order case, in the kernel**: the pairwise sum of the binary32 entries
`1, 2^24, 1, -2^24, 1, 1, 1, 1` is an output the program that sums them by the left fold allows
under the covering orders. -/
theorem order : Certified Conformance.order :=
  certified (by decide +kernel)

/-- **The trace case, in the kernel**: `2` one step up is an output the program `exp`, then a sum by
the left fold, allows on `[0, 0]` with one step at the `exp` step. -/
theorem traced : Certified Conformance.traced :=
  certified (by decide +kernel)

end TorchLeanTest.Verification.Kernel
