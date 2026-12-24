/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

/-!
# Theorems for the injectivity names check to read from what a module exports

`TorchLeanTest.Verification.Injectivity` imports this module without `all` and runs
`TorchLean.Injectivity.check` on it. A module exports a public theorem as an axiom (unless it was
added with `forceExpose`), as it does these two, so the check reads them as the theorems they were
declared as: an iff named `_inj` and a `Function.Injective` statement named `_injective`. It does
not read the private theorem, which the module does not export, nor a definition named `_inj`,
which the module exports as an axiom too.
-/

public section

namespace TorchLeanTest.Verification.InjectivityExports

/-- Multiplying by five is injective on `Nat`, as an iff. -/
theorem quintuple_inj {a b : Nat} : 5 * a = 5 * b ↔ a = b := by omega

/-- Adding nine is injective on `Nat`. -/
theorem add_nine_injective : Function.Injective (· + 9 : Nat → Nat) :=
  fun _ _ h => Nat.add_right_cancel h

/-- A definition named as a theorem would be, which the check does not read. -/
def flag_inj : Bool := true

/-- Multiplying by six is injective on `Nat`, as an iff; private, so a module that imports this one
without `all` does not have it. -/
private theorem sextuple_inj {a b : Nat} : 6 * a = 6 * b ↔ a = b := by omega

end TorchLeanTest.Verification.InjectivityExports
