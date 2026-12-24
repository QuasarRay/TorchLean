/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

/-!
# Theorems for the injectivity names check to read from an imported module

`TorchLeanTest.Verification.Injectivity` imports this module with `import all` and runs
`TorchLean.Injectivity.check` on it, so that the check reads the theorems of an imported module, as
the lint reads the libraries: an iff named `_inj`, a `Function.Injective` statement named
`_injective`, a negation named `not_..._injective`, and a private iff named `_inj`, which the check
reads because the import has the module's private constants. Each is named as Mathlib names it.
-/

public section

namespace TorchLeanTest.Verification.InjectivityNames

/-- Tripling is injective on `Nat`, as an iff. -/
theorem triple_inj {a b : Nat} : 3 * a = 3 * b ↔ a = b := by omega

/-- Adding seven is injective on `Nat`. -/
theorem add_seven_injective : Function.Injective (· + 7 : Nat → Nat) :=
  fun _ _ h => Nat.add_right_cancel h

/-- A constant function on `Nat` is not injective. -/
theorem not_const_injective : ¬Function.Injective (fun _ : Nat => 0) :=
  fun h => Nat.zero_ne_one (@h 0 1 rfl)

/-- Quadrupling is injective on `Nat`, as an iff; private, so a module reads it only through
`import all`. -/
private theorem quadruple_inj {a b : Nat} : 4 * a = 4 * b ↔ a = b := by omega

end TorchLeanTest.Verification.InjectivityNames
