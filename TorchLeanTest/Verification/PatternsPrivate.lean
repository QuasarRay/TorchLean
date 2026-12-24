/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

meta import TorchLean.Tensor.Patterns

/-!
# A constructor with a default, declared with a private import of the pattern linter

A fixture of `TorchLeanTest.Verification.Patterns`. This module imports
`TorchLean.Tensor.Patterns` without `public`, so `linter.patternDefaults` runs here, but a module
that imports this one does not load it and does not run the linter on patterns of `Hidden.c`.
`TorchLean.Patterns.check` fails on its constructor.
-/

namespace TorchLeanTest.Verification.PatternsPrivate

/-- A constructor with a field that has a default, as `TorchLeanTest.Verification.Patterns.T.c`. -/
public inductive Hidden where
  | c (a : Nat) (o : Bool := false)

end TorchLeanTest.Verification.PatternsPrivate
