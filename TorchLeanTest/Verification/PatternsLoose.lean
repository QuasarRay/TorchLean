/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

/-!
# A constructor with a default, declared without the pattern linter

A fixture of `TorchLeanTest.Verification.Patterns`. This module imports nothing of TorchLean, so
`linter.patternDefaults` does not run here or in a file that imports only this module, and
`TorchLean.Patterns.check` fails on its constructor.
-/

namespace TorchLeanTest.Verification.PatternsLoose

/-- A constructor with a field that has a default, as `TorchLeanTest.Verification.Patterns.T.c`. -/
public inductive Loose where
  | c (a : Nat) (o : Bool := false)

end TorchLeanTest.Verification.PatternsLoose
