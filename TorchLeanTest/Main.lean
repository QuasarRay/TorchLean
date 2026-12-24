/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Suite

/-!
# The test executable

The `main` of `nn_tests_suite`. It lives here, apart from the suite, so that importing the suite
brings no `main`.
-/

@[expose] public section

/-- The `nn_tests_suite` executable: `TorchLeanTest.Suite.main`. -/
def main (args : List String) : IO Unit :=
  TorchLeanTest.Suite.main args
