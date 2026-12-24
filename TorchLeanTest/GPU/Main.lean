/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLeanTest.GPU.Checks

/-!
# The GPU checks executable

The `main` of `gpu_checks`: the checks of `TorchLeanTest.GPU.Checks`. It lives here, apart from the
checks, so that importing them brings no `main`.
-/

@[expose] public section

/-- The `gpu_checks` executable: `TorchLeanTest.GPU.Checks.main`. -/
def main (args : List String) : IO Unit :=
  TorchLeanTest.GPU.Checks.main args
