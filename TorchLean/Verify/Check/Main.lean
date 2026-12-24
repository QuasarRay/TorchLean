/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Command
public import TorchLean.Verify.Check.Run

/-!
# The checker executable

The `main` of `torchlean_check`: the command line `TorchLean.Check.run`. It lives here, apart
from that module, so that importing the command line brings no `main`.
-/

@[expose] public section

/-- `torchlean_check` entry point. An error is printed as `error: …` and gives exit status 1. -/
def main (args : List String) : IO UInt32 :=
  TorchLean.CLI.exitOnError do
    TorchLean.Check.run args
    pure 0
