/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Elsewhere.Beyond
public import Downstream.Pace

/-!
# A page whose imports the check does not have

`Downstream.Check` does not import this folder, so `TorchLean.Options.checkPages` cannot see what
`open Downstream.Beyond` makes plain beside the words, and refuses the open.
-/

@[expose] public section

open Downstream.Words
open Downstream.Beyond
