/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# A namespace that the check does not import

`Downstream.Beyond`, whose function has the name of the word `swift`, for the page of this folder.
-/

@[expose] public section

/-- Whether a trip of `days` days is swift. -/
def Downstream.Beyond.swift (days : Nat) : Bool := days < 2
