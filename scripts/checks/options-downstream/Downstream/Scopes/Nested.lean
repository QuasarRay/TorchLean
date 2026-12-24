/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Parts

/-!
# Opens for one command, one inside another

At the root, `open Downstream in`, `open Words in` and `open Knob in` open `Downstream`, then
`Downstream.Words` and `Downstream.Knob` read under it, for the command after them, as Lean reads
them: there `Knob.swift` is plain beside the word `swift`, which the options check refuses.
-/

@[expose] public section

open Downstream in
open Words in
open Knob in
/-- A number, where the knob's names and the words are open. -/
def nestedOpens : Nat := 0
