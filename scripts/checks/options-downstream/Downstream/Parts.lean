/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# Functions named like the library's words

Namespaces whose functions have the names of the words `tuned`, `gentle`, `brisk`, `steady` and
`swift`, for the opens of `Downstream.Wrong.Opens`, `Downstream.Examples.Opens`,
`Downstream.Tests.Proof`, `Downstream.Scopes.Nested`, `Downstream.Pages.Page` and the Markdown of
`Downstream/Wrong`: configuration code that opens one
of them where the words are open makes the word ambiguous, unless the open leaves that name out.
`Lever.steady` is protected, so only an open that names it (`open Downstream.Lever (steady)`)
makes it plain. The namespaces are no types, so a leading dot in text (`.brisk`) still reads only
a word.
-/

@[expose] public section

namespace Downstream

/-- The steps of a gear with `teeth` teeth. -/
def Gear.tuned (teeth : Nat) : Nat := teeth

/-- The depth of a shade. -/
def Shade.depth (level : Nat) : Nat := level + 1

/-- Whether a shade of depth `depth` is light. -/
def Shade.gentle (depth : Nat) : Bool := depth < 2

/-- Whether a tint of strength `strength` is strong. -/
def Tint.brisk (strength : Nat) : Bool := 2 ≤ strength

/-- A tint's strength, doubled. -/
def Tint.other (strength : Nat) : Nat := 2 * strength

/-- Whether a dial at `position` stays where it is. -/
def Dial.steady (position : Nat) : Bool := position == 0

/-- Whether a knob of `turns` turns turns fast. -/
def Knob.swift (turns : Nat) : Bool := 2 ≤ turns

/-- Whether a lever at `position` stays where it is. -/
protected def Lever.steady (position : Nat) : Bool := position == 0

end Downstream
