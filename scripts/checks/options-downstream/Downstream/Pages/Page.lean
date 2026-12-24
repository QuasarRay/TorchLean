/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Parts

/-!
# A page, checked with its own imports

`TorchLean.Options.checkPages` reads a package's pages in the environment that imports them: here
`open Downstream.Knob` beside the words makes the word `swift` ambiguous with `Knob.swift`, and the
example writes the word `gentle` in a proof. A page opens no option type either, whole or a value of
it by name, gives a word or a format no second name, by a renaming or an export, and declares
nothing in the words namespace.
-/

@[expose] public section

namespace Downstream.Pages.Page

open Downstream.Words
open Downstream.Knob

example : ({ pace := gentle } : Downstream.Plan).pace = Downstream.Pace.gentle := rfl

section
open Downstream.Pace
end

section
open Downstream.Pace (brisk)
end

section
open Downstream.Words renaming steady → calm
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat renaming binary32 → narrow
end

namespace Shared
export Downstream.Pace (tuned)
end Shared

end Downstream.Pages.Page

/-- A pace declared in the words namespace, where the word is plain. -/
def Downstream.Words.Page.pace : Downstream.Pace := brisk
