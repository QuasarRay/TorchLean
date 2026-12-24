/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Parts

/-!
# A test that opens the words

A test is configuration code where it opens the words: its other opens there are read by the
clash rule, and `open Downstream.Dial` makes the word `steady` ambiguous with `Dial.steady`. And
its theorem, which writes the word `gentle`, is refused: proofs never use a word.
-/

@[expose] public section

namespace Downstream.Tests.Proof

open Downstream.Words
open Downstream.Dial

/-- A plan's pace is the one it is given. -/
theorem pace_gentle : ({ pace := gentle } : Downstream.Plan).pace = Downstream.Pace.gentle := rfl

end Downstream.Tests.Proof
