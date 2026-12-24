/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# Proofs that use a word

Proofs never use a word: a theorem, a lemma or an example writes each value with its type's name.
The options check refuses these proofs of an example: a theorem that writes the word `brisk`, an
example that writes `steady`, a theorem indented in its namespace that writes `swift`, a theorem
after `open … in` on its line that writes `gentle`, an example after `set_option … in` that writes
`swift`, an example inside `#guard_msgs in` that writes `brisk`, and examples that write `steady`
and `gentle` after a notation of this file, which the check does not parse, in the statement and at
the end of a term that is whole without it.
-/

@[expose] public section

namespace Downstream.Wrong.Proof

open Downstream.Words

/-- A plan's pace is the one it is given. -/
theorem pace_brisk : ({ pace := brisk } : Downstream.Plan).pace = Downstream.Pace.brisk := rfl

example : ({ pace := steady } : Downstream.Plan).pace = Downstream.Pace.steady := rfl

namespace Inner
  /-- A plan's pace is the one it is given, at a swift pace. -/
  theorem pace_swift : ({ pace := swift } : Downstream.Plan).pace = Downstream.Pace.swift := rfl
end Inner

open Downstream.Words in theorem pace_gentle :
    ({ pace := gentle } : Downstream.Plan).pace = Downstream.Pace.gentle := rfl

set_option pp.universes true in example :
    ({ pace := swift } : Downstream.Plan).pace = Downstream.Pace.swift := rfl

#guard_msgs in
example : ({ pace := brisk } : Downstream.Plan).pace = Downstream.Pace.brisk := rfl

local infix:50 " ≋≋ " => Eq

example : Downstream.Pace.steady ≋≋
    steady := rfl

example : Prop := Downstream.Pace.gentle ≋≋ gentle

end Downstream.Wrong.Proof
