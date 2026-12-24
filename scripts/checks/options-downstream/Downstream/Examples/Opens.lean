/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Parts

/-!
# Opens that leave the words plain

A configuration file whose opens leave out every name of a word: `open Downstream.Shade (depth)`
makes only `Shade.depth` plain, not `Shade.gentle`; `open Downstream.Tint hiding brisk` leaves out
`Tint.brisk`; and `open Downstream.Gear`, whose `Gear.tuned` has the name of the word `tuned`, is in
a section where the words are not open. An open of some words leaves the others out: `open
Downstream.Words (brisk)` beside `open Downstream.Gear (tuned)`, and `open Downstream.Words hiding
tuned` beside the same, make no word ambiguous, and where only `brisk` is open, `Pace.gentle` keeps
its type's name. And `open Downstream.Words in` on the line of its command opens the words for that
command only, so a later `open Downstream.Gear` of the same section is not read beside them, and so
does one indented in its section. An open continued on its next line, `open Downstream.Shade` and
then `(depth)`, opens only `Shade.depth`. Two `open … in`s of one line whose terms stand beside each
other never open their names together, and `end Closed.Inner` closes two blocks, the words' with
them. And a value keeps its type's name where its word is not plain: in a command that binds the
word's name, by a variable or by a function after `where`, after a `variable` of its name, and in a
declaration `Demo.plan`, whose own namespace has a `Demo.gentle`. So no word is ambiguous here.
-/

@[expose] public section

namespace Downstream.Examples.Opens

section
open Downstream Downstream.Words
open Downstream.Shade (depth)
open Downstream.Tint hiding brisk

/-- A plan at a brisk pace. -/
def quick : Plan := { pace := brisk }

/-- The depth of a shade, read through the open. -/
def shadeDepth (level : Nat) : Nat := depth level

/-- A tint's doubled strength, read through the open. -/
def doubled (strength : Nat) : Nat := other strength

end

section
open Downstream.Gear

/-- The steps of a gear, read through the open, where the words are not open. -/
def steps (teeth : Nat) : Nat := tuned teeth

end

section
open Downstream
open Downstream.Words (brisk)
open Downstream.Gear (tuned)

/-- A plan at a brisk pace, through the one word that the open names. -/
def briskPlan : Plan := { pace := brisk }

/-- A plan at a gentle pace: its word is not open here, so the value has its type's name. -/
def gentlePlan : Plan := { pace := Pace.gentle }

/-- The steps of a gear, read through the open of its one name. -/
def gearTeeth (teeth : Nat) : Nat := tuned teeth
end

section
open Downstream
open Downstream.Words hiding tuned
open Downstream.Gear (tuned)

/-- A plan at a steady pace, where every word but `tuned` is open. -/
def steadyPlan : Plan := { pace := steady }

/-- The steps of a gear, where the word `tuned` is hidden. -/
def gearSteps (teeth : Nat) : Nat := tuned teeth
end

section
open Downstream
-- the words are open for the command on this line only, and the gear's names after it
open Downstream.Words in def swiftPlan : Plan := { pace := swift }
open Downstream.Gear

/-- The steps of a gear, read through the open, after the command that the words were open for. -/
def gearTurns (teeth : Nat) : Nat := tuned teeth
end

section
open Downstream
open Downstream.Words
open Downstream.Shade
  (depth)
/-- A plan at a gentle pace, beside the open of a shade's depth. -/
def calmPlan : Plan := { pace := gentle }
/-- The depth of a shade at level two, read through the open continued on its next line. -/
def twoDeep : Nat := depth 2
end

section
  open Downstream
  -- the words are open for the indented command on this line only
  open Downstream.Words in def briskRun : Plan := { pace := brisk }
  open Downstream.Gear
  /-- The steps of a gear, after the indented command that the words were open for. -/
  def gearRun (teeth : Nat) : Nat := tuned teeth
end

/-- The turns of a slow and of a fast knob, each term with its own open. -/
def turnsApart : Downstream.Pace × Bool :=
  ((open Downstream.Words in gentle), (open Downstream.Knob in swift 3))

namespace Closed
open Downstream.Words
namespace Inner
end Closed.Inner

section
open Downstream.Knob
/-- Whether a knob turns fast, after the block where the words were open. -/
def turnsFast (turns : Nat) : Bool := swift turns
end

section
open Downstream Downstream.Words

/-- A plan at a gentle pace, beside a number named like the word. -/
def grouped (gentle spare : Nat) : Nat × Plan := (gentle + spare, { pace := Pace.gentle })

/-- A plan at a brisk pace, in a command that binds the word's name elsewhere. -/
def paired : Nat × Plan := ((let brisk := 1; brisk), { pace := Pace.brisk })

/-- Plans at a brisk pace, in a command that binds the word's name in an argument after `|>.`. -/
def listed : List (Nat × Plan) := [1, 2] |>.map fun brisk => (brisk, { pace := Pace.brisk })

/-- A plan at a swift pace, beside a function after `where` named like the word. -/
def ranged : Nat × Plan := (swift 2, { pace := Pace.swift })
where
  /-- A doubled number. -/
  swift (n : Nat) : Nat := n + n

/-- A number that the namespace of the next plan has. -/
def Demo.gentle : Nat := 0

/-- A plan at a gentle pace, where the plain name is the number. -/
def Demo.plan : Nat × Plan := (gentle, { pace := Pace.gentle })

variable (steady : Nat)

/-- A plan at a steady pace, beside a variable named like the word. -/
def varied : Nat × Plan := (steady, { pace := Pace.steady })
end

end Downstream.Examples.Opens
