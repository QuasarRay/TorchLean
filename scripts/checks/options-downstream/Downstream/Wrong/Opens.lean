/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Parts
public import Downstream.Handle
public import TorchLean.Verify.Reveal.Native

/-!
# Opens that make words ambiguous

In a file that opens `Downstream.Words`, a configuration file, three opens make a word ambiguous,
and the options check refuses each word: `open Gear` after `open TorchLean Downstream` opens
`Downstream.Gear`, whose function `Gear.tuned` has the name of the word `tuned`; `open
Downstream.Shade (gentle)` makes `Shade.gentle` plain under the name of the word `gentle`; and `open
Downstream.Tint hiding other` leaves `Tint.brisk` plain under the name of the word `brisk`. Each
open is read as Lean reads it: an open continued on its next line opens `Downstream.Dial` too, whose
`Dial.steady` has the name of the word `steady`; `renaming other → brisk` makes `Tint.other` plain
as `brisk`; `open Downstream.Lever (steady)` makes the protected `Lever.steady` plain; and `open
Downstream.Pace (brisk) in` opens a value of an option type by name beside the words, for one
command. `namespace Block.Inner` opens two blocks, so `end Inner` and `end Block` close those two
and the words stay open after them, where `open Downstream.Knob` makes `Knob.swift` plain under the
name of the word `swift`; and `open Downstream.Handle` makes `Pace.brisk` plain, which `Handle`
exports. `open Downstream.Faint` makes the private `Faint.gentle` of this file plain, and its
private `tuned` at the root is plain with no open. `open TorchLean.Reveal.Params (binary32)` opens
by name a value of an option type that is a definition and holds FloatLib's `binary32`. Last, an
open gives a word or one of FloatLib's formats a second name.
-/

@[expose] public section

open TorchLean Downstream
open Downstream.Words
open Gear
open Downstream.Shade (gentle)
open Downstream.Tint hiding other
open Downstream.Shade
  Downstream.Dial
open Downstream.Tint renaming other → brisk
open Downstream.Lever (steady)

open Downstream.Pace (brisk) in
/-- A number, where the words and the pace's `brisk` are open. -/
def marker : Nat := 0

namespace Block.Inner
end Inner
end Block

open Downstream.Knob (swift)
open Downstream.Handle

private def Downstream.Faint.gentle : Nat := 0
private def tuned : Nat := 0
open Downstream.Faint
open TorchLean.Reveal.Params (binary32)

open Downstream.Words renaming steady → calm
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat renaming binary32 → narrow
