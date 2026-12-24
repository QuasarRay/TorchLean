/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# Plans written with dots

The spellings that the options check refuses, for the check of `Downstream.Check`: values with a
leading dot in a setting, as a positional argument and on the line after their function, values
written with their types' names, and a value that holds a format written with its type's name.
-/

@[expose] public section

open TorchLean Downstream
open Downstream.Words TorchLean.Options.Words

namespace Downstream.Wrong

/-- A pace written with a leading dot. -/
def dotted : Plan := { pace := .brisk }

/-- A pace and a device written with their types' names. -/
def named : Plan := { pace := Pace.gentle, device := Backend.Device.cuda }

/-- A width written with its type's name rather than FloatLib's format. -/
def wide : Plan := { width := Width.double }

/-- The steps of a pace. -/
def speed : Pace → Nat
  | .gentle => 1
  | .brisk => 2
  | .steady => 3
  | .swift => 4
  | .tuned n => n

/-- A pace given as a positional argument with a leading dot. -/
def positional : Nat := speed .brisk

/-- A pace with a leading dot on the line after the function it is given to. -/
def multiline : Nat :=
  speed
    .gentle

end Downstream.Wrong
