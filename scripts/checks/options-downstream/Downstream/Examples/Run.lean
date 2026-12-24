/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace
public meta import Downstream.Pace
public meta import TorchLean.NN.Backend

/-!
# Plans as a user writes them

The library's words and TorchLean's, after `open Downstream.Words TorchLean.Options.Words`, and a
width by FloatLib's name of its format, opened by name.
-/

@[expose] public section

open TorchLean Downstream
open Downstream.Words TorchLean.Options.Words
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary64)

namespace Downstream.Examples

/-- A plan at a brisk pace on the GPU. -/
def fast : Plan := { pace := brisk, device := cuda }

/-- A plan in four steps. -/
def stepped : Plan := { pace := tuned 4 }

/-- A plan in binary64. -/
def wide : Plan := { width := binary64 }

example : wide.width = (binary64 : Width) := rfl

#guard fast.pace == brisk && fast.device == cuda

#guard stepped.pace == tuned 4

end Downstream.Examples
