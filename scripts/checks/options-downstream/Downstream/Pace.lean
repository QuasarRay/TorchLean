/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Words
public import TorchLean.NN.Backend.Profile
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog

/-!
# An option type of the library, with its table

`Downstream.Pace` and its table: the words of the library coerce to its values, `brisk` to
`Pace.brisk` and `tuned 4` to `Pace.tuned 4`. `Downstream.Width` holds one of FloatLib's formats in
each value, so its table's rows read FloatLib's formats, `binary32` and `binary64`, and its values
have no words. A plan also takes one of TorchLean's option types, a device.
-/

@[expose] public section

namespace Downstream

/-- How fast a plan goes. -/
inductive Pace where
  /-- Slowly. -/
  | gentle
  /-- Quickly. -/
  | brisk
  /-- At an even pace. -/
  | steady
  /-- As fast as it can. -/
  | swift
  /-- In a given number of steps. -/
  | tuned (steps : Nat)
  deriving DecidableEq, Repr

/-- The format a plan computes in. -/
inductive Width where
  /-- Binary32. -/
  | single
  /-- Binary64. -/
  | double
  deriving DecidableEq, Repr

/-- A plan, at a gentle pace on the CPU in binary32 unless set. -/
structure Plan where
  /-- The pace. -/
  pace : Pace := .gentle
  /-- The device. -/
  device : TorchLean.Backend.Device := .cpu
  /-- The format. -/
  width : Width := .single

end Downstream

plain_options Downstream.Pace

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat) in
/-- A width is written as FloatLib's name of its format. -/
plain_options Downstream.Width where
  | FloatFormat.binary32 => .single
  | FloatFormat.binary64 => .double
