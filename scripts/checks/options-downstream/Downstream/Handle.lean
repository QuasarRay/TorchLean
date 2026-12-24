/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# A library module that exports

An `export` makes a name plain wherever its namespace is open or current, so a library module
exports no word, no value of an option type and none of FloatLib's formats: the options check
refuses each export of `Downstream.Handle`, and the word that `open Downstream.Handle` makes
ambiguous (`Downstream.Wrong.Opens`).
-/

@[expose] public section

namespace Downstream.Handle
export Downstream.Pace (brisk)
export Downstream.Words (gentle)
export FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary64)
end Downstream.Handle
