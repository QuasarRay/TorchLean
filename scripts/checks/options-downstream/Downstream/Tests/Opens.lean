/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# A test that opens a value beside the words

A test is configuration code where it opens the words, and configuration code does not open an
option type's namespace or one of its values by name: `open Downstream.Pace (brisk)` beside
`open Downstream.Words` would make `brisk` read two ways, the word and the constructor.
-/

@[expose] public section

namespace Downstream.Tests.Opens

open Downstream.Words
open Downstream.Pace (brisk)

end Downstream.Tests.Opens
