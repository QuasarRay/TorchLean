/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# A width read as the library's own value

`open Downstream.Width (single) in` makes `single` read the library's value `Width.single`, not
FloatLib's format: the options check asks for FloatLib's `binary32`, opened by name, also where the
setting is on the line of the `open`, whose own `single` names the value and reads none, and after a
character of two UTF-16 units.
-/

@[expose] public section

namespace Downstream.Wrong.Bare

open Downstream.Width (single) in
/-- A plan in binary32, with the width read as the library's value. -/
def narrow : Downstream.Plan := { width := single }

open Downstream.Width (single) in def sameLine : Downstream.Plan := { width := single }

open Downstream.Width (single) in
/-- A marked plan, with the width read as the library's value. -/
def marked : String × Downstream.Plan := ("😀", { width := single })

end Downstream.Wrong.Bare
