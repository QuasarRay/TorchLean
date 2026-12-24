/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# The coordinates below a list of extents

`allCoords ns` lists every coordinate list `c` of the length of `ns` with `c[i] < ns[i]` at each
position, in row-major order: the last coordinate varies fastest. Tests build the expected entries
of a tensor in row-major order from it.
-/

@[expose] public section

namespace TorchLean.List

/-- **The coordinate lists below the extents `ns`**, in row-major order. -/
def allCoords : List Nat → List (List Nat)
  | [] => [[]]
  | n :: ns => (List.range n).flatMap fun i => (allCoords ns).map (i :: ·)

end TorchLean.List
