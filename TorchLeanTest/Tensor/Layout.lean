/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layout
public meta import TorchLean.Tensor.Layout

/-!
# Buffers that stand for a tensor

A kernel library writes flat buffers, and TorchLean's specs speak of tensors. `Layout.Stands` is the
level its theorems are stated at, for any element type. The checks: the matrix `m` of shape
`[2, 3]` is held by its rows one after the other in the row-major layout, by its columns in the
column-major one, by its two `[1, 3]` tiles in a blocked layout, and by the reversed buffer in the
row-major layout swizzled by reversal; a buffer in the wrong order holds it in none of these. A
tensor's own array holds it row-major for every tensor (`Layout.stands_rowMajor`).
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Layout

open TorchLean

/-- The matrix with rows `1 2 3` and `4 5 6`. -/
def m : Tensor ℕ [2, 3] :=
  Tensor.ofCoordFn fun c => 3 * c.1.val + c.2.1.val + 1

#guard (Layout.rowMajor [2, 3]).stands? [1, 2, 3, 4, 5, 6] m
#guard (Layout.colMajor [2, 3]).stands? [1, 4, 2, 5, 3, 6] m
#guard !(Layout.colMajor [2, 3]).stands? [1, 2, 3, 4, 5, 6] m

/-- Tiles of one row of three entries, the tiles one after the other and each tile row-major. -/
def rows : Layout [2, 3] :=
  Layout.blocked [2, 3] [1, 3] (fun q => q.headD 0) (fun r => r.getD 1 0)

#guard rows.stands? [1, 2, 3, 4, 5, 6] m
#guard !rows.stands? [4, 5, 6, 1, 2, 3] m

/-- The row-major layout read backwards. -/
def reversed : Layout [2, 3] :=
  (Layout.rowMajor [2, 3]).permute (5 - ·)

#guard reversed.stands? [6, 5, 4, 3, 2, 1] m
#guard !reversed.stands? [1, 2, 3, 4, 5, 6] m

/-- Every tensor's own array holds it in the row-major layout. -/
example (x : Tensor ℕ [2, 3]) : (Layout.rowMajor [2, 3]).Stands x.toArray.toList x :=
  Layout.stands_rowMajor x

end TorchLeanTest.Tensor.Layout
