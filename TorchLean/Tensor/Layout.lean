/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Rep
public import TorchLean.Tensor.Axes

/-!
# Layouts: which buffers stand for which tensors

A kernel writes its results into flat buffers, and a spec speaks of tensors. A `Layout s` says
where each entry of a tensor of shape `s` lives in a buffer, one position per coordinate, and
`L.Stands b x` that the buffer `b` holds the tensor `x` in the layout `L`: the entry at each
coordinate is at its position. The relation is a refinement level, generic in the element type and
so in the format, and `Refines under L.Stands kernel spec` reads: every buffer the kernel returns
holds, in the layout `L`, a tensor the spec allows. A kernel library states its theorems at that
level and needs no glue of its own between its buffers and TorchLean's tensors.

* `rowMajor`, `colMajor` and `strided`: each entry at its row-major index, its column-major index,
  or a base plus the sum of its indices times the strides;
* `blocked tile grid within`: the coordinate split, axis by axis, into the tile it lies in and its
  place in the tile, the tiles placed by `grid` and the places in a tile by `within`, each tile's
  entries contiguous;
* `permute σ L`: the positions of `L` moved by `σ`, as a swizzle moves them.

`Stands.unique`: a buffer holds at most one tensor in a layout, whatever the layout, so a
refinement at a layout determines the tensor. `stands_rowMajor`: a tensor's own array holds it in
the row-major layout. `stands?` decides `Stands` (`stands?_iff`), for checks of a buffer a kernel
returned.
-/

@[expose] public section

namespace TorchLean

universe u

/-- **A layout of the tensors of shape `s`**: the position in a flat buffer of the entry at each
coordinate. -/
structure Layout (s : Shape) where
  /-- The position of the entry at a coordinate. -/
  offset : s.Coord → ℕ

namespace Layout

variable {s : Shape} {α : Type u} [Storage α]

/-- **The buffer `b` holds the tensor `x` in the layout `L`**: the entry at each coordinate is at
its position. -/
def Stands (L : Layout s) (b : List α) (x : Tensor α s) : Prop :=
  ∀ c, b[L.offset c]? = some (x c)

/-- **A buffer holds at most one tensor in a layout.** -/
theorem Stands.unique {L : Layout s} {b : List α} {x y : Tensor α s} (hx : L.Stands b x)
    (hy : L.Stands b y) : x = y :=
  Tensor.ext fun c => Option.some_inj.mp ((hx c).symm.trans (hy c))

/-- `Stands`, decided at every coordinate. -/
def stands? [DecidableEq α] (L : Layout s) (b : List α) (x : Tensor α s) : Bool :=
  decide (∀ c, b[L.offset c]? = some (x c))

/-- `stands?` accepts exactly the buffers that hold the tensor. -/
theorem stands?_iff [DecidableEq α] {L : Layout s} {b : List α} {x : Tensor α s} :
    L.stands? b x = true ↔ L.Stands b x :=
  decide_eq_true_iff

/-! ## Layouts -/

/-- The indices of a coordinate, outermost first. -/
def indices (c : s.Coord) : List ℕ :=
  (List.range s.length).map (Shape.Coord.index c)

/-- The layout that places each coordinate at `f` of its indices. -/
def ofIndices (s : Shape) (f : List ℕ → ℕ) : Layout s :=
  ⟨fun c => f (indices c)⟩

/-- **The row-major layout**: each entry at its row-major index, as TorchLean stores tensors. -/
def rowMajor (s : Shape) : Layout s :=
  ⟨fun c => (Shape.Coord.linearize c).val⟩

/-- **A strided layout**: each entry at `base` plus the sum of its indices times `strides`. -/
def strided (s : Shape) (strides : List ℕ) (base : ℕ := 0) : Layout s :=
  ofIndices s fun is => base + (List.zipWith (· * ·) is strides).sum

/-- The strides of the column-major layout of the extents `ext`: the first axis fastest. -/
def colStrides (ext : List ℕ) : List ℕ :=
  (List.range ext.length).map fun k => (ext.take k).prod

/-- **The column-major layout**: the first axis fastest. -/
def colMajor (s : Shape) : Layout s :=
  strided s (colStrides s)

/-- **A blocked layout**: along each axis the index split into the tile it lies in, the quotient by
`tile`, and its place in the tile, the remainder; the tile at `grid` of the tile indices, the place
at `within` of the places, each tile's `tile.prod` entries contiguous. -/
def blocked (s : Shape) (tile : List ℕ) (grid within : List ℕ → ℕ) : Layout s :=
  ofIndices s fun is =>
    grid (List.zipWith (· / ·) is tile) * tile.prod + within (List.zipWith (· % ·) is tile)

/-- **A swizzled layout**: the positions of `L` moved by `σ`. -/
def permute (σ : ℕ → ℕ) (L : Layout s) : Layout s :=
  ⟨σ ∘ L.offset⟩

/-- **A tensor's own array holds it in the row-major layout.** -/
theorem stands_rowMajor (x : Tensor α s) : (rowMajor s).Stands x.toArray.toList x := by
  intro c
  have hi := (Shape.Coord.linearize c).isLt
  rw [rowMajor, Array.getElem?_toList, Array.getElem?_eq_getElem (by simp [hi])]
  exact congrArg some (Tensor.toArray_getFlat x (Shape.Coord.linearize c))

end Layout

end TorchLean
