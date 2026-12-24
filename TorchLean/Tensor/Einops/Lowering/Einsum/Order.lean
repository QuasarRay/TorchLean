/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Einops.Semantics.Einsum
public import TorchLean.Tensor.Reduce.ReduceOrder

/-!
# Einsum in a reduction order

`einsum.contraction order shape values` adds the values over the coordinates of `shape` in the
reduction order `order`: with no axis it is the one value; otherwise it is `ReduceOrder.fold` from
zero over the coordinates in row-major flat order. The einsum on the operator table
(`TorchLean.Einops.OpTable.Einsum.einsum`) adds the contracted products of each output entry with it
(`OpTable.Einsum.einsum_apply`).

- `einsum.contraction_leftFold`: in `leftFold` the contraction is `Semantics.contraction`, by
  `Shape.Coord.foldl_eq_foldl_finRange`.
- `einsum.contraction_eq_contraction`: with an associative and commutative addition every order
  that covers the coordinates gives the left fold, over `ℝ` among others.
-/

@[expose] public section

namespace TorchLean.Shape.Coord

/-- The row-major coordinate fold is the fold over the flat indices in order. -/
theorem foldl_eq_foldl_finRange {β : Type} (shape : Shape) (step : β → Coord shape → β)
    (init : β) :
    Coord.foldl shape step init =
      (List.finRange (Shape.size shape)).foldl (fun acc i => step acc (Coord.unlinearize i))
        init := by
  rw [← Tensor.foldl_coordinates_eq_foldl, Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_foldl_finRange]
  simp only [Tensor.coordinates, Tensor.ofCoordFn, Tensor.getFlat_ofFlatFn, id_eq]

end TorchLean.Shape.Coord

namespace TorchLean.Einops.Lowering

open Shape (Coord)
open Tensor (ReduceOrder)

universe u

/-- Add the values over the coordinates of a shape in the order `order`: with no axis the one
value, and otherwise `ReduceOrder.fold` from zero over the coordinates in row-major flat order. -/
def einsum.contraction {R : Type u} [Add R] [OfNat R 0] (order : ReduceOrder) :
    (shape : Shape) → (Coord shape → R) → R
  | [], values => values PUnit.unit
  | length :: shape, values =>
    order.fold (Shape.size (length :: shape)) (· + ·) 0 fun i => values (Coord.unlinearize i)

/-- In the left fold, `einsum.contraction` is `Semantics.contraction`. -/
theorem einsum.contraction_leftFold {R : Type} [Add R] [OfNat R 0] :
    (shape : Shape) → (values : Coord shape → R) →
      einsum.contraction .leftFold shape values = Semantics.contraction shape values
  | [], _ => rfl
  | length :: shape, values => by
    simp only [einsum.contraction, Semantics.contraction, ReduceOrder.fold_leftFold,
      Shape.Coord.foldl_eq_foldl_finRange]

/-- With an associative and commutative addition, `einsum.contraction` in an order that covers the
coordinates of the shape is `Semantics.contraction`. -/
theorem einsum.contraction_eq_contraction {R : Type} [AddCommSemigroup R] [OfNat R 0]
    {order : ReduceOrder} :
    (shape : Shape) → order.Covers (Shape.size shape) → (values : Coord shape → R) →
      einsum.contraction order shape values = Semantics.contraction shape values
  | [], _, _ => rfl
  | length :: shape, hcov, values => by
    rw [← einsum.contraction_leftFold]
    exact ReduceOrder.fold_eq_leftFold (β := R) (.inl hcov) add_assoc add_comm _

end TorchLean.Einops.Lowering
