/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Order

/-!
# Matrix products in every order

An entry of a matrix product in any order is the order's fold, from zero, of the products of its
row and column (`Tensor.matmul_apply_eq_fold`), and so is an entry of a batched product at every
batch prefix (`Tensor.matmulCommonBatch_apply_eq_fold`). The fold lemmas they use change the count
of a fold along an equality (`ReduceOrder.fold_cast`), read a vector's indices as its coordinates
(`ReduceOrder.fold_size_singleton`) and compare folds over the coordinates of equal shapes
(`ReduceOrder.fold_unlinearize_congr`).
-/

@[expose] public section

namespace TorchLean.Tensor

namespace ReduceOrder

/-- A fold over `a` entries is the fold over `b = a` entries of the entries cast back. -/
theorem fold_cast {β : Type*} (order : ReduceOrder) {a b : Nat} (h : a = b) (step : β → β → β)
    (start : β) (value : Fin a → β) :
    order.fold a step start value = order.fold b step start fun i => value (Fin.cast h.symm i) := by
  subst h
  rfl

/-- A fold over the indices of a vector is the fold over its coordinates. -/
theorem fold_size_singleton {β : Type*} (order : ReduceOrder) (n : Nat) (step : β → β → β)
    (start : β) (value : Fin n → β) :
    order.fold n step start value =
      order.fold (Shape.size [n]) step start
        fun i => value (Shape.Coord.unlinearize i : Shape.Coord [n]).1 := by
  have size : n = Shape.size [n] := by simp [Shape.size]
  rw [fold_cast order size]
  congr 1
  funext i
  congr 1
  apply Fin.ext
  simp [Shape.Coord.unlinearize_eq_unlinearizeFast, Shape.Coord.unlinearizeFast]
  rfl

/-- Folds over the coordinates of equal shapes agree when the entries agree at coordinates with
equal indices. -/
theorem fold_unlinearize_congr {β : Type*} (order : ReduceOrder) {t u : Shape} (h : t = u)
    (step : β → β → β) (start : β) (f : t.Coord → β) (g : u.Coord → β)
    (hfg : ∀ (c : t.Coord) (c' : u.Coord),
      (∀ k, Shape.Coord.index c k = Shape.Coord.index c' k) → f c = g c') :
    order.fold (Shape.size t) step start (fun i => f (Shape.Coord.unlinearize i)) =
      order.fold (Shape.size u) step start (fun i => g (Shape.Coord.unlinearize i)) := by
  subst h
  rw [funext fun c => hfg c c fun _ => rfl]

end ReduceOrder

variable {α : Type} [Storage α] {s : Shape}

/-- In every order, an entry of a matrix product is the order's fold, from zero, of
`A i k * B k j`. -/
theorem matmul_apply_eq_fold [Add α] [Mul α] [Zero α] {m n p : Nat} (order : ReduceOrder)
    (A : Tensor α [m, n]) (B : Tensor α [n, p]) (c : Shape.Coord [m, p]) :
    (matmul A B order) c =
      order.fold n (· + ·) 0 fun k => A (c.1, k, PUnit.unit) * B (k, c.2.1, PUnit.unit) := by
  rw [matmul_eq_contract, contract_eq_fold, Tensor.get_ofCoordFn]
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  refine ((ReduceOrder.fold_size_singleton order n _ 0 _).trans
    (ReduceOrder.fold_unlinearize_congr order rfl _ 0
      (fun (r : Shape.Coord [n]) => A (c.1, r.1, PUnit.unit) * B (r.1, c.2.1, PUnit.unit))
      (fun r => A (Shape.contractLeft [m, n] [n, p] _ _ c' r) *
        B ((Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r)) ?_)).symm
  intro r r' hrr
  have hA : ((c.1, r.1, PUnit.unit) : Shape.Coord [m, n]) =
      Shape.contractLeft [m, n] [n, p] _ _ c' r' := by
    refine Shape.Coord.ext_index (s := [m, n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact (hc 0).symm
    | 1, _ => exact hrr 0
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  have hB : ((r.1, c.2.1, PUnit.unit) : Shape.Coord [n, p]) =
      (Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r' := by
    refine Shape.Coord.ext_index (s := [n, p]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | 1, _ => exact (hc 1).symm
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  show A _ * B _ = A _ * B _
  rw [hA, hB]

/-- In every order, an entry of a batched matrix product, at batch coordinate `b` and matrix
coordinate `(i, j)`, is the order's fold, from zero, of `left b i k * right b k j`. -/
theorem matmulCommonBatch_apply_eq_fold [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (order : ReduceOrder) (left : Tensor α (batch ++ [m, n])) (right : Tensor α (batch ++ [n, p]))
    (coordinate : (batch ++ [m, p]).Coord) :
    (matmulCommonBatch left right order) coordinate =
      let split := Shape.Coord.appendEquiv batch [m, p] coordinate
      order.fold n (· + ·) 0 fun k =>
        left ((Shape.Coord.appendEquiv batch [m, n]).symm (split.1, split.2.1, k, PUnit.unit)) *
          right ((Shape.Coord.appendEquiv batch [n, p]).symm
            (split.1, k, split.2.2.1, PUnit.unit)) := by
  induction batch with
  | scalar =>
      change (matmul (s := [m, n]) (t := [n, p]) left right order) coordinate = _
      rw [matmul_apply_eq_fold]
      rfl
  | dim count batch ih =>
      change (Tensor.stackLeading fun outer =>
        matmulCommonBatch (Tensor.unstack left outer)
          (Tensor.unstack right outer) order) coordinate = _
      rw [Tensor.stackLeading_apply, ih]
      simp only [Tensor.unstack_apply]
      rfl

end TorchLean.Tensor
