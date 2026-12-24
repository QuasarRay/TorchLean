/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Strided

/-!
# Cumulative reductions along an axis

`cumsum x dim`, `cumprod x dim`, `cummax x dim` and `cummin x dim` are PyTorch's functions of the
same names at any axis of any shape: the entry at a coordinate reduces the entries of its fiber
along `dim` up to and including its own index.

* `cumsum` and `cumprod` fold the prefix in index order from `0` and from `1`, the seeds of
  `reduce .sum` and `reduce .prod`, so their last entries are those reductions
  (`cumsum_last`, `cumprod_last`). The first entry of `cumsum` is `0 + x₀`, which differs from
  `x₀` only in the sign of a zero.
* `cummax` and `cummin` return values and indices. The index folds over the prefix from index
  `0` and moves to an entry that is not equal to itself (NaN), or, when the current choice equals
  itself, to an entry that the choice does not strictly exceed (for `cummin`, does not strictly
  undercut). So a NaN propagates with the index of the latest NaN and ties take the latest index,
  as PyTorch's `cummax` and `cummin` do, and the value is the input at that index. `-0` and `0`
  tie, so `cummax` of `[0, -0]` ends at `-0`, where `reduce .max` gives `0`.
* Each takes a reduction order (`ReduceOrder`) as its last argument, the left fold by default. In
  another order the prefix of `k` entries is folded with the order's tree over `k` entries
  (`ReduceOrder.scan`), and the index of a running extremum folds the indices of its prefix with
  that tree and `ReduceOrder.pick` (`ReduceOrder.scanPick`).
* `cumsumBackward`, `cumprodBackward`, `cummaxBackward` and `cumminBackward` are their
  vector-Jacobian products: the reversed cumulative sum, the sums of the incoming gradients each
  multiplied in turn by the other entries of its prefix (a formula that divides by no entry, so
  over ℝ it is the derivative also where entries are zero), and the incoming gradient added at the
  source index of each value, in index order from zero. The pullbacks of `cummax` and `cummin`
  take the order of the forward and route along its indices, so the gradient reaches the entry
  that the forward selected in every order and at every scalar. `cumprodJVP` is the
  Jacobian-vector product of `cumprod`.
* The `_apply` lemmas read every entry in the left fold, and `cummax_fst_apply` and
  `cummin_fst_apply` in every order. `le_cummax` and `cummin_le` state the extremal property for
  real readings that reflect the order of entries that equal themselves.
* `cumsum_eq_cumsumFast`, `cumprod_eq_cumprodFast`, `cummax_eq_cummaxFast` and
  `cummin_eq_cumminFast` run the cumulative operators in the left fold as one flat scan
  (`Tensor.stridedScan`): `cumsum` and `cumprod` fold each prefix of the entries, and `cummax` and
  `cummin` keep the flat offset of the selected entry (`selectionOffsets`, `selectionAt`).

Like the reductions, the scans are folds written by hand. The PyTorch 2.8 pages of `torch.cummax`
and `torch.cummin` give the running extremum and its index but no rule for ties or NaN, so we took
the rule from torch 2.8.0 itself. Its `cummax` of `[1, 3, 3, 2, 3]` has indices `[0, 1, 2, 2, 4]`,
and of `[1, NaN, 2, NaN, 0]` indices `[0, 1, 1, 3, 3]`. PyTorch seeds `cumsum` with zero too, so
`[-0, -0]` gives `[0, 0]` in both.
-/

@[expose] public section

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-! ## Sums and products -/

/-- A cumulative scan along `dim` in the order `order`: the entry at `c` folds the prefix of its
fiber up to `c` with `order.fold`, from `init`, the prefix of `k` entries with the order's tree
over `k` entries. -/
def ReduceOrder.scan (order : ReduceOrder) (step : α → α → α) (init : α) (x : Tensor α s)
    (dim : Fin s.rank) : Tensor α s :=
  Tensor.ofCoordFn fun c => order.fold _ step init fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
    x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i))

/-- Cumulative sum along `dim`, as PyTorch's `cumsum(dim)`: the entry at `c` adds the entries of
its fiber with index at most that of `c` to zero, in index order in the left fold, the default, and
with `order.scan` in another order. -/
def cumsum [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder := .leftFold) : Tensor α s :=
  match order with
  | .leftFold => Tensor.ofCoordFn fun c => Tensor.foldl (· + ·) 0
    (Tensor.ofFn fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
      x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)))
  | order => order.scan (· + ·) 0 x dim

/-- Cumulative product along `dim`, as PyTorch's `cumprod(dim)`: the entry at `c` multiplies the
entries of its fiber with index at most that of `c` into one, in index order in the left fold, the
default, and with `order.scan` in another order. -/
def cumprod [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder := .leftFold) : Tensor α s :=
  match order with
  | .leftFold => Tensor.ofCoordFn fun c => Tensor.foldl (· * ·) 1
    (Tensor.ofFn fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
      x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)))
  | order => order.scan (· * ·) 1 x dim

/-- In the left fold, an entry of `cumsum` is the sum of its prefix. -/
theorem cumsum_apply [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    (cumsum x dim) c = Tensor.foldl (· + ·) 0
      (Tensor.ofFn fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
        x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i))) :=
  Tensor.get_ofCoordFn _ c

/-- In the left fold, an entry of `cumprod` is the product of its prefix. -/
theorem cumprod_apply [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    (cumprod x dim) c = Tensor.foldl (· * ·) 1
      (Tensor.ofFn fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
        x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i))) :=
  Tensor.get_ofCoordFn _ c

/-- A left fold over the prefix of the last index along `dim` is the fold over the whole fiber that
a reduction over `dim` reads. -/
private theorem foldl_prefix_last (step : α → α → α) (seed : α) (x : Tensor α s)
    (dim : Fin s.rank) (h : 0 < s.extent dim) (o : (s.reduce [dim] false).Coord) :
    let c := s.axisSource dim false o ⟨s.extent dim - 1, by omega⟩
    Tensor.foldl step seed
        (Tensor.ofFn fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
          x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i))) =
      (List.finRange (Shape.size (s.selectAxes [dim]))).foldl
        (fun acc i => step acc (x (s.reduceSource [dim] false o (Shape.Coord.unlinearize i))))
        seed := by
  intro c
  rw [Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_finRange_foldl]
  simp only [Tensor.getFlat_eq_get, Tensor.ofFn, Tensor.get_ofCoordFn]
  refine foldl_finRange_congr ?_
    (fun acc (r : Shape.Coord [(Shape.Coord.get c dim).val + 1]) =>
      step acc (x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt r.1))))
    (fun acc r => step acc (x (s.reduceSource [dim] false o r))) ?_ seed
  · rw [Shape.get_axisSource, Shape.selectAxes_singleton]
    congr 1
    show s.extent dim - 1 + 1 = s.extent dim
    omega
  · intro acc r r' hrr
    show step acc (x _) = step acc (x _)
    rw [Shape.update_axisSource, Shape.axisSource]
    congr 3
    apply Shape.Coord.ext_index
    intro k _
    rw [Shape.Coord.index_reindexEq, ← hrr k]
    cases k with
    | zero => simp
    | succ k => simp [Shape.Coord.index_succ]

/-- The entry of `cumsum` at the last index along `dim` is the sum over that axis. -/
theorem cumsum_last [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank) (h : 0 < s.extent dim)
    (o : (s.reduce [dim] false).Coord) :
    (cumsum x dim) (s.axisSource dim false o ⟨s.extent dim - 1, by omega⟩) =
      (reduce .sum x [dim] false (by simp)) o := by
  rw [cumsum_apply, reduce_sum_apply]
  exact foldl_prefix_last (· + ·) 0 x dim h o

/-- The entry of `cumprod` at the last index along `dim` is the product over that axis. -/
theorem cumprod_last [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank) (h : 0 < s.extent dim)
    (o : (s.reduce [dim] false).Coord) :
    (cumprod x dim) (s.axisSource dim false o ⟨s.extent dim - 1, by omega⟩) =
      (reduce .prod x [dim] false (by simp)) o := by
  rw [cumprod_apply, reduce_prod_apply]
  exact foldl_prefix_last (· * ·) 1 x dim h o

/-- `cumsum` in the left fold as one flat scan along `dim` (`Tensor.stridedScan`), each entry the
previous entry of its fiber plus its input entry, read at flat offsets; `order.scan` in another
order. -/
def cumsumFast [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder := .leftFold) : Tensor α s :=
  match order with
  | .leftFold =>
    let size := Shape.size s
    let inner := s.stride dim
    Tensor.stridedScan s dim (fun _ => 0) fun acc base j =>
      acc + x.getFlatOr size rfl 0 (base + j * inner)
  | order => order.scan (· + ·) 0 x dim

/-- `cumprod` in the left fold as one flat scan along `dim` (`Tensor.stridedScan`), each entry the
previous entry of its fiber times its input entry, read at flat offsets; `order.scan` in another
order. -/
def cumprodFast [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder := .leftFold) : Tensor α s :=
  match order with
  | .leftFold =>
    let size := Shape.size s
    let inner := s.stride dim
    Tensor.stridedScan s dim (fun _ => 1) fun acc base j =>
      acc * x.getFlatOr size rfl 1 (base + j * inner)
  | order => order.scan (· * ·) 1 x dim

/-- `cumsum` runs as `cumsumFast`, one flat scan in the left fold. -/
@[csimp] theorem cumsum_eq_cumsumFast : @cumsum = @cumsumFast := by
  funext α _ s _ _ x dim order
  cases order
  · exact Tensor.ext fun c => by
      rw [cumsum_apply, foldl_ofFn]
      exact (Tensor.stridedScan_fold_apply x dim _
        (fun c => Tensor.getFlatOr_linearize x 0 c rfl) 0 (· + ·) c).symm
  all_goals rfl

/-- `cumprod` runs as `cumprodFast`, one flat scan in the left fold. -/
@[csimp] theorem cumprod_eq_cumprodFast : @cumprod = @cumprodFast := by
  funext α _ s _ _ x dim order
  cases order
  · exact Tensor.ext fun c => by
      rw [cumprod_apply, foldl_ofFn]
      exact (Tensor.stridedScan_fold_apply x dim _
        (fun c => Tensor.getFlatOr_linearize x 1 c rfl) 1 (· * ·) c).symm
  all_goals rfl

/-- The flat offsets of the entries that a running selection picks along `dim`, by one flat
scan (`Tensor.stridedScan`): from the first entry of each fiber, the selection moves to the entry
at index `j` when `better` holds of the selected entry and that one. `cummaxFast` and `cumminFast`
read their values and indices from it. -/
def selectionOffsets (better : α → α → Bool) (x : Tensor α s) (dim : Fin s.rank) :
    Tensor Nat s :=
  let size := Shape.size s
  let inner := s.stride dim
  Tensor.stridedScan s dim (fun base => base) fun p base j =>
    let q := base + j * inner
    if h : p < size ∧ q < size then
      if better (x.getFlat ⟨p, h.1⟩) (x.getFlat ⟨q, h.2⟩) then q else p
    else p

/-- At an entry, `selectionOffsets` is the flat offset of the entry its fiber's selection through it
ends at. -/
private theorem selectionOffsets_apply (better : α → α → Bool) (x : Tensor α s) (dim : Fin s.rank)
    (c : s.Coord) :
    selectionOffsets better x dim c =
      (Shape.Coord.linearize (c.update dim
        (((List.finRange ((Shape.Coord.get c dim).val + 1)).map
          (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl
            (fun best j =>
              if better (x (c.update dim best)) (x (c.update dim j)) then j else best)
            ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩))).val := by
  have hstep : (fun p base j =>
      if h : p < Shape.size s ∧ base + j * s.stride dim < Shape.size s then
        if better (x.getFlat ⟨p, h.1⟩) (x.getFlat ⟨base + j * s.stride dim, h.2⟩) then
          base + j * s.stride dim
        else p
      else p) =
      (fun p base j =>
        if (fun p q => if h : p < Shape.size s ∧ q < Shape.size s then
            better (x.getFlat ⟨p, h.1⟩) (x.getFlat ⟨q, h.2⟩) else false) p
            (base + j * s.stride dim) then base + j * s.stride dim else p) := by
    funext p base j
    by_cases h : p < Shape.size s ∧ base + j * s.stride dim < Shape.size s <;> simp [h]
  simp only [selectionOffsets]
  rw [hstep]
  refine Tensor.stridedScan_select_apply x dim better
    (fun p q => if h : p < Shape.size s ∧ q < Shape.size s then
      better (x.getFlat ⟨p, h.1⟩) (x.getFlat ⟨q, h.2⟩) else false) (fun c c' => ?_) c
  rw [dite_eq_left ⟨(Shape.Coord.linearize c).isLt, (Shape.Coord.linearize c').isLt⟩]
  rfl

/-- The entry of `x` and its index along `dim` at a flat offset that `selectionOffsets` gives at
the flat index `m`. -/
def selectionAt (better : α → α → Bool) (x : Tensor α s) (dim : Fin s.rank) :
    Tensor α s × Tensor (Fin (s.extent dim)) s :=
  let size := Shape.size s
  let inner := s.stride dim
  let offsets := selectionOffsets better x dim
  (Tensor.ofFlatFn fun m =>
      let p := offsets.getFlat m
      if h : p < size then x.getFlat ⟨p, h⟩ else x.getFlat m,
    Tensor.ofFlatFn fun m =>
      ⟨offsets.getFlat m / inner % s.extent dim, Nat.mod_lt _
        (Shape.stride_pos_and_extent_pos dim
          (Nat.pos_iff_ne_zero.mp (Nat.zero_lt_of_lt m.isLt))).2⟩)

/-- `selectionAt` reads the selected entry and its index. -/
private theorem selectionAt_apply (better : α → α → Bool) (x : Tensor α s) (dim : Fin s.rank)
    (c : s.Coord) :
    let best := ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
          (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl
            (fun best j =>
              if better (x (c.update dim best)) (x (c.update dim j)) then j else best)
            ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩
    (selectionAt better x dim).1 c = x (c.update dim best) ∧
      (selectionAt better x dim).2 c = best := by
  intro best
  have hoff : (selectionOffsets better x dim).getFlat (Shape.Coord.linearize c) =
      (Shape.Coord.linearize (c.update dim best)).val := selectionOffsets_apply better x dim c
  constructor
  · simp only [selectionAt, Tensor.get_ofFlatFn, hoff, (Shape.Coord.linearize _).isLt, dite_true]
    rfl
  · simp only [selectionAt, Tensor.get_ofFlatFn, hoff]
    apply Fin.ext
    show (Shape.Coord.linearize (c.update dim best)).val / s.stride dim % s.extent dim = best.val
    rw [← Shape.Coord.val_get_eq_div_mod, Shape.Coord.get_update_self]

/-! ## Running extrema -/

/-- A running selection along `dim` in the order `order`, with its indices: the index at `c` folds
the indices of the prefix of its fiber up to `c` with `order.fold` and `ReduceOrder.pick`, from
index `0`, and the value is the input at that index. -/
def ReduceOrder.scanPick (order : ReduceOrder) (move : α → α → Bool) (x : Tensor α s)
    (dim : Fin s.rank) : Tensor α s × Tensor (Fin (s.extent dim)) s :=
  let indices : Tensor (Fin (s.extent dim)) s := Tensor.ofCoordFn fun c =>
    order.fold _ (ReduceOrder.pick move fun j => x (Shape.Coord.update c dim j))
      ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩
      (Fin.castLE (Shape.Coord.get c dim).isLt)
  (Tensor.ofCoordFn fun c => x (Shape.Coord.update c dim (indices c)), indices)

section Extrema

variable [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)]

/-- Running maxima along `dim` with their indices, as PyTorch's `cummax(dim)`. The index at `c`
folds over the prefix of its fiber from `0`, moving to an entry that is not equal to itself (NaN),
or, when the current choice equals itself, to an entry that the choice does not strictly exceed:
in the left fold, the default, in index order, so that a NaN propagates with the index of the
latest NaN and ties, `-0` and `0` among them, take the latest index; in another order with
`order.scanPick`. The value is the input at that index. -/
def cummax (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s × Tensor (Fin (s.extent dim)) s :=
  match order with
  | .leftFold =>
    let indices : Tensor (Fin (s.extent dim)) s := Tensor.ofCoordFn fun c =>
      ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
        (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun best j =>
          if !(x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) ||
              ((x (Shape.Coord.update c dim best) == x (Shape.Coord.update c dim best)) &&
                !decide (x (Shape.Coord.update c dim best) > x (Shape.Coord.update c dim j)))
          then j else best) ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩
    (Tensor.ofCoordFn fun c => x (Shape.Coord.update c dim (indices c)), indices)
  | order =>
    order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (best > a))) x dim

/-- Running minima along `dim` with their indices, as PyTorch's `cummin(dim)`. The index at `c`
folds over the prefix of its fiber from `0`, moving to an entry that is not equal to itself (NaN),
or, when the current choice equals itself, to an entry that does not strictly exceed the choice:
in the left fold, the default, in index order, so that a NaN propagates with the index of the
latest NaN and ties, `-0` and `0` among them, take the latest index; in another order with
`order.scanPick`. The value is the input at that index. -/
def cummin (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s × Tensor (Fin (s.extent dim)) s :=
  match order with
  | .leftFold =>
    let indices : Tensor (Fin (s.extent dim)) s := Tensor.ofCoordFn fun c =>
      ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
        (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun best j =>
          if !(x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) ||
              ((x (Shape.Coord.update c dim best) == x (Shape.Coord.update c dim best)) &&
                !decide (x (Shape.Coord.update c dim j) > x (Shape.Coord.update c dim best)))
          then j else best) ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩
    (Tensor.ofCoordFn fun c => x (Shape.Coord.update c dim (indices c)), indices)
  | order =>
    order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (a > best))) x dim

/-- An index of `cummax` is the fold of its definition over the prefix. -/
theorem cummax_snd_apply (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    (cummax x dim).2 c =
      ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
        (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun best j =>
          if !(x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) ||
              ((x (Shape.Coord.update c dim best) == x (Shape.Coord.update c dim best)) &&
                !decide (x (Shape.Coord.update c dim best) > x (Shape.Coord.update c dim j)))
          then j else best) ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩ :=
  Tensor.get_ofCoordFn _ c

/-- An index of `cummin` is the fold of its definition over the prefix. -/
theorem cummin_snd_apply (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    (cummin x dim).2 c =
      ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
        (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun best j =>
          if !(x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) ||
              ((x (Shape.Coord.update c dim best) == x (Shape.Coord.update c dim best)) &&
                !decide (x (Shape.Coord.update c dim j) > x (Shape.Coord.update c dim best)))
          then j else best) ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩ :=
  Tensor.get_ofCoordFn _ c

/-- A value of `cummax` is the input at its index, in every order. -/
theorem cummax_fst_apply (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord)
    (order : ReduceOrder := .leftFold) :
    (cummax x dim order).1 c = x (Shape.Coord.update c dim ((cummax x dim order).2 c)) := by
  cases order <;> exact Tensor.get_ofCoordFn _ c

/-- A value of `cummin` is the input at its index, in every order. -/
theorem cummin_fst_apply (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord)
    (order : ReduceOrder := .leftFold) :
    (cummin x dim order).1 c = x (Shape.Coord.update c dim ((cummin x dim order).2 c)) := by
  cases order <;> exact Tensor.get_ofCoordFn _ c

/-- `cummax` in the left fold by one flat scan of each fiber (`selectionAt`), and
`order.scanPick` in another order. -/
def cummaxFast (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s × Tensor (Fin (s.extent dim)) s :=
  match order with
  | .leftFold =>
    selectionAt (fun best a => !(a == a) || ((best == best) && !decide (best > a))) x dim
  | order =>
    order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (best > a))) x dim

/-- `cummin` in the left fold by one flat scan of each fiber (`selectionAt`), and
`order.scanPick` in another order. -/
def cumminFast (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s × Tensor (Fin (s.extent dim)) s :=
  match order with
  | .leftFold =>
    selectionAt (fun best a => !(a == a) || ((best == best) && !decide (a > best))) x dim
  | order =>
    order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (a > best))) x dim

/-- `cummax` runs as `cummaxFast`, one flat scan in the left fold. -/
@[csimp] theorem cummax_eq_cummaxFast : @cummax = @cummaxFast := by
  funext α _ s _ _ _ x dim order
  cases order
  · have hsnd : (cummaxFast x dim).2 = (cummax x dim).2 := Tensor.ext fun c => by
      rw [cummax_snd_apply]
      exact (selectionAt_apply (fun best a => !(a == a) || ((best == best) && !decide (best > a)))
        x dim c).2
    refine Prod.ext (Tensor.ext fun c => ?_) hsnd.symm
    rw [cummax_fst_apply, cummax_snd_apply]
    exact ((selectionAt_apply (fun best a => !(a == a) || ((best == best) && !decide (best > a)))
      x dim c).1).symm
  all_goals rfl

/-- `cummin` runs as `cumminFast`, one flat scan in the left fold. -/
@[csimp] theorem cummin_eq_cumminFast : @cummin = @cumminFast := by
  funext α _ s _ _ _ x dim order
  cases order
  · have hsnd : (cumminFast x dim).2 = (cummin x dim).2 := Tensor.ext fun c => by
      rw [cummin_snd_apply]
      exact (selectionAt_apply (fun best a => !(a == a) || ((best == best) && !decide (a > best)))
        x dim c).2
    refine Prod.ext (Tensor.ext fun c => ?_) hsnd.symm
    rw [cummin_fst_apply, cummin_snd_apply]
    exact ((selectionAt_apply (fun best a => !(a == a) || ((best == best) && !decide (a > best)))
      x dim c).1).symm
  all_goals rfl

/-- Every index that the prefix fold through `k` visits, the start `0` and then `0` up to `k`, is
at most `k`. -/
private theorem le_of_mem_prefix {n k : Nat} (hk : k < n) {j : Fin n}
    (hj : j ∈ (⟨0, Nat.zero_lt_of_lt hk⟩ : Fin n) ::
      (List.finRange (k + 1)).map (Fin.castLE hk)) : j.val ≤ k := by
  rcases List.mem_cons.mp hj with rfl | hj
  · exact Nat.zero_le _
  · obtain ⟨i, _, rfl⟩ := List.mem_map.mp hj
    exact Nat.lt_succ_iff.mp i.isLt

/-- Every index at most `k` is one that the prefix fold through `k` visits. -/
private theorem mem_prefix {n k : Nat} (hk : k < n) {i : Fin n} (hi : i.val ≤ k) :
    i ∈ (⟨0, Nat.zero_lt_of_lt hk⟩ : Fin n) :: (List.finRange (k + 1)).map (Fin.castLE hk) :=
  List.mem_cons_of_mem _ (List.mem_map.mpr ⟨⟨i.val, Nat.lt_succ_of_le hi⟩, List.mem_finRange _,
    Fin.ext rfl⟩)

/-- The index of `cummax` at `c` is at most the index of `c` along `dim`. -/
theorem cummax_snd_le (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    ((cummax x dim).2 c).val ≤ (Shape.Coord.get c dim).val := by
  rw [cummax_snd_apply]
  exact le_of_mem_prefix _ (foldl_select_mem _ _ _)

/-- The index of `cummin` at `c` is at most the index of `c` along `dim`. -/
theorem cummin_snd_le (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    ((cummin x dim).2 c).val ≤ (Shape.Coord.get c dim).val := by
  rw [cummin_snd_apply]
  exact le_of_mem_prefix _ (foldl_select_mem _ _ _)

/-- When every entry of the fiber equals itself (no NaN) and the real reading `observe` reflects
their strict order, the reading of a `cummax` value is at least that of every entry of its
prefix. -/
theorem le_cummax (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) (observe : α → ℝ)
    (hself : ∀ j, (x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) = true)
    (horder : ∀ i j, x (Shape.Coord.update c dim i) > x (Shape.Coord.update c dim j) ↔
      observe (x (Shape.Coord.update c dim i)) > observe (x (Shape.Coord.update c dim j)))
    (i : Fin (s.extent dim)) (hi : i.val ≤ (Shape.Coord.get c dim).val) :
    observe (x (Shape.Coord.update c dim i)) ≤ observe ((cummax x dim).1 c) := by
  rw [cummax_fst_apply, cummax_snd_apply]
  refine le_foldl_select (fun a b => !(a == a) || ((b == b) && !decide (b > a)))
    (fun j => x (Shape.Coord.update c dim j)) observe (fun i j hb => ?_) (fun i j hb => ?_)
    _ _ i (mem_prefix _ hi)
  · simp only [hself, Bool.not_true, Bool.false_or, Bool.true_and, Bool.not_eq_true',
      decide_eq_false_iff_not] at hb
    exact not_lt.mp fun hlt => hb ((horder j i).mpr hlt)
  · simp only [hself, Bool.not_true, Bool.false_or, Bool.true_and, Bool.not_eq_false',
      decide_eq_true_eq] at hb
    exact ((horder j i).mp hb).le

/-- When every entry of the fiber equals itself (no NaN) and the real reading `observe` reflects
their strict order, the reading of a `cummin` value is at most that of every entry of its
prefix. -/
theorem cummin_le (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) (observe : α → ℝ)
    (hself : ∀ j, (x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) = true)
    (horder : ∀ i j, x (Shape.Coord.update c dim i) > x (Shape.Coord.update c dim j) ↔
      observe (x (Shape.Coord.update c dim i)) > observe (x (Shape.Coord.update c dim j)))
    (i : Fin (s.extent dim)) (hi : i.val ≤ (Shape.Coord.get c dim).val) :
    observe ((cummin x dim).1 c) ≤ observe (x (Shape.Coord.update c dim i)) := by
  rw [cummin_fst_apply, cummin_snd_apply]
  refine neg_le_neg_iff.mp (le_foldl_select
    (fun a b => !(a == a) || ((b == b) && !decide (a > b)))
    (fun j => x (Shape.Coord.update c dim j)) (fun a => -observe a) (fun i j hb => ?_)
    (fun i j hb => ?_) _ _ i (mem_prefix _ hi))
  · simp only [hself, Bool.not_true, Bool.false_or, Bool.true_and, Bool.not_eq_true',
      decide_eq_false_iff_not] at hb
    exact neg_le_neg (not_lt.mp fun hlt => hb ((horder i j).mpr hlt))
  · simp only [hself, Bool.not_true, Bool.false_or, Bool.true_and, Bool.not_eq_false',
      decide_eq_true_eq] at hb
    exact neg_le_neg ((horder i j).mp hb).le

end Extrema

/-! ## Vector-Jacobian products -/

/-- The vector-Jacobian product of `cumsum`: the cumulative sum of the incoming gradient from the
last index along `dim` down, as `flip (cumsum (flip g [dim]) dim) [dim]`. -/
def cumsumBackward [Add α] [Zero α] (g : Tensor α s) (dim : Fin s.rank) : Tensor α s :=
  flip (cumsum (flip g [dim]) dim) [dim]

/-- An entry of `cumsumBackward` is the entry of the flipped cumulative sum of the flipped
gradient. -/
theorem cumsumBackward_apply [Add α] [Zero α] (g : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    cumsumBackward g dim c = flip (cumsum (flip g [dim]) dim) [dim] c :=
  rfl

/-- The vector-Jacobian product of `cumprod`. The entry at index `k` along `dim` adds, over the
indices `j ≥ k` in increasing order and from zero, the incoming gradient at `j` multiplied in turn,
in index order, by the entries with index at most `j` other than `k`. The formula divides by no
entry, so it gives the derivative of the cumulative products also where entries are zero, and it
never forms the product of the other entries alone, which can leave the range where the result
does not. A step of the fold can still overflow where the result is finite: in binary64, from the
gradient `2^1000` the entries `2^100` and `2^-200` give the step `2^1100`, so the fold gives
infinity where the derivative is `2^900`. -/
def cumprodBackward [Add α] [Mul α] [Zero α] (x g : Tensor α s) (dim : Fin s.rank) :
    Tensor α s :=
  Tensor.ofCoordFn fun c => (List.finRange (s.extent dim)).foldl (fun acc j =>
    if Shape.Coord.get c dim ≤ j then
      acc + ((List.finRange (j.val + 1)).map (Fin.castLE j.isLt)).foldl (fun product i =>
          if i = Shape.Coord.get c dim then product
          else product * x (Shape.Coord.update c dim i)) (g (Shape.Coord.update c dim j))
    else acc) 0

/-- An entry of `cumprodBackward` is the fold of its definition. -/
theorem cumprodBackward_apply [Add α] [Mul α] [Zero α] (x g : Tensor α s)
    (dim : Fin s.rank) (c : s.Coord) :
    cumprodBackward x g dim c = (List.finRange (s.extent dim)).foldl (fun acc j =>
      if Shape.Coord.get c dim ≤ j then
        acc + ((List.finRange (j.val + 1)).map (Fin.castLE j.isLt)).foldl (fun product i =>
            if i = Shape.Coord.get c dim then product
            else product * x (Shape.Coord.update c dim i)) (g (Shape.Coord.update c dim j))
      else acc) 0 :=
  Tensor.get_ofCoordFn _ c

/-- The Jacobian-vector product of `cumprod`. The entry at `c` adds, over the indices `i` of its
prefix in increasing order and from zero, the tangent at `i` multiplied in turn, in index order, by
the other entries of the prefix. -/
def cumprodJVP [Add α] [Mul α] [Zero α] (x dx : Tensor α s) (dim : Fin s.rank) :
    Tensor α s :=
  Tensor.ofCoordFn fun c =>
    ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
      (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun acc i =>
        acc + ((List.finRange ((Shape.Coord.get c dim).val + 1)).map
            (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl (fun product j =>
              if j = i then product else product * x (Shape.Coord.update c dim j))
            (dx (Shape.Coord.update c dim i))) 0

section ExtremaBackward

variable [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)] [Add α] [Zero α]

/-- The vector-Jacobian product of the values of `cummax` in the order `order`: from zero, each
incoming gradient entry is added at the index its value comes from in that order, in index order
along `dim`. The indices of the forward are bound once, outside the entries. -/
def cummaxBackward (x g : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s :=
  let indices := (cummax x dim order).2
  Tensor.ofCoordFn fun c => (List.finRange (s.extent dim)).foldl (fun acc j =>
    if indices (Shape.Coord.update c dim j) = Shape.Coord.get c dim then
      acc + g (Shape.Coord.update c dim j)
    else acc) 0

/-- The vector-Jacobian product of the values of `cummin` in the order `order`: from zero, each
incoming gradient entry is added at the index its value comes from in that order, in index order
along `dim`. The indices of the forward are bound once, outside the entries. -/
def cumminBackward (x g : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
    Tensor α s :=
  let indices := (cummin x dim order).2
  Tensor.ofCoordFn fun c => (List.finRange (s.extent dim)).foldl (fun acc j =>
    if indices (Shape.Coord.update c dim j) = Shape.Coord.get c dim then
      acc + g (Shape.Coord.update c dim j)
    else acc) 0

/-- An entry of `cummaxBackward` adds the incoming gradient entries routed to it. -/
theorem cummaxBackward_apply (x g : Tensor α s) (dim : Fin s.rank) (c : s.Coord)
    (order : ReduceOrder := .leftFold) :
    cummaxBackward x g dim order c = (List.finRange (s.extent dim)).foldl (fun acc j =>
      if (cummax x dim order).2 (Shape.Coord.update c dim j) = Shape.Coord.get c dim then
        acc + g (Shape.Coord.update c dim j)
      else acc) 0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of `cumminBackward` adds the incoming gradient entries routed to it. -/
theorem cumminBackward_apply (x g : Tensor α s) (dim : Fin s.rank) (c : s.Coord)
    (order : ReduceOrder := .leftFold) :
    cumminBackward x g dim order c = (List.finRange (s.extent dim)).foldl (fun acc j =>
      if (cummin x dim order).2 (Shape.Coord.update c dim j) = Shape.Coord.get c dim then
        acc + g (Shape.Coord.update c dim j)
      else acc) 0 :=
  Tensor.get_ofCoordFn _ c

end ExtremaBackward

end TorchLean.Tensor
