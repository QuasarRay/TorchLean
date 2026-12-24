/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.List.GetD
public import TorchLean.Tensor.Axes

/-!
# Row-major strides

`Shape.stride s d` is the number of entries between consecutive indices along axis `d` of a
row-major tensor of shape `s`. A flat index is the sum over the axes of each index times its stride
(`Shape.Coord.linearize_val_eq_sum`). `Shape.weightedIndex` computes such a sum, with any weights,
from the flat index itself (`Shape.weightedIndex_ofFn`), so a compiled kernel can move entries
without building coordinates. `Shape.strideWeights c w` lists the strides of `c` with a weight per
axis, so that `weightedIndex` sends a flat index of `c` to `∑ q, index q * w[q]`
(`Shape.weightedIndex_strideWeights`): the form in which every compiled strided read states its
offsets. Split before its last axis, a flat index is a row and a place in the row, and its
weighted index is the row's plus the place times the last weight (`Shape.weightedIndex_rows`), so a
loop over the rows reads each row at evenly spaced offsets. At two axes the sum over a flat index is
the double sum over the quotient and the remainder (`TorchLean.Finset.sum_range_mul`).
-/

@[expose] public section

open TorchLean.Shape (rank)

namespace TorchLean.Finset

/-- A sum below `m * n` is the double sum over the quotient and the remainder. -/
theorem sum_range_mul {M : Type*} [AddCommMonoid M] (f : ℕ → M) (m n : ℕ) :
    ∑ i ∈ Finset.range (m * n), f i =
      ∑ i ∈ Finset.range m, ∑ j ∈ Finset.range n, f (i * n + j) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]

end TorchLean.Finset

namespace TorchLean.Shape

/-- The row-major stride of axis `d` of `s`, the product of the extents after `d`, as PyTorch's
`x.stride(d)` for a contiguous `x`. At a zero extent after `d` ours is `0` and torch 2.8.0's isn't:
`torch.empty(2, 0, 3).stride()` is `(3, 3, 1)` and ours `(0, 3, 1)`, on a tensor with no entries. -/
def stride (s : Shape) (d : Fin s.rank) : Nat :=
  Shape.size (s.drop (d.val + 1))

/-- The outermost axis of `n :: s` has stride `size s`. -/
@[simp] theorem stride_cons_zero (n : Nat) (s : Shape) :
    stride (n :: s) (0 : Fin (s.rank + 1)) = Shape.size s :=
  rfl

/-- An inner axis of `n :: s` has its stride in `s`. -/
@[simp] theorem stride_cons_succ (n : Nat) (s : Shape) (d : Fin s.rank) :
    stride (n :: s) d.succ = stride s d :=
  rfl

/-- Peel a flat index from the outermost axis: an axis with tail size `size` and weight `weight`
contributes `i / size * weight`, and the rest reads `i % size`. -/
def weightedIndex : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (size, weight) :: rest, i => i / size * weight + weightedIndex rest (i % size)

namespace Coord

/-- A row-major flat index is the sum over the axes of the index along each axis times its
stride. -/
theorem linearize_val_eq_sum {s : Shape} (c : s.Coord) :
    (Coord.linearize c).val = ∑ d, (get c d).val * s.stride d := by
  induction s with
  | scalar =>
      have h := (Coord.linearize (s := []) c).isLt
      simp only [Shape.size_nil, Nat.lt_one_iff] at h
      rw [h]
      exact (Fin.sum_univ_zero _).symm
  | dim n s ih =>
      obtain ⟨i, c⟩ := c
      rw [Coord.linearize_cons_val, ih c]
      change _ = ∑ d : Fin (s.rank + 1), _
      rw [Fin.sum_univ_succ]
      simp only [get_cons_succ, stride_cons_succ]
      change _ = i.val * Shape.size s + _
      rw [Nat.mul_comm, Nat.add_comm]

end Coord

/-- `weightedIndex` with the strides of `s` and weights `w` sends a flat index to the sum over the
axes of its index along each axis times the weight of that axis. -/
theorem weightedIndex_ofFn {s : Shape} (w : Fin s.rank → Nat)
    (i : Fin (Shape.size s)) :
    weightedIndex (List.ofFn fun d => (s.stride d, w d)) i.val =
      ∑ d, (Coord.get (Coord.unlinearize i) d).val * w d := by
  rw [Coord.unlinearize_eq_unlinearizeFast]
  induction s with
  | scalar => exact (Fin.sum_univ_zero _).symm
  | dim n s ih =>
      erw [List.ofFn_succ (n := s.rank), Fin.sum_univ_succ (n := s.rank)]
      simp only [stride_cons_succ, weightedIndex]
      have hs : 0 < Shape.size s :=
        Nat.pos_of_ne_zero fun h => by
          have := i.isLt
          simp [h] at this
      erw [ih (fun d => w d.succ) ⟨i.val % Shape.size s, Nat.mod_lt _ hs⟩]
      rfl

end TorchLean.Shape

namespace TorchLean.List

/-- A sum over the members of a list without repeats is the sum over its positions, each member
read at the position `idxOf` gives it. -/
theorem sum_ite_mem_idxOf {n : Nat} {M : Type*} [AddCommMonoid M] (l : List (Fin n))
    (hl : l.Nodup) (F : Nat → Fin n → M) :
    ∑ a, (if a ∈ l then F (l.idxOf a) a else 0) = ∑ q : Fin l.length, F q l[q] := by
  rw [← Finset.sum_filter]
  have hfilter : (Finset.univ.filter (· ∈ l)) = l.toFinset := by
    ext a
    simp
  rw [hfilter, List.sum_toFinset _ hl, ← List.sum_ofFn]
  congr 1
  apply List.ext_getElem (by simp)
  intro i _ _
  simp only [List.getElem_map, List.getElem_ofFn]
  rw [hl.idxOf_getElem]
  rfl

/-- A sum over the positions of a list is the sum over `range` of the list's entries read with
`getD`. -/
theorem sum_fin_getElem {β : Type*} (l : List β) (f : β → Nat) (G : Nat → Nat) :
    ∑ q : Fin l.length, G q * f l[q] =
      ∑ q ∈ Finset.range l.length, G q * (l.map f).getD q 0 := by
  rw [← Fin.sum_univ_eq_sum_range (fun q => G q * (l.map f).getD q 0)]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [List.getD_eq_getElem _ _ (by simp), List.getElem_map]
  rfl

/-- A weighted sum over `range n` read from a list built by `ofFn` is the sum over `Fin n`. -/
theorem sum_range_getD_ofFn {n : Nat} (f : Fin n → Nat) (G : Nat → Nat) :
    ∑ q ∈ Finset.range n, G q * (List.ofFn f).getD q 0 = ∑ q : Fin n, G q * f q := by
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]

end TorchLean.List

namespace TorchLean.Shape

/-- The strides of `c`, each with the weight `w[d]` of its axis (`0` past the end of `w`): the list
`Shape.weightedIndex` reads a flat index of `c` with. -/
def strideWeights (c : Shape) (w : List Nat) : List (Nat × Nat) :=
  List.ofFn fun d : Fin c.rank => (c.stride d, w.getD d.val 0)

/-- `weightedIndex` with `strideWeights c w` sends a flat index of `c` to the sum over the axes of
its index along each axis times the weight of that axis. -/
theorem weightedIndex_strideWeights (c : Shape) (w : List Nat) (i : Fin (Shape.size c)) :
    weightedIndex (c.strideWeights w) i.val =
      ∑ q ∈ Finset.range c.length, Coord.index (Coord.unlinearize i) q * w.getD q 0 := by
  rw [strideWeights, weightedIndex_ofFn]
  simp only [Coord.val_get]
  exact Fin.sum_univ_eq_sum_range (fun q => Coord.index (Coord.unlinearize i) q * w.getD q 0) _

/-- The stride weights of `a :: c`: the size of `c` with the first weight, then those of `c` with
the other weights. -/
theorem strideWeights_cons (a : Nat) (c : Shape) (w : List Nat) :
    Shape.strideWeights (a :: c) w = (Shape.size c, w.getD 0 0) :: c.strideWeights w.tail := by
  simp only [strideWeights]
  erw [List.ofFn_succ (n := c.rank)]
  simp only [stride_cons_succ]
  congr 1
  apply List.ext_getElem (by simp)
  intro i h₁ h₂
  simp only [List.getElem_ofFn, List.getD_eq_getElem?_getD, List.getElem?_tail]
  rfl

/-- A flat index of `t ++ [n]` read with stride weights is the weighted index of its row, the index
divided by `n`, plus its place in the row times the last weight. -/
theorem weightedIndex_concat (t : Shape) (n : Nat) (w : List Nat) {o : Nat}
    (ho : o < Shape.size t * n) :
    weightedIndex ((t ++ [n]).strideWeights w) o =
      weightedIndex (t.strideWeights w) (o / n) + o % n * w.getD t.length 0 := by
  induction t generalizing w o with
  | scalar =>
      have hon : o < n := by simpa using ho
      simp [strideWeights, weightedIndex, stride, Nat.mod_eq_of_lt hon]
  | dim a t ih =>
      have hn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at ho
      have hsize : Shape.size (t ++ [n]) = Shape.size t * n := size_append_singleton t n
      rw [List.cons_append, strideWeights_cons, strideWeights_cons, weightedIndex, weightedIndex,
        hsize, ih w.tail (Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by
          rw [Shape.size_cons, Nat.mul_assoc, h, Nat.mul_zero] at ho; omega))]
      have e1 : o / (Shape.size t * n) = o / n / Shape.size t := by
        rw [Nat.div_div_eq_div_mul, Nat.mul_comm]
      have e2 : o % (Shape.size t * n) / n = o / n % Shape.size t := by
        rw [Nat.mul_comm, Nat.mod_mul_right_div_self]
      have e3 : o % (Shape.size t * n) % n = o % n := Nat.mod_mul_left_mod _ _ _
      rw [e1, e2, e3]
      simp only [List.length_cons, List.getD_eq_getElem?_getD, List.getElem?_tail]
      omega

/-- The rows of a shape: its axes but the last, and the extent of the last, `1` for no axis. -/
theorem size_eq_dropLast_mul (t : Shape) : Shape.size t = Shape.size t.dropLast * t.getLastD 1 := by
  rcases List.eq_nil_or_concat t with h | ⟨t', n, rfl⟩
  · subst h; rfl
  · rw [List.concat_eq_append, List.dropLast_concat, List.getLastD_concat, size_append_singleton]

/-- `weightedIndex_concat` for any shape, split before its last axis. -/
theorem weightedIndex_rows (t : Shape) (w : List Nat) {o : Nat} (ho : o < Shape.size t) :
    weightedIndex (t.strideWeights w) o =
      weightedIndex (Shape.strideWeights t.dropLast w) (o / t.getLastD 1) +
        o % t.getLastD 1 * w.getD (t.length - 1) 0 := by
  rcases List.eq_nil_or_concat t with h | ⟨t', n, rfl⟩
  · subst h
    simp only [List.dropLast_nil, List.getLastD_nil, Nat.div_one, Nat.mod_one, Nat.zero_mul,
      Nat.add_zero]
  · rw [List.concat_eq_append] at *
    rw [size_append_singleton] at ho
    rw [weightedIndex_concat t' n w ho, List.dropLast_concat, List.getLastD_concat]
    simp

/-- Stride weights read from a list built by `ofFn` pair each stride with its value. -/
theorem strideWeights_ofFn (c : Shape) (g : Fin c.rank → Nat) :
    Shape.strideWeights c (List.ofFn g) = List.ofFn fun d => (c.stride d, g d) := by
  simp only [strideWeights]
  congr 1
  funext d
  rw [List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]

/-! ## The index along an axis from the flat offset -/

/-- The stride of an axis times its extent divides the number of entries. -/
theorem stride_mul_extent_dvd_size : (s : Shape) → (d : Fin s.rank) →
    s.stride d * s.extent d ∣ Shape.size s
  | [], d => d.elim0
  | n :: s, ⟨0, _⟩ => by
      show Shape.size s * n ∣ n * Shape.size s
      rw [Nat.mul_comm]
  | n :: s, ⟨d + 1, h⟩ => by
      show Shape.stride s ⟨d, Nat.lt_of_succ_lt_succ h⟩ *
          Shape.extent s ⟨d, Nat.lt_of_succ_lt_succ h⟩ ∣ n * Shape.size s
      exact Dvd.dvd.mul_left (stride_mul_extent_dvd_size s ⟨d, Nat.lt_of_succ_lt_succ h⟩) n

/-- A shape with an entry has positive strides and extents. -/
theorem stride_pos_and_extent_pos {s : Shape} (d : Fin s.rank) (h : Shape.size s ≠ 0) :
    0 < s.stride d ∧ 0 < s.extent d := by
  obtain ⟨p, hp⟩ := stride_mul_extent_dvd_size s d
  have hpos : 0 < s.stride d * s.extent d := Nat.pos_of_ne_zero fun h0 => h (by rw [hp, h0]; simp)
  exact ⟨Nat.pos_of_mul_pos_right hpos, Nat.pos_of_mul_pos_left hpos⟩

namespace Coord

/-- The index of a coordinate along `d` is its flat offset divided by the stride of `d`, modulo the
extent of `d`. -/
theorem val_get_eq_div_mod : {s : Shape} → (c : s.Coord) → (d : Fin s.rank) →
    (get c d).val = (linearize c).val / s.stride d % s.extent d
  | [], _, d => d.elim0
  | n :: s, (i, c), ⟨0, _⟩ => by
      rw [linearize_cons_val]
      show i.val = ((linearize c).val + Shape.size s * i.val) / Shape.size s % n
      have hpos : 0 < Shape.size s := (linearize c).pos
      rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt (linearize c).isLt, Nat.zero_add,
        Nat.mod_eq_of_lt i.isLt]
  | n :: s, (i, c), ⟨d + 1, h⟩ => by
      have ih := val_get_eq_div_mod c ⟨d, Nat.lt_of_succ_lt_succ h⟩
      rw [linearize_cons_val]
      show (get c ⟨d, Nat.lt_of_succ_lt_succ h⟩).val =
        ((linearize c).val + Shape.size s * i.val) / Shape.stride s ⟨d, Nat.lt_of_succ_lt_succ h⟩ %
          Shape.extent s ⟨d, Nat.lt_of_succ_lt_succ h⟩
      obtain ⟨p, hp⟩ := stride_mul_extent_dvd_size s ⟨d, Nat.lt_of_succ_lt_succ h⟩
      have hst := (stride_pos_and_extent_pos ⟨d, Nat.lt_of_succ_lt_succ h⟩
        (Nat.pos_iff_ne_zero.mp (linearize c).pos)).1
      rw [show Shape.size s * i.val = Shape.stride s ⟨d, Nat.lt_of_succ_lt_succ h⟩ *
          (Shape.extent s ⟨d, Nat.lt_of_succ_lt_succ h⟩ * (p * i.val)) by
        rw [hp, Nat.mul_assoc, Nat.mul_assoc], ih, Nat.add_mul_div_left _ _ hst,
        Nat.add_mul_mod_self_left]

/-- `val_get_eq_div_mod` for the natural-number index `Coord.index`. -/
theorem index_eq_div_mod {s : Shape} (c : s.Coord) (d : Fin s.rank) :
    index c d.val = (linearize c).val / s.stride d % s.extent d := by
  rw [← val_get, val_get_eq_div_mod]

end Coord

end TorchLean.Shape
