/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Sort
import all Init.Data.List.Sort.Basic

/-!
# The tie rules of sort and topk

`Tensor.sort` is a stable sort and `Tensor.topk` is its prefix, so each has one tie rule: entries
of one value keep their input order, and `topk` keeps the tied entries of lower index. For every
shape, axis and direction, with every entry of the fiber equal to itself and a real reading of the
entries that reflects their strict order, as `Tensor.sort_fst_le` asks:

* `sortLE_iff`: `sort` may keep `a` before `b` exactly when `a` reads no larger than `b`, or no
  smaller for a descending sort;
* `sort_snd_lt_of_tie`: two positions `p < q` of a fiber whose sorted values read the same hold
  indices `i < j`;
* `topk_snd_lt_of_tie`: the same for the positions `topk` keeps.
-/

@[expose] public section

namespace TorchLean.Tensor

universe u

variable {α : Type u} [Storage α] {s : Shape} [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)]

omit [Storage α] in
/-- **What `sort` may keep in order**: with `a` and `b` equal to themselves and a reading that
reflects their strict order, `sortLE` keeps `a` before `b` exactly when `a` reads no larger than
`b`, and for a descending sort no smaller. -/
theorem sortLE_iff (descending : Bool) {a b : α} (observe : α → ℝ) (ha : (a == a) = true)
    (hb : (b == b) = true) (horder : ∀ x y, x = a ∨ x = b → y = a ∨ y = b →
      (x > y ↔ observe x > observe y)) :
    sortLE descending a b = true ↔
      bif descending then observe b ≤ observe a else observe a ≤ observe b := by
  cases descending
  · simp only [sortLE, ha, hb, Bool.not_true, Bool.false_or, Bool.true_and, Bool.cond_false,
      Bool.not_eq_true', decide_eq_false_iff_not]
    exact (not_congr (horder a b (.inl rfl) (.inr rfl))).trans not_lt
  · simp only [sortLE, ha, hb, Bool.not_true, Bool.false_or, Bool.true_and, Bool.cond_true,
      Bool.not_eq_true', decide_eq_false_iff_not]
    exact (not_congr (horder b a (.inr rfl) (.inl rfl))).trans not_lt

/-- **`sort` is stable**: along a fiber whose entries equal themselves, with a real reading of them
that reflects their strict order, two positions `p < q` whose sorted values read the same hold
indices in input order. -/
theorem sort_snd_lt_of_tie (x : Tensor α s) (dim : Fin s.rank) (descending : Bool) (c : s.Coord)
    (observe : α → ℝ)
    (hself : ∀ j, (x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) = true)
    (horder : ∀ i j, x (Shape.Coord.update c dim i) > x (Shape.Coord.update c dim j) ↔
      observe (x (Shape.Coord.update c dim i)) > observe (x (Shape.Coord.update c dim j)))
    {p q : Fin (s.extent dim)} (hpq : p < q)
    (htie : observe ((sort x dim descending).1 (Shape.Coord.update c dim p)) =
      observe ((sort x dim descending).1 (Shape.Coord.update c dim q))) :
    (sort x dim descending).2 (Shape.Coord.update c dim p) <
      (sort x dim descending).2 (Shape.Coord.update c dim q) := by
  let le : Fin (s.extent dim) → Fin (s.extent dim) → Bool := fun i j =>
    sortLE descending (x (Shape.Coord.update c dim i)) (x (Shape.Coord.update c dim j))
  have hle : ∀ i j, le i j = true ↔ bif descending then
      observe (x (Shape.Coord.update c dim j)) ≤ observe (x (Shape.Coord.update c dim i))
      else observe (x (Shape.Coord.update c dim i)) ≤ observe (x (Shape.Coord.update c dim j)) :=
    fun i j => sortLE_iff descending observe (hself i) (hself j) fun a b ha hb => by
      rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> exact horder _ _
  have trans : ∀ a b d, le a b → le b d → le a d := fun a b d hab hbd => by
    rw [hle] at hab hbd ⊢
    cases descending
    · exact le_trans hab hbd
    · exact le_trans hbd hab
  have total : ∀ a b, (le a b || le b a) = true := fun a b => by
    rcases le_total (observe (x (Shape.Coord.update c dim a)))
      (observe (x (Shape.Coord.update c dim b))) with hab | hba
    · cases descending
      · exact Bool.or_eq_true_iff.mpr (.inl ((hle a b).mpr hab))
      · exact Bool.or_eq_true_iff.mpr (.inr ((hle b a).mpr hab))
    · cases descending
      · exact Bool.or_eq_true_iff.mpr (.inr ((hle b a).mpr hba))
      · exact Bool.or_eq_true_iff.mpr (.inl ((hle a b).mpr hba))
  -- the sorted indices are the first components of the stable merge sort of the indexed list
  let M := ((List.finRange (s.extent dim)).zipIdx).mergeSort (List.zipIdxLE le)
  have hM : M.map (·.1) = (List.finRange (s.extent dim)).mergeSort le := List.mergeSort_zipIdx
  have hpair : M.Pairwise fun a b => List.zipIdxLE le a b = true :=
    List.pairwise_mergeSort (List.zipIdxLE_trans trans) (List.zipIdxLE_total total) _
  have hidx : ∀ e ∈ M, e.2 = e.1.val := fun e he => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 ((List.mem_mergeSort).1 he)
    simp
  have hlen : M.length = s.extent dim := by simp [M]
  have hget : ∀ (r : Fin (s.extent dim)), (sort x dim descending).2 (Shape.Coord.update c dim r) =
      (M[r.val]'(by rw [hlen]; exact r.isLt)).1 := fun r => by
    rw [sort_snd_apply]
    simp only [Shape.Coord.get_update_self, Shape.Coord.update_update]
    have := List.getElem_of_eq hM.symm (by simp : r.val < _)
    rw [List.getElem_map] at this
    exact this
  have hval : ∀ (r : Fin (s.extent dim)), (sort x dim descending).1 (Shape.Coord.update c dim r) =
      x (Shape.Coord.update c dim (M[r.val]'(by rw [hlen]; exact r.isLt)).1) := fun r => by
    rw [sort_fst_apply, Shape.Coord.update_update, hget]
  have hz := List.pairwise_iff_getElem.mp hpair p.val q.val (by rw [hlen]; exact p.isLt)
    (by rw [hlen]; exact q.isLt) hpq
  rw [hval, hval] at htie
  have hlpq : le (M[p.val]'(by rw [hlen]; exact p.isLt)).1 (M[q.val]'(by rw [hlen]; exact q.isLt)).1
      = true := by
    rw [hle]; cases descending <;> simp [htie]
  have hlqp : le (M[q.val]'(by rw [hlen]; exact q.isLt)).1 (M[p.val]'(by rw [hlen]; exact p.isLt)).1
      = true := by
    rw [hle]; cases descending <;> simp [htie]
  simp only [List.zipIdxLE, hlpq, hlqp, ↓reduceIte, decide_eq_true_eq] at hz
  rw [hidx _ (List.getElem_mem _), hidx _ (List.getElem_mem _)] at hz
  rw [hget, hget]
  have hne :
      (M[p.val]'(by rw [hlen]; exact p.isLt)).1 ≠ (M[q.val]'(by rw [hlen]; exact q.isLt)).1 := by
    intro heq
    have hnd : (M.map (·.1)).Nodup := by
      rw [hM]; exact (List.mergeSort_perm _ _).nodup_iff.2 (List.nodup_finRange _)
    have := (List.Nodup.getElem_inj_iff hnd (i := p.val) (j := q.val) (hi := by simp [hlen])
      (hj := by simp [hlen])).1 (by simpa using heq)
    omega
  exact Fin.lt_def.2 (lt_of_le_of_ne hz fun h => hne (Fin.ext h))

/-- **`topk` keeps ties in input order**: it is the prefix of the stable sort along `dim`
(`topk_fst`, `topk_snd`), so two kept positions `p < q` of a fiber whose values read the same hold
indices in input order, and a tied entry `topk` leaves out comes after every one it keeps
(`sort_snd_lt_of_tie` at a position past `k`). -/
theorem topk_snd_lt_of_tie (x : Tensor α s) (k : Nat) (dim : Fin s.rank) (h : k ≤ s.extent dim)
    (largest : Bool) (c : s.Coord) (observe : α → ℝ)
    (hself : ∀ j, (x (Shape.Coord.update c dim j) == x (Shape.Coord.update c dim j)) = true)
    (horder : ∀ i j, x (Shape.Coord.update c dim i) > x (Shape.Coord.update c dim j) ↔
      observe (x (Shape.Coord.update c dim i)) > observe (x (Shape.Coord.update c dim j)))
    {p q : Fin k} (hpq : p < q)
    (htie : observe ((topk x k dim h largest).1 (Shape.prefixCoord s dim k c p)) =
      observe ((topk x k dim h largest).1 (Shape.prefixCoord s dim k c q))) :
    (topk x k dim h largest).2 (Shape.prefixCoord s dim k c p) <
      (topk x k dim h largest).2 (Shape.prefixCoord s dim k c q) := by
  have hv : Shape.SliceValid s [dim] [0] [k] [1] := by
    simpa using Shape.sliceValid_singleton s dim 0 k (by simpa using h)
  rw [topk_fst x k dim h largest hv, slice_prefixCoord _ dim k h hv,
    slice_prefixCoord _ dim k h hv] at htie
  rw [topk_snd x k dim h largest hv, slice_prefixCoord _ dim k h hv,
    slice_prefixCoord _ dim k h hv]
  exact sort_snd_lt_of_tie x dim largest c observe hself horder ((Fin.castLE_lt_castLE_iff h).2 hpq)
    htie

end TorchLean.Tensor
