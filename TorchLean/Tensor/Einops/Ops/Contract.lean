/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Ops.Axes
public import TorchLean.Tensor.Reduce.Order

/-!
# Contractions over named axes

`contractAxes` contracts a tensor `x` whose axes are the duplicate-free labels `XL` with a tensor
`y` whose axes are the duplicate-free labels `YL`, over the duplicate-free labels `C`, each an
axis of both. It is one `Tensor.contract`, the forward of `Op.contract`, along the pairs of
positions of the labels of `C` (`axisPairs`), in the order of `C`, with the other labels the two
share as batch pairs. The result has the axes `contractOut XL YL C`, the layout of
`Shape.contract`: the shared labels outside `C` (`batchAxes`), then the other labels of `XL`
(`dropped XL YL`), then those of `YL` (`dropped YL XL`).

`contractAxes_apply` reads an entry in every reduction order: the order's fold from zero, over the
coordinates of `C` in row-major order, of the products of the entries of `x` and `y` that `view`
reads from the entry's coordinate followed by the contracted one (`appendCoord`).
`contractLeft_eq` and `contractRight_eq` are the two reads, and `contract_shape` the layout.
-/

@[expose] public section

namespace TorchLean.Einops.OpTable

open Shape (Coord)

variable {ι : Type} (len : ι → Nat) [BEq ι] [LawfulBEq ι]

/-! ## Positions of labels -/

/-- The position of the label `a` of `L` among the axes of `L.map len`. -/
def posOf (L : List ι) (a : ι) (h : a ∈ L) : Fin (Shape.rank (L.map len)) :=
  ⟨L.idxOf a, lt_rank len (List.idxOf_lt_length_iff.mpr h)⟩

/-- The positions in `L` of the labels of `l`, in the order of `l`. -/
def positionsOf (L l : List ι) (h : ∀ a, a ∈ l → a ∈ L) :
    List (Fin (Shape.rank (L.map len))) :=
  l.pmap (posOf len L) h

/-- The label at the position of a label is that label. -/
theorem get_posOf (L : List ι) (a : ι) (h : a ∈ L) :
    L.get ((posOf len L a h).cast (rank_map len L)) = a := by
  simp only [posOf, List.get_eq_getElem, Fin.val_cast, List.getElem_idxOf]

/-- Labels of `L` at the same position are equal. -/
theorem eq_of_posOf_eq {L : List ι} {a b : ι} (ha : a ∈ L) (hb : b ∈ L)
    (h : posOf len L a ha = posOf len L b hb) : a = b := by
  rw [← get_posOf len L a ha, ← get_posOf len L b hb, h]

/-- The position of the label at a position of a duplicate-free list is that position. -/
theorem posOf_get {L : List ι} (hL : L.Nodup) (p : Fin (Shape.rank (L.map len))) :
    posOf len L (L.get (p.cast (rank_map len L))) (List.get_mem _ _) = p :=
  Fin.ext (List.get_idxOf hL _)

/-- A position of a duplicate-free `L` is among the positions of the labels of `l` exactly when its
label is in `l`. -/
theorem mem_positionsOf {L l : List ι} (hL : L.Nodup) (h : ∀ a, a ∈ l → a ∈ L)
    (p : Fin (Shape.rank (L.map len))) :
    p ∈ positionsOf len L l h ↔ L.get (p.cast (rank_map len L)) ∈ l := by
  constructor
  · intro hp
    obtain ⟨a, ha, rfl⟩ := List.mem_pmap.mp hp
    rw [get_posOf]
    exact ha
  · intro hp
    exact List.mem_pmap.mpr ⟨_, hp, posOf_get len hL p⟩

/-- The positions of the labels of a duplicate-free list are distinct. -/
theorem nodup_positionsOf {L l : List ι} (hl : l.Nodup) (h : ∀ a, a ∈ l → a ∈ L) :
    (positionsOf len L l h).Nodup :=
  hl.pmap fun _ ha _ hb e => eq_of_posOf_eq len ha hb e

/-- The place of a position of a duplicate-free `L` among the positions of the labels of `l` is the
place of its label in `l`. -/
theorem idxOf_positionsOf {L l : List ι} (hL : L.Nodup) (h : ∀ a, a ∈ l → a ∈ L)
    (p : Fin (Shape.rank (L.map len))) :
    (positionsOf len L l h).idxOf p = l.idxOf (L.get (p.cast (rank_map len L))) := by
  induction l with
  | nil => rfl
  | cons b l ih =>
      simp only [positionsOf, List.pmap_cons, List.idxOf_cons] at ih ⊢
      have e : (posOf len L b (h b List.mem_cons_self) == p) =
          (b == L.get (p.cast (rank_map len L))) := by
        by_cases hb : b = L.get (p.cast (rank_map len L))
        · subst hb
          rw [posOf_get len hL p, beq_self_eq_true, beq_self_eq_true]
        · have hne : posOf len L b (h b List.mem_cons_self) ≠ p := by
            intro e
            apply hb
            rw [← get_posOf len L b (h b List.mem_cons_self), e]
          rw [beq_false_of_ne hne, beq_false_of_ne hb]
      rw [e, ih fun a ha => h a (List.mem_cons_of_mem _ ha)]

/-- The extents at the positions of the labels of `l` are their lengths. -/
theorem map_extent_positionsOf (L l : List ι) (h : ∀ a, a ∈ l → a ∈ L) :
    (positionsOf len L l h).map (Shape.extent (L.map len)) = l.map len := by
  induction l with
  | nil => rfl
  | cons b l ih =>
      simp only [positionsOf, List.pmap_cons, List.map_cons] at ih ⊢
      rw [ih fun a ha => h a (List.mem_cons_of_mem _ ha), extent_map, get_posOf]

/-! ## Contraction over labels -/

/-- The pairs of positions in `XL` and in `YL` of the labels of `l`, in the order of `l`. -/
def axisPairs {XL YL : List ι} (l : List ι) (hX : ∀ a, a ∈ l → a ∈ XL)
    (hY : ∀ a, a ∈ l → a ∈ YL) :
    List (Fin (Shape.rank (XL.map len)) × Fin (Shape.rank (YL.map len))) :=
  l.pmap (fun a (ha : a ∈ XL ∧ a ∈ YL) => (posOf len XL a ha.1, posOf len YL a ha.2))
    fun a ha => ⟨hX a ha, hY a ha⟩

/-- The first positions of the pairs are the positions in `XL`. -/
theorem map_fst_axisPairs {XL YL : List ι} (l : List ι) (hX : ∀ a, a ∈ l → a ∈ XL)
    (hY : ∀ a, a ∈ l → a ∈ YL) :
    (axisPairs len l hX hY).map Prod.fst = positionsOf len XL l hX := by
  induction l with
  | nil => rfl
  | cons b l ih =>
      simp only [axisPairs, positionsOf, List.pmap_cons, List.map_cons] at ih ⊢
      rw [ih (fun a ha => hX a (List.mem_cons_of_mem _ ha))
        (fun a ha => hY a (List.mem_cons_of_mem _ ha))]

/-- The second positions of the pairs are the positions in `YL`. -/
theorem map_snd_axisPairs {XL YL : List ι} (l : List ι) (hX : ∀ a, a ∈ l → a ∈ XL)
    (hY : ∀ a, a ∈ l → a ∈ YL) :
    (axisPairs len l hX hY).map Prod.snd = positionsOf len YL l hY := by
  induction l with
  | nil => rfl
  | cons b l ih =>
      simp only [axisPairs, positionsOf, List.pmap_cons, List.map_cons] at ih ⊢
      rw [ih (fun a ha => hX a (List.mem_cons_of_mem _ ha))
        (fun a ha => hY a (List.mem_cons_of_mem _ ha))]

/-- The labels shared by `XL` and `YL` outside `C`, in the order of `XL`: the batch axes of a
contraction over `C`. -/
abbrev batchAxes (XL YL C : List ι) : List ι :=
  XL.filter fun a => YL.contains a && !C.contains a

/-- The axes of a contraction of `XL` with `YL` over `C`: the batch labels, then the other labels
of `XL`, then those of `YL`. -/
abbrev contractOut (XL YL C : List ι) : List ι :=
  batchAxes XL YL C ++ dropped XL YL ++ dropped YL XL

omit [LawfulBEq ι] in
/-- A batch label is a label of `XL`. -/
theorem batchAxes_subset_left {XL YL C : List ι} : ∀ a, a ∈ batchAxes XL YL C → a ∈ XL :=
  fun _ ha => (List.mem_filter.mp ha).1

/-- A label is a batch label exactly when it is in `XL` and `YL` and not in `C`. -/
theorem mem_batchAxes {XL YL C : List ι} {a : ι} :
    a ∈ batchAxes XL YL C ↔ a ∈ XL ∧ a ∈ YL ∧ a ∉ C := by
  simp [batchAxes]

/-- A batch label is a label of `YL`. -/
theorem batchAxes_subset_right {XL YL C : List ι} : ∀ a, a ∈ batchAxes XL YL C → a ∈ YL :=
  fun _ ha => (mem_batchAxes.mp ha).2.1

/-- A label of the result of a contraction is a label of one of the two sides. -/
theorem contractOut_subset {XL YL C : List ι} {a : ι} (h : a ∈ contractOut XL YL C) :
    a ∈ XL ∨ a ∈ YL := by
  simp only [contractOut, List.mem_append, mem_batchAxes, mem_dropped] at h
  rcases h with (⟨h, _⟩ | ⟨h, _⟩) | ⟨h, _⟩
  · exact .inl h
  · exact .inl h
  · exact .inr h

/-- The labels of the result of a contraction of duplicate-free sides are distinct. -/
theorem nodup_contractOut {XL YL C : List ι} (hX : XL.Nodup) (hY : YL.Nodup) :
    (contractOut XL YL C).Nodup := by
  refine List.nodup_append.mpr ⟨List.nodup_append.mpr ⟨hX.filter _, hX.filter _, ?_⟩,
    hY.filter _, ?_⟩
  · intro a ha b hb e
    subst e
    exact (mem_dropped.mp hb).2 (mem_batchAxes.mp ha).2.1
  · intro a ha b hb e
    subst e
    have hx : a ∈ XL := by
      rcases List.mem_append.mp ha with h | h
      · exact (mem_batchAxes.mp h).1
      · exact (mem_dropped.mp h).1
    exact (mem_dropped.mp hb).2 hx

section Contract

variable {XL YL C : List ι} (hX : XL.Nodup) (hY : YL.Nodup) (hC : C.Nodup)
  (hCX : ∀ a, a ∈ C → a ∈ XL) (hCY : ∀ a, a ∈ C → a ∈ YL)

include hX hC in
/-- The pairs of a contraction over `C`, with the batch pairs of the shared labels outside `C`, are
valid: each operand's paired axes are distinct and paired axes have one extent. -/
theorem contractValid :
    Shape.ContractValid (XL.map len) (YL.map len) (axisPairs len C hCX hCY)
      (axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right) where
  nodup_left := by
    rw [List.map_append, map_fst_axisPairs, map_fst_axisPairs]
    refine List.nodup_append.mpr ⟨nodup_positionsOf len (hX.filter _) _,
      nodup_positionsOf len hC _, fun p hp q hq e => ?_⟩
    obtain ⟨a, ha, rfl⟩ := List.mem_pmap.mp hp
    obtain ⟨c, hc, rfl⟩ := List.mem_pmap.mp hq
    obtain rfl := eq_of_posOf_eq len _ _ e
    exact (mem_batchAxes.mp ha).2.2 hc
  nodup_right := by
    rw [List.map_append, map_snd_axisPairs, map_snd_axisPairs]
    refine List.nodup_append.mpr ⟨nodup_positionsOf len (hX.filter _) _,
      nodup_positionsOf len hC _, fun p hp q hq e => ?_⟩
    obtain ⟨a, ha, rfl⟩ := List.mem_pmap.mp hp
    obtain ⟨c, hc, rfl⟩ := List.mem_pmap.mp hq
    obtain rfl := eq_of_posOf_eq len _ _ e
    exact (mem_batchAxes.mp ha).2.2 hc
  extent_eq p hp := by
    rcases List.mem_append.mp hp with hp | hp <;>
    · obtain ⟨a, ha, rfl⟩ := List.mem_pmap.mp hp
      rw [extent_map, extent_map, get_posOf, get_posOf]

omit hCX hCY in
/-- The axes of `XL` paired at the labels of `l` have the shape of those labels. -/
theorem shape_axisPairs (l : List ι) (hlX : ∀ a, a ∈ l → a ∈ XL) (hlY : ∀ a, a ∈ l → a ∈ YL) :
    ((axisPairs len l hlX hlY).map Prod.fst).map (Shape.extent (XL.map len)) = l.map len := by
  rw [map_fst_axisPairs, map_extent_positionsOf]

include hX hCY in
/-- The axes of `XL` outside the batch and contracted pairs are the labels of `XL` outside
`YL`. -/
theorem otherAxes_left :
    Shape.otherAxes (XL.map len)
        ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
          axisPairs len C hCX hCY).map Prod.fst) =
      positions len XL fun a => !YL.contains a := by
  rw [List.map_append, map_fst_axisPairs, map_fst_axisPairs]
  simp only [Shape.otherAxes, positions]
  refine List.filter_congr fun p _ => ?_
  have hb := mem_positionsOf len hX (batchAxes_subset_left (YL := YL) (C := C)) p
  have hc := mem_positionsOf len hX hCX p
  have ha : XL.get (p.cast (rank_map len XL)) ∈ XL := List.get_mem _ _
  by_cases hy : XL.get (p.cast (rank_map len XL)) ∈ YL
  · have hp : p ∈ positionsOf len XL (batchAxes XL YL C) batchAxes_subset_left ++
        positionsOf len XL C hCX := by
      rw [List.mem_append, hb, hc, mem_batchAxes]
      by_cases hcC : XL.get (p.cast (rank_map len XL)) ∈ C
      · exact .inr hcC
      · exact .inl ⟨ha, hy, hcC⟩
    simp only [hp, not_true_eq_false, decide_false]
    simpa using hy
  · have hp : p ∉ positionsOf len XL (batchAxes XL YL C) batchAxes_subset_left ++
        positionsOf len XL C hCX := by
      rw [List.mem_append, hb, hc, mem_batchAxes]
      rintro (⟨_, h, _⟩ | h)
      · exact hy h
      · exact hy (hCY _ h)
    simp only [hp, not_false_eq_true, decide_true]
    simpa using hy

include hY hCX in
/-- The axes of `YL` outside the batch and contracted pairs are the labels of `YL` outside
`XL`. -/
theorem otherAxes_right :
    Shape.otherAxes (YL.map len)
        ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
          axisPairs len C hCX hCY).map Prod.snd) =
      positions len YL fun a => !XL.contains a := by
  rw [List.map_append, map_snd_axisPairs, map_snd_axisPairs]
  simp only [Shape.otherAxes, positions]
  refine List.filter_congr fun p _ => ?_
  have hb := mem_positionsOf len hY (batchAxes_subset_right (XL := XL) (C := C)) p
  have hc := mem_positionsOf len hY hCY p
  have ha : YL.get (p.cast (rank_map len YL)) ∈ YL := List.get_mem _ _
  by_cases hx : YL.get (p.cast (rank_map len YL)) ∈ XL
  · have hp : p ∈ positionsOf len YL (batchAxes XL YL C) batchAxes_subset_right ++
        positionsOf len YL C hCY := by
      rw [List.mem_append, hb, hc, mem_batchAxes]
      by_cases hcC : YL.get (p.cast (rank_map len YL)) ∈ C
      · exact .inr hcC
      · exact .inl ⟨hx, ha, hcC⟩
    simp only [hp, not_true_eq_false, decide_false]
    simpa using hx
  · have hp : p ∉ positionsOf len YL (batchAxes XL YL C) batchAxes_subset_right ++
        positionsOf len YL C hCY := by
      rw [List.mem_append, hb, hc, mem_batchAxes]
      rintro (⟨h, _, _⟩ | h)
      · exact hx h
      · exact hx (hCX _ h)
    simp only [hp, not_false_eq_true, decide_true]
    simpa using hx

include hX hCY in
/-- The other axes of `XL` have the shape of its labels outside `YL`. -/
theorem eraseAxes_left :
    Shape.eraseAxes (XL.map len)
        ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
          axisPairs len C hCX hCY).map Prod.fst) = (dropped XL YL).map len := by
  rw [Shape.eraseAxes, otherAxes_left len hX hCX hCY, map_extent_positions]

include hY hCX in
/-- The other axes of `YL` have the shape of its labels outside `XL`. -/
theorem eraseAxes_right :
    Shape.eraseAxes (YL.map len)
        ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
          axisPairs len C hCX hCY).map Prod.snd) = (dropped YL XL).map len := by
  rw [Shape.eraseAxes, otherAxes_right len hY hCX hCY, map_extent_positions]

include hX hY in
/-- The layout of `Shape.contract` along these pairs is that of the labels
`contractOut XL YL C`. -/
theorem contract_shape :
    (contractOut XL YL C).map len =
      Shape.contract (XL.map len) (YL.map len) (axisPairs len C hCX hCY)
        (axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right) := by
  rw [Shape.contract, eraseAxes_left len hX hCX hCY, eraseAxes_right len hY hCX hCY,
    shape_axisPairs]
  simp only [contractOut, List.map_append]

/-- The contraction of `x`, at the axes `XL`, with `y`, at the axes `YL`, over the labels `C` in
the order `order`: one `Tensor.contract` along the pairs of positions of the labels of `C`, with
the shared labels outside `C` as batch pairs. -/
def contractAxes {α : Type} [Storage α] [Add α] [Mul α] [Zero α] (x : Tensor α (XL.map len))
    (y : Tensor α (YL.map len)) (order : Tensor.ReduceOrder := .leftFold) :
    Tensor α ((contractOut XL YL C).map len) :=
  Tensor.contract x y (axisPairs len C hCX hCY)
    (axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right) _
    (contractValid len hX hC hCX hCY) (contract_shape len hX hY hCX hCY) order

/-- Every label of `XL` is a label of the result or of `C`. -/
theorem left_subset_out : ∀ a, a ∈ XL → a ∈ contractOut XL YL C ++ C := by
  intro a ha
  simp only [contractOut, List.mem_append, mem_batchAxes, mem_dropped]
  by_cases hc : a ∈ C
  · exact .inr hc
  · by_cases hy : a ∈ YL
    · exact .inl (.inl (.inl ⟨ha, hy, hc⟩))
    · exact .inl (.inl (.inr ⟨ha, hy⟩))

/-- Every label of `YL` is a label of the result or of `C`. -/
theorem right_subset_out : ∀ a, a ∈ YL → a ∈ contractOut XL YL C ++ C := by
  intro a ha
  simp only [contractOut, List.mem_append, mem_batchAxes, mem_dropped]
  by_cases hc : a ∈ C
  · exact .inr hc
  · by_cases hx : a ∈ XL
    · exact .inl (.inl (.inl ⟨hx, ha, hc⟩))
    · exact .inl (.inr ⟨ha, hx⟩)

include hCX hCY in
/-- A label of `XL` or `YL` is a label of the result exactly when it is not in `C`. -/
theorem mem_contractOut {a : ι} (ha : a ∈ XL ∨ a ∈ YL) :
    a ∈ contractOut XL YL C ↔ a ∉ C := by
  simp only [contractOut, List.mem_append, mem_batchAxes, mem_dropped]
  constructor
  · rintro ((⟨_, _, h⟩ | ⟨hx, hy⟩) | ⟨hy, hx⟩) hc
    · exact h hc
    · exact hy (hCY _ hc)
    · exact hx (hCX _ hc)
  · intro hc
    by_cases hx : a ∈ XL <;> by_cases hy : a ∈ YL
    · exact .inl (.inl ⟨hx, hy, hc⟩)
    · exact .inl (.inr ⟨hx, hy⟩)
    · exact .inr ⟨hy, hx⟩
    · exact absurd ha (by simp [hx, hy])

include hX hY in
/-- The coordinate of `x` that the contraction reads at the output coordinate `o` and the
contracted coordinate `r` is the view of `o` followed by `r`. -/
theorem contractLeft_eq (o : Coord ((contractOut XL YL C).map len)) (r : Coord (C.map len)) :
    Shape.contractLeft (XL.map len) (YL.map len) (axisPairs len C hCX hCY)
        (axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right)
        (Coord.reindexEq (contract_shape len hX hY hCX hCY) o)
        (Coord.reindexEq (shape_axisPairs len C hCX hCY).symm r) =
      view len left_subset_out (appendCoord len o r) := by
  apply Coord.ext_index
  intro k hk
  have hk' : k < XL.length := lt_of_lt_of_eq hk (rank_map len XL)
  have hmem : XL.get ⟨k, hk'⟩ ∈ XL := List.get_mem _ _
  have hBl : (((axisPairs len (batchAxes XL YL C) batchAxes_subset_left
      batchAxes_subset_right).map Prod.fst).map (Shape.extent (XL.map len))).length =
      (batchAxes XL YL C).length := by
    rw [shape_axisPairs, List.length_map]
  have hEl : (Shape.eraseAxes (XL.map len)
      ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
        axisPairs len C hCX hCY).map Prod.fst)).length = (dropped XL YL).length := by
    rw [eraseAxes_left len hX hCX hCY, List.length_map]
  have hC' := mem_positionsOf len hX hCX ⟨k, hk⟩
  have hB' := mem_positionsOf len hX (batchAxes_subset_left (YL := YL) (C := C)) ⟨k, hk⟩
  have iC := idxOf_positionsOf len hX hCX ⟨k, hk⟩
  have iB := idxOf_positionsOf len hX (batchAxes_subset_left (YL := YL) (C := C)) ⟨k, hk⟩
  have iO : (positions len XL fun a => !YL.contains a).idxOf ⟨k, hk⟩ =
      (dropped XL YL).idxOf (XL.get ⟨k, hk'⟩) :=
    idxOf_positions len hX _ _
  rw [← otherAxes_left len hX hCX hCY] at iO
  rw [← map_fst_axisPairs len C hCX hCY] at hC' iC
  rw [← map_fst_axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right]
    at hB' iB
  simp only [Fin.cast_mk] at hC' hB' iC iB iO
  rw [index_view, dite_eq_left hk', index_appendCoord_idxOf]
  simp only [Shape.contractLeft]
  rw [Coord.index_ofFun, dite_eq_left hk]
  by_cases hc : XL.get ⟨k, hk'⟩ ∈ C
  · rw [dite_eq_left (hC'.mpr hc),
      ite_eq_right ((mem_contractOut hCX hCY (Or.inl hmem)).not.mpr (not_not.mpr hc))]
    simp only [iC, Coord.index_reindexEq]
  · rw [dite_eq_right (hC'.not.mpr hc),
      ite_eq_left ((mem_contractOut hCX hCY (Or.inl hmem)).mpr hc)]
    by_cases hy : XL.get ⟨k, hk'⟩ ∈ YL
    · have hb : XL.get ⟨k, hk'⟩ ∈ batchAxes XL YL C := mem_batchAxes.mpr ⟨hmem, hy, hc⟩
      rw [dite_eq_left (hB'.mpr hb)]
      simp only [iB]
      have hlt : (batchAxes XL YL C).idxOf (XL.get ⟨k, hk'⟩) < (batchAxes XL YL C).length :=
        List.idxOf_lt_length_iff.mpr hb
      erw [Coord.index_appendEquiv_fst, Coord.index_appendEquiv_fst, Coord.index_reindexEq]
      · simp only [contractOut]
        rw [List.idxOf_append_of_mem (List.mem_append_left _ hb), List.idxOf_append_of_mem hb]
      all_goals simp only [List.length_append, hBl, hEl]
      all_goals omega
    · have hb : XL.get ⟨k, hk'⟩ ∉ batchAxes XL YL C := fun h => hy (mem_batchAxes.mp h).2.1
      have hd : XL.get ⟨k, hk'⟩ ∈ dropped XL YL := mem_dropped.mpr ⟨hmem, hy⟩
      rw [dite_eq_right (hB'.not.mpr hb)]
      simp only [iO]
      have hlt : (dropped XL YL).idxOf (XL.get ⟨k, hk'⟩) < (dropped XL YL).length :=
        List.idxOf_lt_length_iff.mpr hd
      erw [Coord.index_appendEquiv_snd, Coord.index_appendEquiv_fst, Coord.index_reindexEq]
      · simp only [contractOut]
        rw [List.idxOf_append_of_mem (List.mem_append_right _ hd),
          List.idxOf_append_of_notMem hb, hBl, Nat.add_comm]
      simp only [List.length_append, hBl, hEl]
      omega

include hX hY hC in
/-- The coordinate of `y` that the contraction reads at the output coordinate `o` and the
contracted coordinate `r` is the view of `o` followed by `r`. -/
theorem contractRight_eq (o : Coord ((contractOut XL YL C).map len)) (r : Coord (C.map len)) :
    (contractValid len hX hC hCX hCY).contractRight
        (Coord.reindexEq (contract_shape len hX hY hCX hCY) o)
        (Coord.reindexEq (shape_axisPairs len C hCX hCY).symm r) =
      view len right_subset_out (appendCoord len o r) := by
  apply Coord.ext_index
  intro k hk
  have hk' : k < YL.length := lt_of_lt_of_eq hk (rank_map len YL)
  have hmem : YL.get ⟨k, hk'⟩ ∈ YL := List.get_mem _ _
  have hBl : (((axisPairs len (batchAxes XL YL C) batchAxes_subset_left
      batchAxes_subset_right).map Prod.fst).map (Shape.extent (XL.map len))).length =
      (batchAxes XL YL C).length := by
    rw [shape_axisPairs, List.length_map]
  have hEl : (Shape.eraseAxes (XL.map len)
      ((axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right ++
        axisPairs len C hCX hCY).map Prod.fst)).length = (dropped XL YL).length := by
    rw [eraseAxes_left len hX hCX hCY, List.length_map]
  have hC' := mem_positionsOf len hY hCY ⟨k, hk⟩
  have hB' := mem_positionsOf len hY (batchAxes_subset_right (XL := XL) (C := C)) ⟨k, hk⟩
  have iC := idxOf_positionsOf len hY hCY ⟨k, hk⟩
  have iB := idxOf_positionsOf len hY (batchAxes_subset_right (XL := XL) (C := C)) ⟨k, hk⟩
  have iO : (positions len YL fun a => !XL.contains a).idxOf ⟨k, hk⟩ =
      (dropped YL XL).idxOf (YL.get ⟨k, hk'⟩) :=
    idxOf_positions len hY _ _
  rw [← otherAxes_right len hY hCX hCY] at iO
  rw [← map_snd_axisPairs len C hCX hCY] at hC' iC
  rw [← map_snd_axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right]
    at hB' iB
  simp only [Fin.cast_mk] at hC' hB' iC iB iO
  rw [index_view, dite_eq_left hk', index_appendCoord_idxOf]
  simp only [Shape.ContractValid.contractRight]
  rw [Coord.index_ofFun, dite_eq_left hk]
  by_cases hc : YL.get ⟨k, hk'⟩ ∈ C
  · rw [dite_eq_left (hC'.mpr hc),
      ite_eq_right ((mem_contractOut hCX hCY (Or.inr hmem)).not.mpr (not_not.mpr hc))]
    simp only [iC, Coord.index_reindexEq]
  · rw [dite_eq_right (hC'.not.mpr hc),
      ite_eq_left ((mem_contractOut hCX hCY (Or.inr hmem)).mpr hc)]
    by_cases hx : YL.get ⟨k, hk'⟩ ∈ XL
    · have hb : YL.get ⟨k, hk'⟩ ∈ batchAxes XL YL C := mem_batchAxes.mpr ⟨hx, hmem, hc⟩
      rw [dite_eq_left (hB'.mpr hb)]
      simp only [iB]
      have hlt : (batchAxes XL YL C).idxOf (YL.get ⟨k, hk'⟩) < (batchAxes XL YL C).length :=
        List.idxOf_lt_length_iff.mpr hb
      erw [Coord.index_appendEquiv_fst, Coord.index_appendEquiv_fst, Coord.index_reindexEq]
      · simp only [contractOut]
        rw [List.idxOf_append_of_mem (List.mem_append_left _ hb), List.idxOf_append_of_mem hb]
      all_goals simp only [List.length_append, hBl, hEl]
      all_goals omega
    · have hb : YL.get ⟨k, hk'⟩ ∉ batchAxes XL YL C := fun h => hx (mem_batchAxes.mp h).1
      have hd : YL.get ⟨k, hk'⟩ ∈ dropped YL XL := mem_dropped.mpr ⟨hmem, hx⟩
      have hnd : YL.get ⟨k, hk'⟩ ∉ dropped XL YL := fun h => hx (mem_dropped.mp h).1
      rw [dite_eq_right (hB'.not.mpr hb)]
      simp only [iO]
      have hbd : YL.get ⟨k, hk'⟩ ∉ batchAxes XL YL C ++ dropped XL YL := by
        rw [List.mem_append]
        exact fun h => h.elim hb hnd
      erw [Coord.index_appendEquiv_snd, Coord.index_reindexEq]
      simp only [contractOut]
      rw [List.idxOf_append_of_notMem hbd, List.length_append, List.length_append, hBl, hEl,
        Nat.add_comm]

include hX hY hC in
/-- In every order, an entry of `contractAxes` at `o` is the order's fold from zero, over the
coordinates `r` of the labels of `C` in row-major order, of the products of the entry of `x` and the
entry of `y` that `view` reads from `o` followed by `r`. -/
theorem contractAxes_apply {α : Type} [Storage α] [Add α] [Mul α] [Zero α]
    (x : Tensor α (XL.map len)) (y : Tensor α (YL.map len)) (order : Tensor.ReduceOrder)
    (o : Coord ((contractOut XL YL C).map len)) :
    contractAxes len hX hY hC hCX hCY x y order o =
      order.fold (Shape.size (C.map len)) (· + ·) 0 fun i =>
        x (view len left_subset_out (appendCoord len o (Coord.unlinearize i))) *
          y (view len right_subset_out (appendCoord len o (Coord.unlinearize i))) := by
  rw [contractAxes, Tensor.contract_apply_eq_fold]
  have hS := shape_axisPairs len C hCX hCY
  have e : ∀ {n m : Nat} (h : n = m) (v : Fin n → α),
      order.fold n (· + ·) 0 v = order.fold m (· + ·) 0 fun i => v (Fin.cast h.symm i) := by
    intro n m h v
    subst h
    rfl
  rw [e (congrArg Shape.size hS)]
  congr 1
  funext i
  rw [unlinearize_cast hS.symm, contractLeft_eq len hX hY hCX hCY,
    contractRight_eq len hX hY hC hCX hCY]

/-- `contractAxes` is the cast of `Tensor.contract` at its computed shape, the forward of
`Op.contract`. -/
theorem contractAxes_eq_castShape {α : Type} [Storage α] [Add α] [Mul α] [Zero α]
    (x : Tensor α (XL.map len)) (y : Tensor α (YL.map len)) (order : Tensor.ReduceOrder) :
    contractAxes len hX hY hC hCX hCY x y order =
      Tensor.castShape (Tensor.contract x y (axisPairs len C hCX hCY)
        (axisPairs len (batchAxes XL YL C) batchAxes_subset_left batchAxes_subset_right) _
        (contractValid len hX hC hCX hCY) rfl order) (contract_shape len hX hY hCX hCY).symm := by
  rw [contractAxes]
  generalize (contract_shape len hX hY hCX hCY) = e
  generalize (contractOut XL YL C).map len = out at e ⊢
  subst e
  rfl

end Contract

end TorchLean.Einops.OpTable
