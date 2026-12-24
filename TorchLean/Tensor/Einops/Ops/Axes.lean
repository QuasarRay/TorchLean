/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.AxisTuple
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Rep.Fiber.Axis

/-!
# Axis lists as operators of the table

The lowering of einops to the operator table (`TorchLean.Tensor.Einops.Ops.Transform`,
`TorchLean.Tensor.Einops.Ops.Contract`, `TorchLean.Tensor.Einops.Ops.Einsum`,
`TorchLean.Tensor.Einops.Ops.Pack`) works on tensors whose
axes are named by a duplicate-free list `L` of labels, at the shape `L.map len`. This module states
once how the movement operators of the table act on such tensors.

* `view h` is the coordinate map from the axes `dst` to the axes `src`, for `src ⊆ dst`: the
  coordinate of `src` that `AxisTuple.select` reads from a coordinate of `dst`. Every einops
  denotation is a pull along such maps, composed with reshapes.
* `axisPerm` is the permutation of positions taking the axes `src` to a reordering `dst`, and
  `permute_axisPerm` proves that `Tensor.permute` along it is the pull along `view`.
* `placement` places the axes `src` among the axes `dst` of which `src` is a sublist.
  `broadcastDims_placement` proves that it is a valid broadcast (`Shape.BroadcastDims`: strictly
  increasing, extents equal), and `broadcast_placement` that `Tensor.broadcast` along it is the pull
  along `view`.
* `positions L q` lists the positions of the labels of `L` that satisfy `q`, the axis list of a
  reduction, and `idxOf_positions` reads a position's place in it as its label's place in
  `L.filter q`.
* `index_view` and `index_coordEquiv_symm` read the indices of these coordinates, the form in which
  the operators of the table (`Shape.reduceSource`, `Tensor.broadcastSource`) are stated;
  `index_view_idxOf` reads them by label, and `view_congr` says that coordinates with the same index
  along every label of `src` read the same coordinate of `src`. `appendCoord` joins the
  coordinates of two lists of labels.
* `permuteAxes`, `broadcastAxes` and `broadcastSameRank` are `Tensor.permute` along `axisPerm`,
  `Tensor.broadcast` along `placement` and the same-rank `Tensor.broadcast`, each leaving its input
  as it is when the two sides are equal, so a step that moves nothing copies nothing;
  `permuteAxes_eq`, `broadcastAxes_eq` and `broadcastSameRank_eq` read them as pulls. They hold at
  scalars in every universe, as the movement operators do.
* `reduceAxes` reduces from the labels `L` to the labels `K ⊆ L` in any order, and
  `reduceAxes_apply` reads its entries.
* `labelWeight u lab a` is the weight of the label `a` in the flat offset of a tensor of shape `u`
  whose axis `p` carries the label `lab p`: the sum of the strides of the axes labelled `a` whose
  extent is not one. `sum_labelWeight` proves once that a read of such a tensor, where each label
  takes one index and an axis of extent one the index zero, has the flat offset of the weighted
  indices with these weights, split between two lists of labels: the offsets of every labelled read
  of the einsum's compiled loop.
-/

@[expose] public section

namespace TorchLean.Einops.OpTable

open Shape (Coord)

universe u

variable {ι : Type} (len : ι → Nat)

/-- The rank of the shape of an axis list is its length. -/
theorem rank_map (L : List ι) : Shape.rank (L.map len) = L.length := by
  rw [Shape.rank_eq_length, List.length_map]

/-- The extent of axis `p` of the shape of an axis list is the length of its label. -/
theorem extent_map (L : List ι) (p : Fin (Shape.rank (L.map len))) :
    Shape.extent (L.map len) p = len (L.get (p.cast (rank_map len L))) := by
  simp [Shape.extent]

/-- Entry `i` of the tuple of a coordinate is the coordinate's index along axis `i`. -/
theorem index_coordEquiv : (L : List ι) → (c : Coord (L.map len)) → (i : Fin L.length) →
    ((AxisTuple.coordEquiv len L c) i).val = Coord.index c i.val
  | [], _, i => i.elim0
  | _ :: _, _, ⟨0, _⟩ => rfl
  | _ :: L, c, ⟨k + 1, h⟩ => index_coordEquiv L c.2 ⟨k, Nat.lt_of_succ_lt_succ h⟩

/-- The indices of the coordinate of a tuple are its entries, and `0` past the last axis. -/
theorem index_coordEquiv_symm (L : List ι) (t : AxisTuple len L) (k : Nat) :
    Coord.index ((AxisTuple.coordEquiv len L).symm t) k =
      if h : k < L.length then (t ⟨k, h⟩).val else 0 := by
  split_ifs with h
  · have := index_coordEquiv len L ((AxisTuple.coordEquiv len L).symm t) ⟨k, h⟩
    rw [Equiv.apply_symm_apply] at this
    exact this.symm
  · exact Coord.index_of_rank_le _ (by rw [rank_map]; omega)

/-- Entries of a tuple at positions with equal values are equal. -/
theorem tuple_val_congr {M : List ι} (t : AxisTuple len M) {i j : Fin M.length}
    (h : i.val = j.val) : (t i).val = (t j).val := by
  obtain rfl : i = j := Fin.ext h
  rfl

variable [BEq ι] [LawfulBEq ι]

/-- The tuple of `src` that `select` reads from a tuple of `dst`: the entry of the first occurrence
of each label. -/
theorem select_val {src dst : List ι} (h : ∀ a, a ∈ src → a ∈ dst) (t : AxisTuple len dst)
    (i : Fin src.length) :
    ((AxisTuple.select h t) i).val =
      (t ⟨dst.idxOf (src.get i), List.idxOf_lt_length_iff.mpr (h _ (List.get_mem src i))⟩).val :=
  rfl

/-- The coordinate of the axes `src` read from a coordinate of the axes `dst`, for `src ⊆ dst`: the
coordinate whose index along each label is the index of `dst` along that label. -/
def view {src dst : List ι} (h : ∀ a, a ∈ src → a ∈ dst) (c : Coord (dst.map len)) :
    Coord (src.map len) :=
  (AxisTuple.coordEquiv len src).symm (AxisTuple.select h (AxisTuple.coordEquiv len dst c))

/-- The indices of `view h c`: along label `src[k]`, the index of `c` along that label in `dst`. -/
theorem index_view {src dst : List ι} (h : ∀ a, a ∈ src → a ∈ dst) (c : Coord (dst.map len))
    (k : Nat) :
    Coord.index (view len h c) k =
      if hk : k < src.length then Coord.index c (dst.idxOf (src.get ⟨k, hk⟩)) else 0 := by
  rw [view, index_coordEquiv_symm]
  split_ifs with hk
  · rw [select_val, index_coordEquiv]
  · rfl

/-- Reading `src` from `mid` after `mid` from `dst` reads `src` from `dst`. -/
theorem view_view {src mid dst : List ι} (h₁ : ∀ a, a ∈ src → a ∈ mid)
    (h₂ : ∀ a, a ∈ mid → a ∈ dst) (c : Coord (dst.map len)) :
    view len h₁ (view len h₂ c) = view len (fun a ha => h₂ a (h₁ a ha)) c := by
  simp only [view, Equiv.apply_symm_apply, AxisTuple.select_comp]

/-- Reading a list from itself is the identity, for a duplicate-free list. -/
theorem view_self {L : List ι} (hL : L.Nodup) (c : Coord (L.map len)) :
    view len (fun _ h => h) c = c := by
  simp only [view, AxisTuple.select_self hL, Equiv.symm_apply_apply]

/-- Along a label of `src`, `view h c` has the index of `c` along that label in `dst`. -/
theorem index_view_idxOf {src dst : List ι} (h : ∀ a, a ∈ src → a ∈ dst)
    (c : Coord (dst.map len)) {a : ι} (ha : a ∈ src) :
    Coord.index (view len h c) (src.idxOf a) = Coord.index c (dst.idxOf a) := by
  rw [index_view, dite_eq_left (List.idxOf_lt_length_iff.mpr ha)]
  simp only [List.get_eq_getElem, List.getElem_idxOf]

/-- Coordinates with the same index along every label of `src`, each in its own list, read the
same coordinate of `src`. -/
theorem view_congr {src dst dst' : List ι} (h : ∀ a, a ∈ src → a ∈ dst)
    (h' : ∀ a, a ∈ src → a ∈ dst') (c : Coord (dst.map len)) (c' : Coord (dst'.map len))
    (hc : ∀ a, a ∈ src → Coord.index c (dst.idxOf a) = Coord.index c' (dst'.idxOf a)) :
    view len h c = view len h' c' := by
  apply Coord.ext_index
  intro k hk
  have hk' : k < src.length := lt_of_lt_of_eq hk (rank_map len src)
  rw [index_view, index_view, dite_eq_left hk', dite_eq_left hk']
  exact hc _ (List.get_mem _ _)

omit [BEq ι] [LawfulBEq ι] in
/-- The coordinate of the axes `M ++ N` with the indices of `o`, then those of `r`. -/
def appendCoord {M N : List ι} (o : Coord (M.map len)) (r : Coord (N.map len)) :
    Coord ((M ++ N).map len) :=
  Coord.reindexEq List.map_append.symm ((Coord.appendEquiv (M.map len) (N.map len)).symm (o, r))

omit [BEq ι] [LawfulBEq ι] in
/-- The indices of `appendCoord o r`: those of `o`, then those of `r`. -/
theorem index_appendCoord {M N : List ι} (o : Coord (M.map len)) (r : Coord (N.map len))
    (k : Nat) :
    Coord.index (appendCoord len o r) k =
      if k < M.length then Coord.index o k else Coord.index r (k - M.length) := by
  rw [appendCoord, Coord.index_reindexEq, Coord.index_appendEquiv_symm, List.length_map]

/-- Along a label of `M`, `appendCoord o r` has the index of `o` there, and along any other label
the index of `r` there. -/
theorem index_appendCoord_idxOf {M N : List ι} (o : Coord (M.map len)) (r : Coord (N.map len))
    (a : ι) :
    Coord.index (appendCoord len o r) ((M ++ N).idxOf a) =
      if a ∈ M then Coord.index o (M.idxOf a) else Coord.index r (N.idxOf a) := by
  rw [index_appendCoord]
  by_cases hm : a ∈ M
  · rw [List.idxOf_append_of_mem hm, ite_eq_left (List.idxOf_lt_length_iff.mpr hm),
      ite_eq_left hm]
  · rw [List.idxOf_append_of_notMem hm, ite_eq_right (by omega), ite_eq_right hm,
      Nat.add_sub_cancel_left]

/-- Unlinearizing at a shape equal to another is reindexing the unlinearized coordinate. -/
theorem unlinearize_cast {s t : Shape} (h : s = t) (i : Fin (Shape.size s)) :
    Coord.unlinearize (Fin.cast (congrArg Shape.size h) i) = Coord.reindexEq h (Coord.unlinearize i)
    := by
  subst h
  simp

/-- Reindexing twice along equalities of shapes is reindexing once. -/
@[simp] theorem reindexEq_reindexEq {a b c : Shape} (h₁ : a = b) (h₂ : b = c) (x : Coord a) :
    Coord.reindexEq h₂ (Coord.reindexEq h₁ x) = Coord.reindexEq (h₁.trans h₂) x :=
  Coord.ext_index fun k _ => by simp only [Coord.index_reindexEq]

/-! ## Permutations -/

omit [BEq ι] [LawfulBEq ι] in
/-- A position below the length of an axis list is below the rank of its shape. -/
theorem lt_rank {L : List ι} {k : Nat} (h : k < L.length) : k < Shape.rank (L.map len) :=
  lt_of_lt_of_eq h (rank_map len L).symm

/-- The permutation of positions taking the axes `src` to their reordering `dst`: axis `j` of the
result is axis `axisPerm j` of the source, the source axis with the label `dst[j]`. -/
def axisPerm {src dst : List ι} (hs : src.Nodup) (hp : dst.Perm src) :
    Equiv.Perm (Fin (Shape.rank (src.map len))) where
  toFun j := ⟨src.idxOf (dst.get ⟨j.val, lt_of_lt_of_eq j.isLt
      ((rank_map len src).trans hp.length_eq.symm)⟩),
    lt_rank len (List.idxOf_lt_length_iff.mpr (hp.mem_iff.mp (List.get_mem _ _)))⟩
  invFun i := ⟨dst.idxOf (src.get ⟨i.val, lt_of_lt_of_eq i.isLt (rank_map len src)⟩),
    lt_of_lt_of_eq (List.idxOf_lt_length_iff.mpr (hp.mem_iff.mpr (List.get_mem _ _)))
      (hp.length_eq.trans (rank_map len src).symm)⟩
  left_inv j := by
    apply Fin.ext
    simp only
    rw [List.idxOf_get (List.idxOf_lt_length_iff.mpr (hp.mem_iff.mp (List.get_mem _ _)))]
    exact List.get_idxOf (hp.nodup_iff.mpr hs) _
  right_inv i := by
    apply Fin.ext
    simp only
    rw [List.idxOf_get (List.idxOf_lt_length_iff.mpr (hp.mem_iff.mpr (List.get_mem _ _)))]
    exact List.get_idxOf hs _

/-- Permuting the shape of `src` by `axisPerm` gives the shape of `dst`. -/
theorem permute_axisPerm_shape {src dst : List ι} (hs : src.Nodup) (hp : dst.Perm src) :
    dst.map len = Shape.permute (src.map len) (axisPerm len hs hp) := by
  apply List.ext_getElem
  · simp [Shape.permute, hp.length_eq, rank_map]
  · intro k h₁ h₂
    simp only [List.getElem_map, Shape.permute, List.getElem_ofFn, extent_map]
    congr 1
    simp only [axisPerm, Equiv.coe_fn_mk, List.get_eq_getElem, Fin.val_cast]
    exact (List.getElem_idxOf _).symm

/-- `Tensor.permute` along `axisPerm` is the pull along `view`: the result reads, along each label
of `dst`, the source's index along that label. -/
theorem permute_axisPerm {α : Type u} [Storage α] {src dst : List ι} (hs : src.Nodup)
    (hp : dst.Perm src) (x : Tensor α (src.map len)) :
    Tensor.permute x (axisPerm len hs hp) (dst.map len) (permute_axisPerm_shape len hs hp) =
      Tensor.pull (view len fun _ ha => hp.mem_iff.mpr ha) x := by
  apply Tensor.ext
  intro c
  rw [Tensor.permute_apply, Tensor.pull_apply]
  congr 1
  apply Coord.ext_index
  intro k hk
  have hk' : k < src.length := lt_of_lt_of_eq hk (rank_map len src)
  rw [Coord.index_ofFun, index_view, dite_eq_left hk, dite_eq_left hk']
  simp only [Fin.val_cast, Coord.val_get, Coord.index_reindexEq]
  rfl

/-! ## Broadcasts -/

/-- The position in `dst` of each axis of `src`, for `src ⊆ dst`. -/
def placement {src dst : List ι} (h : ∀ a, a ∈ src → a ∈ dst) :
    Fin (Shape.rank (src.map len)) → Fin (Shape.rank (dst.map len)) := fun i =>
  ⟨dst.idxOf (src.get (i.cast (rank_map len src))),
    lt_rank len (List.idxOf_lt_length_iff.mpr (h _ (List.get_mem _ _)))⟩

/-- Along a sublist of a duplicate-free list, the positions in the list increase. -/
theorem idxOf_lt_idxOf_of_sublist {src dst : List ι} (hsub : src.Sublist dst) (hd : dst.Nodup) :
    ∀ {i j : Nat} (hi : i < src.length) (hj : j < src.length), i < j →
      dst.idxOf src[i] < dst.idxOf src[j] := by
  induction hsub with
  | slnil => intro i j hi; exact absurd hi (Nat.not_lt_zero _)
  | @cons l₁ l₂ a hsub ih =>
      intro i j hi hj hij
      have ha : a ∉ l₂ := (List.nodup_cons.mp hd).1
      have hne : ∀ b ∈ l₂, (a == b) = false := fun b hb =>
        beq_false_of_ne fun e => ha (e ▸ hb)
      simp only [List.idxOf_cons, hne _ (hsub.subset (List.getElem_mem hi)),
        hne _ (hsub.subset (List.getElem_mem hj)), Bool.false_eq_true, ↓reduceIte]
      exact Nat.succ_lt_succ (ih (List.nodup_cons.mp hd).2 hi hj hij)
  | @cons_cons l₁ l₂ a hsub ih =>
      intro i j hi hj hij
      have ha : a ∉ l₂ := (List.nodup_cons.mp hd).1
      have hne : ∀ b ∈ l₂, (a == b) = false := fun b hb =>
        beq_false_of_ne fun e => ha (e ▸ hb)
      obtain ⟨j, rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
      have hj' : j < l₁.length := by simpa using hj
      cases i with
      | zero =>
          simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.idxOf_cons,
            hne _ (hsub.subset (List.getElem_mem hj')), beq_self_eq_true, Bool.false_eq_true,
            ↓reduceIte]
          omega
      | succ i =>
          have hi' : i < l₁.length := by simpa using hi
          simp only [List.getElem_cons_succ, List.idxOf_cons,
            hne _ (hsub.subset (List.getElem_mem hi')), hne _ (hsub.subset (List.getElem_mem hj')),
            Bool.false_eq_true, ↓reduceIte]
          exact Nat.succ_lt_succ (ih (List.nodup_cons.mp hd).2 hi' hj' (by omega))

/-- `placement` along a sublist of a duplicate-free list is a broadcast: strictly increasing, and
each axis keeps its extent. -/
theorem broadcastDims_placement {src dst : List ι} (hsub : src.Sublist dst) (hd : dst.Nodup) :
    Shape.BroadcastDims (src.map len) (dst.map len)
      (placement len fun _ ha => hsub.subset ha) where
  strictMono i j hij := by
    show dst.idxOf (src.get (i.cast _)) < dst.idxOf (src.get (j.cast _))
    exact idxOf_lt_idxOf_of_sublist hsub hd _ _ hij
  extent_eq i := by
    right
    rw [extent_map, extent_map]
    simp only [placement, List.get_eq_getElem, Fin.val_cast]
    rw [List.getElem_idxOf]

/-- `Tensor.broadcast` along `placement` is the pull along `view`: the result reads, along each
label of `src`, its index along that label in `dst`, and is constant along the other labels. -/
theorem broadcast_placement {α : Type u} [Storage α] {src dst : List ι} (hsub : src.Sublist dst)
    (hd : dst.Nodup) (x : Tensor α (src.map len)) :
    Tensor.broadcast x (dst.map len) (placement len fun _ ha => hsub.subset ha)
        (broadcastDims_placement len hsub hd) =
      Tensor.pull (view len fun _ ha => hsub.subset ha) x := by
  apply Tensor.ext
  intro c
  rw [Tensor.broadcast_apply, Tensor.pull_apply]
  congr 1
  apply Coord.ext_index
  intro k hk
  have hk' : k < src.length := lt_of_lt_of_eq hk (rank_map len src)
  rw [Coord.index_ofFun, index_view, dite_eq_left hk, dite_eq_left hk']
  have hm : dst.idxOf (src.get ⟨k, hk'⟩) < dst.length :=
    List.idxOf_lt_length_iff.mpr (hsub.subset (List.get_mem _ _))
  have hlt := Coord.index_lt c (lt_rank len hm)
  split_ifs with h1
  · rw [extent_map] at h1 hlt
    simp only [List.get_eq_getElem, Fin.cast_mk] at h1 hlt ⊢
    rw [List.getElem_idxOf] at hlt
    show 0 = _
    omega
  · simp only [Fin.val_cast, Coord.val_get]
    rfl

/-! ## Moving axes, with no copy where nothing moves -/

/-- `x` at the axes `dst`, a reordering of the duplicate-free `src`: `Tensor.permute` along
`axisPerm`, and `x` itself when the two lists are equal. -/
@[inline] def permuteAxes {α : Type u} [Storage α] {src dst : List ι} (hs : src.Nodup)
    (hp : dst.Perm src)
    (x : Tensor α (src.map len)) : Tensor α (dst.map len) :=
  if h : src == dst then Tensor.castShape x (congrArg (List.map len) (eq_of_beq h))
  else Tensor.permute x (axisPerm len hs hp) _ (permute_axisPerm_shape len hs hp)

/-- `permuteAxes` is the pull along `view`: the result reads, along each label of `dst`, the
source's index along that label. -/
theorem permuteAxes_eq {α : Type u} [Storage α] {src dst : List ι} (hs : src.Nodup)
    (hp : dst.Perm src) (x : Tensor α (src.map len)) :
    permuteAxes len hs hp x = Tensor.pull (view len fun _ ha => hp.mem_iff.mpr ha) x := by
  unfold permuteAxes
  split
  · rename_i h
    obtain rfl := eq_of_beq h
    apply Tensor.ext
    intro c
    rw [Tensor.castShape_self, Tensor.pull_apply, view_self len hs]
  · exact permute_axisPerm len hs hp x

/-- `x` at the axes `dst`, of which `src` is a sublist: `Tensor.broadcast` along `placement`, and
`x` itself when the two lists are equal. -/
@[inline] def broadcastAxes {α : Type u} [Storage α] {src dst : List ι} (hsub : src.Sublist dst)
    (hd : dst.Nodup) (x : Tensor α (src.map len)) : Tensor α (dst.map len) :=
  if h : src == dst then Tensor.castShape x (congrArg (List.map len) (eq_of_beq h))
  else Tensor.broadcast x _ (placement len fun _ ha => hsub.subset ha)
    (broadcastDims_placement len hsub hd)

/-- `broadcastAxes` is the pull along `view`: the result reads, along each label of `src`, its
index along that label in `dst`, and is constant along the other labels. -/
theorem broadcastAxes_eq {α : Type u} [Storage α] {src dst : List ι} (hsub : src.Sublist dst)
    (hd : dst.Nodup) (x : Tensor α (src.map len)) :
    broadcastAxes len hsub hd x = Tensor.pull (view len fun _ ha => hsub.subset ha) x := by
  unfold broadcastAxes
  split
  · rename_i h
    obtain rfl := eq_of_beq h
    apply Tensor.ext
    intro c
    rw [Tensor.castShape_self, Tensor.pull_apply, view_self len hd]
  · exact broadcast_placement len hsub hd x

/-- `x` broadcast to the shape `t` at the same rank, each extent of `x` one or that of `t` at its
position (`Shape.BroadcastDims.sameRank`): `Tensor.broadcast`, and `x` itself when the shapes are
equal. -/
@[inline] def broadcastSameRank {α : Type u} [Storage α] {s t : Shape}
    (h : List.Forall₂ (fun a b => a = b ∨ a = 1) s t) (x : Tensor α s) : Tensor α t :=
  if hst : s == t then Tensor.castShape x (eq_of_beq hst)
  else Tensor.broadcast x t _ (Shape.BroadcastDims.sameRank h)

/-- `broadcastSameRank` is `Tensor.broadcast` at the same rank. -/
theorem broadcastSameRank_eq {α : Type u} [Storage α] {s t : Shape}
    (h : List.Forall₂ (fun a b => a = b ∨ a = 1) s t) (x : Tensor α s) :
    broadcastSameRank h x = Tensor.broadcast x t _ (Shape.BroadcastDims.sameRank h) := by
  unfold broadcastSameRank
  split
  · rename_i hst
    obtain rfl := eq_of_beq hst
    apply Tensor.ext
    intro c
    rw [Tensor.castShape_self, Tensor.broadcast, Tensor.pull_apply, Tensor.broadcastSource_self]
  · rfl

/-! ## Positions -/

/-- The positions of the labels of `L` that satisfy `q`, in increasing order: the axes of a
reduction over those labels. -/
def positions (L : List ι) (q : ι → Bool) : List (Fin (Shape.rank (L.map len))) :=
  (List.finRange (Shape.rank (L.map len))).filter fun p => q (L.get (p.cast (rank_map len L)))

omit [BEq ι] [LawfulBEq ι] in
/-- The labels at the positions of `q` are the labels of `L` that satisfy `q`. -/
theorem map_positions (L : List ι) (q : ι → Bool) :
    (positions len L q).map (fun p => L.get (p.cast (rank_map len L))) = L.filter q := by
  have hfin : (List.finRange (Shape.rank (L.map len))).map
      (fun p => L.get (p.cast (rank_map len L))) = L := by
    apply List.ext_getElem
    · simp [rank_map]
    · intro k h₁ h₂
      simp
  conv_rhs => rw [← hfin]
  rw [positions, List.filter_map]
  rfl

/-- The place of `f a` in the image of `l` under `f` is the place of `a` in `l`, when `f`
separates `a` from every entry of `l`. -/
theorem idxOf_map_of_injOn {κ : Type} [BEq κ] [LawfulBEq κ] {f : κ → ι} (a : κ) :
    (l : List κ) → (∀ b, b ∈ l → f b = f a → b = a) → (l.map f).idxOf (f a) = l.idxOf a
  | [], _ => rfl
  | b :: l, hf => by
      have hb : (f b == f a) = (b == a) := by
        by_cases h : b = a
        · subst h; simp
        · rw [beq_false_of_ne (fun e => h (hf b List.mem_cons_self e)), beq_false_of_ne h]
      rw [List.map_cons, List.idxOf_cons, List.idxOf_cons, hb,
        idxOf_map_of_injOn a l fun c hc => hf c (List.mem_cons_of_mem _ hc)]

/-- The place of a listed position among `positions L q` is the place of its label in
`L.filter q`, for a duplicate-free `L`. -/
theorem idxOf_positions {L : List ι} (hL : L.Nodup) (q : ι → Bool)
    (p : Fin (Shape.rank (L.map len))) :
    (positions len L q).idxOf p = (L.filter q).idxOf (L.get (p.cast (rank_map len L))) := by
  rw [← map_positions len L q]
  refine (idxOf_map_of_injOn
    (f := fun p : Fin (Shape.rank (L.map len)) => L.get (p.cast (rank_map len L))) _ _
      fun b _ h => ?_).symm
  have := congrArg Fin.val ((List.Nodup.get_inj_iff hL).mp h)
  exact Fin.ext (by simpa using this)

omit [BEq ι] [LawfulBEq ι] in
/-- A position is listed in `positions L q` exactly when its label satisfies `q`. -/
theorem mem_positions (L : List ι) (q : ι → Bool) (p : Fin (Shape.rank (L.map len))) :
    p ∈ positions len L q ↔ q (L.get (p.cast (rank_map len L))) = true := by
  simp [positions]

omit [BEq ι] [LawfulBEq ι] in
/-- The axes outside the positions of `fun a => !q a` are the positions of `q`. -/
theorem otherAxes_positions (L : List ι) (q : ι → Bool) :
    Shape.otherAxes (L.map len) (positions len L fun a => !q a) = positions len L q := by
  simp only [Shape.otherAxes, positions]
  refine List.filter_congr fun p _ => ?_
  simp

omit [BEq ι] [LawfulBEq ι] in
/-- The positions of `q` are sorted. -/
theorem sortedAxes_positions (L : List ι) (q : ι → Bool) :
    Shape.sortedAxes (L.map len) (positions len L q) = positions len L q := by
  simp only [Shape.sortedAxes, positions]
  refine List.filter_congr fun p _ => ?_
  simp

omit [BEq ι] [LawfulBEq ι] in
/-- The extents at the positions of `q` are the lengths of the labels that satisfy `q`. -/
theorem map_extent_positions (L : List ι) (q : ι → Bool) :
    (positions len L q).map (Shape.extent (L.map len)) = (L.filter q).map len := by
  rw [← map_positions len L q, List.map_map]
  exact List.map_congr_left fun p _ => extent_map len L p

omit [BEq ι] [LawfulBEq ι] in
/-- A reduction over the positions of `fun a => !q a` keeps the shape of the labels that satisfy
`q`. -/
theorem reduce_positions (L : List ι) (q : ι → Bool) :
    Shape.reduce (L.map len) (positions len L fun a => !q a) false = (L.filter q).map len := by
  show Shape.eraseAxes _ _ = _
  rw [Shape.eraseAxes, otherAxes_positions, map_extent_positions]

omit [BEq ι] [LawfulBEq ι] in
/-- The reduced axes at the positions of `q` have the shape of the labels that satisfy `q`. -/
theorem selectAxes_positions (L : List ι) (q : ι → Bool) :
    Shape.selectAxes (L.map len) (positions len L q) = (L.filter q).map len := by
  rw [Shape.selectAxes, sortedAxes_positions, map_extent_positions]

/-! ## Reductions -/

section Reduce

variable {L K : List ι} (hL : L.Nodup) (hK : K.Nodup) (hKL : ∀ a, a ∈ K → a ∈ L)

/-- The labels of `L` in `K`, in the order of `L`. -/
abbrev kept (L K : List ι) : List ι := L.filter fun a => K.contains a

/-- The labels of `L` outside `K`, in the order of `L`: those a reduction from `L` to `K`
removes, the rest axes of `AxisTuple.merge`. -/
abbrev dropped (L K : List ι) : List ι := L.filter fun a => !K.contains a

omit [BEq ι] [LawfulBEq ι] in
/-- Filtering by a predicate that implies another, on the entries of the list, keeps a sublist of
the other filter. -/
theorem filter_sublist_filter {l : List ι} {p q : ι → Bool}
    (h : ∀ a, a ∈ l → p a = true → q a = true) : (l.filter p).Sublist (l.filter q) := by
  have e : l.filter p = (l.filter q).filter p := by
    rw [List.filter_filter]
    refine List.filter_congr fun a ha => ?_
    cases hp : p a
    · simp
    · simp [h a ha hp]
  rw [e]
  exact List.filter_sublist

/-- A label of `L` is kept exactly when it is in `K`. -/
theorem mem_kept {L K : List ι} {a : ι} : a ∈ kept L K ↔ a ∈ L ∧ a ∈ K := by
  simp [kept]

/-- A label of `L` is dropped exactly when it is not in `K`. -/
theorem mem_dropped {L K : List ι} {a : ι} : a ∈ dropped L K ↔ a ∈ L ∧ a ∉ K := by
  simp [dropped]

include hL hK hKL in
/-- The labels of `L` in `K` are `K` reordered, for duplicate-free lists with `K ⊆ L`. -/
theorem perm_kept : K.Perm (kept L K) := by
  refine (List.perm_ext_iff_of_nodup hK (hL.filter _)).mpr fun a => ?_
  simp only [List.mem_filter, List.contains_iff_mem]
  exact ⟨fun h => ⟨hKL a h, h⟩, fun h => h.2⟩

/-- The coordinate of `L` with the indices of `c` along the labels of `K` and of `r` along the
others: the input coordinate a reduction from `L` to `K` reads. -/
def merged (c : Coord (K.map len)) (r : Coord ((dropped L K).map len)) : Coord (L.map len) :=
  (AxisTuple.coordEquiv len L).symm
    (AxisTuple.merge K (AxisTuple.coordEquiv len K c) (AxisTuple.coordEquiv len (dropped L K) r))

/-- The indices of `merged c r`: along a label of `K` its index in `c`, and along another label its
index in `r`. -/
theorem index_merged (c : Coord (K.map len)) (r : Coord ((dropped L K).map len)) {k : Nat}
    (hk : k < L.length) :
    Coord.index (merged len c r) k =
      if L[k] ∈ K then Coord.index c (K.idxOf L[k])
      else Coord.index r ((dropped L K).idxOf L[k]) := by
  rw [merged, index_coordEquiv_symm, dite_eq_left hk, AxisTuple.merge, select_val]
  simp only [List.get_eq_getElem]
  split_ifs with hm
  · have hlt : K.idxOf L[k] < K.length := List.idxOf_lt_length_iff.mpr hm
    have e : (K ++ dropped L K).idxOf L[k] = K.idxOf L[k] := List.idxOf_append_of_mem hm
    have := AxisTuple.append_left_val (AxisTuple.coordEquiv len K c)
      (AxisTuple.coordEquiv len (dropped L K) r) ⟨K.idxOf L[k], hlt⟩
    rw [index_coordEquiv] at this
    exact (tuple_val_congr len _ e).trans this
  · have hd : L[k] ∈ dropped L K := by simp [hm]
    have hlt : (dropped L K).idxOf L[k] < (dropped L K).length := List.idxOf_lt_length_iff.mpr hd
    have e : (K ++ dropped L K).idxOf L[k] = K.length + (dropped L K).idxOf L[k] :=
      List.idxOf_append_of_notMem hm
    have := AxisTuple.append_right_val (AxisTuple.coordEquiv len K c)
      (AxisTuple.coordEquiv len (dropped L K) r) ⟨(dropped L K).idxOf L[k], hlt⟩
    rw [index_coordEquiv] at this
    exact (tuple_val_congr len _ e).trans this

include hL in
/-- The input coordinate `Shape.reduceSource` reads at a reduction over the labels outside `K`,
at the output coordinate that permuting the kept labels into `K` reads at `c`, is `merged`. -/
theorem reduceSource_positions (c : Coord (K.map len))
    (r : Coord (Shape.selectAxes (L.map len) (positions len L fun a => !K.contains a))) :
    Shape.reduceSource (L.map len) (positions len L fun a => !K.contains a) false
        (Coord.reindexEq (reduce_positions len L (fun a => K.contains a)).symm
          (view len (fun _ ha => (List.mem_filter.mp ha).2 |> List.contains_iff_mem.mp) c)) r =
      merged len c (Coord.reindexEq (selectAxes_positions len L _) r) := by
  apply Coord.ext_index
  intro k hk
  have hk' : k < L.length := lt_of_lt_of_eq hk (rank_map len L)
  rw [index_merged len _ _ hk', Shape.index_reduceSource, dite_eq_left hk]
  have hget : L.get (Fin.cast (rank_map len L) ⟨k, hk⟩) = L[k] := rfl
  by_cases hm : L[k] ∈ K
  · have hnot : (⟨k, hk⟩ : Fin _) ∉ positions len L fun a => !K.contains a := by
      rw [mem_positions, hget]; simp [hm]
    rw [ite_eq_right hnot, ite_eq_left hm, Shape.keptIndex, Bool.cond_false, otherAxes_positions,
      idxOf_positions len hL, hget, Coord.index_reindexEq, index_view]
    have hkept : L[k] ∈ kept L K := by simp [hm]
    have hlt := List.idxOf_lt_length_iff.mpr hkept
    rw [dite_eq_left hlt]
    simp only [List.get_eq_getElem, List.getElem_idxOf]
  · have hin : (⟨k, hk⟩ : Fin _) ∈ positions len L fun a => !K.contains a := by
      rw [mem_positions, hget]; simp [hm]
    rw [ite_eq_left hin, ite_eq_right hm, sortedAxes_positions, idxOf_positions len hL, hget,
      Coord.index_reindexEq]

/-- The reduction of a tensor over the labels `L` to the labels `K ⊆ L` with `op`, in the order
`order`: `Tensor.reduce` over the positions of the labels outside `K`, then `Tensor.permute` of the
kept labels into the order of `K`. -/
@[inline] def reduceAxes {α : Type} [Storage α] (op : Tensor.ReduceOp)
    [Tensor.ReduceOp.Scalar op α]
    (x : Tensor α (L.map len))
    (h : (Tensor.ReduceOp.Scalar.seed (op := op) (α := α)).isNone →
      ∀ d ∈ positions len L (fun a => !K.contains a), 0 < Shape.extent (L.map len) d)
    (order : Tensor.ReduceOrder := .leftFold) : Tensor α (K.map len) :=
  permuteAxes len (hL.filter _) (perm_kept hL hK hKL)
    (Tensor.castShape (Tensor.reduce op x (positions len L fun a => !K.contains a) false h order)
      (reduce_positions len L fun a => K.contains a))

include hL hK hKL in
/-- In every order, entry `c` of `reduceAxes` is the entry of `Tensor.reduce` at the output
coordinate whose index along each kept label is the index of `c` along it. -/
theorem reduceAxes_apply {α : Type} [Storage α] (op : Tensor.ReduceOp)
    [Tensor.ReduceOp.Scalar op α] (x : Tensor α (L.map len)) (h) (order : Tensor.ReduceOrder)
    (c : Coord (K.map len)) :
    reduceAxes len hL hK hKL op x h order c =
      Tensor.reduce op x (positions len L fun a => !K.contains a) false h order
        (Coord.reindexEq (reduce_positions len L (fun a => K.contains a)).symm
          (view len (fun _ ha => (List.mem_filter.mp ha).2 |> List.contains_iff_mem.mp) c)) := by
  rw [reduceAxes, permuteAxes_eq, Tensor.pull_apply, Tensor.castShape_apply_reindex]

end Reduce

/-! ## Label weights -/

section Labels

variable {ι : Type} [BEq ι] [LawfulBEq ι]

/-- In a list without repeats, exactly the position of `a` holds `a`. -/
theorem sum_fin_ite_getElem_beq {M : List ι} (hM : M.Nodup) (a : ι) (g : Nat → Nat) :
    ∑ q : Fin M.length, (if (M[q.val] == a) = true then g q else 0) =
      if a ∈ M then g (M.idxOf a) else 0 := by
  by_cases ha : a ∈ M
  · rw [ite_eq_left_iff.mpr (fun h => absurd ha h)]
    have hlt : M.idxOf a < M.length := List.idxOf_lt_length_iff.mpr ha
    rw [Finset.sum_eq_single ⟨M.idxOf a, hlt⟩]
    · rw [ite_eq_left_iff.mpr (fun h => absurd (by simp) h)]
    · intro q _ hq
      refine ite_eq_right_iff.mpr fun he => absurd ?_ hq
      have he' : M[q.val] = a := by simpa using he
      apply Fin.ext
      show q.val = M.idxOf a
      rw [← he']
      exact (hM.idxOf_getElem q.val q.isLt).symm
    · intro h
      exact absurd (Finset.mem_univ _) h
  · rw [ite_eq_right_iff.mpr (fun h => absurd h ha)]
    refine Finset.sum_eq_zero fun q _ => ite_eq_right_iff.mpr fun he => absurd ?_ ha
    clear ha
    revert he
    intro he
    exact (beq_iff_eq.mp he) ▸ List.getElem_mem q.isLt

/-- The weight of the label `a` in the flat offset of a tensor of shape `u` whose axis `p` carries
the label `lab p`, read where each label takes one index: the sum of the strides of the axes
labelled `a` whose extent is not one, since an axis of extent one is read at index zero. -/
def labelWeight (u : Shape) (lab : Fin u.rank → ι) (a : ι) : Nat :=
  ∑ p, if (lab p == a && u.extent p != 1) = true then u.stride p else 0

/-- One side of `sum_labelWeight`: the weighted sum over the labels of `M` is the sum over the axes
whose label is in `M` and whose extent is not one. -/
theorem sum_range_labelWeight {u : Shape} (lab : Fin u.rank → ι) {M : List ι} (hM : M.Nodup)
    (F : Nat → Nat) :
    ∑ q ∈ Finset.range M.length, F q * (M.map (labelWeight u lab)).getD q 0 =
      ∑ p, if u.extent p ≠ 1 ∧ lab p ∈ M then F (M.idxOf (lab p)) * u.stride p else 0 := by
  rw [← Fin.sum_univ_eq_sum_range]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, Fin.is_lt,
    getElem?_pos, Option.map_some, Option.getD_some, labelWeight, Finset.mul_sum, mul_ite,
    Nat.mul_zero]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  by_cases he : u.extent p = 1
  · simp [he]
  · have hb : ∀ q : Fin M.length,
        (lab p == M[q.val] && u.extent p != 1) = (M[q.val] == lab p) := by
      intro q
      have hne : (u.extent p != 1) = true := by simpa using he
      rw [hne, Bool.and_true]
      exact Bool.eq_iff_iff.mpr (by simp only [beq_iff_eq]; exact eq_comm)
    simp only [hb]
    rw [sum_fin_ite_getElem_beq hM (lab p) (fun q => F q * u.stride p)]
    by_cases hm : lab p ∈ M <;> simp [he, hm]

/-- **The flat offset of a read through labels.** At a tensor of shape `u` whose axis `p` carries
the label `lab p`, read at index `0` along the axes of extent one and elsewhere at the index of its
label, where a label of `M` takes the index `O` at its place in `M` and every other label, in `N`,
the index `R` at its place in `N`: the flat offset is the weighted sum of the indices `O` with the
label weights of `M` plus that of the indices `R` with those of `N`. -/
theorem sum_labelWeight {u : Shape} (lab : Fin u.rank → ι) {M N : List ι} (hM : M.Nodup)
    (hN : N.Nodup) (hcover : ∀ p, lab p ∈ M ∨ lab p ∈ N) (hdisj : ∀ a ∈ N, a ∉ M)
    (O R : Nat → Nat) :
    ∑ p, (if u.extent p = 1 then 0
        else if lab p ∈ M then O (M.idxOf (lab p)) else R (N.idxOf (lab p))) * u.stride p =
      ∑ q ∈ Finset.range M.length, O q * (M.map (labelWeight u lab)).getD q 0 +
        ∑ q ∈ Finset.range N.length, R q * (N.map (labelWeight u lab)).getD q 0 := by
  rw [sum_range_labelWeight lab hM, sum_range_labelWeight lab hN, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun p _ => ?_
  by_cases he : u.extent p = 1
  · simp [he]
  · by_cases hm : lab p ∈ M
    · have hn : lab p ∉ N := fun hn => hdisj _ hn hm
      simp [he, hm, hn]
    · have hn : lab p ∈ N := (hcover p).resolve_left hm
      simp [he, hm, hn]

/-- **The flat offset of a coordinate read through labels.** A coordinate of a tensor of shape `u`
whose axis `p` carries the label `lab p`, with index `0` along the axes of extent one and elsewhere
the index of its label, where a label of `M` takes the index `O` at its place in `M` and every other
label, in `N`, the index `R` at its place in `N`, has the flat offset of the weighted indices of `O`
and `R` with the label weights of `M` and `N` (`sum_labelWeight`). -/
theorem linearize_of_labels {u : Shape} (lab : Fin u.rank → ι) {M N : List ι} (hM : M.Nodup)
    (hN : N.Nodup) (hcover : ∀ p, lab p ∈ M ∨ lab p ∈ N) (hdisj : ∀ a ∈ N, a ∉ M)
    (O R : Nat → Nat) (c : Coord u)
    (hc : ∀ p : Fin u.rank, u.extent p ≠ 1 →
      Coord.index c p.val = if lab p ∈ M then O (M.idxOf (lab p)) else R (N.idxOf (lab p))) :
    (Coord.linearize c).val =
      ∑ q ∈ Finset.range M.length, O q * (M.map (labelWeight u lab)).getD q 0 +
        ∑ q ∈ Finset.range N.length, R q * (N.map (labelWeight u lab)).getD q 0 := by
  rw [← sum_labelWeight lab hM hN hcover hdisj O R, Coord.linearize_val_eq_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Coord.val_get]
  congr 1
  by_cases he : u.extent p = 1
  · rw [ite_eq_left_iff.mpr (fun h => absurd he h)]
    have := Coord.index_lt c p.isLt
    rw [Fin.eta, he] at this
    omega
  · rw [ite_eq_right_iff.mpr (fun h => absurd h he), hc p he]

end Labels

end TorchLean.Einops.OpTable
