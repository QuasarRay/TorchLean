/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Ops.Axes
public import TorchLean.Tensor.Einops.Semantics.Pack

/-!
# Pack and unpack on the operator table

A checked pack plan identifies one star region in every component, between the shared leading and
trailing dimensions. Both directions are programs of operators of the table, written here with
their `Tensor` functions.

* `pack`: each component reshaped so its star region is one axis of its segment length
  (`Tensor.reshape`), then `Tensor.cat` of the components along that axis in component order.
  `pack_eq_denotePack` proves it equal to `Semantics.denotePack`.
* `unpack`: for each component, `Tensor.slice` of its segment of the packed axis (start at the sum
  of the earlier segment lengths, step one), then `Tensor.reshape` to the component's shape.
  `unpack_eq_denoteUnpack` proves it equal to `Semantics.denoteUnpack`.

Both hold for every scalar type and every checked plan, empty segments and scalar components
included, and so do the inverse laws `unpack_pack` and `pack_unpack` and the adjoint laws `dot_pack`
and `dot_unpack` for the finite tensor pairing. `index_concatEquiv` reads the indices of the
coordinate equivalence of a concatenation, the form in which `Tensor.cat` and `Tensor.slice` are
stated.
-/

@[expose] public section

namespace TorchLean.Einops.OpTable

open Shape (Coord)

/-- The indices of a block coordinate after concatenation: the leading and trailing indices are
kept, and the index along the joined axis is its place in the concatenated interval. -/
theorem index_concatEquiv (l t : Shape) (lengths : List Nat) (j : Fin lengths.length)
    (c : Coord (l ++ lengths.get j :: t)) (m : Nat) :
    Coord.index (Coord.concatEquiv l t lengths ⟨j, c⟩) m =
      if m = l.length then
        (Coord.segmentEquiv lengths ⟨j, (Coord.appendEquiv l (lengths.get j :: t) c).2.1⟩).val
      else Coord.index c m := by
  simp only [Coord.concatEquiv, Equiv.trans_apply, Equiv.sigmaCongrRight_apply, Equiv.coe_fn_mk,
    Equiv.prodCongr_apply, Equiv.coe_refl, Prod.map_apply, id_eq]
  rw [Coord.index_appendEquiv_symm]
  split_ifs with h1 h2 h2
  · omega
  · exact Coord.index_appendEquiv_fst _ _ _ _ h1
  · subst h2
    rw [Nat.sub_self]
    rfl
  · obtain ⟨d, hd⟩ : ∃ d, m - l.length = d + 1 := ⟨m - l.length - 1, by omega⟩
    rw [hd, Coord.index_cons_succ]
    have := Coord.index_appendEquiv_snd l (lengths.get j :: t) c (d + 1)
    rw [Coord.index_succ] at this
    rw [this]
    congr 1
    omega

/-- Places in consecutive segments along two lists of lengths that agree position by position
have the same value when their segments and offsets do. -/
theorem finSigmaFinEquiv_val_congr {n m : Nat} (hnm : n = m) (f : Fin m → Nat) (g : Fin n → Nat)
    (hfg : ∀ (i : Fin n) (i' : Fin m), i.val = i'.val → g i = f i') {j : Fin m} {k : Fin n}
    (hjk : j.val = k.val) (o : Fin (f j)) (o' : Fin (g k)) (ho : o.val = o'.val) :
    (finSigmaFinEquiv (⟨j, o⟩ : (i : Fin m) × Fin (f i))).val =
      (finSigmaFinEquiv (⟨k, o'⟩ : (i : Fin n) × Fin (g i))).val := by
  subst hnm
  obtain rfl : j = k := Fin.ext hjk
  obtain rfl : g = f := funext fun i => hfg i i rfl
  obtain rfl : o = o' := Fin.ext ho
  rfl

namespace Pack

variable (checked : Einops.Pack) {α : Type} [Storage α]

/-- The segment length of component `k`. -/
abbrev size (k : Fin checked.inputShapes.length) : Nat :=
  checked.segmentLengths.get (checked.segmentEquiv k)

/-- The packed axis is an axis of the packed shape. -/
theorem axis_lt : checked.leadingShape.length < Shape.rank checked.packedShape := by
  simp [Einops.Pack.packedShape, Shape.rank_eq_length]

/-- The packed axis. -/
abbrev axis : Fin (Shape.rank checked.packedShape) :=
  ⟨checked.leadingShape.length, axis_lt checked⟩

/-- The packed shape with extent `n` along the packed axis. -/
theorem set_axis (n : Nat) :
    checked.packedShape.set checked.leadingShape.length n =
      checked.leadingShape ++ n :: checked.trailingShape := by
  simp [Einops.Pack.packedShape]

/-- The segment lengths add up to the packed axis. -/
theorem sum_size : (∑ k, size checked k) = checked.packedAxisLength := by
  rw [Einops.Pack.packedAxisLength,
    Equiv.sum_comp checked.segmentEquiv (fun j => checked.segmentLengths.get j)]
  exact Fin.sum_univ_getElem _

/-- Component `k` reshaped so its star region is one axis of its segment length. -/
def component (xs : checked.InputTensors α) (k : Fin checked.inputShapes.length) :
    Tensor α (checked.packedShape.set (axis checked) (size checked k)) :=
  Tensor.castShape (Tensor.reshape (xs k) _ (checked.input_size_eq_segment k))
    (set_axis checked _).symm

/-- The packed tensor as one concatenation is at the packed shape. -/
theorem pack_shape :
    checked.packedShape = checked.packedShape.set (axis checked) (∑ k, size checked k) := by
  rw [sum_size, set_axis]
  rfl

/-- The packed shape is the shape of one concatenation of the segment lengths listed in component
order, the output of `Op.cat`. -/
theorem pack_shape_list :
    checked.packedShape = checked.packedShape.set (axis checked)
      ((List.finRange checked.inputShapes.length).map (size checked)).sum := by
  rw [← Fin.sum_univ_def]
  exact pack_shape checked

end Pack

/-- A checked pack on the operator table: each component reshaped to its segment, then
`Tensor.cat` of the components along the packed axis. -/
def pack {α : Type} [Storage α] (checked : Einops.Pack) (xs : checked.InputTensors α) :
    checked.OutputTensor α :=
  Tensor.cat (Pack.axis checked) (Pack.size checked) (Pack.component checked xs)
    checked.packedShape (Pack.pack_shape checked)

/-- A concatenation along the packed axis of a family, indexed by any `Fin k` with
`k` the number of components, whose sizes and entries are those of the components, is the pack
program. -/
theorem cat_eq_pack {α : Type} [Storage α] (checked : Einops.Pack) (xs : checked.InputTensors α)
    {k : Nat} (e : k = checked.inputShapes.length) (sizes : Fin k → Nat)
    (hs : ∀ i, sizes i = Pack.size checked (i.cast e))
    (ys : (i : Fin k) → Tensor α (checked.packedShape.set (Pack.axis checked) (sizes i)))
    (hy : ∀ i c, ys i c = Pack.component checked xs (i.cast e) (Coord.reindexEq (by rw [hs]) c))
    (h : checked.packedShape = checked.packedShape.set (Pack.axis checked) (∑ i, sizes i)) :
    Tensor.cat (Pack.axis checked) sizes ys checked.packedShape h = pack checked xs := by
  subst e
  obtain rfl : sizes = Pack.size checked := funext hs
  obtain rfl : ys = Pack.component checked xs :=
    funext fun i => Tensor.ext fun c => by rw [hy, Coord.reindexEq_self]; rfl
  rfl

namespace Pack

variable {α : Type} [Storage α] (checked : Einops.Pack)

/-- The indices of a packed coordinate: those of the entry reshaped to its segment, and along the
packed axis its place in the concatenated interval. -/
theorem index_packedCoordEquiv (k : Fin checked.inputShapes.length)
    (ic : Coord (checked.inputShapes.get k)) (m : Nat) :
    Coord.index (checked.packedCoordEquiv ⟨k, ic⟩) m =
      if m = checked.leadingShape.length then
        (Coord.segmentEquiv checked.segmentLengths ⟨checked.segmentEquiv k,
          (Coord.appendEquiv checked.leadingShape (size checked k :: checked.trailingShape)
            ((Coord.reshapeEquiv (checked.input_size_eq_segment k)).symm ic)).2.1⟩).val
      else Coord.index ((Coord.reshapeEquiv (checked.input_size_eq_segment k)).symm ic) m :=
  index_concatEquiv _ _ _ _ _ m

/-- The index of a packed coordinate along the packed axis is the start of its segment plus its
index there, as the places of consecutive segments of the lengths `size` number it. -/
theorem index_axis_packedCoordEquiv (k : Fin checked.inputShapes.length)
    (ic : Coord (checked.inputShapes.get k)) :
    Coord.index (checked.packedCoordEquiv ⟨k, ic⟩) checked.leadingShape.length =
      (finSigmaFinEquiv (⟨k, (Coord.appendEquiv checked.leadingShape
          (size checked k :: checked.trailingShape)
          ((Coord.reshapeEquiv (checked.input_size_eq_segment k)).symm ic)).2.1⟩ :
        (i : Fin checked.inputShapes.length) × Fin (size checked i))).val := by
  rw [index_packedCoordEquiv, ite_eq_left rfl]
  exact finSigmaFinEquiv_val_congr checked.segmentLengths_length.symm
    (fun j => checked.segmentLengths.get j) (size checked)
    (fun i i' h => congrArg checked.segmentLengths.get
      (Fin.ext ((checked.segmentEquiv_val i).trans h))) (checked.segmentEquiv_val k) _ _ rfl

end Pack

/-- The pack program equals the coordinate denotation, for every scalar type and checked pack
plan. -/
@[grind =, einops =, einops_simps] theorem pack_eq_denotePack {α : Type} [Storage α]
    (checked : Einops.Pack)
    (xs : checked.InputTensors α) :
    pack checked xs = Semantics.denotePack checked xs := by
  apply Tensor.ext
  intro oc
  rw [Semantics.denotePack_apply]
  obtain ⟨⟨k, ic⟩, rfl⟩ := checked.packedCoordEquiv.surjective oc
  rw [Equiv.symm_apply_apply, pack, Tensor.cat_apply]
  dsimp only
  have hin : Shape.AxisInBounds checked.leadingShape.length checked.packedShape :=
    ⟨Pack.axis_lt checked⟩
  rcases hp : finSigmaFinEquiv.symm (Coord.setEquiv (Pack.axis checked).val
      (shape := checked.packedShape) (∑ i, Pack.size checked i)
      (Coord.reindexEq (Pack.pack_shape checked) (checked.packedCoordEquiv ⟨k, ic⟩))).1
    with ⟨j, o⟩
  have hval := congrArg (fun p => (finSigmaFinEquiv p).val) hp
  simp only [Equiv.apply_symm_apply] at hval
  rw [Coord.val_setEquiv_fst, Coord.index_reindexEq, Pack.index_axis_packedCoordEquiv] at hval
  obtain ⟨hkj, ho⟩ := Sigma.mk.inj_iff.mp (finSigmaFinEquiv.injective (Fin.ext hval))
  subst hkj
  cases ho
  rw [Pack.component, Tensor.castShape_apply_reindex, Tensor.reshape_apply_reshapeEquiv]
  conv_rhs =>
    rw [← Equiv.apply_symm_apply (Coord.reshapeEquiv (checked.input_size_eq_segment k)) ic]
  congr 2
  apply Coord.ext_index
  intro m _
  rw [Coord.index_reindexEq, Coord.index_setEquiv_symm]
  split_ifs with h1 h2
  · rw [Coord.index_setEquiv_snd, ite_eq_left h1, Coord.index_reindexEq,
      Pack.index_packedCoordEquiv, ite_eq_right (by omega)]
  · subst h2
    have := Coord.index_appendEquiv_snd checked.leadingShape
      (Pack.size checked k :: checked.trailingShape)
      ((Coord.reshapeEquiv (checked.input_size_eq_segment k)).symm ic) 0
    simpa using this
  · rw [Coord.index_setEquiv_snd, ite_eq_right (by omega),
      Coord.index_reindexEq, Pack.index_packedCoordEquiv, ite_eq_right (by omega)]
    congr 1
    omega

namespace Pack

variable {α : Type} [Storage α] (checked : Einops.Pack)

/-- The start of the segment of component `k` on the packed axis: the sum of the earlier segment
lengths. -/
def start (k : Fin checked.inputShapes.length) : Nat :=
  ∑ i : Fin k.val, size checked (Fin.castLE k.isLt.le i)

/-- A sum over the first `j` positions is at most the sum over all of them. -/
theorem sum_castLE_le {n : Nat} (f : Fin n → Nat) (j : Nat) (hj : j ≤ n) :
    ∑ i : Fin j, f (Fin.castLE hj i) ≤ ∑ i, f i := by
  have := Finset.sum_le_sum_of_subset (f := f)
    (Finset.subset_univ ((Finset.univ : Finset (Fin j)).map (Fin.castLEEmb hj)))
  simpa [Finset.sum_map] using this

/-- The segment of component `k` ends within the packed axis. -/
theorem start_add_size_le (k : Fin checked.inputShapes.length) :
    start checked k + size checked k ≤ checked.packedAxisLength := by
  rw [← sum_size]
  have h := sum_castLE_le (size checked) (k.val + 1) k.isLt
  rw [Fin.sum_univ_castSucc] at h
  exact h

/-- A slice of the packed axis from `start k` to its end at step one is valid. -/
theorem sliceValid (k : Fin checked.inputShapes.length) :
    Shape.SliceValid checked.packedShape [axis checked] [start checked k]
      [start checked k + size checked k] [1] where
  nodup := List.nodup_singleton _
  length_starts := rfl
  length_stops := rfl
  length_steps := rfl
  stop_le d := by
    simp only [Shape.valueAt]
    split_ifs with hd
    · subst hd
      have := start_add_size_le checked k
      simpa [Shape.extent, Einops.Pack.packedShape] using this
    · exact le_rfl
  step_pos d := by
    simp only [Shape.valueAt]
    split_ifs <;> exact Nat.one_pos

/-- The slice of segment `k` has the shape of the component reshaped to its segment. -/
theorem slice_shape (k : Fin checked.inputShapes.length) :
    checked.packedShape.slice [axis checked] [start checked k] [start checked k + size checked k]
      [1] = checked.leadingShape ++ size checked k :: checked.trailingShape := by
  apply List.ext_getElem
  · simp [Shape.slice, Einops.Pack.packedShape, Shape.rank_eq_length]
    omega
  · intro m h₁ h₂
    simp only [Shape.slice, List.getElem_ofFn, Shape.valueAt]
    by_cases hm : m = checked.leadingShape.length
    · subst hm
      simp
    · have hne : (⟨m, by simpa [Shape.slice] using h₁⟩ : Fin (Shape.rank checked.packedShape)) ≠
          axis checked := fun e => hm (congrArg Fin.val e)
      rw [ite_eq_right hne, ite_eq_right hne, ite_eq_right hne]
      simp only [Shape.extent, Einops.Pack.packedShape, Nat.sub_zero, Nat.add_sub_cancel,
        Nat.div_one]
      rcases Nat.lt_or_gt_of_ne hm with hlt | hgt
      · rw [List.getElem_append_left hlt, List.getElem_append_left hlt]
      · have hl : checked.leadingShape.length ≤ m := hgt.le
        rw [List.getElem_append_right hl, List.getElem_append_right hl]
        obtain ⟨d, hd⟩ : ∃ d, m - checked.leadingShape.length = d + 1 :=
          ⟨m - checked.leadingShape.length - 1, by omega⟩
        simp only [hd, List.getElem_cons_succ]

/-- The slice of segment `k` has as many entries as component `k`. -/
theorem slice_size (k : Fin checked.inputShapes.length) :
    Shape.size (checked.packedShape.slice [axis checked] [start checked k]
      [start checked k + size checked k] [1]) = Shape.size (checked.inputShapes.get k) := by
  rw [slice_shape]
  exact (checked.input_size_eq_segment k).symm

/-- Reshaping a coordinate into equal shapes gives coordinates with equal indices. -/
theorem reindexEq_reshapeEquiv {s A B : Shape} (hAB : A = B) (h₁ : Shape.size A = Shape.size s)
    (h₂ : Shape.size B = Shape.size s) (c : Coord s) :
    Coord.reindexEq hAB (Coord.reshapeEquiv h₁ c) = Coord.reshapeEquiv h₂ c := by
  subst hAB
  simp

end Pack

/-- A checked unpack on the operator table: for each component, `Tensor.slice` of its segment of
the packed axis, then `Tensor.reshape` to the component's shape. -/
def unpack {α : Type} [Storage α] (checked : Einops.Pack) (x : checked.OutputTensor α) :
    checked.InputTensors α := fun k =>
  Tensor.reshape (Tensor.slice x _ _ _ _ (Pack.sliceValid checked k)) _ (Pack.slice_size checked k)

/-- The unpack program equals the coordinate denotation, for every scalar type and checked pack
plan. -/
@[grind =, einops =, einops_simps] theorem unpack_eq_denoteUnpack {α : Type} [Storage α]
    (checked : Einops.Pack)
    (x : checked.OutputTensor α) :
    unpack checked x = Semantics.denoteUnpack checked x := by
  funext k
  apply Tensor.ext
  intro ic
  rw [unpack, Tensor.reshape_apply_reshapeEquiv, Tensor.slice_apply,
    Semantics.denoteUnpack_apply]
  congr 1
  apply Coord.ext_index
  intro m hm
  have hr := Pack.reindexEq_reshapeEquiv (Pack.slice_shape checked k) (Pack.slice_size checked k)
    (checked.input_size_eq_segment k).symm ic
  rw [Coord.index_ofFun, dite_eq_left hm, Pack.index_packedCoordEquiv]
  simp only [Shape.valueAt]
  by_cases hax : m = checked.leadingShape.length
  · subst hax
    rw [ite_eq_left rfl, ite_eq_left rfl, ite_eq_left rfl, one_mul, Coord.val_get]
    have e := congrArg (fun c => Coord.index c checked.leadingShape.length) hr
    simp only [Coord.index_reindexEq] at e
    have hmid := Coord.index_appendEquiv_snd checked.leadingShape
      (Pack.size checked k :: checked.trailingShape)
      ((Coord.reshapeEquiv (checked.input_size_eq_segment k)).symm ic) 0
    rw [Coord.index_zero, zero_add, ← Coord.reshapeEquiv_symm] at hmid
    refine Eq.trans ?_ (finSigmaFinEquiv_val_congr checked.segmentLengths_length.symm
      (fun j => checked.segmentLengths.get j) (Pack.size checked)
      (fun i i' h => congrArg checked.segmentLengths.get
        (Fin.ext ((checked.segmentEquiv_val i).trans h))) (checked.segmentEquiv_val k) _ _ rfl).symm
    rw [finSigmaFinEquiv_apply]
    show Pack.start checked k + _ = Pack.start checked k + _
    congr 1
    rw [Coord.reshapeEquiv_symm] at hmid
    rw [hmid]
    · exact e
    · exact checked.input_size_eq_segment k
  · have hne : (⟨m, hm⟩ : Fin (Shape.rank checked.packedShape)) ≠ Pack.axis checked :=
      fun e => hax (congrArg Fin.val e)
    rw [ite_eq_right hne, ite_eq_right hne, ite_eq_right hax, zero_add, one_mul, Coord.val_get]
    have e := congrArg (fun c => Coord.index c m) hr
    simp only [Coord.index_reindexEq] at e
    rw [← Coord.reshapeEquiv_symm, ← e]
    rfl

/-- Unpacking a pack recovers every component, for every scalar type and checked pack plan. -/
@[simp, grind =, einops =] theorem unpack_pack {α : Type} [Storage α] (checked : Einops.Pack)
    (xs : checked.InputTensors α) : unpack checked (pack checked xs) = xs := by
  rw [pack_eq_denotePack, unpack_eq_denoteUnpack]
  exact Semantics.denoteUnpack_denotePack checked xs

/-- Packing the components of an unpack recovers the packed tensor, for every scalar type and
checked pack plan. -/
@[simp, grind =, einops =] theorem pack_unpack {α : Type} [Storage α] (checked : Einops.Pack)
    (x : checked.OutputTensor α) : pack checked (unpack checked x) = x := by
  rw [unpack_eq_denoteUnpack, pack_eq_denotePack]
  exact Semantics.denotePack_denoteUnpack checked x

/-- Pack is adjoint to unpack for the finite tensor pairing: the pairing of a pack with a packed
tensor is the sum over the components of the pairings with the unpacked segments. Multiplication
keeps its order, so it need not commute. -/
@[grind =, einops =, einops_simps] theorem dot_pack {R : Type} [Storage R] [AddCommMonoid R]
    [Mul R] (checked : Einops.Pack) (xs : checked.InputTensors R)
    (packedTensor : checked.OutputTensor R) :
    Tensor.dotProduct (pack checked xs) packedTensor =
      ∑ component, Tensor.dotProduct (xs component) (unpack checked packedTensor component) := by
  rw [pack_eq_denotePack, unpack_eq_denoteUnpack]
  simp only [Tensor.dotProduct, Semantics.denotePack_apply, Semantics.denoteUnpack_apply]
  rw [← Fintype.sum_sigma']
  refine Fintype.sum_equiv checked.packedCoordEquiv.symm _ _ ?_
  intro outputCoordinate
  simp

/-- Unpack is adjoint to pack with the packed tensor in the left slot of the pairing; it keeps the
order of the two factors of `dot_pack`. -/
@[einops_simps] theorem dot_unpack {R : Type} [Storage R] [AddCommMonoid R] [Mul R]
    (checked : Einops.Pack) (packedTensor : checked.OutputTensor R)
    (componentTensors : checked.InputTensors R) :
    (∑ component, Tensor.dotProduct (unpack checked packedTensor component)
        (componentTensors component)) =
      Tensor.dotProduct packedTensor (pack checked componentTensors) := by
  rw [pack_eq_denotePack, unpack_eq_denoteUnpack]
  simp only [Tensor.dotProduct, Semantics.denotePack_apply, Semantics.denoteUnpack_apply]
  rw [← Fintype.sum_sigma']
  refine Fintype.sum_equiv checked.packedCoordEquiv _ _ ?_
  intro componentCoordinate
  simp only [List.get_eq_getElem, Sigma.eta]
  exact congrArg
    (fun value => packedTensor (checked.packedCoordEquiv componentCoordinate) * value)
    ((congrArg (fun coordinate => componentTensors coordinate.1 coordinate.2)
      (checked.packedCoordEquiv.symm_apply_apply componentCoordinate)).symm)

-- The packed pairing holds every top-level parameter and avoids the dependent `Finset.sum`
-- expression that automatic pattern inference rejects.
grind_pattern dot_unpack => Tensor.dotProduct packedTensor (pack checked componentTensors)
grind_pattern [einops] dot_unpack => Tensor.dotProduct packedTensor (pack checked componentTensors)

end TorchLean.Einops.OpTable
