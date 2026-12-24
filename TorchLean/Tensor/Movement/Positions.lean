/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Stride
public import TorchLean.Tensor.Rep.Segment
import Mathlib.Tactic.Ring
import TorchLean.Tensor.Trust

/-!
# Flat positions of a gather as an outer sum

`Tensor.gather_apply` reads the operand at `h.source p ct cr`: `ct` is the coordinate of the index
tensor, `p` the index tuple there and `cr` the coordinate of the operand's remaining axes. The
row-major position of that coordinate is `gatherBase p ct + gatherRest cr`
(`Shape.GatherValid.linearize_source_eq`): the first term depends only on the index entry, the
second only on the remaining axes. At output entry `k` of `t ++ r` the two coordinates are those at
`k / size r` and `k % size r` (`Shape.Coord.appendEquiv_unlinearize`), so the positions of all
`size t * size r` output entries are the outer sum of the `size t` numbers `gatherBases` and the
`size r` numbers `gatherRests` (`Shape.GatherValid.linearize_source_outer`). The CUDA entries of
`Op.gather` and `Op.scatter` pass these two vectors to the device (`LibTorch.Buffer.gatherOuter`),
which forms the positions, instead of one position per output entry computed on the host, and the
CPU's `Tensor.gatherFast` reads its operand at them. Compiled code builds `gatherBases` as
`gatherBasesFast` (`gatherBases_eq_gatherBasesFast`), the sum over the axes a fold. A
broadcast over leading axes reads its source at the flat index modulo the trailing size
(`Shape.ofCoordFn_appendEquiv_snd`), with no coordinates built; `Tensor.broadcastLeading` is that
broadcast.

`scatter`, the transpose of `gather`, reads the same positions from the operand's side. `tupleBase`
is the position of one index tuple, a sum over the indexed axes; `axesIndex` takes a flat index of
the operand to the position of its indices along any list of axes (`weightedIndex_axesIndex`), so an
output entry finds its index tuple and its update from its flat index; `foldl_tuple` is the position
of a tuple in the shape of its axes. `Tensor.scatterFast` and the compiled pullbacks of `scatter`
run on them.

`axisLoop` runs a step at the sum of one offset per axis, for every coordinate in row-major order,
from one table of offsets per axis (`axisLoop_eq`, `axisLoop_ofFn`). `Tensor.pullAxes` and the
window tables (`gridTable`) are loops of it.

The statements hold for every operand shape, index tensor shape, list of indexed axes and list of
batch pairs that `Shape.GatherValid` admits.
-/

@[expose] public section

namespace TorchLean.Shape

variable {s t : Shape}

/-- The index along axis `a` of the operand coordinate that a gather reads, as far as the index
entry determines it: the index tuple's along an indexed axis, the index coordinate's along the
paired axis for a batch axis, and `0` along a remaining axis (`GatherValid.source`). -/
def gatherIndexPart (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord) (a : Fin s.rank) : Nat :=
  if ha : a ∈ dims then (p ⟨dims.idxOf a, List.idxOf_lt_length_iff.mpr ha⟩).val
  else
    match batchDims.find? (fun q => q.1 = a) with
    | some q => (Coord.get ct q.2).val
    | none => 0

/-- The index along axis `a` of the operand coordinate that a gather reads, as far as the remaining
axes' coordinate `cr` determines it: `cr`'s index along a remaining axis and `0` along an indexed
or batch axis (`GatherValid.source`). -/
def gatherRestPart (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) (a : Fin s.rank) : Nat :=
  if ha : a ∈ dims then 0
  else
    match hb : batchDims.find? (fun q => q.1 = a) with
    | some _ => 0
    | none =>
        have hRest : a ∈ s.otherAxes (dims ++ batchDims.map Prod.fst) := by
          simp only [mem_otherAxes, List.mem_append, List.mem_map, not_or, not_exists, not_and]
          exact ⟨ha, fun p hp hpa => by
            simpa [hpa] using List.find?_eq_none.mp hb p hp⟩
        ((Einops.AxisTuple.coordEquiv s.extent (s.otherAxes (dims ++ batchDims.map Prod.fst)))
          cr ⟨(s.otherAxes _).idxOf a, List.idxOf_lt_length_iff.mpr hRest⟩).val

/-- Along every axis, the index of the coordinate a gather reads is the sum of the part its index
entry determines and the part its remaining axes determine; one of the two is `0`. -/
theorem GatherValid.val_get_source {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord)
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) (a : Fin s.rank) :
    (Coord.get (h.source p ct cr) a).val =
      gatherIndexPart dims batchDims p ct a + gatherRestPart dims batchDims cr a := by
  unfold GatherValid.source gatherIndexPart gatherRestPart
  rw [Coord.get_ofFun]
  by_cases ha : a ∈ dims
  · simp only [ha, dite_true, Fin.val_cast, Nat.add_zero]
  · simp only [ha, dite_false]
    split
    · rename_i q hq
      split
      · rename_i q' hq'
        split
        · simp only [Fin.val_cast, Nat.add_zero]
          rw [hq] at hq'
          cases hq'
          rfl
        · rename_i hnone
          rw [hq] at hnone
          cases hnone
      · rename_i hnone
        rw [hq] at hnone
        cases hnone
    · rename_i hq
      split
      · rename_i q' hq'
        rw [hq] at hq'
        cases hq'
      · split
        · rename_i q'' hq''
          rw [hq] at hq''
          cases hq''
        · simp only [Fin.val_cast, Nat.zero_add]

/-- The row-major position, in the operand, of the part of a gathered coordinate that the index
entry `(p, ct)` determines. -/
def gatherBase (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord) : Nat :=
  ∑ a, gatherIndexPart dims batchDims p ct a * s.stride a

/-- The row-major position, in the operand, of the part of a gathered coordinate that the
remaining axes' coordinate `cr` determines. -/
def gatherRest (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) : Nat :=
  ∑ a, gatherRestPart dims batchDims cr a * s.stride a

/-- The position a gather reads is the position its index entry determines plus the position its
remaining axes determine. -/
theorem GatherValid.linearize_source_eq {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord)
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) :
    (Coord.linearize (h.source p ct cr)).val =
      gatherBase dims batchDims p ct + gatherRest dims batchDims cr := by
  rw [Coord.linearize_val_eq_sum, gatherBase, gatherRest, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun a _ => by rw [h.val_get_source, Nat.add_mul]

/-- An index below `size (t ++ r)` divided by `size r` is below `size t`. -/
theorem div_size_lt {t r : Shape} {k : Nat} (hk : k < Shape.size (t ++ r)) :
    k / Shape.size r < Shape.size t := by
  rw [Shape.size_append] at hk
  exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hk)

/-- An index below `size (t ++ r)` modulo `size r` is below `size r`. -/
theorem mod_size_lt {t r : Shape} {k : Nat} (hk : k < Shape.size (t ++ r)) :
    k % Shape.size r < Shape.size r := by
  rw [Shape.size_append] at hk
  exact Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by simp [h0] at hk)

/-- At flat index `k` of `t ++ r`, the coordinates of `t` and of `r` are those at `k / size r` and
`k % size r`. -/
theorem Coord.appendEquiv_unlinearize (t r : Shape) (k : Fin (Shape.size (t ++ r))) :
    Coord.appendEquiv t r (Coord.unlinearize k) =
      (Coord.unlinearize ⟨k / Shape.size r, div_size_lt k.isLt⟩,
        Coord.unlinearize ⟨k % Shape.size r, mod_size_lt k.isLt⟩) := by
  generalize hparts : Coord.appendEquiv t r (Coord.unlinearize k) = parts
  obtain ⟨ct, cr⟩ := parts
  have hk : k.val = (Coord.linearize cr).val + Shape.size r * (Coord.linearize ct).val := by
    rw [← Coord.linearize_appendEquiv_symm_val, ← hparts, Equiv.symm_apply_apply,
      Coord.linearize_unlinearize]
  have hcr := (Coord.linearize cr).isLt
  have hr : 0 < Shape.size r := Nat.lt_of_le_of_lt (Nat.zero_le _) hcr
  have hdiv : k.val / Shape.size r = (Coord.linearize ct).val := by
    rw [hk, Nat.add_mul_div_left _ _ hr, Nat.div_eq_of_lt hcr, Nat.zero_add]
  have hmod : k.val % Shape.size r = (Coord.linearize cr).val := by
    rw [hk, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hcr]
  refine Prod.ext ?_ ?_
  · show ct = _
    conv_lhs => rw [← Coord.unlinearize_linearize ct]
    exact congrArg Coord.unlinearize (Fin.ext hdiv.symm)
  · show cr = _
    conv_lhs => rw [← Coord.unlinearize_linearize cr]
    exact congrArg Coord.unlinearize (Fin.ext hmod.symm)

/-- At flat index `k` of `t ++ r`, the coordinate of `r` linearizes to `k % size r`. -/
theorem Coord.linearize_appendEquiv_snd (t r : Shape) (c : Coord (t ++ r)) :
    (Coord.linearize (Coord.appendEquiv t r c).2).val =
      (Coord.linearize c).val % Shape.size r := by
  have h := Coord.appendEquiv_unlinearize t r (Coord.linearize c)
  rw [Coord.unlinearize_linearize] at h
  rw [h, Coord.linearize_unlinearize]

/-- A tensor of `t ++ r` that reads `x` at its trailing coordinate, the broadcast of `x` over the
leading axes `t`, reads `x` at the flat index modulo `size r`: entry `k` is entry `k % size r` of
`x`, with no coordinates built. -/
theorem ofCoordFn_appendEquiv_snd {β : Type} [Storage β] (t r : Shape) (x : Tensor β r) :
    Tensor.ofCoordFn (fun c => x (Coord.appendEquiv t r c).2) =
      Tensor.ofFlatFn fun k : Fin (Shape.size (t ++ r)) =>
        x.getFlat ⟨k.val % Shape.size r, mod_size_lt k.isLt⟩ := by
  refine Tensor.ext fun c => ?_
  rw [Tensor.get_ofCoordFn, Tensor.get_ofFlatFn]
  change x.getFlat (Coord.linearize (Coord.appendEquiv t r c).2) = _
  congr 1
  exact Fin.ext (Coord.linearize_appendEquiv_snd t r c)

/-- The positions that the index entries of `indices` determine, in row-major order of the index
tensor: entry `i` is `gatherBase` at the index tuple and coordinate there. -/
def gatherBases (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size t) =>
    let ct := Coord.unlinearize i
    gatherBase dims batchDims (indices ct) ct

/-- `gatherBases` as compiled code runs it (`gatherBases_eq_gatherBasesFast`): each index entry
read at its flat index, and the sum over the operand's axes a fold, with no finite set, and no
coordinate linearized again, for each index entry. -/
def gatherBasesFast (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size t) =>
    let ct := Coord.unlinearize i
    let p := indices.getFlat i
    Fin.foldl s.rank (fun acc a => acc + gatherIndexPart dims batchDims p ct a * s.stride a) 0

/-- Compiled code runs `gatherBasesFast` in place of `gatherBases`, for every operand and index
shape, list of indexed axes and list of batch pairs: the CPU gather (`Tensor.gatherFast`), the
CUDA gather entry (and so the label gather of every cross-entropy on class indices) among them. -/
@[csimp] theorem gatherBases_eq_gatherBasesFast : @gatherBases = @gatherBasesFast := by
  funext s t dims batchDims indices
  unfold gatherBases gatherBasesFast gatherBase
  congr 1
  funext i
  have hp : indices (Coord.unlinearize i) = indices.getFlat i := by
    change indices.getFlat (Coord.linearize (Coord.unlinearize i)) = indices.getFlat i
    rw [Coord.linearize_unlinearize]
  simp only [hp]
  rw [Fin.foldl_eq_finRange_foldl]
  have hfold : ∀ f : Fin s.rank → Nat,
      (List.finRange s.rank).foldl (fun acc a => acc + f a) 0 = ∑ a, f a :=
    fun f => by rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [hfold]

/-- `compute ()`: the positions that an index operation derives from the host index data `owner` by
the derivation `key` names, such as `gatherBases`. Compiled code keeps the arrays it has computed
in a bounded table of the process (`torchlean_positions_memo`, `csrc/cpu/torchlean_tensor.c`) and
returns the kept array, without running `compute`, for an owner that is the object it computed one
for under the same key, or an owner array of small naturals with the same entries as such an
object, and only when `compute` is the same closure as the kept one's, compared as runtime values
(the same code and equal captured values). So the result is `compute ()` for every argument,
whatever the key; positions derived from index data that do not change, such as a graph's edge
lists, are computed once, and the device cache of constants finds the same array at every call
(`LibTorch.Buffer.gatherOuter`). The table holds a reference to each owner, closure and array it
keeps, so none of them changes or is freed while it is kept. -/
@[extern "torchlean_positions_memo", trusted host]
def Positions.memo {β : Type*} (_owner : @& β) (_key : @& String) (compute : Unit → Array Nat) :
    Array Nat :=
  compute ()

/-- The positions that the remaining axes determine, in row-major order of the remaining axes:
entry `j` is `gatherRest` at the coordinate there. -/
def gatherRests (s : Shape) (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) : Array Nat :=
  Array.ofFn fun j : Fin (Shape.size (s.eraseAxes (dims ++ batchDims.map Prod.fst))) =>
    gatherRest dims batchDims (Coord.unlinearize j)

/-- The positions of a gather are an outer sum: the coordinate that output entry `k` of
`t ++ r` reads (`Tensor.gather_apply`), linearized, is entry `k / size r` of `gatherBases` plus
entry `k % size r` of `gatherRests`, for every gather that `GatherValid` admits. -/
theorem GatherValid.linearize_source_outer {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (indices : Tensor (Einops.AxisTuple s.extent dims) t)
    (k : Fin (Shape.size (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)))) :
    let parts := Coord.appendEquiv t (s.eraseAxes (dims ++ batchDims.map Prod.fst))
      (Coord.unlinearize k)
    (Coord.linearize (h.source (indices parts.1) parts.1 parts.2)).val =
      (gatherBases dims batchDims indices).getD (k / Shape.size
          (s.eraseAxes (dims ++ batchDims.map Prod.fst))) 0 +
        (gatherRests s dims batchDims).getD
          (k % Shape.size (s.eraseAxes (dims ++ batchDims.map Prod.fst))) 0 := by
  intro parts
  rw [h.linearize_source_eq]
  have hparts : parts = _ := Coord.appendEquiv_unlinearize t
    (s.eraseAxes (dims ++ batchDims.map Prod.fst)) k
  rw [hparts]
  simp [gatherBases, gatherRests, Array.getD_eq_getD_getElem?, div_size_lt k.isLt,
    mod_size_lt k.isLt]

/-- The strides of `s` along the axes `dims`, in order. -/
def axisStrides (dims : List (Fin s.rank)) : Array Nat :=
  Array.ofFn fun j : Fin dims.length => s.stride (dims.get j)

/-- The row-major position in `s` that the index tuple `p` names along the axes `dims`, whose
strides are `strides` (`axisStrides dims`): the sum over the axes of the index times the stride,
one step per axis. It is `gatherBase dims []` (`tupleBase_axisStrides`). -/
def tupleBase {dims : List (Fin s.rank)} (strides : Array Nat)
    (p : Einops.AxisTuple s.extent dims) : Nat :=
  Fin.foldl dims.length (fun acc j => acc + (p j).val * strides.getD j.val 0) 0

/-- For axes without repeats, the position of a tuple is `gatherBase` with no batch pairs, at every
coordinate of the index tensor. -/
theorem tupleBase_axisStrides {dims : List (Fin s.rank)} (h : dims.Nodup)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord) :
    tupleBase (axisStrides dims) p = gatherBase dims [] p ct := by
  have hstride (j : Fin dims.length) :
      (axisStrides dims).getD j.val 0 = s.stride (dims.get j) := by
    simp [axisStrides, Array.getD_eq_getD_getElem?]
  simp only [tupleBase, gatherBase, hstride]
  rw [Fin.foldl_eq_finRange_foldl]
  have hfold : ∀ f : Fin dims.length → Nat,
      (List.finRange dims.length).foldl (fun acc j => acc + f j) 0 = ∑ j, f j :=
    fun f => by rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [hfold]
  have key : ∀ a : Fin s.rank, (∑ j : Fin dims.length,
      if dims.get j = a then (p j).val * s.stride (dims.get j) else 0) =
      gatherIndexPart dims [] p ct a * s.stride a := by
    intro a
    by_cases ha : a ∈ dims
    · have hlt : dims.idxOf a < dims.length := List.idxOf_lt_length_iff.mpr ha
      rw [gatherIndexPart, dite_eq_left ha, Finset.sum_eq_single ⟨dims.idxOf a, hlt⟩]
      · rw [ite_eq_left (List.idxOf_get hlt)]
        exact congrArg (fun b => (p ⟨_, hlt⟩).val * s.stride b) (List.idxOf_get hlt)
      · intro j _ hj
        refine ite_eq_right fun hja => hj (Fin.ext ?_)
        subst hja
        exact (List.get_idxOf h j).symm
      · intro hn
        exact absurd (Finset.mem_univ _) hn
    · rw [gatherIndexPart, dite_eq_right ha]
      simp only [List.find?_nil, Nat.zero_mul]
      exact Finset.sum_eq_zero fun j _ =>
        ite_eq_right fun hja => absurd (hja ▸ List.get_mem dims j) ha
  calc ∑ j, (p j).val * s.stride (dims.get j)
      = ∑ j, ∑ a : Fin s.rank,
          if dims.get j = a then (p j).val * s.stride (dims.get j) else 0 := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_univ _)]
    _ = ∑ a : Fin s.rank, ∑ j,
          if dims.get j = a then (p j).val * s.stride (dims.get j) else 0 := Finset.sum_comm
    _ = _ := Finset.sum_congr rfl fun a _ => key a

/-- The weight of axis `a` in the row-major position of the indices along the axes `l`: the sum
over the occurrences of `a` in `l` of the size of the axes after it. -/
def axisWeight : List (Fin s.rank) → Fin s.rank → Nat
  | [], _ => 0
  | b :: l, a => (if b = a then Shape.size (l.map s.extent) else 0) + axisWeight l a

/-- The position of the indices of `c` along the axes `l`, in the shape of those axes, is the sum
over the axes of `s` of the index of `c` times the axis's weight. -/
theorem sum_get_mul_axisWeight (c : s.Coord) : (l : List (Fin s.rank)) →
    ∑ a, (Coord.get c a).val * axisWeight l a =
      (Coord.linearize ((Einops.AxisTuple.coordEquiv s.extent l).symm
        fun k => Coord.get c (l.get k))).val
  | [] => by simp [axisWeight]; rfl
  | b :: l => by
      have e : (Coord.linearize ((Einops.AxisTuple.coordEquiv s.extent (b :: l)).symm
          fun k => Coord.get c ((b :: l).get k))).val =
          (Coord.linearize ((Einops.AxisTuple.coordEquiv s.extent l).symm
            fun k => Coord.get c (l.get k))).val +
            Shape.size (l.map s.extent) * (Coord.get c b).val := rfl
      rw [e, ← sum_get_mul_axisWeight c l]
      simp only [axisWeight, Nat.mul_add, Finset.sum_add_distrib, mul_ite, Nat.mul_zero,
        Finset.sum_ite_eq, Finset.mem_univ, ite_true]
      ring

/-- The strides of `s`, each with the axis's weight in the position along the axes `l`:
`weightedIndex` with them takes a flat index of `s` to the row-major position, in the shape of the
axes `l`, of its indices along them (`weightedIndex_axesIndex`), with no coordinate built. -/
def axesIndex (l : List (Fin s.rank)) : List (Nat × Nat) :=
  List.ofFn fun a => (s.stride a, axisWeight l a)

/-- `weightedIndex` with `axesIndex l` reads the position along the axes `l`, whatever axes they
are: repeated, missing or in any order. -/
theorem weightedIndex_axesIndex (l : List (Fin s.rank)) (c : s.Coord) :
    weightedIndex (axesIndex l) (Coord.linearize c).val =
      (Coord.linearize ((Einops.AxisTuple.coordEquiv s.extent l).symm
        fun k => Coord.get c (l.get k))).val := by
  rw [axesIndex, weightedIndex_ofFn, Coord.unlinearize_linearize, sum_get_mul_axisWeight]

/-- The position along the axes `l` is within their shape. -/
theorem weightedIndex_axesIndex_lt (l : List (Fin s.rank)) (o : Fin (Shape.size s)) :
    weightedIndex (axesIndex l) o.val < Shape.size (l.map s.extent) := by
  have h := weightedIndex_axesIndex l (Coord.unlinearize o)
  rw [Coord.linearize_unlinearize] at h
  rw [h]
  exact (Coord.linearize _).isLt

/-- The row-major position of a tuple of indices along the axes `l`, one step per axis from the
first. -/
theorem foldl_tuple {ι : Type} (len : ι → Nat) : (l : List ι) → (p : Einops.AxisTuple len l) →
    (start : Nat) →
    Fin.foldl l.length (fun acc k => acc * len (l.get k) + (p k).val) start =
      start * Shape.size (l.map len) +
        (Coord.linearize ((Einops.AxisTuple.coordEquiv len l).symm p)).val
  | [], _, start => by simp; rfl
  | a :: l, p, start => by
      have ih := foldl_tuple len l (fun k => p k.succ) (start * len a + (p 0).val)
      refine ((Fin.foldl_succ _ _).trans ih).trans ?_
      have e : (Coord.linearize ((Einops.AxisTuple.coordEquiv len (a :: l)).symm p)).val =
          (Coord.linearize ((Einops.AxisTuple.coordEquiv len l).symm fun k => p k.succ)).val +
            Shape.size (l.map len) * (p 0).val := rfl
      rw [e]
      simp only [List.map_cons, Shape.size_cons]
      ring

/-- Position `j` of row `i` of the entries of `t ++ r` is in bounds. -/
theorem mul_size_add_lt {t r : Shape} (i : Fin (Shape.size t)) {j : Nat}
    (hj : j < Shape.size r) : i.val * Shape.size r + j < Shape.size (t ++ r) := by
  rw [Shape.size_append]
  calc i.val * Shape.size r + j < i.val * Shape.size r + Shape.size r := by omega
    _ = (i.val + 1) * Shape.size r := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ i.isLt

/-- The entry of a tensor of `t ++ r` at a pair of coordinates is its entry at `i * size r` plus
the position in `r`. -/
theorem get_appendEquiv_symm {β : Type} [Storage β] {t r : Shape} (x : Tensor β (t ++ r))
    (i : Fin (Shape.size t)) (c : r.Coord) :
    x ((Coord.appendEquiv t r).symm (Coord.unlinearize i, c)) =
      x.getFlat ⟨i.val * Shape.size r + (Coord.linearize c).val,
        mul_size_add_lt i (Coord.linearize c).isLt⟩ := by
  change x.getFlat (Coord.linearize _) = _
  congr 1
  apply Fin.ext
  rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_unlinearize]
  dsimp only
  ring

/-! ## The loop over the axes -/

/-- Run `emit`, for every coordinate of the axes with the listed offset tables in row-major order,
at `base` plus the offsets that the tables give its indices. -/
@[specialize] def axisLoop {β : Type*} (emit : Nat → β → β) : List (Array Nat) → Nat → β → β
  | [], base, acc => emit base acc
  | [table], base, acc => table.foldl (fun acc o => emit (base + o) acc) acc
  | table :: rest, base, acc =>
    table.foldl (fun acc o => axisLoop emit rest (base + o) acc) acc

/-- The loop over a first axis runs the loop over the others at each of its offsets. -/
theorem axisLoop_cons {β : Type*} (emit : Nat → β → β) (table : Array Nat)
    (rest : List (Array Nat)) (base : Nat) (acc : β) :
    axisLoop emit (table :: rest) base acc =
      table.foldl (fun acc o => axisLoop emit rest (base + o) acc) acc := by
  cases rest <;> simp only [axisLoop]

/-- Folding over a tabulated array is folding over the indices. -/
private theorem array_foldl_ofFn {β γ : Type*} {n : Nat} (g : Fin n → β) (f : γ → β → γ)
    (init : γ) :
    (Array.ofFn g).foldl f init = Fin.foldl n (fun acc i => f acc (g i)) init := by
  rw [← Array.foldl_toList, Array.toList_ofFn, List.ofFn_eq_map, List.foldl_map,
    ← Fin.foldl_eq_foldl_finRange]

/-- The loop over the axes of a shape `t` runs `emit` at the sum of the offsets of every coordinate
of `t`, in row-major order. -/
theorem axisLoop_eq {β : Type*} (emit : Nat → β → β) {t : Shape}
    (offset : (d : Fin t.rank) → Fin (t.extent d) → Nat) (base : Nat) (acc : β) :
    axisLoop emit (List.ofFn fun d => Array.ofFn (offset d)) base acc =
      Fin.foldl (Shape.size t) (fun acc o =>
        emit (base + ∑ d, offset d (Coord.get (Coord.unlinearize o) d)) acc) acc := by
  induction t generalizing base acc with
  | scalar => rfl
  | dim n t ih =>
    have hl : (List.ofFn fun d => Array.ofFn (offset d)) =
        Array.ofFn (n := n) (offset (0 : Fin (t.rank + 1))) ::
          List.ofFn fun d : Fin t.rank => Array.ofFn (n := t.extent d) (offset d.succ) :=
      List.ofFn_succ (n := t.rank)
    rw [hl, axisLoop_cons]
    refine (array_foldl_ofFn (n := n) _ _ _).trans ?_
    refine Eq.trans (congrArg₂ (fun (F : β → Fin n → β) (x : β) => Fin.foldl n F x)
      (funext₂ fun acc i => ih (fun d => offset d.succ) _ acc) rfl) ?_
    refine (Storage.fin_foldl_mul (rows := n) (n := Shape.size t) (fun acc i o => emit
      (base + offset (0 : Fin (t.rank + 1)) i +
        ∑ d : Fin t.rank, offset d.succ (Coord.get (Coord.unlinearize o) d)) acc) acc).trans ?_
    refine congrArg₂ (fun (F : β → Fin (n * Shape.size t) → β) (x : β) =>
      Fin.foldl (n * Shape.size t) F x) (funext₂ fun acc o => ?_) rfl
    have ho (o : Fin (Shape.size (n :: t))) : Coord.unlinearize o =
        (⟨o.val / Shape.size t, Nat.div_lt_of_lt_mul (o.isLt.trans_eq (Nat.mul_comm n _))⟩,
          Coord.unlinearize ⟨o.val % Shape.size t, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by
            have := o.isLt
            simp [h] at this)⟩) := by
      apply Coord.linearize_injective
      apply Fin.ext
      rw [Coord.linearize_unlinearize, Coord.linearize_cons_val, Coord.linearize_unlinearize,
        Nat.mod_add_div]
    have hsum (c : Coord (n :: t)) := Fin.sum_univ_succ (n := t.rank) fun d =>
      offset d (Coord.get c d)
    rw [Nat.add_assoc]
    exact congrArg (fun e => emit (base + e) acc) ((hsum _).symm.trans
      (congrArg (fun c => ∑ d, offset d (Coord.get c d)) (ho o).symm))

/-- `axisLoop_eq` for the shape of `r` extents, each index read from the flat index of its
coordinate. -/
theorem axisLoop_ofFn {β : Type*} (emit : Nat → β → β) {r : Nat} (n : Fin r → Nat)
    (offset : Fin r → Nat → Nat) (base : Nat) (acc : β) :
    axisLoop emit (List.ofFn fun i => Array.ofFn fun k : Fin (n i) => offset i k.val) base acc =
      Fin.foldl (Shape.size (List.ofFn n)) (fun acc o =>
        emit (base + ∑ i : Fin r,
          offset i (o.val / Shape.size ((List.ofFn n).drop (i.val + 1)) % n i)) acc) acc := by
  have hr : Shape.rank (List.ofFn n) = r := by simp [Shape.rank_eq_length]
  have he (d : Fin (Shape.rank (List.ofFn n))) :
      Shape.extent (List.ofFn n) d = n (d.cast hr) := by
    simp only [Shape.extent, List.getElem_ofFn]
    rfl
  have hl : (List.ofFn fun i => Array.ofFn fun k : Fin (n i) => offset i k.val) =
      List.ofFn fun d : Fin (Shape.rank (List.ofFn n)) =>
        Array.ofFn fun k : Fin (Shape.extent (List.ofFn n) d) => offset (d.cast hr) k.val := by
    apply List.ext_getElem
    · simp [hr]
    · intro i h₁ h₂
      rw [List.getElem_ofFn, List.getElem_ofFn]
      apply Array.ext
      · simp only [Array.size_ofFn, he]
        rfl
      · intro k h₃ h₄
        rw [Array.getElem_ofFn, Array.getElem_ofFn]
        rfl
  rw [hl, axisLoop_eq]
  congr 1
  funext acc o
  congr 2
  refine (Finset.sum_congr rfl fun d _ => ?_).trans (Fin.sum_congr' (fun i : Fin r =>
    offset i (o.val / Shape.size ((List.ofFn n).drop (i.val + 1)) % n i)) hr)
  rw [Coord.val_get_eq_div_mod, Coord.linearize_unlinearize, he]
  rfl

end TorchLean.Shape

namespace TorchLean.Tensor

/-- `x` repeated over every index of the leading shape `t`, the broadcast of `x` to `t ++ r`: entry
`k` is entry `k % size r` of `x`, so it reads `x` at the trailing coordinates of each coordinate
(`Shape.ofCoordFn_appendEquiv_snd`), with no coordinates built. -/
def broadcastLeading {β : Type} [Storage β] (t : Shape) {r : Shape} (x : Tensor β r) :
    Tensor β (t ++ r) :=
  Tensor.ofFlatFn fun k => x.getFlat ⟨k.val % Shape.size r, Shape.mod_size_lt k.isLt⟩

end TorchLean.Tensor
