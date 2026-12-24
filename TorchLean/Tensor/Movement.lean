/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Algebra.BigOperators.Fin
public import TorchLean.Tensor.Axes
public import TorchLean.Tensor.Stride
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Conversion
public import TorchLean.Tensor.Rep.Segment
public import TorchLean.Tensor.Movement.Positions
import Mathlib.Tactic.Ring

/-!
# Data movement on any axes

These operators take the axes they act on as `Fin s.rank` arguments and work at every rank. Each
output entry of an operator in the table, of `sliceBackward` or of `padBackward` is an input entry
or a constant (the padding value of `pad`, the coordinates of `broadcastedIota`, the zeros of
`sliceBackward`), so they do no arithmetic and add no rounding. Each operator in the table has a
read lemma `op_apply` that gives its value at an output coordinate.

| Operator | PyTorch | JAX |
| --- | --- | --- |
| `broadcast x t dims` | `expand`, `unsqueeze` | `broadcast_in_dim` |
| `permute x σ out` | `permute` | `transpose` |
| `reshape x t` | `reshape` | `reshape` |
| `slice x dims starts stops steps` | `x[a:b:c]` | `slice` |
| `narrow x dim start length` | `narrow` | `slice_in_dim` |
| `pad x low high interior value` | `F.pad` (constant) | `pad` |
| `cat dim sizes xs out` | `cat` | `concatenate` |
| `flip x dims` | `flip` | `rev` |
| `broadcastedIota s dim` | `arange`, broadcast | `iota` |
| `gather x dims batchDims indices out` | `gather`, `index_select`, `embedding` | `gather` |

`sliceBackward`, the pullback of `slice`, writes each upstream entry back where the slice read it
and zero elsewhere. `padBackward`, the pullback of `pad` to its input, reads the upstream entry at
`padPosition`, where `pad` placed the input entry (`pad_padPosition`). `resizeAlong`, which fits
one axis to a length by trimming its end or padding it with zeros, reads its input through two
splittings of the coordinates into an index along that axis and the others, and swapping them is
its pullback. `broadcastBackward dims h`, the pullback of `broadcast`, is the one operator here that
adds. It sums over each axis of `t` that no axis of `s` is placed at and over each repeated axis of
extent one, one zero-seeded sum per axis, by recursion over the axes of `t`. PyTorch's
right-aligned placement of `cb : CanBroadcastTo s t` is `cb.dims`. At `s = t` the only placement
is the identity, where `broadcast` and the reduction return their argument (`broadcast_self`,
`broadcastBackward_self`).

`reshape` is `Tensor.reshape`, and `reshape_apply` reads it. `permute`, `cat` and `gather` take
their output shape `out` as an argument with a proof that it is the shape they compute, which the
`tensor_shape` tactic supplies by default. A pull whose source offset is `base` plus a weighted
sum of the output's indices is the strided pull `pullStrided base w` (`pull_eq_pullStrided`, proved
once), which writes the output row by row and reads each row at offsets `w[last]` apart. Compiled
code computes `broadcast`, `permute`, `slice`, `narrow` and `padBackward` as such pulls
(`broadcast_eq_broadcastFast` with `broadcastWeights` and `linearize_broadcastSource`,
`permute_eq_permuteFast` with `weightedIndex_permute`, `slice_eq_sliceFast` with `linearize_slice`,
`narrow_eq_narrowFast` with `linearize_narrow`, `padBackward_eq_padBackwardFast` with
`linearize_padPosition`), building no coordinate. A pull that sends each axis through a partial map
of its own is `pullAxes`, which adds up offsets tabulated once per axis and writes a constant where
an axis gives none (`pullAxes_apply`); compiled code computes `pad`, `sliceBackward` and `flip` so
(`pad_eq_padFast`, `sliceBackward_eq_sliceBackwardFast`, `flip_eq_flipFast`). It computes `gather`
through `gather_eq_gatherFast`, which reads each output entry at the outer sum of two position
tables computed once per call
(`Shape.GatherValid.linearize_source_outer`).
`cat` is the family concatenation `Tensor.concatAxis`,
with the axes before `dim` leading and the axes after it trailing.

The `index_*` lemmas give the indices of the coordinates that `Coord.setEquiv`,
`Coord.axisEquiv` and `Shape.Coord.appendEquiv` build. `cat_apply` compares
coordinates through them, as do the lemmas of `TorchLean.Tensor.Movement.SpecialForms`.

`Shape.adjacentSwap s depth` is the permutation exchanging the axes `depth` and `depth + 1`, so
`permute x (Shape.adjacentSwap [m, n] 0) [n, m]` is the transpose of a matrix. An index selection
is `gather` along one axis that batches every other axis with itself (`Shape.selectDims`,
`Shape.selectBatch`, `selectIndices`), and a scatter-add along one axis scatters over every axis
at the index tuples of `selectSources`.

Each operator is a hand transcription of the PyTorch and JAX semantics in the table. An imported
index outside its axis stops the run, as torch raises.
-/

@[expose] public section

universe u v w x

open TorchLean.Shape.Coord (linearize unlinearize)
open TorchLean.Shape (rank rank_cons)
open TorchLean.Shape (rank_eq_length)

namespace TorchLean.Shape

/-- A vector of extent `n` broadcasts along the first axis of the shape `n :: s`. -/
theorem broadcastDims_head (n : Nat) (s : Shape) :
    BroadcastDims [n] (n :: s) fun _ => ⟨0, by simp [Shape.rank_eq_length]⟩ where
  strictMono i j hij := absurd hij (by
    have := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at this
    rw [Fin.lt_def]
    omega)
  extent_eq i := by
    match i with
    | ⟨0, _⟩ => exact Or.inr rfl
    | ⟨k + 1, hk⟩ => exact absurd hk (by simp [Shape.rank_eq_length])

/-- A vector of extent `n` broadcasts along the second axis of the shape `[m, n]`. -/
theorem broadcastDims_second (m n : Nat) :
    BroadcastDims [n] [m, n] fun _ => ⟨1, by simp [Shape.rank_eq_length]⟩ where
  strictMono i j hij := absurd hij (by
    have := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at this
    rw [Fin.lt_def]
    omega)
  extent_eq i := by
    match i with
    | ⟨0, _⟩ => exact Or.inr rfl
    | ⟨k + 1, hk⟩ => exact absurd hk (by simp [Shape.rank_eq_length])

/-! ## Swapping adjacent axes -/

/-- The position that swapping positions `depth` and `depth + 1` sends `k` to. -/
private def swapIndex (depth k : Nat) : Nat :=
  if k = depth then depth + 1 else if k = depth + 1 then depth else k

/-- Swapping adjacent extents at `depth` moves extent `swapIndex depth k` to position `k`. -/
private theorem getElem?_swapAdjacentAtDepth : (depth : Nat) → (s : Shape) →
    depth + 1 < s.length → (k : Nat) →
    (s.swapAdjacentAtDepth depth)[k]? = s[swapIndex depth k]?
  | 0, a :: b :: rest, _, k => by
      rcases k with _ | _ | k <;> simp [Shape.swapAdjacentAtDepth, swapIndex]
  | depth + 1, a :: rest, h, k => by
      have hRest : depth + 1 < rest.length := by simp at h; omega
      cases k with
      | zero => simp [Shape.swapAdjacentAtDepth, swapIndex]
      | succ k =>
          simp only [Shape.swapAdjacentAtDepth, List.getElem?_cons_succ]
          rw [getElem?_swapAdjacentAtDepth depth rest hRest k]
          unfold swapIndex
          split_ifs <;> first | omega | simp_all

/-- Swapping adjacent extents is permuting by the transposition of the two positions. -/
theorem permute_swap (s : Shape) (depth : Nat) (h : depth + 1 < s.rank) :
    s.permute (Equiv.swap ⟨depth, by omega⟩ ⟨depth + 1, h⟩) = s.swapAdjacentAtDepth depth := by
  apply List.ext_getElem?
  intro k
  rw [getElem?_swapAdjacentAtDepth depth s (by rwa [← Shape.rank_eq_length])]
  simp only [permute, List.getElem?_ofFn]
  by_cases hk : k < s.rank
  · have hk' : swapIndex depth k < s.length := by
      rw [← Shape.rank_eq_length]; unfold swapIndex; split_ifs <;> omega
    rw [List.getElem?_eq_getElem hk', dite_eq_left hk]
    simp only [Option.some.injEq, extent, Equiv.swap_apply_def, Fin.ext_iff]
    unfold swapIndex
    split_ifs <;> simp_all
  · rw [dite_eq_right hk, eq_comm, List.getElem?_eq_none]
    rw [← Shape.rank_eq_length]; unfold swapIndex; split_ifs <;> omega

/-- With fewer than two axes left at `depth`, swapping adjacent extents changes nothing. -/
theorem swapAdjacentAtDepth_of_rank_le (depth : Nat) (s : Shape)
    (h : s.rank ≤ depth + 1) : s.swapAdjacentAtDepth depth = s := by
  induction depth generalizing s with
  | zero =>
      match s, h with
      | [], _ => rfl
      | [_], _ => rfl
      | _ :: _ :: _, h => exact absurd h (by simp)
  | succ depth ih =>
      match s, h with
      | [], _ => rfl
      | _ :: rest, h =>
          simp only [swapAdjacentAtDepth]
          rw [ih rest (by simp only [Shape.rank_cons] at h; omega)]

/-- The permutation exchanging axes `depth` and `depth + 1` of `s`, and the identity when `s` has
fewer than `depth + 2` axes. It is irreducible, so that `tensor_shape` proves the output shape of a
`permute` by it with `permute_adjacentSwap`. -/
@[irreducible] def adjacentSwap (s : Shape) (depth : Nat) : Equiv.Perm (Fin s.rank) :=
  if h : depth + 1 < s.rank then Equiv.swap ⟨depth, by omega⟩ ⟨depth + 1, h⟩ else Equiv.refl _

/-- Permuting by the adjacent swap at `depth` swaps the extents at `depth` and `depth + 1`. -/
@[tensor_shape_simps] theorem permute_adjacentSwap (s : Shape) (depth : Nat) :
    s.permute (s.adjacentSwap depth) = s.swapAdjacentAtDepth depth := by
  unfold adjacentSwap
  split_ifs with h
  · exact s.permute_swap depth h
  · rw [permute_refl, swapAdjacentAtDepth_of_rank_le depth s (by omega)]

attribute [tensor_shape_simps] swapAdjacentAtDepth_involutive swapAdjacentAtDepth_append_rank

end TorchLean.Shape

namespace TorchLean.Tensor

open Shape (Coord)

variable {α : Type u} [Storage α] {s : Shape}

/-! ## Broadcasting -/

/-- Broadcast `x` to the shape `t`, placing axis `i` of `x` at axis `dims i` of `t`: the pull along
`broadcastSource dims h` (`TorchLean.Tensor.Axes`). The result is constant along the other axes of
`t`, and an axis of extent one is repeated along its target axis. -/
def broadcast (x : Tensor α s) (t : Shape) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) : Tensor α t :=
  Tensor.pull (broadcastSource dims h) x

/-- An output coordinate of `broadcast` reads `x` at its indices along the axes `dims i`, and at
index zero along each axis of extent one. -/
@[simp] theorem broadcast_apply (x : Tensor α s) (t : Shape) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (c : t.Coord) :
    broadcast x t dims h c = x (Shape.Coord.ofFun fun i =>
      if hi : s.extent i = 1 then ⟨0, by omega⟩
      else Fin.cast ((h.extent_eq i).resolve_left hi).symm (Shape.Coord.get c (dims i))) :=
  Tensor.pull_apply _ x c

/-- When no axis of extent one has to be repeated, `broadcast` reads `x` at the indices along the
axes `dims i`. -/
theorem broadcast_apply_of_extent_eq {t : Shape} (x : Tensor α s) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (hext : ∀ i, s.extent i = t.extent (dims i)) (c : t.Coord) :
    broadcast x t dims h c =
      x (Shape.Coord.ofFun fun i => Fin.cast (hext i).symm (Shape.Coord.get c (dims i))) := by
  rw [broadcast_apply]
  congr 1
  apply Shape.Coord.ext_val
  intro i
  simp only [Shape.Coord.get_ofFun]
  split_ifs with hi
  · have hlt := (Shape.Coord.get c (dims i)).isLt
    have hone : t.extent (dims i) = 1 := (hext i).symm.trans hi
    show 0 = (Shape.Coord.get c (dims i)).val
    omega
  · rfl

/-! ## Strided pulls -/

/-- The offset that a strided pull reads at entry `j` of row `r` is the offset of the flat entry
`r * n + j`, `n` the last extent, so it is in range. -/
theorem pullStrided_row_lt {t : Shape} (base : Nat) (w : List Nat)
    (h : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (r : Fin (Shape.size t.dropLast)) (j : Fin (t.getLastD 1)) :
    base + Shape.weightedIndex (Shape.strideWeights t.dropLast w) r.val +
      j.val * w.getD (t.length - 1) 0 < Shape.size s := by
  have hn : 0 < t.getLastD 1 := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
  have hrow : r.val * t.getLastD 1 + j.val < Shape.size t := by
    have hle : (r.val + 1) * t.getLastD 1 ≤ Shape.size t.dropLast * t.getLastD 1 :=
      Nat.mul_le_mul_right _ r.isLt
    have hsz := Shape.size_eq_dropLast_mul t
    rw [Nat.succ_mul] at hle
    have := j.isLt
    omega
  have hq : (r.val * t.getLastD 1 + j.val) / t.getLastD 1 = r.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  have hm : (r.val * t.getLastD 1 + j.val) % t.getLastD 1 = j.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
  have := h ⟨_, hrow⟩
  rwa [Shape.weightedIndex_rows t w hrow, hq, hm, ← Nat.add_assoc] at this

/-- A slice of the buffer of `x` appended to another buffer appends the entries of `x` at its flat
offsets. -/
theorem toArray_appendSlice_buffer (x : Tensor α s) (b n : Nat)
    (h : ∀ j : Fin n, b + j.val < Shape.size s)
    (out : Storage.Buffer α) :
    Storage.toArray (Storage.appendSlice x.buffer b (b + n) out) =
      Storage.toArray out ++ Array.ofFn fun j : Fin n => x.getFlat ⟨b + j.val, h j⟩ := by
  rw [Storage.toArray_appendSlice]
  congr 1
  have hsize : (Storage.toArray x.buffer).size = Shape.size s := by
    rw [Storage.toArray_size, x.size_eq]
  have hle : n = 0 ∨ b + n ≤ Shape.size s := by
    rcases Nat.eq_zero_or_pos n with hn | hn
    · exact .inl hn
    · have := h ⟨n - 1, by omega⟩
      simp only at this
      omega
  apply Array.ext
  · simp only [Array.size_extract, Array.size_ofFn, hsize]
    omega
  · intro i h₁ h₂
    rw [Array.getElem_extract, Array.getElem_ofFn]
    exact Storage.toArray_get _ _ _ _

/-- The buffer of `pullStrided`: the rows of `t` in order, each row's offset computed once from its
index, and its entries read `w[last]` apart. Rows whose entries are adjacent in `x` are copied as
one slice each. -/
def pullStridedBuffer {t : Shape} (base : Nat) (w : List Nat)
    (h : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (x : Tensor α s) : Storage.Buffer α :=
  let step := w.getD (t.length - 1) 0
  let outer := Shape.strideWeights t.dropLast w
  let n := t.getLastD 1
  if step = 1 then
    Fin.foldl (Shape.size t.dropLast) (fun out r =>
        let b := base + Shape.weightedIndex outer r.val
        Storage.appendSlice x.buffer b (b + n) out)
      (Storage.emptyWithCapacity (Shape.size t))
  else
    Fin.foldl (Shape.size t.dropLast) (fun out r =>
        let b := base + Shape.weightedIndex outer r.val
        Fin.foldl n
          (fun out j =>
            Storage.push out (x.getFlat ⟨b + j.val * step, pullStrided_row_lt base w h r j⟩))
          out)
      (Storage.emptyWithCapacity (Shape.size t))

/-- The buffer of `pullStrided` holds the entries of `x` at the strided offsets of the flat indices
of `t`, in order. -/
theorem toArray_pullStridedBuffer {t : Shape} (base : Nat) (w : List Nat)
    (h : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (x : Tensor α s) :
    Storage.toArray (pullStridedBuffer base w h x) =
      Array.ofFn fun o : Fin (Shape.size t) =>
        x.getFlat ⟨base + Shape.weightedIndex (Shape.strideWeights t w) o.val, h o⟩ := by
  have hrows : Storage.toArray (pullStridedBuffer base w h x) =
      Storage.toArray (Storage.emptyWithCapacity (α := α) (Shape.size t)) ++
        Array.ofFn fun o : Fin (Shape.size t.dropLast * t.getLastD 1) => x.getFlat
          ⟨base + Shape.weightedIndex (Shape.strideWeights t.dropLast w) (o.val / t.getLastD 1) +
            o.val % t.getLastD 1 * w.getD (t.length - 1) 0,
            pullStrided_row_lt base w h
              ⟨_, Nat.div_lt_of_lt_mul (o.isLt.trans_eq (Nat.mul_comm _ _))⟩
              ⟨_, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h =>
                Nat.not_lt_zero _ (o.isLt.trans_eq (by rw [h, Nat.mul_zero])))⟩⟩ := by
    unfold pullStridedBuffer
    dsimp only
    split
    · next hstep =>
      have hb (r : Fin (Shape.size t.dropLast)) (j : Fin (t.getLastD 1)) := by
        simpa only [hstep, Nat.mul_one] using pullStrided_row_lt base w h r j
      have hcopy : ∀ m (g : Fin m → Fin (Shape.size t.dropLast)) (out : Storage.Buffer α),
          Storage.toArray (Fin.foldl m (fun out r => Storage.appendSlice x.buffer
              (base + Shape.weightedIndex (Shape.strideWeights t.dropLast w) (g r).val)
              (base + Shape.weightedIndex (Shape.strideWeights t.dropLast w) (g r).val +
                t.getLastD 1) out) out) =
            Fin.foldl m (fun out r => out ++ Array.ofFn fun j => x.getFlat ⟨_, hb (g r) j⟩)
              (Storage.toArray out) := by
        intro m g out
        induction m with
        | zero => rfl
        | succ m ih =>
          rw [Fin.foldl_succ_last, Fin.foldl_succ_last, toArray_appendSlice_buffer _ _ _ (hb _), ih]
      refine (hcopy _ id _).trans ?_
      rw [Storage.fin_foldl_append_ofFn]
      simp only [id, hstep, Nat.mul_one]
    · exact Storage.toArray_fin_foldl_rows _ _
  rw [hrows, Storage.toArray_emptyWithCapacity,
    Array.emptyWithCapacity_eq, Array.empty_append]
  apply Array.ext
  · simp [Shape.size_eq_dropLast_mul t]
  · intro i h₁ h₂
    have hi : i < Shape.size t := by simpa using h₂
    rw [Array.getElem_ofFn, Array.getElem_ofFn]
    congr 1
    apply Fin.ext
    simp only
    rw [Shape.weightedIndex_rows t w hi, Nat.add_assoc]

/-- `x` pulled back along flat strides: entry `o` of the result is the entry of `x` at the flat
offset `base + weightedIndex (t.strideWeights w) o`, which `h` bounds. The entries are written row
by row along the last axis of `t`: the offset of a row is computed once from its index, and the
entries of the row are `w[last]` apart, so no entry divides its index
(`Shape.weightedIndex_rows`); a row of adjacent entries is copied as one slice.
`pullStrided_eq_pullFlat` reads it as the flat pull along its offsets. -/
def pullStrided {t : Shape} (base : Nat) (w : List Nat)
    (h : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (x : Tensor α s) : Tensor α t :=
  ⟨pullStridedBuffer base w h x, by
    rw [← Storage.toArray_size, toArray_pullStridedBuffer, Array.size_ofFn]⟩

/-- A strided pull is the flat pull along its offsets. -/
theorem pullStrided_eq_pullFlat {t : Shape} (base : Nat) (w : List Nat)
    (h : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (x : Tensor α s) :
    pullStrided base w h x =
      Tensor.pullFlat (fun o => ⟨base + Shape.weightedIndex (Shape.strideWeights t w) o.val, h o⟩)
        x :=
  Tensor.mk_eq_ofFlatFn _ _ _ (toArray_pullStridedBuffer base w h x)

/-- The reads of a strided pull whose offsets are those of a coordinate map are in range. -/
theorem pullStrided_lt {t : Shape} (f : Coord t → Coord s) (base : Nat) (w : List Nat)
    (hf : ∀ c, (Coord.linearize (f c)).val =
      base + ∑ q ∈ Finset.range t.length, Coord.index c q * w.getD q 0)
    (o : Fin (Shape.size t)) :
    base + Shape.weightedIndex (t.strideWeights w) o.val < Shape.size s := by
  rw [Shape.weightedIndex_strideWeights, ← hf]
  exact (Coord.linearize _).isLt

/-- **A pull along an affine coordinate map is a strided pull.** When the source of every output
coordinate `c` has the flat offset `base` plus the sum over the output axes `q` of the index of `c`
along `q` times `w[q]`, the pull is `pullStrided` with the output's strides and the weights `w`. -/
theorem pull_eq_pullStrided {t : Shape} (f : Coord t → Coord s) (base : Nat) (w : List Nat)
    (hf : ∀ c, (Coord.linearize (f c)).val =
      base + ∑ q ∈ Finset.range t.length, Coord.index c q * w.getD q 0) (x : Tensor α s) :
    Tensor.pull f x = pullStrided base w (pullStrided_lt f base w hf) x := by
  rw [pullStrided_eq_pullFlat]
  exact (Tensor.pullFlat_eq_pull _ f (fun o => Fin.ext (by
    simp only [Shape.weightedIndex_strideWeights, hf])) x).symm

/-! ## Pulls along maps of the axes -/

/-- The tensor of shape `t` whose entry at `c` is the entry of `x` at the coordinate with index
`source d (c d)` along each axis `d`, or `fill` where some axis gives no index: a pull along a
product of partial maps of the axes. The offset that each index adds is computed once per axis, the
entries are written in row-major order by `Shape.axisLoop`, and no coordinate is built
(`pullAxes_apply`). -/
def pullAxes {t : Shape} (hr : t.rank = s.rank)
    (source : (d : Fin s.rank) → Fin (t.extent (d.cast hr.symm)) → Option (Fin (s.extent d)))
    (fill : α) (x : Tensor α s) : Tensor α t :=
  let size := Shape.size s
  let offset (d : Fin t.rank) (i : Fin (t.extent d)) : Nat :=
    (source (d.cast hr) i).elim size fun j => j.val * s.stride (d.cast hr)
  ⟨Shape.axisLoop (fun i out =>
        Storage.push out (if h : i < size then x.getFlat ⟨i, h⟩ else fill))
      (List.ofFn fun d => Array.ofFn (offset d)) 0 (Storage.emptyWithCapacity (Shape.size t)), by
    rw [← Storage.toArray_size, Shape.axisLoop_eq, Storage.toArray_fin_foldl_push_append]
    simp [Storage.toArray_emptyWithCapacity]⟩

/-- An entry of `pullAxes`: the entry of `x` at the indices of the axis maps where each gives one,
and `fill` elsewhere. -/
theorem pullAxes_apply {t : Shape} (hr : t.rank = s.rank)
    (source : (d : Fin s.rank) → Fin (t.extent (d.cast hr.symm)) → Option (Fin (s.extent d)))
    (fill : α) (x : Tensor α s) (c : t.Coord) :
    pullAxes hr source fill x c =
      if h : ∀ d, (source d (Coord.get c (d.cast hr.symm))).isSome then
        x (Coord.ofFun fun d => (source d (Coord.get c (d.cast hr.symm))).get (h d))
      else fill := by
  rw [get_eq_toArray_getElem]
  simp only [pullAxes, Shape.axisLoop_eq, Storage.toArray_fin_foldl_push_append,
    Storage.toArray_emptyWithCapacity,
    Array.emptyWithCapacity_eq, Array.empty_append, Array.getElem_ofFn, Fin.eta,
    Coord.unlinearize_linearize, Nat.zero_add]
  have hsum : (∑ d : Fin t.rank, (source (d.cast hr) (Coord.get c d)).elim (Shape.size s) fun j =>
        j.val * s.stride (d.cast hr)) =
      ∑ d : Fin s.rank, (source d (Coord.get c (d.cast hr.symm))).elim (Shape.size s) fun j =>
        j.val * s.stride d :=
    Fin.sum_congr' (fun d => (source d (Coord.get c (d.cast hr.symm))).elim (Shape.size s) fun j =>
      j.val * s.stride d) hr
  split
  · next h =>
    rw [hsum] at h
    have hsome : ∀ d, (source d (Coord.get c (d.cast hr.symm))).isSome := fun d => by
      by_contra hd
      have hle := Finset.single_le_sum (f := fun d =>
        (source d (Coord.get c (d.cast hr.symm))).elim (Shape.size s) fun j => j.val * s.stride d)
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ d)
      simp only [Option.not_isSome_iff_eq_none.mp hd, Option.elim_none] at hle
      omega
    rw [dite_eq_left hsome]
    refine congrArg x.getFlat (Fin.ext ?_)
    refine hsum.trans ?_
    rw [Coord.linearize_val_eq_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp (hsome d)
    simp [hj]
  · next h =>
    rw [hsum] at h
    rw [dite_eq_right fun hsome => h ?_]
    refine lt_of_eq_of_lt ?_ (Coord.linearize (Coord.ofFun fun d =>
      (source d (Coord.get c (d.cast hr.symm))).get (hsome d))).isLt
    rw [Coord.linearize_val_eq_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp (hsome d)
    simp [hj]

/-! ## Broadcasting on flat strides -/

/-- The weights of the flat offset that `broadcast _ t dims h` reads: along axis `q` of `t`, the
stride in `s` of the axis placed there, and zero where no axis is or its extent is one. -/
def broadcastWeights {t : Shape} (dims : Fin s.rank → Fin t.rank) : List Nat :=
  List.ofFn fun q : Fin t.rank => ∑ i, if dims i = q ∧ s.extent i ≠ 1 then s.stride i else 0

/-- The flat offset of the coordinate that broadcasting reads, as a weighted sum of the output's
indices. -/
theorem linearize_broadcastSource {t : Shape} (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (c : t.Coord) :
    (Coord.linearize (broadcastSource dims h c)).val =
      0 + ∑ q ∈ Finset.range t.length, Coord.index c q * (broadcastWeights dims).getD q 0 := by
  rw [Nat.zero_add, broadcastWeights, ← Shape.rank_eq_length, TorchLean.List.sum_range_getD_ofFn,
    Coord.linearize_val_eq_sum]
  simp only [Finset.mul_sum, mul_ite, Nat.mul_zero]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Coord.val_get, index_broadcastSource dims h c i.isLt]
  simp only [Fin.eta]
  by_cases hi : s.extent i = 1
  · simp [hi]
  · simp only [hi, ↓reduceIte, ne_eq, not_false_eq_true, and_true]
    rw [Finset.sum_ite_eq]
    simp

/-- `broadcast` on flat strides: entry `o` reads `x` at the weighted index of `o` with the weights
`broadcastWeights dims`, without building coordinates. -/
@[inline] def broadcastFast (x : Tensor α s) (t : Shape) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) : Tensor α t :=
  pullStrided 0 (broadcastWeights dims) (pullStrided_lt _ 0 _ (linearize_broadcastSource dims h)) x

/-- Compiled code computes `broadcast` with `broadcastFast`. -/
@[csimp] theorem broadcast_eq_broadcastFast : @broadcast = @broadcastFast := by
  funext α _ s x t dims h
  exact pull_eq_pullStrided _ 0 _ (linearize_broadcastSource dims h) x

end TorchLean.Tensor

namespace TorchLean.Shape.CanBroadcastTo
open TorchLean.Tensor
open TorchLean.Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-- `Shape.CanBroadcastTo` in the list form used by the internal representation: after padding the
source with leading ones to the target rank, extents agree pointwise or the source extent is one. -/
theorem forall₂_toList {s₁ s₂ : Shape}
    (h : Shape.CanBroadcastTo s₁ s₂) :
    List.Forall₂ (fun a b => a = b ∨ a = 1)
      (Shape.padLeft (s₂.rank - s₁.rank) s₁) s₂ := by
  induction s₂ generalizing s₁ with
  | scalar =>
      cases s₁ with
      | scalar => exact List.Forall₂.nil
      | dim _ _ => exact absurd h Shape.not_canBroadcastTo_dim_scalar
  | dim n t ih =>
      cases s₁ with
      | scalar =>
          have hk : (Shape.dim n t).rank - Shape.rank Shape.scalar =
              (t.rank - Shape.rank Shape.scalar) + 1 := by
            simp
          rw [hk]
          exact List.Forall₂.cons (Or.inr rfl) (ih (Shape.canBroadcastTo_scalar_dim.mp h))
      | dim m s =>
          by_cases hRank : s.rank = t.rank
          · obtain ⟨hHead, hTail⟩ := (Shape.canBroadcastTo_dim_dim_of_rank_eq hRank).mp h
            have hk : (Shape.dim n t).rank - (Shape.dim m s).rank = 0 := by
              simp [hRank]
            have hk' : t.rank - s.rank = 0 := by grind
            have hTailList := ih hTail
            rw [hk'] at hTailList
            rw [hk]
            exact List.Forall₂.cons hHead hTailList
          · have hTail := (Shape.canBroadcastTo_dim_dim_of_rank_ne hRank).mp h
            have hle := hTail.rank_le
            have hk : (Shape.dim n t).rank - (Shape.dim m s).rank =
                (t.rank - (Shape.dim m s).rank) + 1 := by
              simp only [Shape.rank_cons] at hle ⊢
              grind
            rw [hk]
            exact List.Forall₂.cons (Or.inr rfl) (ih hTail)

/-- The right-aligned placement of `CanBroadcastTo s t`, as in PyTorch's `broadcast_to`: axis `i`
of `s` goes to axis `i + (t.rank - s.rank)` of `t`. -/
def dims {s t : Shape} (h : Shape.CanBroadcastTo s t) :
    Fin s.rank → Fin t.rank :=
  fun i => ⟨i.val + (t.rank - s.rank), by have := h.rank_le; omega⟩

/-- Right-aligned broadcasting places axis `i` of `s` at axis `i + (t.rank - s.rank)` of `t`, and
each extent of `s` is one or the extent there. -/
theorem broadcastDims {s t : Shape}
    (h : Shape.CanBroadcastTo s t) :
    Shape.BroadcastDims s t h.dims where
  strictMono a b hab := by
    simp only [Fin.lt_def, Shape.CanBroadcastTo.dims] at hab ⊢
    omega
  extent_eq i := by
    have hle := h.rank_le
    have hpair := List.forall₂_iff_get.mp h.forall₂_toList
    have hi : i.val + (t.rank - s.rank) < (Shape.padLeft (t.rank - s.rank) s).length := by
      simp only [← Shape.rank_eq_length, Shape.rank_padLeft]; omega
    have hpad := hpair.2 (i.val + (t.rank - s.rank)) hi
      (by rw [← hpair.1]; exact hi)
    simp only [List.get_eq_getElem, Shape.padLeft] at hpad
    rw [List.getElem_append_right (by simp)] at hpad
    simp only [List.length_replicate, Nat.add_sub_cancel] at hpad
    rcases hpad with hpad | hpad
    · exact Or.inr hpad
    · exact Or.inl hpad

end TorchLean.Shape.CanBroadcastTo

namespace TorchLean.Tensor
open Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-- Broadcasting a tensor to its own shape returns it, at every placement of its axes in itself
(the identity is the only one). -/
@[simp] theorem broadcast_self (x : Tensor α s) (dims : Fin s.rank → Fin s.rank)
    (h : Shape.BroadcastDims s s dims) : broadcast x s dims h = x :=
  Tensor.ext fun c => (Tensor.pull_apply _ x c).trans (congrArg x (broadcastSource_self dims h c))

end TorchLean.Tensor

namespace TorchLean.Tensor
open Shape (Coord)
-- `Tensor.reduce` and its scalar dictionaries are at `Type`.
variable {α : Type} [Storage α] {s : Shape}

/-- The pullback of `broadcast x t dims h`, by recursion over the axes of `t`. An outermost axis of
`t` with no axis of `s` placed at it is summed away, and one with an axis of the same extent placed
at it passes through slice by slice. One with an axis of extent one placed at it, at a different
extent, is summed and kept as a singleton. Every sum adds the slices in order from zero, even at
extent one or zero. Over a commutative additive monoid it sums each fiber of the coordinate map of
`broadcast`, and over the reals it is the adjoint of `broadcast`
(`broadcastBackward_apply` and `inner_broadcast` in
`TorchLean.Tensor.Movement.BroadcastAdjoint`). -/
def broadcastBackward [Add α] [Zero α] :
    {s t : Shape} → (dims : Fin s.rank → Fin t.rank) → Shape.BroadcastDims s t dims →
      Tensor α t → Tensor α s
  | .scalar, .scalar, _, _, g => g
  | .dim _ _, .scalar, dims, _, _ => (dims ⟨0, Nat.succ_pos _⟩).elim0
  | .scalar, .dim _ t, _, _, g =>
      broadcastBackward (fun i => i.elim0) (Shape.BroadcastDims.scalar t)
        (castShape (reduce .sum g [⟨0, Nat.succ_pos _⟩] false) (Shape.reduce_singleton _ _))
  | .dim m _, .dim n _, dims, h, g =>
      if placed : (dims ⟨0, Nat.succ_pos _⟩).val = 0 then
        if hExtent : m = n then
          Tensor.stackLeading fun i =>
              broadcastBackward _ h.tail (Tensor.unstack g (Fin.cast hExtent i))
        else
          let summed := broadcastBackward _ h.tail
            (castShape (reduce .sum g [⟨0, Nat.succ_pos _⟩] false) (Shape.reduce_singleton _ _))
          Tensor.stackLeading fun _ => summed
      else
        broadcastBackward _ (h.shift (h.avoids_of_head placed))
          (castShape (reduce .sum g [⟨0, Nat.succ_pos _⟩] false) (Shape.reduce_singleton _ _))

/-- A map of scalars that preserves zero and addition commutes with `broadcastBackward`. -/
theorem map_broadcastBackward {β : Type} [Add α] [Zero α] [Storage β] [Add β] [Zero β] (f : α → β)
    (zero : f 0 = 0) (add : ∀ a b, f (a + b) = f a + f b) {t : Shape}
    (dims : Fin s.rank → Fin t.rank) (h : Shape.BroadcastDims s t dims) (g : Tensor α t) :
    map f (broadcastBackward dims h g) = broadcastBackward dims h (map f g) := by
  have columns {n : Nat} {inner : Shape} (t : Tensor α (.dim n inner)) :
      map f (castShape (target := inner) (reduce .sum t [⟨0, Nat.succ_pos _⟩] false)
          (Shape.reduce_singleton _ _)) =
        castShape (target := inner) (reduce .sum (map f t) [⟨0, Nat.succ_pos _⟩] false)
          (Shape.reduce_singleton _ _) := by
    rw [← map_reduce_sum f zero add]
    exact map_castShape f _ _
  induction dims, h, g using broadcastBackward.induct with
  | case1 => rfl
  | case2 _ _ _ dims => exact (dims ⟨0, Nat.succ_pos _⟩).elim0
  | case3 _ _ _ _ _ ih => rw [broadcastBackward, broadcastBackward, ih, columns]
  | case4 _ _ _ _ _ _ placed ih =>
      rw [broadcastBackward, broadcastBackward, dite_eq_left placed, dite_eq_left placed,
        dite_eq_left rfl, dite_eq_left rfl, map_stackLeading]
      simp only [unstack_map, ih]
  | case5 _ _ _ _ hExtent _ _ _ placed ih =>
      rw [broadcastBackward, broadcastBackward, dite_eq_left placed, dite_eq_left placed,
        dite_eq_right hExtent, dite_eq_right hExtent, map_stackLeading, ih, columns]
  | case6 _ _ _ _ _ _ _ unplaced ih =>
      rw [broadcastBackward, broadcastBackward, dite_eq_right unplaced, dite_eq_right unplaced, ih,
        columns]

/-- A property of scalars that holds at zero and is closed under addition holds at every entry
of `broadcastBackward` of a tensor whose entries all have it. -/
theorem broadcastBackward_induction [Add α] [Zero α] (p : α → Prop)
    (hom : ∀ a b, p a → p b → p (a + b)) (unit : p 0) {t : Shape}
    (dims : Fin s.rank → Fin t.rank) (h : Shape.BroadcastDims s t dims) (g : Tensor α t)
    (base : ∀ c, p (g c)) (c : s.Coord) : p (broadcastBackward dims h g c) := by
  let _ : Add {a // p a} := ⟨fun a b => ⟨a + b, hom _ _ a.2 b.2⟩⟩
  let _ : Zero {a // p a} := ⟨⟨0, unit⟩⟩
  let lifted : Tensor {a // p a} t := Tensor.ofCoordFn fun c => ⟨g c, base c⟩
  have values : map Subtype.val lifted = g := Tensor.ext fun c => by simp [lifted]
  have reduced := map_broadcastBackward Subtype.val rfl (fun _ _ => rfl) dims h lifted
  rw [values] at reduced
  rw [← reduced, Tensor.map_apply]
  exact (broadcastBackward dims h lifted c).2

/-- `broadcastBackward` at a placement of `s` into itself returns its argument: the placement is the
identity, so each axis passes through slice by slice. -/
theorem broadcastBackward_self [Add α] [Zero α] :
    {s : Shape} → (g : Tensor α s) → (dims : Fin s.rank → Fin s.rank) →
      (h : Shape.BroadcastDims s s dims) → broadcastBackward dims h g = g
  | .scalar, _, _, _ => rfl
  | .dim _ inner, g, dims, h => by
      have placed : (dims ⟨0, Nat.succ_pos _⟩).val = 0 :=
        congrArg Fin.val (congrFun h.eq_id _)
      rw [broadcastBackward, dite_eq_left placed, dite_eq_left rfl]
      apply Tensor.ext
      rintro ⟨outer, coordinate⟩
      rw [Tensor.stackLeading_apply]
      change (broadcastBackward _ h.tail (Tensor.unstack g outer)) coordinate =
          g (outer, coordinate)
      rw [broadcastBackward_self (Tensor.unstack g outer) _ h.tail]
      exact Tensor.unstack_apply g outer coordinate

end TorchLean.Tensor

namespace TorchLean.Tensor
open Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-! ## Permutation -/

/-- Permute the axes of `x` into the shape `out`: axis `i` of the result is axis `σ i` of `x`, as in
PyTorch's `x.permute(σ 0, ..., σ (r - 1))`. -/
def permute (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank)) (out : Shape)
    (hout : out = s.permute σ := by tensor_shape) : Tensor α out :=
  Tensor.pull (fun c => Shape.Coord.ofFun fun j =>
    Fin.cast (s.extent_permute_symm σ j)
      (Shape.Coord.get (Shape.Coord.reindexEq hout c) ((σ.symm j).cast (s.rank_permute σ).symm))) x

/-- An output coordinate of `permute x σ` reads `x` with index `c (σ⁻¹ j)` along axis `j`. -/
@[simp] theorem permute_apply (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank)) (out : Shape)
    (hout : out = s.permute σ) (c : out.Coord) :
    permute x σ out hout c = x (Shape.Coord.ofFun fun j =>
      Fin.cast (s.extent_permute_symm σ j)
        (Shape.Coord.get (Shape.Coord.reindexEq hout c)
          ((σ.symm j).cast (s.rank_permute σ).symm))) :=
  Tensor.pull_apply _ x c

/-- Permuting `permute x σ out hout` by `s.unpermute σ hout` back into `s` returns `x`. -/
theorem permute_unpermute (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank)) {out : Shape}
    (hout : out = s.permute σ) :
    permute (permute x σ out hout) (s.unpermute σ hout) s (s.permute_unpermute σ hout).symm =
      x := by
  subst hout
  refine Tensor.ext fun c => ?_
  rw [permute_apply, permute_apply]
  congr 1
  apply Shape.Coord.ext_index
  intro k hk
  rw [Shape.Coord.index_ofFun, dite_eq_left hk]
  simp only [Fin.val_cast, Shape.Coord.val_get, Shape.Coord.index_reindexEq,
    Shape.Coord.index_ofFun]
  simp [Shape.unpermute, Equiv.permCongr_def]

/-- Permuting `x` into `out` by the permutation that undoes `s.unpermute σ hout` is permuting it by
`σ`. -/
theorem permute_unpermute_unpermute (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank)) {out : Shape}
    (hout : out = s.permute σ) (h : s = out.permute (s.unpermute σ hout)) :
    permute x (out.unpermute (s.unpermute σ hout) h) out (out.permute_unpermute _ h).symm =
      permute x σ out hout := by
  have := permute_unpermute (permute x σ out hout) (s.unpermute σ hout) h
  rwa [permute_unpermute x σ hout] at this

end TorchLean.Tensor

namespace TorchLean.Shape.Coord
open TorchLean.Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-- Map an output coordinate back to the input coordinate of an adjacent-axis swap.

At depth zero, an output coordinate `(j, i, rest)` reads `(i, j, rest)`. At greater
depths, the preceding coordinates stay fixed. If there are fewer than two axes
left to exchange, the coordinate stays unchanged, as in `Shape.swapAdjacentAtDepth`. -/
def swapAdjacentAtDepth (shape : Shape) (depth : Nat) :
    (shape.swapAdjacentAtDepth depth).Coord → shape.Coord :=
  match depth, shape with
  | 0, .dim _ (.dim _ _) =>
      fun coordinate => (coordinate.2.1, coordinate.1, coordinate.2.2)
  | depth + 1, .dim _ rest =>
      fun coordinate =>
        (coordinate.1, swapAdjacentAtDepth rest depth coordinate.2)
  | depth, .scalar => by
      cases depth <;> exact id
  | 0, .dim _ .scalar => id

/-- The source coordinate of an adjacent-axis swap swaps the indices at `depth`. -/
theorem toList_swapAdjacentAtDepth (s : Shape) (depth : Nat)
    (c : (s.swapAdjacentAtDepth depth).Coord) :
    Shape.Coord.toList s (Coord.swapAdjacentAtDepth s depth c) =
      Shape.swapAdjacentAtDepth (Shape.Coord.toList _ c) depth := by
  induction depth generalizing s with
  | zero =>
      match s with
      | .scalar => rfl
      | .dim _ .scalar => rfl
      | .dim _ (.dim _ _) => rfl
  | succ depth ih =>
      match s with
      | .scalar => rfl
      | .dim _ s => exact congrArg (c.1.val :: ·) (ih s c.2)

end TorchLean.Shape.Coord

namespace TorchLean.Tensor
open Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-- The source coordinate of an adjacent swap reads the swapped position. -/
private theorem index_swapAdjacentAtDepth : (depth : Nat) → (s : Shape) →
    depth + 1 < s.rank → (c : (s.swapAdjacentAtDepth depth).Coord) → (k : Nat) →
    Shape.Coord.index (Coord.swapAdjacentAtDepth s depth c) k =
      Shape.Coord.index c (Shape.swapIndex depth k)
  | 0, _ :: _ :: _, _, c, k => by
      rcases k with _ | _ | k <;> rfl
  | depth + 1, _ :: rest, h, c, k => by
      have hRest : depth + 1 < Shape.rank rest := by simp only [Shape.rank_cons] at h; omega
      cases k with
      | zero => rfl
      | succ k =>
          have := index_swapAdjacentAtDepth depth rest hRest c.2 k
          change Shape.Coord.index (Coord.swapAdjacentAtDepth rest depth c.2) k = _
          rw [this]
          unfold Shape.swapIndex
          split_ifs <;> first | omega | rfl

/-- With fewer than two axes left at `depth`, the source coordinate of an adjacent swap keeps every
index. -/
private theorem index_swapAdjacentAtDepth_of_rank_le : (depth : Nat) → (s : Shape) →
    s.rank ≤ depth + 1 → (c : (s.swapAdjacentAtDepth depth).Coord) → (k : Nat) →
    Shape.Coord.index (Coord.swapAdjacentAtDepth s depth c) k = Shape.Coord.index c k
  | 0, [], _, _, _ => rfl
  | 0, [_], _, _, _ => rfl
  | 0, _ :: _ :: _, h, _, _ => absurd h (by simp)
  | depth + 1, [], _, _, _ => rfl
  | depth + 1, _ :: rest, h, c, k => by
      cases k with
      | zero => rfl
      | succ k =>
          change Shape.Coord.index (Coord.swapAdjacentAtDepth rest depth c.2) k = _
          exact index_swapAdjacentAtDepth_of_rank_le depth rest
            (by simp only [Shape.rank_cons] at h; omega) c.2 k

/-- An output coordinate of `permute x (s.adjacentSwap depth)` reads `x` at the coordinate with the
indices along `depth` and `depth + 1` exchanged. -/
theorem permute_adjacentSwap_apply (x : Tensor α s) (depth : Nat) (out : Shape)
    (hout : out = s.permute (s.adjacentSwap depth)) (c : out.Coord) :
    permute x (s.adjacentSwap depth) out hout c =
      x (Coord.swapAdjacentAtDepth s depth
        (cast (congrArg Shape.Coord (hout.trans (s.permute_adjacentSwap depth))) c)) := by
  rw [permute_apply]
  congr 1
  apply Shape.Coord.ext_index
  intro k hk
  rw [Shape.Coord.index_ofFun, dite_eq_left hk, Fin.val_cast, Shape.Coord.val_get,
    Fin.val_cast, Shape.Coord.index_reindexEq]
  by_cases h : depth + 1 < s.rank
  · rw [index_swapAdjacentAtDepth depth s h,
      Shape.Coord.index_cast (hout.trans (s.permute_adjacentSwap depth))]
    simp only [Shape.adjacentSwap, dite_eq_left h, Equiv.symm_swap, Equiv.swap_apply_def]
    unfold Shape.swapIndex
    split_ifs <;> simp_all [Fin.ext_iff]
  · rw [index_swapAdjacentAtDepth_of_rank_le depth s (by omega),
      Shape.Coord.index_cast (hout.trans (s.permute_adjacentSwap depth))]
    simp only [Shape.adjacentSwap, dite_eq_right h]
    rfl

/-- An output coordinate of `permute x (s.adjacentSwap depth)` into `s.swapAdjacentAtDepth depth`
reads `x` at the coordinate with the indices along `depth` and `depth + 1` exchanged. -/
theorem permute_swapAdjacentAtDepth_apply (x : Tensor α s) (depth : Nat)
    (hout : s.swapAdjacentAtDepth depth = s.permute (s.adjacentSwap depth))
    (c : (s.swapAdjacentAtDepth depth).Coord) :
    permute x (s.adjacentSwap depth) (s.swapAdjacentAtDepth depth) hout c =
      x (Coord.swapAdjacentAtDepth s depth c) := by
  rw [permute_adjacentSwap_apply, cast_eq]

/-- Exchanging the two leading axes reads the coordinate `(i, j, r)` at `(j, i, r)`. -/
theorem permute_adjacentSwap_zero_apply {m n : Nat} {t : Shape} (x : Tensor α (m :: n :: t))
    (hout : n :: m :: t = Shape.permute (m :: n :: t) (Shape.adjacentSwap (m :: n :: t) 0))
    (c : Shape.Coord (n :: m :: t)) :
    permute x (Shape.adjacentSwap (m :: n :: t) 0) (n :: m :: t) hout c =
      x (c.2.1, c.1, c.2.2) := by
  rw [permute_adjacentSwap_apply, cast_eq]
  rfl

/-- With fewer than two axes left at `depth`, an adjacent swap returns its input. -/
theorem permute_adjacentSwap_of_rank_le (tensor : Tensor α s) (depth : Nat)
    (h : s.rank ≤ depth + 1)
    (hout : s = s.permute (s.adjacentSwap depth)) :
    permute tensor (s.adjacentSwap depth) s hout = tensor := by
  apply Tensor.ext
  intro c
  rw [permute_adjacentSwap_apply]
  congr 1
  apply Shape.Coord.ext_index
  intro k _
  rw [index_swapAdjacentAtDepth_of_rank_le depth s h,
    Shape.Coord.index_cast (hout.trans (s.permute_adjacentSwap depth))]

/-- The flat index that `permute x σ` reads for output entry `o`: the sum over the output axes `k`
of the index of `o` along `k` times the stride of axis `σ k` of `s`. -/
theorem weightedIndex_permute (σ : Equiv.Perm (Fin s.rank)) (out : Shape)
    (hout : out = s.permute σ) (o : Fin (Shape.size out)) :
    Shape.weightedIndex (List.ofFn fun k : Fin out.rank =>
        (out.stride k, s.stride (σ (k.cast ((congrArg Shape.rank hout).trans
          (s.rank_permute σ)))))) o.val =
      (Coord.linearize (Shape.Coord.ofFun fun j =>
        Fin.cast (s.extent_permute_symm σ j)
          (Shape.Coord.get (Shape.Coord.reindexEq hout (Coord.unlinearize o))
            ((σ.symm j).cast (s.rank_permute σ).symm)) : s.Coord)).val := by
  subst hout
  rw [Shape.weightedIndex_ofFn, Shape.Coord.linearize_val_eq_sum]
  simp only [Shape.Coord.get_ofFun, Fin.val_cast, Shape.Coord.reindexEq_self]
  refine Fintype.sum_equiv ((finCongr (s.rank_permute σ)).trans σ) _ _ fun k => ?_
  have hk : (σ.symm (σ (finCongr (s.rank_permute σ) k))).cast (s.rank_permute σ).symm = k := by
    ext
    simp
  rw [Equiv.trans_apply, hk]
  rfl

/-- `permute` as one strided pull over the flat output (`pullStrided`): entry `o` reads the input
entry at the flat index that `weightedIndex_permute` gives, without building coordinates. -/
@[inline] def permuteFast {s : Shape} (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank))
    (out : Shape) (hout : out = s.permute σ) : Tensor α out :=
  pullStrided 0 (List.ofFn fun k : Fin out.rank =>
    s.stride (σ (k.cast ((congrArg Shape.rank hout).trans (s.rank_permute σ)))))
    (fun o => by
      rw [Nat.zero_add, Shape.strideWeights_ofFn, weightedIndex_permute σ out hout o]
      exact (Coord.linearize _).isLt) x

/-- Compiled code computes `permute` with `permuteFast`. -/
@[csimp] theorem permute_eq_permuteFast : @permute = @permuteFast := by
  funext α _ s x σ out hout
  rw [permuteFast, pullStrided_eq_pullFlat]
  exact (Tensor.pullFlat_eq_pull _ _ (fun o => Fin.ext (by
    show 0 + _ = _
    rw [Nat.zero_add, Shape.strideWeights_ofFn]
    exact weightedIndex_permute σ out hout o)) x).symm

/-! ## Reshaping -/

/-- A reshape reads the coordinate with the same row-major index. -/
theorem reshape_apply_of_val {t : Shape} (y : Tensor α s) (h : s.size = t.size)
    (i : t.Coord) (c : s.Coord)
    (hv : (Coord.linearize i).val = (Coord.linearize c).val) :
    reshape y t h i = y c := by
  rw [reshape_apply]
  congr 1
  apply Coord.linearize_injective
  rw [Coord.linearize_unlinearize]
  exact Fin.ext (by simp [hv])

/-! ## Slicing -/

/-- Slice `x` along the axes `dims` at once: along `dims[k]` keep the indices
`starts[k], starts[k] + steps[k], ...` below `stops[k]`, as in `x[a:b:c]`. The other axes are
kept whole. Torch 2.8.0 clamps a stop past the end, so `torch.arange(5)[1:9]` has 4 entries, and
`SliceValid` rejects that stop here. -/
def slice (x : Tensor α s) (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) :
    Tensor α (s.slice dims starts stops steps) :=
  Tensor.pull (fun c => Shape.Coord.ofFun fun d =>
    ⟨Shape.valueAt dims starts 0 d + Shape.valueAt dims steps 1 d *
        (Shape.Coord.get c (d.cast (s.rank_slice dims starts stops steps).symm)).val,
      h.add_mul_lt d _⟩) x

/-- An output coordinate of `slice` reads `x` with index `start + step * i` along each axis, where
`i` is its own index there and `start` and `step` are the listed ones, or `0` and `1` on an
unlisted axis. -/
@[simp] theorem slice_apply (x : Tensor α s) (dims : List (Fin s.rank))
    (starts stops steps : List Nat) (h : Shape.SliceValid s dims starts stops steps)
    (c : (s.slice dims starts stops steps).Coord) :
    slice x dims starts stops steps h c = x (Shape.Coord.ofFun fun d =>
      ⟨Shape.valueAt dims starts 0 d + Shape.valueAt dims steps 1 d *
          (Shape.Coord.get c (d.cast (s.rank_slice dims starts stops steps).symm)).val,
        h.add_mul_lt d _⟩) :=
  Tensor.pull_apply _ x c

/-- The start of a slice as a flat offset: the sum over the axes of the start along each axis
times its stride. -/
def sliceBase (s : Shape) (dims : List (Fin s.rank)) (starts : List Nat) : Nat :=
  ∑ d, Shape.valueAt dims starts 0 d * s.stride d

/-- The weights of a slice: along each axis, the step times the stride. -/
def sliceWeights (s : Shape) (dims : List (Fin s.rank)) (steps : List Nat) : List Nat :=
  List.ofFn fun d : Fin s.rank => Shape.valueAt dims steps 1 d * s.stride d

/-- The flat offset of the coordinate that `slice` reads. -/
theorem linearize_slice (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) (c : (s.slice dims starts stops steps).Coord) :
    (Coord.linearize (Shape.Coord.ofFun fun d =>
      (⟨Shape.valueAt dims starts 0 d + Shape.valueAt dims steps 1 d *
          (Shape.Coord.get c (d.cast (s.rank_slice dims starts stops steps).symm)).val,
        h.add_mul_lt d _⟩ : Fin (s.extent d)))).val =
      sliceBase s dims starts + ∑ q ∈ Finset.range (s.slice dims starts stops steps).length,
        Coord.index c q * (sliceWeights s dims steps).getD q 0 := by
  have hr : (s.slice dims starts stops steps).length = s.rank := by
    rw [← Shape.rank_eq_length, s.rank_slice]
  rw [hr, sliceWeights, TorchLean.List.sum_range_getD_ofFn, Coord.linearize_val_eq_sum, sliceBase,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun d _ => ?_
  simp only [Shape.Coord.get_ofFun, Coord.val_get, Fin.val_cast]
  ring

/-- `slice` on flat strides. -/
@[inline] def sliceFast (x : Tensor α s) (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) :
    Tensor α (s.slice dims starts stops steps) :=
  pullStrided (sliceBase s dims starts) (sliceWeights s dims steps)
    (pullStrided_lt _ _ _ (linearize_slice dims starts stops steps h)) x

/-- Compiled code computes `slice` with `sliceFast`. -/
@[csimp] theorem slice_eq_sliceFast : @slice = @sliceFast := by
  funext α _ s x dims starts stops steps h
  exact pull_eq_pullStrided _ _ _ (linearize_slice dims starts stops steps h) x

/-- The pullback of `slice x dims starts stops steps` at `g`: an entry read by the slice receives
the upstream entry that read it, and every other entry zero. -/
def sliceBackward [Zero α] (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (g : Tensor α (s.slice dims starts stops steps)) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    if hc : ∀ d : Fin (s.slice dims starts stops steps).rank,
        let e := d.cast (s.rank_slice dims starts stops steps)
        Shape.valueAt dims starts 0 e ≤ (Shape.Coord.get c e).val ∧
        ((Shape.Coord.get c e).val - Shape.valueAt dims starts 0 e) %
          Shape.valueAt dims steps 1 e = 0 ∧
        ((Shape.Coord.get c e).val - Shape.valueAt dims starts 0 e) /
          Shape.valueAt dims steps 1 e < (s.slice dims starts stops steps).extent d then
      g (Shape.Coord.ofFun fun d =>
        ⟨((Shape.Coord.get c (d.cast (s.rank_slice dims starts stops steps))).val -
            Shape.valueAt dims starts 0 (d.cast (s.rank_slice dims starts stops steps))) /
          Shape.valueAt dims steps 1 (d.cast (s.rank_slice dims starts stops steps)),
          (hc d).2.2⟩)
    else 0

/-- `sliceBackward` along its axis maps (`pullAxes`): the index `j` of axis `d` reads the upstream
index `(j - start) / step`, where that is an index and the division is exact. -/
def sliceBackwardFast [Zero α] (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (g : Tensor α (s.slice dims starts stops steps)) : Tensor α s :=
  pullAxes (s.rank_slice dims starts stops steps).symm (fun d j =>
    let e := d.cast (s.rank_slice dims starts stops steps)
    let start := Shape.valueAt dims starts 0 e
    let step := Shape.valueAt dims steps 1 e
    if h : start ≤ j.val ∧ (j.val - start) % step = 0 ∧
        (j.val - start) / step < (s.slice dims starts stops steps).extent d then
      some ⟨(j.val - start) / step, h.2.2⟩ else none) 0 g

/-- Compiled code computes `sliceBackward` with `sliceBackwardFast`. -/
@[csimp] theorem sliceBackward_eq_sliceBackwardFast : @sliceBackward = @sliceBackwardFast := by
  funext α _ s _ dims starts stops steps g
  refine Tensor.ext fun c => ?_
  rw [sliceBackward, get_ofCoordFn, sliceBackwardFast, pullAxes_apply]
  simp only [Option.isSome_dite, Option.get_dite]

/-! ## Padding -/

/-- Pad `x` with `value`: along axis `d`, add `low d` entries before, `high d` after and
`interior d` between consecutive entries, as JAX's `pad` does with nonnegative padding (cropping
is `slice`). -/
def pad (x : Tensor α s) (low high interior : Fin s.rank → Nat) (value : α) :
    Tensor α (s.pad low high interior) :=
  Tensor.ofCoordFn fun c =>
    if h : ∀ d, low d ≤ (Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val ∧
        ((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) %
          (interior d + 1) = 0 ∧
        ((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) /
          (interior d + 1) < s.extent d then
      x (Shape.Coord.ofFun fun d =>
        ⟨((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) /
          (interior d + 1), (h d).2.2⟩)
    else value

/-- An output coordinate of `pad` reads `x` where every index `o` is `low + (interior + 1) * i`
for an input index `i`, and is `value` elsewhere. -/
theorem pad_apply (x : Tensor α s) (low high interior : Fin s.rank → Nat) (value : α)
    (c : (s.pad low high interior).Coord) :
    pad x low high interior value c =
      if h : ∀ d, low d ≤ (Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val ∧
          ((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) %
            (interior d + 1) = 0 ∧
          ((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) /
            (interior d + 1) < s.extent d then
        x (Shape.Coord.ofFun fun d =>
          ⟨((Shape.Coord.get c (d.cast (s.rank_pad low high interior).symm)).val - low d) /
            (interior d + 1), (h d).2.2⟩)
      else value :=
  Tensor.get_ofCoordFn _ c

/-- `pad` along its axis maps (`pullAxes`): the index `j` of axis `d` reads the input index
`(j - low d) / (interior d + 1)`, where that is an index and the division is exact. -/
def padFast (x : Tensor α s) (low high interior : Fin s.rank → Nat) (value : α) :
    Tensor α (s.pad low high interior) :=
  pullAxes (s.rank_pad low high interior) (fun d j =>
    if h : low d ≤ j.val ∧ (j.val - low d) % (interior d + 1) = 0 ∧
        (j.val - low d) / (interior d + 1) < s.extent d then
      some ⟨(j.val - low d) / (interior d + 1), h.2.2⟩ else none) value x

/-- Compiled code computes `pad` with `padFast`. -/
@[csimp] theorem pad_eq_padFast : @pad = @padFast := by
  funext α _ s x low high interior value
  refine Tensor.ext fun c => ?_
  rw [pad_apply, padFast, pullAxes_apply]
  simp only [Option.isSome_dite, Option.get_dite]

/-- An input index `i` of an axis of extent `n` lands at `low + (interior + 1) * i`, inside the
padded extent. -/
theorem pad_index_lt {low high interior n i : Nat} (h : i < n) :
    low + (interior + 1) * i < low + high + (n + (n - 1) * interior) := by
  have hm : (interior + 1) * i ≤ (interior + 1) * (n - 1) := Nat.mul_le_mul_left _ (by omega)
  have he : (interior + 1) * (n - 1) = (n - 1) + (n - 1) * interior := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm, Nat.add_comm]
  omega

/-- The coordinate of `pad x low high interior value` that holds the entry of `x` at `c`: index
`low d + (interior d + 1) * i` along each axis `d`. -/
def padPosition (low high interior : Fin s.rank → Nat) (c : s.Coord) :
    (s.pad low high interior).Coord :=
  Shape.Coord.ofFun fun d =>
    ⟨low (d.cast (s.rank_pad low high interior)) +
        (interior (d.cast (s.rank_pad low high interior)) + 1) *
          (Shape.Coord.get c (d.cast (s.rank_pad low high interior))).val, by
      rw [Shape.extent_pad]
      exact pad_index_lt (Shape.Coord.get c _).isLt⟩

/-- The output of `pad` at `padPosition low high interior c` is the entry of `x` at `c`. -/
theorem pad_padPosition (x : Tensor α s) (low high interior : Fin s.rank → Nat) (value : α)
    (c : s.Coord) : pad x low high interior value (padPosition low high interior c) = x c := by
  rw [pad_apply]
  have key : ∀ d : Fin s.rank,
      (Shape.Coord.get (padPosition low high interior c)
        (d.cast (s.rank_pad low high interior).symm)).val =
        low d + (interior d + 1) * (Shape.Coord.get c d).val := by
    intro d
    simp [padPosition, Shape.Coord.get_ofFun]
  have hcond : ∀ d : Fin s.rank, low d ≤ (Shape.Coord.get (padPosition low high interior c)
        (d.cast (s.rank_pad low high interior).symm)).val ∧
      ((Shape.Coord.get (padPosition low high interior c)
        (d.cast (s.rank_pad low high interior).symm)).val - low d) % (interior d + 1) = 0 ∧
      ((Shape.Coord.get (padPosition low high interior c)
        (d.cast (s.rank_pad low high interior).symm)).val - low d) / (interior d + 1) <
        s.extent d := by
    intro d
    rw [key d, Nat.add_sub_cancel_left, Nat.mul_mod_right,
      Nat.mul_div_cancel_left _ (Nat.succ_pos _)]
    exact ⟨Nat.le_add_right _ _, rfl, (Shape.Coord.get c d).isLt⟩
  split
  · congr 1
    apply Shape.Coord.ext_val
    intro d
    simp only [Shape.Coord.get_ofFun]
    rw [key d, Nat.add_sub_cancel_left, Nat.mul_div_cancel_left _ (Nat.succ_pos _)]
  · exact absurd hcond ‹_›

/-- The pullback of `pad x low high interior value` to `x` at `g`: each entry reads `g` where `pad`
placed the input entry (`padPosition`). -/
def padBackward (low high interior : Fin s.rank → Nat) (g : Tensor α (s.pad low high interior)) :
    Tensor α s :=
  Tensor.ofCoordFn fun c => g (padPosition low high interior c)

/-- Entry `c` of `padBackward low high interior g` is `g` at `padPosition low high interior c`. -/
@[simp] theorem padBackward_apply (low high interior : Fin s.rank → Nat)
    (g : Tensor α (s.pad low high interior)) (c : s.Coord) :
    padBackward low high interior g c = g (padPosition low high interior c) :=
  Tensor.get_ofCoordFn _ c

/-- The weights of the flat offset that `padBackward` reads: along each axis, the interior padding
plus one times the stride in the padded shape. -/
def padWeights (s : Shape) (low high interior : Fin s.rank → Nat) : List Nat :=
  List.ofFn fun d : Fin s.rank =>
    (interior d + 1) * (s.pad low high interior).stride (d.cast (s.rank_pad low high interior).symm)

/-- The flat offset of the coordinate where `pad` places an entry. -/
theorem linearize_padPosition (low high interior : Fin s.rank → Nat) (c : s.Coord) :
    (Coord.linearize (padPosition low high interior c)).val =
      (∑ d, low d * (s.pad low high interior).stride (d.cast (s.rank_pad low high interior).symm)) +
        ∑ q ∈ Finset.range s.length,
          Coord.index c q * (padWeights s low high interior).getD q 0 := by
  rw [← Shape.rank_eq_length, padWeights, TorchLean.List.sum_range_getD_ofFn,
    Coord.linearize_val_eq_sum, ← Finset.sum_add_distrib]
  refine Eq.trans ?_ ((Fin.sum_congr' (fun d : Fin s.rank =>
    (low d + (interior d + 1) * (Coord.get c d).val) *
      (s.pad low high interior).stride (d.cast (s.rank_pad low high interior).symm))
    (s.rank_pad low high interior)).trans ?_)
  · refine Finset.sum_congr rfl fun d _ => ?_
    rw [padPosition, Shape.Coord.get_ofFun]
    rfl
  · refine Finset.sum_congr rfl fun d _ => ?_
    rw [Coord.val_get]
    ring

/-- `padBackward` on flat strides. -/
@[inline] def padBackwardFast (low high interior : Fin s.rank → Nat)
    (g : Tensor α (s.pad low high interior)) : Tensor α s :=
  pullStrided _ _ (pullStrided_lt _ _ _ (linearize_padPosition low high interior)) g

/-- Compiled code computes `padBackward` with `padBackwardFast`. -/
@[csimp] theorem padBackward_eq_padBackwardFast : @padBackward = @padBackwardFast := by
  funext α _ s low high interior g
  exact pull_eq_pullStrided _ _ _ (linearize_padPosition low high interior) g

/-! ## Indices through the coordinate equivalences -/

/-- A shape cast reads the tensor at the coordinate with the same indices. -/
theorem castShape_apply_reindex {t : Shape} (x : Tensor α s) (h : s = t) (c : t.Coord) :
    castShape x h c = x (Shape.Coord.reindexEq h.symm c) := by
  subst h
  rw [Shape.Coord.reindexEq_self]
  rfl

/-- Shifting a comparison past an outer axis. -/
private theorem ite_add_one (k a : Nat) :
    (if k + 1 < a + 1 then k + 1 else k + 1 + 1) = (if k < a then k else k + 1) + 1 := by
  split_ifs <;> omega

end TorchLean.Tensor

namespace TorchLean.Shape.Coord
open TorchLean.Tensor
open TorchLean.Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-- The index along `axis` is the first component of `Shape.Coord.setEquiv`. -/
theorem val_setEquiv_fst : (axis : Nat) → {shape : Shape} →
    [_h : Shape.AxisInBounds axis shape] → (count : Nat) →
    (c : Shape.Coord (shape.set axis count)) →
    (Coord.setEquiv axis (shape := shape) count c).1.val =
      Shape.Coord.index c axis
  | 0, _ :: _, _, _, _ => rfl
  | axis + 1, _ :: inner, h, count, c => by
      have : Shape.AxisInBounds axis inner :=
        ⟨by have := h.proof; simp only [Shape.rank_cons] at this; omega⟩
      exact val_setEquiv_fst axis (shape := inner) count c.2

/-- The other indices, in order, are the second component of
`Shape.Coord.setEquiv`. -/
theorem index_setEquiv_snd : (axis : Nat) → {shape : Shape} →
    [_h : Shape.AxisInBounds axis shape] → (count : Nat) →
    (c : Shape.Coord (shape.set axis count)) → (k : Nat) →
    Shape.Coord.index (Coord.setEquiv axis (shape := shape) count c).2 k =
      Shape.Coord.index c (if k < axis then k else k + 1)
  | 0, _ :: _, _, _, _, _ => rfl
  | axis + 1, _ :: inner, h, count, c, k => by
      have : Shape.AxisInBounds axis inner :=
        ⟨by have := h.proof; simp only [Shape.rank_cons] at this; omega⟩
      cases k with
      | zero =>
          rw [ite_eq_left (Nat.succ_pos axis)]
          rfl
      | succ k =>
          rw [ite_add_one]
          exact index_setEquiv_snd axis (shape := inner) count c.2 k

/-- The coordinate `(Shape.Coord.setEquiv axis count).symm (j, r)` has index `j`
along `axis` and the indices of `r` along the other axes, in order. -/
theorem index_setEquiv_symm (axis : Nat) {shape : Shape}
    [Shape.AxisInBounds axis shape] (count : Nat) (j : Fin count)
    (r : Shape.Coord (shape.eraseIdx axis)) (k : Nat) :
    Shape.Coord.index ((Coord.setEquiv axis (shape := shape) count).symm
        (j, r)) k =
      if k < axis then Shape.Coord.index r k
      else if k = axis then j.val else Shape.Coord.index r (k - 1) := by
  set c := (Coord.setEquiv axis (shape := shape) count).symm (j, r)
  have hc : Coord.setEquiv axis (shape := shape) count c = (j, r) :=
    Equiv.apply_symm_apply _ _
  have hj := Coord.val_setEquiv_fst axis count c
  have hr := Coord.index_setEquiv_snd axis count c
  rw [hc] at hj hr
  split_ifs with h₁ h₂
  · rw [hr k, ite_eq_left h₁]
  · rw [h₂, ← hj]
  · rw [hr (k - 1), ite_eq_right (by omega), Nat.sub_add_cancel (by omega)]

/-- The leading part of `Shape.Coord.appendEquiv` keeps the leading indices. -/
theorem index_appendEquiv_fst :
      (l t : Shape) → (c : (l ++ t).Coord) → (k : Nat) →
    k < l.length →
    Shape.Coord.index (Coord.appendEquiv l t c).1 k = Shape.Coord.index c k
  | [], _, _, _, h => absurd h (Nat.not_lt_zero _)
  | _ :: l, t, c, k, h => by
      cases k with
      | zero => rfl
      | succ k =>
          exact index_appendEquiv_fst l t c.2 k (by simp only [List.length_cons] at h; omega)

/-- The trailing part of `Shape.Coord.appendEquiv` keeps the trailing indices, shifted. -/
theorem index_appendEquiv_snd :
      (l t : Shape) → (c : (l ++ t).Coord) → (k : Nat) →
    Shape.Coord.index (Coord.appendEquiv l t c).2 k =
      Shape.Coord.index c (k + l.length)
  | [], _, _, _ => rfl
  | _ :: l, t, c, k => by
      rw [List.length_cons, ← Nat.add_assoc]
      exact index_appendEquiv_snd l t c.2 k

/-- The coordinate `(Shape.Coord.appendEquiv l t).symm (cl, ct)` has the indices of `cl` and
then those of `ct`. -/
theorem index_appendEquiv_symm (l t : Shape) (cl : l.Coord)
    (ct : t.Coord) (k : Nat) :
    Shape.Coord.index ((Coord.appendEquiv l t).symm (cl, ct)) k =
      if k < l.length then Shape.Coord.index cl k else Shape.Coord.index ct (k - l.length) := by
  set c := (Coord.appendEquiv l t).symm (cl, ct)
  have hc : Coord.appendEquiv l t c = (cl, ct) := Equiv.apply_symm_apply _ _
  split_ifs with h
  · have := Coord.index_appendEquiv_fst l t c k h
    rw [hc] at this
    exact this.symm
  · have := Coord.index_appendEquiv_snd l t c (k - l.length)
    rw [hc, Nat.sub_add_cancel (by omega)] at this
    exact this.symm

/-- The other indices, in order, are the second component of `Shape.Coord.axisEquiv`. -/
theorem index_axisEquiv_snd : (axis : Nat) → {shape : Shape} →
    [_h : Shape.AxisInBounds axis shape] → (c : shape.Coord) → (k : Nat) →
    Shape.Coord.index (Coord.axisEquiv axis (shape := shape) c).2 k =
      Shape.Coord.index c (if k < axis then k else k + 1)
  | 0, _ :: _, _, _, _ => rfl
  | axis + 1, _ :: inner, h, c, k => by
      have : Shape.AxisInBounds axis inner :=
        ⟨by have := h.proof; simp only [Shape.rank_cons] at this; omega⟩
      cases k with
      | zero =>
          rw [ite_eq_left (Nat.succ_pos axis)]
          rfl
      | succ k =>
          rw [ite_add_one]
          exact index_axisEquiv_snd axis (shape := inner) c.2 k

end TorchLean.Shape.Coord

namespace TorchLean.Tensor
open Shape (Coord)
variable {α : Type u} [Storage α] {s : Shape}

/-! ## Narrowing -/

/--
Keep the `length` entries of axis `dim` from index `start`, as
`torch.narrow(input, dim, start, length)` does for a nonnegative `start`.

The bound is a proof obligation, so slicing past the end of an axis cannot compile. The default
`simp` call unfolds `Shape.extent` and closes the goal when the shape, `dim`, `start` and
`length` are literals. A caller with a symbolic shape passes its own proof, as the image crop
`TorchLean.Data.Image.cropTopLeft` does.

Example:
```lean
-- Keep the first two rows. The default proof discharges `0 + 2 ≤ 4` at the call site.
def firstRows (tensor : Tensor Float [4, 3]) : Tensor Float [2, 3] :=
  Tensor.narrow tensor ⟨0, by decide⟩ 0 2
```
-/
def narrow (x : Tensor α s) (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim := by simp [Shape.extent]) :
    Tensor α (s.set dim length) :=
  Tensor.pull (fun c =>
    let split := Coord.setEquiv dim.val (shape := s) length c
    Coord.reindexEq (s.set_axisSize dim)
      ((Coord.setEquiv dim.val (shape := s) (s.axisSize dim)).symm
        (⟨start + split.1.val, by rw [Shape.axisSize_eq_extent]; omega⟩, split.2))) x

/-- An output coordinate of `narrow` reads `x` with index `start + i` along `dim`, where `i` is its
own index there, and the same indices along the other axes. -/
theorem narrow_apply (x : Tensor α s) (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim) (c : Coord (s.set dim length)) :
    narrow x dim start length h c =
      x (Coord.reindexEq (s.set_axisSize dim)
        ((Coord.setEquiv dim.val (shape := s) (s.axisSize dim)).symm
          (⟨start + (Coord.setEquiv dim.val (shape := s) length c).1.val,
              by rw [Shape.axisSize_eq_extent]; omega⟩,
            (Coord.setEquiv dim.val (shape := s) length c).2))) :=
  Tensor.pull_apply _ x c

/-- The flat offset of the coordinate that `narrow` reads: the start along `dim` times its stride,
plus the weighted index of the output coordinate with the strides of `s`. -/
theorem linearize_narrow (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim) (c : Coord (s.set dim length)) :
    (Coord.linearize (Coord.reindexEq (s.set_axisSize dim)
      ((Coord.setEquiv dim.val (shape := s) (s.axisSize dim)).symm
        (⟨start + (Coord.setEquiv dim.val (shape := s) length c).1.val,
            by rw [Shape.axisSize_eq_extent]; omega⟩,
          (Coord.setEquiv dim.val (shape := s) length c).2)))).val =
      start * s.stride dim + ∑ q ∈ Finset.range (s.set dim length).length,
        Coord.index c q * (List.ofFn s.stride).getD q 0 := by
  have hl : (s.set dim length).length = s.rank := by
    rw [List.length_set, Shape.rank_eq_length]
  rw [hl, TorchLean.List.sum_range_getD_ofFn, Coord.linearize_val_eq_sum]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ dim),
    ← Finset.add_sum_erase _ _ (Finset.mem_univ dim)]
  have hd : ∀ d : Fin s.rank, (Coord.get (Coord.reindexEq (s.set_axisSize dim)
      ((Coord.setEquiv dim.val (shape := s) (s.axisSize dim)).symm
        (⟨start + (Coord.setEquiv dim.val (shape := s) length c).1.val,
            by rw [Shape.axisSize_eq_extent]; omega⟩,
          (Coord.setEquiv dim.val (shape := s) length c).2))) d).val =
      (if d = dim then start else 0) + Coord.index c d := by
    intro d
    rw [Coord.val_get, Coord.index_reindexEq, Coord.index_setEquiv_symm]
    simp only [Coord.val_setEquiv_fst, Coord.index_setEquiv_snd]
    by_cases h1 : d.val < dim.val
    · have hne : d ≠ dim := fun e => by rw [e] at h1; omega
      simp [h1, hne]
    · by_cases h2 : d.val = dim.val
      · have he : d = dim := Fin.ext h2
        subst he
        simp
      · have hne : d ≠ dim := fun e => h2 (congrArg Fin.val e)
        simp only [h1, h2, hne, ↓reduceIte, Nat.zero_add]
        rw [ite_eq_right (by omega), Nat.sub_add_cancel (by omega)]
  simp only [hd]
  rw [Finset.sum_congr rfl (g := fun d : Fin s.rank => Coord.index c d.val * s.stride d)
    (fun d hd' => by
    rw [ite_eq_right_iff.mpr (fun e => absurd e (Finset.ne_of_mem_erase hd')), Nat.zero_add])]
  simp only [ite_true, Nat.add_mul]
  ring

/-- `narrow` on flat strides: the start along `dim` times its stride as the base and the strides
of `s` as the weights. -/
@[inline] def narrowFast (x : Tensor α s) (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim := by simp [Shape.extent]) :
    Tensor α (s.set dim length) :=
  pullStrided (start * s.stride dim) (List.ofFn s.stride)
    (pullStrided_lt _ _ _ (linearize_narrow dim start length h)) x

/-- Compiled code computes `narrow` with `narrowFast`. -/
@[csimp] theorem narrow_eq_narrowFast : @narrow = @narrowFast := by
  funext α _ s x dim start length h
  exact pull_eq_pullStrided _ _ _ (linearize_narrow dim start length h) x

/-! ## Resizing an axis -/

/-- Fit the axis of length `m` that `source` splits off the coordinates of `x` to the length `n` of
the axis that `target` splits off: the output at index `i` and other coordinates `r` reads `x` at
`i` and `r` while `i < m` and is zero past the input. A shorter `n` trims the end of the axis and a
longer one pads it with zeros, as `torch.fft.rfft` and `torch.fft.irfft` (PyTorch 2.8) fit their
input to the length `n`. Fitting back, `resizeAlong target source`, is its adjoint. -/
def resizeAlong [Zero α] {t : Shape} {m n : Nat} {R : Type} (source : s.Coord ≃ Fin m × R)
    (target : t.Coord ≃ Fin n × R) (x : Tensor α s) : Tensor α t :=
  Tensor.ofCoordFn fun c =>
    if h : (target c).1.val < m then x (source.symm (⟨(target c).1.val, h⟩, (target c).2)) else 0

/-- An output coordinate `c` of `resizeAlong source target x` reads `x` at the index of `c` along
the axis and its other coordinates while that index is below `m`, and is zero past it. -/
theorem resizeAlong_apply [Zero α] {t : Shape} {m n : Nat} {R : Type} (source : s.Coord ≃ Fin m × R)
    (target : t.Coord ≃ Fin n × R) (x : Tensor α s) (c : t.Coord) :
    resizeAlong source target x c =
      if h : (target c).1.val < m then x (source.symm (⟨(target c).1.val, h⟩, (target c).2))
      else 0 :=
  Tensor.get_ofCoordFn _ c

/-! ## Concatenation -/

/-- An entry of `Tensor.concatAxis` whose index along the joined axis falls `o` past the
start of block `j` reads block `j` at offset `o`. -/
private theorem concatAxis_apply_of_index (leading trailing : Shape) (lengths : List Nat)
    (xs : (j : Fin lengths.length) → Tensor α (leading ++ lengths.get j :: trailing))
    (c : (leading ++ lengths.sum :: trailing).Coord) (j : Fin lengths.length)
    (o : Fin (lengths.get j))
    (h : Shape.Coord.index c leading.length =
      ∑ i : Fin j.val, lengths.get (Fin.castLE j.isLt.le i) + o) :
    Tensor.concatAxis leading trailing lengths xs c =
      let parts := Coord.appendEquiv leading (lengths.sum :: trailing) c
      xs j ((Coord.appendEquiv leading (lengths.get j :: trailing)).symm
        (parts.1, (o, parts.2.2))) := by
  set parts := Coord.appendEquiv leading (lengths.sum :: trailing) c
  have hj : (Coord.segmentEquiv lengths).symm parts.2.1 = ⟨j, o⟩ := by
    rw [Equiv.symm_apply_eq]
    apply Fin.ext
    change _ = (finSigmaFinEquiv (⟨j, o⟩ : (i : Fin lengths.length) × Fin (lengths.get i))).val
    rw [finSigmaFinEquiv_apply, ← h]
    simpa using Coord.index_appendEquiv_snd leading (lengths.sum :: trailing) c 0
  have hseg : (Coord.concatEquiv leading trailing lengths).symm c =
      ⟨((Coord.segmentEquiv lengths).symm parts.2.1).1,
        (Coord.appendEquiv leading
          (lengths.get ((Coord.segmentEquiv lengths).symm parts.2.1).1 :: trailing)).symm
          (parts.1, ((Coord.segmentEquiv lengths).symm parts.2.1).2, parts.2.2)⟩ :=
    rfl
  rw [Tensor.concatAxis, Tensor.get_ofCoordFn]
  dsimp only
  rw [hseg]
  generalize (Coord.segmentEquiv lengths).symm parts.2.1 = q at hj ⊢
  subst hj
  rfl

/-- Concatenate the tensors `xs i` along `dim`, in the order of `i`, into the shape `out`, by
`Tensor.concatAxis` with the axes of `s` before `dim` leading and those after it
trailing. Tensor `xs i` has extent `sizes i` along `dim` and the extents of `s` elsewhere, so the
extent of `s` along `dim` is ignored. -/
def cat {k : Nat} (dim : Fin s.rank) (sizes : Fin k → Nat)
    (xs : (i : Fin k) → Tensor α (s.set dim (sizes i))) (out : Shape)
    (hout : out = s.set dim (∑ i, sizes i) := by tensor_shape) : Tensor α out :=
  castShape (Tensor.concatAxis (s.take dim) (s.drop (dim + 1)) (List.ofFn sizes)
      fun i => castShape (xs (i.cast List.length_ofFn)) (by
        rw [List.get_ofFn]
        exact List.set_eq_take_cons_drop _ (dim.isLt.trans_eq s.rank_eq_length)))
    (by rw [hout, List.sum_ofFn,
      List.set_eq_take_cons_drop _ (dim.isLt.trans_eq s.rank_eq_length)])

/-- An output coordinate of `cat` reads the tensor whose block contains its index along `dim`, at
the offset into that block, and at the same indices along the other axes. -/
theorem cat_apply {k : Nat} (dim : Fin s.rank) (sizes : Fin k → Nat)
    (xs : (i : Fin k) → Tensor α (s.set dim (sizes i))) (out : Shape)
    (hout : out = s.set dim (∑ i, sizes i)) (c : out.Coord) :
    cat dim sizes xs out hout c =
      let split := Coord.setEquiv dim.val (shape := s) (∑ i, sizes i)
        (Shape.Coord.reindexEq hout c)
      let part := finSigmaFinEquiv.symm split.1
      xs part.1 ((Coord.setEquiv dim.val (shape := s) (sizes part.1)).symm
        (part.2, split.2)) := by
  have hdim : dim.val < s.length := dim.isLt.trans_eq s.rank_eq_length
  have hlead : (s.take dim).length = dim := by simp [hdim.le]
  dsimp only
  rcases hp : finSigmaFinEquiv.symm (Coord.setEquiv dim.val (shape := s)
    (∑ i, sizes i) (Shape.Coord.reindexEq hout c)).1 with ⟨j, o⟩
  have hidx : Shape.Coord.index c dim = ∑ i : Fin j.val, sizes (Fin.castLE j.isLt.le i) + o := by
    have e := congrArg (fun p => (finSigmaFinEquiv p).val) hp
    simp only [Equiv.apply_symm_apply, finSigmaFinEquiv_apply] at e
    rw [← e, Coord.val_setEquiv_fst, Shape.Coord.index_reindexEq]
  rw [cat, castShape_apply_reindex, concatAxis_apply_of_index _ _ _ _ _
    (j.cast List.length_ofFn.symm) (o.cast (by simp)) (by
      rw [Shape.Coord.index_reindexEq, hlead, hidx]
      simp only [List.get_ofFn]
      rfl)]
  dsimp only
  rw [castShape_apply_reindex]
  show xs j _ = _
  congr 1
  apply Shape.Coord.ext_index
  intro m _
  simp only [Shape.Coord.index_reindexEq, Coord.index_setEquiv_symm,
    Coord.index_setEquiv_snd]
  rw [Coord.index_appendEquiv_symm, hlead]
  by_cases h1 : m < dim.val
  · simp only [h1, ite_true]
    rw [Coord.index_appendEquiv_fst _ _ _ _ (by omega), Shape.Coord.index_reindexEq]
  · by_cases h2 : m = dim.val
    · subst h2
      simp
    · have h3 : ¬ m - 1 < dim.val := by omega
      have hm : m - dim.val = (m - dim.val - 1) + 1 := by omega
      simp only [h1, h2, h3, ite_false]
      rw [hm, Shape.Coord.index_cons_succ, ← Shape.Coord.index_succ, Coord.index_appendEquiv_snd,
        Shape.Coord.index_reindexEq, hlead]
      congr 1
      omega

-- The output shape of a concatenation: the extents of a two-block family add, and a replaced axis
-- of a literal shape is read through the `List.set` equations.
attribute [tensor_shape_simps] Fin.sum_univ_two Matrix.cons_val_zero Matrix.cons_val_one
  Matrix.head_cons List.set_nil List.set_cons_zero List.set_cons_succ

/-! ## Reversal -/

/-- Reverse `x` along every axis in `dims`. An axis listed more than once is reversed once. Torch
2.8.0's `torch.flip(x, (0, 0))` raises "dim 0 appears multiple times in the list of dims". -/
def flip (x : Tensor α s) (dims : List (Fin s.rank)) : Tensor α s :=
  Tensor.pull (fun c => Shape.Coord.ofFun fun d =>
    if d ∈ dims then (Shape.Coord.get c d).rev else Shape.Coord.get c d) x

/-- An output coordinate of `flip` reads `x` with index `n - 1 - i` along each listed axis of
extent `n` and the same index elsewhere. -/
@[simp] theorem flip_apply (x : Tensor α s) (dims : List (Fin s.rank)) (c : s.Coord) :
    flip x dims c = x (Shape.Coord.ofFun fun d =>
      if d ∈ dims then (Shape.Coord.get c d).rev else Shape.Coord.get c d) :=
  Tensor.pull_apply _ x c

/-- `flip` along its axis maps (`pullAxes`): the listed axes reversed. -/
def flipFast (x : Tensor α s) (dims : List (Fin s.rank)) : Tensor α s :=
  if h : Shape.size s = 0 then x else
    pullAxes rfl (fun d j => some (if d ∈ dims then j.rev else j))
      (x.getFlat ⟨0, Nat.pos_of_ne_zero h⟩) x

/-- Compiled code computes `flip` with `flipFast`. -/
@[csimp] theorem flip_eq_flipFast : @flip = @flipFast := by
  funext α _ s x dims
  refine Tensor.ext fun c => ?_
  have hs : Shape.size s ≠ 0 := fun h => by
    have := (Coord.linearize c).isLt
    omega
  rw [flip_apply, flipFast, dite_eq_right hs, pullAxes_apply]
  simp

/-! ## Coordinates -/

/-- The tensor of shape `s` holding at each coordinate its index along `dim` (JAX's `iota`). -/
def broadcastedIota (s : Shape) (dim : Fin s.rank) : Tensor (Fin (s.extent dim)) s :=
  Tensor.ofCoordFn fun c => Shape.Coord.get c dim

/-- `broadcastedIota s dim` holds at `c` the index of `c` along `dim`. -/
@[simp] theorem broadcastedIota_apply (s : Shape) (dim : Fin s.rank) (c : s.Coord) :
    broadcastedIota s dim c = Shape.Coord.get c dim :=
  Tensor.get_ofCoordFn _ c

/-! ## Gathering -/

/-- Gather entries of `x` at the positions in `indices`. Each entry of `indices` gives an index
along every axis in `dims`. A batch pair `(a, b)` reads axis `a` of `x` at the index of the
index-tensor coordinate along its axis `b`. The result, of shape `out`, has the axes of `indices`
followed by the remaining axes of `x`, which are kept whole. Each index is a `Fin` of the extent of
its axis, so the index that torch 2.8.0's `torch.gather` rejects at run time ("index 3 is out of
bounds for dimension 0 with size 3") is a type error here. -/
def gather (x : Tensor α s) (dims : List (Fin s.rank)) {t : Shape}
    (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) (out : Shape)
    (h : Shape.GatherValid s t dims batchDims)
    (hout : out = t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst) := by tensor_shape) :
    Tensor α out :=
  Tensor.pull (fun c =>
    let parts := Coord.appendEquiv t (s.eraseAxes (dims ++ batchDims.map Prod.fst))
      (Shape.Coord.reindexEq hout c)
    h.source (indices parts.1) parts.1 parts.2) x

/-- An output coordinate `(ct, cr)` of `gather` reads `x` at the index `indices ct` along the
indexed axes, at `ct` along the batch axes and at `cr` along the remaining axes. -/
@[simp] theorem gather_apply (x : Tensor α s) (dims : List (Fin s.rank)) {t : Shape}
    (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) (out : Shape)
    (h : Shape.GatherValid s t dims batchDims)
    (hout : out = t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)) (c : out.Coord) :
    gather x dims batchDims indices out h hout c =
      let parts := Coord.appendEquiv t (s.eraseAxes (dims ++ batchDims.map Prod.fst))
        (Shape.Coord.reindexEq hout c)
      x (h.source (indices parts.1) parts.1 parts.2) :=
  Tensor.pull_apply _ x c

/-- `gather` at flat offsets: output entry `k` reads the operand at the flat offset that entry
`k / size r` of `Shape.gatherBases` and entry `k % size r` of `Shape.gatherRests` add up to
(`Shape.GatherValid.linearize_source_outer`), `r` the shape of the remaining axes; both tables are
computed once per call, and no coordinate is built per entry. -/
def gatherFast (x : Tensor α s) (dims : List (Fin s.rank)) {t : Shape}
    (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) (out : Shape)
    (h : Shape.GatherValid s t dims batchDims)
    (hout : out = t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)) : Tensor α out :=
  let restSize := Shape.size (s.eraseAxes (dims ++ batchDims.map Prod.fst))
  let bases := Shape.gatherBases dims batchDims indices
  let rests := Shape.gatherRests s dims batchDims
  castShape (Tensor.pullFlat (t := t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))
    (fun k => ⟨bases.getD (k.val / restSize) 0 + rests.getD (k.val % restSize) 0, by
      have e := h.linearize_source_outer indices k
      simp only at e
      simp only [restSize, bases, rests]
      rw [← e]
      exact (Coord.linearize _).isLt⟩) x) hout.symm

/-- Compiled code runs `gather`, and so `embedding`, as `gatherFast`. -/
@[csimp] theorem gather_eq_gatherFast : @gather = @gatherFast := by
  funext α _ s x dims t batchDims indices out h hout
  subst hout
  simp only [gatherFast, castShape_self]
  rw [gather]
  refine (Tensor.pullFlat_eq_pull _ _ (fun k => Fin.ext ?_) x).symm
  have e := h.linearize_source_outer indices k
  simp only at e
  simp only [Shape.Coord.reindexEq_self]
  exact e.symm

/-- The index tensor of an index selection along `dim`: each output coordinate holds the entry of
`indices` at its index along `dim`. -/
def selectIndices (dim : Fin s.rank) {count : Nat}
    (indices : Tensor (Fin (s.axisSize dim)) [count]) :
    Tensor (Einops.AxisTuple s.extent (s.selectDims dim)) (s.set dim count) :=
  Tensor.ofCoordFn fun c i =>
    Fin.cast ((Shape.axisSize_eq_extent s dim).trans
        (congrArg s.extent (s.get_selectDims dim i).symm))
      (indices.getScalar (Coord.setEquiv dim (shape := s) count c).1)

/-- The coordinates a scatter-add along `dim` writes to, as index tuples over every axis: at each
coordinate of `s.set dim count`, the entry of `indices` at its index along `dim` and its
indices along the other axes. -/
def selectSources (dim : Fin s.rank) {count : Nat}
    (indices : Tensor (Fin (s.axisSize dim)) [count]) :
    Tensor (Einops.AxisTuple s.extent (List.finRange s.rank)) (s.set dim count) :=
  Tensor.ofCoordFn fun u k =>
    Shape.Coord.get ((Coord.axisEquiv dim (shape := s)).symm
      (indices.getScalar (Coord.setEquiv dim (shape := s) count u).1,
        (Coord.setEquiv dim (shape := s) count u).2))
      ((List.finRange s.rank).get k)

end TorchLean.Tensor
