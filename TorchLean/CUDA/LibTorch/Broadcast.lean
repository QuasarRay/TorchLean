/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Strided
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce

/-!
# LibTorch Broadcast Metadata

Broadcast metadata of `Shape` values for the CUDA kernels, which take three runtime arrays:
- `inShape  : Array Nat` (outermost first)
- `outShape : Array Nat` (outermost first)
- `axisMap  : Array Nat` of length `outShape.size`

The `axisMap` encoding matches `csrc/libtorch/torchlean.cpp`:
- `axisMap[j] = 0` marks output axis `j` as an inserted axis.
- `axisMap[j] = inAxis+1` maps output axis `j` to input axis `inAxis` (0-based), and the `+1`
  keeps `0` free for inserted axes.

The native side checks that each input axis appears once, with extent `1` or the extent of its
output axis. `Broadcast.axisMap dims` builds the map of a placement `dims` of the input axes among
the output axes (`Shape.BroadcastDims`), of which right-aligned broadcasting (`cb.dims` of
`cb : Shape.CanBroadcastTo s t`), a vector along one axis and a scalar are instances.

A kernel that reads a broadcast operand in place takes the operand's entry at the weighted index of
the output's flat index (`Broadcast.reads`), which for the map of a placement is the entry
`Tensor.broadcast` reads there (`Broadcast.weightedIndex_reads`).
-/

@[expose] public section

open TorchLean.Shape (rank)

namespace TorchLean
namespace LibTorch

namespace Broadcast

/-! ### `axisMap` generation -/

/-- The CUDA `axisMap` of the placement `dims` of the axes of `s` among the axes of `t`: output axis
`dims i` maps to `i + 1`, and an output axis with no axis of `s` placed at it maps to `0`. -/
def axisMap {s t : Shape} (dims : Fin s.rank → Fin t.rank) : Array Nat :=
  (List.finRange s.rank).foldl (fun map i => map.setIfInBounds (dims i).val (i.val + 1))
    (Array.replicate t.rank 0)

/-! ### Reads in place -/

/-- Whether `axisMap` is a broadcast of `inShape` to `outShape`: it names each input axis once, with
extent one or the extent of its output axis. -/
def isMap (inShape outShape axisMap : Array Nat) : Bool :=
  axisMap.size == outShape.size &&
    ((List.range inShape.size).all fun a => axisMap.count (a + 1) == 1) &&
    (axisMap.zip outShape).all fun
      | (0, _) => true
      | (a + 1, extent) => inShape[a]?.any fun n => n == 1 || n == extent

/-- The weight of each output axis in the flat index of the input entry that a broadcast by
`axisMap` reads: the stride of the input axis the map names, and zero where it names none or one of
extent one. -/
def weights (inShape axisMap : Array Nat) : List Nat :=
  axisMap.toList.map fun
    | 0 => 0
    | a + 1 => if inShape.getD a 1 = 1 then 0 else Shape.size (inShape.toList.drop (a + 1))

/-- The pairs whose weighted index (`Shape.weightedIndex`) sends an output entry's flat index to
that of the input entry the broadcast reads there, with the axes that read as one joined. -/
def reads (inShape outShape axisMap : Array Nat) : List (Nat × Nat) :=
  Kernel.mergeStrides (Shape.strideWeights outShape.toList (weights inShape axisMap))

/-- Placing the axes `l` leaves the entries of the map at the other output axes. -/
private theorem foldl_place_of_ne {m n : Nat} (dims : Fin m → Fin n) (q : Nat) :
    ∀ (l : List (Fin m)) (map : Array Nat), (∀ i ∈ l, (dims i).val ≠ q) →
      (l.foldl (fun map i => map.setIfInBounds (dims i).val (i.val + 1)) map)[q]? = map[q]?
  | [], _, _ => rfl
  | i :: l, map, h => by
    rw [List.foldl_cons, foldl_place_of_ne dims q l _ fun j hj => h j (List.mem_cons_of_mem _ hj),
      Array.getElem?_setIfInBounds_ne (h i List.mem_cons_self)]

/-- Placing the axes `l`, at distinct output axes, puts `i + 1` at the output axis of `i`. -/
private theorem foldl_place_of_mem {m n : Nat} (dims : Fin m → Fin n)
    (inj : Function.Injective dims) (i : Fin m) :
    ∀ (l : List (Fin m)) (map : Array Nat), i ∈ l → l.Nodup → n ≤ map.size →
      (l.foldl (fun map i => map.setIfInBounds (dims i).val (i.val + 1)) map)[(dims i).val]? =
        some (i.val + 1)
  | [], _, h, _, _ => absurd h List.not_mem_nil
  | j :: l, map, h, hl, hn => by
    rw [List.nodup_cons] at hl
    rw [List.foldl_cons]
    rcases List.mem_cons.mp h with rfl | h
    · rw [foldl_place_of_ne dims _ l _ fun k hk e =>
          hl.1 (by rwa [← inj (Fin.ext e)]),
        Array.getElem?_setIfInBounds_self_of_lt (Nat.lt_of_lt_of_le (dims i).isLt hn)]
    · exact foldl_place_of_mem dims inj i l _ h hl.2 (by rwa [Array.size_setIfInBounds])

/-- The weights of the map of a placement are those of `Tensor.broadcast` on flat strides. -/
theorem weights_axisMap {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (inj : Function.Injective dims) :
    weights s.toArray (axisMap dims) = Tensor.broadcastWeights dims := by
  have size : ∀ (l : List (Fin s.rank)) (map : Array Nat),
      (l.foldl (fun map i => map.setIfInBounds (dims i).val (i.val + 1)) map).size = map.size := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons i l ih => intro map; rw [List.foldl_cons, ih, Array.size_setIfInBounds]
  have hsize : (axisMap dims).size = t.rank := by rw [axisMap, size, Array.size_replicate]
  apply List.ext_getElem?
  intro q
  rw [weights, Tensor.broadcastWeights, List.getElem?_map, Array.getElem?_toList,
    List.getElem?_ofFn]
  by_cases hq : q < t.rank
  · rw [dite_eq_left hq]
    by_cases placed : ∃ i, dims i = ⟨q, hq⟩
    · obtain ⟨i, hi⟩ := placed
      have at_i : (axisMap dims)[q]? = some (i.val + 1) := by
        have := foldl_place_of_mem dims inj i (List.finRange s.rank) (Array.replicate t.rank 0)
          (List.mem_finRange i) (List.nodup_finRange _) (by rw [Array.size_replicate])
        rwa [hi] at this
      rw [at_i, Option.map_some, Finset.sum_eq_single i]
      · have hlt : i.val < s.length := by rw [← Shape.rank_eq_length]; exact i.isLt
        have extent : s.toArray.getD i.val 1 = s.extent i := by
          simp [Array.getD, hlt, Shape.extent]
        simp only [extent, hi, true_and, Shape.stride]
        by_cases one : s.extent i = 1 <;> simp [one]
      · intro j _ hj
        rw [ite_eq_right fun h => hj (inj (h.1.trans hi.symm))]
      · exact fun h => absurd (Finset.mem_univ i) h
    · have at_q : (axisMap dims)[q]? = some 0 := by
        rw [axisMap, foldl_place_of_ne dims q _ _ fun i _ e => placed ⟨i, Fin.ext e⟩,
          Array.getElem?_replicate, ite_eq_left hq]
      rw [at_q, Option.map_some, Finset.sum_eq_zero]
      intro i _
      rw [ite_eq_right fun h => placed ⟨i, h.1⟩]
  · rw [dite_eq_right hq, Array.getElem?_eq_none (by omega), Option.map_none]

/-- **A broadcast read in place.** For the map of a placement, the weighted index of an output
entry is the flat index of the input entry that `Tensor.broadcast` reads there. -/
theorem weightedIndex_reads {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (o : Fin (Shape.size t)) :
    Shape.weightedIndex (reads s.toArray t.toArray (axisMap dims)) o.val =
      (Shape.Coord.linearize
        (Tensor.broadcastSource dims h (Shape.Coord.unlinearize o))).val := by
  rw [reads, Kernel.weightedIndex_mergeStrides, weights_axisMap dims h.strictMono.injective,
    Shape.weightedIndex_strideWeights, Tensor.linearize_broadcastSource, Nat.zero_add]

end Broadcast

end LibTorch
end TorchLean
