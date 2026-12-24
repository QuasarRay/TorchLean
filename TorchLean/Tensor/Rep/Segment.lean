/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Mathlib.Algebra.BigOperators.Fin
public import TorchLean.Tensor.Rep.Reindex -- shake: keep
public import TorchLean.Tensor.Rep.Traversal -- shake: keep
import Mathlib.Tactic.Ring

/-!
# Tensor Segments Along an Arbitrary Axis

Packing concatenates tensors along one axis, and unpacking cuts that axis back into the
corresponding family of half-open slices. Neither operation depends on pattern syntax or on
scalar algebra.

`Shape.Coord.appendEquiv` splits a coordinate of `leadingShape ++ trailingShape` into a coordinate
of each part, and the tensor operations use it to isolate the selected axis. `Tensor.concatAxis`
concatenates a finite dependent family, and `Tensor.splitAxis` partitions one axis according to a
list of lengths. The two are proved mutually inverse, including empty families and zero-length
segments, so they preserve every scalar value and need no operation on the scalar type.
-/

@[expose] public section

namespace TorchLean

universe u

/--
Identify an index in a list of consecutive segments with its index in the concatenated interval.

The first component selects a segment and the second selects a position
inside that segment. Mathlib's dependent finite-sum equivalence places the
segments in list order, including segments of length zero.
-/
def Shape.Coord.segmentEquiv (lengths : List Nat) :
    ((segment : Fin lengths.length) × Fin (lengths.get segment)) ≃
      Fin lengths.sum :=
  finSigmaFinEquiv.trans <|
    finCongr <| by
      simp

namespace Shape.Coord

/--
Split a coordinate of an appended shape into its coordinates in `leadingShape` and `trailingShape`.

The equivalence follows the recursive shape representation, so it preserves
the usual outermost-first coordinate order.
-/
def appendEquiv : (leadingShape trailingShape : Shape) →
    Coord (leadingShape ++ trailingShape) ≃ Coord leadingShape × Coord trailingShape
  | [], trailingShape => (Equiv.punitProd (Coord trailingShape)).symm
  | length :: leadingShape, trailingShape =>
      (Equiv.prodCongr (Equiv.refl (Fin length))
          (appendEquiv leadingShape trailingShape)).trans <|
        (Equiv.prodAssoc (Fin length) (Coord leadingShape) (Coord trailingShape)).symm

/--
Appending two coordinates places the right coordinate in the low-order
row-major digits and the left coordinate in the high-order digits.
-/
theorem linearize_appendEquiv_symm_val :
    ∀ (left right : Shape) (leftCoordinate : Coord left) (rightCoordinate : Coord right),
      (linearize ((appendEquiv left right).symm (leftCoordinate, rightCoordinate))).val =
        (linearize rightCoordinate).val + Shape.size right * (linearize leftCoordinate).val
  | [], _, leftCoordinate, _ => by
      cases leftCoordinate
      rfl
  | _ :: left, right, (headCoordinate, leftCoordinate), rightCoordinate => by
      change (linearize (s := _ :: (left ++ right))
        (headCoordinate, (appendEquiv left right).symm (leftCoordinate, rightCoordinate))).val = _
      rw [linearize_cons_val, linearize_cons_val,
        linearize_appendEquiv_symm_val left right leftCoordinate rightCoordinate,
        Shape.size_append, Nat.mul_add, ← Nat.mul_assoc,
        Nat.mul_comm (Shape.size right) (Shape.size left), Nat.add_assoc]

end Shape.Coord

namespace Shape.Coord
open TorchLean.Shape (Coord)

/--
Identify a component coordinate in a segmented tensor family with its
coordinate after concatenation along the selected axis.

The leading and trailing coordinates pass through unchanged, and `Coord.segmentEquiv` places the
local selected-axis coordinate inside the component's segment of the concatenated axis.
-/
def concatEquiv (leadingShape trailingShape : Shape)
    (lengths : List Nat)
    : ((segment : Fin lengths.length) ×
        Coord (leadingShape ++ lengths.get segment :: trailingShape)) ≃
      Coord (leadingShape ++ lengths.sum :: trailingShape) :=
  let distribute :
      ((segment : Fin lengths.length) ×
        (Coord leadingShape ×
          (Fin (lengths.get segment) × Coord trailingShape))) ≃
        Coord leadingShape ×
          (((segment : Fin lengths.length) ×
              Fin (lengths.get segment)) × Coord trailingShape) :=
    { toFun := fun coordinate =>
        (coordinate.2.1,
          (⟨coordinate.1, coordinate.2.2.1⟩, coordinate.2.2.2))
      invFun := fun coordinate =>
        ⟨coordinate.2.1.1,
          (coordinate.1, coordinate.2.1.2, coordinate.2.2)⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  (Equiv.sigmaCongrRight fun segment =>
      Coord.appendEquiv leadingShape
        (lengths.get segment :: trailingShape)).trans <|
    distribute |>.trans <|
      (Equiv.prodCongr (Equiv.refl (Coord leadingShape))
        (Equiv.prodCongr (Coord.segmentEquiv lengths)
          (Equiv.refl (Coord trailingShape)))) |>.trans <|
        (Coord.appendEquiv leadingShape
          (lengths.sum :: trailingShape)).symm

end Shape.Coord

namespace Tensor
open Shape (Coord)

/--
Concatenate a dependent family of tensors along one shared axis.

The family may be empty, in which case the selected axis has length zero and the result has no
coordinates.
-/
def concatAxis {α : Type u} [Storage α]
    (leadingShape trailingShape : Shape)
    (lengths : List Nat)
    (segmentTensors :
      (segment : Fin lengths.length) →
        Tensor α (leadingShape ++ lengths.get segment :: trailingShape)) :
    Tensor α (leadingShape ++ lengths.sum :: trailingShape) :=
  Tensor.ofCoordFn fun outputCoordinate =>
    let segmentCoordinate :=
      (Coord.concatEquiv leadingShape trailingShape lengths).symm
        outputCoordinate
    segmentTensors segmentCoordinate.1 segmentCoordinate.2

/--
Split one tensor axis into a dependent family with the requested lengths.

A coordinate of segment `segment` reads `sourceTensor` at its image under
`Shape.Coord.concatEquiv`, the equivalence that `concatAxis` applies in reverse.
-/
def splitAxis {α : Type u} [Storage α]
    (leadingShape trailingShape : Shape)
    (lengths : List Nat)
    (sourceTensor :
      Tensor α (leadingShape ++ lengths.sum :: trailingShape))
    (segment : Fin lengths.length) :
    Tensor α (leadingShape ++ lengths.get segment :: trailingShape) :=
  Tensor.ofCoordFn fun segmentTensorCoordinate =>
    sourceTensor <|
      Coord.concatEquiv leadingShape trailingShape lengths
        ⟨segment, segmentTensorCoordinate⟩

/-- Scaling every entry of a list scales its sum. -/
private theorem sum_map_mul_const (l : List Nat) (c : Nat) : (l.map (· * c)).sum = l.sum * c := by
  induction l with
  | nil => simp
  | cons x l ih => simp [List.sum_cons, ih, Nat.add_mul]

/-- A sum over the first `i` indices, through `Fin.castLE`, is the sum of the first `i` entries of
the list of values. -/
private theorem sum_castLE_eq_sum_take {n : Nat} (f : Fin n → Nat) (i : Nat) (h : i ≤ n) :
    ∑ k : Fin i, f (Fin.castLE h k) = ((List.ofFn f).take i).sum := by
  induction i with
  | zero => simp
  | succ i ih =>
    rw [Fin.sum_univ_castSucc, List.sum_take_succ _ _ (by simp; omega)]
    simp only [Fin.castLE_castSucc]
    rw [ih (by omega)]
    simp [Fin.castLE]

/-- `concatAxis` at the coordinate with leading part `cl`, index `j` of segment `q` along the
concatenated axis and trailing part `ct` reads segment `q` at `(cl, j, ct)`. -/
theorem concatAxis_apply_segment {α : Type u} [Storage α] (leadingShape trailingShape : Shape)
    (lengths : List Nat)
    (segmentTensors : (segment : Fin lengths.length) →
      Tensor α (leadingShape ++ lengths.get segment :: trailingShape))
    (cl : Coord leadingShape) (q : Fin lengths.length) (j : Fin (lengths.get q))
    (ct : Coord trailingShape) :
    concatAxis leadingShape trailingShape lengths segmentTensors
        ((Coord.appendEquiv leadingShape (lengths.sum :: trailingShape)).symm
          (cl, (Coord.segmentEquiv lengths ⟨q, j⟩, ct))) =
      segmentTensors q ((Coord.appendEquiv leadingShape (lengths.get q :: trailingShape)).symm
        (cl, (j, ct))) := by
  rw [concatAxis, Tensor.get_ofCoordFn]
  generalize hx : (Coord.appendEquiv leadingShape (lengths.sum :: trailingShape)).symm
    (cl, (Coord.segmentEquiv lengths ⟨q, j⟩, ct)) = x
  have hparts : Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x =
      (cl, (Coord.segmentEquiv lengths ⟨q, j⟩, ct)) := by
    rw [← hx, Equiv.apply_symm_apply]
  have hseg : (Coord.concatEquiv leadingShape trailingShape lengths).symm x =
      ⟨((Coord.segmentEquiv lengths).symm
          (Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x).2.1).1,
        (Coord.appendEquiv leadingShape
          (lengths.get ((Coord.segmentEquiv lengths).symm
            (Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x).2.1).1 ::
              trailingShape)).symm
          ((Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x).1,
            ((Coord.segmentEquiv lengths).symm
              (Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x).2.1).2,
            (Coord.appendEquiv leadingShape (lengths.sum :: trailingShape) x).2.2)⟩ :=
    rfl
  dsimp only
  rw [hseg, hparts]
  dsimp only
  rw [Equiv.symm_apply_apply]

/--
`concatAxis` by block copies. In the row-major layout of the result, each coordinate of the leading
axes holds one block of every segment in order, and block `a` of segment `q` is the contiguous
interval of `lengths.get q * size trailingShape` entries of that segment at `a` times that width.
The loop copies each block with one `Storage.appendSlice`, a bulk copy of the scalars that never
handles them one by one (a C `memcpy` for `Float`), and builds no coordinate. The size check holds
under the storage laws; its fallback is the definition of `concatAxis`.
-/
def concatAxisFast {α : Type u} [storage : Storage α]
    (leadingShape trailingShape : Shape) (lengths : List Nat)
    (segmentTensors : (segment : Fin lengths.length) →
      Tensor α (leadingShape ++ lengths.get segment :: trailingShape)) :
    Tensor α (leadingShape ++ lengths.sum :: trailingShape) :=
  let inner := Shape.size trailingShape
  let buffer := Fin.foldl (Shape.size leadingShape) (fun output a =>
      Fin.foldl lengths.length (fun output q =>
        let width := lengths.get q * inner
        storage.appendSlice (segmentTensors q).buffer (a.val * width) (a.val * width + width)
          output) output)
    (storage.emptyWithCapacity (Shape.size (leadingShape ++ lengths.sum :: trailingShape)))
  if hSize : storage.size buffer = Shape.size (leadingShape ++ lengths.sum :: trailingShape) then
    ⟨buffer, hSize⟩
  else
    Tensor.ofCoordFn fun outputCoordinate =>
      let segmentCoordinate :=
        (Coord.concatEquiv leadingShape trailingShape lengths).symm outputCoordinate
      segmentTensors segmentCoordinate.1 segmentCoordinate.2

/-- Compiled code runs `concatAxis`, and so `Tensor.cat` along every axis, as `concatAxisFast`. -/
@[csimp] theorem concatAxis_eq_concatAxisFast : @concatAxis = @concatAxisFast := by
  funext α storage leading trailing lengths segs
  unfold concatAxisFast
  dsimp only
  split
  · rename_i hSize
    apply Tensor.ext
    intro c
    rw [← (Coord.appendEquiv leading (lengths.sum :: trailing)).symm_apply_apply c]
    generalize (Coord.appendEquiv leading (lengths.sum :: trailing)) c = p
    obtain ⟨cl, k, ct⟩ := p
    rw [← (Coord.segmentEquiv lengths).apply_symm_apply k]
    generalize (Coord.segmentEquiv lengths).symm k = qj
    obtain ⟨q, j⟩ := qj
    rw [concatAxis_apply_segment, get_eq_toArray_getElem (segs q),
      get_eq_toArray_getElem (⟨_, hSize⟩ : Tensor α _)]
    simp only
    have hB := toArray_fin_foldl_rows_appendSlice (fun q => (segs q).buffer)
      (fun (a : Fin (Shape.size leading)) q =>
        a.val * (lengths.get q * Shape.size trailing))
      (fun (a : Fin (Shape.size leading)) q =>
        a.val * (lengths.get q * Shape.size trailing) + lengths.get q * Shape.size trailing)
      (storage.emptyWithCapacity (Shape.size (leading ++ lengths.sum :: trailing)))
    rw [storage.toArray_emptyWithCapacity, Array.emptyWithCapacity_eq] at hB
    rw [getElem_congr_coll hB]
    have hSeg : ∀ i : Fin lengths.length, (Storage.toArray (segs i).buffer).size =
        Shape.size leading * (lengths.get i * Shape.size trailing) := by
      intro i
      rw [storage.toArray_size, (segs i).size_eq, Shape.size_append, Shape.size_cons]
    have hE : ∀ (r : Fin (Shape.size leading)) (i : Fin lengths.length),
        ((Storage.toArray (segs i).buffer).extract (r.val * (lengths.get i * Shape.size trailing))
          (r.val * (lengths.get i * Shape.size trailing) +
            lengths.get i * Shape.size trailing)).size = lengths.get i * Shape.size trailing := by
      intro r i
      have hle := Nat.mul_le_mul_right (lengths.get i * Shape.size trailing)
        (Nat.succ_le_of_lt r.isLt)
      rw [Nat.succ_mul] at hle
      rw [Array.size_extract, hSeg]
      omega
    have hWidth : ∀ r : Fin (Shape.size leading),
        (Fin.foldl lengths.length (fun output i => output ++
          (Storage.toArray (segs i).buffer).extract (r.val * (lengths.get i * Shape.size trailing))
            (r.val * (lengths.get i * Shape.size trailing) +
              lengths.get i * Shape.size trailing)) #[]).size =
          lengths.sum * Shape.size trailing := by
      intro r
      rw [size_fin_foldl_append, Array.size_empty, Nat.zero_add]
      simp only [hE]
      rw [show (List.ofFn fun i => lengths.get i * Shape.size trailing) =
          (List.ofFn lengths.get).map (· * Shape.size trailing) by rw [List.map_ofFn]; rfl,
        sum_map_mul_const, List.ofFn_get]
    have hk : ((Coord.segmentEquiv lengths) ⟨q, j⟩).val =
        ((List.ofFn lengths.get).take q.val).sum + j.val := by
      simp only [Coord.segmentEquiv, Equiv.trans_apply, finCongr_apply, Fin.val_cast,
        finSigmaFinEquiv_apply]
      rw [sum_castLE_eq_sum_take lengths.get q.val q.isLt.le]
    have hprefix : ((List.ofFn fun i => ((Storage.toArray (segs i).buffer).extract
          ((Coord.linearize cl).val * (lengths.get i * Shape.size trailing))
          ((Coord.linearize cl).val * (lengths.get i * Shape.size trailing) +
            lengths.get i * Shape.size trailing)).size).take q.val).sum =
        ((List.ofFn lengths.get).take q.val).sum * Shape.size trailing := by
      simp only [hE]
      rw [show (List.ofFn fun i => lengths.get i * Shape.size trailing) =
          (List.ofFn lengths.get).map (· * Shape.size trailing) by rw [List.map_ofFn]; rfl,
        ← List.map_take, sum_map_mul_const]
    have hidx : (Coord.linearize ((Coord.appendEquiv leading (lengths.sum :: trailing)).symm
          (cl, (Coord.segmentEquiv lengths) ⟨q, j⟩, ct))).val =
        (Coord.linearize cl).val * (lengths.sum * Shape.size trailing) +
          (((List.ofFn fun i => ((Storage.toArray (segs i).buffer).extract
            ((Coord.linearize cl).val * (lengths.get i * Shape.size trailing))
            ((Coord.linearize cl).val * (lengths.get i * Shape.size trailing) +
              lengths.get i * Shape.size trailing)).size).take q.val).sum +
            (Shape.size trailing * j.val + (Coord.linearize ct).val)) := by
      rw [hprefix, Coord.linearize_appendEquiv_symm_val, Coord.linearize_cons_val, hk,
        Shape.size_cons]
      ring
    have hj : Shape.size trailing * j.val + (Coord.linearize ct).val <
        ((Storage.toArray (segs q).buffer).extract
          ((Coord.linearize cl).val * (lengths.get q * Shape.size trailing))
          ((Coord.linearize cl).val * (lengths.get q * Shape.size trailing) +
            lengths.get q * Shape.size trailing)).size := by
      rw [hE, Nat.mul_comm (lengths.get q)]
      have h1 := (Coord.linearize ct).isLt
      have h2 := Nat.mul_le_mul_left (Shape.size trailing) (Nat.succ_le_of_lt j.isLt)
      rw [Nat.mul_succ] at h2
      omega
    rw [getElem_congr_idx hidx,
      getElem_fin_foldl_rows_append _ _ hWidth (Coord.linearize cl) q _ hj,
      Array.getElem_extract]
    apply getElem_congr_idx
    rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_cons_val, Shape.size_cons]
    ring
  · rfl

/-- Splitting a concatenated family recovers every original segment. -/
@[simp] theorem splitAxis_concatAxis {α : Type u}
    [Storage α]
    (leadingShape trailingShape : Shape) (lengths : List Nat)
    (segmentTensors :
      (segment : Fin lengths.length) →
        Tensor α (leadingShape ++ lengths.get segment :: trailingShape)) :
    splitAxis leadingShape trailingShape lengths
        (concatAxis leadingShape trailingShape lengths segmentTensors) =
      segmentTensors := by
  funext segment
  ext segmentTensorCoordinate
  simpa only [splitAxis, concatAxis, get_ofCoordFn] using
    congrArg
      (fun coordinate =>
        segmentTensors coordinate.1 coordinate.2)
      ((Coord.concatEquiv leadingShape trailingShape lengths)
        |>.symm_apply_apply ⟨segment, segmentTensorCoordinate⟩)

/-- Concatenating every segment of a complete split recovers the source tensor. -/
@[simp] theorem concatAxis_splitAxis {α : Type u}
    [Storage α]
    (leadingShape trailingShape : Shape) (lengths : List Nat)
    (sourceTensor : Tensor α (leadingShape ++ lengths.sum :: trailingShape)) :
    concatAxis leadingShape trailingShape lengths
        (splitAxis leadingShape trailingShape lengths sourceTensor) =
      sourceTensor := by
  ext sourceCoordinate
  simpa only [concatAxis, splitAxis, get_ofCoordFn] using
    congrArg sourceTensor
      ((Coord.concatEquiv leadingShape trailingShape lengths)
        |>.apply_symm_apply sourceCoordinate)

end Tensor

end TorchLean
