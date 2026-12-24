/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Datatype
public import TorchLeanRust.Seq

/-!
# Reading arrays as tensors

A Rust array `[T; N]` reads as a TorchLean tensor of shape `[N]` whose entries are the readings of
the array's entries, in order: `Rel a t` says that the entries of `a` read as the entries of
`t.toArray`, the array TorchLean's proofs see a tensor through. The length is in the shape, so an
array of the wrong length has no reading.

| Rust | reading |
| --- | --- |
| `a[i]` | `t.get? [i]`: `none` out of bounds, where Rust panics |
| `a[i] = x` | `t.set? [i] x` |
| `&mut a[i]` | `t.get? [i]` with the function that writes the entry back |
| `&a[..]` | the list `t.toArray.toList` |

An array is a list-modelled container (`ListModel`), so its readings of indexing, assignment and
`&mut a[i]` are the general ones, with the list `t.toArray.toList` and TorchLean's checked read and
write of a rank-one tensor, which act on it (`Tensor.get?_vector`, `Tensor.set?_vector`,
`Tensor.toArray_set_vector`).
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

variable {α α' : Type} [Reads α α'] [Storage α'] {n : Usize}

/-- An array is the list of its entries. -/
instance : ListModel (Std.Array α n) α :=
  ⟨Std.Array.val, fun a => (Std.Array.property a).trans_le
    (UScalar.max_USize_eq ▸ UScalar.le_max_of_rel (UScalar.rel_val n)), Std.Array.set,
    Std.Array.set_val_eq⟩

/-- An array reads as the rank-one tensor of the readings of its entries. -/
instance : Reads (Std.Array α n) (Tensor α' [n.val]) :=
  ⟨fun a t => List.Forall₂ Rel a.val t.toArray.toList⟩

namespace Array

/-- The checked read of a rank-one tensor at `[i]` is entry `i` of its list. -/
theorem get?_toList (t : Tensor α' [n.val]) (i : ℕ) : t.get? [i] = t.toArray.toList[i]? := by
  rw [Tensor.get?_vector, Array.getElem?_toList]

/-- `a[i]` reads as the checked read `t.get? [i]` of the reading, `none` out of bounds. -/
@[reading] theorem index_usize_reads :
    Rel (Std.Array.index_usize : Std.Array α n → Usize → Result α)
      (fun (t : Tensor α' [n.val]) (i : ℕ) => t.get? [i]) :=
  ListModel.index_usize_reads (fun _ _ => Iff.rfl) get?_toList

/-- `&a[..]`, an array as a slice, reads as the list of the entries of the reading. -/
@[reading] theorem to_slice_reads :
    Rel (Std.Array.to_slice : Std.Array α n → Slice α)
      (fun t : Tensor α' [n.val] => t.toArray.toList) := by
  intro a t ha
  show List.Forall₂ Rel (Std.Array.to_slice a).val t.toArray.toList
  rw [Std.Array.to_slice, Slice.from_val]
  exact ha

variable [Storage.Update α']

/-- The checked write of a rank-one tensor at `[i]`, the tensor itself out of bounds, sets entry
`i` of its list. -/
theorem toList_set?_getD (t : Tensor α' [n.val]) (i : ℕ) (x : α') :
    ((t.set? [i] x).getD t).toArray.toList = t.toArray.toList.set i x := by
  rw [Tensor.set?_vector]
  split
  · next h => rw [Option.getD_some, Tensor.toArray_set_vector, Array.toList_set]
  · next h => rw [Option.getD_none, List.set_eq_of_length_le (by simpa using Nat.le_of_not_lt h)]

/-- The array with entry `i` set to `x` reads as the reading with entry `i` set, unchanged when
`i` is out of bounds. -/
@[reading] theorem set_reads :
    Rel (Std.Array.set : Std.Array α n → Usize → α → Std.Array α n)
      (fun (t : Tensor α' [n.val]) (i : ℕ) (x : α') => (t.set? [i] x).getD t) :=
  ListModel.set_reads (fun _ _ => Iff.rfl) toList_set?_getD

/-- `a[i] = x` reads as the checked write `t.set? [i] x` of the reading. -/
@[reading] theorem update_reads :
    Rel (Std.Array.update : Std.Array α n → Usize → α → Result (Std.Array α n))
      (fun (t : Tensor α' [n.val]) (i : ℕ) (x : α') => t.set? [i] x) :=
  ListModel.update_reads (fun _ _ => Iff.rfl) toList_set?_getD fun t i x => by
    rw [Tensor.set?_vector]
    split <;> simp_all

/-- `&mut a[i]` reads as the checked read `t.get? [i]` of the reading with the function that
writes the entry back. -/
@[reading] theorem index_mut_usize_reads :
    Rel (Std.Array.index_mut_usize : Std.Array α n → Usize → Result (α × (α → Std.Array α n)))
      (fun (t : Tensor α' [n.val]) (i : ℕ) =>
        (t.get? [i]).map fun x => (x, fun y => (t.set? [i] y).getD t)) :=
  ListModel.index_mut_usize_reads (fun _ _ => Iff.rfl) get?_toList toList_set?_getD

end Array

end TorchLean.Rust
