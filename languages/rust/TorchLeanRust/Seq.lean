/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.List
public import TorchLeanRust.Scalar
public import TorchLeanRust.Control

/-!
# Reading slices and vectors

Aeneas models a Rust slice `[T]`, a `Vec<T>` and an array `[T; N]` by the list of their entries
with a bound on the length, and defines indexing, assignment and `&mut c[i]` on each through that
list. `ListModel` is that shared model: the list of entries (`val`), the bound (at most `Usize.max`
entries) and the write `set` with its list equation. The three operations are defined once for
every such container (`ListModel.index_usize`, `ListModel.update`, `ListModel.index_mut_usize`,
equal by definition to Aeneas's for each), and each is read once, for every reading of the container
through a list: `Rel c r` saying that the entries of `c` read as the entries of the list
`toList r`, with the read and the write on `r` that act on that list.

A slice and a vector read as the list of the readings of their entries, so their readings are the
general ones with `toList` the identity. Aeneas keeps a proof that their length fits `usize`, so
the reading of either has at most `Usize.max` entries (`ListModel.length_le_of_rel`).

| Rust | reading |
| --- | --- |
| `s.len()` | `l.length` |
| `s[i]` | `l[i]?`: `none` out of bounds, where Rust panics |
| `s[i] = x` | `l.set i x` when `i < l.length` |
| `&mut s[i]` | `l[i]?` with the function `fun y => l.set i y` that writes the entry back |
| `Vec::new()` | `[]` |
| `v.push(x)` | `l ++ [x]` when `l.length < Usize.max` |
| `&v[..]`, `&mut v[..]` | `l`, and for `&mut` the function that returns the slice written back |

The reader finds a reading by the head constant of the term it reads, so each container's readings
are tagged `reading` under the names of its own operations (`Slice.index_usize_reads`, ...), each
the general reading at that container. The lemmas are stated once for every entry type with a
reading.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

universe u w u'

/-- A container that Aeneas models by the list of its entries: a slice, a vector or an array. -/
class ListModel (C : Type u) (α : outParam (Type u)) where
  /-- The entries, in order. -/
  val : C → List α
  /-- Aeneas's bound on the length. -/
  length_le (c : C) : (val c).length ≤ Usize.max
  /-- The container with entry `i` set to `x`, unchanged when `i` is out of bounds. -/
  set : C → Usize → α → C
  /-- `set` sets the entry of the list. -/
  val_set (c : C) (i : Usize) (x : α) : val (set c i x) = (val c).set i.val x

namespace ListModel

variable {C : Type u} {α : Type u} [ListModel C α]

/-- `c[i]`: entry `i`, and a failure out of bounds, as Aeneas defines `index_usize` for each
container. -/
def index_usize (c : C) (i : Usize) : Result α :=
  match (val c)[i.val]? with
  | none => .fail .arrayOutOfBounds
  | some x => .ok x

/-- `c[i] = x`: the container with entry `i` set, and a failure out of bounds. -/
def update (c : C) (i : Usize) (x : α) : Result C :=
  match (val c)[i.val]? with
  | none => .fail .arrayOutOfBounds
  | some _ => .ok (set c i x)

/-- `&mut c[i]`: entry `i`, with the function that writes a new value back. -/
def index_mut_usize (c : C) (i : Usize) : Result (α × (α → C)) := do
  let x ← index_usize c i
  .ok (x, set c i)

variable {α' : Type u'} [Reads α α'] {ρ : Type w} [Reads C ρ] {toList : ρ → List α'}
  (hrel : ∀ (c : C) (r : ρ), Rel c r ↔ List.Forall₂ Rel (val c) (toList r))
include hrel

/-- The reading of a container has its length. -/
theorem length_eq_of_rel {c : C} {r : ρ} (h : Rel c r) : (toList r).length = (val c).length :=
  (List.Forall₂.length_eq ((hrel c r).mp h)).symm

/-- The reading of a container has at most `Usize.max` entries. -/
theorem length_le_of_rel {c : C} {r : ρ} (h : Rel c r) : (toList r).length ≤ Usize.max :=
  length_eq_of_rel hrel h ▸ length_le c

/-- `c.len()`, any function whose value is the length, reads as the length of the reading. -/
theorem len_reads {len : C → Usize} (hlen : ∀ c, (len c).val = (val c).length) :
    Rel len fun r => (toList r).length :=
  fun c _ h => (hlen c).trans (length_eq_of_rel hrel h).symm

/-- `c[i]` reads as the read `get r i` of the reading, which is entry `i` of its list: `none` out
of bounds. -/
theorem index_usize_reads {get : ρ → ℕ → Option α'} (hget : ∀ r i, get r i = (toList r)[i]?) :
    Rel (index_usize : C → Usize → Result α) get := by
  rintro c r hc i _ rfl
  have h := TorchLean.List.forall₂_getElem? ((hrel c r).mp hc) i.val
  show Rel (index_usize c i) (get r i.val)
  rw [hget]
  unfold index_usize
  generalize (val c)[i.val]? = o at h
  generalize (toList r)[i.val]? = o' at h
  cases h with
  | none => exact Rel.fail _
  | some hx => exact Rel.ok hx

/-- The container with entry `i` set to `x` reads as the write `set' r i x'` of the reading, which
sets entry `i` of its list. -/
theorem set_reads {set' : ρ → ℕ → α' → ρ}
    (hset : ∀ r i x, toList (set' r i x) = (toList r).set i x) :
    Rel (set : C → Usize → α → C) set' := by
  rintro c r hc i _ rfl x x' hx
  rw [hrel, val_set, hset]
  exact TorchLean.List.forall₂_set ((hrel c r).mp hc) i.val hx

/-- `c[i] = x` reads as `update' r i x'`, which is the write `set' r i x'` when `i` is in bounds and
`none` otherwise. -/
theorem update_reads {set' : ρ → ℕ → α' → ρ}
    (hset : ∀ r i x, toList (set' r i x) = (toList r).set i x)
    {update' : ρ → ℕ → α' → Option ρ}
    (hupdate : ∀ r i x, update' r i x = if i < (toList r).length then some (set' r i x) else none) :
    Rel (update : C → Usize → α → Result C) update' := by
  rintro c r hc i _ rfl x x' hx
  show Rel (update c i x) (update' r i.val x')
  rw [hupdate, length_eq_of_rel hrel hc]
  unfold update
  by_cases h : i.val < (val c).length
  · rw [ite_eq_left h, List.getElem?_eq_getElem h]
    exact Rel.ok (set_reads hrel hset hc rfl hx)
  · rw [ite_eq_right h, List.getElem?_eq_none (Nat.le_of_not_lt h)]
    exact Rel.fail _

/-- `&mut c[i]` reads as the read `get r i` of the reading, with the function that writes a new
value back by `set'`. -/
theorem index_mut_usize_reads {get : ρ → ℕ → Option α'} (hget : ∀ r i, get r i = (toList r)[i]?)
    {set' : ρ → ℕ → α' → ρ} (hset : ∀ r i x, toList (set' r i x) = (toList r).set i x) :
    Rel (index_mut_usize : C → Usize → Result (α × (α → C)))
      (fun r i => (get r i).map fun x => (x, set' r i)) := by
  rintro c r hc i _ rfl
  have h := TorchLean.List.forall₂_getElem? ((hrel c r).mp hc) i.val
  show Rel (index_mut_usize c i) ((get r i.val).map fun x => (x, set' r i.val))
  rw [hget]
  unfold index_mut_usize index_usize
  generalize (val c)[i.val]? = o at h
  generalize (toList r)[i.val]? = o' at h
  cases h with
  | none =>
    simp only [bind_fail]
    exact Rel.fail _
  | some hx =>
    simp only [bind_ok]
    exact Rel.ok ⟨hx, set_reads hrel hset hc rfl⟩

end ListModel

variable {α : Type u} {α' : Type u'} [Reads α α']

/-- A slice is the list of its entries. -/
instance : ListModel (Slice α) α := ⟨Slice.val, Slice.property, Slice.set, Slice.set_val_eq⟩

/-- A slice reads as the list of the readings of its entries. -/
instance : Reads (Slice α) (List α') := ⟨fun s l => List.Forall₂ Rel s.val l⟩

namespace Slice

/-- `s.len()` reads as the length of the reading. -/
@[reading] theorem len_reads : Rel (Slice.len : Slice α → Usize) (List.length : List α' → ℕ) :=
  ListModel.len_reads (toList := id) (fun _ _ => Iff.rfl) Slice.len_val

/-- `s[i]` reads as the entry `l[i]?` of the reading, `none` out of bounds. -/
@[reading] theorem index_usize_reads :
    Rel (Slice.index_usize : Slice α → Usize → Result α) (fun (l : List α') (i : ℕ) => l[i]?) :=
  ListModel.index_usize_reads (toList := id) (fun _ _ => Iff.rfl) fun _ _ => rfl

/-- The slice with entry `i` set to `x` reads as `l.set i x`. -/
@[reading] theorem set_reads :
    Rel (Slice.set : Slice α → Usize → α → Slice α)
      (fun (l : List α') (i : ℕ) (x : α') => l.set i x) :=
  ListModel.set_reads (toList := id) (fun _ _ => Iff.rfl) fun _ _ _ => rfl

/-- `s[i] = x` reads as `l.set i x` when `i` is in bounds. -/
@[reading] theorem update_reads :
    Rel (Slice.update : Slice α → Usize → α → Result (Slice α))
      (fun (l : List α') (i : ℕ) (x : α') => if i < l.length then some (l.set i x) else none) :=
  ListModel.update_reads (toList := id) (fun _ _ => Iff.rfl) (fun _ _ _ => rfl) fun _ _ _ => rfl

/-- `&mut s[i]` reads as the entry `l[i]?` of the reading with the function that writes it
back. -/
@[reading] theorem index_mut_usize_reads :
    Rel (Slice.index_mut_usize : Slice α → Usize → Result (α × (α → Slice α)))
      (fun (l : List α') (i : ℕ) => l[i]?.map fun x => (x, fun y => l.set i y)) :=
  ListModel.index_mut_usize_reads (toList := id) (fun _ _ => Iff.rfl) (fun _ _ => rfl)
    fun _ _ _ => rfl

end Slice

open alloc.vec

/-- A vector is the list of its entries. -/
instance : ListModel (Vec α) α := ⟨Vec.val, Vec.property, Vec.set, Vec.set_val_eq⟩

/-- A vector reads as the list of the readings of its entries. -/
instance : Reads (Vec α) (List α') := ⟨fun v l => List.Forall₂ Rel v.val l⟩

namespace Vec

/-- `Vec::new()` reads as the empty list. -/
@[reading] theorem new_reads : Rel (Vec.new α) ([] : List α') :=
  List.Forall₂.nil

/-- `v.len()` reads as the length of the reading. -/
@[reading] theorem len_reads : Rel (Vec.len : Vec α → Usize) (List.length : List α' → ℕ) :=
  ListModel.len_reads (toList := id) (fun _ _ => Iff.rfl) Vec.len_val

/-- `v[i]` reads as the entry `l[i]?` of the reading, `none` out of bounds. -/
@[reading] theorem index_usize_reads :
    Rel (Vec.index_usize : Vec α → Usize → Result α) (fun (l : List α') (i : ℕ) => l[i]?) :=
  ListModel.index_usize_reads (toList := id) (fun _ _ => Iff.rfl) fun _ _ => rfl

/-- The vector with entry `i` set to `x` reads as `l.set i x`. -/
@[reading] theorem set_reads :
    Rel (Vec.set : Vec α → Usize → α → Vec α)
      (fun (l : List α') (i : ℕ) (x : α') => l.set i x) :=
  ListModel.set_reads (toList := id) (fun _ _ => Iff.rfl) fun _ _ _ => rfl

/-- `v[i] = x` reads as `l.set i x` when `i` is in bounds. -/
@[reading] theorem update_reads :
    Rel (Vec.update : Vec α → Usize → α → Result (Vec α))
      (fun (l : List α') (i : ℕ) (x : α') => if i < l.length then some (l.set i x) else none) :=
  ListModel.update_reads (toList := id) (fun _ _ => Iff.rfl) (fun _ _ _ => rfl) fun _ _ _ => rfl

/-- `&mut v[i]` reads as the entry `l[i]?` of the reading with the function that writes it
back. -/
@[reading] theorem index_mut_usize_reads :
    Rel (Vec.index_mut_usize : Vec α → Usize → Result (α × (α → Vec α)))
      (fun (l : List α') (i : ℕ) => l[i]?.map fun x => (x, fun y => l.set i y)) :=
  ListModel.index_mut_usize_reads (toList := id) (fun _ _ => Iff.rfl) (fun _ _ => rfl)
    fun _ _ _ => rfl

/-- `v.push(x)` reads as `l ++ [x]` when the vector has room for one more entry. -/
@[reading] theorem push_reads :
    Rel (Vec.push : Vec α → α → Result (Vec α))
      (fun (l : List α') (x : α') => if l.length < Usize.max then some (l ++ [x]) else none) := by
  rintro v l hv x x' hx
  show Rel (Vec.push v x) (if l.length < Usize.max then some (l ++ [x']) else none)
  have hlen : l.length = v.val.length :=
    ListModel.length_eq_of_rel (toList := id) (fun _ _ => Iff.rfl) hv
  rw [hlen]
  split
  · next h =>
    refine rel_some_iff_spec.mpr (WP.spec_mono (Vec.push_spec v x h) ?_)
    intro w hw
    show List.Forall₂ Rel w.val (l ++ [x'])
    rw [hw]
    exact List.rel_append hv (List.Forall₂.cons hx List.Forall₂.nil)
  · next h =>
    have h1 : Usize.max ≤ v.val.length := Nat.le_of_not_lt h
    have h2 : U32.max ≤ v.val.length := by
      have := Usize.bounds_eq
      have := U32.max_eq
      have := U64.max_eq
      omega
    have : Vec.push v x = Result.fail .maximumSizeExceeded := by
      unfold Vec.push
      simp [h1, h2]
    rw [this]
    exact Rel.fail _

/-- `&v[..]`, a vector as a slice, reads as the same list. -/
@[reading] theorem deref_reads :
    Rel (alloc.vec.Vec.deref : Vec α → Slice α) (fun l : List α' => l) := by
  intro v l h
  show List.Forall₂ Rel (alloc.vec.Vec.deref v).val l
  rw [alloc.vec.Vec.deref, Slice.from_val]
  exact h

/-- `&mut v[..]`, a vector as a mutable slice, reads as the same list with the function that
returns the slice written back. -/
@[reading] theorem deref_mut_reads :
    Rel (alloc.vec.Vec.deref_mut : Vec α → Slice α × (Slice α → Vec α))
      (fun l : List α' => (l, fun s : List α' => s)) :=
  fun _ _ h => ⟨h, fun _ _ hs => hs⟩

end Vec

end TorchLean.Rust
