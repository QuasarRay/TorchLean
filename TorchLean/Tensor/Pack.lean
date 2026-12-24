/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Heterogeneous Packs

`TorchLean.Pack F ss` holds one `F s` for every index `s` in the list `ss`. Tensor packs, runtime
references, graph variables, error bounds, optimizer states, mutable parameters and initialization
plans are packs over their own families, so they share `append`, `split`, `snoc`, `unsnoc`, `cast`,
`map`, `get`, `set` and the lemmas about them. The family is a parameter and no operation here
reads an entry's type, so this module imports no tensor module; tensor packs and the operations
that need tensors are in `TorchLean.Tensor.TensorPack`.
-/

@[expose] public section

namespace TorchLean

/-- A heterogeneous list holding one `F s` for every index `s` in its index list. -/
inductive Pack {ι : Type} (F : ι → Type) : List ι → Type where
  /-- The empty pack. -/
  | nil : Pack F []
  /-- Add an entry whose index becomes the head of the pack's index list. -/
  | cons {s : ι} {ss : List ι} : F s → Pack F ss → Pack F (s :: ss)

namespace Pack

variable {ι : Type} {F G H : ι → Type}

/-- The pack holding one entry. -/
def singleton {s : ι} (x : F s) : Pack F [s] :=
  .cons x .nil

/-- The pack holding two entries, in order. -/
def pair {s t : ι} (x : F s) (y : F t) : Pack F [s, t] :=
  .cons x (.cons y .nil)

/-- The first entry of a nonempty pack. -/
def head {s : ι} {ss : List ι} (xs : Pack F (s :: ss)) : F s :=
  match xs with
  | .cons x _ => x

/-- Every entry after the first in a nonempty pack. -/
def tail {s : ι} {ss : List ι} (xs : Pack F (s :: ss)) : Pack F ss :=
  match xs with
  | .cons _ rest => rest

/-- A family of nonempty packs is determined by its heads and tails. -/
theorem eta_cons {κ : Type _} {s : ι} {ss : List ι} (f : κ → Pack F (s :: ss)) :
    f = fun y => .cons (f y).head (f y).tail := by
  funext y
  cases f y
  rfl

/-- The entry at position `i`, whose type is determined by the pack's index list. -/
def get : {ss : List ι} → Pack F ss → (i : Fin ss.length) → F (ss.get i)
  | [], .nil, i => nomatch i
  | _ :: _, .cons x _, ⟨0, _⟩ => x
  | _ :: _, .cons _ xs, ⟨Nat.succ i, hi⟩ => get xs ⟨i, Nat.lt_of_succ_lt_succ hi⟩

/-- Reading position zero of a `cons` gives its head. -/
@[simp] theorem get_cons_zero {s : ι} {ss : List ι} (x : F s) (xs : Pack F ss) :
    get (.cons x xs) 0 = x := by
  rfl

/-- Reading a later position of a `cons` reads its tail one position earlier. -/
@[simp] theorem get_cons_succ {s : ι} {ss : List ι} (x : F s) (xs : Pack F ss) (i : Nat)
    (h : Nat.succ i < (s :: ss).length) :
    get (.cons x xs) ⟨Nat.succ i, h⟩ = get xs ⟨i, Nat.lt_of_succ_lt_succ h⟩ := by
  rfl

/-- Replace the entry at position `i` with `value`, whose index is entry `i` of the pack's index
list. -/
def set : {ss : List ι} → Pack F ss → (i : Fin ss.length) → F (ss.get i) → Pack F ss
  | [], .nil, i, _ => nomatch i
  | _ :: _, .cons _ xs, ⟨0, _⟩, value => .cons value xs
  | _ :: _, .cons x xs, ⟨Nat.succ i, hi⟩, value =>
      .cons x (set xs ⟨i, Nat.lt_of_succ_lt_succ hi⟩ value)

/-- Reading position `i` of `xs.set i value` gives `value`. -/
@[simp] theorem get_set_self : {ss : List ι} →
    (xs : Pack F ss) → (i : Fin ss.length) → (value : F (ss.get i)) →
    (xs.set i value).get i = value
  | [], .nil, i, _ => nomatch i
  | _ :: _, .cons _ _, ⟨0, _⟩, _ => rfl
  | _ :: _, .cons _ xs, ⟨Nat.succ i, hi⟩, value =>
      get_set_self xs ⟨i, Nat.lt_of_succ_lt_succ hi⟩ value

/-- Replacing one position leaves every other position unchanged. -/
theorem get_set_of_ne : {ss : List ι} →
    (xs : Pack F ss) → (i j : Fin ss.length) → (value : F (ss.get i)) →
    i ≠ j → (xs.set i value).get j = xs.get j
  | [], .nil, i, _, _, _ => nomatch i
  | _ :: _, .cons _ _, ⟨0, _⟩, ⟨0, _⟩, _, different => absurd rfl different
  | _ :: _, .cons _ _, ⟨0, _⟩, ⟨Nat.succ _, _⟩, _, _ => rfl
  | _ :: _, .cons _ _, ⟨Nat.succ _, _⟩, ⟨0, _⟩, _, _ => rfl
  | _ :: _, .cons _ xs, ⟨Nat.succ i, hi⟩, ⟨Nat.succ j, hj⟩, value, different =>
      get_set_of_ne xs ⟨i, Nat.lt_of_succ_lt_succ hi⟩ ⟨j, Nat.lt_of_succ_lt_succ hj⟩ value
        fun same => different (Fin.ext (congrArg Nat.succ (congrArg Fin.val same)))

/-- Apply an index-preserving function to every entry of a pack. -/
@[simp] def map (f : ∀ {s : ι}, F s → G s) : {ss : List ι} → Pack F ss → Pack G ss
  | [], .nil => .nil
  | _ :: ss, .cons x xs => .cons (f x) (map (f := f) (ss := ss) xs)

/-- Mapping the identity over a pack gives the pack back. -/
@[simp] theorem map_id {ss : List ι} (xs : Pack F ss) : xs.map (fun x => x) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => exact congrArg (Pack.cons x) ih

/-- Apply an index-preserving effectful function to every entry, from left to right. -/
def mapM {m : Type → Type} [Monad m] (f : ∀ {s : ι}, F s → m (G s)) :
    {ss : List ι} → Pack F ss → m (Pack G ss)
  | [], .nil => pure .nil
  | _ :: _, .cons x xs => do
      let y ← f x
      let ys ← mapM f xs
      pure (.cons y ys)

/-- Combine two packs entrywise with an index-preserving binary function. -/
@[simp] def zipWith (f : ∀ {s : ι}, F s → G s → H s) :
    {ss : List ι} → Pack F ss → Pack G ss → Pack H ss
  | [], .nil, .nil => .nil
  | _ :: ss, .cons x xs, .cons y ys => .cons (f x y) (zipWith (f := f) (ss := ss) xs ys)

/-- Build the pack whose entry at every index `s` is `f s`. -/
@[simp] def fill (f : (s : ι) → F s) : {ss : List ι} → Pack F ss
  | [] => .nil
  | s :: ss => .cons (f s) (fill f (ss := ss))

/-- Concatenate two packs. -/
def append : {ss₁ ss₂ : List ι} → Pack F ss₁ → Pack F ss₂ → Pack F (ss₁ ++ ss₂)
  | [], _, .nil, ys => ys
  | _ :: ss₁, ss₂, .cons x xs, ys => .cons x (append (ss₁ := ss₁) (ss₂ := ss₂) xs ys)

/-- The pack over the index list `all` with the entry `x` before the entries `xs`. Its cell keeps
the tail of `all`, so a recursion that builds a pack over one list takes every cell's index list
from it and computes none. -/
@[inline] def consOver {s : ι} {ss : List ι} (all : List ι) (h : all = s :: ss) (x : F s)
    (xs : Pack F all.tail) : Pack F all :=
  have whole : s :: all.tail = all := by rw [h]; rfl
  whole ▸ .cons x xs

/-- `append` over the index list `all` of the result. -/
def appendOver {ss₁ ss₂ : List ι} (all : List ι) (h : all = ss₁ ++ ss₂) (xs : Pack F ss₁)
    (ys : Pack F ss₂) : Pack F all :=
  match ss₁, xs with
  | [], .nil => h ▸ ys
  | _ :: _, .cons x xs => consOver all h x (appendOver all.tail (by rw [h]; rfl) xs ys)

/-- `append` with the index list of the result computed once: every cell keeps its suffix of that
one list, where `append` computes the index list of each cell again. -/
def appendKept {ss₁ ss₂ : List ι} (xs : Pack F ss₁) (ys : Pack F ss₂) : Pack F (ss₁ ++ ss₂) :=
  appendOver (ss₁ ++ ss₂) rfl xs ys

/-- Keeping the index list changes no entry: `appendKept` is `append`. -/
theorem appendKept_eq {ss₁ ss₂ : List ι} (xs : Pack F ss₁) (ys : Pack F ss₂) :
    appendKept xs ys = append xs ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih => exact congrArg (Pack.cons x) ih

/-- Compiled code runs `append` as `appendKept`. -/
@[csimp] theorem append_eq_appendKept : @append = @appendKept := by
  funext ι F ss₁ ss₂ xs ys
  exact (appendKept_eq xs ys).symm

/-- The entries of a pack over the family `fun a => F (f a)`, as a pack of `F` over the images of
the indices under `f`. -/
def reindex {κ : Type} (f : κ → ι) : {ks : List κ} → Pack (fun a => F (f a)) ks → Pack F (ks.map f)
  | [], .nil => .nil
  | _ :: _, .cons x xs => .cons x (reindex f xs)

/-- `reindex` over the index list `all` of the result. -/
def reindexOver {κ : Type} (f : κ → ι) {ks : List κ} (all : List ι) (h : all = ks.map f)
    (xs : Pack (fun a => F (f a)) ks) : Pack F all :=
  match ks, xs with
  | [], .nil => h ▸ .nil
  | _ :: _, .cons x xs => consOver all h x (reindexOver f all.tail (by rw [h]; rfl) xs)

/-- `reindex` with the index list of the result computed once, as in `appendKept`. -/
def reindexKept {κ : Type} (f : κ → ι) {ks : List κ} (xs : Pack (fun a => F (f a)) ks) :
    Pack F (ks.map f) :=
  reindexOver f (ks.map f) rfl xs

/-- Keeping the index list changes no entry: `reindexKept` is `reindex`. -/
theorem reindexKept_eq {κ : Type} (f : κ → ι) {ks : List κ} (xs : Pack (fun a => F (f a)) ks) :
    reindexKept f xs = reindex f xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => exact congrArg (Pack.cons x) ih

/-- Compiled code runs `reindex` as `reindexKept`. -/
@[csimp] theorem reindex_eq_reindexKept : @reindex = @reindexKept := by
  funext ι F κ f ks xs
  exact (reindexKept_eq f xs).symm

/-- Split a pack at a statically known boundary of its index list. -/
def split : {ss₁ ss₂ : List ι} → Pack F (ss₁ ++ ss₂) → Pack F ss₁ × Pack F ss₂
  | [], _, xs => (.nil, xs)
  | _ :: ss₁, ss₂, .cons x xs =>
      let (xsLeft, xsRight) := split (ss₁ := ss₁) (ss₂ := ss₂) xs
      (.cons x xsLeft, xsRight)

/-- Splitting a concatenated pair of packs recovers both inputs. -/
@[simp] theorem split_append {ss₁ ss₂ : List ι} (xs : Pack F ss₁) (ys : Pack F ss₂) :
    split (append xs ys) = (xs, ys) := by
  induction ss₁ with
  | nil => cases xs; rfl
  | cons _ ss₁ ih =>
      cases xs with
      | cons x xs =>
          simp only [append, split]
          rw [ih xs]

/-- Splitting commutes with an index-preserving map on each side of the boundary. -/
@[simp] theorem split_map {ss₁ ss₂ : List ι} (f : ∀ {s : ι}, F s → G s)
    (xs : Pack F (ss₁ ++ ss₂)) :
    split (xs.map f) = ((split xs).1.map f, (split xs).2.map f) := by
  induction ss₁ with
  | nil => rfl
  | cons s ss ih =>
    cases xs with
    | cons x xs => simp only [map, split, ih xs]

/-- Reading the first entry commutes with an index-preserving map. -/
@[simp] theorem head_map {s : ι} {ss : List ι} (f : ∀ {t : ι}, F t → G t)
    (xs : Pack F (s :: ss)) :
    (xs.map f).head = f xs.head := by
  cases xs
  rfl

/-- Append one entry at the end of a pack. -/
def snoc {τ : ι} : {ss : List ι} → Pack F ss → F τ → Pack F (ss ++ [τ])
  | [], .nil, x => .cons x .nil
  | _ :: ss, .cons x xs, last => .cons x (snoc (ss := ss) xs last)

/-- Separate a nonempty pack into its prefix and final entry. -/
def unsnoc {τ : ι} : {ss : List ι} → Pack F (ss ++ [τ]) → Pack F ss × F τ
  | [], .cons x .nil => (.nil, x)
  | _ :: ss, .cons x xs =>
      let (init, last) := unsnoc (ss := ss) xs
      (.cons x init, last)

/-- Appending one entry with `snoc` is appending the one-entry pack. -/
theorem snoc_eq_append {τ : ι} {ss : List ι} (xs : Pack F ss) (x : F τ) :
    xs.snoc x = xs.append (.cons x .nil) := by
  induction xs with
  | nil => rfl
  | cons y ys ih => simp only [snoc, append, ih]

/-- `snoc` with the index list of the result computed once: `appendKept` of the one-entry pack. -/
@[no_expose] def snocFast {τ : ι} {ss : List ι} (xs : Pack F ss) (last : F τ) :
    Pack F (ss ++ [τ]) :=
  appendKept xs (.cons last .nil)

/-- Compiled code runs `snoc` as `snocFast`. -/
@[csimp] theorem snoc_eq_snocFast : @snoc = @snocFast := by
  funext ι F τ ss xs last
  exact (snoc_eq_append xs last).trans (appendKept_eq xs _).symm

/-- Transport a pack along an equality of index lists. -/
def cast {ss₁ ss₂ : List ι} (h : ss₁ = ss₂) (xs : Pack F ss₁) : Pack F ss₂ :=
  Eq.mp (congrArg (Pack F) h) xs

/-- Casting along `rfl` does nothing. -/
@[simp] theorem cast_rfl {ss : List ι} (xs : Pack F ss) :
    cast rfl xs = xs := by
  rfl

/-- Two successive casts collapse into one along the composed equality. -/
@[simp] theorem cast_cast {ss₁ ss₂ ss₃ : List ι} (h₁ : ss₁ = ss₂) (h₂ : ss₂ = ss₃)
    (xs : Pack F ss₁) :
    cast h₂ (cast h₁ xs) = cast (h₁.trans h₂) xs := by
  cases h₁
  cases h₂
  rfl

/-- A cast of a `cons` keeps its head and casts its tail. -/
theorem cast_cons {s : ι} {ss₁ ss₂ : List ι} (h : s :: ss₁ = s :: ss₂) (h' : ss₁ = ss₂)
    (x : F s) (xs : Pack F ss₁) :
    cast h (.cons x xs) = .cons x (cast h' xs) := by
  cases h'
  rfl

/-- A cast followed by its inverse is the identity. -/
theorem cast_symm {ss₁ ss₂ : List ι} (h : ss₁ = ss₂) (xs : Pack F ss₁) :
    cast h.symm (cast h xs) = xs := by
  cases h
  rfl

/-- Appending packs is associative, up to the cast along `List.append_assoc`. -/
theorem append_assoc {ss ts us : List ι} (xs : Pack F ss) (ys : Pack F ts) (zs : Pack F us) :
    cast (List.append_assoc ss ts us) ((xs.append ys).append zs) = xs.append (ys.append zs) := by
  induction ss with
  | nil => cases xs; rfl
  | cons s ss ih =>
    cases xs with
    | cons x xs =>
      change cast (congrArg (List.cons s) (List.append_assoc ss ts us))
        (.cons x ((xs.append ys).append zs)) = .cons x (xs.append (ys.append zs))
      rw [cast_cons _ (List.append_assoc ss ts us), ih xs]

/-- Appending the two halves of a split pack gives the pack back. -/
@[simp] theorem append_split {ps qs : List ι} (xs : Pack F (ps ++ qs)) :
    (split xs).1.append (split xs).2 = xs := by
  induction ps with
  | nil => rfl
  | cons s ps ih =>
    cases xs with
    | cons x xs =>
      simpa only [split, append] using congrArg (Pack.cons x) (ih xs)

/-- A pack cast along an equality of index lists equals any pack heterogeneously equal to it. -/
theorem cast_eq_of_heq {ss ts : List ι} (h : ss = ts) {xs : Pack F ss} {ys : Pack F ts}
    (hxy : HEq xs ys) : cast h xs = ys := by
  cases h
  exact eq_of_heq hxy

/-- Appending heterogeneously equal packs gives heterogeneously equal packs. -/
theorem append_heq {ss ts us vs : List ι} (h : ss = us) (h' : ts = vs) {xs : Pack F ss}
    {ys : Pack F ts} {xs' : Pack F us} {ys' : Pack F vs} (hx : HEq xs xs') (hy : HEq ys ys') :
    HEq (xs.append ys) (xs'.append ys') := by
  cases h
  cases h'
  cases eq_of_heq hx
  cases eq_of_heq hy
  rfl

/-- Appending packs is associative up to heterogeneous equality. -/
theorem append_assoc_heq {ss ts us : List ι} (xs : Pack F ss) (ys : Pack F ts)
    (zs : Pack F us) :
    HEq ((xs.append ys).append zs) (xs.append (ys.append zs)) :=
  (cast_heq _ _).symm.trans (heq_of_eq (append_assoc xs ys zs))

/-- Appending the empty pack gives a pack heterogeneously equal to the original. -/
theorem append_nil_heq {ps : List ι} (xs : Pack F ps) :
    HEq (xs.append (.nil : Pack F [])) xs := by
  induction ps with
  | nil => cases xs; rfl
  | cons s ps ih =>
    cases xs with
    | cons x xs =>
      exact (append_heq (ss := [s]) (us := [s]) rfl (List.append_nil ps)
        (HEq.rfl : HEq (Pack.cons x .nil : Pack F [s]) (.cons x .nil))
        (ih xs)).trans HEq.rfl

/-- `unsnoc` recovers the two arguments supplied to `snoc`. -/
@[simp] theorem unsnoc_snoc {ss : List ι} {τ : ι} (xs : Pack F ss) (x : F τ) :
    unsnoc (snoc xs x) = (xs, x) := by
  induction ss with
  | nil =>
      cases xs
      simp [snoc, unsnoc]
  | cons _ ss ih =>
      cases xs with
      | cons head tail => simp [snoc, unsnoc, ih]

/-- Appending the final entry returned by `unsnoc` to its prefix gives the pack back. -/
@[simp] theorem snoc_unsnoc {ss : List ι} {τ : ι} (xs : Pack F (ss ++ [τ])) :
    snoc (unsnoc xs).1 (unsnoc xs).2 = xs := by
  induction ss with
  | nil =>
      cases xs with
      | cons x xs => cases xs; simp [snoc, unsnoc]
  | cons _ ss ih =>
      cases xs with
      | cons head tail => simp [snoc, unsnoc, ih]

/-- The entries of a pack over a constant family, in order. -/
def toArray {β : Type} : {ss : List ι} → Pack (fun _ => β) ss → Array β
  | [], .nil => #[]
  | _ :: _, .cons x xs => #[x] ++ toArray xs

/-- Push the image under `f` of every entry of a pack onto `acc`, from the head of the pack on. -/
def pushOnto {β : Type} (f : ∀ {s : ι}, F s → β) : {ss : List ι} → Pack F ss → Array β → Array β
  | [], .nil, acc => acc
  | _ :: _, .cons x xs, acc => pushOnto f xs (acc.push (f x))

/-- `toArray` in one pass of pushes, where `toArray` copies the entries after each one again. -/
def toArrayFast {β : Type} {ss : List ι} (xs : Pack (fun _ => β) ss) : Array β :=
  xs.pushOnto (fun x => x) #[]

/-- Pushing the images of the entries of a pack onto `acc` appends their array to it. -/
theorem pushOnto_eq {β : Type} (f : ∀ {s : ι}, F s → β) {ss : List ι} (xs : Pack F ss)
    (acc : Array β) :
    xs.pushOnto f acc = acc ++ (xs.map (G := fun _ => β) f).toArray := by
  induction xs generalizing acc with
  | nil => simp [pushOnto, toArray]
  | cons x xs ih => simp [pushOnto, toArray, ih]

/-- Compiled code runs `toArray` as `toArrayFast`. -/
@[csimp] theorem toArray_eq_toArrayFast : @toArray = @toArrayFast := by
  funext ι β ss xs
  simp [toArrayFast, pushOnto_eq]

/-- Listing the entries of a pack gives one array element per index. -/
@[simp] theorem size_toArray {β : Type} {ss : List ι} (xs : Pack (fun _ => β) ss) :
    xs.toArray.size = ss.length := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp [toArray, ih, Nat.add_comm]

end Pack

end TorchLean
