/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.OfFn
public import TorchLean.Tensor.Rep.Segment

/-!
# Shape-prefix and sequence operations

`Sequence.mapAccum` threads a state through the indices of `Fin n`, up from `0` or, with
`reverse := true`, down from `n - 1`, and returns a `Tensor Result [n]` in index order, so the
traversal records its length in the result type.
`Tensor.mapEach` applies a function at every index of an arbitrary leading shape to the blocks of a
family of tensors; `Tensor.mapLeading` and `Tensor.zipEach` are its cases for one and two tensors.

The slice of a tensor of shape `batch ++ s` at a coordinate of `batch` is a tensor of shape `s`
(`Tensor.batchSlice`). A map defined by recursion on a batch prefix that acts on the outer slices
separately, as the batched attention products do, equals at each coordinate the map without batch
applied to the slices at that coordinate's batch index (`Tensor.batchwise_apply`).
`Tensor.mapEach_apply` is an instance, with the cases `Tensor.mapLeading_apply` and
`Tensor.zipEach_apply` for one and two tensors. `Tensor.mapEach_eq_reshape` flattens the leading
shape into one batch axis, and `Tensor.mapLeading_eq_reshape` is its case for one tensor. Compiled
code runs `mapEach` over that one axis (`Tensor.mapEachFast`, by the `@[csimp]` theorem
`Tensor.mapEach_eq_mapEachFast`). The theorem comes right after `mapEach`, before `mapLeading` and
`zipEach`, so their compiled code and that of every other caller runs `mapEachFast`.
-/

@[expose] public section

universe u v w x


namespace TorchLean

namespace Sequence

/-- Forward loop of `mapAccum`: visit `i, ..., n - 1` and append each result. -/
def mapAccumLoop {State : Type u} {Result : Type v} (n : Nat)
    (step : (i : Fin n) → State → State × Result) :
    (i : Nat) → i ≤ n → State → (acc : Array Result) → acc.size = i →
      State × { results : Array Result // results.size = n }
  | i, hi, state, acc, hSize =>
      if hLt : i < n then
        let (next, result) := step ⟨i, hLt⟩ state
        mapAccumLoop n step (i + 1) hLt next (acc.push result) (by rw [Array.size_push, hSize])
      else
        (state, ⟨acc, by grind⟩)
  termination_by i => n - i


/--
Traverse the indices of `Fin n`, threading a state and collecting one result per index: `0, ...,
n - 1`, or with `reverse := true` `n - 1, ..., 0`, the way reverse-mode passes through a
fixed-length sequence, such as backpropagation through time, thread their state. The results come
back in index order either way.

The result type `Tensor Result [n]` records that the traversal produced `n` values, and the
indexed step suits a source that is already a function `Fin n → α`. Results go into one array that
is packed into the tensor once, so the traversal is linear in `n`. The reverse traversal is the
forward loop over `Fin.rev`, its array read back to front.
-/
def mapAccum {State : Type u} {Result : Type v} [Storage Result]
    (n : Nat) (state : State) (step : (i : Fin n) → State → State × Result)
    (reverse : Bool := false) : State × Tensor Result [n] :=
  bif reverse then
    let (initial, results) :=
      mapAccumLoop n (fun i => step i.rev) 0 (Nat.zero_le n) state #[] rfl
    (initial, Tensor.ofFn fun i =>
      results.val[i.rev.val]'(by rw [results.property]; exact i.rev.isLt))
  else
    let (final, results) := mapAccumLoop n step 0 (Nat.zero_le n) state #[] rfl
    (final, Tensor.ofFn fun i => results.val[i.val]'(by rw [results.property]; exact i.isLt))

end Sequence

end TorchLean

namespace TorchLean.Tensor

/-- `f` applied at every index of a shared leading shape to the blocks of a family of tensors
whose block shapes depend on the member, the traversal behind `mapLeading` (one tensor) and
`zipEach` (two). The result's element type is independent of the inputs'. -/
def mapEach {ι : Type} {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {shapes : ι → Shape} {outShape : Shape}
    (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) : Tensor β (leading ++ outShape) :=
  match leading with
  | .scalar => f xs
  | .dim _ rest => Tensor.stackLeading fun j => mapEach rest f fun i => Tensor.unstack (xs i) j

section Slices

variable {α : Type u} [TorchLean.Storage α]

open TorchLean.Shape

/-- The slice of `tensor` at the batch coordinate `b`. -/
def batchSlice {batch s : Shape} (tensor : Tensor α (batch ++ s)) (b : batch.Coord) :
    Tensor α s :=
  Tensor.ofCoordFn fun q => tensor ((Coord.appendEquiv batch s).symm (b, q))

/-- Reading a batch slice reads the tensor at the batch coordinate followed by the coordinate. -/
theorem batchSlice_apply {batch s : Shape} (tensor : Tensor α (batch ++ s)) (b : batch.Coord)
    (q : s.Coord) :
    tensor.batchSlice b q = tensor ((Coord.appendEquiv batch s).symm (b, q)) :=
  Tensor.get_ofCoordFn _ q

/-- Without batch axes the slice is the tensor. -/
theorem batchSlice_unit {s : Shape} (tensor : Tensor α s) (b : Shape.Coord []) :
    tensor.batchSlice b = tensor :=
  Tensor.ext fun q => Tensor.get_ofCoordFn _ q

/-- The slice at `(i, b)` is the slice at `b` of the outer slice `i`. -/
theorem batchSlice_mk {n : Nat} {batch s : Shape}
    (tensor : Tensor α ((Shape.dim n batch) ++ s)) (i : Fin n) (b : batch.Coord) :
    tensor.batchSlice (i, b) = (tensor.unstack i).batchSlice b :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, batchSlice_apply, Tensor.unstack_apply]
    rfl

/-- A map of tensors with a shared batch prefix that acts separately on the slices of the
outermost batch axis equals, at each coordinate, the map without batch applied to the slices at
that coordinate's batch index. -/
theorem batchwise_apply {ι : Type} {β : Type v} [Storage β] {shapes : ι → Shape} {t : Shape}
    (map : ∀ {batch : Shape}, ((i : ι) → Tensor α (batch ++ (shapes i))) →
      Tensor β (batch ++ t))
    (outer : ∀ {n : Nat} {batch : Shape}
      (inputs : (i : ι) → Tensor α ((Shape.dim n batch) ++ (shapes i))),
      map inputs = Tensor.stackLeading fun j => map fun i => (inputs i).unstack j)
    {batch : Shape} (inputs : (i : ι) → Tensor α (batch ++ (shapes i)))
    (c : (batch ++ t).Coord) :
    map inputs c =
      let split := Coord.appendEquiv batch t
        c
      map (batch := .scalar) (fun i => (inputs i).batchSlice split.1) split.2 := by
  induction batch with
  | scalar =>
      have h : (fun i => (inputs i).batchSlice PUnit.unit) = inputs :=
        funext fun i => Tensor.ext fun q => Tensor.get_ofCoordFn _ q
      exact congrArg (fun inputs => map (batch := .scalar) inputs c) h.symm
  | dim n batch ih =>
      rw [outer, Tensor.stackLeading_apply, ih]
      exact congrArg (fun inputs => map (batch := .scalar) inputs _)
        (funext fun i => (batchSlice_mk (inputs i) c.1 _).symm)

/-- Reading `mapEach` reads the map on the slices of the family at the leading part of the
coordinate. -/
theorem mapEach_apply {ι : Type} {β : Type v} [Storage β] (leading : Shape) {shapes : ι → Shape}
    {outShape : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) (c : (leading ++ outShape).Coord) :
    mapEach leading f xs c =
      let split := Coord.appendEquiv leading outShape
        c
      f (fun i => (xs i).batchSlice split.1) split.2 :=
  batchwise_apply (fun {batch} inputs => mapEach batch f inputs) (fun _ => rfl) xs c

/-- Mapping over the leading shape `L` is mapping over one batch axis of `L.size` slices, between
the row-major views of the inputs and of the result, for any map `f` and any family. -/
theorem mapEach_eq_reshape {ι : Type} {β : Type v} [Storage β] (L : Shape) {shapes : ι → Shape}
    {t : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β t)
    (xs : (i : ι) → Tensor α (L ++ shapes i))
    (h₁ : ∀ i, (L ++ shapes i).size = Shape.size (L.size :: shapes i))
    (h₂ : Shape.size (L.size :: t) = (L ++ t).size) :
    mapEach L f xs = reshape (mapEach [L.size] f fun i => reshape (xs i) _ (h₁ i)) _ h₂ := by
  apply Tensor.ext
  intro c
  obtain ⟨⟨b, d⟩, hc⟩ := (Coord.appendEquiv L t).symm.surjective
    c
  have hc' : c = ((Coord.appendEquiv L t).symm (b, d)) := by rw [hc]
  subst hc'
  let b₀ : Shape.Coord [L.size] := Coord.unlinearize ⟨(Coord.linearize b).val,
    by
      rw [Shape.size_vector]
      exact (Coord.linearize b).isLt⟩
  have hb₀ : (Coord.linearize b₀).val = (Coord.linearize b).val := by
    show (Coord.linearize (Coord.unlinearize _)).val = _
    rw [Coord.linearize_unlinearize]
  have hout : Coord.unlinearize (Fin.cast h₂.symm (Coord.linearize
      ((Coord.appendEquiv L t).symm (b, d)))) =
      ((Coord.appendEquiv [L.size] t).symm (b₀, d)) := by
    apply Coord.linearize_injective
    apply Fin.ext
    simp only [Coord.linearize_unlinearize, Fin.val_cast]
    rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_appendEquiv_symm_val, hb₀]
  rw [reshape_apply, hout, mapEach_apply, mapEach_apply]
  simp only [Equiv.apply_symm_apply]
  have hslice : (fun i => (xs i).batchSlice b) =
      fun i => (reshape (xs i) ([L.size] ++ shapes i) (h₁ i)).batchSlice b₀ := by
    funext i
    apply Tensor.ext
    intro q
    rw [batchSlice_apply, batchSlice_apply, reshape_apply]
    congr 1
    apply Coord.linearize_injective
    apply Fin.ext
    simp only [Coord.linearize_unlinearize, Fin.val_cast]
    rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_appendEquiv_symm_val, hb₀]
  rw [hslice]

/-- `mapEach` computed over one batch axis of `L.size` slices of the row-major views
(`mapEach_eq_reshape`): every block is one contiguous copy out of its input, where the recursion
of `mapEach` over a leading shape of rank two or more copies the whole outer slice again for every
inner index. -/
def mapEachFast {ι : Type} {α : Type u} [Storage α] {β : Type v} [Storage β] (leading : Shape)
    {shapes : ι → Shape}
    {outShape : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) : Tensor β (leading ++ outShape) :=
  match leading with
  | .scalar => f xs
  | .dim n rest => reshape (Tensor.stackLeading fun j : Fin (Shape.size (.dim n rest)) =>
      f fun i => Tensor.unstack (reshape (xs i) (Shape.size (.dim n rest) :: shapes i)
        (Shape.size_append _ _)) j) _
      (Shape.size_append _ _).symm

/-- Compiled code runs `mapEachFast` in place of `mapEach`. -/
@[csimp] theorem mapEach_eq_mapEachFast : @mapEach = @mapEachFast := by
  funext ι α _ β _ leading shapes outShape f xs
  cases leading with
  | scalar => rfl
  | dim n rest =>
      exact mapEach_eq_reshape (.dim n rest) f xs (fun _ => Shape.size_append _ _)
        (Shape.size_append _ _).symm

end Slices

/--
Apply a function independently at every index of a leading shape.

Example:
```lean
-- A per-sample function applied along the leading axis: `[5, 3]` in, `[5, 1]` out, with no
-- loop over the batch.
def firstFeature (batch : Tensor Float [5, 3]) : Tensor Float [5, 1] :=
  Tensor.mapLeading [5] (fun row => Tensor.narrow row ⟨0, by decide⟩ 0 1) batch
```
-/
def mapLeading {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {inShape outShape : Shape}
    (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (leading ++ inShape)) : Tensor β (leading ++ outShape) :=
  mapEach (ι := Unit) leading (fun xs => f (xs ())) fun _ => x

/-- Apply `f` to the two blocks at every index of a shared leading shape, the two-argument
`mapLeading`. -/
def zipEach {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    (leading : Shape) {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (leading ++ leftShape))
    (right : Tensor α (leading ++ rightShape)) : Tensor β (leading ++ outShape) :=
  mapEach (ι := Bool) (shapes := fun b => cond b leftShape rightShape) leading
    (fun xs => f (xs true) (xs false)) fun b => match b with | true => left | false => right

/-- `mapLeading` on a scalar leading shape is the function itself. -/
theorem mapLeading_scalar {α : Type u} [TorchLean.Storage α] {β : Type v}
    [TorchLean.Storage β] {inShape outShape : Shape} (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (Shape.scalar ++ inShape)) : mapLeading .scalar f x = f x :=
  rfl

/-- `mapLeading` over a leading axis stacks `mapLeading` over the rest on its slices. -/
theorem mapLeading_dim {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    {n : Nat} (rest : Shape) {inShape outShape : Shape} (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (Shape.dim n rest ++ inShape)) :
    mapLeading (.dim n rest) f x =
      Tensor.stackLeading fun i => mapLeading rest f (Tensor.unstack x i) :=
  rfl

/-- `zipEach` on a scalar leading shape is the function itself. -/
theorem zipEach_scalar {α : Type u} [TorchLean.Storage α] {β : Type v}
    [TorchLean.Storage β] {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (Shape.scalar ++ leftShape)) (right : Tensor α (Shape.scalar ++ rightShape)) :
    zipEach .scalar outShape f left right = f left right :=
  rfl

/-- `zipEach` over a leading axis stacks `zipEach` over the rest on the slices of both. -/
theorem zipEach_dim {α : Type u} [TorchLean.Storage α] {β : Type v} [TorchLean.Storage β]
    {n : Nat} (rest : Shape) {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (Shape.dim n rest ++ leftShape))
    (right : Tensor α (Shape.dim n rest ++ rightShape)) :
    zipEach (.dim n rest) outShape f left right =
      Tensor.stackLeading fun i =>
        zipEach rest outShape f (Tensor.unstack left i) (Tensor.unstack right i) := by
  unfold zipEach
  rw [mapEach]
  congr 1
  funext j
  congr 1
  funext b
  cases b <;> rfl

section Slices

variable {α : Type u} [TorchLean.Storage α]

open TorchLean.Shape

/-- Reading `mapLeading` reads the map on the slice at the leading part of the coordinate. -/
theorem mapLeading_apply {β : Type v} [Storage β] (leading : Shape) {inShape outShape : Shape}
    (f : Tensor α inShape → Tensor β outShape) (x : Tensor α (leading ++ inShape))
    (c : (leading ++ outShape).Coord) :
    mapLeading leading f x c =
      let split := Coord.appendEquiv leading outShape
        c
      f (x.batchSlice split.1) split.2 :=
  mapEach_apply (ι := Unit) (shapes := fun _ => inShape) leading (fun xs => f (xs ()))
    (fun _ => x) c

/-- Reading `zipEach` reads the map on the slices of both operands at the leading part of the
coordinate. -/
theorem zipEach_apply {β : Type v} [Storage β] (leading : Shape) {leftShape rightShape : Shape}
    (outShape : Shape) (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (leading ++ leftShape)) (right : Tensor α (leading ++ rightShape))
    (c : (leading ++ outShape).Coord) :
    zipEach leading outShape f left right c =
      let split := Coord.appendEquiv leading outShape
        c
      f (left.batchSlice split.1) (right.batchSlice split.1) split.2 :=
  mapEach_apply (ι := Bool) (shapes := fun b => cond b leftShape rightShape) leading
    (fun xs => f (xs true) (xs false)) (fun b => match b with | true => left | false => right) c

/-- Mapping over the leading shape `L` is mapping over one batch axis of `L.size` slices, between
the row-major views of the input and of the result, for any map `f`. -/
theorem mapLeading_eq_reshape {β : Type v} [Storage β] (L : Shape) {s t : Shape}
    (f : Tensor α s → Tensor β t)
    (x : Tensor α (L ++ s)) (h₁ : (L ++ s).size = Shape.size (L.size :: s))
    (h₂ : Shape.size (L.size :: t) = (L ++ t).size) :
    mapLeading L f x = reshape (mapLeading [L.size] f (reshape x _ h₁)) _ h₂ :=
  mapEach_eq_reshape (ι := Unit) (shapes := fun _ => s) L (fun xs => f (xs ())) (fun _ => x)
    (fun _ => h₁) h₂

end Slices

end TorchLean.Tensor
