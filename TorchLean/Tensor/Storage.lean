/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Batteries.Data.Fin.Fold
public import Batteries.Data.Float.Lemmas.Basic
public import Mathlib.Data.List.FinRange
public import Mathlib.Data.List.OfFn -- shake: keep
import all Init.Data.FloatArray.Basic
import TorchLean.Tensor.Trust

/-!
# Physical Tensor Storage

`Storage α` selects the physical buffer used by tensors with scalar type `α`. Arbitrary scalar
types keep ordinary `Array α` storage, `Float` uses Lean's unboxed `FloatArray` runtime
representation, `UInt8` uses `ByteArray` and `Float32` uses `Float32Array`, defined here: the bytes
of the values, four each.

The `toArray` laws are the proof boundary: proofs reason about an ordinary array observation,
while compiled code calls the specialized buffer operations. The `Float` instance stores core's
`FloatArray` operations and proves its laws from core's definitions, which the private
`import all Init.Data.FloatArray.Basic` makes visible in this module. Selected pointwise, slice and
transpose operations also have proof-visible Lean definitions with native compiled replacements.
The Lean theorems describe those definitions, and agreement of the external C bodies with them is
a native runtime boundary documented in `docs/TRUST_BOUNDARIES.md`.
-/

@[expose] public section

namespace TorchLean

universe u

/--
Run the tail-recursive loop behind `finFoldl` from `index` up to `bound`.

`hBound` and the callback's index proof are erased, so the compiled loop carries only the
accumulator and the unboxed bound and counter.
-/
@[specialize] def Native.finFoldlLoop
    {α : Type u} (length : Nat)
    (step : α → (index : USize) → index.toNat < length → α)
    (bound : USize) (hBound : bound.toNat = length)
    (index : USize) (value : α) : α :=
  if hIndex : index < bound then
    finFoldlLoop length step bound hBound (index + 1)
      (step value index (by
        have hIndexNat := USize.lt_iff_toNat_lt.mp hIndex
        lia))
  else
    value
termination_by length - index.toNat
decreasing_by
  have hNextFits : index.toNat + 1 < USize.size := by
    have hBoundFits := USize.toNat_lt_size bound
    lia
  simp only [USize.toNat_add, USize.toNat_one,
    Nat.mod_eq_of_lt hNextFits]
  lia

/--
Fold over `Fin length` with a platform-native loop counter.

The caller supplies a native bound together with an erased proof that it
represents the semantic length.
-/
@[inline] def Native.finFoldl
    {α : Type u} (length : Nat) (bound : USize)
    (hBound : bound.toNat = length)
    (step : α → (index : USize) → index.toNat < length → α)
    (initial : α) : α :=
  finFoldlLoop length step bound hBound 0 initial

/--
The loop started at an `index` with `index.toNat ≤ length` folds the suffix of
`List.finRange length` that begins at position `index.toNat`.
-/
private theorem Native.finFoldl_loop_eq_finRange
    {α : Type u} (length : Nat)
    (step : α → (index : USize) → index.toNat < length → α)
    (bound : USize) (hBound : bound.toNat = length)
    (index : USize) (value : α)
    (hIndex : index.toNat ≤ length) :
    finFoldlLoop length step bound hBound index value =
      ((List.finRange length).drop index.toNat).foldl
        (fun total coordinate =>
          step total
            (USize.ofNatLT coordinate.val
              (Nat.lt_trans coordinate.isLt (by
                rw [← hBound]
                exact USize.toNat_lt_size bound)))
            (by simp))
        value := by
  refine finFoldlLoop.induct length step bound hBound
    (motive := fun index value =>
      ∀ hIndex : index.toNat ≤ length,
        finFoldlLoop length step bound hBound index value =
          ((List.finRange length).drop index.toNat).foldl
            (fun total coordinate =>
              step total
                (USize.ofNatLT coordinate.val
                  (Nat.lt_trans coordinate.isLt (by
                    rw [← hBound]
                    exact USize.toNat_lt_size bound)))
                (by simp))
            value)
    ?_ ?_ index value hIndex
  · intro index value hIndexLt inductionHypothesis hIndexLe
    rw [finFoldlLoop.eq_1, dite_eq_left hIndexLt]
    have hIndexNat : index.toNat < length := by
      have := USize.lt_iff_toNat_lt.mp hIndexLt
      lia
    have hLengthFits : length < USize.size := by
      rw [← hBound]
      exact USize.toNat_lt_size bound
    have hNextFits : index.toNat + 1 < USize.size := by
      lia
    have hNextNat : (index + 1).toNat = index.toNat + 1 := by
      simp [USize.toNat_add, Nat.mod_eq_of_lt hNextFits]
    rw [inductionHypothesis (by lia)]
    conv_rhs =>
      rw [List.drop_eq_getElem_cons (by simpa using hIndexNat)]
    simp only [List.foldl_cons, List.getElem_finRange]
    rw [hNextNat]
    congr 1
  · intro index value hIndexNotLt hIndexLe
    rw [finFoldlLoop.eq_1, dite_eq_right hIndexNotLt]
    have hIndexNatNotLt : ¬index.toNat < length := by
      intro hIndexNat
      apply hIndexNotLt
      apply USize.lt_iff_toNat_lt.mpr
      lia
    have hIndexEq : index.toNat = length := by lia
    have hDrop : (List.finRange length).drop length = [] :=
      List.drop_eq_nil_iff.mpr (by simp)
    simp only [hIndexEq, hDrop, List.foldl_nil]

/--
`finFoldl` with the callback `step value ⟨index.toNat, hIndex⟩` equals `Fin.foldl`.

Generated kernels run with an unboxed counter, and proofs reason about the standard finite
enumeration.
-/
theorem Native.finFoldl_eq_fin_foldl
    {α : Type u} (length : Nat) (bound : USize)
    (hBound : bound.toNat = length)
    (step : α → Fin length → α) (initial : α) :
    finFoldl length bound hBound
        (fun value index hIndex =>
          step value ⟨index.toNat, hIndex⟩)
        initial =
      Fin.foldl length step initial := by
  change finFoldlLoop length
    (fun value index hIndex =>
      step value ⟨index.toNat, hIndex⟩)
    bound hBound 0 initial = _
  calc
    _ = (List.finRange length).foldl step initial := by
      simpa using finFoldl_loop_eq_finRange length
        (fun value index hIndex =>
          step value ⟨index.toNat, hIndex⟩)
        bound hBound (0 : USize) initial (by simp)
    _ = _ := (Fin.foldl_eq_foldl_finRange _ _).symm

/--
A native callback computes the semantic finite fold when it agrees with the
semantic callback at every represented index.
-/
theorem Native.finFoldl_eq_fin_foldl_of_eq
    {α : Type u} (length : Nat) (bound : USize)
    (hBound : bound.toNat = length)
    (nativeStep : α → (index : USize) → index.toNat < length → α)
    (step : α → Fin length → α) (initial : α)
    (hStep :
      ∀ value index hIndex,
        nativeStep value index hIndex =
          step value ⟨index.toNat, hIndex⟩) :
    finFoldl length bound hBound nativeStep initial =
      Fin.foldl length step initial := by
  rw [show nativeStep =
      (fun value index hIndex =>
        step value ⟨index.toNat, hIndex⟩) by
    funext value index hIndex
    exact hStep value index hIndex]
  exact finFoldl_eq_fin_foldl length bound hBound step initial

/-- The quotient/remainder transpose address is inside the source rectangle. -/
theorem Native.transpose2DIndexValue_lt
    (rows columns index : Nat) (hIndex : index < columns * rows) :
    index / rows + columns * (index % rows) < rows * columns := by
  have hRows : 0 < rows := Nat.pos_of_ne_zero fun hZero => by simp [hZero] at hIndex
  have hQuotient : index / rows < columns :=
    Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hIndex)
  have hRemainder : index % rows + 1 ≤ rows := Nat.mod_lt index hRows
  calc index / rows + columns * (index % rows)
      < columns + columns * (index % rows) := Nat.add_lt_add_right hQuotient _
    _ = columns * (index % rows + 1) := by rw [Nat.mul_succ, Nat.add_comm]
    _ ≤ columns * rows := Nat.mul_le_mul_left columns hRemainder
    _ = rows * columns := Nat.mul_comm columns rows

/--
Transpose a row-major `rows × columns` array into row-major `columns × rows` order.

Compiled code calls the tiled C loop `torchlean_array_transpose2d`, which moves entry pointers.
-/
@[extern "torchlean_array_transpose2d", trusted host]
def Native.arrayBufferTranspose2D
    {α : Type u} (source : Array α) (rows columns : @& Nat)
    (hSize : source.size = rows * columns) : Array α :=
  Array.ofFn fun outputIndex : Fin (columns * rows) =>
    source[outputIndex.val / rows + columns * (outputIndex.val % rows)]'(by
      rw [hSize]
      exact transpose2DIndexValue_lt rows columns outputIndex.val outputIndex.isLt)

/-- The ordinary-array transpose has exactly the transposed scalar count. -/
theorem Native.arrayBufferTranspose2D_size
    {α : Type u} (source : Array α) (rows columns : Nat)
    (hSize : source.size = rows * columns) :
    (arrayBufferTranspose2D source rows columns hSize).size =
      columns * rows := by
  simp [arrayBufferTranspose2D]

/--
Transpose a packed row-major `rows × columns` buffer into row-major `columns × rows` order.

Compiled code calls the tiled C loop `torchlean_float_array_transpose2d`.
-/
@[extern "torchlean_float_array_transpose2d", trusted host]
def Native.floatBufferTranspose2D
    (source : @& FloatArray) (rows columns : @& Nat)
    (hSize : source.data.size = rows * columns) : FloatArray :=
  ⟨arrayBufferTranspose2D source.data rows columns hSize⟩

/-- The platform-native source index that a row-major transpose reads for one output index. -/
def Native.transpose2DSourceIndex (rows columns : Nat) (hFits : columns * rows < USize.size)
    (index : USize) (hIndex : index.toNat < columns * rows) : USize :=
  USize.ofNatLT (index.toNat / rows + columns * (index.toNat % rows)) (by
    have hValue := Native.transpose2DIndexValue_lt rows columns index.toNat hIndex
    rw [Nat.mul_comm rows columns] at hValue
    exact Nat.lt_trans hValue hFits)

/-- A transpose source index addresses an entry of the `rows × columns` source. -/
theorem Native.transpose2DSourceIndex_lt (rows columns : Nat)
    (hFits : columns * rows < USize.size) (index : USize) (hIndex : index.toNat < columns * rows) :
    (Native.transpose2DSourceIndex rows columns hFits index hIndex).toNat < rows * columns := by
  rw [Native.transpose2DSourceIndex, USize.toNat_ofNatLT]
  exact Native.transpose2DIndexValue_lt rows columns index.toNat hIndex

end TorchLean

namespace TorchLean

universe u

/--
Physical tensor storage for one scalar type.

Generated native kernels call the buffer operations, and proofs observe them through `toArray`.
Evaluating `toArray` may allocate, so optimized code keeps to `Buffer`, `get`, `uget`, `push` and
`appendSlice`.
-/
class Storage (α : Type u) where
  /-- Physical row-major scalar buffer. -/
  Buffer : Type u
  /-- Allocate an empty buffer with room for the requested number of scalars. -/
  emptyWithCapacity : Nat → Buffer
  /-- Append one scalar. -/
  push : Buffer → α → Buffer
  /-- Append a contiguous half-open source interval to an output buffer. -/
  appendSlice : Buffer → Nat → Nat → Buffer → Buffer
  /-- Traverse the physical buffer in row-major order. -/
  foldl : {β : Type u} → (β → α → β) → β → Buffer → β
  /-- Number of scalar entries in the buffer. -/
  size : Buffer → Nat
  /--
  Append one physical entry of a source buffer to an output buffer.

  The result equals `push output (uget source index ...)`, but the scalar never reaches the caller,
  so generic arrays move the existing boxed object and scalar arrays copy the unboxed value.
  -/
  copyAt : (source : Buffer) → (index : USize) →
    index.toNat < size source → Buffer → Buffer
  /--
  Build a buffer by gathering physical entries from one source buffer.

  The storage implementation owns the whole loop, so backend selection happens once per tensor.
  -/
  gather : (source : Buffer) → (length : Nat) → (bound : USize) →
    bound.toNat = length →
    (sourceIndices : (index : USize) → index.toNat < length → USize) →
    (∀ (index : USize) (hIndex : index.toNat < length),
      (sourceIndices index hIndex).toNat < size source) →
    Buffer :=
    fun source length bound hBound sourceIndices hSourceIndices =>
      Native.finFoldl length bound hBound
        (fun output index hIndex =>
          copyAt source (sourceIndices index hIndex)
            (hSourceIndices index hIndex) output)
        (emptyWithCapacity length)
  /-- Gathering is the `finFoldl` loop that appends each selected entry with `copyAt`. -/
  gather_eq_finFoldl (source : Buffer)
      (length : Nat) (bound : USize)
      (hBound : bound.toNat = length)
      (sourceIndices :
        (index : USize) → index.toNat < length → USize)
      (hSourceIndices :
        ∀ (index : USize) (hIndex : index.toNat < length),
          (sourceIndices index hIndex).toNat < size source) :
    gather source length bound hBound sourceIndices hSourceIndices =
      Native.finFoldl length bound hBound
        (fun output index hIndex =>
          copyAt source (sourceIndices index hIndex)
            (hSourceIndices index hIndex) output)
        (emptyWithCapacity length) := by
    intros; rfl
  /--
  Transpose a row-major `rows × columns` buffer into row-major `columns × rows` order.

  The default gathers every output entry from its source position.
  -/
  transpose2D : (source : Buffer) → (rows columns : Nat) → (bound : USize) →
    bound.toNat = columns * rows → size source = rows * columns → Buffer :=
    fun source rows columns bound hBound hSize =>
      gather source (columns * rows) bound hBound
        (Native.transpose2DSourceIndex rows columns
          (hBound ▸ USize.toNat_lt_size bound))
        (fun index hIndex => by
          rw [hSize]
          exact Native.transpose2DSourceIndex_lt rows columns _ index hIndex)
  /-- Read one scalar using a natural-number index. -/
  get : (buffer : Buffer) → (index : Nat) → index < size buffer → α
  /-- Read one scalar using a platform-native index. -/
  uget : (buffer : Buffer) → (index : USize) →
    index.toNat < size buffer → α
  /-- Observe the physical buffer as an ordinary logical array. -/
  toArray : Buffer → Array α
  /-- Construct physical storage from an ordinary array. -/
  ofArray : Array α → Buffer
  /-- Buffer observation preserves size. -/
  toArray_size (buffer : Buffer) :
    (toArray buffer).size = size buffer := by intros; rfl
  /-- Buffer observation preserves natural-number reads. -/
  toArray_get (buffer : Buffer) (index : Nat)
      (hBuffer : index < size buffer)
      (hArray : index < (toArray buffer).size) :
    (toArray buffer)[index]'hArray = get buffer index hBuffer := by intros; rfl
  /-- Buffer observation preserves platform-native reads. -/
  toArray_uget (buffer : Buffer) (index : USize)
      (hBuffer : index.toNat < size buffer)
      (hArray : index.toNat < (toArray buffer).size) :
    (toArray buffer).uget index hArray = uget buffer index hBuffer := by intros; rfl
  /-- An empty physical buffer observes as an empty ordinary array. -/
  toArray_emptyWithCapacity (capacity : Nat) :
    toArray (emptyWithCapacity capacity) = Array.emptyWithCapacity capacity := by intros; rfl
  /-- Appending one scalar commutes with buffer observation. -/
  toArray_push (buffer : Buffer) (value : α) :
    toArray (push buffer value) = (toArray buffer).push value := by intros; rfl
  /-- Copying one physical entry commutes with buffer observation. -/
  toArray_copyAt (source : Buffer) (index : USize)
      (hBuffer : index.toNat < size source) (output : Buffer)
      (hArray : index.toNat < (toArray source).size) :
    toArray (copyAt source index hBuffer output) =
      (toArray output).push ((toArray source).uget index hArray) := by intros; rfl
  /-- Transposing a buffer commutes with buffer observation. -/
  toArray_transpose2D (source : Buffer) (rows columns : Nat) (bound : USize)
      (hBound : bound.toNat = columns * rows) (hSize : size source = rows * columns) :
    toArray (transpose2D source rows columns bound hBound hSize) =
      Native.arrayBufferTranspose2D (toArray source) rows columns
        ((toArray_size source).trans hSize) := by
    intro source rows columns bound hBound hSize
    symm
    exact Storage.arrayBufferTranspose2D_eq_finFoldl _ source rows columns
      bound hBound _ _ _ (by intros; rfl) (by rfl)
  /-- Appending a source interval commutes with buffer observation. -/
  toArray_appendSlice (source : Buffer) (start stop : Nat)
      (output : Buffer) :
    toArray (appendSlice source start stop output) =
      toArray output ++ (toArray source).extract start stop
  /-- Row-major traversal agrees with folding the ordinary array observation. -/
  toArray_foldl {β : Type u} (step : β → α → β)
      (initial : β) (buffer : Buffer) :
    foldl step initial buffer = (toArray buffer).foldl step initial := by intros; rfl
  /-- Converting from an ordinary array is inverse to observation. -/
  toArray_ofArray (values : Array α) :
    toArray (ofArray values) = values := by intros; rfl
  /-- The ordinary array observation uniquely determines physical storage. -/
  toArray_injective : Function.Injective toArray
  /--
  Optional decidable propositional equality on Lean's carrier for checked runtime optimizations.

  It is separate from numerical `BEq`. Lean's floating-point carrier equality distinguishes signed
  zeros and identifies every NaN regardless of sign or payload, and optimizations preserve it.
  Backends without a decision procedure use the uncompressed implementation of operations that
  need one.
  -/
  decEq? : Option (DecidableEq α) := none

namespace Storage

/--
Copy-on-write replacement of one physical scalar.

A custom `Storage` need not implement it: the low-priority `instUpdate` covers every storage, and
packed backends override it to keep their native representation.
-/
class Update (α : Type u) [storage : Storage α] where
  /-- Replace one in-bounds physical entry. -/
  set : (buffer : storage.Buffer) → (index : Nat) →
    index < storage.size buffer → α → storage.Buffer
  /-- Physical replacement agrees with ordinary-array replacement. -/
  toArray_set (buffer : storage.Buffer) (index : Nat)
      (hBuffer : index < storage.size buffer) (value : α) :
    storage.toArray (set buffer index hBuffer value) =
      (storage.toArray buffer).set index value (by
        rw [storage.toArray_size]
        exact hBuffer)

/--
Universal update support, by a round trip through the ordinary array observation.
-/
@[instance_reducible]
instance (priority := low) instUpdate
    (α : Type u) [storage : Storage α] : Update α where
  set buffer index hBuffer value :=
    storage.ofArray <|
      (storage.toArray buffer).set index value (by
        rw [storage.toArray_size]
        exact hBuffer)
  toArray_set := by
    intro buffer index hBuffer value
    rw [storage.toArray_ofArray]

/--
If `uget source index` reads `value`, copying that entry onto `output` equals pushing `value`.

Generated movement kernels reason about `copyAt` through this theorem, while their executable
callbacks never handle the scalar.
-/
theorem copyAt_eq_push_of_uget_eq
    {α : Type u} [storage : Storage α]
    (source : storage.Buffer) (index : USize)
    (hSource : index.toNat < storage.size source)
    (output : storage.Buffer) (value : α)
    (hValue : storage.uget source index hSource = value) :
    storage.copyAt source index hSource output =
      storage.push output value := by
  apply storage.toArray_injective
  have hArray :
      index.toNat < (storage.toArray source).size := by
    rw [storage.toArray_size]
    exact hSource
  rw [storage.toArray_copyAt source index hSource output hArray,
    storage.toArray_push, storage.toArray_uget source index hSource hArray,
    hValue]

/-- A natural-number read is the entry of the ordinary array observation. -/
theorem get_eq_toArray_getElem {α : Type u} [storage : Storage α] (buffer : storage.Buffer)
    (index : Nat) (hIndex : index < storage.size buffer) :
    storage.get buffer index hIndex =
      (storage.toArray buffer)[index]'(by rw [storage.toArray_size]; exact hIndex) :=
  (storage.toArray_get buffer index hIndex _).symm

/-- A platform-native read is the native read of the ordinary array observation. -/
theorem uget_eq_toArray_uget {α : Type u} [storage : Storage α] (buffer : storage.Buffer)
    (index : USize) (hIndex : index.toNat < storage.size buffer) :
    storage.uget buffer index hIndex =
      (storage.toArray buffer).uget index (by rw [storage.toArray_size]; exact hIndex) :=
  (storage.toArray_uget buffer index hIndex _).symm

/-- Copying a physical entry pushes the entry read from the source. -/
theorem copyAt_eq_push_uget {α : Type u} [storage : Storage α] (source : storage.Buffer)
    (index : USize) (hIndex : index.toNat < storage.size source) (output : storage.Buffer) :
    storage.copyAt source index hIndex output =
      storage.push output (storage.uget source index hIndex) :=
  copyAt_eq_push_of_uget_eq source index hIndex output _ rfl

/--
Construct a physical buffer from a finite scalar function: the list of the values, through
`ofArray`. The kernel evaluates it in one step per entry, where a loop of `push` costs a list walk
per entry (`Array.push` reduces through `List.concat`); compiled code runs `ofFnLoop` instead
(`ofFn_eq_ofFnLoop`).
-/
def ofFn {α : Type u} [storage : Storage α] {length : Nat}
    (values : Fin length → α) : storage.Buffer :=
  storage.ofArray (List.ofFn values).toArray

/--
Construct a physical buffer from a finite scalar function by pushing the values in order into a
buffer with room for all of them. Compiled code runs it for `ofFn`.
-/
def ofFnLoop {α : Type u} [storage : Storage α] {length : Nat}
    (values : Fin length → α) : storage.Buffer :=
  Fin.foldl length
    (fun output index => storage.push output (values index))
    (storage.emptyWithCapacity length)

/-- Observing a finite physical-buffer fold commutes with scalar appends. -/
private theorem toArray_fin_foldl_push
    {α : Type u} [storage : Storage α]
    {length : Nat} (values : Fin length → α) (initial : storage.Buffer) :
    storage.toArray
        (Fin.foldl length
          (fun output index => storage.push output (values index))
          initial) =
      Fin.foldl length
        (fun output index => output.push (values index))
        (storage.toArray initial) := by
  induction length with
  | zero => rfl
  | succ length inductionHypothesis =>
      rw [Fin.foldl_succ_last, Fin.foldl_succ_last,
        storage.toArray_push, inductionHypothesis]

/-- Pushing the values of `v` in index order onto a buffer appends `Array.ofFn v` to it. -/
theorem toArray_fin_foldl_push_append {α : Type u} [storage : Storage α] {n : Nat} (v : Fin n → α)
    (init : storage.Buffer) :
    storage.toArray (Fin.foldl n (fun out j => storage.push out (v j)) init) =
      storage.toArray init ++ Array.ofFn v := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Fin.foldl_succ_last, storage.toArray_push, ih, Array.ofFn_succ, Array.append_push]
      rfl

/-- Appending `rows` blocks of `n` values each gives the array of `v (o / n) (o % n)` over the
`rows * n` row-major indices `o`. -/
theorem fin_foldl_append_ofFn {α : Type u} {rows n : Nat} (v : Fin rows → Fin n → α)
    (init : Array α) :
    Fin.foldl rows (fun out r => out ++ Array.ofFn (v r)) init =
      init ++ Array.ofFn fun o : Fin (rows * n) =>
        v ⟨o.val / n, Nat.div_lt_of_lt_mul (by simp [Nat.mul_comm])⟩
          ⟨o.val % n,
            Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by simp [h] at o; exact o.elim0)⟩ := by
  induction rows with
  | zero => simp
  | succ rows ih =>
      rw [Fin.foldl_succ_last, ih, Array.append_assoc]
      congr 1
      apply Array.ext
      · simp [Nat.succ_mul]
      · intro i h₁ h₂
        have hlt : i < (rows + 1) * n := by simpa using h₂
        rw [Array.getElem_ofFn]
        by_cases hi : i < rows * n
        · rw [Array.getElem_append_left (by simpa using hi), Array.getElem_ofFn]
          rfl
        · rw [Array.getElem_append_right (by simpa using hi), Array.getElem_ofFn]
          have hq : i / n = rows := Nat.div_eq_of_lt_le (by omega) hlt
          have hr : i % n = i - rows * n := by
            have := Nat.div_add_mod i n
            rw [hq] at this
            rw [Nat.mul_comm] at this
            omega
          congr 1
          · exact Fin.ext (by simp [hq])
          · exact Fin.ext (by simp [hr])

/-- A fold of `rows` rows of `n` steps is one fold of the `rows * n` steps in row-major order. -/
theorem fin_foldl_mul {β : Type*} {rows n : Nat} (f : β → Fin rows → Fin n → β) (init : β) :
    Fin.foldl rows (fun acc r => Fin.foldl n (fun acc j => f acc r j) acc) init =
      Fin.foldl (rows * n) (fun acc o =>
        f acc ⟨o.val / n, Nat.div_lt_of_lt_mul (o.isLt.trans_eq (Nat.mul_comm _ _))⟩
          ⟨o.val % n, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by
            have := o.isLt
            simp [h] at this)⟩) init := by
  induction rows with
  | zero => simp
  | succ rows ih =>
    rw [Fin.foldl_succ_last, ih]
    have hcast : (rows + 1) * n = rows * n + n := Nat.succ_mul rows n
    have hfold : ∀ {a b : Nat} (e : a = b) (F : β → Fin a → β) (x : β),
        Fin.foldl a F x = Fin.foldl b (fun acc o => F acc (o.cast e.symm)) x := by
      rintro a _ rfl F x; rfl
    rw [hfold hcast, Fin.foldl_add]
    refine congrArg₂ (fun (F : β → Fin n → β) (x : β) => Fin.foldl n F x) ?_ rfl
    funext acc j
    have hn : 0 < n := Nat.zero_lt_of_lt j.isLt
    congr 1
    · exact Fin.ext (by
        simp [Nat.add_comm (rows * n), Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt])
    · exact Fin.ext (by
        simp [Nat.add_comm (rows * n), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt])

/-- Pushing, row by row, the values `v r j` of `rows` rows of `n` values appends the array of
`v (o / n) (o % n)` over the `rows * n` row-major indices `o`. -/
theorem toArray_fin_foldl_rows {α : Type u} [storage : Storage α] {rows n : Nat}
    (v : (r : Fin rows) → Fin n → α) (init : storage.Buffer) :
    storage.toArray (Fin.foldl rows (fun out r =>
        Fin.foldl n (fun out j => storage.push out (v r j)) out) init) =
      storage.toArray init ++ Array.ofFn fun o : Fin (rows * n) =>
        v ⟨o.val / n, Nat.div_lt_of_lt_mul (by simp [Nat.mul_comm])⟩
          ⟨o.val % n,
            Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by simp [h] at o; exact o.elim0)⟩ := by
  rw [fin_foldl_mul fun out r j => storage.push out (v r j), toArray_fin_foldl_push_append]

/-- Pushing finite-indexed values in order constructs `Array.ofFn`. -/
theorem fin_foldl_push_eq_ofFn
    {α : Type u} (length : Nat) (values : Fin length → α) :
    Fin.foldl length
        (fun output index => output.push (values index))
        (Array.emptyWithCapacity length) =
      Array.ofFn values := by
  induction length with
  | zero => simp
  | succ length inductionHypothesis =>
      rw [Fin.foldl_succ_last, Array.ofFn_succ]
      congr 1
      simpa using
        inductionHypothesis (fun index => values index.castSucc)

/--
A native fold whose step appends the transposed source entry observes as the array transpose.
-/
theorem arrayBufferTranspose2D_eq_finFoldl {α Buffer : Type u}
    (toArray : Buffer → Array α) (source : Buffer) (rows columns : Nat) (bound : USize)
    (hBound : bound.toNat = columns * rows) (hSize : (toArray source).size = rows * columns)
    (step : Buffer → (index : USize) → index.toNat < columns * rows → Buffer)
    (initial : Buffer)
    (hStep : ∀ output index hIndex,
      toArray (step output index hIndex) =
        (toArray output).push ((toArray source).uget
          (Native.transpose2DSourceIndex rows columns
            (hBound ▸ USize.toNat_lt_size bound) index hIndex)
          (by
            rw [hSize]
            exact Native.transpose2DSourceIndex_lt rows columns _ index
              hIndex)))
    (hInitial : toArray initial = Array.emptyWithCapacity (columns * rows)) :
    Native.arrayBufferTranspose2D (toArray source) rows columns hSize =
      toArray (Native.finFoldl (columns * rows) bound hBound
        step initial) := by
  have hFits : columns * rows < USize.size := hBound ▸ USize.toNat_lt_size bound
  let entry : Fin (columns * rows) → α := fun index =>
    (toArray source)[index.val / rows + columns * (index.val % rows)]'(by
      rw [hSize]
      exact Native.transpose2DIndexValue_lt rows columns index.val
        index.isLt)
  let semanticStep : Buffer → Fin (columns * rows) → Buffer := fun output index =>
    step output (USize.ofNatLT index.val (Nat.lt_trans index.isLt hFits))
      (by rw [USize.toNat_ofNatLT]; exact index.isLt)
  have hSemanticStep : ∀ output index,
      (toArray output).push (entry index) = toArray (semanticStep output index) := by
    intro output index
    rw [hStep]
    rfl
  rw [Native.finFoldl_eq_fin_foldl_of_eq (columns * rows) bound hBound
      step semanticStep initial (by
        intro output index hIndex
        simp only [semanticStep, USize.ofNatLT_toNat]),
    Fin.foldl_eq_foldl_finRange,
    ← List.foldl_hom toArray (g₁ := semanticStep)
      (g₂ := fun output index => output.push (entry index)) hSemanticStep,
    hInitial, ← Fin.foldl_eq_foldl_finRange, fin_foldl_push_eq_ofFn]
  rfl

/--
Observing finite pushes from any reserved capacity gives the corresponding ordinary function array.
-/
theorem toArray_fin_foldl_push_eq_ofFn
    {α : Type u} [storage : Storage α]
    {length : Nat} (capacity : Nat) (values : Fin length → α) :
    storage.toArray
        (Fin.foldl length
          (fun output index => storage.push output (values index))
          (storage.emptyWithCapacity capacity)) =
      Array.ofFn values := by
  rw [toArray_fin_foldl_push, storage.toArray_emptyWithCapacity,
    Array.emptyWithCapacity_eq]
  simpa only [Array.emptyWithCapacity_eq] using
    fin_foldl_push_eq_ofFn length values

/-- Finite construction observes as the corresponding ordinary array. -/
theorem toArray_ofFn {α : Type u} [storage : Storage α]
    {length : Nat} (values : Fin length → α) :
    storage.toArray (ofFn values) = Array.ofFn values := by
  rw [ofFn, storage.toArray_ofArray, List.toArray_ofFn]

/-- Compiled code builds `ofFn` by the loop of `push`: both observe as `Array.ofFn`. -/
@[csimp] theorem ofFn_eq_ofFnLoop : @ofFn.{u} = @ofFnLoop.{u} := by
  funext α storage length values
  exact storage.toArray_injective
    ((toArray_ofFn values).trans (toArray_fin_foldl_push_eq_ofFn length values).symm)

/-- The entries `start` to `start + count` of `values`, pushed in order into a buffer with room for
them: the part of `ofFnTasks` that one task builds. -/
@[specialize]
def ofFnRange {α : Type u} [storage : Storage α] {length : Nat} (values : Fin length → α)
    (start count : Nat) (h : start + count ≤ length) : storage.Buffer :=
  Fin.foldl count (fun output j => storage.push output (values ⟨start + j.val, by omega⟩))
    (storage.emptyWithCapacity count)

/-- The buffer of `ofFnRange` observes as the matching interval of `Array.ofFn values`. -/
theorem toArray_ofFnRange {α : Type u} [storage : Storage α] {length : Nat}
    (values : Fin length → α) (start count : Nat) (h : start + count ≤ length) :
    storage.toArray (ofFnRange values start count h) =
      (Array.ofFn values).extract start (start + count) := by
  rw [ofFnRange, toArray_fin_foldl_push_eq_ofFn]
  apply Array.ext
  · simp
    omega
  · intro i h1 h2
    simp

/--
Construct the buffer of a finite scalar function by tasks of `grain` entries, which run at once
(`Task.spawn`), each into a buffer of its own (`ofFnRange`); the buffers are then copied in order
into the result. A buffer of at most `grain` entries is one such part, built without a task. The
buffer is that of `ofFn` at every grain (`ofFnTasks_eq_ofFn`). It is
specialized at `values`, so that the tasks run a compiled loop and share no closure whose reference
count they would all write.
-/
@[specialize]
def ofFnTasks {α : Type u} [storage : Storage α] {length : Nat} (grain : Nat)
    (values : Fin length → α) (_hgrain : 0 < grain) : storage.Buffer :=
  if length ≤ grain then ofFnRange values 0 length (by omega)
  else
    let tasks := (List.range ((length + grain - 1) / grain)).map fun c =>
      Task.spawn fun _ =>
        ofFnRange values (min (c * grain) length) (min grain (length - min (c * grain) length))
          (by omega)
    tasks.foldl (fun output task =>
      storage.appendSlice task.get 0 (storage.size task.get) output)
      (storage.emptyWithCapacity length)

/-- The parts of the first `m` tasks, copied in order, observe as the entries before `m * grain`. -/
private theorem toArray_foldl_ofFnRange {α : Type u} [storage : Storage α] {length : Nat}
    (values : Fin length → α) (grain m : Nat) :
    storage.toArray ((List.range m).foldl (fun output c =>
        let part := ofFnRange values (min (c * grain) length)
          (min grain (length - min (c * grain) length)) (by omega)
        storage.appendSlice part 0 (storage.size part) output)
        (storage.emptyWithCapacity length)) =
      (Array.ofFn values).extract 0 (min (m * grain) length) := by
  induction m with
  | zero => simp [storage.toArray_emptyWithCapacity]
  | succ m ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      storage.toArray_appendSlice, ih, ← storage.toArray_size, Array.extract_size,
      toArray_ofFnRange, Array.extract_append_extract, Nat.succ_mul]
    congr 1
    omega

/-- The tasks build the buffer of `ofFn`, at every grain. -/
theorem ofFnTasks_eq_ofFn {α : Type u} [storage : Storage α] {length : Nat} (grain : Nat)
    (values : Fin length → α) (hgrain : 0 < grain) :
    ofFnTasks grain values hgrain = ofFn values := by
  apply storage.toArray_injective
  rw [toArray_ofFn]
  unfold ofFnTasks
  split
  · rw [toArray_ofFnRange, Nat.zero_add]
    exact Array.extract_eq_self_of_le (by simp)
  · rw [List.foldl_map]
    simp only [Task.spawn]
    rw [toArray_foldl_ofFnRange]
    refine Array.extract_eq_self_of_le ?_
    have := Nat.lt_div_mul_add (a := length + grain - 1) hgrain
    simp only [Array.size_ofFn]
    omega

/-- A buffer built by `ofFn` has `length` entries. -/
@[simp] theorem size_ofFn {α : Type u} [storage : Storage α]
    {length : Nat} (values : Fin length → α) :
    storage.size (ofFn values) = length := by
  rw [← storage.toArray_size, toArray_ofFn, Array.size_ofFn]

/-- Reading a buffer built from a finite function returns the indexed value. -/
@[simp] theorem get_ofFn {α : Type u} [storage : Storage α]
    {length : Nat} (values : Fin length → α) (index : Fin length)
    (hIndex : index.val < storage.size (ofFn values)) :
    storage.get (ofFn values) index.val hIndex = values index := by
  have hArray : index.val < (storage.toArray (ofFn values)).size := by
    simpa only [toArray_ofFn, Array.size_ofFn] using index.isLt
  have hGet := storage.toArray_get (ofFn values) index.val hIndex hArray
  simpa only [toArray_ofFn, Array.getElem_ofFn] using hGet.symm

/-- An `Array.ofFn` observation determines the physical buffer size. -/
theorem size_eq_of_toArray_eq_ofFn
    {α : Type u} [storage : Storage α] {length : Nat}
    (buffer : storage.Buffer) (values : Fin length → α)
    (hData : storage.toArray buffer = Array.ofFn values) :
    storage.size buffer = length := by
  rw [← storage.toArray_size, hData, Array.size_ofFn]

/-- Empty physical storage contains no scalar entries. -/
@[simp] theorem size_emptyWithCapacity
    {α : Type u} [storage : Storage α] (capacity : Nat) :
    storage.size (storage.emptyWithCapacity capacity) = 0 := by
  rw [← storage.toArray_size, storage.toArray_emptyWithCapacity]
  rfl

/-- Appending one scalar increases physical storage length by one. -/
@[simp] theorem size_push
    {α : Type u} [storage : Storage α]
    (buffer : storage.Buffer) (value : α) :
    storage.size (storage.push buffer value) = storage.size buffer + 1 := by
  rw [← storage.toArray_size, storage.toArray_push, Array.size_push,
    storage.toArray_size]

/-- Constructing physical storage from an array preserves its length. -/
@[simp] theorem size_ofArray
    {α : Type u} [storage : Storage α] (values : Array α) :
    storage.size (storage.ofArray values) = values.size := by
  rw [← storage.toArray_size, storage.toArray_ofArray]

end Storage

/-- Append one contiguous ordinary-array interval to an output array. -/
@[inline] def Storage.arrayBufferAppendSlice {α : Type u}
    (source : Array α) (start stop : Nat) (output : Array α) : Array α :=
  source.foldl (fun result value => result.push value) output start stop

/-- Ordinary-array slice traversal is extraction followed by append. -/
theorem Storage.arrayBufferAppendSlice_eq_extract {α : Type u}
    (source : Array α) (start stop : Nat) (output : Array α) :
    arrayBufferAppendSlice source start stop output =
      output ++ source.extract start stop := by
  rw [arrayBufferAppendSlice, Array.foldl_eq_foldl_extract]
  change
    (source.extract start stop).foldl
        (fun result value => result.push (id value)) output =
      output ++ source.extract start stop
  rw [Array.foldl_push_eq_append
    (as := source.extract start stop) (bs := output) (f := id) rfl]
  exact congrArg (output ++ ·) (Array.map_id _)

/--
Copy one ordinary-array entry without exposing its scalar at the caller boundary.

Specializing a scalar-valued callback can unbox and immediately rebox values
such as `Float32`. Keeping the transfer inside this polymorphic primitive lets
Lean's runtime retain and move the existing `lean_object*`.
-/
@[inline, specialize] def Storage.copyArrayAt {α : Type u}
    (source : Array α) (index : USize)
    (hIndex : index.toNat < source.size)
    (output : Array α) : Array α :=
  output.push (source.uget index hIndex)

/-- Ordinary polymorphic arrays are the universal tensor-storage fallback. -/
@[inline, instance_reducible]
instance (priority := low) instArrayStorage (α : Type u) :
    Storage α where
  Buffer := Array α
  emptyWithCapacity := Array.emptyWithCapacity
  push := Array.push
  copyAt := Storage.copyArrayAt
  transpose2D := fun source rows columns _ _ hSize =>
    Native.arrayBufferTranspose2D source rows columns hSize
  appendSlice := Storage.arrayBufferAppendSlice
  foldl := fun step initial buffer => buffer.foldl step initial
  size := Array.size
  get := fun buffer index hIndex => buffer[index]'hIndex
  uget := Array.uget
  toArray := id
  ofArray := id
  toArray_appendSlice := Storage.arrayBufferAppendSlice_eq_extract
  toArray_transpose2D := by intros; rfl
  toArray_injective := Function.injective_id

namespace Storage

/--
Append `source.data.extract start stop` to `output` with one `ByteArray.copySlice` call on `start`
and `stop` clamped to `source.size`, as `data_byteBufferAppendSlice` proves for all naturals.

Both bounds are clamped before `ByteArray.copySlice` runs because its native allocator may reserve
the requested length before clipping the source interval.
-/
@[inline] def byteBufferAppendSlice
    (source : ByteArray) (start stop : Nat)
    (output : ByteArray) : ByteArray :=
  let start := min start source.size
  let stop := min stop source.size
  source.copySlice start output output.size (stop - start) false

/--
The data of `byteBufferAppendSlice source start stop output` is
`output.data ++ source.data.extract start stop`, for all naturals `start` and `stop`.
-/
theorem data_byteBufferAppendSlice
    (source : ByteArray) (start stop : Nat) (output : ByteArray) :
    (byteBufferAppendSlice source start stop output).data =
      output.data ++ source.data.extract start stop := by
  simp only [byteBufferAppendSlice, ByteArray.copySlice, ← ByteArray.size_data,
    Array.extract_size]
  rw [Array.extract_eq_empty_of_le ((Nat.min_le_left _ _).trans (Nat.le_add_right _ _)),
    Array.append_empty]
  congr 1
  apply Array.ext
  · simp only [Array.size_extract]
    omega
  · intro k h₁ h₂
    simp only [Array.getElem_extract]
    congr 1
    simp only [Array.size_extract] at h₁ h₂
    omega

universe v

end Storage

namespace ByteArray
universe v

/--
A monadic left fold over a `ByteArray` from `start` to `stop` is the same fold over its `data`
array, in every monad.
-/
theorem foldlM_eq_foldlM_data {β : Type u}
    {m : Type u → Type v} [Monad m]
    {f : β → UInt8 → m β} {init : β} {as : ByteArray} {start stop : Nat} :
    as.foldlM f init start stop = as.data.foldlM f init start stop := by
  have loop (bound : Nat) (h₁ : bound ≤ as.size) (h₂ : bound ≤ as.data.size) (i j : Nat)
      (b : β) :
      ByteArray.foldlM.loop f as bound h₁ i j b = Array.foldlM.loop f as.data bound h₂ i j b := by
    induction i generalizing j b with
    | zero => unfold ByteArray.foldlM.loop Array.foldlM.loop; rfl
    | succ i ih =>
      unfold ByteArray.foldlM.loop Array.foldlM.loop
      by_cases hlt : j < bound
      · simp only [hlt, ↓reduceDIte, ih]
        rfl
      · simp only [hlt, ↓reduceDIte]
  unfold ByteArray.foldlM Array.foldlM
  by_cases hstop : stop ≤ as.size
  · simp only [ByteArray.size_data, hstop, ↓reduceDIte]
    exact loop ..
  · simp only [ByteArray.size_data, hstop, ↓reduceDIte]
    exact loop ..

end ByteArray

namespace FloatArray
universe v

/--
A monadic left fold over a `FloatArray` from `start` to `stop` is the same fold over its `data`
array, in every monad.
-/
theorem foldlM_eq_foldlM_data {β : Type u}
    {m : Type u → Type v} [Monad m]
    {f : β → Float → m β} {init : β} {as : FloatArray} {start stop : Nat} :
    as.foldlM f init start stop = as.data.foldlM f init start stop := by
  have loop (bound : Nat) (h₁ : bound ≤ as.size) (h₂ : bound ≤ as.data.size) (i j : Nat)
      (b : β) :
      FloatArray.foldlM.loop f as bound h₁ i j b = Array.foldlM.loop f as.data bound h₂ i j b := by
    induction i generalizing j b with
    | zero => unfold FloatArray.foldlM.loop Array.foldlM.loop; rfl
    | succ i ih =>
      unfold FloatArray.foldlM.loop Array.foldlM.loop
      by_cases hlt : j < bound
      · simp only [hlt, ↓reduceDIte, ih]
        rfl
      · simp only [hlt, ↓reduceDIte]
  have hsize : as.data.size = as.size := rfl
  unfold FloatArray.foldlM Array.foldlM
  by_cases hstop : stop ≤ as.size
  · simp only [hsize, hstop, ↓reduceDIte]
    exact loop ..
  · simp only [hsize, hstop, ↓reduceDIte]
    exact loop ..

end FloatArray

namespace Storage
universe v

/--
Append the entries of `source` from `start` to `stop`, clamped as by `Array.extract`, to `output`.

Compiled code calls the C bulk copy `torchlean_float_array_append_slice`, whose agreement with
this body is a trust boundary that the private test suite tests for order, aliasing
and big-`Nat` bounds.
-/
@[extern "torchlean_float_array_append_slice", trusted host]
def floatBufferAppendSlice
    (source : @& FloatArray) (start stop : @& Nat)
    (output : FloatArray) : FloatArray :=
  ⟨arrayBufferAppendSlice source.data start stop output.data⟩

end Storage

/-- `UInt8` tensors use Lean's packed native byte-array representation. -/
instance instUInt8Storage : Storage UInt8 where
  decEq? := some inferInstance
  Buffer := ByteArray
  emptyWithCapacity := ByteArray.emptyWithCapacity
  push := ByteArray.push
  copyAt source index hIndex output := output.push (source.uget index hIndex)
  -- We unfold `copyAt` in the class default, which saves the compiled instance one closure call
  -- per gathered entry.
  gather source length bound hBound sourceIndices hSourceIndices :=
    Native.finFoldl length bound hBound
      (fun output index hIndex =>
        output.push (source.uget (sourceIndices index hIndex) (hSourceIndices index hIndex)))
      (ByteArray.emptyWithCapacity length)
  appendSlice := Storage.byteBufferAppendSlice
  foldl := fun step initial buffer => buffer.foldl step initial
  size := ByteArray.size
  get buffer index hIndex := buffer.get index hIndex
  uget buffer index hIndex := buffer.uget index hIndex
  toArray := fun ⟨values⟩ => values
  ofArray := fun values => ⟨values⟩
  toArray_appendSlice := by
    intro source start stop output
    exact Storage.data_byteBufferAppendSlice source start stop output
  toArray_foldl := by
    intro β step initial buffer
    exact ByteArray.foldlM_eq_foldlM_data
  toArray_injective := by
    intro left right hData
    cases left
    cases right
    cases hData
    rfl

/--
`Float` tensors store an unboxed `FloatArray` and run core's `FloatArray` functions, except
`appendSlice` and `transpose2D`, which run C kernels. We prove the laws from core's definitions
and the Lean bodies of `floatBufferAppendSlice` and `floatBufferTranspose2D`.
-/
instance instStorageFloat : Storage Float where
  decEq? := some inferInstance
  Buffer := FloatArray
  emptyWithCapacity := FloatArray.emptyWithCapacity
  push := FloatArray.push
  copyAt source index hIndex output := output.push (source.uget index hIndex)
  -- We unfold `copyAt` in the class default, which saves the compiled instance one closure call
  -- per gathered entry.
  gather source length bound hBound sourceIndices hSourceIndices :=
    Native.finFoldl length bound hBound
      (fun output index hIndex =>
        output.push (source.uget (sourceIndices index hIndex) (hSourceIndices index hIndex)))
      (FloatArray.emptyWithCapacity length)
  transpose2D := fun source rows columns _ _ hSize =>
    Native.floatBufferTranspose2D source rows columns (by exact hSize)
  appendSlice := Storage.floatBufferAppendSlice
  foldl := fun step initial buffer => buffer.foldl step initial
  size := FloatArray.size
  get buffer index hIndex := buffer.get index hIndex
  uget buffer index hIndex := buffer.uget index hIndex
  toArray := fun ⟨values⟩ => values
  ofArray := fun values => ⟨values⟩
  toArray_transpose2D := by intros; rfl
  toArray_appendSlice := by
    intro source start stop output
    cases source
    cases output
    exact Storage.arrayBufferAppendSlice_eq_extract _ _ _ _
  toArray_foldl := by
    intro β step initial buffer
    exact FloatArray.foldlM_eq_foldlM_data
  toArray_injective := by
    intro left right hData
    cases left
    cases right
    cases hData
    rfl

/-- Byte tensors replace entries in their packed native buffer with `ByteArray.set`. -/
instance instUInt8StorageUpdate :
    @Storage.Update UInt8 instUInt8Storage where
  set buffer index hBuffer value := buffer.set index value hBuffer
  toArray_set := by
    intro buffer index hBuffer value
    cases buffer
    rfl

/-- Float tensors replace entries in their unboxed native buffer with `FloatArray.set`. -/
instance instStorageFloatUpdate :
    @Storage.Update Float instStorageFloat where
  set buffer index hBuffer value := buffer.set index value hBuffer
  toArray_set := by
    intro buffer index hBuffer value
    cases buffer
    rfl

/-! ## Packed binary32 values -/

namespace Float32Array

/-- The four bytes of the bits of a binary32 value, least significant first. -/
def encode (x : Float32) : List UInt8 :=
  [x.toBits.toUInt8, (x.toBits >>> 8).toUInt8, (x.toBits >>> 16).toUInt8,
    (x.toBits >>> 24).toUInt8]

/-- The binary32 value whose bits are the four bytes, least significant first. -/
def decode (b₀ b₁ b₂ b₃ : UInt8) : Float32 :=
  Float32.ofBits (b₀.toUInt32 ||| b₁.toUInt32 <<< 8 ||| b₂.toUInt32 <<< 16 ||| b₃.toUInt32 <<< 24)

/-- The four bytes of a word, each shifted back to its place, give the word. -/
theorem word_eq (w : UInt32) :
    w.toUInt8.toUInt32 ||| (w >>> 8).toUInt8.toUInt32 <<< 8 |||
      (w >>> 16).toUInt8.toUInt32 <<< 16 ||| (w >>> 24).toUInt8.toUInt32 <<< 24 = w := by
  apply UInt32.toBitVec_inj.mp
  ext i hi
  simp only [UInt32.toBitVec_or, UInt32.toBitVec_shiftLeft, UInt8.toBitVec_toUInt32,
    UInt32.toBitVec_toUInt8, UInt32.toBitVec_shiftRight, BitVec.getElem_or, UInt32.toBitVec_ofNat]
  rw [← BitVec.getLsbD_eq_getElem (x := w.toBitVec) hi]
  by_cases h8 : i < 8
  · simp [h8, show i < 16 by omega, show i < 24 by omega]
  by_cases h16 : i < 16
  · simp [h8, h16, show i < 24 by omega, show i - 8 < 8 by omega,
      show 8 + (i - 8) = i by omega]
  by_cases h24 : i < 24
  · simp [h8, h16, h24, show ¬ i - 8 < 8 by omega, show i - 16 < 8 by omega,
      show 16 + (i - 16) = i by omega]
  · simp [h8, h16, h24, show ¬ i - 8 < 8 by omega, show ¬ i - 16 < 8 by omega,
      show i - 24 < 8 by omega, show 24 + (i - 24) = i by omega]

end Float32Array

/-- An array of binary32 values stored unboxed, four bytes each, least significant first. The bytes
are those of some list of values (`valid`), so their number is a multiple of four and every NaN has
the one bit pattern `Float32.toBits` gives it: equal arrays of values are equal bytes
(`Float32Array.toArray_injective`). `Storage Float32` keeps its tensors in it. Compiled code reads
and writes the four bytes of a value as one C `float` on the little-endian targets TorchLean
builds for (`csrc/cpu/torchlean_tensor.c` checks the byte order when it is compiled). -/
structure Float32Array where
  /-- The bytes of the values, in order. -/
  bytes : ByteArray
  /-- The bytes are the encodings of a list of values. -/
  valid : ∃ values : List Float32, bytes.data.toList = values.flatMap Float32Array.encode

namespace Float32Array

/-- The encodings of `l` take four bytes a value. -/
theorem length_flatMap_encode (l : List Float32) : (l.flatMap encode).length = 4 * l.length := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [encode, ih]; omega

/-- Byte `4 * i + j` of the encodings of `l` is byte `j` of the encoding of value `i`. -/
theorem getElem?_flatMap_encode (l : List Float32) (i j : Nat) (hj : j < 4) :
    (l.flatMap encode)[4 * i + j]? = l[i]?.bind fun x => (encode x)[j]? := by
  induction l generalizing i with
  | nil => simp
  | cons x l ih =>
    have hx : (encode x).length = 4 := rfl
    cases i with
    | zero => rw [List.flatMap_cons, List.getElem?_append_left (by omega)]; simp
    | succ i =>
      rw [List.flatMap_cons, List.getElem?_append_right (by omega), hx,
        show 4 * (i + 1) + j - 4 = 4 * i + j by omega, ih]
      simp

/-- The number of values. -/
def size (a : Float32Array) : Nat := a.bytes.size / 4

/-- An array holding the encodings of `l` has as many values as `l`. -/
theorem size_eq {a : Float32Array} {l : List Float32}
    (h : a.bytes.data.toList = l.flatMap encode) : a.size = l.length := by
  rw [size, ← ByteArray.size_data, ← Array.length_toList, h, length_flatMap_encode]
  omega

/-- The four bytes of a value in bounds are in bounds. -/
theorem four_mul_add_lt {a : Float32Array} {i : Nat} (h : i < a.size) (j : Nat) (hj : j < 4) :
    4 * i + j < a.bytes.size := by
  rw [size] at h
  omega

/-- The value at `i`. Compiled code reads one C `float`. -/
@[extern c inline "((float*)lean_sarray_cptr(#1))[lean_unbox(#2)]", trusted host]
def get (a : @& Float32Array) (i : @& Nat) (h : i < a.size) : Float32 :=
  decode (a.bytes.get (4 * i) (four_mul_add_lt h 0 (by decide)))
    (a.bytes.get (4 * i + 1) (four_mul_add_lt h 1 (by decide)))
    (a.bytes.get (4 * i + 2) (four_mul_add_lt h 2 (by decide)))
    (a.bytes.get (4 * i + 3) (four_mul_add_lt h 3 (by decide)))

/-- The value at a platform-native index. Compiled code reads one C `float`. -/
@[extern c inline "((float*)lean_sarray_cptr(#1))[#2]", trusted host]
def uget (a : @& Float32Array) (i : USize) (h : i.toNat < a.size) : Float32 :=
  a.get i.toNat h

/-- An array holding the encodings of `l` reads the values of `l`. -/
theorem get_eq {a : Float32Array} {l : List Float32}
    (h : a.bytes.data.toList = l.flatMap encode) (i : Nat) (hi : i < a.size) :
    a.get i hi = l[i]'(size_eq h ▸ hi) := by
  have hl : i < l.length := size_eq h ▸ hi
  have key (j : Nat) (hj : j < 4) (hb : 4 * i + j < a.bytes.size) :
      a.bytes.get (4 * i + j) hb = (encode l[i])[j]'hj := by
    have e := getElem?_flatMap_encode l i j hj
    rw [← h, List.getElem?_eq_getElem hl, Option.bind_some,
      List.getElem?_eq_getElem (l := encode l[i]) hj, Array.getElem?_toList] at e
    exact Option.some.inj ((Array.getElem?_eq_getElem (xs := a.bytes.data) hb).symm.trans e)
  have k0 := key 0 (by decide) (four_mul_add_lt hi 0 (by decide))
  have k1 := key 1 (by decide) (four_mul_add_lt hi 1 (by decide))
  have k2 := key 2 (by decide) (four_mul_add_lt hi 2 (by decide))
  have k3 := key 3 (by decide) (four_mul_add_lt hi 3 (by decide))
  simp only [Nat.add_zero] at k0
  rw [get, k0, k1, k2, k3]
  exact (congrArg Float32.ofBits (word_eq _)).trans (Float32.ofBits_toBits _)

/-- The values as an ordinary array. -/
def toArray (a : Float32Array) : Array Float32 :=
  Array.ofFn fun i : Fin a.size => a.get i i.isLt

/-- An array holding the encodings of `l` has the values of `l`. -/
theorem toArray_eq {a : Float32Array} {l : List Float32}
    (h : a.bytes.data.toList = l.flatMap encode) : a.toArray = l.toArray := by
  apply Array.ext
  · simp [toArray, size_eq h]
  · intro i h₁ h₂
    simp only [toArray, Array.getElem_ofFn, List.getElem_toArray]
    exact get_eq h i _

/-- The bytes of an array are the encodings of its values. -/
theorem bytes_toArray (a : Float32Array) :
    a.bytes.data.toList = a.toArray.toList.flatMap encode := by
  obtain ⟨l, h⟩ := a.valid
  rw [toArray_eq h, h]

/-- An array is determined by its values. -/
theorem toArray_injective : Function.Injective toArray := by
  rintro ⟨⟨a⟩, ha⟩ ⟨⟨b⟩, hb⟩ h
  have e : a.toList = b.toList :=
    (bytes_toArray ⟨⟨a⟩, ha⟩).trans ((congrArg (fun v => v.toList.flatMap encode) h).trans
      (bytes_toArray ⟨⟨b⟩, hb⟩).symm)
  cases Array.toList_inj.mp e
  rfl

/-- The empty array, with room for `n` values. -/
def emptyWithCapacity (n : Nat) : Float32Array :=
  ⟨ByteArray.emptyWithCapacity (4 * n), [], rfl⟩

/-- The empty array has no values. -/
theorem toArray_emptyWithCapacity (n : Nat) :
    (emptyWithCapacity n).toArray = Array.emptyWithCapacity n :=
  toArray_eq (l := []) rfl

/-- `x` after the values of `a`. Compiled code writes one C `float`, a NaN as the canonical one, in
place where `a` is not shared and has room. -/
@[extern "torchlean_float32_array_push", trusted host]
def push (a : Float32Array) (x : Float32) : Float32Array :=
  ⟨(((a.bytes.push x.toBits.toUInt8).push (x.toBits >>> 8).toUInt8).push
      (x.toBits >>> 16).toUInt8).push (x.toBits >>> 24).toUInt8, by
    obtain ⟨l, h⟩ := a.valid
    refine ⟨l ++ [x], ?_⟩
    rw [List.flatMap_append, ← h]
    simp [ByteArray.push, encode]⟩

/-- The values of a push. -/
theorem toArray_push (a : Float32Array) (x : Float32) :
    (a.push x).toArray = a.toArray.push x := by
  obtain ⟨l, h⟩ := a.valid
  rw [toArray_eq h, toArray_eq (l := l ++ [x])]
  · simp
  · rw [List.flatMap_append, ← h]
    simp [push, ByteArray.push, encode]

/-- The values of an ordinary array, packed: their encodings at once, which the kernel evaluates
without a loop of `push`. Compiled code runs `ofArrayLoop` (`ofArray_eq_ofArrayLoop`). -/
def ofArray (values : Array Float32) : Float32Array :=
  ⟨⟨(values.toList.flatMap encode).toArray⟩, values.toList, rfl⟩

/-- Packing keeps the values. -/
theorem toArray_ofArray (values : Array Float32) : (ofArray values).toArray = values :=
  toArray_eq (a := ofArray values) (l := values.toList) rfl

/-- `ofArray` by one push per value into an array with room for all of them. -/
def ofArrayLoop (values : Array Float32) : Float32Array :=
  values.foldl push (emptyWithCapacity values.size)

/-- Compiled code runs `ofArrayLoop` in place of `ofArray`. -/
@[csimp] theorem ofArray_eq_ofArrayLoop : @ofArray = @ofArrayLoop := by
  funext values
  apply toArray_injective
  have key : ∀ (l : List Float32) (a : Float32Array),
      (l.foldl push a).toArray = a.toArray ++ l.toArray := by
    intro l
    induction l with
    | nil => intro a; simp
    | cons x l ih => intro a; rw [List.foldl_cons, ih, toArray_push]; simp
  rw [toArray_ofArray, ofArrayLoop, ← Array.foldl_toList, key, toArray_emptyWithCapacity]
  exact (Array.empty_append (xs := values)).symm

/-- Writing the four bytes of `x` over those of value `i` gives the encodings of the list with `x`
at `i`. -/
theorem set_flatMap_encode (l : List Float32) (i : Nat) (x : Float32) (h : i < l.length) :
    ((((l.flatMap encode).set (4 * i) x.toBits.toUInt8).set (4 * i + 1)
      (x.toBits >>> 8).toUInt8).set (4 * i + 2) (x.toBits >>> 16).toUInt8).set (4 * i + 3)
      (x.toBits >>> 24).toUInt8 = (l.set i x).flatMap encode := by
  induction l generalizing i with
  | nil => simp at h
  | cons y l ih =>
    cases i with
    | zero => simp [encode]
    | succ i =>
      have := ih i (by simpa using h)
      simp only [List.set_cons_succ, List.flatMap_cons, ← this]
      simp [encode, Nat.mul_add, Nat.add_right_comm _ 4]

/-- `a` with `x` at `i`. Compiled code writes one C `float`, a NaN as the canonical one, in place
where `a` is not shared. -/
@[extern "torchlean_float32_array_set", trusted host]
def set (a : Float32Array) (i : @& Nat) (x : Float32) (h : i < a.size) : Float32Array :=
  ⟨⟨(((a.bytes.data.set (4 * i) x.toBits.toUInt8 (four_mul_add_lt h 0 (by decide))).set
      (4 * i + 1) (x.toBits >>> 8).toUInt8 (by simpa using four_mul_add_lt h 1 (by decide))).set
      (4 * i + 2) (x.toBits >>> 16).toUInt8 (by simpa using four_mul_add_lt h 2 (by decide))).set
      (4 * i + 3) (x.toBits >>> 24).toUInt8 (by simpa using four_mul_add_lt h 3 (by decide))⟩, by
    obtain ⟨l, hl⟩ := a.valid
    exact ⟨l.set i x, by simp [hl, set_flatMap_encode l i x (size_eq hl ▸ h)]⟩⟩

/-- The values of a replacement. -/
theorem toArray_set (a : Float32Array) (i : Nat) (x : Float32) (h : i < a.size) :
    (a.set i x h).toArray = a.toArray.set i x (by simpa [toArray] using h) := by
  obtain ⟨l, hl⟩ := a.valid
  apply Array.toList_inj.mp
  rw [toArray_eq (l := l.set i x), Array.toList_set, toArray_eq hl]
  simp [set, hl, set_flatMap_encode l i x (size_eq hl ▸ h)]

/-- Dropping `n` values drops their encodings. -/
theorem drop_flatMap_encode (n : Nat) (l : List Float32) :
    (l.flatMap encode).drop (4 * n) = (l.drop n).flatMap encode := by
  induction l generalizing n with
  | nil => simp
  | cons x l ih =>
    cases n with
    | zero => rfl
    | succ n => simpa [encode, Nat.mul_add] using ih n

/-- Taking `n` values takes their encodings. -/
theorem take_flatMap_encode (n : Nat) (l : List Float32) :
    (l.flatMap encode).take (4 * n) = (l.take n).flatMap encode := by
  induction l generalizing n with
  | nil => simp
  | cons x l ih =>
    cases n with
    | zero => rfl
    | succ n => simpa [encode, Nat.mul_add] using ih n

/-- The values of `source` from `start` to `stop`, clamped as by `Array.extract`, after those of
`output`: one copy of their bytes. -/
def appendSlice (source : Float32Array) (start stop : Nat) (output : Float32Array) :
    Float32Array :=
  ⟨Storage.byteBufferAppendSlice source.bytes (4 * start) (4 * stop) output.bytes, by
    obtain ⟨l, h⟩ := source.valid
    obtain ⟨m, k⟩ := output.valid
    refine ⟨m ++ (l.take stop).drop start, ?_⟩
    rw [Storage.data_byteBufferAppendSlice]
    simp [h, k, List.extract_eq_take_drop, ← Nat.mul_sub, drop_flatMap_encode,
      take_flatMap_encode, List.drop_take]⟩

/-- The values of an appended slice. -/
theorem toArray_appendSlice (source : Float32Array) (start stop : Nat) (output : Float32Array) :
    (source.appendSlice start stop output).toArray =
      output.toArray ++ source.toArray.extract start stop := by
  obtain ⟨l, h⟩ := source.valid
  obtain ⟨m, k⟩ := output.valid
  rw [toArray_eq h, toArray_eq k, toArray_eq (l := m ++ (l.take stop).drop start)]
  · simp [List.extract_eq_take_drop, List.drop_take]
  · rw [appendSlice, Storage.data_byteBufferAppendSlice]
    simp [h, k, List.extract_eq_take_drop, ← Nat.mul_sub, drop_flatMap_encode,
      take_flatMap_encode, List.drop_take]

/-- The number of values of the ordinary array. -/
theorem size_toArray (a : Float32Array) : a.toArray.size = a.size := by
  simp [toArray]

/-- The transpose of the row-major `rows × columns` values into row-major `columns × rows` order.
Compiled code runs a tiled C loop. -/
@[extern "torchlean_float32_array_transpose2d", trusted host]
def transpose2D (a : @& Float32Array) (rows columns : @& Nat) (h : a.size = rows * columns) :
    Float32Array :=
  ofArray (Native.arrayBufferTranspose2D a.toArray rows columns (a.size_toArray.trans h))

/-- The left fold of `step` over the values in order. -/
@[inline] def foldl {β : Type} (step : β → Float32 → β) (initial : β) (a : Float32Array) : β :=
  Fin.foldl a.size (fun acc i => step acc (a.get i i.isLt)) initial

/-- The fold over the values is the fold over the ordinary array. -/
theorem foldl_eq {β : Type} (step : β → Float32 → β) (initial : β) (a : Float32Array) :
    foldl step initial a = a.toArray.foldl step initial := by
  rw [foldl, toArray, ← Array.foldl_toList, Array.toList_ofFn, Fin.foldl_eq_foldl_finRange,
    List.ofFn_eq_map, List.foldl_map]

end Float32Array
/-- `Float32` tensors store their values unboxed, four bytes each, in a `Float32Array`, so a read
allocates nothing and touches no reference count. Every law is that of `Float32Array`. -/
instance instFloat32Storage : Storage Float32 where
  decEq? := some inferInstance
  Buffer := Float32Array
  emptyWithCapacity := Float32Array.emptyWithCapacity
  push := Float32Array.push
  copyAt source index hIndex output := output.push (source.uget index hIndex)
  -- We unfold `copyAt` in the class default, which saves the compiled instance one closure call
  -- per gathered entry.
  gather source length bound hBound sourceIndices hSourceIndices :=
    Native.finFoldl length bound hBound
      (fun output index hIndex =>
        output.push (source.uget (sourceIndices index hIndex) (hSourceIndices index hIndex)))
      (Float32Array.emptyWithCapacity length)
  transpose2D := fun source rows columns _ _ hSize => source.transpose2D rows columns hSize
  appendSlice := Float32Array.appendSlice
  foldl := Float32Array.foldl
  size := Float32Array.size
  get buffer index hIndex := buffer.get index hIndex
  uget buffer index hIndex := buffer.uget index hIndex
  toArray := Float32Array.toArray
  ofArray := Float32Array.ofArray
  toArray_size := Float32Array.size_toArray
  toArray_get := by
    intro buffer index hBuffer hArray
    exact Array.getElem_ofFn hArray
  toArray_uget := by
    intro buffer index hBuffer hArray
    exact Array.getElem_ofFn hArray
  toArray_emptyWithCapacity := Float32Array.toArray_emptyWithCapacity
  toArray_push := Float32Array.toArray_push
  toArray_copyAt := by
    intro source index hBuffer output hArray
    rw [Float32Array.toArray_push]
    exact congrArg _ (Array.getElem_ofFn hArray).symm
  toArray_transpose2D := by
    intro source rows columns bound hBound hSize
    exact Float32Array.toArray_ofArray _
  toArray_appendSlice := Float32Array.toArray_appendSlice
  toArray_foldl := Float32Array.foldl_eq
  toArray_ofArray := Float32Array.toArray_ofArray
  toArray_injective := Float32Array.toArray_injective

/-- `Float32` tensors replace entries in their packed buffer with `Float32Array.set`. -/
instance instFloat32StorageUpdate : @Storage.Update Float32 instFloat32Storage where
  set buffer index hBuffer value := buffer.set index value hBuffer
  toArray_set := by
    intro buffer index hBuffer value
    exact Float32Array.toArray_set buffer index value hBuffer

end TorchLean
