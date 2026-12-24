/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window.Geometry
public import FloatLib.Numerics.Reduction.Blocked
public import TorchLean.Tensor.Options.Words

/-!
# Convolutions

`conv` is XLA's `ConvGeneralDilated` at any geometry `Shape.ConvDims.Valid` admits, `convWith` the
same window reads with any reduction of an entry's window and kernel row, and `convTranspose`
PyTorch's transposed convolution. `convBackwardInput`, `convBackwardWeight`,
`convTransposeBackwardInput` and `convTransposeBackwardWeight` are their gradients.
`TorchLean/Tensor/Window.lean` reads their entries and holds their compiled paths.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank rank_eq_length size_eq_prod)

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s t : Shape}

/-! ## Convolution -/

/-- The input coordinate under the window cell `k` of the output coordinate `o` of `conv`, or
`none` at a padding or input-dilation hole. -/
def convSource {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Option s.Coord :=
  if h : ∀ p, dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k p =
        true ∧
      dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p <
        s.extent (dims.input p) then
    some (Shape.Coord.ofPositions dims.input fun p =>
      ⟨dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p,
        (h p).2⟩)
  else none

/-- The input entry under the window cell `k` of the output coordinate `o`: the entry at
`convSource`, or zero at a padding or input-dilation hole. -/
def convInput [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : α :=
  match convSource dims stride padLow padHigh inputDilation dilation groups batchGroups o k with
  | none => 0
  | some c => x c

/-- How an entry of `conv` adds the products of the input entries under its window and the kernel
entries of its output feature, over the cells in row-major order of the kernel's input features
and window. -/
inductive ConvSchedule (α : Type) where
  /-- The direct sum: the products added from zero in the order of the entry (`ConvSchedule.entry`),
  one after another in the left fold, the default. -/
  | leftFold
  /-- TorchLean's reproducible matrix product with the multiply-add `fma`
  (`FloatLib.Numerics.BlockedDot.kernelEntry`): each block of 32 cells a chain of `fma` from zero,
  and the block sums added left to right from the first. -/
  | reproducible (fma : α → α → α → α)

omit [Storage α] in
/-- The entry that the schedule computes from a window row `a` and a kernel row `b` of `n` cells:
in `.leftFold` the products `a i * b i` added to zero in the order `order`, one after another in
the left fold, the default, and with `order.fold` in another order; in
`ConvSchedule.reproducible fma` `kernelEntry fma` on the rows extended by zero past `n`, in blocks
of 32 cells, which fixes its own order and reads no `order`.
-/
def ConvSchedule.entry [Add α] [Mul α] [Zero α] :
    ConvSchedule α → (n : Nat) → (Fin n → α) → (Fin n → α) → (order : ReduceOrder := .leftFold) →
      α
  | .leftFold, n, a, b, order => match order with
    | .leftFold => (List.finRange n).foldl (fun acc i => acc + a i * b i) 0
    | order => order.fold n (· + ·) 0 fun i => a i * b i
  | .reproducible fma, n, a, b, _ =>
      FloatLib.Numerics.BlockedDot.kernelEntry fma (· + ·) 0
        (fun j => if h : j < n then a ⟨j, h⟩ else 0) (fun j => if h : j < n then b ⟨j, h⟩ else 0)
        32 n none

/-- The window of the output coordinate `o` as a row: the input entry under window cell `i`, in
row-major order of the kernel's input features and cells, zero at a padding or input-dilation hole
and past the window. -/
def convInputRow [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    Nat → α :=
  fun i =>
    if h : i < Shape.size (t.convWindow dims) then
      convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
        (Shape.Coord.unlinearize ⟨i, h⟩)
    else 0

/-- The kernel row of the output feature `f`: the kernel entry at window cell `i`, zero past the
window. -/
def convKernelRow [Zero α] (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) : Nat → α :=
  fun i =>
    if h : i < Shape.size (t.convWindow dims) then
      w (dims.kernelCoord f (Shape.Coord.unlinearize ⟨i, h⟩))
    else 0

/-- The convolution of `x` with `w` at any geometry, valid or not, whose entry at the output
coordinate `o` is `entry n a b` for the `n` cells of the window, in row-major order of the kernel's
input features and window: `a i` is the input entry under cell `i` (`convInput`, zero at a padding
or input-dilation hole) and `b i` the kernel entry of the output feature of `o` at cell `i`. `conv`
is `convWith` with the entry of its schedule (`ConvSchedule.entry`) at a valid geometry. Any other
reduction of the two rows is an `entry` too, such as `kernelEntry fma add zero` on the rows
extended by zero, with a block combiner `add` and a seed `zero` of its own. -/
def convWith [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  Tensor.ofCoordFn fun o => entry (Shape.size (t.convWindow dims))
    (fun i => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
      (Shape.Coord.unlinearize i))
    (fun i => w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i)))

/-- An entry of `convWith` is `entry` on the window row and the kernel row of its output
coordinate, at any geometry. -/
@[simp] theorem convWith_apply [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups entry o =
      entry (Shape.size (t.convWindow dims))
        (fun i => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups
          o (Shape.Coord.unlinearize i))
        (fun i => w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i))) :=
  Tensor.get_ofCoordFn _ o

/-- Convolve `x` with the kernel `w` (XLA's `ConvGeneralDilated`): the output entry at `o` adds,
over the kernel's input features and then its window in row-major order, the input entry under
each window cell times the kernel entry, from zero in the order `order` in the direct schedule
`.leftFold`, the default, one after another in the left fold, the default order. In the schedule
`ConvSchedule.reproducible fma`, which reads no `order`, it is `kernelEntry fma` on the window and
the kernel row (`convInputRow`, `convKernelRow`) in blocks of 32 cells. A padding or
input-dilation hole contributes zero times the kernel entry. The output feature `f` reads the
input features of its group `f / (O / groups)` and the batch of its batch group
`f / (O / batchGroups)`. The geometry is valid (`Shape.ConvDims.Valid`): positive kernel extents,
strides, input dilations and dilations, positive `groups` dividing `O` with an input of `groups`
times the kernel's input features, and positive `batchGroups` dividing `O` and the batch. `conv` is
`convWith` with the entry of the schedule (`ConvSchedule.entry`), whose results hold at any
geometry. -/
-- The definition reads no validity proof; the proof makes `conv` apply only at a geometry torch
-- and XLA accept.
@[nolint unusedArguments]
def conv [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (inputDilation dilation : Fin r → Nat := fun _ => 1) (groups batchGroups : Nat := 1)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (schedule : ConvSchedule α := .leftFold) (order : ReduceOrder := .leftFold) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups
    fun n a b => schedule.entry n a b order

/-- In the left fold, an entry of `conv` adds the products of the input entries under the window
and the kernel entries to zero, in row-major order of the kernel's input features and window. -/
@[simp] theorem conv_apply [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid) o =
      (List.finRange (Shape.size (t.convWindow dims))).foldl
        (fun acc i =>
          acc + convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
              (Shape.Coord.unlinearize i) *
            w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i)))
        0 :=
  convWith_apply ..

/-- In the reproducible schedule, an entry of `conv` is `kernelEntry` on its window and its kernel
row, in blocks of 32 cells. -/
theorem conv_reproducible_apply [Add α] [Mul α] [Zero α] (fma : α → α → α → α) (x : Tensor α s)
    (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
        (.reproducible fma)) o =
      FloatLib.Numerics.BlockedDot.kernelEntry fma (· + ·) 0
        (convInputRow x dims stride padLow padHigh inputDilation dilation groups batchGroups o)
        (convKernelRow w dims (dims.outFeature o)) 32 (Shape.size (t.convWindow dims)) none :=
  convWith_apply ..

omit [Storage α] in
/-- Over a commutative semiring, the entry of the schedule `.reproducible` with the multiply-add
`fun a b c => a * b + c` is that of the left fold, at every number of cells and every pair of rows.
-/
theorem ConvSchedule.entry_reproducible_eq [CommSemiring α] :
    (ConvSchedule.reproducible fun a b c => a * b + c : ConvSchedule α).entry =
      ConvSchedule.leftFold.entry := by
  funext n a b
  dsimp only [ConvSchedule.entry]
  rw [FloatLib.Numerics.BlockedDot.kernelEntry_eq_sum _ _ 32 _ (by omega), Option.getD_none,
    zero_add, TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add,
    ← Fin.sum_univ_eq_sum_range (fun j =>
      (if h : j < n then a ⟨j, h⟩ else 0) * (if h : j < n then b ⟨j, h⟩ else 0))]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [i.isLt, ↓reduceDIte, Fin.eta]

/-- **The reproducible schedule is the left fold over a commutative semiring.** With the
multiply-add `fun a b c => a * b + c`, `conv` in the schedule `.reproducible` is `conv`
(`ConvSchedule.entry_reproducible_eq`, which `convWith` carries to every geometry). -/
theorem conv_reproducible_eq [CommSemiring α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
        (.reproducible fun a b c => a * b + c) =
      conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid := by
  simp only [conv, ConvSchedule.entry_reproducible_eq]

/-! ## Transposed convolution -/

/-- The kernel input feature that `convTranspose` reads for the output feature `f < groups * O`
and the window feature `j < I / groups`: `j` within the group `f / O`, below `I`. -/
theorem convTranspose_kernelIn_lt {groups O I f j : Nat} (hf : f < groups * O)
    (hj : j < I / groups) : f / O * (I / groups) + j < I := by
  have hO := Nat.pos_of_lt_mul_left hf
  have hg : f / O < groups := (Nat.div_lt_iff_lt_mul hO).mpr hf
  have hle : (f / O + 1) * (I / groups) ≤ groups * (I / groups) := Nat.mul_le_mul_right _ hg
  have hdiv : groups * (I / groups) ≤ I := Nat.mul_div_le I groups
  rw [Nat.succ_mul] at hle
  omega

/-- The kernel coordinate that `convTranspose` reads at the output coordinate `o` and the window
coordinate `k`: the output feature within its group, the input feature of the group, and the
window cell. -/
def convTransposeKernel {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    {stride padLow padHigh outputPadding dilation : Fin r → Nat} {groups : Nat}
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : t.Coord :=
  have hf : Shape.Coord.index o (dims.input ⟨1, by omega⟩).val <
      groups * t.extent (dims.kernel ⟨0, by omega⟩) := Shape.index_convTranspose_lt dims o _
  Shape.Coord.ofPositions dims.kernel fun
    | ⟨0, _⟩ => ⟨Shape.Coord.index o (dims.input ⟨1, by omega⟩).val %
        t.extent (dims.kernel ⟨0, by omega⟩),
        Nat.mod_lt _ (Nat.pos_of_lt_mul_left hf)⟩
    | ⟨1, _⟩ => ⟨Shape.Coord.index o (dims.input ⟨1, by omega⟩).val /
          t.extent (dims.kernel ⟨0, by omega⟩) * (t.extent (dims.kernel ⟨1, by omega⟩) / groups) +
        k.1.val, convTranspose_kernelIn_lt hf k.1.isLt⟩
    | ⟨q + 2, _⟩ => ⟨Shape.Coord.index k (q + 1),
        Shape.Coord.index_lt_ofFn (fun i : Fin r => t.extent (dims.kernel i.succ.succ)) k.2
          ⟨q, by omega⟩⟩

/-- The index along the input axis at position `p` that `convTranspose` reads, before the stride
division along a spatial axis: the batch, the input feature `g * (C / groups) + j` of the group
`g` of the output feature, or `o + padLow - k * dilation`. -/
def convTransposeOffset {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Shape.Coord.index o (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ => Shape.Coord.index o (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨0, by omega⟩) * (s.extent (dims.input ⟨1, by omega⟩) / groups) +
        k.1.val
  | ⟨i + 2, h⟩ => Shape.Coord.index o (dims.input ⟨i + 2, h⟩).val + padLow ⟨i, by omega⟩ -
      Shape.Coord.index k (i + 1) * dilation ⟨i, by omega⟩

/-- Whether the window cell at position `p` of a transposed convolution lands on an input entry:
always along the batch and feature axes, and along a spatial axis when `k * dilation ≤ o + padLow`
and the stride divides the difference. -/
def isConvTransposeAligned {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨i + 2, h⟩ =>
      decide (Shape.Coord.index k (i + 1) * dilation ⟨i, by omega⟩ ≤
          Shape.Coord.index o (dims.input ⟨i + 2, h⟩).val + padLow ⟨i, by omega⟩) &&
        decide (convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
          ⟨i + 2, h⟩ % stride ⟨i, by omega⟩ = 0)

/-- The index along the input axis at position `p` that `convTranspose` reads. -/
def convTransposeIndex {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨0, h⟩
  | ⟨1, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨1, h⟩
  | ⟨i + 2, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨i + 2, h⟩ / stride ⟨i, by omega⟩

/-- The input coordinate that lands on the output coordinate `o` of a transposed convolution
through the window cell `k`, or `none` where no input entry lands. -/
def convTransposeSource {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Option s.Coord :=
  if h : ∀ p, isConvTransposeAligned dims stride padLow padHigh outputPadding
      dilation groups o k p =
        true ∧
      convTransposeIndex dims stride padLow padHigh outputPadding dilation groups o k p <
        s.extent (dims.input p) then
    some (Shape.Coord.ofPositions dims.input fun p =>
      ⟨convTransposeIndex dims stride padLow padHigh outputPadding dilation groups o k p, (h p).2⟩)
  else none

/-- The input entry that the window cell `k` of the output coordinate `o` of a transposed
convolution reads: the entry at `convTransposeSource`, or zero where no input entry lands. -/
def convTransposeInput [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : α :=
  match convTransposeSource dims stride padLow padHigh outputPadding dilation groups o k with
  | none => 0
  | some c => x c

/-- The transposed convolution of `x` with the kernel `w`, PyTorch's `conv_transpose` with
asymmetric padding: the output entry at `o` adds, from zero, over the input features of the
group of its output feature and then the kernel window in row-major order, the input entry that
lands on `o` through each window cell times the kernel entry, in the order `order`: one after
another in the left fold, the default, and with `order.fold` in another order. Where no input entry
lands, the term is zero times the kernel entry. The kernel's output feature axis holds `O / groups`
features. `Op.check` accepts an `Op.convTranspose` only at positive `groups` dividing the input's
feature extent, which must also be the kernel's input-feature extent. -/
def convTranspose [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (outputPadding : Fin r → Nat := fun _ => 0) (dilation : Fin r → Nat := fun _ => 1)
    (groups : Nat := 1) (order : ReduceOrder := .leftFold) :
    Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups) :=
  Tensor.ofCoordFn fun o =>
    match order with
    | .leftFold =>
      (List.finRange (Shape.size (s.convTransposeWindow t dims groups))).foldl
        (fun acc i =>
          acc + convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
              (Shape.Coord.unlinearize i) *
            w (convTransposeKernel dims o (Shape.Coord.unlinearize i)))
        0
    | order => order.fold _ (· + ·) 0 fun i =>
        convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
            (Shape.Coord.unlinearize i) *
          w (convTransposeKernel dims o (Shape.Coord.unlinearize i))

/-- An entry of `convTranspose` adds the products of the input entries landing on it and the
kernel entries to zero, in row-major order of the group's input features and the window. -/
@[simp] theorem convTranspose_apply [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t)
    {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord) :
    (convTranspose x w dims stride padLow padHigh outputPadding dilation groups) o =
      (List.finRange (Shape.size (s.convTransposeWindow t dims groups))).foldl
        (fun acc i =>
          acc + convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
              (Shape.Coord.unlinearize i) *
            w (convTransposeKernel dims o (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ o

/-! ## Convolution gradients -/

/-- The entry of `x` whose index along the axis `e p` is `index p` for every position `p`: the
entry at `Shape.Coord.ofIndices? e index`, or zero when an index is out of range. -/
def getPositionsOrZero [Zero α] (x : Tensor α s) {n : Nat} (e : Fin n ≃ Fin s.rank)
    (index : Fin n → Nat) :
    α :=
  match Shape.Coord.ofIndices? e index with
  | none => 0
  | some c => x c

/-- The gradient of `conv` with respect to its input, for the cotangent `dy`, at every geometry of
the forward. The entry at `c` folds from zero over the output features of the group of its feature
and then the kernel window in row-major order. Where the window cell `k` lands `c` on an output
position (`Shape.ConvDims.isBackwardInputAligned`), it adds the entry of `dy` there, or zero past
the output, times the kernel entry. Elsewhere it adds zero. -/
-- The definition reads no validity proof; the proof makes it apply only at a geometry `conv`
-- accepts.
@[nolint unusedArguments]
def convBackwardInput [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (t.convBackwardInputWindow dims groups))).foldl
      (fun acc i =>
        if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
            (Shape.Coord.unlinearize i) then
          acc + getPositionsOrZero dy
              (dims.output stride padLow padHigh inputDilation dilation batchGroups)
              (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups
                c (Shape.Coord.unlinearize i)) *
            getPositionsOrZero w dims.kernel
              (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i))
        else acc + 0)
      0

/-- The gradient of `conv` with respect to its kernel, for the cotangent `dy`, at every geometry of
the forward. The entry at the kernel coordinate `(f, j, k)` adds to zero, over the output's batch
and then its spatial positions `o` in row-major order, the input entry under the window cell `k`
of `o` (zero at a padding or input-dilation hole) times the entry of `dy` at `o` and the output
feature `f`. -/
-- The definition reads no validity proof; the proof makes it apply only at a geometry `conv`
-- accepts.
@[nolint unusedArguments]
def convBackwardWeight [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α t :=
  Tensor.ofCoordFn fun w =>
    (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
        inputDilation dilation batchGroups))).foldl
      (fun acc i =>
        acc +
          (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups w
              (Shape.Coord.unlinearize i) then
            getPositionsOrZero x dims.input
              (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
                batchGroups w (Shape.Coord.unlinearize i))
          else 0) *
            getPositionsOrZero dy
              (dims.output stride padLow padHigh inputDilation dilation batchGroups)
              (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
                batchGroups w (Shape.Coord.unlinearize i)))
      0

/-- The gradient of `convTranspose` with respect to its input, for the cotangent `dy`. The entry
at `c` folds from zero over the kernel's output features and then its window in row-major order.
Where the window cell `k` of `c` is not in the low padding it adds the kernel entry times the entry
of `dy` at `c * stride + k * dilation - padLow` (zero past the output). Elsewhere it skips. -/
def convTransposeBackwardInput [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)) :
    Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (t.convTransposeBackwardInputWindow dims))).foldl
      (fun acc i =>
        let k : (t.convTransposeBackwardInputWindow dims).Coord := Shape.Coord.unlinearize i
        let feature := Shape.Coord.index c (dims.input ⟨1, by omega⟩).val
        let size := s.extent (dims.input ⟨1, by omega⟩) / groups
        if ∀ j : Fin r, padLow j ≤ Shape.Coord.index c (dims.input j.succ.succ).val * stride j +
            Shape.Coord.index k (j + 1) * dilation j then
          acc + getPositionsOrZero w dims.kernel
              (fun
                | ⟨0, _⟩ => k.1.val
                | ⟨1, _⟩ => feature / size * (t.extent (dims.kernel ⟨1, by omega⟩) / groups) +
                    feature % size
                | ⟨j + 2, _⟩ => Shape.Coord.index k (j + 1)) *
            getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
              (fun
                | ⟨0, _⟩ => Shape.Coord.index c (dims.input ⟨0, by omega⟩).val
                | ⟨1, _⟩ => feature / size * t.extent (dims.kernel ⟨0, by omega⟩) + k.1.val
                | ⟨j + 2, h⟩ => Shape.Coord.index c (dims.input ⟨j + 2, h⟩).val *
                    stride ⟨j, by omega⟩ + Shape.Coord.index k (j + 1) * dilation ⟨j, by omega⟩ -
                      padLow ⟨j, by omega⟩)
        else acc)
      0

/-- The gradient of `convTranspose` with respect to its kernel, for the cotangent `dy`. The entry at
the kernel coordinate `(f, j, k)` folds from zero over the batch and then the input positions `c`
in row-major order. Where the window cell `k` of `c` is not in the low padding it adds the input
entry at `c` times the entry of `dy` at `c * stride + k * dilation - padLow` (zero past the output).
Elsewhere it skips. -/
def convTransposeBackwardWeight [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)) :
    Tensor α t :=
  Tensor.ofCoordFn fun w =>
    (List.finRange (Shape.size (s.convTransposeBackwardWeightWindow dims))).foldl
      (fun acc i =>
        let c : (s.convTransposeBackwardWeightWindow dims).Coord := Shape.Coord.unlinearize i
        let inner := Shape.Coord.index w (dims.kernel ⟨1, by omega⟩).val
        let size := t.extent (dims.kernel ⟨1, by omega⟩) / groups
        if ∀ j : Fin r, padLow j ≤ Shape.Coord.index c (j + 1) * stride j +
            Shape.Coord.index w (dims.kernel j.succ.succ).val * dilation j then
          acc + getPositionsOrZero x dims.input
              (fun
                | ⟨0, _⟩ => c.1.val
                | ⟨1, _⟩ => inner / size * (s.extent (dims.input ⟨1, by omega⟩) / groups) +
                    inner % size
                | ⟨j + 2, _⟩ => Shape.Coord.index c (j + 1)) *
            getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
              (fun
                | ⟨0, _⟩ => c.1.val
                | ⟨1, _⟩ => inner / size * t.extent (dims.kernel ⟨0, by omega⟩) +
                    Shape.Coord.index w (dims.kernel ⟨0, by omega⟩).val
                | ⟨j + 2, h⟩ => Shape.Coord.index c (j + 1) * stride ⟨j, by omega⟩ +
                    Shape.Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ -
                      padLow ⟨j, by omega⟩)
        else acc)
      0

end TorchLean.Tensor

plain_options TorchLean.Tensor.ConvSchedule
