/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce.Backward

/-!
# Window geometry

The shapes and index maps that convolutions and pools share, at any number of spatial axes.

* `Shape.ConvDims` holds XLA's dimension numbers (which axes of the input hold the batch, the
  features and the window, and which axes of the kernel hold its output and input features and the
  window), and `ConvDims.channelsFirst` PyTorch's layout. `Shape.ConvDims.Valid` is the geometry XLA
  and torch accept, and `Shape.ConvDims.check` decides it with a message.
* `Shape.conv`, `Shape.convTranspose` and `Shape.pool` are the output shapes, `Shape.convWindow`,
  `Shape.convBackwardInputWindow` and the others the windows the operators and their gradients fold
  over, and `ConvDims.inputIndex` and its companions the index each window cell reads.
* `Shape.Window` gives every axis of a pool its kernel, stride, low and high padding and dilation.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank rank_eq_length size_eq_prod)

namespace TorchLean.Shape

/-! ## Coordinates read at positions -/

/-- The index of a coordinate of `List.ofFn g` along axis `k` is below `g k`. -/
theorem Coord.index_lt_ofFn {n : Nat} (g : Fin n → Nat) (c : Coord (List.ofFn g)) (k : Fin n) :
    Coord.index c k.val < g k := by
  have hk : k.val < Shape.rank (List.ofFn g) := by simp [Shape.rank_eq_length]
  simpa [extent] using Coord.index_lt c hk

/-- The coordinate of `s` whose index along the axis `e p` is `f p`. -/
def Coord.ofPositions {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) : s.Coord :=
  Coord.ofFun fun a => Fin.cast (by rw [Equiv.apply_symm_apply]) (f (e.symm a))

/-- The index of `Coord.ofPositions e f` along the axis `e p` is `f p`. -/
@[simp] theorem Coord.index_ofPositions {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) (p : Fin n) :
    Coord.index (Coord.ofPositions e f) (e p).val = (f p).val := by
  have key : ∀ q, q = p → (f q).val = (f p).val := by
    rintro _ rfl
    rfl
  rw [Coord.ofPositions, Coord.index_ofFun]
  simpa using key _ (e.symm_apply_apply p)

/-- The coordinate of `s` whose index along the axis `e p` is `index p`, or `none` when an index
is out of range. -/
def Coord.ofIndices? {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank) (index : Fin n → Nat) :
    Option s.Coord :=
  if h : ∀ p, index p < s.extent (e p) then some (Coord.ofPositions e fun p => ⟨index p, h p⟩)
  else none

/-! ## Dimension numbers -/

/-- Dimension numbers of a convolution of an input of shape `s` with a kernel of shape `t` over
`r` spatial axes, in XLA's convention. Position `0` is the batch axis of the input and the output
feature axis of the kernel, position `1` the feature axis of the input and the input feature axis
of the kernel, and position `i + 2` spatial axis `i` of both. -/
structure ConvDims (s t : Shape) (r : Nat) where
  /-- The axis of the input at each position. -/
  input : Fin (r + 2) ≃ Fin s.rank
  /-- The axis of the kernel at each position. -/
  kernel : Fin (r + 2) ≃ Fin t.rank

/-- PyTorch's layout: the input is `(N, C, spatial...)` and the kernel `(O, I, kernel...)`. -/
def ConvDims.channelsFirst {n c o i : Nat} {spatial kernel : List Nat}
    (h : kernel.length = spatial.length) :
    ConvDims (n :: c :: spatial) (o :: i :: kernel) spatial.length where
  input := finCongr (by simp [Shape.rank_eq_length])
  kernel := finCongr (by simp [Shape.rank_eq_length, h])

/-- The extent of the output of `conv` at a position of its dimension numbers: the input batch
divided into `batchGroups`, the kernel's output features, and the window count along each spatial
axis of the input dilated by `inputDilation`. -/
def convExtent (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  | ⟨1, _⟩ => t.extent (dims.kernel ⟨0, by omega⟩)
  | ⟨i + 2, h⟩ =>
      windowCount
        (dilatedKernelExtent (s.extent (dims.input ⟨i + 2, h⟩)) (inputDilation ⟨i, by omega⟩))
        (t.extent (dims.kernel ⟨i + 2, h⟩)) (stride ⟨i, by omega⟩) (dilation ⟨i, by omega⟩)
        (padLow ⟨i, by omega⟩) (padHigh ⟨i, by omega⟩)

/-- The output shape of `conv`, in the layout of the input. -/
def conv (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) : Shape :=
  List.ofFn fun a =>
    convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups (dims.input.symm a)

/-- The window a convolution folds over: the kernel's input features, then its spatial axes. -/
def convWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r) : Shape :=
  List.ofFn fun p : Fin (r + 1) => t.extent (dims.kernel p.succ)

/-- The index of an output coordinate of `conv` at a position of the dimension numbers is below
the output extent there. -/
theorem index_conv_lt {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (p : Fin (r + 2)) :
    Coord.index o (dims.input p).val <
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups p := by
  have := Coord.index_lt_ofFn _ o (dims.input p)
  rwa [Equiv.symm_apply_apply] at this

/-- The output feature of an output coordinate of `conv`, an index of the kernel's output
feature axis. -/
def ConvDims.outFeature {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    Fin (t.extent (dims.kernel ⟨0, by omega⟩)) :=
  ⟨Coord.index o (dims.input ⟨1, by omega⟩).val, index_conv_lt dims o ⟨1, by omega⟩⟩

/-- The kernel coordinate read at the output feature `f` and the window coordinate `k`. -/
def ConvDims.kernelCoord {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) (k : (t.convWindow dims).Coord) : t.Coord :=
  Coord.ofPositions dims.kernel fun
    | ⟨0, _⟩ => f
    | ⟨q + 1, h⟩ => ⟨Coord.index k q, Coord.index_lt_ofFn _ k ⟨q, by omega⟩⟩

/-- The index along the input axis at position `p` that `conv` reads at the output coordinate
`o` and the window coordinate `k`, before the input-dilation division: the batch group of the
output feature and the batch index, the feature group and the window feature, or the window
position `o * stride + k * dilation` less the low padding. -/
def ConvDims.inputOffset {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ =>
      Coord.index o (dims.input ⟨1, by omega⟩).val /
          (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) *
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) +
      Coord.index o (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ =>
      Coord.index o (dims.input ⟨1, by omega⟩).val /
          (t.extent (dims.kernel ⟨0, by omega⟩) / groups) *
        t.extent (dims.kernel ⟨1, by omega⟩) + Coord.index k 0
  | ⟨i + 2, h⟩ =>
      Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
        Coord.index k (i + 1) * dilation ⟨i, by omega⟩ - padLow ⟨i, by omega⟩

/-- Whether the window cell at position `p` lies on an input entry: past the low padding and on
the input-dilation grid along a spatial axis, always along the batch and feature axes. -/
def ConvDims.isInputAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨i + 2, h⟩ =>
      decide (padLow ⟨i, by omega⟩ ≤
          Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
            Coord.index k (i + 1) * dilation ⟨i, by omega⟩) &&
        decide ((Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
            Coord.index k (i + 1) * dilation ⟨i, by omega⟩ - padLow ⟨i, by omega⟩) %
              inputDilation ⟨i, by omega⟩ = 0)

/-- The index along the input axis at position `p` that `conv` reads: the offset, divided by the
input dilation along a spatial axis. -/
def ConvDims.inputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, h⟩ => dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨0, h⟩
  | ⟨1, h⟩ => dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨1, h⟩
  | ⟨i + 2, h⟩ =>
      dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
        ⟨i + 2, h⟩ / inputDilation ⟨i, by omega⟩

/-- The dimension numbers with the kernel's two feature axes exchanged. A transposed convolution
in PyTorch's layout `(I, O / groups, kernel...)` takes `(ConvDims.channelsFirst h).swapKernel`. -/
def ConvDims.swapKernel {s t : Shape} {r : Nat} (dims : ConvDims s t r) : ConvDims s t r where
  input := dims.input
  kernel := (Equiv.swap ⟨0, by omega⟩ ⟨1, by omega⟩).trans dims.kernel

/-- The extent of a transposed convolution along one spatial axis: `(n - 1) * stride +
dilation * (kernel - 1) + 1 + outputPadding - padLow - padHigh`, and `0` for an empty input or
kernel or a zero stride. -/
def convTransposeOutDim (n kernel stride padLow padHigh outputPadding dilation : Nat) : Nat :=
  if n = 0 || kernel = 0 || stride = 0 then 0
  else (n - 1) * stride + dilation * (kernel - 1) + 1 + outputPadding - padLow - padHigh

/-- The extent of the output of `convTranspose` at a position of its dimension numbers: the batch,
`groups` times the kernel's output features, and `convTransposeOutDim` along each spatial axis. -/
def convTransposeExtent (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => s.extent (dims.input ⟨0, by omega⟩)
  | ⟨1, _⟩ => groups * t.extent (dims.kernel ⟨0, by omega⟩)
  | ⟨i + 2, h⟩ =>
      convTransposeOutDim (s.extent (dims.input ⟨i + 2, h⟩)) (t.extent (dims.kernel ⟨i + 2, h⟩))
        (stride ⟨i, by omega⟩) (padLow ⟨i, by omega⟩) (padHigh ⟨i, by omega⟩)
        (outputPadding ⟨i, by omega⟩) (dilation ⟨i, by omega⟩)

/-- The output shape of `convTranspose`, in the layout of the input. -/
def convTranspose (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) : Shape :=
  List.ofFn fun a =>
    convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups
      (dims.input.symm a)

/-- The window a transposed convolution folds over: the kernel's input features of one group, then
its spatial axes. -/
def convTransposeWindow (s t : Shape) {r : Nat} (dims : ConvDims s t r) (groups : Nat) : Shape :=
  t.extent (dims.kernel ⟨1, by omega⟩) / groups ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The index of an output coordinate of `convTranspose` at a position of the dimension numbers is
below the output extent there. -/
theorem index_convTranspose_lt {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh outputPadding dilation : Fin r → Nat} {groups : Nat}
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (p : Fin (r + 2)) :
    Coord.index o (dims.input p).val <
      convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups p := by
  have := Coord.index_lt_ofFn _ o (dims.input p)
  rwa [Equiv.symm_apply_apply] at this

/-! ## Folded batch axes -/

/-- The shape `s` with its axis `a` replaced in place by the axes of `lead`: a convolution's batch
axis standing for the leading axes `lead`, folded row-major. -/
def expandAxis (s : Shape) (a : Fin s.rank) (lead : Shape) : Shape :=
  s.take a ++ lead ++ s.drop (a + 1)

/-- Replacing an axis by axes with as many entries keeps the number of entries. -/
theorem size_expandAxis {s : Shape} {a : Fin s.rank} {lead : Shape}
    (h : s.extent a = lead.size) : (s.expandAxis a lead).size = s.size := by
  have ha : a.val < s.length := a.isLt.trans_eq s.rank_eq_length
  conv_rhs => rw [← List.take_append_drop a.val s, List.drop_eq_getElem_cons ha]
  simp only [expandAxis, Shape.size_eq_prod, List.prod_append, List.prod_cons]
  rw [← Shape.size_eq_prod lead, ← h, Nat.mul_assoc]
  rfl

/-- A shape given as `s` with an axis replaced by axes with as many entries has as many entries
as `s`. -/
theorem size_eq_of_expandAxis {s x lead : Shape} {a : Fin s.rank} (h : s.extent a = lead.size)
    (hx : x = s.expandAxis a lead) : x.size = s.size := by
  rw [hx]
  exact size_expandAxis h

/-- Replacing an axis by itself gives the shape back. -/
@[simp] theorem expandAxis_extent (s : Shape) (a : Fin s.rank) :
    s.expandAxis a [s.extent a] = s := by
  have ha : a.val < s.length := a.isLt.trans_eq s.rank_eq_length
  conv_rhs => rw [← List.take_append_drop a.val s, List.drop_eq_getElem_cons ha]
  simp [expandAxis, extent]

/-! ## Gradient windows -/

/-- `conv` keeps the rank of its input. -/
@[simp] theorem rank_conv (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).rank = s.rank := by
  simp [conv, Shape.rank_eq_length]

/-- The axes of the output of `conv` at each position: those of the input. -/
def ConvDims.output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Fin (r + 2) ≃
      Fin (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).rank :=
  dims.input.trans (finCongr (rank_conv s t dims stride padLow padHigh inputDilation dilation
    batchGroups).symm)

/-- The extent of the output of `conv` at a position is `convExtent` there. -/
@[simp] theorem extent_conv_output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (p : Fin (r + 2)) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).extent
        (dims.output stride padLow padHigh inputDilation dilation batchGroups p) =
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups p := by
  simp only [ConvDims.output, conv, extent, List.getElem_ofFn]
  exact congrArg (convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups)
    (dims.input.symm_apply_apply p)

/-- Without batch groups, the batch axis of the output of `conv` has the extent of the input's. -/
theorem extent_conv_batch {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation 1).extent
        (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩) =
      s.extent (dims.input ⟨0, by omega⟩) := by
  rw [extent_conv_output, convExtent, Nat.div_one]

/-- Without batch groups, replacing the batch axis of the output shape of `conv` by one axis of the
input's batch extent gives that shape back. -/
theorem conv_eq_expandAxis_batch {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) :
    s.conv t dims stride padLow padHigh inputDilation dilation 1 =
      (s.conv t dims stride padLow padHigh inputDilation dilation 1).expandAxis
        (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩)
        [s.extent (dims.input ⟨0, by omega⟩)] := by
  rw [← extent_conv_batch dims stride padLow padHigh inputDilation dilation, expandAxis_extent]

/-- Replacing the batch axis of a convolution's output (without batch groups) by axes with as many
entries as the input's batch axis keeps its number of entries. -/
theorem size_conv_expandAxis {s t : Shape} {r : Nat} {dims : ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {lead y : Shape}
    (hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size)
    (hy : y = (s.conv t dims stride padLow padHigh inputDilation dilation 1).expandAxis
      (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩) lead) :
    (s.conv t dims stride padLow padHigh inputDilation dilation 1).size = y.size :=
  (size_eq_of_expandAxis ((extent_conv_batch dims stride padLow padHigh inputDilation
    dilation).trans hlead) hy).symm

/-- `convTranspose` keeps the rank of its input. -/
@[simp] theorem rank_convTranspose (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).rank = s.rank := by
  simp [convTranspose, Shape.rank_eq_length]

/-- The axes of the output of `convTranspose` at each position: those of the input. -/
def ConvDims.transposeOutput {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    Fin (r + 2) ≃
      Fin (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).rank :=
  dims.input.trans (finCongr (rank_convTranspose s t dims stride padLow padHigh outputPadding
    dilation groups).symm)

/-- The extent of the output of `convTranspose` at a position is `convTransposeExtent` there. -/
@[simp] theorem extent_convTranspose_output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (p : Fin (r + 2)) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).extent
        (dims.transposeOutput stride padLow padHigh outputPadding dilation groups p) =
      convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups p := by
  simp only [ConvDims.transposeOutput, convTranspose, extent, List.getElem_ofFn]
  exact congrArg (convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups)
    (dims.input.symm_apply_apply p)

/-- The window of the input gradient of `conv`: the output features of one group, then the
kernel's spatial axes. -/
def convBackwardInputWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) : Shape :=
  t.extent (dims.kernel ⟨0, by omega⟩) / groups ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The window of the weight gradient of `conv`: the output's batch, then its spatial axes. -/
def convBackwardWeightWindow (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) : Shape :=
  convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups ⟨0, by omega⟩ ::
    List.ofFn fun i : Fin r =>
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups i.succ.succ

/-- The window of the input gradient of `convTranspose`: the kernel's output features, then its
spatial axes. -/
def convTransposeBackwardInputWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r) :
    Shape :=
  t.extent (dims.kernel ⟨0, by omega⟩) ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The window of the weight gradient of `convTranspose`: the batch, then the input's spatial
axes. -/
def convTransposeBackwardWeightWindow (s : Shape) {t : Shape} {r : Nat} (dims : ConvDims s t r) :
    Shape :=
  s.extent (dims.input ⟨0, by omega⟩) ::
    List.ofFn fun i : Fin r => s.extent (dims.input i.succ.succ)

/-- Whether the window cell `k` of the input gradient of `conv` lands the input coordinate `c` on
an output position: the output feature `k` reads is in the batch group of the batch index of `c`,
and along every spatial axis `c * inputDilation + padLow - k * dilation`, the position of `c` on
the dilated grid seen from `k`, is a natural number divisible by the nonzero stride, where a zero
input dilation lands only the index zero. -/
def ConvDims.isBackwardInputAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) : Bool :=
  decide ((Coord.index c (dims.input ⟨1, by omega⟩).val / t.extent (dims.kernel ⟨1, by omega⟩) *
          (t.extent (dims.kernel ⟨0, by omega⟩) / groups) + k.1.val) /
        (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) =
      Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) ∧
    ∀ j : Fin r, stride j ≠ 0 ∧
      (inputDilation j ≠ 0 ∨ Coord.index c (dims.input j.succ.succ).val = 0) ∧
      Coord.index k (j + 1) * dilation j ≤
        Coord.index c (dims.input j.succ.succ).val * inputDilation j + padLow j ∧
      (Coord.index c (dims.input j.succ.succ).val * inputDilation j + padLow j -
        Coord.index k (j + 1) * dilation j) % stride j = 0)

/-- The cotangent indices that the window cell `k` of the input gradient of `conv` reads for the
input coordinate `c`, by position of `dims.output`: the batch index of `c` within its batch group,
the output feature, and along each spatial axis the output position whose window reaches `c`. -/
def ConvDims.backwardInputOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨0, by omega⟩).val %
      (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        k.1.val
  | ⟨j + 2, h⟩ => (Coord.index c (dims.input ⟨j + 2, h⟩).val * inputDilation ⟨j, by omega⟩ +
      padLow ⟨j, by omega⟩ - Coord.index k (j + 1) * dilation ⟨j, by omega⟩) / stride ⟨j, by omega⟩

/-- The kernel indices that the window cell `k` of the input gradient of `conv` reads for the
input coordinate `c`, by position of `dims.kernel`. -/
def ConvDims.backwardInputKernelIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (c : s.Coord) (k : (t.convBackwardInputWindow dims groups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        k.1.val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val % t.extent (dims.kernel ⟨1, by omega⟩)
  | ⟨j + 2, _⟩ => Coord.index k (j + 1)

/-- Whether the spatial position `o * stride + k * dilation - padLow` that the kernel coordinate
`w` of the weight gradient of `conv` reads at the output position `o` lies on an input entry: past
the low padding and on the input-dilation grid along every spatial axis. -/
def ConvDims.backwardWeightAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) : Bool :=
  decide (∀ j : Fin r,
    padLow j ≤ Coord.index o (j + 1) * stride j + Coord.index w (dims.kernel j.succ.succ).val *
      dilation j ∧
    (Coord.index o (j + 1) * stride j + Coord.index w (dims.kernel j.succ.succ).val * dilation j -
      padLow j) % inputDilation j = 0)

/-- The input indices that the kernel coordinate `w` of the weight gradient of `conv` reads at the
output position `o`, by position of `dims.input`: the batch of the batch group of the output
feature, the input feature of its group, and the spatial positions divided by the input dilation. -/
def ConvDims.backwardWeightInputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val /
      (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) *
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) + o.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val /
      (t.extent (dims.kernel ⟨0, by omega⟩) / groups) * t.extent (dims.kernel ⟨1, by omega⟩) +
        Coord.index w (dims.kernel ⟨1, by omega⟩).val
  | ⟨j + 2, h⟩ => (Coord.index o (j + 1) * stride ⟨j, by omega⟩ +
      Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩) /
        inputDilation ⟨j, by omega⟩

/-- The cotangent indices that the kernel coordinate `w` of the weight gradient of `conv` reads at
the output position `o`, by position of `dims.output`. -/
def ConvDims.backwardWeightOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => o.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val
  | ⟨j + 2, _⟩ => Coord.index o (j + 1)

/-- Whether no spatial index `c * stride + k * dilation` that the window cell `k` of the input
gradient of `convTranspose` reads for the input coordinate `c` lies in the low padding. -/
def ConvDims.isTransposeBackwardInputAbovePadLow {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (c : s.Coord)
    (k : (t.convTransposeBackwardInputWindow dims).Coord) : Bool :=
  decide (∀ j : Fin r, padLow j ≤ Coord.index c (dims.input j.succ.succ).val * stride j +
    Coord.index k (j + 1) * dilation j)

/-- The kernel indices that the window cell `k` of the input gradient of `convTranspose` reads for
the input coordinate `c`, by position of `dims.kernel`. -/
def ConvDims.transposeBackwardInputKernelIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (c : s.Coord) (k : (t.convTransposeBackwardInputWindow dims).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => k.1.val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      (s.extent (dims.input ⟨1, by omega⟩) / groups) * (t.extent (dims.kernel ⟨1, by omega⟩) /
        groups) + Coord.index c (dims.input ⟨1, by omega⟩).val %
          (s.extent (dims.input ⟨1, by omega⟩) / groups)
  | ⟨j + 2, _⟩ => Coord.index k (j + 1)

/-- The cotangent indices that the window cell `k` of the input gradient of `convTranspose` reads
for the input coordinate `c`, by position of `dims.transposeOutput`. -/
def ConvDims.transposeBackwardInputOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (groups : Nat) (c : s.Coord)
    (k : (t.convTransposeBackwardInputWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      (s.extent (dims.input ⟨1, by omega⟩) / groups) * t.extent (dims.kernel ⟨0, by omega⟩) +
        k.1.val
  | ⟨j + 2, h⟩ => Coord.index c (dims.input ⟨j + 2, h⟩).val * stride ⟨j, by omega⟩ +
      Coord.index k (j + 1) * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩

/-- Whether no spatial index `c * stride + k * dilation` that the kernel coordinate `w` of the
weight gradient of `convTranspose` reads at the input position `c` lies in the low padding. -/
def ConvDims.isTransposeBackwardWeightAbovePadLow {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (w : t.Coord)
    (c : (s.convTransposeBackwardWeightWindow dims).Coord) : Bool :=
  decide (∀ j : Fin r, padLow j ≤ Coord.index c (j + 1) * stride j +
    Coord.index w (dims.kernel j.succ.succ).val * dilation j)

/-- The input indices that the kernel coordinate `w` of the weight gradient of `convTranspose`
reads at the input position `c`, by position of `dims.input`. -/
def ConvDims.transposeBackwardWeightInputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (w : t.Coord) (c : (s.convTransposeBackwardWeightWindow dims).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => c.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨1, by omega⟩).val /
      (t.extent (dims.kernel ⟨1, by omega⟩) / groups) * (s.extent (dims.input ⟨1, by omega⟩) /
        groups) + Coord.index w (dims.kernel ⟨1, by omega⟩).val %
          (t.extent (dims.kernel ⟨1, by omega⟩) / groups)
  | ⟨j + 2, _⟩ => Coord.index c (j + 1)

/-- The cotangent indices that the kernel coordinate `w` of the weight gradient of `convTranspose`
reads at the input position `c`, by position of `dims.transposeOutput`. -/
def ConvDims.transposeBackwardWeightOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (groups : Nat) (w : t.Coord)
    (c : (s.convTransposeBackwardWeightWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => c.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨1, by omega⟩).val /
      (t.extent (dims.kernel ⟨1, by omega⟩) / groups) * t.extent (dims.kernel ⟨0, by omega⟩) +
        Coord.index w (dims.kernel ⟨0, by omega⟩).val
  | ⟨j + 2, h⟩ => Coord.index c (j + 1) * stride ⟨j, by omega⟩ +
      Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩

/-! ## Bias and its gradient -/

/-- A bias of one entry per output feature broadcasts along the feature axis of the output of
`conv`. -/
theorem ConvDims.broadcastDims_conv {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    BroadcastDims [t.extent (dims.kernel ⟨0, by omega⟩)]
      (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)
      (fun _ => dims.output stride padLow padHigh inputDilation dilation batchGroups
        ⟨1, by omega⟩) where
  strictMono i j hij := by
    have hi := i.isLt
    have hj := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at hi hj
    exact absurd hij (by rw [Fin.lt_def]; omega)
  extent_eq i := Or.inr (by
    rw [extent_conv_output]
    match i with
    | ⟨0, _⟩ => rfl)

/-- A bias of one entry per output feature broadcasts along the feature axis of the output of
`convTranspose`. -/
theorem ConvDims.broadcastDims_convTranspose {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    BroadcastDims [groups * t.extent (dims.kernel ⟨0, by omega⟩)]
      (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)
      (fun _ => dims.transposeOutput stride padLow padHigh outputPadding dilation groups
        ⟨1, by omega⟩) where
  strictMono i j hij := by
    have hi := i.isLt
    have hj := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at hi hj
    exact absurd hij (by rw [Fin.lt_def]; omega)
  extent_eq i := Or.inr (by
    rw [extent_convTranspose_output]
    match i with
    | ⟨0, _⟩ => rfl)

/-- Summing over every axis but `d` leaves the extent of `d`. -/
theorem reduce_otherAxes_singleton (s : Shape) (d : Fin s.rank) :
    s.reduce (s.otherAxes [d]) false = [s.extent d] := by
  have hother : s.otherAxes (s.otherAxes [d]) = s.sortedAxes [d] :=
    List.filter_congr fun a _ => by simp
  rw [reduce, Bool.cond_false, eraseAxes, hother, sortedAxes_singleton]
  rfl

/-- Summing the output of `conv` over every axis but its feature axis leaves one entry per output
feature, the shape of the bias. -/
theorem reduce_conv_otherAxes {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).reduce
        ((s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).otherAxes
          [dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨1, by omega⟩])
        false =
      [t.extent (dims.kernel ⟨0, by omega⟩)] := by
  rw [reduce_otherAxes_singleton, extent_conv_output]
  rfl

/-- Summing the output of `convTranspose` over every axis but its feature axis leaves one entry per
output feature, the shape of the bias. -/
theorem reduce_convTranspose_otherAxes {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).reduce
        ((s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).otherAxes
          [dims.transposeOutput stride padLow padHigh outputPadding dilation groups ⟨1, by omega⟩])
        false =
      [groups * t.extent (dims.kernel ⟨0, by omega⟩)] := by
  rw [reduce_otherAxes_singleton, extent_convTranspose_output]
  rfl

/-! ## Pooling windows -/

/-- The number of pooling windows along one axis of extent `n`: PyTorch's floor or ceil formula
for a window of `kernel` cells spaced by `dilation`, moved by `stride`, over the axis padded by
`padLow` and `padHigh`. In ceil mode the count is rounded up and a last window that starts in the
high padding is dropped, as in PyTorch. An empty axis or kernel, a zero stride, or padding beyond
half the kernel gives no window. We compared the count with torch 2.8.0's `max_pool1d` and
`avg_pool1d` at extents `1` to `8`, kernels `1` to `4`, strides `1` to `3`, equal padding `0` to
`2`, both modes and (for the maximum) dilations `1` to `3`. The counts agree at the 832 and 352
cases torch accepts, and at each of the others torch raises and this gives `0`. -/
def poolExtent (n kernel stride padLow padHigh dilation : Nat) (ceilMode : Bool) : Nat :=
  if n = 0 || kernel = 0 || stride = 0 || padLow > kernel / 2 || padHigh > kernel / 2 then 0
  else if ceilMode then
    if n + padLow + padHigh + (stride - 1) < dilatedKernelExtent kernel dilation then 0
    else
      let count :=
        (n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation) / stride + 1
      if (count - 1) * stride ≥ n + padLow then count - 1 else count
  else windowCount n kernel stride dilation padLow padHigh

/-- A sliding window along each axis of a shape of rank `r`: along axis `a`, windows of
`kernel a` cells spaced by `dilation a`, moved by `stride a` over the axis padded by `padLow a` and
`padHigh a`. Every axis has its own entry, so no axis is listed twice and none lacks a value. An
axis that a pool leaves alone has the unit window (`Window.unit`), one cell moved by one without
padding, which keeps it (`poolExtent_one`). The stride and the dilation are one and the padding
zero unless given, and the padding after an axis is the padding before it unless given, as PyTorch's
`padding` pads both sides alike: the window of a convolution, transpose convolution or pooling
layer is `{ kernel := ![3, 3], padLow := ![1, 1] }`. -/
structure Window (r : Nat) where
  /-- The number of cells of a window along each axis. -/
  kernel : Fin r → Nat
  /-- The step between consecutive windows along each axis. -/
  stride : Fin r → Nat := fun _ => 1
  /-- The padding before each axis. -/
  padLow : Fin r → Nat := fun _ => 0
  /-- The padding after each axis. -/
  padHigh : Fin r → Nat := padLow
  /-- The spacing of the cells of a window along each axis. -/
  dilation : Fin r → Nat := fun _ => 1

namespace Window

/-- The window of one cell moved by one, without padding, along every axis. -/
def unit (r : Nat) : Window r :=
  { kernel := fun _ => 1 }

/-- Whether axis `a` has the unit window. -/
def isUnitAt {r : Nat} (window : Window r) (a : Fin r) : Bool :=
  window.kernel a == 1 && window.stride a == 1 && window.padLow a == 0 &&
    window.padHigh a == 0 && window.dilation a == 1

/-- The trailing axes a pool with this window moves along: those after the longest run of outermost
axes with the unit window, or the last axis when every axis has the unit window, whose one-cell
window keeps each entry. A backend that pools trailing axes folds the axes before these into its
channel axis. -/
def pooledAxes {r : Nat} (window : Window r) : List (Fin r) :=
  (List.finRange r).drop (min ((List.finRange r).takeWhile window.isUnitAt).length (r - 1))

/-- `window` behind a new outermost axis of extent `n`, with the unit window. -/
def cons {n : Nat} {s : Shape} (window : Window s.rank) : Window (Shape.rank (n :: s)) :=
  ⟨Fin.cons 1 window.kernel, Fin.cons 1 window.stride, Fin.cons 0 window.padLow,
    Fin.cons 0 window.padHigh, Fin.cons 1 window.dilation⟩

/-- `window` behind the axes of a leading shape `L`, each with the unit window. -/
def leading {S : Shape} : (L : Shape) → Window S.rank → Window (L ++ S).rank
  | .scalar, window => window
  | .dim _ L, window => (leading L window).cons

/-- `window` over `r` axes, `r` being `d`, as the window of a layer over the `d` spatial axes of a
shape whose rank is `r`. -/
def cast {d r : Nat} (window : Window d) (h : r = d) : Window r :=
  ⟨fun a => window.kernel (Fin.cast h a), fun a => window.stride (Fin.cast h a),
    fun a => window.padLow (Fin.cast h a), fun a => window.padHigh (Fin.cast h a),
    fun a => window.dilation (Fin.cast h a)⟩

end Window

/-- The window of a convolution or a transposed convolution with the dimension numbers `dims`, along
its spatial axes: along axis `i`, the kernel's extent at position `i + 2`, with the stride, the
padding before and after and the dilation of that axis. `ConvDims.check` checks it for a
convolution, and `Op.check` for a transposed convolution, as `Op.checkWindow` checks a pooling's. -/
def ConvDims.window {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh dilation : Fin r → Nat) : Window r :=
  ⟨fun i => t.extent (dims.kernel ⟨i.val + 2, by omega⟩), stride, padLow, padHigh, dilation⟩

end TorchLean.Shape

namespace TorchLean.Op

/-- The window of a pooling or of a convolution's spatial axes (`Shape.ConvDims.window`): every
kernel extent, stride and dilation positive. -/
def checkWindow {r : Nat} (label : String) (window : Shape.Window r) :
    Except String Unit := do
  if (List.finRange r).any (window.kernel · = 0) then
    throw s!"autograd: {label} requires kernel_size > 0 on every axis"
  if (List.finRange r).any (window.stride · = 0) then
    throw s!"autograd: {label} requires stride > 0 on every axis"
  if (List.finRange r).any (window.dilation · = 0) then
    throw s!"autograd: {label} requires dilation > 0 on every axis"

end TorchLean.Op

namespace TorchLean.Shape

/-- A convolution geometry that `conv` and its gradients accept, PyTorch's and XLA's conditions:
positive kernel extents, strides, input dilations and dilations along every spatial axis, positive
`groups` dividing the kernel's output features `O` with an input of `groups` times the kernel's
input features, and positive `batchGroups` dividing `O` and the input's batch. Every extent may be
zero otherwise. `ConvDims.check` decides it with a message for the first condition that fails
(`ConvDims.check_eq_ok`). -/
structure ConvDims.Valid {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) : Prop where
  /-- Every spatial kernel extent is positive. -/
  kernel_pos : ∀ j : Fin r, 0 < t.extent (dims.kernel ⟨j.val + 2, by omega⟩)
  /-- Every stride is positive. -/
  stride_pos : ∀ j, 0 < stride j
  /-- Every dilation is positive. -/
  dilation_pos : ∀ j, 0 < dilation j
  /-- Every input dilation is positive. -/
  inputDilation_pos : ∀ j, 0 < inputDilation j
  /-- There is at least one feature group. -/
  groups_pos : 0 < groups
  /-- The feature groups divide the kernel's output features. -/
  groups_dvd : groups ∣ t.extent (dims.kernel ⟨0, by omega⟩)
  /-- The input has `groups` times the kernel's input features. -/
  features : groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩)
  /-- There is at least one batch group. -/
  batchGroups_pos : 0 < batchGroups
  /-- The batch groups divide the kernel's output features. -/
  batchGroups_dvd : batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩)
  /-- The batch groups divide the input's batch. -/
  batchGroups_dvd_batch : batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩)

instance {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    Decidable (dims.Valid stride inputDilation dilation groups batchGroups) :=
  decidable_of_iff ((∀ j : Fin r, 0 < t.extent (dims.kernel ⟨j.val + 2, by omega⟩)) ∧
      (∀ j, 0 < stride j) ∧ (∀ j, 0 < dilation j) ∧ (∀ j, 0 < inputDilation j) ∧ 0 < groups ∧
      groups ∣ t.extent (dims.kernel ⟨0, by omega⟩) ∧
      groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩) ∧
      0 < batchGroups ∧ batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩) ∧
      batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩))
    ⟨fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
        h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2⟩,
      fun v => ⟨v.kernel_pos, v.stride_pos, v.dilation_pos, v.inputDilation_pos, v.groups_pos,
        v.groups_dvd, v.features, v.batchGroups_pos, v.batchGroups_dvd, v.batchGroups_dvd_batch⟩⟩

/-- The check of a convolution geometry, `ConvDims.Valid` with a message for the first condition
that fails: the window of the spatial axes (`Op.checkWindow`), the input dilation, then the feature
groups and the batch groups. `label` names the operator. -/
def ConvDims.check {s t : Shape} {r : Nat} (label : String) (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    Except String Unit := do
  Op.checkWindow label (dims.window stride (fun _ => 0) (fun _ => 0) dilation)
  unless ∀ j, 0 < inputDilation j do
    throw s!"autograd: {label} requires input dilation > 0 on every axis"
  unless 0 < groups do throw s!"{label}: groups must be positive"
  unless groups ∣ t.extent (dims.kernel ⟨0, by omega⟩) do
    throw s!"{label}: groups must divide the kernel's output features"
  unless groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩) do
    throw s!"{label}: the input's features must be groups times the kernel's input features"
  unless 0 < batchGroups do throw s!"{label}: batch groups must be positive"
  unless batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩) do
    throw s!"{label}: batch groups must divide the kernel's output features"
  unless batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩) do
    throw s!"{label}: batch groups must divide the input's batch"

private theorem bind_eq_ok {x : Except String Unit} {f : Unit → Except String Unit} :
    x >>= f = .ok () ↔ x = .ok () ∧ f () = .ok () := by
  rcases x with _ | ⟨⟩
  · exact ⟨nofun, fun h => nomatch h.1⟩
  · exact (and_iff_right rfl).symm

private theorem throw_bind {m : String} {f : Unit → Except String Unit} :
    (throw m : Except String Unit) >>= f = throw m :=
  rfl

private theorem ite_throw_eq_ok {c : Prop} [Decidable c] {m : String} {e : Except String Unit} :
    (if c then throw m else e) = .ok () ↔ ¬c ∧ e = .ok () := by
  by_cases h : c
  · simp only [h, ite_true, not_true, false_and, iff_false]; nofun
  · simp only [h, ite_false, not_false_eq_true, true_and]

private theorem ite_eq_ok_throw {c : Prop} [Decidable c] {m : String} {e : Except String Unit} :
    (if c then e else throw m) = .ok () ↔ c ∧ e = .ok () := by
  by_cases h : c
  · simp only [h, ite_true, true_and]
  · simp only [h, ite_false, false_and, iff_false]; nofun

/-- `ConvDims.check` passes exactly on a valid geometry. -/
theorem ConvDims.check_eq_ok {s t : Shape} {r : Nat} (label : String) (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    dims.check label stride inputDilation dilation groups batchGroups = .ok () ↔
      dims.Valid stride inputDilation dilation groups batchGroups := by
  have hp : (pure () : Except String Unit) = .ok () ↔ True := iff_of_true rfl trivial
  simp only [check, Op.checkWindow, window, throw_bind, bind_eq_ok, ite_throw_eq_ok,
    ite_eq_ok_throw, List.any_eq_true, List.mem_finRange, true_and, not_exists, hp, and_true]
  have pos {n : Nat} (h : ¬decide (n = 0) = true) : 0 < n :=
    Nat.pos_of_ne_zero fun h0 => h (decide_eq_true h0)
  have ne {n : Nat} (h : 0 < n) : ¬decide (n = 0) = true := fun h0 => h.ne' (of_decide_eq_true h0)
  exact ⟨fun ⟨⟨a, b, c⟩, d, e, f, g, h, i, j⟩ =>
      ⟨fun x => pos (a x), fun x => pos (b x), fun x => pos (c x), d, e, f, g, h, i, j⟩,
    fun v => ⟨⟨fun x => ne (v.kernel_pos x), fun x => ne (v.stride_pos x),
      fun x => ne (v.dilation_pos x)⟩, v.inputDilation_pos, v.groups_pos, v.groups_dvd,
      v.features, v.batchGroups_pos, v.batchGroups_dvd, v.batchGroups_dvd_batch⟩⟩

/-- The output shape of `pool`: `poolExtent` along each axis, with the window of that axis. -/
def pool (s : Shape) (window : Window s.rank) (ceilMode : Bool) : Shape :=
  List.ofFn fun a =>
    poolExtent (s.extent a) (window.kernel a) (window.stride a) (window.padLow a)
      (window.padHigh a) (window.dilation a) ceilMode

/-- The cells of a window of `pool`: its kernel extent along each axis. -/
def poolWindow (s : Shape) (window : Window s.rank) : Shape :=
  List.ofFn window.kernel

/-- The position along axis `a` of the padded input of the window cell `k` of the output
coordinate `o`: `o * stride + k * dilation`. -/
def poolPosition {s : Shape} (window : Window s.rank) (ceilMode : Bool)
    (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) (a : Fin s.rank) : Nat :=
  Coord.index o a.val * window.stride a + Coord.index k a.val * window.dilation a

/-- An output position of `poolExtent` comes from a nonempty kernel, and its window starts inside
the padded input. -/
theorem kernel_ne_zero_and_mul_stride_lt_of_lt_poolExtent
    {n kernel stride padLow padHigh dilation out : Nat} {ceilMode : Bool}
    (h : out < poolExtent n kernel stride padLow padHigh dilation ceilMode) :
    kernel ≠ 0 ∧ out * stride < n + padLow + padHigh := by
  have valid : ¬(n = 0 || kernel = 0 || stride = 0 || padLow > kernel / 2 ||
      padHigh > kernel / 2) = true → kernel ≠ 0 ∧ stride ≠ 0 ∧
        1 ≤ dilatedKernelExtent kernel dilation := by
    intro hA
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hA
    refine ⟨hA.1.1.1.2, hA.1.1.2, ?_⟩
    unfold dilatedKernelExtent
    simp only [hA.1.1.1.2, ite_false]
    omega
  unfold poolExtent at h
  split_ifs at h with hA hC hB
  · omega
  · omega
  · obtain ⟨hk, hs, heff⟩ := valid hA
    refine ⟨hk, ?_⟩
    generalize hq : (n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation) /
      stride = q at h
    have h1 : q * stride ≤
        n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation :=
      hq ▸ Nat.div_mul_le_self _ _
    dsimp only at h
    simp only [Nat.add_sub_cancel] at h
    split_ifs at h with hD
    · have h2 := Nat.mul_le_mul_right stride (show out + 1 ≤ q by omega)
      rw [Nat.add_mul, one_mul] at h2
      omega
    · have h2 := Nat.mul_le_mul_right stride (show out ≤ q by omega)
      omega
  · obtain ⟨hk, hs, heff⟩ := valid hA
    refine ⟨hk, ?_⟩
    unfold windowCount at h
    dsimp only at h
    split_ifs at h with hB
    · omega
    · have h1 := Nat.div_mul_le_self
        (n + padLow + padHigh - dilatedKernelExtent kernel dilation) stride
      have h2 := Nat.mul_le_mul_right stride (show out ≤
        (n + padLow + padHigh - dilatedKernelExtent kernel dilation) / stride by omega)
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hB
      omega

end TorchLean.Shape
