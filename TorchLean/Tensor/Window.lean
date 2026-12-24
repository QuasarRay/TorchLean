/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window.Conv
public import TorchLean.Tensor.Window.Pool
public import TorchLean.Tensor.Window.Table
import TorchLean.Tensor.Einops.Ops.Axes

/-!
# Convolution and pooling on any axes

`conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid` is XLA's
`ConvGeneralDilated` at any number `r` of spatial axes. The dimension numbers `dims` say which
axes of the input hold the batch, the features and the window, and which axes of the kernel hold
its output and input features and the window. `valid` proves the geometry is one XLA and torch
accept (`Shape.ConvDims.Valid`), which `Shape.ConvDims.check` decides with a message. The output
keeps the layout of the input. Each output entry is one left fold from zero over the kernel's input
features and then its window in row-major order, and each step adds `xv * w _`, where `xv` is the
input entry under the window cell or zero at a padding or input-dilation hole. That is the default
of a last argument `schedule` (`ConvSchedule`); in the schedule `ConvSchedule.reproducible fma` an
entry is instead TorchLean's reproducible matrix product of the window and the kernel row with the
multiply-add `fma` (`FloatLib.Numerics.BlockedDot.kernelEntry`), which the CUDA backend computes for
`Session.Config.reproducibleConv`, and over a commutative semiring the two are the same
(`conv_reproducible_eq`). `conv` is `convWith` with the entry of its schedule
(`ConvSchedule.entry`); `convWith` takes any geometry, valid or not, and any reduction of the window
and the kernel row of an output entry, so its results hold without `valid`.

`convTranspose` is PyTorch's transposed convolution with the same dimension numbers, and
`pool op x window ceilMode` is PyTorch's pooling (`ReduceWindow` for sums, maxima and minima, and
the average with or without the padding in the count). `window : Shape.Window s.rank` gives every
axis its kernel, stride, low and high padding and dilation; an axis with the unit window is kept,
so no axis plays the role of a channel. A last argument `order` (`ReduceOrder`, the left fold by
default) is the order in which a sum or an average adds its window (`poolSum`).
`smoothMaxPool` is a log-sum-exp over each window of `pool`, and `adaptivePool` is PyTorch's
adaptive pooling into `outputSize a` bins along each axis `a`, with the same `order`. Both pools
add a window with `windowSum` and select the extremum of a window with `poolSelect`. Both
convolutions have input and kernel gradients, those of `conv` at every geometry of its forward,
and `pool` and `smoothMaxPool` have directional derivatives and input gradients.

We wrote `conv` by hand from the `ConvGeneralDilated` section of XLA's operation semantics
(`https://openxla.org/xla/operation_semantics`), and `convTranspose` and `pool` from the PyTorch
2.8 pages of `torch.nn.ConvTranspose1d`, `torch.nn.MaxPool1d` and `torch.nn.AvgPool1d`. The
adaptive bins are ATen's `start_index` and `end_index` (`aten/src/ATen/native/AdaptivePooling.h`
at v2.8.0). A maximum pool selects the last NaN of a window, or its first extremum when it holds
no NaN, as torch 2.8.0 does, with two differences. We put `-0` below `0`, and torch keeps whichever
comes first: on `[-0, 0]` its `max_pool1d` and `adaptive_max_pool1d` give `-0` at index `0`, and
we give `0` at index `1`. A window of padding only gives `0`, where torch's `max_pool1d` gives
`-inf` (`[5, 7]` with kernel 2, stride 1, padding 1 and dilation 3).
Over two axes torch's adaptive average divides a bin's sum by each bin
extent in turn, where `adaptivePool` divides once by the cell count. A binary32 `6 × 6` input of
zeros with a `5` at a corner, pooled to `2 × 2`, gives `(5 / 3) / 3 = 0.55555552` in torch and
`5 / 9 = 0.5555556` here.

* `Shape.ConvDims` holds the dimension numbers and `ConvDims.channelsFirst` PyTorch's layout.
* `Shape.conv`, `Shape.convTranspose` and `Shape.pool` are the output shapes.
* `conv_apply`, `convTranspose_apply` and the `pool_*_apply` lemmas read an output entry as its
  fold, `conv_reproducible_apply` reads one in the reproducible schedule, and `convWith_apply`
  reads one of `convWith` at any geometry.
* `poolIndices_rel` and `pool_rel` carry a relation between the entries of two tensors that every
  choice of `pool.isWinner` keeps to the entries maximum and minimum pools select.
* Compiled code reads the input of a convolution or a pool through the window table of its
  geometry (`Shape.WindowAxes.table`, `TorchLean/Tensor/Window/Table.lean`), the flat offset under
  every cell of every window with one sentinel at the padding and the holes, computed once per
  geometry. `convFast` and `convBackwardWeightFast` read the table of `convAxes`
  (`convInput_eq_table`, `backwardWeightInput_eq_table`), `convBackwardInputFast` reads its source
  table (`convBackwardInput_step`), and `poolBackwardFast` adds into the input through the table of
  the pool (`poolBackwardFast.addAt_table`), each by a `@[csimp]` theorem; `pool` and `poolJVP`
  bind their `poolIndices` tensor once, outside the entries.

The definitions are in `TorchLean/Tensor/Window/Geometry.lean` (shapes and dimension numbers),
`Window/Conv.lean` (convolutions and their gradients) and `Window/Pool.lean` (pools, with the
compiled `poolIndices` and `pool`); this module reads their entries and holds the compiled paths.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank rank_eq_length size_eq_prod)

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s t : Shape}

/-! ## Reading the operators -/

section Reads

variable {r : Nat}

/-- `convInput` reads the input at `convSource`, and is zero at a hole. -/
theorem convInput_eq_convSource [Zero α] (x : Tensor α s) (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o k =
      match convSource dims stride padLow padHigh inputDilation dilation groups batchGroups o k with
      | none => 0
      | some c => x c :=
  rfl

/-- `convTransposeInput` reads the input at `convTransposeSource`, and is zero where no input
entry lands. -/
theorem convTransposeInput_eq_convTransposeSource [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) :
    convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o k =
      match convTransposeSource dims stride padLow padHigh outputPadding dilation groups o k with
      | none => 0
      | some c => x c :=
  rfl

/-- `getPositionsOrZero` reads `x` at `Shape.Coord.ofIndices? e index`, and is zero at `none`. -/
theorem getPositionsOrZero_eq_ofIndices? [Zero α] (x : Tensor α s) {n : Nat}
    (e : Fin n ≃ Fin s.rank)
    (index : Fin n → Nat) :
    getPositionsOrZero x e index =
      match Shape.Coord.ofIndices? e index with
      | none => 0
      | some c => x c :=
  rfl

/-- An entry of the input gradient of `conv` is its fold over the group's output features and the
window. -/
theorem convBackwardInput_apply [Add α] [Mul α] [Zero α] (w : Tensor α t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (c : s.Coord) :
    convBackwardInput w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
      dy c =
      (List.finRange (Shape.size (t.convBackwardInputWindow dims groups))).foldl
        (fun acc i =>
          if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero dy
                (dims.output stride padLow padHigh inputDilation dilation batchGroups)
                (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups
                  batchGroups c (Shape.Coord.unlinearize i)) *
              getPositionsOrZero w dims.kernel
                (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i))
          else acc + 0)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the weight gradient of `conv` is its fold over the output's batch and spatial
positions. -/
theorem convBackwardWeight_apply [Add α] [Mul α] [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (w : t.Coord) :
    convBackwardWeight x dims stride padLow padHigh inputDilation dilation groups batchGroups valid
      dy w =
      (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
          inputDilation dilation batchGroups))).foldl
        (fun acc i =>
          acc +
            (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups
                w (Shape.Coord.unlinearize i) then
              getPositionsOrZero x dims.input
                (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
                  batchGroups w (Shape.Coord.unlinearize i))
            else 0) *
              getPositionsOrZero dy
                (dims.output stride padLow padHigh inputDilation dilation batchGroups)
                (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
                  batchGroups w (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ w

/-- An entry of the input gradient of `convTranspose` is its fold over the kernel's output features
and window. -/
theorem convTransposeBackwardInput_apply [Add α] [Mul α] [Zero α] (w : Tensor α t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups))
    (c : s.Coord) :
    convTransposeBackwardInput w dims stride padLow padHigh outputPadding dilation groups dy c =
      (List.finRange (Shape.size (t.convTransposeBackwardInputWindow dims))).foldl
        (fun acc i =>
          if dims.isTransposeBackwardInputAbovePadLow stride padLow dilation c
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero w dims.kernel
                (dims.transposeBackwardInputKernelIndex groups c (Shape.Coord.unlinearize i)) *
              getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
                (dims.transposeBackwardInputOutputIndex stride padLow dilation groups c
                  (Shape.Coord.unlinearize i))
          else acc)
        0 := by
  rw [convTransposeBackwardInput, Tensor.get_ofCoordFn]
  congr 1
  funext acc i
  simp only [Shape.ConvDims.isTransposeBackwardInputAbovePadLow, decide_eq_true_eq]
  split_ifs <;> congr 2

/-- An entry of the weight gradient of `convTranspose` is its fold over the batch and input
positions. -/
theorem convTransposeBackwardWeight_apply [Add α] [Mul α] [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups))
    (w : t.Coord) :
    convTransposeBackwardWeight x dims stride padLow padHigh outputPadding dilation groups dy w =
      (List.finRange (Shape.size (s.convTransposeBackwardWeightWindow dims))).foldl
        (fun acc i =>
          if dims.isTransposeBackwardWeightAbovePadLow stride padLow dilation w
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero x dims.input
                (dims.transposeBackwardWeightInputIndex groups w (Shape.Coord.unlinearize i)) *
              getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
                (dims.transposeBackwardWeightOutputIndex stride padLow dilation groups w
                  (Shape.Coord.unlinearize i))
          else acc)
        0 := by
  rw [convTransposeBackwardWeight, Tensor.get_ofCoordFn]
  congr 1
  funext acc i
  simp only [Shape.ConvDims.isTransposeBackwardWeightAbovePadLow, decide_eq_true_eq]
  split_ifs <;> congr 2

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- `poolInput` is the input entry at `poolSource`, or zero in the padding. -/
theorem poolInput_def (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) :
    poolInput x o k =
      match poolSource o k with
      | none => 0
      | some c => x c :=
  rfl

/-- An entry of the gradient of a maximum pool adds the cotangent entries whose window selected
it. -/
theorem poolBackward_max_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .max x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices true x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of a minimum pool adds the cotangent entries whose window selected
it. -/
theorem poolBackward_min_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .min x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices false x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of a sum pool adds the cotangent entry of every window containing
it, once for each of its cells there. -/
theorem poolBackward_sum_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .sum x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then acc + dy (Shape.Coord.unlinearize i)
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of an average pool adds the cotangent entry of every window containing
it divided by the window's count. -/
theorem poolBackward_avg_apply (countIncludePad : Bool) (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward (.avg countIncludePad) x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then
                acc + Algebraic.divNat (dy (Shape.Coord.unlinearize i))
                  (poolCount countIncludePad (Shape.Coord.unlinearize i))
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- The pivot of a smooth maximum pool is its fold over the window. -/
theorem smoothMaxPoolPivot_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolPivot beta x o =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun pivot i =>
          if beta > 0 then Max.max pivot (poolInput x o (Shape.Coord.unlinearize i))
          else Min.min pivot (poolInput x o (Shape.Coord.unlinearize i)))
        (if h : 0 < Shape.size (s.poolWindow window) then
          poolInput x o (Shape.Coord.unlinearize ⟨0, h⟩)
        else 0) :=
  rfl

/-- The shift of a smooth maximum pool is its pivot, or zero when the pivot is infinite. -/
theorem smoothMaxPoolShift_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolShift beta x o =
      if Algebraic.isInf (smoothMaxPoolPivot beta x o) then 0 else smoothMaxPoolPivot beta x o :=
  rfl

/-- The sum of shifted exponentials of a smooth maximum pool is its fold over the window. -/
theorem smoothMaxPoolSum_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (shift : α) : smoothMaxPoolSum beta x o shift =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + MathFunctions.exp (beta *
          (poolInput x o (Shape.Coord.unlinearize i) - shift)))
        0 :=
  rfl

/-- An entry of the directional derivative of a smooth maximum pool is its weighted fold over the
window. -/
theorem smoothMaxPoolJVP_apply (beta : α) (x dx : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolJVP beta x dx window ceilMode o =
      let pivot := smoothMaxPoolPivot beta x o
      let sum := smoothMaxPoolSum beta x o pivot
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + (MathFunctions.exp (beta *
            (poolInput x o (Shape.Coord.unlinearize i) - pivot)) / sum) *
          poolInput dx o (Shape.Coord.unlinearize i))
        0 :=
  Tensor.get_ofCoordFn _ o

/-- An entry of the gradient of a smooth maximum pool is its fold over the windows containing it. -/
theorem smoothMaxPoolBackward_apply (beta : α) (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    smoothMaxPoolBackward beta x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          let o := Shape.Coord.unlinearize i
          let pivot := smoothMaxPoolPivot beta x o
          let sum := smoothMaxPoolSum beta x o pivot
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource o (Shape.Coord.unlinearize j) = some c then
                acc + dy o * (MathFunctions.exp (beta *
                  (poolInput x o (Shape.Coord.unlinearize j) - pivot)) / sum)
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

end Reads

/-! ## The pool gradient in one pass

`poolBackward` states each entry by itself. Run as written, the gradient searches every output for
each input coordinate. The `@[csimp]` theorem below runs it as `poolBackwardFast`, which builds
`poolIndices` once and adds each entry of the cotangent into its window in one pass over the
output. -/

section PoolFast

variable [Context α]

/-- Add `value` into the row-major entry of `target` in `acc`, if there is a target. -/
def poolBackwardFast.addInto (acc : Array α) (target : Option s.Coord) (value : α) : Array α :=
  match target with
  | none => acc
  | some c => acc.modify (Shape.Coord.linearize c) (· + value)

omit [Storage α] in
/-- `poolBackwardFast.addInto` adds `value` to the entry of `c` exactly when the target is `c`. -/
private theorem poolBackwardFast.getElem?_addInto (acc : Array α)
    (target : Option s.Coord) (value : α)
    (c : s.Coord) :
    (poolBackwardFast.addInto acc target value)[(Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        if target = some c then a + value else a := by
  cases target with
  | none => simp [poolBackwardFast.addInto]
  | some t =>
    by_cases h : t = c
    · subst h
      simp [poolBackwardFast.addInto, Array.getElem?_modify]
    · have hne : (Shape.Coord.linearize t : Nat) ≠ Shape.Coord.linearize c :=
        fun e => h (Shape.Coord.linearize_injective (Fin.ext e))
      simp [poolBackwardFast.addInto, Array.getElem?_modify, hne, h]

/-- An entry of a left fold whose every step acts on that entry by `cell` is the fold of `cell`. -/
private theorem getElem?_foldl_of_step {β γ : Type} (k : Nat) (step : Array γ → β → Array γ)
    (cell : γ → β → γ) (hstep : ∀ acc b, (step acc b)[k]? = acc[k]?.map fun a => cell a b)
    (l : List β) (acc : Array γ) :
    (l.foldl step acc)[k]? = acc[k]?.map fun a => l.foldl cell a := by
  induction l generalizing acc with
  | nil => simp
  | cons b l ih => simp [ih, hstep, Option.map_map, Function.comp_def]

omit [Storage α] in
/-- An entry of a fold of `poolBackwardFast.addInto` adds, in order, the values whose target is its
coordinate. -/
private theorem poolBackwardFast.getElem?_foldl_addInto {β : Type}
    (target : β → Option s.Coord) (value : β → α)
    (c : s.Coord) (l : List β) (acc : Array α) :
    (l.foldl (fun acc b => poolBackwardFast.addInto acc (target b) (value b)) acc)[
        (Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        l.foldl (fun a b => if target b = some c then a + value b else a) a :=
  getElem?_foldl_of_step _ _ _
      (fun acc b => poolBackwardFast.getElem?_addInto acc (target b) (value b) c) l acc

omit [Storage α] in
/-- An entry of a nested fold of `poolBackwardFast.addInto` adds, in order, the values whose
target is its coordinate. -/
private theorem poolBackwardFast.getElem?_foldl_foldl_addInto {β δ : Type}
    (target : β → δ → Option s.Coord)
    (value : β → α) (c : s.Coord) (l : List β) (m : List δ) (acc : Array α) :
    (l.foldl (fun acc b =>
    m.foldl (fun acc d => poolBackwardFast.addInto acc (target b d) (value b)) acc) acc)[
        (Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        l.foldl (fun a b => m.foldl (fun a d => if target b d = some c then a + value b else a) a)
          a :=
  getElem?_foldl_of_step _ _ _
    (fun acc b => poolBackwardFast.getElem?_foldl_addInto (target b) (fun _ => value b) c m acc) l
        acc

/-- Add `value` into the entry of flat index `e` of `acc`, if `e` is below `size`. -/
def poolBackwardFast.addAt (size : Nat) (acc : Array α) (e : Nat) (value : α) : Array α :=
  if e < size then acc.modify e (· + value) else acc

omit [Storage α] in
/-- At the table entry of a window and a cell, `addAt` adds into the input coordinate under the
cell, and skips the padding. -/
theorem poolBackwardFast.addAt_table {window : Shape.Window s.rank} {ceilMode : Bool}
    (acc : Array α) (i : Fin (Shape.size (s.pool window ceilMode)))
    (j : Fin (Shape.size (s.poolWindow window))) (value : α) :
    poolBackwardFast.addAt (Shape.size s) acc
        (((poolAxes s window ceilMode).table (Shape.size s)).getD
          (i.val * Shape.size (s.poolWindow window) + j.val) (Shape.size s)) value =
      poolBackwardFast.addInto acc
        (poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j)) value := by
  have he := poolSource_eq_table (window := window) (ceilMode := ceilMode)
    (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j)
  rw [Shape.Coord.linearize_unlinearize, Shape.Coord.linearize_unlinearize] at he
  rw [he]
  cases poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) with
  | none => simp [poolBackwardFast.addAt, poolBackwardFast.addInto]
  | some c =>
    simp [poolBackwardFast.addAt, poolBackwardFast.addInto, (Shape.Coord.linearize c).isLt]

/-- `poolBackward` in one pass over the output. Each entry of `dy` is added into the coordinate its
window selected for a maximum or minimum pool, and into every input coordinate of its window for a
sum or average pool, in the order of `poolBackward`. -/
def poolBackwardFast (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  let outputs := List.finRange (Shape.size (s.pool window ceilMode))
  let cells := List.finRange (Shape.size (s.poolWindow window))
  let sizeX := Shape.size s
  let cellCount := Shape.size (s.poolWindow window)
  let table := (poolAxes s window ceilMode).memoTable sizeX
  let zeros : Array α := Array.replicate (Shape.size s) 0
  let sums := match op with
    | .max =>
        let selected := poolIndices true x window ceilMode
        outputs.foldl (fun acc i =>
          poolBackwardFast.addInto acc (selected (Shape.Coord.unlinearize i))
              (dy (Shape.Coord.unlinearize i)))
          zeros
    | .min =>
        let selected := poolIndices false x window ceilMode
        outputs.foldl (fun acc i =>
          poolBackwardFast.addInto acc (selected (Shape.Coord.unlinearize i))
              (dy (Shape.Coord.unlinearize i)))
          zeros
    | .sum =>
        outputs.foldl (fun acc i =>
          let value := dy (Shape.Coord.unlinearize i)
          cells.foldl (fun acc (j : Fin (Shape.size (s.poolWindow window))) =>
            poolBackwardFast.addAt sizeX acc (table.getD (i.val * cellCount + j.val) sizeX) value)
            acc) zeros
    | .avg countIncludePad =>
        let counts := poolCounts s window ceilMode countIncludePad
        outputs.foldl (fun acc i =>
          let share := Algebraic.divNat (dy (Shape.Coord.unlinearize i)) (counts.getD i.val 0)
          cells.foldl (fun acc (j : Fin (Shape.size (s.poolWindow window))) =>
            poolBackwardFast.addAt sizeX acc (table.getD (i.val * cellCount + j.val) sizeX) share)
            acc) zeros
  Tensor.ofFlatFn fun k => sums.getD k 0

/-- `poolBackward` runs as `poolBackwardFast`. -/
@[csimp] theorem poolBackward_eq_poolBackwardFast : @poolBackward = @poolBackwardFast := by
  funext α _ s _ op x window ceilMode dy
  apply Tensor.ext
  intro c
  have hzero : (Array.replicate (Shape.size s) (0 : α))[(Shape.Coord.linearize c : Nat)]? =
      some 0 := by
    simp
  cases op with
  | max =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_addInto, hzero, Option.map_some, Option.getD_some,
          poolBackward_max_apply]
  | min =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_addInto, hzero, Option.map_some, Option.getD_some,
          poolBackward_min_apply]
  | sum =>
    simp only [poolBackwardFast, Shape.WindowAxes.memoTable_eq, poolBackwardFast.addAt_table]
    simp only [Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_foldl_addInto, hzero, Option.map_some, Option.getD_some,
      poolBackward_sum_apply]
  | avg countIncludePad =>
    have hcount (i : Fin (Shape.size (s.pool window ceilMode))) :
        (poolCounts s window ceilMode countIncludePad).getD i.val 0 =
          poolCount countIncludePad (window := window) (Shape.Coord.unlinearize i) := by
      rw [← poolCounts_getD, Shape.Coord.linearize_unlinearize]
    simp only [poolBackwardFast, Shape.WindowAxes.memoTable_eq, poolBackwardFast.addAt_table,
      hcount]
    simp only [Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_foldl_addInto, hzero, Option.map_some, Option.getD_some,
      poolBackward_avg_apply]

end PoolFast

/-! ## Convolution and its gradients through window tables

`conv`, `convBackwardInput` and `convBackwardWeight` read each entry through coordinates of shapes
computed from the dimension numbers. The `@[csimp]` theorems below run them as `convFast`,
`convBackwardInputFast` and `convBackwardWeightFast`. Each computes the window table of its geometry
once per call (`Shape.WindowAxes.table`, kept per process by `Shape.Positions.memo`): the flat
offset of the input entry under every cell of every window, along the spatial axes, with one
sentinel for the padding and the input-dilation holes. An output entry then adds its products at
flat offsets, the same fold as in the operator it computes, step for step. -/

section ConvFast

variable {r : Nat}

/-- The row-major index of `Shape.Coord.ofPositions e f` adds each index times the stride of its
axis. -/
private theorem linearize_ofPositions_val {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) :
    (Shape.Coord.linearize (Shape.Coord.ofPositions e f)).val =
      (List.ofFn fun p => (f p).val * s.stride (e p)).sum := by
  rw [Shape.Coord.linearize_val_eq_sum, List.sum_ofFn, ← Equiv.sum_comp e]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Shape.Coord.val_get, Shape.Coord.index_ofPositions]

/-- An index `f` below `O`, taken to the start of its group of `O / G` (for `G` dividing `O`) times
`n`, plus an index below `n`, is below `G * n`. -/
private theorem group_index_lt {f O G n j : Nat} (hf : f < O) (hG : G ∣ O) (hj : j < n) :
    f / (O / G) * n + j < G * n := by
  obtain ⟨q, rfl⟩ := hG
  have hG0 : 0 < G := Nat.pos_of_ne_zero fun h => by simp [h] at hf
  have hq : 0 < q := Nat.pos_of_ne_zero fun h => by simp [h] at hf
  rw [Nat.mul_div_cancel_left _ hG0]
  have hfq : f / q < G := (Nat.div_lt_iff_lt_mul hq).mpr hf
  calc f / q * n + j < f / q * n + n := by omega
    _ = (f / q + 1) * n := by rw [Nat.succ_mul]
    _ ≤ G * n := Nat.mul_le_mul_right _ hfq

/-- `weightedIndex` with `axesIndex` reads the flat index of a coordinate `d` whose indices are
those of `c` along the axes `axes i`. -/
theorem weightedIndex_axesIndex_ofFn {s : Shape} {r : Nat} (axes : Fin r → Fin s.rank) {w : Shape}
    (hw : w = List.ofFn fun i => s.extent (axes i)) (c : s.Coord) (d : w.Coord)
    (h : ∀ i : Fin r, Shape.Coord.index d i.val = Shape.Coord.index c (axes i).val) :
    Shape.weightedIndex (Shape.axesIndex (List.ofFn axes)) (Shape.Coord.linearize c).val =
      (Shape.Coord.linearize d).val := by
  have hw' : w = (List.ofFn axes).map s.extent := by rw [hw, List.map_ofFn]; rfl
  subst hw'
  rw [Shape.weightedIndex_axesIndex]
  congr 2
  apply Shape.Coord.ext_val
  intro k
  have hk : k.val < r := by simpa [Shape.rank_eq_length] using k.isLt
  rw [Shape.Coord.val_get, Shape.Coord.val_get, h ⟨k.val, hk⟩,
    Einops.OpTable.index_coordEquiv_symm, dite_eq_left (by simpa using hk), Shape.Coord.val_get]
  simp

/-- The spatial window geometry of a convolution: along spatial axis `i`, the input axis at
position `i + 2`, the output's extent there, the kernel's extent there, the stride, the low padding,
the dilation and the input dilation. -/
def convAxes (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Shape.WindowAxes r where
  extent i := s.extent (dims.input ⟨i.val + 2, by omega⟩)
  inputStride i := s.stride (dims.input ⟨i.val + 2, by omega⟩)
  outExtent i := Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
    ⟨i.val + 2, by omega⟩
  kernel i := t.extent (dims.kernel ⟨i.val + 2, by omega⟩)
  step := stride
  padLow := padLow
  dilation := dilation
  inputDilation := inputDilation

/-- The spatial part of an output coordinate of `conv`, as a window of `convAxes`. -/
def convWindowOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).windows.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.windows, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index o (dims.input ⟨i.val + 2, by omega⟩).val, by
      have h1 := Shape.index_conv_lt dims o ⟨i.val + 2, by omega⟩
      have h2 : Shape.extent
          (Shape.WindowAxes.windows
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
            ⟨i.val + 2, by omega⟩ := by
        simp only [Shape.WindowAxes.windows, Shape.extent, List.getElem_ofFn, convAxes]
      rw [h2]
      exact h1⟩

/-- The flat index of the window of `convAxes` that an output entry of `conv` lies at, from the flat
index of the entry (`linearize_convWindowOf`). -/
def convWindowIndex (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    List (Nat × Nat) :=
  Shape.axesIndex (List.ofFn fun i : Fin r =>
    dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨i.val + 2, by omega⟩)

/-- The flat index of the spatial part of an output coordinate of `conv` is the weighted index of
the coordinate's own with `convWindowIndex`. -/
theorem linearize_convWindowOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    (Shape.Coord.linearize (convWindowOf o)).val =
      Shape.weightedIndex
        (convWindowIndex dims stride padLow padHigh inputDilation dilation batchGroups)
        (Shape.Coord.linearize o).val := by
  refine (weightedIndex_axesIndex_ofFn _ ?_ o _ fun i => ?_).symm
  · simp only [Shape.extent_conv_output]
    rfl
  · rw [convWindowOf, Shape.Coord.index_ofFun, dite_eq_left (by
      simp [Shape.WindowAxes.windows, Shape.rank_eq_length])]
    rfl

/-- The spatial part of a window cell of `conv`, as a cell of `convAxes`. -/
def convCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (k : (t.convWindow dims).Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).cells.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.cells, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index k (i.val + 1), by
      have h1 := Shape.Coord.index_lt_ofFn (fun p : Fin (r + 1) => t.extent (dims.kernel p.succ))
        k ⟨i.val + 1, by omega⟩
      have h2 : Shape.extent
          (Shape.WindowAxes.cells
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          t.extent (dims.kernel ⟨i.val + 2, by omega⟩) := by
        simp only [Shape.WindowAxes.cells, Shape.extent, List.getElem_ofFn, convAxes]
      rw [h2]
      exact h1⟩

/-- The index of `convWindowOf o` along a spatial axis is the index of `o` there. -/
theorem index_convWindowOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (i : Fin r) :
    Shape.Coord.index (convWindowOf o) i.val =
      Shape.Coord.index o (dims.input ⟨i.val + 2, by omega⟩).val := by
  rw [convWindowOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.windows, Shape.rank_eq_length])]

/-- The index of `convCellOf k` along a spatial axis is the index of `k` there. -/
theorem index_convCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (k : (t.convWindow dims).Coord) (i : Fin r) :
    Shape.Coord.index (convCellOf (stride := stride) (padLow := padLow) (padHigh := padHigh)
      (inputDilation := inputDilation) (dilation := dilation) (batchGroups := batchGroups) k)
        i.val =
      Shape.Coord.index k (i.val + 1) := by
  rw [convCellOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.cells, Shape.rank_eq_length])]

/-- The flat offset in the input of the batch and feature positions that `conv` reads for the
output feature `f` and the output batch index `b`, at the window feature `0`: the batch index in
the batch group of `f` times the batch stride, plus the first input feature of the feature group of
`f` times the feature stride. -/
@[inline] def convInputBase (dims : Shape.ConvDims s t r) (groups batchGroups : Nat) :
    Nat → Nat → Nat :=
  let batchFeatures := t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups
  let batchSize := s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  let batchStride := s.stride (dims.input ⟨0, by omega⟩)
  let groupFeatures := t.extent (dims.kernel ⟨0, by omega⟩) / groups
  let inputFeatures := t.extent (dims.kernel ⟨1, by omega⟩)
  let featureStride := s.stride (dims.input ⟨1, by omega⟩)
  fun f b => (f / batchFeatures * batchSize + b) * batchStride +
    f / groupFeatures * inputFeatures * featureStride

/-- **The input entry under a window cell, through the window table.** At a valid geometry,
`convInput` reads the input at the flat offset of its batch and feature positions
(`convInputBase` and the window feature times the feature stride) plus the table entry of the
spatial window of the output coordinate and the spatial cell, which is the sentinel `size s` at a
padding or input-dilation hole, where `getFlatOr` reads zero. -/
theorem convInput_eq_table [Zero α] (x : Tensor α s) (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o k =
      x.getFlatOr (Shape.size s) rfl 0
        (convInputBase dims groups batchGroups (Shape.Coord.index o (dims.input ⟨1, by omega⟩).val)
            (Shape.Coord.index o (dims.input ⟨0, by omega⟩).val) +
          Shape.Coord.index k 0 * s.stride (dims.input ⟨1, by omega⟩) +
          ((convAxes dims stride padLow padHigh inputDilation dilation batchGroups).table
              (Shape.size s)).getD
            ((Shape.Coord.linearize (convWindowOf o)).val *
                Shape.size (convAxes dims stride padLow padHigh inputDilation dilation
                  batchGroups).cells +
              (Shape.Coord.linearize (convCellOf (stride := stride) (padLow := padLow)
                (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
                (batchGroups := batchGroups) k)).val)
            (Shape.size s)) := by
  rw [Shape.WindowAxes.table_getD]
  simp only [index_convWindowOf, index_convCellOf]
  simp only [convAxes]
  -- the batch and feature positions are in range at a valid geometry
  have hf : Shape.Coord.index o (dims.input ⟨1, by omega⟩).val <
      t.extent (dims.kernel ⟨0, by omega⟩) := Shape.index_conv_lt dims o ⟨1, by omega⟩
  have hb : Shape.Coord.index o (dims.input ⟨0, by omega⟩).val <
      s.extent (dims.input ⟨0, by omega⟩) / batchGroups := Shape.index_conv_lt dims o ⟨0, by omega⟩
  have hk0 : Shape.Coord.index k 0 < t.extent (dims.kernel ⟨1, by omega⟩) :=
    Shape.Coord.index_lt_ofFn (fun p : Fin (r + 1) => t.extent (dims.kernel p.succ)) k
      ⟨0, by omega⟩
  have h0 : dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨0, by omega⟩ < s.extent (dims.input ⟨0, by omega⟩) := by
    have := group_index_lt hf valid.batchGroups_dvd hb
    rw [Nat.mul_div_cancel' valid.batchGroups_dvd_batch] at this
    exact this
  have h1 : dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨1, by omega⟩ < s.extent (dims.input ⟨1, by omega⟩) := by
    have := group_index_lt hf valid.groups_dvd hk0
    rw [valid.features] at this
    exact this
  -- a spatial position reads the input exactly where the table's axis has an index
  have hsp : ∀ i : Fin r, Shape.windowIndex? (s.extent (dims.input ⟨i.val + 2, by omega⟩))
      (stride i) (padLow i) (dilation i) (inputDilation i)
      (Shape.Coord.index o (dims.input ⟨i.val + 2, by omega⟩).val)
      (Shape.Coord.index k (i.val + 1)) =
        if dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k
              ⟨i.val + 2, by omega⟩ = true ∧
            dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k
              ⟨i.val + 2, by omega⟩ < s.extent (dims.input ⟨i.val + 2, by omega⟩) then
          some (dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k
            ⟨i.val + 2, by omega⟩)
        else none := by
    intro i
    simp only [Shape.windowIndex?, Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
      Shape.ConvDims.inputOffset, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
  simp only [hsp]
  unfold convInput convSource
  by_cases hall : ∀ p,
      dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o
      k p = true ∧ dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o
        k p < s.extent (dims.input p)
  · have hspatial : ∀ i : Fin r, dims.isInputAligned stride padLow padHigh inputDilation dilation
        batchGroups o k ⟨i.val + 2, by omega⟩ = true ∧ dims.inputIndex stride padLow padHigh
          inputDilation dilation groups batchGroups o k ⟨i.val + 2, by omega⟩ <
            s.extent (dims.input ⟨i.val + 2, by omega⟩) := fun i => hall ⟨i.val + 2, by omega⟩
    rw [dite_eq_left hall]
    simp only [hspatial, and_self, ite_true, Option.isSome_some, implies_true, Option.getD_some]
    symm
    apply Tensor.getFlatOr_linearize
    rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ]
    have e0 : (0 : Fin (r + 2)) = ⟨0, by omega⟩ := rfl
    have e1 : (Fin.succ 0 : Fin (r + 2)) = ⟨1, by omega⟩ := rfl
    have es : ∀ i : Fin r, (i.succ.succ : Fin (r + 2)) = ⟨i.val + 2, by omega⟩ := fun i => rfl
    simp only [e0, e1, es]
    show _ = (_ * _ + _) * _ + ((_ * _ + _) * _ + _)
    unfold convInputBase
    rw [Nat.add_mul, Nat.add_mul]
    omega
  · rw [dite_eq_right hall]
    have hcond : ¬ ∀ i : Fin r, (if dims.isInputAligned stride padLow padHigh inputDilation
          dilation batchGroups o k ⟨i.val + 2, by omega⟩ = true ∧ dims.inputIndex stride padLow
            padHigh inputDilation dilation groups batchGroups o k ⟨i.val + 2, by omega⟩ <
              s.extent (dims.input ⟨i.val + 2, by omega⟩) then
          some (dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k
            ⟨i.val + 2, by omega⟩)
        else none).isSome = true := by
      intro hc
      apply hall
      rintro ⟨_ | _ | i, hp⟩
      · exact ⟨rfl, h0⟩
      · exact ⟨rfl, h1⟩
      · have := hc ⟨i, by omega⟩
        split_ifs at this with h
        · exact h
        · simp at this
    rw [ite_eq_right hcond]
    simp only [Tensor.getFlatOr]
    rw [dite_eq_right (by omega)]

/-- The flat offsets in the kernel of the cells of a convolution window: entry `i` is the offset
`∑ q, index q * stride (kernel q.succ)` of the window cell `i`, in row-major order of the kernel's
input features and window. -/
def convKernelOffsets (dims : Shape.ConvDims s t r) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size (t.convWindow dims)) =>
    Shape.weightedIndex ((t.convWindow dims).strideWeights
      (List.ofFn fun q : Fin (r + 1) => t.stride (dims.kernel q.succ))) i.val

/-- The kernel entry at `kernelCoord f k` is the entry at the flat offset of the output feature `f`
plus the offset of the window cell `k` (`convKernelOffsets`). -/
theorem get_kernelCoord [Zero α] (w : Tensor α t) (dims : Shape.ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) (k : (t.convWindow dims).Coord) :
    w (dims.kernelCoord f k) =
      w.getFlatOr (Shape.size t) rfl 0 (f.val * t.stride (dims.kernel ⟨0, by omega⟩) +
        (convKernelOffsets dims).getD (Shape.Coord.linearize k).val 0) := by
  have hval : (Shape.Coord.linearize (dims.kernelCoord f k)).val =
      f.val * t.stride (dims.kernel ⟨0, by omega⟩) +
        (List.ofFn fun q : Fin (r + 1) =>
          Shape.Coord.index k q.val * t.stride (dims.kernel q.succ)).sum := by
    rw [Shape.ConvDims.kernelCoord, linearize_ofPositions_val, List.ofFn_succ, List.sum_cons]
    rfl
  have hoff : (convKernelOffsets dims).getD (Shape.Coord.linearize k).val 0 =
      (List.ofFn fun q : Fin (r + 1) =>
        Shape.Coord.index k q.val * t.stride (dims.kernel q.succ)).sum := by
    rw [convKernelOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
      dite_eq_left (Shape.Coord.linearize k).isLt, Option.getD_some, Fin.eta,
      Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize, List.sum_ofFn]
    rw [show (t.convWindow dims).length = r + 1 by simp [Shape.convWindow],
      ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [List.getD_eq_getElem _ _ (by simp; omega), List.getElem_ofFn]
  symm
  apply Tensor.getFlatOr_linearize
  rw [hval, hoff]

/-- `conv` in the direct schedule and the left fold through the window table: the table of the
spatial geometry once per call (kept per geometry, `memoTable`), the spatial and feature offsets
of the window cells and the kernel offsets once per call, and then each output entry the products
of the input entries at its base offset plus each cell's offsets and the kernel entries at its
feature's offset plus each cell's, added from zero in cell order. In another schedule or order it
is `conv` itself. -/
-- The definition reads no validity proof; it takes one to have the signature of `conv`
-- (`conv_eq_convFast`).
@[nolint unusedArguments]
def convFast [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (inputDilation dilation : Fin r → Nat := fun _ => 1) (groups batchGroups : Nat := 1)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (schedule : ConvSchedule α := .leftFold) (order : ReduceOrder := .leftFold) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  match schedule, order with
  | .reproducible fma, order =>
      convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups
        fun n a b => (ConvSchedule.reproducible fma).entry n a b order
  | .leftFold, .leftFold =>
    let window := t.convWindow dims
    let axes := convAxes dims stride padLow padHigh inputDilation dilation batchGroups
    let sizeX := Shape.size s
    let sizeW := Shape.size t
    let cells := Shape.size axes.cells
    let table := axes.memoTable sizeX
    let cellSpatial : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
      (Shape.Coord.linearize (convCellOf (stride := stride) (padLow := padLow) (padHigh := padHigh)
        (inputDilation := inputDilation) (dilation := dilation) (batchGroups := batchGroups)
        (Shape.Coord.unlinearize i))).val
    let cellFeature : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
      Shape.Coord.index (Shape.Coord.unlinearize (s := window) i) 0 *
        s.stride (dims.input ⟨1, by omega⟩)
    let kernelOffsets := convKernelOffsets dims
    let featureStride := t.stride (dims.kernel ⟨0, by omega⟩)
    let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
    let axis := dims.output stride padLow padHigh inputDilation dilation batchGroups
    let outBatch := (out.stride (axis ⟨0, by omega⟩), out.extent (axis ⟨0, by omega⟩))
    let outFeature := (out.stride (axis ⟨1, by omega⟩), out.extent (axis ⟨1, by omega⟩))
    let windowIndex := convWindowIndex dims stride padLow padHigh inputDilation dilation batchGroups
    let inputBase := convInputBase dims groups batchGroups
    Tensor.ofFlatFnTasks (Shape.size window) fun k =>
      let f := k.val / outFeature.1 % outFeature.2
      let base := inputBase f (k.val / outBatch.1 % outBatch.2)
      let row := Shape.weightedIndex windowIndex k.val * cells
      let kernelBase := f * featureStride
      Fin.foldl (Shape.size window) (fun acc i =>
        acc + x.getFlatOr sizeX rfl 0
            (base + cellFeature.getD i 0 + table.getD (row + cellSpatial.getD i 0) sizeX) *
          w.getFlatOr sizeW rfl 0 (kernelBase + kernelOffsets.getD i 0)) 0
  | .leftFold, order =>
      convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups
        fun n a b => ConvSchedule.leftFold.entry n a b order

/-- `conv` runs as `convFast`. -/
@[csimp] theorem conv_eq_convFast : @conv = @convFast := by
  funext α _ s t _ _ _ x w r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid schedule order
  cases schedule with
  | reproducible fma => rfl
  | leftFold =>
    cases order
    case leftFold =>
      apply Tensor.ext
      intro o
      rw [conv_apply]
      simp only [convFast, Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.get_ofFlatFn,
        Fin.foldl_eq_finRange_foldl, Shape.WindowAxes.memoTable_eq, ← Shape.Coord.index_eq_div_mod,
        ← linearize_convWindowOf]
      congr 1
      funext acc i
      rw [convInput_eq_table x dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid, get_kernelCoord]
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, i.isLt, dite_true,
        Option.getD_some, Shape.Coord.linearize_unlinearize]
      rfl
    all_goals rfl

/-- The spatial part of a cell of the window of the weight gradient of `conv` (an output batch
index and output position), as a window of `convAxes`. -/
def convWeightWindowOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).windows.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.windows, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index o (i.val + 1), by
      have h1 := Shape.Coord.index_lt o.2 (k := i.val) (by simp [Shape.rank_eq_length, hi])
      have h2 : Shape.extent
          (Shape.WindowAxes.windows
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          Shape.extent (List.ofFn fun i : Fin r =>
            Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
              i.succ.succ) ⟨i.val, by simp [Shape.rank_eq_length, hi]⟩ := by
        simp only [Shape.WindowAxes.windows, Shape.extent, List.getElem_ofFn, convAxes]
        rfl
      rw [h2]
      exact h1⟩

/-- The spatial part of a kernel coordinate, as a cell of `convAxes`. -/
def convKernelCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (w : t.Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).cells.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.cells, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val, by
      have h1 := Shape.Coord.index_lt w (dims.kernel ⟨i.val + 2, by omega⟩).isLt
      have h2 : Shape.extent
          (Shape.WindowAxes.cells
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          t.extent (dims.kernel ⟨i.val + 2, by omega⟩) := by
        simp only [Shape.WindowAxes.cells, Shape.extent, List.getElem_ofFn, convAxes]
      rw [h2]
      exact h1⟩

/-- The index of `convWeightWindowOf o` along a spatial axis is the index of `o` there. -/
theorem index_convWeightWindowOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) (i : Fin r) :
    Shape.Coord.index (convWeightWindowOf o) i.val = Shape.Coord.index o (i.val + 1) := by
  rw [convWeightWindowOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.windows, Shape.rank_eq_length])]

/-- The index of `convKernelCellOf w` along a spatial axis is the index of `w` there. -/
theorem index_convKernelCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (w : t.Coord) (i : Fin r) :
    Shape.Coord.index (convKernelCellOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) w) i.val =
      Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val := by
  rw [convKernelCellOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.cells, Shape.rank_eq_length])]

/-- The flat index of the spatial part of a kernel coordinate, from the coordinate's own. -/
theorem linearize_convKernelCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat} (w : t.Coord) :
    (Shape.Coord.linearize (convKernelCellOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) w)).val =
      Shape.weightedIndex
        (Shape.axesIndex (List.ofFn fun i : Fin r => dims.kernel ⟨i.val + 2, by omega⟩))
        (Shape.Coord.linearize w).val :=
  (weightedIndex_axesIndex_ofFn _ rfl w _ fun i => index_convKernelCellOf w i).symm

/-- **The input entry the weight gradient of `conv` reads, through the window table.** At a valid
geometry, the input entry under the window cell of the kernel coordinate `w` at the output batch
index and output position `o` of the weight gradient, or zero at a hole, is the entry at the flat
offset of its batch and feature positions plus the table entry of the spatial position of `o` and
the spatial cell of `w`, the sentinel `size s` at a hole. -/
theorem backwardWeightInput_eq_table [Zero α] (x : Tensor α s) (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups w o then
        getPositionsOrZero x dims.input
          (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups w o)
      else 0) =
      x.getFlatOr (Shape.size s) rfl 0
        (convInputBase dims groups batchGroups (Shape.Coord.index w (dims.kernel ⟨0, by omega⟩).val)
            (Shape.Coord.index o 0) +
          Shape.Coord.index w (dims.kernel ⟨1, by omega⟩).val *
            s.stride (dims.input ⟨1, by omega⟩) +
          ((convAxes dims stride padLow padHigh inputDilation dilation batchGroups).table
              (Shape.size s)).getD
            ((Shape.Coord.linearize (convWeightWindowOf o)).val *
                Shape.size (convAxes dims stride padLow padHigh inputDilation dilation
                  batchGroups).cells +
              (Shape.Coord.linearize (convKernelCellOf (dims := dims) (stride := stride)
                (padLow := padLow) (padHigh := padHigh) (inputDilation := inputDilation)
                (dilation := dilation) (batchGroups := batchGroups) w)).val)
            (Shape.size s)) := by
  rw [Shape.WindowAxes.table_getD]
  simp only [index_convWeightWindowOf, index_convKernelCellOf]
  simp only [convAxes]
  have hf : Shape.Coord.index w (dims.kernel ⟨0, by omega⟩).val <
      t.extent (dims.kernel ⟨0, by omega⟩) :=
    Shape.Coord.index_lt w (dims.kernel ⟨0, by omega⟩).isLt
  have hj : Shape.Coord.index w (dims.kernel ⟨1, by omega⟩).val <
      t.extent (dims.kernel ⟨1, by omega⟩) :=
    Shape.Coord.index_lt w (dims.kernel ⟨1, by omega⟩).isLt
  have hb : Shape.Coord.index o 0 < s.extent (dims.input ⟨0, by omega⟩) / batchGroups :=
    Shape.Coord.index_lt o (k := 0) (by simp [Shape.convBackwardWeightWindow, Shape.rank_eq_length])
  have h0 : dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
      batchGroups w o ⟨0, by omega⟩ < s.extent (dims.input ⟨0, by omega⟩) := by
    have := group_index_lt hf valid.batchGroups_dvd hb
    rw [Nat.mul_div_cancel' valid.batchGroups_dvd_batch] at this
    exact this
  have h1 : dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
      batchGroups w o ⟨1, by omega⟩ < s.extent (dims.input ⟨1, by omega⟩) := by
    have := group_index_lt hf valid.groups_dvd hj
    rw [valid.features] at this
    exact this
  have hsp : ∀ i : Fin r, Shape.windowIndex? (s.extent (dims.input ⟨i.val + 2, by omega⟩))
      (stride i) (padLow i) (dilation i) (inputDilation i) (Shape.Coord.index o (i.val + 1))
      (Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val) =
        if (padLow i ≤ Shape.Coord.index o (i.val + 1) * stride i +
              Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i ∧
            (Shape.Coord.index o (i.val + 1) * stride i +
              Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i - padLow i) %
                inputDilation i = 0) ∧
            dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
              batchGroups w o ⟨i.val + 2, by omega⟩ <
                s.extent (dims.input ⟨i.val + 2, by omega⟩) then
          some (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups w o ⟨i.val + 2, by omega⟩)
        else none := by
    intro i
    simp only [Shape.windowIndex?, Shape.ConvDims.backwardWeightInputIndex, and_assoc]
  simp only [hsp]
  unfold getPositionsOrZero Shape.Coord.ofIndices?
  by_cases hal : dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups
      w o = true
  · have hal' := of_decide_eq_true hal
    rw [ite_eq_left hal]
    by_cases hin : ∀ p, dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation
        groups batchGroups w o p < s.extent (dims.input p)
    · rw [dite_eq_left hin]
      have hspatial : ∀ i : Fin r, (padLow i ≤ Shape.Coord.index o (i.val + 1) * stride i +
            Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i ∧
          (Shape.Coord.index o (i.val + 1) * stride i +
            Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i - padLow i) %
              inputDilation i = 0) ∧
          dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups w o ⟨i.val + 2, by omega⟩ < s.extent (dims.input ⟨i.val + 2, by omega⟩) :=
        fun i => ⟨hal' i, hin ⟨i.val + 2, by omega⟩⟩
      simp only [hspatial, and_self, ite_true, Option.isSome_some, implies_true, Option.getD_some]
      symm
      apply Tensor.getFlatOr_linearize
      rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ]
      have e0 : (0 : Fin (r + 2)) = ⟨0, by omega⟩ := rfl
      have e1 : (Fin.succ 0 : Fin (r + 2)) = ⟨1, by omega⟩ := rfl
      have es : ∀ i : Fin r, (i.succ.succ : Fin (r + 2)) = ⟨i.val + 2, by omega⟩ := fun i => rfl
      simp only [e0, e1, es]
      show _ = (_ * _ + _) * _ + ((_ * _ + _) * _ + _)
      unfold convInputBase
      have ho1 : (o.1 : Nat) = Shape.Coord.index o 0 := rfl
      simp only [Nat.add_mul, ho1]
      omega
    · rw [dite_eq_right hin]
      have hcond : ¬ ∀ i : Fin r, (if (padLow i ≤ Shape.Coord.index o (i.val + 1) * stride i +
              Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i ∧
            (Shape.Coord.index o (i.val + 1) * stride i +
              Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i - padLow i) %
                inputDilation i = 0) ∧
            dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
              batchGroups w o ⟨i.val + 2, by omega⟩ <
                s.extent (dims.input ⟨i.val + 2, by omega⟩) then
          some (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups w o ⟨i.val + 2, by omega⟩)
        else none).isSome = true := by
        intro hc
        apply hin
        rintro ⟨_ | _ | i, hp⟩
        · exact h0
        · exact h1
        · have := hc ⟨i, by omega⟩
          split_ifs at this with h
          · exact h.2
          · simp at this
      rw [ite_eq_right hcond]
      simp only [Tensor.getFlatOr]
      rw [dite_eq_right (by omega)]
  · rw [ite_eq_right hal]
    have hcond : ¬ ∀ i : Fin r, (if (padLow i ≤ Shape.Coord.index o (i.val + 1) * stride i +
            Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i ∧
          (Shape.Coord.index o (i.val + 1) * stride i +
            Shape.Coord.index w (dims.kernel ⟨i.val + 2, by omega⟩).val * dilation i - padLow i) %
              inputDilation i = 0) ∧
          dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups w o ⟨i.val + 2, by omega⟩ < s.extent (dims.input ⟨i.val + 2, by omega⟩) then
        some (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
          batchGroups w o ⟨i.val + 2, by omega⟩)
      else none).isSome = true := by
      intro hc
      apply hal
      apply decide_eq_true
      intro i
      have := hc i
      split_ifs at this with h
      · exact h.1
      · simp at this
    rw [ite_eq_right hcond]
    simp only [Tensor.getFlatOr]
    rw [dite_eq_right (by omega)]

/-- `convInputBase` at a batch index is its offset at the batch index `0` plus that index times
the batch stride. -/
theorem convInputBase_eq_add (dims : Shape.ConvDims s t r) (groups batchGroups f b : Nat) :
    convInputBase dims groups batchGroups f b =
      convInputBase dims groups batchGroups f 0 + b * s.stride (dims.input ⟨0, by omega⟩) := by
  unfold convInputBase
  simp only [Nat.add_mul, Nat.add_zero]
  omega

/-- The flat offsets in the cotangent of `conv` of the cells of the window of its weight gradient:
entry `i` is the offset of the output batch index and output position of cell `i`, the output
feature excluded. -/
def convWeightOutputOffsets (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Array Nat :=
  Array.ofFn fun i : Fin (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
      inputDilation dilation batchGroups)) =>
    Shape.weightedIndex ((s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation
        dilation batchGroups).strideWeights
      ((s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
          (dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨0, by omega⟩) ::
        List.ofFn fun j : Fin r =>
          (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
            (dims.output stride padLow padHigh inputDilation dilation batchGroups
              ⟨j.val + 2, by omega⟩))) i.val

/-- The cotangent entry the weight gradient of `conv` reads at the kernel coordinate `w` and the
window cell `o` is the entry at the flat offset of the output feature of `w` plus the offset of
`o` (`convWeightOutputOffsets`). -/
theorem backwardWeightOutput_eq_getFlatOr [Zero α] (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    getPositionsOrZero dy (dims.output stride padLow padHigh inputDilation dilation batchGroups)
        (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation batchGroups w
          o) =
      dy.getFlatOr _ rfl 0
        (Shape.Coord.index w (dims.kernel ⟨0, by omega⟩).val *
            (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
              (dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨1, by omega⟩) +
          (convWeightOutputOffsets dims stride padLow padHigh inputDilation dilation
            batchGroups).getD (Shape.Coord.linearize o).val 0) := by
  have hin : ∀ p, dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
      batchGroups w o p < (s.conv t dims stride padLow padHigh inputDilation dilation
        batchGroups).extent (dims.output stride padLow padHigh inputDilation dilation batchGroups
          p) := by
    rintro ⟨_ | _ | j, hp⟩
    · rw [Shape.extent_conv_output]
      exact o.1.isLt
    · rw [Shape.extent_conv_output]
      exact Shape.Coord.index_lt w (dims.kernel ⟨0, by omega⟩).isLt
    · rw [Shape.extent_conv_output]
      have := Shape.Coord.index_lt o.2 (k := j) (by simp [Shape.rank_eq_length]; omega)
      show Shape.Coord.index o.2 j < _
      simpa [Shape.extent] using this
  unfold getPositionsOrZero Shape.Coord.ofIndices?
  rw [dite_eq_left hin]
  symm
  apply Tensor.getFlatOr_linearize
  rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ,
    convWeightOutputOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
    dite_eq_left (Shape.Coord.linearize o).isLt, Option.getD_some, Fin.eta,
    Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize]
  rw [show (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).length = r + 1 by simp [Shape.convBackwardWeightWindow],
    Finset.sum_range_succ', ← Fin.sum_univ_eq_sum_range]
  simp only [List.getD_cons_succ, List.getD_cons_zero]
  have e0 : (0 : Fin (r + 2)) = ⟨0, by omega⟩ := rfl
  have e1 : (Fin.succ 0 : Fin (r + 2)) = ⟨1, by omega⟩ := rfl
  have es : ∀ i : Fin r, (i.succ.succ : Fin (r + 2)) = ⟨i.val + 2, by omega⟩ := fun i => rfl
  simp only [e0, e1, es]
  have hsum : ∑ j : Fin r, Shape.Coord.index o (j.val + 1) *
      (List.ofFn fun j : Fin r =>
        (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
          (dims.output stride padLow padHigh inputDilation dilation batchGroups
            ⟨j.val + 2, by omega⟩)).getD j 0 =
      ∑ j : Fin r, dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
          batchGroups w o ⟨j.val + 2, by omega⟩ *
        (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
          (dims.output stride padLow padHigh inputDilation dilation batchGroups
            ⟨j.val + 2, by omega⟩) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
    rfl
  rw [hsum]
  show _ = _ * _ + (_ * _ + _)
  have ho1 : (o.1 : Nat) = Shape.Coord.index o 0 := rfl
  simp only [Shape.ConvDims.backwardWeightOutputIndex, ho1]
  omega

/-- The spatial part of an input coordinate, as an input position of `convAxes`. -/
def convInputSpatialOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (c : s.Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).inputs.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.inputs, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val, by
      have h1 := Shape.Coord.index_lt c (dims.input ⟨i.val + 2, by omega⟩).isLt
      have h2 : Shape.extent
          (Shape.WindowAxes.inputs
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          s.extent (dims.input ⟨i.val + 2, by omega⟩) := by
        simp only [Shape.WindowAxes.inputs, Shape.extent, List.getElem_ofFn, convAxes]
      rw [h2]
      exact h1⟩

/-- The spatial part of a cell of the window of the input gradient of `conv`, as a cell of
`convAxes`. -/
def convBackwardCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {groups batchGroups : Nat}
    (k : (t.convBackwardInputWindow dims groups).Coord) :
    (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).cells.Coord :=
  Shape.Coord.ofFun fun i =>
    have hi : i.val < r := by
      simpa [Shape.WindowAxes.cells, Shape.rank_eq_length] using i.isLt
    ⟨Shape.Coord.index k (i.val + 1), by
      have h1 := Shape.Coord.index_lt k.2 (k := i.val) (by simp [Shape.rank_eq_length, hi])
      have h2 : Shape.extent
          (Shape.WindowAxes.cells
            (convAxes dims stride padLow padHigh inputDilation dilation batchGroups)) i =
          Shape.extent (List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ))
            ⟨i.val, by simp [Shape.rank_eq_length, hi]⟩ := by
        simp only [Shape.WindowAxes.cells, Shape.extent, List.getElem_ofFn, convAxes]
        rfl
      rw [h2]
      exact h1⟩

/-- The index of `convInputSpatialOf c` along a spatial axis is the index of `c` there. -/
theorem index_convInputSpatialOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (c : s.Coord) (i : Fin r) :
    Shape.Coord.index (convInputSpatialOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) c) i.val =
      Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val := by
  rw [convInputSpatialOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.inputs, Shape.rank_eq_length])]

/-- The flat index of the spatial part of an input coordinate, from the coordinate's own. -/
theorem linearize_convInputSpatialOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat} (c : s.Coord) :
    (Shape.Coord.linearize (convInputSpatialOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) c)).val =
      Shape.weightedIndex
        (Shape.axesIndex (List.ofFn fun i : Fin r => dims.input ⟨i.val + 2, by omega⟩))
        (Shape.Coord.linearize c).val :=
  (weightedIndex_axesIndex_ofFn _ rfl c _ fun i => index_convInputSpatialOf c i).symm

/-- The index of `convBackwardCellOf k` along a spatial axis is the index of `k` there. -/
theorem index_convBackwardCellOf {dims : Shape.ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {groups batchGroups : Nat}
    (k : (t.convBackwardInputWindow dims groups).Coord) (i : Fin r) :
    Shape.Coord.index (convBackwardCellOf (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) k) i.val = Shape.Coord.index k (i.val + 1) := by
  rw [convBackwardCellOf, Shape.Coord.index_ofFun, dite_eq_left (by
    simp [Shape.WindowAxes.cells, Shape.rank_eq_length])]

/-- The flat offsets in the kernel of the cells of the window of the input gradient of `conv`:
entry `i` is the offset of its output feature within the group and of its spatial cell. -/
def convBackwardKernelOffsets (dims : Shape.ConvDims s t r) (groups : Nat) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size (t.convBackwardInputWindow dims groups)) =>
    Shape.weightedIndex ((t.convBackwardInputWindow dims groups).strideWeights
      (t.stride (dims.kernel ⟨0, by omega⟩) ::
        List.ofFn fun j : Fin r => t.stride (dims.kernel ⟨j.val + 2, by omega⟩))) i.val

/-- **One step of the input gradient of `conv`, through the source table.** At a valid geometry, a
step of the fold of `convBackwardInput` at the input coordinate `c` and the window cell `k` adds
the product of the cotangent entry and the kernel entry when the output feature of `k` is in the
batch group of `c` (`lo ≤ f < hi`) and the source table has a window for the spatial position of
`c` and the cell, and adds zero otherwise; past the last window the table has the sentinel
`size dy`, where `getFlatOr` reads zero. -/
theorem convBackwardInput_step [Add α] [Mul α] [Zero α] (w : Tensor α t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (c : s.Coord) (k : (t.convBackwardInputWindow dims groups).Coord) (acc : α) :
    (if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c k then
        acc + getPositionsOrZero dy
            (dims.output stride padLow padHigh inputDilation dilation batchGroups)
            (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups
              c k) *
          getPositionsOrZero w dims.kernel (dims.backwardInputKernelIndex groups c k)
      else acc + 0) =
      let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
      let group := Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
        t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups)
      let target := Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
      let f := Shape.Coord.index k 0
      let e := ((convAxes dims stride padLow padHigh inputDilation dilation batchGroups).sourceTable
          (fun i => out.stride (dims.output stride padLow padHigh inputDilation dilation
            batchGroups ⟨i.val + 2, by omega⟩)) (Shape.size out)).getD
        ((Shape.Coord.linearize (convInputSpatialOf (dims := dims) (stride := stride)
            (padLow := padLow) (padHigh := padHigh) (inputDilation := inputDilation)
            (dilation := dilation) (batchGroups := batchGroups) c)).val *
            Shape.size
              (convAxes dims stride padLow padHigh inputDilation dilation batchGroups).cells +
          (Shape.Coord.linearize (convBackwardCellOf (stride := stride) (padLow := padLow)
            (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
            (batchGroups := batchGroups) k)).val)
        (Shape.size out)
      if target * (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) - group ≤ f ∧
          f < (target + 1) * (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) - group ∧
          e ≠ Shape.size out + 1 then
        acc + dy.getFlatOr _ rfl 0
            (Shape.Coord.index c (dims.input ⟨0, by omega⟩).val %
                (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) *
                out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups
                  ⟨0, by omega⟩) +
              (group + f) * out.stride (dims.output stride padLow padHigh inputDilation dilation
                batchGroups ⟨1, by omega⟩) + e) *
          w.getFlatOr _ rfl 0
            (group * t.stride (dims.kernel ⟨0, by omega⟩) +
              Shape.Coord.index c (dims.input ⟨1, by omega⟩).val %
                t.extent (dims.kernel ⟨1, by omega⟩) * t.stride (dims.kernel ⟨1, by omega⟩) +
              (convBackwardKernelOffsets dims groups).getD (Shape.Coord.linearize k).val 0)
      else acc + 0 := by
  dsimp only
  -- the indices of `c` and `k` and the positivity of the group sizes
  have hf : Shape.Coord.index k 0 < t.extent (dims.kernel ⟨0, by omega⟩) / groups := k.1.isLt
  have hcb : Shape.Coord.index c (dims.input ⟨0, by omega⟩).val <
      s.extent (dims.input ⟨0, by omega⟩) := Shape.Coord.index_lt c (dims.input _).isLt
  have hcf : Shape.Coord.index c (dims.input ⟨1, by omega⟩).val <
      s.extent (dims.input ⟨1, by omega⟩) := Shape.Coord.index_lt c (dims.input _).isLt
  have hO : 0 < t.extent (dims.kernel ⟨0, by omega⟩) := by
    have := Nat.div_le_self (t.extent (dims.kernel ⟨0, by omega⟩)) groups
    omega
  have hq : 0 < t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups :=
    Nat.div_pos (Nat.le_of_dvd hO valid.batchGroups_dvd) valid.batchGroups_pos
  have hI : 0 < t.extent (dims.kernel ⟨1, by omega⟩) := by
    have := valid.features
    exact Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.mul_zero] at this; omega
  have hN : 0 < s.extent (dims.input ⟨0, by omega⟩) / batchGroups :=
    Nat.div_pos (Nat.le_of_dvd (by omega) valid.batchGroups_dvd_batch) valid.batchGroups_pos
  -- the output feature `group + f` is below the kernel's output features
  have hgf : Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
        t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
      Shape.Coord.index k 0 < t.extent (dims.kernel ⟨0, by omega⟩) := by
    have hC : s.extent (dims.input ⟨1, by omega⟩) / groups =
        t.extent (dims.kernel ⟨1, by omega⟩) := by
      rw [← valid.features, Nat.mul_div_cancel_left _ valid.groups_pos]
    have := group_index_lt hcf (show groups ∣ s.extent (dims.input ⟨1, by omega⟩) from
      ⟨_, valid.features.symm⟩) hf
    rwa [hC, Nat.mul_div_cancel' valid.groups_dvd] at this
  -- the batch-group test as a range of output features
  have hbatch : ((Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
        t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        Shape.Coord.index k 0) / (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) =
      Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)) ↔
      (Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
          (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) *
          (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) -
        Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
          t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) ≤
        Shape.Coord.index k 0 ∧
      Shape.Coord.index k 0 < (Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
          (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) + 1) *
          (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) -
        Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
          t.extent (dims.kernel ⟨1, by omega⟩) *
            (t.extent (dims.kernel ⟨0, by omega⟩) / groups)) := by
    generalize Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
        t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) = g0
    generalize Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) = tg
    generalize t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups = q at hq ⊢
    generalize Shape.Coord.index k 0 = fk
    constructor
    · intro h
      have h1 := Nat.div_mul_le_self (g0 + fk) q
      have h2 := Nat.lt_div_mul_add (a := g0 + fk) hq
      rw [h] at h1 h2
      constructor
      · omega
      · rw [Nat.succ_mul]; omega
    · rintro ⟨h1, h2⟩
      rw [Nat.succ_mul] at h2
      exact Nat.div_eq_of_lt_le (by omega) (by rw [Nat.succ_mul]; omega)
  rw [Shape.WindowAxes.sourceTable_getD]
  simp only [index_convInputSpatialOf, index_convBackwardCellOf]
  simp only [convAxes, Shape.ConvDims.isBackwardInputAligned, decide_eq_true_eq]
  have hk1 : (k.1 : Nat) = Shape.Coord.index k 0 := rfl
  have hss : ∀ j : Fin r, (j.succ.succ : Fin (r + 2)) = ⟨j.val + 2, by omega⟩ := fun j => rfl
  simp only [hk1, hss]
  have hsrc : ∀ j : Fin r, (Shape.windowSource? (stride j) (padLow j) (dilation j)
      (inputDilation j) (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val)
      (Shape.Coord.index k (j.val + 1))).isSome = true ↔
        (stride j ≠ 0 ∧ (inputDilation j ≠ 0 ∨
            Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val = 0) ∧
          Shape.Coord.index k (j.val + 1) * dilation j ≤
            Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
              padLow j ∧
          (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
            padLow j - Shape.Coord.index k (j.val + 1) * dilation j) % stride j = 0) := by
    intro j
    unfold Shape.windowSource?
    split_ifs with h <;> simp [h]
  -- the kernel read is in range
  have hkin : ∀ p, dims.backwardInputKernelIndex groups c k p < t.extent (dims.kernel p) := by
    rintro ⟨_ | _ | j, hp⟩
    · exact hgf
    · exact Nat.mod_lt _ hI
    · have := Shape.Coord.index_lt k.2 (k := j) (by simp [Shape.rank_eq_length]; omega)
      show Shape.Coord.index k.2 j < _
      simpa [Shape.extent] using this
  have hwread : getPositionsOrZero w dims.kernel (dims.backwardInputKernelIndex groups c k) =
      w.getFlatOr _ rfl 0
        (Shape.Coord.index c (dims.input ⟨1, by omega⟩).val / t.extent (dims.kernel ⟨1, by omega⟩) *
            (t.extent (dims.kernel ⟨0, by omega⟩) / groups) * t.stride (dims.kernel ⟨0, by omega⟩) +
          Shape.Coord.index c (dims.input ⟨1, by omega⟩).val %
              t.extent (dims.kernel ⟨1, by omega⟩) *
            t.stride (dims.kernel ⟨1, by omega⟩) +
          (convBackwardKernelOffsets dims groups).getD (Shape.Coord.linearize k).val 0) := by
    unfold getPositionsOrZero Shape.Coord.ofIndices?
    rw [dite_eq_left hkin]
    symm
    apply Tensor.getFlatOr_linearize
    rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ,
      convBackwardKernelOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
      dite_eq_left (Shape.Coord.linearize k).isLt, Option.getD_some, Fin.eta,
      Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize]
    rw [show (t.convBackwardInputWindow dims groups).length = r + 1 by
        simp [Shape.convBackwardInputWindow],
      Finset.sum_range_succ', ← Fin.sum_univ_eq_sum_range]
    simp only [List.getD_cons_succ, List.getD_cons_zero]
    have e0 : (0 : Fin (r + 2)) = ⟨0, by omega⟩ := rfl
    have e1 : (Fin.succ 0 : Fin (r + 2)) = ⟨1, by omega⟩ := rfl
    simp only [e0, e1, hss]
    have hsum : ∑ j : Fin r, Shape.Coord.index k (j.val + 1) *
        (List.ofFn fun j : Fin r => t.stride (dims.kernel ⟨j.val + 2, by omega⟩)).getD j 0 =
        ∑ j : Fin r, dims.backwardInputKernelIndex groups c k ⟨j.val + 2, by omega⟩ *
          t.stride (dims.kernel ⟨j.val + 2, by omega⟩) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
      rfl
    rw [hsum]
    show _ = _ * _ + (_ * _ + _)
    simp only [Shape.ConvDims.backwardInputKernelIndex, Nat.add_mul, hk1]
    omega
  have e0 : (0 : Fin (r + 2)) = ⟨0, by omega⟩ := rfl
  have e1 : (Fin.succ 0 : Fin (r + 2)) = ⟨1, by omega⟩ := rfl
  -- the cotangent read at an aligned cell: in range, or zero past the last window
  have hdy : (∀ j : Fin r, stride j ≠ 0 ∧ (inputDilation j ≠ 0 ∨
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val = 0) ∧
        Shape.Coord.index k (j.val + 1) * dilation j ≤
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
            padLow j ∧
        (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
          padLow j - Shape.Coord.index k (j.val + 1) * dilation j) % stride j = 0) →
      getPositionsOrZero dy (dims.output stride padLow padHigh inputDilation dilation batchGroups)
          (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups c
            k) =
        dy.getFlatOr _ rfl 0
          (Shape.Coord.index c (dims.input ⟨0, by omega⟩).val %
              (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) *
              (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
                (dims.output stride padLow padHigh inputDilation dilation batchGroups
                  ⟨0, by omega⟩) +
            (Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
                t.extent (dims.kernel ⟨1, by omega⟩) *
                (t.extent (dims.kernel ⟨0, by omega⟩) / groups) + Shape.Coord.index k 0) *
              (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
                (dims.output stride padLow padHigh inputDilation dilation batchGroups
                  ⟨1, by omega⟩) +
            if ∀ i : Fin r,
                (Shape.windowSource? (stride i) (padLow i) (dilation i) (inputDilation i)
          (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).getD 0 <
                Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
                  ⟨i.val + 2, by omega⟩ then
              ∑ i : Fin r, (Shape.windowSource? (stride i) (padLow i) (dilation i) (inputDilation i)
          (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).getD 0 *
                (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
                  (dims.output stride padLow padHigh inputDilation dilation batchGroups
                    ⟨i.val + 2, by omega⟩)
            else Shape.size (s.conv t dims stride padLow padHigh inputDilation dilation
              batchGroups)) := by
    intro hsp
    have hval : ∀ j : Fin r,
        (Shape.windowSource? (stride j) (padLow j) (dilation j) (inputDilation j)
          (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val)
          (Shape.Coord.index k (j.val + 1))).getD 0 =
        (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j + padLow j -
          Shape.Coord.index k (j.val + 1) * dilation j) / stride j := by
      intro j
      unfold Shape.windowSource?
      rw [ite_eq_left (hsp j)]
      rfl
    simp only [hval]
    unfold getPositionsOrZero Shape.Coord.ofIndices?
    by_cases hr : ∀ j : Fin r,
        (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j + padLow j -
          Shape.Coord.index k (j.val + 1) * dilation j) / stride j <
        Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
          ⟨j.val + 2, by omega⟩
    · have hin : ∀ p, dims.backwardInputOutputIndex stride padLow inputDilation dilation groups
          batchGroups c k p < (s.conv t dims stride padLow padHigh inputDilation dilation
            batchGroups).extent (dims.output stride padLow padHigh inputDilation dilation
              batchGroups p) := by
        rintro ⟨_ | _ | j, hp⟩
        · rw [Shape.extent_conv_output]
          exact Nat.mod_lt _ hN
        · rw [Shape.extent_conv_output]
          exact hgf
        · rw [Shape.extent_conv_output]
          exact hr ⟨j, by omega⟩
      rw [dite_eq_left hin, ite_eq_left hr]
      symm
      apply Tensor.getFlatOr_linearize
      rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ]
      simp only [e0, e1, hss]
      show _ = _ * _ + (_ * _ + _)
      simp only [Shape.ConvDims.backwardInputOutputIndex, hk1, Fin.eta]
      omega
    · have hnin : ¬ ∀ p, dims.backwardInputOutputIndex stride padLow inputDilation dilation groups
          batchGroups c k p < (s.conv t dims stride padLow padHigh inputDilation dilation
            batchGroups).extent (dims.output stride padLow padHigh inputDilation dilation
              batchGroups p) := by
        intro h
        apply hr
        intro j
        have := h ⟨j.val + 2, by omega⟩
        rwa [Shape.extent_conv_output] at this
      rw [dite_eq_right hnin, ite_eq_right hr]
      simp only [Tensor.getFlatOr]
      rw [dite_eq_right (by omega)]
  -- a window in range has a flat offset below the cotangent's size
  have hbound : (∀ j : Fin r, stride j ≠ 0 ∧ (inputDilation j ≠ 0 ∨
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val = 0) ∧
        Shape.Coord.index k (j.val + 1) * dilation j ≤
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
            padLow j ∧
        (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
          padLow j - Shape.Coord.index k (j.val + 1) * dilation j) % stride j = 0) →
      (∀ i : Fin r, (Shape.windowSource? (stride i) (padLow i) (dilation i) (inputDilation i)
          (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).getD 0 <
        Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
          ⟨i.val + 2, by omega⟩) →
      ∑ i : Fin r, (Shape.windowSource? (stride i) (padLow i) (dilation i) (inputDilation i)
          (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).getD 0 *
          (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).stride
            (dims.output stride padLow padHigh inputDilation dilation batchGroups
              ⟨i.val + 2, by omega⟩) <
        Shape.size (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) := by
    intro hsp hr
    have hin : ∀ p : Fin (r + 2), (match p with
        | ⟨0, _⟩ => 0
        | ⟨1, _⟩ => 0
        | ⟨j + 2, h⟩ => (Shape.windowSource? (stride ⟨j, by omega⟩) (padLow ⟨j, by omega⟩)
            (dilation ⟨j, by omega⟩) (inputDilation ⟨j, by omega⟩)
            (Shape.Coord.index c (dims.input ⟨j + 2, h⟩).val)
            (Shape.Coord.index k (j + 1))).getD 0) <
          (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).extent
            (dims.output stride padLow padHigh inputDilation dilation batchGroups p) := by
      rintro ⟨_ | _ | j, hp⟩
      · rw [Shape.extent_conv_output]
        exact hN
      · rw [Shape.extent_conv_output]
        exact hO
      · rw [Shape.extent_conv_output]
        exact hr ⟨j, by omega⟩
    have hlt := (Shape.Coord.linearize (Shape.Coord.ofPositions
      (dims.output stride padLow padHigh inputDilation dilation batchGroups)
      fun p => ⟨_, hin p⟩)).isLt
    rw [linearize_ofPositions_val, List.sum_ofFn, Fin.sum_univ_succ, Fin.sum_univ_succ] at hlt
    simp only [e0, e1, hss] at hlt
    simp only [Nat.zero_mul, Nat.zero_add] at hlt
    exact hlt
  by_cases hb : (Shape.Coord.index c (dims.input ⟨1, by omega⟩).val /
        t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        Shape.Coord.index k 0) / (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) =
      Shape.Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
  · have hrange := hbatch.mp hb
    by_cases hsp : ∀ j : Fin r, stride j ≠ 0 ∧ (inputDilation j ≠ 0 ∨
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val = 0) ∧
        Shape.Coord.index k (j.val + 1) * dilation j ≤
          Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
            padLow j ∧
        (Shape.Coord.index c (dims.input ⟨j.val + 2, by omega⟩).val * inputDilation j +
          padLow j - Shape.Coord.index k (j.val + 1) * dilation j) % stride j = 0
    · have hall := fun i => (hsrc i).mpr (hsp i)
      rw [ite_eq_left ⟨hb, hsp⟩, hdy hsp, hwread]
      simp only [hall, implies_true, ite_true]
      by_cases hr : ∀ i : Fin r, (Shape.windowSource? (stride i) (padLow i) (dilation i)
          (inputDilation i) (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).getD 0 <
        Shape.convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups
          ⟨i.val + 2, by omega⟩
      · have hlt := hbound hsp hr
        simp only [hr, implies_true, ite_true]
        rw [ite_eq_left ⟨hrange.1, hrange.2, by omega⟩]
      · simp only [hr, ite_false]
        rw [ite_eq_left ⟨hrange.1, hrange.2, by omega⟩]
    · have hnall : ¬ ∀ i : Fin r, (Shape.windowSource? (stride i) (padLow i) (dilation i)
          (inputDilation i) (Shape.Coord.index c (dims.input ⟨i.val + 2, by omega⟩).val)
          (Shape.Coord.index k (i.val + 1))).isSome = true :=
        fun h => hsp fun j => (hsrc j).mp (h j)
      rw [ite_eq_right (fun h => hsp h.2)]
      simp only [hnall, ite_false, ne_eq, not_true_eq_false, and_false]
  · rw [ite_eq_right (fun h => hb h.1)]
    exact (ite_eq_right (fun h => hb (hbatch.mpr ⟨h.1, h.2.1⟩))).symm

/-- `convBackwardInput` through the source table: the table of the spatial geometry once per call
(kept per geometry, `memoSourceTable`), the spatial and kernel offsets of the cells of the
gradient's window once per call, and then each input entry, over the output features of its group
and the kernel window in cell order, the product of the cotangent entry of the window whose cell
lies on it and the kernel entry where the feature is in its batch group and there is such a window,
and zero elsewhere. -/
-- The definition reads no validity proof; it takes one to have the signature of
-- `convBackwardInput` (`convBackwardInput_eq_convBackwardInputFast`).
@[nolint unusedArguments]
def convBackwardInputFast [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α s :=
  let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
  let window := t.convBackwardInputWindow dims groups
  let axes := convAxes dims stride padLow padHigh inputDilation dilation batchGroups
  let sizeY := Shape.size out
  let sizeW := Shape.size t
  let cells := Shape.size axes.cells
  let table := axes.memoSourceTable
    (fun i => out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups
      ⟨i.val + 2, by omega⟩)) sizeY
  let cellFeature : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
    Shape.Coord.index (Shape.Coord.unlinearize (s := window) i) 0
  let cellSpatial : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
    (Shape.Coord.linearize (convBackwardCellOf (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups) (Shape.Coord.unlinearize i))).val
  let kernelOffsets := convBackwardKernelOffsets dims groups
  let outBatchStride :=
    out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨0, by omega⟩)
  let outFeatureStride :=
    out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨1, by omega⟩)
  let inner := t.extent (dims.kernel ⟨1, by omega⟩)
  let perGroup := t.extent (dims.kernel ⟨0, by omega⟩) / groups
  let perBatchGroup := t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups
  let batchPerGroup := s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  let inBatch := (s.stride (dims.input ⟨0, by omega⟩), s.extent (dims.input ⟨0, by omega⟩))
  let inFeature := (s.stride (dims.input ⟨1, by omega⟩), s.extent (dims.input ⟨1, by omega⟩))
  let position := Shape.axesIndex (List.ofFn fun i : Fin r => dims.input ⟨i.val + 2, by omega⟩)
  let kernelFeatureStride := t.stride (dims.kernel ⟨0, by omega⟩)
  let kernelInputStride := t.stride (dims.kernel ⟨1, by omega⟩)
  Tensor.ofFlatFnTasks (Shape.size window) fun k =>
    let feature := k.val / inFeature.1 % inFeature.2
    let batch := k.val / inBatch.1 % inBatch.2
    let group := feature / inner * perGroup
    let target := batch / batchPerGroup
    let low := target * perBatchGroup - group
    let high := (target + 1) * perBatchGroup - group
    let outBase := batch % batchPerGroup * outBatchStride
    let kernelBase := group * kernelFeatureStride + feature % inner * kernelInputStride
    let row := Shape.weightedIndex position k.val * cells
    Fin.foldl (Shape.size window) (fun acc i =>
      let f := cellFeature.getD i 0
      let e := table.getD (row + cellSpatial.getD i 0) sizeY
      if low ≤ f ∧ f < high ∧ e ≠ sizeY + 1 then
        acc + dy.getFlatOr sizeY rfl 0 (outBase + (group + f) * outFeatureStride + e) *
          w.getFlatOr sizeW rfl 0 (kernelBase + kernelOffsets.getD i 0)
      else acc + 0) 0

/-- `convBackwardInput` runs as `convBackwardInputFast`. -/
@[csimp] theorem convBackwardInput_eq_convBackwardInputFast :
    @convBackwardInput = @convBackwardInputFast := by
  funext α _ s t _ _ _ w r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid dy
  apply Tensor.ext
  intro c
  rw [convBackwardInput_apply]
  simp only [convBackwardInputFast, Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.get_ofFlatFn,
    Fin.foldl_eq_finRange_foldl, Shape.WindowAxes.memoSourceTable_eq,
    ← Shape.Coord.index_eq_div_mod,
    ← linearize_convInputSpatialOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups)]
  congr 1
  funext acc i
  rw [convBackwardInput_step w dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid dy c (Shape.Coord.unlinearize i) acc]
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, i.isLt, dite_true,
    Option.getD_some, Shape.Coord.linearize_unlinearize, Fin.eta]

/-- `convBackwardWeight` through the window table: the table of the spatial geometry once per call
(kept per geometry, `memoTable`), the batch and spatial offsets of the cells of the gradient's
window and their cotangent offsets once per call, and then each kernel entry the products of the
input entries at its base offset plus each cell's offsets and the cotangent entries at its output
feature's offset plus each cell's, added from zero in cell order. -/
-- The definition reads no validity proof; it takes one to have the signature of
-- `convBackwardWeight` (`convBackwardWeight_eq_convBackwardWeightFast`).
@[nolint unusedArguments]
def convBackwardWeightFast [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α t :=
  let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
  let window :=
    s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation batchGroups
  let axes := convAxes dims stride padLow padHigh inputDilation dilation batchGroups
  let sizeX := Shape.size s
  let sizeY := Shape.size out
  let cells := Shape.size axes.cells
  let table := axes.memoTable sizeX
  let cellRow : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
    (Shape.Coord.linearize (convWeightWindowOf (Shape.Coord.unlinearize i))).val * cells
  let cellBatch : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
    Shape.Coord.index (Shape.Coord.unlinearize (s := window) i) 0 *
      s.stride (dims.input ⟨0, by omega⟩)
  let outputOffsets :=
    convWeightOutputOffsets dims stride padLow padHigh inputDilation dilation batchGroups
  let featureStride :=
    out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨1, by omega⟩)
  let kernelFeature := (t.stride (dims.kernel ⟨0, by omega⟩), t.extent (dims.kernel ⟨0, by omega⟩))
  let kernelInput := (t.stride (dims.kernel ⟨1, by omega⟩), t.extent (dims.kernel ⟨1, by omega⟩))
  let inputFeatureStride := s.stride (dims.input ⟨1, by omega⟩)
  let cell := Shape.axesIndex (List.ofFn fun i : Fin r => dims.kernel ⟨i.val + 2, by omega⟩)
  let inputBase := convInputBase dims groups batchGroups
  Tensor.ofFlatFnTasks (Shape.size window) fun k =>
    let f := k.val / kernelFeature.1 % kernelFeature.2
    let base := inputBase f 0 + k.val / kernelInput.1 % kernelInput.2 * inputFeatureStride
    let spatial := Shape.weightedIndex cell k.val
    let outBase := f * featureStride
    Fin.foldl (Shape.size window) (fun acc i =>
      acc + x.getFlatOr sizeX rfl 0
          (base + cellBatch.getD i 0 + table.getD (cellRow.getD i 0 + spatial) sizeX) *
        dy.getFlatOr sizeY rfl 0 (outBase + outputOffsets.getD i 0)) 0

/-- `convBackwardWeight` runs as `convBackwardWeightFast`. -/
@[csimp] theorem convBackwardWeight_eq_convBackwardWeightFast :
    @convBackwardWeight = @convBackwardWeightFast := by
  funext α _ s t _ _ _ x r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid dy
  apply Tensor.ext
  intro w
  rw [convBackwardWeight_apply]
  simp only [convBackwardWeightFast, Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.get_ofFlatFn,
    Fin.foldl_eq_finRange_foldl, Shape.WindowAxes.memoTable_eq, ← Shape.Coord.index_eq_div_mod,
    ← linearize_convKernelCellOf (dims := dims) (stride := stride) (padLow := padLow)
      (padHigh := padHigh) (inputDilation := inputDilation) (dilation := dilation)
      (batchGroups := batchGroups)]
  congr 1
  funext acc i
  rw [backwardWeightInput_eq_table x dims stride padLow padHigh inputDilation dilation groups
      batchGroups valid, backwardWeightOutput_eq_getFlatOr, convInputBase_eq_add]
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, i.isLt, dite_true,
    Option.getD_some, Shape.Coord.linearize_unlinearize, Fin.eta]
  congr 3
  omega

end ConvFast

/-! ## Reading adaptive pools -/

section AdaptiveReads

variable {outputSize : Fin s.rank → Nat}

/-- `adaptivePoolInput` is the input entry at `adaptivePoolSource`, or zero outside the input. -/
theorem adaptivePoolInput_def [Zero α] (x : Tensor α s) (o : (s.adaptivePool outputSize).Coord)
    (k : (adaptivePoolBin o).Coord) :
    adaptivePoolInput x o k =
      match adaptivePoolSource o k with
      | none => 0
      | some c => x c :=
  rfl

variable [Context α] (x : Tensor α s) (o : (s.adaptivePool outputSize).Coord)

/-- In the left fold, an entry of an adaptive sum pool adds its bin to zero in row-major order. -/
theorem adaptivePool_sum_apply :
    (adaptivePool .sum x outputSize) o =
      (List.finRange (Shape.size (adaptivePoolBin o))).foldl
        (fun acc i => acc + adaptivePoolInput x o (Shape.Coord.unlinearize i)) 0 :=
  Tensor.get_ofCoordFn _ o

/-- In the left fold, an entry of an adaptive average pool divides the sum of its bin once by its
number of cells. -/
theorem adaptivePool_avg_apply (countIncludePad : Bool) :
    (adaptivePool (.avg countIncludePad) x outputSize) o =
      Algebraic.divNat ((List.finRange (Shape.size (adaptivePoolBin o))).foldl
          (fun acc i => acc + adaptivePoolInput x o (Shape.Coord.unlinearize i)) 0)
        (Shape.size (adaptivePoolBin o)) :=
  Tensor.get_ofCoordFn _ o

/-- An entry of an adaptive maximum pool reads the input at the coordinate `adaptivePoolIndices`
selects, in every order. -/
theorem adaptivePool_max_apply (order : ReduceOrder := .leftFold) :
    adaptivePool .max x outputSize order o =
      match adaptivePoolIndices true x outputSize o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- An entry of an adaptive minimum pool reads the input at the coordinate `adaptivePoolIndices`
selects, in every order. -/
theorem adaptivePool_min_apply (order : ReduceOrder := .leftFold) :
    adaptivePool .min x outputSize order o =
      match adaptivePoolIndices false x outputSize o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

end AdaptiveReads

end TorchLean.Tensor
