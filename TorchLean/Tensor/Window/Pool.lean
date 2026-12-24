/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window.Table
public import TorchLean.Tensor.Options.Words

/-!
# Pools

`pool op x window ceilMode` is PyTorch's pooling (`ReduceWindow` for sums, maxima and minima, and
the average with or without the padding in the count), `smoothMaxPool` a log-sum-exp over each
window, and `adaptivePool` PyTorch's adaptive pooling. Sums add a window with `windowSum` in an
order of their own, and maxima and minima select an entry with `poolSelect`. `poolJVP` and
`poolBackward` are the derivatives.

Compiled code selects and adds through the window table of the pool's geometry
(`poolAxes`, `Shape.WindowAxes.table`): `poolIndices` runs as `poolIndicesFast` and `pool` as
`poolFast` (`@[csimp]`), from `poolSource_eq_table`, which reads `poolSource` as the table entry of
its window and cell. An average reads the count of its window from `poolCounts`, kept per geometry
as the table is. `TorchLean/Tensor/Window.lean` reads the entries of every pool and holds the
compiled gradient.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank rank_eq_length size_eq_prod)

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s t : Shape}

/-! ## Pooling -/

/-- The reduction of `pool`. `avg countIncludePad` divides the sum by the number of window cells
in the padded input, or with `countIncludePad := false` in the input itself. -/
inductive PoolOp
  /-- Sum, padding adding zero. -/
  | sum
  /-- Maximum, skipping padding. -/
  | max
  /-- Minimum, skipping padding. -/
  | min
  /-- Average, PyTorch's `count_include_pad`. -/
  | avg (countIncludePad : Bool)
  deriving DecidableEq, Repr

section Pool

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- The input coordinate under the window cell `k` of the output coordinate `o`, or `none` in the
padding. -/
def poolSource (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) :
    Option s.Coord :=
  if h : ∀ a, window.padLow a ≤ Shape.poolPosition window ceilMode o k a ∧
      Shape.poolPosition window ceilMode o k a - window.padLow a < s.extent a then
    some (Shape.Coord.ofFun fun a =>
      ⟨Shape.poolPosition window ceilMode o k a - window.padLow a, (h a).2⟩)
  else none

/-- The input entry under the window cell `k` of the output coordinate `o`, or zero in the
padding. -/
def poolInput (x : Tensor α s) (o : (s.pool window ceilMode).Coord)
    (k : (s.poolWindow window).Coord) : α :=
  match poolSource o k with
  | none => 0
  | some c => x c

/-- The sum of the entries `read i` of the `n` cells of a window from zero, in the order `order`:
in cell order in the left fold, the default, and with `order.fold` in another order. Fixed and
adaptive pools add their windows with it. -/
def windowSum {n : Nat} (read : Fin n → α) (order : ReduceOrder := .leftFold) : α :=
  match order with
  | .leftFold => (List.finRange n).foldl (fun acc i => acc + read i) 0
  | order => order.fold _ (· + ·) 0 read

/-- The sum over the window of the output coordinate `o` from zero, with padding adding zero, in
the order `order`, over the cells in row-major order in the left fold, the default. -/
def poolSum (x : Tensor α s) (o : (s.pool window ceilMode).Coord)
    (order : ReduceOrder := .leftFold) : α :=
  windowSum (fun i => poolInput x o (Shape.Coord.unlinearize i)) order

/-- The number of cells of the window of `o` that an average divides by: those in the padded input
when `countIncludePad`, those in the input otherwise. -/
def poolCount (countIncludePad : Bool) (o : (s.pool window ceilMode).Coord) : Nat :=
  (List.finRange (Shape.size (s.poolWindow window))).countP fun i =>
    if countIncludePad then
      decide (∀ a, Shape.poolPosition window ceilMode o (Shape.Coord.unlinearize i) a <
          s.extent a + window.padLow a + window.padHigh a)
    else (poolSource o (Shape.Coord.unlinearize i)).isSome

/-- The first cell of every window of a pool lies in the padded input, so `poolCount true` is
positive. -/
theorem poolCount_true_pos (o : (s.pool window ceilMode).Coord) : 0 < poolCount true o := by
  have hout : ∀ a : Fin s.rank, window.kernel a ≠ 0 ∧ Shape.Coord.index o a.val * window.stride a <
      s.extent a + window.padLow a + window.padHigh a :=
    fun a => Shape.kernel_ne_zero_and_mul_stride_lt_of_lt_poolExtent
      (Shape.Coord.index_lt_ofFn _ o a)
  have hpos : ∀ a, 0 < (s.poolWindow window).extent a := by
    intro a
    have ha : a.val < s.rank := by simpa [Shape.poolWindow, Shape.rank_eq_length] using a.isLt
    simpa [Shape.poolWindow, Shape.extent, Nat.pos_iff_ne_zero] using (hout ⟨a.val, ha⟩).1
  let first : (s.poolWindow window).Coord := Shape.Coord.ofFun fun a => ⟨0, hpos a⟩
  unfold poolCount
  simp only [ite_true]
  rw [List.countP_pos_iff]
  refine ⟨Shape.Coord.linearize first, List.mem_finRange _, ?_⟩
  rw [Shape.Coord.unlinearize_linearize, decide_eq_true_eq]
  intro a
  have hidx : Shape.Coord.index first a.val = 0 := by
    simp [first, Shape.Coord.index_ofFun]
  rw [Shape.poolPosition, hidx, zero_mul, add_zero]
  exact (hout a).2

/-- Whether `v` replaces `b` as the selected entry: when it is larger for a maximum or smaller for
a minimum, and always when it is a NaN (an entry not equal to itself). As in the IEEE 754-2019
`maximum` and `minimum`, `-0` is below `0`, with the signs read through `Algebraic.copysign 1`. -/
def pool.isWinner (largest : Bool) (v b : α) : Bool :=
  if largest then Context.isGreater v b || (!(Context.isGreater b v) &&
    (!(v == v) || (b == b && Context.isGreater (Algebraic.copysign 1 v) (Algebraic.copysign 1 b))))
  else Context.isGreater b v || (!(Context.isGreater v b) &&
    (!(v == v) || (b == b && Context.isGreater (Algebraic.copysign 1 b) (Algebraic.copysign 1 v))))

/-- The input coordinate a maximum (`largest`) or minimum selects in a window of `n` cells, where
`source i` is the input coordinate under cell `i`, or `none` in the padding: the first extremum
in cell order, skipping padding, with `-0` below `0` (`pool.isWinner`), where a NaN wins over
numbers and a later NaN replaces it. A window that holds no input entry selects nothing. Fixed and
adaptive pools select with it. -/
def poolSelect (largest : Bool) (x : Tensor α s) {n : Nat} (source : Fin n → Option s.Coord) :
    Option s.Coord :=
  (List.finRange n).foldl
    (fun best i =>
      match source i, best with
      | none, _ => best
      | some c, none => some c
      | some c, some b => if pool.isWinner largest (x c) (x b) then some c else best)
    none

/-- The input coordinate a maximum (`largest`) or minimum pool selects in each window by
`poolSelect`, in row-major window order. -/
def poolIndices (largest : Bool) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor (Option s.Coord) (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o => poolSelect largest x fun i => poolSource o (Shape.Coord.unlinearize i)

/-- The window geometry of a pool: every axis of the input, with the window of that axis and no
input dilation. Its windows are `Shape.pool s window ceilMode` and its cells
`Shape.poolWindow s window`. -/
def poolAxes (s : Shape) (window : Shape.Window s.rank) (ceilMode : Bool) :
    Shape.WindowAxes s.rank where
  extent := s.extent
  inputStride := s.stride
  outExtent a := Shape.poolExtent (s.extent a) (window.kernel a) (window.stride a)
    (window.padLow a) (window.padHigh a) (window.dilation a) ceilMode
  kernel := window.kernel
  step := window.stride
  padLow := window.padLow
  dilation := window.dilation
  inputDilation _ := 1

omit [Context α] in
/-- **The input coordinate under a pool's window cell, through the window table**: the table
entry of the window `o` and the cell `k` is the flat offset of `poolSource o k`, or the sentinel
`size s` in the padding. -/
theorem poolSource_eq_table (o : (s.pool window ceilMode).Coord)
    (k : (s.poolWindow window).Coord) :
    ((poolAxes s window ceilMode).table (Shape.size s)).getD
        ((Shape.Coord.linearize o).val * Shape.size (s.poolWindow window) +
          (Shape.Coord.linearize k).val) (Shape.size s) =
      match poolSource o k with
      | none => Shape.size s
      | some c => (Shape.Coord.linearize c).val := by
  unfold poolSource
  by_cases hin : ∀ a, window.padLow a ≤ Shape.poolPosition window ceilMode o k a ∧
      Shape.poolPosition window ceilMode o k a - window.padLow a < s.extent a
  · rw [dite_eq_left hin]
    refine (Shape.WindowAxes.table_getD_of_index (poolAxes s window ceilMode) (Shape.size s) o k
      (fun a => Shape.poolPosition window ceilMode o k a - window.padLow a) (fun a => by
        simp only [poolAxes, Shape.windowIndex?, Nat.mod_one, Nat.div_one, true_and]
        exact ite_eq_left (hin a))).trans ?_
    dsimp only
    rw [Shape.Coord.linearize_val_eq_sum]
    apply Finset.sum_congr rfl
    intro a _
    rw [Shape.Coord.get_ofFun]
    rfl
  · rw [dite_eq_right hin]
    obtain ⟨a, ha⟩ := Classical.not_forall.mp hin
    exact Shape.WindowAxes.table_getD_of_hole (poolAxes s window ceilMode) (Shape.size s) o k a
      (by
        simp only [poolAxes, Shape.windowIndex?, Nat.mod_one, Nat.div_one, true_and]
        exact ite_eq_right ha)

/-- The input entry under a pool's window cell is the entry at its table entry, zero at the
sentinel. -/
theorem poolInput_eq_table (x : Tensor α s) (o : (s.pool window ceilMode).Coord)
    (k : (s.poolWindow window).Coord) :
    poolInput x o k = x.getFlatOr (Shape.size s) rfl 0
      (((poolAxes s window ceilMode).table (Shape.size s)).getD
        ((Shape.Coord.linearize o).val * Shape.size (s.poolWindow window) +
          (Shape.Coord.linearize k).val) (Shape.size s)) := by
  rw [poolSource_eq_table]
  unfold poolInput
  cases poolSource o k with
  | none => simp [Tensor.getFlatOr]
  | some c => exact (Tensor.getFlatOr_linearize x 0 c rfl).symm

/-- One step of `poolIndicesFast` at the table entry `e` of a cell: the sentinel (an entry past the
input) keeps the selection, and an input entry replaces it when there is none yet or when it wins
over the selected one (`pool.isWinner`). -/
def poolIndicesFast.step (largest : Bool) (x : Tensor α s) (size : Nat)
    (hsize : Shape.size s = size) (best : Option Nat) (e : Nat) : Option Nat :=
  if h : e < size then
    match best with
    | none => some e
    | some b =>
      if h' : b < size then
        if pool.isWinner largest (x.getFlat ⟨e, hsize ▸ h⟩) (x.getFlat ⟨b, hsize ▸ h'⟩) then some e
        else best
      else best
  else best

/-- The coordinate of a selected flat offset. -/
def poolIndicesFast.coord (size : Nat) (hsize : Shape.size s = size) :
    Option Nat → Option s.Coord
  | none => none
  | some e => if h : e < size then some (Shape.Coord.unlinearize ⟨e, hsize ▸ h⟩) else none

/-- `poolIndices` through the window table (kept per geometry, `memoTable`): each window selects
over the flat offsets of its cells (`poolIndicesFast.step`), the sentinel skipped, and the selected
offset becomes a coordinate once. -/
def poolIndicesFast (largest : Bool) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor (Option s.Coord) (s.pool window ceilMode) :=
  let sizeX := Shape.size s
  let cells := Shape.size (s.poolWindow window)
  let table := (poolAxes s window ceilMode).memoTable sizeX
  Tensor.ofFlatFnTasks cells fun o =>
    poolIndicesFast.coord sizeX rfl (Fin.foldl cells (fun best i =>
      poolIndicesFast.step largest x sizeX rfl best (table.getD (o.val * cells + i.val) sizeX))
      none)

/-- Compiled code runs `poolIndices` as `poolIndicesFast`. -/
@[csimp] theorem poolIndices_eq_poolIndicesFast : @poolIndices = @poolIndicesFast := by
  funext α _ s _ largest x window ceilMode
  apply Tensor.ext
  intro o
  simp only [poolIndices, poolIndicesFast, Tensor.ofFlatFnTasks_eq_ofFlatFn,
    Tensor.get_ofCoordFn, Tensor.get_ofFlatFn,
    Fin.foldl_eq_finRange_foldl, Shape.WindowAxes.memoTable_eq, poolSelect]
  let off : Option s.Coord → Option Nat := Option.map fun c => (Shape.Coord.linearize c).val
  have hfold := List.foldl_hom off (l := List.finRange (Shape.size (s.poolWindow window)))
    (init := (none : Option s.Coord)) (g₁ := fun best i =>
      match poolSource o (Shape.Coord.unlinearize i), best with
      | none, _ => best
      | some c, none => some c
      | some c, some b => if pool.isWinner largest (x c) (x b) then some c else best)
    (g₂ := fun best i => poolIndicesFast.step largest x (Shape.size s) rfl best
      (((poolAxes s window ceilMode).table (Shape.size s)).getD
        ((Shape.Coord.linearize o).val * Shape.size (s.poolWindow window) + i.val) (Shape.size s)))
    (fun best i => by
      have he := poolSource_eq_table (window := window) (ceilMode := ceilMode) o
        (Shape.Coord.unlinearize i)
      rw [Shape.Coord.linearize_unlinearize] at he
      rw [he]
      cases poolSource o (Shape.Coord.unlinearize i) with
      | none => simp [poolIndicesFast.step]
      | some c =>
        cases best with
        | none => simp [poolIndicesFast.step, off]
        | some b =>
          have hc' : x.getFlat ⟨(Shape.Coord.linearize c).val,
              (Shape.Coord.linearize c).isLt⟩ = x c := rfl
          have hb' : x.getFlat ⟨(Shape.Coord.linearize b).val,
              (Shape.Coord.linearize b).isLt⟩ = x b := rfl
          simp only [poolIndicesFast.step, off, Option.map_some, (Shape.Coord.linearize c).isLt,
            (Shape.Coord.linearize b).isLt, dite_true, hc', hb']
          split_ifs <;> rfl)
  simp only [off, Option.map_none] at hfold
  rw [hfold]
  cases (List.finRange (Shape.size (s.poolWindow window))).foldl _ none with
  | none => rfl
  | some c =>
    simp only [Option.map_some, poolIndicesFast.coord, (Shape.Coord.linearize c).isLt, dite_true,
      Fin.eta, Shape.Coord.unlinearize_linearize]

/-- Pool `x` with `window`, along each axis windows of `kernel` cells spaced by `dilation`, moved by
`stride` over the input padded by `padLow` and `padHigh`, in PyTorch's floor or ceil mode. An axis
with the unit window is kept (`Shape.Window.unit`). A sum
adds the window to zero with `poolSum` in the order `order`, in row-major order in the left fold,
the default, with padding adding zero, and an average divides that sum once by the count
`poolCount` (`Algebraic.divNat`). A maximum or minimum reads the entry `poolIndices` selects, or
gives zero for a window of padding only, in every order. The `poolIndices` tensor is bound once,
outside the entries, so compiled code builds it once for all of them. -/
def pool (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) (order : ReduceOrder := .leftFold) :
    Tensor α (s.pool window ceilMode) :=
  match op with
  | .sum => Tensor.ofCoordFn fun o => poolSum x o order
  | .avg countIncludePad => Tensor.ofCoordFn fun o =>
      Algebraic.divNat (poolSum x o order) (poolCount countIncludePad o)
  | .max =>
      let selected := poolIndices true x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => x c
  | .min =>
      let selected := poolIndices false x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => x c

variable (x : Tensor α s) (window ceilMode)

/-- In the left fold, an entry of a sum pool adds its window to zero in row-major order. -/
@[simp] theorem pool_sum_apply
    (o : (s.pool window ceilMode).Coord) : (pool .sum x window ceilMode) o =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + poolInput x o (Shape.Coord.unlinearize i)) 0 :=
  Tensor.get_ofCoordFn _ o

/-- In the left fold, an entry of an average pool divides the sum of its window once by the count
of its cells. -/
@[simp] theorem pool_avg_apply (countIncludePad : Bool)
    (o : (s.pool window ceilMode).Coord) : (pool (.avg countIncludePad) x window ceilMode) o =
      Algebraic.divNat ((List.finRange (Shape.size (s.poolWindow window))).foldl
          (fun acc i => acc + poolInput x o (Shape.Coord.unlinearize i)) 0)
        (poolCount countIncludePad o) :=
  Tensor.get_ofCoordFn _ o

/-- An entry of a maximum pool reads the input at the coordinate `poolIndices` selects, in every
order. -/
@[simp] theorem pool_max_apply
    (o : (s.pool window ceilMode).Coord) (order : ReduceOrder := .leftFold) :
    pool .max x window ceilMode order o =
      match poolIndices true x window ceilMode o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- An entry of a minimum pool reads the input at the coordinate `poolIndices` selects, in every
order. -/
@[simp] theorem pool_min_apply
    (o : (s.pool window ceilMode).Coord) (order : ReduceOrder := .leftFold) :
    pool .min x window ceilMode order o =
      match poolIndices false x window ceilMode o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- The window geometry whose table is `0` at the cells that an average pool counts and the sentinel
`1` elsewhere: the input with its padding as part of the extent when `countIncludePad`, and the
input itself otherwise, every stride zero. -/
def poolCountAxes (s : Shape) (window : Shape.Window s.rank) (ceilMode countIncludePad : Bool) :
    Shape.WindowAxes s.rank :=
  { poolAxes s window ceilMode with
    extent := fun a =>
      if countIncludePad then s.extent a + window.padLow a + window.padHigh a else s.extent a
    inputStride := fun _ => 0
    padLow := fun a => if countIncludePad then 0 else window.padLow a }

/-- The count of every window of a pool, in row-major order (`poolCounts_getD`), kept per process
for the numbers of the geometry (`Shape.Positions.memo`). -/
def poolCounts (s : Shape) (window : Shape.Window s.rank) (ceilMode countIncludePad : Bool) :
    Array Nat :=
  let axes := poolCountAxes s window ceilMode countIncludePad
  Shape.Positions.memo (axes.numbers 1) "pool counts" fun _ =>
    let cells := Shape.size (s.poolWindow window)
    let table := axes.table 1
    let all := List.finRange cells
    Array.ofFn fun o : Fin (Shape.size (s.pool window ceilMode)) =>
      all.countP fun i => table.getD (o.val * cells + i.val) 1 == 0

omit [Storage α] [Context α] in
/-- **The kept count of a window is its count.** -/
theorem poolCounts_getD (countIncludePad : Bool) (o : (s.pool window ceilMode).Coord) :
    (poolCounts s window ceilMode countIncludePad).getD (Shape.Coord.linearize o).val 0 =
      poolCount countIncludePad o := by
  change (Array.ofFn _).getD _ _ = _
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
    dite_eq_left (Shape.Coord.linearize o).isLt, Option.getD_some, poolCount]
  congr 1
  funext i
  have hi := congrArg Fin.val (Shape.Coord.linearize_unlinearize (s := s.poolWindow window) i)
  refine (congrArg (fun n => ((poolCountAxes s window ceilMode countIncludePad).table 1).getD
    ((Shape.Coord.linearize o).val * Shape.size (s.poolWindow window) + n) 1 == 0) hi.symm).trans
    ((congrArg (· == 0) (Shape.WindowAxes.table_getD
      (poolCountAxes s window ceilMode countIncludePad) 1 o (Shape.Coord.unlinearize i))).trans ?_)
  simp only [poolCountAxes, poolAxes, Shape.windowIndex?, Nat.mul_zero,
    Finset.sum_const_zero, Nat.mod_one, Nat.div_one, true_and]
  have hone (p : Prop) [Decidable p] : ((if p then 0 else 1 : Nat) == 0) = decide p := by
    split_ifs with h <;> simp [h]
  rw [hone]
  cases countIncludePad with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Option.isSome_ite]
    change _ = (poolSource o (Shape.Coord.unlinearize i)).isSome
    unfold poolSource
    split
    · next h => exact decide_eq_true h
    · next h => exact decide_eq_false h
  | true =>
    simp only [ite_true, Nat.zero_le, Nat.sub_zero, true_and, Option.isSome_ite]
    exact decide_eq_decide.mpr Iff.rfl

/-- `pool` with a sum or an average in the left fold through the window table (kept per
geometry, `memoTable`): each window adds the input entries at the flat offsets of its cells from
zero in cell order, zero at the sentinel, and an average divides once by the window's count, read
from `poolCounts`. Every other case is `pool`. -/
def poolFast (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) (order : ReduceOrder := .leftFold) :
    Tensor α (s.pool window ceilMode) :=
  match op, order with
  | .sum, .leftFold =>
    let sizeX := Shape.size s
    let cells := Shape.size (s.poolWindow window)
    let table := (poolAxes s window ceilMode).memoTable sizeX
    Tensor.ofFlatFnTasks cells fun o => Fin.foldl cells (fun acc i =>
      acc + x.getFlatOr sizeX rfl 0 (table.getD (o.val * cells + i.val) sizeX)) 0
  | .avg countIncludePad, .leftFold =>
    let sizeX := Shape.size s
    let cells := Shape.size (s.poolWindow window)
    let table := (poolAxes s window ceilMode).memoTable sizeX
    let counts := poolCounts s window ceilMode countIncludePad
    Tensor.ofFlatFnTasks cells fun o => Algebraic.divNat (Fin.foldl cells (fun acc i =>
        acc + x.getFlatOr sizeX rfl 0 (table.getD (o.val * cells + i.val) sizeX)) 0)
      (counts.getD o.val 0)
  | op, order => pool op x window ceilMode order

/-- Compiled code runs `pool` as `poolFast`. -/
@[csimp] theorem pool_eq_poolFast : @pool = @poolFast := by
  funext α _ s _ op x window ceilMode order
  have hsum : ∀ o : (s.pool window ceilMode).Coord,
      (List.finRange (Shape.size (s.poolWindow window))).foldl
          (fun acc i => acc + poolInput x o (Shape.Coord.unlinearize i)) 0 =
        Fin.foldl (Shape.size (s.poolWindow window)) (fun acc i =>
          acc + x.getFlatOr (Shape.size s) rfl 0
            (((poolAxes s window ceilMode).table (Shape.size s)).getD
              ((Shape.Coord.linearize o).val * Shape.size (s.poolWindow window) + i.val)
              (Shape.size s))) 0 := by
    intro o
    rw [Fin.foldl_eq_finRange_foldl]
    congr 1
    funext acc i
    rw [poolInput_eq_table, Shape.Coord.linearize_unlinearize]
  cases op <;> cases order
  case sum.leftFold =>
    apply Tensor.ext
    intro o
    rw [pool_sum_apply]
    simp only [poolFast, Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.get_ofFlatFn,
      Shape.WindowAxes.memoTable_eq]
    exact hsum o
  case avg.leftFold countIncludePad =>
    apply Tensor.ext
    intro o
    rw [pool_avg_apply]
    simp only [poolFast, Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.get_ofFlatFn,
      Shape.WindowAxes.memoTable_eq, poolCounts_getD]
    rw [hsum o]
  all_goals rfl

/-- The directional derivative of `pool op` at `x` along `dx`. Sums and averages are linear, so it
pools `dx`, and a maximum or minimum pool reads `dx` at the coordinate `poolIndices` selects in
`x`, which at a tie is the derivative of the selected branch and not of the pool. As in `pool`,
the `poolIndices` tensor is bound once, outside the entries. -/
def poolJVP (op : PoolOp) (x dx : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  match op with
  | .sum => pool .sum dx window ceilMode
  | .avg countIncludePad => pool (.avg countIncludePad) dx window ceilMode
  | .max =>
      let selected := poolIndices true x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => dx c
  | .min =>
      let selected := poolIndices false x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => dx c

/-- The gradient of `pool op` with respect to its input, for the cotangent `dy`. A maximum or
minimum pool adds each output entry of `dy` into the coordinate it selected, in row-major order
of the output. A sum or average adds each entry of `dy`, divided by the count for an average, into
every input coordinate of its window, in row-major order of the output and then the window. -/
def poolBackward (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  match op with
  | .max => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices true x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0
  | .min => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices false x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0
  | .sum => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then acc + dy (Shape.Coord.unlinearize i)
              else acc)
            acc)
        0
  | .avg countIncludePad => Tensor.ofCoordFn fun c =>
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
        0

end Pool

/-- The coordinates that a maximum (`largest`) or minimum pool selects in two tensors read related
entries, for a relation between the tensors' entries at each coordinate that every choice of
`pool.isWinner` keeps. -/
theorem poolIndices_rel {β γ : Type} [Storage β] [Context β]
    [Storage γ] [Context γ]
    {R : β → γ → Prop} {largest : Bool} {x : Tensor β s} {y : Tensor γ s}
    {window : Shape.Window s.rank} {ceilMode : Bool} (hxy : ∀ c, R (x c) (y c))
    (hwins : ∀ a b c d, R a c → R b d →
      R (if pool.isWinner largest a b then a else b) (if pool.isWinner largest c d then c else d))
    (o : (s.pool window ceilMode).Coord) :
    Option.Rel (fun c d => R (x c) (y d))
      (poolIndices largest x window ceilMode o) (poolIndices largest y window ceilMode o) := by
  unfold poolIndices poolSelect
  rw [Tensor.get_ofCoordFn, Tensor.get_ofCoordFn]
  beta_reduce
  refine List.foldl_rel (r := Option.Rel fun c d => R (x c) (y d)) .none fun i _ p q hpq => ?_
  cases poolSource o (Shape.Coord.unlinearize i) with
  | none => exact hpq
  | some c =>
    cases hpq with
    | none => exact .some (hxy c)
    | @some b d hbd =>
      have h := hwins _ _ _ _ (hxy c) hbd
      dsimp only
      split_ifs at h ⊢ <;> exact .some h

/-- Maximum or minimum pools of two tensors are related entrywise, for a relation between the
tensors' entries at each coordinate that relates the zeros and that every choice of `pool.isWinner`
keeps. -/
theorem pool_rel {β γ : Type} [Storage β] [Context β]
    [Storage γ] [Context γ]
    {R : β → γ → Prop} {op : PoolOp} (hop : op = .max ∨ op = .min)
    {x : Tensor β s} {y : Tensor γ s} {window : Shape.Window s.rank} {ceilMode : Bool} (h0 : R 0 0)
    (hxy : ∀ c, R (x c) (y c))
    (hwins : ∀ largest a b c d, R a c → R b d →
      R (if pool.isWinner largest a b then a else b) (if pool.isWinner largest c d then c else d))
    (o : (s.pool window ceilMode).Coord) :
    R ((pool op x window ceilMode) o) ((pool op y window ceilMode) o) := by
  rcases hop with rfl | rfl
  · rw [pool_max_apply, pool_max_apply]
    have h := poolIndices_rel hxy (hwins true) o
    generalize poolIndices true x window ceilMode o = p at h ⊢
    generalize poolIndices true y window ceilMode o = q at h ⊢
    cases h <;> assumption
  · rw [pool_min_apply, pool_min_apply]
    have h := poolIndices_rel hxy (hwins false) o
    generalize poolIndices false x window ceilMode o = p at h ⊢
    generalize poolIndices false y window ceilMode o = q at h ⊢
    cases h <;> assumption

/-! ## Smooth maximum pooling -/

section SmoothMaxPool

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- The pivot of a smooth maximum pool at the output coordinate `o`: the maximum of the window for
`beta > 0` and its minimum otherwise, folded from the first window cell over every cell, with
padding read as zero. -/
def smoothMaxPoolPivot (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : α :=
  (List.finRange (Shape.size (s.poolWindow window))).foldl
    (fun pivot i =>
      if beta > 0 then Max.max pivot (poolInput x o (Shape.Coord.unlinearize i))
      else Min.min pivot (poolInput x o (Shape.Coord.unlinearize i)))
    (if h : 0 < Shape.size (s.poolWindow window) then poolInput x o (Shape.Coord.unlinearize ⟨0, h⟩)
    else 0)

/-- The shift of a smooth maximum pool at `o`: its pivot, or zero when the pivot is infinite,
where `∞ - ∞` would be NaN. -/
def smoothMaxPoolShift (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : α :=
  if Algebraic.isInf (smoothMaxPoolPivot beta x o) then 0 else smoothMaxPoolPivot beta x o

/-- The sum over the window of `o` of `exp (beta * (v - shift))`, from zero in row-major order. -/
def smoothMaxPoolSum (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (shift : α) : α :=
  (List.finRange (Shape.size (s.poolWindow window))).foldl
    (fun acc i => acc + MathFunctions.exp (beta *
      (poolInput x o (Shape.Coord.unlinearize i) - shift)))
    0

/-- Smooth maximum pooling, the log-sum-exp `beta⁻¹ log Σ exp (beta * v)` over each window of
`pool`, evaluated as `shift + log (Σ exp (beta * (v - shift))) / beta` with the shift of
`smoothMaxPoolShift`, the pivot of `smoothMaxPoolPivot` or zero when that is infinite. Padding is
read as zero. -/
def smoothMaxPool (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o =>
    let shift := smoothMaxPoolShift beta x o
    -- Dividing by `beta` rounds once, and at a subnormal `beta` the reciprocal `1 / beta`
    -- overflows, so a window whose sum is `1` would give `log 1 * (1 / beta) = 0 * ∞`, NaN.
    shift + MathFunctions.log (smoothMaxPoolSum beta x o shift) / beta

/-- The directional derivative of `smoothMaxPool` at `x` along `dx`: the sum over each window of
the softmax weight `exp (beta * (v - pivot)) / Σ` of each cell times the cell of `dx`. At an
infinite pivot, where no derivative exists, the weights are NaN. -/
def smoothMaxPoolJVP (beta : α) (x dx : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o =>
    let pivot := smoothMaxPoolPivot beta x o
    let sum := smoothMaxPoolSum beta x o pivot
    (List.finRange (Shape.size (s.poolWindow window))).foldl
      (fun acc i => acc + (MathFunctions.exp (beta *
          (poolInput x o (Shape.Coord.unlinearize i) - pivot)) / sum) *
        poolInput dx o (Shape.Coord.unlinearize i))
      0

/-- The gradient of `smoothMaxPool` for the cotangent `dy`: each output entry of `dy`, times the
softmax weight of each cell of its window, is added into the input coordinate of that cell, in
row-major order of the output and then the window. At an infinite pivot, where no
derivative exists, the weights are NaN. -/
def smoothMaxPoolBackward (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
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
      0

/-- An entry of a smooth maximum pool is its shift plus the logarithm of its sum of shifted
exponentials divided by `beta`. -/
@[simp] theorem smoothMaxPool_apply (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (o : (s.pool window ceilMode).Coord) :
    smoothMaxPool beta x window ceilMode o =
      let shift := smoothMaxPoolShift beta x o
      shift + MathFunctions.log (smoothMaxPoolSum beta x o shift) / beta :=
  Tensor.get_ofCoordFn _ o

end SmoothMaxPool

/-! ## Adaptive pooling -/

/-- The start of bin `i` of `out` bins over an axis of extent `n`: `⌊i * n / out⌋`. -/
def adaptivePoolStart (n out i : Nat) : Nat :=
  i * n / out

/-- The end of bin `i` of `out` bins over an axis of extent `n`: `⌈(i + 1) * n / out⌉`. -/
def adaptivePoolEnd (n out i : Nat) : Nat :=
  ((i + 1) * n + out - 1) / out

/-- Every adaptive-pooling bin is nonempty when the input and output extents are positive.

Both hypotheses are needed: an empty input axis gives `start = end = 0`, and `out = 0` makes both
quotients zero under Lean's total division. -/
theorem adaptivePoolStart_lt_adaptivePoolEnd (n out i : Nat) (hn : n ≠ 0) (hout : out ≠ 0) :
    adaptivePoolStart n out i < adaptivePoolEnd n out i := by
  unfold adaptivePoolStart adaptivePoolEnd
  have hle : i * n / out * out ≤ i * n := Nat.div_mul_le_self _ _
  rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero hout), Nat.add_mul,
    Nat.one_mul, Nat.succ_mul]
  generalize i * n = m at *
  generalize m / out * out = q at *
  have hpos : 1 ≤ n := Nat.pos_of_ne_zero hn
  have hstep : m + out + 1 ≤ m + n + out := by
    rw [Nat.add_right_comm m n out]
    exact Nat.add_le_add_left hpos _
  exact le_trans (Nat.add_le_add_right hle out) (Nat.le_sub_of_add_le hstep)

end TorchLean.Tensor

namespace TorchLean.Shape
variable {α : Type} [Storage α] {s t : Shape}

/-- The output shape of `adaptivePool`: `outputSize a` bins along each axis `a`. An axis whose
output size is its extent is kept, one cell per bin. -/
def adaptivePool (s : Shape) (outputSize : Fin s.rank → Nat) : Shape :=
  List.ofFn outputSize

end TorchLean.Shape

namespace TorchLean.Tensor
variable {α : Type} [Storage α] {s t : Shape}

/-- The bin of the output coordinate `o` of an adaptive pool: its width along each axis. -/
def adaptivePoolBin {s : Shape} {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) : Shape :=
  List.ofFn fun a : Fin s.rank =>
    adaptivePoolEnd (s.extent a) (outputSize a) (Shape.Coord.index o a.val) -
      adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val)

/-- The input coordinate at the cell `k` of the bin of `o`, if it lies in the input. -/
def adaptivePoolSource {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) (k : (adaptivePoolBin o).Coord) : Option s.Coord :=
  if h : ∀ a, adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val) +
      Shape.Coord.index k a.val < s.extent a then
    some (Shape.Coord.ofFun fun a =>
      ⟨adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val) +
        Shape.Coord.index k a.val, h a⟩)
  else none

/-- The input entry at the cell `k` of the bin of `o`, or zero outside the input. -/
def adaptivePoolInput [Zero α] (x : Tensor α s) {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) (k : (adaptivePoolBin o).Coord) : α :=
  match adaptivePoolSource o k with
  | none => 0
  | some c => x c

/-- The input coordinate an adaptive maximum (`largest`) or minimum pool selects in each bin by
`poolSelect`, in row-major bin order. -/
def adaptivePoolIndices [Context α] (largest : Bool) (x : Tensor α s)
    (outputSize : Fin s.rank → Nat) : Tensor (Option s.Coord) (s.adaptivePool outputSize) :=
  Tensor.ofCoordFn fun o =>
    poolSelect largest x fun i => adaptivePoolSource o (Shape.Coord.unlinearize i)

/-- PyTorch's adaptive pooling: `outputSize a` bins along each axis `a`, bin `i` of an axis of
extent `n` covering `⌊i * n / out⌋` to `⌈(i + 1) * n / out⌉`. A sum or average adds the bin from
zero with `windowSum` in the order `order`, in row-major order in the left fold, the default (an
average divides once by the number of its cells). A maximum or minimum reads the entry
`adaptivePoolIndices` selects, and is zero on an empty bin. Torch 2.8.0 also averages
`[0, 1, 2, 3, 4]` into `[0.5, 2, 3.5]`. No test runs this definition against torch, since the
importer lowers `adaptive_avg_pool` to slices, sums and divisions of its own. -/
def adaptivePool [Context α] (op : PoolOp) (x : Tensor α s) (outputSize : Fin s.rank → Nat)
    (order : ReduceOrder := .leftFold) : Tensor α (s.adaptivePool outputSize) :=
  Tensor.ofCoordFn fun o =>
    let read := fun i => adaptivePoolInput x o (Shape.Coord.unlinearize i)
    match op with
    | .sum => windowSum read order
    | .avg _ => Algebraic.divNat (windowSum read order) (Shape.size (adaptivePoolBin o))
    | .max =>
        match adaptivePoolIndices true x outputSize o with
        | none => 0
        | some c => x c
    | .min =>
        match adaptivePoolIndices false x outputSize o with
        | none => 0
        | some c => x c

end TorchLean.Tensor

plain_options TorchLean.Tensor.PoolOp
