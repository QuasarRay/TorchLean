/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window.Geometry
public import TorchLean.Tensor.Strided

/-!
# Window offset tables

A convolution or a pool reads, for every window and every cell of the window, one input entry or
a padding or input-dilation hole. Which entry depends only on the geometry: the extents, the
strides, the padding and the dilations. `Shape.WindowAxes r` is that geometry over `r` axes, and
`WindowAxes.table g sentinel` lists, window-major, the flat input offset under every cell of every
window, with `sentinel` at the holes. The compiled convolutions and pools read their inputs through
it at flat offsets, computing the table once per call, and once per geometry and process when the
caller keeps it with `Shape.Positions.memo`.

* `Shape.windowIndex?` is the input index along one axis under one cell of one window, or `none` in
  the low padding, between the points of the input-dilation grid, or past the input.
* `WindowAxes.table_getD` reads the table at a window and a cell given by their coordinates: the
  offset `∑ i, index i * inputStride i` when every axis has an index, and `sentinel` otherwise.
* Compiled code builds both tables, `table` and its inverse `sourceTable`, as grid tables
  (`gridTable`, `table_eq_tableFast`, `sourceTable_eq_sourceTableFast`): along each axis the offset
  under each index of a window and of a cell is computed once, and an entry adds one number per
  axis.
-/

@[expose] public section

namespace TorchLean.Shape

/-- Along one axis, the input index under the cell `k` of the window `o`: the position
`o * step + k * dilation` less `padLow`, divided by `inputDilation`, or `none` when the position is
in the low padding, between the points of the input-dilation grid, or past the input's `extent`. -/
def windowIndex? (extent step padLow dilation inputDilation o k : Nat) : Option Nat :=
  if padLow ≤ o * step + k * dilation ∧ (o * step + k * dilation - padLow) % inputDilation = 0 ∧
      (o * step + k * dilation - padLow) / inputDilation < extent then
    some ((o * step + k * dilation - padLow) / inputDilation)
  else none

/-- Along one axis, the window whose cell `k` lies on the input index `c`: the window
`(c * inputDilation + padLow - k * dilation) / step`, or `none` when the step is zero, when a zero
input dilation leaves only the index `0`, when the cell lies past the input position, or when the
position is not on the step grid. It is the inverse of `windowIndex?` along the axis; the window
it gives can be past the last one. -/
def windowSource? (step padLow dilation inputDilation c k : Nat) : Option Nat :=
  if step ≠ 0 ∧ (inputDilation ≠ 0 ∨ c = 0) ∧ k * dilation ≤ c * inputDilation + padLow ∧
      (c * inputDilation + padLow - k * dilation) % step = 0 then
    some ((c * inputDilation + padLow - k * dilation) / step)
  else none

/-- The geometry of a window over `r` axes: along axis `i`, an input of `extent i` entries at the
flat stride `inputStride i`, `outExtent i` windows of `kernel i` cells, moved by `step i`, with
`padLow i` padding before the input, cells spaced by `dilation i` and `inputDilation i - 1` holes
between input entries. -/
structure WindowAxes (r : Nat) where
  /-- The input extent along each axis. -/
  extent : Fin r → Nat
  /-- The flat stride of each axis in the input. -/
  inputStride : Fin r → Nat
  /-- The number of windows along each axis. -/
  outExtent : Fin r → Nat
  /-- The number of cells of a window along each axis. -/
  kernel : Fin r → Nat
  /-- The step between consecutive windows along each axis. -/
  step : Fin r → Nat
  /-- The padding before each axis. -/
  padLow : Fin r → Nat
  /-- The spacing of the cells of a window along each axis. -/
  dilation : Fin r → Nat
  /-- The spacing of the input entries along each axis. -/
  inputDilation : Fin r → Nat

/-- For every owner `o` of the shape of extents `owners` and every cell `k` of the shape of extents
`cells`, owner by owner, `read` of the sum over the axes `i` of `part i` at their indices there. The
parts are tabulated once per axis, over the indices of an owner and a cell along it, and the cells
of an owner add up its rows (`axisLoop`). `gridTable_eq` states the entries. -/
@[specialize] def gridTable {r : Nat} (owners cells : Fin r → Nat)
    (part : Fin r → Nat → Nat → Nat) (read : Nat → Nat) : Array Nat :=
  let parts := Array.ofFn fun i => Array.ofFn fun o : Fin (owners i) =>
    Array.ofFn fun k : Fin (cells i) => part i o.val k.val
  let extents := Array.ofFn owners
  let divisors := Array.ofFn fun i : Fin r => Shape.size ((List.ofFn owners).drop (i.val + 1))
  let count := Shape.size (List.ofFn owners)
  Fin.foldl count (fun out o =>
      axisLoop (fun e out => out.push (read e)) (List.ofFn fun i : Fin r =>
        (parts.getD i.val #[]).getD (o.val / divisors.getD i.val 0 % extents.getD i.val 0) #[])
        0 out)
    (Array.emptyWithCapacity (count * Shape.size (List.ofFn cells)))

/-- **The entries of a grid table**: at the owner `e / size cells` and the cell `e % size cells`,
`read` of the sum of the parts at their indices along each axis. -/
theorem gridTable_eq {r : Nat} (owners cells : Fin r → Nat) (part : Fin r → Nat → Nat → Nat)
    (read : Nat → Nat) :
    gridTable owners cells part read =
      Array.ofFn fun e : Fin (Shape.size (List.ofFn owners) * Shape.size (List.ofFn cells)) =>
        read (∑ i, part i
          (e.val / Shape.size (List.ofFn cells) /
            Shape.size ((List.ofFn owners).drop (i.val + 1)) % owners i)
          (e.val % Shape.size (List.ofFn cells) /
            Shape.size ((List.ofFn cells).drop (i.val + 1)) % cells i)) := by
  have hrow (o : Fin (Shape.size (List.ofFn owners))) (i : Fin r) :
      o.val / Shape.size ((List.ofFn owners).drop (i.val + 1)) % owners i < owners i := by
    have hr : Shape.rank (List.ofFn owners) = r := by simp [Shape.rank_eq_length]
    have h := (Shape.stride_pos_and_extent_pos (i.cast hr.symm)
      (Nat.pos_iff_ne_zero.mp (Nat.zero_lt_of_lt o.isLt))).2
    simp only [Shape.extent, List.getElem_ofFn] at h
    exact Nat.mod_lt _ h
  have hrows (o : Fin (Shape.size (List.ofFn owners))) : (List.ofFn fun i : Fin r =>
      ((Array.ofFn fun i => Array.ofFn fun o : Fin (owners i) =>
        Array.ofFn fun k : Fin (cells i) => part i o.val k.val).getD i.val #[]).getD
          (o.val / (Array.ofFn fun i : Fin r =>
            Shape.size ((List.ofFn owners).drop (i.val + 1))).getD i.val 0 %
            (Array.ofFn owners).getD i.val 0) #[]) =
      List.ofFn fun i : Fin r => Array.ofFn fun k : Fin (cells i) =>
        part i (o.val / Shape.size ((List.ofFn owners).drop (i.val + 1)) % owners i) k.val := by
    congr 1
    funext i
    simp [Array.getD_eq_getD_getElem?, hrow o i]
  simp only [gridTable, hrows, axisLoop_ofFn, Nat.zero_add]
  rw [Storage.fin_foldl_mul]
  have := Storage.toArray_fin_foldl_push_append (storage := instArrayStorage Nat)
    (fun e : Fin (Shape.size (List.ofFn owners) * Shape.size (List.ofFn cells)) =>
        read (∑ i, part i
          (e.val / Shape.size (List.ofFn cells) /
            Shape.size ((List.ofFn owners).drop (i.val + 1)) % owners i)
          (e.val % Shape.size (List.ofFn cells) /
            Shape.size ((List.ofFn cells).drop (i.val + 1)) % cells i))) #[]
  exact this.trans (Array.empty_append)

namespace WindowAxes

variable {r : Nat} (g : WindowAxes r)

/-- The windows, in row-major order of `outExtent`. -/
def windows : Shape :=
  List.ofFn g.outExtent

/-- The cells of a window, in row-major order of `kernel`. -/
def cells : Shape :=
  List.ofFn g.kernel

/-- The input index along axis `i` under the cell of flat index `k` of the window of flat index `o`
(`windowIndex?`). -/
def index? (o k : Nat) (i : Fin r) : Option Nat :=
  windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
    (o / Shape.size (g.windows.drop (i.val + 1)) % g.outExtent i)
    (k / Shape.size (g.cells.drop (i.val + 1)) % g.kernel i)

/-- The flat input offset under the cell of flat index `k` of the window of flat index `o`, or
`none` at a hole. -/
def offset? (o k : Nat) : Option Nat :=
  if (List.finRange r).all fun i => (g.index? o k i).isSome then
    some (List.ofFn fun i => (g.index? o k i).getD 0 * g.inputStride i).sum
  else none

/-- The flat input offset under every cell of every window, window-major (entry
`o * size cells + k` for the cell `k` of the window `o`), and `sentinel` at the holes. -/
def table (sentinel : Nat) : Array Nat :=
  Array.ofFn fun e : Fin (Shape.size g.windows * Shape.size g.cells) =>
    (g.offset? (e.val / Shape.size g.cells) (e.val % Shape.size g.cells)).getD sentinel

/-- `table` as a grid table (`gridTable`): along each axis the offset of the input index under each
cell of each window is tabulated once, a hole as a number past every offset, and an entry adds one
number per axis. -/
def tableFast (sentinel : Nat) : Array Nat :=
  let hole := (List.ofFn fun i => g.extent i * g.inputStride i).sum + 1
  gridTable g.outExtent g.kernel
    (fun i o k => (windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i)
      (g.inputDilation i) o k).elim hole (· * g.inputStride i))
    fun e => if e < hole then e else sentinel

/-- Compiled code builds the window table as `tableFast`, the same entries. -/
@[csimp] theorem table_eq_tableFast : @table = @tableFast := by
  funext r g sentinel
  rw [tableFast, gridTable_eq]
  change (Array.ofFn fun e : Fin (Shape.size g.windows * Shape.size g.cells) => _) =
    Array.ofFn fun e : Fin (Shape.size g.windows * Shape.size g.cells) => _
  congr 1
  funext e
  set o := e.val / Shape.size g.cells
  set k := e.val % Shape.size g.cells
  change (g.offset? o k).getD sentinel =
    if (∑ i, (g.index? o k i).elim ((List.ofFn fun i => g.extent i * g.inputStride i).sum + 1)
      (· * g.inputStride i)) < (List.ofFn fun i => g.extent i * g.inputStride i).sum + 1 then
      ∑ i, (g.index? o k i).elim ((List.ofFn fun i => g.extent i * g.inputStride i).sum + 1)
        (· * g.inputStride i) else sentinel
  simp only [List.sum_ofFn, offset?, List.all_eq_true, List.mem_finRange, true_implies]
  split
  · next h =>
    have hsum : (∑ i, (g.index? o k i).elim ((∑ i, g.extent i * g.inputStride i) + 1)
        (· * g.inputStride i)) = ∑ i, (g.index? o k i).getD 0 * g.inputStride i :=
      Finset.sum_congr rfl fun i _ => by
        obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp (h i)
        simp [hj]
    rw [hsum, ite_eq_left, Option.getD_some]
    refine Nat.lt_succ_of_le (Finset.sum_le_sum fun i _ => Nat.mul_le_mul_right _ ?_)
    obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp (h i)
    rw [hj, Option.getD_some]
    unfold index? windowIndex? at hj
    split at hj
    · next hc =>
      cases hj
      exact hc.2.2.le
    · cases hj
  · next h =>
    obtain ⟨i, hi⟩ := not_forall.mp h
    rw [ite_eq_right, Option.getD_none]
    have hle := Finset.single_le_sum (f := fun i => (g.index? o k i).elim
      ((∑ i, g.extent i * g.inputStride i) + 1) (· * g.inputStride i))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
    simp only [Option.not_isSome_iff_eq_none.mp hi, Option.elim_none] at hle
    omega

/-- A window has `r` axes. -/
theorem rank_windows : g.windows.rank = r := by
  simp [windows, Shape.rank_eq_length]

/-- A cell has `r` axes. -/
theorem rank_cells : g.cells.rank = r := by
  simp [cells, Shape.rank_eq_length]

/-- At coordinates, `index?` reads the index of the window and of the cell along the axis. -/
theorem index?_linearize (co : Coord g.windows) (ck : Coord g.cells) (i : Fin r) :
    g.index? (Coord.linearize co).val (Coord.linearize ck).val i =
      windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
        (Coord.index co i) (Coord.index ck i) := by
  have ho := Coord.val_get_eq_div_mod co (i.cast g.rank_windows.symm)
  have hk := Coord.val_get_eq_div_mod ck (i.cast g.rank_cells.symm)
  rw [Coord.val_get, Fin.val_cast] at ho hk
  have heo : g.windows.extent (i.cast g.rank_windows.symm) = g.outExtent i := by
    simp only [windows, Shape.extent, List.getElem_ofFn]
    rfl
  have hek : g.cells.extent (i.cast g.rank_cells.symm) = g.kernel i := by
    simp only [cells, Shape.extent, List.getElem_ofFn]
    rfl
  rw [heo] at ho
  rw [hek] at hk
  unfold index?
  rw [ho, hk]
  rfl

/-- **The table entry of a window and a cell**, given by their coordinates, is the flat input
offset `∑ i, index i * inputStride i` when every axis has an input index (`windowIndex?`), and
`sentinel` otherwise. -/
theorem table_getD (sentinel : Nat) (co : Coord g.windows) (ck : Coord g.cells) :
    (g.table sentinel).getD
        ((Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val) sentinel =
      if ∀ i, (windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i)
          (g.inputDilation i) (Coord.index co i) (Coord.index ck i)).isSome then
        ∑ i, (windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i)
          (g.inputDilation i) (Coord.index co i) (Coord.index ck i)).getD 0 * g.inputStride i
      else sentinel := by
  have hk := (Coord.linearize ck).isLt
  have hlt : (Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val <
      Shape.size g.windows * Shape.size g.cells := by
    have := (Coord.linearize co).isLt
    calc (Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val
        < (Coord.linearize co).val * Shape.size g.cells + Shape.size g.cells := by omega
      _ = ((Coord.linearize co).val + 1) * Shape.size g.cells := by rw [Nat.succ_mul]
      _ ≤ Shape.size g.windows * Shape.size g.cells := Nat.mul_le_mul_right _ this
  have hpos : 0 < Shape.size g.cells := Nat.zero_lt_of_lt hk
  have hdiv : ((Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val) /
      Shape.size g.cells = (Coord.linearize co).val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hk, Nat.zero_add]
  have hmod : ((Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val) %
      Shape.size g.cells = (Coord.linearize ck).val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
  rw [table, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left hlt, Option.getD_some]
  simp only [hdiv, hmod, offset?, index?_linearize, List.all_eq_true, List.mem_finRange,
    true_implies, List.sum_ofFn]
  split_ifs <;> rfl

/-- Where every axis has an input index, the table entry is the flat offset of those indices. -/
theorem table_getD_of_index (sentinel : Nat) (co : Coord g.windows) (ck : Coord g.cells)
    (index : Fin r → Nat)
    (h : ∀ i, windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
      (Coord.index co i) (Coord.index ck i) = some (index i)) :
    (g.table sentinel).getD
        ((Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val) sentinel =
      ∑ i, index i * g.inputStride i := by
  rw [table_getD]
  simp [h]

/-- Where an axis has no input index, the table entry is the sentinel. -/
theorem table_getD_of_hole (sentinel : Nat) (co : Coord g.windows) (ck : Coord g.cells)
    (i : Fin r)
    (h : windowIndex? (g.extent i) (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
      (Coord.index co i) (Coord.index ck i) = none) :
    (g.table sentinel).getD
        ((Coord.linearize co).val * Shape.size g.cells + (Coord.linearize ck).val) sentinel =
      sentinel := by
  rw [table_getD, ite_eq_right]
  intro hall
  have := hall i
  rw [h] at this
  exact Bool.false_ne_true this

/-- The numbers of the geometry, axis by axis, then `sentinel`: the owner under which
`Shape.Positions.memo` keeps the table of `g`. -/
def numbers (sentinel : Nat) : Array Nat :=
  ((List.ofFn fun i => [g.extent i, g.inputStride i, g.outExtent i, g.kernel i, g.step i,
    g.padLow i, g.dilation i, g.inputDilation i]).flatten.toArray).push sentinel

/-- `table`, kept per process for the numbers of the geometry (`Shape.Positions.memo`), so a
caller computes it once per geometry. It is `table` (`memoTable_eq`). -/
def memoTable (sentinel : Nat) : Array Nat :=
  Shape.Positions.memo (g.numbers sentinel) "window table" fun _ => g.table sentinel

/-- The kept table is the table. -/
theorem memoTable_eq (sentinel : Nat) : g.memoTable sentinel = g.table sentinel :=
  rfl

/-- The input positions, in row-major order of `extent`. -/
def inputs : Shape :=
  List.ofFn g.extent

/-- An input position has `r` axes. -/
theorem rank_inputs : g.inputs.rank = r := by
  simp [inputs, Shape.rank_eq_length]

/-- The window along axis `i` whose cell of flat index `k` lies on the input position of flat
index `c` (`windowSource?`). -/
def sourceIndex? (c k : Nat) (i : Fin r) : Option Nat :=
  windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
    (c / Shape.size (g.inputs.drop (i.val + 1)) % g.extent i)
    (k / Shape.size (g.cells.drop (i.val + 1)) % g.kernel i)

/-- The flat offset, for the strides `outStride`, of the window whose cell of flat index `k` lies on
the input position of flat index `c`: `sentinel` when that window is past the last one along an
axis, and `sentinel + 1` when the cell lies on the position along no window. -/
def sourceOffset (outStride : Fin r → Nat) (sentinel c k : Nat) : Nat :=
  if (List.finRange r).all fun i => (g.sourceIndex? c k i).isSome then
    if (List.finRange r).all fun i => (g.sourceIndex? c k i).getD 0 < g.outExtent i then
      (List.ofFn fun i => (g.sourceIndex? c k i).getD 0 * outStride i).sum
    else sentinel
  else sentinel + 1

/-- The window offsets of every cell at every input position, position-major (entry
`c * size cells + k`), for the strides `outStride` of the windows: `sourceOffset`, `sentinel` past
the last window and `sentinel + 1` where the cell lies on the position along no window. -/
def sourceTable (outStride : Fin r → Nat) (sentinel : Nat) : Array Nat :=
  Array.ofFn fun e : Fin (Shape.size g.inputs * Shape.size g.cells) =>
    g.sourceOffset outStride sentinel (e.val / Shape.size g.cells) (e.val % Shape.size g.cells)

/-- `sourceTable` as a grid table (`gridTable`): along each axis the offset of the window whose cell
lies on each input index is tabulated once, a window past the last one as a number past every
offset, no window as a number past every sum without one, and an entry adds one number per axis. -/
def sourceTableFast (outStride : Fin r → Nat) (sentinel : Nat) : Array Nat :=
  let past := (List.ofFn fun i => g.outExtent i * outStride i).sum + 1
  let none := r * past + 1
  gridTable g.extent g.kernel
    (fun i c k => (windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
      c k).elim none fun j => if j < g.outExtent i then j * outStride i else past)
    fun e => if e < past then e else if e < none then sentinel else sentinel + 1

/-- Compiled code builds the source table as `sourceTableFast`, the same entries. -/
@[csimp] theorem sourceTable_eq_sourceTableFast : @sourceTable = @sourceTableFast := by
  funext r g outStride sentinel
  rw [sourceTableFast, gridTable_eq]
  change (Array.ofFn fun e : Fin (Shape.size g.inputs * Shape.size g.cells) => _) =
    Array.ofFn fun e : Fin (Shape.size g.inputs * Shape.size g.cells) => _
  congr 1
  funext e
  set c := e.val / Shape.size g.cells
  set k := e.val % Shape.size g.cells
  set past := (List.ofFn fun i => g.outExtent i * outStride i).sum + 1 with hpast
  have hpast' : past = (∑ i, g.outExtent i * outStride i) + 1 := by rw [hpast, List.sum_ofFn]
  clear_value past
  let part (i : Fin r) := (g.sourceIndex? c k i).elim (r * past + 1) fun j =>
    if j < g.outExtent i then j * outStride i else past
  change g.sourceOffset outStride sentinel c k =
    if ∑ i, part i < past then ∑ i, part i else if ∑ i, part i < r * past + 1 then sentinel
      else sentinel + 1
  have hmem (i : Fin r) : part i ≤ ∑ i, part i :=
    Finset.single_le_sum (f := part) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  simp only [sourceOffset, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq,
    List.sum_ofFn]
  split
  · next h =>
    have hpart (i : Fin r) : part i = if (g.sourceIndex? c k i).getD 0 < g.outExtent i then
        (g.sourceIndex? c k i).getD 0 * outStride i else past := by
      obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp (h i)
      simp [part, hj]
    split
    · next hin =>
      have hsum : ∑ i, part i = ∑ i, (g.sourceIndex? c k i).getD 0 * outStride i :=
        Finset.sum_congr rfl fun i _ => by rw [hpart, ite_eq_left (hin i)]
      rw [hsum, ite_eq_left]
      rw [hpast']
      exact Nat.lt_succ_of_le (Finset.sum_le_sum fun i _ => Nat.mul_le_mul_right _ (hin i).le)
    · next hin =>
      obtain ⟨i, hi⟩ := not_forall.mp hin
      have hi' := hmem i
      rw [hpart, ite_eq_right hi] at hi'
      have hle : ∑ i, part i ≤ r * past := by
        refine (Finset.sum_le_card_nsmul _ _ past fun i _ => ?_).trans (by simp)
        rw [hpart]
        split
        · next hj =>
          exact (Nat.mul_le_mul_right _ hj.le).trans ((Finset.single_le_sum
            (f := fun i => g.outExtent i * outStride i) (fun _ _ => Nat.zero_le _)
            (Finset.mem_univ i)).trans (hpast' ▸ Nat.le_succ _))
        · exact le_rfl
      rw [ite_eq_right (Nat.not_lt.mpr hi'), ite_eq_left (Nat.lt_succ_of_le hle)]
  · next h =>
    obtain ⟨i, hi⟩ := not_forall.mp h
    have hi' := hmem i
    simp only [part, Option.not_isSome_iff_eq_none.mp hi, Option.elim_none] at hi'
    have : past ≤ r * past := Nat.le_mul_of_pos_left _ (Nat.zero_lt_of_lt i.isLt)
    rw [ite_eq_right (Nat.not_lt.mpr (this.trans ((Nat.le_succ _).trans hi'))),
      ite_eq_right (Nat.not_lt.mpr hi')]

/-- At coordinates, `sourceIndex?` reads the index of the position and of the cell along the
axis. -/
theorem sourceIndex?_linearize (cc : Coord g.inputs) (ck : Coord g.cells) (i : Fin r) :
    g.sourceIndex? (Coord.linearize cc).val (Coord.linearize ck).val i =
      windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
        (Coord.index cc i) (Coord.index ck i) := by
  have hc := Coord.val_get_eq_div_mod cc (i.cast g.rank_inputs.symm)
  have hk := Coord.val_get_eq_div_mod ck (i.cast g.rank_cells.symm)
  rw [Coord.val_get, Fin.val_cast] at hc hk
  have hec : g.inputs.extent (i.cast g.rank_inputs.symm) = g.extent i := by
    simp only [inputs, Shape.extent, List.getElem_ofFn]
    rfl
  have hek : g.cells.extent (i.cast g.rank_cells.symm) = g.kernel i := by
    simp only [cells, Shape.extent, List.getElem_ofFn]
    rfl
  rw [hec] at hc
  rw [hek] at hk
  unfold sourceIndex?
  rw [hc, hk]
  rfl

/-- **The source table entry of an input position and a cell**, given by their coordinates: the
offset `∑ i, window i * outStride i` of the window whose cell lies on the position, when there is
one along every axis and it is in range, `sentinel` when one is past the last window, and
`sentinel + 1` when the cell lies on the position along no window. -/
theorem sourceTable_getD (outStride : Fin r → Nat) (sentinel : Nat) (cc : Coord g.inputs)
    (ck : Coord g.cells) :
    (g.sourceTable outStride sentinel).getD
        ((Coord.linearize cc).val * Shape.size g.cells + (Coord.linearize ck).val) sentinel =
      if ∀ i, (windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
          (Coord.index cc i) (Coord.index ck i)).isSome then
        if ∀ i, (windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
            (Coord.index cc i) (Coord.index ck i)).getD 0 < g.outExtent i then
          ∑ i, (windowSource? (g.step i) (g.padLow i) (g.dilation i) (g.inputDilation i)
            (Coord.index cc i) (Coord.index ck i)).getD 0 * outStride i
        else sentinel
      else sentinel + 1 := by
  have hk := (Coord.linearize ck).isLt
  have hlt : (Coord.linearize cc).val * Shape.size g.cells + (Coord.linearize ck).val <
      Shape.size g.inputs * Shape.size g.cells := by
    have := (Coord.linearize cc).isLt
    calc (Coord.linearize cc).val * Shape.size g.cells + (Coord.linearize ck).val
        < (Coord.linearize cc).val * Shape.size g.cells + Shape.size g.cells := by omega
      _ = ((Coord.linearize cc).val + 1) * Shape.size g.cells := by rw [Nat.succ_mul]
      _ ≤ Shape.size g.inputs * Shape.size g.cells := Nat.mul_le_mul_right _ this
  have hpos : 0 < Shape.size g.cells := Nat.zero_lt_of_lt hk
  have hdiv : ((Coord.linearize cc).val * Shape.size g.cells + (Coord.linearize ck).val) /
      Shape.size g.cells = (Coord.linearize cc).val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hk, Nat.zero_add]
  have hmod : ((Coord.linearize cc).val * Shape.size g.cells + (Coord.linearize ck).val) %
      Shape.size g.cells = (Coord.linearize ck).val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
  rw [sourceTable, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left hlt,
    Option.getD_some]
  simp only [hdiv, hmod, sourceOffset, sourceIndex?_linearize, List.all_eq_true,
    List.mem_finRange, true_implies, List.sum_ofFn, decide_eq_true_eq]

/-- `sourceTable`, kept per process for the numbers of the geometry and the strides
(`Shape.Positions.memo`). It is `sourceTable` (`memoSourceTable_eq`). -/
def memoSourceTable (outStride : Fin r → Nat) (sentinel : Nat) : Array Nat :=
  Shape.Positions.memo ((g.numbers sentinel).append (Array.ofFn outStride)) "window source table"
    fun _ => g.sourceTable outStride sentinel

/-- The kept source table is the source table. -/
theorem memoSourceTable_eq (outStride : Fin r → Nat) (sentinel : Nat) :
    g.memoSourceTable outStride sentinel = g.sourceTable outStride sentinel :=
  rfl

end WindowAxes

end TorchLean.Shape
