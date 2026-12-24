/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Window
public import TorchLean.Tensor.Scatter
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Factorization
public import TorchLean.Tensor.Layers.Embedding
public meta import TorchLean.Tensor.Contract
public meta import TorchLean.Tensor.Factorization
public meta import TorchLean.Tensor.Layers.Embedding
public meta import TorchLean.Tensor.Cumulative
public meta import TorchLean.Tensor.Window
public meta import TorchLean.Tensor.Scatter
public meta import TorchLean.Tensor.Movement

/-!
# Strided loops against the forms of their definitions

Compiled code runs `contract`, `conv` and its two gradients, `pool`, `poolIndices`, `poolBackward`,
the cumulative scans, `reduce` and `broadcast` at flat offsets (`TorchLean/Tensor/Strided.lean`,
`TorchLean/Tensor/Window/Table.lean`, `TorchLean/Tensor/Movement.lean`,
`TorchLean/Tensor/Reduce.lean`), each through a `@[csimp]` theorem. These checks run them at `Float`
against the coordinate forms of their definitions and compare every entry word for word:
contractions in every arrangement (matrix products, batches, a transposed operand, two contracted
axes, outer products) and in three orders, convolutions with strides, padding, dilations, input
dilation, feature groups and batch groups, pools with padding, dilation and both modes, scans along
every axis, every reduction over one, several, all and no axes with and without `keepdim` in five
orders, and broadcasts along an axis, at the same rank and from a scalar, ties, NaN and empty axes
included. The block copies of `concatAxis` (`Tensor.cat` along every axis, segments of length zero
included), the gathers (`gather_eq_gatherFast`, `embedding` and a batched gather) and the Cholesky
factor and ridge solve, whose factor loops run over the earlier columns only and are computed once
per call, are compared the same way. So are the slices, pads and reversals with their pullbacks, the
scatters by every rule and their pullbacks, the tensors built in tasks (`Tensor.ofFlatFnTasks`) and
the packed binary32 arrays (`Float32Array`), whose C loops are compared with ordinary arrays of the
same values. The native units of 32-bit draws are compared with the exact fractions rounded once.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Strided

open TorchLean TorchLean.Tensor

/-- Values that depend on every flat index. -/
def values (s : Shape) (salt : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat ((i.val * 7919 + salt * 104729) % 1601) / 1000.0 - 0.8

/-- Values with ties and one NaN. -/
def ties (s : Shape) : Tensor Float s :=
  Tensor.ofFlatFn fun i => if i.val = 7 then 0.0 / 0.0 else Float.ofNat (i.val * 37 % 5)

/-- The same words at every entry. -/
def sameWords {s : Shape} (a b : Tensor Float s) : Bool :=
  (List.finRange (Shape.size s)).all fun i => (a.getFlat i).toBits == (b.getFlat i).toBits

/-- The same indices at every entry. -/
def sameIndices {s : Shape} {n : Nat} (a b : Tensor (Fin n) s) : Bool :=
  (List.finRange (Shape.size s)).all fun i => (a.getFlat i).val == (b.getFlat i).val

/-! ## Contractions -/

/-- `contract` in `order` against its definition through coordinates. -/
def contractAgrees {s t : Shape} (x : Tensor Float s) (y : Tensor Float t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.ContractValid s t dims batchDims)
    (order : ReduceOrder) : Bool :=
  sameWords (contract x y dims batchDims _ h rfl order)
    (Tensor.ofCoordFn fun o => order.fold _ (· + ·) 0 fun i =>
      x (s.contractLeft t dims batchDims o (Shape.Coord.unlinearize i)) *
        y (h.contractRight o (Shape.Coord.unlinearize i)))

/-- The axis pair `(a, b)`. -/
def pair {m n : Nat} (a b : Nat) (ha : a < m := by decide) (hb : b < n := by decide) :
    Fin m × Fin n :=
  (⟨a, ha⟩, ⟨b, hb⟩)

/-- The arrangements of `contract` below in `order`: a matrix times a vector, a vector times a
matrix, a matrix product, a batched product, a transposed left operand, two contracted axes, an
outer product and a batched outer product. -/
def contractions (order : ReduceOrder) : Array Bool :=
  #[ contractAgrees (values [5, 7] 1) (values [7] 2) [pair 1 0] [] ⟨by decide, by decide, by decide⟩
      order,
    contractAgrees (values [5] 3) (values [5, 3] 4) [pair 0 0] [] ⟨by decide, by decide, by decide⟩
      order,
    contractAgrees (values [4, 6] 5) (values [6, 3] 6) [pair 1 0] []
      ⟨by decide, by decide, by decide⟩ order,
    contractAgrees (values [2, 3, 4] 7) (values [2, 4, 5] 8) [pair 2 1] [pair 0 0]
      ⟨by decide, by decide, by decide⟩ order,
    contractAgrees (values [6, 4] 9) (values [6, 5] 10) [pair 0 0] []
      ⟨by decide, by decide, by decide⟩ order,
    contractAgrees (values [3, 4, 5] 11) (values [5, 3, 2] 12) [pair 0 1, pair 2 0] []
      ⟨by decide, by decide, by decide⟩ order,
    contractAgrees (values [3] 13) (values [4] 14) [] [] ⟨by decide, by decide, by decide⟩ order,
    contractAgrees (values [2, 3] 15) (values [2, 4] 16) [] [pair 0 0]
      ⟨by decide, by decide, by decide⟩ order ]

#guard (contractions .leftFold).all id
#guard (contractions .pairwise).all id
#guard (contractions (.blocked 2)).all id

/-! ## Convolutions -/

/-- `conv` and its gradients against their definitions through coordinates: the forward against
`convWith` with the left fold of the window, and the gradients against the folds of
`convBackwardInput_apply` and `convBackwardWeight_apply`. -/
def convAgrees {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) : Array Bool :=
  let x := values s 1
  let w := values t 2
  let dy := values (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) 3
  #[ sameWords (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid)
      (convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups
        fun n a b => (List.finRange n).foldl (fun acc i => acc + a i * b i) 0),
    sameWords
      (convBackwardInput w dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid dy)
      (Tensor.ofCoordFn fun c =>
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
          0),
    sameWords
      (convBackwardWeight x dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid dy)
      (Tensor.ofCoordFn fun k =>
        (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
            inputDilation dilation batchGroups))).foldl
          (fun acc i =>
            acc +
              (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation
                  batchGroups k (Shape.Coord.unlinearize i) then
                getPositionsOrZero x dims.input
                  (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation
                    groups batchGroups k (Shape.Coord.unlinearize i))
              else 0) *
                getPositionsOrZero dy
                  (dims.output stride padLow padHigh inputDilation dilation batchGroups)
                  (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
                    batchGroups k (Shape.Coord.unlinearize i)))
          0) ]

-- Two feature groups, strides `(2, 1)`, low padding `(1, 0)`, high padding `(0, 1)`, input
-- dilation `(1, 2)` and dilation `(2, 1)`.
#guard (convAgrees (Shape.ConvDims.channelsFirst (n := 2) (c := 4) (o := 6) (i := 2)
    (spatial := [7, 6]) (kernel := [3, 2]) rfl) (fun j => [2, 1].getD j.val 1)
    (fun j => [1, 0].getD j.val 0) (fun j => [0, 1].getD j.val 0) (fun j => [1, 2].getD j.val 1)
    (fun j => [2, 1].getD j.val 1) 2 1 (by decide)).all id
-- Two batch groups over one spatial axis, padding `1` on both sides.
#guard (convAgrees (Shape.ConvDims.channelsFirst (n := 4) (c := 2) (o := 4) (i := 2)
    (spatial := [5]) (kernel := [3]) rfl) (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => 1)
    (fun _ => 1) 1 2 (by decide)).all id
-- A kernel larger than the padded input along one axis: no window there.
#guard (convAgrees (Shape.ConvDims.channelsFirst (n := 1) (c := 1) (o := 2) (i := 1)
    (spatial := [2, 4]) (kernel := [3, 2]) rfl) (fun _ => 1) (fun _ => 0) (fun _ => 0)
    (fun _ => 1) (fun _ => 1) 1 1 (by decide)).all id

/-! ## Pools -/

/-- `pool`, `poolIndices` and `poolBackward` against their definitions through coordinates, for
every reduction. -/
def poolAgrees {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) : Array Bool :=
  let x := ties s
  let dy := values (s.pool window ceilMode) 5
  let select (largest : Bool) : Tensor (Option s.Coord) (s.pool window ceilMode) :=
    Tensor.ofCoordFn fun o => poolSelect largest x fun i => poolSource o (Shape.Coord.unlinearize i)
  let read (largest : Bool) : Tensor Float (s.pool window ceilMode) :=
    Tensor.ofCoordFn fun o => match select largest o with
      | none => 0
      | some c => x c
  let offsets (p : Tensor (Option s.Coord) (s.pool window ceilMode)) : List (Option Nat) :=
    (List.finRange (Shape.size (s.pool window ceilMode))).map fun i =>
      (p.getFlat i).map fun c => (Shape.Coord.linearize c).val
  let backward (cells : Bool) (weight : Tensor Float (s.pool window ceilMode))
      (target : (s.pool window ceilMode).Coord → Option s.Coord) : Tensor Float s :=
    Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl (fun acc i =>
        if cells then
          (List.finRange (Shape.size (s.poolWindow window))).foldl (fun acc j =>
            if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) = some c then
              acc + weight (Shape.Coord.unlinearize i)
            else acc) acc
        else if target (Shape.Coord.unlinearize i) = some c then
          acc + weight (Shape.Coord.unlinearize i)
        else acc) 0
  let share (countIncludePad : Bool) : Tensor Float (s.pool window ceilMode) :=
    Tensor.ofCoordFn fun o => Algebraic.divNat (dy o) (poolCount countIncludePad o)
  #[ sameWords (pool .sum x window ceilMode) (Tensor.ofCoordFn fun o => poolSum x o),
    sameWords (pool (.avg false) x window ceilMode)
      (Tensor.ofCoordFn fun o => Algebraic.divNat (poolSum x o) (poolCount false o)),
    sameWords (pool (.avg true) x window ceilMode)
      (Tensor.ofCoordFn fun o => Algebraic.divNat (poolSum x o) (poolCount true o)),
    offsets (poolIndices true x window ceilMode) == offsets (select true),
    offsets (poolIndices false x window ceilMode) == offsets (select false),
    sameWords (pool .max x window ceilMode) (read true),
    sameWords (pool .min x window ceilMode) (read false),
    sameWords (poolBackward .sum x window ceilMode dy) (backward true dy fun _ => none),
    sameWords (poolBackward (.avg false) x window ceilMode dy)
      (backward true (share false) fun _ => none),
    sameWords (poolBackward .max x window ceilMode dy) (backward false dy (select true)),
    sameWords (poolBackward .min x window ceilMode dy) (backward false dy (select false)) ]

/-- A pool over the last two axes of `[2, 3, 7, 6]`: kernel `(3, 2)`, stride `2`, padding `1`
before both axes and `(1, 0)` after, dilation `(1, 2)`. -/
def window : Shape.Window (Shape.rank [2, 3, 7, 6]) :=
  { kernel := ![1, 1, 3, 2], stride := ![1, 1, 2, 2], padLow := ![0, 0, 1, 1],
    padHigh := ![0, 0, 1, 0], dilation := ![1, 1, 1, 2] }

#guard (poolAgrees window false).all id
#guard (poolAgrees window true).all id

/-! ## Scans -/

/-- The four scans along `dim` against the folds of their orders' trees in the left fold. -/
def scansAgree {s : Shape} (dim : Fin s.rank) : Array Bool :=
  let x := values s 1
  let y := ties s
  let higher := fun best a : Float => !(a == a) || ((best == best) && !decide (best > a))
  let lower := fun best a : Float => !(a == a) || ((best == best) && !decide (a > best))
  #[ sameWords (cumsum x dim) (ReduceOrder.scan .leftFold (· + ·) 0 x dim),
    sameWords (cumprod x dim) (ReduceOrder.scan .leftFold (· * ·) 1 x dim),
    sameWords (cummax y dim).1 (ReduceOrder.scanPick .leftFold higher y dim).1,
    sameIndices (cummax y dim).2 (ReduceOrder.scanPick .leftFold higher y dim).2,
    sameWords (cummin y dim).1 (ReduceOrder.scanPick .leftFold lower y dim).1,
    sameIndices (cummin y dim).2 (ReduceOrder.scanPick .leftFold lower y dim).2 ]

#guard ((List.finRange 3).map fun d => (scansAgree (s := [3, 5, 4]) d).all id).all id
#guard (scansAgree (s := [9]) ⟨0, by decide⟩).all id
#guard (scansAgree (s := [2, 0, 3]) ⟨2, by decide⟩).all id

/-! ## Reductions and broadcasts -/

/-- `reduce op` in `order` against its definition through coordinates: each output entry folds the
step of `op` in `order` over the entries of its fiber read through `Shape.reduceSource`, from the
seed, or without one from the first entry, `0` standing in for an empty fiber. -/
def reduceAgrees {s : Shape} (op : ReduceOp) [ReduceOp.Scalar op Float] (x : Tensor Float s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := Float)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (order : ReduceOrder) : Bool :=
  sameWords (reduce op x dims keepdim h order)
    (Tensor.ofCoordFn fun o =>
      let value := fun i : Fin (Shape.size (s.selectAxes dims)) =>
        x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))
      match ReduceOp.Scalar.seed (op := op) (α := Float) with
      | some seed => order.fold _ (ReduceOp.Scalar.step (op := op)) seed value
      | none =>
          if hpos : 0 < Shape.size (s.selectAxes dims) then
            (order.fold _ (Option.merge (ReduceOp.Scalar.step (op := op))) none
              fun i => some (value i)).getD (value ⟨0, hpos⟩)
          else 0)

/-- Every reduction over the axes `dims` of `x`, with and without `keepdim`, in five orders, two of
them grids. -/
def reductionsAgree {s : Shape} (x : Tensor Float s) (dims : List (Fin s.rank))
    (hpos : ∀ d ∈ dims, 0 < s.extent d) : Bool :=
  [ReduceOrder.leftFold, .pairwise, .blocked 2, .cudaTree, .grid 2 3].all fun order =>
    [false, true].all fun keepdim =>
      reduceAgrees .sum x dims keepdim (by simp) order &&
      reduceAgrees .prod x dims keepdim (by simp) order &&
      reduceAgrees .max x dims keepdim (fun _ => hpos) order &&
      reduceAgrees .min x dims keepdim (fun _ => hpos) order

-- One axis, two axes listed out of order, every axis, no axis.
#guard reductionsAgree (values [3, 4, 5] 1) [⟨1, by decide⟩] (by decide)
#guard reductionsAgree (ties [3, 4, 5]) [⟨2, by decide⟩, ⟨0, by decide⟩] (by decide)
#guard reductionsAgree (values [2, 3] 2) [⟨0, by decide⟩, ⟨1, by decide⟩] (by decide)
#guard reductionsAgree (values [2, 3] 3) [] (by decide)
-- An empty listed axis sums to the seed, an empty kept axis leaves no entry.
#guard [false, true].all fun keepdim =>
  reduceAgrees .sum (values [2, 0, 3] 4) [⟨1, by decide⟩] keepdim (by simp) .leftFold &&
  reduceAgrees .prod (values [2, 0, 3] 4) [⟨0, by decide⟩] keepdim (by simp) .pairwise

/-- `broadcast` against the pull along `broadcastSource`. -/
def broadcastAgrees {s t : Shape} (x : Tensor Float s) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) : Bool :=
  sameWords (broadcast x t dims h) (Tensor.ofCoordFn fun c => x (broadcastSource dims h c))

-- A vector along either axis of a matrix, extents of one at the same rank, and a scalar.
#guard broadcastAgrees (values [5] 1) (fun _ => ⟨1, by decide⟩)
  (Shape.broadcastDims_axis [3, 5] ⟨1, by decide⟩)
#guard broadcastAgrees (values [3] 2) (fun _ => ⟨0, by decide⟩)
  (Shape.broadcastDims_axis [3, 5] ⟨0, by decide⟩)
#guard broadcastAgrees (t := [2, 4, 3]) (ties [1, 4, 1]) _
  (Shape.BroadcastDims.sameRank (.cons (.inr rfl) (.cons (.inl rfl) (.cons (.inr rfl) .nil))))
#guard broadcastAgrees (t := [2, 3]) (values [] 3) _ (Shape.BroadcastDims.scalar [2, 3])

/-! ## Concatenation -/

/-- `cat` of three blocks along `dim`, of extents `sizes`, against the coordinate form of
`concatAxis`. -/
def catAgrees (s : Shape) (dim : Fin s.rank) (sizes : Fin 3 → Nat) : Bool :=
  let xs := fun i : Fin 3 => values (s.set dim (sizes i)) i.val
  let lengths := List.ofFn sizes
  let segments := fun i : Fin lengths.length => castShape (xs (i.cast List.length_ofFn)) (by
    rw [List.get_ofFn]
    exact List.set_eq_take_cons_drop _ (dim.isLt.trans_eq s.rank_eq_length))
  sameWords (concatAxis (s.take dim) (s.drop (dim + 1)) lengths segments)
    (Tensor.ofCoordFn fun c =>
      let part := (Shape.Coord.concatEquiv (s.take dim) (s.drop (dim + 1)) lengths).symm c
      segments part.1 part.2)

#guard ((List.finRange 3).map fun d => catAgrees [3, 4, 2] d ![2, 0, 3]).all id
#guard catAgrees [5] ⟨0, by decide⟩ ![1, 4, 2]
#guard catAgrees [2, 0, 3] ⟨2, by decide⟩ ![1, 2, 1]

/-! ## Gathers -/

/-- `embedding` of a `[7, 3]` table at `n` indices, and the gather of the second axis of a
`[4, 5, 2]` tensor batched along its first, against the coordinate form of `gather`. -/
def gatherAgrees (n : Nat) : Bool :=
  let table := values [7, 3] 8
  let indices : Tensor (Fin 7) [n] := Tensor.ofFlatFn fun i => ⟨i.val * 5 % 7, by omega⟩
  let rows := embedding table indices
  let expected : Tensor Float [n, 3] := Tensor.ofCoordFn fun (i, j, _) =>
    table (indices (i, ()), j, ())
  let x := values [4, 5, 2] 9
  let picks : Tensor (Einops.AxisTuple (Shape.extent [4, 5, 2]) [⟨1, by decide⟩]) [4, 6] :=
    Tensor.ofFlatFn fun i k => match k with | ⟨0, _⟩ => ⟨i.val * 3 % 5, Nat.mod_lt _ (by decide)⟩
  let h : Shape.GatherValid [4, 5, 2] [4, 6] [⟨1, by decide⟩] [(⟨0, by decide⟩, ⟨0, by decide⟩)] :=
    ⟨by decide, by decide, by decide⟩
  let gathered := gather x [⟨1, by decide⟩] [(⟨0, by decide⟩, ⟨0, by decide⟩)] picks [4, 6, 2] h
    (by decide)
  let reference : Tensor Float [4, 6, 2] := Tensor.ofCoordFn fun c =>
    let parts := Shape.Coord.appendEquiv [4, 6] [2] c
    x (h.source (picks parts.1) parts.1 parts.2)
  sameWords rows expected && sameWords gathered reference

#guard gatherAgrees 1 && gatherAgrees 9 && gatherAgrees 100

/-! ## Cholesky -/

/-- A symmetric positive-definite matrix: `values` times its transpose plus `n` on the diagonal. -/
def spd (n : Nat) : Tensor Float [n, n] :=
  let a := values [n, n] 5
  Tensor.ofCoordFn fun (i, j, _) =>
    Factorization.dotFn (fun k => a (i, k, ())) (fun k => a (j, k, ())) +
      (if i = j then Float.ofNat n else 0)

/-- `cholesky` and `solveRidge` against their closure forms: the factor read entry by entry from
the fold of `choleskyStep`, and the two substitutions of `triSolveFn`. Each column of the fold and
the forward solution are stored once they are computed, which keeps their values. -/
def choleskyAgrees (n : Nat) : Bool :=
  let a := spd n
  let b := Tensor.ofFlatFn (s := [n]) fun i => (values [n] 6).getFlat i
  -- Without the stored columns every read evaluates the earlier columns again.
  let columns := fun (A : Fin n → Fin n → Float) => (List.finRange n).foldl (fun cols j =>
      let column := Array.ofFn (Factorization.choleskyStep A cols j)
      cols ++ [fun i : Fin n => column[i.val]!]) []
  let cols := columns (get2 a)
  let factor : Fin n → Fin n → Float := fun i j => (cols.getD j.val fun _ => 0) i
  let ridge := columns (Factorization.addScaledIdFn (get2 a) 0.5)
  let ridgeFactor : Fin n → Fin n → Float := fun i j => (ridge.getD j.val fun _ => 0) i
  let forward := Array.ofFn (Factorization.triSolveFn ridgeFactor (Tensor.getScalar b))
  let x := Factorization.triSolveFn (fun i k => ridgeFactor k i) (fun i => forward[i.val]!)
    (upper := true)
  sameWords (cholesky a) (Tensor.ofCoordFn fun (i, j, _) => factor i j) &&
    sameWords (solveRidge a 0.5 b) (Tensor.ofFn x)

#guard choleskyAgrees 1 && choleskyAgrees 4 && choleskyAgrees 7

/-! ## Slices, pads and reversals -/

/-- `slice`, `narrow`, `pad`, their pullbacks and `flip` of a tensor of shape `s` against their read
lemmas: rows copied whole where the last axis keeps its step, and offsets tabulated per axis
elsewhere. -/
def movesAgree {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) (dim : Fin s.rank) (start length : Nat)
    (hn : start + length ≤ s.extent dim) (low high interior : Fin s.rank → Nat) : Array Bool :=
  let x := ties s
  let same {t : Shape} (a : Tensor Float t) (f : t.Coord → Float) :=
    sameWords a (Tensor.ofCoordFn f)
  let g := values (s.slice dims starts stops steps) 5
  let p := values (s.pad low high interior) 6
  let source (c : (s.slice dims starts stops steps).Coord) : s.Coord := Shape.Coord.ofFun fun d =>
    ⟨Shape.valueAt dims starts 0 d + Shape.valueAt dims steps 1 d *
        (Shape.Coord.get c (d.cast (s.rank_slice dims starts stops steps).symm)).val,
      h.add_mul_lt d _⟩
  -- The first coordinate of `t` that `place` sends to `c`.
  let preimage {t u : Shape} (place : t.Coord → u.Coord) (c : u.Coord) :=
    ((List.finRange (Shape.size t)).map Shape.Coord.unlinearize).find? fun e => place e = c
  #[ same (slice x dims starts stops steps h) fun c => x (source c),
    same (narrow x dim start length hn) fun c =>
      let split := Shape.Coord.setEquiv dim.val (shape := s) length c
      x (Shape.Coord.reindexEq (s.set_axisSize dim)
        ((Shape.Coord.setEquiv dim.val (shape := s) (s.axisSize dim)).symm
          (⟨start + split.1.val, by rw [Shape.axisSize_eq_extent]; omega⟩, split.2))),
    same (sliceBackward dims starts stops steps g) fun c =>
      ((preimage source c).map g).getD 0,
    same (pad x low high interior 2.5) fun c =>
      ((preimage (padPosition low high interior) c).map x).getD 2.5,
    same (padBackward low high interior p) fun c => p (padPosition low high interior c),
    same (flip x dims) fun c => x (Shape.Coord.ofFun fun d =>
      if d ∈ dims then (Shape.Coord.get c d).rev else Shape.Coord.get c d) ]

#guard (movesAgree (s := [6, 5]) [⟨0, by decide⟩] [1] [6] [2] (by decide) ⟨0, by decide⟩ 2 3
  (by decide) (fun d => d.val + 1) (fun _ => 2) (fun d => d.val)).all id
#guard (movesAgree (s := [3, 4, 5]) [⟨2, by decide⟩, ⟨0, by decide⟩] [0, 1] [5, 3] [3, 1]
  (by decide) ⟨1, by decide⟩ 1 2 (by decide) (fun _ => 0) (fun d => d.val)
  (fun d => 2 - d.val)).all id
#guard (movesAgree (s := [4, 0]) [⟨0, by decide⟩] [1] [3] [1] (by decide) ⟨0, by decide⟩ 1 0
  (by decide) (fun _ => 1) (fun _ => 1) (fun _ => 0)).all id

/-! ## Scatters -/

/-- `scatter` by `rule` and its pullbacks at `Float` against their coordinate forms, on `n` index
positions of which some name the same rows of `[5, 3]`, some name no row and some rows are named by
none: the forward against the fold of its definition; the pullback to the updates of a sum and of a
replacement, whose overwritten updates get zero; the product's, each update's against the product
of the others; and the extremum's even split at ties. The indices run along axis `1` of `[3, 5]`
too, where the updates' other axis comes first. -/
def scatterAgrees {s : Shape} (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t) : Array Bool :=
  let base := ties s
  let updates : Tensor Float (t ++ s.eraseAxes dims) := ties _
  let g := values s 3
  let positions := (List.finRange (Shape.size t)).map Shape.Coord.unlinearize
  let split := Shape.Coord.appendEquiv t (s.eraseAxes dims)
  let row (c : s.Coord) : Einops.AxisTuple s.extent dims := fun k => Shape.Coord.get c (dims.get k)
  let rest (c : s.Coord) : (s.eraseAxes dims).Coord :=
    (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
    fun k => Shape.Coord.get c ((s.otherAxes dims).get k)
  let landing (c : s.Coord) := positions.filter fun i => decide (indices i = some (row c))
  -- The output entries an update lands on: one, or none for a dropped update.
  let entry (u : (t ++ s.eraseAxes dims).Coord) := (List.finRange (Shape.size s)).filterMap fun o =>
    let c := Shape.Coord.unlinearize o
    if indices (split u).1 = some (row c) ∧ rest c = (split u).2 then some c else none
  let forward (rule : ScatterOp) [ScatterOp.Scalar rule Float] :=
    sameWords (scatter rule base dims indices updates) (Tensor.ofCoordFn fun c =>
      let landed := (landing c).map fun i => updates (split.symm (i, rest c))
      let combine := ScatterOp.Scalar.combine (op := rule) (α := Float)
      if rule.includesSelf then landed.foldl combine (base c)
      else match landed with
        | [] => base c
        | first :: others => others.foldl combine (ScatterOp.Scalar.start (op := rule) first))
  let read (x : Tensor Float s) (u : (t ++ s.eraseAxes dims).Coord) :=
    ((entry u).head?.map x).getD 0
  let extremum := scatter (.reduce .max) base dims indices updates
  let tied (c : s.Coord) := (if isExtremumTie (base c) (extremum c) then 1 else 0) +
    (landing c).countP fun i => isExtremumTie (updates (split.symm (i, rest c))) (extremum c)
  let shared : Tensor Float s := Tensor.ofCoordFn fun c => Algebraic.divNat (g c) (tied c)
  let (extremumBase, extremumUpdates) := scatterExtremumBackward true extremum base dims h indices
    updates g
  #[ forward .replace, forward (.reduce .sum), forward (.reduce .prod), forward (.reduce .max),
    forward (.reduce .min), forward (.reduce .sum false), forward (.reduce .max false),
    sameWords (scatterBackwardUpdates (.reduce .sum) dims h indices g) (Tensor.ofCoordFn (read g)),
    sameWords (scatterBackwardUpdates .replace dims h indices g) (Tensor.ofCoordFn fun u =>
      let i := (split u).1
      if positions.all fun j => decide (Shape.Coord.linearize j ≤ Shape.Coord.linearize i) ||
          !decide (indices j = indices i) then read g u else 0),
    sameWords (scatterProdBackward base dims h indices updates g).2 (Tensor.ofCoordFn fun u =>
      match (entry u).head? with
      | none => 0
      | some c => ((landing c).filter (· ≠ (split u).1)).foldl
          (fun acc j => acc * updates (split.symm (j, rest c))) (g c * base c)),
    sameWords extremumBase (Tensor.ofCoordFn fun c =>
      if isExtremumTie (base c) (extremum c) then shared c else 0),
    sameWords extremumUpdates (Tensor.ofCoordFn fun u =>
      if isExtremumTie (updates u) (read extremum u) then read shared u else 0) ]

/-- The row `7 i mod 6` of five at position `i`, `none` where it is no row. -/
def rows {s : Shape} (d : Fin s.rank) (n : Nat) (h : s.extent d = 5) :
    Tensor (Option (Einops.AxisTuple s.extent [d])) [n] :=
  Tensor.ofFlatFn fun i =>
    if hi : i.val * 7 % 6 < 5 then
      some fun k => ⟨i.val * 7 % 6, by simpa [Fin.eq_zero k, h] using hi⟩
    else none

#guard (scatterAgrees (s := [5, 3]) [⟨0, by decide⟩] (by decide) (rows ⟨0, by decide⟩ 9 rfl)).all id
#guard (scatterAgrees (s := [3, 5]) [⟨1, by decide⟩] (by decide) (rows ⟨1, by decide⟩ 9 rfl)).all id
#guard (scatterAgrees (s := [5, 0]) [⟨0, by decide⟩] (by decide) (rows ⟨0, by decide⟩ 4 rfl)).all id

/-! ## Tasks -/

/-- Tensors built in tasks against one loop: `Tensor.ofFlatFnTasks` at a work that gives tasks of
five entries, and tasks of one entry, of a grain that does not divide the length and of a grain past
it. -/
def tasksAgree : Array Bool :=
  let x := values [1000] 4
  let filled (grain : Nat) (h : 0 < grain) :=
    Storage.ofFnTasks grain (fun i : Fin 1000 => x.getFlat i) h
  let same (buffer : FloatArray) := buffer.size == 1000 &&
    (List.range 1000).all fun i =>
      (buffer.get! i).toBits == (x.buffer.get! i).toBits
  #[ same (Tensor.ofFlatFnTasks (s := [1000]) (2 ^ 16 - 1) x.getFlat).buffer,
    same (filled 1 (by decide)), same (filled 7 (by decide)), same (filled 5000 (by decide)) ]

#guard tasksAgree.all id

/-! ## Packed binary32 values -/

/-- `Float32Array` against the ordinary array of its values: pushes past the capacity, on an array
held twice, whose other holder keeps its values, and of a NaN of another payload, stored as the
canonical one; replacements, of a shared array too; slices, clamped and appended to themselves;
transposes; the fold; and the conversions from and to binary64. -/
def packedAgrees : Array Bool :=
  let bits (a : Array Float32) := a.map Float32.toBits
  let x : Array Float32 := (Array.range 77).map fun i =>
    if i = 9 then 0 / 0 else if i = 10 then -(0 / 0) else if i = 11 then -0.0 else
      Float32.ofNat (i * 7919 % 613) / 37 - 5
  let packed := Float32Array.ofArray x
  let same (a : Float32Array) (b : Array Float32) :=
    a.size == b.size && bits a.toArray == bits b && a.bytes.size == 4 * b.size &&
      (List.range b.size).all fun i =>
        (List.range 4).map (a.bytes.get! <| 4 * i + ·) == Float32Array.encode b[i]!
  let pushed := packed.push 2.5
  let replaced := if h : 5 < packed.size then packed.set 5 (0 / 0) h else packed
  let twice := packed.appendSlice 3 9 packed
  let wide : FloatArray := ⟨x.map Float32.toFloat⟩
  #[ same packed x, same pushed (x.push 2.5), same packed x, same replaced (x.set! 5 (0 / 0)),
    same packed x, same twice (x ++ x.extract 3 9), same (packed.appendSlice 70 1000 pushed)
      (x.push 2.5 ++ x.extract 70 77), same (packed.appendSlice 9 3 packed) x,
    if h : packed.size = 7 * 11 then
      same (packed.transpose2D 7 11 h) (Array.ofFn fun i : Fin 77 =>
        x[i.val / 7 + 11 * (i.val % 7)]!)
    else false,
    packed.foldl (fun acc v => acc ++ [v.toBits]) [] == (bits x).toList,
    same (Float32Array.ofArray (wide.data.map Float.toFloat32)) x ]

#guard packedAgrees.all id

/-! ## Draws -/

/-- The native unit of the 32-bit draw `d` at both widths against the exact fraction rounded once on
FloatLib's model, and the machine's conversion of `d` against core's. -/
def unitAgrees (d : Nat) : Bool :=
  let q : Rat := d / (2 ^ 32 : Nat)
  let same (α : Type) [Numeric.HostFloat α] [NatCast α] [Div α] : Bool :=
    Numeric.Word.toBits (Numeric.HostFloat.unitDraw d : α) == Numeric.Word.toBits
      (Numeric.HostFloat.ofModel (.ofRat (Numeric.HostFloat.format α) q) : α)
  let hosts := Numeric.HostFloat.ofNatFloat32 d == Float32.ofScientific d false 0 &&
    Numeric.HostFloat.ofNatFloat d == Float.ofScientific d false 0
  same Float32 && same Float && hosts

-- Draws spread over the range, those near the powers of two that binary32 rounds, and the last.
#guard ((List.range 200).map fun i => i * 21474837 + i).all unitAgrees
#guard [0, 2 ^ 24, 2 ^ 25, 2 ^ 31, 2 ^ 32 - 200].all fun b => ((List.range 200).map (b + ·)).all
  unitAgrees

/-! ## Shapes -/

#guard Shape.size [3, 0, 4] == 0 && Shape.size [] == 1 && Shape.size [2, 3, 4] == 24

end TorchLeanTest.Tensor.Strided
