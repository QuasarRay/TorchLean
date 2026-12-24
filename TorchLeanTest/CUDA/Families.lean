/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Broadcast
public import TorchLean.CUDA.LibTorch.Claim
public import TorchLean.CUDA.LibTorch.Families
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Window.Pool
public import TorchLeanTest.Harness

/-!
# The kernel families on the CPU against the rules

The kernel families of the LibTorch runtime (`TorchLean.LibTorch.Families`) are Lean functions
whose programs the device runs. This file runs each family's program on the CPU, its reference at
every output index (`cpuWords`), the index tables first where it reads them, and checks the words
against the rule it computes, run on the same inputs in `Float32`:

* the reads of a broadcast operand against the rule of `Buffer.broadcastTo`
  (`Buffer.broadcastList`), at maps that insert, permute and join axes;
* the max pool and its pullback against `Tensor.pool .max` and `Tensor.poolBackward .max`, over
  one, two and three axes, with padding, strides, dilations and overlapping windows;
* the log-softmax rows and their pullback against `Tensor.logSoftmax` and
  `Tensor.logSoftmaxBackward`, along the middle axis of `(outer, cols, inner)`;
* the cross-entropy of logits and its pullbacks against `Tensor.crossEntropy .logits`,
  `Tensor.crossEntropyBackwardInput .logits` scaled by the cotangent and
  `Tensor.crossEntropyBackwardTarget .logits`, at both reductions, on rows whose tail underflows,
  so that the two-level normalizer runs;
* the scans against `Tensor.cumsum` and `Tensor.cumprod` in the left fold and the orders
  `blocked 2`, `blocked 3` and `blocked 8`, the scan from the last index against
  `Tensor.cumsumBackward`, the product's pullback against `Tensor.cumprodBackward`, and the sums
  along the axis in those orders against `Tensor.reduce .sum`, on fibers long enough for several
  chunks.

The words agree exactly, NaNs with any payload, since the CPU computes both with the same
functions. It also checks the bound analysis: `Kernel.CUDA.direct` gives every family a kernel
at these shapes and refuses a read past an input.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Families

open TorchLean
open TorchLean.LibTorch.Families
open TorchLeanTest.Harness (expect)

/-- The index tables of `n` entries as words of binary32 (`single`) or binary64: entry `i` of the
first is `i / 2 ^ 16` and of the second `i % 2 ^ 16`. -/
def tableWords (single : Bool) (n : Nat) : Array (Array UInt64) :=
  let word := fun (v : Nat) =>
    if single then (Float32.ofNat v).toBits.toUInt64 else (Float.ofNat v).toBits
  #[(Array.range n).map fun i => word (i / 65536), (Array.range n).map fun i => word (i % 65536)]

/-- The outputs of `f` at `p` on the CPU, its program's reference (`Kernel.Program.reference`,
which its expression computes) at every output index over the words `inputs`, the index tables
first where `f` reads them, as words of binary32 (`single`) or binary64. -/
def cpuWords {π : Type} (f : Family π) (p : π) (single : Bool) (inputs : Array (Array UInt64)) :
    Except String (Array UInt64) :=
  let all := (if f.tables then tableWords single ((f.need p)[0]?.getD 0).toNat else #[]) ++ inputs
  if single then
    let read := Kernel.Reader.ofArrays (all.map (·.map fun w => Float32.ofBits w.toUInt32))
    (Array.range (f.count p)).mapM fun i =>
      match (f.float32 p).reference read i.toUInt64 with
      | .ok y => .ok y.toBits.toUInt64
      | .error e => .error s!"{f.name} fails at {i}: {repr e}"
  else
    let read := Kernel.Reader.ofArrays (all.map (·.map Float.ofBits))
    (Array.range (f.count p)).mapM fun i =>
      match (f.float64 p).reference read i.toUInt64 with
      | .ok y => .ok y.toBits
      | .error e => .error s!"{f.name} fails at {i}: {repr e}"

/-- `cpuWords` in binary32, its failure an error. -/
def cpu32 {π : Type} (f : Family π) (p : π) (inputs : Array (Array Float32)) :
    IO (Array Float32) := do
  let words ← IO.ofExcept (cpuWords f p true (inputs.map (·.map (·.toBits.toUInt64))))
  pure (words.map fun w => Float32.ofBits w.toUInt32)

/-- The planes of `n` entries each of an output. -/
def planes {β : Type} (out : Array β) (n : Nat) : Array (Array β) :=
  (Array.range (out.size / n)).map fun j => out.extract (j * n) ((j + 1) * n)

/-- Whether two arrays of `Float32` agree word for word, NaNs with any payload. -/
def sameWords (a b : Array Float32) : Bool :=
  a.size == b.size && (a.zip b).all fun (x, y) =>
    x.toBits == y.toBits || (x.isNaN && y.isNaN)

/-- A tensor of shape `s` of `values`, row-major. -/
def tensorOf (s : Shape) (values : Array Float32) : Tensor Float32 s :=
  Tensor.ofCoordFn fun c => values[(Shape.Coord.linearize c).val]!

/-- `n` values from `values`, cycled from `start` with step `step`. -/
def cycle (values : Array Float32) (n start step : Nat) : Array Float32 :=
  (Array.range n).map fun i => values[(start + step * i) % values.size]!

/-- Values with ties, signed zeros, an infinity, a NaN and gaps that make a tail underflow. -/
def specials : Array Float32 :=
  #[0.5, -1.5, 2, 2, 0, -0.0, 3.25, -200, 1, -7, 0.125, 2]

/-- Ordinary values. -/
def ordinary : Array Float32 := #[0.5, -1.5, 2, 0.25, 3.25, -0.75, 1, -2, 0.125]

/-! ## Max pooling -/

/-- A pool of `channels` planes over three spatial axes: its geometry and its window on the
`[channels, d, h, w]` tensor, with a unit window on the channels. -/
structure Pool where
  /-- The planes. -/
  channels : Nat
  /-- The input extents. -/
  input : Nat × Nat × Nat
  /-- The window extents. -/
  kernel : Nat × Nat × Nat
  /-- The strides. -/
  stride : Nat × Nat × Nat
  /-- The dilations. -/
  dilation : Nat × Nat × Nat
  /-- The padding before each axis, also after it. -/
  low : Nat × Nat × Nat

/-- The shape `[channels, d, h, w]` of a pool's input. -/
def Pool.shape (g : Pool) : Shape := [g.channels, g.input.1, g.input.2.1, g.input.2.2]

/-- The extents of a triple. -/
def triple (t : Nat × Nat × Nat) : Array Nat := #[t.1, t.2.1, t.2.2]

/-- A pool's window on its input shape. -/
def Pool.window (g : Pool) : Shape.Window g.shape.rank :=
  let axis := fun (t : Nat × Nat × Nat) (unit : Nat) (i : Fin g.shape.rank) =>
    (#[unit] ++ triple t)[i.val]!
  { kernel := axis g.kernel 1, stride := axis g.stride 1, padLow := axis g.low 0,
    padHigh := axis g.low 0, dilation := axis g.dilation 1 }

/-- The family's geometry of a pool, its output extents those of the rule. -/
def Pool.family (g : Pool) : Option PoolShape :=
  let out := (g.shape.pool g.window false).drop 1
  PoolShape.ofAxes g.channels (triple g.input) out.toArray (triple g.kernel) (triple g.stride)
    (triple g.low) (triple g.dilation)

/-- Pools of one, two and three axes, with padding, strides, dilations and overlapping windows. -/
def pools : List Pool :=
  [ ⟨2, (1, 4, 4), (1, 2, 2), (1, 2, 2), (1, 1, 1), (0, 0, 0)⟩,
    ⟨3, (1, 5, 5), (1, 3, 3), (1, 1, 1), (1, 1, 1), (0, 1, 1)⟩,
    ⟨2, (1, 1, 9), (1, 1, 3), (1, 1, 2), (1, 1, 1), (0, 0, 1)⟩,
    ⟨1, (1, 1, 7), (1, 1, 2), (1, 1, 2), (1, 1, 2), (0, 0, 0)⟩,
    ⟨2, (3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1), (0, 0, 0)⟩ ]

/-- The max pool family and its pullback against `Tensor.pool .max` and `Tensor.poolBackward .max`
at every pool of `pools`, on values with ties and signed zeros and on values with a NaN. -/
def checkPools : IO Unit := do
  for (g, k) in pools.zipIdx do
    let some p := g.family | throw <| IO.userError s!"pool {k} has no family geometry"
    let n := g.shape.size
    let m := (g.shape.pool g.window false).size
    for (name, values) in
        [("ties", specials.filter (·.isFinite)), ("specials", specials.push (0 / 0))] do
      let x := cycle values n k 5
      let out ← cpu32 maxPool p #[x]
      let rule := (Tensor.pool .max (tensorOf g.shape x) g.window false).toArray
      expect s!"max pool {k} on {name}: the family's value is not the rule's"
        (sameWords (out.extract 0 m) rule)
      let dy := cycle ordinary m 2 3
      let dx ← cpu32 maxPoolBackward p #[dy, out.extract m (2 * m), out.extract (2 * m) (3 * m)]
      let ruleDx := (Tensor.poolBackward .max (tensorOf g.shape x) g.window false
        (tensorOf _ dy)).toArray
      expect s!"max pool {k} on {name}: the family's pullback is not the rule's"
        (sameWords dx ruleDx)

/-! ## Rows -/

/-- The `(outer, cols, inner)` layouts the rows are checked at. -/
def rows : List RowShape := [⟨3, 5, 1⟩, ⟨2, 4, 3⟩, ⟨4, 1, 1⟩, ⟨1, 7, 2⟩, ⟨2, 3, 1⟩]

/-- The shape `[outer, cols, inner]` of a row layout. -/
def rowShape (r : RowShape) : Shape := [r.outer.toNat, r.cols.toNat, r.inner.toNat]

/-- The middle axis of a row layout's shape. -/
def middle (r : RowShape) : Fin (rowShape r).rank := ⟨1, by simp [rowShape]⟩

/-- The log-softmax rows and their pullback against `Tensor.logSoftmax` and
`Tensor.logSoftmaxBackward`, and the cross-entropy and its pullbacks against
`Tensor.crossEntropy .logits`, `Tensor.crossEntropyBackwardInput .logits` times the cotangent and
`Tensor.crossEntropyBackwardTarget .logits`, at both reductions. -/
def checkRows : IO Unit := do
  for (r, k) in rows.zipIdx do
    let n := r.entries.toNat
    let f := r.fibers.toNat
    let s := rowShape r
    for (name, values) in [("ordinary", ordinary), ("specials", specials),
        ("NaN", specials.push (0 / 0)), ("infinity", specials.push (1 / 0))] do
      let label := s!"rows {k} on {name}"
      let x := cycle values n k 5
      let dY := cycle ordinary n 3 2
      -- Log-softmax and its pullback.
      let stats ← cpu32 logSoftmaxStats r #[x]
      let y ← cpu32 logSoftmax r #[x, stats.extract 0 f, stats.extract f (2 * f)]
      expect s!"{label}: the log-softmax is not the rule's"
        (sameWords y (Tensor.logSoftmax (tensorOf s x) (middle r)).toArray)
      let back ← cpu32 logSoftmaxBackwardStats r #[x, dY]
      let dX ← cpu32 logSoftmaxBackward r (#[x, dY] ++ planes back f)
      expect s!"{label}: the log-softmax pullback is not the rule's"
        (sameWords dX (Tensor.logSoftmaxBackward (tensorOf s x) (tensorOf s dY) (middle r)).toArray)
      -- The cross-entropy and its pullbacks.
      let w := cycle ordinary n 1 4
      let g : Float32 := 0.75
      let ce ← cpu32 crossEntropyStats r #[x]
      let fiberStats := #[ce.extract 0 f, ce.extract f (2 * f)]
      let bstats ← cpu32 crossEntropyBackwardStats r (#[x, w] ++ fiberStats)
      for reduction in [Loss.Reduction.mean, .sum] do
        let l : LossShape := { rows := r, mean := reduction == .mean }
        let loss ← cpu32 crossEntropy l (#[x, w] ++ fiberStats)
        let rule := Tensor.crossEntropy .logits (tensorOf s x) (tensorOf s w) (middle r) reduction
        expect s!"{label}, {repr reduction}: the cross-entropy is not the rule's"
          (sameWords loss #[rule])
        let grads ← cpu32 crossEntropyBackward l
          (#[x, w] ++ fiberStats ++ planes bstats f ++ #[#[g]])
        let ruleLogits := (Tensor.scale (Tensor.crossEntropyBackwardInput .logits (tensorOf s x)
          (tensorOf s w) (middle r) reduction) g).toArray
        let ruleTarget := (Tensor.crossEntropyBackwardTarget .logits (tensorOf s x) (middle r) g
          reduction).toArray
        expect s!"{label}, {repr reduction}: the logits pullback is not the rule's"
          (sameWords (grads.extract 0 n) ruleLogits)
        expect s!"{label}, {repr reduction}: the target pullback is not the rule's"
          (sameWords (grads.extract n (2 * n)) ruleTarget)

/-! ## Scans -/

/-- The layouts the scans are checked at: the rows', and fibers of 17 and 50 entries, which the
kernels cut into several chunks. -/
def scanRows : List RowShape := rows ++ [⟨2, 17, 1⟩, ⟨1, 50, 2⟩]

/-- The block widths and orders the scans are checked in: the left fold (width `1`) and `blocked 2`,
`blocked 3` and `blocked 8`. -/
def scanOrders : List (Nat × Tensor.ReduceOrder) :=
  [(1, .leftFold), (2, .blocked 2), (3, .blocked 3), (8, .blocked 8)]

/-- The scan of `x` at `p` on the CPU: the carries, then the entries from them. -/
def scan32 (p : ScanShape) (x : Array Float32) : IO (Array Float32) := do
  let carries ← cpu32 scanCarries p #[x]
  cpu32 scanEntries p #[x, carries]

/-- The scans against `Tensor.cumsum` and `Tensor.cumprod` in every order of `scanOrders`, the scan
from the last index against `Tensor.cumsumBackward`, and the cumulative product's pullback against
`Tensor.cumprodBackward`, along the middle axis of every layout of `scanRows`. -/
def checkScans : IO Unit := do
  for (r, k) in scanRows.zipIdx do
    let n := r.entries.toNat
    let s := rowShape r
    for (name, values) in [("ordinary", ordinary), ("specials", specials),
        ("NaN", specials.push (0 / 0))] do
      let label := s!"scan {k} on {name}"
      let x := cycle values n k 5
      for (w, order) in scanOrders do
        let sum ← scan32 (ScanShape.along s.toArray 1 0 w false) x
        expect s!"{label}, {repr order}: the cumulative sum is not the rule's"
          (sameWords sum (Tensor.cumsum (tensorOf s x) (middle r) order).toArray)
        let product ← scan32 (ScanShape.along s.toArray 1 1 w false) x
        expect s!"{label}, {repr order}: the cumulative product is not the rule's"
          (sameWords product (Tensor.cumprod (tensorOf s x) (middle r) order).toArray)
      for (w, order) in scanOrders do
        let p := ScanShape.along s.toArray 1 0 w false
        let partials ← cpu32 reducePartials p #[x]
        let total ← cpu32 reduceFibers p #[partials]
        expect s!"{label}, {repr order}: the sum along the axis is not the rule's"
          (sameWords total
            (Tensor.reduce .sum (tensorOf s x) [middle r] false (order := order)).toArray)
      let g := cycle ordinary n 3 2
      let dSum ← scan32 (ScanShape.along s.toArray 1 0 1 true) g
      expect s!"{label}: the cumulative sum's pullback is not the rule's"
        (sameWords dSum (Tensor.cumsumBackward (tensorOf s g) (middle r)).toArray)
      let dProduct ← cpu32 cumprodBackward r #[x, g]
      expect s!"{label}: the cumulative product's pullback is not the rule's"
        (sameWords dProduct
          (Tensor.cumprodBackward (tensorOf s x) (tensorOf s g) (middle r)).toArray)

/-! ## The bound analysis -/

/-- Whether `f` has a kernel at `p` in binary32 and binary64 (`Kernel.CUDA.direct`). -/
def has {π : Type} (f : Family π) (p : π) : Bool :=
  (Kernel.CUDA.direct .binary32 (f.float32 p).expression (f.count p) (f.need p) true).isOk &&
    (Kernel.CUDA.direct .binary64 (f.float64 p).expression (f.count p) (f.need p) true).isOk

/-- Broadcasts of two operands: the left one's shape and axis map, or `none` where it has the
output's shape, the right one's, and the output's shape. They cover a vector along each axis, a
scalar, extents of one, inserted axes between the input's, permuted axes, axes that join, and both
operands broadcast, as in a matrix product's table of products. -/
def broadcasts : List (Option (Array ℕ × Array ℕ) × (Array ℕ × Array ℕ) × Array ℕ) :=
  [ (none, (#[7], #[0, 1]), #[5, 7]), (none, (#[5], #[1, 0]), #[5, 7])
  , (none, (#[], #[0, 0]), #[5, 7]), (none, (#[], #[]), #[])
  , (none, (#[1], #[1]), #[30]), (none, (#[4], #[0, 1, 0]), #[3, 4, 5])
  , (none, (#[3, 5], #[1, 0, 2]), #[3, 4, 5]), (none, (#[3, 1, 5], #[1, 2, 3]), #[3, 4, 5])
  , (none, (#[4, 5], #[0, 1, 2]), #[3, 4, 5]), (none, (#[5, 3], #[2, 0, 1]), #[3, 4, 5])
  , (none, (#[3, 4, 5], #[1, 2, 3]), #[3, 4, 5]), (none, (#[1, 1], #[1, 2]), #[1, 1])
  , (some (#[2, 3, 4], #[1, 2, 3, 0]), (#[1, 4, 5], #[1, 0, 2, 3]), #[2, 3, 4, 5])
  , (some (#[6], #[1, 0]), (#[7], #[0, 1]), #[6, 7])
  , (some (#[], #[0]), (#[], #[0]), #[9]) ]

/-- The family's parameters of the operation of code `op` at an entry of `broadcasts`. -/
def broadcastShape (op : UInt64)
    (b : Option (Array ℕ × Array ℕ) × (Array ℕ × Array ℕ) × Array ℕ) : BroadcastShape :=
  let (left, right, out) := b
  let product (shape : Array ℕ) : ℕ := shape.foldl (· * ·) 1
  let side := fun (shape, map) => (product shape, LibTorch.Broadcast.reads shape out map)
  ⟨op, product out, left.elim (product out, [(1, 1)]) side, side right⟩

/-- At every map of `broadcasts` the weighted index of `Broadcast.reads` is the entry that the rule
of `Buffer.broadcastTo` reads (`Buffer.broadcastList`), and the family has a kernel; and `isMap`
refuses the maps `broadcastTo` refuses. -/
def checkBroadcasts : IO Unit := do
  for b@(left, right, out) in broadcasts do
    let p := broadcastShape 0 b
    let check := fun ((shape, map) : Array ℕ × Array ℕ) ((size, pairs) : ℕ × List (ℕ × ℕ)) => do
      expect s!"the broadcast of {shape} to {out} by {map} is refused"
        (LibTorch.Broadcast.isMap shape out map)
      expect s!"the reads {pairs} of the broadcast of {shape} to {out} by {map} are not the rule's"
        ((List.range p.count).map (Shape.weightedIndex pairs) ==
          LibTorch.Buffer.broadcastList shape.toList out.toList map.toList (List.range size))
    if let some left := left then check left p.left
    check right p.right
    for op in [0, 1, 2, 3, 4] do
      expect s!"the broadcast family has no kernel at {broadcast.key p}"
        (has broadcast { p with op })
  expect "two broadcasts that split one axis differently have different kernels"
    (LibTorch.Broadcast.reads #[2, 3] #[4, 2, 3] #[0, 1, 2] ==
      LibTorch.Broadcast.reads #[6] #[4, 6] #[0, 1])
  for (shape, out, map) in [(#[3], #[3, 4], #[0, 1]), (#[3], #[3, 3], #[1, 1]), (#[3], #[3], #[0]),
      (#[3], #[3, 4], #[1]), (#[3], #[3], #[2])] do
    expect s!"the map {map} of {shape} to {out} is taken" !LibTorch.Broadcast.isMap shape out map

/-- Every family has a kernel at the shapes above, in binary32 and binary64, and the analysis
refuses an expression that reads past its input. -/
def checkAnalysis : IO Unit := do
  for g in pools do
    let some p := g.family | throw <| IO.userError "a pool has no family geometry"
    expect s!"the max pool families have no kernel at {p.key}"
      (has maxPool p && has maxPoolBackward p)
  for r in rows do
    expect s!"a row family has no kernel at {r.key}"
      (has logSoftmaxStats r && has logSoftmax r && has logSoftmaxBackwardStats r &&
        has logSoftmaxBackward r && has crossEntropyStats r && has crossEntropyBackwardStats r &&
        has crossEntropy ⟨r, true⟩ && has crossEntropyBackward ⟨r, false⟩)
  for r in scanRows do
    expect s!"the cumulative product's pullback has no kernel at {r.key}" (has cumprodBackward r)
    for (w, _) in scanOrders do
      for (op, reverse) in [(0, false), (1, false), (0, true)] do
        let p := ScanShape.along (rowShape r).toArray 1 op w reverse
        expect s!"a scan family has no kernel at {p.key}" (has scanCarries p && has scanEntries p)
      let p := ScanShape.along (rowShape r).toArray 1 0 w false
      expect s!"a reduction family has no kernel at {p.key}"
        (has reducePartials p && has reduceFibers p)
  -- `x[i + 1]` over 8 entries reads past an input of 8, and `x[i % 3]` past one of 2.
  let past : Kernel.Expr Float32 [.index] .scalar :=
    .load 0 (.indexBinary .add (.var .zero) (.index 1))
  let wrapped : Kernel.Expr Float32 [.index] .scalar :=
    .load 0 (.indexBinary .mod (.var .zero) (.index 3))
  expect "the analysis takes a read past the input"
    !(Kernel.CUDA.direct .binary32 past 8 #[8] false).isOk
  expect "the analysis takes a read past a short input"
    !(Kernel.CUDA.direct .binary32 wrapped 8 #[2] false).isOk
  expect "the analysis refuses a read below the input's length"
    (Kernel.CUDA.direct .binary32 wrapped 8 #[3] false).isOk

/-- The checks of this file. -/
def run : IO Unit := do
  checkAnalysis
  checkBroadcasts
  checkPools
  checkRows
  checkScans
  IO.println "  kernel families on the CPU: the broadcasts' reads, the pools, log-softmax and \
    cross-entropy rows, and the cumulative sums and products with their pullbacks in the left \
    fold and blocked orders, give the rules' words, and the bound analysis refuses reads past an \
    input: ok"

end TorchLeanTest.CUDA.Families
