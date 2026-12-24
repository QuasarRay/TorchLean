/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Families
public import TorchLean.CUDA.Kernel.Fuse
public import TorchLean.CUDA.Kernel.Strided
public import TorchLean.CUDA.LibTorch.Pointwise
import TorchLean.Tensor.Trust

/-!
# Kernel families of the LibTorch buffer operations

A buffer operation whose entries read other entries than their own, a vector broadcast along an
axis or the cells of a pooling window, is written here once, as a Lean function of a
`Kernel.Reader` generic in the scalar type and in the operation's shape, and `Program.of`
instantiates it at `Float32` and `Float` with the proof that the program's expression computes it
(`Kernel.Program.evalAt_eq_reference`). Its kernel is that expression at the call's shape, rendered
with direct reads, which the bound analysis certifies (`Kernel.Expr.fits_of_readsWithin`) and one
thread per output entry writes (`Kernel.CUDA.direct`); the native code keeps the kernel of each
shape (`direct_source` in `csrc/libtorch/kernels.cpp`), so Lean generates it once per shape, and
launches it with no bounds record to read back. A family of several outputs computes them as
planes of one output, one launch for all of them.

A kernel that compares an index with a number it stored, the cell a pooling window selected,
reads the index from the native code's index tables, its inputs `0` and `1`, before the
operation's own: entry `i` of the first is `i / 2 ^ 16` and of the second `i % 2 ^ 16`, so the two
halves are exact in binary32 and binary64 for every index of a buffer.

* `broadcast`: `x op v` with either operand a broadcast by any axis map, read in place at the
  weighted index of the output's (`Broadcast.reads`), for `op` LibTorch's sum, difference, product
  or quotient of two tensors (`Pointwise.add`, `Pointwise.sub`, `Pointwise.product`, `/`) or the
  mask `Pointwise.maskOf`: `Buffer.broadcastBinary`.
* `maxPool`: the maximum of every window of a pool of up to three spatial axes, by the rule of
  `Tensor.pool .max`, and the halves of the offset of the cell it selects, in one pass over each
  window; `maxPoolBackward` sends each window's cotangent to the cell it selected, the windows of
  each input cell in row-major order from `+0`, as `Tensor.poolBackward .max` adds them.
* the rows along the middle axis of an `(outer, cols, inner)` layout, every sum from `+0` in the
  rule's order: `logSoftmaxStats` and `logSoftmax` compute `LogSoftmax.vec`,
  `logSoftmaxBackwardStats` and `logSoftmaxBackward` `LogSoftmax.vecBackward`, and
  `crossEntropyStats`, `crossEntropy`, `crossEntropyBackwardStats` and `crossEntropyBackward`
  `Tensor.crossEntropy .logits` with `LogSoftmax.twoLevelVec` and its pullbacks to the logits
  (scaled by the cotangent) and to the target, with the device's `exp`, `log1p` and `expm1` and the
  two-level normalizer's inner sum taken unscaled (`LogSoftmax.log1pSum` rescales one that
  overflows).

* the scans along the middle axis of an `(outer, n, inner)` layout: `scanCarries` and
  `scanEntries` compute `Tensor.cumsum` and `Tensor.cumprod` in the left fold and every order
  `blocked w`, from the first index or from the last (`Tensor.cumsumBackward`), the carries of
  chunks of about `√n` positions and then every entry from its chunk's carry; `cumprodBackward`
  computes `Tensor.cumprodBackward`; `reducePartials` and `reduceFibers` compute the sum or the
  product of each fiber in an order `blocked w`, the block partials and then their chain.

Each branch of a family's function comes after its loops, which keeps its certificate small.
`TorchLeanTest.CUDA.Families` checks the families' functions on the CPU against the rules, word for
word. What the device computes for a kernel is the trusted part, as for the pointwise formulas
(`docs/TRUST_BOUNDARIES.md`).
-/

@[expose] public section

namespace TorchLean.LibTorch.Families

open Kernel

@[never_extract, extern "torchlean_cuda_buffer_generated", trusted generated Kernel.Expr.evalAt]
private opaque runNative (generate : @& (Unit → Kernel.CUDA.Direct)) (key : @& String)
    (inputs : @& Array Buffer) (planes : UInt32) (tables : Bool) : Array Buffer

/-- A kernel family: at each value of its parameters `π`, a kernel program in binary32 and in
binary64, the number of its output entries, every plane's, and the inputs' extents, the index
tables' first when `tables` is set. -/
structure Family (π : Type) where
  /-- The family's name, the start of its kernels' keys. -/
  name : String
  /-- The parameters' part of a kernel's key: two parameters with one key have one kernel. -/
  key : π → String
  /-- The program in binary32. -/
  float32 : π → Program Float32
  /-- The program in binary64. -/
  float64 : π → Program Float
  /-- The output entries, the planes together. -/
  count : π → Nat
  /-- The scalars each input holds at least, the index tables' first. -/
  need : π → Array UInt64
  /-- The planes the output is split into. -/
  planes : Nat := 1
  /-- Whether the kernel reads the two index tables, its inputs `0` and `1`, before the
  operation's. Their halves, up to `65535`, are exact in binary32 and binary64 only. -/
  tables : Bool := false

/-- The kernel of `f` at `p` in `format`, the direct-read kernel of `expr` (`Kernel.CUDA.direct`,
with the device's functions of one scalar), or the empty placeholder, which the native code
rejects. -/
def Family.launch {π : Type} (f : Family π) (format : Kernel.CUDA.Format)
    (expr : Expr format.Value [.index] .scalar) (p : π) : Kernel.CUDA.Direct :=
  match Kernel.CUDA.direct format expr (f.count p) (f.need p) true with
  | .ok launch => launch
  | .error _ => default

/-- The `f.planes` outputs of `f` at `p` over `inputs`, native buffers of one dtype, each of
`f.count p / f.planes` entries, parts of one new buffer. In binary16 and bfloat16 the kernel is the
binary32 program's with each operation rounded once to the dtype and each selected word copied, the
words of ATen's operations there. `none` for encoded inputs, and in those two dtypes for a family
that reads the index tables. The kernel is
generated only when the native code keeps none for the key of `f`, the dtype and `f.key p`. -/
@[no_expose] def Family.run {π : Type} (f : Family π) (p : π) (inputs : Array Buffer) :
    Option (Array Buffer) :=
  match inputs[0]? with
  | none => none
  | some first =>
    if inputs.any fun b => (Buffer.format? b).isSome then none else
    let narrow (format : String) : Array Buffer :=
      runNative (fun _ => f.launch .binary32 (f.float32 p).expression p)
        s!"{f.name} {format} {f.key p}" inputs f.planes.toUInt32 f.tables
    match Buffer.dtype first with
    | .float32 => some (narrow "binary32")
    | .float64 => some <| runNative (fun _ => f.launch .binary64 (f.float64 p).expression p)
        s!"{f.name} binary64 {f.key p}" inputs f.planes.toUInt32 f.tables
    | .float16 => if f.tables then none else some (narrow "binary16")
    | .bfloat16 => if f.tables then none else some (narrow "bfloat16")
    | .encoded => none

section Formulas

variable {α : Type} [Zero α] [One α] [OfScientific α] [Add α] [Sub α] [Mul α] [Div α] [Neg α]
  [FMA α] [BEq α] [LT α] [DecidableLT α] [LE α] [DecidableLE α] [ScalarFunctions α]

open TorchLean.LibTorch.Pointwise (add sub product isNaN signBit abs exp log1p expm1)

/-- Whether the halves `h` and `l` of an index are `high` and `low`: halves are exact numbers below
`2 ^ 16`, and `-1` for none, so the sum of the two differences' magnitudes is exact and is zero
exactly where both agree. -/
abbrev sameClass (h l high low : α) : Bool := abs (h - high) + abs (l - low) == 0

/-! ## Broadcasts read in place -/

/-- `x op v` at one entry of `x` (input `0`) and `v` (input `1`): for the code `op` `0`, `1`, `2`
and `3` LibTorch's sum, difference, product and quotient of two tensors, and for `4` `x` where `v`
is not zero and `+0` elsewhere (`Pointwise.maskOf`). -/
def broadcastOf (op : UInt64) (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let v ← read 1 i
  bif op == 0 then pure (add x v) else bif op == 1 then pure (sub x v)
  else bif op == 2 then product x v else bif op == 3 then pure (x / v)
  else bif v == 0 then pure 0 else pure x

/-! ## Max pooling -/

/-- The input coordinate along one axis of the cell at offset `k` of the window at output
coordinate `o`, `o * stride + k * dilation - low`, which wraps around below `low`: the cell is
inside the input exactly where it is below the axis's extent, since a wrapped coordinate is at
least `2 ^ 64 - low`. -/
abbrev axisCell (o k stride dilation low : UInt64) : UInt64 := o * stride + k * dilation - low

/-- The input coordinates of the cell at offset `k` of the window at output position `o` along the
three axes (`axisCell`), for the output extents `out1 × out2` after the first axis, the window
`k1 × k2` after the first axis, and the strides `s`, dilations `d` and padding before `p`. -/
abbrev cell0 (out1 out2 k1 k2 s0 d0 p0 o k : UInt64) : UInt64 :=
  axisCell (o / (out1 * out2)) (k / (k1 * k2)) s0 d0 p0

@[inherit_doc cell0]
abbrev cell1 (out1 out2 k1 k2 s1 d1 p1 o k : UInt64) : UInt64 :=
  axisCell ((o / out2) % out1) ((k / k2) % k1) s1 d1 p1

@[inherit_doc cell0]
abbrev cell2 (out2 k2 s2 d2 p2 o k : UInt64) : UInt64 := axisCell (o % out2) (k % k2) s2 d2 p2

/-- The flat index in its channel's plane of `in0 × in1 × in2` cells of the cell of coordinates
`c0`, `c1` and `c2`, each taken modulo its extent, which keeps the index inside the plane where the
cell is padding and leaves it unchanged where it is inside. -/
abbrev planeIndex (in0 in1 in2 c0 c1 c2 : UInt64) : UInt64 :=
  ((c0 % in0) * in1 + c1 % in1) * in2 + c2 % in2

/-- The geometry of a max pool of up to three spatial axes over `channels` planes, the axes padded
to three with unit axes in front: the input, output and window extents, the strides, dilations and
padding before each axis. -/
structure PoolShape where
  /-- The planes. -/
  channels : UInt64
  /-- The input extents. -/
  input : UInt64 × UInt64 × UInt64
  /-- The output extents. -/
  output : UInt64 × UInt64 × UInt64
  /-- The window extents. -/
  kernel : UInt64 × UInt64 × UInt64
  /-- The strides. -/
  stride : UInt64 × UInt64 × UInt64
  /-- The dilations. -/
  dilation : UInt64 × UInt64 × UInt64
  /-- The padding before each axis. -/
  low : UInt64 × UInt64 × UInt64

/-- The window volume of a pool. -/
def PoolShape.window (g : PoolShape) : UInt64 := g.kernel.1 * g.kernel.2.1 * g.kernel.2.2

/-- The input plane of a pool. -/
def PoolShape.plane (g : PoolShape) : UInt64 := g.input.1 * g.input.2.1 * g.input.2.2

/-- The output plane of a pool. -/
def PoolShape.outputs (g : PoolShape) : UInt64 := g.output.1 * g.output.2.1 * g.output.2.2

/-- The best value of the first `n` cells of a window of `x` (input `2`), by `Tensor.pool .max`'s
rule from `-inf`: a
cell inside the input replaces it where it is larger, where neither is larger and it is a NaN, or
where both are zeros and only the best has its sign set. Before the first cell inside it is
`-inf`, which only a cell's `-inf` keeps, so after one it is the value of the cell the rule
selects. -/
def windowBest (inf : α) (read : Reader α) (base out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2
    p0 p1 p2 o : UInt64) : Nat → Except Error α
  | 0 => pure (-inf)
  | n + 1 => do
    let best ← windowBest inf read base out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 o n
    let c0 := cell0 out1 out2 k1 k2 s0 d0 p0 o n.toUInt64
    let c1 := cell1 out1 out2 k1 k2 s1 d1 p1 o n.toUInt64
    let c2 := cell2 out2 k2 s2 d2 p2 o n.toUInt64
    bif decide (c0 < in0) then (bif decide (c1 < in1) then (bif decide (c2 < in2) then do
      let v ← read 2 (base + planeIndex in0 in1 in2 c0 c1 c2)
      bif decide (best < v) then pure v
      else bif decide (v < best) then pure best
      else bif isNaN v then pure v
      else bif best == best then (bif signBit best then (bif signBit v then pure best else pure v)
        else pure best)
      else pure best
    else pure best) else pure best) else pure best

/-- Whether one of the first `n` cells of a window is inside the input, as `1`, else `0`. -/
def windowHasCell (out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 o : UInt64) :
    Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let seen ← windowHasCell out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 o n
    let c0 := cell0 out1 out2 k1 k2 s0 d0 p0 o n.toUInt64
    let c1 := cell1 out1 out2 k1 k2 s1 d1 p1 o n.toUInt64
    let c2 := cell2 out2 k2 s2 d2 p2 o n.toUInt64
    bif decide (c0 < in0) then (bif decide (c1 < in1) then (bif decide (c2 < in2) then pure 1
      else pure seen) else pure seen) else pure seen

/-- The half `half` (`0`, the high one, or `1`) of the offset of the cell the rule selects among
the first `n` cells of a window of `x` (input `2`) whose best value is `best`, read from the index
tables (inputs `0` and `1`), or `-1` while none is selected: the last NaN cell where `best` is a
NaN, else the first cell of `best`'s word, its value and its sign. -/
def windowChoice (best : α) (half : UInt64) (read : Reader α) (base out1 out2 in0 in1 in2 k1 k2
    s0 s1 s2 d0 d1 d2 p0 p1 p2 o : UInt64) : Nat → Except Error α
  | 0 => pure (-1)
  | n + 1 => do
    let chosen ← windowChoice best half read base out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2
      p0 p1 p2 o n
    let c0 := cell0 out1 out2 k1 k2 s0 d0 p0 o n.toUInt64
    let c1 := cell1 out1 out2 k1 k2 s1 d1 p1 o n.toUInt64
    let c2 := cell2 out2 k2 s2 d2 p2 o n.toUInt64
    bif decide (c0 < in0) then (bif decide (c1 < in1) then (bif decide (c2 < in2) then do
      let v ← read 2 (base + planeIndex in0 in1 in2 c0 c1 c2)
      let offset ← bif half == 0 then read 0 n.toUInt64 else read 1 n.toUInt64
      bif isNaN best then (bif isNaN v then pure offset else pure chosen)
      else bif decide (chosen < 0) then
        (bif v == best then
          (bif signBit v then (bif signBit best then pure offset else pure chosen)
          else (bif signBit best then pure chosen else pure offset))
        else pure chosen)
      else pure chosen
    else pure chosen) else pure chosen) else pure chosen

/-- Entry `i` of the three planes of a max pool of `x` (input `2`, after the index tables): in the
first, the value
`Tensor.pool .max` gives its window, the value of the cell the rule selects (`windowBest`), or `+0`
for a window of padding only; in the second and third, the high and low halves of that cell's
offset in the window (`windowChoice`), `-1` for a window of padding only. -/
def maxPoolOf (inf : α) (planeSize channels out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2
    plane window : UInt64) (read : Reader α) (i : UInt64) : Except Error α := do
  let part := i / planeSize
  let r := i % planeSize
  let base := (r / (planeSize / channels)) * plane
  let o := r % (planeSize / channels)
  let best ← windowBest inf read base out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 o
    window.toNat
  bif part == 0 then do
    let seen ← windowHasCell (α := α) out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 o
      window.toNat
    bif seen == 0 then pure 0 else pure best
  else windowChoice best (part - 1) read base out1 out2 in0 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1
    p2 o window.toNat

/-- The cotangent of input cell `q`, its channel's output planes starting at `base`, from the
windows whose offset `K - 1 - n` holds it among the first `n` offsets taken from the last: from
`+0`, the cotangent `g` (input `2`) of each window that selected the cell (the halves of the
selection, inputs `3` and `4`, are those of the offset in the index tables, inputs `0` and `1`),
added in row-major window order. Along an axis the window that holds the cell `q` at offset
`k` starts at `(q + low - k * dilation) / stride` when that is a whole number below the output
extent. -/
def cellCotangent (read : Reader α) (base window out0 out1 out2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2
    q0 q1 q2 : UInt64) : Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← cellCotangent read base window out0 out1 out2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2 q0 q1
      q2 n
    let k := (window - 1 - n.toUInt64) % window
    let ka := (k / (k1 * k2)) * d0
    let kb := ((k / k2) % k1) * d1
    let kc := (k % k2) * d2
    -- The window's start along each axis, times its stride, where the offset is not past the cell.
    let a := q0 + p0 - ka
    let b := q1 + p1 - kb
    let c := q2 + p2 - kc
    bif decide (ka ≤ q0 + p0) then (bif decide (kb ≤ q1 + p1) then (bif decide (kc ≤ q2 + p2) then
    (bif a % s0 == 0 then (bif b % s1 == 0 then (bif c % s2 == 0 then
      (bif decide (a / s0 < out0) then (bif decide (b / s1 < out1) then
        (bif decide (c / s2 < out2) then do
          let w := base + (((a / s0) % out0 * out1 + (b / s1) % out1) * out2 + (c / s2) % out2)
          let high ← read 3 w
          let low ← read 4 w
          let offsetHigh ← read 0 k
          let offsetLow ← read 1 k
          bif sameClass high low offsetHigh offsetLow then pure (acc + (← read 2 w)) else pure acc
        else pure acc) else pure acc) else pure acc) else pure acc) else pure acc) else pure acc)
    else pure acc) else pure acc) else pure acc

/-- Entry `i` of the pullback of a max pool, input cell `i` of the `channels` planes of
`in0 × in1 × in2` cells: `cellCotangent` over every offset of its window, the cotangent `g` and the
selection's halves read in the output planes of `out0 × out1 × out2` entries. -/
def maxPoolBackwardOf (plane outputs out0 out1 out2 in1 in2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2
    window : UInt64) (read : Reader α) (i : UInt64) : Except Error α := do
  let q := i % plane
  cellCotangent read ((i / plane) * outputs) window out0 out1 out2 k1 k2 s0 s1 s2 d0 d1 d2 p0 p1 p2
    (q / (in1 * in2)) ((q / in2) % in1) (q % in2) window.toNat

/-! ## Rows along an axis

The fibers along the middle axis of an `(outer, cols, inner)` layout: fiber `f` is at outer
coordinate `f / inner` and inner coordinate `f % inner`, and its class `c` at the flat index
`(f / inner) * (cols * inner) + c * inner + f % inner`. A kernel that walks a fiber reads the
index tables as inputs `0` and `1`, the fiber's values as input `2` and a second operand, a
cotangent or a weight, as input `3`. Each sum adds from `+0` in class order, the left fold of the
rules (`Tensor.sum`). -/

/-- The pivot of the first `n` classes of fiber `f` of the values `(x - a) - b` of `x` (input `2`),
as `Softmax.pivot` keeps it: from the value `first` of class `0`, each later value that is strictly
larger, so a NaN at class `0` stays and a later NaN is passed over. At `a = b = +0` the values are
the entries themselves, since `v - (+0)` is `v` for every `v`. -/
def fiberPivot (read : Reader α) (cols inner f : UInt64) (a b first : α) : Nat → Except Error α
  | 0 => pure first
  | n + 1 => do
    let best ← fiberPivot read cols inner f a b first n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    bif decide (best < v - a - b) then pure (v - a - b) else pure best

/-- The half `half` (`0` the high one, `1` the low one) of the class `Softmax.pivot` gives among
the first `n` classes of fiber `f` of the values `(x - a) - b` of `x` (input `2`), whose value is
`pivot`, read from the index tables (inputs `0` and `1`), or `-1` while none is found: class `0`
where `pivot` is a NaN, and else the first class of value `pivot`. -/
def pivotHalf (read : Reader α) (cols inner f : UInt64) (a b pivot : α) (half : UInt64) :
    Nat → Except Error α
  | 0 => pure (-1)
  | n + 1 => do
    let found ← pivotHalf read cols inner f a b pivot half n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif decide (found < 0) then
      (bif isNaN pivot then
        (bif n.toUInt64 == 0 then (bif half == 0 then pure h else pure l) else pure found)
      else bif v - a - b == pivot then (bif half == 0 then pure h else pure l)
      else pure found)
    else pure found

/-- The sum of the first `n` terms of fiber `f`: `0` at the pivot, the class whose halves in the
index tables are `high` and `low`, and `exp (x - pivot)` elsewhere, the tail of
`LogSoftmax.vec`. -/
def fiberTail (read : Reader α) (cols inner f : UInt64) (pivot high low : α) :
    Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← fiberTail read cols inner f pivot high low n
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif sameClass h l high low then pure (acc + 0)
    else do
      let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
      pure (acc + exp (v - pivot))

/-- The sum of the first `n` entries of fiber `f` of the second operand (input `3`), each negated
when `negate` is set, and replaced by `0` when `skip` is set at the class whose halves in the index
tables are `high` and `low`. -/
def fiberSum (read : Reader α) (cols inner f : UInt64) (negate skip : Bool) (high low : α) :
    Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← fiberSum read cols inner f negate skip high low n
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    let v ← read 3 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    bif skip then
      (bif sameClass h l high low then pure (acc + 0)
      else bif negate then pure (acc + -v) else pure (acc + v))
    else bif negate then pure (acc + -v) else pure (acc + v)

/-- Whether `x` is an infinity, `inf` the format's positive one. -/
abbrev isInf (inf x : α) : Bool := abs x == inf

/-- Entry `i` of the two planes of the statistics of `LogSoftmax.vec` on the fibers of `x`
(input `2`): the pivot's value in the first, and in the second the log-denominator,
`pivot - pivot` where the pivot is infinite and else `log1p` of the tail (`fiberTail`). -/
def logSoftmaxStatsOf (inf : α) (fibers cols inner : UInt64) (read : Reader α) (i : UInt64) :
    Except Error α := do
  let f := i % fibers
  let first ← read 2 ((f / inner) * (cols * inner) + f % inner)
  let pivot ← fiberPivot read cols inner f 0 0 first cols.toNat
  bif i / fibers == 0 then pure pivot
  else bif isInf inf pivot then pure (pivot - pivot)
  else do
    let high ← pivotHalf read cols inner f 0 0 pivot 0 cols.toNat
    let low ← pivotHalf read cols inner f 0 0 pivot 1 cols.toNat
    pure (log1p (← fiberTail read cols inner f pivot high low cols.toNat))

/-- Entry `e` of `LogSoftmax.vec` on the fibers of `x` (input `0`), with the pivot's value and the
log-denominator of each fiber (inputs `1` and `2`, `logSoftmaxStatsOf`): `(x - pivot) - denom`. -/
def logSoftmaxOf (cols inner : UInt64) (read : Reader α) (e : UInt64) : Except Error α := do
  let x ← read 0 e
  let f := (e / (cols * inner)) * inner + e % inner
  let pivot ← read 1 f
  pure (x - pivot - (← read 2 f))

/-- Entry `i` of the four planes of the statistics of `LogSoftmax.vecBackward` on the fibers of the
output `y` (input `2`) and the cotangent `dY` (input `3`): the halves of the class of `y`'s pivot,
the sum of `dY` and its sum with `0` at the pivot. -/
def logSoftmaxBackwardStatsOf (fibers cols inner : UInt64) (read : Reader α) (i : UInt64) :
    Except Error α := do
  let part := i / fibers
  let f := i % fibers
  let first ← read 2 ((f / inner) * (cols * inner) + f % inner)
  let pivot ← fiberPivot read cols inner f 0 0 first cols.toNat
  let high ← pivotHalf read cols inner f 0 0 pivot 0 cols.toNat
  let low ← pivotHalf read cols inner f 0 0 pivot 1 cols.toNat
  bif part == 0 then pure high else bif part == 1 then pure low
  else fiberSum read cols inner f false (part == 3) high low cols.toNat

/-- Entry `e` of `LogSoftmax.vecBackward` at the output `y` (input `2`) and the cotangent `dY`
(input `3`), with the statistics of `logSoftmaxBackwardStatsOf` (inputs `4` to `7`): with
`p = exp y`, `(-(expm1 y)) dY - p otherSum` at the pivot and `dY - p rowSum` elsewhere. -/
def logSoftmaxBackwardOf (cols inner : UInt64) (read : Reader α) (e : UInt64) :
    Except Error α := do
  let y ← read 2 e
  let dY ← read 3 e
  let f := (e / (cols * inner)) * inner + e % inner
  let p := exp y
  let c := (e / inner) % cols
  let h ← read 0 c
  let l ← read 1 c
  bif sameClass h l (← read 4 f) (← read 5 f) then pure (-(expm1 y) * dY - p * (← read 7 f))
  else pure (dY - p * (← read 6 f))

/-! ## Cross-entropy of logits along an axis -/

/-- The runner-up's value among the first `n` classes of fiber `f` of `x` (input `2`) beside the
pivot, the class of halves `high` and `low`, as `LogSoftmax.runnerUp` moves: from the value `start`
of its first class, each later value of another class than the pivot that is strictly larger. -/
def fiberRunnerUp (read : Reader α) (cols inner f : UInt64) (high low start : α) :
    Nat → Except Error α
  | 0 => pure start
  | n + 1 => do
    let best ← fiberRunnerUp read cols inner f high low start n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif sameClass h l high low then pure best else bif decide (best < v) then pure v else pure best

/-- The sum of the first `n` terms of fiber `f` of `x` (input `2`): `0` at the pivot and at the
runner-up (the classes of halves `ph`, `pl` and `qh`, `ql`), and `exp (x - runner)` elsewhere,
the inner sum of `LogSoftmax.twoLevelVec`. -/
def fiberInner (read : Reader α) (cols inner f : UInt64) (runner ph pl qh ql : α) :
    Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← fiberInner read cols inner f runner ph pl qh ql n
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif sameClass h l ph pl then pure (acc + 0)
    else bif sameClass h l qh ql then pure (acc + 0)
    else do
      let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
      pure (acc + exp (v - runner))

/-- Whether every one of the first `n` values `(x - pivot) - denom` of fiber `f` of `x` (input `2`)
is finite, as `1`, else `0`: a value is finite where its difference with itself is zero. -/
def fiberFinite (read : Reader α) (cols inner f : UInt64) (pivot denom : α) :
    Nat → Except Error α
  | 0 => pure 1
  | n + 1 => do
    let all ← fiberFinite read cols inner f pivot denom n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    bif v - pivot - denom - (v - pivot - denom) == 0 then pure all else pure 0

/-- The entry of `x` (input `2`, `which = 2`) or a half of the index (`which` `0` or `1`) of the
runner-up's first class among the first `n` classes of fiber `f`, else `0`: the last class where
the pivot (of halves `ph` and `pl`) is class `0`, else class `0`, as `LogSoftmax.runnerUp`
starts. -/
def runnerStart (read : Reader α) (cols inner f : UInt64) (ph pl : α) (which : UInt64) :
    Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← runnerStart read cols inner f ph pl which n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif abs ph + abs pl == 0 then
      (bif n.toUInt64 == cols - 1 then
        (bif which == 2 then pure v else bif which == 0 then pure h else pure l)
      else pure acc)
    else bif n.toUInt64 == 0 then
        (bif which == 2 then pure v else bif which == 0 then pure h else pure l)
      else pure acc

/-- The half `half` of the runner-up's class among the first `n` classes of fiber `f` of `x`
(input `2`), or `-1` while none is found: where the runner-up's value `runner` is larger than the
value `start` of its first class, the first class other than the pivot (of halves `ph`, `pl`) of
value `runner`, and else that first class, of halves `sh` and `sl`. -/
def fiberRunnerHalf (read : Reader α) (cols inner f : UInt64) (start runner ph pl sh sl : α)
    (half : UInt64) : Nat → Except Error α
  | 0 => pure (-1)
  | n + 1 => do
    let found ← fiberRunnerHalf read cols inner f start runner ph pl sh sl half n
    let v ← read 2 ((f / inner) * (cols * inner) + n.toUInt64 * inner + f % inner)
    let h ← read 0 n.toUInt64
    let l ← read 1 n.toUInt64
    bif decide (found < 0) then
      (bif decide (start < runner) then
        (bif v == runner then
          (bif sameClass h l ph pl then pure found else bif half == 0 then pure h else pure l)
        else pure found)
      else bif sameClass h l sh sl then (bif half == 0 then pure h else pure l) else pure found)
    else pure found

/-- The normalizer of `LogSoftmax.twoLevelVec` on fiber `f` of the logits `x` (input `2`), with its
pivot's value `pivot` and halves `ph`, `pl`: the value `denom` with entry `c` of the result
`(x c - pivot) - denom`. It is the one-level `LogSoftmax.vec`'s, `pivot - pivot` at an infinite
pivot and else `log1p` of the tail, unless the test of `LogSoftmax.isTwoLevelCandidate` holds, with
the runner-up of `LogSoftmax.runnerUp` (`runnerStart`, `fiberRunnerUp`, `fiberRunnerHalf`) and the
inner sum's `log1p` taken unscaled; then it is `log1p (exp ((runner - pivot) + log1p inner))`. Its
branches all come after its loops, which keeps its certificate small. -/
abbrev twoLevelDenom (inf : α) (read : Reader α) (cols inner f : UInt64) (pivot ph pl : α) :
    Except Error α := do
  let tail ← fiberTail read cols inner f pivot ph pl cols.toNat
  let start ← runnerStart read cols inner f ph pl 2 cols.toNat
  let sh ← runnerStart read cols inner f ph pl 0 cols.toNat
  let sl ← runnerStart read cols inner f ph pl 1 cols.toNat
  let runner ← fiberRunnerUp read cols inner f ph pl start cols.toNat
  let qh ← fiberRunnerHalf read cols inner f start runner ph pl sh sl 0 cols.toNat
  let ql ← fiberRunnerHalf read cols inner f start runner ph pl sh sl 1 cols.toNat
  let innerSum ← fiberInner read cols inner f runner ph pl qh ql cols.toNat
  let others := exp (runner - pivot + log1p innerSum)
  let finite ← fiberFinite read cols inner f pivot (log1p others) cols.toNat
  bif isInf inf pivot then pure (pivot - pivot)
  else bif sameClass qh ql ph pl then pure (log1p tail)
  else bif isInf inf runner then pure (log1p tail)
  else bif tail == 0 then
    (bif others - others == 0 then (bif finite == 1 then pure (log1p others)
      else pure (log1p tail))
    else pure (log1p tail))
  else pure (log1p tail)

/-- Entry `i` of the four planes of the statistics of the logits `x` (input `2`) that the
cross-entropy's terms and pullbacks read: for each fiber, the pivot's value, the normalizer of
`LogSoftmax.twoLevelVec` (`twoLevelDenom`) and the halves of the pivot's class. -/
def crossEntropyStatsOf (inf : α) (fibers cols inner : UInt64) (read : Reader α) (i : UInt64) :
    Except Error α := do
  let part := i / fibers
  let f := i % fibers
  let first ← read 2 ((f / inner) * (cols * inner) + f % inner)
  let pivot ← fiberPivot read cols inner f 0 0 first cols.toNat
  bif part == 0 then pure pivot
  else do
    let ph ← pivotHalf read cols inner f 0 0 pivot 0 cols.toNat
    let pl ← pivotHalf read cols inner f 0 0 pivot 1 cols.toNat
    bif part == 2 then pure ph else bif part == 3 then pure pl
    else twoLevelDenom inf read cols inner f pivot ph pl

/-- The sum of the terms of the first `n` entries in row-major order, at the logits `x` (input
`0`), the weights `w` (input `1`) and the statistics of each entry's fiber (inputs `2` and `3`,
`crossEntropyStatsOf`): the term of `Loss.CrossEntropy.vectorTerms`, with the log-probability
`v = (x - pivot) - denom`, `w v` where `v` is finite, and else
`-(w n + weightedDifference w pivot x)` with `n = -((pivot - pivot) - denom)`, the negated
log-probability of the pivot. -/
def termSum (read : Reader α) (cols inner : UInt64) : Nat → Except Error α
  | 0 => pure 0
  | n + 1 => do
    let acc ← termSum read cols inner n
    let x ← read 0 n.toUInt64
    let w ← read 1 n.toUInt64
    let pivot ← read 2 ((n.toUInt64 / (cols * inner)) * inner + n.toUInt64 % inner)
    let denom ← read 3 ((n.toUInt64 / (cols * inner)) * inner + n.toUInt64 % inner)
    bif x - pivot - denom - (x - pivot - denom) == 0 then pure (acc + w * (x - pivot - denom))
    else bif pivot - x - (pivot - x) == 0 then
      pure (acc + -(w * -(pivot - pivot - denom) + w * (pivot - x)))
    else pure (acc + -(w * -(pivot - pivot - denom) + (w * pivot - w * x)))

/-- `Tensor.crossEntropy .logits` of `count` entries: minus the sum of the terms (`termSum`),
divided by `samples` at `mean`, `samples` the number of fibers in the format (`Algebraic.divNat`,
exact below `2 ^ 24` in binary32 and `2 ^ 53` in binary64). -/
def crossEntropyOf (count cols inner : UInt64) (mean : Bool) (samples : α) (read : Reader α)
    (_ : UInt64) : Except Error α := do
  let total ← termSum read cols inner count.toNat
  bif mean then pure (-total / samples) else pure (-total)

/-- Entry `i` of the four planes of the statistics of the log-softmax pullback that the logits
pullback of the cross-entropy reads (`LogSoftmax.vecBackward` at the log-probabilities `y` and
`dY = -w`): for each fiber, the halves of the class of `y`'s pivot, the sum of `-w` entry by entry
and that sum with `0` at that class, from the logits `x` (input `2`), the weights (input `3`) and
the statistics `crossEntropyStatsOf` (inputs `4` and `5`). -/
def crossEntropyBackwardStatsOf (fibers cols inner : UInt64) (read : Reader α) (i : UInt64) :
    Except Error α := do
  let part := i / fibers
  let f := i % fibers
  let pivot ← read 4 f
  let denom ← read 5 f
  let first ← read 2 ((f / inner) * (cols * inner) + f % inner)
  let top ← fiberPivot read cols inner f pivot denom (first - pivot - denom) cols.toNat
  let high ← pivotHalf read cols inner f pivot denom top 0 cols.toNat
  let low ← pivotHalf read cols inner f pivot denom top 1 cols.toNat
  bif part == 0 then pure high else bif part == 1 then pure low
  else fiberSum read cols inner f true (part == 3) high low cols.toNat

/-- Entry `i` of the two planes of the pullbacks of `Tensor.crossEntropy .logits` at the scalar
cotangent `g` (input `10`): in the first the logits pullback, `crossEntropyBackwardInput`'s entry
times `g`, the log-softmax pullback at `y = (x - pivot) - denom` and `dY = -w`
(`-(expm1 y) dY - exp y otherSum` at the pivot of `y` and `dY - exp y rowSum` elsewhere) divided
by `samples` at `mean`; in the second the target pullback, `crossEntropyBackwardTarget`'s
`-(term at weight g)`, divided by `samples` at `mean`. The inputs after the index tables: the
logits `x`, the weights `w`, the statistics of `crossEntropyStatsOf` (inputs `4` and `5`) and of
`crossEntropyBackwardStatsOf` (inputs `6` to `9`) and the cotangent. -/
def crossEntropyBackwardOf (count cols inner : UInt64) (mean : Bool) (samples : α)
    (read : Reader α) (i : UInt64) : Except Error α := do
  let e := i % count
  let f := (e / (cols * inner)) * inner + e % inner
  let x ← read 2 e
  let w ← read 3 e
  let pivot ← read 4 f
  let denom ← read 5 f
  let g ← read 10 0
  bif i / count == 0 then do
    let y := x - pivot - denom
    let p := exp y
    let c := (e / inner) % cols
    let h ← read 0 c
    let l ← read 1 c
    let gradient ← bif sameClass h l (← read 6 f) (← read 7 f) then
        pure (-(expm1 y) * -w - p * (← read 9 f))
      else pure (-w - p * (← read 8 f))
    bif mean then pure (gradient / samples * g) else pure (gradient * g)
  else
    -- The term of `termSum` at weight `g`, negated, and divided by `samples` at `mean`.
    let v := x - pivot - denom
    let n := -(pivot - pivot - denom)
    bif v - v == 0 then (bif mean then pure (-(g * v) / samples) else pure (-(g * v)))
    else bif pivot - x - (pivot - x) == 0 then
      (bif mean then pure (-(-(g * n + g * (pivot - x))) / samples)
      else pure (-(-(g * n + g * (pivot - x)))))
    else bif mean then pure (-(-(g * n + (g * pivot - g * x))) / samples)
    else pure (-(-(g * n + (g * pivot - g * x))))

/-! ## Scans along an axis

The fibers along the middle axis of an `(outer, n, inner)` layout, as for the rows, read from
input `0`. A scan with the step `step` in the order `ReduceOrder.blocked w` (the left fold at
`w = 1`) gives position `k` of a fiber the start value combined, in turn, with one partial result
per block of `w` consecutive positions up to `k`, each partial the chain of its block's entries
and the last one cut at `k` (`ReduceOrder.blocks`). Two kernels compute it. The carries kernel
folds, for every chunk `j` of `c` positions (`c` a multiple of `w`), the start value with the
blocks of the first `j * c` positions; the entries kernel continues from the carry of `k`'s chunk
with the blocks of that chunk before `k`'s, then combines the partial block of `k`. Every
combination is one of the scan's own, in its order, so position `k` gets the bits of its prefix's
fold, and no thread folds more than one chunk past its carry. A scan reads position `p` at the
index `(a + s * p) % n` of its fiber: `a = 0` and `s = 1` from the first index, `a = n - 1` and
`s = 2 ^ 64 - 1`, which wraps to `n - 1 - p`, from the last. -/

/-- The flat index of position `p` of fiber `f` in an `(outer, n, inner)` layout, the position read
at `(a + s * p) % n` along the axis, which bounds the read. -/
abbrev scanIndex (n inner f a s p : UInt64) : UInt64 :=
  (f / inner) * (n * inner) + (a + s * p) % n * inner + f % inner

/-- The chain of the entries at positions `p + 1, …, p + t` of fiber `f` onto `first`, each
combined by `step`. -/
def scanChain (step : α → α → α) (read : Reader α) (n inner f a s p : UInt64) (first : α) :
    Nat → Except Error α
  | 0 => pure first
  | t + 1 => do
    let acc ← scanChain step read n inner f a s p first t
    let x ← read 0 (scanIndex n inner f a s (p + t.toUInt64 + 1))
    pure (step acc x)

/-- `start` combined in turn by `step` with the chains of `b` blocks of `w` positions of fiber `f`,
from block `b0` on: the partial results of `ReduceOrder.blocked w` over full blocks. -/
def scanBlocks (step : α → α → α) (read : Reader α) (n inner f a s w b0 : UInt64) (start : α) :
    Nat → Except Error α
  | 0 => pure start
  | b + 1 => do
    let acc ← scanBlocks step read n inner f a s w b0 start b
    let first ← read 0 (scanIndex n inner f a s ((b0 + b.toUInt64) * w))
    let chain ← scanChain step read n inner f a s ((b0 + b.toUInt64) * w) first (w - 1).toNat
    pure (step acc chain)

/-- Carry `e` of a scan in the order `blocked w` with `chunks` chunks of `c` positions a fiber:
for fiber `e / chunks` and chunk `j = e % chunks`, `start` combined with the blocks of the first
`j * c` positions (`scanBlocks`). -/
def scanCarryOf (step : α → α → α) (n inner chunks c w a s : UInt64) (start : α) (read : Reader α)
    (e : UInt64) : Except Error α :=
  scanBlocks step read n inner (e / chunks) a s w 0 start ((e % chunks) * c / w).toNat

/-- Entry `e` of a scan in the order `blocked w` from the carries of `scanCarryOf` (input `1`):
for its fiber `f` and the position `q = (a + s * k) % n` of its index `k` along the axis, the carry
of `q`'s chunk combined with the blocks of the chunk before `q`'s, then with the partial block of
`q`, the chain of the positions from the block's start to `q`. -/
def scanEntryOf (step : α → α → α) (n inner chunks c w a s : UInt64) (read : Reader α)
    (e : UInt64) : Except Error α := do
  let f := (e / (n * inner)) * inner + e % inner
  let q := (a + s * ((e / inner) % n)) % n
  let carry ← read 1 (f * chunks + q / c)
  let acc ← scanBlocks step read n inner f a s w (q / c * (c / w)) carry (q % c / w).toNat
  let first ← read 0 (scanIndex n inner f a s (q / w * w))
  let part ← scanChain step read n inner f a s (q / w * w) first (q % w).toNat
  pure (step acc part)

/-- Partial `e` of a reduction with the step `step` in the order `blocked w` along the middle axis
of an `(outer, n, inner)` layout with `blocks` blocks a fiber: for fiber `e / blocks` and block
`b = e % blocks`, the chain of the block's entries (`scanChain`), the last block cut at the end of
the fiber. The positions are read at `(a + s * p) % n`. -/
def reducePartialOf (step : α → α → α) (n inner blocks w a s : UInt64) (read : Reader α)
    (e : UInt64) : Except Error α := do
  let f := e / blocks
  let b := e % blocks
  let first ← read 0 (scanIndex n inner f a s (b * w))
  scanChain step read n inner f a s (b * w) first
    (bif decide ((b + 1) * w ≤ n) then w - 1 else (n - 1) % w).toNat

/-- `start` combined in turn by `step` with the first `b` partials of fiber `f`, read from input `0`
at `f * blocks + b`. -/
def partialFold (step : α → α → α) (read : Reader α) (blocks f : UInt64) (start : α) :
    Nat → Except Error α
  | 0 => pure start
  | b + 1 => do
    let acc ← partialFold step read blocks f start b
    let x ← read 0 (f * blocks + b.toUInt64)
    pure (step acc x)

/-- Entry `f` of a reduction in the order `blocked w`: `start` combined in turn with the partials of
the fiber's `blocks` blocks (`reducePartialOf`), the tree of `ReduceOrder.blocks`. -/
def reduceFiberOf (step : α → α → α) (blocks : UInt64) (start : α) (read : Reader α)
    (f : UInt64) : Except Error α :=
  partialFold step read blocks f start blocks.toNat

/-- The product of `g` with the entries of fiber `f` at the positions `p, p + 1, …, p + t - 1`. -/
def fiberProduct (read : Reader α) (n inner f p : UInt64) (g : α) : Nat → Except Error α
  | 0 => pure g
  | t + 1 => do
    let acc ← fiberProduct read n inner f p g t
    let x ← read 0 ((f / inner) * (n * inner) + (p + t.toUInt64) % n * inner + f % inner)
    pure (acc * x)

/-- The sum from `0` over the first `j` positions of fiber `f` from `k` on, of the cotangent there
(input `1`) times, in index order, the entries of its prefix before `k` and then those after `k`
(`fiberProduct`): the folds of `Tensor.cumprodBackward`, whose inner fold leaves the product as it
is at `k`. -/
def cumprodTerms (read : Reader α) (n inner f k : UInt64) : Nat → Except Error α
  | 0 => pure 0
  | j + 1 => do
    let acc ← cumprodTerms read n inner f k j
    let g ← read 1 ((f / inner) * (n * inner) + (k + j.toUInt64) % n * inner + f % inner)
    let before ← fiberProduct read n inner f 0 g k.toNat
    let term ← fiberProduct read n inner f (k + 1) before j.toUInt64.toNat
    pure (acc + term)

/-- Entry `e` of `Tensor.cumprodBackward` of the entries (input `0`) and the cotangent (input `1`)
along the middle axis of an `(outer, n, inner)` layout: `cumprodTerms` over the positions from
the entry's own index `k` to the last. -/
def cumprodBackwardOf (n inner : UInt64) (read : Reader α) (e : UInt64) : Except Error α :=
  cumprodTerms read n inner ((e / (n * inner)) * inner + e % inner) ((e / inner) % n)
    (n - (e / inner) % n).toNat

end Formulas

/-! ## The families -/

/-- The parameters of a broadcast operation: the code of the operation in `broadcastOf`, the output
entries, and for each operand its entries and the pairs whose weighted index of an output's flat
index is the entry it reads (`Broadcast.reads`; `[(1, 1)]` reads the output's own index). -/
structure BroadcastShape where
  /-- `0` to `4` for the sum, the difference, the product, the quotient and the mask. -/
  op : UInt64
  /-- The output entries. -/
  count : Nat
  /-- The left operand's entries and reads. -/
  left : Nat × List (Nat × Nat)
  /-- The right operand's entries and reads. -/
  right : Nat × List (Nat × Nat)

/-- The pairs that operand `k` is read with. -/
def BroadcastShape.reads (p : BroadcastShape) (k : Nat) : List (Nat × Nat) :=
  if k = 0 then p.left.2 else p.right.2

/-- The program of `broadcastOf p.op` with each operand read in place at its weighted index. -/
def BroadcastShape.program {α : Type} (p : BroadcastShape) (entry : Program α) : Program α :=
  .ofExpression entry.scalar
    (entry.expression.bindLoads fun k => .load k (weightedExpr (p.reads k)))

/-- **A broadcast operation read in place.** At output index `i` the program of `broadcast` is
`broadcastOf` of the two operands' entries at the weighted indices of `i`, for every reader, where
the indices fit the expression language's. With `Broadcast.weightedIndex_reads` each is the entry
of `Tensor.broadcast` at `i`. -/
theorem BroadcastShape.program_evalAt {α : Type} [Zero α] [One α] [Add α] [Mul α] [Div α] [Neg α]
    [FMA α] [BEq α] [ScalarFunctions α]
    (p : BroadcastShape) (entry : Program α)
    (hentry : entry.reference = broadcastOf p.op) (read : Reader α) (i : Nat) (hi : i < 2 ^ 64)
    (fits : ∀ k, addressable (p.reads k) = true ∧ Shape.weightedIndex (p.reads k) i < 2 ^ 64) :
    (p.program entry).expression.evalAt entry.scalar.arithmetic read i.toUInt64 =
      broadcastOf p.op (fun k _ => read k (Shape.weightedIndex (p.reads k) i).toUInt64)
        i.toUInt64 := by
  have at_i (k : Nat) :
      (Expr.load k (weightedExpr (p.reads k))).evalAt entry.scalar.arithmetic read i.toUInt64 =
        read k (Shape.weightedIndex (p.reads k) i).toUInt64 := by
    simp only [Expr.evalAt, Expr.eval, bind, Except.bind,
      eval_weightedExpr entry.scalar.arithmetic read (p.reads k) (Env.output i.toUInt64) i rfl hi
        (fits k).1 (fits k).2]
  rw [BroadcastShape.program, Program.ofExpression, Expr.evalAt_bindLoads,
    entry.evalAt_eq_reference, hentry]
  simp only [broadcastOf, at_i]

/-- `x op v` with either operand a broadcast read in place (`broadcastOf`,
`BroadcastShape.program_evalAt`). -/
def broadcast : Family BroadcastShape where
  name := "broadcast"
  key p := s!"{p.op} {p.count} {p.left} {p.right}"
  float32 p := p.program (Program.of (broadcastOf (α := Float32) p.op))
  float64 p := p.program (Program.of (broadcastOf (α := Float) p.op))
  count p := p.count
  need p := #[p.left.1.toUInt64, p.right.1.toUInt64]

/-- The key of a pool's geometry. -/
def PoolShape.key (g : PoolShape) : String :=
  s!"{g.channels} {g.input} {g.output} {g.kernel} {g.stride} {g.dilation} {g.low}"

/-- The three planes of a max pool, its value and the halves of its selection (`maxPoolOf`). -/
def maxPool : Family PoolShape where
  name := "max_pool"
  key := PoolShape.key
  float32 g := Program.of (maxPoolOf (α := Float32) Float32.inf (g.channels * g.outputs) g.channels
    g.output.2.1 g.output.2.2 g.input.1 g.input.2.1 g.input.2.2 g.kernel.2.1 g.kernel.2.2
    g.stride.1 g.stride.2.1 g.stride.2.2 g.dilation.1 g.dilation.2.1 g.dilation.2.2 g.low.1
    g.low.2.1 g.low.2.2 g.plane g.window)
  float64 g := Program.of (maxPoolOf (α := Float) Float.inf (g.channels * g.outputs) g.channels
    g.output.2.1 g.output.2.2 g.input.1 g.input.2.1 g.input.2.2 g.kernel.2.1 g.kernel.2.2
    g.stride.1 g.stride.2.1 g.stride.2.2 g.dilation.1 g.dilation.2.1 g.dilation.2.2 g.low.1
    g.low.2.1 g.low.2.2 g.plane g.window)
  count g := (3 * g.channels * g.outputs).toNat
  need g := #[g.window, g.window, g.channels * g.plane]
  planes := 3
  tables := true

/-- The pullback of a max pool from its cotangent and selection (`maxPoolBackwardOf`). -/
def maxPoolBackward : Family PoolShape where
  name := "max_pool_backward"
  key := PoolShape.key
  float32 g := Program.of (maxPoolBackwardOf (α := Float32) g.plane g.outputs g.output.1
    g.output.2.1 g.output.2.2 g.input.2.1 g.input.2.2 g.kernel.2.1 g.kernel.2.2 g.stride.1
    g.stride.2.1 g.stride.2.2 g.dilation.1 g.dilation.2.1 g.dilation.2.2 g.low.1 g.low.2.1
    g.low.2.2 g.window)
  float64 g := Program.of (maxPoolBackwardOf (α := Float) g.plane g.outputs g.output.1
    g.output.2.1 g.output.2.2 g.input.2.1 g.input.2.2 g.kernel.2.1 g.kernel.2.2 g.stride.1
    g.stride.2.1 g.stride.2.2 g.dilation.1 g.dilation.2.1 g.dilation.2.2 g.low.1 g.low.2.1
    g.low.2.2 g.window)
  count g := (g.channels * g.plane).toNat
  need g := let n := g.channels * g.outputs
    #[g.window, g.window, n, n, n]
  tables := true

/-- The fibers along the middle axis of an `(outer, cols, inner)` layout. -/
structure RowShape where
  /-- The extent before the axis. -/
  outer : UInt64
  /-- The extent of the axis, the classes of a fiber. -/
  cols : UInt64
  /-- The extent after the axis. -/
  inner : UInt64

/-- The fibers of a row layout. -/
def RowShape.fibers (r : RowShape) : UInt64 := r.outer * r.inner

/-- The entries of a row layout. -/
def RowShape.entries (r : RowShape) : UInt64 := r.outer * r.cols * r.inner

/-- The key of a row layout. -/
def RowShape.key (r : RowShape) : String := s!"{r.outer} {r.cols} {r.inner}"

/-- The statistics of `LogSoftmax.vec` on each fiber (`logSoftmaxStatsOf`). -/
def logSoftmaxStats : Family RowShape where
  name := "log_softmax_stats"
  key := RowShape.key
  float32 r := Program.of (logSoftmaxStatsOf (α := Float32) Float32.inf r.fibers r.cols r.inner)
  float64 r := Program.of (logSoftmaxStatsOf (α := Float) Float.inf r.fibers r.cols r.inner)
  count r := (2 * r.fibers).toNat
  need r := #[r.cols, r.cols, r.entries]
  planes := 2
  tables := true

/-- `LogSoftmax.vec` on each fiber from its statistics (`logSoftmaxOf`). -/
def logSoftmax : Family RowShape where
  name := "log_softmax"
  key := RowShape.key
  float32 r := Program.of (logSoftmaxOf (α := Float32) r.cols r.inner)
  float64 r := Program.of (logSoftmaxOf (α := Float) r.cols r.inner)
  count r := r.entries.toNat
  need r := #[r.entries, r.fibers, r.fibers]

/-- The statistics of `LogSoftmax.vecBackward` on each fiber (`logSoftmaxBackwardStatsOf`). -/
def logSoftmaxBackwardStats : Family RowShape where
  name := "log_softmax_backward_stats"
  key := RowShape.key
  float32 r := Program.of (logSoftmaxBackwardStatsOf (α := Float32) r.fibers r.cols r.inner)
  float64 r := Program.of (logSoftmaxBackwardStatsOf (α := Float) r.fibers r.cols r.inner)
  count r := (4 * r.fibers).toNat
  need r := #[r.cols, r.cols, r.entries, r.entries]
  planes := 4
  tables := true

/-- `LogSoftmax.vecBackward` on each fiber from its statistics (`logSoftmaxBackwardOf`). -/
def logSoftmaxBackward : Family RowShape where
  name := "log_softmax_backward"
  key := RowShape.key
  float32 r := Program.of (logSoftmaxBackwardOf (α := Float32) r.cols r.inner)
  float64 r := Program.of (logSoftmaxBackwardOf (α := Float) r.cols r.inner)
  count r := r.entries.toNat
  need r := let f := r.fibers
    #[r.cols, r.cols, r.entries, r.entries, f, f, f, f]
  tables := true

/-- The statistics of the logits the cross-entropy reads (`crossEntropyStatsOf`). -/
def crossEntropyStats : Family RowShape where
  name := "cross_entropy_stats"
  key := RowShape.key
  float32 r := Program.of (crossEntropyStatsOf (α := Float32) Float32.inf r.fibers r.cols r.inner)
  float64 r := Program.of (crossEntropyStatsOf (α := Float) Float.inf r.fibers r.cols r.inner)
  count r := (4 * r.fibers).toNat
  need r := #[r.cols, r.cols, r.entries]
  planes := 4
  tables := true

/-- The parameters of a cross-entropy's loss and pullbacks: its rows and whether it is the mean
over the fibers. -/
structure LossShape where
  /-- The fibers along the class axis. -/
  rows : RowShape
  /-- Whether the loss divides by the number of fibers. -/
  mean : Bool

/-- The key of a loss's parameters. -/
def LossShape.key (l : LossShape) : String := s!"{l.rows.key} {l.mean}"

/-- The cross-entropy of logits from the statistics of its fibers (`crossEntropyOf`). -/
def crossEntropy : Family LossShape where
  name := "cross_entropy"
  key := LossShape.key
  float32 l := Program.of (crossEntropyOf (α := Float32) l.rows.entries l.rows.cols l.rows.inner
    l.mean l.rows.fibers.toFloat32)
  float64 l := Program.of (crossEntropyOf (α := Float) l.rows.entries l.rows.cols l.rows.inner
    l.mean l.rows.fibers.toFloat)
  count _ := 1
  need l := #[l.rows.entries, l.rows.entries, l.rows.fibers, l.rows.fibers]

/-- The statistics of the cross-entropy's logits pullback (`crossEntropyBackwardStatsOf`). -/
def crossEntropyBackwardStats : Family RowShape where
  name := "cross_entropy_backward_stats"
  key := RowShape.key
  float32 r := Program.of (crossEntropyBackwardStatsOf (α := Float32) r.fibers r.cols r.inner)
  float64 r := Program.of (crossEntropyBackwardStatsOf (α := Float) r.fibers r.cols r.inner)
  count r := (4 * r.fibers).toNat
  need r := #[r.cols, r.cols, r.entries, r.entries, r.fibers, r.fibers]
  planes := 4
  tables := true

/-- The two pullbacks of the cross-entropy of logits (`crossEntropyBackwardOf`). -/
def crossEntropyBackward : Family LossShape where
  name := "cross_entropy_backward"
  key := LossShape.key
  float32 l := Program.of (crossEntropyBackwardOf (α := Float32) l.rows.entries l.rows.cols
    l.rows.inner l.mean l.rows.fibers.toFloat32)
  float64 l := Program.of (crossEntropyBackwardOf (α := Float) l.rows.entries l.rows.cols
    l.rows.inner l.mean l.rows.fibers.toFloat)
  count l := (2 * l.rows.entries).toNat
  need l := let f := l.rows.fibers
    #[l.rows.cols, l.rows.cols, l.rows.entries, l.rows.entries, f, f, f, f, f, f, 1]
  planes := 2
  tables := true

/-- The parameters of a scan along the middle axis of an `(outer, n, inner)` layout: the operator
(`0` the sum, `1` the product), the block width `width` of the order `blocked width` (`1` the left
fold), the chunk of `chunk` positions a carry covers, a multiple of `width`, and whether the
positions run from the last index down. -/
structure ScanShape where
  /-- `0` for the sum, `1` for the product. -/
  op : UInt64
  /-- The extent before the axis. -/
  outer : UInt64
  /-- The extent of the axis. -/
  n : UInt64
  /-- The extent after the axis. -/
  inner : UInt64
  /-- The block width of the order, at least `1`. -/
  width : UInt64
  /-- The positions of a chunk, a positive multiple of `width`. -/
  chunk : UInt64
  /-- Whether the positions run from the last index down. -/
  reverse : Bool

/-- The fibers of a scan. -/
def ScanShape.fibers (p : ScanShape) : UInt64 := p.outer * p.inner

/-- The entries of a scan. -/
def ScanShape.entries (p : ScanShape) : UInt64 := p.outer * p.n * p.inner

/-- The chunks of a fiber, `⌈n / chunk⌉`. -/
def ScanShape.chunks (p : ScanShape) : UInt64 := (p.n + p.chunk - 1) / p.chunk

/-- The offset `a` of the positions `(a + s * p) % n` a scan reads: `n - 1` from the last index. -/
def ScanShape.offset (p : ScanShape) : UInt64 := bif p.reverse then p.n - 1 else 0

/-- The step `s` of the positions `(a + s * p) % n` a scan reads: `2 ^ 64 - 1`, that is `-1`, from
the last index. -/
def ScanShape.stride (p : ScanShape) : UInt64 := bif p.reverse then 0 - 1 else 1

/-- The key of a scan's parameters. -/
def ScanShape.key (p : ScanShape) : String :=
  s!"{p.op} {p.outer} {p.n} {p.inner} {p.width} {p.chunk} {p.reverse}"

/-- The carries of a scan (`scanCarryOf`), the sum's from `0` and the product's from `1`. -/
def scanCarries : Family ScanShape where
  name := "scan_carries"
  key := ScanShape.key
  float32 p := bif p.op == 0 then
      Program.of (scanCarryOf (α := Float32) (· + ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride 0)
    else Program.of (scanCarryOf (α := Float32) (· * ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride 1)
  float64 p := bif p.op == 0 then
      Program.of (scanCarryOf (α := Float) (· + ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride 0)
    else Program.of (scanCarryOf (α := Float) (· * ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride 1)
  count p := (p.fibers * p.chunks).toNat
  need p := #[p.entries]

/-- The entries of a scan from its carries (`scanEntryOf`). -/
def scanEntries : Family ScanShape where
  name := "scan_entries"
  key := ScanShape.key
  float32 p := bif p.op == 0 then
      Program.of (scanEntryOf (α := Float32) (· + ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride)
    else Program.of (scanEntryOf (α := Float32) (· * ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride)
  float64 p := bif p.op == 0 then
      Program.of (scanEntryOf (α := Float) (· + ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride)
    else Program.of (scanEntryOf (α := Float) (· * ·) p.n p.inner p.chunks p.chunk p.width
        p.offset p.stride)
  count p := p.entries.toNat
  need p := #[p.entries, p.fibers * p.chunks]

/-- The blocks of `width` positions of a fiber of a reduction in the order `blocked width`,
`⌈n / width⌉`. -/
def ScanShape.blocks (p : ScanShape) : UInt64 := (p.n + p.width - 1) / p.width

/-- The block partials of a reduction in the order `blocked width` (`reducePartialOf`). -/
def reducePartials : Family ScanShape where
  name := "reduce_partials"
  key := ScanShape.key
  float32 p := bif p.op == 0 then
      Program.of (reducePartialOf (α := Float32) (· + ·) p.n p.inner p.blocks p.width p.offset
        p.stride)
    else Program.of (reducePartialOf (α := Float32) (· * ·) p.n p.inner p.blocks p.width p.offset
        p.stride)
  float64 p := bif p.op == 0 then
      Program.of (reducePartialOf (α := Float) (· + ·) p.n p.inner p.blocks p.width p.offset
        p.stride)
    else Program.of (reducePartialOf (α := Float) (· * ·) p.n p.inner p.blocks p.width p.offset
        p.stride)
  count p := (p.fibers * p.blocks).toNat
  need p := #[p.entries]

/-- The fibers of a reduction in the order `blocked width` from their partials (`reduceFiberOf`),
the sum's from `0` and the product's from `1`. -/
def reduceFibers : Family ScanShape where
  name := "reduce_fibers"
  key := ScanShape.key
  float32 p := bif p.op == 0 then Program.of (reduceFiberOf (α := Float32) (· + ·) p.blocks 0)
    else Program.of (reduceFiberOf (α := Float32) (· * ·) p.blocks 1)
  float64 p := bif p.op == 0 then Program.of (reduceFiberOf (α := Float) (· + ·) p.blocks 0)
    else Program.of (reduceFiberOf (α := Float) (· * ·) p.blocks 1)
  count p := p.fibers.toNat
  need p := #[p.fibers * p.blocks]

/-- `Tensor.cumprodBackward` along the middle axis of a row layout (`cumprodBackwardOf`). -/
def cumprodBackward : Family RowShape where
  name := "cumprod_backward"
  key := RowShape.key
  float32 r := Program.of (cumprodBackwardOf (α := Float32) r.cols r.inner)
  float64 r := Program.of (cumprodBackwardOf (α := Float) r.cols r.inner)
  count r := r.entries.toNat
  need r := #[r.entries, r.entries]

/-! ## Buffer operations -/

/-- The fibers of a buffer of shape `shape` along axis `axis`: the extents before, at and after
it. -/
def RowShape.along (shape : Array Nat) (axis : Nat) : RowShape :=
  { outer := ((shape.toList.take axis).foldl (· * ·) 1).toUInt64
    cols := (shape[axis]?.getD 1).toUInt64
    inner := ((shape.toList.drop (axis + 1)).foldl (· * ·) 1).toUInt64 }

/-- The scan along axis `axis` of a buffer of shape `shape` with the operator `op` in the order
`blocked width` (a width `0` is the width `1`, and one past the fiber the fiber's), from the last
index down with `reverse`: the chunk is the multiple of the width nearest above `√n`, so a carry and
an entry each fold about `√n` positions past what they read. -/
def ScanShape.along (shape : Array Nat) (axis op width : Nat) (reverse : Bool) : ScanShape :=
  let rows := RowShape.along shape axis
  let w := max 1 (min width rows.cols.toNat)
  { op := op.toUInt64, outer := rows.outer, n := rows.cols, inner := rows.inner
    width := w.toUInt64, chunk := (w * max 1 ((rows.cols.toNat.sqrt + w - 1) / w)).toUInt64
    reverse }

/-- Whether a family of rows runs at `r` on `x`: a native binary32 or binary64 buffer of the rows'
entries, of at least one entry, and with `mean` a fiber count the format represents exactly, so
`Algebraic.divNat` is one division (below `2 ^ 24` in binary32). -/
def RowShape.runs (r : RowShape) (x : Buffer) (mean : Bool := false) : Bool :=
  r.entries != 0 && (Buffer.size x).toUInt64 == r.entries && (Buffer.format? x).isNone &&
    match Buffer.dtype x with
    | .float32 => !mean || r.fibers ≤ 2 ^ 24
    | .float64 => true
    | _ => false

/-- `LogSoftmax.vec` on the fibers of `x` along the middle axis of `r` in two generated kernels
(`logSoftmaxStats`, `logSoftmax`), or `none` where they do not run (`RowShape.runs`). -/
@[no_expose] def logSoftmaxRows? (x : Buffer) (r : RowShape) : Option Buffer := do
  guard (r.runs x)
  let #[pivot, denom] ← logSoftmaxStats.run r #[x] | none
  let #[y] ← logSoftmax.run r #[x, pivot, denom] | none
  pure y

/-- `LogSoftmax.vecBackward` at the output `y` and the cotangent `dY` on the fibers of `r` in two
generated kernels (`logSoftmaxBackwardStats`, `logSoftmaxBackward`), or `none` where they do not
run. -/
@[no_expose] def logSoftmaxRowsBackward? (y dY : Buffer) (r : RowShape) : Option Buffer := do
  guard (r.runs y && r.runs dY && Buffer.dtype y == Buffer.dtype dY)
  let #[high, low, rowSum, otherSum] ← logSoftmaxBackwardStats.run r #[y, dY] | none
  let #[dX] ← logSoftmaxBackward.run r #[y, dY, high, low, rowSum, otherSum] | none
  pure dX

/-- `Tensor.crossEntropy .logits` of `logits` against `target` along the middle axis of `r`, the
mean over the fibers with `mean`, in two generated kernels (`crossEntropyStats`, `crossEntropy`),
with the four statistics of the fibers its pullbacks read; `none` where they do not run. -/
@[no_expose] def crossEntropyLoss? (logits target : Buffer) (r : RowShape) (mean : Bool) :
    Option (Buffer × Array Buffer) := do
  guard (r.runs logits mean && r.runs target mean &&
    Buffer.dtype logits == Buffer.dtype target)
  let stats ← crossEntropyStats.run r #[logits]
  let #[pivot, denom, _, _] := stats | none
  let #[loss] ← crossEntropy.run { rows := r, mean } #[logits, target, pivot, denom] | none
  pure (loss, stats)

/-- The pullbacks of `crossEntropyLoss?` to the logits and to the target at the scalar cotangent
`seed`, from the statistics it kept, in two generated kernels (`crossEntropyBackwardStats`,
`crossEntropyBackward`); `none` where they do not run. -/
@[no_expose] def crossEntropyPullbacks? (logits target seed : Buffer) (stats : Array Buffer)
    (r : RowShape) (mean : Bool) : Option (Buffer × Buffer) := do
  guard (r.runs logits mean && r.runs target mean && Buffer.dtype seed == Buffer.dtype logits &&
    Buffer.size seed == 1)
  let #[pivot, denom, _, _] := stats | none
  let #[high, low, rowSum, otherSum] ←
    crossEntropyBackwardStats.run r #[logits, target, pivot, denom] | none
  let #[dLogits, dTarget] ← crossEntropyBackward.run { rows := r, mean }
    #[logits, target, pivot, denom, high, low, rowSum, otherSum, seed] | none
  pure (dLogits, dTarget)

/-- The geometry of a pool over `channels` planes from the native metadata of its spatial axes,
the axes padded to three with unit axes in front, or `none` for more than three axes or arrays of
other lengths. -/
def PoolShape.ofAxes (channels : Nat) (input output kernel stride low dilation : Array Nat) :
    Option PoolShape := do
  let rank := input.size
  guard (rank ≤ 3 && [output, kernel, stride, low, dilation].all (·.size == rank))
  let pad := fun (a : Array Nat) (unit : Nat) =>
    let full := (List.replicate (3 - rank) unit ++ a.toList).map Nat.toUInt64
    (full.getD 0 0, full.getD 1 0, full.getD 2 0)
  pure { channels := channels.toUInt64, input := pad input 1, output := pad output 1
         kernel := pad kernel 1, stride := pad stride 1, low := pad low 0
         dilation := pad dilation 1 }

/-- Whether the pool families run on `x` at `g`: a native binary32 or binary64 buffer of the
input's entries, of at least one entry, with at least one output entry. -/
def PoolShape.runs (g : PoolShape) (x : Buffer) : Bool :=
  g.channels * g.plane != 0 && g.channels * g.outputs != 0 &&
    (Buffer.size x).toUInt64 == g.channels * g.plane && (Buffer.format? x).isNone &&
    (Buffer.dtype x == .float32 || Buffer.dtype x == .float64)

/-- The max pool of `x` at `g` in one generated kernel (`maxPool`): its value and the halves of
the offset each window selects, which its pullback reads; `none` where it does not run. -/
@[no_expose] def maxPool? (x : Buffer) (g : PoolShape) : Option (Buffer × Buffer × Buffer) := do
  guard (g.runs x)
  let #[value, high, low] ← maxPool.run g #[x] | none
  pure (value, high, low)

/-- The pullback of `maxPool?` of the cotangent `dY` from the halves of the selection it kept, in
one generated kernel (`maxPoolBackward`); `none` where it does not run. -/
@[no_expose] def maxPoolBackward? (dY high low : Buffer) (g : PoolShape) : Option Buffer := do
  guard ((Buffer.size dY).toUInt64 == g.channels * g.outputs && g.channels * g.plane != 0 &&
    (Buffer.format? dY).isNone && (Buffer.dtype dY == .float32 || Buffer.dtype dY == .float64))
  let #[dX] ← maxPoolBackward.run g #[dY, high, low] | none
  pure dX

/-- Whether a family without index tables runs on `x` of `count` entries: a native buffer of at
least one entry. -/
def runsOn (x : Buffer) (count : UInt64) : Bool :=
  count != 0 && (Buffer.size x).toUInt64 == count && (Buffer.format? x).isNone

/-- The scan of `x` at `p` in two generated kernels (`scanCarries`, `scanEntries`), or `none`
where they do not run (`runsOn`, a positive width and a chunk that is a positive multiple of
it). -/
@[no_expose] def scan? (x : Buffer) (p : ScanShape) : Option Buffer := do
  guard (runsOn x p.entries && p.width != 0 && p.chunk != 0 && p.chunk % p.width == 0)
  let #[carries] ← scanCarries.run p #[x] | none
  let #[y] ← scanEntries.run p #[x, carries] | none
  pure y

/-- The reduction of the fibers of `x` at `p` in the order `blocked p.width` in two generated
kernels (`reducePartials`, `reduceFibers`): each fiber's block partials, then their chain from the
start value, one entry a fiber; `none` where they do not run. -/
@[no_expose] def reduce? (x : Buffer) (p : ScanShape) : Option Buffer := do
  guard (runsOn x p.entries && p.width != 0)
  let #[partials] ← reducePartials.run p #[x] | none
  let #[y] ← reduceFibers.run p #[partials] | none
  pure y

/-- `Tensor.cumprodBackward` of the entries `x` and the cotangent `dY` along the middle axis of
`r` in one generated kernel (`cumprodBackward`), or `none` where it does not run. -/
@[no_expose] def cumprodBackward? (x dY : Buffer) (r : RowShape) : Option Buffer := do
  guard (runsOn x r.entries && runsOn dY r.entries && Buffer.dtype x == Buffer.dtype dY)
  let #[dX] ← cumprodBackward.run r #[x, dY] | none
  pure dX

end TorchLean.LibTorch.Families
