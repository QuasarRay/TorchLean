/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.Tensor.Numeric.Quotient
public import TorchLean.Tensor.Op.Columns.Ulps
public import TorchLean.Tensor.Reduce.ReduceOrder
public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Operations.Compare.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Transcendentals.Recommended.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Contract
public import FloatLib.Numerics.Reduction.Blocked

/-!
# The claims of the CUDA buffer kernels

Each buffer kernel a run or a library calls has one stated claim, of one shape (`Buffer.Claim`):
on operands that are valid buffers of one binary format on one device and meet the kernel's own
conditions, the result is a valid buffer of that format, it lives on the operands' device (or the
device a copy names), and it reads, NaN payloads aside, as a result the reference list operation
allows of the operands' readings. The conditions are those the native code checks before it runs:
a call that fails one is an error there, and its claim says nothing of it.

* A buffer is valid in the format `f` (`Buffer.ValidIn`) when its dtype is binary32 or binary64
  with format `f` and reading it back gives its `size` entries: it is live and materialized, of one
  format, with fewer than `2 ^ 32` entries, as the bridge's boundary checks see it.
* A buffer reads (`Buffer.reads f`) as the list of FloatLib's values of `f` (`Model f`) of its
  entries, exactly: the bridge returns them in binary64, and each binary32 entry is a binary64
  value. Two readings agree (`Buffer.Agrees`) where they are equal or both NaNs, so NaN payloads
  are not told apart.
* The reference operations are FloatLib's: IEEE 754's correctly rounded arithmetic, square root,
  negation, absolute value and `maximum`, and, for the functions of the device's math library, the
  correctly rounded function, within that library's bound at the format (`mathBound`, from the op
  table's accuracy column: the CUDA Math API's, or on the CPU the C library's). Data movement is
  the list operation on the entries.

The claims (`Buffer.Claim.<kernel>`) are trusted premises about the native code, listed in
`docs/TRUST_BOUNDARIES.md`: Lean states them and does not prove them, and a theorem that needs one
takes it as a hypothesis. One is proved: `Claim.size`, that a valid buffer's size is its reading's
length (`Claim.size_holds`). The reproducible product's kernels are proved for their source
(`Kernel.Matmul.source_refines_spec`); its claim here is the premise that the bridge runs the
launch that source denotes. A run checks what it can: `run … under` checks the captures of runs
that use checked kernels against the spec. `device` is the observation each claim's result is
stated with, and the generated kernels of the pointwise formulas, `meanUpdates` among them, are
proved where TorchLean generates them.
-/

@[expose] public section

namespace TorchLean.LibTorch.Buffer

open FloatLib.Floats.Formats.BinaryInterchange

/-! ## Valid buffers and their readings -/

/-- The binary format of a native dtype, for binary32 and binary64. -/
def binaryFormat? : DType → Option FloatFormat
  | .float32 => some .binary32
  | .float64 => some .binary64
  | _ => none

/-- **A valid buffer of the format `f`**: its dtype is binary32 or binary64 with the format `f`,
and reading it back gives its `size` entries. -/
def ValidIn (f : FloatFormat) (b : Buffer) : Prop :=
  binaryFormat? (dtype b) = some f ∧ (toFloatArray b).data.size = (size b).toNat

/-- FloatLib's value of the format `f` of an entry the bridge returns in binary64: the binary64
value, or the binary32 value it holds; `+0` at another format, which no valid buffer has. -/
def modelOf (f : FloatFormat) (x : Float) : Model f :=
  if h : f = .binary64 then h ▸ Numeric.HostFloat.toModel x
  else if h : f = .binary32 then h ▸ Numeric.HostFloat.toModel x.toFloat32
  else Model.zero f false

/-- **The reading of a buffer** in the format `f`: its entries as FloatLib's values of `f`. -/
def reads (f : FloatFormat) (b : Buffer) : List (Model f) :=
  (toFloatArray b).data.toList.map (modelOf f)

/-- Two values agree, NaN payloads aside: they are equal, or both are NaNs. -/
def Agrees {f : FloatFormat} (x y : Model f) : Prop :=
  x = y ∨ (x.isNaN = true ∧ y.isNaN = true)

/-- **The one shape of a buffer kernel's claim**: on operands that are valid buffers of the format
`f` on one device, whose readings meet `pre`, and where every list that `post` allows of those
readings has fewer than `2 ^ 32` entries, as a buffer must, the result is a valid buffer of `f`, it
lives on the device `dev` names or else on that of the operands, and its reading agrees, NaN
payloads aside, with a list that `post` allows. -/
def Claim (f : FloatFormat) (operands : List Buffer) (result : Buffer)
    (pre : List (List (Model f)) → Prop) (post : List (List (Model f)) → List (Model f) → Prop)
    (dev : Option UInt32 := none) : Prop :=
  (∀ b ∈ operands, ValidIn f b) → (∀ a ∈ operands, ∀ b ∈ operands, device a = device b) →
    pre (operands.map (reads f)) →
    (∀ ys, post (operands.map (reads f)) ys → ys.length < 2 ^ 32) →
    ValidIn f result ∧ (∀ d ∈ dev.orElse fun _ => operands.head?.map device, device result = d) ∧
      ∃ ys, post (operands.map (reads f)) ys ∧ List.Forall₂ Agrees (reads f result) ys

/-! ## Reference operations -/

/-- The backend of the op table's accuracy column whose functions the kernels on `device` call: the
C library's on the CPU (`LibTorch.host`), the CUDA Math API's on every other device. -/
def mathBackend (device : UInt32) : Op.Ulps.Backend :=
  if device = LibTorch.host then .libTorch else .cuda

/-- The bound on the function `name` of the math library of `device`, in words of the format `f` of
a valid buffer, binary32 or binary64 (`Op.Ulps.window?` at `mathBackend`), `none` where the table
states none. -/
def mathBound (device : UInt32) (name : String) (f : FloatFormat) : Option Nat :=
  (Op.Ulps.find? name).bind
    (·.window? (mathBackend device) (if f = .binary32 then .binary32 else .binary64))

/-- The correctly rounded value of FloatLib's function `u`, to nearest, ties to even. -/
def rounded {f : FloatFormat} (u : Model.Transcendentals.CorrectlyRounded.UnaryFunction)
    (x : Model f) : Model f :=
  (u.apply x).value

/-- One output per input, each within the bound of the math library of `device` on `name` of the
correctly rounded `g` of its input (`mathBound`); where the table states no bound, nothing more is
claimed of the values. -/
def vendor {f : FloatFormat} (device : UInt32) (name : String) (g : Model f → Model f)
    (x ys : List (Model f)) : Prop :=
  ys.length = x.length ∧
    ∀ k ∈ mathBound device name f,
      List.Forall₂ (fun x y => (Model.arithmetic f).Within k y (g x)) x ys

/-- The pre of a kernel with one operand of `n` entries. -/
def oneOf (n : Nat) {f : FloatFormat} (xs : List (List (Model f))) : Prop :=
  ∃ x, xs = [x] ∧ x.length = n

/-- The pre of an elementwise kernel of two operands: they have one length. -/
def SameLength {f : FloatFormat} (xs : List (List (Model f))) : Prop :=
  ∃ x y, xs = [x, y] ∧ x.length = y.length

/-- The pre of a kernel that is given the shape `s` of an operand or a result: every extent is
below `2 ^ 32`, those of a shape without entries included. -/
def Extents (s : Array Nat) : Prop :=
  ∀ d ∈ s, d < 2 ^ 32

/-- An elementwise kernel of one operand: the outputs are `g` of the inputs. -/
def unary {f : FloatFormat} (g : Model f → Model f) (xs : List (List (Model f)))
    (ys : List (Model f)) : Prop :=
  ∃ x, xs = [x] ∧ ys = x.map g

/-- An elementwise kernel of two operands: the outputs are `g` of the inputs. -/
def binary {f : FloatFormat} (g : Model f → Model f → Model f) (xs : List (List (Model f)))
    (ys : List (Model f)) : Prop :=
  ∃ x y, xs = [x, y] ∧ ys = List.zipWith g x y

/-- The row-major strides of the extents `s`, each the product of the extents after it, as
`Shape.stride` gives them axis by axis. -/
def rowStrides (s : List Nat) : List Nat :=
  (List.range s.length).map fun i => Shape.size (s.drop (i + 1))

/-- The coordinates of the row-major index `q` in the extents `s`. -/
def coordsOf (s : List Nat) (q : Nat) : List Nat :=
  (s.zip (rowStrides s)).map fun (extent, stride) => q / stride % extent

/-- The row-major index of the coordinates `c` in the extents `s`. -/
def indexOf (s c : List Nat) : Nat :=
  (c.zip (rowStrides s)).foldl (fun a (i, stride) => a + i * stride) 0

/-- The entries of a row-major tensor of shape `shape` with axes `depth` and `depth + 1` swapped:
the output at a coordinate is the input at that coordinate with the two axes exchanged. -/
def swapAdjacent {β : Type} [Inhabited β] (shape : List Nat) (depth : Nat) (x : List β) :
    List β :=
  let swap (l : List Nat) (d : Nat) := (l.set depth (l.getD (depth + 1) d)).set (depth + 1)
    (l.getD depth d)
  (List.range x.length).map fun q => x.getD (indexOf shape (swap (coordsOf (swap shape 1) q) 0))
    default

/-- The entries of a row-major tensor of shape `inShape` broadcast to `outShape` by `axisMap`
(`Buffer.broadcastTo`): output axis `j` reads input axis `axisMap[j] - 1` at its coordinate, or at
`0` where that axis has extent `1`, and an inserted axis (`axisMap[j] = 0`) reads nothing. -/
def broadcastList {β : Type} [Inhabited β] (inShape outShape axisMap : List Nat) (x : List β) :
    List β :=
  (List.range (Shape.size outShape)).map fun q =>
    let input := (inShape.zipIdx).map fun (extent, axis) =>
      if extent = 1 then 0 else
        ((axisMap.findIdx? (· == axis + 1)).bind ((coordsOf outShape q)[·]?)).getD 0
    x.getD (indexOf inShape input) default

/-- `axisMap` broadcasts the extents `inShape` to `outShape` (`Buffer.broadcastTo`): it has one
entry per output axis, its nonzero entries name each input axis once, counted from one, and an
output axis has the extent of the input axis it reads unless that is `1`. -/
def Broadcasts (inShape outShape axisMap : List Nat) : Prop :=
  axisMap.length = outShape.length ∧
    (axisMap.filter (· ≠ 0)).Perm ((List.range inShape.length).map (· + 1)) ∧
    ∀ p ∈ axisMap.zip outShape, p.1 ≠ 0 →
      inShape.getD (p.1 - 1) 1 = 1 ∨ inShape.getD (p.1 - 1) 1 = p.2

/-- Entry `j` of the fiber `q` of a row-major `(outer, n, inner)` layout along its middle axis,
`q = o * inner + i` for the fiber at `(o, i)`; `+0` past the end. -/
def fiberEntry {f : FloatFormat} (n inner : Nat) (x : List (Model f)) (q j : Nat) : Model f :=
  x.getD ((q / inner * n + j) * inner + q % inner) (Model.zero f false)

/-- The list over the row-major `(outer, k, inner)` layout of `g q j` at position `j` of fiber
`q`. -/
def ofFibers {β : Type} (outer k inner : Nat) (g : Nat → Nat → β) : List β :=
  (List.range (outer * k * inner)).map fun p =>
    g (p / (k * inner) * inner + p % inner) (p / inner % k)

/-- The indices below `n` in the stable order in which `v i` comes before `v j` where `before` holds
of them, the others in index order. -/
def stableOrder {β : Type} (before : β → β → Bool) (n : Nat) (v : Nat → β) : List Nat :=
  (List.range n).mergeSort fun i j => !before (v j) (v i)

/-- Whether `Tensor.sort` places `a` strictly before `b`: ascending, a smaller entry before a
larger one and every entry before a NaN, and descending the other way round. `-0` and `0` are
equal. -/
def sortsBefore {f : FloatFormat} (descending : Bool) (a b : Model f) : Bool :=
  if descending then (a.isNaN && !b.isNaN) || Model.compare a b == some .gt
  else (b.isNaN && !a.isNaN) || Model.compare a b == some .lt

/-- The updates of `values` landing on position `p`, in row-major order of `(i, j)`: those with
`base[i] + rest[j] = p`. -/
def landing {f : FloatFormat} (base rest : List Nat) (values : List (Model f)) (p : Nat) :
    List (Model f) :=
  ((List.range (base.length * rest.length)).filter fun q =>
    base.getD (q / rest.length) 0 + rest.getD (q % rest.length) 0 == p).map
      fun q => values.getD q (Model.zero f false)

/-- The pre of a scatter of `updates` values into `count` entries at positions of `base` and `rest`:
both operands have their lengths, and every number of `base` and `rest` is below `2 ^ 63`. -/
def scatters (count : Nat) (base rest : List Nat) {f : FloatFormat} (xs : List (List (Model f))) :
    Prop :=
  ∃ x v, xs = [x, v] ∧ x.length = count ∧ v.length = base.length * rest.length ∧
    ∀ b ∈ base ++ rest, b < 2 ^ 63

/-- The kernel folds the updates landing on each of `count` entries into it by `step`, in row-major
order of the updates. -/
def scattered (step : ∀ {f : FloatFormat}, Model f → Model f → Model f) (count : Nat)
    (base rest : List Nat) {f : FloatFormat} (xs : List (List (Model f))) (ys : List (Model f)) :
    Prop :=
  ∃ x v, xs = [x, v] ∧ ys = (List.range count).map fun p =>
    (landing base rest v p).foldl step (x.getD p (Model.zero f false))

/-! ## The claims -/

namespace Claim

/-- **`size`**: a valid buffer's size is the length of its reading. -/
def size : Prop :=
  ∀ f b, ValidIn f b → (Buffer.size b).toNat = (reads f b).length

/-- `size`'s claim holds: reading a valid buffer gives its `size` entries. -/
theorem size_holds : size := fun _ _ h => by simp [reads, ← h.2]

/-- **`slice`**: entries `start` to `start + len` of a buffer of `n` entries. -/
def slice : Prop :=
  ∀ f b n start len, Claim f [b] (Buffer.slice b n start len)
    (fun xs => oneOf n.toNat xs ∧ start.toNat + len.toNat ≤ n.toNat)
    (fun xs ys => ∃ x, xs = [x] ∧ ys = (x.drop start.toNat).take len.toNat)

/-- **`concat`**: the entries of a buffer of `n` entries, then those of one of `m`. -/
def concat : Prop :=
  ∀ f a b n m, Claim f [a, b] (Buffer.concat a b n m)
    (fun xs => ∃ x y, xs = [x, y] ∧ x.length = n.toNat ∧ y.length = m.toNat)
    (fun xs ys => ∃ x y, xs = [x, y] ∧ ys = x ++ y)

/-- **`toDevice`**: the same entries, NaN payloads aside, on device `index`, for a device that can
hold a buffer. -/
def toDevice : Prop :=
  ∀ f b index, (∃ c, device c = index) → Claim f [b] (Buffer.toDevice b index) (fun _ => True)
    (fun xs ys => xs = [ys]) (some index)

/-- **`swapAdjacentAtDepth`**: the entries of a tensor of shape `shape` with axes `depth` and
`depth + 1` swapped. -/
def swapAdjacentAtDepth : Prop :=
  ∀ f x shape depth, Claim f [x] (Buffer.swapAdjacentAtDepth x shape depth)
    (fun xs => oneOf shape.toList.prod xs ∧ Extents shape ∧ depth.toNat + 1 < shape.size)
    (fun xs ys => ∃ x, xs = [x] ∧ ys = swapAdjacent shape.toList depth.toNat x)

/-- **`fullLike`**: `count` entries of `v`, rounded once to the dtype of `reference`. -/
def fullLike : Prop :=
  ∀ f reference v count, Claim f [reference] (Buffer.fullLike reference v count) (fun _ => True)
    (fun _ ys => ys = List.replicate count.toNat (modelOf f ((dtype reference).round v)))

/-- **`zerosLike`**: `count` entries of `+0`. -/
def zerosLike : Prop :=
  ∀ f reference count, Claim f [reference] (Buffer.zerosLike reference count) (fun _ => True)
    (fun _ ys => ys = List.replicate count.toNat (Model.zero f false))

/-- **`neg`**: IEEE negation, the sign flipped. -/
def neg : Prop := ∀ f x, Claim f [x] (Buffer.neg x) (fun _ => True) (unary Model.neg)

/-- **`abs`**: IEEE absolute value, the sign cleared. -/
def abs : Prop := ∀ f b, Claim f [b] (Buffer.abs b) (fun _ => True) (unary Model.abs)

/-- **`sqrt`**: the correctly rounded square root, of `max x 0` under `clampNegative`. -/
def sqrt : Prop :=
  ∀ f b policy, Claim f [b] (Buffer.sqrt b policy) (fun _ => True) (unary fun x =>
    match policy with
    | .unclamped => Model.sqrt x
    | .clampNegative => Model.sqrt (Model.maximum x (Model.zero f false)))

/-- **`exp`**: within its device's bound (`mathBound`) of the correctly rounded exponential. -/
def exp : Prop :=
  ∀ f b, Claim f [b] (Buffer.exp b) (fun _ => True) fun xs ys =>
    ∃ x, xs = [x] ∧ vendor (device b) "exp" (rounded .exp) x ys

/-- **`log`**: within its device's bound (`mathBound`) of the correctly rounded logarithm. -/
def log : Prop :=
  ∀ f b, Claim f [b] (Buffer.log b) (fun _ => True) fun xs ys =>
    ∃ x, xs = [x] ∧ vendor (device b) "log" (rounded .log) x ys

/-- **`sin`**: within its device's bound (`mathBound`) of the correctly rounded sine. -/
def sin : Prop :=
  ∀ f b, Claim f [b] (Buffer.sin b) (fun _ => True) fun xs ys =>
    ∃ x, xs = [x] ∧ vendor (device b) "sin" (rounded (.recommended .sin)) x ys

/-- **`cos`**: within its device's bound (`mathBound`) of the correctly rounded cosine. -/
def cos : Prop :=
  ∀ f b, Claim f [b] (Buffer.cos b) (fun _ => True) fun xs ys =>
    ∃ x, xs = [x] ∧ vendor (device b) "cos" (rounded (.recommended .cos)) x ys

/-- **`tanh`**: within its device's bound (`mathBound`) of the correctly rounded hyperbolic
tangent. -/
def tanh : Prop :=
  ∀ f b, Claim f [b] (Buffer.tanh b) (fun _ => True) fun xs ys =>
    ∃ x, xs = [x] ∧ vendor (device b) "tanh" (rounded (.recommended .tanh)) x ys

/-- **`add`**: IEEE addition, entry by entry. -/
def add : Prop := ∀ f a b, Claim f [a, b] (Buffer.add a b) SameLength (binary (Model.add · ·))

/-- **`sub`**: IEEE subtraction, entry by entry. -/
def sub : Prop := ∀ f a b, Claim f [a, b] (Buffer.sub a b) SameLength (binary (Model.sub · ·))

/-- **`mul`**: IEEE multiplication, entry by entry. -/
def mul : Prop := ∀ f a b, Claim f [a, b] (Buffer.mul a b) SameLength (binary (Model.mul · ·))

/-- **`div`**: IEEE division, entry by entry. -/
def div : Prop := ∀ f a b, Claim f [a, b] (Buffer.div a b) SameLength (binary (Model.div · ·))

/-- **`maximum`**: IEEE 754-2019 `maximum`, entry by entry: a NaN where an operand is one, `+0`
above `-0`. -/
def maximum : Prop :=
  ∀ f a b, Claim f [a, b] (Buffer.maximum a b) SameLength (binary (Model.maximum · ·))

/-- **`scale`**: each entry times `c` rounded once to the dtype, by IEEE multiplication. -/
def scale : Prop :=
  ∀ f b c, Claim f [b] (Buffer.scale b c) (fun _ => True)
    (unary fun x => Model.mul x (modelOf f ((dtype b).round c)))

/-- **`mask`**: an entry where the mask's entry is nonzero (a NaN is nonzero), `+0` elsewhere. -/
def mask : Prop :=
  ∀ f values allowed, Claim f [values, allowed] (Buffer.mask values allowed) SameLength
    (binary fun v a => if a.isZero then Model.zero f false else v)

/-- **`reduceMaxByRow`**: the maximum of each row of a row-major `rows × cols` buffer over its
non-NaN entries, `-∞` for a row of NaNs, and `+0` in every row when `cols = 0`. -/
def reduceMaxByRow : Prop :=
  ∀ f b rows cols, Claim f [b] (Buffer.reduceMaxByRow b rows cols)
    (oneOf (rows.toNat * cols.toNat))
    fun xs ys => ∃ x, xs = [x] ∧ ys = (List.range rows.toNat).map fun r =>
      if cols = 0 then Model.zero f false else
        (((x.drop (r * cols.toNat)).take cols.toNat).filter (!·.isNaN)).foldl
          (fun m y => Model.maximum m y) (Model.infinityOrMaxFinite f true)

/-- **`broadcastTo`** (a vector broadcast to the columns of a matrix among its cases): the entries
of a tensor of shape `inShape` broadcast to `outShape` by `axisMap`. -/
def broadcastTo : Prop :=
  ∀ f x inShape outShape axisMap, Claim f [x] (Buffer.broadcastTo x inShape outShape axisMap)
    (fun xs => oneOf inShape.toList.prod xs ∧ Extents inShape ∧ Extents outShape ∧
      Broadcasts inShape.toList outShape.toList axisMap.toList)
    fun xs ys => ∃ x, xs = [x] ∧
      ys = broadcastList inShape.toList outShape.toList axisMap.toList x

/-- **`reduceSumAxis`** (the row sums of a matrix among its cases): each output the sum of its
entries along `dim` by IEEE additions from `+0` in an order of the kernel's own
(`Tensor.ReduceOrder.fold`), the left fold under deterministic mode. -/
def reduceSumAxis : Prop :=
  ∀ f x shape dim, Claim f [x] (Buffer.reduceSumAxis x shape dim)
    (fun xs => oneOf shape.toList.prod xs ∧ Extents shape ∧ dim.toNat < shape.size)
    fun xs ys => ∃ x, xs = [x] ∧ ∃ orders : Nat → Tensor.ReduceOrder,
      let extents := shape.toList
      let inner := (extents.drop (dim.toNat + 1)).prod
      let n := extents.getD dim.toNat 1
      ys = (List.range ((extents.take dim.toNat).prod * inner)).map fun q =>
        (orders q).fold n (Model.add · ·) (Model.zero f false) fun k =>
          x.getD ((q / inner * n + k.val) * inner + q % inner) (Model.zero f false)

/-- **`reduceGrid`**: each fiber of the `(outer, extent, inner)` layout summed by IEEE additions
from `+0` in the order `grid (2 ^ levels) (max blocks 1)` (`Tensor.ReduceOrder.gridEval`). -/
def reduceGrid : Prop :=
  ∀ f x outer extent inner levels blocks,
    Claim f [x] (Buffer.reduceGrid x outer extent inner levels blocks)
      (fun xs => oneOf (outer.toNat * extent.toNat * inner.toNat) xs ∧ 1 ≤ levels.toNat ∧
        levels.toNat ≤ 63)
      fun xs ys => ∃ x, xs = [x] ∧ ys = (List.range (outer.toNat * inner.toNat)).map fun q =>
        (Tensor.ReduceOrder.grid (2 ^ levels.toNat) (max blocks.toNat 1)).fold extent.toNat
          (Model.add · ·) (Model.zero f false)
          fun j => fiberEntry extent.toNat inner.toNat x q j

/-- **`cumsumAxis`**: entry `j` of each fiber the sum of its entries `0, ..., j`, or with `reverse`
of `n - 1, ..., j`, by IEEE additions from `+0` in the order `blocked width`. -/
def cumsumAxis : Prop :=
  ∀ f x outer n inner width reverse, Claim f [x] (Buffer.cumsumAxis x outer n inner width reverse)
    (fun xs => oneOf (outer.toNat * n.toNat * inner.toNat) xs ∧ 1 ≤ width.toNat)
    fun xs ys => ∃ x, xs = [x] ∧ ys = ofFibers outer.toNat n.toNat inner.toNat fun q j =>
      (Tensor.ReduceOrder.blocked width.toNat).fold (if reverse then n.toNat - j else j + 1)
        (Model.add · ·) (Model.zero f false) fun k =>
          fiberEntry n.toNat inner.toNat x q (if reverse then n.toNat - 1 - k else k)

/-- **`sortAxis`**: the first `k` entries of each fiber in the stable order of `Tensor.sort`, and
the index each came from, as whole numbers in binary64. -/
def sortAxis : Prop :=
  ∀ f x outer n inner k descending, k ≤ n →
    let result := Buffer.sortAxis x outer n inner k descending
    let order (x : List (Model f)) (q : Nat) : List Nat :=
      stableOrder (sortsBefore descending) n.toNat (fiberEntry n.toNat inner.toNat x q)
    Claim f [x] result.1 (oneOf (outer.toNat * n.toNat * inner.toNat))
      (fun xs ys => ∃ x, xs = [x] ∧ ys = ofFibers outer.toNat k.toNat inner.toNat fun q j =>
        fiberEntry n.toNat inner.toNat x q ((order x q).getD j 0)) ∧
    (ValidIn f x → (reads f x).length = outer.toNat * n.toNat * inner.toNat →
      dtype result.2 = .float64 ∧ (toFloatArray result.2).data.toList =
        ofFibers outer.toNat k.toNat inner.toNat fun q j =>
          ((order (reads f x) q).getD j 0).toFloat)

/-- **`sortAxisBackward`**: where `k ≤ n` and `order`, a valid binary64 buffer on the cotangent's
device, holds the indices `source q j`, below `n` and distinct along each fiber, entry `p` of a
fiber is the cotangent's entry `j` with `source q j = p`, and `+0` where no index is `p`. -/
def sortAxisBackward : Prop :=
  ∀ f g order outer k inner n (source : Nat → Nat → Nat), k ≤ n →
    ValidIn .binary64 order → device order = device g →
    (toFloatArray order).data.toList =
        ofFibers outer.toNat k.toNat inner.toNat (fun q j => (source q j).toFloat) →
    (∀ q < outer.toNat * inner.toNat,
      (∀ j < k.toNat, source q j < n.toNat) ∧ Set.InjOn (source q) (Set.Iio k.toNat)) →
    Claim f [g] (Buffer.sortAxisBackward g order outer k inner n)
      (oneOf (outer.toNat * k.toNat * inner.toNat))
      fun xs ys => ∃ g, xs = [g] ∧ ys = ofFibers outer.toNat n.toNat inner.toNat fun q p =>
        (((List.range k.toNat).find? fun j => source q j == p).map
          (fiberEntry k.toNat inner.toNat g q)).getD (Model.zero f false)

/-- **`topkMaskByRow`**: `1` at the first `k` entries of each row in the stable order that places a
larger entry first and every NaN last, `+0` elsewhere. -/
def topkMaskByRow : Prop :=
  ∀ f x rows cols k, Claim f [x] (Buffer.topkMaskByRow x rows cols k)
    (oneOf (rows.toNat * cols.toNat))
    fun xs ys => ∃ x, xs = [x] ∧ ys = ofFibers rows.toNat cols.toNat 1 fun q j =>
      if j ∈ (stableOrder (fun a b => (b.isNaN && !a.isNaN) || Model.compare a b == some .gt)
          cols.toNat (fiberEntry cols.toNat 1 x q)).take k.toNat
      then modelOf f 1 else Model.zero f false

/-- **`gatherOuter`**: the entry at each position `base[i] + rest[j]`, in row-major order of
`(i, j)`, and `+0` at a position past the end. -/
def gatherOuter : Prop :=
  ∀ f x count base rest, Claim f [x] (Buffer.gatherOuter x count base rest)
    (fun xs => oneOf count.toNat xs ∧ ∀ b ∈ base.toList ++ rest.toList, b < 2 ^ 63)
    fun xs ys => ∃ x, xs = [x] ∧ ys = (List.range (base.size * rest.size)).map fun q =>
      x.getD (base.getD (q / rest.size) 0 + rest.getD (q % rest.size) 0) (Model.zero f false)

/-- **`scatterAddOuter`**: each entry of `x` and then the updates landing on it, in update order, by
IEEE additions. -/
def scatterAddOuter : Prop :=
  ∀ f x values count base rest,
    Claim f [x, values] (Buffer.scatterAddOuter x values count base rest)
      (scatters count.toNat base.toList rest.toList)
      (scattered (Model.add · ·) count.toNat base.toList rest.toList)

/-- **`scatterExtremumOuter`**: each entry of `x` and then the updates landing on it, in update
order, by IEEE 754-2019's `maximum` or `minimum`. -/
def scatterExtremumOuter : Prop :=
  ∀ f x values count base rest largest,
    Claim f [x, values] (Buffer.scatterExtremumOuter x values count base rest largest)
      (scatters count.toNat base.toList rest.toList)
      (scattered (fun a b => if largest then Model.maximum a b else Model.minimum a b) count.toNat
        base.toList rest.toList)

/-- **`bmm`** with the reproducible product, on row-major operands: each entry FloatLib's blocked
entry of the row and column it reads (`BlockedDot.kernelEntry` in blocks of 32 terms: each block a
chain of fused multiply-adds from zero, the block partials added from left to right), as the source
the bridge launches denotes (`Kernel.Matmul.source_refines_spec`). -/
def bmm : Prop :=
  ∀ f A B batch m n p, Claim f [A, B] (Buffer.bmm true A B batch m n p)
    (fun xs => ∃ a b, xs = [a, b] ∧ a.length = batch.toNat * m.toNat * n.toNat ∧
      b.length = batch.toNat * n.toNat * p.toNat)
    fun xs ys => ∃ a b, xs = [a, b] ∧ ys = (List.range (batch.toNat * m.toNat * p.toNat)).map
      fun q =>
        let g := q / (m.toNat * p.toNat)
        let i := q / p.toNat % m.toNat
        let j := q % p.toNat
        FloatLib.Numerics.BlockedDot.kernelEntry (fun x y z => Model.fma x y z) (Model.add · ·)
          (Model.zero f false)
          (fun k => a.getD ((g * m.toNat + i) * n.toNat + k) (Model.zero f false))
          (fun k => b.getD ((g * n.toNat + k) * p.toNat + j) (Model.zero f false)) 32 n.toNat none

end Claim

end TorchLean.LibTorch.Buffer
