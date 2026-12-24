/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.LibTorch.Product
public import TorchLean.NN.TensorTransfer
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Sort
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.CUDA

/-!
# The ordered CUDA kernels against their CPU rules

The scan (`Buffer.cumsumAxis`), the generated scans with the cumulative product's pullback
(`Families.scan?`, `Families.cumprodBackward?`), the grid sum (`Buffer.reduceGrid`), the sums in
every order but the left fold as the operators run them (`OpKernel.fiberSums?`), the stable sort
with its pullback (`Buffer.sortAxis`, `Buffer.sortAxisBackward`), the gather and the ordered
scatters (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`, `Buffer.scatterExtremumOuter`) on
binary32, binary64, binary16 and bfloat16 buffers, bit for bit but for NaN payloads, at the
statements of their claims (`Buffer.Claim`).

The CPU side runs in binary64 on the values the buffers hold and rounds every sum once to the dtype
(`DType.round`): a binary64 sum of two values of a narrower format, rounded to it, is the format's
sum, since binary64 has more than twice its digits and two. The rules are `Tensor.sort` and
`Tensor.ReduceOrder.fold` themselves, and for the scans of long fibers the running fold
`runningSums`, which is compared with `Tensor.ReduceOrder.fold` at every prefix of the short ones.

The inputs are uniform values, cancelling values whose running sums round at every scale, few
distinct values with signed zeros, NaNs and infinities, and subnormals. The scans run fibers of up
to 100,000 entries (6,250 in the 16-bit formats), past the length from which a fiber is split
between threads, along with many short fibers. These are checks on the exercised inputs, not proofs.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace Order

open LibTorch
open TorchLeanTest.Harness (timed)
open TorchLeanTest.Harness.CUDA (dtypes)

/-- `n` for a binary32 or binary64 buffer and `n / 16` for a 16-bit one, whose sums the CPU side
rounds in software. -/
def lengthIn (dtype : DType) (n : Nat) : Nat :=
  match dtype with
  | .float32 | .float64 => n
  | _ => n / 16

/-- A pseudorandom number below `2 ^ 31` for the position `i` of the stream `seed`. -/
def noise (seed i : Nat) : Nat :=
  let x := (i * 2654435761 + seed * 40503 + 12345) % 4294967296
  let y := (x ^^^ (x >>> 15)) * 2246822519 % 4294967296
  (y ^^^ (y >>> 13)) % 2147483648

/-- The kinds of inputs, each its name and its value at a position of a stream. -/
def inputs : List (String × (Nat → Nat → Float)) :=
  let unit (seed i : Nat) : Float := (noise seed i).toFloat / 2147483648
  [("uniform", unit),
    ("cancelling", fun seed i =>
      (unit seed i - 0.5) * (2 : Float) ^ ((noise (seed + 1) i % 13).toFloat - 6)),
    ("few values", fun seed i =>
      #[0.0, -0.0, 1.0, -1.0, 1.5, 0.0 / 0.0, 2.0, 1.0 / 0.0, -1.0 / 0.0, -0.0, 1.0][
        noise seed i % 11]!),
    ("subnormal", fun seed i => (unit seed i - 0.5) * 1.0e-38)]

/-- `n` values of `value` in the stream `seed`, rounded to `dtype`. -/
def valuesOf (dtype : DType) (value : Nat → Nat → Float) (seed n : Nat) : Array Float :=
  (Array.range n).map fun i => dtype.round (value seed i)

/-- Whether two results have the same values bit for bit, any two NaNs counting as the same. -/
def isSame (xs ys : Array Float) : Bool :=
  xs.size == ys.size &&
    (Array.range xs.size).all fun i =>
      xs[i]!.toBits == ys[i]!.toBits || (xs[i]!.isNaN && ys[i]!.isNaN)

/-- The entries of `b` on the host. -/
def read (b : Buffer) : IO (Array Float) := return (← Buffer.toFloatArrayIO b).data

/-- `xs` as a buffer of `dtype`. -/
def upload (dtype : DType) (xs : Array Float) : Buffer := Buffer.ofFloatArray ⟨xs⟩ dtype

/-- Fails with the first difference unless `got` is `expected` (`isSame`). -/
def expect (label : String) (got expected : Array Float) : IO Unit := do
  unless isSame got expected do
    let at? := (List.range (max got.size expected.size)).find? fun i =>
      !isSame (got.extract i (i + 1)) (expected.extract i (i + 1))
    let i := at?.getD 0
    throw <| IO.userError s!"{label}: {got.size} entries for {expected.size}, at {i} \
      {got[i]?} for {expected[i]?}"

/-- The fiber position `(q, j)` of the entry `p` of a row-major `(outer, k, inner)` layout, as
`Buffer.Claim.ofFibers` numbers them. -/
def fiberOf (k inner p : Nat) : Nat × Nat := (p / (k * inner) * inner + p % inner, p / inner % k)

/-- The entry `(q, j)` of a row-major `(outer, n, inner)` layout. -/
def entryOf (n inner q j : Nat) : Nat := (q / inner * n + j) * inner + q % inner

/-! ## Scans and grid sums -/

/-- The sums of every prefix of `xs` in the order `blocked width`: the running fold of the open
block, added to the fold of the blocks before it. -/
def runningSums (dtype : DType) (width : Nat) (xs : Array Float) : Array Float := Id.run do
  let mut out := Array.mkEmpty xs.size
  let mut total := 0.0
  let mut block := 0.0
  for i in [0:xs.size] do
    if width > 1 && i % width == 0 then
      total := dtype.round (total + block)
      block := 0
    block := dtype.round (block + xs[i]!)
    -- `blocked 1` is the left fold: its block sums are the entries, added to the total in order.
    if width == 1 then
      out := out.push block
    else out := out.push (dtype.round (total + block))
  return out

/-- `Buffer.cumsumAxis` along the middle axis of `(outer, n, inner)` against `runningSums` of each
fiber, from either end. -/
def checkScan (dtype : DType) (label : String) (value : Nat → Nat → Float)
    (outer n inner width : Nat) : IO Unit := do
  let xs := valuesOf dtype value (outer + n) (outer * n * inner)
  for reverse in [false, true] do
    let flipped (j : Nat) : Nat := if reverse then n - 1 - j else j
    let sums := (Array.range (outer * inner)).map fun q =>
      runningSums dtype width <| (Array.range n).map fun j => xs[entryOf n inner q (flipped j)]!
    let expected := (Array.range (outer * n * inner)).map fun p =>
      match fiberOf n inner p with
      | (q, j) => (sums[q]!)[flipped j]!
    let got ← read <| Buffer.cumsumAxis (upload dtype xs) outer.toUInt32 n.toUInt32 inner.toUInt32
      width.toUInt32 reverse
    expect s!"scan of {(outer, n, inner)}, blocked {width}, reverse {reverse}, {label} in \
      {repr dtype}" got expected

/-- `runningSums` against `Tensor.ReduceOrder.fold` at every prefix of 40 entries. -/
def checkRunningSums : IO Unit := do
  for dtype in dtypes do
    for (label, value) in inputs do
      let xs := valuesOf dtype value 3 40
      for width in [1, 2, 3, 8, 40, 64] do
        let rule := (Array.range 40).map fun i =>
          (Tensor.ReduceOrder.blocked width).fold (i + 1) (fun a b => dtype.round (a + b)) 0
            fun k => xs[k.val]!
        expect s!"running sums, blocked {width}, {label} in {repr dtype}"
          (runningSums dtype width xs) rule

/-- The scans of short fibers in every dtype, input and width, and of long ones. -/
def checkScans : IO Unit := do
  checkRunningSums
  for dtype in dtypes do
    for (label, value) in inputs do
      for (outer, n, inner) in [(1, 1, 1), (3, 5, 2), (2, 129, 3), (40, 700, 1), (1, 5000, 4)] do
        for width in [1, 3, 32] do checkScan dtype label value outer n inner width
      checkScan dtype label value 1 (lengthIn dtype 80000) 1 1
      checkScan dtype label value 2 (lengthIn dtype 40000) 2 1
      checkScan dtype label value 1 (lengthIn dtype 100000) 1 7
  for (outer, n, inner) in [(0, 4, 1), (3, 0, 2), (1, 4, 0)] do
    checkScan .float32 "no entries" (fun _ _ => 1) outer n inner 1

/-- The generated scans of sums and of products (`Families.scan?`) and the cumulative product's
pullback (`Families.cumprodBackward?`) along the middle axis of `[outer, n, inner]` in `α`, a native
scalar, against `Tensor.cumsum`, `Tensor.cumprod` and `Tensor.cumprodBackward`. -/
def checkGeneratedScans (α : Type) [Storage α] [Context α] [TensorTransfer α] : IO Unit := do
  let some dtype := TensorTransfer.dtype? α | throw <| IO.userError "generated scans: no dtype"
  for (label, value) in inputs do
    for (outer, n, inner) in [(1, 1, 1), (3, 5, 2), (2, 17, 3), (1, 60, 1)] do
      let s : Shape := [outer, n, inner]
      let axis : Fin s.rank := ⟨1, by simp [s, Shape.rank]⟩
      let label := s!"{(outer, n, inner)}, {label} in {repr dtype}"
      let make := fun (seed : Nat) => do
        let x : Tensor α s ← TensorTransfer.ofFloatTensor
          (Tensor.ofFlatFn fun i => value seed i.val)
        pure (x, upload dtype (← TensorTransfer.toFloatTensor x).toArray)
      let check := fun (what : String) (got : Option Buffer) (rule : Tensor α s) => do
        let some got := got | throw <| IO.userError s!"{what} of {label}: refused"
        expect s!"{what} of {label}" (← read got) (← TensorTransfer.toFloatTensor rule).toArray
      let (hostX, x) ← make (outer + n)
      let (hostG, g) ← make 77
      for (width, order) in ([(1, .leftFold), (3, .blocked 3), (2 ^ 64, .blocked (2 ^ 64))] :
          List (Nat × Tensor.ReduceOrder)) do
        let scan := fun (op : Nat) =>
          Families.scan? x (Families.ScanShape.along s.toArray 1 op width false)
        check s!"cumulative sum in {repr order}" (scan 0) (Tensor.cumsum hostX axis order)
        check s!"cumulative product in {repr order}" (scan 1) (Tensor.cumprod hostX axis order)
      check "cumulative product's pullback"
        (Families.cumprodBackward? x g (Families.RowShape.along s.toArray 1))
        (Tensor.cumprodBackward hostX hostG axis)

/-- `Buffer.reduceGrid` against `Tensor.ReduceOrder.grid`'s fold of each fiber, at several numbers
of lanes and caps on the blocks, along fibers inside a block, at the edges of blocks and of passes,
and past them. -/
def checkGrids : IO Unit := do
  for dtype in dtypes do
    for (label, value) in inputs do
      for (outer, n, inner) in [(1, 0, 1), (1, 1, 1), (7, 3, 1), (3, 255, 2), (1, 256, 1),
          (2, 257, 3), (5, 1000, 4), (1, lengthIn dtype 65536, 1),
          (1, lengthIn dtype 65536 + 1, 1)] do
        let xs := valuesOf dtype value (outer + n) (outer * n * inner)
        for (levels, blocks) in [(8, 65535), (1, 65535), (3, 2), (5, 7), (8, 3)] do
          let expected := (Array.range (outer * inner)).map fun q =>
            (Tensor.ReduceOrder.grid (2 ^ levels) blocks).fold n
              (fun a b => dtype.round (a + b)) 0 fun k => xs[entryOf n inner q k.val]!
          let got ← read <| Buffer.reduceGrid (upload dtype xs) outer.toUInt32 n.toUInt32
            inner.toUInt32 levels.toUInt32 blocks.toUInt64
          expect s!"grid of {(outer, n, inner)}, {2 ^ levels} lanes, {blocks} blocks, {label} in \
            {repr dtype}" got expected

/-- The orders of `checkOrders`, one of every kind but the left fold, whose sum is ATen's. -/
def orders : List Tensor.ReduceOrder :=
  [.pairwise, .halving, .blocked 0, .blocked 1, .blocked 3, .blocked 32, .grid 2 3, .cudaTree,
    .split 2 .pairwise .leftFold, .stride 3 .leftFold .halving, .reverse .leftFold]

/-- The fiber sums that the operators run (`OpKernel.fiberSums?`) against the order's fold of each
fiber, in every dtype, input and order of `orders`. -/
def checkOrders : IO Unit := do
  for order in orders do
    let some sums := OpKernel.fiberSums? order |
      throw <| IO.userError s!"{repr order}: no kernel"
    for dtype in dtypes do
      for (label, value) in inputs do
        for (outer, n, inner) in [(1, 1, 1), (3, 5, 2), (2, 129, 3), (1, 1000, 1)] do
          let xs := valuesOf dtype value (outer + n) (outer * n * inner)
          let expected := (Array.range (outer * inner)).map fun q =>
            order.fold n (fun a b => dtype.round (a + b)) 0 fun k => xs[entryOf n inner q k.val]!
          let label := s!"{repr order} of {(outer, n, inner)}, {label} in {repr dtype}"
          let some got := sums (upload dtype xs) #[outer, n, inner] 1 |
            throw <| IO.userError s!"{label}: refused"
          expect label (← read got) expected

/-! ## Sorts -/

/-- The first `k` positions of `Buffer.sortAxis` against `Tensor.sort`'s along the middle axis,
values and indices, and `Buffer.sortAxisBackward` at them against the copies the indices name, for
several `k` up to the whole axis. -/
def checkSort (dtype : DType) (label : String) (value : Nat → Nat → Float) (outer n inner : Nat)
    (descending : Bool) : IO Unit := do
  let label := s!"sort of {(outer, n, inner)}, descending {descending}, {label} in {repr dtype}"
  let xs := valuesOf dtype value (outer + n) (outer * n * inner)
  let some x := (Tensor.from (⟨xs⟩ : FloatArray)).reshape? [outer, n, inner] |
    throw <| IO.userError s!"{label}: no tensor"
  let axis : Fin (Shape.rank [outer, n, inner]) := ⟨1, by simp [Shape.rank]⟩
  let (values, indices) := Tensor.sort x axis descending
  let indices : Array Float := indices.toArray.map fun (i : Fin _) => i.val.toFloat
  for k in [0, 1, n / 2, n].dedup.filter (· ≤ n) do
    let first (whole : Array Float) : Array Float := (Array.range (outer * k * inner)).map fun p =>
      match fiberOf k inner p with
      | (q, j) => whole[entryOf n inner q j]!
    let (sorted, order) := Buffer.sortAxis (upload dtype xs) outer.toUInt32 n.toUInt32
      inner.toUInt32 k.toUInt32 descending
    expect s!"{label}: first {k} values" (← read sorted) (first values.toArray)
    expect s!"{label}: first {k} indices" (← read order) (first indices)
    let g := valuesOf dtype value 77 (outer * k * inner)
    let kept : Array (Nat × Float × Nat) := (Array.range (outer * k * inner)).map fun p =>
      match fiberOf k inner p with
      | (q, j) => (entryOf n inner q j, indices[entryOf n inner q j]!, p)
    let mut expected := Array.replicate (outer * n * inner) 0.0
    for (e, i, p) in kept do
      expected := expected.set! (entryOf n inner (fiberOf n inner e).1 i.toUInt64.toNat) g[p]!
    let got := Buffer.sortAxisBackward (upload dtype g) order outer.toUInt32 k.toUInt32
      inner.toUInt32 n.toUInt32
    expect s!"{label}: pullback of {k}" (← read got) expected

/-- The sorts in every dtype and input, with ties, signed zeros and NaNs among them. -/
def checkSorts : IO Unit := do
  for dtype in dtypes do
    for (label, value) in inputs do
      for descending in [false, true] do
        for (outer, n, inner) in [(1, 1, 1), (3, 5, 2), (1, 1000, 1), (4, 257, 3), (1, 4000, 1)] do
          checkSort dtype label value outer n inner descending
  checkSort .float32 "no entries" (fun _ _ => 0) 2 0 3 false

/-! ## Gathers and scatters -/

/-- The scatters and the gather at the positions `base[i] + rest[j]` against the folds in update
order over the host's entries, twice on the same arrays, which the device then holds. -/
def checkScatter (dtype : DType) (label : String) (value : Nat → Nat → Float) (count : Nat)
    (base rest : Array Nat) : IO Unit := do
  let label := s!"{base.size} by {rest.size} updates of {count}, {label} in {repr dtype}"
  let xs := valuesOf dtype value 5 count
  let vs := valuesOf dtype value 6 (base.size * rest.size)
  let positions := base.flatMap fun b => rest.map (b + ·)
  let fold (step : Float → Float → Float) : Array Float :=
    (positions.zip vs).foldl (init := xs) fun acc (p, v) =>
      if p < acc.size then acc.modify p (step · v) else acc
  let (x, v) := (upload dtype xs, upload dtype vs)
  let entries := count.toUInt32
  for _ in [0, 1] do
    expect s!"gather, {label}" (← read (Buffer.gatherOuter x entries base rest))
      (positions.map fun p => xs.getD p 0)
    expect s!"scatter-add, {label}" (← read (Buffer.scatterAddOuter x v entries base rest))
      (fold fun a b => dtype.round (a + b))
    for largest in [true, false] do
      expect s!"scatter {if largest then "maximum" else "minimum"}, {label}"
        (← read (Buffer.scatterExtremumOuter x v entries base rest largest))
        (fold fun a b => if largest then Context.maximum a b else Context.minimum a b)

/-- The gathers and scatters in every dtype and input: no repeated position, many of them, every
update at one position, offsets whose sums collide, whole rows, positions past the end, and no
updates. -/
def checkScatters : IO Unit := do
  let random (seed n below : Nat) : Array Nat := (Array.range n).map fun i => noise seed i % below
  for dtype in dtypes do
    for (label, value) in inputs do
      let check := checkScatter dtype label value
      check 100 ((Array.range 100).map fun i => (i * 37) % 100) #[0]
      check 50 (random 1 1000 50) #[0]
      check 3 (Array.replicate 500 1) #[0]
      check 64 (random 2 300 16) #[0, 1, 5, 16, 17, 0]
      check 120 ((random 3 90 15).map (· * 8)) (Array.range 8)
      check 40 (random 4 500 90) #[0, 3]
      check 10 #[] #[0]
      check 2000 (random 5 6000 2000) #[0]

/-- The checks of the ordered kernels, without and with deterministic algorithms, which do not
change their order. -/
def run : IO Unit := do
  let previous ← getDeterministic
  try
    for deterministic in [false, true] do
      setDeterministic deterministic
      timed "ordered scatters" checkScatters
    timed "ordered scans" checkScans
    timed "generated scans" do
      checkGeneratedScans Float32
      checkGeneratedScans Float
      checkGeneratedScans FloatLib.Floats.Native.Half
      checkGeneratedScans FloatLib.Floats.Native.BFloat16
    timed "ordered grid sums" checkGrids
    timed "sums in every order" checkOrders
    timed "ordered sorts" checkSorts
  finally setDeterministic previous
  IO.println "  ordered kernels: scans, sums in every order but the left fold, sorts with their \
    pullbacks, gathers and scatters have the bits of their CPU rules in binary32, binary64, \
    binary16 and bfloat16: ok"

end Order
end CUDA
end TorchLeanTest
