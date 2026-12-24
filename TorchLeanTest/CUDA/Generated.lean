/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Admission
public import TorchLean.NN.IR.Pointwise
public import TorchLean.NN.LibTorch.Generated
public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Lifecycle
public import TorchLeanTest.Harness
public import TorchLeanTest.CUDA.Pointwise
public import TorchLeanTest.CUDA.Families
public import TorchLeanTest.Harness.Runtime

/-!
# The admission of native kernels and the pointwise operators without a CUDA entry

`LibTorch.OpKernel.generated` runs a pointwise operator on CUDA with kernels that
`Kernel.Program.of` makes from the operator's scalar rule. `TorchLeanTest.CUDA.Parity` compares
every generated entry with the CPU session, on a session that refuses the LibTorch capsule where
there is one, and checks that a session refusing every capsule of an operator fails to select and
names each refusal. This file checks the rest:

`checkAdmission` checks `Backend.Admission`:

* neither recorded run (the MI355X run of HIP 7.2 and the A100 run of CUDA 13.0, both with torch
  2.13.0) rejects a LibTorch capsule;
* an unrecorded HIP release inherits the rejections of the recorded HIP runs;
* the linked backend uses the rejections of its own recorded run or, if it has none, those of its
  runtime's recorded runs (`Backend.Admission.current`), so these checks also run on a backend
  whose run is not yet recorded;
* a CUDA session given a rejection of cross-entropy's capsule does not select it, and the error
  names the check.

`run.checkCount` checks that a kernel at a shape of `2 ^ 64 + 1` elements is rejected on an input
of one element: the element count is one modulo `2 ^ 64`, so a 64-bit launch count would wrap
around and match that input.

`checkCoverage` lists the pointwise operators with a value result (those of `IR.Pointwise.entries`
and the activations and other pointwise operators of the op table), and checks that those with
neither a LibTorch entry nor a generated one are exactly `uncovered`, each listed with the reason
its rule has no generated entry.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Generated
open TorchLean
open TorchLeanTest.Harness (expect refuses)

/-- The name of the LibTorch capsule of an operator, if `LibTorch.OpKernel.ofOp` has one. -/
def libTorchCapsule? : IR.Operator → Option String
  | ⟨_, _, op⟩ => ((LibTorch.OpKernel.ofOp op).bind (·.contract?)).map (·.name)

/-! ## Admission -/

/-- The cross-entropy operator, whose LibTorch capsule the session below rejects. -/
def crossEntropy : Op [.value [2, 3], .value [2, 3]] [.value .scalar] :=
  Op.crossEntropy (s := [2, 3]) ⟨1, by decide⟩ .mean .logits

/-- `Backend.Admission`'s recorded runs, its rule for an unrecorded release, the linked backend's
admission, and a session on this device that rejects cross-entropy's LibTorch capsule. -/
def checkAdmission : IO Unit := do
  let hip := Backend.Admission.refusals "HIP 7.2" "2.13.0"
  expect "cross-entropy's LibTorch capsule is not libtorch.cross_entropy"
    (libTorchCapsule? ⟨_, _, crossEntropy⟩ == some "libtorch.cross_entropy")
  expect s!"HIP 7.2 with torch 2.13.0 refuses {repr hip}"
    hip.isEmpty
  expect "CUDA 13.0 with torch 2.13.0 refuses a capsule"
    (Backend.Admission.refusals "CUDA 13.0" "2.13.0").isEmpty
  expect "an unrecorded HIP release does not take HIP 7.2's refusals"
    (Backend.Admission.refusals "HIP 7.3" "2.14.0" == hip)
  let torch ← LibTorch.version
  for (host, platform) in [(false, ← LibTorch.platform), (true, "CPU")] do
    expect s!"{platform} with torch {torch} is not admitted by its refusals"
      ((← Backend.Admission.current host) == Backend.Admission.refusals platform torch)
  let refusal : Backend.Refusal :=
    { capsule := "libtorch.cross_entropy", reason := "check `numerics` failed" }
  let session ← Session.create (α := Float)
    { backend := .maintained (← Harness.Runtime.device), refused := #[refusal] }
  refuses "cross-entropy with its LibTorch capsule refused" "check `numerics`"
    (session.selectedCapsule crossEntropy)

/-- The reciprocal's kernel at a shape of `2 ^ 64 + 1` elements on an input of one element. -/
def run.checkCount : IO Unit := do
  let x ← LibTorch.Buffer.fullIO 1 2 .float64
  refuses "the reciprocal's kernel at 2 ^ 64 + 1 elements" "element count"
    (IO.ofExcept (LibTorch.Generated.reciprocal.run [2 ^ 64 + 1] "reciprocal" #[x]))

/-! ## Coverage -/

/-- The pointwise operators of the op table outside `IR.Pointwise.entries` at the shape `s`: the
activations and the others whose operands and result have one shape. -/
def others (s : Shape) : List IR.Operator :=
  [ ⟨_, _, Op.relu (s := s)⟩, ⟨_, _, Op.sigmoid (s := s)⟩, ⟨_, _, Op.tanh (s := s)⟩,
    ⟨_, _, Op.exp (s := s)⟩, ⟨_, _, Op.abs (s := s)⟩, ⟨_, _, Op.sin (s := s)⟩,
    ⟨_, _, Op.cos (s := s)⟩, ⟨_, _, Op.log (s := s)⟩, ⟨_, _, Op.softplus (s := s)⟩,
    ⟨_, _, Op.softplus (s := s) .linear⟩, ⟨_, _, Op.silu (s := s)⟩,
    ⟨_, _, Op.sqrt (s := s) .unclamped⟩, ⟨_, _, Op.sqrt (s := s) .clampNegative⟩,
    ⟨_, _, Op.sub (s := s)⟩,
    ⟨_, _, Op.reciprocal (s := s)⟩, ⟨_, _, Op.safeLogSoftplus (s := s)⟩,
    ⟨_, _, Op.clamp (s := s)⟩, ⟨_, _, Op.scale (s := s)⟩, ⟨_, _, Op.elu (s := s)⟩,
    ⟨_, _, Op.leakyReLU (s := s)⟩, ⟨_, _, Op.nanToNum (s := s)⟩, ⟨_, _, Op.addcmul (s := s)⟩,
    ⟨_, _, Op.addcdiv (s := s)⟩, ⟨_, _, Op.mulDiv (s := s)⟩, ⟨_, _, Op.safeInv (s := s)⟩,
    ⟨_, _, Op.smoothAbs (s := s)⟩, ⟨_, _, Op.safeDiv (s := s)⟩, ⟨_, _, Op.fma (s := s)⟩,
    ⟨_, _, Op.binaryCrossEntropyWithLogits (s := s)⟩ ]

/-- The pointwise operators at the shape `[2]` with a value result, which a session records: the
registered operators of every entry's fragment at the scalar, and `others`. The comparisons, NaN
tests and logical operators read host tensors into host Booleans and record no node. -/
def operators : List IR.Operator :=
  ((IR.Pointwise.entries.flatMap fun e => ((e.atScalar [2]).getD []).map (·.1)) ++
    others [2]).filter fun ⟨_, outs, _⟩ => outs.any (·.kind == .value)

/-- Why a rule has no generated entry: it calls a transcendental function, which the device's math
library computes otherwise than the CPU. -/
def transcendental : String := "a transcendental function"
/-- Why a rule has no generated entry: it rounds to an integer, which the kernel language does not
express. -/
def rounding : String := "a rounding to an integer"
/-- Why a rule has no generated entry: it rounds a step once that a kernel's rounded operations do
not compute and no buffer operation of the bridge does either, `hypot`'s `√(x² + y²)`. -/
def roundedOnce : String := "a step rounded once"
/-- Why a rule has no generated entry: `copysign` copies the sign bit of a NaN, which the kernel
language's sign test, `false` at a NaN, does not read. -/
def nanSign : String := "the sign bit of a NaN"
/-- Why a rule has no generated entry: the kernel language expresses its NaN and sign tests,
absolute value and square root, and no entry of `LibTorch.OpKernel.generated` computes it. -/
def unwritten : String := "no entry written"

/-- The pointwise operators without a CUDA entry, by tag, each with the reason its rule has no
generated entry. (`erf`, both GELUs and `pow` have LibTorch entries.) -/
def uncovered : List (String × String) :=
  [("div", rounding), ("floor", rounding), ("ceil", rounding),
    ("round", rounding), ("trunc", rounding), ("frac", rounding), ("exp2", transcendental),
    ("expm1", transcendental), ("log2", transcendental), ("log10", transcendental),
    ("log1p", transcendental), ("tan", transcendental), ("asin", transcendental),
    ("acos", transcendental), ("atan", transcendental), ("asinh", transcendental),
    ("acosh", transcendental), ("atanh", transcendental), ("fmod", rounding),
    ("remainder", rounding), ("atan2", transcendental), ("hypot", roundedOnce),
    ("copysign", nanSign), ("fmax", unwritten), ("fmin", unwritten), ("smoothAbs", unwritten)]

/-- The tags of the operators of `operators` with neither a LibTorch entry nor a generated one. -/
def missing : List String :=
  (operators.filterMap fun ⟨_, _, op⟩ =>
    if (LibTorch.OpKernel.ofOp op).isSome || (LibTorch.OpKernel.generated op).isSome then none
    else some op.tag).eraseDups

/-- The pointwise operators without a CUDA entry are those of `uncovered`. -/
def checkCoverage : IO Unit := do
  let listed := uncovered.map (·.1)
  expect s!"the pointwise operators without a CUDA entry are {missing}, not those of `uncovered`"
    (missing.length == listed.length && missing.all listed.contains)


/-! ## Kernel families -/

section Families

open LibTorch (Buffer)
open LibTorch.Families
open TorchLeanTest.CUDA.Pointwise (classWords bytesOf isNaNWord)
open TorchLeanTest.CUDA.Families (cpuWords broadcasts broadcastShape)

/-- Binary32 (`single`) or binary64. -/
def dtypeOf (single : Bool) : LibTorch.DType := if single then .float32 else .float64

/-- The outputs of `f` at `p` on the device over the words `inputs`, its planes in order. -/
def deviceWords {π : Type} (f : Family π) (p : π) (single : Bool) (inputs : Array (Array UInt64)) :
    IO (Array UInt64) := do
  let width := if single then 4 else 8
  let buffers ← inputs.mapM fun w => Buffer.ofBytesIO (bytesOf width w) (dtypeOf single)
  let some planes := f.run p buffers
    | throw <| IO.userError s!"{f.name}: the family does not take its inputs"
  let words ← planes.foldlM (fun acc b => do pure (acc ++ (← Harness.CUDA.bufferWords width b)))
    #[]
  for b in buffers ++ planes do discard <| Buffer.releaseIO b
  pure words

/-- The value of a word of binary32 (`single`) or binary64. -/
def wordValue (single : Bool) (w : UInt64) : Float :=
  if single then (Float32.ofBits w.toUInt32).toFloat else Float.ofBits w

/-- Whether the words `a` and `b` agree: equal, both NaNs, or, with `tolerance`, finite numbers
whose difference is at most `tolerance` times the larger magnitude, or `2 ^ -100` of absolute. -/
def wordsAgree (single : Bool) (tolerance : Float) (a b : UInt64) : Bool :=
  let dtype := dtypeOf single
  a == b || (isNaNWord dtype a && isNaNWord dtype b) ||
    (tolerance > 0 &&
      let x := wordValue single a
      let y := wordValue single b
      x.isFinite && y.isFinite &&
        (x - y).abs ≤ tolerance * max x.abs y.abs + Float.ofScientific 1 true 30)

/-- The device's outputs of `f` at `p` agree with the CPU's (`cpuWords`), word for word with
`tolerance` zero, else within it, in binary32 and binary64. -/
def checkFamily {π : Type} (f : Family π) (p : π) (label : String)
    (inputs : Bool → Array (Array UInt64)) (tolerance : Bool → Float := fun _ => 0) : IO Unit := do
  for single in [true, false] do
    let words := inputs single
    let expected ← IO.ofExcept (cpuWords f p single words)
    let got ← deviceWords f p single words
    let tol := tolerance single
    let bad := (Array.range got.size).find? fun i =>
      !wordsAgree single tol got[i]! (expected[i]?.getD 0)
    expect s!"{f.name} at {label} in {if single then "binary32" else "binary64"}: \
      {got.size} words where the CPU has {expected.size}; the first difference at {bad}, \
      {bad.map (got[·]!)} against {bad.map (expected[·]?)}"
      (got.size == expected.size && bad.isNone)

/-- `n` words of binary32 (`single`) or binary64 of every class (`classWords`), from `start`. -/
def mixed (single : Bool) (n start : Nat) : Array UInt64 :=
  let w := classWords (dtypeOf single)
  (Array.range n).map fun i => w[(start + 7 * i) % w.size]!

/-- `n` words of ordinary numbers of moderate size, with signed zeros and ties among them. -/
def moderate (single : Bool) (n start : Nat) : Array UInt64 :=
  let values : Array Float := #[0, -0.0, 1, -1.5, 2.25, 0.5, -3, 3, 7.75, -0.125, 1, 4]
  (Array.range n).map fun i =>
    let v := values[(start + 5 * i) % values.size]!
    if single then v.toFloat32.toBits.toUInt64 else v.toBits

/-- The broadcast family against the CPU at the maps of `broadcasts` and the five operations. -/
def checkBroadcast : IO Unit := do
  for b in broadcasts do
    for op in [0, 1, 2, 3, 4] do
      let p := broadcastShape op b
      checkFamily broadcast p (broadcast.key p) fun single =>
        #[mixed single p.left.1 0, mixed single p.right.1 11]

/-- The geometry of a pool of `channels` planes, its output extents those of the window, floor
mode: `(input + low + high - ((kernel - 1) dilation + 1)) / stride + 1` along each axis. -/
def poolOf (channels : UInt64) (input kernel stride dilation low high : UInt64 × UInt64 × UInt64) :
    PoolShape :=
  let extent := fun (n k s d l h : UInt64) => (n + l + h - ((k - 1) * d + 1)) / s + 1
  { channels, input, kernel, stride, dilation, low
    output := (extent input.1 kernel.1 stride.1 dilation.1 low.1 high.1,
      extent input.2.1 kernel.2.1 stride.2.1 dilation.2.1 low.2.1 high.2.1,
      extent input.2.2 kernel.2.2 stride.2.2 dilation.2.2 low.2.2 high.2.2) }

/-- Pools of one, two and three axes, with and without padding on either side, strides, dilations
and overlapping windows. -/
def poolShapes : List PoolShape :=
  [ poolOf 2 (1, 4, 4) (1, 2, 2) (1, 2, 2) (1, 1, 1) (0, 0, 0) (0, 0, 0),
    poolOf 3 (1, 5, 5) (1, 3, 3) (1, 1, 1) (1, 1, 1) (0, 1, 1) (0, 1, 1),
    poolOf 2 (1, 1, 9) (1, 1, 3) (1, 1, 2) (1, 1, 1) (0, 0, 1) (0, 0, 1),
    poolOf 1 (1, 1, 7) (1, 1, 2) (1, 1, 2) (1, 1, 2) (0, 0, 0) (0, 0, 0),
    poolOf 2 (3, 3, 3) (2, 2, 2) (1, 1, 1) (1, 1, 1) (0, 0, 0) (0, 0, 0) ]

/-- The max pool and its pullback against the CPU, on inputs of every class and on ordinary
numbers with ties and signed zeros, and the pullback from the CPU's selection. -/
def checkPools : IO Unit := do
  for (g, k) in poolShapes.zipIdx do
    let n := (g.channels * g.plane).toNat
    let m := (g.channels * g.outputs).toNat
    for (name, values) in [("classes", mixed), ("ties", moderate)] do
      checkFamily maxPool g s!"pool {k} on {name}" fun single => #[values single n k]
      checkFamily maxPoolBackward g s!"pool {k} pullback on {name}" fun single =>
        match cpuWords maxPool g single #[values single n k] with
        | .ok planes =>
          #[mixed single m 3, planes.extract m (2 * m), planes.extract (2 * m) (3 * m)]
        | .error _ => #[]

/-- A pool's geometry against ATen's composition (`Buffer.maxPool`, `Buffer.maxPoolBackward`):
the family's shape and the padding after each axis, which only the composition reads. -/
def atenPools : List (PoolShape × (UInt64 × UInt64 × UInt64)) :=
  (poolShapes.map fun g => (g, g.low)) ++
    [(poolOf 2 (1, 1, 9) (1, 1, 3) (1, 1, 2) (1, 1, 1) (0, 0, 1) (0, 0, 0), (0, 0, 0)),
     (poolOf 1 (1, 5, 6) (1, 3, 2) (1, 2, 2) (1, 1, 1) (0, 1, 0) (0, 0, 1), (0, 0, 1))]

/-- The max pool family and its pullback against ATen's composition, word for word, at symmetric
and asymmetric padding, in binary32 and binary64. -/
def checkPoolsAgainstATen : IO Unit := do
  for ((g, high), k) in atenPools.zipIdx do
    let arr := fun (t : UInt64 × UInt64 × UInt64) => #[t.1.toNat, t.2.1.toNat, t.2.2.toNat]
    for single in [true, false] do
      let width := if single then 4 else 8
      let dtype := dtypeOf single
      for (name, values) in [("classes", mixed), ("ties", moderate)] do
        let label := s!"pool {k} on {name} in {if single then "binary32" else "binary64"}"
        let x ← Buffer.ofBytesIO (bytesOf width (values single (g.channels * g.plane).toNat k))
          dtype
        let (value, selection) := Buffer.maxPool x (arr g.input) (arr g.kernel) (arr g.stride)
          (arr g.low) (arr high) (arr g.dilation) 0 g.channels.toUInt32 true
        let some (fValue, fHigh, fLow) := maxPool? x g
          | throw <| IO.userError s!"{label}: the max pool family does not run"
        let a ← Harness.CUDA.bufferWords width value
        let b ← Harness.CUDA.bufferWords width fValue
        let bad := (Array.range a.size).find? fun i => !wordsAgree single 0 a[i]! (b[i]?.getD 0)
        expect s!"{label}: the family's {b.size} values are not ATen's {a.size}: at {bad}, \
          {bad.map (a[·]!)} against {bad.map (b[·]?)}"
          (a.size == b.size && bad.isNone)
        let dy ← Buffer.ofBytesIO (bytesOf width (moderate single a.size 3)) dtype
        let dx := Buffer.maxPoolBackward x selection dy (arr g.input) (arr g.kernel) (arr g.stride)
          (arr g.low) (arr high) (arr g.dilation) 0 g.channels.toUInt32
        let some fDx := maxPoolBackward? dy fHigh fLow g
          | throw <| IO.userError s!"{label}: the max pool pullback family does not run"
        let c ← Harness.CUDA.bufferWords width dx
        let d ← Harness.CUDA.bufferWords width fDx
        let badDx := (Array.range c.size).find? fun i => !wordsAgree single 0 c[i]! (d[i]?.getD 0)
        expect s!"{label}: the family's pullback of {d.size} entries is not ATen's {c.size}: at \
          {badDx}, {badDx.map (c[·]!)} against {badDx.map (d[·]?)}"
          (c.size == d.size && badDx.isNone)
        for buffer in [x, value, selection, fValue, fHigh, fLow, dy, dx, fDx] do
          discard <| Buffer.releaseIO buffer

/-- Rows of moderate numbers, of every class, and of one column. -/
def rowShapes : List RowShape :=
  [⟨3, 5, 1⟩, ⟨2, 4, 3⟩, ⟨4, 1, 1⟩, ⟨1, 7, 2⟩]

/-- The tolerance of the row families, whose exponentials and logarithms the device's math library
computes: `2 ^ -18` in binary32 and `2 ^ -46` in binary64. -/
def rowTolerance (single : Bool) : Float :=
  if single then Float.ofScientific 38147 true 10 else Float.ofScientific 142 true 16

/-- The log-softmax and cross-entropy families against the CPU, which computes the same programs
with its own exponentials and logarithms. -/
def checkRows : IO Unit := do
  for (r, k) in rowShapes.zipIdx do
    let n := r.entries.toNat
    let f := r.fibers.toNat
    for (name, values) in [("classes", mixed), ("moderate", moderate)] do
      let label := s!"rows {k} on {name}"
      checkFamily logSoftmaxStats r label (fun single => #[values single n k]) rowTolerance
      checkFamily logSoftmax r label (tolerance := rowTolerance) fun single =>
        match cpuWords logSoftmaxStats r single #[values single n k] with
        | .ok s => #[values single n k, s.extract 0 f, s.extract f (2 * f)]
        | .error _ => #[]
      checkFamily logSoftmaxBackwardStats r label (tolerance := rowTolerance) fun single =>
        #[values single n k, moderate single n 2]
      checkFamily logSoftmaxBackward r label (tolerance := rowTolerance) fun single =>
        match cpuWords logSoftmaxBackwardStats r single #[values single n k, moderate single n 2]
        with
        | .ok s => #[values single n k, moderate single n 2] ++
            (Array.range 4).map fun j => s.extract (j * f) ((j + 1) * f)
        | .error _ => #[]
      checkFamily crossEntropyStats r label (fun single => #[values single n k]) rowTolerance
      checkFamily crossEntropyBackwardStats r label (tolerance := rowTolerance) fun single =>
        match cpuWords crossEntropyStats r single #[values single n k] with
        | .ok s => #[values single n k, moderate single n 5, s.extract 0 f, s.extract f (2 * f)]
        | .error _ => #[]
      for mean in [true, false] do
        let l : LossShape := { rows := r, mean }
        checkFamily LibTorch.Families.crossEntropy l s!"{label}, mean {mean}"
          (tolerance := rowTolerance)
          fun single => match cpuWords crossEntropyStats r single #[values single n k] with
            | .ok s => #[values single n k, moderate single n 5, s.extract 0 f, s.extract f (2 * f)]
            | .error _ => #[]
        checkFamily crossEntropyBackward l s!"{label}, mean {mean}" (tolerance := rowTolerance)
          fun single =>
            let x := values single n k
            let w := moderate single n 5
            match cpuWords crossEntropyStats r single #[x] with
            | .ok s =>
              let stats := #[s.extract 0 f, s.extract f (2 * f)]
              match cpuWords crossEntropyBackwardStats r single (#[x, w] ++ stats) with
              | .ok b => #[x, w] ++ stats ++ ((Array.range 4).map fun j =>
                  b.extract (j * f) ((j + 1) * f)) ++ #[moderate single 1 4]
              | .error _ => #[]
            | .error _ => #[]

/-- The scans and the reductions against the CPU, word for word: the sums and products in the left
fold and in `blocked 3`, from either end, their carries and entries, the cumulative product's
pullback, and the block partials and fibers of the reductions, on moderate numbers and on words of
every class, along fibers of 1, 5 and 40 entries. -/
def checkScans : IO Unit := do
  for (rows, k) in ([(⟨3, 5, 1⟩, 0), (⟨2, 40, 3⟩, 1), (⟨4, 1, 2⟩, 2)] : List (RowShape × Nat)) do
    let n := rows.entries.toNat
    let shape := #[rows.outer.toNat, rows.cols.toNat, rows.inner.toNat]
    for (name, values) in [("classes", mixed), ("moderate", moderate)] do
      for (op, w, reverse) in [(0, 1, false), (1, 1, false), (0, 3, false), (1, 3, false),
          (0, 1, true)] do
        let p := ScanShape.along shape 1 op w reverse
        let label := s!"scans {k} on {name}, {p.key}"
        checkFamily scanCarries p label fun single => #[values single n k]
        checkFamily scanEntries p label fun single =>
          match cpuWords scanCarries p single #[values single n k] with
          | .ok c => #[values single n k, c]
          | .error _ => #[]
        unless reverse do
          checkFamily reducePartials p label fun single => #[values single n k]
          checkFamily reduceFibers p label fun single =>
            match cpuWords reducePartials p single #[values single n k] with
            | .ok c => #[c]
            | .error _ => #[]
      checkFamily cumprodBackward rows s!"cumprod backward {k} on {name}" fun single =>
        #[values single n k, moderate single n 3]

/-- The checks of the kernel families. -/
def checkFamilies : IO Unit := do
  checkBroadcast
  checkPools
  checkPoolsAgainstATen
  checkRows
  checkScans
  IO.println "  kernel families: broadcasts, pools, log-softmax and cross-entropy rows, scans and \
    blocked reductions on the device agree with their programs on the CPU, and the pools with \
    ATen's composition: ok"

end Families

/-- The checks of this file. -/
def run : IO Unit := do
  checkCoverage
  checkAdmission
  run.checkCount
  checkFamilies

end TorchLeanTest.CUDA.Generated
