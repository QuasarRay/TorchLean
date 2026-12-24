/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.CUDA.Graph
public import TorchLeanTest.Harness.Process
public import TorchLeanExamples.Interop.Safetensors
public import TorchLean.NN.Kernel.Tensor
public import TorchLeanTest.Harness.Runtime

/-!
# LibTorch's devices in one process

A CUDA build runs every check here on a CUDA device and on LibTorch's CPU (`runtimes`), and a build
for the CPU alone on the CPU.

* `checkAlternating`: a session of each backend, trained step by step in turn, ends with the
  parameters each has when it is trained alone, whichever device the calling thread has selected,
  and a kernel run on the CPU between the steps changes neither. The values each session makes are
  on its own device.
* `checkGraph`: the graph runner runs on the device of its inputs, its constants beside them.
* `checkMath`: the functions of the device's math library, of binary32 and binary64 tensors of 1 to
  67 entries, give the word of a tensor of one entry at every position, and `sinh` and `cosh` stay
  finite and within the bounds of the op table just below their overflow thresholds, where `exp`
  overflows.
* `checkSixteenBits`: average pools over two and three axes, real transforms and the backward passes
  of the pools give at binary16 and bfloat16 the binary32 result rounded once.
* `checkCache`: a process whose kernel cache holds machine code that the driver or the dynamic
  loader refuses compiles the kernel again and replaces the file.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Devices
open TorchLean TorchLean.LibTorch
open TorchLeanTest.Harness (expect)
open TorchLeanExamples.Interop.Safetensors (fnv1a)

/-- The runtimes of the checks, by whether they are LibTorch's CPU (`LibTorch.withRuntime`). -/
def runtimes : IO (Array Bool) := do
  pure (if (← Harness.Runtime.device) == .libTorch then #[true] else #[false, true])

/-- The name of a runtime in a message. -/
def named (host : Bool) : String := if host then "the CPU" else "CUDA"

/-- The device selections of the calling thread that the sessions of `checkAlternating` run under:
none, and one of each runtime. -/
def selections (runtimes : Array Bool) : Array (String × (IO Unit → IO Unit)) :=
  #[("no selection", id)] ++ runtimes.map fun host =>
    (s!"{named host} selected", LibTorch.withRuntime host)

/-- Whether every value on the session's tape is on the CPU, or none is. -/
def allOn {α : Type} [Storage α] [Context α] [TensorTransfer α] (session : Session α)
    (host : Bool) : IO Bool := do
  pure <| (← session.cudaTape).nodes.all fun node =>
    (node.value.buffer.device == LibTorch.host) == host

/-- A session of each backend, used in turn, against each used alone. -/
def checkAlternating : IO Unit := do
  let runtimes ← runtimes
  let backend (host : Bool) : Backend.Device := if host then .libTorch else .cuda
  -- A new session's step on batch `b` and the read of its parameters.
  let opened (host : Bool) : IO ((Nat → IO Unit) × IO (Array UInt64)) := do
    let session ← (Trainer.create Steps.mlp
      { backend := .maintained (backend host), seed := 3
        optimizer := optim.adam { lr := 0.01 } }).open
    pure (fun b => session.step (batch := true) (Steps.batch b), do pure (← session.state).bits)
  let alone ← runtimes.mapM fun host => do
    let (step, bits) ← opened host
    for b in [0, 1, 2] do step b
    bits
  for (selection, select) in selections runtimes do
    select do
      let selected ← LibTorch.currentDevice
      let sessions ← runtimes.mapM opened
      let tapes ← runtimes.mapM fun host =>
        Session.create (α := Float32) { backend := .maintained (backend host) }
      let x : Tensor Float32 [3] := Tensor.ofFn fun i => i.val.toFloat32 + 1
      for b in [0, 1, 2] do
        for (step, _) in sessions do step b
        let y ← Function.run (fun a : Float32 => a * a) x (device := .libTorch)
        expect s!"{selection}: a kernel on the CPU" (y.toArray == #[1, 4, 9])
        for (session, host) in tapes.zip runtimes do
          let a ← session.input x
          let c ← Ops.const (m := SessionM Float32) (α := Float32) x |>.run session
          let (s, ()) ← session.apply "add" (.add (s := [3])) (a, c, ())
          expect s!"{selection}: a sum on {named host}"
            ((← session.getValue s).toArray == #[2, 4, 6])
          expect s!"{selection}: a session of {named host} has a value elsewhere"
            (← allOn session host)
      for (((_, bits), expected), host) in (sessions.zip alone).zip runtimes do
        expect s!"{selection}: a session on {named host} beside another ends elsewhere than alone"
          ((← bits) == expected)
      expect s!"{selection}: the sessions changed the thread's device"
        ((← LibTorch.currentDevice) == selected)

/-- The layer normalization of `Graph.layerNormForm` on inputs of each runtime, run with none of
them selected. -/
def checkGraph : IO Unit := do
  let ones : Tensor Float32 [3, 4] := Tensor.full _ 1
  let (g, payload) := Graph.layerNormForm ones ones 1e-5
  for host in ← runtimes do
    let x ← LibTorch.withRuntime host (Graph.buffer [2, 3, 4] (Graph.iota 24))
    let values ← g.runBuffers payload #[Graph.valueOf x.shape x.buffer]
    for j in [0, 1, 2, 4] do
      expect s!"the graph runner on inputs of {named host}: node {j} is elsewhere"
        ((← Graph.bufferAt values j 0).device == x.buffer.device)

/-- The functions of the device's math library, each with its name in the op table. -/
def functions : List (String × (Buffer → Buffer)) :=
  [ ("exp", Buffer.exp), ("expm1", Buffer.expm1), ("log", Buffer.log), ("log1p", Buffer.log1p)
  , ("sin", Buffer.sin), ("cos", Buffer.cos), ("sinh", Buffer.sinh), ("cosh", Buffer.cosh)
  , ("tanh", Buffer.tanh), ("erf", Buffer.erf), ("pow", fun x => Buffer.pow x x) ]

/-- The words from `x` to `y`, both of one sign. -/
def wordsBetween (dtype : DType) (x y : Float) : Nat :=
  let word (x : Float) : Nat :=
    if dtype == .float32 then x.toFloat32.toBits.toNat else x.toBits.toNat
  max (word x) (word y) - min (word x) (word y)

/-- Position and length do not change a function's words, and `sinh` and `cosh` near overflow. -/
def checkMath (host : Bool) : IO Unit := LibTorch.withRuntime host do
  -- `exp` overflows above the first number, `sinh` and `cosh` above the second.
  for (dtype, precision, low, high) in
      [(DType.float32, Op.Ulps.Precision.binary32, 88.7229, 89.4159),
        (.float64, .binary64, 709.7828, 710.4758)] do
    let near := (Array.range 8).map fun i => low + (high - low) * i.toFloat / 7
    let points := near ++ near.map (- ·) ++ #[0.5, -0.5, 1.25, 3, 1e-3]
    for (name, f) in functions do
      let words (xs : Array Float) : IO (Array Float) := do
        pure (← (f (← Buffer.ofFloatArrayIO ⟨xs⟩ dtype)).toFloatArrayIO).data
      for x in points do
        let alone := (← words #[x])[0]!
        for n in [2, 7, 8, 9, 16, 31, 67] do
          for y in ← words (Array.replicate n x) do
            expect s!"{name} at {x} in {n} entries of {repr dtype} on {named host}"
              (y.toBits == alone.toBits || y.isNaN && alone.isNaN)
      let reference? : Option (Float → Float) :=
        if name == "sinh" then some Float.sinh else if name == "cosh" then some Float.cosh
        else none
      if let some reference := reference? then
        let some u := Op.Ulps.find? name | throw <| IO.userError s!"no accuracy entry of {name}"
        let bound (backend : Op.Ulps.Backend) : Nat := (u.window? backend precision).getD 0
        -- The reference is the C library's binary64 function, rounded: one more word.
        let words' := bound .native + bound (if host then .libTorch else .cuda) + 1
        for x in near ++ near.map (- ·) do
          let y := (← words #[x])[0]!
          let e := dtype.round (reference (dtype.round x))
          expect s!"{name} at {x} of {repr dtype} on {named host}: {y}, not {e}"
            (y.isFinite && wordsBetween dtype y e ≤ words')

/-- An operation of a 16-bit dtype against its binary32 result rounded once. -/
def checkSixteenBits (host : Bool) : IO Unit := LibTorch.withRuntime host do
  let xs := (Array.range 128).map fun i => ((i * 37 % 101).toFloat - 50) / 16
  let plane (axes : Nat) (n : Nat) : Array Nat := Array.replicate axes n
  let pool (axes : Nat) (x : Buffer) : Buffer :=
    Buffer.avgPool x (plane axes 4) (plane axes 2) (plane axes 2) (plane axes 0) (plane axes 0)
      (plane axes 1) 0 2
  let poolBackward (axes : Nat) (x : Buffer) : Buffer :=
    Buffer.avgPoolBackward x (plane axes 4) (plane axes 2) (plane axes 2) (plane axes 0)
      (plane axes 0) (plane axes 1) 0 2
  let operations : List (String × Nat × (Buffer → Buffer)) :=
    [ ("average pool over two axes", 32, pool 2), ("average pool over three axes", 128, pool 3)
    , ("backward pass of an average pool over two axes", 8, poolBackward 2)
    , ("backward pass of an average pool over three axes", 16, poolBackward 3) ] ++
    [8, 12, 15].flatMap fun n =>
      [ (s!"real transform of length {n}", 2 * n, (Buffer.rfftPacked · 2 n.toUInt32))
      , (s!"inverse transform of length {n}", (n / 2 + 1) * 4,
          (Buffer.irfftPacked · 2 n.toUInt32)) ]
  for dtype in [DType.float16, .bfloat16] do
    for (name, size, f) in operations do
      let x ← Buffer.ofFloatArrayIO ⟨xs.extract 0 size⟩ dtype
      let y := f x
      let expected := Buffer.cast (f (Buffer.cast x .float32)) dtype
      expect s!"{name} of {repr dtype} on {named host}"
        (y.dtype == dtype && (← y.toBytesIO) == (← expected.toBytesIO))
  -- Binary64 words above the midpoint of 1 and its successor by less than binary32 holds: read in
  -- 16 bits they round up, where a rounding through binary32 would give 1.
  for (dtype, digits, next) in [(DType.float16, 11, 0x3c01), (.bfloat16, 8, 0x3f81)] do
    let x ← Buffer.ofFloatArrayIO ⟨#[1 + Float.scaleB 1 (-digits) + Float.scaleB 1 (-40)]⟩ .float64
    let words ← x.toBytesIO dtype
    expect s!"a binary64 buffer read in {repr dtype} on {named host}"
      (words.data == #[UInt8.ofNat (next % 256), UInt8.ofNat (next / 256)])

/-- A file of the kernel cache with other machine code, of the same length and with its own hash,
the FNV-1a hash the bridge records. -/
def spoiled (file : ByteArray) : ByteArray :=
  let head := "torchlean kernel cache 1\n".utf8ByteSize
  let key := head + 8 + TorchLean.Bytes.wordFromLE file head 8
  let image := ByteArray.mk (Array.replicate (file.size - key - 16) 0x5a)
  TorchLean.Bytes.pushWordLE (file.extract 0 (key + 8)) 8 (fnv1a image).toNat ++ image

/-- The launch of the processes of `checkCache`: a square root on the runtime named `runtime`. -/
def probe (runtime : String) : IO Unit := LibTorch.withRuntime (runtime == named true) do
  let y ← (Buffer.sqrt (← Buffer.ofFloatArrayIO ⟨#[4]⟩) .unclamped).toFloatArrayIO
  expect s!"the square root of 4 is {y}" (y.data == #[2])

/-- The variable that makes a process run `probe` on the runtime it names. -/
def probeVariable : String := "TORCHLEAN_CACHE_PROBE"

/-- Two processes over one kernel cache, its files spoiled between them. The second compiles again
and clears the cache of partial files and of what is past 1 GiB, which must leave the user's own
files in the directory, old and large. -/
def checkCache (host : Bool) : IO Unit := do
  let directory ← IO.FS.createTempDir
  try
    let launch : IO Unit := discard <|
      Harness.Process.runChecked s!"the kernel cache on {named host}" "/proc/self/exe" #[]
        #[(probeVariable, some (named host)), ("TORCHLEAN_KERNEL_CACHE", some directory.toString)]
    launch
    let files := (← directory.readDir).map (·.path)
    expect s!"the kernel cache of {named host} is empty" !files.isEmpty
    for file in files do IO.FS.writeBinFile file (spoiled (← IO.FS.readBinFile file))
    let before ← files.mapM IO.FS.readBinFile
    let users := #["weights.bin", "notes.tmp", "0123456789abcdef0.bin", "0123456789abcdef.bin.tmp"]
    let paths := users.map fun (name : String) => (directory / name).toString
    discard <| Harness.Process.runChecked "large files" "truncate" (#["-s", "1G"] ++ paths)
    discard <| Harness.Process.runChecked "old files" "touch" (#["-t", "200001010000"] ++ paths)
    launch
    for path in paths do
      expect s!"the kernel cache of {named host} removed the user's file {path}"
        (← System.FilePath.pathExists ⟨path⟩)
    expect s!"the kernel cache of {named host} keeps refused machine code"
      ((← files.mapM IO.FS.readBinFile).zip before |>.all fun (now, old) => now != old)
  finally IO.FS.removeDirAll directory

/-- Run every check of this module. -/
def run : IO Unit := do
  let runtimes ← runtimes
  checkAlternating
  checkGraph
  for host in runtimes do
    checkMath host
    checkSixteenBits host
    checkCache host
  IO.println s!"  sessions, graphs, math functions, 16-bit pools and transforms and the cache on \
    {" and ".intercalate (runtimes.map named).toList}: ok"

end TorchLeanTest.CUDA.Devices
