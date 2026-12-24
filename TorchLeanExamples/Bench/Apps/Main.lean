/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Apps.Programs
public import TorchLeanExamples.Bench.Step.Synthetic
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Lifecycle
public import TorchLean.NN.Session.Selection
public import TorchLean.Tensor.Factorization
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.LibTorch.Replay

/-!
# Timing the programs of `bench_apps`

`bench_apps --workload W --size S --device D` runs one case of the programs of
`TorchLeanExamples.Bench.Apps.Programs` at binary32 (Lean's `Float32` on the CPU, binary32
buffers on CUDA) on an eager session of the device without gradients:

* `--precision binary64` runs Lean's `Float` and binary64 buffers instead; the outputs are still
  written as binary32 words, rounded once;
* the inputs are built on the host from `Synthetic.uniform`, the SplitMix64 stream that
  `scripts/bench/apps.py` computes too, so every framework reads the same values, and recorded
  with `Session.input (resident := true)` before the clock starts;
* `--warmup` untimed runs (default 1), then up to `--reps` timed runs (default 5), each from
  `IO.monoNanosNow` before the program to `IO.monoNanosNow` after it, on CUDA after
  `LibTorch.synchronize`; the runs stop early once `--budget` seconds (default 60) of timed runs
  have passed. The tape is reset (`Session.resetTape`) and the inputs recorded again before every
  run, outside the clock;
* on CUDA each run is a region of `LibTorch.Replay`, as a trainer's steps are by default
  (`Session.Config.replay`): the first records, the later ones launch the captured graphs, and a
  run whose guards did not come out as recorded runs again eagerly; `--no-replay` runs every run
  eagerly (`--replay`, the default, is accepted too);
* the outputs of the last run are written to `--out DIR` as little-endian binary32 words, one file
  per output (`W-S-D[-replay][-binary64]-K.f32`).

The record is one JSON line on standard output. The sizes of each workload (`small`, `medium`,
`large` and `huge`) are those of `scripts/bench/apps.py`. `solve` (`Tensor.solveRidge`, the Cholesky
solve of `(K + γ I) x = b`) runs on the host tensor type: it has no registered operator, so no
session runs it, and on CUDA the record says so.
-/

@[expose] public section

open TorchLean

namespace TorchLeanExamples.Bench.Apps

open TorchLeanExamples.Bench.Step

/-- How one case runs. -/
structure Run where
  workload : String := "gemm"
  size : String := "small"
  device : Backend.Device := Backend.Device.cpu
  replay : Bool := true
  warmup : Nat := 1
  reps : Nat := 5
  budget : Float := 60
  out? : Option System.FilePath := none
  /-- `binary32` (Lean's `Float32`) or `binary64` (Lean's `Float`). -/
  binary64 : Bool := false

/-- The scalar of a run with its conversions from the binary64 inputs and to the binary32 words of
the outputs. -/
structure Scalar (α : Type) where
  /-- A binary64 value rounded to the scalar. -/
  encode : Float → α
  /-- A scalar rounded to binary32. -/
  decode : α → Float32

/-- Lean's `Float32`. -/
def binary32 : Scalar Float32 := ⟨Float.toFloat32, id⟩

/-- Lean's `Float`. -/
def binary64 : Scalar Float := ⟨id, Float.toFloat32⟩

/-- The sizes of a workload, as `scripts/bench/apps.py` lists them. -/
def sizes (workload size : String) : Option (List Nat) := do
  let all : List (List Nat) ← match workload with
    | "heat" => some [[256], [1024], [2048], [8192]]
    | "nbody" => some [[256], [1024], [4096], [16384]]
    | "gemm" => some [[256], [1024], [4096], [16384]]
    | "bmm" => some [[256, 32], [64, 128], [16, 512], [64, 2048]]
    | "solve" => some [[64], [256], [1024], [8192]]
    | "scan" => some [[100000], [1000000], [10000000], [100000000]]
    | "sort" => some [[100000], [1000000], [10000000], [100000000]]
    | "pagerank" => some [[10000], [100000], [1000000], [10000000]]
    | "blur" => some [[256], [1024], [2048], [8192]]
    | "montecarlo" => some [[100000], [1000000], [10000000], [1000000000]]
    | "fft" => some [[256, 256], [64, 4096], [16, 65536], [64, 1048576]]
    | _ => none
  all[← ["small", "medium", "large", "huge"].idxOf? size]?

/-- The tensor of shape `s` whose flat entry `i` is `f i`, rounded once to the scalar. -/
def tensorOf {α : Type} [Storage α] (sc : Scalar α) (s : Shape) (f : Nat → Float) : Tensor α s :=
  Tensor.ofArray ((Array.range (Shape.size s)).map fun i => sc.encode (f i)) (by simp)

/-- Stream `k` of `Synthetic.uniform` as a tensor of shape `s`. -/
def uniformOf {α : Type} [Storage α] (sc : Scalar α) (s : Shape) (k : Nat) (lo : Float := 0)
    (width : Float := 1) : Tensor α s :=
  tensorOf sc s fun i => lo + width * Synthetic.uniform k i

/-- The `7` random targets of each node after its successor: node `i` has the edges `i → i + 1`
(mod `n`) and `i → draw(10, 7 i + j) mod n` for `j < 7`, eight in all, in that order. -/
def graphOf (n : Nat) (hn : 0 < n) : nn.Graph n :=
  nn.Graph.ofEdges n <| (Array.range n).flatMap fun i =>
    #[(⟨i % n, Nat.mod_lt _ hn⟩, ⟨(i + 1) % n, Nat.mod_lt _ hn⟩)] ++
      (Array.range 7).map fun j =>
        (⟨i % n, Nat.mod_lt _ hn⟩, ⟨Synthetic.draw 10 (7 * i + j) % n, Nat.mod_lt _ hn⟩)

/-- The `k × k` Gaussian kernel of standard deviation `1`, normalized to sum one, for each of `c`
channels: `[c, 1, k, k]`. -/
def gaussian {α : Type} [Storage α] (sc : Scalar α) (c k : Nat) : Tensor α [c, 1, k, k] :=
  let r := (k / 2).toFloat
  let g (i : Nat) : Float := Float.exp (-((i.toFloat - r) ^ 2) / 2)
  let total := ((List.range k).map g).sum ^ 2
  tensorOf sc [c, 1, k, k] fun i => g (i % (k * k) / k) * g (i % k) / total

/-- Little-endian binary32 words of `xs`. -/
def bytesOf (xs : Array Float32) : ByteArray :=
  xs.foldl (init := ByteArray.emptyWithCapacity (4 * xs.size)) fun out x =>
    let w : UInt32 := x.toBits
    ((out.push w.toUInt8).push (w >>> 8).toUInt8 |>.push (w >>> 16).toUInt8).push
      (w >>> 24).toUInt8

/-- The JSON array of the naturals `xs`. -/
def jsonNats (xs : Array Nat) : String :=
  "[" ++ ",".intercalate (xs.toList.map toString) ++ "]"

/-- The name of the run: `W-S-D` and `-replay` with replays. -/
def Run.label (run : Run) : String :=
  s!"{run.workload}-{run.size}-{run.device.cliName}" ++ (if run.replay then "-replay" else "") ++
    if run.binary64 then "-binary64" else ""

/-- Print the record of a case: the untimed and timed runs in nanoseconds, the output files and
the replay's counts. -/
def report (run : Run) (warm timed : Array Nat) (outs : List String) (note : String := "") :
    IO Unit :=
  IO.println <| "{" ++ s!"\"workload\":\"{run.workload}\",\"size\":\"{run.size}\"," ++
    s!"\"device\":\"{run.device.cliName}\",\"replay\":{run.replay},\"binary64\":{run.binary64}," ++
    s!"\"warmup_ns\":{jsonNats warm},\"times_ns\":{jsonNats timed}," ++
    "\"outputs\":[" ++ ",".intercalate (outs.map fun o => s!"\"{o}\"") ++ "]," ++
    s!"\"note\":\"{note}\"" ++ "}"

/-- Write the outputs of the host tensors `ys`, one file each, and return their paths. -/
def writeOutputs (run : Run) (ys : List (Array Float32)) : IO (List String) := do
  let some dir := run.out? | return []
  IO.FS.createDirAll dir
  let mut paths := []
  for (y, k) in ys.zip (List.range ys.length) do
    let path := dir / s!"{run.label}-{k}.f32"
    IO.FS.writeBinFile path (bytesOf y)
    paths := paths ++ [path.toString]
  return paths

/-- Time `program` on a session of the run's device: `inputs` records the inputs before every run
(outside the clock), `program` is the timed part, and the outputs of the last run are read back and
written. -/
def timeSession {α : Type} [Storage α] [Context α] [TensorTransfer α] {β : Type} (sc : Scalar α)
    (run : Run) (inputs : SessionM α β) (program : β → SessionM α (List (SomeTensorRef α))) :
    IO Unit := do
  let session ← Session.create (α := α) { backend := Backend.Selection.maintained run.device }
    (gradEnabled := false)
  let cuda := run.device == Backend.Device.cuda
  let replay? ← if run.replay && cuda then some <$> LibTorch.Replay.new else pure none
  let mut warm := #[]
  let mut timed := #[]
  let mut spent : Float := 0
  let mut last : List (SomeTensorRef α) := []
  let mut redone := 0
  for i in [0:run.warmup + run.reps] do
    session.resetTape
    let xs ← inputs.run session
    let start ← IO.monoNanosNow
    let mut ys ← match replay? with
      | some r => do
          r.begin
          let ys ← (program xs).run session
          if ← r.finish then pure ys
          else do
            redone := redone + 1
            session.resetTape
            (program (← inputs.run session)).run session
      | none => (program xs).run session
    if cuda then LibTorch.synchronize
    let stop ← IO.monoNanosNow
    last := ys
    if i < run.warmup then warm := warm.push (stop - start)
    else
      timed := timed.push (stop - start)
      spent := spent + (stop - start).toFloat / 1e9
      if spent > run.budget then break
  let values ← last.mapM fun ⟨_, y⟩ => do
    pure ((Tensor.toArray (← session.getValue y)).map sc.decode)
  let paths ← writeOutputs run values
  let note ← match replay? with
    | some r => do
        let st ← r.stats
        pure s!"replays={st.replays} captures={st.captures} divergences={st.divergences} \
          calls={st.calls} redone={redone} reason={st.reason.replace "\"" "'"}"
    | none => pure ""
  report run warm timed paths note

/-- One case of a workload whose program runs on a session. -/
def sessionCase {α : Type} [Storage α] [Context α] [TensorTransfer α] (sc : Scalar α) (run : Run)
    (ps : List Nat) : IO Unit := do
  let input {s : Shape} (x : Tensor α s) : SessionM α (TensorRef α s) := fun session =>
    session.input x (resident := true)
  let timeSession {β : Type} := timeSession (β := β) sc run
  match run.workload, ps with
  | "heat", [n] =>
      let u := uniformOf sc [n, n] 0
      timeSession (input u) fun u => do
        pure [⟨_, ← heatSteps (m := SessionM α) (α := α) 10 (sc.encode 0.2) u⟩]
  | "nbody", [n] =>
      let x := uniformOf sc [n, 3] 1 (-1) 2
      let v := tensorOf sc [n, 3] fun _ => 0
      let mass := tensorOf sc [n] fun i => (0.5 + Synthetic.uniform 3 i) / n.toFloat
      timeSession (do pure (← input x, ← input v, ← input mass)) fun (x, v, mass) => do
        let (x, v) ← nbodyStep (m := SessionM α) (α := α) (sc.encode 0.01) (sc.encode 0.01) x v
          mass
        pure [⟨_, x⟩, ⟨_, v⟩]
  | "gemm", [n] =>
      let a := uniformOf sc [n, n] 4 (-0.5)
      let b := uniformOf sc [n, n] 5 (-0.5)
      timeSession (do pure (← input a, ← input b)) fun (a, b) => do
        pure [⟨_, ← gemm (m := SessionM α) (α := α) a b⟩]
  | "bmm", [batch, n] =>
      let a := uniformOf sc [batch, n, n] 4 (-0.5)
      let b := uniformOf sc [batch, n, n] 5 (-0.5)
      timeSession (do pure (← input a, ← input b)) fun (a, b) => do
        pure [⟨_, ← bmm (m := SessionM α) (α := α) a b⟩]
  | "scan", [n] =>
      let x := uniformOf sc [n] 8
      timeSession (input x) fun x => do
        let (total, scan) ← sumAndScan (m := SessionM α) (α := α) x
        pure [⟨_, total⟩, ⟨_, scan⟩]
  | "sort", [n] =>
      if hk : 64 ≤ n then
        let x := uniformOf sc [n] 9
        timeSession (input x) fun x => do
          let (sorted, top) ← sortAndTopk (m := SessionM α) (α := α) 64 hk x
          pure [⟨_, sorted⟩, ⟨_, top⟩]
      else throw <| IO.userError "bench_apps: sort needs at least 64 entries"
  | "pagerank", [n] =>
      if hn : 0 < n then
        let g := graphOf n hn
        let degree := g.edges.foldl (fun d (j, _) => d.modify j.val (· + 1)) (Array.replicate n 0)
        let inverse := tensorOf sc [n, 1] fun i => 1 / (degree.getD i 1).toFloat
        let rank := tensorOf sc [n, 1] fun _ => 1 / n.toFloat
        let teleport := sc.encode (0.15 / n.toFloat)
        timeSession (do pure (← input rank, ← input inverse)) fun (rank, inverse) => do
          pure [⟨_, ← pagerank (m := SessionM α) (α := α) g 5 (sc.encode 0.85) teleport rank
            inverse⟩]
      else throw <| IO.userError "bench_apps: pagerank needs a node"
  | "blur", [n] =>
      let image := uniformOf sc [3, n, n] 11
      let kernel := gaussian sc 3 5
      timeSession (do pure (← input image, ← input kernel)) fun (image, kernel) => do
        pure [⟨_, ← blur (m := SessionM α) (α := α) image kernel⟩]
  | "montecarlo", [n] =>
      timeSession (pure ()) fun () => do
        pure [⟨_, ← monteCarloPi (m := SessionM α) (α := α) n 0⟩]
  | "fft", [batch, n] =>
      if hn : 0 < n then
        let x := uniformOf sc [batch, n] 12 (-0.5)
        timeSession (input x) fun x => do
          pure [⟨_, ← spectrum (m := SessionM α) (α := α) hn x⟩]
      else throw <| IO.userError "bench_apps: fft needs a positive length"
  | w, _ => throw <| IO.userError s!"bench_apps: no workload {w}"

/-- The rep index as an opaque value, so that a pure computation timed in a loop runs each time. -/
@[noinline] def opaqueIndex (i : Nat) : Nat := i

/-- The dense solve on the host tensor type: `Tensor.solveRidge K γ b` with `K` symmetric with
entries in `[-1/2, 1/2)` and `γ = n`, so that `K + γ I` is positive definite. -/
def solveCase {α : Type} [Storage α] [Context α] (sc : Scalar α) (run : Run) (n : Nat) :
    IO Unit := do
  unless run.device == Backend.Device.cpu do
    report run #[] #[] [] "gap: no registered operator for a factorization or solve"
    return
  let entry (i j : Nat) : Float :=
    (Synthetic.uniform 6 (i * n + j) + Synthetic.uniform 6 (j * n + i)) / 2 - 0.5
  let k := tensorOf sc [n, n] fun i => entry (i / n) (i % n)
  let b := uniformOf sc [n] 7
  let gamma := sc.encode n.toFloat
  let mut warm := #[]
  let mut timed := #[]
  let mut spent : Float := 0
  let mut last := #[]
  for i in [0:run.warmup + run.reps] do
    let start ← IO.monoNanosNow
    let x := Tensor.solveRidge k (if opaqueIndex i == n * n + 1 then 0 else gamma) b
    let values := x.toArray.map sc.decode
    let stop ← IO.monoNanosNow
    last := values
    if i < run.warmup then warm := warm.push (stop - start)
    else
      timed := timed.push (stop - start)
      spent := spent + (stop - start).toFloat / 1e9
      if spent > run.budget then break
  report run warm timed (← writeOutputs run [last])

/-- Read the flags of the module docstring. -/
def parse : List String → Run → Except String Run
  | [], run => pure run
  | "--workload" :: w :: rest, run => parse rest { run with workload := w }
  | "--size" :: s :: rest, run => parse rest { run with size := s }
  | "--device" :: d :: rest, run => do
      parse rest { run with device := ← Backend.Device.parseSelector d }
  | "--replay" :: rest, run => parse rest { run with replay := true }
  | "--no-replay" :: rest, run => parse rest { run with replay := false }
  | "--warmup" :: n :: rest, run => do
      parse rest { run with warmup := ← (n.toNat?).elim (throw s!"--warmup {n}") pure }
  | "--reps" :: n :: rest, run => do
      parse rest { run with reps := ← (n.toNat?).elim (throw s!"--reps {n}") pure }
  | "--budget" :: n :: rest, run => do
      parse rest { run with budget := ← (n.toNat?).elim (throw s!"--budget {n}") (pure ·.toFloat) }
  | "--out" :: dir :: rest, run => parse rest { run with out? := some dir }
  | "--precision" :: "binary32" :: rest, run => parse rest { run with binary64 := false }
  | "--precision" :: "binary64" :: rest, run => parse rest { run with binary64 := true }
  | flag :: _, _ => throw s!"bench_apps: unknown flag {flag}"

/-- `bench_apps`: run one case and print its record. -/
def main (args : List String) : IO UInt32 := do
  let run ← IO.ofExcept ((parse args {}).mapError IO.userError)
  let some ps := sizes run.workload run.size
    | throw <| IO.userError s!"bench_apps: no size {run.size} of {run.workload}"
  match run.workload == "solve", run.binary64 with
  | true, false => solveCase binary32 run (ps.headD 1)
  | true, true => solveCase binary64 run (ps.headD 1)
  | false, false => sessionCase binary32 run ps
  | false, true => sessionCase binary64 run ps
  return 0

end TorchLeanExamples.Bench.Apps
