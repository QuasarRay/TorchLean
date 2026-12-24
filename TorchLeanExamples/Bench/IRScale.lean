/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Module
public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.IR.Imported
public import TorchLean.NN.CLI.Command

/-!
# Time and memory of graph evaluation, prediction and import (`bench_ir_scale`)

`bench_ir_scale --model transformer|cnn --depth D --mode lower|eval|predict` builds a stack of `D`
blocks at seed `0`, in binary64 on the CPU, and runs one input through it:

* `transformer`: `D` post-norm encoder layers (`nn.transformerEncoder`) of 128 tokens of width
  128, four heads of width 32 and a feed-forward width of 512;
* `cnn`: `D` blocks of a 3 × 3 convolution of 16 channels with padding one and a ReLU, on a
  `16 × 64 × 64` input.

`lower` only records the model into the verifier IR (`IR.lowerForward`); `eval` also evaluates the
lowered graph (`IR.Graph.eval`); `predict` evaluates the model through a module's no-gradient
evaluator (`nn.Module.forward`). `--mode import --document DOC.json` reads a capture document as a
model (`IR.Imported.ofDocument`), and `--mode replay --document DOC.json` also runs it once under
the checked pure interpreter (`IR.Imported.eval`) on an input of its one data input's shape.

Each run prints one JSON line: the case, the number of graph nodes, the seconds of the measured step
(`IO.monoNanosNow` around it), and the sum and a hash of the binary64 words of the first output, so
two builds can be compared bit for bit. Peak memory is the process's, read from outside
(`/usr/bin/time -v`); `lower` gives the baseline of the other modes.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.IRScale
open TorchLean

/-- Command name used in diagnostics and by the top-level example runner. -/
def exeName : String := "bench_ir_scale"

/-- The transformer stack of `depth` layers. -/
def transformer (depth : Nat) : nn.Builder (nn.Sequential [128, 128] [128, 128]) :=
  nn.transformerEncoder
    { layerCount := depth
      layer := { headCount := 4, headWidth := 32, feedForwardWidth := 512 } }
    (sequenceLength := 128) (modelWidth := 128)

/-- One convolution block: a 3 × 3 convolution of 16 channels with padding one, then a ReLU. -/
def cnnBlock : nn.Builder (nn.Sequential [16, 64, 64] [16, 64, 64]) := do
  let conv ← nn.conv (inChannels := 16) (spatial := [64, 64])
    { outChannels := 16, kernel := ![3, 3], padLow := ![1, 1] } (outSpatial := [64, 64])
    (hOut := by decide)
  let relu ← nn.activation (s := [16, 64, 64]) Op.relu
  pure (nn.compose conv relu)

/-- The CNN stack of `depth` blocks. -/
def cnn : Nat → nn.Builder (nn.Sequential [16, 64, 64] [16, 64, 64])
  | 0 => pure (nn.Sequential.id _)
  | depth + 1 => do
      let block ← cnnBlock
      let rest ← cnn depth
      pure (nn.compose block rest)

/-- A deterministic input of shape `s`. -/
def input (s : Shape) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.sin (i.val.toFloat * 0.37) * 0.5

/-- The sum and an FNV-1a hash of the binary64 words of `values`. -/
def digest (values : Array Float) : Float × UInt64 :=
  values.foldl (fun (s, h) x => (s + x, (h ^^^ x.toBits) * 1099511628211))
    (0, 14695981039346656037)

/-- The digest of the first output, a value. -/
def digestOf (outputs : List (ErasedValue Float)) : Except String (Float × UInt64) := do
  let some v := outputs.head? | throw "no output"
  let ⟨_, x⟩ ← v.toSomeTensor
  pure (digest x.toArray)

/-- The seconds `act` takes, with its result. `act` takes `()`, so the pure work it does happens
inside the measured span, not when its argument is formed. -/
@[noinline] def timed {β : Type} (act : Unit → IO β) : IO (β × Float) := do
  let start ← IO.monoNanosNow
  let result ← act ()
  let stop ← IO.monoNanosNow
  pure (result, (stop - start).toFloat / 1e9)

/-- Print the record of one run. -/
def report (case : String) (nodes : Nat) (seconds : Float) (digest : Float × UInt64) : IO Unit :=
  IO.println s!"\{\"case\": \"{case}\", \"nodes\": {nodes}, \"seconds\": {seconds}, \
    \"sum\": {digest.1}, \"hash\": {digest.2}}"

/-- Lower, evaluate or predict with `model` on its input. -/
def runModel {σ τ : Shape} (case mode : String) (model : nn.Sequential σ τ) : IO Unit := do
  let x := input σ
  if mode == "predict" then
    let module ← nn.Module.instantiate model {} Float
    let (y, seconds) ← timed fun _ => module.forward x (mode := some nn.Mode.eval)
    report case 0 seconds (digest y.toArray)
  else
    let (lowered, lowerSeconds) ← timed fun _ => IO.ofExcept <|
      IR.lowerForward (nn.Sequential.forward model (α := Float)) (nn.initialState model)
        (nn.Sequential.roles model)
    if mode == "lower" then
      report case lowered.graph.nodes.size lowerSeconds (0, 0)
    else
      let (ys, seconds) ← timed fun _ => IO.ofExcept <|
        lowered.graph.eval lowered.payload [⟨.value σ, x⟩]
      report case lowered.graph.nodes.size seconds (← IO.ofExcept (digestOf ys))

/-- Import a capture document, and with `replay` run it once. -/
def runDocument (mode path : String) : IO Unit := do
  let (json, tensors) ← IR.readDocument path
  let (m, seconds) ← timed fun _ => IO.ofExcept (IR.Imported.ofDocument json tensors)
  if mode == "import" then
    report s!"import {path}" m.graph.nodes.size seconds (0, 0)
  else
    let some (.value σ) := m.inputs.head? | throw <| IO.userError "expected a value input"
    let state := m.state.map fun e => (⟨e.shape, e.value⟩ : Σ s : Shape, Tensor Float s)
    let (ys, seconds) ← timed fun _ => IO.ofExcept (m.eval [⟨.value σ, input σ⟩] state)
    report s!"replay {path}" m.graph.nodes.size seconds (← IO.ofExcept (digestOf ys))

/-- Command-line help. -/
def usage : String :=
  String.intercalate "\n"
    [ "Time graph evaluation, prediction and import"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean bench_ir_scale --model transformer|cnn --depth D \
        --mode lower|eval|predict"
    , "  scripts/lake.sh exe torchlean bench_ir_scale --mode import|replay --document DOC.json"
    ]

/-- Entry point. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (mode, args) ← CLI.orThrow exeName <| CLI.takeFlagValue args "mode" (default := "eval")
  if mode == "import" || mode == "replay" then
    let (document, rest) ← CLI.orThrow exeName <|
      CLI.takeFlagValue args "document" (default := "")
    CLI.requireNoArgs exeName rest
    runDocument mode document
  else
    let (model, args) ← CLI.orThrow exeName <|
      CLI.takeFlagValue args "model" (default := "transformer")
    let (depth, rest) ← CLI.orThrow exeName <| CLI.takeFlagValue args "depth" (default := "4")
    CLI.requireNoArgs exeName rest
    let some depth := depth.toNat? | throw <| IO.userError s!"{exeName}: --depth {depth}"
    let case := s!"{mode} {model} {depth}"
    if model == "transformer" then
      runModel case mode (nn.build 0 (transformer depth))
    else if model == "cnn" then
      runModel case mode (nn.build 0 (cnn depth))
    else
      throw <| IO.userError s!"{exeName}: unknown --model {model} (transformer | cnn)"

end TorchLeanExamples.Bench.IRScale
