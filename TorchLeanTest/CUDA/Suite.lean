/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Runtime
public import TorchLeanTest.CUDA.ParameterAliases
public import TorchLeanTest.CUDA.Batch
public import TorchLeanTest.CUDA.FFT
public import TorchLeanTest.CUDA.Trainer
public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.CUDA.Matmul
public import TorchLeanTest.GPU.MatmulSpec
public import TorchLeanTest.CUDA.Generated
public import TorchLeanTest.CUDA.Parity
public import TorchLeanTest.CUDA.Pointwise
public import TorchLeanTest.CUDA.ReduceTree
public import TorchLeanTest.CUDA.Order
public import TorchLeanTest.CUDA.Graph
public import TorchLeanTest.CUDA.Devices
public import TorchLeanTest.CUDA.Auxiliary

/-!
# Suite

One entry point runs the LibTorch CUDA runtime checks of numerical primitives, tape wiring, buffer
ownership, shape validation and training. They compare CUDA results with CPU execution and with
reference values, so the SDK's kernels are tested on the exercised cases only.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA.Suite
open TorchLeanTest.Harness (timed)

/-- The CUDA checks by the names their times are printed under: those of `ParameterAliases`, then
those of each CUDA module imported above. `gpu_checks` runs each one alone
(`TorchLeanTest/GPU/Checks.lean`). -/
def parts : List (String × IO Unit) :=
  [ ("CUDA.ParameterAliases.runCUDA", CUDA.ParameterAliases.runCUDA)
  , ("Batch.run", Batch.run)
  , ("FFT.run", FFT.run)
  , ("ReduceTree.run", ReduceTree.run)
  , ("Order.run", Order.run)
  , ("Graph.run", Graph.run)
  , ("Devices.run", Devices.run)
  , ("Trainer.run", Trainer.run)
  , ("Matmul.run", Matmul.run)
  , ("MatmulSpec.run", GPU.MatmulSpec.run)
  , ("Steps.run", Steps.run)
  , ("Auxiliary.run", Auxiliary.run)
  , ("Generated.run", Generated.run)
  , ("Parity.run", Parity.run)
  , ("Pointwise.run", Pointwise.run) ]

/-- Runs `check` with the first replay of every capture checked against its calls run one by one
(`LibTorch.Replay.setCheck`). The check is process-wide, so it is turned back to its initial value
after, on unless `TORCHLEAN_REPLAY_CHECK` is `0`, for the CUDA checks the suite runs after it. -/
def withReplayCheck (check : IO Unit) : IO Unit := do
  LibTorch.Replay.setCheck true
  try check
  finally
    LibTorch.Replay.setCheck ((← IO.getEnv "TORCHLEAN_REPLAY_CHECK") != some "0")

/-- Runs `parts` in order under `withReplayCheck`, each from the deterministic setting before it.
`TorchLeanTest/Suite.lean` calls it when LibTorch is linked and a CUDA device is visible. -/
def run : IO Unit := withReplayCheck do
  IO.println "=== Runtime CUDA checks ==="
  for (name, check) in parts do
    -- A trainer with `deterministic := true` turns deterministic algorithms on for the process, as
    -- `torch.use_deterministic_algorithms` does, so each part starts from the setting before it:
    -- ATen's three-axis max-pool pullback, which a later part compares with, has no deterministic
    -- implementation.
    let previous ← LibTorch.getDeterministic
    try timed name check
    finally LibTorch.setDeterministic previous
  IO.println "=== CUDA checks completed ==="

/-- Make the one rejected call selected by `TORCHLEAN_RGEMM_PROBE` or `TORCHLEAN_GRAPH_PROBE`, or
the launch of `Devices.checkCache` (`Devices.probeVariable`), checked in that order, on the device
of `Harness.Runtime.cudaChecks`, and return whether one was set. A rejected call ends its process,
so the checks of the reproducible product and of the graph executor start each rejection as a new
process of the executable that runs them, with the variable set and no arguments
(`Harness.Process.checkRefusals`). Both executables dispatch here on that path: `nn_tests_suite` in
its run without arguments (`Suite.run`), after settling whether the CUDA checks run, and
`gpu_checks` before it reads its arguments. -/
def isProbe : IO Bool := do
  for (key, probe) in [("TORCHLEAN_RGEMM_PROBE", Matmul.probe),
      ("TORCHLEAN_GRAPH_PROBE", Graph.probe), (Devices.probeVariable, Devices.probe)] do
    if let some name ← IO.getEnv key then
      discard <| Harness.Runtime.cudaChecks
      probe name
      return true
  return false

end CUDA.Suite
end TorchLeanTest
