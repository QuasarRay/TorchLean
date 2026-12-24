/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Runtime
public import TorchLeanTest.Run

/-!
# A run under settings on CUDA

`run … under Free on cuda` of the binary32 trace of `TorchLeanTest.Witness` (an input, its
exponential and the flat sum of that) on `x = [0, 0]`, on the GPU. The plan takes the capsule of
the exponential, checked on each run, and the deterministic flat sum, proved for its Lean model, so
the run turns deterministic mode on. The check reads its capture back: the output is `2`, the
settings it requested are among the ones it read back with the same values, TF32 is off for
products and convolutions, deterministic mode is on, every step has a hash, and the record is one
`Free` allows, as the check after the run already found. A matrix product and a sum declared
pairwise then run under the pairwise setting (`runDeclared`), and a mean, whose order the settings
leave free, runs in the pairwise order, which the check recomputes (`runFree`).

`nn_tests_suite` runs it where LibTorch is linked (`TorchLeanTest.Suite`). In a build for the CPU
alone it checks that a run on `cuda` is refused.
-/

@[expose] public section

namespace TorchLeanTest.Run.CUDA

open Lean TorchLean TorchLean.IR
open TorchLeanTest.Run (Free Paired mean4 productSum trace zeros)

/-- The value of a setting under its name in a capture's settings. -/
def setting? (l : List (String × Json)) (name : String) : Option Json := l.lookup name

/-- Run the matrix product and the sum of `productSum` on CUDA in the pairwise order they declare,
by the backend's kernels of an exact order: `[[1, 2], [3, 4]]` times the matrix of ones has the
entries `3, 3, 7, 7`, whose sum is `20`, and the record names the pairwise order at each step. -/
def runDeclared : IO Unit := do
  let matrix (words : Array Nat) := Conformance.binary .binary32 [2, 2] words
  let args := #[matrix #[0x3F800000, 0x40000000, 0x40400000, 0x40800000],
    matrix #[0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000]]
  let r ← runUnder `cuda Paired productSum args
  let outputs := (r.capture.getObjValD "reference_outputs").compress
  unless outputs == (Json.arr #[tensorToJson (.binary .binary32) [] #[0x41A00000]]).compress do
    throw <| IO.userError s!"the pairwise product and sum on cuda: outputs {outputs}, not [20]"
  unless checkRecord Paired r.capture.compress matches .ok (.allowed 4) do
    throw <| IO.userError "the pairwise product and sum on cuda: a record Paired does not allow"
  IO.println s!"  {r}"

/-- Run the mean of four entries on CUDA where every order is free: its left fold runs in an order
of LibTorch's own, so the plan takes the kernel of the pairwise order, and the run is allowed. The
mean of `2^24, 1, 1, 1` is `4194304.5` in the pairwise order, whose sum is `2^24 + 2`, and `4194304`
in the left fold. -/
def runFree : IO Unit := do
  let x := Conformance.binary .binary32 [4] #[0x4B800000, 0x3F800000, 0x3F800000, 0x3F800000]
  let r ← runUnder `cuda Free mean4 #[x]
  let outputs := (r.capture.getObjValD "reference_outputs").compress
  unless outputs == (Json.arr #[tensorToJson (.binary .binary32) [] #[0x4A800001]]).compress do
    throw <| IO.userError s!"the mean on cuda: outputs {outputs}, not 4194304.5"
  unless r.verdict? == some (Verdict.allowed 2).text do
    throw <| IO.userError s!"the mean on cuda: {r.verdict?}"
  IO.println s!"  {r}"

/-- Run the trace on CUDA under `Free` and check what its capture records, or, where LibTorch is
linked for the CPU alone, that the run is refused. -/
def run : IO Unit := do
  if (← Harness.Runtime.device) == .libTorch then
    Harness.refuses "a run on cuda with LibTorch for the CPU" "no usable CUDA device"
      (runUnder `cuda Free trace zeros)
    return
  IO.println "=== a run under settings on CUDA, with its settings recorded ==="
  let r ← runUnder `cuda Free trace zeros
  let outputs := (r.capture.getObjValD "reference_outputs").compress
  unless outputs == (Json.arr #[tensorToJson (.binary .binary32) [] #[0x40000000]]).compress do
    throw <| IO.userError s!"run on cuda: outputs {outputs}, not [2]"
  let some settings ← IO.ofExcept (Capture.Settings.ofDocument r.capture)
    | throw <| IO.userError "run on cuda: the capture records no settings"
  for (name, v) in settings.requested do
    unless setting? settings.readBack name == some v do
      throw <| IO.userError s!"run on cuda: {name} was set to {v.compress} and reads back \
        {(setting? settings.readBack name).map (·.compress)}"
  for name in ["torch.backends.cuda.matmul.allow_tf32", "torch.backends.cudnn.allow_tf32"] do
    unless setting? settings.readBack name == some (.bool false) do
      throw <| IO.userError s!"run on cuda: {name} is not off"
  unless setting? settings.readBack "torch.are_deterministic_algorithms_enabled()" ==
      some (.bool true) do
    throw <| IO.userError "run on cuda: the plan's deterministic flat sum ran without \
      deterministic mode"
  let some hashes ← IO.ofExcept (NodeHashes.ofDocument r.capture)
    | throw <| IO.userError "run on cuda: no hashes"
  unless hashes.steps.length == 3 do
    throw <| IO.userError s!"run on cuda: {hashes.steps.length} hashes for 3 steps"
  unless checkRecord Free r.capture.compress matches .ok (.allowed 3) do
    throw <| IO.userError "run on cuda: the record is not one Free allows"
  runDeclared
  runFree
  IO.println s!"  {r}"
  IO.println s!"  read back: {settings.readBack.map fun (n, v) => s!"{n} = {v.compress}"}"

end TorchLeanTest.Run.CUDA
