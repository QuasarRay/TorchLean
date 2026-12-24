/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Runtime
public import TorchLeanTest.CUDA.Suite
public import TorchLeanTest.CUDA.KernelGradient
public import TorchLeanTest.CUDA.MoE
public import TorchLeanTest.Tree.Suite

/-!
# The checks of `gpu_checks`

The command line of `scripts/lake.sh exe gpu_checks`, a subset of the device checks of
`nn_tests_suite` and `tree_tests` one at a time, for a GPU node that runs them and nothing else
(`scripts/amd/lease.sh`).
`gpu_checks list` prints the names of the checks, and `gpu_checks <name>` runs the check `name`
alone, so that each check has its own process and log and a failed one ends no other. The checks
are `runtime`, which prints the GPU runtime, the linked torch and the visible devices, each part
of `CUDA.Suite.run` under the name its time is printed under there, the derivative kernels against
the bits of their CPU runs (`kernel-gradient`), the mixtures of experts (`moe`) and the tree kernels
(`tree`). The other CUDA checks of `nn_tests_suite`, among them the CUDA trainings of the models,
the CUDA steps of the example and model families against their host runs and the session-reference
checks on CUDA, run only in `scripts/lake.sh -Kcuda=true exe nn_tests_suite`. Each check needs a
build with LibTorch, `-Kcuda=true` or `-Krocm=true` with a usable device or `-Klibtorch=true`, whose
device is the CPU, as `Harness.Runtime.cudaChecks` decides with CUDA required. Run with
`TORCHLEAN_RGEMM_PROBE` or `TORCHLEAN_GRAPH_PROBE` set, it makes that one rejected call, as
`nn_tests_suite` does (`CUDA.Suite.isProbe`).
-/

@[expose] public section

namespace TorchLeanTest.GPU.Checks
open TorchLean

/-- Print the GPU runtime and the torch release that `Backend.Admission` keys a run by, and the
compute capability of each visible device. -/
def runtime : IO Unit := do
  let count ← LibTorch.deviceCount
  IO.println s!"  {← LibTorch.platform}, torch {← LibTorch.version}, {count} visible devices"
  for device in List.range count.toNat do
    let (major, minor) ← LibTorch.getDeviceCapability device.toUInt32
    IO.println s!"  device {device}: compute capability {major}.{minor}"

/-- The checks by name, in the order `scripts/amd/lease.sh` runs them. -/
def checks : List (String × IO Unit) :=
  [("runtime", runtime)] ++ CUDA.Suite.parts ++
  [ ("kernel-gradient", do for comparison in ← CUDA.KernelGradient.run do comparison)
  , ("moe", do CUDA.MoE.run (← Harness.Runtime.device))
  , ("tree", do Tree.Suite.runCUDA (← Tree.Suite.run)) ]

/-- The command line over `checks`: print the names of the checks
for `list`, run the check named by the one argument, or make the rejected call that the environment
selects (`CUDA.Suite.isProbe`). -/
def main (args : List String) : IO Unit := do
  if ← TorchLeanTest.CUDA.Suite.isProbe then return
  match args with
  | ["list"] =>
    for (name, _) in checks do
      IO.println name
  | [name] =>
    let some (_, check) := checks.find? (·.1 == name)
      | throw <| IO.userError s!"gpu_checks: no check {name}; `gpu_checks list` names them"
    -- With CUDA required, the policy fails unless a device is usable.
    discard <| TorchLeanTest.Harness.Runtime.cudaChecks (required := true)
    -- As in `CUDA.Suite.run`, every replay's first launch is checked against its calls one by one.
    TorchLean.LibTorch.Replay.setCheck true
    TorchLeanTest.Harness.timed name check
  | _ => throw <| IO.userError "usage: gpu_checks list | gpu_checks <check>"

end TorchLeanTest.GPU.Checks
