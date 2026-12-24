/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.NN.Backend

/-!
# The CUDA policy of the test executables

Every selector of `nn_tests_suite` and `tree_tests` decides by `cudaChecks`, before it runs a check,
whether to run the CUDA checks: they run when a CUDA device is usable, a build without LibTorch
skips them unless `TORCHLEAN_REQUIRE_CUDA=1`, a build with LibTorch for the CPU alone
(`-Klibtorch=true`) runs them there, and any other build that sees no usable device fails.
`cudaPolicy` is that rule on a given runtime status.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Runtime

open TorchLean.LibTorch (RuntimeStatus)

/-- The device of the sessions the CUDA checks open: `cuda`, or `libTorch` in a build for the CPU
alone, whose sessions on CUDA refuse. -/
def device : IO TorchLean.Backend.Device := do
  pure (if (← TorchLean.LibTorch.platform).startsWith "CPU" then .libTorch else .cuda)

/-- Whether to run the CUDA checks under `status` when `required` says CUDA must run: yes when a
device is usable, no for a build without LibTorch that does not require CUDA, and an error
otherwise. -/
def cudaPolicy (required : Bool) : RuntimeStatus → Except String Bool
  | .nativeAvailable => .ok true
  | .notLinked =>
    if required then
      .error "TORCHLEAN_REQUIRE_CUDA=1, but this executable was built without LibTorch; rebuild \
        and run with `-K cuda=true`"
    else .ok false
  | .nativeUnavailable =>
    .error "TorchLean was built with CUDA, but no usable CUDA device is visible"

/-- `cudaPolicy` for this process: CUDA is required when `TORCHLEAN_REQUIRE_CUDA` is `1` or by
`required`. Where LibTorch is linked for the CPU alone, the calling thread, which runs the CUDA
checks, selects the CPU as their device (`LibTorch.setThreadDevice`). -/
def cudaChecks (required : Bool := false) : IO Bool := do
  if (← device) == .libTorch then
    discard <| TorchLean.LibTorch.setThreadDevice (TorchLean.LibTorch.host + 1)
    return true
  let required := required || (← IO.getEnv "TORCHLEAN_REQUIRE_CUDA") == some "1"
  IO.ofExcept (cudaPolicy required (← RuntimeStatus.query))

end TorchLeanTest.Harness.Runtime
