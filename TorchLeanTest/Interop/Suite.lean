/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Interop.IRPyTorch
public import TorchLeanTest.Interop.PyTorchRoundtrip
public import TorchLeanTest.CUDA.SessionRefIdentity
public import TorchLeanTest.Interop.ONNX

/-!
# Float runtime suite

`run` calls the float runtime checks against outside references: the modules `PyTorch.emit`
writes run in PyTorch, the PyTorch state dicts against PyTorch's recorded outputs, session
references and the ONNX bridge. They run on the host, and
`run` gives the session-reference checks that `CUDA.SessionRefIdentity.run` gives as its CUDA
checks: those on CUDA, and with LibTorch the host one as well.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace Interop.Suite
open TorchLeanTest.Harness (timed)

/-- Run the float runtime checks on the host and give the session-reference checks of
`CUDA.SessionRefIdentity.run`. -/
def run : IO (List (IO Unit)) := do
  timed "IRPyTorch.run" IRPyTorch.run
  timed "PyTorchRoundtrip.run" PyTorchRoundtrip.run
  let onCUDA ← timed "CUDA.SessionRefIdentity.run" CUDA.SessionRefIdentity.run
  timed "ONNX.run" ONNX.run
  pure onCUDA

end Interop.Suite
end TorchLeanTest
