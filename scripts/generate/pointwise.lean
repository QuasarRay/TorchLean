/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
import TorchLean.CUDA.LibTorch.Pointwise

/-!
Writes `csrc/libtorch/pointwise_kernels.h`, the kernels of the pointwise formulas of the LibTorch
buffer operations (`TorchLean.LibTorch.Pointwise.header`), from the root of the checkout:

```bash
scripts/lake.sh build TorchLean.CUDA.LibTorch.Pointwise
scripts/lake.sh env lean --run scripts/generate/pointwise.lean
```
-/

def main : IO Unit := do
  let text ← IO.ofExcept TorchLean.LibTorch.Pointwise.header
  IO.FS.writeFile "csrc/libtorch/pointwise_kernels.h" text
