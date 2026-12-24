# `TorchLean/Verify/LibTorch`

We use FloatLib as a reference for native LibTorch operations across the configured binary
formats. A native result that agrees with FloatLib's, up to the encoding of NaNs, carries
FloatLib's rounding theorems in the IEEE formats, binary32 and binary64 among them. The agreement
itself is a hypothesis that tests check for a particular build, not a theorem about the native
code.

## An example

`reduceSumTree` is the schedule of the deterministic CUDA sum, and it can differ from the left
fold:

```lean
import TorchLean.Verify.LibTorch.TreeSum
open FloatLib.Floats

#eval TorchLean.LibTorch.reduceSumTree ([67108864, 1, -67108864] : List Binary32)
#eval ([67108864, 1, -67108864] : List Binary32).foldl (· + ·) 0
```

The tree gives `1` and the fold `0`.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the contracts. A proof imports the module it uses:

- `Contract.lean`: `Agreement`, the agreement of a native function with FloatLib's addition,
  subtraction, multiplication, division, square root or fused multiply-add. A finite agreeing
  result is FloatLib's result (`Agreement.eq_of_isFinite`) and, on the operation's domain, lies
  within half an ulp of the exact result (`Agreement.abs_toReal_sub_le`).
  `scripts/checks/cuda.sh parity` compares binary32 addition, multiplication, division, square root
  and fused multiply-add bit for bit, except NaN encodings.
- `TreeSum.lean`: the deterministic CUDA sum `reduceSumTree`, the fold of its inputs in the grid
  order `Tensor.ReduceOrder.cudaTree` (`grid 256 65535`), and the unit-roundoff enclosure, in the
  depth of the order's tree, of a finite native sum that agrees with it (`abs_toReal_sub_sum_le`).
  For a nonempty input the order does not satisfy `ReduceOrder.Covers`, because every lane starts
  from the start value. Model sums and means default to it.

- `Adam.lean`: the three formulas of the CUDA step of Adam and AdamW, over the reals, compute the
  entries of `optim.AdamW.update` in every one of their branches (`adam_formulas_eq_update`), and
  the branch for a quotient that leaves the normal range has a normal intermediate to go through
  wherever the update itself is in range (`quotient_out_of_range`).

## Documentation

The buffers and FFI declarations these contracts describe are in
[`TorchLean/CUDA/LibTorch`](../../CUDA/LibTorch/README.md), and
[docs/TRUST_BOUNDARIES.md](../../../docs/TRUST_BOUNDARIES.md) lists what the native code is
trusted for. The guide's page [Float32 Soundness][guide] shows where the agreement hypothesis
enters the binary32 proofs.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Float32-Soundness/
