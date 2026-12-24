# Floating-point deep dives

We run the scalar and tensor operations in floating point and prove properties of their results in
Lean.

| File | What it shows |
| --- | --- |
| `Float32Semantics.lean` | A compact MLP forward pass and VJP under native `Float32` and configured binary32, with their largest absolute difference. |
| `GraphNumericalCertificate.lean` | Range certificates with binary32 interval endpoints for a four-node scalar graph and a two-layer MLP graph, rejection of a tampered artifact and bit-level binary32 replay. |
| `RoundingBugs.lean` | Floating-point bugs in standard formulas, with kernel-checked counterexamples and theorems about the stable formulas TorchLean computes. |
| `RoundingBugs/SoftmaxSign.lean` | The sign of the stable cross-entropy gradient of a one-hot target, in every IEEE format and at every length, with its conditions decided at the logits `[9, -9, -9]` in binary32, bfloat16 and binary16. |
| `LibraryBugs.lean` | Kernel-checked rounding failures in formulas from PyTorch, JAX, Hugging Face Transformers, TRL, Stable-Baselines3 and diffusers, each paired with a formula for the same quantity that does not fail. |
| `ProbBugs/SurvivalComplement.lean` | The same for formulas from PyTorch, PyTorch Geometric and TensorFlow Probability. |
| `LossBugs/FocalPower.lean` | The same for gradients and decay factors from torchvision, xLSTM and PyTorch. |

## An example

```bash
scripts/lake.sh exe torchlean float32_semantics
```

runs a `2 -> 3 -> 1` ReLU MLP forward and its VJP in native `Float32` and in FloatLib's
`ExecFloat.Binary 8 23`, prints both, and ends with
`max_abs_diff(Float32 vs configured binary32) = 0`.

## Building and using them

`Float32Semantics.lean` is the one command. The other files are proofs, and the kernel checks
their counterexamples when the module builds, for example with
`scripts/lake.sh build TorchLeanExamples.DeepDives.Floats.LibraryBugs`.

## Documentation

[docs/FLOATS.md](../../../docs/FLOATS.md) describes the FloatLib bridges and interfaces these
examples use, and [docs/ROUNDOFF.md](../../../docs/ROUNDOFF.md) the `roundoff` analysis behind their
error bounds. The guide's [floating-point page][floats] works through the semantics.

[floats]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/
