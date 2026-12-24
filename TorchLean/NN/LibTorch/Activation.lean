/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Tape
public import TorchLean.CUDA.LibTorch.Kernels

/-!
# CUDA Tape Operations: Shared Helpers

Buffer compositions that several CUDA tape operations share: the pullback of the row softmax, and
the row log-softmax with its pullback, each a sequence of native buffer operations that read a
row's statistic in place at every entry of the row (`Buffer.broadcastBinary`),
and `Tape.validateU32Dimensions`, which checks that every dimension of a shape fits the `UInt32`
of the native interface. Their rounding is that of the backend's kernels, a trust boundary
(`TorchLean.CUDA.LibTorch.Trusted`).
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

open TorchLean.Tensor

namespace Tape

/-- Reject shape metadata containing a dimension outside the CUDA `UInt32` ABI. -/
def validateU32Dimensions (opName : String) (shape : Array Nat) : Result Unit := do
  for dim in shape do
    if (Bytes.toUInt32? dim).isNone then
      throw s!"autograd: cuda: {opName}: dimension does not fit in UInt32"

end Tape

namespace Buffer

/-- The VJP of `Buffer.softmax` by rows, centering the upstream values at a maximal probability
before taking their weighted mean, which retains small derivatives at saturated outputs. -/
def softmaxByRowBackward (y dLdy : Buffer) (rows cols : UInt32) : Buffer :=
  let matrix := #[rows.toNat, cols.toNat]
  let pivot := Buffer.argmaxMaskByRow y rows cols
  let selected := Buffer.mask dLdy pivot
  let anchor := Buffer.reduceSumAxis selected matrix 1
  let upstream := Buffer.broadcastBinary .sub dLdy anchor #[rows.toNat] matrix #[1, 0]
  let dy_y := Buffer.mul upstream y
  let dot := Buffer.reduceSumAxis dy_y matrix 1
  let centered := Buffer.broadcastBinary .sub upstream dot #[rows.toNat] matrix #[1, 0]
  Buffer.mul y centered

/--
Row-wise stable log-softmax.

One maximal exponential supplies the exact unit term. The other exponentials are summed
separately before `log1p`, retaining small tails that would disappear in `log(1 + tail)`.
As with `Buffer.softmax`, backward needs only the output. On native binary32 and binary64 buffers
two generated kernels compute `LogSoftmax.vec`'s formula in its order, the sum of each row from
`+0` in column order (`Families.logSoftmaxRows?`); elsewhere the composition below runs, its sums
ATen's.
-/
def logSoftmaxByRow (x : Buffer) (rows cols : UInt32) : Buffer :=
  match Families.logSoftmaxRows? x ⟨rows.toUInt64, cols.toUInt64, 1⟩ with
  | some y => y
  | none =>
  let matrix := #[rows.toNat, cols.toNat]
  let rowMax := Buffer.reduceMaxByRow x rows cols
  let shifted := Buffer.broadcastBinary .sub x rowMax #[rows.toNat] matrix #[1, 0]
  let ex := Buffer.exp shifted
  let pivot := Buffer.argmaxMaskByRow x rows cols
  let tail := Buffer.sub ex pivot
  let rowSum := Buffer.reduceSumAxis tail matrix 1
  let logSum := Buffer.log1p rowSum
  Buffer.broadcastBinary .sub shifted logSum #[rows.toNat] matrix #[1, 0]

/-- Row-wise log-softmax VJP with TorchLean's own backward formula. It separates the pivot
contribution and uses `expm1` there to avoid subtracting two rounded unit probabilities. On native
binary32 and binary64 buffers two generated kernels compute `LogSoftmax.vecBackward` in its order
(`Families.logSoftmaxRowsBackward?`); elsewhere the composition below runs. -/
def logSoftmaxByRowBackward (y dLdy : Buffer) (rows cols : UInt32) : Buffer :=
  match Families.logSoftmaxRowsBackward? y dLdy ⟨rows.toUInt64, cols.toUInt64, 1⟩ with
  | some dX => dX
  | none =>
  let matrix := #[rows.toNat, cols.toNat]
  let pivot := Buffer.argmaxMaskByRow y rows cols
  let ones := Buffer.onesLike y
  let rest := Buffer.sub ones pivot
  let others := Buffer.mask dLdy rest
  let otherSum := Buffer.reduceSumAxis others matrix 1
  let probs := Buffer.exp y
  let rowSum := Buffer.reduceSumAxis dLdy matrix 1
  let scaled := Buffer.broadcastBinary .mul probs rowSum #[rows.toNat] matrix #[1, 0]
  let regular := Buffer.sub dLdy scaled
  let regularMasked := Buffer.mask regular rest
  let complement := Buffer.expm1 y
  let diagonal := Buffer.mul complement dLdy
  let negativeDiagonal := Buffer.neg diagonal
  let offDiagonal := Buffer.broadcastBinary .mul probs otherSum #[rows.toNat] matrix #[1, 0]
  let special := Buffer.sub negativeDiagonal offDiagonal
  let specialMasked := Buffer.mask special pivot
  Buffer.add regularMasked specialMasked

end Buffer

end LibTorch
end TorchLean
