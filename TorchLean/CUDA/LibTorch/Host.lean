/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
import TorchLean.Tensor.Trust

/-!
# Optimizer steps on the host, with the arithmetic of the CUDA steps

An optimizer can keep its state, and the master copy of the parameters, in host memory and update
them there, so that a device holds neither. For the bits of a run not to depend on where its update
runs, the host step must compute what the CUDA step computes. This module declares the two native
steps of TorchLean's CUDA optimizers on values held in host memory: `axpyHost` is `Buffer.axpy`
(the fused multiply-add of AdamW's decay in the Adam step) and `adamStepHost` is `Buffer.adamStep`
(Adam and AdamW). A value is
the bytes of its entries in a dtype, the layout `Buffer.toBytesIO` reads and `Buffer.ofBytesIO`
writes, so a host step takes the bytes a download returns and returns bytes an upload accepts.

Each runs on host tensors the generated kernels of the CUDA step (`LibTorch.Pointwise.axpyOf`,
`adamParameterOf` and the two moments'), and for the Adam step in the 16-bit dtypes its composition
of ATen operations. ATen's CPU kernels compute that one, with the C library's `fma` for the fused
multiply-adds and its `sqrt` for the square roots, because ATen's CPU `sqrt` does not round
correctly. The step runs with the calling thread's floating-point environment set as for every
native call (`TorchLean.CUDA.LibTorch.Buffer`): rounding to nearest even, exceptions masked and, on
x86, subnormals kept, with the previous one put back after. We trust, and test on
fixtures (in the private test suite) without proving, that the host and device steps give
the same bit representation at every entry where the device result is not a NaN, and a NaN where it
is. This holds when ATen's CPU and CUDA kernels round each of the remaining elementwise operations
the same way. A NaN need not
have the device's sign or payload. The native code needs the CUDA backend linked, as every
native call does.
-/

@[expose] public section

namespace TorchLean.LibTorch.Buffer

/-- `Buffer.axpy` on the host: `a + b c` entry by entry, each rounded once as `fma (b, c, a)` with
`c` first rounded to `dtype` (for binary16 and bfloat16 computed in binary32, rounded to binary32,
then to `dtype`), for `a` and `b` the bytes of equally many entries of `dtype`. Bytes that are not
whole entries, operands of different lengths and a dtype that is not a native real one give an
error. -/
@[never_extract, extern "torchlean_host_axpy", trusted device LibTorch.Pointwise.axpyOf]
opaque axpyHost (a b : @& ByteArray) (dtype : DType) (c : Float) : IO ByteArray

/-- `Buffer.adamStep` on the host: the parameters, gradient and two moments are the bytes of equally
many entries of `dtype`, and the coefficients are those `Buffer.adamStep` takes, with the same
meaning (`decay` is `none` for Adam). Returns the bytes of the updated parameters and moments. An
input that `Buffer.adamStep` rejects, or bytes that are not whole entries, give an error. -/
@[never_extract, extern "torchlean_host_adam_step", trusted device optim.AdamW.update]
opaque adamStepHost
    (parameters gradient firstMoment secondMoment : @& ByteArray) (dtype : DType)
    (beta1 oneMinusBeta1 beta2 oneMinusBeta2 : Float)
    (firstMomentDenominator secondMomentDenominator eps : Float)
    (decay : @& Option Float) (updateScale : Float) :
    IO (ByteArray × ByteArray × ByteArray)

end TorchLean.LibTorch.Buffer
