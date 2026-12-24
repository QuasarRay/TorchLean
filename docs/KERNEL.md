# GPU kernel generation for custom computations

We can generate GPU kernels directly from scalar functions written in Lean.
`TorchLean/CUDA/Kernel` translates supported functions to CUDA source. NVRTC compiles it on NVIDIA
GPUs and hipRTC compiles it on AMD GPUs. With `device := libTorch` the C++ compiler that built the
bridge compiles the same source for the CPU.

We explain which functions and precisions we support, how we compute gradients and look up unary
functions, and which steps have Lean proofs.
[`TorchLean/CUDA/Kernel/README.md`](../TorchLean/CUDA/Kernel/README.md) lists its modules, and
[`TorchLean/NN/Kernel`](../TorchLean/NN/Kernel/README.md) has `f.run`, `f.zipWith` and
`Program.run`, which run a computation on tensors. File names are relative to
`TorchLean/CUDA/Kernel`.

## Custom operators

`custom_op f` ([`TorchLean/NN/CustomOp.lean`](../TorchLean/NN/CustomOp.lean)) declares an
elementwise operator `f` from its formula on one scalar, with no hand-written `Program`.
`f.kernel α` is its GPU program with the proof that it computes `f` at `α` (`Kernel.Elementwise`),
with the gradient and tangent kernels of [Derivatives](#derivatives), or the reason there is none.
The kernel language has `+`, `-`, `*`, `/`, negation, `fma`, comparisons, `if`, the Boolean
connectives, the absolute value, the square root, the NaN test and the sign of a number, which is
`false` at a NaN. It also names the exponential, the logarithm, `log (1 + x)` and the hyperbolic and
trigonometric functions, but a custom kernel does not run them on the GPU, so a formula with `exp`
or `sigmoid` has no GPU kernel: the device's math library need not give the CPU's results
([Pointwise kernels of the LibTorch backend](#pointwise-kernels-of-the-libtorch-backend) are the
exception). At a scalar the GPU
supports, `f.run (device := cuda)` then fails with that reason, and with `grad := true` the tape
still records the formula as the operators of its body, on the GPU too. The
[custom computations example](../home_page/examples/custom-computations/index.md) declares a few.

## Precision

### Scalar formats

The CPU accepts ordinary scalar functions over TorchLean's storage instances, FloatLib arithmetic
included. On the GPU, `Float32` and `Float` use hardware binary32 and binary64. Configured binary
`ExecFloat.Binary` types select compatible native operations automatically, and binary128 and
custom formats use integer-limb arithmetic. Complete words are uploaded and downloaded without
passing through native floats. The scalar annotation selects the precision, and tensor shapes stay
the same.

The format descriptor selects the IEEE, finite-with-NaN, unsigned-zero or fully finite
convention, which fixes the exceptional values and the overflow behavior. GPU arithmetic supports
up to 30 exponent bits and 4096 fraction bits. Wider formats, and decimal and posit formats, run on
the CPU fallback. Configured formats apply only to custom computations, and native LibTorch
arithmetic keeps its own dtypes.

### Native and software paths

The configured backend rounds to nearest even and underflows gradually. Selection of a native
instruction checks the exponent and fraction widths, the bias, the encoding, the operation and the
GPU architecture:

- Standard IEEE binary32 and binary64 use native addition, subtraction, multiplication and
  division.
- Binary16 uses native addition, subtraction and multiplication on SM 5.3 and above and on AMD
  GPUs, where CDNA's `v_add_f16` and `v_mul_f16` round once to nearest even and keep subnormals.
- Bfloat16 uses them on SM 8.0 and above and stays in software on AMD GPUs.
- NVIDIA devices below those versions use the software path.
- Binary16 and bfloat16 division stays in software, because a widened division followed by
  narrowing can round twice.

NaN payloads and invalid operations follow the configured rules whatever the device's NaN
convention. Separate multiplications and additions are never fused. The choice of path is
internal: callers select only the scalar type and the device. Choosing a native instruction says
nothing about throughput, and the device arithmetic has no Lean proof
([Trust boundaries](#trust-boundaries)).

### NVIDIA

The instruction choices follow NVIDIA's
[PTX arithmetic definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/). On SM 8.x
devices, bfloat16 addition and multiplication use the FMA identities of CUDA's bfloat16
intrinsics, `a * 1 + b` and `a * b + (-0)`, each with a single rounding. Consecutive operations of
the Lean program stay separate.

### AMD

On AMD GPUs the same source compiles with hipRTC, with `-ffp-contract=off` (no contracted
arithmetic), `-fno-gpu-flush-denormals-to-zero` (subnormals kept) and
`-fhip-fp32-correctly-rounded-divide-sqrt`. The generated kernels use no warp-level operations,
so the 64-lane wavefront of AMD's CDNA GPUs needs no other change. `scripts/amd/device_check.py`
compiles kernels shaped like the generated ones with these options and compares their results bit
for bit with the CPU on the device. It checks that a product and a sum are not fused, that
subnormals are kept, that binary32 division and square root round correctly, and that `binary.h`
rounds binary16 and bfloat16 sums, products and quotients once. HIP's `__fsqrt_rn` is the bare
`v_sqrt_f32`, accurate to 1 ulp whatever the options, so the kernels do not use it.

## Supported source

### Scalar code and parameters

The GPU frontend supports scalar arithmetic, comparisons, local bindings and lazy conditionals,
`&&`, `||` and `!` of predicates, `abs` and `sqrt` (`Kernel.UnaryOp`), and the tests `isNaN` and
the sign of a number, `false` at a NaN (`Kernel.Test`), of the scalar types with
`Kernel.ScalarFunctions` instances, `Float32` and `Float`.
Functions may capture scalar parameters, `UInt64` loop bounds and Boolean switches supplied at run
time. Values that depend on neither the output index nor a loop variable are evaluated on the CPU
and embedded in the generated source. Changing them can force another runtime compilation (NVRTC,
or hipRTC in a ROCm build), and the cache reuses identical source. Pass values that change often as
indexed input tensors to avoid this specialization.

### Reads, folds and recurrences

`Program` also supports checked indexed reads and bounded sequential folds. Named scalar
recurrences whose last argument is a natural number can use the same loop backend if they keep
their other parameters fixed and call themselves on the predecessor. The frontend uses Lean's
generated equation theorems to prove the loop equivalent to the recurrence, read failures
included. Nested supported recurrences and helper functions are allowed. Depths can depend on the
output index as well as on host parameters, and the generated body is a loop, with no unrolling
per recursive step.

### What is not compiled

`Program.of` does not compile general tree recursion, changing recursive state or dynamically
allocated recursive structures. For a recursive function over an inductive type, `Fold.of` in
[`TorchLean/CUDA/Tree`](../TorchLean/CUDA/Tree/README.md) builds a fold that runs level by level
on the GPU. A transcendental function (`exp`, `log`, `log1p`, `expm1`, `tanh`, `sin`, `cos`,
`sinh`, `cosh`) is a kernel expression, which the CPU evaluates with Lean's function (TorchLean's
`Context.log1p` and `Context.expm1` for `log1p` and `expm1`), but the GPU emitter refuses it
(`UnaryOp.isExact` is false); tables give FloatLib's correctly rounded functions in formats of at
most 20 bits ([Tables](#tables)). Recognition has a
finite traversal budget. A recognized expression whose equivalence the frontend cannot prove is
rejected, and no axiom stands in for the proof.

### Scalar instances

GPU compilation also checks that the arithmetic in the frontend's equivalence proof is the
arithmetic of TorchLean's selected scalar encoding, so a local redefinition of `+` cannot turn
silently into CUDA addition.
The frontend rejects overridden operations and variable scalar dictionaries, which CPU functions
may use. For GPU execution `Program.of` accepts only TorchLean's own `Scalar` instances. A
`Program` built by hand around another `Scalar` dictionary is an extension trust boundary, and no
proof covers its device implementation.

## Derivatives

`Program.tangent` (`Tangent.lean`) and `Program.gradient` (`Gradient.lean`) differentiate the
typed expression of a program, so a custom operation gets its derivatives without a hand-written
backward pass. For a program `f` that reads `k` inputs, `f.tangent k` reads the inputs as
operands `0` to `k - 1` and their tangents as operands `k` to `2k - 1`, and computes the
derivative of every output in that direction. `f.gradient k j n` reads the cotangent of the `n`
outputs as operand `k` and computes the gradient in input `j`. Both are programs, so `run`
executes them on the CPU and, through the same emitter, on the GPU:

```lean
import TorchLean.CUDA.Kernel.Elab
import TorchLean.CUDA.Kernel.Gradient
import TorchLean.NN.Kernel.Tensor

open TorchLean Kernel

def quotient : Kernel.Program Float32 :=
  Program.of (fun (read : Kernel.Reader Float32) (i : UInt64) => (do
    let a ← read 0 i
    let b ← read 1 i
    pure (a * b / (a * a + 1)) : Except Kernel.Error Float32))

def gradientInA (a b cot : Tensor Float32 [16]) : IO (Tensor Float32 [16]) :=
  (quotient.gradient 2 0 16).run (.cons a (.cons b (.cons cot .nil))) [16]
```

At `a = -2`, `b = 2` and a cotangent of one, the entry of `gradientInA` is `-0.24000001`, and the
real gradient is `b (1 - a²) / (a² + 1)² = -0.24`. Read as reals, the gradient kernels of a
program compute the adjoint of the derivative of its map at every length, at every point near
which its outputs evaluate and where its expression is `Regular`, with no zero divisor and no tie
in a comparison (`Expr.map_gradient_eq_adjoint_withInputs` in `Map.lean`). The divisor `a² + 1` of
`quotient` is never zero, and the adjoint for `(a, b) ↦ a b / (a² + 1)` is `b (1 - a²) / (a² + 1)²`
in input 0 and `a / (a² + 1)` in input 1 times the cotangent
(`adjoint_fderiv_mul_div_mul_self_add_one_apply`).

### Construction and cost

The tangent follows the expression. A `let` binds the tangent next to its value, a conditional
keeps the primal predicate, a product or a quotient uses its rule in kernel arithmetic, a fused
multiply-add `x * y + z` has the tangent `x' * y + (x * y' + z')` as two fused multiply-adds, and a
fold carries a tangent accumulator. The tangent of a product copies both factors, so a chain of
`p` products, such as `x₁ x₂ ⋯ x_p` written left to right, has a tangent of `(p² + 5p) / 2`
arithmetic operations. Entry `a` of a gradient runs the tangent of every output with the tangent
of input `j` set to one at `a` and zero elsewhere. A gradient of `m` entries costs `m n` tangent
evaluations, and no tape is kept. A fold whose tangent reads its accumulator, such as a running
product or a body that binds a value of the accumulator with `let`, recomputes the accumulator at
each step, which makes its tangent quadratic in the count.

### Non-finite partial derivatives

In a binary format the zero tangents of the other entries do not make their terms vanish: a
partial derivative that is infinite or NaN times a zero tangent is NaN. So one such partial
derivative anywhere makes every entry of the gradient NaN. For `x * x` with one infinite entry
the tangent is right at every entry, and the gradient is NaN at every other entry. The same holds
for `1 / x` with one zero entry. The theorems below are about the reals, where every such term is
zero.

### Correctness over the reals

Over the reals, `Expr.hasFDerivAt_evalAt_tangent` in `Tangent/FDeriv.lean` proves that the
tangent computes the Fréchet derivative of the evaluation at a point where the evaluation
succeeds nearby and is regular: no scalar division has a zero divisor, and no scalar comparison
has equal operands unless both are constants. `Expr.gradient_eq_adjoint_withCoords` in
`Gradient/FDeriv.lean` proves that the gradient computes the adjoint of that derivative at the
cotangent, for any selection of input entries that move with the parameters; one input
(`Expr.gradient_eq_adjoint`) and every input (`_withInputs`) are two selections.
`Expr.map_gradient_eq_adjoint` and its variants in `Map.lean` prove the same of a program over
`Float32` or binary32 read as reals. A `Float32` run evaluates the same expressions with rounding,
and no theorem bounds its error. These theorems cover expressions without functions of one scalar
or tests (`Regular` is false at one), whose tangents `Program.tangent` still computes: the
absolute value and the square root by the rules of their CPU tape entries, `Context.sign x * dx`
and `dx / (2 |sqrt x|)`, and the other functions by their derivatives in kernel arithmetic.

## Pointwise kernels of the LibTorch backend

The buffer operations of the LibTorch backend that compute each entry from their operands' entries
at the same index, such as `Buffer.meanUpdate`, the extrema and comparisons, `relu`, `silu`,
`gelu`, `clamp` and their pullbacks, are written once each as a kernel program in
[`TorchLean/CUDA/LibTorch/Pointwise.lean`](../TorchLean/CUDA/LibTorch/Pointwise.lean), whose
formulas give each LibTorch operation of the composition they replace, in its order. `Program.of`
proves that each program's expression computes its formula (`Program.evalAt_eq_reference`).
`Pointwise.lean` (`Kernel.CUDA.emitPointwise`) emits the kernel of a pointwise expression, one that
reads its tensor inputs at the output index and its constant inputs, such as a weight, at index `0`
(`Expr.readsPointwise`, `Expr.eval_eq_of_readsPointwise`): the reads are direct, the constants are
kernel arguments, so one compiled kernel serves every value, and a second entry point computes the
outputs of a table of parts in one launch, as `Buffer.meanUpdates` does over the running means of a
model and `Buffer.adamSteps` over its parameters and their moments. These kernels render in `Dialect.native` with `vendor`, where the exponential, the
logarithms, `expm1`, the hyperbolic tangent and the trigonometric and hyperbolic functions are the
device's math library, as in the ATen kernels they replace. The text around the rendered
statements (the arguments, the constants' one-element arrays, the search of the parts table and
the store) is trusted: no theorem relates the whole kernel text to the expression.

Lean code of the LibTorch runtime runs the formulas of `Pointwise.fused` the same way, such as the
pullbacks of `exp` and `sin`, softplus, the binary cross-entropy of logits and the optimizers'
weighted square: `Pointwise.Fused.run` launches the kernel of the formula by its name
(`Buffer.pointwise`) on native buffers, and takes the formula's composition of buffer operations on
encoded ones, where an operation without encoded buffers raises its error. On binary16 and bfloat16 buffers a kernel is the binary32 one with its scalar type
replaced (`sixteen_source` in `csrc/libtorch/exact.cpp`): each operation computes in binary32 and
rounds once to the format, as ATen's operations do, and a selection copies the selected word.

`scripts/generate/pointwise.lean` writes the emitted kernels of every formula as
`csrc/libtorch/pointwise_kernels.h`, which the bridge compiles with NVRTC, and
`TorchLeanTest.CUDA.Pointwise` checks that the file is that emission and that every operation gives
its program's words on the CPU, or, where the program calls the device's math library, a
composition's, in the four native dtypes, at the formats' special words and at pseudo-random ones:
a word the program selects from its inputs must be that word, and a NaN an operation computed may
be any NaN. A fused formula is also compared with its own composition.

## Kernel families of the LibTorch backend

A buffer operation whose entries read other entries than their own is written once in
[`TorchLean/CUDA/LibTorch/Families.lean`](../TorchLean/CUDA/LibTorch/Families.lean) as a Lean
function generic in the scalar and in its shape, and `Program.of` gives its kernel program at
binary32 and binary64 with `Program.evalAt_eq_reference`. The families are an operation on two
broadcast operands read in place, in every native dtype
(`Buffer.broadcastBinary`: the bias of a linear layer, the row statistics of a softmax, a batch
normalization's scale and shift, a matrix product's table of products; each read is
`Tensor.broadcast`'s by `Broadcast.weightedIndex_reads` and `BroadcastShape.program_evalAt`, for the
axis maps that keep the operand's axes in order; the runtime makes no other, and a permuting one is
tested only), max
pooling and its pullback over up to
three spatial axes, and the log-softmax and the cross-entropy of logits along any axis with their
pullbacks. A max pool is one launch: each window's value by `Tensor.pool .max`'s rule and the two
halves of the offset of the cell it selects, as three planes of one output, which the node keeps
for its pullback, one launch that adds each input cell's cotangents in row-major window order from
`+0`. A log-softmax is two launches, the statistics of each fiber and then its entries, and so is
its pullback; a cross-entropy is two launches for the loss and two for both pullbacks.

The scans and the reductions along an axis are families too, and they keep the order the program
declares, except that a sum in the left fold is ATen's: no kernel adds with a floating-point atomic,
so the words never depend on thread timing. [The GPU
page](https://lean-dojo.github.io/TorchLean/cuda/#scans-sorts-and-sums) has their times next to
PyTorch's. A cumulative sum or product in the left fold or in any order `blocked w` is two launches:
the carries of chunks of about `√n` positions, each the order's fold of the positions before its
chunk, then the entries, each from its chunk's carry with the blocks of its chunk and its own
partial block. Every combination is one the order makes, so every entry has the rule's bits, and no
thread folds more than a chunk past what it reads. The cumulative sum's pullback is the same two
launches from the last index down, and the product's is one launch of `Tensor.cumprodBackward`'s
folds. A sum or mean in an order `blocked w` is two launches, the partial of each block and then
each fiber's chain of partials from `+0`, the tree of `ReduceOrder.blocks`. These scans and sums run
in every native dtype. In the order `pairwise` a sum is a native kernel of the LibTorch bridge
(`Buffer.reducePairwise`, trusted, compared with the CPU by `TorchLeanTest.CUDA.Parity`) that
computes the balanced tree eight levels a launch, every node from its two children in the tree's
order, and in an order `grid w c` (the default `cudaTree` is `grid 256 65535`) another one
(`Buffer.reduceGrid`) that runs `gridEval`'s passes as one tree, up to 16 levels a launch, with or
without deterministic algorithms. Every other order runs its tree as a program of one thread a fiber
(`Buffer.reduceTree`). The left fold keeps ATen's sum, in its implementation-defined order. Axes
that follow each other are read in place as one, and others are first moved behind the kept ones. A
sum in a declared order of a buffer in a configured format has no kernel. The orders whose prefixes
each have a tree of their own (`pairwise`, `halving`, `split`, `stride`, `ofTree`, `reverse`,
`grid`) have no scan kernel. A cumulative sum runs in the native scan of the bridge
(`Buffer.cumsumAxis`), which gives the same bits in parallel along a long fiber: each part of the
fiber is folded from 32 candidate starting values at once, and
`Tensor.ReduceOrder.fold_blocked_eq_of_chain` proves that the parts whose candidates match join into
the fold of the declared order.

A kernel of a family reads its inputs directly.
[`Families.lean`](../TorchLean/CUDA/Kernel/Families.lean) bounds each read once, for every
expression: `Expr.indexBound` bounds an index expression from the
bounds of the variables in scope (a constant, a sum and a product that do not wrap, a quotient and
a remainder by a constant, a conditional, a `let`), `Expr.readsWithin` checks that every read is
below its input's length, a fold's index below its count, and `Expr.fits_of_readsWithin` is the
certificate of direct reads (`Expr.Fits`) that follows. `Kernel.CUDA.direct` runs the check at the
call's shape and renders the expression as the thread kernel of `CUDA.Thread.source`, one thread
per output entry. The native code keeps the kernel of each shape under its key, so Lean generates
it once per shape, and launches it with no bounds record to read back. A kernel that compares an
index with a number it stored reads the index from two tables the native code keeps on the device,
`i / 2 ^ 16` and `i % 2 ^ 16`, exact in binary32 and binary64 for every index of a buffer.

A composite of the tape can also be a graph of primitives with one output:
`LibTorch.Region.family` ([`Region.lean`](../TorchLean/NN/LibTorch/Region.lean)) makes a kernel
family from its entry (`IR.Graph.entry?`), which computes the graph's output
(`IR.Graph.entry?_sound`). The input gradient of layer normalization is one: the row differential
from the two row means (`IR.rowDifferentialGraph`), in one launch. The sums stay LibTorch's, which
run a block of threads a row, where a kernel of one thread per entry folds each row alone.

The broadcasts and the pools compute the words of the compositions they replace: the broadcasts the
same operations on the same entries, the pool the rule's selection, `+0` above `-0` and the last
NaN of a window, with the pullback's sums in the order of ATen's. The rows compute the rules'
formulas (`LogSoftmax.vec`, `LogSoftmax.vecBackward`, `Tensor.crossEntropy .logits` with
`LogSoftmax.twoLevelVec` and its pullbacks) with the device's `exp`, `log1p` and `expm1`, and every
sum adds from `+0` in the rule's order, a fiber's classes in order and the loss's terms in row-major
order, so their words are the same on every run and on every split of the rows into batches. The two-level normalizer takes the
`log1p` of its inner sum unscaled, where `LogSoftmax.log1pSum` rescales a sum that overflows. The
binary16 and bfloat16 buffers and the encoded ones take the compositions.

`TorchLeanTest.CUDA.Generated` compares every family on the device with its program on the CPU,
word for word for the broadcasts and the pools, and within the math library's differences for the
rows, and `TorchLeanTest.CUDA.Launches` counts the launches of each call and checks that the rows'
words do not depend on the run or the batch.

## Tables

`Table.lean` lets a kernel compute a unary function of a scalar type of at most `Table.maxWidth`
bits by a binary search over keys, unrolled into loads and comparisons. `Table.make A f` evaluates
`f` at every word of the type and returns a table only when the table gives `f` at every word, bit
for bit (`Table.check_sound`). A `Table.Of A f` carries that proof, and `Table.Of.eval_apply`
shows that the table, with its keys and values read from two inputs of the kernel, computes `f`
inside any kernel expression. In an IEEE format a table of FloatLib's `exp`, `expm1`, `log` or
`logp1` gives the exact result rounded once to nearest at a finite argument in the domain whose
result is below the overflow threshold (`Table.Of.toReal_exp`, `Table.Of.toReal_expm1`,
`Table.Of.toReal_log`, `Table.Of.toReal_logp1`). `Table.maxWidth` is 20, so the 8-bit formats,
binary16 and bfloat16 can have tables, and binary32 and binary64 get none. Functions whose results
at the NaNs and zeros take none of the forms of `Table.Special`, such as the absolute value, get no
table either. `Table.Of.runDevice` runs the kernel of a table over an array on the GPU.

## Correctness theorems

### From source to emitted text

`Program.evalAt_eq_reference` connects recognized source to typed expression evaluation.
`Target.eval_lower` proves that structured lowering preserves it, failed reads, lazy branches and
sequential accumulation included. The allocation of named variables and the semantics of the
emitted statements are checked in `Emit/Correctness.lean`, `Emit/Statement.lean` and
`Emit/Source.lean`. The native-dialect source theorem `denotes_emit` covers the signature, the
output guard and the final write, for any scalar arithmetic and for input buffers whose reads are
bounds-checked loads. It uses only Lean's standard axioms. Configured formats reuse that renderer,
and their bundled CUDA arithmetic has no Lean proof.

### Thread programs

A thread program (`Thread.lean`) computes several outputs per thread: kernel-expression bindings,
loops whose state is a tuple of scalars, and a store (`Thread.Store`). The `identity` store writes
its one slot at the thread's index, and a `masked` store writes each slot whose mask holds at its
address.

`TorchLean.Kernel.CUDA.Thread.render` is the one renderer of direct-read kernels. It emits a thread
program with direct loads, without bounds checks, when a certificate (`Thread.Program.Fits`) shows
that no read leaves inputs of the lengths it names, and each thread returns before its body unless
the launch fits those lengths. `TorchLean.Kernel.CUDA.Thread.eval_lowerProgram` proves that its
named statements compute the program, and `TorchLean.Kernel.CUDA.Thread.denotes_source` that the
emitted text stores what `Program.run` stores, with checked reads, for every store, under that
certificate alone.

The launch builder `TorchLean.Kernel.CUDA.Thread.source` is that text for a program that also has
a certificate of a fresh output (`Thread.Program.Owns`): the threads below the launch's count store
every output index below the output's count exactly once, so the native code may allocate the
output uninitialized (`TorchLean.Kernel.CUDA.Thread.launch_owns`; `Thread.perm_range_of_owner`
builds the certificate from a one-owner-per-index argument, and `Thread.Program.owns_ofExpr` is the
certificate of an expression). The program of one expression (`Program.ofExpr`) has the identity
store, so its kernel keeps the scalar result type and writes `output[index]`;
`TorchLean.Kernel.CUDA.Thread.denotes_ofExpr` is that case, for every expression with a
certificate (`Kernel.Expr.Fits`).

The thread entry-point theorems (`Thread.denotes_source`, `denotes_ofExpr`) state their meanings as
`TorchLean.Kernel.CUDA.guarded`, and the proofs about one such kernel make their case split once,
through `TorchLean.Kernel.CUDA.guarded_fits_congr`; `denotes_emit`, the block theorems and
`Row.denotes_emit` state their own case splits.

`Matmul/Tiled.lean` writes the reproducible product this way, a tile of entries per thread, and
proves that each thread stores its entries with the bits of `kernelEntry`
(`TorchLean.Kernel.Matmul.Tiled.source_denotes`) and that its threads store every entry exactly once
(`TorchLean.Kernel.Matmul.Tiled.owns`), the certificate its source takes.

### Block programs

A block program (`Block.lean`) runs the threads of a GPU block together, as many as its `lanes`, in
rounds: every thread stages values of the inputs into shared arrays, a barrier publishes them,
every thread computes from the shared arrays, which nothing writes then, and a second barrier ends
the round. No thread returns after the guard; a thread with nothing to do masks its writes and
stores. Writes to distinct slots leave the same shared contents in any order
(`TorchLean.Kernel.Block.apply_perm`), so however the lanes of a phase interleave such writes, they
stage the same values (`TorchLean.Kernel.Block.Interleaving.apply`).

`Emit/Block.lean` lowers a block program to one kernel, whose guard requires blocks of the
program's lanes and whose source carries them to the native launch
(`TorchLean.Kernel.CUDA.Source.lanes`). It proves that the kernel's text has the block-level
semantics of its named statements (`TorchLean.Kernel.CUDA.Block.denotes_source`,
`TorchLean.Kernel.CUDA.Block.run_full`). As for a thread kernel, its text (`Block.render`) takes a
certificate of direct reads (`Block.Program.Fits`), and its launch builder (`Block.source`) also
takes a certificate of a fresh output (`Block.Program.Owns`).

`Matmul/Staged.lean` writes the reproducible product this way, a `64 × 64` tile per block of 256
lanes:

- the staging lemma (`TorchLean.Kernel.Matmul.Staged.apply_blockWrites`) gives each shared slot of
  a round's `64 × 32` terms the value of the input read at its clamped address;
- the writes of a phase go to distinct slots
  (`TorchLean.Kernel.Matmul.Staged.disjointWrites_blockWrites`);
- every store is `kernelEntry` at its output index (`TorchLean.Kernel.Matmul.Staged.runBlock_eq`,
  `TorchLean.Kernel.Matmul.Staged.source_denotes`);
- its blocks store every entry exactly once (`TorchLean.Kernel.Matmul.Staged.owns`).

### Choosing a matrix-product kernel

`Matmul/Launch.lean` picks one of the three kernels (one thread per entry, tiled, staged) by shape
(`TorchLean.Kernel.Matmul.Variant.choose`) and returns it with its thread count, its output entries
and its inputs' extents (`TorchLean.Kernel.Matmul.launch`), which the native code checks before it
launches into an uninitialized output. `TorchLean.Kernel.Matmul.exists_source_of_launch_eq_ok` says
which of the three theorems gives the meaning of its text.

### The product against a spec with fused products

`Matmul/Spec.lean` proves that what the three kernels write is a result that the spec of the
operator allows when products may be fused. Every launch writes `entryAt q` at each index `q` it
stores (`TorchLean.Kernel.Matmul.launch_writes`, the three `source_denotes` together). That entry is
the dot product along the kernel's tree, `TorchLean.Kernel.Matmul.witness k`: blocks of 32 terms,
each a chain of fused multiply-adds from zero, then the block partials from left to right
(`TorchLean.Kernel.Matmul.entryAt_eq_eval`). So for an operator whose dot products the problem
reads (`Problem.Reads`: `Op.matmul` and `Op.contract` on operands laid out as the problem reads
them), the output of those entries is one that `Op.allowedWith (Op.dotSpec acc) C` allows for every
`C` that admits the kernel's choice, the tree's order with fused products
(`TorchLean.Kernel.Matmul.refines_dotSpec`; `TorchLean.Kernel.Matmul.source_refines_spec` at
`Float32` and `Float` with the device's arithmetic). The tree reads the zero once per block, so a
spec admits it under the `anyStart` orders and not under the covering ones.
`TorchLeanTest/GPU/MatmulSpec.lean` runs each kernel on a GPU and checks the runs against such a
spec with the witness checker, and checks that the spec with rounded products refuses the runs
where fusing changes the result.

## Trust boundaries

The correctness theorems are about the emitted source text and its semantics. They say nothing
about NVIDIA's or AMD's compiler, physical memory, GPU execution or LibTorch. In particular:

- That `__syncthreads()` is a barrier of the whole block that makes the shared writes before it
  visible after it is the contract of CUDA and HIP, not proved.
- The device arithmetic of configured formats is tested against FloatLib and has no Lean proof.
- A table's device run (`Table.Of.runDevice`) is trusted like the other launches.
- The device's absolute value and square root, rounded once, are trusted to be IEEE 754's, which
  `ScalarFormat.arithmetic` computes, and so are its NaN test and its sign of a number, which is
  `false` at a NaN, whose sign IEEE 754 leaves to the implementation where an operation produced
  it. The math library's functions in the pointwise kernels of the LibTorch backend are trusted to
  be the functions ATen's kernels call.
- A `Program` built by hand around a `Scalar` dictionary other than TorchLean's own has no proof
  of its device implementation.
- Native error recording and concurrent execution are external trust boundaries.

The runtime keeps borrowed inputs alive and reads the bounds record before returning an output,
except for the reproducible matrix product, whose reads are certified and whose launch skips the
error-record readback. It caches up to 1024 loaded modules per process, and at most 256 MiB of
their sources and machine code, or the newest module alone when it has more, and keeps compiled
machine code on disk for later processes, keyed by the compiler, its options, the architecture and
the source ([`csrc/libtorch/README.md`](../csrc/libtorch/README.md)). The cached files are trusted
as the compiler's output is.

## Related designs

Related embedded and functional compiler designs include
[Accelerate](https://www.acceleratehs.org/documentation/users-guide/language.html),
[Futhark](https://futhark-lang.org/publications/pldi17.pdf) and
[Dex](https://arxiv.org/abs/2104.05372). GPU compilation uses
[NVIDIA NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) and
[AMD hipRTC](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html).
