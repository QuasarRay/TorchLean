# TorchLean Trust Boundaries

Throughout TorchLean we distinguish between what we've proved in Lean, what we've checked on
particular inputs and what we assume about external tools and runtimes. Lean's kernel checks the
definitions and proofs. Below we describe the assumptions we make for each part of the library and
the tests we run against other implementations. A module of `TorchLeanTest` named here that this
repository does not hold is in our private test suite
([`TorchLeanTest/README.md`](../TorchLeanTest/README.md)).

## The trust ledger

What would we have to believe besides Lean's kernel to believe a run? In TorchLean that's a list, and
the build writes it. Every declaration that compiles to code Lean doesn't check carries an attribute
that says why we trust it and, when there is one, which Lean function it's supposed to compute:

```text
@[never_extract, extern "torchlean_cuda_buffer_sort_axis", trusted device Tensor.sort]
```

The reason is one of eight words, and [Native declarations](#native-declarations) lists every
declaration under its reason. The lint generates that list, and it fails when a declaration has no
reason or when the list is out of date, so nobody can add native code quietly. Most of the entries are
CUDA kernels and calls into LibTorch. The list is about native code. The one place where our own Lean
code runs in place of a rule without a proof is the Fourier transform on the CPU, which
[has its own section](#the-host-fourier-transforms). A theorem about a graph never depends on this list. A claim
about what a GPU returned does.

![The number of declarations that Lean does not check, by reason: 145 kernels and device operations, 50 of the runtime, 22 copies between memories, 14 C loops on the CPU, 9 of the operating system, 8 recorded device calls, 6 kernels generated from Lean and 1 run of Lean's evaluator in a command.](figures/trust-ledger.svg)

## Levels of assurance

| Layer | Example | Assurance |
| --- | --- | --- |
| Lean theorem | graph semantics, IR shape soundness, lowered-tape backward pass | proved: checked by Lean's kernel |
| Executable checker | certificate parser, backend contract check | checked: a Lean program decides it; proved sound only where a soundness theorem is named |
| Prop-valued contract | agreement between two independent semantics | assumed: a hypothesis the caller supplies |
| FFI/native runtime | LibTorch ATen, CUDA and HIP libraries, host tensor kernels | trusted: not proved; regression suites test parts of it |
| External producer | Python, Julia, alpha-beta-CROWN | untrusted: produces artifacts Lean may check |

The last column uses these words in one sense each. A result is *proved* when a Lean theorem states
it and `#print axioms` shows no axiom beyond `propext`, `Classical.choice` and `Quot.sound`. It is
*checked* when an executable Lean procedure decided it on the given data, and *tested* when a
regression test compared outputs on fixtures. It is *assumed* when it is the hypothesis of a theorem
and *trusted* when no Lean statement covers it. An *untrusted* producer's output enters a claim only
through a Lean check. A successful command, an accepted artifact and a proof are different results,
so a correctness claim cites the applicable theorem and its hypotheses, the checker predicate, or
the native validation evidence.

### Graph semantics and control flow

Two theorem families anchor the first row. `Graph.run_ports` in `TorchLean/NN/IR/Eval.lean` proves
that entry `j` of a successful run of a graph of registered operators (`Graph.run`) is at the ports
of node `j`, so every value has the element sort and shape its node declares. It needs no
shape-check premise, because each operator is typed by its ports and `Node.eval` reads a graph input
or constant at its node's port. `Node.eval_ports` is the per-node fact behind it. These graphs are
the graph IR (`IR.Graph`, run by `Graph.run` and `Graph.eval`). Results about them are forward
statements, and the autograd theorems are about the proof-layer `Graph`. A replay of a graph under
the checked pure interpreter, at a scalar without differentiation metadata and with no program for
a custom node, succeeds exactly where `Graph.run` does, with the same values (`IR.Replay.run_rel` in
`TorchLean/NN/IR/Replay.lean`), so an imported model's `Imported.eval` is `Graph.eval` of its
graph (`Imported.eval_eq_ok_iff`), and the model of a capture document evaluates on its initial
state as the document's graph, on inputs at no frozen or detached port (`Imported.eval_ofDocument`).
A model lifted from any other bundle does so where every read of one slot gives one tensor and the
payload has no custom program (`Imported.eval_lift`, from `LoweredGraph.run_lift`). A replay on an
eager tape or on CUDA has no such theorem: there the operators are trusted as everywhere else. The branches and loops over
them (`IR.Flow` in `TorchLean/NN/IR/Flow.lean`) are total, with the fuel of a `while` loop a
parameter of `Flow.eval`, and their theorems are forward statements too: a `scan` of `n` equals its
body unrolled `n` times in every language, and in every language whose blocks only succeed or fail
(`Except String`), as graphs' does, `cond` equals the evaluation of every branch wherever all
branches are defined, and a `while` that stops after `k` iterations equals its body unrolled `k`
times when `k` is at most its fuel. The checker runs flows of typed programs, which also merge
conversion flags, and for them only the `scan` theorem is proved. The JAX importer decides at
capture what it can, a `scan` and a `cond` or `while` that reads only values known at capture, and
lowers it to straight-line steps, so its flows are a `cond` or `while` that it does not decide,
and a `scan` that holds one where every iteration would be imported alike, as one `Flow.scan`;
the PyTorch importer writes flows for `torch.cond`, `while_loop` and a `map` whose body does not
draw from TorchLean's generator (it unrolls one that does). Both drop what gives no
value the program returns before they write a flow (`_flow.prune`). Nothing proves either to be a
translation of the frameworks'. A flow's tangent or roundoff bound is its run in a dual language,
and `Flow.Follows.eval` in `TorchLean/NN/IR/Flow/Follows.lean` proves for every flow that wherever
that run succeeds, it tracks the flow along a filter, given that the blocks, indices and tests of
the two languages are related (`Flow.Follows`). Only the real-arithmetic language `Flow.Reals` is
proved to satisfy that: with tangents near a point (`Flow.Reals.dual_follows`), and with error
bounds under every rounding `rnd` with `|rnd z - z| ≤ err z` (`Flow.Reals.rounded_follows`), so its
flows are the ones with derivatives and roundoff bounds. FloatLib's `roundAt` is such a rounding; it
has no largest exponent, so these bounds do not cover overflow. A straight-line IR graph has a
reverse-mode theorem through its typed view (`IR.Graph.typedWith` in `TorchLean/NN/IR/Typed.lean`,
the graph replayed into the typed graph builder). Where the view is the typed graph `G`, its
forward is `Graph.eval` wherever that succeeds (`Graph.typedWith_forward`, at a scalar that detaches
nothing), and over `ℝ`, where every operator is smooth (`Graph.Smooth`) and reads its inputs with
their tangents (`Graph.ReadsLive`), `G` is a smooth graph, so its reverse pass is the adjoint of the
derivative of its output (`Graph.typedWith_vjp_eq_fderiv`, and `Graph.typed_vjp_eq_fderiv` stated on
`Graph.eval`). Graphs with custom nodes or with outputs other than one value have no typed view.
The forward mode of a graph with a typed view is proved for its tangent graph (`Graph.tangent_jvp` in
`TorchLean/NN/IR/Typed/Tangent.lean`): where the tangent rule of every operator agrees with its
forward-mode rule (`Tangent.RuleAgrees`) and the seeds sit at input nodes and read the inputs'
tangents, the tangent outputs of `Graph.tangent` are the JVP of the typed view, and over `ℝ`, where
every node of the view has its derivative where it runs (`Tape.GraphData.FDerivCorrectAt`), the
derivative of `Graph.eval`'s output along those tangents (`Graph.tangent_eq_fderiv`). The agreement
is proved over `ℝ` for `add`, `sub`, `neg`, `mul`, `log`, `sin`, `cos`, `reciprocal` and
`straightThrough`; the other rules of `Tangent.rule` have no agreement theorem, and at a
floating-point scalar the rules differ from the forward-mode rules (`Tangent.rule`). Flows of IR
graphs have no tangent or roundoff theorem: no `Flow.Follows` instance covers graph blocks, and none
bounds the rounding error of `Graph.eval`. `#roundoff_coverage` analyzes registered operators and tape
constructors, so it has no rows for flow nodes.

The names of a program's steps (`IR.Names`, [IR.md](IR.md#names)) are trusted metadata. A capture
writes what its frontend records (`nn_module_stack`, the name stack, the location, the ONNX node
name), and nothing checks that a name says where a step came from. No check, load or run reads
names, so a wrong name changes no result; it can only point a scope of a spec at the wrong steps.
In Lean code the recorder's names are the `let`s and definitions it recorded and the layer indices
of a sequential model. A claim about a Lean function or model is about the graph it records, which
the claim's statement holds, names included, with the kernel's theorem that the graph computes the
function, so nothing about that link is trusted.

The `certify` request is proved sound for the Lean definitions it runs
(`Witness.checkDocument_sound`): a document it accepts loads, and its reference outputs match
outputs the program allows on the reference runtime under the given choices. A witness is producer
data that the check reads, never trusts: a wrong order, schedule or output makes the check fail, and
can't make a wrong result pass. The theorem is about the binary reference runtime, not a native
kernel or the reals. The executable runs compiled code, so it trusts Lean's compiler and runtime,
`Lean.Json.parse` for a document's text and the executable replacements of its imports
([Lean axioms and hidden implementations](#lean-axioms-and-hidden-implementations)). A
document's account of what ran, and the settings a run records (`Capture.Settings`), are the
producer's: no check reads the settings. A witnessed dot tree with fused products and an accumulator
format are producer data too: the check recomputes every entry along the tree with FloatLib's
configured arithmetic, the accumulator's operations and its conversions to nearest
(`Witness.accumulators`), and checks the tree in linear time (`Op.invokeDot`), so a wrong tree,
format or entry fails and can't make a result pass. Where the choices admit fused products or other
accumulator formats is the spec's, read from the choices document (`IR.Choices.Entry`).

The conformance kit (`TorchLean/Verify/Conformance.lean`) is test data: each case says which report
this checker gives on one document, and a passing case proves nothing about other documents.
`torchlean_check --kit` runs every case before it writes it, so a written kit holds the reports of
the checker that wrote it. `TorchLeanTest/Verification/Kernel.lean` proves two of its runs certified in
Lean's kernel (`decide +kernel` on `Witness.check` of runs written as Lean terms), which trusts the
kernel and none of the compiled code, `Lean.Json.parse` or the executable replacements above.

### Forward mode over an interpreter

`Dual.M` (`TorchLean/NN/Dual/Ops.lean`) runs a program over dual tensors of any interpreter, and
`autograd.Model.jetRef`, `derivativeRef` and `Dual.coefficients` give the input derivatives of a
model or program through it, the derivatives a training loss takes on an eager session, CUDA
included. Each operator's tangent is its forward rule in `IR.Tangent.rule`, the rules of
`Graph.tangent`, replayed through the interpreter (`IR.Replay.run`). No theorem relates a run of
`Dual.M` to a derivative: `TorchLean/NN/IR/TangentEval.lean` proves the nodes of single rules, and
`TorchLeanTest.Models.InputDerivatives` and the PINN checks of
`TorchLeanTest.Examples.Operators` compare the results with the proved host transforms
(`autograd.Model.derivative_eq`, `derivativeBackward_eq_adjoint_iteratedFDeriv`) in binary128 on
the CPU and binary64 on CUDA. On CUDA the native execution of the replayed operators is trusted as
for every other CUDA operator.

### Tape lowering and backward passes

`GraphData.toTape` in `TorchLean/NN/TypedGraph.lean` lowers a proof-carrying `Graph` to the
executable tape, with forward and backward correspondence theorems in
`TorchLean/NN/Tape/Lowering.lean` and `TorchLean/NN/Tape/Lowering/`. The backward chain ends in
`Graph.backwardDenseAll_eq_fderiv` in `TorchLean/NN/Tape/Lowering/BackwardDenseGraph.lean`:
`Tape.backwardDenseAll` on the lowered tape succeeds and returns `backpropAllCtx` of the one-hot
seed. Over `ℝ`, given a correct derivative of every node at the values the forward pass reaches
(`GraphData.FDerivCorrectAt`), the input block of that context is the adjoint of the Fréchet
derivative of the forward map. No runtime path sweeps a lowered tape. The CPU eager tape that
`Tape.apply` records is linked per node (`TorchLean/NN/Tape/Apply/Correctness.lean`) and, for
layer normalization of a matrix, by `LayerNorm.eager_backward_eq_fderiv` in
`TorchLean/NN/Norm/LayerNorm/Eager.lean`. The checked typed-graph pullback is covered end to end
by `vjpChecked_eq_fderiv` in `TorchLean/NN/TypedGraph/WithData/Checked.lean`. Both families are
about the exact tape and spec models at the given carrier. Neither says anything about `Float`
rounding, compiled code or CUDA.

### Local derivative certificates

The local rules carry certificates over `ℝ`, which `@[op_cert]` registers and `#op_certs` lists. A
`derivative` certificate says that, at the points its hypotheses name, the stored backward is the
adjoint of the Fréchet derivative of the forward in all the value inputs together.
For `igamma` and `igammac` (`Op.special`) the hypotheses hold where both arguments are positive, for
`betainc` at `(a, b, x)` with `a` and `b` positive and `x ∈ (0, 1)`, and for `zeta` at `(s, q)` with
`s > 1` and `q > 0`.
`cat` has `Op.cat_backward_eq_adjoint`, and the pullback that a custom operation supplies claims
no derivative. At kinks, `convention` certificates state the stored backward at every input.
At the samples of the attributes, `scripts/checks/Library.lean` fails when a gradient of a value
input has no `derivative` certificate, unless the operator's rule says its backward is a chosen
surrogate (`Op.Rule.surrogate`), as that of `straightThrough` does. The check takes
the exponent of `pow` frozen and live, and a live exponent is a value input too
(`Op.pow_live_backward_eq_adjoint`). For that kind, the attribute checks the statement against one
proposition, `TorchLean.DerivCert f x δ v`: the operator's forward `f` in the listed inputs is
differentiable at the point `x`, and `v`, the stored backward of `δ`, is the adjoint of its
derivative. Meta code in `TorchLean/Tensor/Op/Cert.lean` builds that proposition from the
operator's rule, and the kernel checks that the statement is it.
Every other variable of the statement must be an argument of the operator or a proposition. The
attribute rejects a proposition, a proof the operator takes included, that mentions `δ`, is `False`,
is an equation with a varying input as one side or mentions no variable, and propositions that
`simp_all` or `omega` refutes together. No theorem shows that the other premises can hold, and a
premise from which such an equation follows without being one passes. The library check counts a
certificate as covering a gradient only when it leaves every argument of the operator a distinct
variable. For the other kinds the attribute checks only that the statement mentions the operator's
rule. `op_deriv` in `TorchLean/NN/Tactic/OpDeriv.lean` proves statements of the same form for
programs outside the table. Its proofs go through Lean's kernel, so the tactic can fail on a true
goal but cannot prove a false one. No theorem bounds the rounding of a stored backward in `Float` or
`Float32`.

### Kernel capsules and backend selection

The backend planner and capsule vocabulary are documented in the
[Installation guide](https://lean-dojo.github.io/TorchLean/installation/#from-a-model-to-a-kernel).
A kernel capsule (`TorchLean.Backend.KernelCapsule`) names one registered operator (its
`Op.encode` record, attributes included), a provider and a device. It states a trust level
(`checked` or `trustedExternal`), a VJP mode and a reduction-order policy, and it carries four
contract descriptors: shape, layout, value and VJP. Each descriptor pairs a structured claim with
its evidence: a shared canonical definition, a runtime guard, a regression suite, a named trusted
boundary or not applicable. The planner selects a capsule only when its device, provider
preference, VJP mode and trust level fit the profile and each descriptor states the claim its field
advertises. The contract check (`checkContracts` in `TorchLean/NN/Backend/ContractCheck.lean`,
returning a `Contract.Check`) then confirms that no selected descriptor rests on a trusted boundary
unless the profile's assurance policy allows trusted-boundary evidence. Implementation tables may
extend a backend profile, but every capsule they offer passes through the same selection and
contract check.

The eager runtime (`Session.apply`) runs an operator's CUDA entry in `LibTorch.OpKernel.ofOp` under
a selected capsule only when the entry's own capsule names the same operator, provider and device
(`KernelCapsule.isImplementationOf`). Under a reference CPU capsule it runs the operator's rule
`Op.rule?` on the CPU tape. A backend report therefore cannot name one provider while its dispatch
branch runs another. The check compares those labels only. The entry's arithmetic, FFI code,
compiler output, driver and hardware rest on the evidence and trust level the capsule states. CUDA
primitives are registered under `Provider.libTorch`, with names such as `libtorch.matmul`. GPU
multi-head attention has one implementation, `libtorch.multihead_attention`, which composes the
forward pass and the local VJP in Lean over LibTorch numerical primitives. Scaled dot-product
attention is recorded as the scaled score product, reading the key transposed, followed by the
rest of attention (row softmax, an optional multiplier and the product with the values) under
`libtorch.attention`.

The default `libTorchCUDA` profile prefers LibTorch and keeps TorchLean's global tape. It admits
the recorded LibTorch trust boundaries of operations without CUDA parity checks. The strict
`checkedCUDA` profile rejects those untested capsules and requires runtime guards and named
regression evidence. A `checked` classification does not put LibTorch inside Lean's proof
kernel. Likewise, `KernelPlan.isUsingTrustedExternal = false` means no capsule has the
`trustedExternal` classification. It does not mean that no foreign code runs. A descriptor that
names a regression suite records which validation is required. It is neither a proof nor the stored
result of a particular test run.

### GPU admission runs

`Backend.Admission.runs` (`TorchLean/NN/Backend/Admission.lean`) records the runs of the checks of
`gpu_checks list`, one per backend, a backend being the GPU runtime with its release, such as
`HIP 7.2`, or `CPU` for LibTorch's CPU device, and the torch release, as the bridge reports them.
There are three. On the CPU with torch 2.13.0, an Intel Xeon Platinum 8275CL with glibc 2.34 passed
19 of 19 checks. On CUDA 13.0 with torch 2.13.0, an NVIDIA A100-SXM4-80GB passed 38 of 38 checks. On
HIP 7.2 with torch 2.13.0, an AMD Instinct MI355X (gfx950, ROCm 7.2.4) passed 36 of 37: the failed
`numerics` check found that ROCm's cross-entropy (`libtorch.cross_entropy`) returns zero where
TorchLean's semantics give the least subnormal number. That run refuses nothing, so ATen's
cross-entropy runs on AMD GPUs, and its loss there agrees with TorchLean's semantics only outside
that subnormal tail. A run can refuse capsules: a CUDA session (an AMD GPU is a `cuda` device too)
or a `libTorch` session adds its backend's refusals when it opens, and selection doesn't use a
refused capsule (`Availability.admitsCapsule`), so its operator runs on TorchLean's generated entry
(`LibTorch.OpKernel.generated`) or fails to select, with the refusal in the message. A backend with
no run of its own warns once and takes the refusals of the runs of its runtime, `CUDA`, `HIP` or
`CPU`. A run records the counts of its checks and the capsules they refuse, not the capsules that
passed, so a capsule added after the run is admitted too, and admission is no record that a capsule
passed.

## Lean axioms and hidden implementations

TorchLean declares no custom Lean axioms. The CUDA handle type `Buffer` is the carrier of
`TorchLean.LibTorch.BufferPointed`, an opaque `NonemptyType` in
`TorchLean/CUDA/LibTorch/Trusted.lean`, so its `Nonempty` instance comes from that value
with no asserted proposition. The instance lets compiled extern functions return buffers. It
allocates nothing and proves nothing about native memory.

Opaque definitions and executable replacements are not axioms, but an audit has to find them too.
Every declaration of the libraries with an unchecked executable replacement, `@[extern]` or
`@[implemented_by]`, carries `@[trusted reason function]` (`TorchLean/Tensor/Trust.lean`): why its
compiled code is trusted and the Lean function that code is trusted to compute.
[Native declarations](#native-declarations) lists every one of them, generated from these
attributes, and `scripts/lake.sh lint` fails when a declaration with `@[extern]` or
`@[implemented_by]` has no `@[trusted]`, when the function it names does not resolve, or when that
section is not what the attributes give. The replacements that Lean writes itself, the `ctorIdx`
of each inductive type, are Lean's and not listed; an `unsafe` term, which no attribute can
describe, fails the lint. The command below finds axioms, opaque definitions, both
kinds of unchecked executable replacement and the checked ones (`@[csimp]`):

```bash
rg -n "\\bopaque\\b|\\baxiom\\b|@\\[implemented_by|\\bextern \"|@\\[csimp" -g'*.lean' \
  TorchLean TorchLeanExamples TorchLeanTest
```

For any theorem used in a claim, `#print axioms theoremName` reports its transitive logical
dependencies. `scripts/lake.sh lint` runs the same check on every theorem of the modules under
`TorchLean/`, `TorchLeanExamples/` and `TorchLeanTest/`, private and generated theorems included,
and fails unless each depends on at most `propext`, `Classical.choice` and `Quot.sound`. The file
that runs it, `scripts/checks/Library.lean`, leaves out the root modules of the executables.

A `roundoff theorem` or `roundoff mixed theorem` declaration states the bound that the analysis
infers from the code, so its statement appears nowhere in the source, and `#check` prints it. Lean
checks the proof, but the build doesn't compare the bound with an earlier one: a change to the code
or to FloatLib's rules can loosen it without failing the build. The lint does not compare bounds
with earlier ones either.

`#roundoff_coverage` records the outcome of each route's analysis: proved, conditional, unsupported
or failed. A reference that branches on a comparison of computed scalars depends on the rounded
computation, so its outcome carries a caveat. `scripts/lake.sh lint` compares the outcome of every
analysis with the baseline `scripts/checks/roundoff_outcomes.tsv` and
fails on any difference: a proved result that becomes conditional, unsupported or failed, an
analysis that no longer runs, another changed outcome or a new analysis. A commit that changes
outcomes writes the baseline again (`TORCHLEAN_WRITE_ROUNDOFF=1 scripts/lake.sh lint`), so the
change is in its diff. Some decisions of the analysis depend on heartbeat counts, so a lost proof
can also come from a change elsewhere; the baseline makes it fail the lint either way. It records
outcomes only: a larger budget or another premise or caveat of a conditional result does not fail
the lint.

## Prop-valued contracts

Some contracts are declared as `class ... : Prop`, `structure ... : Prop` or `def ... : Prop`. They
are not axioms, and by themselves they add no kernel assumption: a theorem that uses one holds only
when the caller supplies the fields. We count them in the trust model anyway, because public theorem
names and docs should make those assumptions visible.

The main examples:

- The CROWN passes on graphs of registered operators (`TorchLean.CROWN.Op`) are proved at any
  scalar whose endpoint operations are lawful (`LawfulBoundOps`, `LawfulNonlinearBoundOps`):
  `Op.Directed.encloses_of_run` for interval propagation and
  `CROWN.BoundRun.outputBox_encloses_of_run` for the backward CROWN output box. The forward α-CROWN
  pass is proved over `ℝ` only, by `Op.Alpha.encloses_of_run`. A backend scalar without those
  instances needs its own proof of them. The executable output-box APIs seed propagation with the
  requested input region. The forward pass `Op.outputBoxAlphaCROWN?` reassociates affine
  coefficients in the scalar's own arithmetic, so it asks for an ordered field with the evidence
  `LawfulContext α` and runs at no rounded scalar. An exact-real transfer theorem
  alone does not justify such reassociation in binary32. The node-certificate verdict
  `TorchLean.Certificate.CROWNNode.check` decides by `FiniteArtifact.isAccepted`, and for
  linear/ReLU chains `TorchLean.Certificate.FiniteArtifact.isAccepted_graph_sound` proves the
  requested output inequalities of an artifact it accepts. The diagnostic
  `CROWNNode.replayDiagnostic` replays the forward α-CROWN pass in binary32, rounded to nearest,
  so a certificate that agrees with the replay need not enclose the graph, and agreement is not a
  safety verdict. The [Safety Verdicts](VERIFY.md#safety-verdicts) section of `docs/VERIFY.md`
  lists every public verdict and whether a theorem over `ℝ` backs it.
- `TorchLean.Lyapunov.Cert.ValidFor` is a substantive application contract: parsing endpoint
  values does not prove that they enclose the named Lyapunov function and orbital
  derivative.

## Executable replacements

`@[implemented_by]` gives a definition one logical body, which proofs and reduction see, and a
different compiled body for performance. Lean theorems are about the logical body, and applying them
to compiled results needs an argument that the two bodies agree.

The `Storage` instances of the packed `Float`, `Float32` and `UInt8` buffers in
`TorchLean/Tensor/Storage.lean` are built from core's `FloatArray` and `ByteArray` operations, and Lean proves the `Storage` laws
about them from core's definitions (for `FloatArray` through a private
`import all Init.Data.FloatArray.Basic`). The folds are proved equal to the array fold by
`FloatArray.foldlM_eq_foldlM_data` and `ByteArray.foldlM_eq_foldlM_data`, and the byte slice is one
`ByteArray.copySlice` call on the clamped interval, proved for all natural bounds by
`data_byteBufferAppendSlice`. What Lean does not check here is core's runtime: the C primitives
behind `FloatArray` and `ByteArray` and core's `implemented_by` loop for `foldlM`. Packed `Float`
slices and transposes run the C kernels described under [Native host tensors](#native-host-tensors),
and the checks in `TorchLeanTest.Tensor.Strided` compare the packed binary32 reads, pushes,
replacements, slices and transposes with those of the ordinary array of the values.

A `@[csimp]` theorem `@f = @fFast` also makes compiled code run `fFast`, but Lean checks that
equality, so theorems about `f` need no further agreement argument. The core tensor operations in
`TorchLean/Tensor/Rep/Pointwise.lean` take this form: the native loops and slice copies of the
constant tensor, stacking, `map`, `zipWith`, `zipWith3` and `unstack` are proved equal to their
logical definitions. The buffer operations they call on packed storage are those of the `Storage`
instances for `Float`, `Float32` and `UInt8` in `TorchLean/Tensor/Storage.lean`.
`TorchLean/Tensor/Factorization.lean` takes the same form: compiled code runs array functions for
Cholesky columns, the Cholesky solve and the ridge solve, whose factor loops run over the earlier
columns only, and for the tensor factor and the tensor ridge solve, which compute them once per
call, and the `@[csimp]` theorems `choleskyColumns_eq_choleskyColumnsFast`,
`choleskySolve_eq_choleskySolveFast`, `Factorization.solveRidge_eq_solveRidgeFast`,
`Tensor.cholesky_eq_choleskyFast` and `Tensor.solveRidge_eq_solveRidgeFast` prove each equal to its
logical definition on every scalar type with a `Context` instance, `Float` and `Float32` included.
The slot binder of generated kernels
(`Var.slot_eq_slotFast` and `Var.skip_eq_skipFast` in `TorchLean/CUDA/Kernel/Expr.lean`) and the
random draws (`sampleNat_eq_sampleNatFast`, `uniform_eq_uniformFast`, `normal_eq_normalFast` and
`bernoulli_eq_bernoulliFast` in
`TorchLean/Tensor/Random.lean`) are `@[csimp]` theorems too, as is core's conversion of a natural
number to `Float32` and `Float`, which compiled code runs as the machine's conversion of a 64-bit
integer below `2^62` (`Numeric.HostFloat.ofNat_eq_ofNatFloat32` and `ofNat_eq_ofNatFloat` in
`TorchLean/Tensor/Numeric/Quotient.lean`), and so are the compiled paths of the
plain Lean runtime that read each input once: the bucketed scatter and its pullbacks
(`scatter_eq_scatterFast`, `scatterBackwardUpdates_eq_fast`, `scatterProdBackward_eq_fast` and
`scatterExtremumBackward_eq_fast` in `TorchLean/Tensor/Scatter.lean`, over the positions grouped by
`scatterBuckets` in a `Std.HashMap`), the one-level map over leading axes
(`mapEach_eq_mapEachFast` in `TorchLean/Tensor/Sequence.lean`, which `mapLeading` and `zipEach`
call), the batched attention products
(`scaledProducts_eq_scaledProductsFast`), the gather positions of the CUDA entries
(`gatherBases_eq_gatherBasesFast` in `TorchLean/Tensor/Movement/Positions.lean`, which the CPU
gather `Tensor.gatherFast` reads too), and the loops at flat
offsets of `docs/TENSOR.md`'s compiled loops: the strided pulls of `broadcast` and `permute`
(`broadcast_eq_broadcastFast` and `permute_eq_permuteFast` in `TorchLean/Tensor/Movement.lean`), the
gathers (`gather_eq_gatherFast` there), the concatenations, one `Storage.appendSlice` per block
(`concatAxis_eq_concatAxisFast` in `TorchLean/Tensor/Rep/Segment.lean`, which `Tensor.cat` calls), the
reductions (`reduce_eq_reduceFast` in `TorchLean/Tensor/Reduce.lean`), the einsum programs of the
operator table (`einsum_eq_einsumFast` in `TorchLean/Tensor/Einops/Ops/Einsum.lean`), the
contraction (`contract_eq_contractStrided`), the
convolution and its gradients and the pools through window tables (`conv_eq_convFast`,
`convBackwardInput_eq_convBackwardInputFast`, `convBackwardWeight_eq_convBackwardWeightFast`,
`poolIndices_eq_poolIndicesFast`, `pool_eq_poolFast` and `poolBackward_eq_poolBackwardFast`, the
table itself by `Shape.WindowAxes.table_eq_tableFast` and its inverse by
`Shape.WindowAxes.sourceTable_eq_sourceTableFast`), the
cumulative scans (`cumsum_eq_cumsumFast` and its three companions) and `Shape.size_eq_sizeFast`,
the configured comparisons, `max` and `min` on the encodings
(`instComparisonFamily_eq_comparisonFast`, `instMaxFamily_eq_maxFast`, `instMinFamily_eq_minFast`
and the decidable `<` and `≤` in `TorchLean/Tensor/ConfiguredBinary.lean`), the reference
arithmetic at binary32 and binary64 (`Reference.arithmetic_eq_arithmeticFast` in
`TorchLean/NN/IR/Scalar.lean`) and the exact replays of attention
(`weightedProductCoefficients?_eq_fast`, `weightedValueCoefficients?_eq_fast` and
`replayVecBackwardCoefficientsRow?_eq_fast` in `TorchLean/Tensor/Layers/Attention.lean`).
Each is an unconditional equality for every scalar, shape and index tensor; the convolution ones
take the validity proof that `conv` takes. A `csimp` theorem acts only on
code compiled where it is in scope: a call compiled before it, or in a module that does not import
it, runs the logical definition, the same values at the earlier cost.
`scripts/checks/csimp_calls.py`, which `scripts/lake.sh lint` runs, fails when the C that Lean
generated for the libraries, or for the modules of their dependencies that they import, calls a
definition that one of these theorems replaces.
`Storage.ofFn_eq_ofFnLoop` in `TorchLean/Tensor/Storage.lean` goes the other way: `Storage.ofFn` is
the list of the values, which the kernel evaluates in one step per entry, and compiled code runs
the loop of `push` that fills a buffer of each storage, for every scalar type and length. It is
in the module that defines `Storage.ofFn`, so every caller compiles to the loop.

## The host Fourier transforms

On the maintained CPU profile the planner selects the host capsules `host.rfft` and `host.irfft`
(`Backend.Host.implementation` in `TorchLean/NN/Backend/Host.lean`, provider `torchLean`, device
`cpu`) for `Op.rfft` and `Op.irfft`, which the CPU tape records with the operator's host route
(`Backend.Host.route`) in place of its rule (`Backend.Host.rule?`). At a scalar type with binary64 conversions
(`TensorTransfer.binary64?`: `Float`, `Float32` and the 16-bit formats) the route runs the kernels of
`TorchLean/Tensor/Native/FFT.lean`, a radix-2
transform for lengths that are powers of two and Bluestein's chirp transform over it for every
other length, `O(n log n)` per fiber, computed in binary64 with each output rounded once to the
scalar's format; a scalar without kernels runs the rule. It is the same kind of boundary as the
CUDA route's cuFFT capsule: the forward value and the pullback are the operator's real-linear maps
over the reals, computed with a rounding and an order of their own, so the capsules advertise
`implementationDefined` reductions, and neither is proved equal to the rule. The rule, the dense
products with `RealFFT.forwardMatrix` and `RealFFT.inverseMatrix` in the pairwise order, stays the
specification every theorem reads, and `SpectralPath.denseReference` still records those products.
The evidence is `TorchLeanTest.Tensor.FFT`: every map at `Float` within `1e-12` and at `Float32`
within `2e-5` of the largest entry of the dense result, at lengths that are powers of two, primes
and other composites, along every axis position, trimmed and padded. A certificate that rests on
the rule's pairwise order covers the reference route only.

## Native declarations

<!-- Generated: native declarations. scripts/checks/Library.lean writes it (TORCHLEAN_WRITE_TRUST=1 scripts/lake.sh lint). -->

255 declarations of the libraries compile to code that Lean does not check, 254 calling C
(`@[extern]`) and 1 another definition (`@[implemented_by]`). Each says with `@[trusted]`
(`TorchLean/Tensor/Trust.lean`) why that code is trusted, and the Lean function it is trusted to
compute: a function named, its own body, or no Lean model for an `opaque`. A claim is the trusted
premise of `TorchLean/CUDA/LibTorch/Claim.lean` about the declaration.

### `host` (14)

A C loop of `csrc/cpu/torchlean_tensor.c`, or for one read of a packed array a C expression that the
declaration states, runs in place of its Lean body, which the theorems describe, and only the
regression tests compare the two.

- `TorchLean.TensorTransfer.float32Array`, `torchlean_float32_array_of_float_array`: its own body
- `TorchLean.TensorTransfer.float32Values`, `torchlean_float_array_of_float32_array`: its own body
- `TorchLean.Shape.Positions.memo`, `torchlean_positions_memo`: its own body
- `TorchLean.Native.floatBufferBinary`, `torchlean_float_array_binary`: its own body
- `TorchLean.Native.byteFloatBufferBinary`, `torchlean_byte_float_array_binary`: its own body
- `TorchLean.Native.floatByteBufferBinary`, `torchlean_float_byte_array_binary`: its own body
- `TorchLean.Native.arrayBufferTranspose2D`, `torchlean_array_transpose2d`: its own body
- `TorchLean.Native.floatBufferTranspose2D`, `torchlean_float_array_transpose2d`: its own body
- `TorchLean.Storage.floatBufferAppendSlice`, `torchlean_float_array_append_slice`: its own body
- `TorchLean.Float32Array.get`, the C expression `((float*)lean_sarray_cptr(#1))[lean_unbox(#2)]`:
  its own body
- `TorchLean.Float32Array.uget`, the C expression `((float*)lean_sarray_cptr(#1))[#2]`: its own body
- `TorchLean.Float32Array.push`, `torchlean_float32_array_push`: its own body
- `TorchLean.Float32Array.set`, `torchlean_float32_array_set`: its own body
- `TorchLean.Float32Array.transpose2D`, `torchlean_float32_array_transpose2d`: its own body

### `device` (145)

Native code of the LibTorch bridge (`csrc/libtorch`) computes it, on the device or, for the host
optimizer steps, on the host: ATen's operators through torch's Stable ABI and kernels of the
bridge's own that NVRTC or hipRTC compiles, or on the CPU the host C++ compiler, which no Lean
theorem covers.

- `TorchLean.LibTorch.Buffer.zeros`, `torchlean_cuda_buffer_zeros`: no Lean model
- `TorchLean.LibTorch.Buffer.zerosLike`, `torchlean_cuda_buffer_zeros_like`: no Lean model; claim
  `TorchLean.LibTorch.Buffer.Claim.zerosLike`
- `TorchLean.LibTorch.Buffer.zerosIO`, `torchlean_cuda_buffer_zeros_io`: no Lean model
- `TorchLean.LibTorch.Buffer.zerosLikeIO`, `torchlean_cuda_buffer_zeros_like_io`: no Lean model
- `TorchLean.LibTorch.Buffer.full`, `torchlean_cuda_buffer_full`: `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.fullIO`, `torchlean_cuda_buffer_full_io`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.fullLike`, `torchlean_cuda_buffer_full_like`:
  `TorchLean.LibTorch.DType.round`; claim `TorchLean.LibTorch.Buffer.Claim.fullLike`
- `TorchLean.LibTorch.Buffer.fullLikeIO`, `torchlean_cuda_buffer_full_like_io`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.randIO.ofHalves` (private), `torchlean_cuda_buffer_rand_uniform_io`:
  `TorchLean.Random.uniform`
- `TorchLean.LibTorch.Buffer.bernoulliIO.ofHalves` (private),
  `torchlean_cuda_buffer_bernoulli_mask_io`: `TorchLean.Random.keepBit`
- `TorchLean.LibTorch.Buffer.castNative` (private), `torchlean_cuda_buffer_cast`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.abs`, `torchlean_cuda_buffer_abs`: `TorchLean.Tensor.abs`; claim
  `TorchLean.LibTorch.Buffer.Claim.abs`
- `TorchLean.LibTorch.Buffer.absBackward`, `torchlean_cuda_buffer_abs_bwd`:
  `TorchLean.LibTorch.Pointwise.absBackwardOf`
- `TorchLean.LibTorch.Buffer.sqrtNative` (private), `torchlean_cuda_buffer_sqrt`:
  `TorchLean.Tensor.sqrt`
- `TorchLean.LibTorch.Buffer.sqrtBackwardNative` (private), `torchlean_cuda_buffer_sqrt_bwd`:
  `TorchLean.LibTorch.Pointwise.sqrtBackwardOf`
- `TorchLean.LibTorch.Buffer.sqrtClampNegativeNative` (private),
  `torchlean_cuda_buffer_sqrt_clamp_negative`: `TorchLean.LibTorch.Pointwise.sqrtClampOf`
- `TorchLean.LibTorch.Buffer.sqrtClampNegativeBackwardNative` (private),
  `torchlean_cuda_buffer_sqrt_clamp_negative_bwd`:
  `TorchLean.LibTorch.Pointwise.sqrtClampBackwardOf`
- `TorchLean.LibTorch.Buffer.exp`, `torchlean_cuda_buffer_exp`: `TorchLean.Tensor.exp`; claim
  `TorchLean.LibTorch.Buffer.Claim.exp`
- `TorchLean.LibTorch.Buffer.sin`, `torchlean_cuda_buffer_sin`: `TorchLean.Tensor.sin`; claim
  `TorchLean.LibTorch.Buffer.Claim.sin`
- `TorchLean.LibTorch.Buffer.cos`, `torchlean_cuda_buffer_cos`: `TorchLean.Tensor.cos`; claim
  `TorchLean.LibTorch.Buffer.Claim.cos`
- `TorchLean.LibTorch.Buffer.sinh`, `torchlean_cuda_buffer_sinh`: `TorchLean.Tensor.sinh`
- `TorchLean.LibTorch.Buffer.cosh`, `torchlean_cuda_buffer_cosh`: `TorchLean.Tensor.cosh`
- `TorchLean.LibTorch.Buffer.log`, `torchlean_cuda_buffer_log`: `TorchLean.Tensor.log`; claim
  `TorchLean.LibTorch.Buffer.Claim.log`
- `TorchLean.LibTorch.Buffer.log1p`, `torchlean_cuda_buffer_log1p`: `TorchLean.Tensor.log1p`
- `TorchLean.LibTorch.Buffer.expm1`, `torchlean_cuda_buffer_expm1`: `TorchLean.Tensor.expm1`
- `TorchLean.LibTorch.Buffer.erf`, `torchlean_cuda_buffer_erf`: `TorchLean.Tensor.erf`
- `TorchLean.LibTorch.Buffer.reciprocal`, `torchlean_cuda_buffer_inv`: `TorchLean.Tensor.reciprocal`
- `TorchLean.LibTorch.Buffer.clamp`, `torchlean_cuda_buffer_clamp`:
  `TorchLean.LibTorch.Pointwise.clampOf`
- `TorchLean.LibTorch.Buffer.clampBackward`, `torchlean_cuda_buffer_clamp_bwd`:
  `TorchLean.LibTorch.Pointwise.clampBackwardOf`
- `TorchLean.LibTorch.Buffer.nanToNum`, `torchlean_cuda_buffer_nan_to_num`:
  `TorchLean.LibTorch.Pointwise.nanToNumOf`
- `TorchLean.LibTorch.Buffer.nanToNumBackward`, `torchlean_cuda_buffer_nan_to_num_bwd`:
  `TorchLean.LibTorch.Pointwise.nanToNumBackwardOf`
- `TorchLean.LibTorch.Buffer.maximum`, `torchlean_cuda_buffer_max`:
  `TorchLean.LibTorch.Pointwise.maxOf`; claim `TorchLean.LibTorch.Buffer.Claim.maximum`
- `TorchLean.LibTorch.Buffer.maximumBackward`, `torchlean_cuda_buffer_max_bwd`:
  `TorchLean.Op.maximum`
- `TorchLean.LibTorch.Buffer.minimum`, `torchlean_cuda_buffer_min`:
  `TorchLean.LibTorch.Pointwise.minOf`
- `TorchLean.LibTorch.Buffer.minimumBackward`, `torchlean_cuda_buffer_min_bwd`:
  `TorchLean.Op.minimum`
- `TorchLean.LibTorch.Buffer.fmax`, `torchlean_cuda_buffer_fmax`:
  `TorchLean.LibTorch.Pointwise.fmaxOf`
- `TorchLean.LibTorch.Buffer.fmin`, `torchlean_cuda_buffer_fmin`:
  `TorchLean.LibTorch.Pointwise.fminOf`
- `TorchLean.LibTorch.Buffer.pow`, `torchlean_cuda_buffer_pow`: `TorchLean.Tensor.pow`
- `TorchLean.LibTorch.Buffer.lt`, `torchlean_cuda_buffer_lt`: `TorchLean.Tensor.lt`
- `TorchLean.LibTorch.Buffer.le`, `torchlean_cuda_buffer_le`: `TorchLean.Tensor.le`
- `TorchLean.LibTorch.Buffer.gt`, `torchlean_cuda_buffer_gt`: `TorchLean.Tensor.gt`
- `TorchLean.LibTorch.Buffer.ge`, `torchlean_cuda_buffer_ge`: `TorchLean.Tensor.ge`
- `TorchLean.LibTorch.Buffer.eq`, `torchlean_cuda_buffer_eq`: `TorchLean.Tensor.eq`
- `TorchLean.LibTorch.Buffer.ne`, `torchlean_cuda_buffer_ne`: `TorchLean.Tensor.ne`
- `TorchLean.LibTorch.Buffer.isNaN`, `torchlean_cuda_buffer_isnan`: `TorchLean.Tensor.isNaN`
- `TorchLean.LibTorch.Buffer.isInf`, `torchlean_cuda_buffer_isinf`: `TorchLean.Tensor.isInf`
- `TorchLean.LibTorch.Buffer.isFinite`, `torchlean_cuda_buffer_isfinite`:
  `TorchLean.Tensor.isFinite`
- `TorchLean.LibTorch.Buffer.divNative` (private), `torchlean_cuda_buffer_div`:
  `TorchLean.Tensor.div`
- `TorchLean.LibTorch.Buffer.negNative` (private), `torchlean_cuda_buffer_neg`:
  `TorchLean.Tensor.neg`
- `TorchLean.LibTorch.Buffer.mask`, `torchlean_cuda_buffer_mask`:
  `TorchLean.LibTorch.Pointwise.maskOf`; claim `TorchLean.LibTorch.Buffer.Claim.mask`
- `TorchLean.LibTorch.Buffer.select`, `torchlean_cuda_buffer_select`:
  `TorchLean.LibTorch.Pointwise.selectOf`
- `TorchLean.LibTorch.Buffer.dropout`, `torchlean_cuda_buffer_dropout`:
  `TorchLean.LibTorch.Pointwise.dropoutOf`
- `TorchLean.LibTorch.Buffer.relu`, `torchlean_cuda_buffer_relu`:
  `TorchLean.LibTorch.Pointwise.reluOf`
- `TorchLean.LibTorch.Buffer.reluBackward`, `torchlean_cuda_buffer_relu_bwd`:
  `TorchLean.LibTorch.Pointwise.reluBackwardOf`
- `TorchLean.LibTorch.Buffer.sigmoid`, `torchlean_cuda_buffer_sigmoid`:
  `TorchLean.LibTorch.Pointwise.sigmoidOf`
- `TorchLean.LibTorch.Buffer.sigmoidBackward`, `torchlean_cuda_buffer_sigmoid_bwd`:
  `TorchLean.Tensor.sigmoidBackward`
- `TorchLean.LibTorch.Buffer.tanh`, `torchlean_cuda_buffer_tanh`: `TorchLean.Tensor.tanh`; claim
  `TorchLean.LibTorch.Buffer.Claim.tanh`
- `TorchLean.LibTorch.Buffer.tanhBackward`, `torchlean_cuda_buffer_tanh_bwd`:
  `TorchLean.Tensor.tanhBackward`
- `TorchLean.LibTorch.Buffer.geluTanhNative` (private), `torchlean_cuda_buffer_gelu`:
  `TorchLean.LibTorch.Pointwise.geluOf`
- `TorchLean.LibTorch.Buffer.silu`, `torchlean_cuda_buffer_silu`:
  `TorchLean.LibTorch.Pointwise.siluOf`
- `TorchLean.LibTorch.Buffer.siluBackward`, `torchlean_cuda_buffer_silu_bwd`:
  `TorchLean.LibTorch.Pointwise.siluBackwardOf`
- `TorchLean.LibTorch.Buffer.geluTanhBackwardNative` (private), `torchlean_cuda_buffer_gelu_bwd`:
  `TorchLean.LibTorch.Pointwise.geluBackwardOf`
- `TorchLean.LibTorch.Buffer.addNative` (private), `torchlean_cuda_buffer_add`:
  `TorchLean.Tensor.add`
- `TorchLean.LibTorch.Buffer.subNative` (private), `torchlean_cuda_buffer_sub`:
  `TorchLean.Tensor.sub`
- `TorchLean.LibTorch.Buffer.mulNative` (private), `torchlean_cuda_buffer_mul`:
  `TorchLean.Tensor.mul`
- `TorchLean.LibTorch.Buffer.mulDivNative` (private), `torchlean_cuda_buffer_mul_div`:
  `TorchLean.Numeric.mulDiv`
- `TorchLean.LibTorch.Buffer.quotientAt`, `torchlean_cuda_buffer_quotient_at`:
  `TorchLean.Numeric.mulDiv`
- `TorchLean.LibTorch.Buffer.mulDivTangentNative` (private),
  `torchlean_cuda_buffer_mul_div_tangent`: `TorchLean.Context.mulDivTangent`
- `TorchLean.LibTorch.Buffer.mulDivTangentBackwardDivisorNative` (private),
  `torchlean_cuda_buffer_mul_div_tangent_backward_divisor`:
  `TorchLean.Context.mulDivTangentBackwardDivisor`
- `TorchLean.LibTorch.Buffer.scale`, `torchlean_cuda_buffer_scale`: `TorchLean.Tensor.scale`; claim
  `TorchLean.LibTorch.Buffer.Claim.scale`
- `TorchLean.LibTorch.Buffer.axpy`, `torchlean_cuda_buffer_axpy`:
  `TorchLean.LibTorch.Pointwise.axpyOf`
- `TorchLean.LibTorch.Buffer.adamStep`, `torchlean_cuda_buffer_adam_step`:
  `TorchLean.optim.AdamW.update`
- `TorchLean.LibTorch.Buffer.adamSteps.onDevice` (private), `torchlean_cuda_buffer_adam_steps`:
  `TorchLean.optim.AdamW.update`
- `TorchLean.LibTorch.Buffer.scaledProdExp`, `torchlean_cuda_buffer_scaled_prod_exp`:
  `TorchLean.LibTorch.Pointwise.scaledProdExpOf`
- `TorchLean.LibTorch.Buffer.reduceSum`, `torchlean_cuda_buffer_reduce_sum`: `TorchLean.Tensor.sum`
- `TorchLean.LibTorch.Buffer.divCount`, `torchlean_cuda_buffer_div_count`:
  `TorchLean.Algebraic.divNat`
- `TorchLean.LibTorch.Buffer.mse`, `torchlean_cuda_buffer_mse_mean`: `TorchLean.Tensor.mseLoss`
- `TorchLean.LibTorch.Buffer.mseSlope`, `torchlean_cuda_buffer_mse_slope`:
  `TorchLean.Tensor.mseLossBackward`
- `TorchLean.LibTorch.Buffer.huberTerms`, `torchlean_cuda_buffer_huber_terms`:
  `TorchLean.LibTorch.Pointwise.huberTermOf`
- `TorchLean.LibTorch.Buffer.huberSlope`, `torchlean_cuda_buffer_huber_slope`:
  `TorchLean.LibTorch.Pointwise.huberSlopeOf`
- `TorchLean.LibTorch.Buffer.meanUpdate`, `torchlean_cuda_buffer_mean_update`:
  `TorchLean.LibTorch.Pointwise.meanUpdate`
- `TorchLean.LibTorch.Buffer.meanUpdates`, `torchlean_cuda_buffer_mean_updates`:
  `TorchLean.LibTorch.Pointwise.meanUpdate`
- `TorchLean.LibTorch.Buffer.convTranspose`, `torchlean_cuda_convtranspose_fwd`:
  `TorchLean.Tensor.convTranspose`
- `TorchLean.LibTorch.Buffer.convTransposeBackward`, `torchlean_cuda_convtranspose_bwd`:
  `TorchLean.Op.convTranspose`
- `TorchLean.LibTorch.Buffer.maxPool`, `torchlean_cuda_maxpool_fwd`: `TorchLean.Tensor.pool`
- `TorchLean.LibTorch.Buffer.maxPoolBackward`, `torchlean_cuda_maxpool_bwd`:
  `TorchLean.Tensor.poolBackward`
- `TorchLean.LibTorch.Buffer.avgPool`, `torchlean_cuda_avgpool_fwd`: `TorchLean.Tensor.pool`
- `TorchLean.LibTorch.Buffer.avgPoolBackward`, `torchlean_cuda_avgpool_bwd`:
  `TorchLean.Tensor.poolBackward`
- `TorchLean.LibTorch.Buffer.smoothMaxPool`, `torchlean_cuda_smooth_maxpool_fwd`:
  `TorchLean.Tensor.smoothMaxPool`
- `TorchLean.LibTorch.Buffer.smoothMaxPoolBackward`, `torchlean_cuda_smooth_maxpool_bwd`:
  `TorchLean.Op.smoothMaxPool`
- `TorchLean.LibTorch.Buffer.convWindows`, `torchlean_cuda_buffer_conv_windows`:
  `TorchLean.LibTorch.ConvWindows.forward`
- `TorchLean.LibTorch.Buffer.convWindowsBackward`, `torchlean_cuda_buffer_conv_windows_bwd`:
  `TorchLean.Op.conv`
- `TorchLean.LibTorch.Buffer.axpyHost`, `torchlean_host_axpy`: `TorchLean.LibTorch.Pointwise.axpyOf`
- `TorchLean.LibTorch.Buffer.adamStepHost`, `torchlean_host_adam_step`:
  `TorchLean.optim.AdamW.update`
- `TorchLean.LibTorch.Buffer.crossEntropy`, `torchlean_cuda_buffer_cross_entropy`:
  `TorchLean.Tensor.crossEntropy`
- `TorchLean.LibTorch.Buffer.crossEntropyBackward`, `torchlean_cuda_buffer_cross_entropy_bwd`:
  `TorchLean.Op.crossEntropy`
- `TorchLean.LibTorch.Buffer.distillNative` (private), `torchlean_cuda_buffer_distill`:
  `TorchLean.Op.distillLoss`
- `TorchLean.LibTorch.Buffer.conv`, `torchlean_cuda_buffer_conv_io`: `TorchLean.Tensor.conv`
- `TorchLean.LibTorch.Buffer.convBackward`, `torchlean_cuda_buffer_conv_bwd`: `TorchLean.Op.conv`
- `TorchLean.LibTorch.Buffer.reduceMaxByRow`, `torchlean_cuda_buffer_reduce_max_by_row`: no Lean
  model; claim `TorchLean.LibTorch.Buffer.Claim.reduceMaxByRow`
- `TorchLean.LibTorch.Buffer.isMaxAbsNonfinite`, `torchlean_cuda_buffer_largest_nonfinite`: no Lean
  model
- `TorchLean.LibTorch.Buffer.argmaxMaskByRow`, `torchlean_cuda_buffer_argmax_mask_by_row`:
  `TorchLean.Tensor.argmax`
- `TorchLean.LibTorch.Buffer.topkMaskByRow`, `torchlean_cuda_buffer_top_k_mask_by_row`:
  `TorchLean.Op.topkMask`; claim `TorchLean.LibTorch.Buffer.Claim.topkMaskByRow`
- `TorchLean.LibTorch.Buffer.sortAxis`, `torchlean_cuda_buffer_sort_axis`: `TorchLean.Tensor.sort`;
  claim `TorchLean.LibTorch.Buffer.Claim.sortAxis`
- `TorchLean.LibTorch.Buffer.sortAxisBackward`, `torchlean_cuda_buffer_sort_axis_bwd`:
  `TorchLean.Tensor.sortBackward`; claim `TorchLean.LibTorch.Buffer.Claim.sortAxisBackward`
- `TorchLean.LibTorch.Buffer.extremumAxis`, `torchlean_cuda_buffer_extremum_axis`:
  `TorchLean.Tensor.reduce`
- `TorchLean.LibTorch.Buffer.extremumAxisBackward`, `torchlean_cuda_buffer_extremum_axis_bwd`:
  `TorchLean.Tensor.reduceBackward`
- `TorchLean.LibTorch.Buffer.maskedSoftmaxByRow` (private),
  `torchlean_cuda_buffer_hard_masked_softmax_by_row`: `TorchLean.Op.maskedSoftmax`
- `TorchLean.LibTorch.Buffer.concat`, `torchlean_cuda_buffer_concat1d`: `TorchLean.Tensor.concat`;
  claim `TorchLean.LibTorch.Buffer.Claim.concat`
- `TorchLean.LibTorch.Buffer.slice`, `torchlean_cuda_buffer_slice1d`: `TorchLean.Tensor.slice`;
  claim `TorchLean.LibTorch.Buffer.Claim.slice`
- `TorchLean.LibTorch.Buffer.layerNorm`, `torchlean_cuda_buffer_layer_norm_fwd`:
  `TorchLean.Tensor.layerNorm`
- `TorchLean.LibTorch.Buffer.batchNormRows`, `torchlean_cuda_buffer_batch_norm_rows`:
  `TorchLean.Tensor.batchNorm`
- `TorchLean.LibTorch.Buffer.batchNormRowsBackward`, `torchlean_cuda_buffer_batch_norm_rows_bwd`:
  `TorchLean.Op.batchNorm`
- `TorchLean.LibTorch.Buffer.bmmRun` (private), `torchlean_cuda_buffer_bmm_with_transpose`:
  `TorchLean.Tensor.batchMatmul`
- `TorchLean.LibTorch.Buffer.bmmSharedRun` (private), `torchlean_cuda_buffer_bmm_shared`:
  `TorchLean.Tensor.batchMatmul`
- `TorchLean.LibTorch.Buffer.scaledBmmGroupsRun` (private),
  `torchlean_cuda_buffer_scaled_bmm_groups`: `TorchLean.Op.scaledMatmul`
- `TorchLean.LibTorch.Buffer.scaledBmmPairRun` (private), `torchlean_cuda_buffer_scaled_bmm_pair`:
  `TorchLean.Op.scaledMatmul`
- `TorchLean.LibTorch.Buffer.attentionActive`, `torchlean_cuda_buffer_attention_active`:
  `TorchLean.Tensor.scaledDotProductAttentionBackward`
- `TorchLean.LibTorch.Buffer.attentionValuesFinish`,
  `torchlean_cuda_buffer_attention_values_finish`:
  `TorchLean.Tensor.scaledDotProductAttentionBackward`
- `TorchLean.LibTorch.Buffer.batchNormRescaled`, `torchlean_cuda_buffer_batch_norm_rescaled`:
  `TorchLean.Normalization.normalizedFibers`
- `TorchLean.LibTorch.Buffer.batchNormHalved`, `torchlean_cuda_buffer_batch_norm_halved`:
  `TorchLean.Op.batchNormRunning`
- `TorchLean.LibTorch.Buffer.rescaledMoments`, `torchlean_cuda_buffer_rescaled_moments`:
  `TorchLean.BatchNorm.runningStatistics`
- `TorchLean.LibTorch.Buffer.householderQ`, `torchlean_cuda_buffer_householder_q`:
  `TorchLean.Tensor.householderQ`
- `TorchLean.LibTorch.Buffer.reindex`, `torchlean_cuda_buffer_reindex`: `TorchLean.Tensor.reindex`
- `TorchLean.LibTorch.Buffer.eigenOrder`, `torchlean_cuda_buffer_eigen_order`:
  `TorchLean.optim.SOAP.refreshBasis`
- `TorchLean.LibTorch.Buffer.rfftPacked`, `torchlean_cuda_buffer_rfft1d_packed`:
  `TorchLean.Tensor.rfft`
- `TorchLean.LibTorch.Buffer.irfftPacked`, `torchlean_cuda_buffer_irfft1d_packed`:
  `TorchLean.Tensor.irfft`
- `TorchLean.LibTorch.Buffer.selectiveScan`, `torchlean_cuda_buffer_selective_scan_diag_fwd`:
  `TorchLean.Tensor.selectiveScan`
- `TorchLean.LibTorch.Buffer.selectiveScanBackward`,
  `torchlean_cuda_buffer_selective_scan_diag_bwd`: `TorchLean.Tensor.selectiveScanBackward`
- `TorchLean.LibTorch.Buffer.broadcastTo`, `torchlean_cuda_buffer_broadcast_to`:
  `TorchLean.Tensor.broadcast`; claim `TorchLean.LibTorch.Buffer.Claim.broadcastTo`
- `TorchLean.LibTorch.Buffer.broadcastToBackward`, `torchlean_cuda_buffer_reduce_from_broadcast`:
  `TorchLean.Tensor.broadcastBackward`
- `TorchLean.LibTorch.Buffer.swapAdjacentAtDepth`, `torchlean_cuda_buffer_swap_adjacent_at_depth`:
  `TorchLean.Tensor.permute`; claim `TorchLean.LibTorch.Buffer.Claim.swapAdjacentAtDepth`
- `TorchLean.LibTorch.Buffer.concatAxis`, `torchlean_cuda_buffer_concat_axis`:
  `TorchLean.Tensor.cat`
- `TorchLean.LibTorch.Buffer.reducePairwise`, `torchlean_cuda_buffer_reduce_pairwise`:
  `TorchLean.Tensor.reduce`
- `TorchLean.LibTorch.Buffer.reduceGrid`, `torchlean_cuda_buffer_reduce_grid`:
  `TorchLean.Tensor.reduce`; claim `TorchLean.LibTorch.Buffer.Claim.reduceGrid`
- `TorchLean.LibTorch.Buffer.cumsumAxis`, `torchlean_cuda_buffer_cumsum_axis`:
  `TorchLean.Tensor.cumsum`; claim `TorchLean.LibTorch.Buffer.Claim.cumsumAxis`
- `TorchLean.LibTorch.Buffer.reduceTree`, `torchlean_cuda_buffer_reduce_tree`:
  `TorchLean.Tensor.reduce`
- `TorchLean.LibTorch.Buffer.reduceSumAxis`, `torchlean_cuda_buffer_reduce_sum_axis`:
  `TorchLean.Tensor.sum`; claim `TorchLean.LibTorch.Buffer.Claim.reduceSumAxis`
- `TorchLean.LibTorch.Buffer.gatherOuter`, `torchlean_cuda_buffer_gather_outer`:
  `TorchLean.Tensor.gather`; claim `TorchLean.LibTorch.Buffer.Claim.gatherOuter`
- `TorchLean.LibTorch.Buffer.scatterAddOuter`, `torchlean_cuda_buffer_scatter_add_outer`:
  `TorchLean.Tensor.scatter`; claim `TorchLean.LibTorch.Buffer.Claim.scatterAddOuter`
- `TorchLean.LibTorch.Buffer.scatterExtremumOuter`, `torchlean_cuda_buffer_scatter_extremum_outer`:
  `TorchLean.Tensor.scatter`; claim `TorchLean.LibTorch.Buffer.Claim.scatterExtremumOuter`
- `TorchLean.LibTorch.Buffer.scatterExtremumOuterBackward`,
  `torchlean_cuda_buffer_scatter_extremum_outer_bwd`: `TorchLean.Op.scatter`
- `TorchLean.LibTorch.Buffer.flip`, `torchlean_cuda_buffer_flip`: `TorchLean.Tensor.flip`
- `TorchLean.LibTorch.Buffer.stridedSlice`, `torchlean_cuda_buffer_strided_slice`:
  `TorchLean.Tensor.slice`
- `TorchLean.LibTorch.Buffer.stridedEmbed`, `torchlean_cuda_buffer_strided_embed`:
  `TorchLean.Op.slice`

### `generated` (6)

The bridge compiles a kernel that TorchLean generates from Lean with NVRTC or hipRTC, or on the CPU
with the host C++ compiler, and launches it, so the compiler, the driver and the launch are trusted
to run the kernel that the generated source denotes.

- `TorchLean.Kernel.executeBytes` (private), `torchlean_kernel_run_bytes`:
  `TorchLean.Kernel.Expr.evalAt`
- `TorchLean.Kernel.executeResident` (private), `torchlean_kernel_run_resident`:
  `TorchLean.Kernel.Expr.evalAt`
- `TorchLean.LibTorch.Buffer.pointwise`, `torchlean_cuda_buffer_pointwise`:
  `TorchLean.Kernel.Expr.evalAt`
- `TorchLean.LibTorch.Families.runNative` (private), `torchlean_cuda_buffer_generated`:
  `TorchLean.Kernel.Expr.evalAt`
- `TorchLean.Tree.Arena.Handle.expand` (private), `torchlean_tree_expand`:
  `TorchLean.Tree.Expansion.expand`
- `TorchLean.Tree.Arena.Handle.fold` (private), `torchlean_tree_fold`:
  `TorchLean.Tree.Step.schedule`

### `transfer` (22)

The bridge copies values between the host and a device, between devices or within one, in its own
loops and ATen's copies, converting each value as C's conversions and ATen's rounding do.

- `TorchLean.LibTorch.Buffer.ofEncodedIO`, `torchlean_cuda_buffer_of_encoded_io`: no Lean model
- `TorchLean.LibTorch.Buffer.toEncodedIO`, `torchlean_cuda_buffer_to_encoded_io`: no Lean model
- `TorchLean.LibTorch.Buffer.ofFloatArray`, `torchlean_cuda_buffer_of_float_array`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.ofFloatArrayIO`, `torchlean_cuda_buffer_of_float_array_io`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.ofBinary32ArrayIO`, `torchlean_cuda_buffer_of_binary32_array_io`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.ofConstantIO`, `torchlean_cuda_buffer_of_constant_io`:
  `TorchLean.LibTorch.DType.round`
- `TorchLean.LibTorch.Buffer.ofMask`, `torchlean_cuda_buffer_of_mask`: no Lean model
- `TorchLean.LibTorch.Buffer.toFloatArray`, `torchlean_cuda_buffer_to_float_array`: no Lean model
- `TorchLean.LibTorch.Buffer.toFloatArrayIO`, `torchlean_cuda_buffer_to_float_array_io`: no Lean
  model
- `TorchLean.LibTorch.Buffer.toBytesIO`, `torchlean_cuda_buffer_to_bytes_io`: no Lean model
- `TorchLean.LibTorch.Buffer.ofBytesIO`, `torchlean_cuda_buffer_of_bytes_io`: no Lean model
- `TorchLean.LibTorch.Buffer.toDevice`, `torchlean_cuda_buffer_to_device`: no Lean model; claim
  `TorchLean.LibTorch.Buffer.Claim.toDevice`
- `TorchLean.LibTorch.Buffer.hostPointwise.encoded.upload` (private),
  `torchlean_cuda_buffer_of_encoded`: no Lean model
- `TorchLean.LibTorch.Buffer.hostPointwise.encoded.download` (private),
  `torchlean_cuda_buffer_to_encoded`: no Lean model
- `TorchLean.LibTorch.Buffer.copy`, `torchlean_cuda_buffer_copy`: no Lean model
- `TorchLean.LibTorch.Buffer.clone`, `torchlean_cuda_buffer_clone`: no Lean model
- `TorchLean.LibTorch.Buffer.duplicate`, `torchlean_cuda_buffer_duplicate`: no Lean model
- `TorchLean.LibTorch.Buffer.flatten`, `torchlean_cuda_buffer_flatten`: no Lean model
- `TorchLean.LibTorch.Buffer.unflatten`, `torchlean_cuda_buffer_unflatten`: no Lean model
- `TorchLean.Tree.Arena.Handle.ofBlocks`, `torchlean_tree_upload`: no Lean model
- `TorchLean.Tree.Arena.Handle.words`, `torchlean_tree_words`: no Lean model
- `TorchLean.Tree.Arena.Handle.scalars`, `torchlean_tree_scalars`: no Lean model

### `runtime` (50)

It reads or sets state that the native runtime keeps (a buffer's size, dtype and device, the
devices, allocators, caches, settings and counters), which no Lean model describes.

- `TorchLean.LibTorch.Buffer.dtype`, `torchlean_cuda_buffer_dtype`: no Lean model
- `TorchLean.LibTorch.Buffer.format?`, `torchlean_cuda_buffer_format`: no Lean model
- `TorchLean.LibTorch.Buffer.fail` (private), `torchlean_cuda_buffer_fail`: no Lean model
- `TorchLean.LibTorch.Buffer.runtimeStatusRaw` (private), `torchlean_cuda_runtime_status`: no Lean
  model
- `TorchLean.LibTorch.Buffer.allocatorLiveBytesRaw` (private),
  `torchlean_cuda_allocator_live_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatorPeakBytesRaw` (private),
  `torchlean_cuda_allocator_peak_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatorAllocCountRaw` (private),
  `torchlean_cuda_allocator_alloc_count`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatorFreeCountRaw` (private),
  `torchlean_cuda_allocator_free_count`: no Lean model
- `TorchLean.LibTorch.Buffer.wrapperLiveCountRaw` (private), `torchlean_cuda_wrapper_live_count`: no
  Lean model
- `TorchLean.LibTorch.Buffer.wrapperPeakCountRaw` (private), `torchlean_cuda_wrapper_peak_count`: no
  Lean model
- `TorchLean.LibTorch.Buffer.wrapperAllocCountRaw` (private), `torchlean_cuda_wrapper_alloc_count`:
  no Lean model
- `TorchLean.LibTorch.Buffer.wrapperFinalizeCountRaw` (private),
  `torchlean_cuda_wrapper_finalize_count`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatorDeviceFreeBytesRaw` (private),
  `torchlean_cuda_allocator_device_free_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatorDeviceTotalBytesRaw` (private),
  `torchlean_cuda_allocator_device_total_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.allocatedBytesRaw` (private), `torchlean_libtorch_allocated_bytes`: no
  Lean model
- `TorchLean.LibTorch.Buffer.reservedBytesRaw` (private), `torchlean_libtorch_reserved_bytes`: no
  Lean model
- `TorchLean.LibTorch.Buffer.peakAllocatedBytesRaw` (private),
  `torchlean_libtorch_peak_allocated_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.peakReservedBytesRaw` (private),
  `torchlean_libtorch_peak_reserved_bytes`: no Lean model
- `TorchLean.LibTorch.Buffer.size`, `torchlean_cuda_buffer_size`: no Lean model; claim
  `TorchLean.LibTorch.Buffer.Claim.size`
- `TorchLean.LibTorch.DeviceCache.budgetRaw` (private), `torchlean_cuda_device_cache_budget`: no
  Lean model
- `TorchLean.LibTorch.DeviceCache.setBudgetRaw` (private), `torchlean_cuda_device_cache_set_budget`:
  no Lean model
- `TorchLean.LibTorch.DeviceCache.entriesRaw` (private), `torchlean_cuda_device_cache_entries`: no
  Lean model
- `TorchLean.LibTorch.DeviceCache.bytesRaw` (private), `torchlean_cuda_device_cache_bytes`: no Lean
  model
- `TorchLean.LibTorch.Buffer.sizeIO`, `torchlean_cuda_buffer_size_io`: no Lean model
- `TorchLean.LibTorch.Buffer.releaseIO`, `torchlean_cuda_buffer_release_io`: no Lean model
- `TorchLean.LibTorch.Buffer.collectGarbage`, `torchlean_runtime_collect_allocator`: no Lean model
- `TorchLean.LibTorch.Buffer.device`, `torchlean_cuda_buffer_device`: no Lean model
- `TorchLean.LibTorch.version`, `torchlean_libtorch_version`: no Lean model
- `TorchLean.LibTorch.platform`, `torchlean_libtorch_platform`: no Lean model
- `TorchLean.LibTorch.deviceCount`, `torchlean_libtorch_device_count`: no Lean model
- `TorchLean.LibTorch.getDeviceCapabilityRaw` (private), `torchlean_libtorch_compute_capability`: no
  Lean model
- `TorchLean.LibTorch.currentDevice`, `torchlean_libtorch_get_device`: no Lean model
- `TorchLean.LibTorch.setDeviceRaw` (private), `torchlean_libtorch_set_device`: no Lean model
- `TorchLean.LibTorch.setThreadDeviceRaw` (private), `torchlean_libtorch_set_thread_device`: no Lean
  model
- `TorchLean.LibTorch.getSettingRaw` (private), `torchlean_libtorch_get_setting`: no Lean model
- `TorchLean.LibTorch.setSettingRaw` (private), `torchlean_libtorch_set_setting`: no Lean model
- `TorchLean.LibTorch.getMemoryFractionRaw` (private), `torchlean_libtorch_get_memory_fraction`: no
  Lean model
- `TorchLean.LibTorch.setMemoryFractionRaw` (private), `torchlean_libtorch_set_memory_fraction`: no
  Lean model
- `TorchLean.LibTorch.synchronize`, `torchlean_libtorch_synchronize`: no Lean model
- `TorchLean.LibTorch.emptyCache`, `torchlean_libtorch_empty_cache`: no Lean model
- `TorchLean.LibTorch.resetPeakMemoryStats`, `torchlean_libtorch_reset_peak_memory`: no Lean model
- `TorchLean.LibTorch.Timing.markRaw` (private), `torchlean_profiler_mark`: no Lean model
- `TorchLean.LibTorch.Timing.resolveRaw` (private), `torchlean_profiler_resolve`: no Lean model
- `TorchLean.LibTorch.Timing.callsRaw` (private), `torchlean_profiler_calls`: no Lean model
- `TorchLean.LibTorch.Timing.setScope`, `torchlean_profiler_scope`: no Lean model
- `TorchLean.LibTorch.nativeCounterRaw` (private), `torchlean_profiler_counter`: no Lean model
- `TorchLean.LibTorch.setDispatchCounting`, `torchlean_dispatch_counting`: no Lean model
- `TorchLean.Tree.Arena.Handle.sizes`, `torchlean_tree_sizes`: no Lean model
- `TorchLean.Profiler.anyActive`, `torchlean_profiler_active`: no Lean model
- `TorchLean.Profiler.countActive`, `torchlean_profiler_count`: no Lean model

### `replay` (8)

The bridge records native calls as CUDA or HIP graphs and launches them again, and a replayed region
is trusted to compute what its recorded calls compute.

- `TorchLean.LibTorch.Replay.new`, `torchlean_replay_new`: no Lean model
- `TorchLean.LibTorch.Replay.begin`, `torchlean_replay_begin`: no Lean model
- `TorchLean.LibTorch.Replay.finish`, `torchlean_replay_finish`: no Lean model
- `TorchLean.LibTorch.Replay.cancel`, `torchlean_replay_cancel`: no Lean model
- `TorchLean.LibTorch.Replay.setCheck`, `torchlean_replay_set_check`: no Lean model
- `TorchLean.LibTorch.statsRaw` (private), `torchlean_replay_stats`: no Lean model
- `TorchLean.LibTorch.launchesRaw` (private), `torchlean_replay_launches`: no Lean model
- `TorchLean.LibTorch.missesRaw` (private), `torchlean_replay_misses`: no Lean model

### `system` (9)

It calls the operating system or a library loaded at run time (`fsync`, `readlink`, thread-local
storage, a CUPTI tracer), outside any Lean model of `IO`.

- `TorchLean.Checkpoint.syncPath`, `torchlean_sync_path`: no Lean model
- `TorchLean.Checkpoint.readLink?`, `torchlean_read_link`: no Lean model
- `TorchLean.Profiler.threadId`, `torchlean_thread_id`: no Lean model
- `TorchLean.Profiler.Local.take`, `torchlean_thread_cell_take`: no Lean model
- `TorchLean.Profiler.Local.put`, `torchlean_thread_cell_put`: no Lean model
- `TorchLean.Profiler.Tracer.load`, `torchlean_tracer_load`: no Lean model
- `TorchLean.Profiler.Tracer.startLoaded`, `torchlean_tracer_start`: no Lean model
- `TorchLean.Profiler.Tracer.takeLoaded`, `torchlean_tracer_take`: no Lean model
- `TorchLean.Profiler.Tracer.stopLoaded`, `torchlean_tracer_stop`: no Lean model

### `evaluator` (1)

Lean's evaluator runs a closed term of a command as compiled code (`Lean.Meta.evalExpr`), for what
the command prints, on which no theorem rests.

- `TorchLean.IR.evalClosed`, implemented by `TorchLean.IR.evalClosedUnsafe`: no Lean model

<!-- End of the generated native declarations. -->

## Operator entries

<!-- Generated: operator entries. scripts/checks/Library.lean writes it (TORCHLEAN_WRITE_TRUST=1 scripts/lake.sh lint). -->

The 162 constructors of `TorchLean.Op`, by their StableHLO form (`Op.stablehlo`: one operation of
the StableHLO specification, a composite `torchlean.<tag>` holding the step, or refused with the
reason given) and by their CUDA entries (LibTorch's, `LibTorch.OpKernel.ofOp`, and the generated
one, `LibTorch.OpKernel.generated`). An operator whose answer depends on its attributes is listed
with each case; "at some values" marks one that depends on a number, a list or a shape.

### StableHLO forms

A composite `torchlean.<tag>`:
`relu`, `detach`, `straightThrough`, `square`, `reciprocal`, `scale`, `linear`, `sort`, `topk`,
`gather`, `trunc`, `frac`, `copysign`, `pow`, `fullLike`, `embedding`, `matmul`, `conv`, `isNaN`,
`isInf`, `mulhi`, `broadcastedIota`, `cast`, `encodeIndex`, `decodeIndex`, `mean`, `indexAt`

One operation of the specification:
`sigmoid` (`stablehlo.logistic`), `tanh` (`stablehlo.tanh`), `exp` (`stablehlo.exponential`), `abs`
(`stablehlo.abs`), `sin` (`stablehlo.sine`), `cos` (`stablehlo.cosine`), `neg` (`stablehlo.negate`),
`add` (`stablehlo.add`), `mul` (`stablehlo.multiply`), `maximum` (`stablehlo.maximum`), `log`
(`stablehlo.log`), `sub` (`stablehlo.subtract`), `minimum` (`stablehlo.minimum`), `sign`
(`stablehlo.sign`), `floor` (`stablehlo.floor`), `ceil` (`stablehlo.ceil`), `round`
(`stablehlo.round_nearest_even`), `rsqrt` (`stablehlo.rsqrt`), `expm1`
(`stablehlo.exponential_minus_one`), `log1p` (`stablehlo.log_plus_one`), `tan` (`stablehlo.tan`),
`asinh` (`chlo.asinh`), `acosh` (`chlo.acosh`), `atanh` (`chlo.atanh`), `atan` (`chlo.atan`), `asin`
(`chlo.asin`), `acos` (`chlo.acos`), `erf` (`chlo.erf`), `atan2` (`stablehlo.atan2`), `fmod`
(`stablehlo.remainder`), `select` (`stablehlo.select`), `sinh` (`chlo.sinh`), `cosh` (`chlo.cosh`),
`reshape` (`stablehlo.reshape`), `permute` (`stablehlo.transpose`), `broadcast`
(`stablehlo.broadcast_in_dim`), `eq` (`stablehlo.compare` EQ), `ne` (`stablehlo.compare` NE), `lt`
(`stablehlo.compare` LT), `le` (`stablehlo.compare` LE), `gt` (`stablehlo.compare` GT), `ge`
(`stablehlo.compare` GE), `isFinite` (`stablehlo.is_finite`), `logicalNot` (`stablehlo.not`),
`logicalAnd` (`stablehlo.and`), `logicalOr` (`stablehlo.or`), `logicalXor` (`stablehlo.xor`),
`bitwiseAnd` (`stablehlo.and`), `bitwiseOr` (`stablehlo.or`), `bitwiseXor` (`stablehlo.xor`),
`bitwiseNot` (`stablehlo.not`), `bitwiseLeftShift` (`stablehlo.shift_left`), `populationCount`
(`stablehlo.popcnt`), `countLeadingZeros` (`stablehlo.count_leading_zeros`), `bitcast`
(`stablehlo.bitcast_convert`), `cbrt` (`stablehlo.cbrt`), `nextafter` (`chlo.next_after`), `fma`
(`stablehlo.fma`), `flip` (`stablehlo.reverse`), `slice` (`stablehlo.slice`), `pad`
(`stablehlo.pad`), `cat` (`stablehlo.concatenate`)

Refused:
`softplus`, `silu`, `cumsum`, `safeLogSoftplus`, `clamp`, `elu`, `leakyReLU`, `exp2`, `log2`,
`log10`, `remainder`, `hypot`, `fmax`, `fmin`, `nanToNum`, `lerp`, `addcmul`, `addcdiv`, `mulDiv`,
`mulDivTangent`, `mulDivJet`, `gelu`, `safeInv`, `smoothAbs`, `safeDiv`, `cumprod`, `cummax`,
`cummin`, `mseLoss`, `l1Loss`, `huberLoss`, `hingeLoss`, `poissonNLLLoss`, `logCoshLoss`,
`binaryCrossEntropy`, `binaryCrossEntropyWithLogits`, `cosineLoss`, `crossEntropy`, `distillLoss`,
`dropout`, `scaledMatmul`, `pool`, `smoothMaxPool`, `convTranspose`, `special`, `frexp`,
`complexUnary`, `complexPow`, `argmax`, `argmin`, `topkMask`, `rfft`, `irfft`, `selectiveScan`

Refused, as TorchLean's softmax replays a stalled sum exactly (`Softmax.normalizeWeights`) and its
log-softmax keeps a pivot and a `log1p` normalizer, which no decomposition here reproduces:
`softmax`, `logSoftmax`, `maskedSoftmax`

Refused, as attention follows TorchLean's softmax and schedules, which no decomposition here
reproduces:
`attentionFromScores`, `multiheadAttention`, `scaledDotProductAttention`

Refused, as its draws are those of TorchLean's keyed generator, which has no StableHLO form here:
`rand`, `randn`, `bernoulli`

Refused, as a norm's statistics follow TorchLean's own schedule, which no decomposition here
reproduces:
`layerNorm`, `batchNorm`, `batchNormRunning`

Refused, as a custom node runs its own checked program:
`custom`

Depending on the attributes:

- `sqrt`: `policy := unclamped`: `stablehlo.sqrt`; `policy := clampNegative`: refused
- `div`: `roundingMode := none`: (`e := scalar`: `stablehlo.divide`; `e := integer`: refused: a
  division of floats rounded toward zero or -∞ is computed from the exact quotient, and of integers
  it has no true division); `roundingMode := trunc` or `roundingMode := floor`: (`e := scalar`:
  refused: a division of floats rounded toward zero or -∞ is computed from the exact quotient, and
  of integers it has no true division; `e := integer`: composite)
- `shiftRight`: `arithmetic := false`: `stablehlo.shift_right_logical`; `arithmetic := true`:
  `stablehlo.shift_right_arithmetic`
- `reduce`: `keepdim := false`: at some values; `keepdim := true`: composite
- `contract`: at some values
- `scatter`: `reduce := replace`: composite; `reduce := reduce`: (`includeSelf := false`: refused: a
  scatter that leaves out the base entries its updates land on; `includeSelf := true`: composite)

### CUDA entries

LibTorch's entry:
`relu`, `sigmoid`, `tanh`, `exp`, `abs`, `sqrt`, `sin`, `cos`, `neg`, `add`, `mul`, `maximum`,
`log`, `detach`, `straightThrough`, `silu`, `square`, `reciprocal`, `sub`, `minimum`,
`safeLogSoftplus`, `scale`, `sort`, `topk`, `gather`, `rand`, `erf`, `nanToNum`, `select`, `mulDiv`,
`mulDivTangent`, `gelu`, `sinh`, `cosh`, `pow`, `binaryCrossEntropyWithLogits`, `reshape`,
`permute`, `broadcast`, `dropout`, `embedding`, `smoothMaxPool`, `batchNormRunning`, `eq`, `ne`,
`lt`, `le`, `gt`, `ge`, `isNaN`, `isInf`, `isFinite`, `logicalNot`, `logicalAnd`, `logicalOr`,
`logicalXor`, `bitwiseAnd`, `bitwiseOr`, `bitwiseXor`, `bitwiseNot`, `bitwiseLeftShift`,
`shiftRight`, `populationCount`, `countLeadingZeros`, `mulhi`, `argmax`, `argmin`, `flip`,
`broadcastedIota`, `encodeIndex`, `decodeIndex`, `pad`, `indexAt`, `bernoulli`

No entry of LibTorch's, a generated entry:
`elu`, `leakyReLU`, `sign`, `rsqrt`, `lerp`, `addcmul`, `addcdiv`, `safeInv`, `safeDiv`, `fma`

No CUDA entry:
`randn`, `floor`, `ceil`, `round`, `trunc`, `frac`, `exp2`, `expm1`, `log2`, `log10`, `log1p`,
`tan`, `asinh`, `acosh`, `atanh`, `atan`, `asin`, `acos`, `atan2`, `fmod`, `hypot`, `copysign`,
`fmax`, `fmin`, `smoothAbs`, `cummax`, `cummin`, `l1Loss`, `hingeLoss`, `poissonNLLLoss`,
`logCoshLoss`, `binaryCrossEntropy`, `cosineLoss`, `fullLike`, `cbrt`, `nextafter`, `frexp`,
`complexUnary`, `complexPow`

Depending on the attributes:

- `softplus`: LibTorch `tail := smooth`: an entry; `tail := linear`: none; generated `tail :=
  smooth`: none; `tail := linear`: an entry
- `div`: LibTorch `roundingMode := none`: an entry; `roundingMode := trunc` or `roundingMode :=
  floor`: (`e := scalar`: none; `e := integer`: an entry); generated none
- `cumsum`: LibTorch at some values; generated none
- `clamp`: LibTorch `bounds := below` or `bounds := above`: none; `bounds := both`: (`bound :=
  frozen`: (`ties := interior`: an entry; `ties := closed` or `ties := split`: none); `bound :=
  tensor`: none); generated an entry
- `softmax`: LibTorch at some values; generated none
- `logSoftmax`: LibTorch at some values; generated none
- `linear`: LibTorch at some values; generated none
- `attentionFromScores`: LibTorch at some values; generated none
- `remainder`: LibTorch `e := scalar`: none; `e := integer`: an entry; generated none
- `mulDivJet`: LibTorch at some values; generated none
- `cumprod`: LibTorch at some values; generated none
- `mseLoss`: LibTorch at some values; generated none
- `huberLoss`: LibTorch at some values; generated none
- `crossEntropy`: LibTorch `input := logits`: at some values; `input := probabilities`: none;
  generated none
- `distillLoss`: LibTorch at some values; generated none
- `matmul`: LibTorch at some values; generated none
- `scaledMatmul`: LibTorch at some values; generated none
- `conv`: LibTorch at some values; generated none
- `pool`: LibTorch `op := sum` or `op := min`: none; `op := max` or `op := avg`: at some values;
  generated none
- `layerNorm`: LibTorch at some values; generated none
- `batchNorm`: LibTorch at some values; generated none
- `multiheadAttention`: LibTorch at some values; generated none
- `convTranspose`: LibTorch at some values; generated none
- `bitcast`: LibTorch `source := scalar` or `source := integer`: (`target := scalar`: none; `target
  := integer`: an entry); generated none
- `special`: LibTorch at some values; generated none
- `cast`: LibTorch `source := bool`: none; `source := index` or `source := integer`: an entry;
  generated `source := bool`: an entry; `source := index` or `source := integer`: none
- `scaledDotProductAttention`: LibTorch `schedule := twoPass`: at some values; `schedule := online`:
  none; generated none
- `reduce`: LibTorch `op := sum`: at some values; `op := prod`: none; `op := max` or `op := min`: an
  entry; generated none
- `mean`: LibTorch at some values; generated none
- `contract`: LibTorch at some values; generated none
- `maskedSoftmax`: LibTorch at some values; generated none
- `slice`: LibTorch at some values; generated none
- `cat`: LibTorch at some values; generated none
- `scatter`: LibTorch `reduce := replace`: an entry; `reduce := reduce`: (`op := sum` or `op := max`
  or `op := min`: (`includeSelf := false`: (`e := numeric`: (`e := scalar`: none; `e := integer`: an
  entry); `e := bool`: an entry); `includeSelf := true`: an entry); `op := prod`: (`e := numeric`:
  (`e := scalar`: none; `e := integer`: an entry); `e := bool`: an entry)); generated none
- `topkMask`: LibTorch at some values; generated none
- `rfft`: LibTorch at some values; generated none
- `irfft`: LibTorch at some values; generated none
- `selectiveScan`: LibTorch at some values; generated none
- `custom`: LibTorch at some values; generated none

<!-- End of the generated operator entries. -->

## Native host tensors

The public `TorchLean.Tensor` type has one row-major buffer with a certified length. `Float` uses
Lean's unboxed `FloatArray`, `UInt8` uses `ByteArray`, `Float32` uses `Float32Array`
(`TorchLean/Tensor/Storage.lean`), and other scalar types use `Array α`, whose entries may be boxed. A flat buffer therefore does not guarantee contiguous, unboxed scalar values.
Proofs observe these representations through the ordinary `Storage.toArray` laws.

`csrc/cpu/torchlean_tensor.c` implements selected host operations:

- packed Float contiguous slices, rank-two transpose, and entrywise addition, subtraction,
  multiplication, and division in one kernel that selects the operation once per call
- the same four operations between packed `UInt8` entries, converted exactly to `Float`, and
  packed `Float` entries, in `byteFloatBufferBinary` and `floatByteBufferBinary` for the two
  operand orders
- rank-two transpose for ordinary `Array α` storage
- the push, the replacement and the rank-two transpose of a `Float32Array`, and, as C expressions
  that Lean inlines (`@[extern c inline]`), its reads. A `Float32Array` is a `ByteArray` with the
  proof that its bytes are those of a list of values, the four bytes of `Float32.toBits` each,
  least significant first; the C reads and writes the four bytes as one `float`, which needs a
  little-endian target (checked when the C is compiled) and the alignment of a `ByteArray`'s data.
  `Float32.toBits` gives every NaN the one word `0x7FC00000`, so the C writes that word for any NaN,
  and equal arrays of values are equal bytes, as `Float32Array.toArray_injective` states. The
  appended slice is core's `ByteArray.copySlice`
- the rounding of every entry of a `FloatArray` to binary32 into a new `Float32Array`
  (`TensorTransfer.float32Array`, `torchlean_float32_array_of_float_array`), which
  `TensorTransfer.float32OfFloat` and so every host conversion of a binary32 session's inputs and
  datasets runs (a configured CUDA session's step uploads its inputs from binary64 instead, below).
  Its Lean model is the packed `values.data.map Float.toFloat32`, which makes `float32OfFloat` the
  entrywise `Tensor.map Float.toFloat32` (`TensorTransfer.float32OfFloat_eq_map`); the C loop rounds
  with `(float)x`, the conversion Lean's runtime itself uses for `Float.toFloat32`
- the widening of every value of a `Float32Array` to binary64 into a new `FloatArray`
  (`TensorTransfer.float32Values`, `torchlean_float_array_of_float32_array`), which
  `TensorTransfer.flattenFloat32` runs, and with it the binary32 uploads that go through the
  device cache of constants and the host optimizer's reads of its state (other binary32 uploads
  copy the packed values, below). Its Lean model is the fold that pushes `Float32.toFloat` of each
  entry, the buffer of the widened tensor (`TensorTransfer.flattenFloat32_eq`, an instance of
  `TensorTransfer.foldl_push_eq_buffer_map`, which gives `flattenHalf_eq` and `flattenBFloat16_eq`
  for the 16-bit formats); the C loop widens with `(double)x`, the conversion Lean's runtime uses
  for `Float32.toFloat`
- a bounded table of the position arrays that the CUDA index entries derive from host index data,
  and of the window offset tables of the compiled convolutions and pools
  (`Shape.WindowAxes.memoTable`, `memoSourceTable`), keyed by the numbers of their geometry
  (`Shape.Positions.memo`, `torchlean_positions_memo`). Its Lean model is `compute ()`. The table
  returns a kept array, without running `compute`, only for an equal key, a matching owner and an
  equal `compute` closure. An owner matches when it is the same object as the owner the array was
  computed for, or an array of scalars with the same entries. A closure is equal when
  `torchlean_memo_same_value` finds the same code pointer, arity and fixed arguments, compared as
  runtime objects: constructors by tag, fields and scalar bytes, arrays, scalar arrays, strings and
  big numbers by contents, other objects by identity. Past 2^22 pairs of different objects the answer is
  "different", and `compute` runs. Trusted: that compiled pure code computes equal results from the
  same code and equal argument representations, and the comparison itself; the key and the owner
  only sort the table,
  so a caller's key cannot make it return another derivation's array. It holds a reference to
  every owner, key, closure and array it keeps, so none of them changes or is freed while kept
  (Lean copies a shared object before writing it). The table keeps 256 entries and 2^27 positions,
  least recently used first out

Each operation has a proof-visible Lean model, the slices and transposes in
`TorchLean/Tensor/Storage.lean` and the entrywise kernels in
`TorchLean/Tensor/Native/Pointwise.lean`.
Coordinate and buffer theorems establish the model's public tensor semantics. Compiled execution
uses `@[extern]`, so those theorems do not prove the C implementation,
Lean compiler, or machine instructions. The C code checks sizes and allocation overflow at the
FFI boundary. Regression tests compare Float exceptional cases at the bit level and check the
transposes of packed entries and of owned and shared boxed arrays against their definitions on
rectangles that end in partial tiles.

The ordinary-array transpose consumes its input according to Lean's generated calling convention. It
transposes a uniquely owned square array in place, transfers elements from a uniquely owned
rectangular array without changing their reference counts, and retains elements when the array is
shared. Correct reference counting in those branches is part of the native runtime boundary. The C
compiler auto-vectorizes the packed Float pointwise loops. Each scalar operation stays independent,
and vectorization gives no license to reassociate reductions.

The same file implements `Checkpoint.syncPath`, the `fsync` of a file or directory by path, which
`Checkpoint.writeAtomically` runs on a checkpoint before renaming it over its destination and on
the directory after the rename. With `skipUnreadable` the sync passes over a path that the process
may not open for reading (`EACCES`, `EPERM` from `open`). `Checkpoint.readLink?` reads the target
of a symbolic link (`readlink`; none on Windows, and an `EILSEQ` error for a target that is not
UTF-8). `Checkpoint.createDirAll` runs the sync with `skipUnreadable` on the parent of every
directory of the path it is given, existing or created, and, through a symbolic link on the path,
on the parents of the link's target, which `readLink?` reads. Each is an `IO` action with no Lean
model: that a completed write survives a power loss rests on the operating system and the storage
device keeping what `fsync` reports as written. A file system that cannot sync a file of that kind
is not an error, and Windows builds sync nothing, so there a completed write promises nothing about
a power loss.

A run checkpoint (`Trainer.RunCheckpoint.save` and `load` on `Store.io`) uses Lean's own file
functions, and three things about them are assumed: that `IO.FS.Handle.lock` on the directory's
`lock` file keeps other processes and handles out, which some network file systems do not do; that
`IO.FS.rename` replaces a file whole or not at all; and that `System.FilePath.readDir` returns every
generation of the directory, on which the refusal of a directory with a checkpoint of more steps
depends. A process that writes into the directory without the lock is outside the protocol.

## Native host allocation

On Linux, `scripts/lean_allocator.py` builds a private mimalloc 3.4.5 object for TorchLean's
native executables and shared libraries. It checks the source archive and Lean SDK header by
SHA-256, then compiles position-independent code with initial-exec thread-local storage. This
supports both native link modes without replacing the installed Lean runtime or the allocator
used by the Lean compiler and `#eval`.

The local patch addresses a lost global purge wakeup in mimalloc 3.4.5: a collector finishing its
scan can erase a deadline that another thread publishes during the scan. With the patch, publishing
an arena deadline completes an acquire-release atomic read-modify-write even when a global deadline
is already pending. The collector consumes that global timer with an acquire-release exchange before
taking its arena snapshot. Later publications survive scan completion, and retry publication
preserves the earliest pending deadline, so expired work left by the purge budget stays eligible.
Zero is reserved for the absence of a wakeup.

Per-arena timer, purge-bitmap, and free-range operations retain their upstream ordering. Controlled
regressions exercise collection/free interleavings and check page release through ordinary
collection. Those observations and the global memory-order argument do not constitute a Lean proof
or a complete concurrency proof of mimalloc, its compiler output, or operating-system behavior.

## LibTorch GPU runtime

The native bridge is built against a CUDA torch (`-K cuda=true`) or against a ROCm torch on AMD GPUs
(`-K rocm=true`). In both builds torch's `cuda` device is the GPU, so the CUDA names below
(`TorchLean/CUDA/`, CUDA buffers and sessions) cover AMD GPUs too, and where the two runtimes differ
the text names the HIP runtime and hipRTC. Established model primitives cross the LibTorch ATen
bridge. TorchLean keeps graph recording, tape traversal, gradient accumulation policy and the
selection of local VJPs. Native forward and backward calls run with gradient recording disabled, so
they create no second LibTorch autograd graph, local or global. `VJPMode.backend` means that a
bridge routine evaluates the selected local reverse rule. It does not hand differentiation to
LibTorch. Attention advertises `VJPMode.torchLeanTape` because Lean composes its local reverse rule
as well as traversing the tape. Spectral model composition likewise stays in Lean: FFT, frequency
mixing, and inverse FFT call the library's numerical primitives.

### The CPU as LibTorch's device

`backend := libTorch` (`--device libtorch`) runs the same bridge on CPU tensors, in a CUDA or ROCm
build or in one for the CPU alone (`-K libtorch=true`). The operators, their capsules, the claims of
the buffer kernels and every statement below hold with the CPU in place of the GPU, on these
grounds:

- ATen's CPU kernels take the place of its CUDA kernels under the same capsules and rounding
  contracts: MKL's or OpenBLAS's matrix products and FFTs, oneDNN's convolutions and ATen's
  vectorized reductions choose their order as cuBLAS, cuFFT and cuDNN do (`implementationDefined`).
- The square root, exponential, logarithm, trigonometric and hyperbolic functions, `expm1`, `log1p`,
  the error function and the power are not ATen's. On every device a kernel of the bridge
  (`math_function` in `csrc/libtorch/torchlean_libtorch.h`) calls the function of the device's C
  math library at each entry, and the generated kernels call the same one. On the CPU that is the C
  library's scalar function, at every position of a tensor of any length: ATen's CPU kernels take
  a vector library's function in full vectors and another in the entries left over, for which no
  source states a bound. The square root is IEEE 754's, and the bounds of the others are the op
  table's for `libTorch` ([Function accuracy](#function-accuracy)). ATen's softmax computes its own
  exponential, for which nothing is claimed.
- The host C++ compiler that built the bridge takes the place of NVRTC and the driver: it compiles
  the text of each generated kernel, after a header that defines the device language on the CPU
  (`csrc/libtorch/host.h`), with contraction off, and `csrc/libtorch/host.cpp` runs a launch's
  blocks on torch's intra-op threads. The compiler, its options, that header (rounding to nearest,
  the barrier and the shuffle as switches between fibers, directed rounding as one step outside the
  nearest result) and the CPU's arithmetic are trusted. So a kernel that fixes its order
  (`ReduceOrder.grid`, `cudaTree`, a left fold) and calls no function of the math library but the
  square root gives the bits it gives on CUDA, except in a NaN that an operation computed, whose
  sign and payload IEEE 754 leaves open and the two devices choose differently.
- There are no streams, device allocator, event timer or replays there: a call returns when its
  result is written, and a session runs eagerly.
- The device is the session's, not the process's: each call of a `libTorch` session selects the CPU
  for its thread while it runs, and each call of a CUDA session a CUDA device
  (`Session.Config.withRuntime`), so sessions of both backends can alternate in one process.

The CUDA tests run on the CPU in a build for the CPU alone
(`TorchLeanTest.Harness.Runtime.cudaChecks`), and compare the same entries with the same Lean
references.

### Buffers, ownership and calling conventions

- `csrc/libtorch/` contains the native tensor operations. The Lean boundary is under
  `TorchLean/CUDA/LibTorch/`, and its CUDA names identify the execution device and FFI ABI.
  LibTorch, its CUDA or ROCm dependencies, the compiler and the driver are outside Lean's proof
  kernel. [LibTorch Stable ABI](#libtorch-stable-abi) lists each ATen operator schema, C shim and
  other torch symbol the native library calls.
- Shape-erased tape values must match their native tensor element counts. Dimensions, indices and
  output sizes must fit the `UInt32` FFI ABI. Native guards must also check dtype, device and
  layout. The identity check `KernelCapsule.isImplementationOf` compares operator, provider and
  device, and it proves neither those native guards nor the arithmetic correct.
- Native eager CUDA buffers hold contiguous row-major LibTorch tensors in binary32, binary64,
  binary16 or bfloat16. Custom configured-binary arithmetic uses byte tensors carrying complete
  scalar encodings, including saved values and gradients on the same tape. Native model operators do
  not accept those encoded formats. Native handles and views follow LibTorch ownership: Lean
  finalizers release their tensor owners, and LibTorch decides when the device memory is freed.
  Borrowed Lean arguments use `@&`, and native calls must respect that calling convention. Both
  native and encoded interfaces must preserve their dtype and buffer-layout requirements.
- Uploads and downloads of binary32 and binary64 values and of index vectors convert on the host
  in plain loops of `csrc/libtorch/buffer.cpp` (`stage`, `download`), not ATen host copies: a
  binary64 value cast to binary32 with C's conversion, which rounds to nearest, ties to even, as
  ATen's copy kernel does, a binary32 value widened exactly, index vectors copied as 64-bit
  integers. The 16-bit formats keep ATen's rounding (`narrowed`). The staging of an upload of at
  least 2^20 values runs on the calling thread and on up to three helper threads that it joins
  before it returns, from a budget of three for the whole process (`split_entries`). Each entry
  is written from its own source entry and each helper starts in the calling thread's
  floating-point environment, so the words do not depend on the cut. `checkSplitStaging` in
  `TorchLeanTest.CUDA.Replay` checks binary32 and binary64 uploads of 2^20 - 1, 2^20 + 1 and
  3 * 2^20 + 7 values, from a `FloatArray` and from a `Float32Array`, against the conversion of
  each entry, and the 16-bit uploads of the packed values against those of the widened values.
- Native buffer operations are marked `@[never_extract]` where resource behavior prevents commoning
  or deletion. Effectful constructors and release calls sequence allocation and destruction. A
  `Buffer` is a copyable reference and not a linear capability, so releasing one can invalidate raw
  aliases. LibTorch tensor ownership does not prove TorchLean's handle lifetimes.
- Sparse backward and optimizer paths retain their ownership obligations for seeds, saved values,
  gradient buffers, and parameter mirrors. Lifetime and numerical regressions must exercise the
  linked LibTorch implementation under the settings used by the application.

### Conventions the bridge preserves

- The bridge must preserve TorchLean's selected local VJP conventions. These include the clamp
  derivative at the endpoints, zero at `ties = .interior` (`hardtanh_backward`), one at `.closed`
  (PyTorch 2.13's `clamp_backward`) and one half at `.split` (PyTorch 2.14's at tensor bounds;
  `Tensor.ClampTies` lists each version's rule), a totalized
  square root (`Op.sqrt clampNegative`) whose VJP multiplies the cotangent by zero on nonpositive
  inputs, equal splitting at eager elementwise min/max ties, and the smooth logarithm surrogate
  `log(softplus(x) + epsilon)`. Delegating arithmetic does not authorize replacing those rules with
  the derivative chosen by a similarly named library operation. Piecewise differentiability theorems
  retain their domain and no-tie hypotheses.
- The CUDA entries of `Op.maximum`, `Op.minimum` and `Op.clamp` build IEEE 754-2019 maximum and
  minimum from ATen's `maximum` and `minimum`, which propagate a NaN, and settle a pair of zeros by
  a sum. Their CPU rules compute the same values. The CUDA tests compare the `maximum` and `minimum`
  pullbacks with the CPU rules bit for bit at ties, infinities, signed zeros and NaN operands. They
  compare the forward values on the finite nonzero inputs of a composite test, so the values at a
  NaN or a signed zero rest on the adapter's construction. [Operator entries](#operator-entries)
  lists the operators with a CUDA entry and those without one.
- The CUDA entries of `Op.slice`, `Op.pad` and `Op.cat` (`TorchLean.NN.LibTorch.Layout`) copy words
  (ATen's `slice` and `copy_`), so their values and input pullbacks are the CPU rules' bit for bit;
  the pullback of `pad`'s value is a left fold in a generated kernel. The starts and steps they pass
  to the native calls are clamped to the axis extents, which keeps every position read. The entry of
  `Op.scatter .replace` (`LibTorch.OpKernel.scatterReplace`) copies with ATen's gather from the base
  followed by the updates, at positions the host computes from the indices, and the entry of
  `Op.cumsum` (`LibTorch.OpKernel.cumsum`) is the scan kernel of `Buffer.cumsumAxis` in the left
  fold and the orders `blocked w`, so both have the CPU rules' bits; `TorchLeanTest.CUDA.Parity`
  compares them with the CPU rules. `Op.contract`'s entry (`LibTorch.OpKernel.contraction`) is one
  batched product of the operands with their axes moved, adding in the product kernel's order, not
  the rule's left fold. `Op.pow`'s entries take ATen's `pow` and `log` and the ordinary pullbacks of
  `Numeric.powBackwardBase` and `Numeric.powerExponentBackward` without their range recovery, so a
  pullback whose intermediate overflows or vanishes differs from the CPU rule's there. `Op.erf` and
  the exact `Op.gelu` take the device's `erf` (CUDA's `erff` and `erf`, within two units in the last
  place by CUDA's documentation), not FloatLib's `Model.erf` of the CPU rule, which is correctly
  rounded where `Model.erfCertified` holds and within `u |erf x| + 2η` at every finite input.
  `TorchLeanTest.CUDA.Parity` compares each with the CPU rule and `TorchLeanTest.CUDA.Layout` `erf`
  and the exact GELU with tables, on the device it runs on.
- The comparisons `eq ne lt le gt ge`, the predicates `isNaN isInf isFinite` and the Boolean
  operators `logicalNot logicalAnd logicalOr logicalXor` at the scalar element run on the CUDA tape
  (`LibTorch.OpKernel.booleanEntry`) and keep their output as a node holding `1` and `0` in the
  operands' dtype (`SomeBuffer.contents`), which `select`, `maskedSoftmax`, `cast .bool` and the
  mask input of the attention operators read from the tape. They call the exports
  `torchlean_cuda_buffer_{eq,ne,lt,le,gt,ge,isnan,isinf,isfinite}` (ATen `eq.Tensor`, `ne.Tensor`,
  `lt.Tensor`, `le.Tensor`, `gt.Tensor`, `ge.Tensor`, `isnan`, `isinf`, `isfinite`, then `to.dtype`)
  and, for the Boolean operators, `eq` against zeros, the product, the maximum and `ne` of buffers
  of `1` and `0`. They rely on ATen's comparisons and classifications following IEEE 754 (a NaN
  compares false, `-0` equals `+0`) in each floating-point dtype, and host operands are uploaded
  only where the upload is exact (the node's dtype, else binary64 with the node widened);
  `TorchLeanTest.CUDA.TapeData` and `TorchLeanTest.CUDA.Parity` compare them with the CPU session.
- A data movement at Boolean elements (`gather`, `select`, `reshape`, `permute`, `broadcast`,
  `flip`, `slice`, `cat`) runs the CUDA entry of its scalar form (`Op.scalarForm?`,
  `LibTorch.OpKernel.onBool`) on the Boolean nodes' buffers of `1` and `0` and keeps its output as a
  Boolean node. It relies on each of those entries moving the entries of its input without
  arithmetic, so that `1` and `0` reach the output unchanged; `TorchLeanTest.CUDA.TapeData`
  compares reshaped, sliced and concatenated masks with the CPU session.
- An operator whose ports are all frozen, index, Boolean or integer data and that has no device
  entry (the bitwise and integer operators, `argmax`, `argmin`, the index codecs, the comparisons of
  integer words, the data movements of words, and those of Booleans whose scalar form has no CUDA
  entry: `pad`, `sort`, a replacing `scatter`) runs on the CUDA tape through
  `LibTorch.OpKernel.dataOnly?`: its rule over binary64 on its inputs read to the host (a frozen,
  Boolean or index node of the tape downloaded), with no native call and no node, its outputs host
  data. It relies on a session's frozen entries reaching the entry as the binary64 values of their
  binary16, bfloat16, binary32 or binary64 entries (`TensorTransfer.readFloatTensor`,
  `Buffer.toFloatArrayIO`), so a comparison gives the session scalar's result;
  `TorchLeanTest.CUDA.Parity` compares the outputs with the CPU session.
- `Op.cast` of index and integer data on the CUDA tape computes each entry on the host and uploads
  it in the session's dtype (`LibTorch.OpKernel.castUploadValue`). In binary32, binary16 and
  bfloat16 the magnitude is first rounded to odd at 53 or 24 bits, so that the upload rounds the
  integer once to the dtype, as the rule does at a scalar of that format. This relies on the upload
  rounding binary64 to binary32, binary16 and bfloat16 once, to nearest with ties to even (for the
  16-bit formats through a binary32 value rounded to odd, `narrowed` in `csrc/libtorch/buffer.cpp`),
  and on the fact that a rounding to odd with at least two more bits than the target leaves the
  second rounding equal to that of the integer (Boldo and Melquiond, 2008), which no Lean theorem
  here states;
  `TorchLeanTest.CUDA.Layout` checks integers next to ties of each dtype.
- Max pooling skips padded cells and sends each output cotangent to the first maximum in row-major
  order at ties, `0` counting above `-0` as in the IEEE 754-2019 `maximum`. NaNs propagate, with the
  last encountered NaN selected by both forward and backward (`Tensor.pool.isWinner` and
  `Tensor.poolIndices` in `TorchLean/Tensor/Window.lean`). Average pooling adds padded cells as zero
  and divides by the window cells inside the padded input when `countIncludePad` is set, and by
  those inside the input otherwise (`poolCount`); in binary16 and bfloat16 the windows that ATen's
  pooling takes are summed in binary32, each result rounded once. Implementation-defined
  accumulation order does not permit changing these selection or padding conventions.
- Seeded random operations must preserve the documented seeded-runtime contract or reject an
  unsupported request. Using a library RNG is not itself evidence of agreement with TorchLean's
  seed-to-value mapping.
- ATen chooses the implementations of matrix products, convolutions, sums and means in the left
  fold, FFTs and pooling. Their capsules advertise `implementationDefined` numerical ordering. Deterministic
  execution settings are runtime requests. They establish neither the reference left fold, nor a
  particular multiply-add contraction schedule, nor bit agreement with FloatLib. Unsupported
  requests must be reported, so that none passes silently as fulfilled.

### Kernels and host steps outside ATen

- The functions of the device's C math library (`Buffer.sqrt`, `exp`, `expm1`, `log`, `log1p`,
  `sin`, `cos`, `sinh`, `cosh`, `tanh`, `erf` and `pow`, and wherever the bridge composes one of
  them with ATen's operators) are one kernel written there for all of them and for the four native
  dtypes (`math_function`), a 16-bit dtype computed in binary32 and rounded once. The error function
  is the device's, not FloatLib's `Model.erf` of the CPU rule, and so is the exact GELU composed
  from it.
- CUDA kernels written in `csrc/libtorch/torchlean.cpp`, not ATen, compute some operations:
  `ordered_segments`, which folds each column of a segment in row order from its initial value in
  one thread (its kernel, `exact::segments`, is in `csrc/libtorch/exact.cpp`, in the four native
  dtypes), by addition or by the IEEE maximum or minimum of `Context.maximum` and `Context.minimum`
  (`extremum_source`), for the ordered column sums and scan gradients; `scatter_outer`, which folds
  the updates of one position, grouped in update order by a stable sort of the positions
  (`scatter_plan`, ATen's `sort.stable`, made once for index arrays that do not change), from the
  position's entry in one thread, by addition or by the same maximum or minimum, for
  `Buffer.scatterAddOuter` and `Buffer.scatterExtremumOuter` in every mode and native dtype, with no
  atomic operation; and the normalization row kernels (`batch_norm_rows`, its pullback
  `batch_norm_rows_bwd`, and `layer_norm_rows`), one block of threads a row of a batch, group,
  instance or layer normalization, whose row sums run in a fixed tree of their own (not ATen's
  order, which is implementation-defined as well; the sums of a binary32 row, forward and in the
  pullback, accumulate in binary64 and are rounded to binary32 once) and whose other operations are
  the IEEE operations of ATen's composite of the same normalization, rounded to the dtype after each
  one as ATen rounds (binary16 and bfloat16 through binary32, with the conversions written in the
  kernel source). `csrc/libtorch/kernels.cpp` compiles them with NVRTC, as it compiles the kernels
  of [Custom Tensor Computations](#custom-tensor-computations), and launches them through the CUDA
  driver API on torch's current stream. It also takes the device count, the device's free and total
  memory, its compute capability and grid limit, and device and stream synchronization from the
  driver. Their source, NVRTC, the driver and the device arithmetic are trusted. A bridge built with
  `-K rocm=true` against a ROCm torch uses hipRTC and the HIP runtime in their place, through the
  same calls (`csrc/libtorch/gpu.h`, `csrc/libtorch/compiler.h`), and they are trusted the same way.
  `TorchLeanTest.CUDA.Numerics` tests both kernels on binary32 and binary64 cases whose results
  change when the product rounds first or the fold runs in another order.
- The pullbacks of sigmoid and tanh (`activation_backward` in `csrc/libtorch/torchlean.cpp`) are one
  kernel each, written there (`activation_kernel`) and compiled and launched the same way: each
  thread runs, on its entry, the ATen operations of the composition it replaces, in their order and
  with their selections, the range repair of `Numeric.sigmoidTanhSlope` included. The kernel source,
  NVRTC and the device `exp`, `sqrt`, `nextafter` and `copysign` are trusted.
  `fused_activation_regressions` in `csrc/libtorch/tests/elementwise/regression.cpp` compares the
  words of the two and of sigmoid's value with that composition, written with ATen's operators, at
  every pair of special inputs and gradients and at 65,536 seeded pairs in the four dtypes.
- On binary16 and bfloat16 buffers these kernels, those of the next item and those of the kernel
  families that read no index table (`Families`: `Buffer.broadcastBinary`, the scans, the blocked
  reductions, the cumulative product's pullback and `Region.rowDifferential`) are the binary32 text
  with its scalar type replaced (`sixteen_source` in `csrc/libtorch/exact.cpp`): a scalar holds the
  format's word, `+`, `-`, `*`, `/` and every function compute in binary32 and round once to the
  format, as ATen's operations round there, and an assignment or a selection copies the word. That
  prelude is trusted. The checks named here run in the 16-bit dtypes too, against the program with
  every operation rounded to the format (`Kernel.Arithmetic.transfer`), and those of the families
  against the rule at the 16-bit scalar (`TorchLeanTest.CUDA.Order`, `TorchLeanTest.CUDA.Graph`)
  or, for broadcasts, against the operation on the broadcast operands. A formula that holds the
  format's least normal value or divides by a count that the format rounds has no 16-bit kernel, and
  the bridge refuses it there (`Pointwise.Formula.sixteen`: the Adam step and `Buffer.divCount`,
  which run a composition of ATen operations).
- The buffer operations that compute each entry from their operands' entries at the same index
  (`Buffer.meanUpdate` and `Buffer.meanUpdates`, `axpy`, the extrema, comparisons and
  classifications, `relu`, `sigmoid`, `silu`, `gelu` with `.tanh`, `clamp`, `nanToNum`, `dropout`,
  `select`, `mask`, the Huber terms and slopes, `scaledProdExp` and the pullbacks of these) are one
  kernel each, and the Adam step (`Buffer.adamStep` and `Buffer.adamSteps`) is, in binary32 and
  binary64, one for each of its two moments and one for the parameters, generated from their
  formulas in `TorchLean/CUDA/LibTorch/Pointwise.lean`: `Program.of` makes each formula a kernel
  program with the proof that its expression computes the formula (`Program.evalAt_eq_reference`),
  and `Kernel.CUDA.emitPointwise` emits it. So are the compositions of buffer operations that Lean
  code of the LibTorch runtime runs, the formulas of `Pointwise.fused` (the pullbacks of `exp`,
  `sin`, `cos`, `sinh`, `cosh`, the reciprocal, `select` and `erf`, softplus and its smooth form,
  the binary cross-entropy of logits, the smooth logarithm, `Context.orFinite` and the optimizers'
  weighted square), which `Pointwise.Fused.run` launches through `Buffer.pointwise`. The bridge
  compiles the emitted text, committed as `csrc/libtorch/pointwise_kernels.h`, with NVRTC and
  launches it as the kernels above; an operation over an array of buffers launches one kernel over a
  table of their parts. That the header is the emission is checked by
  `TorchLeanTest.CUDA.Pointwise.checkHeader`, not proved. The emitted text, NVRTC, the driver and
  the device arithmetic are trusted, and so is, for a formula that calls the exponential, a
  logarithm, the hyperbolic tangent or a trigonometric or hyperbolic function, the device's math
  library (`Kernel.CUDA.Dialect.native` with `vendor`), whose functions the buffer operations of the
  same name call too. That the formulas compute what the compositions they replace computed is
  tested, not proved (for the Adam step, that they are `optim.AdamW.update` over the reals is
  proved: `Pointwise.adam_formulas_eq_update`): `TorchLeanTest.CUDA.Pointwise.run` compares every
  word of each operation, in the four native dtypes, at every pair of the formats' special words and
  at pseudo-random words, with the formula's program evaluated on the CPU, or, for a formula that
  calls the device's math library, with a composition of buffer operations with the same function,
  whose selections and comparisons are kernels the same run checks against their programs; a fused
  formula is also compared with its own composition. A word that the program selects from its inputs
  or literals must be that word, a NaN's included, and a NaN that an operation computed may be any
  NaN. In binary16 and bfloat16 the Adam step, whose range repair computes in binary32, and
  `Buffer.mulDiv` stay compositions of ATen operations.
- A binary32 or binary64 uniform draw or Bernoulli mask (`Buffer.randIO`, `Buffer.bernoulliIO`;
  `fused_draws` in `csrc/libtorch/buffer.cpp`) is one kernel written there and compiled and
  launched the same way: each thread forms the key and its SplitMix64 word in unsigned 64-bit
  arithmetic, with the bits of the ATen integer operations that binary16 and bfloat16 draws still
  take, and divides the word by 2^32 in binary64, exactly. A draw rounds the quotient once to the
  dtype; a mask compares the exact quotient with the keep probability rounded to the dtype, both
  in binary64, as `Random.keepBit` compares exact values. A keep probability that
  is not strictly between 0 and 1 takes the ATen path, which needs no draw. The kernel source,
  NVRTC, the driver and the device arithmetic are trusted. `runRNG` in
  `TorchLeanTest.CUDA.Stress` compares whole buffers in both formats with the reference draws
  (`Random.sampleNat`, `Random.keepBit`) word for word, at three keys, five lengths and fourteen
  keep probabilities, NaN and the infinities among them.
- SOAP's basis order on the device (`Buffer.eigenOrder`, the export
  `torchlean_cuda_buffer_eigen_order` in `csrc/libtorch/torchlean.cpp`) is one kernel generated
  there: it folds each column's eigenvalue estimate from zero over the products
  `basis[i, j] * product[i, j]` and sorts the indices as `List.mergeSort` does with
  `fun i j => !(estimate j > estimate i)` (largest first; ties and NaNs where the merge sort leaves
  them), and that order selects the columns of SOAP's basis (`Session.soapRefreshCUDA`). The kernel
  source, NVRTC and the device arithmetic are trusted; `checkEigenOrder` in
  `TorchLeanTest/CUDA/Steps.lean` compares its order with `List.mergeSort` on estimates with ties,
  both zeros and NaNs, in binary32 and binary64. That it computes the specification's order is not
  proved.
- The range guards of the scaled batched product, attention's values pullback, `mul_div`, the
  tangent of `mul_div` and its pullback to the divisor run on the device, in kernels written in
  `csrc/libtorch/exact.cpp` and compiled and launched the same way: the flags of a scaled product
  and of the values pullback, each computed as ATen's operations of the same computation compute
  them, and
  the exact recovery of a flagged entry, its exact value over the rationals rounded once to the
  buffer's format, through binary64 intervals with directed rounding where both ends round alike and
  otherwise a fixed-point integer wide enough for every product of the format and the bundled
  rounding of `csrc/libtorch/binary.h`. No flag is read on the host. Their source, NVRTC, the driver
  and the device arithmetic are trusted; the recovered entries are tested bit for bit against the
  specification's exact replays (`Attention.replayProducts?`, `Attention.replayWeightedProducts?`,
  `Attention.replayWeightedValues?`, `Attention.replayVecBackwardCoefficientsRow?`) in binary32,
  binary64, binary16 and bfloat16, and so are the pointwise ones against `Context.mulDiv`,
  `Context.mulDivTangent` and `Context.mulDivTangentBackwardDivisor` at the host scalar
  (`TorchLeanTest.CUDA.Attention`). Batch normalization's fallbacks for entries that are not
  finite (the rescaled steps of a channel row with batch statistics, along any axis, the halved
  quotient with running statistics) are kernels of the same file, decided per row or entry on the
  device; they are tested bit for bit against `Normalization.normalizedRows`, `Tensor.batchNorm`
  and `BatchNorm.runningNormalized` at the host scalar in the four formats (same file). So is the
  rescaled retry of the batch mean and variance that update the running statistics
  (`Buffer.rescaledMoments`, one kernel per update, decided per row on the device), tested bit for
  bit against the CPU session's `BatchNorm.runningStatistics` in binary32 and binary16
  (`TorchLeanTest.CUDA.Normalization`).
  `TorchLeanTest.CUDA.Normalization` compares the normalization kernels with the CPU rule in
  binary64 and with binary64 in the narrower dtypes, along every axis.
- The scans of `Buffer.cumsumAxis` run in kernels of `csrc/libtorch/scan.cpp` (`exact::scan`),
  compiled and launched the same way, in the left fold and the orders `blocked w`. A long fiber is
  folded in parts, each from 32 candidate starting values at once, the words around an estimate, and
  the results are kept in a table. A walk over the tables from the first part, which starts at `+0`,
  gives the value of the fold at each part where every value it meets is a candidate of the next
  part; a part whose start is no candidate is folded again around the value the walk came to, and
  after seven rounds the parts left are folded in order. The estimates decide only the number of
  rounds: that values joined this way are the fold of the declared order is
  `Tensor.ReduceOrder.fold_blocked_eq_of_chain` (`TorchLean/Tensor/Reduce/Chain.lean`), a theorem
  about any step function; that the kernels compute the tables, the walk and the entries it speaks
  of is trusted, and `TorchLeanTest.CUDA.Order` compares the scans with the running folds in the
  four native dtypes, on fibers of up to 100,000 entries (6,250 in the 16-bit formats).
- The deterministic reductions and the extrema run in kernels of `csrc/libtorch/exact.cpp` too,
  compiled and launched the same way: the sums of `Buffer.reduceGrid` in an order `ReduceOrder.grid
  w c` in every mode, and the flat sum `Buffer.reduceSum` with deterministic algorithms, which is
  `ReduceOrder.cudaTree` (`exact::grid`, `gridEval`'s passes as one tree of adjacent pairs over the
  lanes with the bits of their indices reversed, up to 16 levels a launch: each lane's fold from
  `+0`, a binary counter over a thread's slots and the shared halving; a lane past the entries is
  `+0`, and `+0` added to a lane's fold, which is never `-0`, gives the fold), the sums of
  `Buffer.reduceSumAxis` with deterministic algorithms (`exact::ordered`, the fold in order along
  the axis, read in place), the sums of `Buffer.reducePairwise` (`exact::pairwise`, the balanced
  tree of `ReduceOrder.pairwise` eight levels a launch, each node from its two children as the tree
  reaches them), the sums of `ordered_segments` (`exact::segments`), and the row maxima of
  `Buffer.reduceMaxByRow` and `Buffer.isMaxAbsNonfinite` and the extrema of `Buffer.extremumAxis`
  (`exact::extremum`). The extrema compare entries by a key of their words that increases with the
  value, `+0` above `-0`; a NaN counts as `-∞` in a row maximum and is the result of
  `Buffer.extremumAxis`, the NaN word with the largest bits as it is (not the specification's first
  NaN, quieted), so an extremum is one word whatever the order of the comparisons. A group of 32
  threads exchanges its partial extrema by a shuffle, of width 32 on ROCm's 64-wide waves. Each sum
  step is ATen's sum of two values of the format (binary16 and bfloat16 in binary32, rounded to the
  dtype). Their source, NVRTC, the driver and the device arithmetic are trusted.
  `TorchLeanTest/CUDA/ReduceTree.lean` checks the flat sum against `reduceSumTree` on fixtures, and
  against the schedule in the host's binary32 arithmetic on an input longer than a pass's 65535
  blocks; `TorchLeanTest.CUDA.Numerics` checks the axis sums, the column sums of
  `Buffer.broadcastToBackward`, the row maxima and the extrema along an axis on fixtures in the four
  dtypes. That they compute these specifications is not proved.
- The profiler's device marks, native-call records and counters (`TorchLean.LibTorch.Timing` and
  `nativeCounter` in `TorchLean/CUDA/LibTorch/Controls.lean`; `csrc/libtorch/controls.cpp`) are
  trusted native code and measurements, and nothing about them is proved. A mark is a timed event
  that the driver (or the HIP runtime) records on torch's current stream of a device. Its time is
  trusted to be the host clock reading `host` of the device's reference event plus the runtime's
  elapsed time from that reference to the mark, scaled by the rate of the device clock against
  the host clock: the reference is recorded with the stream synchronized, between two readings of
  `std::chrono::steady_clock`, which is trusted to be the clock of `IO.monoNanosNow`, and when
  the marks are resolved a closing reference is recorded on the device's current stream the same
  way, synchronized first; the rate is the host time between the two references over their elapsed
  time. The error a
  reading carries is the larger of the two references' windows plus, for each of its two binary32
  elapsed times in milliseconds, one unit in the last place (about two microseconds at twenty
  seconds from the reference) and the timer's documented resolution (`gpu::timer_resolution_ns`:
  about half a microsecond for CUDA's event timer, about one for HIP's). A reading without a
  closing reference is timed from its reference alone, leaves the drift out of its error and is
  flagged (`Reading.corrected`), and the profiler reports it (`Issue.uncorrected`). Trusted as
  well: that the runtime's elapsed time is the device's within that resolution, that the device
  clock runs at a constant rate against the host clock between a reference and the closing one
  (the two clocks do drift apart: about 5 parts per million on the A100 the tests run on, which
  without the rate put device intervals 15 µs before their spans about 3 s after the
  reference), and that marks on one stream complete in the order they were recorded. While a
  device has marks outstanding, each closing reference becomes its reference for the marks taken
  after it, so a reading's elapsed times run from the device's latest resolution, and a mark of
  the replaced reference that the device reached before the new one is timed on the line between
  the two, so the readings lie on one line through consecutive references. A reference is
  taken again whenever `Timing.mark` marks a device with none of its marks outstanding, and never
  for a native call, which is dropped then; each thread of a profiler capture holds one mark per
  device it anchored, taken in a span of its own, for the whole capture. No mark is taken
  inside a replay region or while the stream captures. A native call is timed from the first
  buffer its export reads to its end, so host work of the export between the two marks counts as
  device time when the stream is idle. Each thread keeps the calls it records, and `Timing.calls`
  orders those of several threads by the `std::chrono::steady_clock` reading at each call's end,
  one clock for every thread, which gives the order they ended. The counters (`Counts` in
  `csrc/libtorch/torchlean_libtorch.h`) are the calling thread's: kernels compiled and the
  compiler's time and cache hits (`kernels.cpp`), launches of generated kernels, exports run, and
  bytes copied between host and device through the bridge's copies (`host_copy`, `device_copy`,
  `copy_from_host` and the uploads of `buffer.cpp` and `torchlean.cpp`); copies that ATen makes on
  its own and single values read with `item` are not counted.
- The host optimizer steps (`Buffer.axpyHost`, `Buffer.adamStepHost`,
  `TorchLean/CUDA/LibTorch/Host.lean`) are `Buffer.axpy` and `Buffer.adamStep` with the CPU as
  the device ([The CPU as LibTorch's device](#the-cpu-as-libtorchs-device)): the generated kernels,
  and for `Buffer.adamStepHost` in the 16-bit dtypes a composition of ATen operations, whose square
  roots are the C library's `sqrt` (ATen 2.13's CPU `sqrt` gave a binary32 root one unit in the last
  place below the correctly rounded one, which CUDA's is). The steps, as every native export, set
  the calling thread to rounding to nearest even with every exception masked and, on x86, subnormals
  kept (on other architectures the flush-to-zero controls stay the caller's), and restore its
  environment after, exception flags included. The elementwise C ABI harness
  (`csrc/libtorch/tests/elementwise`) checks the steps' words and the controls given back from each
  rounding mode with MXCSR's FTZ and DAZ bits clear and set. That they give the CUDA steps' words at
  every entry whose device word is not a NaN, and a NaN where it is one, is trusted: it holds when
  the two devices round each elementwise operation the same way (on ATen's CPU threads in their
  default floating-point environment), and the C library's `fma` and `sqrt` round once. A NaN result
  need not have the device's sign or payload. `TorchLeanTest.CUDA.HostOptimizer` compares both on
  fixtures in the four native dtypes (signed zeros, subnormals, values near the largest, infinities,
  NaNs, and values of every scale).
- The entrywise optimizer rules on the device (`optim.Lanes.buffer`,
  `TorchLean/NN/LibTorch/Lanes.lean`): SGD, momentum SGD, AdaGrad, RMSProp, Adadelta and any
  `optim.Lanes.Rule` run the step their host update runs (`optim.Lanes.tensor`, the same Lean
  definition), with every tensor operation performed by one buffer operation in the host's order
  (`Buffer.add`, `sub`, `mul`, `div`, `scale`, `sqrt` at `.clampNegative`, and `Buffer.select` on
  the host's tests). That the device update then has the host update's words is trusted: it holds
  when each of those ATen operations rounds as IEEE 754 does in the dtype (binary16 and bfloat16
  through binary32, which rounds as the format for these operations), and when the range recovery
  of `normalizedUpdate`, the exact quotient through binary64 at the entries that the host's flags
  mark, rounds once as the host's rational recovery does. Binary64 has no wider device format, and
  a binary64 entry that loses range there takes the exact quotient of the device's exact kernel
  (`Buffer.quotientAt`, `exact::quotient` in `csrc/libtorch/exact.cpp`), trusted to round once as
  the host's recovery does. A NaN need not have the
  host's sign or payload. The eager trainer runs a rule on batches of parameters laid out as one
  flat buffer (`Buffer.flatten`, `Buffer.unflatten`, `TorchLean/CUDA/LibTorch/Flat.lean`, native
  code in `csrc/libtorch/torchlean.cpp` with the layout of `Buffer.meanUpdates`); that an
  elementwise ATen operation on the flat buffer computes at each parameter what it computes on that
  parameter alone is trusted too. `TorchLeanTest.CUDA.EntrywiseOptimizer` compares both over
  three steps on fixtures in the four native dtypes, and the trainer's flat steps with the host
  update of its gradients.
- The same flat-batch runner (`Session.entrywiseBatches`) runs a stateless rule from one parameter
  list onto another (`ParamList.update`, `TorchLean/NN/Module/Auxiliary.lean`), such as Polyak
  averaging (`optim.Polyak.rule`: `p * tau + t * (1 - tau)`), which the RL agents use for their
  target networks. `RL.DQN.polyakRule_tensor` proves that the rule's host step is
  `RL.DQN.updateTarget` at every entry; that the device step has the host step's words is trusted
  on the same terms as above (the products `p * tau` and `t * (1 - tau)` and their sum, each one
  ATen operation in the dtype). `TorchLeanTest/CUDA/Auxiliary.lean` compares two updates in
  binary64 and binary32.
- Device predictors (`nn.Model.predictor`, `nn.Sequential.predictor`) evaluate a model's forward on
  a CUDA session without gradients over live parameters, whose tape is reset after every call; they
  are the CUDA forward of the eager runtime and carry its trust, with no assumption of their own. An
  evaluation there and one by the host interpreter (`nn.Sequential.functionalCall`) agree only to
  the rounding of the operations each backend runs (reduction orders of matrix products differ);
  `TorchLeanTest/CUDA/Auxiliary.lean` checks agreement to `1e-12` in binary64 for an MLP and
  AlphaZero's two networks, and to `1e-9` in the losses of Double DQN on a convolutional Q-network.

### Runtime evidence, settings and errors

- Runtime numerical evidence must identify the LibTorch/CUDA build, device, dtype, and relevant
  precision and determinism settings. Capsule reduction metadata alone does not record those
  choices. Bit-level agreement requires evidence for the executed operations and their rounding
  sequence.
- Runtime setting and allocator memory-fraction getters return checked `IO` results across the
  native boundary, as do configuration requests. Unknown setting IDs return errors. In `IO`
  operations the bridge maps caught native out-of-memory and allocation exceptions to
  `IO.Error.resourceExhausted`, and other caught standard exceptions become IO errors. A torch
  error reaches the bridge through the Stable ABI's C shims, which keep its message and drop its
  type, so `stable.h` tells an out-of-memory error by its message: the forms of every
  `c10::OutOfMemoryError` that torch 2.13, 2.14 and 2.15 construct (in `libc10_cuda.so`, the native
  caching allocator and the `cudaMallocAsync` one, and in `libtorch_cuda.so`, a cuDNN convolution's
  workspace) and a host allocation failure. A form that a later release adds becomes a plain IO
  error. A pure buffer operation that fails ends the process with Lean's internal panic, which
  prints the message. Successful readback records runtime state and says nothing about numerical
  agreement. Builds without LibTorch (`csrc/libtorch/unavailable.c`, generated from `abi.h`) read
  zero for the device, memory, replay and profiler counters, the known settings and the memory
  fraction, take no profiler mark and record no native call, reject unknown setting IDs and every
  other IO action, configuration requests among them, and end the process at a pure buffer
  operation.

### Attention

- Attention's mathematical definition is in `TorchLean/Tensor/Layers/Attention.lean`.
  `Buffer.attention` composes matrix products and softmax in Lean and returns output plus
  probabilities. `Buffer.attentionBackward` uses Q/K/V, saved probabilities and the output cotangent
  to compose the softmax VJP and matrix products for `dQ`, `dK` and `dV`. The tape owns the saved
  buffers. There is no native attention context or fused-provider selection. Full score and
  probability matrices use quadratic memory in sequence length. Boolean masks keep zero
  contributions at blocked coordinates and zero fully blocked rows. Finite additive attention biases
  are a separate semantic operation. Lean composition depends on the numerical primitive boundary,
  and the specification theorem does not prove those native calls correct.
- Batched attention folds batch and head axes for execution and sums shared parameter cotangents
  over the batch. Its specification and typed-graph proofs describe the mathematical operation.
  Applying those results to the LibTorch execution requires the backend agreement boundary and
  numerical evidence.

### Streams, devices and 16-bit formats

- Stream ordering, asynchronous errors, synchronization and allocator behavior belong to the native
  bridge and LibTorch runtime. They need runtime validation, and neither capsule selection nor the
  Lean tape theorem establishes them.
- The CUDA bridge's `@[extern]` symbols for the 16-bit formats, the reproducible product and the
  replay are trusted native code like the rest: buffers (`torchlean_cuda_buffer_zeros_like_io`, in
  `csrc/libtorch/buffer.cpp`), arithmetic (`cast`, `mean_updates`, `reindex`, `largest_nonfinite`
  and `householder_q`, which calls ATen's `geqrf` and `linalg_householder_product`, in
  `torchlean.cpp`; PyTorch's CUDA build loads the library of these kernels on the process's first
  call of one of them, and two threads making that call at once fail, so the first `householder_q`
  call of a process factors a `1 × 1` matrix while every other caller waits), runtime controls
  (`torchlean_libtorch_compute_capability` and `torchlean_libtorch_reset_peak_memory`, which
  restarts the allocator's peak counters on every device, in `controls.cpp`), the profiler
  (`torchlean_profiler_mark`, `resolve`, `calls`, `scope` and `counter`, in `controls.cpp`) and the
  replay
  (`torchlean_replay_new`, `begin`, `finish`, `cancel`, `stats`, `launches`, `misses` and
  `set_check`, in `replay_launch.cpp`). Their Lean declarations are in
  `TorchLean/CUDA/LibTorch/Buffer.lean`, `Kernels.lean`, `Controls.lean` and `Replay.lean`.
- Devices are trusted native code too. `torchlean_libtorch_set_thread_device` (`controls.cpp`)
  selects a device for the calling thread, `torchlean_cuda_buffer_full_like` and
  `torchlean_cuda_buffer_full_like_io` (`buffer.cpp`) make a constant in a buffer's dtype on that
  buffer's device, as `torchlean_cuda_buffer_zeros_like` does, `torchlean_cuda_buffer_device` and
  `torchlean_cuda_buffer_to_device` (`buffer.cpp`) read a buffer's device and copy it to another
  with the driver's copy on a stream of the target kept for the two devices
  (`copy_between_devices` in `kernels.cpp`), which events order after the work queued on the
  source's device and before the later work of both, and every export runs on the device of the
  buffers it reads and fails on buffers of two devices (`torchlean::Operation`); a replay logs each
  call with the device selected when it was made, captures each device's calls on a stream of its
  own, and runs a copy between devices as an island. The CUDA tests compare copies byte for byte,
  check a copy's order with the work of both devices, and compare operations, a two-stage pipeline,
  training and concurrent threads on a second device with the first, every optimizer's steps on
  parameters of both devices (`TorchLeanTest.CUDA.DeviceOptimizers`) with the same steps on the
  first, SOAP's steps on four threads of two devices at once with the same steps on the first device
  alone (`TorchLeanTest.CUDA.LinalgLoad`, which also runs alone, from the first
  QR factorization of its process), and a replay region on both devices with its calls run one by
  one; nothing here is proved.
- The 16-bit scalars are FloatLib's native carriers `FloatLib.Floats.Native.Half` and
  `FloatLib.Floats.Native.BFloat16`: interchange words with a proof that the word is not a NaN word
  other than the quiet NaN, so no value of either type lies outside its format. FloatLib proves
  their rounding from binary32 and binary64 words and their widening equal to its reference cast
  (`Carrier.ofFloat_eq_spec`, `Carrier.ofFloat32_eq_spec`, `Carrier.val_eq_spec`).
  `TorchLean/Tensor/HalfPrecision.lean` adds TorchLean's scalar instances, once for every layout.
  The arithmetic computes in Lean's `Float32`, whose native operations are opaque to Lean's logic,
  and rounds the result once more; that this is the correctly rounded result is not proved.
  FloatLib's tests compare it with its software formats on sampled operands, and
  `TorchLeanTest.Floats.HalfPrecision` trains on the CPU in both arithmetics to the same bits.
  On CUDA these scalars are ATen `float16` and `bfloat16` tensors, whose arithmetic is
  ATen's; a device NaN of any payload reads back as the one NaN.

### The claims of the buffer kernels

`TorchLean/CUDA/LibTorch/Claim.lean` states one claim, of one shape (`Buffer.Claim`), for each
buffer kernel a run or a library calls: on operands that are valid buffers of binary32 or binary64
(`Buffer.ValidIn`: reading one back gives its `size` entries) on one device and meet the conditions
the native code checks (equal lengths, extents below `2 ^ 32`, a result of fewer than `2 ^ 32`
entries, for `toDevice` a device that can hold a buffer), the result is valid, lives on its
operands' device (on the named device for `toDevice`), and reads (`Buffer.reads`, FloatLib's
values of the format, NaN payloads not told apart) as the reference list operation allows:
FloatLib's IEEE arithmetic, square root, negation, absolute value and `maximum`, the correctly
rounded function within the bound of the operand's device for `exp`, `log`, `sin`, `cos` and `tanh`
(`Buffer.mathBound`: the op table's for CUDA's Math API, or for the C library on the CPU), and
the list operation for data movement. `Claim.size`, that a valid buffer's size is its reading's
length, is proved (`Claim.size_holds`). The others are trusted premises about the native code, one
per kernel: `slice`, `concat`, `toDevice`, `swapAdjacentAtDepth`, `fullLike`, `zerosLike`, `neg`,
`abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `add`, `sub`, `mul`, `div`, `maximum`, `scale`,
`mask`, `reduceMaxByRow`, `broadcastTo`, `reduceSumAxis`, `reduceGrid`, `cumsumAxis`, `sortAxis`,
`sortAxisBackward`, `topkMaskByRow`, `gatherOuter`, `scatterAddOuter`, `scatterExtremumOuter` and
`bmm` with the reproducible product (`Buffer.Claim.<kernel>`). The reproducible
product is proved for its source (`Kernel.Matmul.source_refines_spec`), so its claim rests on the
bridge launching that source and on the emitter and the runtime compiler. A theorem that needs a
claim takes it as a hypothesis.

### Shared storage, replay and reproducible products

- A copy of a buffer that spans its whole storage shares that storage instead of cloning it (`share`
  in `csrc/libtorch/buffer.cpp`, behind `Buffer.copy` and `duplicate`), and so does a broadcast of
  such a buffer to as many entries that keeps its axes in order (`Buffer.broadcastTo`); a cast to
  the buffer's own dtype (`Buffer.cast`) returns the buffer.
  This is sound because no native operation writes into a buffer it is given: every export writes
  only tensors it allocates, pinned staging memory and error records; generated kernels take their
  inputs as `const` pointers and store only to their output; and a replay writes only into its own
  copies of outside buffers and into its value tensors, which it overwrites only when their tensor
  and storage reference counts show that no handle on them is alive. This rule is trusted, not
  checked, because a check would have to follow each in-place ATen call of the bridge (an operator
  whose name ends in `_` or an `out` overload, all in the list of
  [Dispatcher Schemas](#dispatcher-schemas)) back to the tensor it writes, which the sources do not
  show without reading each export: an added export must keep the rule.
- The device cache (`device_cache` in `csrc/libtorch/buffer.cpp`, behind `Buffer.ofConstantIO`,
  `Buffer.ofMask`, `Session.const` and `LibTorch.uploadMask`, and behind the resident uploads of the
  next item) returns, for a host array it has uploaded before in the same dtype on the same device,
  a new handle on that device tensor instead of uploading again. It finds an array by its address
  while it holds a reference to it, and a constant or a mask also by its entries (a hash, then a
  comparison of every entry). That the address names the entries rests on Lean's runtime: an array
  with more than one reference is copied, not changed, when it is updated, and the cache's
  reference keeps it from being freed and its address reused. Sharing the tensor is sound by the
  rule above. Inside a replay region constants and masks do not use the cache: a replay stages each
  call's array as it stages every upload (below). Bounded at 512 entries and the byte budget
  (`LibTorch.DeviceCache.setBudget`, 1 GiB by default), least recently used first out, except that
  the newest entry stays even above the budget; a dropped entry is uploaded again at its next call.
- Residency. A resident upload (`Buffer.ofFloatArrayIO` and `Buffer.ofBinary32ArrayIO` with
  `resident := true`, which the trainer's recordings of sample inputs pass, `Session.inputsPack`)
  looks its array up in the device cache by its address alone; an array larger than the budget takes
  the plain upload. A resident entry whose array only the cache still references is dropped at the
  next insertion: the cache reads that count from the array's header (`m_rc` of `lean.h`, one
  reference marked for threads), which rests on Lean's encoding of reference counts. Inside a replay
  region a resident upload is not logged: the region reads the cached tensor as a buffer made
  outside it, which each replay copies into its own copy on the device. A dataset bound on a CUDA
  session within the budget (`Trainer.Session.bind`) keeps each sample's value inputs as the
  buffers `Session.input` would upload for them (`Session.Stored.keep`, the same upload call), and
  its steps, losses and predictions record those buffers with no upload (`Session.record`).
  `Samples.accuracy` takes the argmax of such a prediction with ATen's `argmax` (the first largest
  entry, the first NaN first, as `Tensor.argmax` states for PyTorch), reads the marks at the labels
  with `Buffer.gatherOuter` and counts them in binary64. That the device words of a resident or kept
  input are those of the plain upload, and that ATen's argmax takes the index `Tensor.argmax` takes,
  is tested on the cases of `TorchLeanTest.CUDA.Resident`, not proved.
- Index vectors (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`) and masks reach the device as host
  uploads of a Lean `Array` of small naturals or Booleans (`upload_naturals`), the offsets of an
  outer sum through the device cache of constants above (`cached_naturals`), and its bases, like the
  plan of a scatter, as index data resident on the device in binary64, exact below `2^53`
  (`resident_naturals`, `resident_derived` in `csrc/libtorch/replay.h`), kept while the host arrays
  they were made from live and found by those arrays' addresses. A gather forms each position in one
  kernel of the bridge (`gather_outer` in `csrc/libtorch/torchlean.cpp`), trusted to read and clamp
  the two vectors as `outer_positions` does and to copy each word unchanged. A scatter's plan holds
  the positions in increasing order and the update each came from, equal positions in update order,
  trusted to be ATen's `sort.stable` of the positions; where the bases' ranges are disjoint, which
  the host decides from the arrays (`ranges_disjoint`), it holds one run a base.
  `TorchLeanTest.CUDA.Parity` compares gathers, embeddings and scatters with the CPU, and
  `TorchLeanTest.CUDA.Order` compares both exports with the folds in update order in the four native
  dtypes. The stable sort along an axis (`Buffer.sortAxis`) is ATen's `sort.stable` of integer keys
  of the entries (`order_keys`: `-0` and `0` one key, every NaN the greatest), then one kernel that
  writes the first positions kept and their entries (`sorted_entries`: a number other than a zero
  from its key's bits, a zero or a NaN from the input), trusted to give `Tensor.sort`'s order, and
  its pullback (`Buffer.sortAxisBackward`) ATen's `scatter_` of the cotangent at the indices,
  distinct along a fiber; `TorchLeanTest.CUDA.Order` compares them with `Tensor.sort`. The resident
  tensors are inputs of the recorded calls, so the exports are replayable. Positions derived from
  index data that do not change are the same array at every call (`Shape.Positions.memo`), which the
  cache finds by its address. The one exception, a binary16 or bfloat16 scatter-add with
  deterministic reductions, reads the positions on the host and refuses the region.
- A replay fills an upload's staging tensor from the call's host array at each replay, except
  when the staging copies words without floating-point arithmetic (a `Float32Array` into binary32,
  a `FloatArray` into binary64, naturals into 64-bit integers; `exact_staging`) and the array is
  the one whose words the staging holds (`Upload::staged` in `replay_log.h`): the replay keeps a
  reference to that array, so by the same rule of Lean's runtime the array has not changed. A
  bound dataset's sample is then copied to the device from the staging tensor at every replay, but
  read on the host again only when another array has been staged in its place, or after a capture,
  which drops the reference. The reference is marked for sharing when the replay is shared between
  threads or persistent, and Lean's traversals of the replay visit it. The wait for the previous
  replay before the uploads is kept either way.
  Binary32 tensors that are not constants are uploaded from their packed values
  (`Buffer.ofBinary32ArrayIO`, `upload_binary32`, a third kind of host array in the staging). The
  packed values widen to the values of the flat path (`TensorTransfer.map_toFloat_binary32Array`),
  and a binary32 buffer gets their bytes, the words an upload of the widened `FloatArray` gets, and
  other dtypes round the widening.
  The equality holds in the default floating-point environment (round to nearest, no flushing of
  subnormals, NaNs propagated rather than replaced by the default NaN); a caller that changes the
  host's controls can see the widened path differ: on x86 a DAZ the caller set applies to the
  widening that a constant upload does in Lean code before the export's `HostFloatMode` clears it,
  and on AArch64 `HostFloatMode` does not reset FZ or DN. A replay stages its uploads in the host
  floating-point environment of an export (`HostFloatMode`), as an eager upload does.
- A configured CUDA session hands the samples of `Trainer.Session.step` to the trainer's step in
  binary64 (`Trainer.Runner.Batch.binary64`, `ScalarTrainer.Inputs.binary64`), and the step uploads
  each value input from its binary64 values (`TensorTransfer.toSomeBufferOfBinary64`,
  `Session.inputBinary64`): for a scalar with `TensorTransfer.deferredInitial` (binary32, binary64)
  and no other compute dtype with `Buffer.ofFloatArrayIO`, which rounds each value once to the
  scalar's dtype, and otherwise through the host conversion (`TensorTransfer.ofFloatTensor`) as
  before. That this gives the words of uploading the conversion is the trusted claim
  `deferredInitial` states, the one the initial values of parameters (`Param.Residency.source`)
  already rest on: tested (`TorchLeanTest.CUDA.Replay` `checkBinary64Uploads`, NaN payloads,
  signed zeros, subnormals, ties and overflow; `TorchLeanTest.CUDA.BatchStep`
  `checkBinary64Batch`, the losses and parameters of three steps), not proved, in the default
  floating-point environment: the upload rounds under `HostFloatMode`, the host conversion in the
  caller's environment. The session's `predict`, its evaluation-mode `loss` and the predictions
  of the model its `finish` returns record their value inputs from binary64 values the same way
  (`Trainer.Runner.forwardBinary64`, `Trainer.Runner.evalLossBinary64`, `Evaluator.runInputs`),
  on the same claim: tested by `run.checkBinary64Predict` in `TorchLeanTest.CUDA.BatchStep`,
  which compares their words with those of the inputs cast first, also under bfloat16 mixed
  precision. A bound dataset (`Session.bind`) is converted to the scalar once and its
  samples are uploaded from that tensor as before, so its uploads keep the staging shortcut of
  replays above; a replay is kept per form of the value inputs (`ScalarTrainer.Replays`).
- With `replay` in `Session.Config` (on by default; `replay := false` turns it off), a CUDA
  training step after the first of its batch size replays the native calls of its samples and their mean as CUDA graphs, or HIP
  graphs in a ROCm build (`TorchLean/CUDA/LibTorch/Replay.lean`; `csrc/libtorch/replay.cpp`,
  `replay_capture.cpp`, `replay_launch.cpp`), one replay per batch size, per whether the loss is
  read and per form of the samples' value inputs, at most `ScalarTrainer.Replays.capacity` of them
  kept, and after each step only as many as hold at most `Session.Config.replayBytes?` bytes of
  device memory together (1 GiB by default), the step's own replay excepted
  (`ScalarTrainer.step`, `Replay.Stats.deviceBytes`). The replay is trusted because it is a
  matcher over logged native calls (`csrc/libtorch/replay*.cpp`), not a program the IR's semantics
  covers, and nothing about it is proved. A replayed region is trusted to
  compute what its logged calls compute: each captured kernel must compute, on inputs with the same
  bits, dtypes, sizes and storage, what it computes when launched alone, and each export marked
  replayable, the bridge's or a downstream library's, must meet the rules in
  `csrc/libtorch/torchlean_libtorch.h`. A step whose replay's guards miss records its samples again,
  so host effects of a forward can repeat. Buffer updates (`Ops.updateBuffers?`) do not repeat:
  inside a region each write is noted with its undo (`Session.regionWrites`), and when the
  region's results do not stand the writes are undone, the last first, before the step records
  again (`Session.endRegionWrites`); an update handed to a buffer sink inside a region stops the
  recording, and the step runs again without one (`Session.noteBufferUpdate`). The CUDA tests
  compare replays with the same calls run one by one, and at run time the first replay of every
  capture is checked that way by default (`Replay.setCheck`; `TORCHLEAN_REPLAY_CHECK=0` turns the
  check off): a capture whose kept values differ from its calls' is dropped and the step runs
  eagerly. `replay := false` or `TORCHLEAN_REPLAY=0` turns replays off. Nothing about the replay
  is proved.
- The reproducible matrix product (`Session.Config.reproducibleMatmul`,
  `LibTorch.setReproducibleMatmul`) is a process-wide switch, read once by each recording of a
  CUDA tape node and each CUDA optimizer step and passed to `Buffer.bmm`, so that a node's
  pullback uses the product of its recording. Its kernels are generated in Lean and
  proved to write `FloatLib.Numerics.BlockedDot.kernelEntry` under the contracts of the
  emitted source; that the device computes each fused multiply-add and addition as IEEE 754
  rounds them is trusted and tested, and the sign and payload of a NaN entry are not fixed.
- Convolutions as matrix products of their windows (`Session.Config.reproducibleConv`,
  `LibTorch.setReproducibleConv`, `TorchLean.LibTorch.ConvWindows`) are a process-wide switch too,
  read when a convolution is recorded.
  The entry they are meant to compute is `TorchLean.Tensor.conv` in the schedule `.reproducible`,
  `kernelEntry` on a window and a kernel row, and `TorchLean.Tensor.conv_reproducible_eq` proves
  it the convolution over a commutative semiring.
  That `Buffer.convWindows` copies the windows, that the products are the reproducible product
  on them, and that `Buffer.convWindowsBackward` adds the windows' cotangents to the input in the
  order of the kernel offsets, is native code, tested word for word against the host
  (`TorchLeanTest.CUDA.ConvWindows`), not proved. The bias gradient is ATen's sum.
- `Trainer.Session.forOptimizerValues` (`TorchLean/NN/Trainer/Session.lean`) reads the state of an
  optimizer that updates on a GPU back from its native buffers (`LibTorch.Buffer.toFloatArrayIO`),
  each value widened to binary64, and the step counts as binary64 values, exact below `2 ^ 53`.
  That these are the values the next update reads is trusted as the download is; no theorem is
  about this reader.

## LibTorch Stable ABI

The native bridge reaches torch through the LibTorch Stable ABI of torch 2.13, except for one file.
Every source but `unstable.cpp` is compiled with `TORCH_TARGET_VERSION` set to 2.13 and includes
from torch only the Stable ABI's headers. They call
each ATen operator through `torch_call_dispatcher` by its schema: `aten<"name.overload">(...)` in
`stable.h` reads the operator's schema from the generated table `schemas.h` at compile time and
boxes the arguments that schema declares. Everything else they need from torch goes through C shims.
`unstable.cpp` is compiled against torch's C++ API and holds what the Stable ABI cannot express: the
process-wide backend settings, the CUDA caching allocator's statistics, limits, stream records and
capture pools, and the identity of tensors and storages that a replay checks. Python is not
an option for them, because the Lean executables load the bridge without an interpreter. The
Dispatcher Schemas, C Shims and Unstable Remainder lists record exactly what the built library
names in torch. Operators Behind C Shims lists the operators that those shims run in turn.

- Minimum version: torch 2.13 for every entry. The build refuses an older LibTorch, and the library
  imports C shims first present in torch 2.13. The generated operator headers of torch 2.13, 2.14
  and 2.15 declare every schema below verbatim, and these releases export every C shim and unstable
  symbol below. A library built against torch 2.13 has run the CUDA tests against the torch 2.13 and
  2.15 runtimes without a rebuild (`csrc/libtorch/README.md` says which), and against torch 2.14
  only these static checks have run.
- `scripts/checks/libtorch_abi.py` checks the lists. `scripts/lake.sh lint` checks that the sources'
  operator keys are the table's, the table is the schema list, the one call of the dispatcher is
  `call` in `stable.h`, with the names of an operator key, every C shim the stable sources name is
  in the shim list, and they include only Stable ABI headers. The build also checks that the
  generated operator headers of the LibTorch it builds against declare each schema under Dispatcher
  Schemas and Operators Behind C Shims verbatim (`--torch`), that the built library names exactly
  the table's operators and no other `aten::` operator, imports exactly the listed C shims, imports
  from torch nothing else but the unstable remainder, apart from functions of the C++ standard
  library (next item), and does not link the CUDA runtime (`--library`), and that the LibTorch
  defines every torch symbol the library imports (both options). `--torch` and `--library` on a
  later release's package check that release.
- The library imports five functions of the C++ standard library without a symbol version:
  `std::__cxx11::basic_stringbuf::str` (both overloads), the default constructors of
  `std::__cxx11::basic_stringstream` and `std::__cxx11::basic_ostringstream`, and
  `std::__throw_bad_array_new_length`. `libtorch.so` of torch 2.13, 2.14 and 2.15 exports its own
  copies of them besides `libstdc++.so.6`, and comes first among the library's dependencies, so they
  bind to torch's copies, which are the standard library's code as torch's compiler built it.
- A CUDA build of the library does not link the CUDA runtime, and calls one of its functions without
  an import: after a capture that an operation refused, `replay_capture.cpp` looks
  `cudaGetLastError` up with `dlsym` in the dependencies of torch's `libc10_cuda.so` and calls it,
  to clear the error torch's own runtime calls left, which torch's check after its next kernel
  launch would otherwise report. `libtorch_abi.py` does not see this call. A ROCm build calls
  `hipGetLastError` of the HIP runtime it links instead (`take_runtime_error` in
  `csrc/libtorch/gpu.h`).
- A scalar operand is a CPU 0-dim tensor of type `scalar_operand`, which ATen's CUDA kernel of an
  operator with a device check rejects beside CUDA tensors. `stable.h` accepts it only as an
  argument of an operator in the table's list `no_device_check`, which `libtorch_abi.py --write`
  generates from the operators under Dispatcher Schemas and Operators Behind C Shims that
  torchgen's declarations mark `device_check: NoCheck`, so passing one to any other operator does
  not compile. Nor does passing one at a parameter with an alias annotation (`Tensor(a)`,
  `Tensor(a!)`), which the operator writes or returns a view of. A thread keeps every scalar operand
  it makes, by the bits of its value and its dtype, and passes the same tensor to its later calls
  with that value and dtype (`detail::kept_operand`, at most 256 at a time per thread). That relies
  on no call writing an operand: the alias rule keeps operators from it, and the four calls that
  take an operand's tensor out of its type (`conv_pool.cpp`, `torchlean.cpp`) pass it to
  `eq.Tensor`, which only reads it. `add` and `sub` pass theirs to `subtract.Tensor`, which calls
  `sub.Tensor`, and `stable.h` asserts that the list holds `sub.Tensor`. With a pip package, which
  has those declarations beside it, `--torch` checks the list against the release's. An SDK
  without them leaves the list unchecked.
- The Stable ABI of torch 2.13 to 2.15 has no C shim that reads whether a tensor requires gradients.
  No tensor the bridge makes does: no listed schema or C shim takes `requires_grad` or sets the
  flag, and every entry point that Lean calls computes with grad mode off.
  `torchlean_cuda_buffer_of_handle`, which only the native tests call, computes with the caller's
  grad mode, so a native test checks that a tensor it boxes doesn't require gradients.

### Dispatcher Schemas

Each ATen operator schema the bridge calls through the dispatcher, exactly as torch's generated
operator headers declare it.

- `empty.memory_format(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`,
  `empty_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None,
  bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`, `zeros(SymInt[] size, *,
  ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) ->
  Tensor`, `zeros_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`, `ones(SymInt[]
  size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None)
  -> Tensor`, `ones_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`,
  `fill_.Tensor(Tensor(a!) self, Tensor value) -> Tensor(a!)`, `zero_(Tensor(a!) self) ->
  Tensor(a!)`: new tensors and fills, for results, scratch space, constants and masks.
- `clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor`, `contiguous(Tensor(a) self,
  *, MemoryFormat memory_format=contiguous_format) -> Tensor(a)`, `copy_(Tensor(a!) self, Tensor
  src, bool non_blocking=False) -> Tensor(a!)`, `to.dtype(Tensor(a) self, ScalarType dtype, bool
  non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`,
  `to.dtype_layout(Tensor(a) self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat?
  memory_format=None) -> Tensor(a)`: owned contiguous copies of results and views, copies into a
  given buffer, dtype conversions, and transfers between the host and the selected device.
- `expand(Tensor(a) self, SymInt[] size, *, bool implicit=False) -> Tensor(a)`, `expand_as(Tensor(a)
  self, Tensor other) -> Tensor(a)`, `narrow(Tensor(a) self, int dim, SymInt start, SymInt length)
  -> Tensor(a)`, `permute(Tensor(a) self, int[] dims) -> Tensor(a)`, `reshape(Tensor(a) self,
  SymInt[] shape) -> Tensor(a)`, `select.int(Tensor(a) self, int dim, SymInt index) -> Tensor(a)`,
  `slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) ->
  Tensor(a)`, `squeeze.dim(Tensor(a) self, int dim) -> Tensor(a)`, `transpose.int(Tensor(a) self,
  int dim0, int dim1) -> Tensor(a)`, `unsqueeze(Tensor(a) self, int dim) -> Tensor(a)`,
  `view(Tensor(a) self, SymInt[] size) -> Tensor(a)`: views that give a flat row-major buffer the
  shape an operation needs, for broadcasts, permuted and transposed axes, sub-ranges (strided
  along every axis in `Buffer.stridedSlice` and `Buffer.stridedEmbed`, the entries of `Op.slice`,
  `Op.pad` and `Op.cat`), single entries, and unit axes added or removed.
- `as_strided(Tensor(a) self, SymInt[] size, SymInt[] stride, SymInt? storage_offset=None) ->
  Tensor(a)`, `diagonal(Tensor(a) self, int offset=0, int dim1=0, int dim2=1) -> Tensor(a)`,
  `unfold(Tensor(a) self, int dimension, int size, int step) -> Tensor(a)`, `view.dtype(Tensor(a)
  self, ScalarType dtype) -> Tensor(a)`, `resolve_neg(Tensor(a) self) -> Tensor(a)`: views for a run
  of a storage by its offset (the buffers of one storage that running means update together), the
  diagonal of a triangular factor, the windows of a convolution, the bits of a tensor as integers or
  bytes (the round-to-odd step of conversions to the 16-bit formats, and a replay's first check),
  and a tensor without lazy negation.
- `geqrf(Tensor self) -> (Tensor a, Tensor tau)`, `linalg_householder_product(Tensor input,
  Tensor tau) -> Tensor`: the Householder QR factorization of SOAP's preconditioner bases, in the
  two steps of `linalg_qr`, whose `str` mode the dispatcher call cannot pass.
- `cat(Tensor[] tensors, int dim=0) -> Tensor`, `stack(Tensor[] tensors, int dim=0) -> Tensor`,
  `flip(Tensor self, int[] dims) -> Tensor`, `repeat_interleave.Tensor(Tensor repeats, *, SymInt?
  output_size=None) -> Tensor`: joining buffers along an axis, reversing axes (`Op.flip`'s entry,
  `Buffer.flip`, and the reverse scans of backward passes) and repeating entries by counts (the
  frontier of tree expansion).
- `index_select(Tensor self, int dim, Tensor index) -> Tensor`, `gather(Tensor self, int dim, Tensor
  index, *, bool sparse_grad=False) -> Tensor`, `scatter.src(Tensor self, int dim, Tensor index,
  Tensor src) -> Tensor`, `scatter_.src(Tensor(a!) self, int dim, Tensor index, Tensor src) ->
  Tensor(a!)`, `scatter_add_(Tensor(a!) self, int dim, Tensor index, Tensor src) -> Tensor(a!)`,
  `masked_fill.Tensor(Tensor self, Tensor mask, Tensor value) -> Tensor`, `where.self(Tensor
  condition, Tensor self, Tensor other) -> Tensor`, `sort.stable(Tensor self, *, bool? stable, int
  dim=-1, bool descending=False) -> (Tensor values, Tensor indices)`: selection by index tensors and
  masks, for gathers and scatters at the positions `base[i] + rest[j]` that the device forms from
  two uploaded vectors (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`), with accumulation for
  repeated positions (a stable sort of the positions groups each position's updates in update order
  for an ordered fold), the stable sort along an axis and its pullback, the top-k mask (the first k
  positions of the stable descending sort of integer keys with the NaNs the least), the tie counts
  of the scatter extremum pullback (`Buffer.scatterExtremumOuterBackward`), one-hot rows, masked
  fills and the elementwise choice between two tensors.
- `abs(Tensor self) -> Tensor`, `neg(Tensor self) -> Tensor`, `reciprocal(Tensor self) -> Tensor`:
  unary elementwise functions, both the buffer API's elementwise operations and parts of the
  activations, losses, normalizations and optimizer steps the bridge composes. The functions of the
  math library are kernels of the bridge (`math_function`).
- `mul.Tensor(Tensor self, Tensor other) -> Tensor`, `div.Tensor(Tensor self, Tensor other) ->
  Tensor`, `minimum(Tensor self, Tensor other) -> Tensor`, `fmax(Tensor self, Tensor other) ->
  Tensor`, `fmin(Tensor self, Tensor other) -> Tensor`, `nextafter(Tensor self, Tensor other) ->
  Tensor`: elementwise arithmetic of two tensors, a scalar operand being a 0-dim CPU tensor as a
  `Scalar` overload's wrapped number is, and `nextafter` for a last-place repair.
- `eq.Tensor(Tensor self, Tensor other) -> Tensor`, `gt.Tensor(Tensor self, Tensor other) ->
  Tensor`, `lt.Tensor(Tensor self, Tensor other) -> Tensor`, `ne.Tensor(Tensor self, Tensor other)
  -> Tensor`, `isfinite(Tensor self) -> Tensor`, `isinf(Tensor self) -> Tensor`, `isnan(Tensor self)
  -> Tensor`, `signbit(Tensor self) -> Tensor`, `logical_and(Tensor self, Tensor other) -> Tensor`,
  `logical_not(Tensor self) -> Tensor`, `logical_or(Tensor self, Tensor other) -> Tensor`:
  comparisons, IEEE 754 class tests and Boolean logic, for the masks of piecewise rules and their
  derivatives, for NaN, infinities and signed zeros.
- `bitwise_and.Tensor(Tensor self, Tensor other) -> Tensor`, `bitwise_right_shift.Tensor(Tensor
  self, Tensor other) -> Tensor`, `bitwise_xor.Tensor(Tensor self, Tensor other) -> Tensor`: the
  64-bit SplitMix mixing behind the seeded random operations (`uniform`, `bernoulli` and `dropout`)
  in binary16 and bfloat16; binary32 and binary64 draws are one generated kernel (`fused_draws`).
- `sum(Tensor self, *, ScalarType? dtype=None) -> Tensor`, `sum.dim_IntList(Tensor self, int[1]?
  dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor`, `amax(Tensor self, int[1] dim=[],
  bool keepdim=False) -> Tensor`,
  `all(Tensor self) -> Tensor`, `any(Tensor self) -> Tensor`, `any.dim(Tensor self, int dim, bool
  keepdim=False) -> Tensor`, `argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor`,
  `cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor`, `softmax.int(Tensor self, int
  dim, ScalarType? dtype=None) -> Tensor`: reductions of a tensor or along an axis (sums, the
  largest of the integer tie counts that `count_bound` reads, Boolean tests and the index of a
  maximum), prefix sums, and softmax along rows.
- `bmm(Tensor self, Tensor mat2) -> Tensor`, `convolution(Tensor input, Tensor weight, Tensor? bias,
  SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding,
  SymInt groups) -> Tensor`, `convolution_backward(Tensor grad_output, Tensor input, Tensor weight,
  SymInt[]? bias_sizes, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed,
  SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)`,
  `avg_pool2d(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, bool
  ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor`,
  `avg_pool2d_backward(Tensor grad_output, Tensor self, int[2] kernel_size, int[2] stride, int[2]
  padding, bool ceil_mode, bool count_include_pad, int? divisor_override) -> Tensor`,
  `avg_pool3d(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0, bool
  ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor`,
  `avg_pool3d_backward(Tensor grad_output, Tensor self, int[3] kernel_size, int[3] stride, int[3]
  padding, bool ceil_mode, bool count_include_pad, int? divisor_override) -> Tensor`,
  `max_pool2d_with_indices(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0,
  int[2] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)`,
  `max_pool2d_with_indices_backward(Tensor grad_output, Tensor self, int[2] kernel_size, int[2]
  stride, int[2] padding, int[2] dilation, bool ceil_mode, Tensor indices) -> Tensor`,
  `max_pool3d_with_indices(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0,
  int[3] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)`,
  `max_pool3d_with_indices_backward(Tensor grad_output, Tensor self, int[3] kernel_size, int[3]
  stride, int[3] padding, int[3] dilation, bool ceil_mode, Tensor indices) -> Tensor`: ATen's
  kernels for batched matrix products, for convolutions forward, transposed and backward, and for
  2-D and 3-D average and max pooling and their backward passes. An average pool of a 16-bit dtype
  and its backward pass run in binary32 and round each result once.
- `fft_rfft(Tensor self, SymInt? n=None, int dim=-1, str? norm=None) -> Tensor`,
  `view_as_real(Tensor(a) self) -> Tensor(a)`, `view_as_complex(Tensor(a) self) -> Tensor(a)`,
  `imag(Tensor(a) self) -> Tensor(a)`, `_fft_c2r(Tensor self, int[] dim, int normalization, SymInt
  last_dim_size) -> Tensor`: the real FFT and its inverse, of a 16-bit dtype in binary32 with each
  result rounded once. `_fft_c2r` is the operator inside
  `fft_irfft`, called directly because `fft_irfft` takes its normalization as a `str`, which the
  torch 2.13 dispatcher leaks. `libtorch_abi.py --torch` checks a release's operator headers for a
  change to its schema.

### C Shims

Each C function of torch's shim headers that the library imports: `torch/csrc/stable/c/shim.h`,
`torch/csrc/inductor/aoti_torch/c/shim.h` and its generated
`torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h`. `stable.h` and the sources name some, and
the inline code of torch's stable headers calls the rest. `torch_call_dispatcher`, the list
functions, `torch_get_const_data_ptr`, `torch_get_mutable_data_ptr` and
`aoti_torch_aten_subtract_Tensor` are present from torch 2.10, `torch_dtype_float8_e8m0fnu` and
`torch_dtype_float4_e2m1fn_x2` from 2.11, `torch_new_stable_ivalue`, `torch_delete_stable_ivalue`
and the two message functions from 2.13, and the others in earlier releases.

- `torch_call_dispatcher`, `torch_new_stable_ivalue`, `torch_delete_stable_ivalue`,
  `torch_new_list_reserve_size`, `torch_list_push_back`, `torch_list_size`, `torch_list_get_item`,
  `torch_delete_list`: the boxed call of every schema above, with torch-allocated payloads for
  present optional arguments and lists for list arguments, which the dispatcher takes over.
  `stable.h` frees them itself when a later argument of the call fails to box.
- `torch_exception_get_what`, `torch_exception_get_what_without_backtrace`: the message of a failed
  C call, which `stable.h` throws without the backtrace and torch's inline error check also prints,
  with the backtrace, to standard error.
- `aoti_torch_new_tensor_handle`, `aoti_torch_delete_tensor_object`, `aoti_torch_is_defined`,
  `aoti_torch_get_dim`, `aoti_torch_get_numel`, `aoti_torch_get_size`, `aoti_torch_get_sizes`,
  `aoti_torch_get_dtype`, `aoti_torch_dtype_element_size`, `aoti_torch_get_device_type`,
  `aoti_torch_get_device_index`, `aoti_torch_is_contiguous`, `torch_get_const_data_ptr`,
  `torch_get_mutable_data_ptr`: the ownership of a tensor handle, the metadata the bridge's guards
  check, and the data pointers of uploads, downloads and kernel launches, as `torch::stable::Tensor`
  reads them.
- `aoti_torch_dtype_bfloat16`, `aoti_torch_dtype_bool`, `aoti_torch_dtype_complex128`,
  `aoti_torch_dtype_complex32`, `aoti_torch_dtype_complex64`, `aoti_torch_dtype_float16`,
  `aoti_torch_dtype_float32`, `aoti_torch_dtype_float64`, `aoti_torch_dtype_float8_e4m3fn`,
  `aoti_torch_dtype_float8_e4m3fnuz`, `aoti_torch_dtype_float8_e5m2`,
  `aoti_torch_dtype_float8_e5m2fnuz`, `aoti_torch_dtype_int16`, `aoti_torch_dtype_int32`,
  `aoti_torch_dtype_int64`, `aoti_torch_dtype_int8`, `aoti_torch_dtype_uint16`,
  `aoti_torch_dtype_uint32`, `aoti_torch_dtype_uint64`, `aoti_torch_dtype_uint8`,
  `torch_dtype_float8_e8m0fnu`, `torch_dtype_float4_e2m1fn_x2`, `aoti_torch_device_type_cpu`,
  `aoti_torch_device_type_cuda`, `aoti_torch_device_type_meta`, `aoti_torch_device_type_mps`,
  `aoti_torch_device_type_privateuse1`, `aoti_torch_device_type_xpu`,
  `aoti_torch_memory_format_contiguous_format`: the runtime's codes for every dtype and device type
  and for the contiguous memory format, which torch's conversions of `ScalarType`, `DeviceType` and
  `MemoryFormat` values switch over.
- `aoti_torch_create_tensor_from_blob`, `aoti_torch_scalar_to_tensor_float64`,
  `aoti_torch_scalar_to_tensor_int64`, `aoti_torch_item_bool`, `aoti_torch_item_int64`: host views
  of Lean-owned memory for uploads and downloads, the 0-dim CPU tensors that stand for scalar
  operands, and the values of one-element tensors.
- `aoti_torch_aten_subtract_Tensor`, `aoti_torch_aten_pad`: floating-point addition and subtraction
  (`subtract.Tensor`, whose `alpha` is a `Scalar`, which the dispatcher rejects) and zero padding
  (`constant_pad_nd` takes a `Scalar` value, and `pad` a `str` mode), through torch's generated C
  shims, which take those arguments as C values.
- `aoti_torch_create_cuda_guard`, `aoti_torch_delete_cuda_guard`,
  `aoti_torch_get_current_cuda_stream`, `aoti_torch_grad_mode_is_enabled`,
  `aoti_torch_grad_mode_set_enabled`: the CUDA device guard around calls on the selected device,
  torch's current stream, on which the generated kernels launch, and the grad mode that every entry
  point running a torch operation turns off; the entry points that read or set only the bridge's
  own state (a buffer's dtype and device, the thread's device, a setting) run none.
- `aoti_torch_cuda_guard_set_index`: the device of a running operation, which the first buffer it
  reads moves its guard to.
- `aoti_torch_get_storage_size`, `aoti_torch_get_storage_offset`, `aoti_torch_get_strides`,
  `aoti_torch_get_data_ptr`: the bytes of a tensor's storage and where a tensor lies in it, by which
  a copy shares a buffer that spans its whole storage, running means find the buffers of one
  storage, and a replay accepts an outside buffer that is a contiguous part of a storage and copies
  the outside buffers of one storage within 1 MiB of each other in with one copy.
- `aoti_torch__reinterpret_tensor`: the view of a contiguous tensor at other sizes with contiguous
  strides, made without a call of the dispatcher: the view `reshape` returns for it
  (`torchlean::reshape` in `stable.h`), where a tensor that is not contiguous goes to `reshape`;
  each result of `Buffer.meanUpdates` as the part of the buffer the results of one dtype share at
  its offset (`part_of` in `torchlean.cpp`), the view `narrow` would return; the view that
  `Buffer.broadcastTo` copies out (`torchlean_cuda_buffer_broadcast_to`), a contiguous buffer read
  at the output's sizes with the stride of the axis that the map names, and zero at an axis that
  is inserted or expanded, made only after the map, the extents and the buffer's size have been
  checked, so that every index is inside the buffer; and each outside buffer
  of a replay as the part of the replay's copy of its run at the buffer's place in its storage
  (`capture` in `replay_capture.cpp`), so that the graphs read it with the alignment the eager calls
  saw.
- `aoti_torch_empty_strided_pinned`: pinned host memory for uploads that do not block the host and
  for a replay's staged inputs.
- `aoti_torch_create_cuda_stream_guard`, `aoti_torch_delete_cuda_stream_guard`,
  `torch_get_current_cuda_blas_handle`: a replay's own stream of each device as torch's current
  stream there while a region is captured, and the cuBLAS handle torch makes for each, made before
  the capture. A copy between devices makes its own stream current the same way while it allocates
  its result.
- `torch_parallel_for`, `torch_get_num_threads`: the launch of a generated kernel on the CPU, over
  torch's intra-op threads.
- `aoti_torch_abi_version`: the release of the loaded torch runtime, which
  `TorchLean.LibTorch.version` reports and the allocator calls of `unstable.cpp` check.

### Operators Behind C Shims

Each ATen operator that a listed C shim runs for the bridge, exactly as torch's generated operator
headers declare it, read off the shims' code and the functions it calls in torch 2.13, 2.14 and
2.15, which run the same operators. `libtorch_abi.py --torch` checks each schema against a release's
operator headers and reads its device check from torchgen's declarations, but it does not follow the
shims' code again.

- `subtract.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`: floating-point addition
  and subtraction, through `aoti_torch_aten_subtract_Tensor`. It is a composite operator, so it has
  no device check of its own.
- `sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`: the operator
  `subtract.Tensor` calls, which receives the CPU 0-dim operand of `add` and `sub` in `stable.h`
  beside a CUDA tensor. `stable.h` checks at compile time that torch declares it without a device
  check.
- `pad(Tensor self, SymInt[] pad, str mode="constant", float? value=None) -> Tensor`: zero padding,
  through `aoti_torch_aten_pad`.
- `item(Tensor self) -> Scalar`: the value of a one-element tensor, through `aoti_torch_item_bool`
  and `aoti_torch_item_int64`.
- `scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None,
  bool? pin_memory=None) -> Tensor`: the CPU 0-dim tensor of a scalar operand, through
  `aoti_torch_scalar_to_tensor_float64` and `aoti_torch_scalar_to_tensor_int64`.
- `clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor`: the copy the shims of
  `subtract.Tensor` and `pad` make of an input whose conjugate or negative bit is set. No tensor of
  the bridge has either bit, since no operator it calls sets the conjugate bit, and `imag`, the one
  that can set the negative bit, sets it only on a conjugate input.
- `empty_strided(SymInt[] size, SymInt[] stride, *, ScalarType? dtype=None, Layout? layout=None,
  Device? device=None, bool? pin_memory=None) -> Tensor`: the tensor
  `aoti_torch_create_tensor_from_blob` makes for a null data pointer, which `host_view` passes for
  an empty buffer. With no elements, it and a view of the buffer agree.

### Unstable Remainder

Each other torch symbol the library imports, all from `unstable.cpp`, demangled and without
parameters. Each is defined out of line, in `libtorch_cpu.so`, `libtorch_cuda.so`, `libc10.so` or
`libc10_cuda.so`, so the library binds it by name. The settings and the allocator entry have the
same mangled name in torch 2.13, 2.14 and 2.15. The entries for the fill setting, stream records,
peer access, a replay's capture, the cuBLAS workspaces and tensor identity are checked against torch
2.13 only.

- `at::globalContext`, `at::Context::allowTF32CuBLAS`, `at::Context::setAllowTF32CuBLAS`,
  `at::Context::allowTF32CuDNN`, `at::Context::setAllowTF32CuDNN`,
  `at::Context::deterministicAlgorithms`, `at::Context::deterministicAlgorithmsWarnOnly`,
  `at::Context::setDeterministicAlgorithms`, `at::Context::setDeterministicCuDNN`,
  `at::Context::benchmarkCuDNN`, `at::Context::setBenchmarkCuDNN`,
  `at::Context::userEnabledFlashSDP`, `at::Context::setSDPUseFlash`,
  `at::Context::userEnabledMemEfficientSDP`, `at::Context::setSDPUseMemEfficient`,
  `at::Context::userEnabledMathSDP`, `at::Context::setSDPUseMath`,
  `at::Context::userEnabledCuDNNSDP`, `at::Context::setSDPUseCuDNN`,
  `at::Context::userEnabledCuDNN`, `at::Context::setUserEnabledCuDNN`,
  `at::Context::setFloat32MatmulPrecision`, `at::Context::setAllowFP16ReductionCuBLAS`,
  `at::Context::setAllowBF16ReductionCuBLAS`, `at::Context::setAllowFP16BF16ReductionMathSDP`:
  process-wide backend settings, which no C shim reads or sets, for the bridge's initial policy
  (full-precision binary32 matrix products and convolutions, no reduced-precision reductions, no
  cuDNN benchmarking, deterministic algorithms on request) and the runtime settings of
  `TorchLean.LibTorch`, IDs 0 to 8.
- `at::Context::setDeterministicFillUninitializedMemory`: part of the initial policy, which turns
  off the fill of fresh allocations that deterministic mode adds, one launch each.
- `at::_ops::record_stream::call`, `c10::cuda::getStreamFromExternal`: `Tensor::record_stream`,
  whose `Stream` parameter the dispatcher call cannot pass, for the inputs of a generated kernel
  launched without waiting: the allocator keeps their memory until the launch has run. A copy
  between devices records its source on its copy stream and its result on the target's current
  stream the same way.
- `at::cuda::get_p2p_access`: a copy between devices gives its device direct access to the memory
  of the source's device by the call ATen's copies between devices make, which also tells the
  caching allocator.
- `at::cuda::MemPool::graph_pool_handle`, `at::getHostAllocator`, `c10::cuda::CUDAStream::stream`,
  `c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::parseArgs`,
  `c10::utils::get_env[abi:cxx11]`: a replay's capture, which routes its device and pinned host
  allocations to a private pool of the allocators, as torch's own CUDA graphs do, and refuses the
  allocator configurations graphs do not support (the configuration's inline accessor parses
  `PYTORCH_CUDA_ALLOC_CONF`).
- `at::cuda::getCurrentCUDABlasLtHandle`, `at::cuda::getCUDABlasLtWorkspace`,
  `at::cuda::clearCublasWorkspacesForStream`: the cuBLASLt workspace of each of a replay's
  streams, made before the capture and freed before the stream is destroyed.
- `at::cuda::cublas_handle_stream_to_workspace`, `at::cuda::cublaslt_handle_stream_to_workspace`:
  the workspaces cuBLAS and cuBLASLt keep for each handle and stream, by whose addresses a replay
  finds the segments of its streams that hold its matrix products' workspaces
  (`Replay.Stats.deviceBytes`). The maps come back in the layout of the headers'
  `WorkspaceMapWithMutex`, so they are read, with the allocator's snapshot below, only when the
  runtime is the headers' release.
- `c10::UndefinedTensorImpl::_singleton`, `c10::TensorImpl::throw_storage_access_error`: what the
  inline accessors of `at::Tensor` import, for the identity and reference counts of a tensor and its
  storage and its lazy negation and conjugation bits, which a replay checks of outside buffers and
  of the tensors of its last run. These accessors read `TensorImpl` and `StorageImpl` at the offsets
  of the headers the library is built against, with no release check.
- `c10::cuda::CUDACachingAllocator::allocator`: the CUDA caching allocator's statistics,
  `emptyCache`, memory fraction, peak reset and capture pools, which no C shim exposes. The calls go
  through its virtual functions at the slots of the headers the library is built against, and throw
  unless the loaded runtime is torch 2.13, 2.14 or 2.15, which have the same slots. The check reads
  only the runtime's release, so it guards the slots only for a library built against one of these
  releases. The allocator's snapshot, from which a replay counts the segments of its pool and those
  of its stream that hold its islands' results or its workspaces, not those of an earlier pool whose
  values are still held (`Replay.Stats.deviceBytes`), comes back in the layout of the headers'
  `SnapshotInfo`, checked against torch 2.13 only, so it is read only when the runtime is the
  headers' release; on another, a replay counts the storages of the values its graphs keep in their
  place.

## Custom tensor computations

### Generated kernels

`TorchLean.NN.Kernel.Function` applies scalar functions to tensors on CPU or compiles supported
native and configured binary calculations to CUDA. The field `Program.evalAt_eq_reference` and the
theorems `Program.eval_targetLower_eq_reference` and `Program.eval_emitLower_eq_reference` prove
source correspondence through the expression and statement representations.
`Kernel.CUDA.denotes_emit` connects emitted source semantics under supplied arithmetic and reader
contracts. The runtime compiler (NVRTC, or hipRTC in a ROCm build), the GPU driver, hardware
arithmetic, concurrent error recording and foreign memory are outside these theorems. The native
bridge reads back each kernel's error record, so a read outside an input becomes an IO error, keeps
input owners alive until completion, and bounds its caches of loaded modules and compiled programs.
It borrows the input array a launch is given and takes no reference of its own to an input buffer
(`lean_array_get_core`), so a launch keeps no input alive after it returns. A launch whose
expression reads every input only at the output index (`Expr.readsAt 0`, `Launch.pointwise`;
`Expr.eval_eq_of_readsAt` states what that means for the expression's value) over inputs of the
output's size, which the bridge checks before it launches, cannot read outside an input: it runs
without the error record, the bridge records its inputs on the stream instead of waiting, and a
replay region captures it. That the emitted source reads where its expression does is the
emitter's correspondence above. The reproducible matrix product is another exception: its kernel reads directly after a guard of its
extents, which `TorchLean.Kernel.Matmul.fits` and its tiled and staged companions prove keeps every
read inside inputs of those extents, and the bridge records its inputs on the stream instead of
waiting. Those checks are native implementation obligations.

The kernel families of the LibTorch runtime (`TorchLean.LibTorch.Families`: an operation on
operands broadcast by any axis map, read in place, max pooling and its pullback, the log-softmax and cross-entropy rows and their pullbacks,
the scans and their pullbacks, and the reductions in an order `blocked w`) read directly the same
way. Each family's kernel is the expression `Program.of` makes from its
Lean function, with `Program.evalAt_eq_reference`. Its certificate of direct reads is
`Kernel.Expr.fits_of_readsWithin`: a bound analysis of its index arithmetic (`Expr.readsWithin`),
run on each shape when the kernel is generated, bounds every read below its input's extent.
`Kernel.CUDA.direct` renders it as the thread kernel whose text `Kernel.CUDA.Thread.denotes_ofExpr`
gives the expression's value at every entry, its functions of one scalar the device's
(`Dialect.native` with `vendor`), as for the pointwise formulas. Trusted: the bridge's checks of
the extents and planes before it launches into an uninitialized output
(`torchlean_cuda_buffer_generated`), its cache of the generated kernels by the key Lean gives
(`direct_source`, which a key that does not determine the kernel would make return another
shape's), and the index tables (`index_tables` in `csrc/libtorch/kernels.cpp`): ATen's `ones`,
`cumsum`, `bitwise_right_shift` and `bitwise_and` on 64-bit integers and the conversion to the
format, whose entry `i` the families read as `i / 2 ^ 16` and `i % 2 ^ 16`.

A composite of the CUDA tape written as a graph of primitives with one output runs the same way
(`TorchLean.LibTorch.Region.family`), and its expression is proved: `IR.Graph.entry?` gives the
output's entry over the graph's inputs, and `IR.Graph.entry?_sound` proves that it computes the
graph's output at every scalar whose kernel arithmetic computes its own operations, as `Float32`'s
and `Float`'s do. Layer normalization's pullback (`Buffer.layerNormBackward`) takes its input
gradient from one such kernel, the graph of `Normalization.rowDifferential`
(`IR.rowDifferentialGraph_sound`), and its sums from `Buffer.reduceSumAxis`. Trusted besides what
the families trust: that composition of the buffer operations.

The bridge also keeps the machine code it compiles on disk, a cache of the runtime compiler's
output (`disk` in `csrc/libtorch/kernels.cpp`), so a later process loads a kernel instead of
compiling it again. Each file holds its whole key. A GPU's is the compiler's name, version and
options (`--fmad=false` among them) with the text of the bundled header (`compiler::identity`), the
driver's version, the device architecture and the kernel source. The CPU's is the C++ compiler's
path, version and options, the CPU's feature flags and the texts of the headers (`host::identity`),
and the kernel source; it does not name the C library, which the loader links when it loads the
kernel. A process uses a file only where
that key is its own, byte for byte, and its machine code has the hash the file records, so a new
compiler, option, header, driver, architecture or source misses every file made before. A file is
written under a name of its own and renamed into place, so concurrent processes see a whole entry
or none. The directory is the one
`TORCHLEAN_KERNEL_CACHE` names (`off` turns the cache off), else `kernels` under
`TORCHLEAN_BUILD_ROOT`, else `torchlean/kernels` under `XDG_CACHE_HOME` or `~/.cache`. Its files
are trusted as the compiler's output is: whoever can write the directory can change the kernels a
process runs. Machine code that the driver or the dynamic loader refuses is compiled again.

The functions of one scalar render only where IEEE 754 fixes their results (`Kernel.UnaryOp.isExact`:
the absolute value and the square root rounded once), and the tests are the NaN test and the sign
of a number, `false` at a NaN, whose sign IEEE 754 leaves to the implementation where an operation
produced it, so a device computes them as `ScalarFormat.arithmetic` does. An exponential or
logarithm, `log (1 + x)`, `exp x - 1`, a hyperbolic or a trigonometric function is an emission
error: the device's math library need not give the CPU's results. Only the pointwise kernels and
the kernel families of the LibTorch buffer operations render those (`Kernel.CUDA.Dialect.native`
with `vendor`, above).

Configured binary arithmetic uses complete encoded words in CUDA buffers, including saved values
and gradients on the autograd tape. The generated arithmetic is compared with FloatLib, and Lean's
kernel does not verify it. The format descriptor, byte transfer, slicing, concatenation and zero
allocation are additional native implementation obligations. Encoded buffers cannot be used as
native optimizer checkpoints or passed to unsupported ATen operations.

A `Scalar` instance is checked against the format the device computes in: its words are as wide as
the format, and decoding them in the format carries the instance's arithmetic to the format's
(`Scalar.isHom_arithmetic`), so no instance can certify a kernel in an arithmetic other than the
one CUDA is asked to compute. A kernel certificate is stated in that arithmetic
(`Program.evalAt_eq_reference`). `Program.of` checks that the source arithmetic agrees with the
instance's, and rejects overridden operations for GPU compilation. That the GPU computes the
format's arithmetic, `ScalarFormat.arithmetic`, is trusted. The configured template has no fused
multiply-add (`ScalarFormat.supportsFma`): it refuses a kernel with one rather than round twice, and
`Program.run` computes such a kernel on CPU with a diagnostic.

### Recorded programs

Automatic recording adds a kernel-checked theorem that the recorded program, run by the pure
interpreter `TorchLean.instOpsId` (named, never an `Ops Id` instance found in scope), computes the
source function. Every recorded operation must compute what its operator computes in the recording's
element context, instance included, so neither the table from source functions to recorded operators
nor the operand wiring is trusted. That context is the one `Function.run` finds by instance search,
local instances included. The gradient is the backward of the operators' rules in it, and the
derivative laws are proved over `ℝ`, so in a context whose arithmetic is not the scalar's the
gradient need not be the derivative of the source. A function that only the elementwise fallback
records has the theorem at shape `[]` only, and no theorem covers its lift to the input's shape. The
theorem does not cover the eager tape, which runs the same program on another interpreter, or the
GPU kernels. Scalar branches record only the selected path and synchronize to Lean for the decision.
Fixed-parameter recurrences record their ordered steps. These source equalities do not establish
differentiability at branch boundaries or turn floating-point VJPs into exact real derivatives. The
derivative laws apply only under their domain assumptions.

CPU evaluates the original scalar function. CPU-only carriers keep their type through a reported
fallback, and unsupported source for a GPU-capable carrier is an error. The graph IR stores a custom
node's checked body separately from its shape signature. A source proof supplies neither a
real-enclosure rule nor a derivative: IBP/CROWN, forward-only lowering and PyTorch export reject
unsupported custom paths. The [custom-computation reference](KERNEL.md) lists
the supported frontend and the precision limits.

### Custom operators

`custom_op` (`TorchLean/NN/CustomOp.lean`) puts these pieces behind one declaration of an operator
from its formula on one scalar, and each part keeps its own assurance. `f.kernel α` is the GPU
program with the proof that it computes `f` at `α` (`Kernel.Elementwise`), or the reason there is
none, and the gradient and tangent kernels of its program are `Program.gradient` and
`Program.tangent`. Without derivatives after `where`, the tape records the operators of the body
with their own rules. With them, the tape sends `∂f/∂x * g` to each argument `x` from the
derivative given after `where`, and nothing checks that derivative against the formula: only
`hasDerivAt := proof`, for a formula of one argument, proves that it is the derivative of `f` over
`ℝ` (`f.hasDerivAt`). Where the operator is declared with
`TorchLean.Verify.Roundoff.Analysis.CustomOp` imported, `f.mixedError` is a
`roundoff mixed theorem` of the formula, and a formula outside the analysis has none.

`Program.tangent` and `Program.gradient` derive the derivative programs of a custom operation from
its expression. Over `ℝ`, `Expr.hasFDerivAt_evalAt_tangent` and `Expr.gradient_eq_adjoint`
prove that they compute the Fréchet derivative and its adjoint where the evaluation is regular: no
division it reaches has a zero divisor, and no comparison has equal operands unless both are
constants. `Expr.map_gradient_eq_adjoint` carries this to programs over a scalar type whose
reading as reals keeps zero and one, as the IEEE binary formats and Lean's `Float32` and `Float`
do. No theorem bounds the rounding of a run, and in a binary format one infinite or NaN partial
derivative makes every entry of the gradient NaN.

### Tree kernels and the tiled matrix product

The tree kernels of [`TorchLean/CUDA/Tree`](../TorchLean/CUDA/Tree/README.md) prove that the level
schedule of a fold computes its Lean function (`Fold.eval_encode`, `Step.schedule_eq`) and that the
CUDA text of a row kernel computes its expression for the native formats (`Row.denotes_emit`,
`Step.denotes_source`), in the arithmetic of the step, any `Kernel.Arithmetic`. A device run takes a
`Scalar` instance of that arithmetic, and is trusted: the runtime compiler (NVRTC, or hipRTC in a
ROCm build), the launches in `csrc/libtorch/tree.cpp`, the bytes, and that the device computes the
arithmetic of the format, `ScalarFormat.arithmetic`, which the class `Scalar` relates to
`Scalar.arithmetic`. The CUDA text of the configured formats is tested only. The certificates of
hylomorphisms and unfolds give partial correctness, and a run past its capacity computes on the
host. A kernel table of a unary function (`TorchLean/CUDA/Kernel/Table.lean`) gives the function at
every input by `Table.check_sound`, and its device run is trusted in the same way.

The tiled and staged kernels of the reproducible matrix product (`TorchLean.Kernel.Matmul.Tiled` and
`TorchLean.Kernel.Matmul.Staged`) are thread and block kernels, whose text gets its meaning from
`TorchLean.Kernel.CUDA.Thread.Denotes` and `TorchLean.Kernel.CUDA.Block.Denotes` (in
`TorchLean/CUDA/Kernel/Emit/Thread.lean` and `TorchLean/CUDA/Kernel/Emit/Block.lean`). Those
relations take as contracts what CUDA does: the physical buffers, launch coordinates and NVIDIA
compilation, as for `Kernel.CUDA.Source`, and for a block kernel also the launch shape
(one-dimensional, blocks of `lanes × 1 × 1` threads for the lanes its guard requires), the shared
arrays (the block's own, keeping their values between barriers) and the barriers (`__syncthreads()`
makes every thread of the block wait until all have reached it, with their shared stores visible to
all). The source carries its lanes (`Kernel.CUDA.Source.lanes`, 256 for the staged product), and the
native bridge launches it with that shape (`run_kernel` in `csrc/libtorch/kernels.cpp`, which
refuses a width the device and the compiled kernel do not allow). That the threads store every
output entry exactly once is a certificate each source takes
(`TorchLean.Kernel.Thread.Program.Owns`, `TorchLean.Kernel.Block.Program.Owns`; `Matmul.Tiled.owns`,
`Matmul.Staged.owns`), and the launch carries the output entries and the inputs' extents
(`Kernel.CUDA.Direct.count`, `Kernel.CUDA.Direct.need`), which `rgemm` checks before it launches into an
uninitialized output, since a guard that refuses the inputs stores nothing. That a staged program
reads only the shared slots it has written is a theorem about the program
(`Matmul.Staged.reads_apply_blockWrites`), not part of the semantics.

`TorchLean.Kernel.Matmul.source_refines_spec` adds no trusted item to these: it says that the
entries the text writes, under these contracts, are a result the spec of `Op.matmul` or
`Op.contract` allows with fused products. It reads the device's arithmetic as
`Kernel.ScalarFormat.arithmetic`, the operations of `Float32` and `Float`, whose fused multiply-add
and addition are taken to be IEEE 754's on the device as on the host. That is trusted and tested
(`TorchLeanTest/CUDA/Matmul.lean`, and `TorchLeanTest/GPU/MatmulSpec.lean`, which checks GPU runs of
each kernel against the spec on the reference runtime).

## Executable floating point

### Formats and native arithmetic

- FloatLib supplies the executable floating-point formats, software arithmetic, rounding theory and
  interval semantics. `lakefile.lean` requires FloatLib at the commit of 4.6.0. Lean and mathlib use
  4.37.0.
  TorchLean's runtime and certificate interfaces use `ExecFloat.Binary 8 23`. The typed
  tensor/model API supports FloatLib's configured binary family, including custom precision with
  valid widths, bias and storage plans. It does not supply tensor `Context` instances for FloatLib's
  posit, fixed-point or decimal families. Higher-precision training uses typed state, graphs and
  `nn.sgdStep` on CPU, or a supervised session opened with `trainer.open Scalar`. Typed
  sessions keep `Scalar` through inputs, state, predictions, losses, reports and model-state
  checkpoints, and `finish` takes an independent snapshot. They reject non-CPU devices and custom
  backend profiles, and their results do not provide a verifier. Seeded initialization and
  optimizer/scheduler coefficients start from `Float`, so supply typed initial state when those
  extra digits matter. The ordinary `trainer.open` interface keeps `Float` input/result boundaries
  and uses `arithmetic := ieee` to select FloatLib's software format of the run's `precision`
  internally: binary32 by default, binary64, binary16 or bfloat16; `arithmetic := native` runs
  Lean's native floats of the same format instead (`Float32`, `Float`, `Half` or `BFloat16`).
  Native GPU dtype support does not provide execution of arbitrary FloatLib formats.
- Lean defines ordinary `Float32` addition, subtraction, multiplication, division, negation,
  absolute value, square root, bit conversion, comparison and classification through the canonical
  `Float32.Model` visible to the kernel. Compiled programs run native `@[extern]` implementations,
  which are a deployment boundary, and Lean's transcendental `Float32` functions are opaque and
  outside the core model bridge. FloatLib's public `FloatLib.Floats.Formats.IEEE754` import supplies
  native conversions and operation-specific correspondence theorems. Configured division
  has its own all-input software-model refinement, which does not prove agreement with arbitrary
  native `Float32` division. The binary64 interfaces use `ofFloat` and `toFloat`, and the binary32
  theorems are these:
  - `ExecFloat.Binary.toFloat32_ofFloat32` proves the exact native round trip for every value.
  - `ExecFloat.Binary.ofFloat32_add_of_isFinite` and `ofFloat32_sub_of_isFinite` require both
    operands to be finite, including signed zeros and subnormals. Their results may overflow.
  - `ExecFloat.Binary.toFloat32_sqrt` covers every configured input through native export, which
    canonicalizes NaNs. It does not preserve arbitrary NaN payloads.
- Core's `Float.fma` and `Float32.fma` back TorchLean's `FMA Float` and `FMA Float32` instances
  (`TorchLean/Tensor/Context.lean`), so they are `Op.fma`'s rule at those scalars. The kernel sees
  their models in `Float.Model` and `Float32.Model`, each `x * y + z` rounded once, and compiled
  programs run C's `fma` and `fmaf` (C99 7.12.13.1) through `@[extern]`. No theorem here relates
  either to FloatLib's `ExecFloat.fma`, so compiled `Op.fma` at `Float` or `Float32` trusts the C
  library's fused multiply-add. The Jaxpr capture emits `Op.fma` for `lax.fma` and the StableHLO
  importer for `stablehlo.fma`; the other frontends do not.
- `TorchLean/Verify/` checks graph-wide interval traces in any binary format of FloatLib
  (binary32 in the examples) against a graph of registered operators (`IR.Graph`). It rebuilds
  every range and trusts no claimed endpoint, rejects non-finite replay values and re-runs backend
  planning before accepting the embedded execution audit. A `NumericalCertificate.Checked` stores
  the profile and the exact graph checked, with the equations of its reconstruction from them and
  the artifact's source assumptions, and `execute` can replay only that stored graph. The replay is
  FloatLib reference execution and does not rerun the selected LibTorch kernels. The
  certificate's provider/capsule identities must match the recomputed audit. The audit is
  planning data and does not show which implementation produced an imported tensor.

### The configured binary context

`TorchLean/Tensor/ConfiguredBinary.lean` supplies a `Context` for FloatLib's configured
binary values. The exponent and fraction widths are part of the scalar type and can exceed
binary64's widths. Tensor storage keeps these values in `Array α`, and integer and rational
constants are rounded directly in the selected format. A value constructed through a native `Float`
first keeps that earlier rounding, whatever the destination precision.

The context makes the shared tensor and model specifications executable with software arithmetic.
It does not supply a CUDA storage representation, a trainer/checkpoint encoding or an ordered field
law for floating-point operations. Typed sessions obtain their checkpoint encoding separately from
`Checkpoint.Encoding`. For an IEEE descriptor its `exp`, `log`, `log1p`, `expm1`, `expm1x` and
`expMul` are FloatLib's correctly rounded functions, and `ConfiguredBinary.exp_of_isIEEE` and its
siblings prove that the dictionary selects them. Its `tan`, `exp2`, `log2`, `log10`, `asinh`,
`acosh` and `atanh` round the real function once on every descriptor, with C99's special values
(`TorchLean.Tensor.ConfiguredBinary.Elementary`), and
`TorchLean.Verify.Roundoff.Elementary` proves the rounding for an IEEE descriptor. Its `sin`,
`cos`, `sinh`, `cosh` and `tanh`, and its `exp`, `log`, `log1p`, `expm1` and `expm1x` for other
descriptors, are FloatLib's deterministic approximations or compensated formulas, which have no
general error or correct-rounding guarantee. A proof about those functions must supply the bounds
it uses.

The context's default safeguard is the rounded rational `1/1000000`. If that rounds to zero in a
coarse format, the context uses its smallest positive subnormal instead. The fallback keeps the
default nonzero, but it can substantially change a guarded formula. The safeguard is neither machine
epsilon nor an accuracy bound, and tolerances belong to the model's numerical specification.

Normalization has a separate default, the exact rational `1/100000` rounded once in the selected
scalar. It stays nonzero in binary16 but can round to zero in a coarser format. The normalization
default has no minimum-subnormal fallback, so callers must supply a positive, representable
normalization epsilon when the default is too small. Validation of a rational model configuration
checks positivity before scalar conversion and does not establish positivity after rounding.

### Position tables

The sines and cosines of the rotary and the sinusoidal position encodings
(`PositionalEncoding.sinCos`) are computed where the scalar chooses (`Algebraic.binary64Tables`).
Lean's `Float` and `Float32`, the 16-bit formats and the configured binary formats compute them in
FloatLib's binary64 from the integer positions and round each once into the scalar
(`PositionalEncoding.ofBinary64`), so their values call no C library and are the same on every
platform. `ℝ`, `ℚ` and `NF` compute them in the scalar, exactly over `ℝ`. The layers store the
tables at `Float` (`nn.Layer.RoPE.cosines`, `nn.Sequential.sinusoidalPositionalEncoding`) and cast
them into the model's scalar with `FromFloat`: at `Float32` Lean's C conversion, which C99 Annex F
makes IEEE's conversion and which is trusted, not proved, to round as `ofBinary64` does; at a
configured format FloatLib's rounding, the one `ofBinary64` takes. The roundoff routes
read the one rounding into the scalar (`Roundoff.abs_toReal_ofBinary64_sub_le` and its native and
mixed forms) and then the binary64 computation, under the premises of FloatLib's binary64 functions
like any other route. Compiled code evaluates each distinct angle once, the pairs of features in
parallel tasks, and reads the entries from that table; the `@[csimp]` theorems
`Tensor.sinusoidalPositionalEncoding_eq_sinusoidalPositionalEncodingFast`,
`Tensor.ropeCos_eq_ropeCosFast`, `Tensor.ropeSin_eq_ropeSinFast` and `Tensor.rope_eq_ropeFast`
prove it equal to the definition at every scalar.

### Function accuracy

The op table's accuracy column (`Op.Ulps.table` in `TorchLean/Tensor/Op/Columns/Ulps.lean`) gives
each function operator a bound per backend and precision: how many words of the format a result may
lie from the correctly rounded value of the real function, or, for XLA, from TorchLean's
evaluator's value. A spec's default `ulps` at a function is the largest bound counted from the
correctly rounded value at its precision (`Op.Ulps.default?`). Each bound has a source, and only
one kind of source is a theorem:

- *Proved.* At an IEEE format of FloatLib, through `configuredBinaryContext`, `exp`, `log`,
  `expm1`, `log1p`, `exp2`, `log2`, `log10`, `tan`, `asin`, `acos`, `atan`, `atan2`, `asinh`,
  `acosh`, `atanh`, `cbrt` and `hypot` are correctly rounded at a finite input with a finite
  result, by the theorems the entry names (`ConfiguredBinary.exp_of_isIEEE` with FloatLib's
  `CorrectlyRounded.toReal_exp_eq_roundAt`, `ConfiguredBinary.toReal_tan`,
  `Roundoff.toReal_hypot` and the others). `hypot` at `Float32` is FloatLib's too
  (`Roundoff.toReal_ofFloat32_hypot`). The test `TorchLeanTest.OpTable.Columns` checks that every
  named theorem exists.
- *Documented* (trusted). LibTorch's CUDA kernels at binary32 and binary64 take the bounds of the
  CUDA Math API's tables (CUDA Programming Guide, Mathematical Functions), which state each as the
  largest difference in ULPs NVIDIA observed between the returned value and the correctly rounded
  result. We read that difference as words, and we assume that the bridge's kernels, compiled
  without fast math, call these functions.
- *Measured* (trusted). TorchLean's evaluator at Lean's `Float` and `Float32` calls C's `libm`, and
  so do LibTorch's kernels on the CPU, which call its scalar functions at every entry
  ([The CPU as LibTorch's device](#the-cpu-as-libtorchs-device)). The bounds of both are glibc
  2.34's `libm-test-ulps` for x86_64 at rounding to nearest, the largest errors
  glibc's own tests saw, so they hold for that C library only and are not a proof on every input.
  XLA's CPU `rsqrt` and power function are within 2 and 1 words of the IR's values on the samples
  of the JAX references ([IR.md](IR.md#how-the-checker-reports-these-differences)), the power only
  at integral exponents and where `|y log x| < 1`. These are counted from TorchLean's evaluator,
  not from the correctly rounded value, so they set no default. The capture checker's windows
  (`XLA.Behavior.window`) read them from the column.

A documented or measured bound is a premise of that backend's refinement theorem, and a spec never
assumes it. Where no source states a bound the column has none: `sin`, `cos`, `sinh`, `cosh`,
`tanh` and `pow` at FloatLib's formats (no theorem states their rounding there), `erf` there
(FloatLib's `Model.erf` is proved to round once only where its enclosure certifies the result),
`expm1`, `log1p`, `erf` and `rsqrt` at `Float` and `Float32` (TorchLean's own formulas), and every
function of LibTorch at binary16 and bfloat16. An entry whose `reference?` is `none` (`erf`,
`rsqrt`) has no computable correctly rounded value, so a run cannot be checked against it. A backend
without a bound where the default has one meets the default by no theorem: that is an open goal, not
an assumption.

Each entry also gives the function's range, whether it is monotone and its exact points, from the
real function and IEEE 754's special values (IEEE 754-2019 section 9.2.1, C's Annex F): `exp` is at
least `+0` and `1` at `±0`, `tanh` and `erf` lie in `[-1, 1]`, `log 1 = +0`. No check reads them:
`ulps = k` allows every word within `k` of the computed one, so under `ulps = 1` it also allows
`exp 0` one word above `1`. That a backend keeps them is a premise of its refinement theorem, for
the configured backend too until its contract proves it from correct rounding, and the CUDA Math API
and glibc document the special values, not the ranges or the order.

### Reduction orders

Kernel capsules record one numerical choice, the reduction order (`NumericalPolicy.reduction`):
`fixed order` or `fixedOrExact order` with a `Tensor.ReduceOrder`, `sites orders exact` with an
order for each named site of an operator whose sites hold two orders, `implementationDefined` or
`notApplicable`. It is contract data for the audit and carries no proof. The certificate checker
reads it as an `Except` precondition: the `rangeTransfer?` entry of a transfer that folds a
reduction from the left names the policy it requires, `fixed leftFold` or, for the scaled matrix
contraction, `fixedOrExact leftFold`, and `policyGuard` in
`TorchLean/Verify/NumericalCertificate/Contracts.lean` rejects the node when the one kernel the
plan has for it advertises another (`kernelIndex` refuses a plan with two kernels for a node). A
sum, mean, matrix product, scaled matrix product, sum or average pool, squared error, layer
normalization or softmax in an order other than the left fold has no range transfer; a maximum or
minimum, reduced or pooled, has one in every order, since its result is one of its entries. Rounding
mode, subnormal handling, and multiply-add contraction are not recorded. A certificate that depends
on them must state the assumption itself.
Portable reference accumulations advertise the orders of the operator's sites (`fixed` in the one
order they hold, `sites` where they hold two), the left fold for an operator that takes none,
except that `scaledMatmul`, `softmax`, `maskedSoftmax` and `distillLoss` advertise `fixedOrExact`
in theirs and the reference attention operators advertise `implementationDefined`. The host CPU
capsules of the real Fourier transforms advertise `implementationDefined` too (below).
LibTorch matrix products, convolutions, normalizations, pooling operations,
FFT/FNO paths, scans and attention advertise implementation-dependent reductions, so the fixed-left
graph certificate refuses to reuse its transfer for those accelerated paths. A theorem about such a
path needs a backend-specific schedule or an applicable order-independent enclosure from
`TorchLean/Verify/Floats/IEEE754/Reductions.lean`. That enclosure has its own operation and
finiteness hypotheses, and its generic forms also take local-error bounds as hypotheses. The
binary32 corollaries use FloatLib's tree-local unit-roundoff result. The dot-product corollary
bounds the sum of rounded products, so multiplication errors are a separate obligation.
None of these theorems covers an arbitrary ATen algorithm.

Sums, products, maxima, minima, means, contractions, sum and average pools, cumulative sums and
products, running maxima and minima and `einsum` take an explicit order as their last argument, a
`Tensor.ReduceOrder` tree over the start value and the reduced entries
(`TorchLean/Tensor/Reduce/ReduceOrder.lean`). In the order `leftFold`, the default, each folds its
entries from the left, and `TorchLean/Tensor/Reduce/Order.lean` and
`TorchLean/Tensor/Einops/Lowering/Einsum/Order.lean` prove that over the reals every order that
covers each entry once gives the same value, and for running maxima and minima the same indices.
`TorchLean/Verify/Floats/IEEE754/Order.lean` bounds a finite ordered sum in an IEEE format by
`((1 + u) ^ d - 1)` times the sum of the absolute values, with `d` the depth of the order's tree, at
most `⌈log₂ n⌉ + 1` for `pairwise` and `⌈log₂ n⌉` for a pairwise sum from zero. These theorems
are about the stated order.
`TorchLean/Verify/LibTorch/TreeSum.lean` models the deterministic CUDA sum `reduceSumTree` as the
sum in the grid order `ReduceOrder.cudaTree` for every input list, and proves it one of the outputs
`Op.allowed` allows for the sum under the orders `anyStart` admits (`reduceSumTree_mem_allowed`). That a native sum agrees with the schedule
is checked on fixtures by `TorchLeanTest/CUDA/ReduceTree.lean`, not proved. Nothing proves that any other backend kernel uses
a given order. The operator table's `reduce`, `mean`, `contract`, `matmul`, `pool`, `cumsum`,
`cumprod`, `cummax` and `cummin` carry an order, the left fold by default, and the reference rule's
forward folds in it. Its pullback is the left fold's in every order. At a configured binary format
the running maxima and minima of every order that covers the axis are the left fold's, bit for bit
(`TorchLean/Tensor/ConfiguredBinary/Order.lean`); the other operators in another order can round
differently. The CROWN bounds and the
numerical certificates give these operators no bound in another order, and their derivative
certificates hold over the reals in every order that covers the count reduced. The roundoff rules of
`TorchLean/Verify/Roundoff/Analysis/Rules/ReduceOrder.lean` bound a sum of the reference rule
in such an order at the depth of its tree, and a product with the left fold's relative error and the
absolute error from underflow that its tree accumulates, and read a maximum or minimum on finite
entries as the left fold, which has the same real value. A running maximum or minimum in such an
order reads the input at the index the order selects. The coverage rows of these operators in the
pairwise, blocked and given-tree orders use them. They are about the reference rule, not a native
kernel.

### Checked replays and real enclosures

For a checked replay, interval validity proves that each endpoint is finite and ordered. The replay
also checks every computed entry for finiteness, and `execute` returns a `CheckedExecution`, which
keeps the payload, the inputs and the equation of the run, only when every FloatLib node value in
the certificate's format lies inside its checked range. That is the whole of
what the checker proves. It does not prove that the exact-real denotation of the graph lies in those
ranges. That statement is the structure `NumericalCertificate.RealEnclosure` in
`TorchLean/Verify/NumericalCertificate.lean`. Its fields require a real payload and inputs, the
complete real node trace, a proof that the trace is the graph's real denotation, and a pointwise
proof that each real value lies in its checked interval. The caller must supply this structure, and
nothing in the repository constructs one. Given both, the theorem `CheckedExecution.errorTrace`
yields the pointwise interval-width error bound for every intermediate. It is a theorem about the
FloatLib replay in the certificate's format. Transporting it to Lean runtime `Float32`, CUDA,
LibTorch, cuBLAS or cuDNN requires the agreement recorded by that backend's capsule.

### Rounding bounds for graphs, transformer blocks and ODEs

The reverse-graph theorems bound the rounded forward and reverse passes of a reverse graph whose
nodes carry local error certificates, and such a graph erases to executable autograd `GraphData`. No
model or `TorchLean.IR.Graph` is lowered to a reverse graph, so the caller builds the graph. One
optimizer contract carries those gradient bounds through SGD, momentum SGD and AdamW. For AdamW, the
assumptions of each step include a lower bound on the complete denominator and an error margin for
it. These are Lean theorems about the `NF` rounded-real scalar model.

`Arithmetic.sqrt_sum_sq_block_sub_le` in `TorchLean/Verify/Roundoff/TransformerBlock.lean`
bounds `Arithmetic.block`, the rounding schedule of the op-table pre-normalization transformer
block. `nearest_block_eq_forward` in `TransformerBlock/Ops.lean` proves that the op-table block run
with the two-pass softmax at `Rounded format` reads as `Arithmetic.block` under nearest rounding in
that format, given that every token has a key, that `ε` is on the grid and that the activation
operation rounds the activation once. `Rounded format` rounds onto the real grid of the format,
which has no upper exponent bound, so this covers an executed block that does not overflow. The
GPT-2 small evaluation (`TorchLeanExamples/Models/Sequence/GPT2BlockBound.lean`) holds in
`binary32` and `binary64`. Native floats and CUDA kernels round onto a bounded grid in their own
summation orders, and on configured IEEE floats the score and weight products replay a dot
product exactly and round it once; the theorem describes none of them.
`TorchLeanTest.Verification.BlockRounding` runs the block in native `Float32`, `Float` and on CUDA
at GPT-2 small widths and checks the observed error against the bound.

The ODE corridor theorems in `TorchLean/Verify/ODE.lean` require
continuity, derivative identities, and corridor inequalities for a real interpretation. Discrete
samples of a floating-point trajectory reach them only through a real-valued interpolant. Sample
values and boxes alone do not establish the clamped-ODE derivative identity of that interpolant.
A directly decoded trajectory of a configured binary format, such as binary32, has finite range.
`TorchLean.ODE.decoded_eq_of_continuousOn` in the same module proves
that when its decoded real values are continuous on `Icc a b`, they are equal at any two points of
`Icc a b`.

### Which layer to cite

Use the float layers as follows:

| Claim | Layer to cite |
| --- | --- |
| executable configured binary behavior inside Lean | FloatLib's `ExecFloat.Binary` and `BinaryInterchange` refinement theorems |
| TorchLean binary32 certificate representation | FloatLib's `ExecFloat.Binary 8 23` |
| finite rounded-real binary32 error bound | `TorchLean/Verify/Floats/Rounded.lean` |
| precision-parametric rounding theorem | `FloatLib.Floats.Formats.Flocq` |
| endpoint interval enclosure | FloatLib's `BinaryInterchange.IntervalSemantics` |
| meaning of Lean `Float32` core arithmetic | Lean's `Float32.Model` definitions |
| native logical import/export and arithmetic correspondence | FloatLib's `IEEE754.Native` proof modules, with each operation's stated hypotheses |
| compiled `Float`/`Float32`, CUDA, or LibTorch behavior | provider bridge or boundary statement |

## Runs under choices

`torchlean.run` (`languages/python/torchlean/_run.py`) is a producer. It sets PyTorch's switches
from resolved choices and records the run's arguments and outputs, the settings it read back and one
hash per step it computed. `torchlean.check` runs `certify` under those choices. Trusted, as for
`certify`: that the capture records what PyTorch ran. No check reads the settings, the hashes or the
kept outputs of the steps.

## Runs under settings

`run p under S on B x` and `#explain p under S on B` (`TorchLean/Verify/Run.lean`,
`TorchLean/Verify/Run/Explain.lean`) resolve one plan, as compiled Lean code, before anything runs.
The plan reads the choices the settings admit at each step (`choicesOf`) and, at each step, a row of
the backend's kernel table (`Backend.KernelRow`) whose choices those admit (`Backend.Honors.within`,
proved sound by `within_sound` and, for the row the plan picks, `pick_sound`). A row's evidence is a
proof of its claim, a proof for a Lean model of it, or nothing, and then every run that uses it is
checked.

What the settings mean is proved: under the choices `choicesOf` gives, every trace of the program is
one the settings allow (`traces_of_choicesOf`). So is the check of a recorded run: a record that
`checkRecord` accepts is consistent with a trace the settings allow at every step
(`checkRecord_allowed`, from `Witness.checkDocument_sound`). A record it accepts only within the family
bound of its sums gets the verdict `withinBound`, which is weaker (`boundRecorded_of_check`). Where a
step without such a bound, such as a mean or a convolution, ran in an order the record doesn't give,
the verdict is `undecided`, and no theorem rests on it. So it is where a sum with such a bound has an
infinite or NaN entry beside a finite one of another order, and where the recorded outputs of an
operator with an order site or an accuracy bound are the recomputed ones but for the sign or payload of
a NaN, which depends on the order and the processor. Trusted, as for `certify`: Lean's compiler and runtime,
`Lean.Json.parse`, and that the record says what its producer ran. The recorded settings are the
producer's, and nothing compares them with `S`.

Each backend adds its own items.

- `lean`, TorchLean's evaluator: a run at choices a predicate admits is one the program allows under
  it (`programRunAt_allowed`, the evidence of `evaluatorRow`). Trusted: that the compiled code computes
  those functions.
- `lean`, the kernels registered with `@[kernel op]` (`TorchLean/Verify/Run/Registry.lean`), which the
  plan takes before the evaluator where the settings admit the choice a kernel claims. A proved one is
  backed by `OpKernel.Honors` at every value of its parameters: on every input of the typed program of
  its one operator (`opProgram`), the kernel's run is one that program allows at the claimed choice.
  That it computes the same at a step of a larger program, which reads its inputs at the operator's
  ports, is trusted, and the plan of such a program lists it. So is the code a proved kernel runs that
  its proof isn't about, which is listed with it (`uncheckedCode`): every `@[extern]` or
  `@[implemented_by]` it reaches outside Lean's own libraries, through the replacements of `@[csimp]`
  theorems too (except a recursor's), with its reason if it's in this ledger, and every definition whose
  body isn't visible where `run` is elaborated. A checked one makes `run` check the whole run. A kernel
  serves only steps of an operator with a value, frozen or detached port that is no custom operation
  (`runsKernels`), and no choice that fuses products, keeps partial sums in several formats or takes a
  shortcut, since a record couldn't name it.
- `cuda`, the capsules (`capsuleRow`): the LibTorch entry of an operator, called at the choice the plan
  says (`launchChoices`), computes as its value contract says: in the exact order the entry of that
  choice is a kernel of, or else in an order of its own, fusing products only in products, convolutions
  and attention, with its functions within the CUDA Math API's documented bounds and the rest correctly
  rounded. The record holds the outputs of the steps that run at no one known choice exactly. These are
  premises, so a run that uses one is recomputed on the reference runtime from its arguments and
  recorded choices, and a failed check is an error. LibTorch's own order of a mean, a convolution, an
  attention or a normalization is not known, so such a step may leave the run `undecided`, unless its
  outputs are those of the operator's own order. A step whose order the plan knows is recorded with it,
  the operator's own order included, so a wrong output there is an error, but for the words of NaNs.
  Where the settings pin an order, a maximum or a minimum is taken as computed in it
  (`Honors.ownOrder`), which is so up to the payload of a NaN.
- `cuda`, the reproducible product (`reproducibleMatmulRow`): proved for its source
  (`Kernel.Matmul.source_refines_spec`). Trusted: the emitter, the runtime compiler, and that the
  launched kernel computes what its source says.
- `cuda`, the flat sum in deterministic mode (`treeSumRow`): proved for its Lean model
  (`LibTorch.reduce_sum_cudaTree_mem_allowed`). Trusted: that the native sum agrees with the model, which we
  check on the fixtures of `TorchLeanTest/CUDA/ReduceTree.lean`, in binary32, and of
  `TorchLeanTest/CUDA/Order.lean`, in every element type the kernel has.
- `cuda`'s plan reads the capsule that the maintained profile selects without gradients. A run plans
  again without the capsules its backend's admission record refuses (`Backend.Admission.current`), and
  `#explain` reads no such record, so it can name a capsule that a run doesn't use.
- `xla` (`xlaRow`) trusts nothing of XLA for a verdict: every run is checked, with the order of each
  sum revealed from XLA's compiled code where the operators' own orders don't give the recorded
  outputs. If an order isn't revealed, or the run isn't one of the revealed orders (which come from
  each sum compiled alone), and the settings leave the orders free, the run is reported within the
  family bound of its sums, or as `undecided` where an operator has none or a reduction or a function
  gives a NaN with another word, with the reason. A refusal before the run rests on the row's claims about XLA.

What a run sets and reads back (`LibTorch.Switches.apply`, `LibTorch.readSettings`) is state of the
runtime under the frameworks' names, and says nothing about the numbers. A step's hash is 64-bit
FNV-1a over its outputs' shapes and the whole of each word. Where a check refuses a record, it names
the first step where the recomputed run parts from the recorded one, and it proves nothing. The
fingerprint is for whoever compares two captures, and no check reads it.

A spec of SpecLib's [`Repos/TorchLean`](https://github.com/lean-dojo/SpecLib/tree/main/Repos/TorchLean)
elaborates to these settings, with its own proof that a spec and its settings allow the same choices.
What reading a spec trusts is in that package's `docs/TRUST.md`.

## Profiler Measurements

The profiler (`TorchLean/NN/Profiler/`) proves how it adds its readings up, for every capture and
every list of events: spans nest (`Thread.wellNested`), self time is a span's length minus its
children's and the self times add up to the recorded time (`Thread.childTime_eq`,
`Thread.sum_self`), the runtime's log is the pure recorder (`Log.toThread_foldl`), rows conserve
every additive column and do not depend on the order of events (`sum_rows`, `rows_perm`), shares
sum to 10000 basis points (`sum_shares`), schedules save the steps they say (`Schedule.saved_run`),
and the comparison's classification has the laws of `TorchLean/NN/Profiler/Compare.lean`. The
readings themselves are measurements, and what they mean is trusted:

- Host time is `IO.monoNanosNow`, trusted to be a monotonic clock read on the calling thread. The
  recorder needs no monotonicity for its theorems: it clamps a reading behind the last one and
  reports the clamp. A duration is the time between two readings of one thread, and includes the
  profiler's own work at the span's ends.
- Heartbeats are `IO.getNumHeartbeats`, trusted to count the small allocations of the calling
  thread. With TorchLean's pinned allocator the count is the same for the same code, inputs and
  build, and it differs with the shared Lean runtime, which a summary cannot tell apart. Native and
  FFI work allocates no heartbeats.
- Device time, the anchors and their error, native-call intervals and the native counters are the
  installed device's (`Profiler.Device`, whose hooks a library supplies; TorchLean installs the
  bridge's, `Profiler.libTorch`), with the trust stated under
  [LibTorch GPU runtime](#libtorch-gpu-runtime). That the wait for an anchor is in the
  self time of no span but the profiler's `anchor` spans rests on the hooks: on `Device.current` naming the device of the
  thread's next mark, and on the bridge anchoring a device only when it is marked with none of its
  marks outstanding and never for a native call. The early take of native calls counts them by
  `Device.callsRun`, trusted to grow by at least one per recorded call (for the bridge, the
  thread's exports run). A span's
  device interval runs from the mark after its start reading to the mark before its stop reading
  on torch's current stream, so when the stream waits for the host it holds the host's launch gaps,
  and when the host waits for the device it holds that wait; the table flags rows whose device
  total time is within 10% of their host total time `tracks-host`, which says that the device
  interval follows the host's and is not kernel time, not which side waited. The check that device
  intervals start after their spans (within the largest reading error) and nest in their parents'
  reports what it finds and proves nothing about the device.
- Counter readings over a span include those of the spans inside it; rows hold self readings,
  a span's additive readings less those of its stored children (`selfCounters`), and the readings
  of whole spans as `total_` columns. That a reading over a parent covers its children's is a fact
  about the counters (deltas of one thread's counts, or of process-wide ones, read around nested
  spans), not proved.
- Allocator figures are `LibTorch.MemoryStats.readAllocator`, the three allocator fields of
  `LibTorch.MemoryStats.read` read one at a time, so a delta can mix two moments. The peak is the
  process's, not the span's, because the profiler never resets it.
- The device's tracer (`Profiler.Device.tracer`; on CUDA `csrc/cupti/tracer.c`, on CUPTI's
  activity API, which `csrc/cupti/loader.c` loads only for a capture with `Config.kernels`) is
  trusted measurement code that no proof uses: its records of kernels, copies, memsets,
  synchronizations and graph launches, their times (CUPTI's conversion of device times to
  `CLOCK_MONOTONIC`, the clock of `IO.monoNanosNow`, through its timestamp callback), bytes and
  graph ids, the kernel families (a table of name patterns in the tracer), and the thread and time
  of the call that queued each record (CUPTI's correlation of the record with its runtime or
  driver API record, with system thread ids). `owners_holds` proves only that a record goes to a
  span that was open on its thread, or on the capture's thread, when the record's call started;
  that this span queued the work rests on those readings. Records the tracer dropped are an issue
  (`Issue.tracer`), and work still running when the capture stops, after it synchronized the
  stopping thread's device, is not recorded. The library listens on nothing and writes a file only
  when a process injects it with `CUDA_INJECTION64_PATH`.
- The counter of ATen calls (`dispatch::count` in `csrc/libtorch/stable.h`, read as
  `LibTorch.NativeCounter.atenCalls` and `atenLaunches`, switched by `LibTorch.setDispatchCounting`,
  which the native meter turns on for the spans it measures) is trusted measurement code that no
  proof uses. While counting is on it counts, on the calling thread, every operator call the
  bridge makes through torch's dispatcher or through the C shims of addition, subtraction and
  padding, and counts a call as launching a kernel by its schema: all but views (every return
  annotated `(a)`) and the `empty*` allocations. That is an estimate of the kernels, which the
  tracer's counts replace when it records; calls torch makes inside an operator are not counted.
  Off, a call pays one relaxed atomic load. The cost model's predictions rest on these counts and
  on a chip's fitted constants, which are measurements too (`docs/COST.md`).
- A thread is identified by `Profiler.threadId`, the value of `IO.getTID` read once per thread and
  cached in thread-local storage by `csrc/cpu/profiler_thread.c`, trusted to be that thread's id;
  a child created by `fork` keeps its parent's, and Lean runs no Lean code in a child before
  `exec`. The thread that starts a capture keeps its recorder in a thread-local cell of the same
  file (`Profiler.Local.take` and `Profiler.Local.put`), trusted to hand back what that thread put
  there and to own it. The cell is untyped C storage: only these two declarations use it, both at
  `Option Recorder`. What a thread leaves there when it exits is not released.
- Whether a capture is in progress anywhere is one atomic word of `csrc/cpu/profiler_thread.c`,
  read by `Profiler.anyActive` (`torchlean_profiler_active`) at every recorded operator and
  backward span and moved by `Profiler.countActive` (`torchlean_profiler_count`), both `BaseIO`
  exports without a world argument. Trusted: that the word counts the captures the registry holds,
  which holds because `Capture.start` adds one after it registers a capture and `Capture.stop`
  takes one away only after its registry update removed that capture, so a second stop of one
  capture leaves the count alone. When the word reads zero the recording hooks run their action
  without recording, so a count below the captures in progress would hide their spans.
- Process figures (user and system CPU time, peak resident set) are `getrusage` of the process,
  read when a capture starts and stops.
- FLOPs, transcendentals and bytes are the static model `Op.work`
  (`TorchLean/Tensor/Op/Work.lean`). `Op.isSome_flops` proves that every operator but `custom` has
  FLOPs. No theorem ties the model to what a kernel executes. The contraction formulas are tested
  against those of `torch.utils.flop_counter`, and the other operators' constants are definitions.
- `Tape.Sweep.run_around` proves, in a state model, that a wrapper around a sweep's pullbacks that
  changes only its own state leaves the sweep's result unchanged. The profiler's IO wrapper writes
  a thread's reference, and the tests check that profiled and unprofiled trainings give bit-equal
  parameters on the examples they run. The wrapper gets each pullback as a thunk and applies it
  inside its span through `IO.lazyPure` (`Profiler.backwardOf`); that Lean's compiler does not move
  the work of a thunk's body out of the closure that applies it is trusted, and a test checks the
  heartbeats of a pure pullback inside its span.
- The profiler's own cost is a measurement of one workload, the quickstart MLP's batch step, on one
  shared A100 machine (`TorchLeanExamples/Profiler/Overhead.lean`, the Overhead section of the
  Profiling guide; six repetitions interleaved with torch.profiler 2.13's). Each block of 200 steps
  is compared with its repetition's unprofiled block, and the figures are medians over the blocks of
  a configuration with their range. With the defaults, the median time added to a CPU step is 801 µs
  (666 to 2,338 µs over the 30 pooled CPU blocks), against a median unprofiled step of 2,156 µs; the
  median per-block percentage is 38.8%, and the median per event 2.1 µs. On CUDA the median time
  added is 3,825 µs (3,342 to 4,351 µs over six blocks), against a median unprofiled step of
  34,988 µs; the median per-block percentage is 11.1%, and the median per event 10.8 µs. End to end,
  with the rows and the trace written, an event costs 21.6 µs on the CPU and 40.5 µs on CUDA. On the
  same step torch's events cost 1.2 to 1.3 µs on the CPU and 1.9 µs on CUDA. Durations include the
  profiler's work at each span's ends, and nothing bounds that cost for other programs.

## External numeric oracles

- PyTorch import/export scripts and training helpers are external producers of weights, examples, or
  JSON artifacts. TorchLean can parse and replay those artifacts, but PyTorch training itself is not
  part of Lean's trusted kernel. The operator records of the `torchlean.ir` artifacts of that
  exchange have a round-trip theorem in Lean (`Op.decode_encode` in
  `TorchLean/Tensor/Op/Codec.lean`), and `TorchLean.IR.load_ok` proves that a loaded artifact's
  program passes `Program.check` and its payload `Payload.check`. `TorchLean.IR.load_declared`
  proves that the program gives every value in the document's `declared_types` the element type and
  shape the capture recorded. Those declarations come from the same producer, so they catch a
  lowering that disagrees with the framework's own metadata, not a wrong declaration. The Python
  side that emits them remains a producer. It writes every operator record with
  `languages/python/torchlean/_ops.py`, which `scripts/checks/op_schema.py` generates from Lean's op
  schema (`IR.opSchema`), so the records' layout is Lean's; the generator and the module are
  producer code too, and `Op.decode` checks every record they write.
- The `check` of the Python package's extension (`languages/python/TorchLeanPython.lean`) takes a
  capture document's JSON text and its tensors file as Python bytes, which Nerodia copies into Lean
  byte arrays, and the request as a `dict`, which it reads through Nerodia's Python objects. Both
  readings are part of the native boundary. Lean then checks the text is UTF-8 and reads the file
  with the proven safetensors reader (`TorchLean.IR.Tensors.ofDocument`), as `torchlean_check` reads
  the file beside a document. An entry is read only at the element type and shape that the document
  declares for its tensor (`IR.holds`).
- The Hugging Face bridge (`languages/python/torchlean/hf.py`) is a producer too. Its graph comes
  through the PyTorch importer, of a model `transformers` builds on fake tensors.
- The ONNX importer (`languages/python/torchlean/onnx.py`) is a producer too. It writes each node as
  the `jax.lax` calls of its schema and imports their trace with the Jaxpr capture. Where the IR has
  an operator of the schema's meaning, the rule binds that operator (`torchlean.jaxpr.ir_operator`),
  and nothing proves its JAX meaning, which only JAX runs, the operator's. Lean checks and runs the
  document like any other, and nothing proves the import a translation of the model. The models of
  `TorchLeanTest/Interop/ONNX.lean` are compared with `onnx.reference`'s outputs, at their inputs
  only, and the test is skipped without JAX and ONNX.
- The StableHLO importer (`languages/python/torchlean/stablehlo.py`) is a producer too, for modules from any
  framework, such as JAX, TensorFlow or PyTorch through torch_xla. It reads each operation as the
  `jax.lax` calls whose semantics coincide with the spec's, traces them with `jax.make_jaxpr` and
  imports the trace with the Jaxpr capture. It parses with JAX's MLIR bindings and reads a few names
  of JAX's private modules, checked with JAX 0.12.1. Lean checks and runs the document like any
  other, and nothing proves the import a translation of the module. The recorded modules of
  `scripts/checks/stablehlo/` are compared word for word with their producers' outputs on XLA's CPU
  backend, at their recorded arguments only, and the check is skipped without JAX or a built
  `verify` executable. A composite named `torchlean.<tag>`, which TorchLean's StableHLO emitter
  writes, is read as the step its attribute `step` holds; nothing compares that step with the
  composite's decomposition, which is what XLA runs.
- The StableHLO emitter (`TorchLean/NN/IR/StableHLO/Emit.lean`) writes a module that XLA compiles;
  nothing proves that the module computes the program. `scripts/checks/stablehlo/roundtrip.py`
  imports each module it writes for the recorded cases back as the same graph and runs it on XLA's
  CPU backend, whose outputs agree with TorchLean's bit for bit at the recorded arguments only.
- The optional Julia wrapper `TorchLeanExamples/Verification/Splines/Julia.lean` follows the same
  pattern. It resolves `TORCHLEAN_JULIA` when set, otherwise falls back to `julia` on `PATH`, and
  does not require Julia at compile time. It supports "untrusted producer, Lean checker" workflows
  such as the piecewise-polynomial spline certificate workflow (the producer script and bundled
  fixtures under `TorchLeanExamples/Verification/Splines/`).
- A Julia-produced spline artifact or a Python-produced PINN artifact is trusted only after a Lean
  checker validates the small certificate data it needs: for example cell domains, polynomial
  coefficients, interval bounds, and claimed residual inequalities. A successful exit doesn't make
  the producer's fitting process, optimizer, GPU use, or floating-point arithmetic trusted.
- A revealed summation order (`TorchLean/Verify/Reveal/`) is a record of what a kernel did on the
  probe inputs, for one result of one call shape, on the build, device, dtype and settings the
  record lists. The reveal is proved for folds in Lean (`reveal_eq_canon`, `reveal_fold`,
  `Binary.reveal_fold`), and `isTreeOf_of_reveal` gives that the record of a fold in an order has
  that order's tree; `Record.abs_fold_sub_le` then bounds the fold at the record's depth. For a
  native kernel, or a program behind `Kernel.withProcess`, the record is evidence, not proof: using
  its order in a bound assumes that the kernel adds in that order on every input of the recorded
  shape. Kernels choose their order by the count, the shape of a call, the dtype, the alignment of
  the inputs, the device or its load, so a record holds for what it records. A reveal checks every
  probe result against the tree it found (`Probe.check`), so a kernel whose probe results are those
  of no tree gets no record. No probe sees a term that adds zero, such as the start value or the
  padding of a block, so a kernel may run a deeper tree than its record shows; a fold in the
  record's order has the same sum when those terms are zeros. A node of more than two children is
  listed in the record, whose `covers` column is then false.

## Rust translated by Charon and Aeneas

The optional package `languages/rust/` reads Lean functions that Aeneas translated from Rust
(`languages/rust/README.md`). `rust_reads f` proves `f.reads : Rel f f.spec` about the translated
function `f` with TorchLean's reader (`TorchLean/Verify/Reading`).
`languages/rust/scripts/Axioms.lean` runs the lint's axiom check (`TorchLean.Axioms.check`) on the
package and its tests, the readings of the fixture and of Aeneas's library included, and fails on
a theorem that depends on an axiom other than `propext`, `Classical.choice` and `Quot.sound`.
`rust_reads` and `rust_reads_all` also check each reading as they add it and refuse one that
depends on another axiom. Nothing in Lean relates `f` to the Rust source, so a statement about the
Rust program trusts three tools:

- rustc's MIR is the program Charon reads, so the compiler's lowering of the source to MIR is
  trusted, with the standard library's MIR that Charon builds.
- Charon extracts the MIR to its LLBC format and reconstructs the control flow. Its output is not
  checked against the MIR.
- Aeneas translates LLBC to the Lean definition and models the standard library's functions it
  knows in its Lean library, which has its own proofs but no proof against rustc. The translation
  is not checked against the LLBC.

A reading says nothing about a function Aeneas did not translate, and `rust_reads` rejects a
definition whose translation Aeneas left incomplete. The rest of what the bridge relies on:

- **Aeneas's axioms.** Aeneas's Lean library declares six axioms outside its tests: the types
  `core.sync.atomic.AtomicBool`, `core.sync.atomic.AtomicU32`, `core.pin.Pin`,
  `core.pin.helper.PinHelper` and `core.panic.panic_info.PanicInfo`, and the specification
  `core.slice.Slice.get_unchecked_SliceIndexUsizeSlice_spec`. No theorem of the package or its tests
  depends on them, and the axiom check fails on a reading that does.
- **External functions.** Aeneas writes a function it does not translate, such as one of another
  crate, as an `axiom` (its `FunsExternal` template), and its library models some functions as
  `opaque`. Neither has a definition to read: `rust_reads` reads a call of one only through a tagged
  reading, and fails and names the function without one. A reading of an `axiom` depends on it, so
  the axiom check rejects it.
- **Aeneas's library.** `TorchLeanRust.Library` reads Aeneas's models of Rust's standard library
  (`Aeneas.Std`), so a reading of a library function is about its model, which is trusted to behave
  as Rust's function as the rest of the library is. One model, `alloc.slice.Slice.into_vec`, has a
  proof that Aeneas left as `sorry`: its reading would depend on `sorryAx`, so the command refuses
  it. Aeneas does not expose the definitions of its checked, saturating and overflowing operations,
  so the module imports their modules with `import all` to read them.
- **Signed remainder.** Aeneas's `%` on signed integers returns `0` at `MIN % -1`, where Rust panics
  in every build (checked with rustc 1.97 at `-C opt-level=0` and `3`), and the translation of
  `x % y` keeps no check, since Charon leaves the overflow to the operation. A reading of `%`
  follows Aeneas's model, so it says `some 0` there.
- **Structs and enums.** The declarations `rust_reads` writes for a struct or an enum (the type of
  its readings, the relation, the instance and the readings of its constructors, fields and
  `match`) are elaborated and checked by Lean's kernel like hand-written ones. Nothing about them is
  trusted.
- **Effects.** A Rust `Result` is a tree of effects, and the reading reads every effect as a
  failure (`none`). That holds while Aeneas's only effect is `fail`, which the test
  `TorchLeanRustTest/Reads.lean` checks: it stops compiling when Aeneas adds another.
- **Runs checked from Rust.** The crate `languages/rust/check` writes a run computed in Rust as a
  capture document. Everything it writes, the program, the arguments and the outputs, is producer
  data that the `certify` request checks and never trusts, and a pass means what
  `Witness.checkDocument_sound` says, about the binary reference runtime, with that request's
  trust: Lean's compiler and runtime and `Lean.Json.parse`. The crate's JSON and the checker's
  report are read by plain code, so a report the crate returns is trusted to be the one the checker
  wrote, which `Checker::check` compares with the checker's exit status.
- **The pin.** `languages/rust/lakefile.toml` requires Aeneas's Lean library from the public fork
  `Robertboy18/aeneas` at `b1c188c1`: upstream `ab0f2177`, whose `charon` and `aeneas` binaries
  translated the fixture, with the Lean 4.37 toolchain bump on top (the toolchain, the Mathlib tag,
  the manifest and one line of `AeneasMeta/Utils.lean`). The bump is open upstream as
  AeneasVerif/aeneas#1670.
