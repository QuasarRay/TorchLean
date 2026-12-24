# TorchLean tests

These are a small set of tests, about one module per part of TorchLean, each checking what its
part generates or claims: the operator sweep on CUDA, the op schema and its codec, the conformance
kit, the bundled certificates, the PyTorch round trip, native binary32 against FloatLib, the tree
kernels and the supervised example models. They run against recorded PyTorch and JAX results, ONNX captures, LibTorch on a GPU, the C kernels in
`csrc/`, host floating-point arithmetic, CPython and mpmath.

The rest of TorchLean's tests, the regression tests, the long CUDA tests and the checks against
NumPy, scikit-learn and the frameworks among them, are in TorchLean's private test suite. They keep
their module names there, so a module of `TorchLeanTest` that the docs name and this directory does
not hold is one of them.

`scripts/lake.sh test` runs `nn_tests_suite`, the suite of `Suite.lean`. `Run` and its folder test
runs under settings: plans and refusals, registered kernels, recorded runs that are accepted or
refused, and the same program on CUDA. The words of specs are tested in SpecLib's `Repos/TorchLean`.

## Running the tests

```bash
scripts/lake.sh build TorchLeanTest
scripts/lake.sh test
```

`scripts/lake.sh exe nn_tests_suite` runs the suite directly. It runs the checks on
`TORCHLEAN_TEST_JOBS` threads (by default the hardware threads, at most 8): the CUDA checks, when
they run, one at a time on one of them, each after the host runs it compares with, and the host
checks on the others (`TorchLeanTest.Harness.runChecks`); each check's output is printed whole
when it ends, with its time. Without LibTorch it prints
`CUDA kernels: skipped (LibTorch not linked)`. Two variables turn a skip into a failure:
`TORCHLEAN_REQUIRE_INTEROP=1` when a Python package a check needs is missing, and
`TORCHLEAN_REQUIRE_CUDA=1` when LibTorch is not linked. A suite built with LibTorch (`-Kcuda=true`
or `-Krocm=true`) fails when no usable GPU device is visible, and one built for the CPU alone
(`-Klibtorch=true`) runs the CUDA checks on LibTorch's CPU tensors. The CUDA rules hold for every
selector (`examples`, `checks`) and for `tree_tests` (`TorchLeanTest.Harness.Runtime.cudaChecks`).
The Python rule holds in the suite's checks that need `numpy` and `onnx` (with `jax` and `torch` for
the ONNX import) or `torch` (`TorchLeanTest.Harness.checkInteropDependency`), and in
the cases of `scripts/checks/test_python_boundary.py`, which the suite runs, that need PyTorch or
JAX and the built `verify`. A PyTorch before 2.13.0 or a JAX before 0.12.1 counts as missing in
both. `tree_tests` calls no Python.

```bash
TORCHLEAN_REQUIRE_INTEROP=1 scripts/lake.sh -Kcuda=false test
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
```

The first command needs the Python packages listed in [CPU checks](../scripts/README.md#cpu-checks)
and the second the SDK described in [LibTorch CUDA build](../scripts/README.md#libtorch-cuda-build).
`TORCHLEAN_RGEMM_PROBE` names one refused call of the reproducible product and
`TORCHLEAN_GRAPH_PROBE` one refused host computation on configured buffers of incompatible storage
or one refused pooling whose positions overflow a native size; the suite then makes only that call,
and `CUDA/Matmul.lean` and `CUDA/Graph.lean` start each refusal this way in a fresh process.
CI (`.github/workflows/ci.yml`) runs `lake test` on the CPU profile without either
requirement, so the interoperability cases whose packages it lacks and every CUDA check skip there.

## What each directory checks

- `CUDA/`: the LibTorch CUDA kernels and runtime against the CPU session, the host's scalar
  operations or the bits of a specification. `Parity.lean` is the operator sweep: every attribute
  form of every constructor of `Op` (`Harness/Parity.lean`) at the records of `IR/Schema.lean` and
  at more shapes, on edge values and ordinary ones, recorded on a CPU session and on every CUDA
  capsule of the operator, values and pullbacks compared within the words of the ulps column or,
  where ATen orders a sum or calls vendor math, within a budget. `Graph.lean` checks graph
  evaluation through the CUDA table, `Devices.lean` sessions of both LibTorch backends in one
  process and the math functions of each, `Batch.lean` batched layers, `Auxiliary.lean` evaluation
  outside the training step, `ReduceTree.lean` the deterministic sum against its tree specification,
  `Matmul.lean` the generated reproducible product, `Generated.lean` and `KernelGradient.lean` the
  generated kernels, `Pointwise.lean` the pointwise kernels against their programs, `FFT.lean` the
  real FFT, `Steps.lean` and `Trainer.lean` training steps and the trainer's state, `MoE.lean`
  mixtures of experts, `ParameterAliases.lean` tied parameters, `SessionRefIdentity.lean` the output
  references at the backward entry points and `Families.lean` the kernel families on the CPU against
  the rules. `Suite.lean` runs them.
- `Conformance.lean`: the conformance kit's cases, generated from the op table when it runs.
- `Data/`: `Readers.lean` checks the exact-length reader and the loader's epochs.
- `Examples/`: the supervised example models of `TorchLeanExamples` (`Supervised.lean`), trained
  on the host until they learn, their first steps repeated on CUDA against the host run.
  `nn_tests_suite examples supervised` runs them.
- `Floats/`: the native binary32 operations against FloatLib's model. `NativePrimitivesMain.lean`
  is the root of the `native_float32_parity` executable, which compares the host's binary32 `add`,
  `mul`, `div` and `sqrt` with `ExecFloat.Binary 8 23` and with `--emit-cases` prints the
  reference bits that `scripts/checks/cuda.sh parity` runs. `Float32Semantics.lean` runs the
  forward and reverse pass of the `float32_semantics` example network in native `Float32` and in
  `Binary32` and compares them bit for bit.
- `GPU/`: `Checks.lean` is the command line of the `gpu_checks` executable, which runs a subset of
  the device checks of `nn_tests_suite` and `tree_tests` one per process, for a GPU node that runs
  only them (`scripts/amd/lease.sh`), and needs a build with `-Kcuda=true`, `-Krocm=true` or
  `-Klibtorch=true`. Its root is `Main.lean`. `MatmulSpec.lean` runs the reproducible product
  against its specification with fused products. `gpu_checks list` prints the names of the checks,
  and `gpu_checks <name>` runs one.
- `Harness.lean` and `Harness/`: the assertions, the tolerance comparisons, the runner of the
  checks on several threads (`Harness.runChecks`), the CPU and CUDA tape comparisons
  (`Harness/CUDA.lean`), the operator forms, fixtures, recordings and word distances of the sweep
  (`Harness/Parity.lean`), the exact and binary128 references and central differences of the model
  checks (`Harness/Exact.lean`, `Harness/Gradient.lean`, `Harness/Model.lean`, with
  `objectiveParity` over programs, `Harness/Sequence.lean`), the built executables run as
  subprocesses (`Harness/Process.lean`), the IR evaluator compiled once (`Harness/Rule.lean`) and
  the CUDA policy of the executables (`Harness/Runtime.lean`).
- `Interop/`: the modules `PyTorch.emit` writes, run in PyTorch on the CPU against `Graph.eval` at
  special values (`IRPyTorch.lean`, which skips itself without `torch`), the checked-in MLP, CNN and
  transformer weights against PyTorch's recorded outputs (`PyTorchRoundtrip.lean`) and ONNX models
  through `torchlean.onnx`, one of them trained as an imported layer (`ONNX.lean`). `Suite.lean`
  runs them.
- `IR/`: recorded captures through TorchLean IR. `Schema.lean` checks the op schema and the codec
  generated from it. `MoEImport.lean` reads a `torch.export` capture of Mixtral's
  mixture-of-experts block, `TupleImport.lean` captures of `lax.top_k`, `topk`, `sort`, `cummax`
  and `frexp`, and `PrimitiveImport.lean` twelve JAX and PyTorch captures of random bits, loops,
  integer division, scales, reductions, selections, scatters, backward operators and Python's
  arithmetic on numbers read by `.item()`, each against the framework's output words.
  `Pointwise.lean` runs one-node artifacts against the words of eager PyTorch 2.13 on CPU.
  `Capture.lean` writes Lean's op table for the Python bridge. `Export.lean` exports three of the
  captures as the Lean module that `torchlean.verify(..., export=...)` writes and compiles each
  with `lean`, which checks its proofs of decoding and `Program.check`.
- `OpTable/`: `Columns.lean` checks the columns of the op table.
- `Options.lean`: the options as a user writes them (`backend := cuda`, `activation := Op.relu`,
  `objective := mse`, `cls`, `blocked 4`) with `simp`, `unfold` and `#check` of `relu` unchanged,
  the checks generated from every `plain_options` table, and the refusals of an object with
  instance arguments and of a word declared twice.
- `Profiler/`: the operators' static cost (`Work.lean`). `Alone.lean` is the root of the
  `profiler_alone` executable, which imports only the profiler's modules and records a capture on
  two threads, so its link shows that the profiler needs none of TorchLean's other native code.
- `RL/`: `PolicyKL.lean` checks the policy KL divergences against 100-digit mpmath.
- `Tensor/`: `Elementwise.lean` checks the elementwise operators against IEEE 754-2019, Python's
  `%` and `jax.lax.sign`, and `ReduceOrder.lean` the compiled folds of reduction orders against
  bracketings written out by hand and against their trees.
- `Tree/`: `Main.lean` is the root of the `tree_tests` executable. It runs tree arenas, folds,
  folds compiled with `Fold.of`, hylomorphisms, unfolds, scalars held as their encodings and unary
  functions as kernel tables on the device when LibTorch and a device are available, and compares
  every result with the host computation bit for bit.
- `Verification/`: checkpoints in PyTorch's state-dictionary layout as operator graphs
  (`BuilderImport.lean`) and the bundled certificates of the built `verify` executable
  (`Bundled.lean`). `RoundoffRecords.lean` checks the records of the analyses: a run from the
  records of a first run makes the same coverage entries, of the routes with a theorem and of the
  unsupported ones, a failure taken from its record is not analyzed again, the key of a failure
  follows the statements of the registered rules, the declared propagation theorems and the
  registered simplification lemmas, so that a declared propagation theorem has the failed routes
  analyzed again and one more registered rule every route, and a compiled analysis
  (`torchlean.compiledCoverage`) never takes an interpreted one's records. `RoundoffRules.lean`
  states the bounds of a finite fused multiply-add of configured values, a scalar one and a tensor's
  entry, from FloatLib's rules for `ExecFloat.Binary.fma`. `Trust.lean` checks that
  `@[trusted]` refuses a reason that is not one of `TorchLean.Trust.Reason` and that the function of
  an entry resolves later in the namespace it was written in. `Injectivity.lean` checks that the
  lint's injectivity names check (`TorchLean.Injectivity.check`) refuses a one-way fact or a
  `Function.Injective` statement named `_inj` and an iff or a one-way fact named `_injective`, also
  when a reducible definition hides the equation, each with the name its conclusion takes, and
  passes the names Mathlib gives them: iffs named `_inj`, injectivity predicates named
  `_injective`, and names that give the head of their conclusion with a connective, a predicate
  written first or their namespace. It also runs the check on the theorems of
  `InjectivityNames.lean`, which it imports with `import all`, so the check reads an imported module
  and its private theorems as the lint reads the libraries, and on those of
  `InjectivityExports.lean`, which it imports without `all`, so the check reads the public theorems
  that a module exports as axioms. Last, it runs the check on both through
  `TorchLeanTest.Verification`, a root that is a proper prefix of their names, as `TorchLean` is of
  the names of the library's modules. `Kernel.lean` proves two cases of the conformance kit
  (`Conformance.order`, `Conformance.traced`) certified by `decide +kernel`.
- `Witness.lean`: witnesses, the certify request and capture settings.

`Suite.lean` also runs the native `Float32` softmax cross-entropy example of
`TorchLeanExamples/DeepDives/Floats/RoundingBugs.lean`. In a build without LibTorch its
`runUnlinked` checks the backend that `csrc/libtorch/unavailable.c` generates from `abi.h`: device,
counter and setting readings of zero, and IO actions, a CUDA session among them, refused.
