# Contributing to TorchLean

I'm always happy to hear from people who want to contribute to TorchLean :) Small fixes, proofs,
operators, examples, runtime work, and clearer documentation are all welcome. If you're unsure
where an idea fits, open an issue before putting a lot of work into it.

Keep each change focused. Paths are relative to the repository root.

## Toolchain and Dependencies

Use the pinned Lean 4.37.0 toolchain and Mathlib. `lakefile.lean` requires one commit of FloatLib,
that of 4.6.0. To update it, change the commit there, run `scripts/lake.sh update floatlib`,
rebuild, test and lint, then commit the manifest with any fixes.

The guide has its own manifest. After updating FloatLib, refresh its inherited dependencies with
`TORCHLEAN_PACKAGE_ROOT="$PWD/home_page/blueprint" scripts/lake.sh update TorchLean` and check the
guide build against the same revision.

## Libraries

Each library holds the modules of one directory:

| Library | Contents |
| --- | --- |
| `TorchLean.Tensor` | Tensors, shapes, scalar formats, the operator table and its specifications, CPU kernels and proofs |
| `TorchLean.CUDA` | The LibTorch bridge, the GPU kernel compiler and tree folds on the GPU |
| `TorchLean.NN` | Autograd, runtimes, the application API, the operator IR, interoperability and proofs |
| `TorchLean.Verify` | CROWN and IBP, certificates, roundoff proofs and LibTorch contracts |
| `TorchLean.Verify.Roundoff.Coverage` | The roundoff coverage modules (`TorchLean/Verify/Roundoff/Coverage`), which run `#roundoff_coverage` on every registered operator, tape constructor and tensor composite |
| `TorchLeanExamples` | Runnable examples, model commands and worked proofs |
| `TorchLeanTest` | Test modules |

The words in which a spec names TorchLean's settings are in SpecLib's
[`Repos/TorchLean`](https://github.com/lean-dojo/SpecLib/tree/main/Repos/TorchLean), which requires this
repository. Nothing here imports SpecLib. What a spec can ask for has to exist here first, as a
setting, a kernel, a run or a check with its theorem and its test. The package there only gives it a
word.

## Build and Check

```bash
scripts/lake.sh build
scripts/lake.sh test
scripts/lake.sh lint
```

`scripts/lake.sh build` builds the six `TorchLean` libraries. After a change to the public API or
to proofs, also run `scripts/lake.sh build TorchLeanExamples TorchLeanTest`. Large proofs may
elaborate for a while without printing progress.

CI (`.github/workflows/ci.yml`) runs these three commands on the CPU profile on pushes and pull
requests to `main`. A newer push to `main` replaces a run still waiting, and a newer commit to a
pull request cancels its running one. CI has no GPU and no interoperability packages, so run the
GPU checks yourself before merging a runtime change.

`scripts/lake.sh` needs Bash and Python 3.12 or later. It keeps separate `cpu`, `cuda-libtorch` and
`rocm-libtorch` build caches for each pinned toolchain. It also holds a lock on the checkout and one
on the cache it builds, which plain `lake` doesn't take, so use the wrapper for every build when you
switch profiles. The wrapper passes `-R`, so that Lake elaborates the lakefiles again, only when
something Lake does not compare has changed: the `-K` options, a lakefile, or an environment
variable or a directory that a lakefile reads while it is elaborated. `scripts/lake_inputs.py` keeps
them in `.lake/lake-inputs.json`, so a profile switch passes `-R` once. Builds of the guide and of
the Python extension use the parent package's CPU cache through `.lake/build-cpu`, even after a CUDA
build, and leave the parent's `.lake/build` alone. They hold the parent's checkout lock, so a guide
build waits for a CUDA build of the same checkout, even when the two reach it through different
symlinked paths. A build in a second worktree runs alongside.

### Roundoff Coverage

The coverage modules (`TorchLean/Verify/Roundoff/Coverage`) run `#roundoff_coverage`, which analyzes every
route of every registered operator, tape constructor and tensor composite. A build records what
each analysis found, the theorem or the status and reason of a route that got none, in
`roundoff-routes/` of the build directory, and a later build of the module takes the record instead
of analyzing the route again while what decides the route is unchanged
([docs/ROUNDOFF.md](ROUNDOFF.md#roundoff_coverage)). So an edit elsewhere in TorchLean rebuilds them
from their records: after an interface change of a core module, elaborating the softmax coverage
module again took about 9 s and the attention composites about 16 s, against about 54 s and 2 min
when their failed routes were analyzed on every build (each module alone, its imports built).

From scratch, these analyses are about two thirds of the libraries' build. With
`-K compiledCoverage=true`, Lake links the C objects of the analysis and of every module it imports,
the ones the executables link, into one shared library, `torchlean_coverage_shared`, and the
coverage modules load it, so Lean runs that code compiled instead of interpreting it: a cold
analysis of the softmax and attention coverage took a fifth to a quarter less time (19.5% and 24% in
interleaved rounds; one layer norm run, 35%). The kernel checks the theorems the same way. But the
analysis decides some of its steps by the heartbeats a computation spends, which compiled code
spends otherwise, so the generated theorems can differ from those of the interpreted analysis: the
softmax module came out byte for byte the same, while among the statements of the others, compared
term by term, one layer norm theorem had three conditions in another order in each of two
conjunctions of one hypothesis, and 17 layer norm and attention theorems differed only in the names
of bound variables. So the option is off by default and in CI, and a build whose statements are
compared leaves it off. It also sets `torchlean.compiledCoverage`, which the record keys read, so
the two kinds of build never take each other's records: each replaces the other's. And it needs the
C objects of about 4,400 modules, which a build of the tests compiles anyway but a build of the
libraries alone would not. Pass it on every command for one build directory: the coverage modules'
traces include the libraries they load, so a command without it builds them again and analyzes their
routes again.

### GPU Checks

Select a CUDA-enabled LibTorch SDK of torch 2.13 or later and require a visible device:

```bash
export TORCHLEAN_LIBTORCH_HOME=/path/to/torch
scripts/lake.sh -Kcuda=true build nn_tests_suite
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
```

On an AMD GPU, select a ROCm build of torch and pass `-Krocm=true` in place of `-Kcuda=true`.
`TORCHLEAN_REQUIRE_CUDA=1` and the `cuda` device keep their names, since a ROCm torch names its
devices `cuda`. We run the GPU checks on AMD with `gpu_checks`, a subset of the GPU checks of
`nn_tests_suite` and `tree_tests` with one check per process, as
[`scripts/amd/README.md`](../scripts/amd/README.md) shows. For a new backend, torch release or
native entry, the CPU of `-Klibtorch=true` included, run the checks of `gpu_checks list` and record
the run in `Backend.Admission.runs` (`TorchLean/NN/Backend/Admission.lean`).

The C++ side of the LibTorch bridge lives in `csrc/libtorch`. TorchLean owns the tape and calls
ATen for each forward operation and its VJP. The
[native build instructions](../scripts/README.md#libtorch-cuda-build) cover SDK selection and
compiler requirements. The CPU checks don't exercise the GPU backend.

Custom scalar computations go through the checked `Kernel` frontend and the runtime compiler
(NVRTC, or hipRTC in a ROCm build) instead of ATen's operator catalogue.
[docs/KERNEL.md](KERNEL.md) covers the supported source and precision, the derivatives, the tables
and what is proved about the generated code.

### Tests

Express mathematical behavior with Lean's types and proofs. Run development checks, tactic
experiments and broad input sweeps in scratch files outside the repository, and delete them
afterwards. Keep a permanent test only for a specific numerical, parser or GPU/FFI gap not covered
by the proofs or the other tests. Prefer extending a focused check over adding another test module.
Teaching examples belong in `TorchLeanExamples` and aren't copied into the test tree.

## Library and Examples

Application examples use `open TorchLean` and, where they configure a run,
`open TorchLean.Options.Words`, the namespace of the words, which library modules never open and
proofs never use (a theorem or an example writes each value with its type's name); they write every option
plainly, without a leading dot. A value with a word is the word
(`backend := cuda`, `pooling := cls`, `mode := eval`, `objective := mse`,
`shortcut := projection conv`), a format is FloatLib's name of it, opened by name
(`mixed := some bfloat16` after
`open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (bfloat16)`), an activation is its
operator (`activation := Op.relu`), a profile, a file path or a scalar type is itself, and a value
whose name is no word keeps its type's name (`mode := nn.Mode.train`, `Loss.Reduction.sum`): its
name is also a declaration that configuration code sees once a namespace is open (`Trainer.train`,
`Tensor.sum`), or Lean's (`none`), or the name of a setting. A format is written by FloatLib's name
in Lean and in specs (`binary32`, `e4m3`); PyTorch's and JAX's names (`float32`, `float8_e4m3fn`)
are data: Python, the importers and file and wire strings. Each option type has one table, declared
beside it with `plain_options` (`TorchLean/Tensor/Options.lean`), which coerces the words and
FloatLib's formats to its values; the words are one list, `TorchLean/Tensor/Options/Words.lean`. A
new option type gets its table in the same change. `scripts/lake.sh lint` (the options check,
`TorchLean/Tensor/Options/Check.lean`) refuses, in the examples, a value written with a leading dot
or, where it has a word or holds a format, with its type's name; in the guide, the Markdown and the
comments, a leading dot before a word wherever it stands, and before another value where a setting
or a builder shows its type, and a format given by another name than FloatLib's; a library module
that opens the words; a word that has become ambiguous; a value name that could be a word but is
none; and a type of a setting with a default that has no table. Don't open the namespace of an
option type, which makes its constructors plain names, and don't strip the dots from field
access, method calls or constructor patterns mechanically.

Reusable validation, execution, data processing and training belong in the library. An example
builds its inputs and model, calls library operations and explains the results. It may format its
output but must not duplicate a runtime or swap a general operation for a model-specific one.
Reusable modules must not import examples, tests or executable roots, and global `main`
declarations stay in executable modules.

Run examples and artifact checkers through their shared commands:

```bash
scripts/lake.sh exe torchlean quickstart_tensors
scripts/lake.sh exe verify -- list
```

Keep fixtures small. Document external data requirements and record provenance in
[third-party notices](THIRD_PARTY_NOTICES.md).

## Module Boundaries

Import the module that defines a declaration you use, not a parent module that imports it. The
runtime keeps its `Ops` interface (`TorchLean.NN.Program.Ops`), `Session` internals and trainer
contract (`TorchLean.NN.ScalarTrainer`) apart from backend construction
(`TorchLean.NN.ScalarTrainer.Construction`). Keep `TorchLean.NN.Session.Config` free of
typed-graph and operation imports. Eager operation files import the CPU and CUDA primitives they
dispatch to, and graph modules import their own recorder and proofs.

Use `public import` for dependencies of the public interface and plain `import` for implementation
details. Keep runtime bodies hidden with `public section`, and add `@[expose]` where downstream
elaboration or proofs need to reduce a definition, as for the curried argument types and operation
instances. Runtime factories don't need exposed implementations, but some polymorphic ones need
public backend imports for Lean's compiler specialization, so check the compiled consumers before
making those imports private.

After changing imports, build the affected modules and ask Shake what they actually use:

```bash
scripts/lake.sh build TorchLean.NN.ScalarTrainer.Construction
scripts/lake.sh shake --explain --keep-public TorchLean.NN.ScalarTrainer.Construction
```

Review Shake's suggestions before applying them. After narrowing imports, rebuild the consumers,
which may have relied on a dependency arriving indirectly. Module structure follows four rules:

- No umbrella or import-only modules: a file imports the modules that define what it uses.
- No alias files, modules that only `export` names from others.
- One definition per concept, without compatibility synonyms or duplicate `Option`/`Except`
  versions of an operation.
- Layer order `TorchLean.Tensor` < `TorchLean.CUDA` < `TorchLean.NN` < `TorchLean.Verify` <
  `TorchLean.Verify.Roundoff.Coverage`: a module imports only modules of its own layer or of lower ones.
  `TorchLeanExamples` ranks above the five layers, and the tests, `TorchLeanTest`, may import any
  library.

The layering gate in `scripts/checks/dependency_audit.py` checks the first, second and fourth rules.
It also checks Lake's glob ownership, where `@[extern]` declarations live and their agreement with
the C sources, and the imports of the library check `scripts/checks/Library.lean`, which must reach
every module of the libraries but the root modules of the executables. A module of the libraries
imports no module of another package that declares nothing and only imports others, such as
`FloatLib.Floats`, but for the entry points that the gate lists with their reasons, such as
`FloatLib.Floats.Formats.BinaryInterchange.Configured`: it imports the modules it uses.
`scripts/checks/test_dependency_audit.py` tests that it refuses such an import, and that the gate's
command line fails on a copy of the repository with an import against the layer order and a module
nothing reaches. `scripts/lake.sh lint` builds the other libraries and then runs the
`torchlean_lint` executable, which runs `scripts/checks/repo_lint.py`, the gate's tests, the gate,
the LibTorch ABI check `scripts/checks/libtorch_abi.py`, the check of compiled calls
`scripts/checks/csimp_calls.py` after its tests, and the library check. The check of compiled calls
fails where the C that Lean generated for the libraries and the modules of their dependencies calls
a definition that a `@[csimp]` theorem of the libraries replaces: declare the theorem right after the
fast
definition in the module of the definition it replaces, or import it where the call is. The ABI
check fails unless the LibTorch bridge's sources call exactly the ATen operators of
[the trust boundaries](TRUST_BOUNDARIES.md#libtorch-stable-abi) and only C shims listed there. The
library check runs the environment linters of Batteries and Mathlib over the modules under
`TorchLean/`, and fails unless every theorem of the libraries depends on at most `propext`,
`Classical.choice` and `Quot.sound`. Its coverage check fails unless:

- every public operator specification and tape constructor under `TorchLean/` is registered with
  `#roundoff_coverage`;
- every operator of the table with a rule has its equation lemma and, when one of its ports holds
  the scalar and its rule has a rounding to bound (`Op.Rule.numerical`), a route analyzed for the
  configured scalar;
- the gradient of each value input of such an operator has a `derivative` certificate, unless its
  rule's backward is a surrogate (`Op.Rule.surrogate`);
- every `op_cert` certificate speaks about a route of its operator.

Run the layering gate alone with:

```bash
python3 scripts/checks/dependency_audit.py --fail-on-error
```

`--closure <exe>` prints the modules of the libraries that an executable's root imports, by
library: `python3 scripts/checks/dependency_audit.py --closure torchlean_check`.

## Adding an Operator

If you'd like an operator of your own in your project, you don't need to change the library.
`custom_op` (`TorchLean/NN/CustomOp.lean`) declares it from its formula on one scalar, as `f` at
every scalar, with `f.run` and `f.zipWith` on tensors and, for one or two arguments, `f.apply` and
the layer `f.layer` for `nn.Sequential![...]`. The tape records `f.apply` as the operators of its
body, with their gradient or with that of the derivatives you give after `where`. You also get the
IR operator `f.op`, the GPU kernel `f.kernel α` with its proof where the kernel language covers the
formula (it has no `exp`, for example), and, with
`TorchLean.Verify.Roundoff.Analysis.CustomOp` imported where the operator is declared, the
roundoff bound `f.mixedError`, unless the formula is outside the analysis. The custom computations
[example](../home_page/examples/custom-computations/index.md#define-your-own-operator) walks
through softsign, a gate of two arguments and `cube`.

Every frontend runs operators through the table `TorchLean.Op`
(`TorchLean/Tensor/Op/Table.lean`, its rules in `TorchLean/Tensor/Op/Table/Rule.lean`), so an
operator is added there once:

1. Define its mathematical meaning and pullback as tensor operations under
   `TorchLean/Tensor` or `TorchLean/Tensor/Layers`.
2. Add an `Op` constructor with its attributes, indexed by its input and output ports
   (`TorchLean.Port`: value, frozen, detached, index, Boolean or integer), and a docstring stating
   what it computes and its pullback. A binder of type `Tensor.ReduceOrder` is an order site and
   one of type `Softmax.Schedule` a schedule site, named by the binder: `Op.orders`,
   `Op.mapOrders` and `Op.withChoice` read and set it with no edit
   (`TorchLean/Tensor/Op/Schedule.lean`). An order site takes the default `.leftFold`, at which its
   records leave it out. A pattern on the constructor writes every field with a default (`_` for
   every value): `linter.patternDefaults` refuses one that leaves such a field out, since Lean would
   fill the default in and match only that value. Give it an arm of `Op.padsStart` that is `false`
   if its reductions do not start from an identity of their step.
3. Give it an arm of `Op.rule?` with the forward map and the dense pullback, plus a prepared
   pullback, contribution order, alias rule, value-domain check or forward-mode rule where these
   differ from the defaults. Declare its equation lemma `Op.rule?_<op>` (for the two forms of
   `cast`, `Op.rule?_cast_bool` and `Op.rule?_cast_index`) with `rule_lemmas` in the module of its
   operator family under `TorchLean/Tensor/Op/Table/`: list the constructor after `for` with its
   binders, or add an entry `| name binders : operator` for a case of its attributes. The command
   reads the right side from the arm and proves it by `rfl`. An arm that tests something other
   than the attributes and the scalar's capabilities, as `bitcast` at the scalar, does not reduce;
   its lemma takes the test as a premise and is proved by hand. The coverage check counts a lemma
   that states the rule as `none` or a written-out `Op.Rule`, at attributes that are variables or
   constructors of variables, no variable twice, with no variable or premise but the variables of
   those attributes, the scalar and the instances that synthesis builds the rule's `Storage`,
   `Context` and `Op.Capabilities` from (those classes or a capability such as `Rounding`), so a
   case of the arm that assumes more than its attributes does not count. Attributes that the type
   does not check go in `Op.check`.
4. In `TorchLean/Tensor/Op/Need.lean`, give the operator an arm of `Op.need` if its rule reads an
   optional capability (`Rounding`, `Erf`, `InverseTrig`, `Cbrt`, `NextAfter`, `Bits`, `Special`,
   `Frexp`, `FMA` or `ComplexFunctions`), and an arm of `Op.isRuleAdmissible` if the table has no
   rule for some of its attributes. In `TorchLean/Tensor/Op/Invoke.lean`, list the operator in
   `Op.isValueChecked` if it checks its input values.
   `Op.rule?_capabilities` and `Op.validate_eq_ok` there, and `Node.eval_ports` in
   `TorchLean/NN/IR/Eval.lean`, go by cases on every constructor, and an arm that splits on an
   attribute or reads a capability needs its own case.
5. Its record follows from its declaration (`TorchLean/Tensor/Op/Schema.lean`): one field for each
   binder that is not a proof, in binder order, by the codec of the binder's type, and the round
   trip `Op.decode_encode` needs nothing new. An attribute of a new type needs its codec
   (`Op.Wire.Codec` in `TorchLean/Tensor/Op/Wire.lean`), one line over a reader and the lemma that
   inverts it. A binder added to an existing operator goes in `Op.Layout.overrides` as optional,
   with a default, so that older records keep their bytes. A change that makes an existing record
   name another operator or other attributes, or fail to decode, must raise
   `Op.Wire.formatVersion`. Then run `python3 scripts/checks/op_schema.py`, which writes the
   Python package's records (`languages/python/torchlean/_ops.py`) from the new schema; the test
   suite fails while they are stale.
   Its columns for specs follow from the declaration too (`TorchLean/Tensor/Op/Columns.lean`): its
   spec name is the snake_case form of its name, its kind `function` or `elementwise`, its port
   names `x` and `out`, its attributes its explicit data binders, its axes the shape binders its
   ports mention. The build stops and names the constructor where these need an entry in
   `Op.Columns.overrides`: a kind for an operator that is not elementwise, a name that is taken or a
   kind's word, port names of the wrong number, two parts or axes of one name. Give it PyTorch's
   name and port names there where they differ, its stages with what each is, and, for a function
   of the reals, an entry of `Op.Ulps.table` (`TorchLean/Tensor/Op/Columns/Ulps.lean`) with its
   range, order and exact points and each backend's bound and its source. A documented or measured
   bound also goes in [TRUST_BOUNDARIES.md](TRUST_BOUNDARIES.md#function-accuracy).
6. Give it its arm of `Op.cost` in `TorchLean/Tensor/Op/Work.lean`: its FLOPs and
   transcendental evaluations at its attributes and shapes, by the conventions of that module's
   docstring (a contraction counts 2 FLOPs per multiply-add as `torch.utils.flop_counter` does,
   every other operator the operations of its formula per entry). The profiler shows them on the
   operator's rows. The match has no wildcard, so a new constructor does not compile without its
   arm, and the repository lint checks that the arms name exactly the constructors.
7. If PyTorch has a function for it, add its row to the PyTorch exporter
   (`TorchLean/NN/PyTorch/Export/IR.lean`), which refuses an operator without one.
8. If LibTorch has a kernel for it, add its CUDA entry to `LibTorch.OpKernel.ofOp`
   (`TorchLean/NN/LibTorch/Kernel.lean`) with a contract in
   `TorchLean/NN/Backend/LibTorch.lean` and a test against the CPU tape (see the [native
   guide](../csrc/libtorch/README.md)). Add its reference contract to
   `Backend.Reference.contract?` so CPU planning offers a capsule.
9. Register its routes with `#roundoff_coverage` in the matching module of
   `TorchLean/Verify/Roundoff/Coverage/`.
10. Model code reaches the operator through a method of the `Ops` interface
    (`TorchLean/NN/Program/Ops.lean`). Its eager instance records it
    with `Session.apply`, and its recorder instance with `IR.record`.
11. Check the arm's values and gradients against a reference, as `TorchLeanTest.OpTable`
    does for captured operators against torch autograd, and add its `@[op_cert]` certificates.
    For an operator that acts entry by entry, the derivative certificate is one entry of
    `pointwise_certs` (`TorchLean/NN/Op/Generate.lean`) in the module of its family under
    `TorchLean/NN/Op/Pointwise/`: the operator at its inputs, its slope and the scalar law of its
    derivative. The command states the certificate and proves it. `jvp_adjoints`, `smooth_ops` and
    `dual_tangents` declare its forward-mode certificate, its `Op.Smooth` theorem and the agreement
    of its dual-number forward with `jvp?` the same way. Document each path that doesn't support
    it.

The CPU tape needs nothing further: `Tape.apply` records every operator through
its arm.

A runtime-only or verifier-only operation must say so in its documentation. Theorems, conditional
contracts, checker acceptance and native execution carry different assumptions, set out in
[trust boundaries](TRUST_BOUNDARIES.md).

## Names and Proof Style

Names follow one convention: types and namespaces in UpperCamelCase, PyTorch's names and other
definitions in lowerCamelCase, theorems as snake_case joins of the names they mention
(`softmax_apply`), an acronym as one word (`relu`, `leakyReLU`), options as arguments rather than
name variants, a namespace per concept (never `Internal`, `Core`, `Util` or another role), and no
`_root_`. Constructors of inductive propositions are proofs, so they are snake_case as in Mathlib
(`Or.inl`, `Relation.ReflTransGen.tail`), and the lint checks it. As in Mathlib too, injectivity is
stated as `Function.Injective f` where it can be and named `f_injective`, the iff
`f a = f b ↔ a = b` is named `f_inj`, any other one-way fact is named after its conclusion and
hypotheses (`eq_of_toUInt64_eq`), and the lint checks the first two names.
Public names are fixed, so a new declaration follows the convention and an existing one is not
renamed.

- Exposed definitions need accessible helpers, so use private helpers only when their callers can
  hide their bodies too.
- Keep imports narrow, lines at most 100 characters, and comments about mathematical intent or
  non-obvious invariants. Don't add `sorry`, `native_decide`, custom axioms or proof-level
  heartbeat overrides. The custom-axiom allowlist (`ALLOWED_AXIOMS` in
  `scripts/checks/repo_lint.py`) is empty.
- Preserve theorem statements. Split expensive proofs into reusable lemmas instead of weakening
  hypotheses or raising resource limits.

The [tactics section of docs/TENSOR.md](TENSOR.md#tactics) describes the reusable proof
automation under `TorchLean/Tensor/Tactic`, and [docs/AUTOGRAD.md](AUTOGRAD.md) covers the
`autograd`, `op_deriv` and `converges` tactics of `TorchLean/NN/Tactic`. When you add a
differentiable operation, extend `autograd` with a proved rule instead of adding another
expression representation or a model-specific proof solver. Tensor
expression elaborators stay under `TorchLean/Tensor/Einops/Elab` and in
`TorchLean/Tensor/Literal.lean`, model-building macros in `TorchLean/NN/Sequential/Literal.lean`
and widget commands under `TorchLean/NN/Widget`: they build programs or displays, not proof
tactics. Keep single-file proof helpers local instead of exporting them just to put every macro in
one directory.

## Documentation

Every Lean module needs a module docstring, and every public declaration needs documentation or
`@[inherit_doc ...]` covering the operation, shape conventions, failure conditions and relevant
trust assumptions. When behavior changes, update the user documentation next to it, and keep any
complete API catalogue in one file.

Guide source lives in `home_page/blueprint/`. Build the website with:

```bash
scripts/docs/build_site.sh
```

[Documentation and data](../scripts/README.md#documentation-and-data) describes its steps and the
local preview. Edit the source files and leave the generated pages under `home_page/docs`,
`home_page/importgraph` and `home_page/_site` alone.

### Docstring Examples

Keep short examples in the API docstrings themselves, and check a changed snippet in a scratch
Lean file outside the repository.

## Before Review

The build treats warnings as errors. Check an individual module with
`scripts/lake.sh env lean -DwarningAsError=true TorchLean/NN/Path/To/File.lean`.

Before you ask for review, check that:

- Relevant build, proof, numerical and lint checks pass.
- Temporary refactor tests and exploratory code are removed.
- Public documentation matches the final implementation and states remaining assumptions.
- Dataset and third-party provenance is recorded in `docs/THIRD_PARTY_NOTICES.md`.

## AI Usage Disclosure

We use OpenAI's GPT models, Codex and Harmonic for assistance with proof engineering, debugging,
code maintenance and parts of the documentation. The maintainers remain responsible for the
mathematical statements, definitions, implementation choices and validation of the resulting work.

AI-assisted proofs follow the same kernel-checking and axiom requirements as the rest of the
library. The [trust guide](TRUST_BOUNDARIES.md) states the assumptions of compiled code and
external runtimes.
