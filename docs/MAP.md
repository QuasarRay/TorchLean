# Where everything is

This page has one line for every folder of the repository, two levels deep in `TorchLean/`, with
the namespace of its declarations. A namespace follows the topic, not the folder's layer, so
`TorchLean/Tensor/Op` declares `TorchLean.Op` and not `TorchLean.Tensor.Op`.

## Top level

| Folder | What it has |
|---|---|
| `TorchLean/` | The library, in four layers (below). |
| `TorchLeanExamples/` | Quickstarts, model programs, verification workflows and widgets. |
| `TorchLeanTest/` | The tests of `scripts/lake.sh test`. Its README says what is tested where. |
| `csrc/` | Native sources: `cpu` (tensor loops), `libtorch` (the GPU backend and its stub), `runtime` (the pinned Linux allocator). |
| `languages/` | `python` (graph capture and the checker's Python API, with the checker as an optional extension), `rust` (the bridge from Charon and Aeneas). |
| `scripts/` | Build, test, check and data scripts. `scripts/lake.sh` runs Lake for every command of the docs. |
| `docs/` | The references. This page is their map of the tree. |
| `home_page/` | The website. The guide's source is `home_page/blueprint/TorchLeanBlueprint`, and `Guide.lean` there gives the chapter order. |

## The layers

A module imports modules of its own layer and of the layers before it, and
`scripts/checks/dependency_audit.py` checks that:

`Tensor`, `CUDA`, `NN`, `Verify`, `Verify/Roundoff/Coverage`, then `TorchLeanExamples` and `TorchLeanTest`.

### `TorchLean/Tensor`: tensors and their operations

| Folder | What it has | Namespace |
|---|---|---|
| `Algebra` | Algebraic identities of real tensors. | `TorchLean.Tensor` |
| `ConfiguredBinary` | Scalars in any binary format: elementary functions, order, `frexp`. | `TorchLean.ConfiguredBinary` |
| `Constructors` | Tensors from arrays, checked, and scans. | `TorchLean.Tensor` |
| `Context` | The rational and real instances of the scalar interface `Context`. | `TorchLean`, `TorchLean.RationalAlgebraic` |
| `Einops` | `rearrange`, `reduce`, `repeat`, `einsum`, `pack`: checker, lowering, semantics, syntax. | `TorchLean.Einops` |
| `Elementwise` | The real meanings of the elementwise operators. | `TorchLean.Tensor`, `TorchLean.Context` |
| `Factorization` | Cholesky, QR and Schur, with their reconstruction theorems. | `TorchLean.Factorization` |
| `Layers` | Forward and backward definitions of layers. | `TorchLean.Tensor`, and one per layer (`TorchLean.Attention`) |
| `LinearAlgebra` | Matrices as Mathlib matrices, norms, solvers. | `TorchLean.Tensor` |
| `List` | List lemmas that folds and coordinates use. | `TorchLean.List` |
| `Movement` | Broadcasting's adjoint, gather positions, `cat` and `permute` at a coordinate, inner products over permuted axes. | `TorchLean.Tensor`, `TorchLean.Shape` |
| `Native` | Certified native loops. | `TorchLean.Native`, `TorchLean.Tensor` |
| `Numeric` | Scalar numerics: enclosures, intervals, approximate equality, widening, inverse trigonometric functions. | `TorchLean.Numeric`, `TorchLean.Interval` |
| `Op` | The operator table: declaration, columns, rules, wire codec, what each operator may return. | `TorchLean.Op` |
| `Options` | The words that set options, and the check that configuration code writes them. | `TorchLean.Options` |
| `Random` | Keyed random draws. | `TorchLean.Random` |
| `Reduce` | Reductions, their orders and the results an order allows. | `TorchLean.Tensor`, `TorchLean.FusedDot` |
| `Rep` | The tensor representation, reindexing, fibers of a reduction. | `TorchLean.Tensor` |
| `Shape` | Coordinates and broadcast shapes. | `TorchLean.Shape` |
| `ShapeChange` | Flattening and reshapes. | `TorchLean.Tensor` |
| `Sort` | The tie rules of `sort` and `topk`. | `TorchLean.Tensor` |
| `Special` | Bessel, gamma and zeta functions. | `TorchLean`, `TorchLean.SpecialFn` |
| `Statistics` | Variance over the reals. | `TorchLean` |
| `Tactic` | The `einops`, shape and reduction-order tactics and their reports. | `TorchLean.Einops`, `TorchLean.Tactic` |
| `Window` | Convolution and pooling geometry. | `TorchLean.Shape`, `TorchLean.Tensor` |

### `TorchLean/CUDA`: the GPU library

| Folder | What it has | Namespace |
|---|---|---|
| `Kernel` | The compiler from Lean functions to CUDA source, with its proofs. | `TorchLean.Kernel` |
| `LibTorch` | GPU buffers, runtime controls and the calls to LibTorch. | `TorchLean.LibTorch` |
| `Tree` | Recursive functions as folds and unfolds over arenas. | `TorchLean.Tree` |

### `TorchLean/NN`: models, training, differentiation and graphs

Write a model:

| Folder | What it has | Namespace |
|---|---|---|
| `Attention` | Causal and hard masks, cached decoding, permutation equivariance. | `TorchLean.Attention` |
| `Builder` | Seeded builders: `nn.linear`, `nn.conv`, blocks, Transformers. | `TorchLean.nn` |
| `Functional` | Programs without state: Fourier transforms, message passing, upsampling. | `TorchLean.nn.functional` |
| `Init` | Parameter initialization schemes. | `TorchLean.Init` |
| `Layer` | Layers with state. | `TorchLean.nn.Layer` |
| `Loss` | Properties of the losses. | `TorchLean.Loss`, `TorchLean.Tensor` |
| `Models` | Model definitions and architecture constructors. | one per model (`TorchLean.Diffusion`) |
| `Module` | Executable modules and objectives. | `TorchLean.nn`, `TorchLean.CLI` |
| `Norm` | Batch, layer, group and RMS normalization with derivatives. | one per normalization (`TorchLean.LayerNorm`) |
| `Sequential` | Composition, execution and summaries of `nn.Sequential`. | `TorchLean.nn` |
| `Softmax` | Softmax and log-softmax: axes, masks, derivatives. | `TorchLean.Softmax`, `TorchLean.Vec` |
| `StateSpace` | Causality and scans of state-space models, discrete-time dynamical systems. | `TorchLean.StateSpace`, `TorchLean.Dynamics` |
| `Text` | Tokenizers and text generation. | `TorchLean.Text` |

Train it:

| Folder | What it has | Namespace |
|---|---|---|
| `Checkpoint` | Model state, optimizer state and safetensors files. | `TorchLean.Checkpoint` |
| `CLI` | Command-line options of training programs. | `TorchLean.CLI` |
| `Data` | Datasets, loaders and file readers. | `TorchLean.Data` |
| `Optimizer` | The updates of `optim` and the proofs about them. | `TorchLean.optim` |
| `Profiler` | Events, traces and reports of a run. | `TorchLean.Profiler` |
| `Random` | The range of seeded random tensors. | `TorchLean.Random` |
| `ScalarTrainer` | The training loop below `Trainer`, eager and on graphs. | `TorchLean.ScalarTrainer`, `TorchLean.ParamList` |
| `Session` | The eager session: recording, dispatch, parameters, optimizer steps. | `TorchLean.Session` |
| `Trainer` | `Trainer`: configuration, sessions, checkpoints, schedules, training logs and reports. | `TorchLean.Trainer` |
| `Widget` | Infoview panels. | `TorchLean.Widget` |

Differentiate it:

| Folder | What it has | Namespace |
|---|---|---|
| `Autograd` | The `autograd` transforms of functions, programs and models. | `TorchLean.autograd` |
| `Dual` | Dual numbers and forward mode. | `TorchLean.Dual` |
| `FDeriv` | Fréchet derivatives of tensor maps, derivatives of scalar activations and of the linear layer. | `TorchLean.Tensor`, `TorchLean.HasPullbackAt`, `TorchLean.Activation` |
| `Op` | The derivative certificate of each registered operator. | `TorchLean.Tensor`, `TorchLean.Op` |
| `Tactic` | The `autograd`, `op_deriv` and `converges` tactics. | `TorchLean` |
| `Tape` | The tape, its reverse pass and its correctness. | `TorchLean.Tape` |
| `TypedGraph` | Recorded graphs whose types carry every shape. | `TorchLean.TypedGraph`, `TorchLean.Tape` |

Graphs, import and execution:

| Folder | What it has | Namespace |
|---|---|---|
| `Backend` | Kernel selection: capsules, contracts, plans. | `TorchLean.Backend` |
| `Cost` | The cost model of kernels and runs. | `TorchLean.Cost` |
| `IR` | The graph IR and its typed programs: import, evaluation, lowering, tangents. | `TorchLean.IR` |
| `Kernel` | `custom_op`: custom computations on the entries of tensors. | `TorchLean.Kernel` |
| `LibTorch` | The operators' entries on the device. | `TorchLean.LibTorch` |
| `Program` | The interpreter interface `Ops` and its pure instance. | `TorchLean.Ops` |
| `PyTorch` | Weights and graphs from and to PyTorch. | `TorchLean.PyTorch`, `TorchLean.Checkpoint` |

Theory:

| Folder | What it has | Namespace |
|---|---|---|
| `LearningTheory` | Algorithmic stability and differential privacy. | `TorchLean.LearningTheory` |
| `RL` | Environments, MDPs, policy gradients, value learning, search. | `TorchLean.RL` |
| `Robustness` | Robustness definitions, Lipschitz bounds, margins and their certificates, empirical checks. | `TorchLean.Robustness`, `TorchLean.Tensor` |
| `UniversalApproximation` | ReLU approximation on intervals and compact sets. | `TorchLean.UniversalApproximation` |

### `TorchLean/Verify`: checkers, bounds and rounding

| Folder | What it has | Namespace |
|---|---|---|
| `Capture` | Checking captured computations against references. | `TorchLean.Capture` |
| `Certificate` | JSON certificates, their checkers and soundness. | `TorchLean.Certificate` |
| `Check` | The command line of `torchlean_check`. | `TorchLean.Check` |
| `CROWN` | IBP and CROWN bound propagation and its soundness, index sums of convolutions. | `TorchLean.CROWN`, `TorchLean.Conv` |
| `Floats` | Rounded reals and the rounding error of reductions in IEEE formats. | `TorchLean.IEEE754`, `TorchLean.Rounded` |
| `LibTorch` | The contract of native arithmetic. | `TorchLean.LibTorch` |
| `Monotonicity` | Monotonicity certificates. | `TorchLean.Monotonicity` |
| `NumericalCertificate` | Certificates of numerical ranges on graphs. | `TorchLean.NumericalCertificate` |
| `Reading` | Reading definitions translated from another language. | `TorchLean.Reading` |
| `Reveal` | `#reveal_order`: the tree a native sum adds along. | `TorchLean.Reveal` |
| `Roundoff` | Rounding error of operators, layers, training steps and graphs. `Roundoff/Coverage`, a library of its own, holds the theorems that `#roundoff_coverage` generates for every operator. | `TorchLean.Roundoff`, `TorchLean.RuntimeApprox`, `TorchLean.NF` |
| `Run` | Settings of a run and the choices they resolve; `run … under`, `#explain`, `@[kernel op]`, the backends' kernel tables; recorded runs and their check; what a graph or a typed program may return. | `TorchLean.IR`, `TorchLean.Capture` |
| `Stable` | Programs whose error bound is informative. | `TorchLean.Stable` |
| `UniversalApproximation` | ReLU approximation evaluated in IEEE formats, interval semantics of ReLU networks. | `TorchLean.UniversalApproximation`, `TorchLean.FloatInterval` |
| `VNNLib` | Reading VNN-LIB properties and what they say. | `TorchLean.VNNLib` |
| `Witness` | Witnesses of a run and their check. | `TorchLean.Witness` |

## File names

Beside a topic `X.lean`, `X/Real.lean` has its facts over the reals, `X/FDeriv.lean` its
derivative and `X/Correctness.lean` the proof that the executable definition is the mathematical
one. A module `X.lean` next to a folder `X/` is part of the same topic, and has its public
definitions.

## What to import

No module imports a whole layer. A file imports what it uses.

| To | Import |
|---|---|
| compute with tensors | `TorchLean.Tensor.LinearAlgebra`, `TorchLean.Tensor.Literal` |
| write einops patterns | `TorchLean.Tensor.Einops.Elab.Transform`, `TorchLean.Tensor.Einops.Elab.Einsum` |
| build and train a model | `TorchLean.NN.Data.Dataset`, `TorchLean.NN.Trainer.Constructor`, `TorchLean.NN.Trainer.Train` |
| run a Lean function on the GPU | `TorchLean.CUDA.Kernel.Elab`, `TorchLean.CUDA.Kernel.Launch` |
| verify a trained model | `TorchLean.Verify.Trainer` |
| run a typed program under settings, or explain the plan | `TorchLean.Verify.Run`, `TorchLean.Verify.Run.Explain` |
| register a kernel of an operator | `TorchLean.Verify.Run.Registry` |
| check a recorded run | `TorchLean.Verify.Run.Check` |

## Executables

| Executable | Root |
|---|---|
| `torchlean` | `TorchLeanExamples.RunnerMain` |
| `verify` | `TorchLeanExamples.Verification.Main` |
| `torchlean_check` | `TorchLean.Verify.Check.Main` |
| `nn_tests_suite` | `TorchLeanTest.Main` |
| `gpu_checks` | `TorchLeanTest.GPU.Main` |
| `tree_tests` | `TorchLeanTest.Tree.Main` |
| `native_float32_parity` | `TorchLeanTest.Floats.NativePrimitivesMain` |
| `profiler_alone` | `TorchLeanTest.Profiler.Alone` |
| `torchlean_lint` | `TorchLeanLint` (`scripts/checks`) |

## The word "spec"

- A **spec** (`spec … where`) says what a computation may do and what must hold of every result. It
  is written in SpecLib, whose [`Repos/TorchLean`](https://github.com/lean-dojo/SpecLib/tree/main/Repos/TorchLean)
  has the words for TorchLean's programs. This repository has none: what a spec becomes here is
  `IR.Settings`, and `run`, `#explain` and `checkRecord` take those (`TorchLean/Verify/Run`).
- The **definition** of a layer or model in `Tensor/Layers` and `NN/Models` is the mathematical
  function that runtime code is proved against. Older text calls these definitions the spec layer.
- `NN/IR/Spec.lean` and `NN/IR/Program/Spec.lean` relate a graph to every result its operators
  allow, not only to the one the evaluator returns.
