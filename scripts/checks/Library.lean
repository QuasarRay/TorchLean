/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

import Lean
import TorchLean.CUDA.Kernel.Emit.Source
import TorchLean.CUDA.Kernel.Map
import TorchLean.CUDA.Kernel.Matmul.Spec
import TorchLean.CUDA.LibTorch.Claim
import TorchLean.CUDA.LibTorch.Host
import TorchLean.NN.Attention.Adjoint
import TorchLean.NN.Attention.KVCache
import TorchLean.NN.Attention.PermutationEquivariance
import TorchLean.NN.Autograd.Meaning
import TorchLean.NN.Backend.Graph.Soundness
import TorchLean.NN.Backend.Session
import TorchLean.NN.Builder.EncoderDecoder
import TorchLean.NN.Cost.Rank
import TorchLean.NN.Dual.Rule
import TorchLean.NN.Dual.Special
import TorchLean.NN.FDeriv.MLP
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Flow.Reals
import TorchLean.NN.IR.Order
import TorchLean.NN.IR.Program.Real
import TorchLean.NN.IR.Program.Spec
import TorchLean.NN.IR.ReducePrecision
import TorchLean.NN.IR.Spec.Kernel
import TorchLean.NN.IR.Table.Templates
import TorchLean.NN.IR.TangentEval
import TorchLean.NN.IR.Typed.Tangent
import TorchLean.NN.Layer.Attention.Cache
import TorchLean.NN.Layer.Attention.Correctness
import TorchLean.NN.LearningTheory.DifferentialPrivacy
import TorchLean.NN.Models.LoRA
import TorchLean.NN.Models.MoE
import TorchLean.NN.Models.Autoencoder
import TorchLean.NN.Models.Autoencoder.Sequential
import TorchLean.NN.Models.Classifier
import TorchLean.NN.Models.Diffusion.ForwardProcess.Gaussian
import TorchLean.NN.Models.Diffusion.ImageDDIM.Training
import TorchLean.NN.Models.Diffusion.Samplers
import TorchLean.NN.Models.GAN.Loss
import TorchLean.NN.Models.GAN.Sequential
import TorchLean.NN.Models.GCN
import TorchLean.NN.Models.GCN.Sequential
import TorchLean.NN.Models.Hopfield.Convergence
import TorchLean.NN.Models.Hopfield.Dynamics
import TorchLean.NN.Models.Recurrent.Stack.Correctness
import TorchLean.NN.Models.T5
import TorchLean.NN.Models.Transformer
import TorchLean.NN.Models.VAE.Autograd
import TorchLean.NN.Models.VAE.Elbo
import TorchLean.NN.Models.VQVAE.Loss
import TorchLean.NN.Norm.BatchNorm
import TorchLean.NN.Norm.LayerNorm.Eager
import TorchLean.NN.Norm.RMSNorm
import TorchLean.NN.NormalCDF
import TorchLean.NN.Op.BatchNorm
import TorchLean.NN.Op.Complex
import TorchLean.NN.Op.ComplexRound
import TorchLean.NN.Op.Conv
import TorchLean.NN.Op.Elementwise
import TorchLean.NN.Op.Fourier
import TorchLean.NN.Op.Frexp
import TorchLean.NN.Op.LayerNorm
import TorchLean.NN.Op.Order
import TorchLean.NN.Op.Piecewise
import TorchLean.NN.Op.Pool
import TorchLean.NN.Op.Power
import TorchLean.NN.Op.Reduce
import TorchLean.NN.Op.Rounding
import TorchLean.NN.Op.Scan
import TorchLean.NN.Op.Scatter
import TorchLean.NN.Op.Special
import TorchLean.NN.Optimizer.AdamW
import TorchLean.NN.Optimizer.GD.StrongConvexity
import TorchLean.NN.Optimizer.Muon.Equivariance
import TorchLean.NN.Optimizer.SOAP.Rotation
import TorchLean.NN.Optimizer.TensorOptimizer
import TorchLean.NN.RL.Bandits
import TorchLean.NN.RL.DQN.SoftUpdate
import TorchLean.NN.RL.Environment.Safety
import TorchLean.NN.RL.MDP.Bellman
import TorchLean.NN.RL.PolicyGradient.Real
import TorchLean.NN.RL.Replay.Capacity
import TorchLean.NN.RL.Search.Properties
import TorchLean.NN.RL.Tabular
import TorchLean.NN.RL.ValueLearning.Targets
import TorchLean.NN.Robustness.Empirical
import TorchLean.NN.StateSpace.Causality
import TorchLean.NN.Tactic.Converges
import TorchLean.NN.Tape.Lowering.BackwardDenseGraph
import TorchLean.NN.Text.GPT2BPE.Merge
import TorchLean.NN.TypedGraph.GraphM.Programs
import TorchLean.NN.UniversalApproximation.CompactSet
import TorchLean.NN.UniversalApproximation.Rate
import TorchLean.NN.Widget.Docs
import TorchLean.NN.Widget.RL.PPO
import TorchLean.Tensor.Layout
import TorchLean.Tensor.Movement.AdjacentSwap.Adjoint
import TorchLean.Tensor.ConfiguredBinary.Order
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Einops.Lowering.Expand
import TorchLean.Tensor.Einops.Lowering.Reduce.Mean
import TorchLean.Tensor.Factorization.RealSchur
import TorchLean.Tensor.Factorization.Solve
import TorchLean.Tensor.Layers.Normalization.GroupNorm
import TorchLean.Tensor.Layers.RealFFT.Complex
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Numeric.Frexp
import TorchLean.Tensor.Op.Bitcast
import TorchLean.Tensor.Op.Semantics
import TorchLean.Tensor.Op.Table.Compare
import TorchLean.Tensor.Options.Check
import TorchLean.Tensor.Reduce.Chain
import TorchLean.Tensor.Reduce.FusedDot
import TorchLean.Tensor.Reduce.TreeError
import TorchLean.Tensor.Reduce.WideSum
import TorchLean.Tensor.Reduce.ZeroStart
import TorchLean.Tensor.Rep.Fiber.Product.DualNumber
import TorchLean.Tensor.Rep.Matrix
import TorchLean.Tensor.Sort.Ties
import TorchLean.Tensor.Special.Bessel
import TorchLean.Tensor.Special.Fn
import TorchLean.Tensor.Special.Gamma
import TorchLean.Tensor.Special.GammaCDF
import TorchLean.Tensor.Special.Hurwitz
import TorchLean.Tensor.Special.Zeta
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.Tactic.ReduceOrder
import TorchLean.Tensor.Tactic.Verify.Lowering
import TorchLean.Tensor.Trust
import TorchLean.Verify.CROWN.Activation.Lines
import TorchLean.Verify.Certificate.Robust
import TorchLean.Verify.Floats.IEEE754.Grid
import TorchLean.Verify.Floats.IEEE754.TwoSum
import TorchLean.Verify.Run.Constants
import TorchLean.Verify.Run.Softmax
import TorchLean.Verify.UniversalApproximation.FloatInterval.Semantics
import TorchLean.Verify.Axioms
import TorchLean.Verify.Casing
import TorchLean.Verify.Injectivity
import TorchLean.Verify.CROWN.Conv.Affine
import TorchLean.Verify.CROWN.FlatBox.Refinement
import TorchLean.Verify.CROWN.FlatBox.Validity
import TorchLean.Verify.CROWN.LayerNorm.DerivativeEnclosure
import TorchLean.Verify.CROWN.Op.Alpha
import TorchLean.Verify.CROWN.Op.BackwardRun
import TorchLean.Verify.CROWN.Op.ExecCert
import TorchLean.Verify.Capture.Error
import TorchLean.Verify.Capture.Settings
import TorchLean.Verify.Certificate.CROWNNode
import TorchLean.Verify.Certificate.DecimalJSONFuel
import TorchLean.Verify.Certificate.FiniteArtifact.Semantics
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Activation
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Arithmetic
import TorchLean.Verify.Roundoff.Coverage.Elementwise.MulDivJet
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Rounding
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Selection
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Sigmoid
import TorchLean.Verify.Roundoff.Coverage.Elementwise.Transcendental
import TorchLean.Verify.Roundoff.Coverage.Indexing.Masking
import TorchLean.Verify.Roundoff.Coverage.Indexing.Movement
import TorchLean.Verify.Roundoff.Coverage.Indexing.Reduction
import TorchLean.Verify.Roundoff.Coverage.Indexing.Signal
import TorchLean.Verify.Roundoff.Coverage.Layers.Attention
import TorchLean.Verify.Roundoff.Coverage.Layers.AttentionCallees
import TorchLean.Verify.Roundoff.Coverage.Layers.BatchNorm
import TorchLean.Verify.Roundoff.Coverage.Layers.Comparison
import TorchLean.Verify.Roundoff.Coverage.Layers.Convolution
import TorchLean.Verify.Roundoff.Coverage.Layers.LayerNorm
import TorchLean.Verify.Roundoff.Coverage.Layers.Linear
import TorchLean.Verify.Roundoff.Coverage.Layers.MultiheadAttention
import TorchLean.Verify.Roundoff.Coverage.Layers.Ordering
import TorchLean.Verify.Roundoff.Coverage.Layers.Pooling
import TorchLean.Verify.Roundoff.Coverage.Layers.Random
import TorchLean.Verify.Roundoff.Coverage.Layers.ScaledDotProductAttention
import TorchLean.Verify.Roundoff.Coverage.Layers.ScaledMatmul
import TorchLean.Verify.Roundoff.Coverage.Layers.Softmax
import TorchLean.Verify.Roundoff.Coverage.Layers.Structure
import TorchLean.Verify.Roundoff.Coverage.Losses.CrossEntropy
import TorchLean.Verify.Roundoff.Coverage.Losses.Distillation
import TorchLean.Verify.Roundoff.Coverage.Losses.Likelihood
import TorchLean.Verify.Roundoff.Coverage.Losses.Margin
import TorchLean.Verify.Roundoff.Coverage.Losses.Regression
import TorchLean.Verify.Roundoff.Coverage.Ordering
import TorchLean.Verify.Roundoff.Coverage.Pointwise.Arithmetic
import TorchLean.Verify.Roundoff.Coverage.Pointwise.Comparison
import TorchLean.Verify.Roundoff.Coverage.Pointwise.Rounding
import TorchLean.Verify.Roundoff.Coverage.Pointwise.Selection
import TorchLean.Verify.Roundoff.Coverage.Pointwise.Transcendental
import TorchLean.Verify.Roundoff.Coverage.Structure
import TorchLean.Verify.Roundoff.Coverage.TapeOperations
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Attention
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Embedding
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Loss
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Normalization
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Positional
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Routing
import TorchLean.Verify.Roundoff.Coverage.TensorComposites.Softmax
import TorchLean.Verify.Roundoff.Coverage.TensorOperations.Movement
import TorchLean.Verify.Roundoff.Coverage.TensorOperations.Reduction
import TorchLean.Verify.Roundoff.Coverage.TensorOperations.Window
import TorchLean.Verify.Roundoff.Coverage.Training
import TorchLean.Verify.Dispatch
import TorchLean.Verify.Floats.IEEE754.BlockedDot
import TorchLean.Verify.Floats.IEEE754.Mixed
import TorchLean.Verify.Floats.IEEE754.Native
import TorchLean.Verify.Floats.IEEE754.Order
import TorchLean.Verify.Floats.IEEE754.WideSum
import TorchLean.Verify.LibTorch.Adam
import TorchLean.Verify.Lyapunov
import TorchLean.Verify.Monotonicity.JSON
import TorchLean.Verify.NumericalCertificate.NumericalPolicy
import TorchLean.Verify.ODE
import TorchLean.Verify.Reading.Derive
import TorchLean.Verify.Reveal.Bound
import TorchLean.Verify.Reveal.Command
import TorchLean.NN.Robustness.LipschitzCertified
import TorchLean.NN.Robustness.MLP
import TorchLean.Verify.Roundoff.Graph.Eager
import TorchLean.Verify.Roundoff.OnlineSoftmax.Binary32
import TorchLean.Verify.Roundoff.OnlineSoftmax.FDeriv
import TorchLean.Verify.Roundoff.RL.Checked
import TorchLean.Verify.Roundoff.RL.Intervals
import TorchLean.Verify.Roundoff.RL.PPORatio
import TorchLean.Verify.Roundoff.RL.Rollout
import TorchLean.Verify.Roundoff.RoundSigned
import TorchLean.Verify.Roundoff.Analysis.CrossEntropy
import TorchLean.Verify.Roundoff.Analysis.CustomOp
import TorchLean.Verify.Roundoff.Analysis.MulDiv
import TorchLean.Verify.Roundoff.Analysis.OnlineSoftmax
import TorchLean.Verify.Roundoff.Analysis.Operators
import TorchLean.Verify.Roundoff.Analysis.SoftmaxReplay.Binary32
import TorchLean.Verify.Roundoff.TransformerBlock.Ops
import TorchLean.Verify.Stable.Certificate
import TorchLean.Verify.Stable.Criterion
import TorchLean.Verify.Stable.Once
import TorchLean.Verify.UniversalApproximation.Binary
import TorchLean.Verify.UniversalApproximation.BinaryMLP.Error
import TorchLean.Verify.Witness
import TorchLeanExamples.BugZoo.AttentionMask
import TorchLeanExamples.BugZoo.AutogradDomain
import TorchLeanExamples.BugZoo.Broadcasting
import TorchLeanExamples.BugZoo.ConstantSlice
import TorchLeanExamples.BugZoo.IgnoredLabel
import TorchLeanExamples.BugZoo.KVCache
import TorchLeanExamples.BugZoo.LayerNormAxis
import TorchLeanExamples.BugZoo.RoPEPosition
import TorchLeanExamples.BugZoo.StableLoss
import TorchLeanExamples.BugZoo.Tokenizer
import TorchLeanExamples.DeepDives.Floats.GraphNumericalCertificate
import TorchLeanExamples.DeepDives.Floats.LibraryBugs
import TorchLeanExamples.DeepDives.Floats.LossBugs.FocalPower
import TorchLeanExamples.DeepDives.Floats.ProbBugs.SurvivalComplement
import TorchLeanExamples.DeepDives.Floats.RoundingBugs.SoftmaxSign
import TorchLeanExamples.DeepDives.Muon
import TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
import TorchLeanExamples.DeepDives.TensorOperations
import TorchLeanExamples.DeepDives.WidgetGallery
import TorchLeanExamples.Models.Classical.KNN
import TorchLeanExamples.Models.RL.GymnasiumRollout
import TorchLeanExamples.Models.RL.PPOGridWorld.View
import TorchLeanExamples.Models.Sequence.GPT2BlockBound
import TorchLeanExamples.Quickstart
import TorchLeanExamples.Quickstart.TypedTraining
import TorchLeanExamples.Reveal.Sum
import TorchLeanExamples.Runner
import TorchLeanExamples.Transcendentals
import TorchLeanExamples.Verification.CLI
import TorchLeanExamples.Verification.Instances.CrossEntropy
import TorchLeanExamples.Verification.Instances.Operators
import TorchLeanExamples.Verification.RobustMLP
import TorchLeanExamples.Zoo.CausalTransformer.Decode
import TorchLeanExamples.Zoo.DeepONet
import TorchLeanExamples.Zoo.Diffusion.Loss
import TorchLeanExamples.Zoo.GMM
import TorchLeanExamples.Zoo.HMM
import TorchLeanExamples.Zoo.KNN
import TorchLeanExamples.Zoo.LogisticRegression
import TorchLeanExamples.Zoo.NaiveBayes
import TorchLeanExamples.Zoo.PCA
import TorchLeanExamples.Zoo.RandomForest
import TorchLeanExamples.Zoo.SVM
import TorchLeanExamples.Zoo.Transformer.Decode
import TorchLeanExamples.Zoo.UNet
import TorchLeanTest.GPU.Checks
import TorchLeanTest.Suite
import TorchLeanTest.Tree.Suite

/-!
# Checks on the built libraries

`scripts/lake.sh lint` builds the libraries and then runs this file with `lean`. Its imports reach
every module under `TorchLean/`, `TorchLeanExamples/` and `TorchLeanTest/` but the roots of the
executables, and `scripts/checks/dependency_audit.py` fails when they miss one.
It reaches the test modules through `TorchLeanTest.Suite`, the suite of the test executable,
`TorchLeanTest.Tree.Suite`, the device checks of `tree_tests`, and `TorchLeanTest.GPU.Checks`, the
checks of `gpu_checks`, which together import each of them. A module does not import the private
theorems of the modules it reads, nor the bodies of their definitions that are not exposed, so this
file is not a module.

## The environment linters

The environment linters of Batteries and Mathlib (`#lint`) run over every declaration of the modules
under `TorchLean/` and of the models under `TorchLeanExamples/Zoo/`: missing docstrings, simp lemmas
whose left-hand side simp rewrites first, unused arguments and `have`s, instances that never apply,
and the rest of the default set but `structureInType`, which in Lean 4.37 fails on a structure with
private fields: it looks up their projections by public names. A deliberate exception carries
`nolint` with its reason.

## The trust check

It reads every declaration of the modules under `TorchLean/`, `TorchLeanExamples/` and
`TorchLeanTest/` with `@[extern]` or `@[implemented_by]`, whose compiled code Lean does not check,
but those that Lean makes itself (the `ctorIdx` of each inductive type), and fails when one has no
`@[trusted]` (`TorchLean/Tensor/Trust.lean`), when a declaration has `@[trusted]` but neither, when
the Lean function an entry names does not resolve to one declaration, in the namespace and open
declarations recorded with it, and at an `unsafe` term, whose auxiliary definitions no attribute
describes. From these entries it generates the part "native declarations" of
`docs/TRUST_BOUNDARIES.md`: each reason's sentence, then each declaration of that
reason with its C symbol or implementation, the function it is trusted to compute and its claim of
`TorchLean/CUDA/LibTorch/Claim.lean`, if it has one. It also generates the part "operator entries":
for every constructor of `TorchLean.Op`, applied to free variables, the StableHLO form that
`Op.stablehlo` reduces to and whether `LibTorch.OpKernel.ofOp` and `LibTorch.OpKernel.generated`
reduce to an entry, each at every case of the attributes the reduction is stuck on that are values
of a nonrecursive inductive type, taken through their constructors (`TrustCheck.cases`); one stuck
on a number, a list or a shape is listed as depending on it. The check fails when a part of the
file is not what it generates, and with `TORCHLEAN_WRITE_TRUST=1` in the environment it writes the
parts instead.

## The roundoff baseline

`scripts/checks/roundoff_outcomes.tsv` records the outcome of every route that `#roundoff_coverage`
analyzed in an imported module: the operator, the route, the scalar, the mode and the outcomes. The
check fails when the analyses give other lines, and names the proved results that are lost, the
other changed outcomes and the new analyses. With `TORCHLEAN_WRITE_ROUNDOFF=1` it writes the file
instead, which a commit that changes outcomes includes.

## The axiom check

`TorchLean.Axioms.check` runs `Lean.collectAxioms`, the function behind `#print axioms`, on every
theorem of the imported modules under those directories, including private theorems and the ones
Lean generates, such as equation lemmas and the auxiliary theorems of a definition's proofs. It
fails unless each depends on at most `propext`, `Classical.choice` and `Quot.sound`. The Rust
bridge runs the same check on its own libraries (`languages/rust/scripts/Axioms.lean`).

## The statement dump

With `TORCHLEAN_STATEMENTS=FILE` in the environment, the file also writes the public declarations of
the modules under those directories to `FILE`, one line each, and `scripts/checks/statements.py`
compares the dumps of two trees: no declaration of the first may be missing from the second or have
another kind or type, unless a rename or an accepted change says so. A line has five fields
separated by tabs: the name, the kind, the module, the origin and the type. The type is printed with
full names, without notation, field notation or coercion arrows, with every implicit argument and
universe explicit, each instance argument of an application as `_` and each proof inside it as `⋯`,
so a statement keeps its text when the instances or proofs inside it change. A type with more than
`StatementDump.printedNodes` nodes to print, as many theorems that `#roundoff_coverage` generates
have, is written as `#digest:` and a 64-bit digest of its expression, instances and proofs
included.

The dump lists a declaration unless it is private, a recursor, or one that Lean generates from
another (Lean's test `isAutoDeclOrPrivate_Internal`: matchers, auxiliary proofs, injectivity
theorems, `casesOn` and the like) without a declaration range of its own. A name that Lean reserves
and adds when a proof first asks for it, such as the equation lemma `f.eq_1`, is listed once when
`f` is, with the module of `f` and the origin `reserved`. The origin of a theorem with a declaration
range whose statement is that of an earlier one up to the names of bound variables, or of a
definition with a declaration range whose type and value are those of an earlier one, is `=` and the
earlier declaration's name; both comparisons read the matchers and auxiliary proofs that Lean made
for a declaration as what they stand for, and a definition whose value is a literal, a named
constant such as a batch size, is compared with none. Every other origin is `-`.
`statements.py --duplicates` counts these copies (DUPTHM and DUPDEF).

## The casing check

`TorchLean.Casing.check` reads every inductive type of the modules under those directories whose
type ends in `Prop`, with any parameters and indices, structures and classes of `Prop` included.
Its constructors are proofs, named in snake_case as `Or.inl` and `Relation.ReflTransGen.tail` are,
so the check fails on each constructor whose name after the inductive's has an uppercase letter,
and gives its snake_case form.

## The injectivity names check

`TorchLean.Injectivity.check` reads every theorem of the modules under those directories whose
name's conclusion ends in `inj` or `injective`. As in Mathlib's naming conventions, one that ends in
`inj`, as `toInteger_inj`, states an iff, and one that ends in `injective` states
`Function.Injective` (or another predicate named `Injective` or `Injective2`, or an iff whose left
side is one), unless another word of the name or its namespace gives the head of its conclusion,
as `Set.injOn_iff_injective` and `Fintype.not_injective_of_card_lt` do; an equation, as written or
behind a reducible definition, is never right. So the check fails on each that concludes otherwise,
and says which name its conclusion takes. A one-way fact `f a = f b → a = b` is stated as
`Function.Injective f` where it can be, and is otherwise named after its conclusion and hypotheses,
as `eq_of_toUInt64_eq`.

## The dispatch check

`TorchLean.Dispatch.check` reads every implementation table under `TorchLean/`
(`TorchLean.Backend.Implementation`: the reference table, LibTorch's table and the generated one)
and the definitions their values reach. It fails on each alternative of a match there whose result
depends on the operator, as a kernel typed by its ports does, that binds an order site
(`Tensor.ReduceOrder`) or a schedule site (`Softmax.Schedule`) of an operator (`TorchLean.Op`) and
never reads it, which would pick the kernel of one order for every order. The build that the lint
needs refuses the other way to pick one, a pattern that leaves an order out, with
`linter.patternDefaults` (below), in every module that imports the operator table.

## The pattern check

`linter.patternDefaults` (`TorchLean.Tensor.Patterns`) makes a constructor pattern written with a
leading dot that leaves out a field with a default an error, in every file that loads its module,
whether the pattern was written by hand, by a macro or by an elaborator: Lean fills such a field in
with its default, so `| .linear => ...` matches the left fold only. The build that the lint needs
runs it in TorchLean's modules. `TorchLean.Patterns.check` reads every constructor of the modules
under `TorchLean/` and `TorchLeanExamples/`, the libraries whose types other code names, and fails
on each that has an explicit field with a default and is declared in a module that does not pass
the linter's module on to its importers (a public import of it, directly or through public
imports), since a file that matches on it would not run the linter. A test of `TorchLeanTest`
declares two such constructors, one in a module without the linter and one in a module that
imports it without `public`, to show that the check fails on both.

## The coverage check

It reads the declarations of the modules under `TorchLean/`, the libraries other than the examples
and the tests, and the routes that `#roundoff_coverage` analyzed in any imported module. It fails
unless every public operator specification (`TorchLean.VJPOp`) among those declarations and every
public function among them that records a node on a CPU tape and returns the node's id or the ids of
its outputs is registered with `#roundoff_coverage`, every constructor of `TorchLean.Op` at which
`TorchLean.Op.isRuleAdmissible` does not reduce to `false` has an equation lemma among them named
after `TorchLean.Op.rule?` and the constructor, as `TorchLean.Op.rule?_relu`, whose statement after
its binders, each a variable of the constructor's attributes, the scalar or an instance from which
synthesis builds the rule's instances, of the class of one of them or of a capability that
`TorchLean.Op.Capabilities` holds, equates the rule at that constructor and at the instances that
synthesis finds with a value of `Option` built by `some` or `none` in which that rule does not
occur, and a route analyzed for the configured scalar when at some case of its attributes one of its
ports holds the model's scalar (`TorchLean.Port.Kind.isScalar`) and its rules there do not say that
they compute on no numbers (`TorchLean.Op.Rule.numerical`), as those of `Op.bitcast` do, and every
`op_cert` certificate of the imported modules speaks about a route of its operator: an analyzed
route, the gradient of one of its value inputs or its tangent, or for a `forward` certificate, which
`op_cert` checked to be an equation whose left side applies the operator, its forward map. Every
`derivative` certificate must have passed the check of `op_cert` against `TorchLean.DerivCert`, the
operator's forward and pullback at a point. The gradient of every value input of a constructor with
a rule must also have such a certificate under `TorchLean/` in all the value inputs of the
constructor together that leaves each of its arguments a distinct variable, an element at the scalar
and a proof the constructor takes excepted, unless its rules say that their backward is a surrogate
(`TorchLean.Op.Rule.surrogate`), as that of `Op.straightThrough`. The check reads a flag at every
rule that `TorchLean.Op.rule?` can give at a scalar and capabilities that are variables, through
each case of the matches its arm is stuck on (`ruleFlags`), and a rule whose flag it cannot read
keeps the obligation. A role attribute, an explicit argument that the input ports read and that
`#roundoff_coverage` takes through its constructors (as the exponent of `Op.pow`, frozen or live),
is sampled at each constructor, and a certificate that fixes it there covers those samples alone. An
operator whose rule has an alias rule, for two inputs that are one node (a route `alias backward`),
must have a `prepared` certificate under `TorchLean/` that states its pullback over `ℝ` as
`TorchLean.Op.maximum_alias_pullback` does, under no premise and with no variable but the
attributes, the inputs and the cotangent of that pullback: at inputs that are distinct variables but
one variable at its two positions, with every input flagged and a cotangent of variables, it sends
the sum of the two contributions of the backward there to the first position and nothing to the
second, the pullback of the diagonal map. The structure `TorchLean.Op.AliasRule` ties its pullback
to no backward, since at a rounded scalar the one contribution it sends is not the rounded sum of
the two the backward sends. A constructor whose input ports are mapped from a list attribute is read
at each length `TorchLean.Roundoff.attributeChoices` takes, as `Op.special` at the one, two and
three orders its family fixes and `Op.cat` at the sample of two sizes, and one whose input ports
depend on a `Nat` attribute in a way that does not reduce to a list is read at the two least values
its premises admit (`tableConstructor.natSamples`), as `Op.mulDivJet` at the orders `2` and `3`. At
an attribute of an inductive family with indices that is not a proof, as the special function of
`Op.special`, the check takes each member of the family the attribute's type admits and finds the
certificates that claim nothing there, as one of their premises is `False` after its binders. Such a
premise still holds where the types of its binders are empty, so those certificates state only that
case, as a tensor without entries. Some certificate must claim something at each member, and those
of each gradient at some member. The message counts the `derivative` certificates under
`TorchLean/`, those of them without domain premises, and the gradients. A lowering of a whole graph
to a tape returns the tape and the values of the graph's nodes, not node ids, and needs no
registration. The routes that record one generated theorem must describe it alike (status,
reference, budget, premises, caveats, primitive theorems, use of IEEE, assumed contracts and arms),
and no two generated theorems may have one statement. Its message counts the outcomes for the
configured scalar.

An `enclosure` certificate, of the form that `op_cert` checks (`TorchLean.Tensor.Op.Cert`), speaks
about the range transfer of the graph numerical certificate. At a sample of each constructor for
each constructor of its attributes, such as the reduction of a pooling, the check reduces
`NumericalCertificate.rangeTransfer?` and the `source` field of its entry at a node of the operator,
and fails when they do not reduce or when an operator with an `enclosure` certificate has no
transfer that derives the node's range from its parents. Its message counts the operators whose
transfer derives a range, those of them with an `enclosure` certificate, and names the others.

## The options check

`TorchLean.Options.check` (`TorchLean.Tensor.Options.Check`) checks the user-facing files against
the option tables that `plain_options` declares and the words of `TorchLean.Tensor.Options.Words`,
in the namespace `TorchLean.Options.Words` that configuration code (the examples, guide pages and
tests that open it, and the Lean blocks of the Markdown files) opens: the examples through their
`.ilean` files, the guide pages whole, the code of the Markdown files, the comments of the libraries
and the Python sources, and the tests' opens and, through their `.ilean` files, their proofs. It
reads the opens, blocks and proofs of Lean code with Lean's parser, each open as Lean's `open`
elaborates it. It fails on a value written with a leading dot, or with its type's name where it has
a word or holds one of FloatLib's formats, on a format given by another name than FloatLib's, on an
option type's namespace opened in a user-facing Lean file or in the configuration code of a test or
of the Markdown, on a library module that opens the words namespace, on a declaration in it, on a
word, a format or an option type's value given a second name by an `export`, or a word or a format
by an open's `renaming`, on a proof (a theorem, a lemma or an example) of an example module, a test
or a Lean block of a Markdown file that uses a word, on an open of configuration code that names no
namespace the lint knows, on an ambiguous word, a word for a format and a value name that could be a
word but is none, and on a type of a setting with a default that has no table and is not listed
below as data. The guide's pages
open Verso's namespaces, which the lint does not import, so their opens of those are left to the
guide's generator, which checks the pages with their imports (`TorchLean.Options.checkPages`). With
`TORCHLEAN_OPTIONS_TABLE` set to a path, it writes the table of spellings there: type, value and
spelling, one row per value. -/

open Lean Meta Elab Command

/-- The roots of the libraries whose modules the trust check, the axiom check and the statement dump
read. -/
def libraryRoots : List Name := [`TorchLean, `TorchLeanExamples, `TorchLeanTest]

namespace TrustCheck

open TorchLean.Trust

/-- The trust ledger, whose generated parts the check compares. -/
def ledger : System.FilePath := "docs/TRUST_BOUNDARIES.md"

/-- The line that opens the generated part `part` of the ledger. -/
def opening (part : String) : String :=
  s!"<!-- Generated: {part}. scripts/checks/Library.lean writes it \
    (TORCHLEAN_WRITE_TRUST=1 scripts/lake.sh lint). -->"

/-- The line that closes the generated part `part` of the ledger. -/
def closing (part : String) : String := s!"<!-- End of the generated {part}. -->"

/-- The lines of `text` between the lines `opening part` and `closing part`, and the lines before
and after them, or none when `text` does not have both once and in that order. -/
def split? (text part : String) : Option (List String × List String × List String) := do
  let lines := text.splitOn "\n"
  let i ← lines.idxOf? (opening part)
  let j ← lines.idxOf? (closing part)
  guard (i < j && lines.count (opening part) == 1 && lines.count (closing part) == 1)
  return (lines.take (i + 1), (lines.drop (i + 1)).take (j - i - 1), lines.drop j)

/-- `words` as lines of at most `width` columns, the first starting with `first` and the others with
`rest`; a word longer than a line has a line of its own. -/
def wrap (first rest : String) (words : List String) (width : Nat := 100) : List String :=
  let (lines, last) := words.foldl (init := (([] : List String), first)) fun (lines, line) word =>
    if line == first || line == rest then (lines, line ++ word)
    else if line.length + 1 + word.length ≤ width then (lines, line ++ " " ++ word)
    else (lines ++ [line], rest ++ word)
  lines ++ [last]

/-- The words of `text`, separated by spaces and line breaks. -/
def words (text : String) : List String :=
  (text.replace "\n" " ").splitOn " " |>.filter (· ≠ "")

/-- A paragraph of `text`, wrapped at 100 columns. -/
def paragraph (text : String) : List String :=
  wrap "" "" (words text)

/-- A bullet of `text`, wrapped at 100 columns with its later lines indented. -/
def bullet (text : String) : List String :=
  wrap "- " "  " (words text)

/-- `name` as its users write it, without the private prefix. -/
def shown (name : Name) : String :=
  s!"`{privateToUserName name}`" ++ if isPrivateName name then " (private)" else ""

/-! ## Native declarations -/

/-- A declaration of the libraries whose compiled code Lean does not check. -/
structure Native where
  /-- The declaration. -/
  name : Name
  /-- Its module. -/
  module : Name
  /-- The line it starts on. -/
  line : Nat
  /-- The C symbol or inline C expression of its `@[extern]`, or the definition of its
  `@[implemented_by]`. -/
  code : String
  /-- Whether it has a body of its own, which proofs see: not an `opaque`. -/
  hasBody : Bool
  /-- Its `@[trusted]` entry. -/
  entry? : Option Entry

/-- Whether Lean made `name` while elaborating another declaration: the `ctorIdx` of an inductive
type, private ones included, whose `@[implemented_by]` Lean writes itself, or a name that
`isAutoDeclOrPrivate_Internal` takes without its private prefix, as the auxiliary definitions of an
`unsafe` term. -/
def generated (name : Name) : CoreM Bool := do
  if let .str parent "ctorIdx" := name then
    if let some (.inductInfo _) := (← getEnv).find? parent then return true
  isAutoDeclOrPrivate_Internal (privateToUserName name)

/-- Whether `name` is an auxiliary definition of an `unsafe` term, whose compiled code is the
term's unchecked one. -/
def unsafeAuxiliary (name : Name) : Bool :=
  match privateToUserName name with
  | .str _ last => last.startsWith "unsafe_"
  | _ => false

/-- The declarations of the modules under `roots` with `@[extern]` or `@[implemented_by]` that
Lean did not make itself (`generated`), by module and line; those with `@[trusted]` but neither;
and the auxiliary definitions of `unsafe` terms among them. -/
def natives (roots : List Name) : CoreM (Array Native × Array Name × Array Name) := do
  let env ← getEnv
  let mut found := #[]
  let mut stray := #[]
  let mut unsafes := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    unless roots.any (·.isPrefixOf module) do continue
    for name in data.constNames do
      let entry? := trustedAttr.getParam? env name
      let code? := if isExtern env name then
          some <| match (getExternAttrData? env name).bind (getExternEntryFor · `c) with
            | some (.inline _ pattern) => s!"the C expression `{pattern}`"
            | _ => s!"`{(getExternNameFor env `c name).getD (toString name)}`"
        else (Compiler.implementedByAttr.getParam? env name).map fun f =>
          s!"implemented by `{privateToUserName f}`"
      let some code := code? |
        if entry?.isSome then stray := stray.push name
        continue
      if ← generated name then
        if unsafeAuxiliary name then unsafes := unsafes.push name
        continue
      let line := ((← findDeclarationRanges? name).map (·.range.pos.line)).getD 0
      let hasBody := match env.find? name with
        | some (.opaqueInfo _) | some (.axiomInfo _) => false
        | _ => true
      found := found.push { name, module, line, code, hasBody, entry? }
  let before (a b : Native) : Bool :=
    a.module.toString < b.module.toString || (a.module == b.module && a.line < b.line)
  return (found.qsort before, stray, unsafes)

/-- The ledger's line of a native declaration whose entry resolves to `function?`: the
declaration, its code and what that code is trusted to compute, and the claim `N.Claim.f` of a
declaration `N.f` where one is declared. -/
def Native.text (env : Environment) (n : Native) (function? : Option Name) : List String :=
  let computes := match function?, n.hasBody with
    | some f, _ => s!"`{privateToUserName f}`"
    | none, true => "its own body"
    | none, false => "no Lean model"
  let user := privateToUserName n.name
  let claim := match user with
    | .str space last => if env.contains (space ++ `Claim ++ Name.mkSimple last) then
        s!"; claim `{space ++ `Claim ++ Name.mkSimple last}`" else ""
    | _ => ""
  bullet s!"{shown n.name}, {n.code}: {computes}{claim}"

/-- The generated part "native declarations" of the ledger from `natives`, each with the function
its entry resolves to: a count, then each reason of `Reason.all` with its sentence and its
declarations. -/
def nativeSection (env : Environment) (natives : Array (Native × Entry × Option Name)) :
    MetaM (List String) := do
  let externs := (natives.filter fun (n, _) => !n.code.startsWith "implemented by").size
  let how := if externs == natives.size then "every one calling C (`@[extern]`)" else
    s!"{externs} calling C (`@[extern]`) and {natives.size - externs} another \
      definition (`@[implemented_by]`)"
  let mut lines := paragraph s!"{natives.size} declarations of the libraries compile to code that \
    Lean does not check, {how}. Each says with \
    `@[trusted]` (`TorchLean/Tensor/Trust.lean`) why that code is trusted, and the Lean function \
    it is trusted to compute: a function named, its own body, or no Lean model for an `opaque`. \
    A claim is the trusted premise of `TorchLean/CUDA/LibTorch/Claim.lean` about the declaration."
  for reason in Reason.all do
    let members := natives.filter fun (_, entry, _) => entry.reason == reason
    if members.isEmpty then continue
    let constructor := ``TorchLean.Trust.Reason ++ reason.name
    let sentence := ((← findDocString? env constructor).getD "").trimAscii.toString
    lines := lines ++ ["", s!"### `{reason.name}` ({members.size})", ""] ++ paragraph sentence ++
      [""] ++ members.toList.flatMap fun (n, _, f) => n.text env f
  return lines

/-! ## Operator entries -/

/-- Whether values of `type` are taken through their constructors one at a time: a nonrecursive
inductive type without indices with at least two constructors, such as `Bool` or the rounding of
a division, which is not a proposition. -/
def splittable? (type : Expr) : MetaM (Option (List Name)) := do
  if ← isProp type then return none
  let .const name _ := (← whnf type).getAppFn | return none
  let some (.inductInfo info) := (← getEnv).find? name | return none
  if info.isRec || info.numIndices != 0 || info.ctors.length < 2 then return none
  return some info.ctors

/-- `e` with its head constant unfolded: a definition, a match (whose matcher `unfoldDefinition?`
leaves alone) or a `casesOn`, applied to the arguments of `e`. -/
def unfoldHead? (e : Expr) : MetaM (Option Expr) := do
  if let some e ← unfoldDefinition? e then return some e
  let .const name levels := e.getAppFn | return none
  let some info := (← getEnv).find? name | return none
  unless info.hasValue do return none
  return some ((← instantiateValueLevelParams info levels).beta e.getAppArgs)

/-- The free variable that `e`, in weak head normal form, is stuck on, at most `fuel` steps deep:
a discriminant of a match or the major premise of a recursor that is one or is stuck itself, or
else the one that the unfolded head is stuck on, so that a match on an attribute of a constructor
is found through the `casesOn` of the constructor. -/
partial def stuckOn? (e : Expr) : Nat → MetaM (Option Expr)
  | 0 => pure none
  | fuel + 1 => do
    if e.isFVar then return some e
    if let .proj _ _ s := e then return ← stuckOn? (← whnf s) fuel
    if let some app ← matchMatcherApp? e then
      for discriminant in app.discrs do
        if let some x ← stuckOn? (← whnf discriminant) fuel then return some x
    if let .const name _ := e.getAppFn then
      if let some (.recInfo info) := (← getEnv).find? name then
        if let some major := e.getAppArgs[info.getMajorIdx]? then
          return ← stuckOn? (← whnf major) fuel
    let some e ← unfoldHead? e | return none
    stuckOn? (← whnfCore e) fuel

/-- The answers of a reduction at the cases of the attributes it is stuck on: an answer, `none`
where it is stuck on an attribute that is not taken through its constructors (a number, a list or
a shape), or the constructors of the attribute it is stuck on, each with the answers there. -/
inductive Answers (α : Type) where
  /-- One answer for every value of the attributes left. -/
  | leaf (answer : Option α)
  /-- The answers at each constructor of the attribute named `name`. -/
  | split (name : String) (branches : Array (String × Answers α))
  deriving Inhabited

/-- The answers of `answer` at the operator `op`, a constructor applied to free variables, at each
case of the attributes it is stuck on that `splittable?` takes through their constructors, with a
split where all the answers below are one answer replaced by it. -/
partial def cases {α : Type} [BEq α] (answer : Expr → MetaM (Option α ⊕ Expr)) (op : Expr)
    (fuel : Nat) : MetaM (Answers α) := do
  match ← answer op with
  | .inl a => return .leaf a
  | .inr stuck =>
    let some x ← stuckOn? stuck 24 | return .leaf none
    let type ← whnf (← inferType x)
    let some constructors ← splittable? type | return .leaf none
    if fuel = 0 then return .leaf none
    let name := (← x.fvarId!.getUserName).eraseMacroScopes
    let mut branches : Array (String × Answers α) := #[]
    for constructor in constructors do
      let some (.ctorInfo info) := (← getEnv).find? constructor | continue
      let head := mkAppN (.const constructor type.getAppFn.constLevels!)
        (type.getAppArgs.extract 0 info.numParams)
      let below ← forallTelescope (← inferType head) fun fields _ =>
        cases answer (op.replaceFVar x (mkAppN head fields)) (fuel - 1)
      branches := branches.push (constructor.getString!, below)
    let leafOf (answers : Answers α) : Option (Option α) := match answers with
      | .leaf a => some a
      | .split .. => none
    if let some (some first) := branches[0]?.map (leafOf ·.2) then
      if branches.all (leafOf ·.2 == some first) then return .leaf first
    return .split name.toString branches

/-- `cases` with a heartbeat budget of its own, and none where it throws, as when the reduction
runs out of heartbeats: the operator is then listed as not reduced. -/
def casesOrNone {α : Type} [BEq α] (answer : Expr → MetaM (Option α ⊕ Expr)) (op : Expr) :
    MetaM (Option (Answers α)) :=
  tryCatchRuntimeEx (some <$> (withCurrHeartbeats <| withoutModifyingState <| cases answer op 6))
    fun _ => pure none

/-- The text of answers: an answer, `at some values`, or for a split the constructors with one
text below together, as `` `policy := unclamped`: `stablehlo.sqrt`; `policy := clampNegative`:
refused ``, with a split below in parentheses. -/
partial def Answers.render {α : Type} (render : α → String) : Answers α → String
  | .leaf a => (a.map render).getD "at some values"
  | .split name branches =>
    let texts := branches.map fun (constructor, below) => (constructor, match below with
      | .leaf _ => below.render render
      | .split .. => s!"({below.render render})")
    let distinct := texts.foldl (fun all (_, text) => if all.contains text then all else
      all.push text) #[]
    "; ".intercalate <| distinct.toList.map fun text =>
      let shown := (texts.filter (·.2 == text)).toList.map fun (c, _) => s!"`{name} := {c}`"
      s!"{" or ".intercalate shown}: {text}"

/-- How `Op.stablehlo` writes an operator: `stablehlo.<name>` for one operation, `composite` for a
composite, `refused` (with the reason where it is a literal), or the term it is stuck on. -/
def stablehloForm (op : Expr) : MetaM (Option String ⊕ Expr) := do
  let settings ← mkFreshExprMVar (mkConst ``TorchLean.IR.StableHLO.Settings)
  let e ← mkAppM ``TorchLean.Op.stablehlo #[op, settings]
  let some e ← unfoldDefinition? e | return .inl none
  let e ← whnfCore e
  let literal (x : Expr) : Option String := match x with
    | .lit (.strVal s) => some s
    | _ => none
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.op then
    return .inl ((literal e.getAppArgs[0]!).map (s!"`{·}`"))
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.compare then
    return .inl ((literal e.getAppArgs[0]!).map (s!"`stablehlo.compare` {·}"))
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.single then return .inl (some "composite")
  let e ← whnf e
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.plain then return .inl (some "one operation")
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.composite then return .inl (some "composite")
  if e.isAppOf ``TorchLean.IR.StableHLO.Form.refused then
    return .inl <| some <| match literal (← instantiateMVars e.getAppArgs[0]!) with
      | some reason => s!"refused: {reason}"
      | none => "refused"
  return .inr e

/-- Whether the CUDA table `table`, a function from an operator to `Option` of an entry, has an
entry for `op`, or the term it is stuck on. -/
def hasEntry (table : Name) (op : Expr) : MetaM (Option Bool ⊕ Expr) := do
  let e ← whnf (← mkAppM table #[op])
  if e.isAppOf ``Option.some then return .inl (some true)
  if e.isAppOf ``Option.none then return .inl (some false)
  return .inr e

/-- The generated part "operator entries" of the ledger: for every constructor of `TorchLean.Op`,
its StableHLO form and whether the CUDA tables of LibTorch and of generated kernels have an entry,
each at every case of the attributes the answer depends on. -/
def operatorSection : MetaM (List String) := do
  let tables := [``TorchLean.LibTorch.OpKernel.ofOp, ``TorchLean.LibTorch.OpKernel.generated]
  for name in ``TorchLean.Op.stablehlo :: tables do
    unless (← getEnv).contains name do
      throwError "the trust check: {name} is not declared, so the operator entries cannot be read"
  let some (.inductInfo table) := (← getEnv).find? ``TorchLean.Op |
    throwError "the trust check: no operator table"
  let mut forms : Std.HashMap String (Array String) := {}
  let mut formOrder : Array String := #[]
  let mut varied : Array String := #[]
  let mut entries : Array (Array String) := #[#[], #[], #[]]
  let mut entryCases : Array String := #[]
  let entry (b : Bool) : String := if b then "an entry" else "none"
  for constructor in table.ctors do
    let tag := s!"`{constructor.getString!}`"
    let head ← mkConstWithFreshMVarLevels constructor
    let (form, answers) ← forallTelescope (← inferType head) fun attributes _ => do
      let op := mkAppN head attributes
      return (← casesOrNone stablehloForm op,
        ← tables.mapM fun table => casesOrNone (hasEntry table) op)
    match form with
    | some (.leaf (some form)) =>
      let key := if form.startsWith "`" then "one operation" else form
      let shown := if form.startsWith "`" then s!"{tag} ({form})" else tag
      unless forms.contains key do formOrder := formOrder.push key
      forms := forms.insert key ((forms.getD key #[]).push shown)
    | some answers => varied := varied.push s!"{tag}: {answers.render id}"
    | none => varied := varied.push s!"{tag}: not reduced by the check"
    match answers with
    | [some (.leaf (some true)), _] => entries := entries.modify 0 (·.push tag)
    | [some (.leaf (some false)), some (.leaf (some true))] =>
      entries := entries.modify 1 (·.push tag)
    | [some (.leaf (some false)), some (.leaf (some false))] =>
      entries := entries.modify 2 (·.push tag)
    | [libtorch, generated] =>
      let part (label : String) : Option (Answers Bool) → String
        | some answers => s!"{label} {answers.render entry}"
        | none => s!"{label} not reduced by the check"
      entryCases := entryCases.push
        s!"{tag}: {part "LibTorch" libtorch}; {part "generated" generated}"
    | _ => pure ()
  let list (words : Array String) := wrap "" "" (", ".intercalate words.toList |>.splitOn " ")
  let mut lines := paragraph s!"The {table.ctors.length} constructors of `TorchLean.Op`, by \
    their StableHLO form (`Op.stablehlo`: one operation of the StableHLO specification, a \
    composite `torchlean.<tag>` holding the step, or refused with the reason given) and by their \
    CUDA entries (LibTorch's, `LibTorch.OpKernel.ofOp`, and the generated one, \
    `LibTorch.OpKernel.generated`). An operator whose answer depends on its attributes is listed \
    with each case; \"at some values\" marks one that depends on a number, a list or a shape."
  lines := lines ++ ["", "### StableHLO forms"]
  let heading (key : String) : String :=
    if key == "one operation" then "One operation of the specification:"
    else if key == "composite" then "A composite `torchlean.<tag>`:"
    else if key == "refused" then "Refused:"
    else s!"Refused, as {(key.drop 9).toString}:"
  for key in formOrder do
    lines := lines ++ [""] ++ paragraph (heading key) ++ list (forms.getD key #[])
  unless varied.isEmpty do
    lines := lines ++ ["", "Depending on the attributes:", ""] ++ varied.toList.flatMap bullet
  lines := lines ++ ["", "### CUDA entries", "", "LibTorch's entry:"] ++ list entries[0]! ++
    ["", "No entry of LibTorch's, a generated entry:"] ++ list entries[1]! ++
    ["", "No CUDA entry:"] ++ list entries[2]!
  unless entryCases.isEmpty do
    lines := lines ++ ["", "Depending on the attributes:", ""] ++ entryCases.toList.flatMap bullet
  return lines

/-! ## The check -/

/-- The ledger with the generated part `part` replaced by `body`, or an error when it does not
have the part's opening and closing lines. -/
def replacePart (text part : String) (body : List String) : Except String String := do
  let some (before, _, after) := split? text part |
    throw s!"{ledger} has no generated part \"{part}\": the lines `{opening part}` and \
      `{closing part}`, once each and in that order"
  return "\n".intercalate (before ++ body ++ after)

end TrustCheck

open TrustCheck TorchLean.Trust in
run_cmd do
  let env ← getEnv
  if env.header.isModule then
    throwError "the trust check reads private declarations, which a module does not import: run \
      it in a file that is not a module"
  let (found, stray, unsafes) ← liftCoreM <| natives libraryRoots
  let mut problems : Array String := #[]
  for name in unsafes do
    problems := problems.push s!"{privateToUserName name}: an `unsafe` term, whose compiled code \
      no `@[trusted]` can describe: write it as a declaration with `@[implemented_by]` and \
      `@[trusted]`"
  let reasons := ", ".intercalate (Reason.all.map (s!"`{·.name}`"))
  for name in stray do
    problems := problems.push s!"{privateToUserName name} has `@[trusted]` but neither `@[extern]` \
      nor `@[implemented_by]`: remove the attribute"
  let mut resolved := #[]
  for n in found do
    let some entry := n.entry? |
      problems := problems.push s!"{privateToUserName n.name} ({n.code}, {n.module}) has no \
        `@[trusted]`: add `trusted <reason> <function>` to its attributes, with the reason one of \
        {reasons} (TorchLean.Trust.Reason) and the Lean function its compiled code is trusted to \
        compute, left out where that is its own body or no Lean definition describes it"
    match entry.resolve env with
    | .ok function? => resolved := resolved.push (n, entry, function?)
    | .error message => problems := problems.push s!"{privateToUserName n.name}: the function of \
        its `@[trusted]`: {message}"
  unless problems.isEmpty do
    throwError m!"the trust check:\n{"\n".intercalate problems.toList}"
  let native ← liftTermElabM <| nativeSection env resolved
  let operator ← liftTermElabM operatorSection
  let text ← IO.FS.readFile ledger
  let parts := [("native declarations", [""] ++ native ++ [""]),
    ("operator entries", [""] ++ operator ++ [""])]
  if (← IO.getEnv "TORCHLEAN_WRITE_TRUST").isSome then
    let written ← parts.foldlM (init := text) fun text (part, body) =>
      IO.ofExcept (replacePart text part body)
    IO.FS.writeFile ledger written
    logInfo m!"the trust check wrote the generated parts of {ledger}"
  else
    for (part, body) in parts do
      let some (_, committed, _) := split? text part |
        throwError "the trust check: {ledger} has no generated part \"{part}\": the lines \
          `{opening part}` and `{closing part}`, once each and in that order"
      unless committed == body do
        let differs := (committed.zip body).findIdx? (fun (a, b) => a != b) |>.getD
          (min committed.length body.length)
        throwError "the trust check: the generated part \"{part}\" of {ledger} is not what the \
          environment gives, from its line {differs + 1} on (committed \
          `{committed[differs]?.getD ""}`, generated `{body[differs]?.getD ""}`): \
          TORCHLEAN_WRITE_TRUST=1 scripts/lake.sh lint writes it"
  let byReason := Reason.all.map fun r =>
    s!"{(resolved.filter (·.2.1.reason == r)).size} {r.name}"
  logInfo m!"the trust check: the {found.size} native declarations of the libraries have \
    `@[trusted]` ({", ".intercalate byReason}), {(resolved.filter (·.2.2.isSome)).size} with a \
    function, and the {parts.length} generated parts of {ledger} are what the environment gives"

namespace RoundoffBaseline

/-- The recorded outcome of every route analyzed with `#roundoff_coverage`. -/
def baseline : System.FilePath := "scripts/checks/roundoff_outcomes.tsv"

/-- The word of an outcome. -/
def word : TorchLean.Roundoff.CoverageStatus → String
  | .proved => "proved"
  | .conditional => "conditional"
  | .unsupported => "unsupported"
  | .failed => "failed"

/-- The baseline's lines of the analyses of the imported modules, sorted:
the operator, the route (`-` for a declaration without one), the scalar, the mode and the outcomes
of the analyses with these four, tab-separated. -/
def lines (env : Environment) : List String := Id.run do
  let mut outcomes : Std.HashMap String (Array String) := {}
  for module in env.header.moduleNames do
    let some index := env.getModuleIdx? module | continue
    for entry in PersistentEnvExtension.getModuleEntries
        TorchLean.Roundoff.coverageExtension env index do
      let route := if entry.routeText.isEmpty then "-" else entry.routeText
      let key := "\t".intercalate [toString entry.operator, route, entry.scalar, entry.mode]
      outcomes := outcomes.insert key ((outcomes.getD key #[]).push (word entry.status))
  return (outcomes.toList.map fun (key, words) =>
    key ++ "\t" ++ ",".intercalate (words.qsort (· < ·)).toList).mergeSort (· ≤ ·)

end RoundoffBaseline

open RoundoffBaseline in
run_cmd do
  let current := lines (← getEnv)
  let text := "\n".intercalate current ++ "\n"
  if (← IO.getEnv "TORCHLEAN_WRITE_ROUNDOFF").isSome then
    IO.FS.writeFile baseline text
    logInfo m!"the roundoff baseline: wrote the {current.length} outcomes to {baseline}"
    return
  let recorded := ((← IO.FS.readFile baseline).splitOn "\n").filter (· ≠ "")
  let keyOf (line : String) := "\t".intercalate ((line.splitOn "\t").take 4)
  let outcomeOf (line : String) := ((line.splitOn "\t").drop 4).headD ""
  let old : Std.HashMap String String :=
    recorded.foldl (fun m line => m.insert (keyOf line) (outcomeOf line)) {}
  let new : Std.HashMap String String :=
    current.foldl (fun m line => m.insert (keyOf line) (outcomeOf line)) {}
  let mut lost := #[]
  let mut changed := #[]
  for (key, before) in old.toList.mergeSort (fun a b => a.1 ≤ b.1) do
    match new[key]? with
    | none => lost := lost.push s!"{key}: {before}, now not analyzed"
    | some now =>
      if now != before then
        let entry := s!"{key}: {before}, now {now}"
        if (before.splitOn ",").count "proved" > (now.splitOn ",").count "proved" then
          lost := lost.push entry
        else changed := changed.push entry
  let added := (current.filter fun line => !old.contains (keyOf line)).map
    fun line => s!"{keyOf line}: {outcomeOf line}, not in the baseline"
  unless lost.isEmpty && changed.isEmpty && added.isEmpty do
    throwError m!"the roundoff baseline {baseline} differs from the analyses \
      ({lost.size} proved results lost or routes gone, {changed.size} other outcomes changed, \
      {added.length} new): a change that loses a proof needs a fix or a reason in the commit, \
      which writes the baseline again with TORCHLEAN_WRITE_ROUNDOFF=1 scripts/lake.sh lint\n\
      {"\n".intercalate (lost ++ changed ++ added.toArray).toList}"
  logInfo m!"the roundoff baseline: the {current.length} outcomes of the analyses are those of \
    {baseline}"

run_cmd TorchLean.Axioms.check libraryRoots

namespace StatementDump

/-- The constant that `expand` applies to the statement of an auxiliary theorem it replaces, and
that pairs a definition's type with its value in the key of `classify`. No declaration has this
name. -/
def marker : Name := `StatementDump.marker

/-- Whether the constant `n`, which a type or a value names, is one that Lean made while elaborating
a declaration: the matcher of a `match` (`f.match_1`, which declarations with the same `match`
share), an auxiliary proof (`f.proof_1`) or another constant with an internal name that is not
private (`f._unary`). -/
def auxiliary (env : Environment) (n : Name) : Bool :=
  isMatcherCore env n || (n.isInternal && !isPrivateName n) || match n with
    | .str _ s => s.startsWith "proof_" && (s.drop 6).isNat
    | _ => false

/-- `e` with every auxiliary constant it names (`auxiliary`) replaced by what it stands for: a
definition by its value, and a theorem by `marker` applied to its statement, since any two proofs
of one statement are interchangeable. What is inserted is expanded in turn, `fuel` levels deep. Two
declarations whose sources differ only in their names have equal expansions. -/
partial def expand (env : Environment) (e : Expr) (fuel : Nat := 16) : Expr :=
  if fuel == 0 then e else
  e.replace fun
    | .const n us =>
      if !auxiliary env n then none else
      match env.find? n with
      | some (.thmInfo info) =>
        some (.app (.const marker [])
          (expand env (info.type.instantiateLevelParams info.levelParams us) (fuel - 1)))
      | some info => info.value?.map fun v =>
        expand env (v.instantiateLevelParams info.levelParams us) (fuel - 1)
      | none => none
    | _ => none

/-- Declarations by the hash of a key, each key with the first declaration that had it. -/
abbrev Classes := Std.HashMap UInt64 (Array (Expr × Name))

/-- The first declaration of `classes` whose key is `key` (equal up to the names of bound variables
and binder annotations), if there is one; otherwise `classes` records `name` as the first
declaration with that key. -/
def classify (classes : Classes) (key : Expr) (name : Name) : Option Name × Classes :=
  let bucket := classes.getD key.hash #[]
  match bucket.find? (·.1 == key) with
  | some (_, first) => (some first, classes)
  | none => (none, classes.insert key.hash (bucket.push (key, name)))

/-- Whether a definition's value is a constant written as a literal: a number, string or character
literal (also through `OfNat.ofNat`, `OfScientific.ofScientific` or `Neg.neg`) or a constructor
without fields. Two definitions with such a value name one constant (a batch size, a format
version), so `write` compares no such definition with another. -/
partial def literal (env : Environment) (e : Expr) : Bool :=
  match e with
  | .lit _ => true
  | .mdata _ b => literal env b
  | _ =>
    (e.isAppOfArity ``OfNat.ofNat 3 && (e.getArg! 1).isRawNatLit) ||
    e.isAppOfArity ``OfScientific.ofScientific 5 ||
    (e.isAppOfArity ``Neg.neg 3 && literal env (e.getArg! 2)) ||
    (e.isAppOfArity ``Char.ofNat 1 && (e.getArg! 0).isRawNatLit) ||
    match e.getAppFn with
    | .const c _ => match env.find? c with
      | some (.ctorInfo info) => info.numFields == 0
      | _ => false
    | _ => false

/-- The binder annotations of the leading binders of a type. -/
partial def binderInfos (type : Expr) (acc : Array BinderInfo := #[]) : Array BinderInfo :=
  match type with
  | .forallE _ _ b i => binderInfos b (acc.push i)
  | _ => acc

/-- The number of nodes of `e` that the dump's printer visits, as a tree: each shared subterm
counted at each of its occurrences, and no instance argument of an application of a constant, which
the printer shows as `_` (the binders of the constant's type say which arguments are instances). It
is `bound + 1` if that is more. -/
partial def printedSize (env : Environment) (bound : Nat) (e : Expr) :
    StateM (ExprStructMap Nat) Nat := do
  if let some n := (← get)[(e : ExprStructEq)]? then return n
  let n : Nat ← match e with
    | .app .. => do
      let fn := e.getAppFn
      let infos : Array BinderInfo := match fn with
        | .const c _ => match env.find? c with
          | some info => binderInfos info.type
          | none => #[]
        | _ => #[]
      let mut total := 1 + (← printedSize env bound fn)
      for arg in e.getAppArgs, i in [:e.getAppNumArgs] do
        unless (infos[i]?.getD .default).isInstImplicit do
          total := total + (← printedSize env bound arg)
      pure total
    | .lam _ t b _ | .forallE _ t b _ =>
      pure (1 + (← printedSize env bound t) + (← printedSize env bound b))
    | .letE _ t v b _ => pure (1 + (← printedSize env bound t) + (← printedSize env bound v) +
      (← printedSize env bound b))
    | .mdata _ b => printedSize env bound b
    | .proj _ _ b => pure (1 + (← printedSize env bound b))
    | _ => pure 1
  let n := min n (bound + 1)
  modify (·.insert e n)
  return n

/-- A digest of a universe level. -/
def levelDigest : Level → UInt64
  | .zero => 11
  | .succ u => mixHash 13 (levelDigest u)
  | .max u v => mixHash 17 (mixHash (levelDigest u) (levelDigest v))
  | .imax u v => mixHash 19 (mixHash (levelDigest u) (levelDigest v))
  | .param n => mixHash 23 (hash n)
  | .mvar m => mixHash 29 (hash m.name)

/-- A 64-bit digest of `e`: of its constants and their universe levels, its literals, bound
variables, binder names and annotations, and its shape, with metadata left out as the printer
leaves it out. Each shared subterm is digested once. -/
partial def digest (e : Expr) : StateM (ExprStructMap UInt64) UInt64 := do
  if let some d := (← get)[(e : ExprStructEq)]? then return d
  let binder (tag : UInt64) (n : Name) (i : BinderInfo) (t b : UInt64) : UInt64 :=
    mixHash tag (mixHash (mixHash (hash n) i.toUInt64) (mixHash t b))
  let d : UInt64 ← match e with
    | .bvar i => pure (mixHash 31 (hash i))
    | .fvar x => pure (mixHash 37 (hash x.name))
    | .mvar m => pure (mixHash 41 (hash m.name))
    | .sort u => pure (mixHash 43 (levelDigest u))
    | .const n us => pure (us.foldl (fun d u => mixHash d (levelDigest u)) (mixHash 47 (hash n)))
    | .app f a => pure (mixHash 53 (mixHash (← digest f) (← digest a)))
    | .lam n t b i => pure (binder 59 n i (← digest t) (← digest b))
    | .forallE n t b i => pure (binder 61 n i (← digest t) (← digest b))
    | .letE n t v b nondep =>
      pure (mixHash 67 (mixHash (mixHash (hash n) (hash nondep))
        (mixHash (← digest t) (mixHash (← digest v) (← digest b)))))
    | .lit (.natVal v) => pure (mixHash 71 (hash v))
    | .lit (.strVal s) => pure (mixHash 73 (hash s))
    | .mdata _ b => digest b
    | .proj s i b => pure (mixHash 79 (mixHash (hash s) (mixHash (hash i) (← digest b))))
  modify (·.insert e d)
  return d

/-- The largest type, in the nodes that the printer visits (`printedSize`), that the dump prints.
The types of the theorems that `#roundoff_coverage` generates are often larger, some by far (tens of
millions of nodes as a tree, from a small graph of shared subterms that the printer writes out in
full), and the dump writes their digest instead. -/
def printedNodes : Nat := 10000

/-- The type of a declaration as the dump writes it: printed under the options of the command that
writes the dump, or `#digest:` and the 16 hexadecimal digits of `digest` if it has more than
`printedNodes` nodes to print (`printedSize`). -/
def typeText (type : Expr) : MetaM String := do
  if Id.run ((printedSize (← getEnv) printedNodes type).run' {}) ≤ printedNodes then
    return (← ppExpr type).pretty 1000000000
  let hex := String.ofList (Nat.toDigits 16 (Id.run ((digest type).run' {})).toNat)
  return "#digest:" ++ "".pushn '0' (16 - hex.length) ++ hex

/-- The kind of a declaration, as the dump writes it. -/
def kind : ConstantInfo → String
  | .thmInfo _ => "theorem" | .defnInfo _ => "def" | .axiomInfo _ => "axiom"
  | .opaqueInfo _ => "opaque" | .inductInfo _ => "inductive" | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor" | .quotInfo _ => "quot"

/-- Whether the dump lists the declaration `name`: it is public and no recursor, and it has a
declaration range of its own or is not one that Lean generates from another declaration (Lean's
test `isAutoDeclOrPrivate_Internal`: a matcher, an auxiliary proof, an injectivity theorem, the
`casesOn` of an inductive type and the like). A name that Lean reserves, such as `f.eq_1`, is listed
when its owner `f` is. -/
partial def listed (name : Name) : CoreM Bool := do
  let env ← getEnv
  if isPrivateName name || name.isInternal || name.hasMacroScopes then return false
  let some info := env.find? name | return false
  if info matches .recInfo _ then return false
  if isReservedName env name then return ← listed name.getPrefix
  return (← findDeclarationRangesCore? name).isSome || !(← isAutoDeclOrPrivate_Internal name)

/-- Write the declarations of the modules under `roots` that `listed` admits to `path`, one line
each, as the section on the statement dump says, in the order of the modules and of their
declarations. A name that several modules hold (an equation lemma made in each module that asked
for it) is written once. Fails if a type does not print. -/
def write (roots : List Name) (path : System.FilePath) : CommandElabM Unit := do
  let env ← getEnv
  let under (module : Name) := roots.any (·.isPrefixOf module)
  let h ← IO.FS.Handle.mk path .write
  let mut seen : NameSet := {}
  let mut count := 0
  let mut theorems : Classes := {}
  let mut definitions : Classes := {}
  let mut failed := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    unless under module do continue
    for name in data.constNames do
      if seen.contains name then continue
      seen := seen.insert name
      let some info := env.find? name | continue
      let reserved := isReservedName env name
      let home := if !reserved then module else
        match env.getModuleIdxFor? name.getPrefix with
        | some idx => env.header.moduleNames[idx.toNat]!
        | none => module
      unless under home do continue
      try
        let some (type, declared) ← liftTermElabM do
            unless ← listed name do return none
            let declared := (← findDeclarationRangesCore? name).isSome
            return some (← typeText info.type, declared)
          | continue
        let mut origin := if reserved then "reserved" else "-"
        if declared && !reserved then
          let first? ← match info with
            | .thmInfo _ => do
              let (first?, classes) := classify theorems (expand env info.type) name
              theorems := classes
              pure first?
            | .defnInfo value =>
              if literal env value.value then pure none else do
                let key := mkApp2 (.const marker []) (expand env value.type)
                  (expand env value.value)
                let (first?, classes) := classify definitions key name
                definitions := classes
                pure first?
            | _ => pure none
          if let some first := first? then origin := s!"={first}"
        let type := (type.replace "\n" " ").replace "\t" " "
        h.putStrLn s!"{name}\t{kind info}\t{home}\t{origin}\t{type}"
        count := count + 1
      catch e =>
        failed := failed.push m!"{name}: {e.toMessageData}"
  h.flush
  unless failed.isEmpty do
    throwError m!"the statement dump could not print these types:\n\
      {MessageData.joinSep failed.toList "\n"}"
  logInfo m!"{count} public declarations written to {path}"

end StatementDump

set_option pp.fullNames true in
set_option pp.notation false in
set_option pp.fieldNotation false in
set_option pp.explicit true in
set_option pp.instances false in
set_option pp.universes true in
set_option pp.coercions false in
set_option pp.letVarTypes true in
set_option pp.funBinderTypes true in
set_option pp.piBinderTypes true in
set_option pp.structureInstances false in
set_option pp.deepTerms true in
set_option pp.maxSteps 100000000 in
set_option pp.unicode.fun true in
run_cmd do
  let some path ← IO.getEnv "TORCHLEAN_STATEMENTS" | return
  StatementDump.write libraryRoots path

run_cmd TorchLean.Casing.check libraryRoots

run_cmd TorchLean.Injectivity.check libraryRoots

run_cmd TorchLean.Patterns.check [`TorchLean, `TorchLeanExamples]

run_cmd
  TorchLean.Dispatch.check [`TorchLean] ``TorchLean.Backend.Implementation [``TorchLean.Op]
    [``TorchLean.Tensor.ReduceOrder, ``TorchLean.Softmax.Schedule]

namespace CoverageCheck

/-- The roots of the modules whose declarations the coverage check reads. -/
def coverageRoots : List Name := [`TorchLean]

/-- Whether `name` is declared in an imported module under `coverageRoots`. -/
def isInCoverageRoots (env : Environment) (name : Name) : Bool :=
  match env.getModuleIdxFor? name with
  | some index => coverageRoots.any (·.isPrefixOf env.header.moduleNames[index.toNat]!)
  | none => false

/-- The position a route speaks about: the input of a gradient, the output of a value or a
tangent, `0` for the only one. -/
def routePosition (route : TorchLean.Roundoff.RouteName) : Nat :=
  route.position?.getD 0

/-- Which fields of `TorchLean.Op.Rule` a certificate's statement reads. -/
structure RuleFields where
  /-- The statement reads the rule's forward map. -/
  forward : Bool
  /-- The statement reads the rule's backward map. -/
  backward : Bool
  /-- The statement reads the rule's `prepare`, the node it builds from the inputs. -/
  prepare : Bool
  /-- The statement reads the rule's forward-mode map. -/
  jvp : Bool
  /-- The statement reads the rule's alias rule, for two inputs that are one node. -/
  aliasRule : Bool

/-- The fields of `TorchLean.Op.Rule` that `type` projects, by projection function or by index. -/
def ruleFields (type : Expr) : MetaM RuleFields := do
  let fields := getStructureFields (← getEnv) ``TorchLean.Op.Rule
  let reads (projection : Name) : Bool :=
    (type.find? fun e => e.isAppOf projection ||
      match e with
      | .proj owner position _ => owner == ``TorchLean.Op.Rule &&
        fields[position]? == some (Name.mkSimple projection.getString!)
      | _ => false).isSome
  return { forward := reads ``TorchLean.Op.Rule.forward,
           backward := reads ``TorchLean.Op.Rule.backward,
           prepare := reads ``TorchLean.Op.Rule.prepare, jvp := reads ``TorchLean.Op.Rule.jvp?,
           aliasRule := reads ``TorchLean.Op.Rule.alias? }

/-- Whether a certificate whose statement reads `fields`, about the inputs `inputs` (every input
when empty), speaks about the route `route`: a tangent when it reads the forward-mode map, a
prepared gradient of one of `inputs` when it reads `prepare`, a dense gradient of one of them when
it reads the backward map alone, a forward value when it reads the forward map alone, and the value
or the contribution of the alias rule when it reads the alias rule. -/
def speaksAbout (fields : RuleFields) (inputs : List Nat) (route : TorchLean.Roundoff.RouteName) :
    Bool :=
  let input := inputs.isEmpty || inputs.contains (routePosition route)
  match route.kind with
  | .jvp => fields.jvp
  | .prepared | .preparedAlone => fields.prepare && input
  | .backward => !fields.jvp && !fields.prepare && fields.backward && input
  | .forward => !fields.jvp && !fields.prepare && !fields.backward && fields.forward
  | .aliasForward | .aliasBackward => fields.aliasRule
  | _ => false

/-- The public definitions declared under `coverageRoots` whose type satisfies `test`, sorted by
name. -/
def publicDefinitions (test : Expr → MetaM Bool) : MetaM (Array Name) := do
  let env ← getEnv
  let mut found := #[]
  for (name, info) in env.constants.toList do
    unless info matches .defnInfo _ do continue
    unless isInCoverageRoots env name do continue
    if isPrivateName name || name.isInternalDetail || (← isProjectionFn name) then continue
    if ← test info.type then found := found.push name
  return found.qsort (·.toString < ·.toString)

/-- Whether `type`, after its binders, is an operator specification. -/
def isOperatorType (type : Expr) : MetaM Bool :=
  forallTelescope type fun _ result => return result.isAppOf ``TorchLean.VJPOp

/-- Whether `type` is that of a function that records a node on a CPU tape: it mentions
`TorchLean.SomeTensor`, and after its binders it is the extended tape and the node's id, a `Nat`,
or the ids of the node's outputs, a `TorchLean.Port.Outs` of `Nat`, possibly as a `Result`. A
lowering of a whole graph returns the values of the graph's nodes instead. -/
def isTapeConstructor (type : Expr) : MetaM Bool := do
  unless (type.find? (·.isConstOf ``TorchLean.SomeTensor)).isSome do return false
  unless ← TorchLean.Roundoff.isTapeRecording type do return false
  forallTelescope type fun _ result => do
    let result ← whnfR result
    let result := if result.isAppOfArity ``Except 2 then result.appArg! else result
    let id := result.appArg!
    if (← whnfR id).isConstOf ``Nat then return true
    unless id.isAppOf ``TorchLean.Port.Outs do return false
    lambdaTelescope id.getAppArgs[0]! fun _ reference => return (← whnfR reference).isConstOf ``Nat

/-- A constructor of the operator table at one length of each list attribute that its ports are
mapped from (`TorchLean.Roundoff.attributeChoices`) and at one value of each `Nat` attribute that
its ports depend on (`tableConstructor.natSamples`), with fresh variables for its other attributes
and every element at the scalar, as `#roundoff_coverage` analyzes it. -/
structure TableSample where
  /-- The `Nat` attributes taken at a value, each with its numeral, as `k 2`. -/
  fixed : List (Name × String)
  /-- The lengths of the list attributes, as `two sizes`, none for a constructor without such an
  attribute. -/
  label : List TorchLean.Roundoff.AttributeChoice
  /-- Whether `TorchLean.Op.isRuleAdmissible` reduces to `false` at it. -/
  ruleless : Bool
  /-- Whether at some case of its attributes (`atCases`) one of its ports holds the model's scalar
  (`holdsScalar`) and its rules there do not say that they compute on no numbers
  (`TorchLean.Op.Rule.numerical`, read by `rulesSayAt`). -/
  numerical : Bool
  /-- Whether its rules say at each case of its attributes that their backward is a surrogate
  (`TorchLean.Op.Rule.surrogate`, read by `rulesSay`). -/
  surrogate : Bool
  /-- The gradient routes of its value inputs: `backward` for one input, `backward k` for the
  input at position `k`. -/
  gradients : Array TorchLean.Roundoff.RouteName
  /-- The constructors of the inductive families among its attributes (`familyMembers`), each with
  the certificates that claim something at it (`claimsNothingAt`). -/
  members : Array (Name × Array Name)
  /-- The certificates whose operator unifies with the sample (`statesAt`): all of them but those
  at another constructor of a role attribute (`roleAttributes`). -/
  matching : Array Name

/-- Whether `e` is the rule `TorchLean.Op.rule?` at the constructor `operator`. -/
def isRuleOf (operator : Name) (e : Expr) : Bool :=
  e.isAppOf ``TorchLean.Op.rule? && e.getAppNumArgs > 0 &&
    e.getAppArgs.back!.getAppFn.constName? == some operator

/-- The variables of the pattern `e`, in order: `e` itself if it is a variable, those of its fields
if it reduces to a constructor applied to patterns, and none if it is no pattern. -/
partial def patternVariables (e : Expr) : MetaM (Option (Array Expr)) := do
  if e.isFVar then return some #[e]
  let e ← whnf e
  let some (.ctorInfo info) := (← getEnv).find? (e.getAppFn.constName?.getD .anonymous) |
    return none
  unless e.getAppNumArgs == info.numParams + info.numFields do return none
  let mut found := #[]
  for field in e.getAppArgs[info.numParams:] do
    let some inner ← patternVariables field | return none
    found := found ++ inner
  return some found

/-- The variables that the instance `inst` is built from, as weak-head reduction at the current
transparency (`whnf`) shows them: none if it mentions none, `inst` itself if it reduces to a
variable, those of its fields if it reduces to a constructor, as a record of capabilities and each
option in it do, and every variable it mentions otherwise. A wrapper that `whnf` unfolds to `c`
contributes only `c`, so an instance built from `c` and `e` by a function that returns `c` is built
from `c` alone. A term that `whnf` leaves applied, as a wrapper irreducible at that transparency,
or leaves a function, as a field whose value is a lambda, contributes every variable it mentions,
so the result may hold a variable that the instance does not read. -/
partial def equatesRule.instanceVariables (inst : Expr) : MetaM (Array Expr) := do
  unless inst.hasFVar do return #[]
  let inst ← whnf inst
  if inst.isFVar then return #[inst]
  if let some (.ctorInfo info) := (← getEnv).find? (inst.getAppFn.constName?.getD .anonymous) then
    if inst.getAppNumArgs == info.numParams + info.numFields then
      let mut found := #[]
      for field in inst.getAppArgs[info.numParams:] do
        found := found ++ (← instanceVariables field)
      return found
  return (collectFVars {} inst).fvarIds.map mkFVar

/-- The variables of the arguments `args` of an operator, in order, if they are independent
patterns: each one a pattern (`patternVariables`), and no variable in two places among them. A
constructor in a pattern selects a case, as `TorchLean.Op.NumericElement.scalar`; a repeated
variable or a term that reduces to no constructor, as a numeral or `s ++ s`, ties arguments together
and selects no case. -/
def independentPatternVariables? (args : Array Expr) : MetaM (Option (Array Expr)) := do
  let mut seen : Array Expr := #[]
  for arg in args do
    let some found ← patternVariables arg | return none
    for bound in found do
      if seen.contains bound then return none
      seen := seen.push bound
  return some seen

/-- Whether the statement `type` is, after its binders, an equation of the rule at the constructor
`operator` with `none` or with `some` of a rule written out by `TorchLean.Op.Rule.mk`, as that of
`TorchLean.Op.rule?_relu` is. The operator's arguments are independent patterns
(`independentPatternVariables?`). The rule does not occur in the value, no binder's type mentions
`TorchLean.Op.rule?`, each of the rule's instances is the one synthesis finds from the binders, and
every binder is a variable of those patterns, the scalar, or an instance, of a class that the rule
reads at the scalar (`readClasses`), from which synthesis builds those instances
(`equatesRule.instanceVariables`), as `[Rounding α]` in `TorchLean.Op.rule?_floor`. So the
statement assumes nothing but the rule's arguments and the scalar's classes, a premise only as an
argument of the constructor, and they determine the value; a premise read only inside a term that
stands for an instance, an instance other than the scalar's own, an instance of another class, or
one from which synthesis does not build the rule's instances makes the statement no equation
lemma. -/
def equatesRule (operator : Name) (type : Expr) : MetaM Bool :=
  forallTelescope type fun binders body => do
    let some (_, lhs, rhs) := body.eq? | return false
    if ← binders.anyM fun binder => do
        return ((← inferType binder).find? (·.isConstOf ``TorchLean.Op.rule?)).isSome then
      return false
    let states (rule value : Expr) : MetaM Bool := do
      unless isRuleOf operator rule && !(value.find? (isRuleOf operator)).isSome do return false
      let arguments := rule.getAppArgs
      let some attributes ← independentPatternVariables? arguments.back!.getAppArgs |
        return false
      -- The scalar and its instances, before the ports `ins` and `outs` and the operator.
      let (scalar, instances) := (arguments[0]!, arguments.extract 1 (arguments.size - 3))
      let mut built := #[]
      for inst in instances do
        let some found ← synthInstance? (← inferType inst) | return false
        unless ← isDefEq inst found do return false
        built := built ++ (← equatesRule.instanceVariables found)
      let classes ← readClasses scalar instances
      let isAssumable (binder : Expr) : MetaM Bool := do
        if attributes.contains binder || binder == scalar then return true
        let type ← inferType binder
        pure (built.contains binder) <&&> classes.anyM (withReducible <| isDefEq · type)
      unless ← binders.allM isAssumable do return false
      return value.isAppOfArity ``Option.none 1 ||
        value.isAppOfArity ``Option.some 2 && value.appArg!.isAppOf ``TorchLean.Op.Rule.mk
    states lhs rhs <||> states rhs lhs
where
  /-- The classes that the rule reads at the scalar `scalar` through its instances `instances`:
  those of the instances, and those of the capabilities that `TorchLean.Op.Capabilities` holds,
  each as an option, as `Rounding α`. -/
  readClasses (scalar : Expr) (instances : Array Expr) : MetaM (Array Expr) := do
    let record := mkApp (mkConst ``TorchLean.Op.Capabilities.mk) scalar
    let capabilities ← forallTelescope (← inferType record) fun fields _ =>
      fields.mapM fun field => do
        let type ← inferType field
        return if type.isAppOfArity ``Option 1 then type.appArg! else type
    return (← instances.mapM inferType) ++ capabilities

/-- Whether the theorems `lemmas`, each the last component of its name under `TorchLean.Op` with
its statement, hold an equation lemma of the constructor `operator`: named `rule?_` and the
constructor, alone or followed by `_` and more, and equating its rule (`equatesRule`). -/
def hasEquationLemma (lemmas : List (String × Expr)) (operator : Name) : MetaM Bool :=
  let stem := s!"{(``TorchLean.Op.rule?).getString!}_{operator.getString!}"
  lemmas.anyM fun (name, type) =>
    if name == stem || name.startsWith (stem ++ "_") then equatesRule operator type
    else pure false

/-! `hasEquationLemma` on fixtures: the equation of `relu` is one of `relu`, and is none of
`sigmoid` under the name of `sigmoid`; under the name of `relu`, statements that are no equation of
its rule with a value (`True`, that its rule is `some`, that its rule is itself) are none, and so is
its equation under a longer name. So are those that assume what they state: that its rule is
`some r` for an `r` it is assumed to be, and its equation under itself as a premise; and those
under a premise or a variable that the rule does not read: its equation and the equation of its
rule with `none` under `False`, and its equation at an unused variable of `Empty`; and that its rule
is `none` at a capability instance that a proof of `False` gives, a premise that the rule reads
only inside that instance, and its equation at the capabilities of the scalar with the first one
dropped, an instance that synthesis does not find; and, at the capabilities passed through a
function that drops its second argument, which are built from the capabilities alone
(`equatesRule.instanceVariables`), that its rule is `none` at an instance of `Inhabited Empty` as
that argument, a class that the rule does not read, and its equation at an instance of `Rounding`
there, an instance that synthesis does not build the capabilities from. -/
run_meta do
  let relu := ``TorchLean.Op.relu
  let sigmoid := ``TorchLean.Op.sigmoid
  let equation := (← getConstInfo ``TorchLean.Op.rule?_relu).type
  let (isSome, itself, assumed, premised, (absurd, vacuous), empty, instanced, recapped, kept,
      unread) ← forallTelescope equation fun binders body => do
    let some (_, rule, value) := body.eq? | throwError "{``TorchLean.Op.rule?_relu} is no equation"
    let isSome ← mkForallFVars binders (← mkEq (← mkAppM ``Option.isSome #[rule]) (toExpr true))
    let ruleType ← inferType value.appArg!
    let assumed ← withLocalDeclD `r ruleType fun r => do
      let statement ← mkEq rule (← mkSome ruleType r)
      withLocalDeclD `h statement fun h => mkForallFVars (binders ++ #[r, h]) statement
    let premised ← withLocalDeclD `h body fun h => mkForallFVars (binders.push h) body
    let absurd ← withLocalDeclD `h (mkConst ``False) fun h => do
      let none ← mkNone (← inferType value.appArg!)
      return (← mkForallFVars (binders.push h) body,
        ← mkForallFVars (binders.push h) (← mkEq rule none))
    let empty ← withLocalDeclD `e (mkConst ``Empty) fun e => mkForallFVars (binders.push e) body
    let some capabilities := rule.getAppArgs[3]? |
      throwError "{``TorchLean.Op.rule?_relu} applies the rule to no capability instance"
    let instanced ← withLocalDeclD `h (mkConst ``False) fun h => do
      let witness ← mkAppOptM ``False.elim #[some (← inferType capabilities), some h]
      let none ← mkNone (← inferType value.appArg!)
      mkForallFVars ((binders.erase capabilities).push h)
        ((← mkEq rule none).replaceFVar capabilities witness)
    let parts ← (getStructureFields (← getEnv) ``TorchLean.Op.Capabilities).mapM
      (mkProjection capabilities ·)
    let some first := parts[0]? | throwError "{``TorchLean.Op.Capabilities} has no field"
    let dropped := mkAppN (mkApp (mkConst ``TorchLean.Op.Capabilities.mk) rule.getAppArgs[0]!)
      (parts.set! 0 (← mkNone (← inferType first).appArg!))
    let recapped ← mkForallFVars binders
      (← mkEq (mkAppN rule.getAppFn (rule.getAppArgs.set! 3 dropped)) value)
    let keeping (unused value : Expr) : MetaM Expr :=
      withLocalDecl `e .instImplicit unused fun e => do
        let keep ← withLocalDeclD `c (← inferType capabilities) fun c =>
          withLocalDeclD `x unused fun x => mkLambdaFVars #[c, x] c
        let kept := mkApp2 keep capabilities e
        unless (← equatesRule.instanceVariables kept) == #[capabilities] do
          throwError "the coverage check: {kept} is built from more than {capabilities}"
        mkForallFVars (binders.push e)
          (← mkEq (mkAppN rule.getAppFn (rule.getAppArgs.set! 3 kept)) value)
    let kept ← keeping (← mkAppM ``Inhabited #[mkConst ``Empty])
      (← mkNone (← inferType value.appArg!))
    let unread ← keeping (← mkAppM ``TorchLean.Rounding #[rule.getAppArgs[0]!]) value
    return (isSome, ← mkForallFVars binders (← mkEq rule rule), assumed, premised, absurd, empty,
      instanced, recapped, kept, unread)
  unless ← hasEquationLemma [("rule?_relu", equation)] relu do
    throwError "the coverage check: {``TorchLean.Op.rule?_relu} is no equation lemma of {relu}"
  for (label, lemmas, operator) in [
      ("rule?_relu_unrelated, True", [("rule?_relu_unrelated", mkConst ``True)], relu),
      ("rule?_relu_isSome, that its rule is some", [("rule?_relu_isSome", isSome)], relu),
      ("rule?_relu, that its rule is itself", [("rule?_relu", itself)], relu),
      ("rule?_relu, that its rule is an assumed rule", [("rule?_relu", assumed)], relu),
      ("rule?_relu, its equation under itself", [("rule?_relu", premised)], relu),
      ("rule?_relu, its equation under False", [("rule?_relu", absurd)], relu),
      ("rule?_relu_vacuous, that its rule is none under False",
        [("rule?_relu_vacuous", vacuous)], relu),
      ("rule?_relu, its equation at a variable of Empty", [("rule?_relu", empty)], relu),
      ("rule?_relu_vacuous, that its rule is none at a capability that False gives",
        [("rule?_relu_vacuous", instanced)], relu),
      ("rule?_relu, its equation at the scalar's capabilities but the first",
        [("rule?_relu", recapped)], relu),
      ("rule?_relu_vacuous, that its rule is none at capabilities dropping Inhabited Empty",
        [("rule?_relu_vacuous", kept)], relu),
      ("rule?_relu, its equation at capabilities dropping an instance of Rounding",
        [("rule?_relu", unread)], relu),
      ("rule?_relux, the equation of relu", [("rule?_relux", equation)], relu),
      ("rule?_sigmoid, the equation of relu", [("rule?_sigmoid", equation)], sigmoid)] do
    if ← hasEquationLemma lemmas operator then
      throwError "the coverage check: {label} counts as an equation lemma of {operator}"

/-- Whether `equation` states the pullback of the alias rule of the constructor `operator` over `ℝ`,
at arguments of the operator that are independent patterns (`independentPatternVariables?`): one
side is the pullback of the node that the alias rule prepares from inputs that are variables among
`binders`, one variable at its two positions, with every input flagged, at a cotangent of
variables, all of them distinct but that one; the other side sends the sum of the two
contributions of the rule's backward at those inputs and that cotangent to the first position and
nothing to the second. Every binder is a variable of the operator's arguments, an input or a part of
the cotangent, so that the statement assumes nothing but them; a binder read only elsewhere, as in
the proof that the rule or its alias rule exists, makes it state no pullback. -/
def statesAliasPullback (operator : Name) (binders : Array Expr) (equation : Expr) :
    MetaM Bool := do
  let some (_, lhs, rhs) := equation.eq? | return false
  let states (pullback sent : Expr) : MetaM Bool := do
    unless pullback.isAppOfArity ``TorchLean.Op.Prepared.pullback 6 do return false
    let node := pullback.appFn!.appArg!
    let cotangent := pullback.appArg!
    unless node.isAppOfArity ``TorchLean.Op.AliasRule.prepare 8 do return false
    let aliasRule := node.appFn!.appFn!.appArg!
    let inputs := node.appFn!.appArg!
    unless node.appArg!.isAppOf ``TorchLean.Port.Flags.all do return false
    unless aliasRule.isAppOfArity ``Option.get 3 do return false
    let coalesced := aliasRule.appFn!.appArg!
    unless coalesced.isAppOfArity ``TorchLean.Op.Rule.alias? 5 do return false
    let rule := coalesced.appArg!
    unless rule.isAppOfArity ``Option.get 3 do return false
    let ruleOption := rule.appFn!.appArg!
    unless isRuleOf operator ruleOption && ruleOption.getAppArgs[0]!.isConstOf ``Real do
      return false
    let some attributes ← independentPatternVariables? ruleOption.getAppArgs.back!.getAppArgs |
      return false
    let position (field : Name) : MetaM (Option Nat) := do
      evalNat (← whnf (← mkAppM ``Fin.val #[← mkAppM field #[aliasRule]]))
    let some first ← position ``TorchLean.Op.AliasRule.first | return false
    let some second ← position ``TorchLean.Op.AliasRule.second | return false
    let components := (pairComponents inputs).dropLast
    let some shared := components[first]? | return false
    let others := components.zipIdx.filterMap fun (input, k) =>
      if k == first || k == second then none else some input
    let fresh := shared :: others ++ (pairComponents cotangent).dropLast
    unless isTupleOfVariables binders inputs && isTupleOfVariables binders cotangent &&
        components[second]? == some shared && fresh.eraseDups.length == fresh.length do
      return false
    unless binders.all fun binder => attributes.contains binder || fresh.contains binder do
      return false
    let backward ← mkAppM ``TorchLean.Op.Rule.backward #[rule, inputs, cotangent]
    let contribution (k : Nat) : MetaM Expr := do
      let mut part := backward
      for _ in [0:k] do part ← mkAppM ``Prod.snd #[part]
      mkAppM ``Prod.fst #[part]
    let sent := pairComponents sent
    let (some summed, some nothing) := (sent[first]?, sent[second]?) | return false
    unless summed.isAppOfArity ``Option.some 2 && nothing.isAppOfArity ``Option.none 1 do
      return false
    let sum := summed.appArg!
    unless sum.isAppOfArity ``HAdd.hAdd 6 do return false
    let (left, right) := (sum.appFn!.appArg!, sum.appArg!)
    let (atFirst, atSecond) := (← contribution first, ← contribution second)
    (isDefEq left atFirst <&&> isDefEq right atSecond) <||>
      (isDefEq left atSecond <&&> isDefEq right atFirst)
  states lhs rhs <||> states rhs lhs
where
  /-- The components of the nested pair `e` written out, up to its last component that is no
  pair. -/
  pairComponents : Expr → List Expr
    | .app (.app (.app (.app (.const ``Prod.mk _) _) _) first) rest => first :: pairComponents rest
    | e => [e]
  /-- Whether the components of the nested pair `e`, written out to its last component `()`, are
  variables among `binders`. -/
  isTupleOfVariables (binders : Array Expr) (e : Expr) : Bool :=
    let components := pairComponents e
    components.getLast?.any (fun last => last.isConstOf ``Unit.unit || last.isAppOf ``PUnit.unit) &&
      components.dropLast.all binders.contains

/-- The conjuncts of `e`. -/
partial def conjuncts (e : Expr) : List Expr :=
  match e.and? with
  | some (left, right) => conjuncts left ++ conjuncts right
  | none => [e]

/-- Whether the statement `type` has, after binders none of which is a premise, a conjunct that
states the pullback of the alias rule of the constructor `operator` at those binders
(`statesAliasPullback`), as that of `TorchLean.Op.maximum_alias_pullback` does, so that the
statement assumes nothing but its variables. -/
def certifiesAlias (operator : Name) (type : Expr) : MetaM Bool :=
  forallTelescope type fun binders body => do
    if ← binders.anyM isProof then return false
    (conjuncts body).anyM (statesAliasPullback operator binders)

/-! `certifiesAlias` on fixtures: the statement of `TorchLean.Op.maximum_alias_pullback` certifies
the alias rule of `maximum` and not that of `minimum`; that the alias rule of `maximum` is itself,
and that the pullback it prepares is itself, read the alias rule and certify nothing. Neither does
its statement at a cotangent that is the input, nor under the premise that the two are equal, nor
at an unused variable of `Empty`, nor at a variable of `Empty` that only the proof that the alias
rule exists reads. -/
run_meta do
  let maximum := ``TorchLean.Op.maximum
  let statement := (← getConstInfo ``TorchLean.Op.maximum_alias_pullback).type
  unless ← certifiesAlias maximum statement do
    throwError "the coverage check: {``TorchLean.Op.maximum_alias_pullback} certifies no alias \
      rule of {maximum}"
  let itself (head : Name) : MetaM Expr := forallTelescope statement fun binders body => do
    let some part := body.find? (·.isAppOf head)
      | throwError "{``TorchLean.Op.maximum_alias_pullback} reads no {head}"
    mkForallFVars binders (← mkEq part part)
  let aliasItself ← itself ``TorchLean.Op.Rule.alias?
  let pullbackItself ← itself ``TorchLean.Op.Prepared.pullback
  let (diagonal, premised, empty, witnessed) ← forallTelescope statement fun binders body => do
    let (some cotangent, some input) := (binders.back?, binders.pop.back?)
      | throwError "{``TorchLean.Op.maximum_alias_pullback} has no input and cotangent"
    let diagonal ← mkForallFVars binders.pop (body.replaceFVar cotangent input)
    let premised ← withLocalDeclD `h (← mkEq cotangent input) fun h =>
      mkForallFVars (binders.push h) body
    let empty ← withLocalDeclD `e (mkConst ``Empty) fun e => mkForallFVars (binders.push e) body
    let some extraction := body.find? fun part =>
        part.isAppOfArity ``Option.get 3 && part.appFn!.appArg!.isAppOf ``TorchLean.Op.Rule.alias?
      | throwError "{``TorchLean.Op.maximum_alias_pullback} reads no alias rule"
    let witnessed ← withLocalDeclD `e (mkConst ``Empty) fun e => do
      let witness ← mkAppOptM ``Empty.elim #[some (← inferType extraction.appArg!), some e]
      mkForallFVars (binders.push e) <| body.replace fun part =>
        if part == extraction then some (mkApp extraction.appFn! witness) else none
    return (diagonal, premised, empty, witnessed)
  for (label, type, operator) in [
      ("the statement of maximum_alias_pullback", statement, ``TorchLean.Op.minimum),
      ("that the alias rule is itself", aliasItself, maximum),
      ("that the alias pullback is itself", pullbackItself, maximum),
      ("the statement at a cotangent that is the input", diagonal, maximum),
      ("the statement under a cotangent equal to the input", premised, maximum),
      ("the statement at a variable of Empty", empty, maximum),
      ("the statement at a variable of Empty that the alias rule's proof reads", witnessed,
        maximum)] do
    if ← certifiesAlias operator type then
      throwError "the coverage check: {label} certifies the alias rule of {operator}"

/-- The constructors of the inductive family `type` that have that type, each applied to new
metavariables for its parameters and fields, when `type` has indices, as the special functions of
two arguments are the constructors of `SpecialFn 2`. -/
def familyMembers (type : Expr) : MetaM (Array (Name × Expr)) := do
  let type ← whnfR type
  let .const typeName _ := type.getAppFn | return #[]
  let some (.inductInfo info) := (← getEnv).find? typeName | return #[]
  if info.numIndices == 0 then return #[]
  info.ctors.toArray.filterMapM fun constructor => do
    let value ← mkConstWithFreshMVarLevels constructor
    let (fields, _, result) ← forallMetaTelescope (← inferType value)
    return if ← isDefEq result type then some (constructor, mkAppN value fields) else none

/-- Whether the occurrence of the rule in the certificate `certificate` of `operator` unifies with
the operator `op`, as a certificate at the live exponent of `Op.pow` does not with the frozen
one. -/
def statesAt (operator certificate : Name) (op : Expr) : MetaM Bool :=
  withNewMCtxDepth do
    let (_, _, body) ←
      forallMetaTelescope (← inferType (← mkConstWithFreshMVarLevels certificate))
    let some ruleApp := body.find? (isRuleOf operator) | return false
    isDefEq ruleApp.getAppArgs.back! op

/-- Whether the certificate `certificate` of `operator` claims nothing at the operator `op`: its
occurrence of the rule unifies with `op`, and then one of its premises is `False` after its
binders, as the premise that every tuple of entries lies in an empty smooth domain. Such a premise
holds only where the types of its binders are empty, as for inputs without entries. -/
def claimsNothingAt (operator certificate : Name) (op : Expr) : MetaM Bool :=
  withNewMCtxDepth do
    let (locals, _, body) ←
      forallMetaTelescope (← inferType (← mkConstWithFreshMVarLevels certificate))
    let some ruleApp := body.find? (isRuleOf operator) | return false
    unless ← isDefEq ruleApp.getAppArgs.back! op do return false
    locals.anyM fun premise => do
      let type ← instantiateMVars (← inferType premise)
      unless ← isProp type do return false
      forallTelescope type fun _ conclusion => return (← whnf conclusion).isConstOf ``False

/-- The cases of `e` if it is a match or a recursor stuck on its discriminants or major premise:
the alternatives or minor premises, each a function of the fields of its case and of the arguments
the match or recursor is applied to, as the equation that `match h : b with` passes on. -/
def stuckCases? (e : Expr) : MetaM (Option (Array Expr)) := do
  if let some app ← matchMatcherApp? e then return some app.alts
  let .const name _ := e.getAppFn | return none
  let some (.recInfo info) := (← getEnv).find? name | return none
  unless e.getAppNumArgs > info.getMajorIdx do return none
  let first := info.numParams + info.numMotives
  return some (e.getAppArgs.extract first (first + info.numMinors))

/-- The flags at the field `field` of `TorchLean.Op.Rule` of the rules that `rule`, a value of
`Option`, can be: none for `none`, the field of the rule for `some`, and for a match or a recursor
stuck on its discriminants (`stuckCases?`), as an arm of `TorchLean.Op.rule?` that reads a
capability, those of all its cases. The result is `none` if some rule or flag does not reduce to a
constructor. -/
partial def ruleFlags (field : Name) (rule : Expr) : MetaM (Option (Array Bool)) := do
  let rule ← whnf rule
  if rule.isAppOfArity ``Option.none 1 then return some #[]
  if rule.isAppOfArity ``Option.some 2 then
    let flag ← whnf (← mkProjection rule.appArg! field)
    return if flag.isConstOf ``Bool.true then some #[true]
      else if flag.isConstOf ``Bool.false then some #[false] else none
  let some cases ← stuckCases? rule | return none
  let mut flags := #[]
  for case in cases do
    let more ← forallTelescopeReducing (← inferType case) fun fields _ =>
      ruleFlags field (case.beta fields)
    let some more := more | return none
    flags := flags ++ more
  return some flags

/-- Whether every rule that `TorchLean.Op.rule?` can give the operator `op`, at a scalar and
capabilities that are variables, has `value` at the field `field` of `TorchLean.Op.Rule`
(`ruleFlags`), and there is such a rule. -/
def rulesSayAt (op : Expr) (field : Name) (value : Bool) : MetaM Bool := do
  let rule ← mkConstWithFreshMVarLevels ``TorchLean.Op.rule?
  forallBoundedTelescope (← inferType rule) (some 4) fun scalar _ => do
    let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return false
    let some flags ← ruleFlags field (mkAppN rule (scalar ++ #[ins, outs, op])) | return false
    return !flags.isEmpty && flags.all (· == value)

/-- Whether `holds` is true at each case (`every`), or at some case, of the operator `op` with the
attributes from position `start` on that are variables of a type that
`TorchLean.Roundoff.splitConstructors?` splits taken through each constructor, as the target side
of `bitcast`, which no input port reads. -/
def atCases (every : Bool) (holds : Expr → MetaM Bool) (op : Expr) (start : Nat) :
    Nat → MetaM Bool
  | 0 => holds op
  | fuel + 1 => do
    let arguments := op.getAppArgs
    for h : position in [start:arguments.size] do
      let argument := arguments[position]
      unless argument.isFVar do continue
      let domain ← inferType argument
      let some constructors ← TorchLean.Roundoff.splitConstructors? domain | continue
      let type ← whnfR domain
      let atConstructor (name : Name) : MetaM Bool := do
        let some (.ctorInfo info) := (← getEnv).find? name | return !every
        let head := mkAppN (.const name type.getAppFn.constLevels!)
          (type.getAppArgs.extract 0 info.numParams)
        forallTelescope (← inferType head) fun fields _ =>
          atCases every holds (op.replaceFVar argument (mkAppN head fields)) (position + 1) fuel
      return ← if every then constructors.allM atConstructor else constructors.anyM atConstructor
    holds op

/-- Whether the rules of the operator `op` say `value` at the field `field` at each case of its
attributes (`atCases`, `rulesSayAt`). -/
def rulesSay (op : Expr) (field : Name) (value : Bool) : MetaM Bool :=
  atCases true (rulesSayAt · field value) op 0 op.getAppNumArgs

/-- The sorts of the ports of the list `ports`, each `none` where a port's sort does not reduce to
a constructor, and none where the list does not reduce to its constructors. -/
def portSorts (ports : Expr) : MetaM (Array (Option Expr)) := do
  let ports ← try TorchLean.Roundoff.portList ports catch _ => pure #[]
  ports.mapM fun port => do
    try return some (← TorchLean.Roundoff.portParts port).1 catch _ => return none

/-- Whether one of the ports of the operator `op` holds the model's scalar
(`TorchLean.Port.Kind.isScalar`). A port whose sort does not reduce to a constructor, and a list
of ports that does not reduce to its constructors, hold none. -/
def holdsScalar (op : Expr) : MetaM Bool := do
  let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return false
  ((← portSorts ins) ++ (← portSorts outs)).anyM fun dtype => do
    let some dtype := dtype | return false
    return (← whnf (mkApp (mkConst ``TorchLean.Port.Kind.isScalar) dtype)).isConstOf ``Bool.true

/-- The constructor `operator` of the operator table, applied as `op` to the variables
`attributes` at the values `fixed` and the lengths `label`, as `TableSample` reads it, with the
certificates of `certificates` that claim something at each member of a family among its
attributes that are not proofs. -/
def tableSample (operator : Name) (certificates : Array Name) (fixed : List (Name × String))
    (label : List TorchLean.Roundoff.AttributeChoice) (op : Expr)
    (attributes : Array Expr) : Term.TermElabM TableSample := do
  let rule ← whnf (← mkAppM ``TorchLean.Op.isRuleAdmissible #[op])
  let #[ins, _] := (← whnf (← inferType op)).getAppArgs |
    throwError "the coverage check: {operator} is not an operator"
  let inputs ← portSorts ins
  let mut gradients := #[]
  for h : position in [:inputs.size] do
    if inputs[position].any (TorchLean.Port.isScalarAt · ``TorchLean.Port.Role.value) then
      gradients := gradients.push
        { kind := .backward, position? := if inputs.size == 1 then none else some position }
  let mut members := #[]
  for binder in attributes do
    if ← isProof binder then continue
    for (member, value) in ← familyMembers (← inferType binder) do
      let atMember := op.replaceFVar binder value
      members := members.push (member,
        ← certificates.filterM fun c => return !(← claimsNothingAt operator c atMember))
  let computes (op : Expr) : MetaM Bool := do
    return (← holdsScalar op) && !(← rulesSayAt op `numerical false)
  let numerical ← atCases false computes op 0 op.getAppNumArgs
  return { fixed, label, ruleless := rule.isConstOf ``Bool.false, numerical,
           surrogate := ← rulesSay op `surrogate true, gradients, members,
           matching := ← certificates.filterM (statesAt operator · op) }

/-- The values that the coverage check takes for the explicit `Nat` attributes of the registered
operator `constant` that a list of its ports depends on where `TorchLean.Roundoff.portList` reads
no list, as the order `k` of `Op.mulDivJet`, whose inputs are `List.replicate (3 * 2 ^ k) _`: the
two least values below `16` at which every premise about the attribute alone decides to `true`,
`2` and `3` for `2 ≤ k`. Each result gives one value to each such attribute; an attribute without
such a value stays a variable. -/
def tableConstructor.natSamples (constant : Expr) : MetaM (List (List (Name × Nat))) := do
  forallTelescope (← inferType constant) fun attributes type => do
    let unread ← (← whnf type).getAppArgs.filterM fun ports => do
      try
        discard <| TorchLean.Roundoff.portList ports
        pure false
      catch _ => pure true
    let mut samples : List (List (Name × Nat)) := [[]]
    for binder in attributes do
      let declaration ← binder.fvarId!.getDecl
      unless declaration.binderInfo.isExplicit do continue
      unless (← whnfR declaration.type).isConstOf ``Nat do continue
      unless unread.any (·.containsFVar declaration.fvarId) do continue
      let premises ← attributes.filterM fun premise => do
        let premiseType ← inferType premise
        return (← isProp premiseType) && premiseType.containsFVar declaration.fvarId &&
          !premiseType.hasAnyFVar (· != declaration.fvarId)
      let values ← (List.range 16).filterM fun value => premises.allM fun premise => do
        let statement := (← inferType premise).replaceFVar binder (toExpr value)
        try return (← whnfD (← mkDecide statement)).isConstOf ``Bool.true catch _ => return false
      if values.isEmpty then continue
      samples := samples.flatMap fun sample =>
        (values.take 2).map fun value => sample ++ [(declaration.userName, value)]
    return samples

/-! `tableConstructor.natSamples` on fixtures: `Op.mulDivJet`, whose inputs are
`List.replicate (3 * 2 ^ k) _` under the premise `2 ≤ k`, is read at `k = 2` and at `k = 3`;
`Op.cat`, whose inputs are mapped from a list, and `Op.relu` at no value. -/
run_meta do
  let fixtures : List (Name × List (List (Name × Nat))) := [
    (``TorchLean.Op.mulDivJet, [[(`k, 2)], [(`k, 3)]]), (``TorchLean.Op.cat, [[]]),
    (``TorchLean.Op.relu, [[]])]
  for (operator, expected) in fixtures do
    let samples ← tableConstructor.natSamples (← mkConstWithFreshMVarLevels operator)
    unless samples == expected do
      throwError "the coverage check: tableConstructor.natSamples reads {operator} at \
        {samples}, not {expected}"

/-- The binder positions of the explicit attributes of the constructor `operator` that occur in its
list of input ports, of a type that `#roundoff_coverage` takes through its constructors
(`TorchLean.Roundoff.splitConstructors?`): attributes the roles of its ports are mapped from, as
the exponent of `Op.pow`, frozen or live. -/
def roleAttributes (operator : Name) : MetaM (Array Nat) := do
  forallTelescope (← getConstInfo operator).type fun binders type => do
    let some ins := (← whnf type).getAppArgs[0]? | return #[]
    let mut found := #[]
    for h : position in [:binders.size] do
      let declaration ← binders[position].fvarId!.getDecl
      unless declaration.binderInfo.isExplicit && ins.containsFVar declaration.fvarId do continue
      if (← TorchLean.Roundoff.splitConstructors? declaration.type).isSome then
        found := found.push position
    return found

/-- The choices of `TorchLean.Roundoff.attributeChoices` at each way of taking the role attributes
of `operator` (`roleAttributes`) through their constructors, as `#roundoff_coverage` takes them. -/
def roleChoices (operator : Name)
    (choices : List (List (Nat × TorchLean.Roundoff.AttributeChoice))) :
    MetaM (List (List (Nat × TorchLean.Roundoff.AttributeChoice))) := do
  let roles ← roleAttributes operator
  forallTelescope (← getConstInfo operator).type fun binders _ => do
    let mut choices := choices
    for position in roles do
      let domain ← inferType binders[position]!
      let some constructors ← TorchLean.Roundoff.splitConstructors? domain | continue
      let ways ← TorchLean.Roundoff.constructorPaths domain constructors
      choices := choices.flatMap fun choice => ways.map fun (path, labels) =>
        choice ++ [(position, .constructor path labels)]
    return choices

/-- The constructor `operator` of the operator table as `TableSample` reads it, at each value of
the `Nat` attributes that its ports depend on (`tableConstructor.natSamples`) and each choice of
lengths of the list attributes that its ports are mapped from and of constructors of its role
attributes (`roleChoices`), with the certificates of `certificates` that claim something at each
member of a family among its attributes. -/
def tableConstructor (operator : Name) (certificates : Array Name) :
    Term.TermElabM (Array TableSample) := do
  let constant ← mkConstWithFreshMVarLevels operator
  let choices ← roleChoices operator
    (← TorchLean.Roundoff.attributeChoices constant (constructors := false))
  let values ← tableConstructor.natSamples constant
  (values.flatMap fun value => choices.map (value, ·)).toArray.mapM fun (value, choice) =>
    TorchLean.Roundoff.withAttributes constant choice
      (fixed := value.toArray.map fun (name, n) => (name, Syntax.mkNumLit (toString n)))
      (tableSample operator certificates (value.map fun (name, n) => (name, toString n))
        (choice.map (·.2)))

/-- Whether `NumericalCertificate.rangeTransfer?` reduces to `some` at a node of the operator
`op` with an entry whose `source` field reduces to `false`, so that the transfer derives the node's
range from its parents: `none` when `rangeTransfer?` does not reduce to a constructor, or reduces to
`some` and the `source` field does not. -/
def derivesRange? (op : Expr) : MetaM (Option Bool) := do
  let #[ins, outs] := (← whnf (← inferType op)).getAppArgs | return none
  let ports := mkApp (mkConst ``List [0]) (mkConst ``TorchLean.Port)
  let opOf (i o : Expr) := mkApp2 (mkConst ``TorchLean.Op) i o
  let inner := mkApp4 (mkConst ``Sigma.mk [0, 0]) ports
    (.lam `outs ports (opOf ins (.bvar 0)) .default) outs op
  let operator := mkApp4 (mkConst ``Sigma.mk [0, 0]) ports
    (.lam `ins ports (mkApp2 (mkConst ``Sigma [0, 0]) ports
      (.lam `outs ports (opOf (.bvar 1) (.bvar 0)) .default)) .default) ins inner
  withLocalDeclD `inputs (mkApp (mkConst ``Array [0]) (mkConst ``TorchLean.IR.Ref)) fun inputs => do
    let node := mkApp2 (mkConst ``TorchLean.IR.Node.op) operator inputs
    let transfer ← whnf (mkApp (mkConst ``TorchLean.NumericalCertificate.rangeTransfer?) node)
    if transfer.isAppOf ``Option.none then return some false
    unless transfer.isAppOf ``Option.some do return none
    let source ← whnf
      (mkApp (mkConst ``TorchLean.NumericalCertificate.TransferEntry.source) transfer.appArg!)
    if source.isConstOf ``Bool.true then return some false
    if source.isConstOf ``Bool.false then return some true
    return none

/-- The scalar elements. An operand whose element is a constructor argument, as those of `add`,
is a value port exactly at the scalar element. -/
def scalarElements : List Name :=
  [``TorchLean.Op.Element.scalar, ``TorchLean.Op.NumericElement.scalar]

/-- Whether the statement `type` leaves every argument of the constructor `operator` a variable at
its occurrence of the rule, no two the same, a proof the constructor takes, an element at the
scalar and a constructor at a role attribute (`roleAttributes`) excepted. A certificate at a
constructor of a role attribute covers the samples at that constructor alone (`statesAt`). -/
def fixesNoArgument (operator : Name) (type : Expr) : MetaM Bool := do
  let proofs ← forallTelescope (← getConstInfo operator).type fun binders _ =>
    binders.mapM fun binder => do isProp (← inferType binder)
  let roles ← roleAttributes operator
  let env ← getEnv
  forallTelescope type fun locals body => do
    let some ruleApp := body.find? (isRuleOf operator) | return false
    let arguments := (ruleApp.getAppArgs.back!.getAppArgs.zip proofs).zipIdx.filterMap
      fun ((argument, proof), position) =>
        if proof || scalarElements.any argument.isConstOf ||
            roles.contains position && argument.getAppFn.constName?.any env.isConstructor then
          none
        else some argument
    return arguments.all (fun a => a.isFVar && locals.contains a) &&
      arguments.toList.eraseDups.length == arguments.size

run_cmd do
  let env ← getEnv
  if env.header.isModule then
    throwError "the coverage check reads the bodies of definitions that are not exposed, which a \
      module does not import: run it in a file that is not a module"
  -- The routes of every imported module, wherever the registrations sit.
  let mut entries : Array TorchLean.Roundoff.CoverageEntry := #[]
  for module in env.header.moduleNames do
    let some index := env.getModuleIdx? module | continue
    entries := entries ++ PersistentEnvExtension.getModuleEntries
      TorchLean.Roundoff.coverageExtension env index
  let registered := entries.foldl (fun names entry => names.insert entry.operator) NameSet.empty
  let mut problems : Array String := #[]
  -- The routes that record one generated theorem describe it alike, and no two generated
  -- theorems have one statement.
  let mut described : Std.HashMap Name TorchLean.Roundoff.CoverageEntry := {}
  let mut statements : Std.HashMap Expr Name := {}
  for entry in entries do
    if entry.evidence.isAnonymous then continue
    match described[entry.evidence]? with
    | some first =>
      unless first.status == entry.status && first.reference == entry.reference &&
          first.budgetSize == entry.budgetSize && first.premiseCounts == entry.premiseCounts &&
          first.caveats == entry.caveats && first.primitives == entry.primitives &&
          first.usesIEEE == entry.usesIEEE && first.functions == entry.functions &&
          first.propagations == entry.propagations do
        problems := problems.push s!"the {entry.routeText} route of {entry.operator} \
          ({entry.scalar}, {entry.mode}) describes {entry.evidence} otherwise than the \
          {first.routeText} route of {first.operator}"
    | none =>
      described := described.insert entry.evidence entry
      let some info := env.find? entry.evidence | continue
      if let some other := statements[info.type]? then
        problems := problems.push s!"the generated theorems {other} and {entry.evidence} have \
          one statement"
      statements := statements.insert info.type entry.evidence
  let specifications ← liftTermElabM <| publicDefinitions isOperatorType
  let recorders ← liftTermElabM <| publicDefinitions isTapeConstructor
  for name in specifications ++ recorders do
    unless registered.contains name do
      problems := problems.push s!"{name} is not registered with #roundoff_coverage"
  let some (.inductInfo table) := env.find? ``TorchLean.Op |
    throwError "the coverage check: no operator table"
  -- The equation lemmas are named after the rule function, as `TorchLean.Op.rule?_relu` after
  -- `TorchLean.Op.rule?`.
  let rule := ``TorchLean.Op.rule?
  let stem := rule.getString! ++ "_"
  let lemmas := env.constants.toList.filterMap fun (name, info) =>
    match name, info with
    | .str space last, .thmInfo _ =>
      if space == rule.getPrefix && last.startsWith stem && isInCoverageRoots env name then
        some (last, info.type)
      else none
    | _, _ => none
  let configured := entries.filter fun entry =>
    entry.scalar == "configured" && entry.route.isSome
  let mut certified : Nat := 0
  let mut positions : Nat := 0
  let mut canonical : Nat := 0
  let mut unconditional : Nat := 0
  let mut aliases : Nat := 0
  let mut surrogates : Nat := 0
  let mut ranged : Array Name := #[]
  let mut unenclosed : Array Name := #[]
  for operator in table.ctors do
    -- An enclosure certificate speaks about a range transfer that derives a node's range.
    let derives ← liftTermElabM do
      let constant ← mkConstWithFreshMVarLevels operator
      (← TorchLean.Roundoff.attributeChoices constant).mapM
        fun choice => TorchLean.Roundoff.withAttributes constant choice fun op _ =>
          derivesRange? op
    if derives.contains none then
      problems := problems.push s!"{operator}: NumericalCertificate.rangeTransfer? or the \
        source field of its entry does not reduce at a node of it"
    let enclosures := (TorchLean.Op.certificates env operator).filter (·.kind == `enclosure)
    if derives.contains (some true) then
      ranged := ranged.push operator
      if enclosures.isEmpty then unenclosed := unenclosed.push operator
    else
      for entry in enclosures do
        problems := problems.push s!"{operator}: the enclosure certificate {entry.certificate} \
          belongs to no range transfer that derives a node's range"
    -- Every derivative certificate passed the check of `op_cert`. Those declared under
    -- `coverageRoots` count, and the ones that fix no argument may cover the gradients.
    let mut candidates : Array (Name × RuleFields × List Nat) := #[]
    for entry in TorchLean.Op.certificates env operator do
      unless entry.kind == `derivative do continue
      let some checked := TorchLean.Op.derivEntry? env entry.certificate |
        problems := problems.push s!"{operator}: the derivative certificate \
          {entry.certificate} did not pass the check of op_cert"
      unless isInCoverageRoots env entry.certificate do continue
      canonical := canonical + 1
      if checked.premises.isEmpty then unconditional := unconditional + 1
      let type := (← getConstInfo entry.certificate).type
      if ← liftTermElabM <| fixesNoArgument operator type then
        candidates := candidates.push
          (entry.certificate, ← liftTermElabM <| ruleFields type, checked.varying)
    let samples ← liftTermElabM <| tableConstructor operator (candidates.map (·.1))
    let gradients := samples.foldl (fun all sample => sample.gradients.foldl
      (fun all route => if all.contains route then all else all.push route) all) #[]
    let short := operator.getString!
    let rows := configured.filter (·.operator == operator)
    unless samples.all (·.ruleless) do
      unless ← liftTermElabM <| hasEquationLemma lemmas operator do
        problems := problems.push s!"{operator} has no equation lemma {rule}_{short}: a theorem \
          of that name, or that name followed by `_`, equating its rule"
      if samples.any (·.numerical) && rows.isEmpty then
        problems := problems.push s!"{operator} has a port of scalars and no route analyzed for \
          the configured scalar"
    -- The routes of the rows, apart from the attributes they are analyzed at.
    let routes := (rows.filterMap (·.route)).foldl (fun routes route =>
      let route := { route with fixed := [], choice := [] }
      if routes.contains route then routes else routes.push route) gradients
    let mut aliasCertified := false
    for entry in TorchLean.Op.certificates env operator do
      certified := certified + 1
      if entry.kind == `forward then continue
      let fields ← liftTermElabM <| ruleFields (← getConstInfo entry.certificate).type
      unless fields.jvp || routes.any (speaksAbout fields entry.inputs) do
        problems := problems.push s!"{operator}: the certificate {entry.certificate} speaks \
          about no route"
      if entry.kind == `prepared && fields.aliasRule && isInCoverageRoots env entry.certificate &&
          (← liftTermElabM <| certifiesAlias operator (← getConstInfo entry.certificate).type) then
        aliasCertified := true
    -- An alias rule, which the routes `alias backward` record, states its pullback in a
    -- `prepared` certificate (`certifiesAlias`): its structure ties it to no backward.
    if routes.any (·.kind == .aliasBackward) then
      aliases := aliases + 1
      unless aliasCertified do
        problems := problems.push s!"{operator}: its alias rule has no prepared certificate \
          under TorchLean/ that states its pullback at one node"
    -- At each sample with a rule whose backward is no surrogate, the certificates in all the
    -- value inputs together (their varying positions, or a mapped list of inputs) cover the
    -- gradients, and claim something at each member of a family among the attributes.
    for sample in samples do
      if sample.ruleless then continue
      if sample.surrogate then
        surrogates := surrogates + sample.gradients.size
        continue
      let values := sample.gradients.map routePosition
      let joint := candidates.filter fun (certificate, _, varying) =>
        sample.matching.contains certificate && (varying.isEmpty || values.all varying.contains)
      for (member, claiming) in sample.members do
        unless joint.any (claiming.contains ·.1) do
          problems := problems.push s!"{operator}: no derivative certificate claims anything at \
            {member}"
      for route in sample.gradients do
        positions := positions + 1
        let speaking := joint.filter fun (_, fields, inputs) => speaksAbout fields inputs route
        let label := { route with fixed := sample.fixed, choice := sample.label }.render
        if speaking.isEmpty then
          problems := problems.push s!"{operator}: its gradient {label} has no derivative \
            certificate of the canonical form in all its value inputs together that leaves its \
            arguments distinct variables"
        else if !sample.members.isEmpty && sample.members.all fun (_, claiming) =>
            !speaking.any (claiming.contains ·.1) then
          problems := problems.push s!"{operator}: the derivative certificates of its gradient \
            {label} claim nothing at any member of a family among its attributes"
  unless problems.isEmpty do
    throwError m!"the coverage check:\n{"\n".intercalate problems.toList}"
  let count (status : TorchLean.Roundoff.CoverageStatus) : Nat :=
    (configured.filter (·.status == status)).size
  logInfo m!"{specifications.size} operator specifications and {recorders.size} tape \
    constructors are registered with #roundoff_coverage. The {table.ctors.length} constructors \
    of the operator table have the equation lemmas and routes they need, and their {certified} \
    certificates speak about routes. {canonical} derivative certificates have the canonical \
    form, {unconditional} of them without domain premises, and each of the {positions} gradients \
    of their value inputs has one in all the value inputs together that leaves the operator's \
    arguments distinct variables and claims something at a member of each family among its \
    attributes, while the {surrogates} gradients of a surrogate backward need none. The \
    {aliases} alias rules have prepared certificates. Of the {configured.size} analyses for the \
    configured scalar, {count .proved} are proved, {count .conditional} conditional, \
    {count .unsupported} unsupported and {count .failed} failed. \
    {ranged.size - unenclosed.size} of the {ranged.size} operators whose range transfer derives a \
    node's range have an enclosure certificate, and these have none: \
    {", ".intercalate (unenclosed.toList.map (·.getString!))}."

end CoverageCheck

/-- The types of settings with defaults that are data, not options: each is filled in by the code
that builds it, and no user chooses its values. -/
def optionsData : List (Name × String) := [
  (`TorchLean.Backend.ReductionPolicy, "the reduction policy a transfer entry of a certificate \
    records"),
  (`TorchLean.CROWN.ReLU.Phase, "the phase of a ReLU that a CROWN trace records"),
  (`TorchLean.Cost.Term, "a term of the cost law that a chip's fit reports without a rate"),
  (`TorchLean.Einops.AxisKey, "an axis of a parsed einops expression"),
  (`TorchLean.IR.Choices.Accumulate, "the accumulation formats of an entry of the registry of \
    order choices, which a spec declares"),
  (`TorchLean.IR.Names.Phase, "the phase of an entry of the IR names registry"),
  (`TorchLean.IR.Names.Role, "the role of an entry of the IR names registry"),
  (`TorchLean.IR.Node, "a node of an IR graph, which the graph builders make"),
  (`TorchLean.LibTorch.Contents, "what the entries of a buffer of the CUDA tape stand for, which \
    the operator that made it says"),
  (`TorchLean.Op.OrderRule, "the rule of an entry of the registry of order choices"),
  (`TorchLean.Op.Ulps.Against, "the reference of a ULP column of the op table"),
  (`TorchLean.Op.Ulps.Precision, "the precision of the op table's bounds that a stored format \
    records"),
  (`TorchLean.Profiler.Direction, "the direction of a copy that a device's tracer records"),
  (`TorchLean.Profiler.Issue, "an issue that the profiler's analysis reports"),
  (`TorchLean.Roundoff.AttributeChoice, "the attribute choice of a roundoff route's name"),
  (`TorchLean.Roundoff.Observation, "an observation of a roundoff route"),
  (`TorchLean.Roundoff.RecordedOutcome, "an outcome that the roundoff coverage analysis \
    records"),
  (`TorchLean.Widget.PyTorchTranslator.Layer, "a layer of the PyTorch translator's report")]

run_meta do
  TorchLean.Options.check [`TorchLean] ["TorchLeanExamples"]
    ["README.md", "docs", "TorchLean", "languages"] (pages := ["home_page"])
    (tests := ["TorchLeanTest"]) (elsewhere := ["home_page/blueprint"]) (data := optionsData)
    (table? := (← IO.getEnv "TORCHLEAN_OPTIONS_TABLE").map System.FilePath.mk)

#lint only checkType deprecatedNoSince docBlame impossibleInstance nonClassInstance
  simpComm simpNF synTaut unusedArguments unusedHavesSuffices in TorchLean

#lint only checkType deprecatedNoSince docBlame impossibleInstance nonClassInstance
  simpComm simpNF synTaut unusedArguments unusedHavesSuffices in TorchLeanExamples.Zoo
