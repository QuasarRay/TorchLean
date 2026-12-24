---
# layout: home
description: "Tensor programming, machine learning and scientific computing in Lean 4, with proofs."
---

<section class="home-intro">
  <div class="home-intro-copy">
    <p>When AI writes most of the code, the part people should write and read is the spec. A TorchLean spec says what a computation may do and what must hold, in the words PyTorch, JAX and other frameworks already use. Every run and every kernel, whoever wrote it, can be checked against it.</p>
    <p>
      TorchLean is an open-source framework for tensor programming, machine learning and
      scientific computing in Lean 4. We're interested in writing ML algorithms in Lean,
      running them on CPUs and GPUs and proving properties about the same definitions.
    </p>
    <p>
      We've also been working on bringing models written in other frameworks into Lean.
      We now support computations from PyTorch and JAX, as well as StableHLO and ONNX,
      through a common intermediate representation.
    </p>
  </div>

  <figure class="home-overview">
    <video
      src="{{ '/assets/media/figures/torchlean-overview.mp4' | relative_url }}"
      poster="{{ '/assets/media/figures/torchlean-overview.jpg' | relative_url }}"
      aria-label="Features of TorchLean: a model in Lean, a shape error caught before the model runs, its training speed next to PyTorch and JAX, the GPUs it runs on, the shared IR and StableHLO import, floating-point bounds, your own operators, and the theorems behind them."
      controls muted playsinline preload="metadata"></video>
    <figcaption>Figure 1. Features of TorchLean.</figcaption>
  </figure>

</section>

<figure>
  <img src="{{ '/assets/media/figures/stack.svg' | relative_url }}" width="100%" alt="Programs written in Lean, PyTorch, JAX, StableHLO or ONNX, any tensor program and not only ML, become one graph of the TorchLean IR. Lean loops (every op, any scalar type, proved), kernels generated from Lean or LibTorch on NVIDIA, AMD and the CPU run it. Any property can be proved about that IR, for example specifications, floating-point bits and error bounds, neural network verification and verified autograd, and every theorem passes Lean's kernel and the five other kernels of lake check --paranoid (leanchecker-paranoid, lean4lean, nanoda, con-leche and con-ron), with AnTT as an optional extra.">
  <figcaption>Figure 2. A program of registered operators becomes one graph. We run it in three ways and
  prove things about it once.</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/media/figures/importers.svg' | relative_url }}" width="100%" alt="How many operators of each source TorchLean imports: 186 of PyTorch's 193 core ATen operators, 209 of JAX's 303 primitives, 102 of 120 StableHLO operations and 126 of 209 ONNX operators. Of the JAX primitives that it doesn't import, 37 communicate between devices, and of the StableHLO operations 10 do.">
  <figcaption>Figure 3. How much of each framework's own list of operators we import. We refuse the
  others by name.</figcaption>
</figure>

<section class="home-specs" markdown="1">

## Writing specs

Specs of TorchLean's programs are written in [SpecLib](https://github.com/lean-dojo/SpecLib), whose
[`Repos/TorchLean`](https://github.com/lean-dojo/SpecLib/tree/main/Repos/TorchLean) reads
TorchLean's graphs, models and captured runs.
TorchLean runs a program under settings (`run p under S on cuda x`), says which kernel takes each
step (`#explain`) and checks a recorded run. A spec says those settings, and what must hold of every
result, in words.
Most specs need a preset and six words: `spec … extends`, `dtype`, `accumulate`, `for`, `require`
and `assume`. Here a chain of two matrix products keeps its values and its partial sums in
bfloat16, and asks that every entry be within the error bound that every order of its sum meets:

```lean
spec Bounded extends strict where
  dtype = bfloat16
  for every matmul: accumulate = bfloat16
  for every matmul: require sums_within_family_bound

/-- **With bfloat16 partial sums, each product is within its family bound.** -/
theorem narrow_bounded : chain meets Bounded := by spec_auto
```

`strict` is TorchLean's evaluator bit for bit, and `pytorch_cuda`, `jax_tpu` and the other presets
are what each framework does by default. A program meets a spec once, by proof, and an
implementation then only shows that it refines the spec, by a proof, a certificate or a check of
each run. The same spec checks a recorded run (`check "run.json" against S`) and configures one
(`run p under S on cuda x`). [Writing Specs]({{ '/blueprint/Writing-Specs/' | relative_url }}) in
the guide goes through the examples, from tensors and scientific computing to models, kernels and
runs. [The words page](https://github.com/lean-dojo/SpecLib/blob/main/Repos/TorchLean/docs/SPECS.md) lists every
word of the language with its meaning, the
[spec cards](https://github.com/lean-dojo/SpecLib/blob/main/Repos/TorchLean/docs/CARDS.md) state key
claims of 31 papers and prove or refute them, and
[connecting another language](https://github.com/lean-dojo/TorchLean/blob/main/docs/FRONTEND.md)
says what a producer in any language writes.

A library with verified kernels plugs in from its own repository, and nothing in TorchLean names it. A
kernel written in Lean registers with `@[kernel op]`, on the proof that it computes what the operator
allows at the choice it claims, or without one, and then every run that uses it is checked. A kernel
that runs on a device comes with a backend of its own (`run … on yours`), whose kernel table says what
each kernel honors and what backs it: a proof, a proof about a Lean model of it, or a check of each
run. `#explain` shows which kernel each step takes and why.

<figure>
  <img src="{{ '/assets/media/figures/any-verifier.svg' | relative_url }}" width="100%" alt="A model enters TorchLean as one IR graph with its spec. A kernel library in its own repository registers its Lean kernels with a theorem that each honors the choice it claims, or adds a backend with a kernel table for the kernels it runs on a device, and TorchLean's run picks among them by evidence. Facts proved once about the program then hold of the kernel's runs.">
  <figcaption>Figure 4. How a library of verified kernels plugs into TorchLean.</figcaption>
</figure>

</section>

<section class="home-highlights" markdown="1">

## Features

- **Tensor Programming** In `Tensor α s`, `α` is the type of each entry and `s` is the shape.
  For example, `Tensor Float [4, 2]` is a matrix with four rows and two columns. Since the shape
  is part of the type, Lean checks the dimensions when we compose operations. We store the entries
  in a row-major buffer chosen by `Storage α`, with a proof (`size_eq`) that there's exactly one
  entry per coordinate. Indexing, broadcasting, reshaping and linear algebra are generic in the scalar
  type, and the
  [tensor library]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
  works on its own, without any neural network.
  Einsum and FFTs work for any scalar type too. Each operation is defined by what its entries are,
  and our Lean loops are proved to compute them, whichever scalar you pick.
- **Machine Learning** We compose layers with `nn.Sequential![...]` and train the resulting model
  with SGD, Adam, AdamW, Muon, SOAP or any of the other optimizers we've implemented as pure
  functions on tensors, or with L-BFGS. On a GPU, every optimizer's update runs on the device. The
  library includes MLPs, CNNs, ResNets, transformers such as BERT, T5 and ViT, encoder-decoder
  Transformers, VAEs, GANs, diffusion models, graph networks over edge lists (GCN, GraphSAGE and
  GAT), Fourier neural operators and DeepONets, classical
  models such as decision trees, SVMs and Gaussian mixtures, and
  [reinforcement learning]({{ '/blueprint/Modern-Architectures-and-Applications/Reinforcement-Learning/' | relative_url }})
  with MDPs, bandits, DQN and PPO. See
  [training]({{ '/blueprint/Machine-Learning-and-Training/' | relative_url }}) and
  [modern models]({{ '/blueprint/Modern-Architectures-and-Applications/Modern-Models/' | relative_url }}).
- **Automatic Differentiation** For $$f : \mathbb{R}^n \to \mathbb{R}^m$$, the JVP is
  $$Df(x)\,v$$ and the VJP is $$Df(x)^\top w$$. TorchLean computes both, along with `grad`,
  `jacrev`, `jacfwd`, `hessian`, `hvp`, and input-directional derivatives of any order through
  nested dual numbers. A loss can also contain input derivatives of a model
  (`autograd.Model.jetRef`), computed by a forward-mode interpreter over the operators of the
  session that runs the loss, so a physics-informed loss trains on the GPU.
  For a checked graph with derivative certificates at each node, we've proved that the two
  passes agree with the Fréchet derivative in Mathlib and its adjoint over the reals
  (`TypedGraph.jvpChecked_eq_fderiv` and `TypedGraph.vjpChecked_eq_fderiv`). We also prove that
  running the reverse pass with nested dual numbers gives the corresponding higher derivatives
  (`tangent_backprop_eq_fderiv`). For built-in operators we prove the adjoint formula wherever the
  hypotheses of the derivative rule hold. We specify surrogate gradients such as the
  straight-through estimator separately. You can use `op_deriv` for your own backward pass. See the
  [autograd proofs]({{ '/blueprint/Automatic-Differentiation/Autograd-Proofs/' | relative_url }}).
- **Intermediate Representation** We represent a computation as a graph of operations. Each
  constructor of `TorchLean.Op` specifies the types of its inputs and outputs. `Graph.check` accepts exactly
  the well-formed graphs (`Graph.check_ok_iff`), models lower into the IR with `IR.lowerForward`,
  and the autograd tape records the same operators through the same rules. Typed programs add
  casts, calls and structured control flow on top of graphs. Transformations such as
  `IR.Graph.withLeftFold` come with theorems: over ℝ, a graph that evaluates gives the same outputs
  with every reduction set to the left fold (`IR.Graph.eval_withLeftFold_real`). See
  [operator semantics]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/' | relative_url }})
  and the [IR]({{ '/blueprint/Intermediate-Representations-and-Compilers/' | relative_url }}).
- **One Graph** Every model becomes a graph of registered operators, whichever framework it came
  from. We can fuse a chain of operators into one kernel (in binary32 and binary64), drop values after
  their last use or compute them twice to save memory, and each of these comes with a theorem that the
  graph's value stays the same, down to the last bit. [Graphs]({{ '/graphs/' | relative_url }})
- **Framework Interoperability** You can import a PyTorch model through `torch.export` or FX
  (including supported ATen backward operators) and a JAX function through its Jaxpr. We also
  import StableHLO modules as text or bytecode from JAX, TensorFlow and PyTorch through
  `torch_xla`, as well as the static subset of ONNX. Once we have the graph, we can type-check
  it, run it in TorchLean, compare the outputs bit for bit with the original framework on the
  same inputs and apply our theorems about graphs and programs. Safetensors files are read and
  written in Lean, and name maps load the Hugging Face (PyTorch and Flax) checkpoints of GPT-2,
  BERT and LLaMA and the MLX checkpoints of GPT-2 and LLaMA into TorchLean models. `@torchlean.compile` on a PyTorch module or a PyTorch
  or JAX function checks the captured graph while PyTorch or JAX still executes it, and
  `PyTorch.emit` writes an IR graph back out as a PyTorch module. Each importer reports unsupported operations by name.
  It's one Python package, `pip install -e languages/python`, and `@torchlean.compile` on
  a module is enough to get started. There's also an optional bridge for Rust, through Charon and
  Aeneas. See
  [checking a captured computation]({{ '/examples/verify/' | relative_url }}),
  [importing StableHLO]({{ '/examples/jaxpr/#importing-stablehlo' | relative_url }}) and
  [PyTorch, JAX and StableHLO]({{ '/blueprint/PyTorch-JAX-and-StableHLO/' | relative_url }}).
- **Numerical Analysis** We use [FloatLib](https://lean-dojo.github.io/FloatLib/) to run computations
  in any IEEE binary format and prove bounds on rounding errors. For a function written once over
  any scalar from the operations it supports, `roundoff` proves an error bound in every IEEE
  format for finite inputs and no overflow,
  and `#roundoff_check` puts that bound next to the actual error at chosen inputs. We make the reduction order explicit since floating-point addition isn't associative.
  We support left folds, pairwise trees, blocks, strided lanes and compositions of these.
  For each we prove coverage and depth bounds so we can apply the error bound for ordered sums.
  In TorchLean the order of a sum is part of the program, and every order has a tree whose depth
  goes into the error bound.
  We've also proved that `TorchLean.Reveal` recovers the reduction tree from the outputs of
  a sum when the implementation adds along a binary tree. On an A100, for example, the results
  we measured for one binary32 entry of a cuBLAS matrix product with 1,024 terms were consistent
  with a tree of depth 36. See
  [floating-point semantics]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
  and the [numerical runtime example]({{ '/examples/numerical-runtime/' | relative_url }}).
- **GPU Execution** We use LibTorch with CUDA on NVIDIA GPUs and ROCm on AMD GPUs. ATen evaluates
  the model operators and we compile kernels generated from Lean with NVRTC or hipRTC.
  TorchLean keeps its own differentiation tape, chooses the backward operations and manages
  the saved tensors. A structurally recursive
  function over an inductive type becomes, through `Fold.of`, a fold that runs level by level on
  the GPU, with a proof that the fold computes the function on every tree of fewer than $$2^{64}$$
  nodes. We test with five CUDA toolkits from 12.6 to 13.5 on an A100, and 36 of the 37 GPU
  checks we ran on an AMD Instinct MI355X pass.
  Our proofs cover the generated kernel expressions. We still rely on the GPU compiler,
  driver and hardware to execute them correctly.
  Running sums, sorts and scatters have kernels of our own that keep the declared order.
  I timed eleven programs and ten training steps against PyTorch, JAX and others on an A100. We match
  eager PyTorch on most of them, JAX compiles the whole step and is quite a bit faster, and the long
  running sum is rather embarrassing.
  [Performance]({{ '/performance/' | relative_url }}) has all of them.
  See [GPUs]({{ '/cuda/' | relative_url }}) and the
  [installation guide]({{ '/installation/' | relative_url }}).
- **Custom Operators** `custom_op` declares an operator from its formula on one scalar. From that
  declaration we get the formula at every scalar type, a layer with its gradient on the autograd
  tape (for one or two arguments), an IR operator, a GPU kernel with a proof that it computes the
  formula (when the formula uses only arithmetic, `fma`, comparisons and `if`) and, with one more
  import, its roundoff bound. Derivative rules can also be given explicitly.
  [Define your own operator]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
  walks through it.
- **Neural Network Verification** Given a network $$f_\theta$$, an input region $$\mathcal{X}$$
  and a property $$P$$, we want $$\forall x \in \mathcal{X},\ P(f_\theta(x))$$. TorchLean
  implements interval bound propagation (IBP) and CROWN over graphs of registered operators, with
  soundness theorems. A query written outside Lean is checked by recomputing its CROWN bounds in
  exact rational arithmetic, and `Certificate.CROWNQuery.isTextAccepted_sound` proves that an
  accepted query's inequalities hold for every real input in its box.
  We can also take the proof of a complete verifier and check it exactly. An accepted certificate
  gives a theorem about the network over the reals, and another about every run in binary32. See
  [verification]({{ '/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/' | relative_url }}) and
  [proofs of complete verifiers]({{ '/examples/verification/#proofs-of-complete-verifiers' | relative_url }}).
- **Knowing What We Trust** Every piece of native code says why it's trusted and, when there is one,
  which Lean function it's supposed to compute, and the lint fails if one doesn't say why. That's
  [the trust ledger](https://github.com/lean-dojo/TorchLean/blob/main/docs/TRUST_BOUNDARIES.md#the-trust-ledger).
  The theorems themselves are checked by Lean's kernel, and they pass `lake check --paranoid`, which
  replays every one through five more independent kernels: `leanchecker-paranoid`, `lean4lean`,
  `nanoda`, `con-leche` and `con-ron`. For yet another opinion there's
  [AnTT](https://github.com/anthropics/rattle/tree/main/antt), an independent proof assistant that
  translates Lean's proofs. I ran it on all 14,807 of our theorems, and its fast kernel accepts
  14,017 of them. It's entirely optional.
- **Mathematical Foundations** We've also used these definitions to formalize universal approximation of Lipschitz functions on a compact interval by
  one-hidden-layer ReLU networks, linear convergence of gradient descent with a small enough step
  on strongly convex objectives with a Lipschitz gradient, algorithmic stability, differential
  privacy, self-supervised objectives, and Cholesky and QR factorizations. See
  [mathematical foundations]({{ '/blueprint/Mathematical-Foundations-of-Machine-Learning/' | relative_url }}).

</section>

<section class="home-research" markdown="1">

## Research questions

A lot of the mathematics we use in ML assumes exact real arithmetic. In practice we train
models in mixed precision, apply compiler optimizations and run different kernels depending on
the hardware. Much of our work on TorchLean has been motivated by trying to understand how
these choices affect the algorithms we implement.

- How do we reason about the implementation of an ML algorithm rather than only its mathematical
  formulation?
- How do we establish correspondence between specifications, intermediate representations and
  executable implementations?
- How do rounding, precision and kernel implementation affect training and inference?
- Can formal verification help identify bugs or guide the development of more reliable ML
  software?
- How can we use Lean to explore mathematical properties of modern ML architectures?

Along the way we've found bugs in PyTorch, JAX, tinygrad, Python and libraries from NVIDIA
and AWS. We've collected examples and Lean proofs in the [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }}).

I also write about some of the experiments and proofs in more detail on my blog,
[TorchLean Verified Examples](https://robertboy18.github.io/TorchLean-Verified-Examples/), if you
want to try more :)

</section>
