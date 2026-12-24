import VersoManual
import TorchLeanBlueprint.Roles

open Verso.Genre Manual

/-! Guide page: specs of single-GPU ML models: an MLP with sums in any order, a transformer block
with precision per layer and attention's promises, softmax rows, robustness, a PyTorch capture and a
Hugging Face model. -/

#doc (Manual) "Specs of Models" =>
%%%
tag := "specs-models"
file := "Specs-of-Models"
%%%

Every example on this page leads the same way: the model meets the spec, an implementation refines
it, so the implementation's results have the facts.

# An MLP With Sums in Any Order
%%%
tag := "specs-models-mlp"
%%%

A `4 → 8 → 8 → 1` network with ReLU, in binary32. Its spec leaves the order of every sum free and
keeps everything else as TorchLean's evaluator computes it:

```specSource "TorchLeanSpecExamples/MLP.lean"
/-- Sums in any order, partial sums in binary32, and every other choice TorchLean's evaluator
makes. -/
spec FreeOrder extends strict where
  sum_order = any
  accumulate = binary32

/-- `FreeOrder`, and each linear layer's sums within their family bound. -/
spec AnyOrder extends FreeOrder where
  for every matmul: require sums_within_family_bound

/-- **The MLP meets `AnyOrder`**: every run the spec allows has every linear layer's inner products
within their family bound, whatever order each sum takes. -/
theorem mlp_meets : graph meets AnyOrder := by spec_auto

/-- **TorchLean's evaluator on the CPU refines `AnyOrder`**: it runs every operator at its own
choice, which the spec admits, and returns a result on every input. -/
theorem evaluator_refines : AnyOrder.Refined graph (evaluator graph) :=
  evaluator_refined graph_runs (by decide +kernel)
    (satisfiable_of_runs graph_runs (completedChoice_empty admits_evaluator) rfl)
    admits_evaluator (fun a t _ _ => guard_of_assumesNothing rfl graph a t)
    (implRequired_of_asksNothing rfl graph _)
```

`mlp_meets` is the fact, in every order each sum may take. `evaluator_refines` is the CPU
implementation, and `evaluator_meets` in the same file puts the two together: every run of
TorchLean's evaluator has the fact. The tests also run the same network on a GPU under
`pytorch_cuda`, whose kernels fuse products into their sums, which `strict` forbids and PyTorch's
CUDA defaults allow, and check the run.

# A Transformer Block
%%%
tag := "specs-models-block"
%%%

One block with causal attention: the query, key and value projections and the attention in the
layer `attn`, the output projection in the layer `proj`. Its spec keeps the attention layer in
binary32 and the rest in bfloat16, lets attention run in two passes or online in blocks of 64 keys,
and asks for what attention promises:

```specSource "TorchLeanSpecExamples/TransformerBlock.lean"
/-- The attention layer in binary32 and the rest in bfloat16, attention in two passes or online in
blocks of 64 keys: how the block may run. -/
spec Mixed where
  dtype = bfloat16
  for layers attn: dtype = binary32
  algorithm = two_pass or flash 64

/-- `Mixed`, and attention's promises. -/
spec Block extends Mixed where
  for every attention:
    require weights ≥ 0
    require weights ≤ 1
    require causal
    require sum weights over keys within 0 of 1 when sum mask over keys ≥ 1
```

`algorithm` is fine print, and here it is the point: the two schedules compute the same weights
over the reals (`attentionWeights_real`), so every fact holds whichever one a run takes.
`block_meets` proves `Block` over the reals for every number of positions, every width and either
schedule, from the spec lemmas of attention's weights and of constant causal masks.

# Softmax Rows
%%%
tag := "specs-models-softmax"
%%%

Over the reals a softmax returns a probability distribution on each row, at every size. Under a
mask, every blocked entry is `0`, and a row whose mask allows an entry sums to `1`:

```specSource "TorchLeanSpecExamples/SoftmaxDistribution.lean"
/-- Each row a probability distribution over the keys its mask allows: weights in `[0, 1]`,
blocked keys at `0`, and rows with an allowed key summing to `1`. -/
spec Distribution where
  for every softmax:
    require out ≥ 0
    require out ≤ 1
  for every masked_softmax:
    require out = 0 when mask = 0
    require sum out over reduced within 0 of 1 when sum mask over reduced ≥ 1

/-- **A masked softmax's rows are distributions, at every size and under every mask**. -/
theorem masked_rows (rows keys : Nat) : (maskedRows rows keys) meets Distribution := by
  have tol : (Tolerance.abs 0 : Tolerance ℚ).test 1 1 = true := by decide +kernel
  have hruns := opGraph_runs (α := ℝ) (maskedSoftmax_check rows keys) (by rfl)
    (by simp [defaultValue, Port.read, Except.isOk, Except.toBool, pure, Except.pure])
  refine Description.meets_of_lines rfl (by rfl) (satisfiable_of_runs hruns
    (Description.choice_of_admitsEvery rfl (by rfl)) (by rfl)) fun l hl => ?_
  simp only [Distribution, Description.lineList, Description.blocks, List.flatten_cons,
    List.flatten_nil, List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl | rfl | rfl
  all_goals first
    | exact Description.LineOK.node _ _ _ _ _ [_]
        (List.forall_mem_singleton.2 <|
          .ofFree (softmax_out_cmp_real _ _ _) fun _ _ _ _ => trivial) (by rfl)
    | exact Description.LineOK.node _ _ _ _ _ [_]
        (List.forall_mem_singleton.2 <|
          .ofFree (masked_softmax_blocked_real _) fun _ _ _ _ => trivial) (by rfl)
    | exact Description.LineOK.node _ _ _ _ _ [_]
        (List.forall_mem_singleton.2 <|
          .ofFree (masked_softmax_rows_real _ _ _) fun _ _ _ _ => trivial)
        (by simp only [tol, Bool.and_true]; rfl)
```

A row whose mask allows nothing is all zeros, so the sum condition is stated with `when`.

# Robustness
%%%
tag := "specs-models-robust"
%%%

A small classifier, `Linear(2 → 3)`, ReLU and `Linear(3 → 2)`, keeps class `0` on a box around a
point. `robust` reads this through TorchLean's CROWN certificate checker:

```specSource "TorchLeanSpecExamples/Robustness.lean"
/-- Class `0` on every input within `0.01` of `(1, 0)` in each coordinate, by the certificate. -/
spec Robust where
  require robust 0.01 at cases

/-- **The classifier meets `Robust`**: every real input in the box gets class `0` in exact real
arithmetic on the exact weights. The kernel runs the certificate checker on the case, and its
soundness is `robust_of_check`. -/
theorem classifier_robust : classifier meets Robust := by
  have h : Certificate.robustCheck 0.01 cases classifier = true := by decide +kernel
  refine Description.meets_of_lines rfl (by decide +kernel) (satisfiable_of_runs
    (by decide +kernel) (Description.choice_of_admitsEvery rfl (by decide +kernel)) rfl)
    fun l hl => ?_
  simp only [Robust, Description.lineList, Description.blocks, List.flatten_cons,
    List.flatten_nil, List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at hl
  subst hl
  exact ⟨fun _ _ _ _ => trivial, robust_of_check h (fun a t => Robust.assumedInput classifier a ∧
    Robust.allowed classifier a t)⟩
```

The statement is about the network evaluated in exact real arithmetic on the exact values of its
binary32 weights, at every real input in the box. It says nothing about a rounded run.

# A PyTorch Capture
%%%
tag := "specs-models-pytorch"
%%%

PyTorch's `Linear(4 → 3)` then ReLU, captured with `torchlean.verify(model, x, export=...)`, and
the same layers built in Lean with PyTorch's weights. One spec serves both:

```specSource "TorchLeanSpecExamples/PyTorchCapture.lean"
/-- **The Lean model meets the MLP's spec `MLP.AnyOrder`.** -/
theorem model_meets : model meets (MLP.AnyOrder) := by spec_auto
```

The file then checks PyTorch's run with
`check "TorchLeanSpecExamples/PyTorchCapture/linear_relu.json" against MLP.FreeOrder`, which
recomputes it from its recorded input and weights. The weights and the input are on a grid where
every product and partial sum is exact in binary32, so every order gives PyTorch's words. The check
covers this capture only.

# A Hugging Face Model
%%%
tag := "specs-models-hf"
%%%

`python -m torchlean.hf` builds a model from its `config.json` on fake tensors, with no checkpoint
read, exports its graph through TorchLean's PyTorch importer and writes a base spec from the
configuration. For a one-layer configuration shipped with the tests it wrote:

```specSource "TorchLeanSpecExamples/HuggingFace.lean"
/-- What the configuration says about the model's computation. -/
spec Base where
  dtype = binary32
```

You edit a base spec like any other. Every scope of `Base` names nodes of the graph, which the file
checks, and the tests run the graph under `Base` on TorchLean's evaluator and check the run against
it.
