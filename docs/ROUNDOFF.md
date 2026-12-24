# Runtime approximation and roundoff analysis

We start with error bounds for individual operators and combine them to bound the error in a
forward or backward pass. See the [worked example](../TorchLean/Verify/Roundoff/README.md).

File names that do not start with `TorchLean/` are relative to `TorchLean/Verify/Roundoff`.

The theorems here bound the forward and backward error of a runtime computation against its real
specification under stated local operator assumptions and tolerances: a runtime value is mapped
into `ℝ` and compared with the value of the specification. The graph theorems compose local bounds
over typed graphs. They have no MLP, convolution or attention case, since an architecture is a
composition of nodes. A native path such as CUDA or LibTorch is covered only where a theorem
connects its behavior to one of these approximation relations.

## Error models

The `NF` bounds and the `Roundoff` bounds are two error models.

- `NF` rounds with `Flocq.round` after every primitive, to a grid without an upper exponent bound,
  so it has no overflow, infinity or NaN. Its bounds are absolute budgets per primitive, composed
  over graphs. `Rounded format` is its instance on the grid of a binary format, a rounded-real
  model distinct from Lean's `Float32`.
- `Roundoff` analyzes a configured IEEE format, where a result can overflow, so its routes carry
  finiteness premises, and its bounds are absolute or mixed (absolute and relative) errors.

`IEEE754.toRounded` connects them: a finite configured add, sub, mul, div, fma, sqrt or max reads
as the `Rounded format` operation (`IEEE754.toRounded_add` and its companions), so an evaluation
with finite intermediates is, step by step, the same evaluation in `Rounded format`.
`UniversalApproximation.toReal_hingeFun` composes these steps.

The coverage analyses below run at three scalars: the configured binary values of
`TorchLean.Tensor.ConfiguredBinary` ("the configured scalar"), Lean's native `Float32`, and the
rounded reals `Rounded .binary32` (the backend "rounded FP32"). [FLOATS.md](FLOATS.md) describes
the three and the theorems that relate them.

## Files

- `Tolerance.lean`, `TorchLean/Verify/Roundoff.lean`: tolerances (`ApproxTol`), the scalar
  predicate `ApproxScalar` and the tensor predicate `ApproxTensor`, each at a real budget; a
  tolerance is the budget it evaluates to.
- `ApproxTensor.lean`: `ApproxTensor` and `Tensor.maxAbs` lemmas that turn scalar absolute-error
  bounds into forward-error bounds on whole tensors.
- `Rounding.lean`: the bound for one rounded multiplication (`ApproxScalar.round_mul`). Rounded
  addition uses FloatLib's `add_error` directly.
- `Constants.lean`: the square root of a count that overflows its scalar format while the root is
  representable (`toReal_sqrtNat_of_overflow`).
- `Elementary.lean`, `InverseTrigonometric.lean`: `tan`, `exp2`, `logb`, `asinh`, `acosh`, `atanh`,
  `atan`, `asin`, `acos` and `atan2` of configured binary values, each the real function rounded
  once.
- `Grid.lean`: nearest-even rounding to the grid of a binary format (`roundAt`), its gaps near one
  and its underflow error.
- `RoundSigned.lean`: FloatLib's `roundSigned` is the rounding of a real given by its comparisons
  with rationals (`roundSigned_eq_roundAt`), and its infinity at or above the overflow threshold.
- `TorchLean/Verify/Floats/IEEE754/Expressions.lean`: binary-format `Expr` evaluation rounds each
  real operation (`FiniteEval`).
- `TorchLean/Verify/Floats/IEEE754/Reductions.lean`: a forward-error bound that holds for every
  valid reduction tree.
- `TorchLean/Verify/Floats/IEEE754/Family.lean`: the bounds of the reduction family, every order of
  a sum at once (the section on sums in any order below).
- `TorchLean/Verify/Floats/IEEE754/Mixed.lean`: partial sums in any accumulator format and dot
  products with fused and rounded products (the section on accumulation formats below).
- `Graph/`: graph composition and the readings of its bounds on executable programs.
  - `Forward.lean`, `Backward.lean`, `Tangent.lean`: forward, reverse and tangent composition.
  - `Autograd.lean`: `GraphRuns`, which reads these bounds on the executable autograd graphs that a
    program records at `ℝ` and at a runtime scalar.
  - `Program.lean`: `Certifies`, which records the approximation graph with the program and lowers
    the three together.
  - `Route.lean`: the operator routes that give the nodes of a `Certifies` graph.
  - `Eager.lean`: `TapeApprox`, which bounds the values of the eager CPU tapes that `Tape.apply`
    records at `ℝ` and at a runtime scalar, node by node, from the same forward routes.

  The caller supplies these routes: TorchLean constructs none for an operator.
- `NF/`: `NF` operator bounds and their reverse-graph composition (`NF.backprop_approx`).
- `NF/Layers.lean`, `NF/MLP.lean`, `NF/CROWN.lean`: linear-layer, MLP and CROWN/IBP box bounds.
- `Analysis.lean`, `Analysis/Fold.lean`, `Analysis/Mixed.lean`, `Analysis/Rules.lean`,
  `Analysis/Rules/`, `Analysis/Routes.lean`, `Analysis/Coverage.lean` and `Analysis/Coverage/`:
  tensors in FloatLib's `roundoff`.
- `TorchLean/Verify/Roundoff/Coverage/`: analyses of registered operator and composite routes, and the bound
  theorems generated by successful analyses, by family.
- `Analysis/`: the rules of `roundoff` for tensors, and the vector bounds of softmax, log-softmax,
  cross-entropy and blocked online softmax attention that the coverage theorems use.
- `Analysis/CustomOp.lean`: in a file that imports it, `custom_op f` also declares `f.mixedError`,
  the `roundoff mixed theorem` of the formula in every IEEE format, and registers it as a
  `roundoff_rule`, so the analysis of a computation that applies `f` uses it. A formula outside the
  analysis has no bound.
- `OnlineSoftmax/Real.lean`: online softmax equals the two-pass value over `ℝ`, and the real
  algebra of its error bounds.
- `OnlineSoftmax.lean`: the rounding error of online softmax for every scalar with its error laws.
- `OnlineSoftmax/Configured.lean`: those bounds at the configured values of every IEEE format and at
  the rounded reals, and the bounds against the weights the schedule stores.
- `OnlineSoftmax/FDeriv.lean`: the stored backward of `Op.scaledDotProductAttention` is the adjoint
  of the derivative of its real forward at every mask, schedule and scale
  (`Op.scaledDotProductAttention_prod_backward_eq_adjoint`).
- `OnlineSoftmax/Binary32.lean`: those bounds evaluated in `binary32` at 4096 and 16384 keys, and
  the tactic `softmax_bound` that evaluates them at any sizes.
- `Analysis/SoftmaxReplay.lean`: softmax and its pullback, with their exact-rational replay
  branches.
- `Analysis/SoftmaxReplay/Binary32.lean`: `binary32` inputs on which softmax and its pullback take
  their replay branches, and the values they return there.
- `Analysis/SoftmaxShift.lean`: the exponentials of stable softmax sum to at least one.
- `TransformerBlock.lean`: a per-token bound between `Arithmetic.block`, the rounding schedule of
  the op-table pre-normalization transformer block, and the exact block.
- `TransformerBlock/Nearest.lean`: that bound under nearest rounding in any IEEE format.
  `TorchLeanExamples/Models/Sequence/GPT2BlockBound.lean` evaluates it at GPT-2 small in `binary32`
  and `binary64`.
- `TransformerBlock/Ops.lean`: its real `layerNorm`, `softmax`, `attention`, `heads` and `block` as
  forwards of op-table operations, and `nearest_block_eq_forward`: the op-table block run at
  `Rounded format` reads as `Arithmetic.block` under nearest rounding, so the bound covers it.
- `OptimizerContract.lean`: `optim.Contract` and `runApprox_of_stepStreamApprox` over any finite
  gradient stream.
- `Analysis/Recovery.lean`: sigmoid, tanh and power slopes enclosed in certified rational intervals.
- `RL/`: RL backups in executable IEEE semantics, runtime-checked finiteness, the PPO ratio, the
  enclosures of the real returns and advantages by the interval diagnostics, and the states of a
  computed environment's rollout under a Lipschitz exact step (`RL/Rollout.lean`, which also shows
  that a step contract alone bounds no rollout).

## Tensors in `roundoff`

`Analysis.lean` registers TorchLean's tensors with FloatLib's `roundoff` analysis. It reads a
tensor entry at a coordinate and carries a step bound through tensor folds and index loops
(`Analysis/Fold.lean`). General operators go through the coordinate lemmas registered in
`Analysis/Rules/`: `Tensor`, `Movement`, `Broadcast`, `Reduction`, `ReduceOrder`, `Ordering`,
`Elementwise`, `Power`, `Literal`, `Products`, `Composite`, `NormalizedRows`, `Update`, `Scan`,
`Softmax`, `OnlineSoftmax`, `Convolution`, `Native`, `Fields`, `Complex` and `Autograd`, and the
modules described below.

### Native scalars, fields and online softmax

`Analysis/Rules/OnlineSoftmax.lean` registers the hand bounds of `OnlineSoftmax.lean` for the
online softmax iterators at the configured values, the rounded reals and native `Float32`. The
native rules take the `expf` of `Float32` under the analysis' contract and `HostExpLaw`.

`Analysis/Rules/Native.lean` reads, as the configured binary32 operations of their imports, the
native `Float32` operations that `Numeric.HostFloat` defines through FloatLib's model, `hypot` and
`copysign`, and core's `maximum` and `minimum` of finite values. It reads `HostFloat.ofRat`, the
rational cast of `Float32` and `Float`, as the configured conversion of the rational. A native cast
of index data is read as core's `ofNat` of it, and a native quotient by a nonzero count, as in means
and average pools, as the configured quotient of the import by the count.

`Analysis/Rules/Fields.lean` reads a field of a pair that a definition computes at `Float32` or
`Float` (`native_field_rules`), such as the sine and cosine of `PositionalEncoding.sinCos`, as the
field the definition builds.

### Complex functions and powers

`Analysis/Rules/Complex.lean` reads each part of FloatLib's complex functions as a scalar operation
of the parts of the argument (`complexRe`, `complexIm`). It bounds that part, at the complex number
of a pair of exact finite scalars that is regular and off the branch cut, as one rounding of the
part of the principal value. The transcendental coverage of the operator table imports it for
`Op.complexUnary`.

The derivatives of `asin`, `acos`, `asinh` and `acosh` apply the reciprocal square root to computed
values. The rules bound it at parts whose errors sum to less than the modulus of their value `w`,
by one rounding and the variation of the exact reciprocal square root there
(`norm_rsqrtExact_sub_le`). So the configured jvp and backward of `Op.complexUnary` at these four
functions are conditional on those errors.

The module reads FloatLib's complex power the same way (`complexPowRe`, `complexPowIm`), at a base
other than zero and off the cut, where FloatLib certifies the result (`ExecComplex.powCertified`),
for the forward of `Op.complexPow` and its pullback to the exponent. Its derivative in the base,
`w z ^ (w - 1)`, applies the power to the computed `w - 1`. The rules of the power at exponent
parts with errors add one rounding to the variation of the power there (`norm_cpow_sub_cpow_le`),
so the configured jvp and pullback to the base of `Op.complexPow` are conditional on the
certificate and the finiteness of the computed exponent.

The power of the rounded reals, which takes `NF.checkedRealPow`, rounds the real power once
wherever the base is nonnegative or the exponent is an integer (`Analysis/Rules/Power.lean`), so
the rounded forward and pullback of `Op.pow` are conditional on that domain.

### Inverse trigonometric functions and autograd

`Analysis/Rules/InverseTrigonometric.lean` bounds the configured `atan`, `asin`, `acos` and `atan2`
of exact finite operands as one rounding of the real function, on its domain. It bounds the same
functions of the rounded reals, which round the real functions of `InverseTrig ℝ` once, with no
domain premise.

`Analysis/Rules/Autograd.lean` registers the compiler replacement of the graph evaluator (`eval` is
`evalFast`) and the pack lemmas of the tensor and gradient contexts and of the saved reverse pass,
so the analysis reads indexed forward and saved reverse execution through their source programs.

### Reduction orders

`Analysis/Rules/ReduceOrder.lean` covers reductions in an order other than the left fold
(`Tensor.ReduceOrder`). It reads an entry of each of the following in an order as the order's fold
(`reduce_sum_apply_eq_fold` and the other `_apply_eq_fold` theorems): `Tensor.reduce` for a sum,
product, maximum or minimum, `Tensor.contract`, `Tensor.cumprod`, a sum or average `Tensor.pool`,
and the batched matrix product `Tensor.matmulCommonBatch`, whose two theorems
(`Tensor.matmul_apply_eq_fold`, `Tensor.matmulCommonBatch_apply_eq_fold`) are in
`TorchLean/Tensor/Reduce/Order/Matmul.lean`, since the dot products of `Op.dots?` read them too.
These are program rewrites one priority below the left-fold reads of the same operators, which read
an entry in the left fold as the operator's own loop.

For a finite sum in every format of the configured binary family on an IEEE descriptor, the module
proves the absolute and mixed bound `((1 + u) ^ d - 1)` times the sum of the absolute values, where
`d` is the depth of the order's tree:

- `⌈log₂ n⌉` for `pairwise` from a zero start, where the root adds the balanced tree's sum to
  zero exactly (`abs_pairwise_sum_zero_sub_le`, `abs_fold_pairwise_sub_sum_le`), and
  `⌈log₂ n⌉ + 1` from any other start. Every entry of a sum, mean, contraction, matrix product,
  pool or cumulative sum starts from zero, so the generated `pairwise` routes have the exponent
  `⌈log₂ n⌉`, and rounded reals `max ⌈log₂ n⌉ 1`, since a single rounded real need not lie on the
  format's grid (`abs_rounded_pairwise_sum_zero_sub_le`). A nonzero start costs one level more
  than the balanced tree over all `n + 1` leaves at every count from three on that is not a power
  of two;
- the depth of the blocks for `blocked w`;
- for a given tree, its depth, under the premise that it covers the count.

The orders built with `split`, `stride`, `halving` and `reverse` have no rows of their own, and the
coverage modules do not analyze them. An operation with an `_ofTree_tree` theorem
(`Tensor.reduce_ofTree_tree`, `Tensor.contract_ofTree_tree` and the others that
`TorchLean/Tensor/Reduce/Order.lean` lists; `cumprod`, `cummax`, `cummin` and the adaptive pools
have none) is, at any order, the operation at `ofTree` of the order's tree at the reduced count. A
caller can rewrite with that theorem and apply the `ofTree ?tree` row, with the depth at most
`ReduceOrder.depthBound` (`ReduceOrder.depth_tree_le`). The row's premise `isCover` at that tree is
`isCover` at the original order (`ReduceOrder.isCover_ofTree_tree`), which `rfl` proves at every
count when every outer order of the composition is built in. An `ofTree t` as an outer order is
checked at its count, where `t` may leave out the start value.

The import of a native `Float32` sum in an order is the configured sum of the imports when that sum
is finite, so the native backend gets the same bound. On finite entries a maximum or minimum in
such an order has the real value of the left fold, whose analysis applies; the stored values can
differ in the sign of a zero.

The coverage modules analyze `reduce`, `mean`, `contract`, `matmul`, `scaledMatmul`, `pool`,
`cumsum`, `cumprod`, `cummax` and `cummin` in the orders `pairwise`, `blocked ?width` and
`ofTree ?tree` as well as in the left fold. The order sites of the layers, the attention operators
and the losses are analyzed in the left fold, their default. The forwards of the sums, means,
contractions, matrix products, sum and average pools and cumulative sums in those orders carry the
depth. So does the forward of a scaled matrix product there: an entry of
`Attention.scaledMatmul.products` is `Attention.scaledMatmul.slice` on the batch slices
(`Attention.scaledMatmul.products_apply`), the computed value of its checked fold is the order's sum
of the products (`checkedAdd_fold_fst`, in `Analysis/Rules/Products.lean`), and its replay is the
left fold's. Its pullbacks and tangent are the left fold's in every order, so their rows in an order
have the default rows' evidence.

Compiled code replays the attention cotangents with less exact arithmetic than their definitions
write, with the same values: a replayed row of the score cotangent forms each column's
coefficients once, a weighted product whose factor has the zero tree only checks that its
operands encode, and a weighted value sum leaves out the terms whose weight has the zero tree
(`weightedProductCoefficients?_eq_fast`, `weightedValueCoefficients?_eq_fast` and
`replayVecBackwardCoefficientsRow?_eq_fast`, `@[csimp]` theorems). The rules read the definitions.

A finite product of `n` entries in such an order rounds `n` times, as the left fold does. It
therefore has the left fold's relative error `(1 + u) ^ n - 1` in every order, and an absolute
error from underflow that the order's tree accumulates (`productBudget`). The native `Float32`
product gets the same bound, and the forwards of a product reduction and of a cumulative product in
those orders carry it.

A running maximum or minimum in such an order is the input at the index the order selects
(`Tensor.cummax_fst_apply`, `Tensor.cummin_fst_apply`, at every order), with the input's error
there. At a configured binary format that index is the left fold's
(`ConfiguredBinary.cummax_eq_leftFold`, `ConfiguredBinary.cummin_eq_leftFold`). For the rounded
reals `Rounded .binary32` that input is read through `Rounded.val` as a stored input, so their
running maximum and minimum are proved in every order too.

The rounded reals' sums and products in such an order have the same bounds with the underflow term
`η` of each rounding, since `Rounded` keeps no representability invariant:

- a sum is within `((1 + u) ^ d - 1) · (|start| + ∑ |value i|) + n · (1 + u) ^ d · η` of the left
  fold (`abs_rounded_ordered_sum_sub_le`, from the bound `abs_fold_round_add_sub_sum_le` of a real
  fold with each addition rounded, which the transformer block's sums also use);
- a product has the left fold's relative error and the absolute error of `productBudget`
  (`abs_rounded_ordered_prod_sub_le`, from `mixedError_fold_mul`, of which the configured product
  rule is the finite case).

A rounded real is never a NaN, so the IEEE maximum and minimum of rounded reals are the real `max`
and `min` (`val_maximum_rounded`, `val_minimum_rounded`). Their folds in such an order have the
value of the left fold (`val_rounded_ordered_maximum`, `val_rounded_ordered_minimum`), and so has
their largest magnitude `Tensor.maxAbs` (`val_maxAbs_rounded`, an instance of `obs_maxAbs`, as the
configured `toReal_maxAbs` is).

### Dot-product accumulations

Two accumulations of a dot product have bounds of their own, stated over any carrier with a real
reading and the local error of each step, with the configured IEEE formats as instances.

- **Fused trees.** A tree whose step adds a value or fuses a product into the running sum, with a
  value at one side of every node (`TorchLean/Tensor/Reduce/FusedDot.lean`; a node joining two
  products would round twice), is within `((1 + u) ^ d - 1) · S + n · (1 + u) ^ d · η` of the
  exact sum, where `S` is the sum of `|x|` and `|x · y|` over its leaves and `n` its number of
  nodes. The entry of FloatLib's reproducible matrix product `BlockedDot.kernelEntry`, which
  chains fused multiply-adds from zero in blocks of width `w` (32 in the matrix product), is such a
  tree (`FusedDot.eval_kernelTree`), and `IEEE754.abs_kernelEntry_sub_le` is its bound, at a
  positive width, with IEEE fused multiply-add and addition at every format of the configured
  binary family.
- **Wide accumulation.** A dot product whose products are rounded in one format, converted to a
  wider one, summed there from zero in any order and converted back once
  (`TorchLean/Tensor/Reduce/WideSum.lean`) is within
  `((1 + u) ^ 2 (1 + v) ^ d - 1) · ∑ |aᵢ · bᵢ| + (n (1 + u) (1 + v) ^ d + 1) · η` of the exact dot
  product, where `u` and `v` are the unit roundoffs of the two formats and `η` is the underflow
  error of the narrow one (`IEEE754.abs_fold_wide_sub_le`, at every pair of configured IEEE
  formats where the wide one holds every value of the narrow one).

In both, only the result needs to be finite. A sum from a start value whose real value is zero
needs no coverage premise either: `ReduceOrder.abs_fold_sub_sum_le`
(`TorchLean/Tensor/Reduce/ZeroStart.lean`, any carrier) bounds it by the depth of the order's tree
in any order, also where lanes or blocks each start from zero and the start value is at several
leaves, and `IEEE754.abs_fold_add_sub_sum_le` is its instance at the configured IEEE formats.

With Lean's `Float32`, the import of the blocked dot product run with `Float32.fma` is the
configured binary32 entry over the imports when that is finite (`IEEE754.ofFloat32_kernelEntry`),
and a native sum in an order has the real value of the configured sum of the imports when that is
finite (`Roundoff.toReal_ofFloat32_fold_add`). So both bounds hold of the native computations
(`IEEE754.abs_float32_kernelEntry_sub_le`, `IEEE754.abs_float32_fold_add_sub_sum_le`,
`TorchLean/Verify/Floats/IEEE754/Native.lean`). Lean's conversions between `Float32` and `Float`
are opaque, so the wide accumulation has no native instance.

### Sums in any order

A spec that leaves the order of a sum free allows every result some order computes.
`Tensor.ReduceOrder.family allowed n step start` (`TorchLean/Tensor/Reduce/Family.lean`) is that
relation, as a FloatLib `Spec`: the fold of the `n` entries in each order that `allowed` admits.
Specs use three choices of `allowed`: the orders that cover the count (`(·.Covers n)`), every order
(`fun _ => True`, the start value at any number of leaves), and one order. The fold in an admitted
order is a member (`refines_family`), more orders allow more (`family_mono`), and over a
commutative monoid every member from zero is the sum (`family_refines_sum`). In floating point the
family has several members: in binary32 the entries `1`, `2^24` and `-2^24` sum from `+0` to `0`
in the left fold and to `1` pairwise. `certificate` and
`coversCertificate` check a claimed result with the order that computed it by one fold.

Two bounds hold of every member at once, at exponent `n` whatever the order, in every format of the
configured binary family on an IEEE descriptor, for finite results:

- `IEEE754.family_within_sum`: an order that covers the entries, from any start value, is within
  `((1 + u)^n - 1) (|start| + A)` of `start + Σ xᵢ`;
- `IEEE754.family_within_sum_zero`: any order, from a start value whose real value is zero, is
  within `((1 + u)^n - 1) A` of `Σ xᵢ`, whatever the number of leaves that read the start value.

Both are FloatLib refinements at `Level.within` into the exact sum, under the premise
`SumBudget n A`: the entries read as `x` and `Σ |xᵢ| ≤ A`. Every input meets it at its own
readings (`SumBudget.self`). Only the result needs to be finite. The left fold has depth `n`, so the
exponent is the worst case over the family; a single order keeps the bound at the depth of its
tree (`IEEE754.abs_fold_add_sub_le`, `IEEE754.abs_fold_add_sub_sum_le`).

The zero-start bound rests on one theorem over any carrier,
`ReduceOrder.abs_fold_sub_sum_le_count` (`TorchLean/Tensor/Reduce/Prune.lean`): under
`ReduceOrder.SumLaws`, the laws by which a sum keeps its reading when its tree is rearranged,
dropping the start leaves keeps the reading of the fold (`SumLaws.sameReading_prune`), and the tree
that is left has `n` leaves. `IEEE754.laws_add` proves the laws for rounded addition, and the
record bounds of `TorchLean/Verify/Reveal/Bound.lean` use the same laws.

An entry of `reduce .sum`, of the sum inside `mean`, of `contract`, of `matmul`, of a sum or
average `pool` and of `cumsum` is, in every order, a fold from zero (`reduce_sum_apply_eq_fold` and
the other `_apply_eq_fold` theorems), so `family_within_sum_zero` bounds each entry of every result
`Op.allowed` allows, with no theorem per operator.

### Accumulation formats and fused multiply-add

Frameworks leave two more freedoms to a sum: the format each partial sum is kept in (JAX's
`preferred_element_type`, the cuBLAS compute type), and whether a product and the sum that adds it
round once (LLVM's `contract`, nvcc's `-fmad`). Both are relations here, so a spec can allow them.

- **Relational folds.** `ReduceOrder.foldRel order n step start`
  (`TorchLean/Tensor/Reduce/Relational.lean`) is the fold of an order with a step relation in place
  of a step function: each node may return any result `step x y z` allows. The ordinary fold is
  the case `f x y = z` (`foldRel_iff_fold`), and `ReduceOrder.familyRel` is the relational family
  over the orders a spec admits (`familyRel_fn` gives back `family`).
  `ReduceOrder.accumulate admits add` is the step of the key `accumulate`: each partial sum is the
  sum in some format `admits` admits, chosen per partial sum. `any` admits every format that holds
  the dtype, one format gives the ordinary step (`accumulate_eq_iff`), and `a or b` admits either
  (`accumulate_or`).
- **The count bound for relational folds.** Only a local error of each step is needed. At an order
  that covers its `n` entries, `ReduceOrder.abs_foldRel_sub_le_count` gives
  `((1 + v)^n - 1) (|s| + Σ |xᵢ|) + n (1 + v)^n ε`, and `abs_foldRel_sub_sum_le` the bound at the
  depth of any order from a zero. At exponent `n` for every order from a zero,
  `abs_foldRel_sub_sum_le_count` also needs `ReduceOrder.StepLaws`, so that start leaves can be
  dropped; `ReduceOrder.abs_fold_sub_sum_le_count` is its case for a step function. Rounding a
  partial sum into another format need not keep it even next to a zero, so a step that picks a
  format per partial sum is bounded at the depth of its tree, or at `n` where the order covers.
- **IEEE formats.** A format that extends the dtype has a unit roundoff and an underflow error no
  larger than the dtype's (`IEEE754.unitRoundoffAt_le_of_extends`), so every admitted accumulator
  has the dtype's local error (`IEEE754.roundedSums_local`), and
  `IEEE754.abs_foldRel_roundAt_sub_le_count` is the count bound at the dtype's `u` and `η` for every
  choice of formats. The evaluator's own sum is a member, with every partial sum in the dtype
  (`IEEE754.foldRel_toReal_fold`).
- **Fused and rounded products.** A `FusedDot.Witness n` is the tree of one dot product over leaves
  that are a zero, the start value, a term whose product is formed and rounded (`value i`) or a term
  whose factors go into a fused multiply-add (`pair i`). `Witness.Admissible` (decided by
  `admissible?`) asks each term once, the start value once when there is one, and no node with two
  pairs. `FusedDot.Dot β γ` is the arithmetic, with operands in `β` and partial sums in `γ`, and
  `Dot.eval` the dot product along a witness. `Dot.family` is the set of results over the witnesses
  a spec admits: those that follow an order (`Witness.Follows`) when fma is allowed, and the rounded
  ones among them when it is not, which leave only the order's fold (`Dot.family_rounded`).
  `FusedDot.Dot.abs_eval_sub_le` bounds every witness at once, within
  `((1 + u) (1 + uMul) (1 + v)^d - 1) (|s| + Σ |aᵢ bᵢ|) + k (1 + u) (1 + v)^d ηMul`
  `+ m (1 + u) (1 + v)^d ε + η` of `s + Σ aᵢ bᵢ`, with `d` the depth, `m` the nodes and `k` the
  rounded products of the witness. The product error is asked only at the value leaves and the
  fused multiply-add only at the pairs, and neither `η` nor `ηMul` needs a sign.
  `WideSum.abs_fold_sub_le` keeps its own proof; its statement is the case of the witness of an
  order. `IEEE754.abs_eval_native_sub_le` (one format) and
  `IEEE754.abs_eval_wide_sub_le` (narrow operands, wide partial sums) are the IEEE instances.

In binary32 the dot product of `(1 + 2^-12, -1)` and `(1 + 2^-12, 1)` along the reverse left fold
is `2^-11 + 2^-24` with both products fused and `2^-11` with both rounded, so a spec that allows fma
allows a result that a spec that forbids it refutes.
`Op.allowedWith fused C` reads the accumulate and fma coordinates of the choices: at a plain choice
it is `Op.allowed`'s run, and restricted to plain choices it is `Op.allowed`
(`Op.allowedWith_plain`). `Op.dotSpec` (`TorchLean/Tensor/Op/Dot.lean`) is the reading at
`Op.contract` and `Op.matmul`: each entry of the output is its dot product along a witness that
follows the call's order, with products fused only where the choice allows fma and all its partial
sums in one format of the choice's accumulate list (the result's own when the list is empty); at
the other operators it is the run at the choice. `Op.invokeDot` computes one member
(`Op.invokeDot_sound`).

### Revealing the order of an external kernel

These bounds hold for a fold in a given order. `TorchLean/Verify/Reveal/` finds the order of a
kernel whose order is not written in Lean from its results on probe inputs, after FPRev (P. Xie,
Y. Gao, Y. Wang and J. Xue, arXiv:2411.00442). A probe of the entries `i` and `j` holds a large
value at `i`, its negation at `j` and units at some other entries, so the result counts the units
added outside the smallest subtree that holds both, and those counts give the tree. A reveal then
checks the result of every probe against the tree it found (`Probe.check`) and gives no record when
one differs.

For a fold in Lean the reconstruction is proved. `reveal_fold` gives the tree of the fold's order
up to the order of children and without its start leaves, which add zero units to every probe, and
`Binary.reveal_fold` gives it for the binary formats in FloatLib's model with the probe values of
`TorchLean/Verify/Reveal/Native.lean` (`fits_binary32` and the other `fits_` theorems). That the
fold's results pass `Probe.check` is not proved, so a fault in the check would refuse a record, not
give a wrong one.

For a kernel outside Lean the outcome is a record (`TorchLean.Reveal.Record`) of what was run, for
one result of one call shape:

- `Record.order` is its tree as `ReduceOrder.ofTree`, with the start value beside a shallowest
  leaf.
- The column `depth` is the depth of that order, the `d` of the bound above. It is the depth of the
  tree in the column `treeDepth`, or one more when every leaf is at one depth
  (`Record.depth_withStart`); the record writes it beside `⌈log₂ (n + 1)⌉`.
- The column `covers` says whether the bound applies: the order reads each entry once and the tree
  has no node of more than two children.

`Record.abs_fold_sub_le` proves the bound at the record's depth: when a record has the tree of an
order `o`, padded or not, a finite fold of rounded addition in `o` from a finite zero is within
`((1 + u) ^ d - 1) · ∑ |value i|` of the sum. It is the instance at rounded addition of
`Record.abs_fold_sub_sum_le`. That theorem's carrier is any type read by a real function, and its
addition must have the local error `v · (|x| + |y|) + ε`, commute, keep the reading of the other
operand at a zero and read its result from the readings of its operands, each wherever the results
satisfy a predicate `ok`, such as finiteness, that the start value satisfies and that a result
passes to its operands. Its bound adds `n · (1 + v) ^ d · ε` for `n` entries.

A record has limits that its bound inherits:

- A kernel may add zeros that no probe sees, such as the padding of a block, so it may run a deeper
  tree than its record shows, with the same sum when those terms are zeros.
- A step that adds more than two terms at once shows as a node of more than two children, which
  the record lists with its first entry, size and arity, and for which `covers` is false.
- A kernel that loses the units of the probes in another way, such as a binary16 sum that flushes
  its least subnormal to zero, shows the same node, so the node says that the results fit such a
  step, not that the kernel takes one.
- The bound of a tree of binary additions does not cover such a step, which may align the terms to
  the largest and drop their low digits; it needs an error law of its own.

`torchlean reveal_order` and `#reveal_order` reveal a kernel at several counts, and
`TorchLeanExamples/Reveal/orders.tsv` holds the records of the example kernels of
`TorchLeanExamples/Reveal/Order.lean` and `TorchLeanExamples/Reveal/kernel.py` on one GPU and one
CPU at the counts 1 to 64 and 1024.

### Broadcast backward

`Analysis/Rules/Broadcast.lean` bounds an entry of `Tensor.broadcastBackward`, the sum over the
broadcast axes that the backward of a broadcast and of a matrix product takes, by tracked partial
sums. For the configured scalar the sum is finite. For native `Float32` the import of the sum is
the binary32 sum of the imports when that is finite, so the same bound holds. For the rounded reals
each addition adds half an ulp at its real sum, with no finiteness premise.

### Normalization

Layer normalization, batch normalization over batch statistics and group normalization divide the
centered values by a detached scale before squaring them, `Tensor.normalizationScale`, as one
normalization of fibers (`Normalization.normalizedFibers`, group normalization on its grouped view
`Shape.groupedView`, which is irreducible, so that the analysis keeps the view's shapes abstract).
`Analysis/Rules/Composite.lean` bounds the error of that scale by the largest error among the
centered values and `sqrt |epsilon|`, absolute and mixed. It also reads a statistic broadcast back
along the kept axes at its reduced shape. The scale that `Normalization.normalizedRows` casts to the
shape of the rows, in the JVP and backward kernels of layer and batch normalization, is read at the
reduced shape too. We register Mathlib's `Equiv.apply_symm_apply`, so in the sums of
`Normalization.normalizedRows` along a row, a statistic broadcast back along the row is read at the
coordinate of the row. The largest magnitude in the scale of RMS normalization is exact on finite
entries.

`Analysis/Rules/NormalizedRows/` bounds each normalized value and each inverse standard
deviation of `Normalization.normalizedRows` as one function of its rows: from rows whose entries
have absolute errors, `roundoff` infers an absolute bound on each, and from rows with mixed errors a
mixed one. Absolute and mixed analysis apply these bounds in the JVP and backward kernels of layer
and batch normalization instead of analyzing the statistics of a row at every entry they read. The
rounded reals, which have absolute analysis only, have such absolute bounds on their rows too.
`TorchLean/Verify/Roundoff/Coverage/Layers/LayerNorm.lean`, which analyzes these kernels, is the only
coverage module that imports these rules.

### Rules for particular operators

Several rule modules serve the routes of a few operators, and only the coverage modules of those
operators import them.

- `Analysis/Rules/Update.lean` reads an entry of `Tensor.set x i value` at `j` as `value` where
  `i = j` and as the entry of `x` elsewhere, at every shape and scalar, once the update has
  unfolded to its buffer. `TorchLean/Verify/Roundoff/Coverage/Training.lean`, which analyzes the tabular
  update `RL.Tabular.update`, is the only coverage module that imports it.
- `Analysis/Rules/Scan.lean` reads an entry of the states, adjoint states and tangents of the
  selective scan as the fold over the steps up to it
  (`TorchLean/Tensor/Layers/StateSpace/Fold.lean`), and an entry of a coefficient gradient through
  a match on whether the coefficient is shared, at every shape and scalar.
  `TorchLean/Verify/Roundoff/Coverage/Indexing/Signal.lean`, which analyzes `Op.selectiveScan`, is the only
  coverage module that imports it.
- `Analysis/Rules/ImportedReads.lean` reads an entry of a producer stuck on its outer extent `k` at
  `k - 1 + 1` also when the read is imported into another carrier first, as the native read of the
  log-softmax tangent `LogSoftmax.innermostJVP` is, where the producer does not unfold.
  `TorchLean/Verify/Roundoff/Coverage/TensorComposites/Softmax.lean` and, for the native pullback of
  `Op.softmax` on its fibers, `TorchLean/Verify/Roundoff/Coverage/Layers/Softmax.lean` are the coverage
  modules that import it: for the native tangent of `Op.multiheadAttention` the analysis of the
  restated read exceeds the heartbeat budget.
- `Analysis/Rules/ValueLearning.lean` reads the greedy value `RL.ValueLearning.maximum` of an
  action-value vector as the left fold of `Context.maximum` over its entries, at every action count
  and scalar, where its `match` on the count and the values does not reduce, as for the row
  `Tensor.unstack q nextState` of the tabular target `RL.Tabular.qLearningTarget`.
  `TorchLean/Verify/Roundoff/Coverage/Training.lean` is the only coverage module that imports it.

### Native magnitudes, slopes and softmax

`Analysis/Rules/NativeErf.lean` reads the import of the native error function of `Float32` and
`Float` (FloatLib's `Model.erf` at the word's value, `TorchLean/Tensor/ConfiguredBinary/Erf.lean`)
as the configured error function of the import, for every input, proved from Lean's logical models
of the two carriers. Its rules are global, so every route that applies the native error function
uses them: native `Tensor.erf`, `Op.erf` and the exact `Op.gelu .none`, whose coverage modules
(`Pointwise/Transcendental.lean`, `Elementwise/Activation.lean`) import it.

`Analysis/Rules/NativeAbs.lean` reads the import of the native absolute value (`Float32.abs`) of a
value of finite import as the absolute value of the import, finite, for every input.
`Analysis/Rules/NativeMaxAbs.lean` reads `Tensor.maxAbs` of native values of finite import as the
left fold of the real `max` over the absolute values of the imports of the entries, from `0`, at
every shape and storage, the native instance of `obs_maxAbs`; it reads the scale of the native
cosine loss and RMS normalization. Both register their rules `scoped` in
`TorchLean.Roundoff.NativeMagnitude`, active only in the coverage modules that open it, those of the
operators that apply them: `Elementwise/Arithmetic.lean`, `Elementwise/Transcendental.lean`,
`Losses/Regression.lean`, `TensorComposites/Loss.lean` and `TensorComposites/Normalization.lean`
under `TorchLean/Verify/Roundoff/Coverage/`, and `Layers/LayerNorm.lean`, which imports the last, for
`Op.batchNorm` alone, whose native forward reads its safeguard through them. Active for every route
there, they would turn the native forward of `Op.layerNorm` from unsupported to over the heartbeat
budget.

`Analysis/Rules/NativeSlope.lean` reads the slope of the sigmoid and of tanh that the native
backward recovers with `enclosedSlope?` when its checked arithmetic loses range. Over every IEEE
host format that slope is finite and is the exact slope at the rationals of the input and the seed
rounded once (`hostFloat_enclosedSlope`), so in native `Float32` it is within half a unit in the
last place of the slope at the imports. The module also registers `native_decode_float32`, the
native decoding of a coefficient as the host's conversion of its rational.
`TorchLean/Verify/Roundoff/Coverage/Elementwise/Sigmoid.lean` and `Elementwise/Activation.lean`, the coverage
modules of `Op.sigmoid`, `Op.tanh`, `Op.silu` and `Op.gelu`, are the ones that import it. The native
backward routes of these operators are read up to the host contracts of `Float32.exp`, and under
those contracts their analysis exceeds the heartbeat budget. The module also reads the power slope
that the native pullback of `Op.pow` recovers with `enclosedPowerSlope?`: it is finite and is the
slope `e * (x ^ (e - 1) * g)` at the rationals of the base, exponent and seed rounded once
(`hostFloat_enclosedPowerSlope`), so it is within half a unit in the last place of the slope at the
imports. `Elementwise/Arithmetic.lean`, the coverage module of `Op.pow`, imports it privately, so
that the modules that import that one neither load nor apply these rules.

`Analysis/Rules/NativeSoftmax.lean` reads the native softmax pullback: a coordinate that
`Softmax.vecBackward` replays over exact rationals at native `Float32` weights, upstream values and
anchor of finite import is their centered contraction rounded once to binary32, within half a unit
in the last place of the contraction at the imports. It also states the bound of the native weights
at any coordinate of the vector, as the mean of the ordinary pullback reads them in a loop, where
the bound at a pair `(i, ())` does not apply. `TensorComposites/Softmax.lean`,
`Indexing/Masking.lean` and `Layers/Softmax.lean` under `TorchLean/Verify/Roundoff/Coverage/`, the coverage
modules of `Tensor.softmaxBackward`, `Op.maskedSoftmax` and `Op.softmax`, import it privately.

## Coverage

### `#roundoff_coverage`

`Analysis/Coverage.lean` defines `#roundoff_coverage`, which analyzes the routes that
`Analysis/Routes.lean` reads from the code of a declaration. The statements it generates and the
contracts they take are in `Analysis/Coverage/Statements.lean`, and the analysis of a route, its
composition from the propagation theorems of its callees and the recorded routes in
`Analysis/Coverage/Analysis.lean`. The modules under
`TorchLean/Verify/Roundoff/Coverage/` run it on every registered operator, tape constructor and tensor
composite, family by family, and declare one theorem for each statement. When a route has the
same statement as a theorem already available in the module or its imports, the coverage pass
records and reuses that theorem instead of declaring a duplicate. It treats propagation theorems
the same way. Composite proofs apply the reused theorems and record the primitive and propagation
results on which they depend. A module whose routes or propagation theorems repeat those of another
imports it, as the operators of the table import the tensor functions they apply.

A build records what each analysis found in the directory `roundoff-routes` of the build directory:
the theorem, or for a route that got none, its status and reason. A later build of the
module takes the record instead of analyzing the route again, as long as the Lean version, FloatLib,
Mathlib, the modules of `TorchLean/Verify/Roundoff/` (the analysis's own code among them), the
options and the definitions that the route computes with are those of the record; a build with
`-K compiledCoverage=true` sets an option of its own, so it never takes the records of a build
without it, nor the other way (each replaces the other's). The kernel checks the theorem of a record
again, after the propagation theorems of the module that its proof applies, which the record keeps
too. Nothing checks a failure, so its record is used only while more of what the search reads is
also the same: the statements of the registered rules, the registered extensions, the propagation
theorems that the module and its imports declare, what FloatLib's analysis reads to prepare its
rules (unification hints, changes to the instance table, the module's reducibility attributes), and
the simplification lemmas, congruence lemmas and instances with their priorities. A failure taken
from its record spares a search. When an input outside its key changes, or a fresh analysis would
finish within its heartbeat budget where the recorded one did not, the route keeps its recorded
status (unsupported or failed) and reason, without a theorem, until a build analyzes it again; no
statement becomes stronger. A route taken from its record, with a theorem or a failure, does not
take the macro scopes its analysis took, so a statement analyzed after it can name its bound
variables otherwise than in a build that analyzed every route. With `TORCHLEAN_ROUNDOFF_FRESH` set,
no record is read.

### Scalars and host contracts

A theorem for the configured scalar holds over an arbitrary format and takes the hypothesis that
the format is IEEE, or the scalar's storage, only where its proof uses it, so one without that
hypothesis also holds at OCP's E4M3, whose encoding is not IEEE.

Lean declares the C library functions of `Float32`, `exp` to `round`, as opaque, so no law reads
them. A route for native `Float32` takes a contract for each (`hostFunctions` in
`Analysis/Coverage/Statements.lean`) as a premise: the import of the result is within budgets of the
function's real model on a domain, the accuracy that the host library documents. A route that
fails under these contracts keeps its outcome without them.

A function that the declaration takes as a parameter gets a contract for each scalar the same way,
read through `NF.val` for `Rounded .binary32`. Its arguments are scalars, tensors, vectors
`ι → α`, pairs of these and data without the scalar, such as the exponent of `Frexp.ldexp`, which
the model takes as it is. A reference that passes the model data computed from a rounded value
depends on the rounding and is conditional.

An entry `every M` registers every public function of the modules `M` and under it whose value is
the scalar or a tensor and that no earlier coverage records.
`TorchLean/Verify/Roundoff/Coverage/Training.lean` registers the functions of `TorchLean/NN/RL/` and
`TorchLean/NN/Optimizer/` this way, with one entry each:

```lean
#roundoff_coverage
  reinforcement := every TorchLean.NN.RL
  optimizer := every TorchLean.NN.Optimizer
```

### Functions outside the library

The `roundoff` analysis applies to a function outside the library too. Write it once over any
scalar, as TorchLean's operators are, and state its bound by a `roundoff mixed theorem` at a
configured binary value; `roundoff` reads the code and proves the bound for every IEEE format at
once. The README's
[first example](../TorchLean/Verify/Roundoff/README.md#using-roundoff-on-your-own-function)
does this for the squared distance of two tensors. An operator declared with `custom_op f` in a
file that imports `Analysis/CustomOp.lean` has its bound declared as `f.mixedError`, unless its
formula is outside the analysis.

FloatLib's `#roundoff_check` evaluates a mixed theorem at given inputs and prints the computed
value, the exact or enclosed reference and the bound. The
[README](../TorchLean/Verify/Roundoff/README.md#an-example-on-a-library-function) runs it on
`RL.tdResidual` and `RL.PolicyGradient.weightedExpm1x`, at inputs where the bound does not fix the
sign of the result.

### The coverage check

The coverage check in `scripts/checks/Library.lean`, which `scripts/lake.sh lint` runs, fails
unless:

- every public operator specification and tape constructor under `TorchLean/` is registered with
  `#roundoff_coverage`;
- every operator of the table with a rule has its equation lemma;
- every such operator has a route analyzed for the configured scalar when, at some choice of its
  attributes, one of its ports holds the scalar and its rule computes on the numbers its inputs
  stand for (`Op.Rule.numerical`, false for every `bitcast`, which reinterprets words);
- every `op_cert` certificate speaks about a route of its operator.

The check also counts the outcomes. 2280 of the 4587 analyses are routes for the configured scalar:
207 are proved, 1900 conditional, 152 unsupported and 21 failed. A failed analysis is no failure of
the check, which compares every outcome with the one recorded in
`scripts/checks/roundoff_outcomes.tsv`. `Op.cat`, whose inputs no attribute counts, is analyzed at
two sizes only, and `ApproxTensor.cat` covers it at any number. The guide's
[operator chapter](https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/)
lists the operators of the table by family, with their CUDA entries, certificates and bound
propagations.

### Failed analyses

Registration records an analysis attempt; it does not guarantee a bound theorem. 36 of the 4587
analyses fail and supply no numerical bound theorem:

- 21 for the configured scalar exceed the analyzer's default heartbeat budget:
  `Op.multiheadAttention` [masked jvp] and [unmasked jvp] and `RL.PolicyGradient.kl`,
  `klFromLogits` and `klTilted` in both modes, and in mixed mode `RL.PolicyGradient.entropy` and
  `actorCriticLoss`, `Op.scaledDotProductAttention` [online backward 2] and [twoPass backward 2],
  masked and unmasked, `Tensor.scaledDotProductAttentionBackward` [snd snd fst] and
  `Op.distillLoss` [mean backward 0], [mean jvp], [sum backward 0] and [sum jvp].
- 6 for the other scalars exceed it too: `Op.mulDiv` [jvp] and `Op.mulDivTangent` [forward],
  [jvp], [backward 0] and [backward 1] for native `Float32`, and `RL.PolicyGradient.kl` for
  `Rounded .binary32`.
- 3 are the registrations of `optim.SGD.step` for each scalar. Its subtraction and scaling are
  parameters, so it has no arithmetic to analyze.
- 6 are the registrations of `RL.Checked.discountedReturnsIntervals` and `RL.Checked.gaeIntervals`
  for each scalar, whose entries are intervals rather than scalars. `RL/Intervals.lean` proves
  that each entry contains the real return or advantage at the real values of finite inputs in
  every IEEE configured format, where the intervals formed are valid
  (`realMem_discountedReturnsIntervals`, `realMem_gaeIntervals`).

### Tie counts

The max and min gradients of `Op.reduce` and `Op.scatter` divide by tie counts, integers computed
from tensor values. `Analysis/Rules/Reduction.lean` reads the tie test of an entry against a left
fold of `max` or `min` as `<` and `==` tests of the entries, once for every scalar whose comparisons
are those of a view in a linear order (`ExtremumOrder.isExtremumTie_foldl_maximum` and its minimum
and scatter forms). The analysis takes these tests as index data through FloatLib's comparisons of
configured values, of core's `Float32` (the native instances, `Analysis/Rules/Native.lean`) and of
the rounded reals (`Analysis/Rules/ReduceOrder.lean`), so a change of selection under rounding
stays visible to it.

The tie counts of `Op.reduce`, in its left fold and in its pairwise, blocked and tree orders, are
conditional for the configured scalar and native `Float32`; for `Rounded .binary32` the 8 of its
gradients are proved and the 8 of its tangents conditional. An entry of `Op.scatter` by
`ScatterOp.reduce op includeSelf` folds the updates that reach it from the base entry with
`includeSelf` or where none reaches it, and otherwise from the first of them, and the scatter
forms read both folds. The tie counts of its gradients to its base and its updates are conditional
for the configured scalar and native `Float32` and proved for `Rounded .binary32`.

### Routes awaiting a rule

An entry `D awaiting R` of `#roundoff_coverage` records each route of `D` that applies `R` as
unsupported without analyzing it, while no numerical rule mentions `R`. The 56 analyses of
`Op.mulDivJet (k := 2)` are recorded that way: its entry in
`TorchLean/Verify/Roundoff/Coverage/Elementwise/MulDivJet.lean` awaits a rule for
`Numeric.QuotientArithmetic.rational`, through which each of its routes rounds.

The [trust guide](TRUST_BOUNDARIES.md#lean-axioms-and-hidden-implementations) describes the
distinction between coverage registration and successful proofs.

## `NF` and `Rounded` bounds

The `NF` rounded-real bounds for the sigmoid are built on `divPosErrorBound`, and
`reciprocalSigmoidBoundScalar_le_one` bounds the budget of the sequence `1 / (1 + exp (-x))` by
`1` under small-error hypotheses. A mean divides by the exact count with one rounding
(`Algebraic.divNat`), so `NF.approx_divNat` and `NF.approx_mean` need no denominator margin.
`approxTensor_reluTwoLayerMLP` and `reluTwoLayerMLP_ibp_sound` bound a rounded two-layer
ReLU MLP and its IBP output box in any `NF β fexp rnd` with round-to-nearest.

The `log1p`, `expm1`, `expm1x` and `expMul` of `Rounded format` round the real function once, as a
configured IEEE format's do, so `NF.log1pBound` is half an ULP of `log (1 + y)` and the analyses
of the rounded routes through them read one rounding.

## Numerical certificates

`TorchLean/Verify/NumericalCertificate.lean` and `TorchLean/Verify/NumericalCertificate/` check
interval certificates for graphs of registered operators, with FloatLib's outward-rounded
intervals in any binary format and the selected kernel capsules. `check` does not trust a
certificate's node ranges. It checks that the sources name distinct source nodes with finite,
ordered endpoints, replans under the backend profile and rebuilds the range trace from the graph
and the sources (`reconstruct`). Every rebuilt enclosure must be finite and ordered, and the result
must match the certificate. Success gives a `NumericalCertificate.Checked`, which keeps the
profile, the graph and the equations of the reconstruction. Enclosure of the exact-real graph is
the separate `NumericalCertificate.RealEnclosure` used by `CheckedExecution.errorTrace`. An
unsupported operation fails with its node id and operation name rather than receiving
`[-inf,+inf]`.

`deriveNodeRange` admits a node whose transfer folds a reduction from the left only when the one
kernel that the accepted plan has for the node declares the policy its `rangeTransfer?` entry
requires: `fixed leftFold` or, for the scaled matrix contraction, `fixedOrExact leftFold`. A plan
with two kernels for a node is refused
(`TorchLean/Verify/NumericalCertificate/NumericalPolicy.lean`). This establishes the consumer's
policy gate, not the numerical correctness of a native implementation. A sum, mean, matrix
product, scaled matrix product, or sum or average pool in an order other than the left fold has no
transfer; maxima and minima have one in every order.

## References

- IEEE Std 754-2019, IEEE Standard for Floating-Point Arithmetic.
- IEEE Std 1788-2015, IEEE Standard for Interval Arithmetic.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002.
- N. J. Higham, The accuracy of floating point summation, SIAM J. Sci. Comput. 14(4), 783-799,
  1993. https://doi.org/10.1137/0914050
- E. Hallman and I. C. F. Ipsen, Deterministic and probabilistic error bounds for floating point
  summation algorithms, arXiv:2107.01604. https://arxiv.org/abs/2107.01604
- P. Blanchard, N. J. Higham and T. Mary, A class of fast and accurate summation algorithms, SIAM
  J. Sci. Comput. 42(3), A1541-A1557, 2020. https://doi.org/10.1137/19M1257780
- ValidSDP, `libvalidsdp/fsum.v`: bounds on the rounding error of a summation in any order, in
  Coq. https://github.com/validsdp/validsdp
- P. Xie, Y. Gao, Y. Wang and J. Xue, Revealing floating-point accumulation orders in
  software/hardware implementations, arXiv:2411.00442. https://arxiv.org/abs/2411.00442
