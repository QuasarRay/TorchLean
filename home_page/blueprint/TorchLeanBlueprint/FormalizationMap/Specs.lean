import Verso
import VersoManual
import VersoBlueprint
import TorchLean.NN.IR.Order
import TorchLean.NN.IR.Program.Spec
import TorchLean.NN.IR.Spec.Kernel
import TorchLean.Verify.Witness
import TorchLean.Verify.Floats.IEEE754.Family
import TorchLean.Verify.LibTorch.TreeSum
import TorchLean.Verify.Reading.Basic

open Verso.Genre
open Verso.Genre.Manual
open Informal

/-! Theorem index: allowed results of operators, graphs and programs, the certificate checker, the
family bounds of sums and the refinements of kernels and readings. -/

#doc (Manual) "Specs and Certificates" =>

This part covers the relations a spec reads. An operator allows the outputs of its run at the
choices a predicate admits, a graph or a typed program allows what its operators allow composed
along one relational run, and the certificate checker shows a recorded run allowed, whoever
produced it. The family bounds bound every order of a sum once, and kernels and readings of other
languages are refinements of the same core.

:::group "spec_relations"
Allowed results, certificates and refinements.
:::

:::definition "op_allowed" (parent := "spec_relations") (lean := "TorchLean.Op.allowed")
`Op.allowed C` is the operator semantics whose results at an operator are the outputs of the
operator run at a choice that `C` admits there (`Op.invokeAt`): another order for a sum, another
schedule for an attention. `Op.allowed_mono` says that more choices allow more results.
:::

:::theorem "op_allowed_real" (parent := "spec_relations") (lean := "TorchLean.Op.allowed_real")
`Op.allowed_real`: over `ℝ`, under any choices `C` that admit every covering order and only orders
that `anyStart` admits, an {uses "op_allowed"}[operator] allows exactly the outputs of its left
fold.
:::

:::theorem "ir_run_spec_refines" (parent := "spec_relations") (lean := "TorchLean.IR.runSpec_refines")
`IR.runSpec_refines`: steps that refine steps, under value tables related row by row by any
relation, give runs that refine runs. It is `Refines.seq` along the steps, and the spec of every
graph and typed program is such a run.
:::

:::theorem "ir_graph_spec_real" (parent := "spec_relations") (lean := "TorchLean.IR.Graph.spec_real")
`IR.Graph.spec_real`: over `ℝ`, under the choices of {uses "op_allowed_real"}[`Op.allowed_real`],
the {uses "ir_run_spec_refines"}[spec] of every graph relates its inputs exactly to the outputs of
the graph with every reduction in the left fold, with no premise on the graph.
:::

:::theorem "ir_program_spec_table" (parent := "spec_relations") (lean := "TorchLean.IR.Program.spec_table")
`IR.Program.spec_table`: under the operator table's semantics, the
{uses "ir_run_spec_refines"}[spec] of a typed program is its evaluator, `Program.eval`, with the
conversion flags forgotten, for every program, payload and arguments.
:::

:::theorem "witness_check_sound" (parent := "spec_relations") (lean := "TorchLean.Witness.check_sound")
`Witness.check_sound`: whatever produced the claimed outputs and the witness, a run the check
accepts is certified: each step of the checked run returns outputs the
{uses "ir_program_spec_table"}[program's spec] allows under the choices, and the outputs match.
`Witness.certificate` is the check as the refinement core's `Certificate`.
:::

:::theorem "witness_check_eval" (parent := "spec_relations") (lean := "TorchLean.Witness.check_eval")
`Witness.check_eval`: the {uses "witness_check_sound"}[check] is not vacuous. The reference
runtime's own outputs pass with no witness under every choices that keep each operator as it is,
where every output has words.
:::

:::theorem "witness_check_document_sound" (parent := "spec_relations") (lean := "TorchLean.Witness.checkDocument_sound")
`Witness.checkDocument_sound`: a capture document that `checkDocument` accepts, the check behind
the `certify` request, loads as an artifact without control flow, and its reference outputs are
{uses "witness_check_sound"}[certified] on its arguments.
:::

:::theorem "ieee_family_within_sum" (parent := "spec_relations") (lean := "TorchLean.IEEE754.family_within_sum")
`IEEE754.family_within_sum`: in an IEEE format of unit roundoff $`u`, every finite result that an
order covering the $`n` entries computes from $`s` is within
$`((1 + u)^n - 1)(|s| + A)` of $`s + \sum_i x_i`, at every input that reads as $`x` with
$`\sum_i |x_i| \le A`. One bound for every order.
:::

:::theorem "ieee_family_within_sum_zero" (parent := "spec_relations") (lean := "TorchLean.IEEE754.family_within_sum_zero")
`IEEE754.family_within_sum_zero`: from a start value whose real value is zero, the bound of
{uses "ieee_family_within_sum"}[the covering family] holds for every order, whatever the number of
leaves that read the start value: within $`((1 + u)^n - 1) A` of $`\sum_i x_i`.
:::

:::theorem "libtorch_tree_sum_allowed" (parent := "spec_relations") (lean := "TorchLean.LibTorch.reduceSumTree_mem_allowed")
`LibTorch.reduceSumTree_mem_allowed`: TorchLean's model of LibTorch's deterministic CUDA tree sum
returns a result that the sum `Op.reduce .sum` {uses "op_allowed"}[allows] in the orders `anyStart`
admits. The model's tree does not cover its entries, so the covering orders do not admit it. That
the native sum agrees with the model is checked on fixtures, not proved.
:::

:::theorem "kernel_elementwise_refines" (parent := "spec_relations") (lean := "TorchLean.Kernel.Elementwise.refines")
`Kernel.Elementwise.refines`: a custom node whose program is an elementwise kernel of `f` returns
only what the node of the operator that computes `f` at each coordinate returns, under every
operator semantics, payload, inputs and earlier outputs.
:::

:::theorem "reading_rel_fn_iff" (parent := "spec_relations") (lean := "TorchLean.Reading.rel_fn_iff")
`Reading.rel_fn_iff`: at function types a reading `Rel f g` is the refinement of `g` by `f` under
the readings of the arguments and the results. So a reading of a Rust function, whose `none` is a
failure or a run that does not end, is a refinement of the one core, and on its own it promises no
run.
:::
