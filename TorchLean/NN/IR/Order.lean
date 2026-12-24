/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Spec
public import TorchLean.Tensor.Layers.Order
public import TorchLean.Tensor.Op.Table.Attention
public import TorchLean.Tensor.Op.Table.Conv
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Op.Table.Loss
public import TorchLean.Tensor.Op.Table.Normalization
public import TorchLean.Tensor.Op.Table.Reduce

/-!
# Graphs in the left fold, and order freedom over `ℝ`

`Op.withLeftFold` (`TorchLean.Tensor.Op.Schedule`) sets every order site of an operator, the order
of each of its reductions (`TorchLean.Tensor.Op.Table` lists them), to
`Tensor.ReduceOrder.leftFold` and keeps every other operator, and `IR.Graph.withLeftFold` does so at
every node. Each arm of `Op.rule?` applies the operator's
`Tensor` function at the operator's order (`Op.rule?_reduce` and the others, by `rfl`), so at every
scalar a graph whose orders are all the left fold, the default, computes each reduction bit for bit
as its `Tensor` function in the left fold.

Over `ℝ` the order does not matter. `Op.rule?_real`: an operator whose reductions start from an
identity (`Op.padsStart`), at every order, and every other operator that passes `Op.check`, so
that its orders cover their counts, has the rule of the left fold at `ℝ` (the `_eq_leftFold`
theorems of `TorchLean.Tensor.Reduce.Order`, `TorchLean.Tensor.Layers.Order` and
`TorchLean.Tensor.Layers.Normalization`, and `Attention.scaledMatmul_eq_leftFold_real`);
`Op.rule?_setOrder_real` is the case of one order at every site. So the order freedom of a spec
collapses over `ℝ`:

- `Op.allowed_real`: under any choices between the covering orders and the orders `anyStart`
  admits, every schedule kept (`Op.OrderRule.orderChoices`), an operator allows exactly the
  outputs of its left fold;
- `IR.Node.spec_real` and `IR.Graph.spec_real`: so does every node, and every graph, with no
  premise on the graph.

`Op.rule?_withLeftFold_real`, `Op.invoke_withLeftFold_real`, `IR.Node.eval_withLeftFold_real`,
`IR.runFrom_withLeftFold_real`, `IR.Graph.run_withLeftFold_real` and
`IR.Graph.eval_withLeftFold_real` are corollaries: every successful invocation, node, run and
evaluation at `ℝ` is one of the left-fold operator or graph, with the same outputs.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics.Refine (Refines Level.bits)
open Tensor (ReduceOrder)

variable {ins outs : List Port}

/-- A check that passes passes after its first step. -/
private theorem bind_ok_rest {first : Except String Unit} {rest : Unit → Except String Unit}
    (h : (first >>= rest) = .ok ()) : rest () = .ok () := by
  cases first with
  | error e => cases h
  | ok u => exact h

/-- **Over `ℝ` every admitted order has the left fold's rule**: an operator whose reductions start
from an identity (`Op.padsStart`) at every order, and every other operator that passes `Op.check`,
so that its orders cover their counts, has the rule of the left fold. -/
theorem Op.rule?_real {op : Op ins outs} (ho : op.padsStart = true ∨ op.check = .ok ()) :
    op.rule? (α := ℝ) = op.withLeftFold.rule? := by
  cases op with
  | reduce rop dims keepdim h order =>
      show _ = (Op.reduce rop dims keepdim h).rule?
      rw [Op.rule?_reduce _ _ _ _ order, Op.rule?_reduce]
      cases rop <;> refine congrArg some (Op.Rule.ext_forward ?_ ?_)
      case sum.refine_1 | prod.refine_1 =>
        simp only [Tensor.reduce_sum_eq_leftFold_real, Tensor.reduce_prod_eq_leftFold_real]
        rfl
      -- The maximum and the minimum take the premise of their lemma from the arm's `h`.
      case max.refine_1 =>
        simp only [Tensor.reduce_max_eq_leftFold_real (h := h (.inl rfl))]
        rfl
      case min.refine_1 =>
        simp only [Tensor.reduce_min_eq_leftFold_real (h := h (.inr rfl))]
        rfl
      all_goals simp only [Tensor.reduce_sum_eq_leftFold_real]
  | mean dims keepdim order =>
      show _ = (Op.mean dims keepdim).rule?
      rw [Op.rule?_mean _ _ order, Op.rule?_mean]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.mean_eq_leftFold_real]
      rfl
  | contract dims batchDims h order =>
      show _ = (Op.contract dims batchDims h).rule?
      rw [Op.rule?_contract _ _ _ order, Op.rule?_contract]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.contract_eq_leftFold (α := ℝ) _ _ _ _ _ _ _ (.inr zero_add)]
      rfl
  | matmul lv rv hl hr broadcastA broadcastB order =>
      show _ = (Op.matmul lv rv hl hr broadcastA broadcastB).rule?
      rw [Op.rule?_matmul _ _ _ _ _ _ order, Op.rule?_matmul]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.batchMatmul_eq_leftFold (α := ℝ) _ _ _ _ (.inr zero_add)]
      rfl
  | scaledMatmul lv rv hl hr broadcastA broadcastB order =>
      have hc := ho.resolve_left Bool.false_ne_true
      have hcov := (Op.checkOrder_eq_ok _ _ _).1 hc
      show _ = (Op.scaledMatmul lv rv hl hr broadcastA broadcastB).rule?
      rw [Op.rule?_scaledMatmul _ _ _ _ _ _ order, Op.rule?_scaledMatmul]
      refine congrArg some (Op.Rule.ext_forward (funext fun xs => ?_) rfl)
      rw [Attention.scaledMatmul_eq_leftFold_real (hcov := hcov)]
  | pool pop window ceilMode order =>
      show _ = (Op.pool pop window ceilMode).rule?
      rw [Op.rule?_pool _ _ _ order, Op.rule?_pool]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.pool_eq_leftFold_real]
      rfl
  | cumsum dim order =>
      show _ = (Op.cumsum dim).rule?
      rw [Op.rule?_cumsum _ order, Op.rule?_cumsum]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.cumsum_eq_leftFold_real]
      rfl
  | cumprod dim order =>
      show _ = (Op.cumprod dim).rule?
      rw [Op.rule?_cumprod _ order, Op.rule?_cumprod]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.cumprod_eq_leftFold_real]
      rfl
  | cummax dim order =>
      have hc := ho.resolve_left Bool.false_ne_true
      have hcov := (Op.checkOrder_eq_ok _ _ _).1 hc
      show _ = (Op.cummax dim).rule?
      rw [Op.rule?_cummax _ order, Op.rule?_cummax]
      simp only [Tensor.cummaxBackward_eq_leftFold_real (hcov := hcov)]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.cummax_eq_leftFold_real (hcov := hcov)]
      rfl
  | cummin dim order =>
      have hc := ho.resolve_left Bool.false_ne_true
      have hcov := (Op.checkOrder_eq_ok _ _ _).1 hc
      show _ = (Op.cummin dim).rule?
      rw [Op.rule?_cummin _ order, Op.rule?_cummin]
      simp only [Tensor.cumminBackward_eq_leftFold_real (hcov := hcov)]
      refine congrArg some (Op.Rule.ext_forward ?_ ?_) <;>
        simp only [Tensor.cummin_eq_leftFold_real (hcov := hcov)]
      rfl
  | linear order =>
      show _ = (Op.linear (lead := _) (inDim := _) (outDim := _)).rule?
      rw [Op.rule?_linear order, Op.rule?_linear]
      refine congrArg some (Op.Rule.ext_prepare ?_ ?_ ?_)
      · simp only [Linear.batchForward_eq_leftFold_real]
        rfl
      · simp only [Linear.batchForward_eq_leftFold_real]
      · simp only [Linear.batchForward_eq_leftFold_real]
  | conv dims stride padLow padHigh dilation groups hlead hx hy valid order =>
      show _ = (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule?
      rw [Op.rule?_conv _ _ _ _ _ _ _ _ _ _ order, Op.rule?_conv]
      refine congrArg some (Op.Rule.ext_prepare ?_ ?_ ?_)
      · simp only [Tensor.conv_eq_leftFold_real]
        rfl
      · simp only [Tensor.conv_eq_leftFold_real]
      · simp only [Tensor.conv_eq_leftFold_real]
  | convTranspose dims stride padLow padHigh outputPadding dilation groups order =>
      show _ = (Op.convTranspose dims stride padLow padHigh outputPadding dilation groups).rule?
      rw [Op.rule?_convTranspose _ _ _ _ _ _ _ order, Op.rule?_convTranspose]
      refine congrArg some (Op.Rule.ext_prepare ?_ ?_ ?_)
      · simp only [Tensor.convTranspose_eq_leftFold_real]
        rfl
      · simp only [Tensor.convTranspose_eq_leftFold_real]
      · simp only [Tensor.convTranspose_eq_leftFold_real]
  | layerNorm hlead hnormalized hx m v =>
      show _ = (Op.layerNorm hlead hnormalized hx).rule?
      rw [Op.rule?_layerNorm _ _ _ m v, Op.rule?_layerNorm]
      -- The scale and bias are passed at `[embedDim]`, the selected shape of the matrix view up to
      -- unfolding, so the lemma applies at default transparency.
      refine congrArg some (Op.Rule.ext_forward (funext fun xs => ?_) rfl)
      exact congrArg (fun t => (Tensor.reshape t _ _, ()))
        (Tensor.layerNorm_eq_leftFold_real _ _ _ _ _ m v)
  | batchNorm dim m v =>
      show _ = (Op.batchNorm dim).rule?
      rw [Op.rule?_batchNorm _ m v, Op.rule?_batchNorm]
      refine congrArg some (Op.Rule.ext_forward (funext fun xs => ?_) rfl)
      exact congrArg (fun t => (BatchNorm.ofChannelFirst dim t, ()))
        (Tensor.batchNorm_eq_leftFold_real _ _ _ _ _ _ m v)
  | softmax dim d =>
      show _ = (Op.softmax dim).rule?
      rw [Op.rule?_softmax _ d, Op.rule?_softmax]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.softmax_eq_leftFold_real]
      rfl
  | logSoftmax dim d =>
      show _ = (Op.logSoftmax dim).rule?
      rw [Op.rule?_logSoftmax _ d, Op.rule?_logSoftmax]
      refine congrArg some (Op.Rule.ext_prepare ?_ ?_ rfl)
      · simp only [Tensor.logSoftmax_eq_leftFold_real]
        rfl
      · cases d
        case leftFold => rfl
        all_goals simp only [Tensor.logSoftmax_eq_leftFold_real]
  | maskedSoftmax dim d =>
      show _ = (Op.maskedSoftmax dim).rule?
      rw [Op.rule?_maskedSoftmax _ d, Op.rule?_maskedSoftmax]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.softmax_eq_leftFold_real]
      rfl
  | scaledDotProductAttention masking schedule scores d v =>
      have hcov := Op.covers_of_checkOrder_bind (ho.resolve_left Bool.false_ne_true)
      show _ = (Op.scaledDotProductAttention masking schedule).rule?
      rw [Op.rule?_scaledDotProductAttention _ _ scores d v, Op.rule?_scaledDotProductAttention]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.scaledDotProductAttention_eq_leftFold_real (hscores := hcov)]
      rfl
  | multiheadAttention h1 masking projections scores d v =>
      have hcov := Op.covers_of_checkOrder_bind
        (bind_ok_rest (bind_ok_rest (ho.resolve_left Bool.false_ne_true)))
      show _ = (Op.multiheadAttention h1 masking).rule?
      rw [Op.rule?_multiheadAttention _ _ projections scores d v, Op.rule?_multiheadAttention]
      refine congrArg some (Op.Rule.ext_prepare ?_ ?_ rfl)
      · simp only [MultiheadAttention.forward_eq_leftFold_real (hscores := hcov)]
        rfl
      · simp only [MultiheadAttention.forward_eq_leftFold_real (hscores := hcov)]
  | attentionFromScores masking weighting d v =>
      cases weighting
      · show _ = (Op.attentionFromScores masking .weighted).rule?
        rw [Op.rule?_attentionFromScores _ d v, Op.rule?_attentionFromScores]
        refine congrArg some (Op.Rule.ext_prepare ?_ ?_ rfl)
        · simp only [Attention.weights_eq_leftFold_real, Attention.weightedValues_eq_leftFold_real]
          rfl
        · cases d
          case leftFold => simp only [Attention.weightedValues_eq_leftFold_real]
          all_goals simp only [Attention.weights_eq_leftFold_real,
            Attention.weightedValues_eq_leftFold_real]
      · show _ = (Op.attentionFromScores masking .unweighted).rule?
        rw [Op.rule?_attentionFromScores_unweighted _ d v, Op.rule?_attentionFromScores_unweighted]
        refine congrArg some (Op.Rule.ext_forward ?_ rfl)
        simp only [Attention.weights_eq_leftFold_real, Attention.weightedValues_eq_leftFold_real]
        rfl
  | mseLoss reduction order =>
      show _ = (Op.mseLoss reduction).rule?
      rw [Op.rule?_mseLoss _ order, Op.rule?_mseLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.mseLoss, Tensor.sum_eq_leftFold_real]
      rfl
  | l1Loss reduction order =>
      show _ = (Op.l1Loss reduction).rule?
      rw [Op.rule?_l1Loss _ order, Op.rule?_l1Loss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.l1Loss, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | huberLoss reduction order =>
      show _ = (Op.huberLoss reduction).rule?
      rw [Op.rule?_huberLoss _ order, Op.rule?_huberLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.huberLoss, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | hingeLoss reduction order =>
      show _ = (Op.hingeLoss reduction).rule?
      rw [Op.rule?_hingeLoss _ order, Op.rule?_hingeLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.hingeLoss, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | poissonNLLLoss reduction order =>
      show _ = (Op.poissonNLLLoss reduction).rule?
      rw [Op.rule?_poissonNLLLoss _ order, Op.rule?_poissonNLLLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.poissonNLLLoss, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | logCoshLoss reduction order =>
      show _ = (Op.logCoshLoss reduction).rule?
      rw [Op.rule?_logCoshLoss _ order, Op.rule?_logCoshLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.logCoshLoss, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | binaryCrossEntropy reduction order =>
      show _ = (Op.binaryCrossEntropy reduction).rule?
      rw [Op.rule?_binaryCrossEntropy _ order, Op.rule?_binaryCrossEntropy]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.binaryCrossEntropy, Loss.Reduction.reduce_eq_leftFold_real]
      rfl
  | cosineLoss dims keepdim order =>
      show _ = (Op.cosineLoss dims keepdim).rule?
      rw [Op.rule?_cosineLoss _ _ order, Op.rule?_cosineLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.cosineLoss, Loss.Cosine.fiberLoss_eq_leftFold_real]
      rfl
  | crossEntropy dim reduction input d order =>
      cases input
      · show _ = (Op.crossEntropy dim reduction .logits).rule?
        rw [Op.rule?_crossEntropy _ _ d order, Op.rule?_crossEntropy]
        refine congrArg some (Op.Rule.ext_forward ?_ rfl)
        simp only [Tensor.crossEntropy_eq_leftFold_real]
        rfl
      · show _ = (Op.crossEntropy dim reduction .probabilities).rule?
        rw [Op.rule?_crossEntropy_probabilities _ _ d order, Op.rule?_crossEntropy_probabilities]
        refine congrArg some (Op.Rule.ext_forward ?_ rfl)
        simp only [Tensor.crossEntropy_eq_leftFold_real]
        rfl
  | distillLoss dim reduction d order =>
      show _ = (Op.distillLoss dim reduction).rule?
      rw [Op.rule?_distillLoss _ _ d order, Op.rule?_distillLoss]
      refine congrArg some (Op.Rule.ext_forward ?_ rfl)
      simp only [Tensor.distillLoss_eq_leftFold_real]
      rfl
  | _ => rfl

/-- Over `ℝ` an operator with every order site set to `o` has the rule of the left fold, where its
reductions start from an identity or it passes `Op.check` at `o`. -/
theorem Op.rule?_setOrder_real {op : Op ins outs} {o : ReduceOrder}
    (ho : op.padsStart = true ∨ (op.setOrder o).check = .ok ()) :
    (op.setOrder o).rule? (α := ℝ) = op.withLeftFold.rule? := by
  rw [Op.rule?_real (by rwa [Op.setOrder, Op.padsStart_mapOrders]), Op.setOrder,
    Op.withLeftFold_mapOrders]

/-- Over `ℝ`, an operator that passes `Op.check`, so that its order covers its count, has the
rule of the left fold. -/
theorem Op.rule?_withLeftFold_real {op : Op ins outs} (hc : op.check = .ok ()) :
    op.rule? (α := ℝ) = op.withLeftFold.rule? :=
  Op.rule?_real (.inr hc)

/-- Over `ℝ`, the run at a choice that sets only orders is the invocation of the operator in the
left fold, where the operator's reductions start from an identity or it passes `Op.check` at the
choice. -/
theorem Op.invokeAt_real {op : Op ins outs} {c : Op.Choice}
    (hl : (op.withChoice c).withLeftFold = op.withLeftFold)
    (ho : op.padsStart = true ∨ (op.withChoice c).check = .ok ()) (xs : List (ErasedValue ℝ)) :
    op.invokeAt c xs = op.withLeftFold.invoke (.ok xs) := by
  obtain ⟨f, hf⟩ := Op.withLeftFold_eq_iff.1 hl
  have hrule : (op.withChoice c).rule? (α := ℝ) = op.withLeftFold.rule? := by
    rw [Op.rule?_real (ho.imp_left fun h => by rw [hf, Op.padsStart_mapOrders]; exact h), hl]
  simp only [Op.invokeAt, Op.invoke, Op.checkedRule, hl, hrule]
  cases op.withLeftFold.check <;> cases op.withLeftFold.rule? (α := ℝ) <;> rfl

/-- **Over `ℝ` an order family is the left fold's function**: under any choices `C` that admit
every covering order and admit only orders `anyStart` admits, each keeping the schedules, an
operator allows exactly the outputs of its left fold. -/
theorem Op.allowed_real {C : Op.Choices} (hlo : Op.OrderRule.covering.orderChoices ≤ C)
    (hhi : C ≤ Op.OrderRule.anyStart.orderChoices) (op : Op ins outs)
    (xs ys : List (ErasedValue ℝ)) :
    Op.allowed C op xs ys ↔ op.withLeftFold.invoke (.ok xs) = .ok ys := by
  constructor
  · rintro ⟨c, hc, h⟩
    obtain ⟨hadmit, hl⟩ := hhi _ _ op c hc
    rwa [Op.invokeAt_real hl (.inr (Op.OrderRule.admits_anyStart.1 hadmit))] at h
  · intro h
    obtain ⟨_, _, _, hc, -⟩ := Op.invoke_eq_ok h
    have hw : op.withChoice op.withLeftFold.ownChoice = op.withLeftFold :=
      Op.withChoice_ownChoice_mapOrders op fun _ _ => .leftFold
    refine ⟨op.withLeftFold.ownChoice, hlo _ _ op _ ⟨?_, ?_⟩, ?_⟩
    · refine Op.OrderRule.admits_covering_of_checkCovers ?_
      rw [hw, ← Op.withLeftFold_mapOrders op fun _ _ => .leftFold]
      exact Op.checkCovers_withLeftFold_of_check hc
    · rw [hw]
      exact Op.withLeftFold_mapOrders op fun _ _ => .leftFold
    · rwa [Op.invokeAt_eq_invoke (by rw [hw]; exact hc), hw]

/-- Over `ℝ`, a successful invocation is one of the operator in the left fold, with the same
outputs. -/
theorem Op.invoke_withLeftFold_real {op : Op ins outs}
    {inputs : Except String (List (ErasedValue ℝ))} {outputs : List (ErasedValue ℝ)}
    (h : op.invoke inputs = .ok outputs) : op.withLeftFold.invoke inputs = .ok outputs := by
  obtain ⟨values, _, _, hc, rfl, -⟩ := Op.invoke_eq_ok h
  exact (Op.allowed_real le_rfl Op.OrderRule.covering_orderChoices_le_anyStart op values
    outputs).1 ⟨op.ownChoice, Op.OrderRule.orderChoices_own _ hc,
      by rwa [Op.invokeAt_eq_invoke (by rwa [Op.withChoice_ownChoice]), Op.withChoice_ownChoice]⟩

namespace IR

/-- The node with its operator in the left fold. -/
def Node.withLeftFold : Node → Node
  | .op ⟨ins, outs, f⟩ refs => .op ⟨ins, outs, f.withLeftFold⟩ refs
  | n => n

/-- The graph with every operator in the left fold. -/
def Graph.withLeftFold (g : Graph) : Graph := { g with nodes := g.nodes.map Node.withLeftFold }

/-- **Over `ℝ` an order family of a node is the node in the left fold**: under the choices of
`Op.allowed_real`, a node allows exactly the outputs of the node in the left fold. -/
theorem Node.spec_real {C : Op.Choices} (hlo : Op.OrderRule.covering.orderChoices ≤ C)
    (hhi : C ≤ Op.OrderRule.anyStart.orderChoices) (payload : Payload ℝ)
    (inputs : List (ErasedValue ℝ)) (id : Nat) (n : Node) (earlier : Array (List (ErasedValue ℝ)))
    (vs : List (ErasedValue ℝ)) :
    n.spec (Op.allowed C) payload inputs id earlier vs ↔
      n.withLeftFold.eval payload inputs earlier id = .ok vs := by
  unfold Node.spec
  split
  · exact Iff.rfl
  · rename_i ins outs f refs hne
    have hne' : ∀ (name : String) (shapes : List Shape) (output : Shape),
        ins = shapes.map Port.value →
        HEq (⟨outs, f.withLeftFold⟩ : Σ outs, Op ins outs)
          (⟨[Port.value output], Op.custom name shapes output⟩ :
            Σ outs, Op (shapes.map Port.value) outs) → False := by
      intro name shapes output hins hh
      subst hins
      obtain ⟨rfl, hf⟩ := Sigma.mk.inj_iff.1 (eq_of_heq hh)
      obtain ⟨g, rfl⟩ := Op.withLeftFold_eq_iff.1 ((eq_of_heq hf).trans rfl :
        f.withLeftFold = (Op.custom name shapes output).withLeftFold)
      exact hne name shapes output rfl (by rw [Op.mapOrders_of_orders_eq_nil rfl])
    rw [Node.withLeftFold, Node.eval, evalOp.eq_2 _ _ _ _ _ _ _ hne']
    constructor
    · rintro ⟨xs, hr, h⟩
      rw [hr]
      exact (Op.allowed_real hlo hhi f xs vs).1 h
    · intro h
      obtain ⟨xs, -, -, -, hr, -⟩ := Op.invoke_eq_ok h
      exact ⟨xs, hr, (Op.allowed_real hlo hhi f xs vs).2 (by rwa [hr] at h)⟩
  · rename_i hop
    cases n with
    | op o refs => exact (hop _ _ o.2.2 refs rfl).elim
    | _ => exact Iff.rfl

/-- **Over `ℝ` the order family of a graph is the left fold's evaluation**: under the choices of
`Op.allowed_real`, for every graph, with no premise on the graph. -/
theorem Graph.spec_real {C : Op.Choices} (hlo : Op.OrderRule.covering.orderChoices ≤ C)
    (hhi : C ≤ Op.OrderRule.anyStart.orderChoices) (g : Graph) (payload : Payload ℝ)
    (inputs outputs : List (ErasedValue ℝ)) :
    g.spec (Op.allowed C) payload inputs outputs ↔
      g.withLeftFold.eval payload inputs = .ok outputs := by
  rw [← Graph.spec_invokeSpec]
  refine exists_congr fun values => and_congr ?_ Iff.rfl
  unfold Graph.traces
  rw [Graph.withLeftFold, Array.toList_map, runSpec_map]
  exact runSpec_congr (fun i n e vs => (Node.spec_real hlo hhi payload inputs i n e vs).trans
    (Node.spec_invokeSpec payload inputs i n.withLeftFold e vs).symm) _

/-- Over `ℝ`, a node that evaluates evaluates to the same outputs in the left fold. -/
theorem Node.eval_withLeftFold_real {payload : Payload ℝ} {inputs : List (ErasedValue ℝ)}
    {earlier : Array (List (ErasedValue ℝ))} {id : Nat} {n : Node} {vs : List (ErasedValue ℝ)}
    (h : n.eval payload inputs earlier id = .ok vs) :
    n.withLeftFold.eval payload inputs earlier id = .ok vs :=
  (Node.spec_real le_rfl Op.OrderRule.covering_orderChoices_le_anyStart payload inputs id n earlier
    vs).1 (Node.spec_mono (Op.invokeSpec_le_allowed_orderChoices .covering) payload inputs id n
      earlier vs ((Node.spec_invokeSpec payload inputs id n earlier vs).2 h))

/-- Over `ℝ`, nodes that run run to the same outputs in the left fold. -/
theorem runFrom_withLeftFold_real {payload : Payload ℝ} {inputs : List (ErasedValue ℝ)}
    {earlier : Array (List (ErasedValue ℝ))} {nodes : List Node}
    {values : Array (List (ErasedValue ℝ))}
    (h : runFrom (Node.eval payload inputs) earlier nodes = .ok values) :
    runFrom (Node.eval payload inputs) earlier (nodes.map Node.withLeftFold) = .ok values := by
  rw [runFrom_eq_ok_iff] at h ⊢
  rw [runSpec_map]
  exact runSpec_mono (fun _ _ _ _ hv => Node.eval_withLeftFold_real hv) nodes h

/-- Over `ℝ`, a graph that runs runs to the same outputs in the left fold. -/
theorem Graph.run_withLeftFold_real {g : Graph} {payload : Payload ℝ}
    {inputs : List (ErasedValue ℝ)}
    {values : Array (List (ErasedValue ℝ))} (h : g.run payload inputs = .ok values) :
    g.withLeftFold.run payload inputs = .ok values := by
  simpa only [Graph.run, Graph.withLeftFold, Array.toList_map] using runFrom_withLeftFold_real h

/-- Over `ℝ`, a graph that evaluates evaluates to the same outputs in the left fold. -/
theorem Graph.eval_withLeftFold_real {g : Graph} {payload : Payload ℝ}
    {inputs : List (ErasedValue ℝ)}
    {outputs : List (ErasedValue ℝ)} (h : g.eval payload inputs = .ok outputs) :
    g.withLeftFold.eval payload inputs = .ok outputs := by
  obtain ⟨_, h', rfl⟩ := Graph.spec_mono (Op.invokeSpec_le_allowed_orderChoices .covering) g
    payload rfl ((g.spec_invokeSpec payload inputs outputs).2 h)
  exact (Graph.spec_real le_rfl Op.OrderRule.covering_orderChoices_le_anyStart g payload inputs
    _).1 h'

end IR

end TorchLean
