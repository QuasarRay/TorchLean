/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the attention operators

Each lemma here states one arm of `Op.rule?` for `scaledDotProductAttention`, `attentionFromScores`
or `multiheadAttention`. `Op.multiheadAttention_forward_dim` and
`Op.multiheadAttention_backward_dim` reduce `multiheadAttention` along a leading axis to its slices.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
`Op.rule?_multiheadAttention_single`, the rule with no leading axes in closed form, is proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {batch : Shape} {rows keys width : Nat} (masking : Op.Masking)
    (denominator values : ReduceOrder := .leftFold) for attentionFromScores

rule_lemmas [Op.Capabilities α] {batch : Shape} {rows keys depth width : Nat} (masking : Op.Masking)
    (schedule : Softmax.Schedule) (scores denominator values : ReduceOrder := .leftFold) for
    scaledDotProductAttention

rule_lemmas
  /-- The rule of `Op.attentionFromScores` without a multiplier: the multiplier one, the score and
  value cotangents of `Attention.weightedValuesBackward` there. -/
  | attentionFromScores_unweighted [Op.Capabilities α] {batch : Shape} {rows keys width : Nat}
      (masking : Op.Masking) (denominator values : ReduceOrder := .leftFold) :
      Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys) (width := width) masking
        .unweighted denominator values
  | multiheadAttention [Op.Capabilities α] {batch : Shape} {n numHeads dModel headDim : Nat}
      (h1 : n ≠ 0) (masking : Op.Masking)
      (projections scores denominator values : ReduceOrder := .leftFold) :
      Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking projections scores denominator values

/-- With no leading axes `Op.multiheadAttention` is the attention of one sequence, in every order:
the value `MultiheadAttention.forward` with the input as query and key/value in the operator's
orders, and the pullback `MultiheadAttention.backward`. -/
theorem rule?_multiheadAttention_single [Op.Capabilities α] {n numHeads dModel headDim : Nat}
    (h1 : n ≠ 0) (masking : Op.Masking)
    (projections scores denominator values : ReduceOrder := .leftFold) :
    (Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking projections scores denominator values).rule? (α := α) = some
      { forward := fun xs =>
          (MultiheadAttention.forward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (query := xs.2.2.2.2.1)
            (keyValue := xs.2.2.2.2.1) (mask := Op.maskOf masking xs.2.2.2.2.2)
            (projectionOrder := projections) (scoreOrder := scores)
            (denominatorOrder := denominator) (valueOrder := values), ())
        backward := fun xs g =>
          let gradients := MultiheadAttention.backward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (x := xs.2.2.2.2.1)
            (mask := Op.maskOf masking xs.2.2.2.2.2)
            (gradOutput := g.1)
          (gradients.parameters.queryWeight, gradients.parameters.keyWeight,
            gradients.parameters.valueWeight, gradients.parameters.outputWeight, gradients.input,
                Op.maskTangents masking)
        order := match masking with
          | .masked => [4, 0, 1, 2, 3, 5]
          | .unmasked => [4, 0, 1, 2, 3]
        order_perm := by
          cases masking
          · exact (by decide : ([4, 0, 1, 2, 3] : List (Fin 5)).Perm (List.finRange 5))
          · exact (by decide : ([4, 0, 1, 2, 3, 5] : List (Fin 6)).Perm (List.finRange 6))
        jvp? := some fun xs dxs =>
          (MultiheadAttention.jvp (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩)
            (dmha := ⟨dxs.1, dxs.2.1, dxs.2.2.1, dxs.2.2.2.1⟩) (x := xs.2.2.2.2.1)
            (dx := dxs.2.2.2.2.1) (mask := Op.maskOf masking xs.2.2.2.2.2), ()) } :=
  rfl

/-- Along a leading axis the value of `Op.multiheadAttention` at index `i` is its value on the
`i`-th slice of the input, in every order. -/
theorem multiheadAttention_forward_dim [Op.Capabilities α] {m : Nat} {rest : Shape}
    {n numHeads dModel headDim : Nat} (h1 : n ≠ 0) (masking : Op.Masking)
    (wq wk wv : Tensor α [numHeads * headDim, dModel]) (wo : Tensor α [dModel, numHeads * headDim])
    (x : Tensor α ((Shape.dim m rest) ++ [n, dModel]))
    (ms : Port.Values α (Op.maskPorts masking [n, n]))
    (projections scores denominator values : ReduceOrder := .leftFold) :
    (((Op.multiheadAttention (batch := .dim m rest) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking projections scores denominator values).rule?
          (α := α)).get rfl).forward (wq, wk, wv, wo, x, ms) =
      (Tensor.stackLeading fun i =>
        ((((Op.multiheadAttention (batch := rest) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking projections scores denominator values).rule?
            (α := α)).get rfl).forward (wq, wk, wv, wo, Tensor.unstack x i, ms)).1, ()) :=
  rfl

/-- Along a leading axis the input's gradient of `Op.multiheadAttention` at index `i` is its input
gradient on the `i`-th slices of the input and of the cotangent, in every order. The projection
gradients add those of the sequences in row-major order (`rule?_multiheadAttention`), one entry per
sequence (`MultiheadAttention.batchBackward_scalar`, `MultiheadAttention.batchBackward_dim`). -/
theorem multiheadAttention_backward_dim [Op.Capabilities α] {m : Nat} {rest : Shape}
    {n numHeads dModel headDim : Nat} (h1 : n ≠ 0) (masking : Op.Masking)
    (wq wk wv : Tensor α [numHeads * headDim, dModel]) (wo : Tensor α [dModel, numHeads * headDim])
    (x g : Tensor α ((Shape.dim m rest) ++ [n, dModel]))
    (ms : Port.Values α (Op.maskPorts masking [n, n]))
    (projections scores denominator values : ReduceOrder := .leftFold) :
    ((((Op.multiheadAttention (batch := .dim m rest) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking projections scores denominator values).rule?
          (α := α)).get rfl).backward (wq, wk, wv, wo, x, ms) (g, ())).2.2.2.2.1 =
      Tensor.stackLeading fun i =>
        ((((Op.multiheadAttention (batch := rest) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking projections scores denominator values).rule?
            (α := α)).get rfl).backward
            (wq, wk, wv, wo, Tensor.unstack x i, ms) (Tensor.unstack g i, ())).2.2.2.2.1 := by
  show (MultiheadAttention.batchBackward ⟨wq, wk, wv, wo⟩ (Op.maskOf masking ms) (.dim m rest) x
    g).1 = _
  rw [MultiheadAttention.batchBackward_dim]
  rfl

end Op

end TorchLean
