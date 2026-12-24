/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the normalizations

Each lemma here states one arm of `Op.rule?` for `layerNorm`, `batchNorm` or `batchNormRunning`.
`Op.rule?_layerNorm_matrix` gives the rule of `layerNorm` on a matrix and
`Op.batchNormRunning_forward` the forward of `batchNormRunning`.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
`Op.rule?_layerNorm_matrix`, a closed form, is proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas
  /-- The rule of `Op.layerNorm`: the matrix rule on the `(seqLen, embedDim)` views of the input and
  the output gradient and the `[embedDim]` views of the scale and bias. -/
  | layerNorm [Op.Capabilities α] {seqLen embedDim : Nat} {lead normalized x : Shape}
      (hlead : seqLen = lead.size) (hnormalized : embedDim = normalized.size)
      (hx : x = lead ++ normalized) (mean variance : ReduceOrder := .leftFold) :
      Op.layerNorm hlead hnormalized hx mean variance
  /-- The rule of `Op.batchNorm`: the channel-first rule on the input, the output gradient and the
  tangent with `dim` moved first, and the result and input gradient moved back. -/
  | batchNorm [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
      (mean variance : ReduceOrder := .leftFold) : Op.batchNorm dim mean variance
  /-- The rule of `Op.batchNormRunning`. Its forward-mode rule holds the running statistics and
  epsilon fixed: the input tangent times the broadcast scale over the forward's denominator
  `BatchNorm.runningStd`, the forward's `BatchNorm.runningNormalized` times the broadcast scale
  tangent, and the broadcast bias tangent. -/
  | batchNormRunning [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) : Op.batchNormRunning dim

/-- The rule of `Op.layerNorm` on a matrix, its rows standing for themselves, in every pair of
orders: layer normalization over the last axis and `LayerNorm.backward`. -/
theorem rule?_layerNorm_matrix [Op.Capabilities α] {seqLen embedDim : Nat}
    (hlead : seqLen = Shape.size [seqLen]) (hnormalized : embedDim = Shape.size [embedDim])
    (hx : [seqLen, embedDim] = [seqLen] ++ [embedDim]) (mean variance : ReduceOrder := .leftFold) :
    (Op.layerNorm hlead hnormalized hx mean variance).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.layerNorm xs.1 [⟨1, Nat.one_lt_two⟩] xs.2.1 xs.2.2.1 xs.2.2.2.1.item mean
            variance, ())
        backward := fun xs g =>
          let gradients := LayerNorm.backward (input := xs.1) (scale := xs.2.1)
            (outputGradient := g.1) (epsilon := xs.2.2.2.1.item)
          (gradients.input, gradients.scale, gradients.bias, (), ())
        jvp? := some fun xs dxs =>
          (LayerNorm.jvp (x := xs.1) (tangent := dxs.1) (gamma := xs.2.1) (dgamma := dxs.2.1)
            (_beta := xs.2.2.1) (dbeta := dxs.2.2.1) (epsilon := xs.2.2.2.1.item), ()) } :=
  rfl

/-- The forward of `Op.batchNormRunning`: batch normalization along `dim` with the running
statistics, epsilon read from its scalar port. -/
theorem batchNormRunning_forward [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
    (x : Tensor α s) (gamma beta mean var : Tensor α [s.extent dim]) (epsilon : Tensor α []) :
    (((Op.batchNormRunning dim).rule? (α := α)).get rfl).forward
        (x, gamma, beta, mean, var, epsilon, ()) =
      (Tensor.batchNorm x dim gamma beta (.running mean var) epsilon.item, ()) :=
  rfl

end Op

end TorchLean
