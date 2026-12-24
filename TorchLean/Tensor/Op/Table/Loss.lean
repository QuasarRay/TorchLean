/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the losses

Each lemma here states one arm of `Op.rule?` for a regression loss (`mseLoss`, `l1Loss`,
`huberLoss`, `logCoshLoss`, `cosineLoss`), the margin loss `hingeLoss`, a likelihood loss
(`binaryCrossEntropy`, `binaryCrossEntropyWithLogits`, `crossEntropy` of logits and of
probabilities, `poissonNLLLoss`) or `distillLoss`.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction)
    (order : ReduceOrder := .leftFold) for mseLoss l1Loss huberLoss hingeLoss poissonNLLLoss
    logCoshLoss binaryCrossEntropy

rule_lemmas [Op.Capabilities α] {s : Shape} for binaryCrossEntropyWithLogits

rule_lemmas
  | cosineLoss [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
      (order : ReduceOrder := .leftFold) : Op.cosineLoss dims keepdim order
  /-- The rule of `Op.crossEntropy` of logits. -/
  | crossEntropy [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction)
      (denominator order : ReduceOrder := .leftFold) :
      Op.crossEntropy dim reduction .logits denominator order
  /-- The rule of `Op.crossEntropy` of probabilities. -/
  | crossEntropy_probabilities [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
      (reduction : Loss.Reduction) (denominator order : ReduceOrder := .leftFold) :
      Op.crossEntropy dim reduction .probabilities denominator order
  | distillLoss [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction)
      (denominator order : ReduceOrder := .leftFold) :
      Op.distillLoss dim reduction denominator order

end Op

end TorchLean
