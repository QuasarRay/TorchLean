/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the random operators

Each lemma here states one arm of `Op.rule?` for a keyed draw (`rand`, `randn`, `bernoulli`) or
for `dropout`, which takes its uniform draws as an input.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {s : Shape} (key : UInt64) for rand randn bernoulli

rule_lemmas [Op.Capabilities α] {s : Shape} for dropout

end Op

end TorchLean
