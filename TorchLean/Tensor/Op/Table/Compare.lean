/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the comparisons and logical operators

Each lemma here states one arm of `Op.rule?` for a comparison (`eq`, `ne`, `lt`, `le`, `gt` and
`ge`, at the scalar and at integer words), a predicate (`isNaN`, `isInf`, `isFinite`) or a logical
operator on Boolean tensors.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {s : Shape} for eq ne lt le gt ge isNaN isInf isFinite logicalNot
    logicalAnd logicalOr logicalXor

rule_lemmas
  /-- The rule of `Op.eq` at integer words. -/
  | eq_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.eq (s := s) (.integer signed width)
  /-- The rule of `Op.ne` at integer words. -/
  | ne_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.ne (s := s) (.integer signed width)
  /-- The rule of `Op.lt` at integer words, in the type's order. -/
  | lt_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.lt (s := s) (.integer signed width)
  /-- The rule of `Op.le` at integer words, in the type's order. -/
  | le_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.le (s := s) (.integer signed width)
  /-- The rule of `Op.gt` at integer words, in the type's order. -/
  | gt_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.gt (s := s) (.integer signed width)
  /-- The rule of `Op.ge` at integer words, in the type's order. -/
  | ge_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.ge (s := s) (.integer signed width)

end Op

end TorchLean
