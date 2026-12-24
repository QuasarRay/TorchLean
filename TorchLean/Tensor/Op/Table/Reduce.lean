/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the reductions and the operators along an axis

Each lemma here states one arm of `Op.rule?` for `reduce`, `mean`, a cumulative operator,
`selectiveScan`, a softmax (`softmax`, `logSoftmax`, `maskedSoftmax`) or an ordering (`sort`,
`topk`, `argmax`, `argmin`, `topkMask`). `rule?_reduce`, `rule?_mean`, `rule?_cumsum`,
`rule?_cumprod`, `rule?_cummax` and `rule?_cummin` state the rule in every order, the left fold by
default, through `Tensor.reduce`, `Tensor.mean`, `Tensor.cumsum`, `Tensor.cumprod`, `Tensor.cummax`
and `Tensor.cummin` at that order.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas
  /-- The rule of `Op.cumsum` in the order `order`. -/
  | cumsum [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
      Op.cumsum dim order
  | softmax [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
      (denominator : ReduceOrder := .leftFold) : Op.softmax dim denominator
  | logSoftmax [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
      (denominator : ReduceOrder := .leftFold) : Op.logSoftmax dim denominator
  | sort [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (descending : Bool) :
      Op.sort dim descending
  /-- The rule of `Op.sort` at Booleans, `false` first. -/
  | sort_bool [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (descending : Bool) :
      Op.sort dim descending .bool
  /-- The rule of `Op.sort` at integer words, by their values. -/
  | sort_integer [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (descending : Bool)
      {signed : Bool} {width : Nat} : Op.sort dim descending (.integer signed width)
  | topk [Op.Capabilities α] {s : Shape} (k : Nat) (dim : Fin s.rank) (h : k ≤ s.extent dim)
      (largest : Bool) : Op.topk k dim h largest
  /-- The rule of `Op.cumprod` in the order `order`. -/
  | cumprod [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
      Op.cumprod dim order
  /-- The rule of `Op.cummax` in the order `order`. -/
  | cummax [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
      Op.cummax dim order
  /-- The rule of `Op.cummin` in the order `order`. -/
  | cummin [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (order : ReduceOrder := .leftFold) :
      Op.cummin dim order
  | argmax [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (keepdim : Bool)
      (h : 0 < s.extent dim) : Op.argmax dim keepdim h
  | argmin [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (keepdim : Bool)
      (h : 0 < s.extent dim) : Op.argmin dim keepdim h
  /-- The rule of `Op.reduce` in the order `order`. -/
  | reduce [Op.Capabilities α] {s : Shape} (op : Tensor.ReduceOp) (dims : List (Fin s.rank))
      (keepdim : Bool) (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
      (order : ReduceOrder := .leftFold) : Op.reduce op dims keepdim h order
  /-- The rule of `Op.mean` in the order `order`. -/
  | mean [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
      (order : ReduceOrder := .leftFold) : Op.mean dims keepdim order
  | maskedSoftmax [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
      (denominator : ReduceOrder := .leftFold) : Op.maskedSoftmax dim denominator
  | topkMask [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (k : Nat) : Op.topkMask dim k
  | selectiveScan [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (sharedA sharedB : Bool) :
      Op.selectiveScan dim sharedA sharedB

end Op

end TorchLean
