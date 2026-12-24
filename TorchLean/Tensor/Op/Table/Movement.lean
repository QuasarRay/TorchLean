/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the data movements and indexing

Each lemma here states one arm of `Op.rule?` for a data movement (`reshape`, `permute`, `broadcast`,
`flip`, `slice`, `pad`, `indexAt`, `cat`, `broadcastedIota`) or an indexing operator (`gather`,
`scatter`, `embedding`, `fullLike`). Where an operator takes an element (`Op.Element`), its Boolean
and integer forms have lemmas of their own (`Op.rule?_reshape_bool`, `Op.rule?_reshape_integer`).

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {s : Shape} for fullLike

rule_lemmas [Op.Capabilities α] {num dim : Nat} {t : Shape} for embedding

rule_lemmas [Op.Capabilities α] (s : Shape) (dim : Fin s.rank) for broadcastedIota

rule_lemmas
  | gather [Op.Capabilities α] {s t : Shape} (dims : List (Fin s.rank))
      (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims) :
      Op.gather dims batchDims h
  /-- The rule of `Op.gather` at Booleans. -/
  | gather_bool [Op.Capabilities α] {s t : Shape} (dims : List (Fin s.rank))
      (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims) :
      Op.gather dims batchDims h .bool
  /-- The rule of `Op.gather` at integer words. -/
  | gather_integer [Op.Capabilities α] {s t : Shape} (dims : List (Fin s.rank))
      (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims)
      {signed : Bool} {width : Nat} : Op.gather dims batchDims h (.integer signed width)
  | reshape [Op.Capabilities α] {s t : Shape} (h : s.size = t.size) : Op.reshape h
  /-- The rule of `Op.reshape` at Booleans. -/
  | reshape_bool [Op.Capabilities α] {s t : Shape} (h : s.size = t.size) : Op.reshape h .bool
  /-- The rule of `Op.reshape` at integer words. -/
  | reshape_integer [Op.Capabilities α] {s t : Shape} (h : s.size = t.size) {signed : Bool}
      {width : Nat} : Op.reshape h (.integer signed width)
  | permute [Op.Capabilities α] {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
      (hout : out = s.permute perm) : Op.permute perm out hout
  /-- The rule of `Op.permute` at Booleans. -/
  | permute_bool [Op.Capabilities α] {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
      (hout : out = s.permute perm) : Op.permute perm out hout .bool
  /-- The rule of `Op.permute` at integer words. -/
  | permute_integer [Op.Capabilities α] {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
      (hout : out = s.permute perm) {signed : Bool} {width : Nat} :
      Op.permute perm out hout (.integer signed width)
  | broadcast [Op.Capabilities α] {s t : Shape} (dims : Fin s.rank → Fin t.rank)
      (h : Shape.BroadcastDims s t dims) : Op.broadcast dims h
  /-- The rule of `Op.broadcast` at Booleans. -/
  | broadcast_bool [Op.Capabilities α] {s t : Shape} (dims : Fin s.rank → Fin t.rank)
      (h : Shape.BroadcastDims s t dims) : Op.broadcast dims h .bool
  /-- The rule of `Op.broadcast` at integer words. -/
  | broadcast_integer [Op.Capabilities α] {s t : Shape} (dims : Fin s.rank → Fin t.rank)
      (h : Shape.BroadcastDims s t dims) {signed : Bool} {width : Nat} :
      Op.broadcast dims h (.integer signed width)
  | flip [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) : Op.flip dims
  /-- The rule of `Op.flip` at Booleans. -/
  | flip_bool [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) : Op.flip dims .bool
  /-- The rule of `Op.flip` at integer words. -/
  | flip_integer [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) {signed : Bool}
      {width : Nat} : Op.flip dims (.integer signed width)
  | slice [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
      (h : Shape.SliceValid s dims starts stops steps) : Op.slice dims starts stops steps h
  /-- The rule of `Op.slice` at Booleans. -/
  | slice_bool [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank))
      (starts stops steps : List Nat) (h : Shape.SliceValid s dims starts stops steps) :
      Op.slice dims starts stops steps h .bool
  /-- The rule of `Op.slice` at integer words. -/
  | slice_integer [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank))
      (starts stops steps : List Nat) (h : Shape.SliceValid s dims starts stops steps)
      {signed : Bool} {width : Nat} : Op.slice dims starts stops steps h (.integer signed width)
  | pad [Op.Capabilities α] {s : Shape} (low high interior : Fin s.rank → Nat) :
      Op.pad low high interior
  /-- The rule of `Op.pad` at Booleans. -/
  | pad_bool [Op.Capabilities α] {s : Shape} (low high interior : Fin s.rank → Nat) :
      Op.pad low high interior .bool
  /-- The rule of `Op.pad` at integer words. -/
  | pad_integer [Op.Capabilities α] {s : Shape} (low high interior : Fin s.rank → Nat)
      {signed : Bool} {width : Nat} : Op.pad low high interior (.integer signed width)
  | indexAt [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim)) :
      Op.indexAt dim index
  | cat [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (sizes : List Nat) : Op.cat dim sizes
  /-- The rule of `Op.cat` at Booleans. -/
  | cat_bool [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (sizes : List Nat) :
      Op.cat dim sizes .bool
  /-- The rule of `Op.cat` at integer words. -/
  | cat_integer [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (sizes : List Nat)
      {signed : Bool} {width : Nat} : Op.cat dim sizes (.integer signed width)
  | scatter [Op.Capabilities α] {s t : Shape} (reduce : Tensor.ScatterOp) (dims : List (Fin s.rank))
      (h : dims.Nodup) : Op.scatter (t := t) reduce dims h
  /-- The rule of `Op.scatter` at Booleans by replacement. -/
  | scatter_bool [Op.Capabilities α] {s t : Shape} (dims : List (Fin s.rank)) (h : dims.Nodup) :
      Op.scatter (t := t) .replace dims h .bool
  /-- A Boolean `Op.scatter` by a reduction has no rule. -/
  | scatter_bool_eq_none [Op.Capabilities α] {s t : Shape} (op : Tensor.ReduceOp)
      (includeSelf : Bool) (dims : List (Fin s.rank)) (h : dims.Nodup) :
      Op.scatter (t := t) (.reduce op includeSelf) dims h .bool
  /-- The rule of `Op.scatter` at integer words: wrapping sums and products, and the maximum and
  minimum in the type's order. -/
  | scatter_integer [Op.Capabilities α] {s t : Shape} (reduce : Tensor.ScatterOp)
      (dims : List (Fin s.rank)) (h : dims.Nodup) {signed : Bool} {width : Nat} :
      Op.scatter (t := t) reduce dims h (.integer signed width)

end Op

end TorchLean
