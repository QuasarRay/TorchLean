/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Tactic.Verify
public import TorchLean.Tensor.Einops.Ops.Einsum
public import TorchLean.Tensor.Einops.Ops.Pack
public import TorchLean.Tensor.Einops.Ops.Transform

/-!
# Verification rules for program lowering

Import this module to prove with `verify` that an einops program on the operator table preserves
the semantics of its checked plan. It tags the correctness theorems of the programs the einops
syntax elaborates to as `@[verify]` rules: rearrange, expand, the fiber folds and aggregates of a
reduction, einsum, pack and unpack, each equal to its denotation. The parser and the checker need
evidence of their own.
-/

public meta section

attribute [verify]
  TorchLean.Einops.OpTable.rearrange_eq_denoteRearrange
  TorchLean.Einops.OpTable.expand_eq_denoteExpand
  TorchLean.Einops.OpTable.reduceFold_eq_denoteOrderedReduce
  TorchLean.Einops.OpTable.reduceNonemptyFold_eq_denoteOrderedReduceNonempty
  TorchLean.Einops.OpTable.reduceWith_eq_denoteReduce
  TorchLean.Einops.OpTable.Einsum.einsum_eq_denoteEinsum
  TorchLean.Einops.OpTable.pack_eq_denotePack
  TorchLean.Einops.OpTable.unpack_eq_denoteUnpack
