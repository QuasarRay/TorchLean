/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Check.ParseShape
public import TorchLean.Tensor.Einops.Ops.Einsum
public import TorchLean.Tensor.Einops.Ops.Pack
public import TorchLean.Tensor.Einops.Ops.Transform

/-!
# The programs of `einops` and `einops?`

Each entry names a program the einops syntax elaborates to, the number of its arguments, the
positions of its runtime tensor inputs, its `einops?` family, its denotation and its correctness
theorem. The programs are those of the operator table (`TorchLean.Einops.OpTable`), and
`Semantics.denoteEinsum`, which an einsum at a scalar in a higher universe runs. `einops?` reads the
table to find, classify and report applications. `einops` reads it to recognize and rewrite them.
-/

public meta section

namespace TorchLean.Einops

open Lean

/-- A program that `einops` and `einops?` recognize, or the `parse_shape` metadata check. -/
structure LoweringEntry where
  /-- The program constant. -/
  head : Name
  /-- The number of arguments of a complete application, implicit ones included. -/
  arity : Nat
  /-- The positions of the runtime tensor inputs among those arguments. -/
  tensorArguments : Array Nat
  /-- The family that `einops?` reports, absent outside the reported families. -/
  family? : Option String := none
  /-- The semantics that `correctness` identifies the program with. -/
  denotation : Name := .anonymous
  /-- Further semantic constants whose presence in a target shows the family. -/
  stages : Array Name := #[]
  /-- The correctness theorem of the program, anonymous for the metadata check and for a
  denotation. -/
  correctness : Name := .anonymous

namespace LoweringEntry

/-- Whether an expression applies the program to exactly `arity` arguments. -/
def isApp (entry : LoweringEntry) (expression : Expr) : Bool :=
  expression.isAppOfArity entry.head entry.arity

end LoweringEntry

namespace Report

/-- A declaration name as reports print it, relative to `TorchLean.Einops`. -/
def relativeName (name : Name) : String :=
  (name.replacePrefix `TorchLean.Einops .anonymous).toString

end Report

namespace LoweringEntry

/-- The rearrange program. -/
def rearrange : LoweringEntry where
  head := ``OpTable.rearrange
  arity := 4
  tensorArguments := #[3]
  family? := some "rearrange"
  denotation := ``Semantics.denoteRearrange
  correctness := ``OpTable.rearrange_eq_denoteRearrange

/-- The expand program. -/
def expand : LoweringEntry where
  head := ``OpTable.expand
  arity := 4
  tensorArguments := #[3]
  family? := some "expand"
  denotation := ``Semantics.denoteExpand
  correctness := ``OpTable.expand_eq_denoteExpand

/-- The reduction on the table, `Tensor.reduce` with a `ReduceOp`. -/
def reduce : LoweringEntry where
  head := ``OpTable.reduce
  arity := 8
  tensorArguments := #[5]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduce
  stages := #[``Semantics.denoteOrderedReduceNonempty]
  correctness := ``OpTable.reduce_eq_denoteOrderedReduce

/-- The mean on the table, `Tensor.mean`. -/
def mean : LoweringEntry where
  head := ``OpTable.mean
  arity := 6
  tensorArguments := #[4]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduce
  correctness := ``OpTable.mean_eq_denoteOrderedReduce

/-- The fold over the fibers of a reduction, with a seed and a finalizer. -/
def reduceFold : LoweringEntry where
  head := ``OpTable.reduceFold
  arity := 10
  tensorArguments := #[9]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduce
  correctness := ``OpTable.reduceFold_eq_denoteOrderedReduce

/-- The fold over nonempty fibers from the first entry of each. -/
def reduceNonemptyFold : LoweringEntry where
  head := ``OpTable.reduceNonemptyFold
  arity := 6
  tensorArguments := #[5]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduceNonempty
  correctness := ``OpTable.reduceNonemptyFold_eq_denoteOrderedReduceNonempty

/-- The reduction by a multiset aggregate of each fiber. -/
def reduceWith : LoweringEntry where
  head := ``OpTable.reduceWith
  arity := 7
  tensorArguments := #[6]
  family? := some "reduction"
  denotation := ``Semantics.denoteReduce
  correctness := ``OpTable.reduceWith_eq_denoteReduce

/-- The einsum on the table, its reduction order last. Its correctness theorem and its report are
those of the left fold, the order the `einsum` elaborator writes; the report reads no other
order. -/
def einsum : LoweringEntry where
  head := ``OpTable.Einsum.einsum
  arity := 9
  tensorArguments := #[7]
  family? := some "einsum"
  denotation := ``Semantics.denoteEinsum
  stages := #[``Semantics.einsumProduct]
  correctness := ``OpTable.Einsum.einsum_eq_denoteEinsum

/-- The einsum denotation, which an einsum at a scalar in a higher universe runs. -/
def einsumDenotation : LoweringEntry where
  head := ``Semantics.denoteEinsum
  arity := 8
  tensorArguments := #[7]
  family? := some "einsum"
  denotation := ``Semantics.denoteEinsum

/-- The pack program. -/
def pack : LoweringEntry where
  head := ``OpTable.pack
  arity := 4
  tensorArguments := #[3]
  family? := some "pack/unpack"
  denotation := ``Semantics.denotePack
  correctness := ``OpTable.pack_eq_denotePack

/-- The unpack program. -/
def unpack : LoweringEntry where
  head := ``OpTable.unpack
  arity := 4
  tensorArguments := #[3]
  family? := some "pack/unpack"
  denotation := ``Semantics.denoteUnpack
  correctness := ``OpTable.unpack_eq_denoteUnpack

/-- The `parse_shape` metadata check, which has no tensor input. -/
def parseShape : LoweringEntry where
  head := ``ParseShape.check
  arity := 2
  tensorArguments := #[]

end LoweringEntry

/-- The applications that `einops?` reports, with each family contiguous and in report order. -/
def reportedLowerings : Array LoweringEntry := #[
  LoweringEntry.rearrange, LoweringEntry.expand, LoweringEntry.reduce, LoweringEntry.mean,
  LoweringEntry.reduceFold, LoweringEntry.reduceNonemptyFold, LoweringEntry.reduceWith,
  LoweringEntry.einsum, LoweringEntry.einsumDenotation, LoweringEntry.pack, LoweringEntry.unpack,
  LoweringEntry.parseShape]

end TorchLean.Einops
