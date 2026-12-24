/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.ShapeErasure
public meta import TorchLean.Tensor.ShapeErasure

/-!
# Packs in compiled code

Compiled code appends to, extends and reindexes a pack over one index list computed once, and lists
its entries by pushing onto one array (`TorchLean/Tensor/Pack.lean`), each through a `@[csimp]`
theorem. The shapes and the entries read back from the cells of the results are those of the
definitions.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Pack

open TorchLean

/-- A pack of a `[2]` tensor of ones and a `[3, 1]` tensor of twos. -/
def pair : TensorPack Nat [[2], [3, 1]] :=
  .cons (Tensor.full [2] 1) (.cons (Tensor.full [3, 1] 2) .nil)

/-- The shape and the entries of every tensor of a pack, as compiled code reads them. -/
def entries {ss : List Shape} (tensors : TensorPack Nat ss) : List (Shape × Array Nat) :=
  (TensorPack.erase tensors).toList.map fun entry => (entry.shape, entry.tensor.toArray)

#guard entries pair == [([2], #[1, 1]), ([3, 1], #[2, 2, 2])]
#guard entries (Pack.append pair pair) == entries pair ++ entries pair
#guard entries (Pack.append (.nil : TensorPack Nat []) pair) == entries pair
#guard entries (Pack.snoc pair (Tensor.full [1] 3)) == entries pair ++ [([1], #[3])]
#guard entries (TensorPack.stackLeading [2] fun _ => pair) ==
  [([2, 2], #[1, 1, 1, 1]), ([2, 3, 1], #[2, 2, 2, 2, 2, 2])]
#guard Pack.toArray (β := Nat) (ss := [(), (), ()]) (.cons 7 (.cons 8 (.cons 9 .nil))) == #[7, 8, 9]

-- Pushing the shape-erased tensors of a pack onto an array appends its shape erasure.
example {α : Type} [Storage α] {ss : List Shape} (tensors : TensorPack α ss)
    (acc : Array (SomeTensor α)) :
    tensors.pushOnto SomeTensor.ofTensor acc = acc ++ TensorPack.erase tensors := by
  rw [Pack.pushOnto_eq, TensorPack.erase_eq_toArray]

end TorchLeanTest.Tensor.Pack
