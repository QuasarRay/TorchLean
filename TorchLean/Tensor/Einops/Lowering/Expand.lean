/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Transform.RearrangeExpand -- shake: keep
public import TorchLean.Tensor.Einops.Semantics.Transform.Reduction -- shake: keep

/-!
# Direct lowering for expand

`Lowering.expand` fills the row-major output of a checked expand in one pass. For each output flat
index, the checked axis projection computes the corresponding input coordinate after forgetting
every introduced axis, and the entry is read from the input tensor's storage.

Its correctness theorem compares this fill with the independent coordinate denotation for every
scalar type, rank, and checked expand pattern. The syntax runs the expand on the operator table
(`OpTable.expand`).
-/

@[expose] public section

namespace TorchLean.Einops

universe u

namespace Lowering

/--
Expand a tensor by filling one output buffer from the certified output-to-input coordinate map.
-/
def expand {α : Type u} [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  Tensor.ofFlatFn fun outputFlatIndex =>
    inputTensor <|
      checked.inputOfOutput
        checked.input_subset_of_expand
        (Shape.Coord.unlinearize outputFlatIndex)

/--
The row-major expand fill equals the independent coordinate denotation.
-/
@[grind =, einops =, einops_simps] theorem expand_eq_denoteExpand {α : Type u}
    [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) :
    expand checked inputTensor =
      Semantics.denoteExpand checked inputTensor := by
  ext outputCoordinate
  simp [expand, Semantics.denoteExpand_apply]

end Lowering

end TorchLean.Einops
