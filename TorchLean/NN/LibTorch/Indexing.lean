/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.LibTorch.Tape
public import TorchLean.Tensor.Datatype
public import TorchLean.Tensor.Movement.Positions
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Axis moves and scatter positions for the CUDA row kernels

Adjacent swaps that move an axis to the front of a CUDA buffer and back, for the entries of
`TorchLean.LibTorch.OpKernel.ofOp` and the graph executor that read or write whole rows along that
axis, and `scatterBases`, the per-index-entry positions of a scatter read straight from the index
tensor's storage, which `scatterBases_eq` proves equal to `Shape.gatherBases` with no batch pairs.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

open TorchLean.Tensor

namespace Buffer

/-- An adjacent-swap depth as it crosses the CUDA ABI. The swap at depth `d` exchanges axes `d` and
`d + 1` of the buffer, and the Lean shape follows it at `d.toNat`, so both read the one depth. -/
abbrev SwapStep := UInt32

/-- Adjacent swaps that move `axis` to the outermost position. -/
def moveAxisToFrontDepths (axis : Nat) : List Nat :=
  (List.range axis).reverse

/-- The swap steps of `depths` on a buffer of rank `rank`: an error unless each depth has an axis
after it and fits the CUDA ABI. Swaps keep the rank, so the check holds along the whole list. -/
def checkedSwapSteps (rank : Nat) (depths : List Nat) : Result (List SwapStep) :=
  depths.mapM fun depth => do
    unless depth + 1 < rank do
      throw s!"autograd: cuda: an adjacent swap at depth {depth} needs rank {depth + 2}, \
        not {rank}"
    let some depth32 := Bytes.toUInt32? depth | throw SomeBuffer.tooLarge
    pure depth32

/-- Apply adjacent swaps in order, `s` being the buffer's shape before them. -/
def applySwaps (x : Buffer) (s : Shape) : List SwapStep → Buffer
  | [] => x
  | depth :: steps =>
      applySwaps (swapAdjacentAtDepth x s.toArray depth) (s.swapAdjacentAtDepth depth.toNat) steps

end Buffer

end LibTorch

namespace Shape

variable {s t : Shape}

/-- The row-major position in `s` that each entry of the index tensor of a scatter (no batch pairs)
names along the axes `dims`: entry `i` is `Σ_j index_i[j] · stride (dims[j])`, read from the index
tensor's storage at flat index `i`, with no coordinate built, one term per indexed axis and the
strides computed once. It is
`gatherBases dims []` of the index tuples (`scatterBases_eq`), the bases of the outer-sum positions
of `GatherValid.linearize_source_outer`. -/
def scatterBases (dims : List (Fin s.rank))
    (indices : Tensor (Port.IndexTuple (dims.map s.extent)) t) : Array Nat :=
  let strides := axisStrides dims
  Array.ofFn fun i : Fin (Shape.size t) =>
    tupleBase strides (Port.IndexTuple.toAxisTuple s.extent dims (indices.getFlat i))

/-- For axes without repeats, `scatterBases` is `gatherBases` with no batch pairs, at every index
tensor and every list of axes. -/
theorem scatterBases_eq (dims : List (Fin s.rank)) (h : dims.Nodup)
    (indices : Tensor (Port.IndexTuple (dims.map s.extent)) t) :
    scatterBases dims indices =
      gatherBases (t := t) dims [] (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices) := by
  unfold scatterBases gatherBases
  dsimp only
  congr 1
  funext i
  rw [tupleBase_axisStrides h _ (Coord.unlinearize i), Tensor.getFlat_eq_get]
  exact congrArg (fun p => gatherBase dims [] p _) (Tensor.map_apply _ _ _).symm

end Shape
end TorchLean
