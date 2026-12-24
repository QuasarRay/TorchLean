/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Stride
public import TorchLean.Tensor.Op.Invoke
public import TorchLean.Tensor.Op.Semantics
public import TorchLean.Tensor.Op.Table.Reduce
public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.LibTorch.Contract
public import TorchLean.Verify.Floats.IEEE754.Order

public import TorchLean.Verify.Floats.IEEE754.Family

/-!
# The deterministic CUDA sum

TorchLean's model of LibTorch's deterministic CUDA tree sum, the native flat sum when deterministic
algorithms are enabled: the fold of its inputs in the order `Tensor.ReduceOrder.cudaTree`, the grid
`Tensor.ReduceOrder.grid 256 65535`. The LibTorch CUDA backend is an FFI boundary: this module
states the order and proves error bounds for any result that agrees with it. That the native sum
agrees with the model is checked on fixtures, not proved.

- `reduceSumTree`: the fold of the inputs in `cudaTree` from `+0`, over the values of any format of
  FloatLib's configured binary family. Compiled code runs the grid's passes (`gridEval`).
- `abs_reduceSumTree_sub_le`: in an IEEE format a finite result is within the unit-roundoff
  enclosure of the exact sum at the depth of the order's tree without its start leaves
  (`ReduceOrder.pruneDepth`): at most `n - 1`, the left fold's, at most
  `gridPruneDepth 256 65535 n` (`ReduceOrder.pruneDepth_grid_le`), and `⌈log₂ n⌉` up to 256
  entries (`ReduceOrder.gridPruneDepth_of_le`). It is `IEEE754.abs_fold_add_sub_sum_le`, which
  bounds a fold from a zero start value in any order, at `cudaTree`: an addition of a zero rounds
  nothing.
- `abs_toReal_sub_sum_le`: the same bound for a finite native sum that agrees with
  `reduceSumTree` up to NaN encodings.
- `reduce_sum_cudaTree_mem_allowed`: the model on each fiber is a member of the zero-start order
  family of `Op.reduce .sum`, over any axes of any shape, the outputs `Op.allowed` allows under the
  orders `anyStart` admits, every schedule kept, at the configured `Context`. So a spec that admits
  those orders at a sum, such as `IR.Graph.spec` under them, allows it.
  `reduceSumTree_mem_allowed` is its case at a vector.

From one input on, `cudaTree` does not satisfy `ReduceOrder.Covers` (`ReduceOrder.covers_grid_iff`):
each of its lanes starts from the start value. So `IEEE754.abs_fold_add_sub_le` does not apply to
it, and `IEEE754.abs_fold_add_sub_sum_le` needs no coverage premise.

`TorchLeanTest/CUDA/ReduceTree.lean` compares the native binary32 sum with
`reduceSumTree` on fixtures, counting any two NaN results as equal. LibTorch, its CUDA
dependencies, compiler flags, GPU hardware and driver behavior are assumptions, not proved by Lean.

External references for the assumptions named here:

- IEEE 754-2019 defines binary32 and binary64 arithmetic and special values:
  https://standards.ieee.org/ieee/754/6210/
- NVIDIA CUDA C Programming Guide documents the CUDA execution and memory model:
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toReal)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean.LibTorch

open FloatLib.Floats.Formats.BinaryInterchange
open IEEE754 (evalSum)
open Contract (EqUpToNaN)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## The deterministic CUDA sum

The native flat sum when deterministic algorithms are enabled (`deterministic_sum` in
`csrc/libtorch/torchlean.cpp`, one launch of `exact::grid` a pass) is the grid order
`cudaTree`. Otherwise the native sum is `aten::sum`, whose order is implementation-defined and which
nothing here describes. One pass over `m` values uses `min (⌈m / 256⌉) 65535` blocks of 256 lanes
and the stride `256 · blocks`. Every lane starts at `+0` and adds the inputs at its index plus each
multiple of the stride, in increasing order, and a lane past the end adds nothing. Each block then
halves its lanes eight times, lane `i` becoming lane `i` plus lane `i + width`, and the block
results are the next pass's values. Passes repeat while more than one value remains, a single value
also takes one pass, and no values sum to `+0`. The zero additions are part of the order: they
decide signed zeros (a lone `-0` sums to `+0`). The order differs from the left fold: on binary32
`[2^26, 1, -2^26]` the fold gives `0` and the tree `1`.
-/

open Tensor (ReduceOrder)

/-- The deterministic CUDA sum of `xs`: the fold of its entries in the order `cudaTree` from
`+0`. -/
def reduceSumTree [ExecFloat.Add (Configured.Family format code plan)] (xs : List Value) :
    Value :=
  ReduceOrder.cudaTree.fold xs.length (· + ·) ExecFloat.Binary.zero (xs[·])

section Enclosure

variable [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

/-- In an IEEE format a finite deterministic CUDA sum is within the unit-roundoff enclosure of the
exact sum of its inputs at the depth of its order's tree without the start leaves. -/
theorem abs_reduceSumTree_sub_le (xs : List Value)
    (hresult : isFinite (reduceSumTree xs) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |toReal (reduceSumTree xs) - (xs.map toReal).sum| ≤
      ((1 + Model.unitRoundoffAt format) ^ ReduceOrder.cudaTree.pruneDepth xs.length - 1) *
        (xs.map fun x => |toReal x|).sum := by
  have h := IEEE754.abs_fold_add_sub_sum_le _ _ (by simp [ExecFloat.Binary.zero]) _ hresult
    hformat
  rw [← List.ofFn_getElem_eq_map, ← List.ofFn_getElem_eq_map, List.sum_ofFn, List.sum_ofFn]
  exact h

/-- A finite native sum that agrees with the deterministic CUDA sum up to NaN encodings has the
same enclosure. -/
theorem abs_toReal_sub_sum_le {native : Value} {xs : List Value}
    (h : EqUpToNaN native (reduceSumTree xs)) (hresult : isFinite native = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |toReal native - (xs.map toReal).sum| ≤
      ((1 + Model.unitRoundoffAt format) ^ ReduceOrder.cudaTree.pruneDepth xs.length - 1) *
        (xs.map fun x => |toReal x|).sum := by
  have heq := h.eq_of_isFinite hresult
  rw [heq] at hresult ⊢
  exact abs_reduceSumTree_sub_le xs hresult hformat

end Enclosure

/-! ## A member of the order family -/

/-- The zero of the configured `Context` is positive zero. -/
theorem zero_eq_binaryZero : (0 : Value) = ExecFloat.Binary.zero := by
  rw [← ExecFloat.Binary.ofModel_toModel (0 : Value), IEEE754.toModel_zero]
  rfl

/-- The deterministic CUDA sum of the values of a function is their fold in the order `cudaTree`
from zero. -/
theorem reduceSumTree_ofFn {n : Nat} (v : Fin n → Value) :
    reduceSumTree (List.ofFn v) = ReduceOrder.cudaTree.fold n (· + ·) 0 v := by
  have key : ∀ (m : Nat) (hm : m = n) (w : Fin m → Value), (∀ i, w i = v (Fin.cast hm i)) →
      ReduceOrder.cudaTree.fold m (· + ·) 0 w = ReduceOrder.cudaTree.fold n (· + ·) 0 v := by
    intro m hm
    subst hm
    intro w hw
    exact congrArg _ (funext hw)
  rw [reduceSumTree, ← zero_eq_binaryZero]
  exact key _ (List.length_ofFn (f := v)) _ fun i => by simp [Fin.cast]

/-- **The deterministic CUDA sum of each fiber is a member of `Op.reduce .sum`'s zero-start order
family**, for every shape, every list of distinct axes, kept or not, and whatever order the
operator declares: the output whose entry at `c` is `reduceSumTree` of the entries of `c`'s fiber in
row-major order is the forward of the operator at the order `cudaTree`
(`Tensor.reduce_sum_apply_eq_fold`), which `anyStart` admits, at the configured `Context`. That the
native sum agrees with the model is checked on fixtures (`TorchLeanTest/CUDA/ReduceTree.lean`,
`TorchLeanTest/CUDA/Order.lean`), not proved. `cudaTree` does not cover `n ≥ 1` entries, so the
covering orders do not admit it at an operator whose own order is another. -/
theorem reduce_sum_cudaTree_mem_allowed {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : Tensor.ReduceOp.sum = .max ∨ Tensor.ReduceOp.sum = .min → ∀ d ∈ dims, 0 < s.extent d)
    (order : ReduceOrder)
    (hdims : dims.Nodup) (x : Tensor Value s) :
    Op.allowed Op.OrderRule.anyStart.orderChoices (Op.reduce .sum dims keepdim h order)
      [⟨.value s, x⟩]
      [⟨.value (s.reduce dims keepdim), Tensor.ofCoordFn fun c => reduceSumTree <|
        List.ofFn fun i => x (s.reduceSource dims keepdim c (Shape.Coord.unlinearize i))⟩] := by
  have check : ((Op.reduce (s := s) .sum dims keepdim h order).withChoice
      { orders := [("order", ReduceOrder.cudaTree)] }).check = .ok () := by
    show ((unless dims.Nodup do throw "reduce requires distinct axes") >>=
      fun _ => Op.checkOrder "reduce" .leftFold (Shape.size (s.selectAxes dims))) = .ok ()
    simp [Op.checkOrder, hdims]
  refine ⟨{ orders := [("order", ReduceOrder.cudaTree)] },
    ⟨Op.OrderRule.admits_anyStart.2 check, rfl⟩, ?_⟩
  rw [Op.invokeAt_eq_ok_iff]
  have hs := Op.rule?_reduce (α := Value) (s := s) .sum dims keepdim h ReduceOrder.cudaTree
  refine ⟨(x, ()), _, check, ?_, hs, Op.validate_eq_ok _ rfl hs _, ?_⟩
  · simp [Port.Values.ofErased, Port.read_self, bind, Except.bind, pure, Except.pure]
  · simp only [Port.Values.toErased, List.cons.injEq, and_true]
    congr 1
    apply Tensor.ext
    intro o
    rw [Tensor.get_ofCoordFn, reduceSumTree_ofFn, Tensor.reduce_sum_apply_eq_fold]

/-- **The deterministic CUDA sum of a vector is a member of `Op.reduce .sum`'s zero-start order
family**: `reduce_sum_cudaTree_mem_allowed` at a sum over the one axis of a vector. -/
theorem reduceSumTree_mem_allowed (xs : List Value) :
    Op.allowed Op.OrderRule.anyStart.orderChoices
      (Op.reduce (s := [xs.length]) .sum [⟨0, Nat.zero_lt_one⟩] false (by simp) .leftFold)
      [⟨.value [xs.length], Tensor.ofFn fun i => xs[i]⟩]
      [⟨.value (Shape.reduce [xs.length] [⟨0, Nat.zero_lt_one⟩] false),
        Tensor.ofCoordFn fun _ => reduceSumTree xs⟩] := by
  have hindex : ∀ i : Fin (Shape.size [xs.length]),
      ((Shape.Coord.unlinearize (s := [xs.length]) i).1 : Nat) = i := fun i => by
    rw [Shape.Coord.unlinearize_eq_unlinearizeFast]
    simp [Shape.Coord.unlinearizeFast, Shape.size]
  have hsize : Shape.size (Shape.selectAxes [xs.length] [⟨0, Nat.zero_lt_one⟩]) = xs.length := by
    rw [show Shape.selectAxes [xs.length] [⟨0, Nat.zero_lt_one⟩] = [xs.length] from rfl]
    simp [Shape.size]
  have hfiber (c) : List.ofFn (fun i => (Tensor.ofFn fun i => xs[i] : Tensor Value [xs.length])
      (Shape.reduceSource [xs.length] [⟨0, Nat.zero_lt_one⟩] false c (Shape.Coord.unlinearize i))) =
        xs := by
    refine List.ext_getElem (List.length_ofFn.trans hsize) fun i h₁ h₂ => ?_
    refine (List.getElem_ofFn h₁).trans ((Tensor.ofFn_apply _ _).trans ?_)
    exact congrArg xs.get (Fin.ext (hindex ⟨i, by simpa [Shape.size] using h₂⟩) :
      _ = (⟨i, h₂⟩ : Fin xs.length))
  have h := reduce_sum_cudaTree_mem_allowed (s := [xs.length]) [⟨0, Nat.zero_lt_one⟩] false
    (by simp)
    .leftFold (by simp) (Tensor.ofFn fun i => xs[i])
  simp only [hfiber] at h
  exact h

end TorchLean.LibTorch
