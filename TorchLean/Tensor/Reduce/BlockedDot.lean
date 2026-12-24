/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public import FloatLib.Numerics.Reduction.Blocked

/-!
# The blocked order and FloatLib's blocked dot product

`ReduceOrder.blocked w` and FloatLib's `BlockedDot.kernelEntry` name one addition order: the start
value, then one partial per block of `w` entries, left to right. They differ inside a block, where
the order chains the block's entries from its first one and the kernel chains fused multiply-adds
from `zero`.

`fold_blocked` writes the order as a fold over its blocks' chains (`chainAt`), and
`fold_blocked_eq_kernelEntry` states when the two are the same function: with the multiply-add
`fun x y acc => add acc (mul x y)`, which rounds the product before adding it, and a `zero` that
`add` leaves alone on the left, the kernel from a start value is the `blocked w` fold of the
products, for any `add` and `mul`. No associativity is assumed. The hypothesis `add zero x = x`
holds in exact arithmetic; IEEE 754 addition fails it at `x = -0` and at a signaling NaN, so for
floating point the theorem applies where those operands are excluded. With a fused multiply-add
the kernel computes the same tree with each block's chain fused, which is why TorchLean's
reproducible matrix product and convolution (`TorchLean.Kernel.Matmul`, the schedule
`TorchLean.Tensor.ConvSchedule.reproducible` of `TorchLean.Tensor.conv`) are stated with
`kernelEntry` and not with the order `blocked 32`.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open FloatLib.Numerics.BlockedDot

namespace TorchLean.Tensor.ReduceOrder

variable {β γ δ : Type*}

/-- `blocks` evaluates alike on accumulators of equal value and leaves of equal values. -/
theorem eval_blocks_congr (w : Nat) (step : β → β → β) (v : γ → β) (v' : δ → β) :
    ∀ (acc : ReductionTree γ) (acc' : ReductionTree δ) (l : List γ) (l' : List δ),
      acc.eval step v = acc'.eval step v' → l.map v = l'.map v' →
        (blocks w acc l).eval step v = (blocks w acc' l').eval step v'
  | acc, acc', [], [], h, _ => by simpa [blocks] using h
  | _, _, [], _ :: _, _, h => by simp at h
  | _, _, _ :: _, [], _, h => by simp at h
  | acc, acc', x :: xs, x' :: xs', h, hl => by
    obtain ⟨hx, hxs⟩ := List.cons.inj hl
    rw [blocks, blocks]
    refine eval_blocks_congr w step v v' _ _ _ _ ?_ ?_
    · simp only [ReductionTree.eval, ReductionTree.eval_leftChain, h, hx]
      rw [← List.foldl_map (f := v) (g := step), ← List.foldl_map (f := v') (g := step),
        List.map_take, List.map_take, hxs]
    · rw [List.map_drop, List.map_drop, hxs]
termination_by _ _ l => l.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

/-- The number of blocks of `n + 1` entries is one more than `n / w`. -/
theorem blockCount_succ {w : Nat} (hw : 0 < w) (n : Nat) : blockCount w (n + 1) = n / w + 1 := by
  unfold blockCount
  rw [Nat.ceilDiv_eq_add_pred_div, show n + 1 + w - 1 = n + w by omega, Nat.add_div_right _ hw]

/-- After the first block of `n + 1` entries, `n / w` blocks remain. -/
theorem blockCount_sub_pred {w : Nat} (hw : 0 < w) (n : Nat) :
    blockCount w (n - (w - 1)) = n / w := by
  unfold blockCount
  rw [Nat.ceilDiv_eq_add_pred_div]
  by_cases h : w - 1 ≤ n
  · rw [show n - (w - 1) + w - 1 = n by omega]
  · rw [show n - (w - 1) + w - 1 = w - 1 by omega, Nat.div_eq_of_lt (by omega),
      Nat.div_eq_of_lt (by omega)]

/-- `blocks` over the values `g lo, …, g (lo + n - 1)`: from the accumulator, one step per block
`u`, with the chain of the block's values from its first one. -/
theorem eval_blocks_range' {w : Nat} (hw : 0 < w) (step : β → β → β) (g : Nat → β) :
    ∀ (n lo : Nat) (acc : β),
      (blocks w (.leaf acc) ((List.range' lo n).map g)).eval step id =
        (List.range' 0 (blockCount w n)).foldl (fun x u => step x
          ((List.range' (lo + u * w + 1) (min w (n - u * w) - 1)).foldl
            (fun y i => step y (g i)) (g (lo + u * w)))) acc
  | 0, lo, acc => by
    simp [blocks, ReductionTree.eval, blockCount]
  | n + 1, lo, acc => by
    have htake : (List.range' (lo + 1) n).take (w - 1) = List.range' (lo + 1) (min (w - 1) n) := by
      rcases Nat.le_total n (w - 1) with h | h
      · rw [List.take_range'_of_length_le h, Nat.min_eq_right h]
      · rw [List.take_range'_of_length_ge h, Nat.min_eq_left h]
    have hfirst : (blocks w (.leaf acc) ((List.range' lo (n + 1)).map g)).eval step id =
        (blocks w (.leaf (step acc ((List.range' (lo + 1) (min (w - 1) n)).foldl
          (fun y i => step y (g i)) (g lo)))) ((List.range' (lo + w) (n - (w - 1))).map g)).eval
            step id := by
      rw [List.range'_succ, List.map_cons, blocks]
      refine eval_blocks_congr w step id id _ _ _ _ ?_ ?_
      · simp only [ReductionTree.eval, ReductionTree.eval_leftChain, id, ← List.map_take, htake,
          List.foldl_map]
      · rw [← List.map_drop, List.drop_range', Nat.mul_one,
          show lo + 1 + (w - 1) = lo + w by omega]
    rw [hfirst, eval_blocks_range' hw step g (n - (w - 1)) (lo + w), blockCount_sub_pred hw,
      blockCount_succ hw, List.range'_succ, List.foldl_cons, ← List.map_add_range' (a := 1) 0,
      List.foldl_map]
    simp only [Nat.zero_mul, Nat.add_zero, Nat.sub_zero]
    rw [show min w (n + 1) - 1 = min (w - 1) n by omega]
    refine List.foldl_ext _ _ _ fun x u _ => ?_
    rw [show (1 + u) * w = u * w + w by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm],
      show lo + w + u * w = lo + (u * w + w) by omega,
      show n - (w - 1) - u * w = n + 1 - (u * w + w) by omega]
termination_by n => n
decreasing_by omega

/-- The chain of the `len` values from position `lo` on, from the first of them: a block of the
order `blocked w`. -/
def chainAt (step : β → β → β) (value : Nat → β) (lo len : Nat) : β :=
  (List.range' (lo + 1) (len - 1)).foldl (fun y i => step y (value i)) (value lo)

/-- The order `blocked w` steps from the start value through the chains of its blocks of `w`
consecutive entries, the last one cut at the end. -/
theorem fold_blocked {w : Nat} (hw : 0 < w) (step : β → β → β) (value : Nat → β) (start : β)
    (n : Nat) :
    (blocked w).fold n step start (fun i => value i) =
      (List.range' 0 (blockCount w n)).foldl
        (fun x u => step x (chainAt step value (u * w) (min w (n - u * w)))) start := by
  have hleaves : ((List.finRange n).map some).map
      (fun x : Option (Fin n) => x.elim start fun i => value i) = (List.range' 0 n).map value := by
    rw [List.map_map, ← List.range_eq_range', ← List.map_coe_finRange_eq_range, List.map_map]
    rfl
  refine (eval_blocks_congr w step (fun x : Option (Fin n) => x.elim start fun i => value i) id
    (.leaf none) (.leaf start) ((List.finRange n).map some) ((List.range' 0 n).map value) rfl
    (hleaves.trans (List.map_id _).symm)).trans ?_
  rw [eval_blocks_range' hw]
  simp only [Nat.zero_add, chainAt]

/-- **The blocked order is the kernel's order.** With the multiply-add that rounds the product
and then adds it, and a `zero` that `add` leaves alone on the left, FloatLib's blocked dot product
from a start value is the `blocked w` fold of the products, for every `add` and `mul`. -/
theorem fold_blocked_eq_kernelEntry (mul add : β → β → β) (zero : β)
    (hzero : ∀ x, add zero x = x) (a b : Nat → β) {w : Nat} (hw : 0 < w) (K : Nat) (start : β) :
    (blocked w).fold K add start (fun i => mul (a i) (b i)) =
      kernelEntry (fun x y acc => add acc (mul x y)) add zero a b w K (some start) := by
  rw [fold_blocked hw add (fun i => mul (a i) (b i))]
  simp only [kernelEntry, chainAt]
  refine List.foldl_ext _ _ _ fun x u hu => ?_
  have hu' : u * w < K :=
    mul_lt_of_lt_blockCount hw (by simpa using (List.mem_range'_1.mp hu).2)
  congr 1
  unfold blockPartial blockDot
  rw [show min ((u + 1) * w) K - u * w = min w (K - u * w) - 1 + 1 by
      rw [Nat.add_mul, Nat.one_mul]; omega,
    List.range'_succ, List.foldl_cons]
  simp only [hzero]

end TorchLean.Tensor.ReduceOrder
