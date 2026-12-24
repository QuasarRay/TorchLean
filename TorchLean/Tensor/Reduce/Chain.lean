/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.BlockedDot

/-!
# Folds computed in parts from candidate starts

A left fold over the parts `chunk 0, chunk 1, …` of a list is a chain: part `k` starts from the fold
of the parts before it. A step that does not associate, such as a rounded addition, does not let a
part be folded before that start is known. A device can still fold the parts at once: it guesses,
for each part `k`, candidate starts `candidate k d`, and tabulates the fold of the part from every
one of them. When the first part's chosen candidate is the start value, and each part's chosen
candidate is the entry of the table of the part before at that part's choice, the chosen candidates
are the fold's values at the parts, exactly, whatever the step is and however the candidates were
guessed.

`foldl_eq_of_chain` is that statement, and `ReduceOrder.fold_blocked_eq_of_chain` the one the
device's prefix sums use (`Buffer.cumsumAxis`, `csrc/libtorch/scan.cpp`): the fold of any prefix in
the order `blocked w`, the left fold `blocked 1` among them, is the fold of the blocks from the
start of the part that holds its end on, from that part's chosen candidate. There the candidates are
the 32 values around an estimate, and the kernel repeats its guesses until every choice satisfies
the hypotheses, which it tests on the words. That the kernel runs this algorithm is trusted, and its
results are tested against the reference; the theorems are about the algorithm.
-/

@[expose] public section

namespace TorchLean.List

variable {β γ δ : Type*}

/-- **The chosen candidates of a chain are the fold.** If the choice of the first of `parts` parts
is the start value, and the choice of each later part is the fold of the part before it from that
part's choice, then the choice of part `k` is the fold of all the parts before it. -/
theorem foldl_eq_of_chain (step : γ → β → γ) {start : γ} {parts : Nat} (chunk : Nat → List β)
    (candidate : Nat → δ → γ) (choice : Nat → δ) (first : candidate 0 (choice 0) = start)
    (next : ∀ k, k + 1 < parts → candidate (k + 1) (choice (k + 1)) =
      (chunk k).foldl step (candidate k (choice k))) {k : Nat} (hk : k < parts) :
    candidate k (choice k) = ((List.range k).flatMap chunk).foldl step start := by
  induction k with
  | zero => simpa using first
  | succ k ih =>
    rw [next k hk, ih (Nat.lt_of_succ_lt hk), List.range_succ, List.flatMap_append,
      List.foldl_append]
    simp

end TorchLean.List

namespace TorchLean.Tensor.ReduceOrder

open FloatLib.Numerics FloatLib.Numerics.BlockedDot

variable {β δ : Type*}

/-- **A prefix in the order `blocked w` from the candidates of a chain.** The blocks are grouped in
parts of `c`. If the choice of the first part is the start value, and the choice of each later part
is the fold of the part before it from that part's choice, then the fold of the first `n` entries,
for every `n` from the start of part `k` on, is the fold of the blocks from there on from the choice
of part `k`. -/
theorem fold_blocked_eq_of_chain {w : Nat} (hw : 0 < w) (step : β → β → β) (value : Nat → β)
    {start : β} {parts c : Nat} (candidate : Nat → δ → β) (choice : Nat → δ)
    (first : candidate 0 (choice 0) = start)
    (next : ∀ k, k + 1 < parts → candidate (k + 1) (choice (k + 1)) =
      (List.range' (k * c) c).foldl (fun x u => step x (chainAt step value (u * w) w))
        (candidate k (choice k)))
    {k n : Nat} (hk : k < parts) (hn : k * c * w ≤ n) :
    (blocked w).fold n step start (fun i => value i) =
      (List.range' (k * c) (blockCount w n - k * c)).foldl
        (fun x u => step x (chainAt step value (u * w) (min w (n - u * w))))
        (candidate k (choice k)) := by
  have hcount : k * c ≤ blockCount w n := by
    by_contra h
    have hlt : blockCount w n * w < k * c * w := Nat.mul_lt_mul_of_pos_right (by omega) hw
    exact absurd (le_blockCount_mul w n hw) (by omega)
  have hparts : (List.range k).flatMap (fun p => List.range' (p * c) c) =
      List.range' 0 (k * c) := by
    clear hk hn hcount
    induction k with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.flatMap_append, ih, List.flatMap_singleton,
        Nat.succ_mul, ← List.range'_append_1, Nat.zero_add]
  rw [fold_blocked hw, List.foldl_eq_of_chain _ (fun p => List.range' (p * c) c) candidate choice
    first next hk, hparts, show blockCount w n = k * c + (blockCount w n - k * c) by omega,
    ← List.range'_append_1, List.foldl_append, Nat.zero_add, Nat.add_sub_cancel_left]
  congr 1
  refine List.foldl_ext _ _ _ fun x u hu => ?_
  have hu : u < k * c := by simpa using (List.mem_range'_1.mp hu).2
  have : (u + 1) * w ≤ k * c * w := Nat.mul_le_mul_right w hu
  rw [Nat.min_eq_left (by rw [Nat.add_mul] at this; omega)]

end TorchLean.Tensor.ReduceOrder
