/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Tree
public import Mathlib.Data.Nat.Log
public import TorchLean.Tensor.Stride

import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
# Grid reductions

A GPU reduction kernel runs a grid of blocks of lanes. In one pass over `m` values with `W` lanes
per block and `B` blocks, lane `j` starts from the start value and adds the values
`j, j + W·B, j + 2·W·B, …` below `m` in increasing order, a lane past the values keeping the start
value alone. Each block then halves its lanes: lane `i` combined with lane `i + W / 2`, then lane
`i` with lane `i + W / 4`, down to one lane. The block results are the values of the next pass,
until one value remains. This module evaluates that schedule over any carrier and any step, as the
order `Tensor.ReduceOrder.grid` reads it (`TorchLean.Tensor.Reduce.ReduceOrder`):

- `gridEval w c step start m value`: the schedule with `gridWidth w` lanes per block, `w` rounded up
  to a power of two and at least `2`, and at most `max c 1` blocks a pass (`gridBlocks`). No values
  give the start value. Every lane starts from the start value, so over trees the schedule has a
  start leaf in every lane, at least two in all from one value on (`two_le_gridEval` counts them).
  In a block the lanes past the values are combined once per
  level (`halvingPad`), so a pass costs one step per value plus a step per level and block.
- `map_gridEval`: a map that carries one step to another carries the schedule of the one to that of
  the other. So the schedule over trees, evaluated, is the schedule over the leaves' values.
- `gridEval_add_eq_sum`: from zero, in a commutative monoid, the schedule sums the values.
- `countP_leaves_gridEval` and `depth_gridEval_le`: over trees, the leaves hold each value once, and
  the depth is at most `gridDepth`, the sum over the passes of the longest lane and the levels.

The deterministic CUDA sum (`deterministic_sum` in `csrc/libtorch/torchlean.cpp`, one launch of
`exact::grid` a pass) is the schedule at `w = 256` and `c = 65535`.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Tensor.ReduceOrder

variable {β γ : Type*}

/-! ## The schedule -/

/-- The levels of the halving in a block of a grid of width `w`: `⌈log₂ w⌉`, at least `1`. -/
def gridLevels (w : Nat) : Nat := max 1 (Nat.clog 2 w)

/-- The lanes of a block of a grid of width `w`, `2 ^ gridLevels w`: the width rounded up to a power
of two, at least `2`. -/
def gridWidth (w : Nat) : Nat := 2 ^ gridLevels w

/-- The blocks of one pass over `m` values of a grid of width `w` and at most `c` blocks:
`min ⌈m / gridWidth w⌉ (max c 1)`. -/
def gridBlocks (w c m : Nat) : Nat := min ((m + gridWidth w - 1) / gridWidth w) (max c 1)

/-- The lanes of that pass, the stride of each lane: `gridWidth w * gridBlocks w c m`. -/
def gridStride (w c m : Nat) : Nat := gridWidth w * gridBlocks w c m

/-- The lane at position `j` and stride `S` over `m` values, `t` more steps from the accumulator
`acc`: each step adds the value at the position when the position is below `m`, then moves `S` on.
-/
def gridLane (step : β → β → β) (value : Nat → β) (m S : Nat) : Nat → Nat → β → β
  | _, 0, acc => acc
  | j, t + 1, acc => gridLane step value m S (j + S) t (if j < m then step acc (value j) else acc)

/-- The halving of `2 ^ k` lanes, lane `i` holding `value i` below `r` and `pad` from `r` on: lane
`i` combined with lane `i + 2 ^ (k - 1)`, then the first `2 ^ (k - 1)` results by the same rule. The
lanes from `r` on are combined once per level, as `pad` with itself. -/
def halvingPad (step : β → β → β) : Nat → β → Nat → (Nat → β) → β
  | 0, pad, r, value => if 0 < r then value 0 else pad
  | k + 1, pad, r, value =>
    halvingPad step k (step pad pad) (min r (2 ^ k)) fun i =>
      step (value i) (if i + 2 ^ k < r then value (i + 2 ^ k) else pad)

/-- Block `b` of a pass over `m` values with blocks of `W = 2 ^ k` lanes at the stride `S`: the
halving of the lanes `b * W, …, b * W + W - 1`, each `K` steps from `start`. -/
def gridBlock (step : β → β → β) (start : β) (k W S K m : Nat) (value : Nat → β) (b : Nat) : β :=
  halvingPad step k start (m - b * W) fun i => gridLane step value m S (b * W + i) K start

theorem two_le_gridWidth (w : Nat) : 2 ≤ gridWidth w :=
  show 2 ^ 1 ≤ 2 ^ gridLevels w from Nat.pow_le_pow_right (by decide) (le_max_left 1 _)

theorem gridBlocks_pos {w c m : Nat} (hm : m ≠ 0) : 0 < gridBlocks w c m := by
  have hW := two_le_gridWidth w
  exact lt_min (Nat.div_pos (by omega) (by omega)) (lt_max_of_lt_right Nat.one_pos)

theorem gridBlocks_lt {w c m : Nat} (hm : ¬m = 0) (hB : ¬gridBlocks w c m ≤ 1) :
    gridBlocks w c m < m := by
  have hW := two_le_gridWidth w
  have hle : gridBlocks w c m ≤ (m + gridWidth w - 1) / gridWidth w := min_le_left _ _
  have hm2 : 2 ≤ m := by
    by_contra h
    obtain rfl : m = 1 := by omega
    rw [show 1 + gridWidth w - 1 = gridWidth w by omega, Nat.div_self (by omega)] at hle
    omega
  have hlt : (m + gridWidth w - 1) / gridWidth w < m := by
    rw [Nat.div_lt_iff_lt_mul (by omega)]
    have h1 : m * 2 ≤ m * gridWidth w := Nat.mul_le_mul_left m hW
    have h2 : 2 * gridWidth w ≤ m * gridWidth w := Nat.mul_le_mul_right _ hm2
    generalize m * gridWidth w = P at h1 h2 ⊢
    omega
  omega

/-- The schedule of a grid of width `w` and at most `c` blocks over `value 0, …, value (m - 1)`
from `start`: the start value over no values; otherwise one pass of `gridBlocks w c m` blocks
(`gridBlock`), each lane `⌈m / gridStride w c m⌉` steps long, the one block's result when it is the
only one, and else the schedule over the block results. -/
def gridEval (w c : Nat) (step : β → β → β) (start : β) (m : Nat) (value : Nat → β) : β :=
  if hm : m = 0 then start
  else if hB : gridBlocks w c m ≤ 1 then
    gridBlock step start (gridLevels w) (gridWidth w) (gridStride w c m)
      ((m + gridStride w c m - 1) / gridStride w c m) m value 0
  else
    gridEval w c step start (gridBlocks w c m)
      (gridBlock step start (gridLevels w) (gridWidth w) (gridStride w c m)
        ((m + gridStride w c m - 1) / gridStride w c m) m value)
termination_by m
decreasing_by exact gridBlocks_lt hm hB

theorem gridEval_zero (w c : Nat) (step : β → β → β) (start : β) (value : Nat → β) :
    gridEval w c step start 0 value = start := by
  rw [gridEval, dite_eq_left rfl]

/-- The sum over the passes of the longest lane and the levels of a block: an upper bound on the
depth of the schedule over `m` values (`depth_gridEval_le`). -/
def gridDepth (w c m : Nat) : Nat :=
  if hm : m = 0 then 0
  else (m + gridStride w c m - 1) / gridStride w c m + gridLevels w +
    if hB : gridBlocks w c m ≤ 1 then 0 else gridDepth w c (gridBlocks w c m)
termination_by m
decreasing_by exact gridBlocks_lt hm hB

/-! ## Maps of the step -/

section Map

variable (f : β → γ) {s : β → β → β} {s' : γ → γ → γ}

theorem map_gridLane (hf : ∀ a b, f (s a b) = s' (f a) (f b)) (value : Nat → β) (m S t : Nat) :
    ∀ (j : Nat) (acc : β),
      f (gridLane s value m S j t acc) = gridLane s' (f ∘ value) m S j t (f acc) := by
  induction t with
  | zero => intro j acc; rfl
  | succ t ih =>
    intro j acc
    simp only [gridLane]
    rw [ih]
    congr 1
    split_ifs <;> simp [hf]

theorem map_halvingPad (hf : ∀ a b, f (s a b) = s' (f a) (f b)) (k : Nat) :
    ∀ (pad : β) (r : Nat) (value : Nat → β),
      f (halvingPad s k pad r value) = halvingPad s' k (f pad) r (f ∘ value) := by
  induction k with
  | zero => intro pad r value; simp only [halvingPad]; split_ifs <;> rfl
  | succ k ih =>
    intro pad r value
    simp only [halvingPad]
    rw [ih, hf]
    congr 1
    funext i
    simp only [Function.comp_apply, hf]
    split_ifs <;> rfl

theorem map_gridBlock (hf : ∀ a b, f (s a b) = s' (f a) (f b)) (start : β) (k W S K m : Nat)
    (value : Nat → β) (b : Nat) :
    f (gridBlock s start k W S K m value b) = gridBlock s' (f start) k W S K m (f ∘ value) b := by
  rw [gridBlock, gridBlock, map_halvingPad f hf]
  congr 1
  funext i
  exact map_gridLane f hf value m S K _ start

/-- A map that carries the step `s` to `s'` carries the schedule from `start` to the schedule from
`f start` over the mapped values. -/
theorem map_gridEval (hf : ∀ a b, f (s a b) = s' (f a) (f b)) (w c : Nat) (start : β) (m : Nat) :
    ∀ value : Nat → β,
      f (gridEval w c s start m value) = gridEval w c s' (f start) m (f ∘ value) := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro value
  conv_lhs => rw [gridEval]
  conv_rhs => rw [gridEval]
  split_ifs with hm hB
  · rfl
  · exact map_gridBlock f hf start _ _ _ _ m value 0
  · rw [ih _ (gridBlocks_lt hm hB)]
    congr 1
    funext b
    exact map_gridBlock f hf start _ _ _ _ m value b

end Map

/-! ## Sums -/

section Sum

variable {M : Type*} [AddCommMonoid M]

theorem gridLane_add (value : Nat → M) (m S t : Nat) :
    ∀ (j : Nat) (acc : M), gridLane (· + ·) value m S j t acc =
      acc + ∑ i ∈ Finset.range t, if j + S * i < m then value (j + S * i) else 0 := by
  induction t with
  | zero => intro j acc; simp [gridLane]
  | succ t ih =>
    intro j acc
    simp only [gridLane]
    rw [ih, Finset.sum_range_succ']
    have e : ∀ i, j + S * (i + 1) = j + S + S * i := fun i => by ring
    simp only [e, Nat.mul_zero, Nat.add_zero]
    split_ifs <;> abel

theorem halvingPad_add (k : Nat) : ∀ (r : Nat) (value : Nat → M),
    halvingPad (· + ·) k 0 r value = ∑ i ∈ Finset.range (2 ^ k), if i < r then value i else 0 := by
  induction k with
  | zero => intro r value; simp [halvingPad]
  | succ k ih =>
    intro r value
    simp only [halvingPad, add_zero]
    rw [ih, pow_succ, Nat.mul_two, Finset.sum_range_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [Finset.mem_range] at hi
    by_cases h : i < r
    · simp [lt_min h hi, h, Nat.add_comm i (2 ^ k)]
    · have h1 : ¬i < min r (2 ^ k) := fun h' => h (lt_of_lt_of_le h' (min_le_left _ _))
      have h2 : ¬2 ^ k + i < r := by omega
      simp [h1, h, h2]

/-- The blocks of one pass sum the values, when the blocks have `2 ^ k` lanes, the stride is their
count of lanes and the lanes are long enough. -/
theorem sum_gridBlock (value : Nat → M) (k B K m : Nat) (hK : m ≤ K * (2 ^ k * B)) :
    ∑ b ∈ Finset.range B, gridBlock (· + ·) 0 k (2 ^ k) (2 ^ k * B) K m value b =
      ∑ i ∈ Finset.range m, value i := by
  have hlane : ∀ j, gridLane (· + ·) value m (2 ^ k * B) j K 0 =
      ∑ t ∈ Finset.range K, if j + 2 ^ k * B * t < m then value (j + 2 ^ k * B * t) else 0 :=
    fun j => by rw [gridLane_add, zero_add]
  have hblock : ∀ b, gridBlock (· + ·) 0 k (2 ^ k) (2 ^ k * B) K m value b =
      ∑ i ∈ Finset.range (2 ^ k), gridLane (· + ·) value m (2 ^ k * B) (b * 2 ^ k + i) K 0 := by
    intro b
    rw [gridBlock, halvingPad_add]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs with h
    · rfl
    · rw [hlane]
      exact (Finset.sum_eq_zero fun t _ => ite_eq_right (by omega)).symm
  calc _ = ∑ b ∈ Finset.range B, ∑ i ∈ Finset.range (2 ^ k), ∑ t ∈ Finset.range K,
        if b * 2 ^ k + i + 2 ^ k * B * t < m then value (b * 2 ^ k + i + 2 ^ k * B * t)
        else 0 := by
        simp only [hblock, hlane]
    _ = ∑ j ∈ Finset.range (B * 2 ^ k), ∑ t ∈ Finset.range K,
        if j + 2 ^ k * B * t < m then value (j + 2 ^ k * B * t) else 0 := by
        rw [TorchLean.Finset.sum_range_mul]
    _ = ∑ t ∈ Finset.range K, ∑ j ∈ Finset.range (2 ^ k * B),
        if t * (2 ^ k * B) + j < m then value (t * (2 ^ k * B) + j) else 0 := by
        rw [Finset.sum_comm, Nat.mul_comm B]
        refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun j _ => ?_
        rw [show j + 2 ^ k * B * t = t * (2 ^ k * B) + j by ring]
    _ = ∑ i ∈ Finset.range (K * (2 ^ k * B)), if i < m then value i else 0 := by
        rw [TorchLean.Finset.sum_range_mul]
    _ = _ := by
        obtain ⟨e, he⟩ := Nat.exists_eq_add_of_le hK
        have hz : ∑ x ∈ Finset.range e, (if m + x < m then value (m + x) else 0) = 0 :=
          Finset.sum_eq_zero fun i _ => ite_eq_right (by omega)
        rw [he, Finset.sum_range_add, hz, add_zero]
        exact Finset.sum_congr rfl fun i hi => ite_eq_left (Finset.mem_range.1 hi)

/-- From zero, in a commutative monoid, the schedule sums the values. -/
theorem gridEval_add_eq_sum (w c m : Nat) (value : Nat → M) :
    gridEval w c (· + ·) 0 m value = ∑ i ∈ Finset.range m, value i := by
  induction m using Nat.strong_induction_on generalizing value with
  | _ m ih =>
  by_cases hm : m = 0
  · subst hm
    rw [gridEval_zero, Finset.sum_range_zero]
  have hB := gridBlocks_pos (w := w) (c := c) hm
  have hS : 0 < gridStride w c m := Nat.mul_pos (by have := two_le_gridWidth w; omega) hB
  have hK : m ≤ (m + gridStride w c m - 1) / gridStride w c m * gridStride w c m := by
    have h1 := Nat.div_add_mod (m + gridStride w c m - 1) (gridStride w c m)
    have h2 := Nat.mod_lt (m + gridStride w c m - 1) hS
    rw [Nat.mul_comm]
    omega
  have hpass := sum_gridBlock value (gridLevels w) (gridBlocks w c m) _ m hK
  rw [gridEval, dite_eq_right hm]
  split_ifs with h1
  · have hB1 : gridBlocks w c m = 1 := by omega
    rw [show Finset.range (gridBlocks w c m) = Finset.range 1 by rw [hB1],
      Finset.sum_range_one] at hpass
    exact hpass
  · rw [ih _ (gridBlocks_lt hm h1)]
    exact hpass

end Sum

/-! ## Start leaves -/

theorem le_gridLane (value : Nat → Nat) (m S t : Nat) :
    ∀ (j acc : Nat), acc ≤ gridLane (· + ·) value m S j t acc := by
  induction t with
  | zero => intro j acc; exact le_rfl
  | succ t ih =>
    intro j acc
    simp only [gridLane]
    refine le_trans ?_ (ih _ _)
    split_ifs <;> omega

theorem le_halvingPad (k : Nat) : ∀ (a pad r : Nat) (value : Nat → Nat), a ≤ pad →
    (∀ i, a ≤ value i) → a * 2 ^ k ≤ halvingPad (· + ·) k pad r value := by
  induction k with
  | zero =>
    intro a pad r value hp hv
    simp only [halvingPad, pow_zero, Nat.mul_one]
    split_ifs
    exacts [hv 0, hp]
  | succ k ih =>
    intro a pad r value hp hv
    simp only [halvingPad]
    rw [pow_succ, Nat.mul_comm (2 ^ k), ← Nat.mul_assoc, Nat.mul_two]
    refine ih _ _ _ _ (by omega) fun i => ?_
    have := hv i
    have := hv (i + 2 ^ k)
    split_ifs <;> omega

theorem two_le_gridEval (w c : Nat) {m : Nat} (hm : m ≠ 0) (value : Nat → Nat) :
    2 ≤ gridEval w c (· + ·) 1 m value := by
  induction m using Nat.strong_induction_on generalizing value with
  | _ m ih =>
  rw [gridEval, dite_eq_right hm]
  split_ifs with hB
  · have h2 := two_le_gridWidth w
    rw [gridWidth] at h2
    rw [gridBlock]
    refine le_trans ?_ (le_halvingPad _ 1 1 _ _ le_rfl fun i => le_gridLane value m _ _ _ 1)
    omega
  · exact ih _ (gridBlocks_lt hm hB) (gridBlocks_pos hm).ne' _

/-! ## Trees -/

section Trees

variable {α : Type*}

/-- Over trees, the leaves of the schedule from the start leaf `s` that satisfy a test `p` false at
`s` are as many as the values `g 0, …, g (m - 1)` that satisfy it. -/
theorem countP_leaves_gridEval (w c m : Nat) {s : α} (p : α → Bool) (hs : p s = false)
    (g : Nat → α) :
    (gridEval w c ReductionTree.node (ReductionTree.leaf s) m fun i =>
      ReductionTree.leaf (g i)).leaves.countP p =
      ∑ i ∈ Finset.range m, if p (g i) then 1 else 0 := by
  have h := map_gridEval (fun t : ReductionTree α => t.leaves.countP p) (s := .node)
    (s' := (· + ·)) (fun a b => by simp [ReductionTree.leaves, List.countP_append]) w c
    (.leaf s) m fun i => .leaf (g i)
  have h0 : (ReductionTree.leaf s).leaves.countP p = 0 := by simp [ReductionTree.leaves, hs]
  simp only [Function.comp_def, h0] at h
  rw [h, gridEval_add_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hg : p (g i) <;> simp [ReductionTree.leaves, hg]

theorem gridLane_maxSucc_le (value : Nat → Nat) (m S t : Nat) :
    ∀ (j acc e : Nat), acc ≤ e → (∀ i, value i ≤ e) →
      gridLane (fun a b => max a b + 1) value m S j t acc ≤ e + t := by
  induction t with
  | zero => intro j acc e ha _; exact ha
  | succ t ih =>
    intro j acc e ha hv
    simp only [gridLane]
    refine le_trans (ih _ _ (e + 1) ?_ fun i => le_trans (hv i) (Nat.le_succ e)) (by omega)
    split_ifs
    · exact Nat.succ_le_succ (max_le ha (hv j))
    · omega

theorem halvingPad_maxSucc_le (k : Nat) : ∀ (e pad r : Nat) (value : Nat → Nat), pad ≤ e →
    (∀ i, value i ≤ e) → halvingPad (fun a b => max a b + 1) k pad r value ≤ e + k := by
  induction k with
  | zero =>
    intro e pad r value hp hv
    simp only [halvingPad]
    split_ifs
    exacts [le_trans (hv 0) (Nat.le_add_right e 0), hp]
  | succ k ih =>
    intro e pad r value hp hv
    simp only [halvingPad]
    refine le_trans (ih (e + 1) _ _ _ (Nat.succ_le_succ (max_le hp hp)) fun i => ?_) (by omega)
    split_ifs
    · exact Nat.succ_le_succ (max_le (hv i) (hv _))
    · exact Nat.succ_le_succ (max_le (hv i) hp)

theorem gridEval_maxSucc_le (w c m : Nat) : ∀ (e : Nat) (value : Nat → Nat), (∀ i, value i ≤ e) →
    gridEval w c (fun a b => max a b + 1) 0 m value ≤ e + gridDepth w c m := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro e value hv
  rw [gridEval, gridDepth]
  by_cases hm : m = 0
  · subst hm
    rw [dite_eq_left rfl, dite_eq_left rfl]
    omega
  rw [dite_eq_right hm, dite_eq_right hm]
  have hblock : ∀ b, gridBlock (fun a b => max a b + 1) 0 (gridLevels w) (gridWidth w)
      (gridStride w c m) ((m + gridStride w c m - 1) / gridStride w c m) m value b ≤
        e + (m + gridStride w c m - 1) / gridStride w c m + gridLevels w := fun b =>
    halvingPad_maxSucc_le _ _ _ _ _ (Nat.zero_le _) fun i => gridLane_maxSucc_le value m _ _ _ 0 e
      (Nat.zero_le e) hv
  split_ifs with hB
  · exact le_trans (hblock 0) (by omega)
  · exact le_trans (ih _ (gridBlocks_lt hm hB) _ _ hblock) (by omega)

/-- Over trees, the depth of the schedule over `m` values is at most `gridDepth w c m`. -/
theorem depth_gridEval_le (w c m : Nat) (s : α) (g : Nat → α) :
    (gridEval w c ReductionTree.node (ReductionTree.leaf s) m fun i =>
      ReductionTree.leaf (g i)).depth ≤ gridDepth w c m := by
  rw [map_gridEval ReductionTree.depth (s := .node) (s' := fun a b => max a b + 1)
    (fun _ _ => rfl)]
  exact le_trans (gridEval_maxSucc_le w c m 0 _ fun _ => Nat.le_refl 0) (by omega)

end Trees

/-! ## The depth without the start leaves

In a sum from a zero, a step with an operand that reads as zero rounds nothing, so the roundings an
entry goes through are those of the tree with its start leaves dropped (`ReduceOrder.pruneDepth`).
`pruneStep` computes that depth as a fold: `none` for a subtree of start leaves, and otherwise the
depth of the subtree's entries, one more at a node only where both children hold entries. Over the
grid it is at most `gridPruneDepth` (`gridEval_pruneStep_le`): over the passes, the longest lane
less one, plus `⌈log₂ min m W⌉` halvings that meet two lanes with values; at most `W` values take
one pass of single lanes, and their depth is at most `⌈log₂ m⌉` (`gridPruneDepth_of_le`). -/

/-- The step whose fold over a tree, from `none` at the start leaves and `some 0` at the entries,
is the depth of the tree with its start leaves dropped. -/
def pruneStep : Option Nat → Option Nat → Option Nat := Option.merge fun a b => max a b + 1

theorem pruneStep_none_right (x : Option Nat) : pruneStep x none = x := by cases x <;> rfl

theorem pruneStep_none_left (x : Option Nat) : pruneStep none x = x := by cases x <;> rfl

theorem le_of_mem_pruneStep {x y : Option Nat} {e : Nat} (hx : ∀ a ∈ x, a ≤ e)
    (hy : ∀ b ∈ y, b ≤ e) : ∀ d ∈ pruneStep x y, d ≤ e + 1 := by
  intro d hd
  cases x with
  | none => rw [pruneStep_none_left] at hd; exact (hy d hd).trans (Nat.le_succ e)
  | some a =>
    cases y with
    | none => rw [pruneStep_none_right] at hd; exact (hx d hd).trans (Nat.le_succ e)
    | some b =>
      obtain rfl : d = max a b + 1 := (Option.some.inj hd).symm
      exact Nat.succ_le_succ (max_le (hx a rfl) (hy b rfl))

/-- The depth without start leaves of the grid's tree over `m` values: over the passes, the longest
lane less one plus `⌈log₂ min m W⌉` (`gridEval_pruneStep_le`). -/
def gridPruneDepth (w c m : Nat) : Nat :=
  if hm : m = 0 then 0
  else (m + gridStride w c m - 1) / gridStride w c m - 1 + Nat.clog 2 (min m (gridWidth w)) +
    if hB : gridBlocks w c m ≤ 1 then 0 else gridPruneDepth w c (gridBlocks w c m)
termination_by m
decreasing_by exact gridBlocks_lt hm hB

theorem gridLane_pruneStep_some (value : Nat → Option Nat) (m S t : Nat) :
    ∀ (j a F : Nat), a ≤ F → (∀ i, ∀ d ∈ value i, d ≤ F) →
      ∀ d ∈ gridLane pruneStep value m S j t (some a), d ≤ F + t := by
  induction t with
  | zero =>
    intro j a F ha _ d hd
    obtain rfl : d = a := (Option.some.inj hd).symm
    exact ha
  | succ t ih =>
    intro j a F ha hv d hd
    have hv' : ∀ i, ∀ d ∈ value i, d ≤ F + 1 := fun i d hd => (hv i d hd).trans (Nat.le_succ F)
    simp only [gridLane] at hd
    split_ifs at hd with hj
    · cases hvj : value j with
      | none =>
        rw [hvj, pruneStep_none_right] at hd
        exact (ih (j + S) a (F + 1) (ha.trans (Nat.le_succ F)) hv' d hd).trans (by omega)
      | some b =>
        rw [hvj] at hd
        exact (ih (j + S) (max a b + 1) (F + 1)
          (Nat.succ_le_succ (max_le ha (hv j b hvj))) hv' d hd).trans (by omega)
    · exact (ih (j + S) a (F + 1) (ha.trans (Nat.le_succ F)) hv' d hd).trans (by omega)

theorem gridLane_pruneStep_none (value : Nat → Option Nat) (m S t F : Nat)
    (hv : ∀ i, ∀ d ∈ value i, d ≤ F) :
    ∀ j, ∀ d ∈ gridLane pruneStep value m S j t none, d ≤ F + t - 1 := by
  induction t with
  | zero => intro j d hd; exact absurd hd (by simp [gridLane])
  | succ t ih =>
    intro j d hd
    simp only [gridLane] at hd
    split_ifs at hd with hj
    · cases hvj : value j with
      | none =>
        rw [hvj, pruneStep_none_right] at hd
        exact (ih (j + S) d hd).trans (by omega)
      | some b =>
        rw [hvj, pruneStep_none_left] at hd
        exact (gridLane_pruneStep_some value m S t (j + S) b F (hv j b hvj) hv d hd).trans
          (by omega)
    · exact (ih (j + S) d hd).trans (by omega)

theorem halvingPad_pruneStep_le (k : Nat) : ∀ (e r : Nat) (value : Nat → Option Nat),
    (∀ i < r, ∀ d ∈ value i, d ≤ e) →
      ∀ d ∈ halvingPad pruneStep k none r value, d ≤ e + Nat.clog 2 (min r (2 ^ k)) := by
  induction k with
  | zero =>
    intro e r value hv d hd
    simp only [halvingPad] at hd
    split_ifs at hd with hr
    · exact (hv 0 hr d hd).trans (Nat.le_add_right _ _)
    · exact absurd hd (by simp)
  | succ k ih =>
    intro e r value hv d hd
    simp only [halvingPad, pruneStep_none_left] at hd
    by_cases hr : r ≤ 2 ^ k
    · have hmin : min r (2 ^ k) = r := min_eq_left hr
      have hmin' : min r (2 ^ (k + 1)) = r :=
        min_eq_left (hr.trans (Nat.pow_le_pow_right (by decide) (Nat.le_succ k)))
      have h := ih e (min r (2 ^ k)) _ (fun i hi d' hd' => by
        rw [hmin] at hi
        have hn : ¬i + 2 ^ k < r := by omega
        simp only [hn, ite_false, pruneStep_none_right] at hd'
        exact hv i hi d' hd') d hd
      rw [hmin, hmin] at h
      rw [hmin']
      exact h
    · have hmin : min r (2 ^ k) = 2 ^ k := min_eq_right (by omega)
      have h := ih (e + 1) (min r (2 ^ k)) _ (fun i hi d' hd' => by
        rw [hmin] at hi
        refine le_of_mem_pruneStep (hv i (by omega)) (fun b hb => ?_) d' hd'
        split_ifs at hb with h'
        · exact hv _ h' b hb
        · exact absurd hb (by simp)) d hd
      rw [hmin, min_self, Nat.clog_pow 2 k (by decide)] at h
      have hlt : k < Nat.clog 2 (min r (2 ^ (k + 1))) :=
        (Nat.lt_clog_iff_pow_lt (by decide)).2
          (lt_min (by omega) (Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self k)))
      omega

/-- The grid's fold by `pruneStep` from `none` over values whose depths are at most `E` is at most
`E + gridPruneDepth w c m`. -/
theorem gridEval_pruneStep_le (w c m : Nat) : ∀ (E : Nat) (value : Nat → Option Nat),
    (∀ i, ∀ d ∈ value i, d ≤ E) →
      ∀ d ∈ gridEval w c pruneStep none m value, d ≤ E + gridPruneDepth w c m := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro E value hv d hd
  rw [gridEval] at hd
  rw [gridPruneDepth]
  by_cases hm : m = 0
  · subst hm
    rw [dite_eq_left rfl] at hd
    exact absurd hd (by simp)
  rw [dite_eq_right hm] at hd
  rw [dite_eq_right hm]
  have hblock : ∀ b, ∀ d ∈ gridBlock pruneStep none (gridLevels w) (gridWidth w)
      (gridStride w c m) ((m + gridStride w c m - 1) / gridStride w c m) m value b,
      d ≤ E + ((m + gridStride w c m - 1) / gridStride w c m - 1) +
        Nat.clog 2 (min m (gridWidth w)) := by
    intro b d hd
    rw [gridBlock] at hd
    have h := halvingPad_pruneStep_le (gridLevels w)
      (E + ((m + gridStride w c m - 1) / gridStride w c m - 1)) (m - b * gridWidth w) _
      (fun i _ d' hd' => (gridLane_pruneStep_none value m _ _ E hv _ d' hd').trans (by omega)) d hd
    have hc : Nat.clog 2 (min (m - b * gridWidth w) (2 ^ gridLevels w)) ≤
        Nat.clog 2 (min m (gridWidth w)) :=
      Nat.clog_mono_right 2 (min_le_min (Nat.sub_le m _) le_rfl)
    omega
  split_ifs at hd ⊢ with hB
  · have := hblock 0 d hd
    omega
  · have := ih _ (gridBlocks_lt hm hB) _ _ hblock d hd
    omega

/-- At most `W` values take one pass of single lanes, and the depth without start leaves is at most
`⌈log₂ m⌉`, the depth of the balanced tree over them. -/
theorem gridPruneDepth_of_le {w c m : Nat} (h : m ≤ gridWidth w) :
    gridPruneDepth w c m = Nat.clog 2 m := by
  rw [gridPruneDepth]
  by_cases hm : m = 0
  · subst hm
    simp
  rw [dite_eq_right hm]
  have hW := two_le_gridWidth w
  have hq : (m + gridWidth w - 1) / gridWidth w = 1 :=
    Nat.div_eq_of_lt_le (by omega) (by omega)
  have hB : gridBlocks w c m = 1 := by
    rw [gridBlocks, hq]
    exact min_eq_left (le_max_right _ _)
  have hS : gridStride w c m = gridWidth w := by rw [gridStride, hB, Nat.mul_one]
  rw [dite_eq_left (show gridBlocks w c m ≤ 1 by omega), hS, hq, min_eq_left h]
  omega

end TorchLean.Tensor.ReduceOrder
