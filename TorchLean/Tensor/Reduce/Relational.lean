/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Family

import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
# Relational folds: reductions whose steps may return several results

A fold combines its leaves with a step function. When a spec leaves the arithmetic of the steps
free, each step may return any of several results: a partial sum kept in any accumulator format
the spec admits, chosen per partial sum. This module states such reductions as relations.

- `TorchLean.ReductionTree.evalRel step value t`: the results of a tree when each node may return
  any `z` with `step x y z` for results `x` and `y` of its two subtrees. The evaluation of a step
  function `f` is the case `step x y z := f x y = z` (`evalRel_iff_eval`).
- `ReduceOrder.foldRel order n step start value`: the results of the order's tree over `n` entries,
  and `ReduceOrder.familyRel allowed n step start`: the results of every order `allowed` admits, as
  a FloatLib `Spec`. The reduction family of a step function is its case `f x y = z`
  (`familyRel_fn`), and a step relation that relates more allows more (`familyRel_mono`).
- `ReduceOrder.accumulate admits add`: the step of a sum whose partial sums may each be kept in
  any format `admits` admits, `add F x y` the sum in format `F`. The key `accumulate` gives
  `admits`: `any` admits every format at least as precise as the output's format, one format
  admits that format (`accumulate_eq_iff`, the functional step), and `a or b` admits either
  (`accumulate_or`).

## The bounds

Over any carrier read by `r : β → ℝ`, with a predicate `ok` on results (for floating point, that
they are finite), only a local error of each step is needed:
`|r z - (r x + r y)| ≤ v · (|r x| + |r y|) + ε` wherever `step x y z` and `ok z`, which then holds
at the operands. Every format at least as precise as a dtype has that local error at the dtype's
unit roundoff (`accumulate_local` turns the formats' local errors into the step's), so one bound
covers every choice of accumulator formats.

- `TorchLean.ReductionTree.abs_evalRel_sub_le`: a result of a tree that satisfies `ok` is within
  `((1 + v)^d - 1) · Σ |xᵢ| + m · (1 + v)^d · ε` of the exact sum of its leaves, `d` the depth and
  `m` the count of nodes of the tree.
- `ReduceOrder.abs_foldRel_sub_sum_le`: the same for an order from a start value that reads as
  zero, at the depth of the order's own tree.
- `ReduceOrder.abs_foldRel_sub_le_count`: **the count bound for relational folds.** At an order
  that covers its `n` entries, a result is within `((1 + v)^n - 1) · (|s| + Σ |xᵢ|) + n (1 + v)^n ε`
  of `s + Σ xᵢ`, `s` the start value.
- `ReduceOrder.abs_foldRel_sub_sum_le_prune`: **every order from a zero, at the depth of its tree
  without the start leaves** (`ReduceOrder.pruneDepth`), under the laws `ReduceOrder.StepLaws`.
  That depth is at most `n - 1`, the left fold's from a zero (`pruneDepth_le`), `⌈log₂ n⌉` at
  `pairwise` (`pruneDepth_pairwise`), and at most `gridPruneDepth` at `grid`
  (`pruneDepth_grid_le`): the passes' longest lanes less one and their halvings, `⌈log₂ n⌉` for at
  most `W` entries, where it is the pairwise depth.
- `ReduceOrder.abs_foldRel_sub_sum_le_count`: at every order from a zero, at exponent `n` too,
  under the laws `ReduceOrder.StepLaws`: a zero operand leaves the other operand's reading, and the
  reading of a result depends only on the readings of its operands. Its start leaves are dropped
  (`StepLaws.evalRel_prune`), as `ReduceOrder.abs_fold_sub_sum_le_count` drops them for a step
  function (`TorchLean/Tensor/Reduce/Prune.lean`), which is its case. A step that rounds each
  partial sum in a format chosen per partial sum need not have these laws: rounding a partial sum
  of one format into another changes it even when the other operand is a zero, so such a sum is
  bounded at the depth of its tree, or at `n` when the order covers its entries.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
- ISO/IEC TS 18661-4 (WG14 N1797), Introduction: IEEE 754-2019 §9.4 reductions "may associate in
  any order and may evaluate in any wider format".
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open FloatLib.Numerics.Refine (Spec Refines Level.bits)

namespace TorchLean.ReductionTree

variable {α β : Type*}

/-- **The results of a tree under a step relation**: a leaf gives its value, and a node any `z`
that `step x y z` relates to results `x` and `y` of its two subtrees. `step x y z` says that
combining `x` and `y` may give `z`. -/
def evalRel (step : β → β → β → Prop) (value : α → β) : ReductionTree α → β → Prop
  | .leaf a, z => value a = z
  | .node a b, z => ∃ x y, evalRel step value a x ∧ evalRel step value b y ∧ step x y z

variable {step step' : β → β → β → Prop} {value : α → β}

/-- The evaluation of a step function `f` is its relational evaluation at `f x y = z`. -/
theorem evalRel_iff_eval (f : β → β → β) (value : α → β) (t : ReductionTree α) (z : β) :
    evalRel (fun x y z => f x y = z) value t z ↔ t.eval f value = z := by
  induction t generalizing z with
  | leaf a => rfl
  | node a b ha hb =>
    simp only [evalRel, ReductionTree.eval, ha, hb]
    constructor
    · rintro ⟨x, y, rfl, rfl, rfl⟩
      rfl
    · rintro rfl
      exact ⟨_, _, rfl, rfl, rfl⟩

/-- A step relation that relates more allows more results. -/
theorem evalRel_mono (h : ∀ x y z, step x y z → step' x y z) {t : ReductionTree α} {z : β}
    (ht : evalRel step value t z) : evalRel step' value t z := by
  induction t generalizing z with
  | leaf a => exact ht
  | node a b ha hb =>
    obtain ⟨x, y, hx, hy, hz⟩ := ht
    exact ⟨x, y, ha hx, hb hy, h x y z hz⟩

/-- **The error of a relational sum along a tree.** With a step whose local error is
`v · (|x| + |y|) + ε` wherever its result satisfies `ok`, which then holds at its operands, a result
that satisfies `ok` is within `((1 + v)^d - 1) · Σ |xᵢ| + m · (1 + v)^d · ε` of the exact sum of the
leaves, `d` the depth and `m` the count of nodes of the tree. -/
theorem abs_evalRel_sub_le (t : ReductionTree α) (step : β → β → β → Prop) (value : α → β)
    (r : β → ℝ) (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hstep : ∀ x y z, step x y z → ok z → ok x ∧ ok y ∧
      |r z - (r x + r y)| ≤ v * (|r x| + |r y|) + ε)
    {z : β} (ht : evalRel step value t z) (hz : ok z) :
    |r z - t.eval (· + ·) (r ∘ value)| ≤
      ((1 + v) ^ t.depth - 1) * t.sumAbs (r ∘ value) + t.nodeCount * (1 + v) ^ t.depth * ε := by
  -- Each result is within FloatLib's mixed budget of the exact sum, then the budget is bounded by
  -- the depth.
  have budget : ∀ (s : ReductionTree α) (z : β), evalRel step value s z → ok z →
      |r z - s.eval (· + ·) (r ∘ value)| ≤ s.mixedBudget (r ∘ value) v ε := by
    intro s
    induction s with
    | leaf a =>
      intro z hs _
      rw [← show value a = z from hs]
      simp [ReductionTree.eval, ReductionTree.mixedBudget]
    | node a b ha hb =>
      rintro z ⟨x, y, hx, hy, hxy⟩ hz
      obtain ⟨hokx, hoky, hloc⟩ := hstep x y z hxy hz
      have ea := ha x hx hokx
      have eb := hb y hy hoky
      set A := a.eval (· + ·) (r ∘ value)
      set B := b.eval (· + ·) (r ∘ value)
      have hxA := abs_sub_abs_le_abs_sub (r x) A
      have hyB := abs_sub_abs_le_abs_sub (r y) B
      have hmag := mul_le_mul_of_nonneg_left
        (add_le_add (show |r x| ≤ |A| + a.mixedBudget (r ∘ value) v ε by linarith)
          (show |r y| ≤ |B| + b.mixedBudget (r ∘ value) v ε by linarith)) hv
      have htri : |r z - (A + B)| ≤ |r z - (r x + r y)| + (|r x - A| + |r y - B|) :=
        (abs_sub_le _ _ _).trans (add_le_add le_rfl
          ((show r x + r y - (A + B) = (r x - A) + (r y - B) by ring) ▸ abs_add_le _ _))
      change |r z - (A + B)| ≤ (1 + v) * (a.mixedBudget (r ∘ value) v ε +
        b.mixedBudget (r ∘ value) v ε) + v * (|A| + |B|) + ε
      nlinarith
  exact (budget t z ht hz).trans (mixedBudget_le_depth _ hv hε t)

end TorchLean.ReductionTree

namespace TorchLean.Tensor.ReduceOrder

variable {β : Type*}

/-! ## Relational folds and their family -/

/-- **The relational fold**: the results of the order's tree over `n` entries when each node may
return any result the step relation allows, `start` at the leaf `none` and `value i` at the leaf
`some i`. The fold of a step function `f` is the case `f x y = z` (`foldRel_iff_fold`). -/
def foldRel (order : ReduceOrder) (n : Nat) (step : β → β → β → Prop) (start : β)
    (value : Fin n → β) : β → Prop :=
  TorchLean.ReductionTree.evalRel step (·.elim start value) (order.tree n)

/-- The fold of a step function is its relational fold at `f x y = z`. -/
theorem foldRel_iff_fold (order : ReduceOrder) (n : Nat) (f : β → β → β) (start : β)
    (value : Fin n → β) (z : β) :
    order.foldRel n (fun x y z => f x y = z) start value z ↔ order.fold n f start value = z :=
  TorchLean.ReductionTree.evalRel_iff_eval f _ _ z

/-- A step relation that relates more allows more results. -/
theorem foldRel_mono {step step' : β → β → β → Prop} (h : ∀ x y z, step x y z → step' x y z)
    {order : ReduceOrder} {n : Nat} {start : β} {value : Fin n → β} {z : β}
    (hz : order.foldRel n step start value z) : order.foldRel n step' start value z :=
  TorchLean.ReductionTree.evalRel_mono h hz

/-- **The results a relational reduction may return**: on the entries, every result of the
relational fold of `n` entries from `start` in an order `allowed` admits. -/
def familyRel (allowed : ReduceOrder → Prop) (n : Nat) (step : β → β → β → Prop) (start : β) :
    Spec (Fin n → β) β :=
  fun value z => ∃ o, allowed o ∧ o.foldRel n step start value z

/-- The reduction family of a step function is its relational family at `f x y = z`. -/
theorem familyRel_fn (allowed : ReduceOrder → Prop) (n : Nat) (f : β → β → β) (start : β) :
    familyRel allowed n (fun x y z => f x y = z) start = family allowed n f start := by
  funext value z
  simp only [familyRel, family, foldRel_iff_fold]

/-- More orders and a step relation that relates more allow more results, to the bits. -/
theorem familyRel_mono {allowed allowed' : ReduceOrder → Prop} {step step' : β → β → β → Prop}
    (horders : ∀ o, allowed o → allowed' o) (hstep : ∀ x y z, step x y z → step' x y z)
    (n : Nat) (start : β) :
    Refines Eq Level.bits (familyRel allowed n step start) (familyRel allowed' n step' start) :=
  fun _ _ e z ⟨o, ho, hz⟩ => ⟨z, ⟨o, horders o ho, e ▸ foldRel_mono hstep hz⟩, rfl⟩

/-! ## Accumulator formats -/

/-- **Partial sums in admitted accumulator formats**: `x` and `y` may combine to `z` when `z` is
their sum `add F x y` in a format `F` that `admits` admits, chosen per partial sum. -/
def accumulate {ι : Type*} (admits : ι → Prop) (add : ι → β → β → β) : β → β → β → Prop :=
  fun x y z => ∃ F, admits F ∧ add F x y = z

variable {ι : Type*} {add : ι → β → β → β}

/-- Admitting more formats allows more partial sums. -/
theorem accumulate_mono {admits admits' : ι → Prop} (h : ∀ F, admits F → admits' F) {x y z : β}
    (hz : accumulate admits add x y z) : accumulate admits' add x y z :=
  let ⟨F, hF, e⟩ := hz; ⟨F, h F hF, e⟩

/-- One format gives the sum in that format: the step function `add F`. -/
theorem accumulate_eq_iff (F : ι) (x y z : β) :
    accumulate (· = F) add x y z ↔ add F x y = z :=
  ⟨fun ⟨_, hF, e⟩ => hF ▸ e, fun e => ⟨F, rfl, e⟩⟩

/-- `a or b` admits the partial sums either admits. -/
theorem accumulate_or (admits admits' : ι → Prop) (x y z : β) :
    accumulate (fun F => admits F ∨ admits' F) add x y z ↔
      accumulate admits add x y z ∨ accumulate admits' add x y z :=
  ⟨fun ⟨F, hF, e⟩ => hF.imp (⟨F, ·, e⟩) (⟨F, ·, e⟩),
    fun h => h.elim (fun ⟨F, hF, e⟩ => ⟨F, .inl hF, e⟩) fun ⟨F, hF, e⟩ => ⟨F, .inr hF, e⟩⟩

/-- When the sum in every admitted format has the local error `v · (|x| + |y|) + ε` wherever its
result satisfies `ok`, which then holds at its operands, so does every partial sum the formats
allow. -/
theorem accumulate_local {admits : ι → Prop} {r : β → ℝ} {ok : β → Prop} {v ε : ℝ}
    (h : ∀ F, admits F → ∀ x y, ok (add F x y) → ok x ∧ ok y ∧
      |r (add F x y) - (r x + r y)| ≤ v * (|r x| + |r y|) + ε) :
    ∀ x y z, accumulate admits add x y z → ok z → ok x ∧ ok y ∧
      |r z - (r x + r y)| ≤ v * (|r x| + |r y|) + ε := by
  rintro x y z ⟨F, hF, rfl⟩ hz
  exact h F hF x y hz

/-! ## Bounds -/

variable {step : β → β → β → Prop}

/-- A relational fold in any order, from a start value that reads as zero, with a step whose local
error is `v · (|x| + |y|) + ε` wherever its result satisfies `ok`, is within
`((1 + v)^d - 1) · Σ |xᵢ| + m · (1 + v)^d · ε` of the sum of the entries where its result satisfies
`ok`, `d` the depth and `m` the count of nodes of the order's tree. -/
theorem abs_foldRel_sub_sum_le (order : ReduceOrder) (n : Nat) (start : β) (value : Fin n → β)
    (r : β → ℝ) (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε) (hstart : r start = 0)
    (hstep : ∀ x y z, step x y z → ok z → ok x ∧ ok y ∧
      |r z - (r x + r y)| ≤ v * (|r x| + |r y|) + ε)
    {z : β} (hz : order.foldRel n step start value z) (hok : ok z) :
    |r z - ∑ i, r (value i)| ≤
      ((1 + v) ^ (order.tree n).depth - 1) * ∑ i, |r (value i)| +
        (order.tree n).nodeCount * (1 + v) ^ (order.tree n).depth * ε := by
  have h := TorchLean.ReductionTree.abs_evalRel_sub_le (order.tree n) step (·.elim start value) r
    ok hv hε hstep hz hok
  rw [ReductionTree.sumAbs, eval_add_tree_eq_sum order n _ (by simp [hstart]),
    eval_add_tree_eq_sum order n _ (by simp [hstart])] at h
  exact h

/-- **The count bound for relational folds.** At an order that covers its `n` entries, a result of
the relational fold from `start` that satisfies `ok` is within
`((1 + v)^n - 1) · (|s| + Σ |xᵢ|) + n · (1 + v)^n · ε` of `s + Σ xᵢ`, for a step whose local error
is `v · (|x| + |y|) + ε` wherever its result satisfies `ok`: the order's tree has `n` nodes and
depth at most `n`. -/
theorem abs_foldRel_sub_le_count {order : ReduceOrder} {n : Nat} (hcov : order.Covers n)
    (start : β) (value : Fin n → β) (r : β → ℝ) (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v)
    (hε : 0 ≤ ε)
    (hstep : ∀ x y z, step x y z → ok z → ok x ∧ ok y ∧
      |r z - (r x + r y)| ≤ v * (|r x| + |r y|) + ε)
    {z : β} (hz : order.foldRel n step start value z) (hok : ok z) :
    |r z - (r start + ∑ i, r (value i))| ≤
      ((1 + v) ^ n - 1) * (|r start| + ∑ i, |r (value i)|) + n * (1 + v) ^ n * ε := by
  have h := TorchLean.ReductionTree.abs_evalRel_sub_le (order.tree n) step (·.elim start value) r
    ok hv hε hstep hz hok
  rw [ReductionTree.sumAbs, eval_add_tree_eq_add_sum hcov, eval_add_tree_eq_add_sum hcov,
    nodeCount_tree_of_covers hcov] at h
  simp only [Function.comp_apply, Option.elim] at h
  have hpow : (1 + v) ^ (order.tree n).depth ≤ (1 + v) ^ n :=
    pow_le_pow_right₀ (le_add_of_nonneg_right hv) (depth_tree_le_of_covers hcov)
  have hS : 0 ≤ |r start| + ∑ i, |r (value i)| :=
    add_nonneg (abs_nonneg _) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  refine h.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hpow 1) hS) ?_)
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow (Nat.cast_nonneg n)) hε

/-! ## Every order from a zero, at exponent `n` -/

/-- The laws under which a relational sum keeps its reading `read` when the start leaves that read
as zero are dropped, for results that satisfy `ok`: a result that satisfies `ok` has operands that
do; a zero operand on either side leaves the reading of the other; and operands with the same
readings can give a result with the same reading. A step function with
`ReduceOrder.SumLaws` has them (`SumLaws.stepLaws`). -/
structure StepLaws (step : β → β → β → Prop) (read : β → ℝ) (ok : β → Prop) : Prop where
  /-- A result that satisfies `ok` has operands that do. -/
  ok_step : ∀ x y z, step x y z → ok z → ok x ∧ ok y
  /-- A left operand that reads as zero leaves the reading of the right one. -/
  zero_left : ∀ x y z, step x y z → ok z → read x = 0 → read z = read y
  /-- A right operand that reads as zero leaves the reading of the left one. -/
  zero_right : ∀ x y z, step x y z → ok z → read y = 0 → read z = read x
  /-- Operands with the same readings can give a result with the same reading. -/
  congr : ∀ x y z x' y', step x y z → ok z → ok x' → ok y' → read x' = read x →
    read y' = read y → ∃ z', step x' y' z' ∧ ok z' ∧ read z' = read z

/-- **Dropping the start leaves of a relational fold from a zero.** A result of a subtree whose
leaves are all start leaves reads as zero wherever it satisfies `ok`, and otherwise the pruned
subtree has a result with the same reading. The start value need only read as zero. -/
theorem StepLaws.evalRel_prune {read : β → ℝ} {ok : β → Prop} (L : StepLaws step read ok)
    {n : Nat} {start : β} (hstart : read start = 0) (value : Fin n → β)
    (s : ReductionTree (Option (Fin n))) {z : β}
    (hz : TorchLean.ReductionTree.evalRel step (·.elim start value) s z) (hok : ok z) :
    (prune id s = none → read z = 0) ∧
      ∀ t, prune id s = some t → ∃ z', TorchLean.ReductionTree.evalRel step value t z' ∧ ok z' ∧
        read z' = read z := by
  induction s generalizing z with
  | leaf x =>
    cases x with
    | none =>
      rw [← show start = z from hz]
      exact ⟨fun _ => hstart, fun t ht => by simp [prune] at ht⟩
    | some i =>
      refine ⟨fun h => by simp [prune] at h, fun t ht => ?_⟩
      simp only [prune, id, Option.map_some, Option.some.injEq] at ht
      subst ht
      exact ⟨z, hz, hok, rfl⟩
  | node a b ha hb =>
    obtain ⟨x, y, hx, hy, hxy⟩ := hz
    obtain ⟨hokx, hoky⟩ := L.ok_step x y z hxy hok
    obtain ⟨na, sa⟩ := ha hx hokx
    obtain ⟨nb, sb⟩ := hb hy hoky
    cases hpa : prune id a with
    | none =>
      have e := L.zero_left x y z hxy hok (na hpa)
      cases hpb : prune id b with
      | none =>
        exact ⟨fun _ => e.trans (nb hpb), fun t ht => by simp [prune, hpa, hpb] at ht⟩
      | some tb =>
        refine ⟨fun h => by simp [prune, hpa, hpb] at h, fun t ht => ?_⟩
        simp only [prune, hpa, hpb, Option.some.injEq] at ht
        subst ht
        obtain ⟨y', hy', hoky', ey⟩ := sb tb hpb
        exact ⟨y', hy', hoky', ey.trans e.symm⟩
    | some ta =>
      cases hpb : prune id b with
      | none =>
        have e := L.zero_right x y z hxy hok (nb hpb)
        refine ⟨fun h => by simp [prune, hpa, hpb] at h, fun t ht => ?_⟩
        simp only [prune, hpa, hpb, Option.some.injEq] at ht
        subst ht
        obtain ⟨x', hx', hokx', ex⟩ := sa ta hpa
        exact ⟨x', hx', hokx', ex.trans e.symm⟩
      | some tb =>
        refine ⟨fun h => by simp [prune, hpa, hpb] at h, fun t ht => ?_⟩
        simp only [prune, hpa, hpb, Option.some.injEq] at ht
        subst ht
        obtain ⟨x', hx', hokx', ex⟩ := sa ta hpa
        obtain ⟨y', hy', hoky', ey⟩ := sb tb hpb
        obtain ⟨z', hz', hokz', ez⟩ := L.congr x y z x' y' hxy hok hokx' hoky' ex ey
        exact ⟨z', ⟨x', y', hx', hy', hz'⟩, hokz', ez⟩

/-! ## The depth without the start leaves -/

/-- The depth of the order's tree over `n` entries with its start leaves dropped (`prune`), and `0`
over no entries: in a sum from a zero, where a step with a zero operand rounds nothing, the most
roundings any entry goes through. -/
def pruneDepth (order : ReduceOrder) (n : Nat) : Nat :=
  ((prune id (order.tree n)).map ReductionTree.depth).getD 0

/-- The depth of a tree with its start leaves dropped is its fold by `pruneStep`, from `none` at the
start leaves and `some 0` at the others. -/
theorem map_depth_prune {γ : Type*} (t : ReductionTree (Option γ)) :
    (prune id t).map ReductionTree.depth = t.eval pruneStep (·.map fun _ => 0) := by
  induction t with
  | leaf x => cases x <;> rfl
  | node a b ha hb =>
    simp only [prune, ReductionTree.eval]
    rw [← ha, ← hb]
    generalize prune id a = pa
    generalize prune id b = pb
    cases pa <;> cases pb <;> rfl

/-- Without its start leaves an order's tree has the `n` entries as leaves, so its depth is at most
`n - 1`, the depth of the left fold's tree without its start leaf. -/
theorem pruneDepth_le (order : ReduceOrder) (n : Nat) : order.pruneDepth n ≤ n - 1 := by
  unfold pruneDepth
  have hl := leaves_prune id (order.tree n)
  have hperm := order.filterMap_leaves_tree_perm n
  cases hp : prune id (order.tree n) with
  | none => exact Nat.zero_le _
  | some t =>
    rw [hp, Option.map_some, Option.getD_some] at hl
    simp only [Option.map_some, Option.getD_some]
    have hnodes : t.nodeCount + 1 = n := by
      rw [← ReductionTree.length_leaves, hl, hperm.length_eq, List.length_finRange]
    have := ReductionTree.depth_le_nodeCount t
    omega

/-- Without its start leaf the pairwise tree is the balanced tree over the entries, of depth
`⌈log₂ n⌉`. -/
theorem pruneDepth_pairwise (n : Nat) : pairwise.pruneDepth n = Nat.clog 2 n := by
  cases n with
  | zero => rfl
  | succ n =>
    have hd := depth_pairwise (Nat.succ_ne_zero n)
    have hs : ∀ x ∈ (span (position (n + 1)) 0 n).leaves, (id x).isSome := by
      intro x hx
      rw [leaves_span, List.mem_map] at hx
      obtain ⟨i, hi, rfl⟩ := hx
      rw [List.mem_range'] at hi
      simp [position_of_lt (show i < n + 1 by omega)]
    have hp : prune id (pairwise.tree (n + 1)) =
        some ((span (position (n + 1)) 0 n).map fun x => (id x).getD ⟨0, Nat.succ_pos n⟩) := by
      rw [tree, prune, prune_of_isSome ⟨0, Nat.succ_pos n⟩ hs]
      rfl
    unfold pruneDepth
    rw [hp, Option.map_some, Option.getD_some, ReductionTree.depth_map]
    simp only [tree, ReductionTree.depth, Nat.succ_eq_add_one, Nat.zero_max] at hd
    omega

/-- The grid's tree without its start leaves has depth at most `gridPruneDepth`. -/
theorem pruneDepth_grid_le (w c n : Nat) : (grid w c).pruneDepth n ≤ gridPruneDepth w c n := by
  have h : ((grid w c).tree n).eval pruneStep (·.map fun _ => 0) =
      gridEval w c pruneStep none n fun i => (position n i).map fun _ => 0 :=
    map_gridEval (fun t : ReductionTree (Option (Fin n)) => t.eval pruneStep (·.map fun _ => 0))
      (s := .node) (s' := pruneStep) (fun _ _ => rfl) w c (.leaf none) n
      fun i => .leaf (position n i)
  unfold pruneDepth
  rw [map_depth_prune, h]
  cases hg : gridEval w c pruneStep none n (fun i => (position n i).map fun _ => 0) with
  | none => exact Nat.zero_le _
  | some d =>
    have := gridEval_pruneStep_le w c n 0 _ (fun i d hd => by
      simp only [Option.mem_def, Option.map_eq_some_iff] at hd
      obtain ⟨_, _, rfl⟩ := hd
      exact le_rfl) d hg
    simp only [Option.getD_some]
    omega

/-- **Every order from a zero, at the depth of its tree without the start leaves.** Whatever the
number of leaves that read a start value reading as zero, a result of a relational fold of `n`
entries whose step has `StepLaws` and the local error `v (|x| + |y|) + ε` wherever its result
satisfies `ok` is within `((1 + v)^d - 1) Σ |xᵢ| + (n - 1) (1 + v)^d ε` of `Σ xᵢ` when it
satisfies `ok`, `d` the order's `pruneDepth`: dropping the start leaves keeps the reading
(`StepLaws.evalRel_prune`), and the pruned tree has the `n` entries as leaves and `n - 1` nodes. -/
theorem abs_foldRel_sub_sum_le_prune {read : β → ℝ} {ok : β → Prop} (L : StepLaws step read ok)
    (order : ReduceOrder) (n : Nat) {start : β} (hstart : read start = 0) (value : Fin n → β)
    {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hlocal : ∀ x y z, step x y z → ok z →
      |read z - (read x + read y)| ≤ v * (|read x| + |read y|) + ε)
    {z : β} (hz : order.foldRel n step start value z) (hok : ok z) :
    |read z - ∑ i, read (value i)| ≤
      ((1 + v) ^ order.pruneDepth n - 1) * ∑ i, |read (value i)| +
        ((n - 1 : ℕ) : ℝ) * (1 + v) ^ order.pruneDepth n * ε := by
  have hprune := L.evalRel_prune hstart value (order.tree n) hz hok
  have hl := leaves_prune id (order.tree n)
  have hperm := order.filterMap_leaves_tree_perm n
  unfold pruneDepth
  cases hp : prune id (order.tree n) with
  | none =>
    -- No entry is left: the count is zero and the result reads as zero.
    rw [hp] at hl
    have hn : n = 0 := by
      have h := hperm.length_eq
      rw [← hl] at h
      simpa using h.symm
    subst hn
    simp [hprune.1 hp]
  | some t =>
    rw [hp, Option.map_some, Option.getD_some] at hl
    simp only [Option.map_some, Option.getD_some]
    have ht : t.leaves.Perm (List.finRange n) := hl ▸ hperm
    obtain ⟨z', hz', hok', e⟩ := hprune.2 t hp
    have bound := TorchLean.ReductionTree.abs_evalRel_sub_le t step value read ok hv hε
      (fun x y z h hz => ⟨(L.ok_step x y z h hz).1, (L.ok_step x y z h hz).2, hlocal x y z h hz⟩)
      hz' hok'
    have hsum : ∀ g : Fin n → ℝ, t.eval (· + ·) g = ∑ i, g i := fun g => by
      rw [ReductionTree.eval_add_eq_sum, (ht.map g).sum_eq, Fin.sum_univ_def]
    rw [e, hsum, ReductionTree.sumAbs, hsum] at bound
    have hnodes : t.nodeCount = n - 1 := by
      have := ReductionTree.length_leaves t
      rw [ht.length_eq, List.length_finRange] at this
      omega
    rw [hnodes] at bound
    exact bound

/-- **Every order from a zero, at exponent `n`, for relational folds.** Whatever the number of
leaves that read a start value reading as zero, a result of a relational fold of `n` entries
whose step has `StepLaws` and the local error `v (|x| + |y|) + ε` wherever its result satisfies
`ok` is within `((1 + v)^n - 1) Σ |xᵢ| + n (1 + v)^n ε` of `Σ xᵢ` when it satisfies `ok`: the
bound at the depth without start leaves (`abs_foldRel_sub_sum_le_prune`), which is below `n`. -/
theorem abs_foldRel_sub_sum_le_count {read : β → ℝ} {ok : β → Prop} (L : StepLaws step read ok)
    (order : ReduceOrder) (n : Nat) {start : β} (hstart : read start = 0) (value : Fin n → β)
    {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hlocal : ∀ x y z, step x y z → ok z →
      |read z - (read x + read y)| ≤ v * (|read x| + |read y|) + ε)
    {z : β} (hz : order.foldRel n step start value z) (hok : ok z) :
    |read z - ∑ i, read (value i)| ≤
      ((1 + v) ^ n - 1) * ∑ i, |read (value i)| + n * (1 + v) ^ n * ε := by
  have h := abs_foldRel_sub_sum_le_prune L order n hstart value hv hε hlocal hz hok
  have hpow : 1 ≤ 1 + v := le_add_of_nonneg_right hv
  have hd : (1 + v) ^ order.pruneDepth n ≤ (1 + v) ^ n :=
    pow_le_pow_right₀ hpow ((pruneDepth_le order n).trans (Nat.sub_le n 1))
  refine h.trans (add_le_add ?_ ?_)
  · exact mul_le_mul_of_nonneg_right (sub_le_sub_right hd 1)
      (Finset.sum_nonneg fun i _ => abs_nonneg _)
  · exact mul_le_mul_of_nonneg_right
      (mul_le_mul (by exact_mod_cast Nat.sub_le n 1) hd (pow_nonneg (zero_le_one.trans hpow) _)
        (Nat.cast_nonneg _)) hε

end TorchLean.Tensor.ReduceOrder
