/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Relational

/-!
# Sums with the start leaves pruned

A fold from a start value that reads as zero may read that value at any number of leaves, as a
kernel does whose lanes or blocks each start from zero. Dropping those leaves (`ReduceOrder.prune`)
leaves a tree over the `n` entries alone, whose depth and count of additions are at most `n`
whatever the order. Over any carrier `β` read by `read : β → ℝ`, with a predicate `ok` on values
such as finiteness:

- `SumLaws add read ok`: the laws under which a sum by `add` keeps its reading when its tree is
  rearranged: a result that satisfies `ok` has operands that do, a left operand that reads as zero
  leaves the right one's reading, the operands commute up to the reading, and the reading of a
  result depends only on the readings of its operands.
- `SameReading read ok x y`: `y` satisfies `ok` with the reading of `x` whenever `x` does. It is
  reflexive and transitive, and `SumLaws.sameReading_add` carries it through an addition.
- `SumLaws.sameReading_prune`: the fold with its start leaves dropped has the reading of the fold,
  and a subtree of start leaves only reads as zero.
- `ok_of_ok_fold`: a fold whose result satisfies `ok` has entries that do, in every order.
- `abs_fold_sub_sum_le_prune`: **every order from a zero, at the depth of its tree without the
  start leaves** (`pruneDepth`, at most `n - 1`, `⌈log₂ n⌉` at `pairwise`, at most
  `gridPruneDepth` at `grid`): under `SumLaws` and a local error `v (|x| + |y|) + ε` of each
  addition whose result satisfies `ok`, a fold of `n` entries whose result satisfies `ok` is within
  `((1 + v)^d - 1) Σ |xᵢ| + (n - 1) (1 + v)^d ε` of `Σ xᵢ`, `d` that depth.
- `abs_fold_sub_sum_le_count`: **every order from a zero, at exponent `n`.** Under `SumLaws` and a
  local error `v (|x| + |y|) + ε` of each addition whose result satisfies `ok`, a fold of `n`
  entries in any order whose result satisfies `ok` is within
  `((1 + v)^n - 1) Σ |xᵢ| + n (1 + v)^n ε` of `Σ xᵢ`. The start value needs only to read as zero;
  it need not satisfy `ok`, and the order need not cover the count.

They are the cases of a step function of the relational versions (`SumLaws.stepLaws`,
`ReduceOrder.StepLaws.evalRel_prune`, `ReduceOrder.abs_foldRel_sub_sum_le_prune` and
`ReduceOrder.abs_foldRel_sub_sum_le_count` in `TorchLean/Tensor/Reduce/Relational.lean`).
`ReduceOrder.abs_fold_sub_sum_le` (`Tensor/Reduce/ZeroStart.lean`) is the bound at the depth of the
order's own tree, start leaves included, with no `SumLaws` premise. `TorchLean.Reveal.Record` uses
these laws to move the start value of a revealed tree, and `IEEE754.laws_add` proves them for
rounded addition in every IEEE format of FloatLib's configured binary family.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Tensor.ReduceOrder

/-- The laws under which a sum by `add` keeps its reading `read` when its tree is rearranged, for
values that satisfy `ok` (such as finiteness): if `add x y` satisfies `ok` then so do `x` and `y`;
adding a zero on the left keeps the reading of the other operand; `add` commutes up to `read`; and
`read (add x y)` depends only on `read x` and `read y`. -/
structure SumLaws {β : Type*} (add : β → β → β) (read : β → ℝ) (ok : β → Prop) : Prop where
  /-- A result that satisfies `ok` has operands that do. -/
  ok_add : ∀ x y, ok (add x y) → ok x ∧ ok y
  /-- A left operand that reads as zero leaves the reading of the right one. -/
  zero_add : ∀ x y, ok x → read x = 0 → ok y → ok (add x y) ∧ read (add x y) = read y
  /-- Swapping the operands keeps the reading. -/
  comm : ∀ x y, ok (add x y) → ok (add y x) ∧ read (add y x) = read (add x y)
  /-- Operands with the same readings give a result with the same reading. -/
  congr : ∀ x y x' y', ok (add x y) → ok x' → ok y' → read x' = read x → read y' = read y →
    ok (add x' y') ∧ read (add x' y') = read (add x y)

section SumLaws

variable {β : Type*} {add : β → β → β} {read : β → ℝ} {ok : β → Prop}

/-- `y` satisfies `ok` with the reading of `x` whenever `x` satisfies `ok`. -/
def SameReading (read : β → ℝ) (ok : β → Prop) (x y : β) : Prop :=
  ok x → ok y ∧ read y = read x

theorem SameReading.refl (x : β) : SameReading read ok x x := fun h => ⟨h, rfl⟩

theorem SameReading.trans {x y z : β} (h₁ : SameReading read ok x y)
    (h₂ : SameReading read ok y z) : SameReading read ok x z := fun h =>
  let ⟨hy, ey⟩ := h₁ h
  let ⟨hz, ez⟩ := h₂ hy
  ⟨hz, ez.trans ey⟩

/-- Operands with the same readings give sums with the same reading. -/
theorem SumLaws.sameReading_add (L : SumLaws add read ok) {a a' b b' : β}
    (ha : SameReading read ok a a') (hb : SameReading read ok b b') :
    SameReading read ok (add a b) (add a' b') := by
  intro h
  obtain ⟨hfa, hfb⟩ := L.ok_add a b h
  obtain ⟨hfa', hva⟩ := ha hfa
  obtain ⟨hfb', hvb⟩ := hb hfb
  exact L.congr a b a' b' h hfa' hfb' hva hvb

/-- A right operand that reads as zero leaves the reading of the left one. -/
theorem SumLaws.add_zero (L : SumLaws add read ok) {x y : β} (hx : ok x) (hy : ok y)
    (hy0 : read y = 0) : ok (add x y) ∧ read (add x y) = read x := by
  obtain ⟨h, e⟩ := L.zero_add y x hy hy0 hx
  obtain ⟨h', e'⟩ := L.comm y x h
  exact ⟨h', e'.trans e⟩

/-- A step function with `SumLaws` has the relational laws `StepLaws` at `add x y = z`. -/
theorem SumLaws.stepLaws (L : SumLaws add read ok) :
    StepLaws (fun x y z => add x y = z) read ok where
  ok_step x y _ h hz := L.ok_add x y (h ▸ hz)
  zero_left x y _ h hz hx := by
    subst h
    exact (L.zero_add x y (L.ok_add x y hz).1 hx (L.ok_add x y hz).2).2
  zero_right x y _ h hz hy := by
    subst h
    exact (L.add_zero (L.ok_add x y hz).1 (L.ok_add x y hz).2 hy).2
  congr x y _ x' y' h hz hx' hy' ex ey := by
    subst h
    exact ⟨_, rfl, L.congr x y x' y' hz hx' hy' ex ey⟩

/-- **Dropping the start leaves of a fold from a zero.** A subtree whose leaves are all start
leaves reads as zero wherever it satisfies `ok`, and otherwise the pruned subtree has the reading of
the subtree. The start value need only read as zero. It is `StepLaws.evalRel_prune` at the step
function. -/
theorem SumLaws.sameReading_prune (L : SumLaws add read ok) {n : Nat} {start : β}
    (hstart : read start = 0) (value : Fin n → β) (s : ReductionTree (Option (Fin n))) :
    (prune id s = none →
      ok (s.eval add (·.elim start value)) → read (s.eval add (·.elim start value)) = 0) ∧
    ∀ t, prune id s = some t →
      SameReading read ok (s.eval add (·.elim start value)) (t.eval add value) := by
  have h := fun hok => L.stepLaws.evalRel_prune hstart value s
    ((TorchLean.ReductionTree.evalRel_iff_eval add _ s _).2 rfl) hok
  refine ⟨fun hp hok => (h hok).1 hp, fun t hp hok => ?_⟩
  obtain ⟨z', hz', hok', e⟩ := (h hok).2 t hp
  rw [TorchLean.ReductionTree.evalRel_iff_eval] at hz'
  exact hz' ▸ ⟨hok', e⟩

end SumLaws

/-- **A fold with an `ok` result reads only `ok` entries**: where every result of `step` that
satisfies `ok` has operands that do, a fold whose result satisfies `ok` has entries that do, in
every order, since every order reads every entry. -/
theorem ok_of_ok_fold {β : Type*} {step : β → β → β} {ok : β → Prop}
    (h : ∀ x y, ok (step x y) → ok x ∧ ok y) (order : ReduceOrder) (n : Nat) {start : β}
    {value : Fin n → β} (hresult : ok (order.fold n step start value)) (i : Fin n) :
    ok (value i) := by
  have leaves : ∀ t : ReductionTree (Option (Fin n)), ok (t.eval step (·.elim start value)) →
      ∀ a ∈ t.leaves, ok (a.elim start value) := by
    intro t
    induction t with
    | leaf a =>
      intro ht b hb
      simp only [ReductionTree.leaves, List.mem_singleton] at hb
      exact hb ▸ ht
    | node l r hl hr =>
      intro ht b hb
      obtain ⟨h₁, h₂⟩ := h _ _ ht
      simp only [ReductionTree.leaves, List.mem_append] at hb
      exact hb.elim (hl h₁ b) (hr h₂ b)
  have hi : i ∈ (order.tree n).leaves.filterMap id :=
    (filterMap_leaves_tree_perm order n).mem_iff.2 (List.mem_finRange i)
  obtain ⟨a, ha, rfl⟩ := List.mem_filterMap.1 hi
  exact leaves _ hresult (some i) ha

/-- **Every order from a zero, at the depth of its tree without the start leaves.** Whatever the
number of leaves that read a start value reading as zero, a sum of `n` entries by an addition with
`SumLaws` and local error `v (|x| + |y|) + ε` wherever its result satisfies `ok` is within
`((1 + v)^d - 1) Σ |xᵢ| + (n - 1) (1 + v)^d ε` of `Σ xᵢ` when it satisfies `ok`, `d` the order's
`pruneDepth`. It is `abs_foldRel_sub_sum_le_prune` at the step function. -/
theorem abs_fold_sub_sum_le_prune {β : Type*} {add : β → β → β} {read : β → ℝ} {ok : β → Prop}
    (L : SumLaws add read ok) (order : ReduceOrder) (n : Nat) {start : β}
    (hstart : read start = 0) (value : Fin n → β) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hadd : ∀ x y, ok (add x y) →
      |read (add x y) - (read x + read y)| ≤ v * (|read x| + |read y|) + ε)
    (hresult : ok (order.fold n add start value)) :
    |read (order.fold n add start value) - ∑ i, read (value i)| ≤
      ((1 + v) ^ order.pruneDepth n - 1) * ∑ i, |read (value i)| +
        ((n - 1 : ℕ) : ℝ) * (1 + v) ^ order.pruneDepth n * ε :=
  abs_foldRel_sub_sum_le_prune L.stepLaws order n hstart value hv hε
    (fun x y _ h hz => h ▸ hadd x y (h ▸ hz)) ((foldRel_iff_fold order n add start value _).2 rfl)
    hresult

/-- **Every order from a zero, at exponent `n`.** Whatever the number of leaves that read a start
value reading as zero, a sum of `n` entries by an addition with `SumLaws` and local error
`v (|x| + |y|) + ε` wherever its result satisfies `ok` is within
`((1 + v)^n - 1) Σ |xᵢ| + n (1 + v)^n ε` of `Σ xᵢ` when it satisfies `ok`: dropping the start
leaves keeps the reading (`SumLaws.sameReading_prune`), and the pruned tree has `n` leaves, so its
depth and its count of additions are below `n`. It is `abs_foldRel_sub_sum_le_count` at the step
function. -/
theorem abs_fold_sub_sum_le_count {β : Type*} {add : β → β → β} {read : β → ℝ} {ok : β → Prop}
    (L : SumLaws add read ok) (order : ReduceOrder) (n : Nat) {start : β}
    (hstart : read start = 0) (value : Fin n → β) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hadd : ∀ x y, ok (add x y) →
      |read (add x y) - (read x + read y)| ≤ v * (|read x| + |read y|) + ε)
    (hresult : ok (order.fold n add start value)) :
    |read (order.fold n add start value) - ∑ i, read (value i)| ≤
      ((1 + v) ^ n - 1) * ∑ i, |read (value i)| + n * (1 + v) ^ n * ε :=
  abs_foldRel_sub_sum_le_count L.stepLaws order n hstart value hv hε
    (fun x y _ h hz => h ▸ hadd x y (h ▸ hz)) ((foldRel_iff_fold order n add start value _).2 rfl)
    hresult

end TorchLean.Tensor.ReduceOrder
