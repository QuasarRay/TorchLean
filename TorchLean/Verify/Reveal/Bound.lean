/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Record
public import TorchLean.Verify.Floats.IEEE754.Family

/-!
# The error bound at the depth of a record

A record writes its tree with the start value beside a shallowest leaf (`Record.order`) and gives
the depth of that order (`Record.depth`). A fold in an order `o` may read the start value
elsewhere, and may read it more than once where `o` pads its tree. This module proves that the
record's depth is the right one for such a fold from a zero.

## Example

```lean
import TorchLean.Verify.Reveal.Bound

open TorchLean.Reveal
open TorchLean.Tensor (ReduceOrder)

/-- The record of a kernel whose tree over three entries adds `0` and `1`, then `2`. -/
def r : Record :=
  { implementation := "foldl", library := "lean", version := "1", device := "cpu",
    dtype := "binary64", count := 3, tree := some (.node (.node (.leaf 0) (.leaf 1)) (.leaf 2)) }

-- The record has the tree of the left fold, the premise of `Record.abs_fold_sub_le`.
example : r.isTreeOf ReduceOrder.leftFold = true := by decide +kernel

-- The left fold reads its start value first, so its tree over three entries has depth 3. From a
-- zero, the bound holds at the record's depth, 2.
#eval ((ReduceOrder.leftFold.tree 3).depth, r.depth)
```

## Contents

- `Record.abs_fold_sub_sum_le`: when a record has the tree of an order `o` (`Record.isTreeOf`),
  padded or not, the record covers its count (`Record.covers`). Take any type of values read by
  a real function, a predicate `ok` on them, such as finiteness, and an addition whose result
  satisfies `ok` only when both operands do, with local error `v · (|x| + |y|) + ε` there. A fold
  in `o` from a start value that satisfies `ok` and reads as zero is then within
  `((1 + v) ^ d - 1) · Σ |xᵢ| + n · (1 + v) ^ d · ε` of `Σ xᵢ` when it satisfies `ok`, where `d`
  is the record's `depth` and `n` its count. The addition must obey three more laws, each giving
  a result that satisfies `ok`: on operands that satisfy `ok`, a left operand that reads as zero
  gives a result that reads as the right one; swapping the operands of a result that satisfies
  `ok` gives one with the same reading; and so does replacing them by values that satisfy `ok`
  with the same readings.
- `Record.abs_fold_sub_le`: the bound for the configured addition in an IEEE format of
  FloatLib's configured binary family (`ExecFloat (Configured.Family format code plan)`, at any
  storage plan): a finite fold from a finite zero is within `((1 + u) ^ d - 1) · Σ |xᵢ|` of
  `Σ xᵢ`, where `u = Model.unitRoundoffAt format`.

The four laws are `TorchLean.Tensor.ReduceOrder.SumLaws` (`Tensor/Reduce/Prune.lean`). The proof
follows the reading of the fold through three changes of its tree, each of which keeps a sum that
satisfies `ok` with the same reading (`ReduceOrder.SameReading`): dropping the leaves of the start
value (`ReduceOrder.SumLaws.sameReading_prune`), since adding a zero keeps the other operand's
reading; ordering the children (`canon`), since the addition commutes; and putting the start value
where the record puts it (`withStart`). The bound of
`TorchLean.Tensor.ReduceOrder.abs_fold_sub_sum_le` on the record's order then gives the result.
Rounded addition meets these laws on finite values (`IEEE754.laws_add`): equal nonzero finite
values are the same word, and a zero operand leaves the other one's value.

Without a record, `ReduceOrder.abs_fold_sub_sum_le_count` gives the bound at exponent `n` for every
order, and `IEEE754.family_within_sum_zero` states it for the whole family of orders.

## Bounding the sum of your own kernel

Reveal the kernel's tree (`TorchLean.Verify.Reveal.Run`) and check that the record names an order,
or that its tree is that of an order `o` you state (`Kernel.expect`, `#reveal_order … matches o`).
If you take the kernel to be a fold in `o` from zero, this theorem bounds its result at the record's
depth. The record is a measurement on the probe inputs: that the kernel adds in `o` on every input
is the assumption that the theorem turns into a bound.

## References

- N. J. Higham, The accuracy of floating point summation, SIAM J. Sci. Comput. 14(4), 783-799,
  1993. https://doi.org/10.1137/0914050
- ValidSDP, `libvalidsdp/fsum.v`: bounds on the rounding error of a summation in any order, in
  Coq. https://github.com/validsdp/validsdp
- P. Xie, Y. Gao, Y. Wang and J. Xue, Revealing floating-point accumulation orders in
  software/hardware implementations, arXiv:2411.00442. https://arxiv.org/abs/2411.00442
-/

public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal

open FloatLib.Floats.Formats.BinaryInterchange

/-! ## Trees -/

private theorem map_map {α β γ : Type*} (f : α → β) (g : β → γ) (t : ReductionTree α) :
    (t.map f).map g = t.map (g ∘ f) := by
  induction t with
  | leaf x => rfl
  | node a b ha hb => simp [ReductionTree.map, ha, hb]

private theorem minDepth_map {α β : Type*} (f : α → β) (t : ReductionTree α) :
    minDepth (t.map f) = minDepth t := by
  induction t with
  | leaf x => rfl
  | node a b ha hb => simp [ReductionTree.map, minDepth, ha, hb]

private theorem withStart_map {α β : Type*} (f : α → β) (t : ReductionTree α) :
    withStart (t.map f) = (withStart t).map (Option.map f) := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    simp only [ReductionTree.map, withStart, minDepth_map]
    split <;> simp [ReductionTree.map, ha, hb, map_map, Function.comp_def]

private theorem prune_entry_map {n : Nat} (t : ReductionTree (Option (Fin n))) :
    ReduceOrder.prune (ReduceOrder.entry n) (t.map (Option.map Fin.val)) = some t := by
  induction t with
  | leaf x => cases x <;> simp [ReductionTree.map, ReduceOrder.prune, ReduceOrder.entry]
  | node a b ha hb => simp [ReductionTree.map, ReduceOrder.prune, ha, hb]

private theorem filterMap_id_cons {α : Type*} (l : List α) :
    (none :: l.map some).filterMap id = l := by
  show (l.map some).filterMap id = l
  simp [List.filterMap_map]

/-- The tree of a record's order, for a record whose tree is the canonical tree of an order. -/
private theorem tree_order {o : ReduceOrder} {n : Nat}
    {t : ReductionTree (Fin n)} (ht : ReduceOrder.prune id (o.tree n) = some t) :
    (ReduceOrder.ofTree (withStart ((canon t).map Fin.val))).tree n = withStart (canon t) ∧
      (withStart (canon t)).leaves.Perm (none :: (List.finRange n).map some) := by
  have hl := ReduceOrder.leaves_prune id (o.tree n)
  rw [ht, Option.map_some, Option.getD_some] at hl
  have hfin : (canon t).leaves.Perm (List.finRange n) :=
    (leaves_canon_perm t).trans (hl ▸ o.filterMap_leaves_tree_perm n)
  have hperm := (leaves_withStart (canon t)).trans (.cons none (hfin.map some))
  refine ⟨?_, hperm⟩
  have hfm : ((withStart (canon t)).leaves.filterMap id).Perm (List.finRange n) := by
    have := (leaves_withStart (canon t)).filterMap id
    rw [filterMap_id_cons] at this
    exact this.trans hfin
  simp only [ReduceOrder.tree, withStart_map, prune_entry_map, Option.getD_some,
    ReduceOrder.isPermRange_map_val_iff.2 hfm, ↓reduceIte]

/-! ## Rearranging a sum -/

section Laws

open TorchLean.Tensor.ReduceOrder (SumLaws SameReading SameReading.refl)

variable {β : Type*} {add : β → β → β} {read : β → ℝ} {ok : β → Prop}

/-- Ordering the children of every node keeps the reading of a sum. -/
private theorem sameReading_canon (L : SumLaws add read ok) {ι : Type*} [LinearOrder ι]
    (value : ι → β) (t : ReductionTree ι) :
    SameReading read ok (t.eval add value) ((canon t).eval add value) := by
  induction t with
  | leaf x => exact SameReading.refl _
  | node a b ha hb =>
    simp only [canon]
    split
    · exact L.sameReading_add ha hb
    · simp only [ReductionTree.eval]
      exact (L.sameReading_add ha hb).trans (L.comm _ _)

/-- Adding a zero beside a shallowest leaf keeps the reading of a sum. -/
private theorem sameReading_withStart (L : SumLaws add read ok) {ι : Type*} {start : β}
    (hok : ok start) (hstart : read start = 0) (value : ι → β) (t : ReductionTree ι) :
    SameReading read ok (t.eval add value) ((withStart t).eval add (·.elim start value)) := by
  induction t with
  | leaf x =>
    intro h
    simp only [withStart, ReductionTree.eval, Option.elim]
    exact L.zero_add _ _ hok hstart h
  | node a b ha hb =>
    simp only [withStart]
    split
    · simp only [ReductionTree.eval, ReductionTree.eval_map, Function.comp_def, Option.elim]
      exact L.sameReading_add ha (SameReading.refl _)
    · simp only [ReductionTree.eval, ReductionTree.eval_map, Function.comp_def, Option.elim]
      exact L.sameReading_add (SameReading.refl _) hb

end Laws

/-- **The error bound at a record's depth, over any carrier.** Let a record have the tree of an
order `o`, as the reveal of a fold in `o` gives it (`isTreeOf_of_reveal`). Let `add` be an addition
on a carrier `β` read by `read`, whose result satisfies `ok` only when both operands do, with local
error `v · (|x| + |y|) + ε` there. On operands that satisfy `ok`, let a left operand that reads as
zero give a result that satisfies `ok` and reads as the right one; let swapping the operands of a
result that satisfies `ok`, or replacing them by values that satisfy `ok` with the same readings,
give a result that satisfies `ok` with the same reading. Then the record covers its count, and a
fold in `o` from a start value that satisfies `ok` and reads as zero is within
`((1 + v) ^ d - 1) · Σ |xᵢ| + n · (1 + v) ^ d · ε` of `Σ xᵢ` when it satisfies `ok`, where `d` is
the record's `depth` and `n` its count. The order `o` need not cover the count: it reads each entry
once (`ReduceOrder.filterMap_leaves_tree_perm`), and an order that pads its tree reads the start
value more than once. -/
theorem Record.abs_fold_sub_sum_le {β : Type*} {r : Record} {o : ReduceOrder}
    (htree : r.isTreeOf o = true) (add : β → β → β) (start : β) (value : Fin r.count → β)
    (read : β → ℝ) (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε) (hok : ok start)
    (hstart : read start = 0)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |read (add x y) - (read x + read y)| ≤ v * (|read x| + |read y|) + ε)
    (hzero : ∀ x y, ok x → read x = 0 → ok y → ok (add x y) ∧ read (add x y) = read y)
    (hcomm : ∀ x y, ok (add x y) → ok (add y x) ∧ read (add y x) = read (add x y))
    (hcongr : ∀ x y x' y', ok (add x y) → ok x' → ok y' → read x' = read x →
      read y' = read y → ok (add x' y') ∧ read (add x' y') = read (add x y))
    (hresult : ok (o.fold r.count add start value)) :
    r.covers = true ∧
      |read (o.fold r.count add start value) - ∑ i, read (value i)| ≤
        ((1 + v) ^ r.depth - 1) * ∑ i, |read (value i)| + r.count * (1 + v) ^ r.depth * ε := by
  simp only [Record.isTreeOf, Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at htree
  obtain ⟨hwide, hrtree⟩ := htree
  have L : ReduceOrder.SumLaws add read ok :=
    ⟨fun x y h => ⟨(hadd x y h).1, (hadd x y h).2.1⟩, hzero, hcomm, hcongr⟩
  have hprune := L.sameReading_prune hstart value (o.tree r.count)
  cases hp : ReduceOrder.prune id (o.tree r.count) with
  | none =>
    -- No entry is left: the count is zero and the fold reads as zero.
    have hl := ReduceOrder.leaves_prune id (o.tree r.count)
    rw [hp] at hl
    have hn : r.count = 0 := by
      have := (o.filterMap_leaves_tree_perm r.count).length_eq
      rw [← hl] at this
      simpa using this.symm
    have h0 := hprune.1 hp hresult
    have hr : r.tree = none := by simp [hrtree, treeOf, hp]
    refine ⟨?_, ?_⟩
    · simp only [Record.covers, hwide, List.isEmpty_nil, Bool.true_and, Record.order, hr,
        Option.elim, ReduceOrder.isCover, hn]
      decide
    · rw [ReduceOrder.fold, h0]
      have : IsEmpty (Fin r.count) := by rw [hn]; infer_instance
      simp only [Finset.univ_eq_empty, Finset.sum_empty, sub_zero, abs_zero, mul_zero, zero_add]
      exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg (by linarith) _)) hε
  | some t =>
    have hr : r.tree = some ((canon t).map Fin.val) := by
      simp [hrtree, treeOf, hp, canon_map_val]
    obtain ⟨htr, hleaves⟩ := tree_order hp
    have horder : r.order = .ofTree (withStart ((canon t).map Fin.val)) := by
      simp [Record.order, hr]
    have hcov' : r.order.Covers r.count := by
      rw [ReduceOrder.Covers, horder, htr]
      exact hleaves
    have hnodes : (r.order.tree r.count).nodeCount = r.count := by
      have := hleaves.length_eq
      rw [ReductionTree.length_leaves] at this
      rw [horder, htr]
      simpa using this
    have hsim := ((hprune.2 t hp).trans (sameReading_canon L value t)).trans
      (sameReading_withStart L hok hstart value (canon t))
    have hfold : r.order.fold r.count add start value =
        (withStart (canon t)).eval add (·.elim start value) := by
      rw [ReduceOrder.fold, horder, htr]
    obtain ⟨hfin, hval⟩ := hsim hresult
    rw [← hfold] at hfin hval
    refine ⟨?_, ?_⟩
    · simp only [Record.covers, hwide, List.isEmpty_nil, Bool.true_and]
      exact ReduceOrder.isCover_iff.2 hcov'
    · have bound := ReduceOrder.abs_fold_sub_sum_le r.order r.count add start value read ok hv hε
        hstart hadd hfin
      rw [hval, hnodes] at bound
      exact bound

/-! ## Rounded addition -/

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

variable [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

/-- **The error bound at a record's depth.** Let a record have the tree of an order `o`, as the
reveal of a fold in `o` gives it (`isTreeOf_of_reveal`). Then the record covers its count, and a
finite fold of rounded addition in `o` from a finite zero is within `((1 + u) ^ d - 1) · Σ |xᵢ|`
of `Σ xᵢ`, where `d` is the record's `depth`. This is `Record.abs_fold_sub_sum_le` with `ok`
finiteness, `v = u` and `ε = 0`, at the laws of rounded addition (`IEEE754.laws_add`) and its local
error (`IEEE754.add_local`). -/
theorem Record.abs_fold_sub_le {r : Record} {o : ReduceOrder} (htree : r.isTreeOf o = true)
    {start : Value} (hstart : isFinite start = true)
    (hzero : (toModel start).toReal = 0) (value : Fin r.count → Value)
    (hresult : isFinite (o.fold r.count (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    r.covers = true ∧
      |(toModel (o.fold r.count (· + ·) start value)).toReal -
          ∑ i, (toModel (value i)).toReal| ≤
        ((1 + Model.unitRoundoffAt format) ^ r.depth - 1) * ∑ i, |(toModel (value i)).toReal| := by
  have L := IEEE754.laws_add (format := format) (plan := plan) (code := code) hformat
  have h := Record.abs_fold_sub_sum_le htree (· + ·) start value (fun x => (toModel x).toReal)
    (isFinite · = true) (Model.unitRoundoffAt_pos format).le le_rfl hstart hzero
    (fun _ _ hxy =>
      (IEEE754.add_local hxy hformat).imp_right (.imp_right (·.trans (add_zero _).ge)))
    L.zero_add L.comm L.congr hresult
  simpa only [mul_zero, add_zero] using h

end TorchLean.Reveal

end
