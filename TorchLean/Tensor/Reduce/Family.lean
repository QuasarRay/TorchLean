/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ZeroStart
public import FloatLib.Numerics.Refine.Certificate
public import FloatLib.Numerics.Refine.Level

/-!
# The results a reduction may return

A spec that leaves the order of a reduction free allows every result some admitted order computes.
`ReduceOrder.family allowed n step start` is that relation, as a FloatLib `Spec`: on the `n`
entries, the fold by `step` from `start` in each order `allowed` admits. Three choices of
`allowed` are the ones specs use: `(·.Covers n)`, the orders that read the start value and each
entry once; `fun _ => True`, every order, where the start value may sit at any number of leaves; and
`(· = o)`, one order.

- `refines_family`: the fold in an admitted order is a member of the family, to the bits.
- `family_mono`: a larger set of orders allows more.
- `family_refines_leftFold`: under an associative and commutative step, a family of orders that
  regroup the left fold (`ReduceOrder.Folds`) has only the left fold's result.
- `family_refines_sum`: over a commutative monoid, every order from zero gives the sum.
- `certificate`: a claimed result with the order that computed it, checked by refolding;
  `coversCertificate` the one for the covering orders, tested by `isCover`.

In floating point the family has more than one member: in binary32 the entries `1`, `2^24` and
`-2^24` sum to `0` in the left fold and to `1` pairwise. `IEEE754.family_within_sum` bounds every
member at once.
-/

@[expose] public section

open FloatLib.Numerics.Refine (Spec Refines Level.bits Certificate)

namespace TorchLean.Tensor.ReduceOrder

/-- **The results a reduction may return**: on the entries, the fold of `n` entries by `step` from
`start` in every order `allowed` admits: `(·.Covers n)`, `fun _ => True`, or `(· = o)`. -/
def family {β : Type*} (allowed : ReduceOrder → Prop) (n : Nat) (step : β → β → β) (start : β) :
    Spec (Fin n → β) β := fun value y => ∃ o, allowed o ∧ o.fold n step start value = y

/-- The fold in an order the family admits refines the family, to the bits. -/
theorem refines_family {β : Type*} {allowed : ReduceOrder → Prop} {o : ReduceOrder}
    (ho : allowed o) (n : Nat) (step : β → β → β) (start : β) :
    Refines Eq Level.bits (Spec.fn (o.fold n step start)) (family allowed n step start) :=
  fun _ _ h b hb => ⟨b, ⟨o, ho, h ▸ hb⟩, rfl⟩

/-- A family of more orders allows more results. -/
theorem family_mono {β : Type*} {allowed allowed' : ReduceOrder → Prop}
    (h : ∀ o, allowed o → allowed' o) (n : Nat) (step : β → β → β) (start : β) :
    Refines Eq Level.bits (family allowed n step start) (family allowed' n step start) :=
  fun _ _ e b ⟨o, ho, hb⟩ => ⟨b, ⟨o, h o ho, e ▸ hb⟩, rfl⟩

/-- In exact arithmetic a family of orders that regroup the left fold is the left fold: under an
associative and commutative step, every member is the left fold's result
(`ReduceOrder.fold_eq_leftFold`). -/
theorem family_refines_leftFold {β : Type*} {allowed : ReduceOrder → Prop} {n : Nat}
    {step : β → β → β} {start : β} (h : ∀ o, allowed o → o.Folds n step start)
    (hassoc : ∀ x y z, step (step x y) z = step x (step y z))
    (hcomm : ∀ x y, step x y = step y x) :
    Refines Eq Level.bits (family allowed n step start) (Spec.fn (leftFold.fold n step start)) :=
  Refines.to_fn_iff.2 fun _ _ e _ ⟨o, ho, hb⟩ =>
    e ▸ hb ▸ fold_eq_leftFold (h o ho) hassoc hcomm _

/-- Over a commutative monoid every order from zero is the sum of the entries, whatever the number
of start leaves (`eval_add_tree_eq_sum`). -/
theorem family_refines_sum {M : Type*} [AddCommMonoid M] (allowed : ReduceOrder → Prop) (n : Nat) :
    Refines Eq Level.bits (family allowed n (· + ·) (0 : M)) (Spec.fn fun value => ∑ i, value i) :=
  Refines.to_fn_iff.2 fun _ _ e _ ⟨o, _, hb⟩ =>
    e ▸ hb ▸ eval_add_tree_eq_sum o n _ rfl

/-- **A claimed result with the order that computed it**: `allowed?` admits the order, and its
fold gives the result. Compiled code folds by `foldImpl` (`fold_eq_foldImpl`), so the check is one
fold of the entries. -/
def certificate {β : Type*} [DecidableEq β] (allowed : ReduceOrder → Prop)
    (allowed? : ReduceOrder → Bool) (h : ∀ o, allowed? o = true → allowed o) (n : Nat)
    (step : β → β → β) (start : β) : Certificate ReduceOrder (family allowed n step start) where
  check value y o := allowed? o && decide (o.fold n step start value = y)
  sound value y o hc := by
    rw [Bool.and_eq_true, decide_eq_true_iff] at hc
    exact ⟨o, h o hc.1, hc.2⟩

/-- The certificate of the covering orders, tested by `isCover` (`isCover_iff`). -/
def coversCertificate {β : Type*} [DecidableEq β] (n : Nat) (step : β → β → β) (start : β) :
    Certificate ReduceOrder (family (·.Covers n) n step start) :=
  certificate (·.Covers n) (·.isCover n) (fun _ h => covers_of_isCover h) n step start

end TorchLean.Tensor.ReduceOrder
