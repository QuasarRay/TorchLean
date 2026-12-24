/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

meta import TorchLean.Verify.Injectivity
import TorchLeanTest.Verification.InjectivityExports
import all TorchLeanTest.Verification.InjectivityNames

/-!
# The injectivity names check

`TorchLean.Injectivity.check`, which the lint runs on the libraries. The first two tests declare
theorems in a scope that is then dropped, so this module keeps none of them. The check fails on a
one-way fact named `_inj`, also when another word of its name is `eq`, on a `Function.Injective`
statement and an `Injective2` predicate named `_inj`, on an iff named `_injective`, on one-way
facts named `_injective`, under hypotheses and with a hypothesis after `of`, and on one-way facts
whose equation hides behind a reducible definition, named by the definition's name (`same_inj`),
by its namespace (`Same.double_inj`) or by the suffix (an `Equal.Injective` that is an equation),
each with the name its conclusion takes. It passes an iff named `_inj`, also under hypotheses,
with a prime, with a subscript digit, and behind a reducible definition that hides its binders or
only the iff; a `Function.Injective` statement named `_injective`, also with a hypothesis after
`of`; other predicates named `Injective` and `Injective2`; an iff whose left side is
`Function.Injective`, also behind a reducible definition; and names that give the head of their
conclusion another way: a connective (`_iff_`, `not_`), a predicate written first (`exists_`) and
the namespace. It reads neither a name whose conclusion does not end in `inj` or `injective`
(`eq_of_succ_injective`, `injective_iff_succ`) nor the theorem `Pair.mk.inj` that Lean generates
for a constructor. The third test runs the check on the imported module
`TorchLeanTest.Verification.InjectivityNames`, whose private theorem `import all` brings in, and
the fourth on `TorchLeanTest.Verification.InjectivityExports`, imported without `all`, whose
public theorems the check reads from the axioms that a module exports in their place. The fifth
runs it on `TorchLeanTest.Verification`, a root that is a proper prefix of the names of both
modules and of this one, which keeps no theorem, so it reads the two modules together.
-/

namespace TorchLeanTest.Verification.Injectivity

open Lean Elab Command

/--
error: Mathlib's naming conventions keep `_inj` for an iff `f a = f b ↔ a = b` and `_injective` for
  `Function.Injective f`; these theorems conclude otherwise:
  `TorchLeanTest.Verification.Injectivity.Same.double_inj` (TorchLeanTest.Verification.Injectivity):
  named `_inj`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as
  `eq_of_f_eq`, or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.double_inj` (TorchLeanTest.Verification.Injectivity):
  named `_inj`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as
  `eq_of_f_eq`, or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.double_injective`
  (TorchLeanTest.Verification.Injectivity): named `_injective`, concludes `Iff`: name an iff `_inj`
  `TorchLeanTest.Verification.Injectivity.eq_inj` (TorchLeanTest.Verification.Injectivity): named
  `_inj`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as `eq_of_f_eq`,
  or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.half_injective` (TorchLeanTest.Verification.Injectivity):
  named `_injective`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as
  `eq_of_f_eq`, or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.mul_injective_of_pos`
  (TorchLeanTest.Verification.Injectivity): named `_injective`, concludes `Eq`: name a one-way fact
  after its conclusion and hypotheses, as `eq_of_f_eq`, or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.one_inj` (TorchLeanTest.Verification.Injectivity): named
  `_inj`, concludes `TorchLeanTest.Verification.Injectivity.Shift.Injective2`: name
  `TorchLeanTest.Verification.Injectivity.Shift.Injective2` `_injective`
  `TorchLeanTest.Verification.Injectivity.same_inj` (TorchLeanTest.Verification.Injectivity): named
  `_inj`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as `eq_of_f_eq`,
  or state `Function.Injective f`
  `TorchLeanTest.Verification.Injectivity.succ_inj` (TorchLeanTest.Verification.Injectivity): named
  `_inj`, concludes `Function.Injective`: name `Function.Injective` `_injective`
  `TorchLeanTest.Verification.Injectivity.twice_injective` (TorchLeanTest.Verification.Injectivity):
  named `_injective`, concludes `Eq`: name a one-way fact after its conclusion and hypotheses, as
  `eq_of_f_eq`, or state `Function.Injective f`
-/
#guard_msgs (whitespace := lax) in
set_option hygiene false in
run_cmd withoutModifyingEnv do
  elabCommand (← `(theorem double_inj {a b : Nat} (h : 2 * a = 2 * b) : a = b := by omega))
  elabCommand (← `(theorem eq_inj {a b : Nat} (h : 2 * a = 2 * b) : a = b := by omega))
  elabCommand (← `(theorem succ_inj : Function.Injective Nat.succ := fun _ _ h => Nat.succ.inj h))
  elabCommand (← `(theorem double_injective {a b : Nat} : 2 * a = 2 * b ↔ a = b := by omega))
  elabCommand (← `(theorem half_injective {a b : Nat} (ha : a % 2 = 0) (hb : b % 2 = 0)
    (h : a / 2 = b / 2) : a = b := by omega))
  elabCommand (← `(theorem mul_injective_of_pos {a b c : Nat} (hc : 0 < c) (h : c * a = c * b) :
    a = b := Nat.eq_of_mul_eq_mul_left hc h))
  elabCommand (← `(public def Shift.Injective2 (n : Nat) : Prop := n + 1 ≠ 0))
  elabCommand (← `(theorem one_inj : Shift.Injective2 1 := Nat.succ_ne_zero 1))
  elabCommand (← `(abbrev Same (a b : Nat) : Prop := a = b))
  elabCommand (← `(theorem same_inj {a b : Nat} (h : 2 * a = 2 * b) : Same a b := by
    show a = b; omega))
  elabCommand (← `(theorem Same.double_inj {a b : Nat} (h : 2 * a = 2 * b) : Same a b := by
    show a = b; omega))
  elabCommand (← `(abbrev Equal.Injective (a b : Nat) : Prop := a = b))
  elabCommand (← `(theorem twice_injective {a b : Nat} (h : 2 * a = 2 * b) : Equal.Injective a b :=
    by show a = b; omega))
  TorchLean.Injectivity.check [(← getEnv).mainModule]

/--
info: the 5 theorems named `_inj` under [TorchLeanTest.Verification.Injectivity] conclude with an
  iff, the 6 named `_injective` with an injectivity predicate or an iff whose left side is one, and
  4 more with the head that another word of their name or their namespace gives
-/
#guard_msgs (whitespace := lax) in
set_option hygiene false in
run_cmd withoutModifyingEnv do
  elabCommand (← `(theorem double_inj {a b : Nat} : 2 * a = 2 * b ↔ a = b := by omega))
  elabCommand (← `(theorem sub_left_inj' {a b c : Nat} (ha : c ≤ a) (hb : c ≤ b) :
    a - c = b - c ↔ a = b := by omega))
  elabCommand (← `(theorem triple_inj₀ {a b : Nat} : 3 * a = 3 * b ↔ a = b := by omega))
  elabCommand (← `(abbrev SuccIff : Prop := ∀ a b : Nat, a + 1 = b + 1 ↔ a = b))
  elabCommand (← `(theorem add_one_inj : SuccIff := fun _ _ => by omega))
  elabCommand (← `(theorem succ_injective : Function.Injective Nat.succ := fun _ _ h =>
    Nat.succ.inj h))
  elabCommand (← `(theorem succ_injective_of_true (_ : True) : Function.Injective Nat.succ :=
    fun _ _ h => Nat.succ.inj h))
  elabCommand (← `(theorem id_comp_injective {f : Nat → Nat} :
    Function.Injective (id ∘ f) ↔ Function.Injective f := Iff.rfl))
  elabCommand (← `(def Shift.Injective (n : Nat) : Prop := n + 1 ≠ 0))
  elabCommand (← `(theorem zero_injective : Shift.Injective 0 := Nat.succ_ne_zero 0))
  elabCommand (← `(def Shift.Injective2 (n : Nat) : Prop := n + 1 ≠ 0))
  elabCommand (← `(theorem one_injective : Shift.Injective2 1 := Nat.succ_ne_zero 1))
  elabCommand (← `(abbrev TwiceIff (a b : Nat) : Prop := 2 * a = 2 * b ↔ a = b))
  elabCommand (← `(theorem twice_inj {a b : Nat} : TwiceIff a b := by
    show 2 * a = 2 * b ↔ a = b; omega))
  elabCommand (← `(abbrev Inj (f : Nat → Nat) : Prop := Function.Injective f))
  elabCommand (← `(theorem comp_id_injective {f : Nat → Nat} :
    Inj (f ∘ id) ↔ Function.Injective f := Iff.rfl))
  elabCommand (← `(theorem true_iff_succ_injective : True ↔ Function.Injective Nat.succ :=
    ⟨fun _ _ _ h => Nat.succ.inj h, fun _ => trivial⟩))
  elabCommand (← `(theorem not_zero_injective : ¬Function.Injective (fun _ : Nat => 0) :=
    fun h => Nat.zero_ne_one (@h 0 1 rfl)))
  elabCommand (← `(theorem exists_injective : ∃ f : Nat → Nat, Function.Injective f :=
    ⟨id, fun _ _ h => h⟩))
  elabCommand (← `(theorem True.succ_injective : True := trivial))
  elabCommand (← `(theorem eq_of_double_eq {a b : Nat} (h : 2 * a = 2 * b) : a = b := by omega))
  elabCommand (← `(theorem eq_of_succ_injective {a b : Nat} (_ : Function.Injective Nat.succ)
    (h : a + 1 = b + 1) : a = b := by omega))
  elabCommand (← `(theorem injective_iff_succ : Function.Injective Nat.succ ↔ True :=
    iff_true_intro fun _ _ h => Nat.succ.inj h))
  elabCommand (← `(structure Pair where
    first : Nat
    second : Nat))
  TorchLean.Injectivity.check [(← getEnv).mainModule]

/--
info: the 2 theorems named `_inj` under [TorchLeanTest.Verification.InjectivityNames] conclude with
  an iff, the 1 named `_injective` with an injectivity predicate or an iff whose left side is one,
  and 1 more with the head that another word of their name or their namespace gives
-/
#guard_msgs (whitespace := lax) in
run_cmd TorchLean.Injectivity.check [`TorchLeanTest.Verification.InjectivityNames]

/--
info: the 1 theorems named `_inj` under [TorchLeanTest.Verification.InjectivityExports] conclude
  with an iff, the 1 named `_injective` with an injectivity predicate or an iff whose left side is
  one, and 0 more with the head that another word of their name or their namespace gives
-/
#guard_msgs (whitespace := lax) in
run_cmd TorchLean.Injectivity.check [`TorchLeanTest.Verification.InjectivityExports]

/--
info: the 3 theorems named `_inj` under [TorchLeanTest.Verification] conclude with an iff, the 2
  named `_injective` with an injectivity predicate or an iff whose left side is one, and 1 more
  with the head that another word of their name or their namespace gives
-/
#guard_msgs (whitespace := lax) in
run_cmd TorchLean.Injectivity.check [`TorchLeanTest.Verification]

end TorchLeanTest.Verification.Injectivity
