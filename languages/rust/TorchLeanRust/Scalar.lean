/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Derive
import all Aeneas.Std.Scalar.Ops.Add
import all Aeneas.Std.Scalar.Ops.Neg

/-!
# Reading machine integers

An unsigned machine integer of any width (`u8` to `u128`, `usize`) reads as its value in `ℕ`, and
a signed one (`i8` to `i128`, `isize`) as its value in `ℤ`. The reading of a value of type `ty`
lies within the bounds of `ty` (`UScalar.le_max_of_rel`, `IScalar.bounds_of_rel`).

Aeneas translates Rust's arithmetic operators as the checked ones: an overflow or a division by
zero is a failure of the `Result`. Each reads as the operation of `ℕ` or `ℤ` under the condition
for it to succeed, stated once for every width:

| Rust | reading |
| --- | --- |
| `x + y`, `x * y` | `x' + y'`, `x' * y'` when within the bounds of the type |
| `x - y` | `x' - y'` when `y' ≤ x'` (unsigned), when within bounds (signed) |
| `x / y`, `x % y` (unsigned) | `x' / y'`, `x' % y'` when `y' ≠ 0` |
| `x / y` (signed) | `x'.tdiv y'`, rounded toward zero, when `y' ≠ 0` and not `min / -1` |
| `x % y` (signed) | `x'.tmod y'` when `y' ≠ 0` |
| `-x` | `-x'` when within bounds |
| `x < y`, `x ≤ y`, `x = y`, `x == y`, `x != y` | the same comparison of the readings |
| a literal `n#u32` | `n` |

Rust panics on `min % -1` too, while Aeneas's model of `%` on signed integers returns `0` there,
and the translation of `x % y` keeps no check: the reading of `%` is the reading of that model.
`rel_ite` states the form of every checked operation once: a result reads as
`if c then some v else none` when it returns `v` where `c` holds and fails where it does not.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

universe u u'

/-- An unsigned machine integer reads as its value. -/
instance {ty : UScalarTy} : Reads (UScalar ty) ℕ := ⟨fun x n => x.val = n⟩

/-- A signed machine integer reads as its value. -/
instance {ty : IScalarTy} : Reads (IScalar ty) ℤ := ⟨fun x n => x.val = n⟩

/-- A result satisfies an Aeneas specification exactly when it returns a value that does. -/
theorem spec_iff {α : Type u} {r : Result α} {p : α → Prop} :
    WP.spec r p ↔ ∃ x, r = Result.ok x ∧ p x := by
  cases r with
  | ret x => simp [WP.spec_ok]
  | vis e k => simp [WP.spec_vis]
  | div => simp [WP.spec_div]

/-- A result reads as `some x'` exactly when it meets the Aeneas specification "returns a value
read as `x'`", the form `step` applies. -/
theorem rel_some_iff_spec {α : Type u} {α' : Type u'} [Reads α α'] {r : Result α} {x' : α'} :
    Rel r (some x') ↔ WP.spec r fun x => Rel x x' := by
  rw [rel_some_iff, spec_iff]

/-- **A checked result reads as `if c then some v else none`** when it returns a value read as `v`
wherever `c` holds, and returns no value wherever `c` does not. -/
theorem rel_ite {α : Type u} {α' : Type u'} [Reads α α'] {r : Result α} {c : Prop} [Decidable c]
    {v : α'} (hok : c → WP.spec r fun x => Rel x v) (hfail : ¬c → ∀ x, r ≠ Result.ok x) :
    Rel r (if c then some v else none) := by
  split
  · next h => exact rel_some_iff_spec.mpr (hok h)
  · next h => exact rel_none_iff.mpr (hfail h)

namespace UScalar

variable {ty : UScalarTy}

/-- The reading of an unsigned machine integer is its value. -/
theorem rel_iff {x : UScalar ty} {n : ℕ} : Rel x n ↔ x.val = n := Iff.rfl

/-- An unsigned machine integer reads as its value. -/
theorem rel_val (x : UScalar ty) : Rel x x.val := rfl

/-- The reading of an unsigned machine integer is at most the largest value of its type. -/
theorem le_max_of_rel {x : UScalar ty} {n : ℕ} (h : Rel x n) : n ≤ UScalar.max ty := by
  have := x.hBounds
  have h : x.val = n := h
  simp only [UScalar.max]
  omega

/-- A literal reads as its number. -/
@[reading] theorem ofNat_reads (n : ℕ) (h : n ≤ UScalar.cMax ty) :
    Rel (UScalar.ofNat (ty := ty) n h) n :=
  rfl

/-- The checked conversion of `n` to a machine integer reads as `n` when `n` fits the type. -/
theorem tryMk_reads (n : ℕ) :
    Rel (UScalar.tryMk ty n) (if n ≤ UScalar.max ty then some n else none) := by
  have h := UScalar.tryMk_eq ty n
  have hmax : n ≤ UScalar.max ty ↔ n < 2 ^ ty.numBits := by
    have : 0 < 2 ^ ty.numBits := by positivity
    simp only [UScalar.max]
    omega
  split
  · next hle =>
    cases hr : UScalar.tryMk ty n with
    | ret y =>
      simp only [hr, Result.match.ok, UScalar.inBounds] at h
      exact rel_some_iff.mpr ⟨y, rfl, h.1⟩
    | vis e k =>
      cases e
      simp only [hr, Result.match.vis, UScalar.inBounds] at h
      exact absurd (hmax.mp hle) h
    | div => simp [hr] at h
  · next hnle =>
    cases hr : UScalar.tryMk ty n with
    | ret y =>
      simp only [hr, Result.match.ok, UScalar.inBounds] at h
      exact absurd (hmax.mpr h.2) hnle
    | vis e k => exact rel_none_iff.mpr (by simp)
    | div => simp [hr] at h

/-- `x + y` reads as the sum of the readings when it fits the type. -/
@[reading] theorem add_reads :
    Rel (HAdd.hAdd : UScalar ty → UScalar ty → Result (UScalar ty))
      (fun x' y' => if x' + y' ≤ UScalar.max ty then some (x' + y') else none) := by
  rintro x _ rfl y _ rfl
  exact tryMk_reads (x.val + y.val)

/-- `x * y` reads as the product of the readings when it fits the type. -/
@[reading] theorem mul_reads :
    Rel (HMul.hMul : UScalar ty → UScalar ty → Result (UScalar ty))
      (fun x' y' => if x' * y' ≤ UScalar.max ty then some (x' * y') else none) := by
  rintro x _ rfl y _ rfl
  exact tryMk_reads (x.val * y.val)

/-- `x - y` reads as the difference of the readings when `y` is at most `x`. -/
@[reading] theorem sub_reads :
    Rel (HSub.hSub : UScalar ty → UScalar ty → Result (UScalar ty))
      (fun x' y' => if y' ≤ x' then some (x' - y') else none) := by
  rintro x _ rfl y _ rfl
  show Rel (x - y) (if y.val ≤ x.val then some (x.val - y.val) else none)
  split
  · next h => exact rel_some_iff_spec.mpr (WP.spec_mono (UScalar.sub_spec h) fun z hz => hz.1)
  · next h =>
    have : (x - y : Result (UScalar ty)) = Result.fail .integerOverflow := by
      show UScalar.sub x y = _
      simp only [UScalar.sub, Nat.lt_of_not_le h, ↓reduceIte]
    rw [this]
    exact Rel.fail _

/-- `x / y` reads as the quotient of the readings when `y` is not zero. -/
@[reading] theorem div_reads :
    Rel (HDiv.hDiv : UScalar ty → UScalar ty → Result (UScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x' / y') else none) := by
  rintro x _ rfl y _ rfl
  show Rel (x / y) (if y.val ≠ 0 then some (x.val / y.val) else none)
  split
  · next h =>
    obtain ⟨z, hz, hv⟩ := UScalar.div_spec x h
    exact rel_some_iff.mpr ⟨z, hz, hv⟩
  · next h =>
    have hy : y.bv = 0 :=
      BitVec.eq_of_toNat_eq ((not_not.mp h : y.val = 0).trans (by simp))
    have : (x / y : Result (UScalar ty)) = Result.fail .divisionByZero := by
      show UScalar.div x y = _
      unfold UScalar.div
      rw [hy]
      simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    rw [this]
    exact Rel.fail _

/-- `x % y` reads as the remainder of the readings when `y` is not zero. -/
@[reading] theorem rem_reads :
    Rel (HMod.hMod : UScalar ty → UScalar ty → Result (UScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x' % y') else none) := by
  rintro x _ rfl y _ rfl
  show Rel (x % y) (if y.val ≠ 0 then some (x.val % y.val) else none)
  split
  · next h => exact rel_some_iff_spec.mpr (UScalar.rem_spec x h)
  · next h =>
    have : (x % y : Result (UScalar ty)) = Result.fail .divisionByZero := by
      show UScalar.rem x y = _
      simp [UScalar.rem, not_not.mp h]
    rw [this]
    exact Rel.fail _

/-- `x < y` reads as the comparison of the readings. -/
@[reading] theorem lt_reads :
    Rel (LT.lt : UScalar ty → UScalar ty → Prop) (LT.lt : ℕ → ℕ → Prop) := by
  rintro x _ rfl y _ rfl
  exact Iff.rfl

/-- `x ≤ y` reads as the comparison of the readings. -/
@[reading] theorem le_reads :
    Rel (LE.le : UScalar ty → UScalar ty → Prop) (LE.le : ℕ → ℕ → Prop) := by
  rintro x _ rfl y _ rfl
  exact Iff.rfl

/-- `x = y` reads as the equality of the readings. -/
@[reading] theorem eq_reads :
    Rel (Eq : UScalar ty → UScalar ty → Prop) (Eq : ℕ → ℕ → Prop) := by
  rintro x _ rfl y _ rfl
  constructor
  · rintro rfl
    rfl
  · intro h
    cases x
    cases y
    simp only [UScalar.val] at h
    exact congrArg _ (BitVec.eq_of_toNat_eq h)

/-- `x == y` reads as the Boolean equality of the readings. -/
@[reading] theorem beq_reads :
    Rel (BEq.beq : UScalar ty → UScalar ty → Bool) (BEq.beq : ℕ → ℕ → Bool) := by
  rintro x _ rfl y _ rfl
  show (x == y) = (x.val == y.val)
  rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
  exact eq_reads (rel_val x) (rel_val y)

/-- `x != y` reads as the Boolean inequality of the readings. -/
@[reading] theorem bne_reads :
    Rel (bne : UScalar ty → UScalar ty → Bool) (bne : ℕ → ℕ → Bool) := by
  rintro x _ rfl y _ rfl
  exact congrArg (!·) (beq_reads (rel_val x) (rel_val y))

end UScalar

namespace IScalar

variable {ty : IScalarTy}

/-- The reading of a signed machine integer is its value. -/
theorem rel_iff {x : IScalar ty} {n : ℤ} : Rel x n ↔ x.val = n := Iff.rfl

/-- A signed machine integer reads as its value. -/
theorem rel_val (x : IScalar ty) : Rel x x.val := rfl

/-- The reading of a signed machine integer lies between the least and the largest value of its
type. -/
theorem bounds_of_rel {x : IScalar ty} {n : ℤ} (h : Rel x n) :
    IScalar.min ty ≤ n ∧ n ≤ IScalar.max ty := by
  have := x.hBounds
  have h : x.val = n := h
  simp only [IScalar.min, IScalar.max]
  omega

/-- A literal reads as its number. -/
@[reading] theorem ofInt_reads (n : ℤ) (h : IScalar.cMin ty ≤ n ∧ n ≤ IScalar.cMax ty) :
    Rel (IScalar.ofInt (ty := ty) n h) n :=
  IScalar.ofInt_val_eq _

/-- The checked conversion of `n` to a machine integer reads as `n` when `n` fits the type. -/
theorem tryMk_reads (n : ℤ) :
    Rel (IScalar.tryMk ty n)
      (if IScalar.min ty ≤ n ∧ n ≤ IScalar.max ty then some n else none) := by
  have h := IScalar.tryMk_eq ty n
  have hbounds : (IScalar.min ty ≤ n ∧ n ≤ IScalar.max ty) ↔
      (-2 ^ (ty.numBits - 1) ≤ n ∧ n < 2 ^ (ty.numBits - 1)) := by
    simp only [IScalar.min, IScalar.max]
    omega
  split
  · next hle =>
    cases hr : IScalar.tryMk ty n with
    | ret y =>
      simp only [hr, Result.match.ok, IScalar.inBounds] at h
      exact rel_some_iff.mpr ⟨y, rfl, h.1⟩
    | vis e k =>
      cases e
      simp only [hr, Result.match.vis, IScalar.inBounds] at h
      exact absurd (hbounds.mp hle) h
    | div => simp [hr] at h
  · next hnle =>
    cases hr : IScalar.tryMk ty n with
    | ret y =>
      simp only [hr, Result.match.ok, IScalar.inBounds] at h
      exact absurd (hbounds.mpr h.2) hnle
    | vis e k => exact rel_none_iff.mpr (by simp)
    | div => simp [hr] at h

/-- `x + y` reads as the sum of the readings when it fits the type. -/
@[reading] theorem add_reads :
    Rel (HAdd.hAdd : IScalar ty → IScalar ty → Result (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' + y' ∧ x' + y' ≤ IScalar.max ty then some (x' + y') else none) := by
  rintro x _ rfl y _ rfl
  exact tryMk_reads (x.val + y.val)

/-- `x - y` reads as the difference of the readings when it fits the type. -/
@[reading] theorem sub_reads :
    Rel (HSub.hSub : IScalar ty → IScalar ty → Result (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' - y' ∧ x' - y' ≤ IScalar.max ty then some (x' - y') else none) := by
  rintro x _ rfl y _ rfl
  exact tryMk_reads (x.val - y.val)

/-- `x * y` reads as the product of the readings when it fits the type. -/
@[reading] theorem mul_reads :
    Rel (HMul.hMul : IScalar ty → IScalar ty → Result (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' * y' ∧ x' * y' ≤ IScalar.max ty then some (x' * y') else none) := by
  rintro x _ rfl y _ rfl
  exact tryMk_reads (x.val * y.val)

/-- `-x` reads as the opposite of the reading when it fits the type. -/
@[reading] theorem neg_reads :
    Rel (HNeg.hNeg : IScalar ty → Result (IScalar ty))
      (fun x' => if IScalar.min ty ≤ -x' ∧ -x' ≤ IScalar.max ty then some (-x') else none) := by
  rintro x _ rfl
  exact tryMk_reads (-x.val)

/-- `x < y` reads as the comparison of the readings. -/
@[reading] theorem lt_reads :
    Rel (LT.lt : IScalar ty → IScalar ty → Prop) (LT.lt : ℤ → ℤ → Prop) := by
  rintro x _ rfl y _ rfl
  exact Iff.rfl

/-- `x ≤ y` reads as the comparison of the readings. -/
@[reading] theorem le_reads :
    Rel (LE.le : IScalar ty → IScalar ty → Prop) (LE.le : ℤ → ℤ → Prop) := by
  rintro x _ rfl y _ rfl
  exact Iff.rfl

/-- `x = y` reads as the equality of the readings. -/
@[reading] theorem eq_reads :
    Rel (Eq : IScalar ty → IScalar ty → Prop) (Eq : ℤ → ℤ → Prop) := by
  rintro x _ rfl y _ rfl
  constructor
  · rintro rfl
    rfl
  · intro h
    cases x
    cases y
    simp only [IScalar.val] at h
    exact congrArg _ (BitVec.eq_of_toInt_eq h)

/-- `x == y` reads as the Boolean equality of the readings. -/
@[reading] theorem beq_reads :
    Rel (BEq.beq : IScalar ty → IScalar ty → Bool) (BEq.beq : ℤ → ℤ → Bool) := by
  rintro x _ rfl y _ rfl
  show (x == y) = (x.val == y.val)
  rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
  exact eq_reads (rel_val x) (rel_val y)

/-- `x != y` reads as the Boolean inequality of the readings. -/
@[reading] theorem bne_reads :
    Rel (bne : IScalar ty → IScalar ty → Bool) (bne : ℤ → ℤ → Bool) := by
  rintro x _ rfl y _ rfl
  exact congrArg (!·) (beq_reads (rel_val x) (rel_val y))

/-- `x / y` reads as the quotient of the readings rounded toward zero (`Int.tdiv`) when `y` is not
zero and the division is not `min / -1`, which overflows. -/
@[reading] theorem div_reads :
    Rel (HDiv.hDiv : IScalar ty → IScalar ty → Result (IScalar ty))
      (fun x' y' =>
        if y' ≠ 0 ∧ ¬(x' = IScalar.min ty ∧ y' = -1) then some (x'.tdiv y') else none) := by
  rintro x _ rfl y _ rfl
  refine rel_ite (fun h => ?_) (fun h z hz => h ?_)
  · obtain ⟨z, hz, hv⟩ := IScalar.div_spec h.1 h.2
    rw [hz, WP.spec_ok]
    exact hv
  · change IScalar.div x y = Result.ok z at hz
    unfold IScalar.div at hz
    split at hz
    · next h1 =>
      split at hz
      · next h2 => exact ⟨by simpa using h1, by simpa using h2⟩
      · simp at hz
    · simp at hz

/-- `x % y` reads as the remainder of the readings rounded toward zero (`Int.tmod`) when `y` is not
zero. At `min % -1` Aeneas's model returns `0`, where Rust panics. -/
@[reading] theorem rem_reads :
    Rel (HMod.hMod : IScalar ty → IScalar ty → Result (IScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x'.tmod y') else none) := by
  rintro x _ rfl y _ rfl
  refine rel_ite (IScalar.rem_spec x) (fun h z hz => h ?_)
  change IScalar.rem x y = Result.ok z at hz
  unfold IScalar.rem at hz
  split at hz
  · next h1 => simpa using h1
  · simp at hz

end IScalar

end TorchLean.Rust
