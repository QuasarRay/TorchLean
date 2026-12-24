/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Bits
import all Aeneas.Std.Scalar.CheckedOps.Add
import all Aeneas.Std.Scalar.CheckedOps.Sub
import all Aeneas.Std.Scalar.CheckedOps.Mul
import all Aeneas.Std.Scalar.CheckedOps.Div
import all Aeneas.Std.Scalar.CheckedOps.Rem
import all Aeneas.Std.Scalar.WrappingOps.Shl
import all Aeneas.Std.Scalar.WrappingOps.Shr
import all Aeneas.Std.Scalar.SaturatingOps
import all Aeneas.Std.Scalar.OverflowingOps.Add
import all Aeneas.Std.Scalar.OverflowingOps.Sub
import all Aeneas.Std.Scalar.OverflowingOps.Mul

/-!
# Reading the checked, wrapping, saturating and overflowing operations

Rust's integers have four explicit behaviours on overflow, as methods: `x.checked_add(y)` returns
`None`, `x.wrapping_add(y)` wraps, `x.saturating_add(y)` stops at the bound of the type, and
`x.overflowing_add(y)` returns the wrapped value with a flag. Aeneas defines each once for every
width (`core.num.checked_add_UScalar`, `UScalar.wrapping_add`, ...), and each reads once for every
width:

| Rust | reading |
| --- | --- |
| `x.checked_op(y)` | the reading of `x op y`: `some` of the result where it does not fail |
| `wrapping_add`, `_sub`, `_mul` (unsigned) | `(x' + y') % 2 ^ N`, and the same for `-` and `*` |
| `wrapping_add`, `_sub`, `_mul` (signed) | `Int.bmod (x' + y') (2 ^ N)`, the same for `-`, `*` |
| `wrapping_shl`, `wrapping_shr` | the shift by `s % N` |
| `saturating_add`, `saturating_sub` (unsigned) | `min (UScalar.max ty) (x' + y')`, `x' - y'` |
| `saturating_add`, `saturating_sub` (signed) | `x' + y'`, `x' - y'` clamped to the bounds |
| `overflowing_add`, `_sub`, `_mul` | the wrapped value, and whether the exact one leaves the type |

A `checked_` operation is `Option.ofResult` of the checked operator, whose reading is the
operator's (`ofResult_reads`). Aeneas also declares each operation under the name of every width
(`U8.checked_add`, `core.num.U16.wrapping_add`): `TorchLeanRust.Library` reads those definitions
with `rust_reads_all`, from these readings.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

universe u u'

/-- The option of a result reads as the reading of the result. -/
@[reading] theorem ofResult_reads {α : Type u} {α' : Type u'} [Reads α α'] :
    Rel (Option.ofResult : Result α → Option α) (fun o : Option α' => o) :=
  fun _ _ h => h

namespace UScalar

variable {ty : UScalarTy}

/-- `x.checked_add(y)` reads as the reading of `x + y`. -/
@[reading] theorem checked_add_reads :
    Rel (core.num.checked_add_UScalar : UScalar ty → UScalar ty → Option (UScalar ty))
      (fun x' y' => if x' + y' ≤ UScalar.max ty then some (x' + y') else none) :=
  add_reads

/-- `x.checked_sub(y)` reads as the reading of `x - y`. -/
@[reading] theorem checked_sub_reads :
    Rel (core.num.checked_sub_UScalar : UScalar ty → UScalar ty → Option (UScalar ty))
      (fun x' y' => if y' ≤ x' then some (x' - y') else none) :=
  sub_reads

/-- `x.checked_mul(y)` reads as the reading of `x * y`. -/
@[reading] theorem checked_mul_reads :
    Rel (core.num.checked_mul_UScalar : UScalar ty → UScalar ty → Option (UScalar ty))
      (fun x' y' => if x' * y' ≤ UScalar.max ty then some (x' * y') else none) :=
  mul_reads

/-- `x.checked_div(y)` reads as the reading of `x / y`. -/
@[reading] theorem checked_div_reads :
    Rel (core.num.checked_div_UScalar : UScalar ty → UScalar ty → Option (UScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x' / y') else none) :=
  div_reads

/-- `x.checked_rem(y)` reads as the reading of `x % y`. -/
@[reading] theorem checked_rem_reads :
    Rel (core.num.checked_rem_UScalar : UScalar ty → UScalar ty → Option (UScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x' % y') else none) :=
  rem_reads

/-- `x.wrapping_add(y)` reads as the sum of the readings modulo `2 ^ N`. -/
@[reading] theorem wrapping_add_reads :
    Rel (UScalar.wrapping_add : UScalar ty → UScalar ty → UScalar ty)
      (fun x' y' => (x' + y') % 2 ^ ty.numBits) := by
  rintro x _ rfl y _ rfl
  rw [rel_iff, UScalar.wrapping_add_val_eq, UScalar.size_def]

/-- `x.wrapping_sub(y)` reads as the difference of the readings modulo `2 ^ N`. -/
@[reading] theorem wrapping_sub_reads :
    Rel (UScalar.wrapping_sub : UScalar ty → UScalar ty → UScalar ty)
      (fun x' y' => (x' + (2 ^ ty.numBits - y')) % 2 ^ ty.numBits) := by
  rintro x _ rfl y _ rfl
  rw [rel_iff, UScalar.wrapping_sub_val_eq, UScalar.size_def]

/-- `x.wrapping_mul(y)` reads as the product of the readings modulo `2 ^ N`. -/
@[reading] theorem wrapping_mul_reads :
    Rel (UScalar.wrapping_mul : UScalar ty → UScalar ty → UScalar ty)
      (fun x' y' => (x' * y') % 2 ^ ty.numBits) := by
  rintro x _ rfl y _ rfl
  rw [rel_iff, UScalar.wrapping_mul_val_eq, UScalar.size_def]

/-- `x.wrapping_shl(s)` reads as the shift by `s % N` modulo `2 ^ N`. -/
@[reading] theorem wrapping_shl_reads :
    Rel (UScalar.wrapping_shl : UScalar ty → U32 → UScalar ty)
      (fun x' s' => (x' <<< (s' % ty.numBits)) % 2 ^ ty.numBits) := by
  rintro x _ rfl s _ rfl
  exact BitVec.toNat_shiftLeft

/-- `x.wrapping_shr(s)` reads as the shift by `s % N`. -/
@[reading] theorem wrapping_shr_reads :
    Rel (UScalar.wrapping_shr : UScalar ty → U32 → UScalar ty)
      (fun x' s' => x' >>> (s' % ty.numBits)) := by
  rintro x _ rfl s _ rfl
  exact BitVec.toNat_ushiftRight _ _

/-- `x.saturating_add(y)` reads as the sum of the readings, at most the largest value. -/
@[reading] theorem saturating_add_reads :
    Rel (UScalar.saturating_add : UScalar ty → UScalar ty → UScalar ty)
      (fun x' y' => min (UScalar.max ty) (x' + y')) := by
  rintro x _ rfl y _ rfl
  show (BitVec.ofNat _ (min (UScalar.max ty) (x.val + y.val))).toNat = _
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt]
  have := UScalar.max_def ty
  have : 0 < 2 ^ ty.numBits := by positivity
  omega

/-- `x.saturating_sub(y)` reads as the truncated difference of the readings, at least `0`. -/
@[reading] theorem saturating_sub_reads :
    Rel (UScalar.saturating_sub : UScalar ty → UScalar ty → UScalar ty) (fun x' y' => x' - y') := by
  rintro x _ rfl y _ rfl
  show (BitVec.ofNat _ (max 0 (x.val - y.val))).toNat = _
  rw [BitVec.toNat_ofNat, Nat.zero_max, Nat.mod_eq_of_lt]
  exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.bv.isLt

/-- `x.overflowing_add(y)` reads as the sum modulo `2 ^ N` with whether the sum exceeds the
largest value. -/
@[reading] theorem overflowing_add_reads :
    Rel (UScalar.overflowing_add : UScalar ty → UScalar ty → UScalar ty × Bool)
      (fun x' y' => ((x' + y') % 2 ^ ty.numBits, decide (UScalar.max ty < x' + y'))) := by
  rintro x _ rfl y _ rfl
  refine ⟨BitVec.toNat_add _ _, ?_⟩
  show BitVec.uaddOverflow x.bv y.bv = _
  have := UScalar.max_def ty
  have : 0 < 2 ^ ty.numBits := by positivity
  simp only [BitVec.uaddOverflow, UScalar.val, decide_eq_decide]
  omega

/-- `x.overflowing_sub(y)` reads as the difference modulo `2 ^ N` with whether `y` exceeds
`x`. -/
@[reading] theorem overflowing_sub_reads :
    Rel (UScalar.overflowing_sub : UScalar ty → UScalar ty → UScalar ty × Bool)
      (fun x' y' => ((2 ^ ty.numBits - y' + x') % 2 ^ ty.numBits, decide (x' < y'))) :=
  fun x _ hx y _ hy => by
    subst hx hy
    exact ⟨BitVec.toNat_sub _ _, rfl⟩

/-- `x.overflowing_mul(y)` reads as the product modulo `2 ^ N` with whether the product exceeds
the largest value. -/
@[reading] theorem overflowing_mul_reads :
    Rel (UScalar.overflowing_mul : UScalar ty → UScalar ty → UScalar ty × Bool)
      (fun x' y' => ((x' * y') % 2 ^ ty.numBits, decide (UScalar.max ty < x' * y'))) := by
  rintro x _ rfl y _ rfl
  refine ⟨BitVec.toNat_mul _ _, ?_⟩
  show BitVec.umulOverflow x.bv y.bv = _
  have := UScalar.max_def ty
  have : 0 < 2 ^ ty.numBits := by positivity
  simp only [BitVec.umulOverflow, UScalar.val, decide_eq_decide]
  omega

end UScalar

namespace IScalar

variable {ty : IScalarTy}

/-- `x.checked_add(y)` reads as the reading of `x + y`. -/
@[reading] theorem checked_add_reads :
    Rel (core.num.checked_add_IScalar : IScalar ty → IScalar ty → Option (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' + y' ∧ x' + y' ≤ IScalar.max ty then some (x' + y') else none) :=
  add_reads

/-- `x.checked_sub(y)` reads as the reading of `x - y`. -/
@[reading] theorem checked_sub_reads :
    Rel (core.num.checked_sub_IScalar : IScalar ty → IScalar ty → Option (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' - y' ∧ x' - y' ≤ IScalar.max ty then some (x' - y') else none) :=
  sub_reads

/-- `x.checked_mul(y)` reads as the reading of `x * y`. -/
@[reading] theorem checked_mul_reads :
    Rel (core.num.checked_mul_IScalar : IScalar ty → IScalar ty → Option (IScalar ty))
      (fun x' y' =>
        if IScalar.min ty ≤ x' * y' ∧ x' * y' ≤ IScalar.max ty then some (x' * y') else none) :=
  mul_reads

/-- `x.checked_div(y)` reads as the reading of `x / y`. -/
@[reading] theorem checked_div_reads :
    Rel (core.num.checked_div_IScalar : IScalar ty → IScalar ty → Option (IScalar ty))
      (fun x' y' =>
        if y' ≠ 0 ∧ ¬(x' = IScalar.min ty ∧ y' = -1) then some (x'.tdiv y') else none) :=
  div_reads

/-- `x.checked_rem(y)` reads as the reading of `x % y`. -/
@[reading] theorem checked_rem_reads :
    Rel (core.num.checked_rem_IScalar : IScalar ty → IScalar ty → Option (IScalar ty))
      (fun x' y' => if y' ≠ 0 then some (x'.tmod y') else none) :=
  rem_reads

/-- `x.wrapping_add(y)` reads as the sum of the readings taken modulo `2 ^ N` into the range of
the type. -/
@[reading] theorem wrapping_add_reads :
    Rel (IScalar.wrapping_add : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' => Int.bmod (x' + y') (2 ^ ty.numBits)) := by
  rintro x _ rfl y _ rfl
  exact IScalar.wrapping_add_val_eq x y

/-- `x.wrapping_sub(y)` reads as the difference of the readings taken modulo `2 ^ N` into the
range of the type. -/
@[reading] theorem wrapping_sub_reads :
    Rel (IScalar.wrapping_sub : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' => Int.bmod (x' - y') (2 ^ ty.numBits)) := by
  rintro x _ rfl y _ rfl
  exact IScalar.wrapping_sub_val_eq x y

/-- `x.wrapping_mul(y)` reads as the product of the readings taken modulo `2 ^ N` into the range
of the type. -/
@[reading] theorem wrapping_mul_reads :
    Rel (IScalar.wrapping_mul : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' => Int.bmod (x' * y') (2 ^ ty.numBits)) := by
  rintro x _ rfl y _ rfl
  exact IScalar.wrapping_mul_val_eq x y

/-- `x.wrapping_shl(s)` reads as the shift of the word of the reading by `s % N`. -/
@[reading] theorem wrapping_shl_reads :
    Rel (IScalar.wrapping_shl : IScalar ty → U32 → IScalar ty)
      (fun x' s' => (BitVec.ofInt ty.numBits x' <<< (s' % ty.numBits)).toInt) := by
  rintro x _ rfl s _ rfl
  show (x.bv <<< (s.val % ty.numBits)).toInt =
    (BitVec.ofInt ty.numBits x.val <<< (s.val % ty.numBits)).toInt
  rw [← bv_eq_ofInt]

/-- `x.wrapping_shr(s)` reads as the arithmetic shift of the reading by `s % N`. -/
@[reading] theorem wrapping_shr_reads :
    Rel (IScalar.wrapping_shr : IScalar ty → U32 → IScalar ty)
      (fun (x' : ℤ) (s' : ℕ) => x' >>> (s' % ty.numBits)) := by
  rintro x _ rfl s _ rfl
  show (x.bv.sshiftRight (s.val % ty.numBits)).toInt = _
  rw [BitVec.toInt_sshiftRight]
  rfl

/-- The word of `v` reads as `v` when `v` lies within the bounds of the type. -/
theorem toInt_ofInt_of_bounds {v : ℤ} (h : IScalar.min ty ≤ v ∧ v ≤ IScalar.max ty) :
    (BitVec.ofInt ty.numBits v).toInt = v := by
  have := IScalar.min_def ty
  have := IScalar.max_def ty
  exact BitVec.toInt_ofInt_eq_self (by cases ty <;> simp [IScalarTy.numBits]) (by omega) (by omega)

/-- `x.saturating_add(y)` reads as the sum of the readings, clamped to the bounds of the type. -/
@[reading] theorem saturating_add_reads :
    Rel (IScalar.saturating_add : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' => max (IScalar.min ty) (min (IScalar.max ty) (x' + y'))) := by
  rintro x _ rfl y _ rfl
  show (BitVec.ofInt _ (max (IScalar.min ty) (min (IScalar.max ty) (x.val + y.val)))).toInt = _
  refine toInt_ofInt_of_bounds ⟨le_max_left _ _, max_le ?_ (min_le_left _ _)⟩
  have := IScalar.min_def ty
  have := IScalar.max_def ty
  have : (0 : ℤ) < 2 ^ (ty.numBits - 1) := by positivity
  omega

/-- `x.saturating_sub(y)` reads as the difference of the readings, clamped to the bounds of the
type. -/
@[reading] theorem saturating_sub_reads :
    Rel (IScalar.saturating_sub : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' => max (IScalar.min ty) (min (IScalar.max ty) (x' - y'))) := by
  rintro x _ rfl y _ rfl
  show (BitVec.ofInt _ (max (IScalar.min ty) (min (IScalar.max ty) (x.val - y.val)))).toInt = _
  refine toInt_ofInt_of_bounds ⟨le_max_left _ _, max_le ?_ (min_le_left _ _)⟩
  have := IScalar.min_def ty
  have := IScalar.max_def ty
  have : (0 : ℤ) < 2 ^ (ty.numBits - 1) := by positivity
  omega

/-- The exact result of a signed operation leaves the type exactly when it is outside its
bounds. -/
theorem overflow_iff {v : ℤ} :
    (v ≥ 2 ^ (ty.numBits - 1) ∨ v < -2 ^ (ty.numBits - 1)) ↔
      (IScalar.max ty < v ∨ v < IScalar.min ty) := by
  have := IScalar.min_def ty
  have := IScalar.max_def ty
  omega

/-- `x.overflowing_add(y)` reads as the wrapped sum with whether the sum is outside the type. -/
@[reading] theorem overflowing_add_reads :
    Rel (IScalar.overflowing_add : IScalar ty → IScalar ty → IScalar ty × Bool)
      (fun x' y' => (Int.bmod (x' + y') (2 ^ ty.numBits),
        decide (IScalar.max ty < x' + y' ∨ x' + y' < IScalar.min ty))) := by
  rintro x _ rfl y _ rfl
  refine ⟨BitVec.toInt_add _ _, ?_⟩
  show BitVec.saddOverflow x.bv y.bv = _
  simp only [BitVec.saddOverflow, ← Bool.decide_or, decide_eq_decide]
  exact overflow_iff

/-- `x.overflowing_sub(y)` reads as the wrapped difference with whether the difference is outside
the type. -/
@[reading] theorem overflowing_sub_reads :
    Rel (IScalar.overflowing_sub : IScalar ty → IScalar ty → IScalar ty × Bool)
      (fun x' y' => (Int.bmod (x' - y') (2 ^ ty.numBits),
        decide (IScalar.max ty < x' - y' ∨ x' - y' < IScalar.min ty))) := by
  rintro x _ rfl y _ rfl
  refine ⟨BitVec.toInt_sub, ?_⟩
  show BitVec.ssubOverflow x.bv y.bv = _
  simp only [BitVec.ssubOverflow, ← Bool.decide_or, decide_eq_decide]
  exact overflow_iff

/-- `x.overflowing_mul(y)` reads as the wrapped product with whether the product is outside the
type. -/
@[reading] theorem overflowing_mul_reads :
    Rel (IScalar.overflowing_mul : IScalar ty → IScalar ty → IScalar ty × Bool)
      (fun x' y' => (Int.bmod (x' * y') (2 ^ ty.numBits),
        decide (IScalar.max ty < x' * y' ∨ x' * y' < IScalar.min ty))) := by
  rintro x _ rfl y _ rfl
  refine ⟨BitVec.toInt_mul _ _, ?_⟩
  show BitVec.smulOverflow x.bv y.bv = _
  simp only [BitVec.smulOverflow, ← Bool.decide_or, decide_eq_decide]
  exact overflow_iff

end IScalar

end TorchLean.Rust
