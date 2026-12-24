/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Scalar

/-!
# Reading casts and bit operations

Rust's `as` between integer types and its bit operations are total: Aeneas defines each on the
words of its arguments (`x.bv`), so a cast truncates or extends the word, and `&`, `|`, `^` and
`!` act bit by bit. A shift fails when the amount is not below the width, where Rust panics in a
debug build. Each reads as one operation of `ℕ` or `ℤ`, stated once for every width, and a cast for
every pair of widths:

| Rust | reading |
| --- | --- |
| `x as uN` from an unsigned `x` | `x' % 2 ^ N` |
| `x as iN` from an unsigned `x` | `Int.bmod x' (2 ^ N)` |
| `x as iN` from a signed `x` of `M` bits | `Int.bmod x' (2 ^ min N M)` |
| `x as uN` from a signed `x` | `(x' % 2 ^ N).toNat` |
| `b as uN`, `b as iN` from a `bool` | `b.toNat`, `b.toInt` |
| `x & y`, `x \| y`, `x ^ y` (unsigned) | `x' &&& y'`, `x' \|\|\| y'`, `x' ^^^ y'` |
| `!x` (unsigned) | `UScalar.max ty - x'` |
| `x & y`, `x \| y`, `x ^ y`, `!x` (signed) | the operation on the words `BitVec.ofInt N x'` |
| `x << s`, `x >> s` (unsigned `x`) | `(x' <<< s) % 2 ^ N`, `x' >>> s` when `s < N` |
| `x << s`, `x >> s` (signed `x`) | `Int.bmod (x' <<< s) (2 ^ N)`, `x' >>> s` when `s < N` |

A shift amount `s` of any integer type reads as its value: a signed one must also be at least `0`.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

namespace UScalar

variable {ty : UScalarTy}

/-- `x as uN` reads as the reading modulo `2 ^ N`. -/
@[reading] theorem cast_reads {src : UScalarTy} (tgt : UScalarTy) :
    Rel (UScalar.cast tgt : UScalar src → UScalar tgt) (fun x' : ℕ => x' % 2 ^ tgt.numBits) := by
  rintro x _ rfl
  exact UScalar.cast_val_eq tgt x

/-- `x as iN` reads as the reading taken modulo `2 ^ N` into the range of `iN` (`Int.bmod`). -/
@[reading] theorem hcast_reads {src : UScalarTy} (tgt : IScalarTy) :
    Rel (UScalar.hcast tgt : UScalar src → IScalar tgt)
      (fun x' : ℕ => Int.bmod x' (2 ^ tgt.numBits)) := by
  rintro x _ rfl
  exact UScalar.hcast_val_eq tgt x

/-- `b as uN` reads as `0` or `1`. -/
@[reading] theorem cast_fromBool_reads (ty : UScalarTy) :
    Rel (UScalar.cast_fromBool ty) Bool.toNat := by
  rintro b _ rfl
  exact UScalar.cast_fromBool_val_eq ty b

/-- `x & y` reads as the bitwise and of the readings. -/
@[reading] theorem and_reads :
    Rel (HAnd.hAnd : UScalar ty → UScalar ty → UScalar ty) (HAnd.hAnd : ℕ → ℕ → ℕ) := by
  rintro x _ rfl y _ rfl
  exact UScalar.val_and x y

/-- `x | y` reads as the bitwise or of the readings. -/
@[reading] theorem or_reads :
    Rel (HOr.hOr : UScalar ty → UScalar ty → UScalar ty) (HOr.hOr : ℕ → ℕ → ℕ) := by
  rintro x _ rfl y _ rfl
  exact UScalar.val_or x y

/-- `x ^ y` reads as the bitwise exclusive or of the readings. -/
@[reading] theorem xor_reads :
    Rel (HXor.hXor : UScalar ty → UScalar ty → UScalar ty) (HXor.hXor : ℕ → ℕ → ℕ) := by
  rintro x _ rfl y _ rfl
  exact UScalar.val_xor x y

/-- `!x` reads as the largest value of the type minus the reading. -/
@[reading] theorem not_reads :
    Rel (Complement.complement : UScalar ty → UScalar ty) (fun x' : ℕ => UScalar.max ty - x') := by
  rintro x _ rfl
  show (~~~x).bv.toNat = UScalar.max ty - x.bv.toNat
  rw [UScalar.bv_not, BitVec.toNat_not, UScalar.max_def]

/-- `x << s` by an unsigned amount reads as the shifted reading modulo `2 ^ N`, when `s < N`. -/
@[reading] theorem shiftLeft_reads {tys : UScalarTy} :
    Rel (HShiftLeft.hShiftLeft : UScalar ty → UScalar tys → Result (UScalar ty))
      (fun (x' : ℕ) (s' : ℕ) =>
        if s' < ty.numBits then some ((x' <<< s') % 2 ^ ty.numBits) else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite (fun h => WP.spec_mono (UScalar.ShiftLeft_spec x s _ h rfl) fun z hz => ?_)
    (fun h z hz => h ?_)
  · exact hz.1.trans (by rw [UScalar.size_def])
  · change UScalar.shiftLeft x s.val = Result.ok z at hz
    unfold UScalar.shiftLeft at hz
    split at hz
    · assumption
    · simp at hz

/-- `x >> s` by an unsigned amount reads as the shifted reading, when `s < N`. -/
@[reading] theorem shiftRight_reads {tys : UScalarTy} :
    Rel (HShiftRight.hShiftRight : UScalar ty → UScalar tys → Result (UScalar ty))
      (fun (x' : ℕ) (s' : ℕ) => if s' < ty.numBits then some (x' >>> s') else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite (fun h => WP.spec_mono (UScalar.ShiftRight_spec x s h) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change UScalar.shiftRight x s.val = Result.ok z at hz
  unfold UScalar.shiftRight at hz
  split at hz
  · assumption
  · simp at hz

/-- `x << s` by a signed amount reads as the shifted reading modulo `2 ^ N`, when `0 ≤ s < N`. -/
@[reading] theorem shiftLeft_signed_reads {tys : IScalarTy} :
    Rel (HShiftLeft.hShiftLeft : UScalar ty → IScalar tys → Result (UScalar ty))
      (fun (x' : ℕ) (s' : ℤ) =>
        if 0 ≤ s' ∧ s' < ty.numBits then some ((x' <<< s'.toNat) % 2 ^ ty.numBits)
        else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite
    (fun h => WP.spec_mono (UScalar.ShiftLeft_IScalar_spec x s _ h.1 h.2 rfl) fun z hz => ?_)
    (fun h z hz => h ?_)
  · exact hz.1.trans (by rw [UScalar.size_def])
  · change UScalar.shiftLeft_IScalar x s = Result.ok z at hz
    unfold UScalar.shiftLeft_IScalar UScalar.shiftLeft at hz
    split at hz
    · next h0 =>
      split at hz
      · next h1 => exact ⟨h0, by simp [IScalar.toNat] at h1; omega⟩
      · simp at hz
    · simp at hz

/-- `x >> s` by a signed amount reads as the shifted reading, when `0 ≤ s < N`. -/
@[reading] theorem shiftRight_signed_reads {tys : IScalarTy} :
    Rel (HShiftRight.hShiftRight : UScalar ty → IScalar tys → Result (UScalar ty))
      (fun (x' : ℕ) (s' : ℤ) =>
        if 0 ≤ s' ∧ s' < ty.numBits then some (x' >>> s'.toNat) else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite
    (fun h => WP.spec_mono (UScalar.ShiftRight_IScalar_spec x s h.1 h.2) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change UScalar.shiftRight_IScalar x s = Result.ok z at hz
  unfold UScalar.shiftRight_IScalar UScalar.shiftRight at hz
  split at hz
  · next h0 =>
    split at hz
    · next h1 => exact ⟨h0, by simp [IScalar.toNat] at h1; omega⟩
    · simp at hz
  · simp at hz

end UScalar

namespace IScalar

variable {ty : IScalarTy}

/-- `x as iN` from a signed `x` of `M` bits reads as the reading taken modulo `2 ^ min N M` into
the range of `iN`: it is unchanged when `N ≥ M`. -/
@[reading] theorem cast_reads {src : IScalarTy} (tgt : IScalarTy) :
    Rel (IScalar.cast tgt : IScalar src → IScalar tgt)
      (fun x' : ℤ => Int.bmod x' (2 ^ min tgt.numBits src.numBits)) := by
  rintro x _ rfl
  exact IScalar.cast_val_eq tgt x

/-- `x as uN` from a signed `x` reads as the reading modulo `2 ^ N`. -/
@[reading] theorem hcast_reads {src : IScalarTy} (tgt : UScalarTy) :
    Rel (IScalar.hcast tgt : IScalar src → UScalar tgt)
      (fun x' : ℤ => (x' % 2 ^ tgt.numBits).toNat) := by
  rintro x _ rfl
  exact IScalar.hcast_val_eq tgt x

/-- `b as iN` reads as `0` or `1`. -/
@[reading] theorem cast_fromBool_reads (ty : IScalarTy) :
    Rel (IScalar.cast_fromBool ty) Bool.toInt := by
  rintro b _ rfl
  exact IScalar.cast_fromBool_val_eq ty b

/-- The word of a signed machine integer is the word of its reading. -/
theorem bv_eq_ofInt (x : IScalar ty) : x.bv = BitVec.ofInt ty.numBits x.val := by
  rw [IScalar.val, BitVec.ofInt_toInt]

/-- `x & y` reads as the bitwise and of the words of the readings. -/
@[reading] theorem and_reads :
    Rel (HAnd.hAnd : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' : ℤ => (BitVec.ofInt ty.numBits x' &&& BitVec.ofInt ty.numBits y').toInt) := by
  rintro x _ rfl y _ rfl
  show (x &&& y).bv.toInt = (BitVec.ofInt ty.numBits x.val &&& BitVec.ofInt ty.numBits y.val).toInt
  rw [IScalar.bv_and, ← bv_eq_ofInt, ← bv_eq_ofInt]

/-- `x | y` reads as the bitwise or of the words of the readings. -/
@[reading] theorem or_reads :
    Rel (HOr.hOr : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' : ℤ => (BitVec.ofInt ty.numBits x' ||| BitVec.ofInt ty.numBits y').toInt) := by
  rintro x _ rfl y _ rfl
  show (x ||| y).bv.toInt = (BitVec.ofInt ty.numBits x.val ||| BitVec.ofInt ty.numBits y.val).toInt
  rw [IScalar.bv_or, ← bv_eq_ofInt, ← bv_eq_ofInt]

/-- `x ^ y` reads as the bitwise exclusive or of the words of the readings. -/
@[reading] theorem xor_reads :
    Rel (HXor.hXor : IScalar ty → IScalar ty → IScalar ty)
      (fun x' y' : ℤ => (BitVec.ofInt ty.numBits x' ^^^ BitVec.ofInt ty.numBits y').toInt) := by
  rintro x _ rfl y _ rfl
  show (x ^^^ y).bv.toInt = (BitVec.ofInt ty.numBits x.val ^^^ BitVec.ofInt ty.numBits y.val).toInt
  rw [IScalar.bv_xor, ← bv_eq_ofInt, ← bv_eq_ofInt]

/-- `!x` reads as the complement of the word of the reading. -/
@[reading] theorem not_reads :
    Rel (Complement.complement : IScalar ty → IScalar ty)
      (fun x' : ℤ => (~~~BitVec.ofInt ty.numBits x').toInt) := by
  rintro x _ rfl
  show (~~~x).bv.toInt = (~~~BitVec.ofInt ty.numBits x.val).toInt
  rw [IScalar.bv_not, ← bv_eq_ofInt]

/-- `x << s` by an unsigned amount reads as the shifted reading taken modulo `2 ^ N` into the range
of the type, when `s < N`. -/
@[reading] theorem shiftLeft_reads {tys : UScalarTy} :
    Rel (HShiftLeft.hShiftLeft : IScalar ty → UScalar tys → Result (IScalar ty))
      (fun (x' : ℤ) (s' : ℕ) => if s' < ty.numBits then some (Int.bmod (x' <<< s') (2 ^ ty.numBits))
        else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite (fun h => WP.spec_mono (IScalar.ShiftLeft_spec x s h) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change IScalar.shiftLeft x s.val = Result.ok z at hz
  unfold IScalar.shiftLeft at hz
  split at hz
  · assumption
  · simp at hz

/-- `x >> s` by an unsigned amount reads as the arithmetic shift of the reading, when `s < N`. -/
@[reading] theorem shiftRight_reads {tys : UScalarTy} :
    Rel (HShiftRight.hShiftRight : IScalar ty → UScalar tys → Result (IScalar ty))
      (fun (x' : ℤ) (s' : ℕ) => if s' < ty.numBits then some (x' >>> s') else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite (fun h => WP.spec_mono (IScalar.ShiftRight_spec x s h) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change IScalar.shiftRight x s.val = Result.ok z at hz
  unfold IScalar.shiftRight at hz
  split at hz
  · assumption
  · simp at hz

/-- `x << s` by a signed amount reads as the shifted reading taken modulo `2 ^ N` into the range of
the type, when `0 ≤ s < N`. -/
@[reading] theorem shiftLeft_signed_reads {tys : IScalarTy} :
    Rel (HShiftLeft.hShiftLeft : IScalar ty → IScalar tys → Result (IScalar ty))
      (fun (x' : ℤ) (s' : ℤ) => if 0 ≤ s' ∧ s' < ty.numBits then
        some (Int.bmod (x' <<< s'.toNat) (2 ^ ty.numBits)) else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite
    (fun h => WP.spec_mono (IScalar.ShiftLeft_IScalar_spec x s h.1 h.2) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change IScalar.shiftLeft_IScalar x s = Result.ok z at hz
  unfold IScalar.shiftLeft_IScalar IScalar.shiftLeft at hz
  split at hz
  · next h0 =>
    split at hz
    · next h1 => exact ⟨h0, by simp [IScalar.toNat] at h1; omega⟩
    · simp at hz
  · simp at hz

/-- `x >> s` by a signed amount reads as the arithmetic shift of the reading, when `0 ≤ s < N`. -/
@[reading] theorem shiftRight_signed_reads {tys : IScalarTy} :
    Rel (HShiftRight.hShiftRight : IScalar ty → IScalar tys → Result (IScalar ty))
      (fun (x' : ℤ) (s' : ℤ) =>
        if 0 ≤ s' ∧ s' < ty.numBits then some (x' >>> s'.toNat) else none) := by
  rintro x _ rfl s _ rfl
  refine rel_ite
    (fun h => WP.spec_mono (IScalar.ShiftRight_IScalar_spec x s h.1 h.2) fun z hz => hz.1)
    (fun h z hz => h ?_)
  change IScalar.shiftRight_IScalar x s = Result.ok z at hz
  unfold IScalar.shiftRight_IScalar IScalar.shiftRight at hz
  split at hz
  · next h0 =>
    split at hz
    · next h1 => exact ⟨h0, by simp [IScalar.toNat] at h1; omega⟩
    · simp at hz
  · simp at hz

end IScalar

end TorchLean.Rust
