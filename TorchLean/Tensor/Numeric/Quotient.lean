/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.IEEE754.Native
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Rounding.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Rational.Conversion
public import FloatLib.Floats.Formats.IEEE754.Native.Representation
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Value.CoreProof
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import TorchLean.Tensor.Bytes
public import TorchLean.Tensor.Numeric.Widening -- shake: keep
import FloatLib.Floats.ExecFloat.Backends.Compiled.WideLimb.Core.Proof
import FloatLib.Floats.Formats.Block.Binary
import FloatLib.Floats.Formats.IEEE754.Native.Extrema
import FloatLib.Floats.Formats.IEEE754.Native.Literal
import FloatLib.Floats.Formats.IEEE754.Native.Width
import FloatLib.Kernels.LimbArray.Core.Proof

/-!
# Interchange words, host formats and arithmetic for nested quotient rules

`Word α` maps each value of a binary scalar type to one word of `Word.width α` bits, and every value
is the value of its word. The words of `Float` and `Float32` are their native bits and those of a
configured FloatLib format are its complete encodings. Lean's model of a native float keeps no NaN
payload, so a native NaN word need not be the word of its value.

`HostFloat α` interprets the bit representations of `Float` and `Float32` as FloatLib models of
binary64 and binary32 values and adds C's `round`, `floor` and `ceil`, so one definition of each
host operation serves both types. The word operations `Word.ofNatBits`, `Word.succ` and `Word.pred`,
the little-endian bytes of a word (`Word.pushLE`, `Word.readLE` and `Word.readLE?`) and the sign
operations `HostFloat.signBit` and `HostFloat.copysign` are class fields that default to their
`BitVec`, `TorchLean.Bytes` and FloatLib definitions. The `Float` and `Float32` instances compute
them with native integer operations and prove them equal to the defaults, and `Word.stored` moves
the bytes of a configured value from and to the storage of its plan (`pushCode`, `readCode`).

A quotient rule such as `seed / (2 * root)` first runs in floating point through checked operations,
which record range loss until the complete quotient has been evaluated. If a flag is raised, the
cold path evaluates the original finite coefficient trees over `Rat` and rounds each coefficient
once to the requested format. The same algebra carries the partial interval enclosures of compound
expressions, so its product and quotient rules are written once. Replay cannot recover information
lost before the quotient's inputs were formed.

`Float` and `Float32` take their `NatCast` from this module and their `RatCast` from
`HostFloat.ofRat`.

## Main definitions

- `Word` is the interchange word of a binary scalar type.
- `HostFloat` is a host binary type with its interchange format and C's rounding functions.
- `Coefficients α n` holds coefficients in `n` commuting square-zero variables;
  `CoefficientTree.mulDivTop k` is the mixed derivative of `a b / c` along `k` directions from
  them.
- `QuotientArithmetic` is the checked arithmetic of one complete quotient, with flags for
  range loss and the coefficient conversions of its cold path. It has instances for `Float`,
  `Float32` and the configured IEEE formats (`QuotientArithmetic.configured`).
- `Exact` is an exact value as a coefficient tree with `Rat` leaves, in which a computation that
  lost range is evaluated again (`QuotientArithmetic.recover`).
- `QuotientArithmetic.rational` evaluates a rational expression in checked arithmetic
  (`Flagged`) and, where a step loses range, rounds its exact value (`Exact`) once.
- `HostFloat.ofRat` rounds a rational once to a host format, when `NatCast`, `Neg` and
  `Div` are the format's IEEE 754 conversion, negation and division.

## Main statements

- `Numeric.bits_copySign`: in a format with signed zeros, the word of
  `Model.copySign a b` is the word of `a` with the sign bit of `b`.
- `Numeric.HostFloat.ofNat_eq_ofNatFloat32` and `Numeric.HostFloat.ofNat_eq_ofNatFloat`: the
  machine's integer conversion is core's conversion of a natural number, which compiled code runs
  as it.
- `Numeric.HostFloat.unitDraw_float32` and `Numeric.HostFloat.unitDraw_float`: a 32-bit draw divided
  by `2^32` in the format is the exact fraction rounded once.
-/

@[expose] public section

namespace TorchLean.Numeric

/-- A natural number fits `width` bits exactly when shifting it right by `width` leaves zero. -/
theorem shiftRight_eq_zero_iff {word width : Nat} : word >>> width = 0 ↔ word < 2 ^ width := by
  rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_zero_iff_lt (Nat.two_pow_pos width)]

/-- The word of `width` bits of the natural number `n`, taken modulo `2 ^ width`
(`wordOfNat_eq`). A number that fits, as its shift by the width tells, is its own word, so compiled
code forms `2 ^ width` only for a number that does not. -/
def wordOfNat (width n : Nat) : BitVec width :=
  if h : n >>> width = 0 then BitVec.ofNatLT n (shiftRight_eq_zero_iff.1 h)
  else BitVec.ofNat width n

/-- `wordOfNat width n` is `BitVec.ofNat width n`. -/
theorem wordOfNat_eq (width n : Nat) : wordOfNat width n = BitVec.ofNat width n := by
  unfold wordOfNat
  split
  · next h => exact BitVec.ofNatLT_eq_ofNat (shiftRight_eq_zero_iff.1 h)
  · rfl

/-- The interchange word of a binary scalar type (IEEE 754-2019 3.4): one word of `width` bits per
value, from which the value is recovered. `ofNatBits`, `succ`, `pred` and the byte forms `pushLE`,
`readLE` and `readLE?` default to their formulas in `BitVec` and `Nat`, and an instance that
computes them otherwise proves its version equal. A word takes `(width + 7) / 8` bytes. -/
class Word (α : Type) where
  /-- The width of a word. -/
  width : Nat
  /-- The word of a value. -/
  toBits : α → BitVec width
  /-- The value of a word. -/
  ofBits : BitVec width → α
  /-- A value is the value of its word. -/
  ofBits_toBits : ∀ x, ofBits (toBits x) = x
  /-- The value of the word of the natural number `n`, taken modulo `2 ^ width`. -/
  ofNatBits (n : Nat) : α := ofBits (wordOfNat width n)
  /-- `ofNatBits n` is `ofBits (BitVec.ofNat width n)`. -/
  ofNatBits_eq : ∀ n, ofNatBits n = ofBits (BitVec.ofNat width n) := by
    intros; simp only [TorchLean.Numeric.wordOfNat_eq]
  /-- The value of the next word: the word of `x` plus one, modulo `2 ^ width`. -/
  succ (x : α) : α := ofBits (toBits x + 1)
  /-- `succ x` is `ofBits (toBits x + 1)`. -/
  succ_eq : ∀ x, succ x = ofBits (toBits x + 1) := by intros; rfl
  /-- The value of the previous word: the word of `x` minus one, modulo `2 ^ width`. -/
  pred (x : α) : α := ofBits (toBits x - 1)
  /-- `pred x` is `ofBits (toBits x - 1)`. -/
  pred_eq : ∀ x, pred x = ofBits (toBits x - 1) := by intros; rfl
  /-- Append the little-endian bytes of the word of `x` to `out`. -/
  pushLE (out : ByteArray) (x : α) : ByteArray :=
    Bytes.pushWordLE out ((width + 7) / 8) (toBits x).toNat
  /-- `pushLE` appends the word with `Bytes.pushWordLE`. -/
  pushLE_eq : ∀ out x, pushLE out x =
    Bytes.pushWordLE out ((width + 7) / 8) (toBits x).toNat := by intros; rfl
  /-- The value of the little-endian word at byte `offset`, taken modulo `2 ^ width`. -/
  readLE (bytes : ByteArray) (offset : Nat) : α :=
    ofNatBits (Bytes.wordFromLE bytes offset ((width + 7) / 8))
  /-- `readLE` is `ofNatBits` of the word `Bytes.wordFromLE` reads. -/
  readLE_eq : ∀ bytes offset, readLE bytes offset =
    ofNatBits (Bytes.wordFromLE bytes offset ((width + 7) / 8)) := by intros; rfl
  /-- The value of the little-endian word at byte `offset` when that word is the word of its value,
  and `none` otherwise: for a word with a bit above the width, and for a native NaN word that Lean
  would change. -/
  readLE? (bytes : ByteArray) (offset : Nat) : Option α :=
    let word := Bytes.wordFromLE bytes offset ((width + 7) / 8)
    let value := ofNatBits word
    if (toBits value).toNat = word then some value else none
  /-- `readLE?` compares the word `Bytes.wordFromLE` reads with the word of its value. -/
  readLE?_eq : ∀ bytes offset, readLE? bytes offset =
    let word := Bytes.wordFromLE bytes offset ((width + 7) / 8)
    let value := ofNatBits word
    if (toBits value).toNat = word then some value else none := by intros; rfl

/-- The word of a `Float` is its binary64 encoding, with every operation on it in `UInt64`
arithmetic. -/
@[inline] instance : Word Float where
  width := 64
  toBits x := x.toBits.toBitVec
  ofBits b := Float.ofBits ⟨b⟩
  ofBits_toBits := FloatLib.Floats.ExecFloat.Binary.toFloat_ofFloat
  ofNatBits n := Float.ofBits n.toUInt64
  ofNatBits_eq _ := rfl
  succ x := Float.ofBits (x.toBits + 1)
  succ_eq _ := rfl
  pred x := Float.ofBits (x.toBits - 1)
  pred_eq _ := rfl
  pushLE out x := Bytes.pushUInt64LE out x.toBits
  pushLE_eq out x := Bytes.pushUInt64LE_eq out x.toBits
  readLE bytes offset := Float.ofBits (Bytes.uint64LE bytes offset)
  readLE_eq bytes offset := by
    show _ = Float.ofBits (Bytes.wordFromLE bytes offset 8).toUInt64
    rw [← Bytes.toNat_uint64LE, Nat.toUInt64, UInt64.ofNat_toNat]
  readLE? bytes offset :=
    let word := Bytes.uint64LE bytes offset
    let value := Float.ofBits word
    if value.toBits = word then some value else none
  readLE?_eq bytes offset := by
    show _ = if (Float.ofBits (Bytes.wordFromLE bytes offset 8).toUInt64).toBits.toNat =
      Bytes.wordFromLE bytes offset 8 then
        some (Float.ofBits (Bytes.wordFromLE bytes offset 8).toUInt64) else none
    simp only [← Bytes.toNat_uint64LE, Nat.toUInt64, UInt64.ofNat_toNat, UInt64.toNat_inj]

/-- The word of a `Float32` is its binary32 encoding, with every operation on it in `UInt32`
arithmetic. -/
@[inline] instance : Word Float32 where
  width := 32
  toBits x := x.toBits.toBitVec
  ofBits b := Float32.ofBits ⟨b⟩
  ofBits_toBits := FloatLib.Floats.ExecFloat.Binary.toFloat32_ofFloat32
  ofNatBits n := Float32.ofBits n.toUInt32
  ofNatBits_eq _ := rfl
  succ x := Float32.ofBits (x.toBits + 1)
  succ_eq _ := rfl
  pred x := Float32.ofBits (x.toBits - 1)
  pred_eq _ := rfl
  pushLE out x := Bytes.pushUInt32LE out x.toBits
  pushLE_eq out x := Bytes.pushUInt32LE_eq out x.toBits
  readLE bytes offset := Float32.ofBits (Bytes.uint32LE bytes offset)
  readLE_eq bytes offset := by
    show _ = Float32.ofBits (Bytes.wordFromLE bytes offset 4).toUInt32
    rw [← Bytes.toNat_uint32LE, Nat.toUInt32, UInt32.ofNat_toNat]
  readLE? bytes offset :=
    let word := Bytes.uint32LE bytes offset
    let value := Float32.ofBits word
    if value.toBits = word then some value else none
  readLE?_eq bytes offset := by
    show _ = if (Float32.ofBits (Bytes.wordFromLE bytes offset 4).toUInt32).toBits.toNat =
      Bytes.wordFromLE bytes offset 4 then
        some (Float32.ofBits (Bytes.wordFromLE bytes offset 4).toUInt32) else none
    simp only [← Bytes.toNat_uint32LE, Nat.toUInt32, UInt32.ofNat_toNat, UInt32.toNat_inj]

section ConfiguredWord

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats (ExecFloat)
open FloatLib.Numerics (LimbArray)
open FloatLib.Numerics.FixedWord (UInt128)
open Configured (StoragePlan Code)

variable {format : FloatFormat} {plan : StoragePlan format}

/-- The word of a configured FloatLib value is its complete encoding of `format.bitWidth` bits. -/
instance Word.configured {code : Type} [ExecFloat.ModelCodec plan (Model format) code] :
    Word (ExecFloat (Configured.Family format code plan)) where
  width := format.bitWidth
  toBits x := (ExecFloat.Binary.toModel x).bits
  ofBits b := ExecFloat.Binary.ofModel ⟨b⟩
  ofBits_toBits := ExecFloat.Binary.ofModel_toModel

/-- Append the little-endian bytes of the word of a stored value, from the storage of its plan: the
bytes of one machine word, two machine words or 32-bit limbs, and those of a natural number only
for a value stored as one. -/
@[inline] def pushCode (out : ByteArray) : (plan : StoragePlan format) → Code plan → ByteArray
  | .byte _, c => Bytes.pushLow out ((format.bitWidth + 7) / 8) c.val.toUInt64
  | .word16 _, c => Bytes.pushLow out ((format.bitWidth + 7) / 8) c.val.toUInt64
  | .word32 _, c => Bytes.pushLow out ((format.bitWidth + 7) / 8) c.val.toUInt64
  | .word64 _, c => Bytes.pushLow out ((format.bitWidth + 7) / 8) c.val
  | .pair .., c =>
    Bytes.pushLow (Bytes.pushUInt64LE out c.val.lo) ((format.bitWidth - 64 + 7) / 8) c.val.hi
  | .wide, c => Bytes.pushWordLE out ((format.bitWidth + 7) / 8) c.toNatBits
  | .limbs _, c => ((format.bitWidth + 7) / 8).fold
      (fun j _ out => out.push (c.val.bitsAt32 (8 * j)).toUInt8) out

/-- `pushCode` appends the word of the value with `Bytes.pushWordLE`. -/
theorem pushCode_eq (out : ByteArray) : (plan : StoragePlan format) → (c : Code plan) →
    pushCode out plan c =
      Bytes.pushWordLE out ((format.bitWidth + 7) / 8) (Code.toModel c).toNatBits
  | .byte _, c => by
    rw [pushCode, Bytes.pushLow_eq]
    exact congrArg _ (Nat.mod_eq_of_lt c.property).symm
  | .word16 _, c => Bytes.pushLow_eq ..
  | .word32 _, c => Bytes.pushLow_eq ..
  | .word64 _, c => Bytes.pushLow_eq ..
  | .pair hgt _, c => by
    have hlo := c.val.lo.toNat_lt
    show _ = Bytes.pushWordLE out _ c.val.toNat
    rw [pushCode, Bytes.pushLow_eq, Bytes.pushUInt64LE_eq,
      show (format.bitWidth + 7) / 8 = 8 + (format.bitWidth - 64 + 7) / 8 by omega,
      Bytes.pushWordLE_add, UInt128.toNat]
    congr 1
    · exact Bytes.pushWordLE_congr out (by omega)
    · omega
  | .wide, _ => rfl
  | .limbs _, c => by
    refine Bytes.fold_push_eq out fun j _ => UInt8.toNat_inj.1 ?_
    show _ = (UInt8.ofNat (c.val.toNat % 2 ^ format.bitWidth / _ % 256)).toNat
    rw [Nat.mod_eq_of_lt c.toNat_lt, UInt32.toNat_toUInt8, LimbArray.bitsAt32_toNat, Nat.pow_mul,
      Nat.mod_mod_of_dvd _ (by decide)]
    simp

/-- The low bits of a word of `bits ≤ width` bits are kept in a machine word of `width` bits. -/
private theorem lowBitsLE_mod (bytes : ByteArray) (offset : Nat) {width : Nat}
    (h : format.bitWidth ≤ width) (hwidth : width ≤ 64) :
    (Bytes.lowBitsLE bytes offset format.bitWidth).toNat % 2 ^ width =
      Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) % 2 ^ format.bitWidth := by
  rw [Bytes.toNat_lowBitsLE bytes offset (by unfold FloatFormat.bitWidth; omega) (h.trans hwidth)]
  exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _))
    (Nat.pow_le_pow_right (by decide) h))

/-- Two machine words, the high one of the low `bitWidth - 64` bits, hold the word. -/
private theorem toNat_pair (bytes : ByteArray) (offset : Nat) (hgt : 64 < format.bitWidth)
    (hle : format.bitWidth ≤ 128) :
    UInt128.toNat ⟨Bytes.lowBitsLE bytes (offset + 8) (format.bitWidth - 64),
      Bytes.uint64LE bytes offset⟩ =
      Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) % 2 ^ format.bitWidth := by
  have hlow := Bytes.wordFromLE_lt bytes offset 8
  rw [UInt128.toNat, Bytes.toNat_uint64LE, Bytes.toNat_lowBitsLE _ _ (by omega) (by omega),
    show (format.bitWidth + 7) / 8 = 8 + (format.bitWidth - 64 + 7) / 8 by omega,
    Bytes.wordFromLE_add, show 2 ^ format.bitWidth = 2 ^ 64 * 2 ^ (format.bitWidth - 64) by
      rw [← Nat.pow_add, Nat.add_sub_cancel' (Nat.le_of_lt hgt)], Nat.mod_mul]
  simp only [show (256 : Nat) ^ 8 = 2 ^ 64 from rfl] at hlow ⊢
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlow, Nat.add_mul_div_left _ _ (by decide),
    Nat.div_eq_of_lt hlow, Nat.zero_add, Nat.mul_comm]

/-- 32-bit limbs read one after another are the word of all their bytes. -/
private theorem toNat_limbs (bytes : ByteArray) (offset n : Nat) :
    (⟨Array.ofFn fun i : Fin n => Bytes.uint32LE bytes (offset + 4 * i)⟩ : LimbArray).toNat =
      Bytes.wordFromLE bytes offset (4 * n) := by
  have h : ∀ c ≤ n, LimbArray.segment
      ⟨Array.ofFn fun i : Fin n => Bytes.uint32LE bytes (offset + 4 * i)⟩ 0 c =
        Bytes.wordFromLE bytes offset (4 * c) := by
    intro c hc
    induction c with
    | zero => simp
    | succ c ih =>
      rw [LimbArray.segment_succ_back, ih (by omega), LimbArray.limb_ofFn, Nat.zero_add,
        dite_eq_left (by omega : c < n), Bytes.toNat_uint32LE, Nat.mul_succ, Bytes.wordFromLE_add,
        Nat.pow_mul, Nat.mul_comm (_ ^ _)]
  simpa [LimbArray.toNat, LimbArray.size] using h n le_rfl

/-- The stored value of the little-endian word at byte `offset`, taken modulo `2 ^ bitWidth`, read
into the storage of its plan as `pushCode` writes it. -/
@[inline] def readCode (bytes : ByteArray) (offset : Nat) : (plan : StoragePlan format) → Code plan
  | .byte h => ⟨(Bytes.lowBitsLE bytes offset format.bitWidth).toUInt8, by
      rw [UInt64.toNat_toUInt8, lowBitsLE_mod bytes offset h (by decide)]
      exact Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  | .word16 h => ⟨(Bytes.lowBitsLE bytes offset format.bitWidth).toUInt16, by
      rw [UInt64.toNat_toUInt16, lowBitsLE_mod bytes offset h (by decide)]
      exact Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  | .word32 h => ⟨(Bytes.lowBitsLE bytes offset format.bitWidth).toUInt32, by
      rw [UInt64.toNat_toUInt32, lowBitsLE_mod bytes offset h (by decide)]
      exact Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  | .word64 h => ⟨Bytes.lowBitsLE bytes offset format.bitWidth, by
      rw [← Nat.mod_eq_of_lt (UInt64.toNat_lt _), lowBitsLE_mod bytes offset h (by decide)]
      exact Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  | .pair hgt hle =>
    ⟨⟨Bytes.lowBitsLE bytes (offset + 8) (format.bitWidth - 64), Bytes.uint64LE bytes offset⟩, by
      rw [toNat_pair bytes offset hgt hle]
      exact Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  | .wide => Model.ofNatBits (Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8))
  | .limbs _ => Model.WideLimb.ofLimbs format (LimbArray.lowBits
      ⟨Array.ofFn fun i : Fin (Model.WideLimb.limbCount format) =>
        Bytes.uint32LE bytes (offset + 4 * i)⟩ format.bitWidth)

/-- `readCode` reads the word `Bytes.wordFromLE` reads, modulo `2 ^ bitWidth`. -/
theorem toModel_readCode (bytes : ByteArray) (offset : Nat) : (plan : StoragePlan format) →
    (Code.toModel (readCode bytes offset plan)).toNatBits =
      Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) % 2 ^ format.bitWidth
  | .byte h => by
    show (UInt64.toUInt8 _).toNat % 2 ^ format.bitWidth = _
    rw [UInt64.toNat_toUInt8, lowBitsLE_mod bytes offset h (by decide), Nat.mod_mod]
  | .word16 h => (UInt64.toNat_toUInt16 _).trans (lowBitsLE_mod bytes offset h (by decide))
  | .word32 h => (UInt64.toNat_toUInt32 _).trans (lowBitsLE_mod bytes offset h (by decide))
  | .word64 h => (Nat.mod_eq_of_lt (UInt64.toNat_lt _)).symm.trans
      (lowBitsLE_mod bytes offset h (by decide))
  | .pair hgt hle => toNat_pair bytes offset hgt hle
  | .wide => rfl
  | .limbs _ => by
    have hbits := Model.WideLimb.bitWidth_le_limbBits format
    have hv : (LimbArray.lowBits ⟨Array.ofFn fun i : Fin (Model.WideLimb.limbCount format) =>
        Bytes.uint32LE bytes (offset + 4 * i)⟩ format.bitWidth).toNat =
          Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) % 2 ^ format.bitWidth := by
      rw [LimbArray.toNat_lowBits, toNat_limbs,
        Bytes.wordFromLE_mod_two_pow bytes offset (by omega)
          (by omega : (format.bitWidth + 7) / 8 ≤ _)]
    show (Model.WideLimb.ofLimbs format _).val.toNat % 2 ^ format.bitWidth = _
    rw [Model.WideLimb.ofLimbs_val _ (by simp [LimbArray.lowBits, LimbArray.size])
      (hv ▸ Nat.mod_lt _ (Nat.two_pow_pos _)), hv, Nat.mod_mod]

/-- The word of a stored value is that of the model FloatLib's codec of its plan gives. -/
private theorem toNat_toBits_stored (x : ExecFloat (Configured.Family format (Code plan) plan)) :
    (Word.toBits x).toNat = (Code.toModel (plan := plan) x.raw).toNatBits := by
  cases plan <;> rfl

/-- The word of a value read by `readCode`. -/
private theorem toNat_toBits_readCode (bytes : ByteArray) (offset : Nat) :
    (Word.toBits (.ofRaw (readCode bytes offset plan) :
      ExecFloat (Configured.Family format (Code plan) plan))).toNat =
        Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) % 2 ^ format.bitWidth :=
  (toNat_toBits_stored _).trans (toModel_readCode bytes offset plan)

/-- `readCode` reads the word of a value. -/
private theorem ofRaw_readCode (bytes : ByteArray) (offset : Nat) :
    (.ofRaw (readCode bytes offset plan) : ExecFloat (Configured.Family format (Code plan) plan)) =
      Word.ofNatBits (Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8)) :=
  (Word.ofBits_toBits _).symm.trans <| (congrArg Word.ofBits <| BitVec.eq_of_toNat_eq <|
    (toNat_toBits_readCode bytes offset).trans (BitVec.toNat_ofNat ..).symm).trans
      (Word.ofNatBits_eq _).symm

/-- `Word.configured` for a value stored as FloatLib's `Configured.Code` of its plan, with the byte
forms on that storage (`pushCode`, `readCode`). -/
@[inline] instance Word.stored :
    Word (ExecFloat (Configured.Family format (Code plan) plan)) :=
  { Word.configured with
    pushLE out x := pushCode out plan x.raw
    pushLE_eq out x := by rw [toNat_toBits_stored]; exact pushCode_eq out plan x.raw
    readLE bytes offset := .ofRaw (readCode bytes offset plan)
    readLE_eq := by exact ofRaw_readCode
    readLE? bytes offset :=
      if Bytes.fits bytes offset format.bitWidth then some (.ofRaw (readCode bytes offset plan))
      else none
    readLE?_eq bytes offset := by
      change _ = if (Word.toBits (Word.ofNatBits
        (Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8)))).toNat =
          Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8) then some (Word.ofNatBits
            (Bytes.wordFromLE bytes offset ((format.bitWidth + 7) / 8))) else none
      rw [← ofRaw_readCode, toNat_toBits_readCode]
      by_cases h : Bytes.fits bytes offset format.bitWidth = true
      · rw [ite_eq_left h, ite_eq_left (Nat.mod_eq_of_lt (Bytes.fits_iff.1 h))]
      · rw [ite_eq_right h, ite_eq_right fun hw =>
          h (Bytes.fits_iff.2 (hw.symm.trans_lt (Nat.mod_lt _ (Nat.two_pow_pos _))))] }

/-- `Word.stored` at the limb plan, whose storage instance search sees as `Model.WideLimb.Value`. -/
@[inline] instance Word.limbs (h : 128 < format.bitWidth) :
    Word (ExecFloat (Configured.Family format (Model.WideLimb.Value format) (.limbs h))) :=
  Word.stored (plan := .limbs h)

end ConfiguredWord

section

open FloatLib.Floats.Formats.BinaryInterchange

/-- In a format with signed zeros, the word of `Model.copySign a b` is the word of `a` with the
sign bit of `b`. -/
theorem bits_copySign {fmt : FloatFormat}
    (h : fmt.supportsSignedZero = true) (a b : Model fmt) :
    (Model.copySign a b).bits = (a.bits &&& ~~~BitVec.twoPow _ (fmt.bitWidth - 1)) |||
      (b.bits &&& BitVec.twoPow _ (fmt.bitWidth - 1)) := by
  ext i hi
  by_cases hsign : i = fmt.bitWidth - 1
  · subst hsign
    simpa [Model.signBit_eq_msb, BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_eq_getElem hi] using
      Model.signBit_copySign_of_supportsSignedZero a b h
  · have : i < fmt.fracWidth + fmt.expWidth := by unfold FloatFormat.bitWidth at hi hsign; omega
    have field {x y : Model fmt} (hexp : x.expField = y.expField)
        (hfrac : x.fracField = y.fracField) : x.bits[i] = y.bits[i] := by
      by_cases hlow : i < fmt.fracWidth
      · simpa [Model.fracField, FloatFormat.fracMask, FloatFormat.ofWordNat,
          FloatFormat.fracMaskNat, BitVec.getElem_eq_testBit_toNat, hlow, hi] using
          congrArg (·.testBit i) hfrac
      · simpa [Model.expField, FloatFormat.expAllOnes, FloatFormat.ofWordNat,
          FloatFormat.expAllOnesNat, BitVec.getElem_eq_testBit_toNat,
          Nat.add_sub_of_le (Nat.not_lt.1 hlow), show i - fmt.fracWidth < fmt.expWidth by omega,
          show i - fmt.fracWidth < fmt.bitWidth by omega] using
          congrArg (·.testBit (i - fmt.fracWidth)) hexp
    simpa [hsign] using field (Model.expField_copySign a b) (Model.fracField_copySign a b)

/-- A host binary floating-point type: `Word` encodings of the interchange format `format`, with
C's `round`, `floor` and `ceil`. `signBit` and `copysign` default to FloatLib's `Model.signBit` and
`Model.copySign`, and an instance that computes them otherwise proves its version equal. -/
class HostFloat (α : Type) extends Word α where
  /-- The interchange format of the words. -/
  format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat
  /-- A word has the width of the format. -/
  width_eq : width = format.bitWidth
  /-- C's `round`: the nearest integral value, a tie away from zero. -/
  roundAway : α → α
  /-- C's `floor`: the largest integral value not above the argument. -/
  floor : α → α
  /-- C's `ceil`: the smallest integral value not below the argument. -/
  ceil : α → α
  /-- The sign bit of `x`. -/
  signBit (x : α) : Bool := (⟨(toBits x).cast width_eq⟩ : Model format).signBit
  /-- `signBit x` is the sign bit of the FloatLib model of `x`. -/
  signBit_eq : ∀ x, signBit x = (⟨(toBits x).cast width_eq⟩ : Model format).signBit := by
    intros; rfl
  /-- C's `copysign`: the magnitude of `x` with the sign bit of `y`. A NaN result is Lean's
  canonical NaN, `0x7FF8000000000000` in `Float` and `0x7FC00000` in `Float32`, whatever the sign
  of `y`. Lean 4.37.0's bit conversions in `object.cpp` (`lean_float_of_bits` and the rest) map
  every NaN to that quiet NaN, and so drop the sign that C23's `copysign` takes from `y`
  (7.12.11.1 of the draft WG14 N3096). -/
  copysign (x y : α) : α := ofBits ((Model.copySign (⟨(toBits x).cast width_eq⟩ : Model format)
    ⟨(toBits y).cast width_eq⟩).bits.cast width_eq.symm)
  /-- `copysign x y` is FloatLib's `Model.copySign` of the models of `x` and `y`. -/
  copysign_eq : ∀ x y, copysign x y = ofBits ((Model.copySign
    (⟨(toBits x).cast width_eq⟩ : Model format) ⟨(toBits y).cast width_eq⟩).bits.cast
      width_eq.symm) := by intros; rfl

/-- `Float` is binary64, with the C library's `round`, `floor` and `ceil`, and `signBit` and
`copysign` by masks of the `UInt64` word. -/
@[inline] instance : HostFloat Float where
  toWord := inferInstance
  format := .binary64
  width_eq := rfl
  roundAway := Float.round
  floor := Float.floor
  ceil := Float.ceil
  signBit x := x.toBits &&& 0x8000000000000000 != 0
  signBit_eq _ := rfl
  copysign x y :=
    Float.ofBits ((x.toBits &&& 0x7FFFFFFFFFFFFFFF) ||| (y.toBits &&& 0x8000000000000000))
  copysign_eq _ _ := by rw [bits_copySign rfl]; rfl

/-- `Float32` is binary32, with the C library's `roundf`, `floorf` and `ceilf`, and `signBit` and
`copysign` by masks of the `UInt32` word. -/
@[inline] instance : HostFloat Float32 where
  toWord := inferInstance
  format := .binary32
  width_eq := rfl
  roundAway := Float32.round
  floor := Float32.floor
  ceil := Float32.ceil
  signBit x := x.toBits &&& 0x80000000 != 0
  signBit_eq _ := rfl
  copysign x y := Float32.ofBits ((x.toBits &&& 0x7FFFFFFF) ||| (y.toBits &&& 0x80000000))
  copysign_eq _ _ := by rw [bits_copySign rfl]; rfl

end

namespace HostFloat

open FloatLib.Floats.Formats.BinaryInterchange

variable {α : Type} [HostFloat α]

/-- The FloatLib model of a host value: its word read in the format `HostFloat.format α`. -/
@[inline] def toModel (x : α) : Model (HostFloat.format α) :=
  ⟨(Word.toBits x).cast (HostFloat.width_eq (α := α))⟩

/-- The host value of a FloatLib model word. -/
@[inline] def ofModel (m : Model (HostFloat.format α)) : α :=
  Word.ofBits (m.bits.cast (HostFloat.width_eq (α := α)).symm)

/-- `+∞` in the host format. -/
@[inline] def posInf : α := ofModel (Model.posInf _)

/-- `-∞` in the host format. -/
@[inline] def negInf : α := ofModel (Model.negInf _)

end HostFloat

/-- Coefficients in `n` commuting square-zero variables, with a chosen scalar carrier. -/
inductive Coefficients (α : Type) : Nat → Type where
  /-- A tree in no variables, one scalar. -/
  | scalar : α → Coefficients α 0
  /-- `dual x dx` is `x + dx ε` for one more square-zero variable `ε`. -/
  | dual {n : Nat} :
      Coefficients α n → Coefficients α n → Coefficients α (n + 1)
  deriving BEq, ReflBEq, LawfulBEq

/-- Coefficient trees with `Rat` leaves by default, as exact replay uses them. Enclosure replay
chooses another leaf carrier. -/
abbrev CoefficientTree (n : Nat) (α : Type := Rat) := Coefficients α n

namespace CoefficientTree

/-- Constant coefficient, obtained by setting all square-zero variables to zero. -/
def primal {α : Type} : {n : Nat} → CoefficientTree n α → α
  | _, .scalar x => x
  | _, .dual x _ => primal x

/-- Add corresponding coefficients using the chosen leaf arithmetic. -/
def add {α : Type} [Add α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x + y)
  | _, .dual x dx, .dual y dy => .dual (add x y) (add dx dy)

/-- Subtract corresponding coefficients using the chosen leaf arithmetic. -/
def sub {α : Type} [Sub α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x - y)
  | _, .dual x dx, .dual y dy => .dual (sub x y) (sub dx dy)

/-- Multiply coefficient trees using the product rule at each square-zero extension. -/
def mul {α : Type} [Add α] [Mul α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x * y)
  | _, .dual x dx, .dual y dy => .dual (mul x y) (add (mul dx y) (mul x dy))

/-- Divide coefficient trees by the quotient rule. Rational callers check the primal denominator
first, and partial enclosure arithmetic propagates a failed or zero-crossing divisor at each leaf.
-/
def div {α : Type} [Add α] [Sub α] [Mul α] [Div α] : {n : Nat} →
    CoefficientTree n α → CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x / y)
  | _, .dual x dx, .dual y dy =>
      let q := div x y
      .dual q (div (sub dx (mul q dy)) y)

/-- Change the leaf representation without changing the differentiation directions. -/
def map {α β : Type} (f : α → β) : {n : Nat} →
    CoefficientTree n α → CoefficientTree n β
  | _, .scalar x => .scalar (f x)
  | _, .dual x dx => .dual (map f x) (map f dx)

/-- Convert every coefficient, propagating a failed conversion. -/
def mapM {α β : Type} {m : Type → Type} [Monad m] (f : α → m β) : {n : Nat} →
    CoefficientTree n α → m (CoefficientTree n β)
  | _, .scalar x => return .scalar (← f x)
  | _, .dual x dx => return .dual (← mapM f x) (← mapM f dx)

/-- A constant has zero coefficients in every differentiation direction. -/
def ofScalar {α : Type} [Zero α] : (n : Nat) → α → CoefficientTree n α
  | 0, x => .scalar x
  | n + 1, x => .dual (ofScalar n x) (ofScalar n 0)

/-- Lift a scalar exponential through the coefficient product rule, with derivative
`exp x * dx`. -/
def exp {α : Type} [Add α] [Mul α] (evaluate : α → α) : {n : Nat} →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x => .scalar (evaluate x)
  | _, .dual x dx =>
      let value := exp evaluate x
      .dual value (mul value dx)

/-- The least depth `k` at which the tree is nonzero once every variable after the `k`-th is set
to zero, or `none` for the zero tree. -/
def nonzeroDepth? {α : Type} [Zero α] [BEq α] : {n : Nat} → CoefficientTree n α → Option Nat
  | _, .scalar x => if x == 0 then none else some 0
  | n + 1, .dual x dx => (nonzeroDepth? x).or ((nonzeroDepth? dx).map fun _ => n + 1)

/-- The primal coefficient of a sum. -/
theorem primal_add {α : Type} [Add α] {n : Nat} (left right : CoefficientTree n α) :
    primal (add left right) = primal left + primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a difference. -/
theorem primal_sub {α : Type} [Sub α] {n : Nat} (left right : CoefficientTree n α) :
    primal (sub left right) = primal left - primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a product. -/
theorem primal_mul {α : Type} [Add α] [Mul α] {n : Nat}
    (left right : CoefficientTree n α) :
    primal (mul left right) = primal left * primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a quotient. -/
theorem primal_div {α : Type} [Add α] [Sub α] [Mul α] [Div α] {n : Nat}
    (left right : CoefficientTree n α) :
    primal (div left right) = primal left / primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- Mapping the leaf values commutes with taking the primal coefficient. -/
theorem primal_map {α β : Type} (function : α → β) {n : Nat}
    (coefficients : CoefficientTree n α) :
    primal (map function coefficients) = function (primal coefficients) := by
  induction n with
  | zero => cases coefficients; rfl
  | succ n ih =>
      cases coefficients with | dual coefficients direction => exact ih coefficients

/-- Adding the zero tree keeps a tree, at every depth. -/
theorem add_ofScalar_zero : ∀ {n : Nat} (coefficients : CoefficientTree n),
    add coefficients (ofScalar n 0) = coefficients
  | _, .scalar x => by simp [add, ofScalar]
  | _, .dual x dx => by simp only [ofScalar, add, add_ofScalar_zero]

/-- **A term whose factor is exactly zero contributes exactly zero**: a product with the zero tree
on either side is the zero tree, at every depth, derivative coefficients included. -/
theorem mul_ofScalar_zero : ∀ {n : Nat} (coefficients : CoefficientTree n),
    mul coefficients (ofScalar n 0) = ofScalar n 0 ∧ mul (ofScalar n 0) coefficients = ofScalar n 0
  | _, .scalar x => by simp [mul, ofScalar]
  | _, .dual x dx => by
      simp only [ofScalar, mul, (mul_ofScalar_zero x).1, (mul_ofScalar_zero x).2,
        (mul_ofScalar_zero dx).1, (mul_ofScalar_zero dx).2, add_ofScalar_zero, and_self]

/-- The tree in `n` variables whose coefficient at the monomial of the variables of the set bits of
`j` is `f j`, bit `i` for variable `i + 1`: the last variable is the high bit. -/
def ofFn {α : Type} : (n : Nat) → (Fin (2 ^ n) → α) → CoefficientTree n α
  | 0, f => .scalar (f 0)
  | n + 1, f =>
      .dual (ofFn n fun j => f ⟨j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩)
        (ofFn n fun j => f ⟨2 ^ n + j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩)

/-- The coefficient of the product of all the variables. -/
def top {α : Type} : {n : Nat} → CoefficientTree n α → α
  | _, .scalar x => x
  | _, .dual _ dx => top dx

/-- The coefficient of the product of all `k` variables in `a b / c`, where entry `3 j + v` of `x`
is the coefficient at monomial `j` (`ofFn`) of `a`, `b` and `c` for `v = 0, 1, 2`: the mixed
derivative of `a b / c` along `k` directions. At `k = 0` the inputs are `a, b, c` and the value
is `a b / c`; the inputs at `k + 1` are those at `k` followed by their tangents along the new
direction, so `x` at `k = 1` is `a, b, c, da, db, dc`. -/
def mulDivTop {β : Type} [Add β] [Sub β] [Mul β] [Div β] (k : Nat) (x : Fin (3 * 2 ^ k) → β) :
    β :=
  let tree (v : Nat) (hv : v < 3) : CoefficientTree k β :=
    ofFn k fun j => x ⟨3 * j + v, by have := j.isLt; omega⟩
  top (div (mul (tree 0 (by decide)) (tree 1 (by decide))) (tree 2 (by decide)))

end CoefficientTree

/-- An exact value as a coefficient tree with `Rat` leaves. `defined` is `false` once a divisor's
primal is zero, and `tree` is then not the value. -/
structure Exact (n : Nat) where
  /-- The tree. -/
  tree : CoefficientTree n
  /-- Whether every divisor has a nonzero primal. -/
  defined : Bool

instance {n : Nat} : Add (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.add x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Sub (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.sub x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Mul (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.mul x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Div (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.div x.tree y.tree, x.defined && y.defined && y.tree.primal != 0⟩⟩

/-- The rational constant `q`, with zero coefficients in every differentiation direction. -/
def Exact.ofRat {n : Nat} (q : Rat) : Exact n := ⟨CoefficientTree.ofScalar n q, true⟩

/--
Checked arithmetic for one complete quotient, together with conversion to and from finite
coefficient trees.

Each operation returns its value and range flags, a natural number read as bits, that record a
nonfinite or subnormal result, including a nonzero product or quotient rounded to zero. Zero means
no range loss. The flags of a carrier of depth `d` use bits `0` to `d`: scalar carriers set bit
`0`, and `Dual α` keeps the flags of its primal arithmetic at `α` and sets bit `d`, its own depth,
where the arithmetic of its tangent loses range. Unsupported carriers use the ordinary operations
and supply no conversion. A computation that repairs its value other than through `recover` passes
`merge` the conditions that triggered the repair as flags of the same kind, with bit `k` set where
the computation at depth `k` meets the condition.
-/
class QuotientArithmetic (α : Type) where
  /-- Whether the carrier supplies checked operations and a conversion. -/
  supported : Bool := false
  /-- The depth of the coefficient trees that `encode` and `decode` convert. -/
  depth : Nat := 0
  /-- Addition with its range flags. -/
  addWithFlags : α → α → α × Nat
  /-- Subtraction with its range flags. -/
  subWithFlags : α → α → α × Nat
  /-- Multiplication with its range flags. -/
  mulWithFlags : α → α → α × Nat
  /-- Division with its range flags. -/
  divWithFlags : α → α → α × Nat
  /-- The finite coefficient tree of a value, if it has one. -/
  encode : α → Option (CoefficientTree depth) := fun _ => none
  /-- The value of a finite coefficient tree, if it has one. -/
  decode : CoefficientTree depth → Option α := fun _ => none
  /-- Copy the scalar primal's native sign of zero after replaying derivative coefficients. -/
  copyPrimal : α → α → α := fun _ y => y
  /-- `merge flags ordinary repaired` is the value of a computation whose ordinary value `ordinary`
  met the conditions `flags` and was repaired to `repaired`: `repaired` at scalar carriers, and at
  `Dual α` the tangent of `repaired` with the primal of `ordinary` where the flags at the depths of
  `α` (bits `0` to its depth) are zero, and their `merge` at `α` otherwise. A condition that only
  the tangent arithmetic meets leaves the primal of `ordinary`. -/
  merge : Nat → α → α → α := fun _ _ repaired => repaired
  /-- `recover flags inputs exact ordinary` is the value of a computation of `exact` at `inputs`
  whose ordinary value `ordinary` raised the range flags `flags`: `ordinary` where `flags` is zero,
  and otherwise the value of `exact` over the coefficient trees of the inputs (`Exact`) rounded
  once. It is `ordinary` where an input has no finite tree, a divisor is exactly zero or the value
  does not decode, and where the exact value and `ordinary` are zero `copyPrimal` gives it the sign
  of `ordinary`. `Dual α` recovers its primal at `α`, from the primals and the flags of its primal
  arithmetic, so its primal is the same computation's at `α` and a flag that only the tangent
  arithmetic raises leaves it unchanged. -/
  recover : {n : Nat} → Nat → (Fin n → α) → ({d : Nat} → (Fin n → Exact d) → Exact d) → α →
      α :=
    fun flags inputs exact ordinary =>
      if flags == 0 then ordinary
      -- Encoding every input first leaves `exact` plain tree arithmetic, which the roundoff
      -- analysis reads.
      else if h : ∀ i, (encode (inputs i)).isSome then
        let value := exact fun i => (⟨(encode (inputs i)).get (h i), true⟩ : Exact depth)
        if !value.defined then ordinary
        else
          match decode value.tree with
          | none => ordinary
          | some recovered =>
              -- Rational zero has no sign, so a zero ordinary value supplies it.
              if value.tree.primal == 0 && (encode ordinary).any (·.primal == 0) then
                copyPrimal ordinary recovered
              else recovered
      else ordinary

/-- The ordinary operations with no flags and no conversion, for unsupported carriers. -/
instance (priority := low) QuotientArithmetic.unsupported {α : Type} [Add α] [Sub α] [Mul α]
    [Div α] : QuotientArithmetic α where
  addWithFlags x y := (x + y, 0)
  subWithFlags x y := (x - y, 0)
  mulWithFlags x y := (x * y, 0)
  divWithFlags x y := (x / y, 0)

/-- A value with the range flags of the checked operations that formed it, combined by bitwise
OR. Its arithmetic is `QuotientArithmetic`'s checked arithmetic. -/
structure Flagged (α : Type) where
  /-- The value. -/
  value : α
  /-- The flags of every operation that formed it. -/
  flags : Nat := 0

instance {α : Type} [ops : QuotientArithmetic α] : Add (Flagged α) where
  add x y := let (v, f) := ops.addWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Sub (Flagged α) where
  sub x y := let (v, f) := ops.subWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Mul (Flagged α) where
  mul x y := let (v, f) := ops.mulWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Div (Flagged α) where
  div x y := let (v, f) := ops.divWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

/-- The rational expression `f` at the inputs `x`, in checked arithmetic (`Flagged`). Where a step
raises a range flag, `f` is evaluated exactly over the finite coefficient trees of the inputs
(`Exact`) and its value is rounded once; where an input has no finite tree, a divisor is exactly
zero or the exact value does not decode, the checked value is kept. The recovery is
`QuotientArithmetic.recover`, so at `Dual α` the primal is `rational f` at the primals and only the
tangent comes from the exact value: a flag that only the tangent arithmetic raises, as the square
of a divisor that overflows, leaves the primal of the ordinary computation. A carrier without
checked arithmetic returns `ordinary ()`, which the caller defines as `f` in some other form. -/
def QuotientArithmetic.rational {α : Type} [ops : QuotientArithmetic α] {n : Nat}
    (f : {β : Type} → [Add β] → [Sub β] → [Mul β] → [Div β] → (Fin n → β) → β)
    (x : Fin n → α) (ordinary : Unit → α) : α :=
  if !ops.supported then ordinary ()
  else
    let checked := f fun i => (⟨x i, 0⟩ : Flagged α)
    if checked.flags == 0 then checked.value
    else ops.recover checked.flags x (fun inputs => f inputs) checked.value

/-- Native constants, selected by the scalar type. -/
class NativeFormat (α : Type) where
  /-- The native zero. -/
  zero : α
  /-- The smallest positive normal value. -/
  minNormal : α
  /-- The negation of `minNormal`. -/
  negMinNormal : α

-- Initialize the native constants once, outside all checked operations.
/-- The binary64 constants, from their bits. -/
@[noinline] instance : NativeFormat Float where
  zero := Word.ofBits 0
  minNormal := Word.ofBits 0x0010000000000000
  negMinNormal := Word.ofBits 0x8010000000000000

/-- The binary32 constants, from their bits. -/
@[noinline] instance : NativeFormat Float32 where
  zero := Word.ofBits 0
  minNormal := Word.ofBits 0x00800000
  negMinNormal := Word.ofBits 0x80800000

/-- The rational `value` rounded once to the host format, to nearest with ties to even, when
`NatCast`, `Neg` and `Div` are the format's IEEE 754 conversion, negation and division. -/
def HostFloat.ofRat {α : Type} [HostFloat α] [NatCast α] [Neg α] [Div α]
    (value : Rat) : α :=
  -- A numerator and denominator of magnitude at most `2^p`, for the precision `p`, are exact, so
  -- their native quotient rounds the value once. Larger ones could round twice or overflow to
  -- `∞ / ∞`, so FloatLib rounds the exact rational instead.
  let bound := 2 ^ ((HostFloat.format α).fracWidth + 1)
  if value.num.natAbs ≤ bound && value.den ≤ bound then
    let quotient := (value.num.natAbs : α) / (value.den : α)
    if value.num < 0 then -quotient else quotient
  else
    HostFloat.ofModel
      (FloatLib.Floats.Formats.BinaryInterchange.Model.ofRat (HostFloat.format α) value)

namespace NativeFormat

variable {α : Type} [NativeFormat α] [BEq α] [LT α] [DecidableLT α] [Sub α]

/-- One when `x == NativeFormat.zero`, and zero otherwise. -/
@[inline] def zeroFlag (x : α) : Nat := (x == NativeFormat.zero).toNat

-- `x - x` is zero for finite `x` and NaN otherwise, and comparing that difference with itself
-- detects NaN without a floating zero constant.
/-- One when `x` is not finite, and zero otherwise. -/
@[inline] def nonfiniteFlag (x : α) : Nat :=
  let difference := x - x
  (difference == difference).toNat ^^^ 1

-- Only predicates cross this boundary, and value-producing arithmetic stays inline.
-- The open interval (-minNormal, minNormal) holds only finite values, and excluding zero from it
-- leaves the subnormals, so its branch needs a zero check. Outside it, only nonfiniteness can
-- raise a flag.
/-- The range flags of a native sum or difference `z`: one when `z` is subnormal (nonzero by
`zero` and strictly between `negMinNormal` and `minNormal`) or not finite, and zero otherwise. -/
@[noinline, specialize] def addSubFlags (zero : α → Nat) (z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    zero z ^^^ 1
  else nonfiniteFlag z

/-- Range flags for the native product `z = x * y`, with native zero equality. Inside the open
subnormal interval, which includes zero, the flag is raised when both inputs are nonzero, so a
product rounded to zero is caught. `z` must be the actual product of `x` and `y`. -/
@[noinline, specialize] def productFlags (zero : α → Nat) (x y z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    (zero x ^^^ 1) &&& (zero y ^^^ 1)
  else nonfiniteFlag z

/-- Range flags for the actual native quotient `z = x / y`, using native zero equality.
A zero denominator already makes the result nonfinite. A zero or subnormal result with a
nonzero numerator requires replay. This formula assumes `z` is the actual division result. -/
@[noinline, specialize] def quotientFlags (zero : α → Nat) (x z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    zero x ^^^ 1
  else nonfiniteFlag z

/-- The native sum `x + y` with its range flags. -/
@[inline] def addWithFlags [Add α] (x y : α) : α × Nat :=
  let z := x + y
  (z, addSubFlags zeroFlag z)

/-- The native difference `x - y` with its range flags. -/
@[inline] def subWithFlags (x y : α) : α × Nat :=
  let z := x - y
  (z, addSubFlags zeroFlag z)

/-- The native product `x * y` with its `productFlags`. -/
@[inline] def mulWithFlags [Mul α] (x y : α) : α × Nat :=
  let z := x * y
  (z, productFlags zeroFlag x y z)

/-- The native quotient `x / y` with its `quotientFlags`. -/
@[inline] def divWithFlags [Div α] (x y : α) : α × Nat :=
  let z := x / y
  (z, quotientFlags zeroFlag x z)

/-- A checked product whose value is its operand `x`, by a factor `y` that is not the native zero,
such as `x * 1` in a binary format, has `x`'s own range flags (`addSubFlags`: `x` subnormal or not
finite), so its range check needs no product: a backend that knows a factor is one tests the
operand alone and makes the same decision. -/
theorem mulWithFlags_of_mul_eq [Mul α] {x y : α} (hxy : x * y = x) (hy : zeroFlag y = 0) :
    mulWithFlags x y = (x, addSubFlags zeroFlag x) := by
  have hbit : (zeroFlag x ^^^ 1) &&& (0 ^^^ 1) = zeroFlag x ^^^ 1 := by
    unfold zeroFlag
    cases x == NativeFormat.zero <;> rfl
  simp only [mulWithFlags, productFlags, addSubFlags, hxy, hy, hbit]

/-- The premises of `mulWithFlags_of_mul_eq` hold in binary64 at the operand `0.5` and the factor
one, both decided on the words: `0.5 * 1` has the word of `0.5`, and one is not the native zero. -/
theorem mulWithFlags_half_one :
    mulWithFlags (0.5 : Float) 1 = (0.5, addSubFlags zeroFlag (0.5 : Float)) :=
  mulWithFlags_of_mul_eq
    (by
      have h : Word.toBits ((0.5 : Float) * 1) = Word.toBits (0.5 : Float) := by decide
      rw [← Word.ofBits_toBits ((0.5 : Float) * 1), h, Word.ofBits_toBits])
    (by decide)

end NativeFormat

/-- Checked native arithmetic, encoding a finite value as its exact rational. -/
@[inline] instance QuotientArithmetic.native {α : Type} [NativeFormat α] [HostFloat α] [BEq α]
    [LT α] [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α] :
    QuotientArithmetic α where
  supported := true
  addWithFlags x y := NativeFormat.addWithFlags x y
  subWithFlags x y := NativeFormat.subWithFlags x y
  mulWithFlags x y := NativeFormat.mulWithFlags x y
  divWithFlags x y := NativeFormat.divWithFlags x y
  encode x := (FloatLib.Floats.Formats.BinaryInterchange.Model.toRat?
    (HostFloat.toModel x)).map Coefficients.scalar
  decode | .scalar x => some (HostFloat.ofRat x)
  copyPrimal x _ := x

section Configured

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats (ExecFloat)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/--
The range flags of a configured result `value`: one when `value` is not finite or is subnormal,
and zero otherwise. These are the conditions the native flags test, so a configured and a native
computation in the same binary format raise flags at the same results.

IEEE status is not read. An invalid operation, a division by zero and an overflow give a value that
is not finite. An exact subnormal result raises no underflow but is flagged, because later products
and quotients can lose its coefficients. A result rounded up to the least normal magnitude raises
underflow but is normal, with an error of at most half a unit in its last place, and is not
flagged. In binary32, `2^-70 * 2^-70` is the exact subnormal `2^-140`: IEEE raises no flag there,
and this flag is set.
-/
def QuotientArithmetic.configuredFlags (value : Value) : Nat :=
  (!ExecFloat.Binary.isFinite value || ExecFloat.Binary.isSubnormal value).toNat

/--
Configured values with IEEE exceptional encoding use FloatLib's nearest-even operations and
exact finite decoder, including custom exponent biases.
Each operation rounds on the descriptor model and repacks the result through the codec,
independently of the selected arithmetic backend. A product also flags a result that is zero while
no factor is, and a quotient one that is zero while the dividend is not.

The complete derivative tree is replayed by the recursive `Dual` instance. Every coefficient is
rounded independently to the original descriptor and storage plan, including formats wider than
binary64. Finite-only encodings are not enabled: their saturation policy would require a separate
derivative contract. True coefficients outside the IEEE range may still round to zero or infinity.
-/
instance QuotientArithmetic.configured : QuotientArithmetic Value where
  supported := format.encoding == .ieee
  addWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.add (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    (z, configuredFlags z)
  subWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.sub (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    (z, configuredFlags z)
  mulWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.mul (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    let lostZero := ExecFloat.Binary.isZero z && !ExecFloat.Binary.isZero x &&
      !ExecFloat.Binary.isZero y
    (z, configuredFlags z ||| lostZero.toNat)
  divWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.div (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    let lostZero := ExecFloat.Binary.isZero z && !ExecFloat.Binary.isZero x
    (z, configuredFlags z ||| lostZero.toNat)
  encode x := (ExecFloat.Binary.toRat? x).map Coefficients.scalar
  decode
    | .scalar x => some <| ExecFloat.Binary.ofModel <| Model.ofRat format x
  copyPrimal x _ := x

end Configured

end TorchLean.Numeric

namespace TorchLean

section OfNat

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

native_width_pair
  /-- `Float32.ofNat` by the machine's conversion of a 64-bit integer for a number below `2^62`.
  Core converts so only below `2^23` and evaluates its model of the format from there on. -/
  Numeric.HostFloat.ofNatFloat32 and
  /-- `Float.ofNat` by the machine's conversion of a 64-bit integer for a number below `2^62`.
  Core converts so only below `2^53` and evaluates its model of the format from there on. -/
  Numeric.HostFloat.ofNatFloat where
def nativeLaw (n : Nat) : NativeFloat :=
  if n < 0x4000000000000000 then n.toUInt64.toNativeFloat else NativeFloat.ofNat n

native_width_pair
  /-- Compiled code computes `Float32.ofNat` as `ofNatFloat32`: both round the number once. -/
  Numeric.HostFloat.ofNat_eq_ofNatFloat32 and
  /-- Compiled code computes `Float.ofNat` as `ofNatFloat`: both round the number once. -/
  Numeric.HostFloat.ofNat_eq_ofNatFloat where
@[csimp] theorem nativeLaw : @NativeFloat.ofNat = @Numeric.HostFloat.ofNatNativeFloat := by
  funext n
  rw [Numeric.HostFloat.ofNatNativeFloat]
  split
  · next h =>
    have hn : n.toUInt64.toNat = n := by
      simp only [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : n < 2 ^ 64)]
    have hmodel : ExecFloat.Binary.toModel
        (ExecFloat.Binary.ofNativeFloat (NativeFloat.ofNat n) : ConfiguredBinary) =
          ExecFloat.Binary.toModel
            (ExecFloat.Binary.ofNativeFloat n.toUInt64.toNativeFloat : ConfiguredBinary) := by
      rw [ExecFloat.Binary.toModel_ofNativeFloat_ofUInt64, hn,
        ExecFloat.Binary.ofNativeFloat_ofNat]
      exact ExecFloat.Binary.toModel_ofRat _ .nearest
    simpa using congrArg ExecFloat.Binary.toNativeFloat (Configured.Family.toModel_injective hmodel)
  · rfl

end OfNat

/-- Round a natural once to binary64. -/
instance instNatCastFloat : NatCast Float where
  natCast := Float.ofNat

/-- Round a natural once to binary32. -/
instance instNatCastFloat32 : NatCast Float32 where
  natCast := Float32.ofNat

/-- Round a rational once to binary64. -/
instance instRatCastFloat : RatCast Float where
  ratCast value := Numeric.HostFloat.ofRat value

/-- Round a rational once to binary32, without an intermediate binary64 rounding. For
`1 + 2^-24 + 2^-60` that gives `1 + 2^-23`, where a binary64 step would stop at the tie
`1 + 2^-24`, which then rounds to even, `1`. -/
instance instRatCastFloat32 : RatCast Float32 where
  ratCast value := Numeric.HostFloat.ofRat value

section Unit

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- The number of 32-bit draws, `2^32`, built once: as a literal, compiled code would form it for
every draw. -/
@[noinline] def Numeric.HostFloat.drawCount : Nat := 2 ^ 32

/-- The unit of a 32-bit draw `d` in a native format: `d` divided by `2^32`, which is the fraction
`d / 2^32` rounded once for every `d < 2^32` (`unitDraw_float32`, `unitDraw_float`). -/
@[inline] def Numeric.HostFloat.unitDraw {α : Type} [NatCast α] [Div α] (d : Nat) : α :=
  (d : α) / (Numeric.HostFloat.drawCount : α)

/-- Rounding a natural number divided by a power of two is dividing the rounded number, as long as
the quotient `1 / 2^k` is a normal number of the format. -/
private theorem Numeric.roundAt_natCast_div_two_pow (fmt : FloatFormat) {a k : Nat}
    (hk : (k : ℤ) + fmt.minSubnormalExponent + fmt.fracWidth ≤ 0) :
    Model.roundAt fmt ((a : ℝ) / 2 ^ k) = Model.roundAt fmt a / 2 ^ k := by
  have ht : max ((a.log2 : ℤ) + 0 - fmt.fracWidth) fmt.minSubnormalExponent =
      (a.log2 : ℤ) - fmt.fracWidth := by omega
  have ht' : max ((a.log2 : ℤ) + -(k : ℤ) - fmt.fracWidth) fmt.minSubnormalExponent =
      (a.log2 : ℤ) - fmt.fracWidth - k := by omega
  have h := Formats.Block.Rounding.roundAt_natCast_mul_zpow fmt a 0 ht rfl
  have h' := Formats.Block.Rounding.roundAt_natCast_mul_zpow fmt a (-(k : ℤ)) ht' rfl
  have hr : Model.roundMantissaAtExponentEven a (-(k : ℤ)) ((a.log2 : ℤ) - fmt.fracWidth - k) =
      Model.roundMantissaAtExponentEven a 0 ((a.log2 : ℤ) - fmt.fracWidth) := by
    unfold Model.roundMantissaAtExponentEven
    rw [show ((a.log2 : ℤ) - fmt.fracWidth - k) - -(k : ℤ) = (a.log2 : ℤ) - fmt.fracWidth - 0 by
        ring,
      show -(k : ℤ) - ((a.log2 : ℤ) - fmt.fracWidth - k) = 0 - ((a.log2 : ℤ) - fmt.fracWidth) by
        ring]
    simp only [show (-(k : ℤ) ≤ (a.log2 : ℤ) - fmt.fracWidth - k) ↔
      (0 ≤ (a.log2 : ℤ) - fmt.fracWidth) by omega]
  rw [zpow_zero, mul_one] at h
  rw [zpow_neg, zpow_natCast, ← div_eq_mul_inv, hr, zpow_sub₀ two_ne_zero, zpow_natCast] at h'
  rw [h, h', mul_div_assoc]

/-- The quotient of the roundings of a natural number `a` and of `2^k` is `a / 2^k` rounded once,
when the format holds them and `1 / 2^k` is a normal number: the divisor is exact, and the
division only moves the exponent of the rounded numerator. -/
private theorem Numeric.div_ofRat_two_pow (fmt : FloatFormat) (hfmt : fmt.isIEEE = true)
    {a k n : Nat} (hpos : 0 < a) (ha : a ≤ 2 ^ n) (hkn : k ≤ n)
    (hk : (k : ℤ) + fmt.minSubnormalExponent + fmt.fracWidth ≤ 0)
    (hn : (2 : ℝ) ^ n ≤ Model.toReal (Model.posMaxFinite fmt)) :
    Model.div (Model.ofRat fmt (a : ℚ)) (Model.ofRat fmt ((2 ^ k : ℕ) : ℚ)) =
      Model.ofRat fmt ((a : ℚ) / ((2 ^ k : ℕ) : ℚ)) := by
  have hround (q : ℚ) (hq : |(q : ℝ)| ≤ 2 ^ n) : Model.isFinite (Model.ofRat fmt q) = true ∧
      Model.toReal (Model.ofRat fmt q) = Model.roundAt fmt q := by
    have hfin := Model.isFinite_ofRat q hfmt (hq.trans hn)
    exact ⟨hfin, Model.toReal_ofRat_eq_roundAt _ hfmt hfin⟩
  have hpow : ∀ b : ℕ, b ≤ 2 ^ n → |((b : ℚ) : ℝ)| ≤ 2 ^ n := fun b hb => by
    rw [Rat.cast_natCast, Nat.abs_cast]
    exact_mod_cast hb
  have h2k : (2 : ℝ) ^ k ≤ 2 ^ n := pow_le_pow_right₀ one_le_two hkn
  obtain ⟨hxfin, hx⟩ := hround a (hpow a ha)
  obtain ⟨hyfin, hy⟩ := hround (2 ^ k : ℕ) (hpow _ (Nat.pow_le_pow_right two_pos hkn))
  have hq : |(((a : ℚ) / ((2 ^ k : ℕ) : ℚ) : ℚ) : ℝ)| ≤ 2 ^ n := by
    push_cast
    rw [abs_of_nonneg (by positivity)]
    exact (div_le_self (by positivity) (one_le_pow₀ one_le_two)).trans (by exact_mod_cast ha)
  obtain ⟨hqfin, hqr⟩ := hround _ hq
  have hone := Numeric.roundAt_natCast_div_two_pow fmt (a := 2 ^ k) hk
  have hy' : Model.toReal (Model.ofRat fmt ((2 ^ k : ℕ) : ℚ)) = 2 ^ k := by
    rw [hy, Rat.cast_natCast, Nat.cast_pow, Nat.cast_ofNat]
    rw [Nat.cast_pow, Nat.cast_ofNat, div_self (by positivity), Model.roundAt_one] at hone
    exact ((eq_div_iff (by positivity)).mp hone).symm.trans (one_mul _)
  have hqr' : Model.toReal (Model.ofRat fmt ((a : ℚ) / ((2 ^ k : ℕ) : ℚ))) =
      Model.toReal (Model.ofRat fmt (a : ℚ)) / 2 ^ k := by
    rw [hqr, hx, Rat.cast_natCast, ← Numeric.roundAt_natCast_div_two_pow fmt hk]
    push_cast
    rfl
  have hy0 : Model.isZero (Model.ofRat fmt ((2 ^ k : ℕ) : ℚ)) = false := by
    rw [← Bool.not_eq_true, Model.isZero_eq_true_iff_toReal_eq_zero _ hyfin, hy']
    positivity
  have hdivfin := Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hfmt hxfin hyfin hy0 (by
    rw [hy', ← hqr']
    exact Model.abs_toReal_le_posMaxFinite_of_isFinite _ hqfin)
  have hdiv := Model.toReal_div_eq_roundAt _ _ hfmt hyfin hdivfin
  rw [hy', ← hqr', Model.roundAt_toReal_eq _ hqfin] at hdiv
  refine Model.eq_of_toReal_eq_of_nonzero hdiv ?_
  rw [hdiv, hqr', hx, Rat.cast_natCast]
  have h1 := Model.roundAt_mono fmt (Nat.one_le_cast (α := ℝ).mpr hpos)
  rw [Model.roundAt_one] at h1
  positivity

native_width_pair
  /-- The binary32 unit of a draw `d < 2^32` is the rational cast of the fraction `d / 2^32`,
  rounded once: the draw is rounded once, `2^32` is exact, and dividing by it only moves the
  exponent. The cast divides the fraction in lowest terms, whose denominator is a power of two
  again, or rounds it on the model. -/
  Numeric.HostFloat.unitDraw_float32 and
  /-- The binary64 unit of a draw `d < 2^32` is the rational cast of the fraction `d / 2^32`,
  rounded once, as `unitDraw_float32` states for binary32. -/
  Numeric.HostFloat.unitDraw_float where
theorem nativeLaw {d : ℕ} (hd : d < 2 ^ 32) :
    Numeric.HostFloat.unitDraw d =
      (Rat.cast ((d : ℚ) / ((2 ^ 32 : ℕ) : ℚ)) : NativeFloat) := by
  have hfmt : FloatFormat.nativeFormat.isIEEE = true := by decide
  have hlarge : (2 : ℝ) ^ 32 ≤ Model.toReal (Model.posMaxFinite .nativeFormat) := by
    rw [Model.toReal_posMaxFinite_ieee _ hfmt, show ∀ e, Model.bpow e = (2 : ℝ) ^ e from fun e => by
      simp [Model.bpow, Formats.Flocq.bpow, FloatLib.Numerics.binaryRadix,
        FloatLib.Numerics.Radix.toReal]]
    calc (2 : ℝ) ^ 32 = ((1 : ℕ) : ℝ) * 2 ^ (32 : ℤ) := by norm_num
      _ ≤ _ := mul_le_mul (Nat.cast_le.mpr (by decide))
        (zpow_le_zpow_right₀ one_le_two (by decide)) (by positivity) (by positivity)
  let toModel (x : NativeFloat) : Model .nativeFormat :=
    ExecFloat.Binary.toModel (ExecFloat.Binary.ofNativeFloat x : ConfiguredBinary)
  have hinj : Function.Injective toModel := fun x y h => by
    simpa using congrArg ExecFloat.Binary.toNativeFloat (Configured.Family.toModel_injective h)
  have hnat (n : ℕ) : toModel (n : NativeFloat) = Model.ofRat .nativeFormat (n : ℚ) :=
    (congrArg ExecFloat.Binary.toModel (ExecFloat.Binary.ofNativeFloat_ofNat n)).trans
      (ExecFloat.Binary.toModel_ofRat _ .nearest)
  have hmodel (m : Model .nativeFormat) (hm : Model.isFinite m = true) :
      toModel (Numeric.HostFloat.ofModel m) = m := by
    refine (congrArg ExecFloat.Binary.toModel (ExecFloat.Binary.ofNativeFloat_toNativeFloat
      (ExecFloat.Binary.ofNativeBits ⟨m.bits⟩))).trans ?_
    change ExecFloat.Binary.toModel (ExecFloat.Binary.ofNativeBits
      (Model.NativeConfiguredBinary.toStoredWord (Model.canonicalizeModel m))) = m
    rw [Model.canonicalizeModel_eq_self _ (Model.isModelCanonical_of_isNaN_eq_false hfmt
      (Model.isNaN_eq_false_of_isFinite_eq_true m hm))]
    rfl
  have hquot {a k : ℕ} (hpos : 0 < a) (ha : a ≤ 2 ^ 32) (hk : k ≤ 32) :
      toModel ((a : NativeFloat) / ((2 ^ k : ℕ) : NativeFloat)) =
        Model.ofRat .nativeFormat ((a : ℚ) / ((2 ^ k : ℕ) : ℚ)) := by
    have hfin {n : ℕ} (hn : n ≤ 2 ^ 32) : (n : NativeFloat).isFinite = true := by
      rw [← ExecFloat.Binary.isFinite_ofNativeFloat]
      change Model.isFinite (toModel (n : NativeFloat)) = true
      rw [hnat]
      refine Model.isFinite_ofRat _ hfmt (le_trans ?_ hlarge)
      rw [Rat.cast_natCast, Nat.abs_cast]
      exact_mod_cast hn
    refine (ExecFloat.Binary.toModel_ofNativeFloat_div_of_isFinite _ _ (hfin ha)
      (hfin (Nat.pow_le_pow_right two_pos hk))).trans ?_
    refine (congrArg₂ Model.div (hnat a) (hnat (2 ^ k))).trans ?_
    have hsmall : (32 : ℤ) + FloatFormat.nativeFormat.minSubnormalExponent +
      FloatFormat.nativeFormat.fracWidth ≤ 0 := by decide
    exact Numeric.div_ofRat_two_pow _ hfmt hpos ha hk (by omega) hlarge
  rcases Nat.eq_zero_or_pos d with rfl | hpos
  · have h : Numeric.Word.toBits (NativeFloat.ofNat 0 / NativeFloat.ofNat (2 ^ 32)) =
        Numeric.Word.toBits (NativeFloat.ofNat 0 / NativeFloat.ofNat 1) := by decide
    refine (Numeric.Word.ofBits_toBits _).symm.trans
      ((congrArg Numeric.Word.ofBits h).trans ((Numeric.Word.ofBits_toBits _).trans ?_))
    change _ = Numeric.HostFloat.ofRat _
    simp [Numeric.HostFloat.ofRat]
    rfl
  set q : ℚ := (d : ℚ) / ((2 ^ 32 : ℕ) : ℚ)
  have hqdiv : q = Rat.divInt d (2 ^ 32 : ℕ) := Rat.natCast_div_eq_divInt _ _
  obtain ⟨k, hk, hden⟩ : ∃ k ≤ 32, q.den = 2 ^ k := by
    have h := Rat.den_dvd (d : ℤ) ((2 ^ 32 : ℕ) : ℤ)
    rw [← hqdiv] at h
    exact (Nat.dvd_prime_pow Nat.prime_two).mp (by exact_mod_cast h)
  have hqpos : 0 < q := by positivity
  have hneg : ¬ q.num < 0 := not_lt.mpr (Rat.num_nonneg.mpr hqpos.le)
  have hnum : q.num.natAbs ≤ d := by
    have h := Rat.num_dvd (d : ℤ) (b := ((2 ^ 32 : ℕ) : ℤ)) (by positivity)
    rw [← hqdiv] at h
    exact Nat.le_of_dvd hpos (by simpa using Int.natAbs_dvd_natAbs.mpr h)
  have hval : ((q.num.natAbs : ℕ) : ℚ) / ((2 ^ k : ℕ) : ℚ) = q := by
    rw [← hden, ← Int.cast_natCast, Int.natAbs_of_nonneg (le_of_not_gt hneg)]
    exact Rat.num_div_den q
  apply hinj
  refine (hquot hpos hd.le le_rfl).trans ?_
  change _ = toModel (Numeric.HostFloat.ofRat q)
  unfold Numeric.HostFloat.ofRat
  dsimp only
  split
  · rw [hden, hquot (Int.natAbs_pos.mpr (Rat.num_ne_zero.mpr hqpos.ne'))
      (hnum.trans hd.le) hk, hval]
  · refine (hmodel _ (Model.isFinite_ofRat _ hfmt (le_trans ?_ hlarge))).symm
    rw [abs_of_nonneg (by exact_mod_cast hqpos.le)]
    change (((d : ℚ) / ((2 ^ 32 : ℕ) : ℚ) : ℚ) : ℝ) ≤ 2 ^ 32
    push_cast
    exact (div_le_self (by positivity) (by norm_num)).trans (by exact_mod_cast hd.le)

end Unit

end TorchLean
