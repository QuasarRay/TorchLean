/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.IEEE754.Native.Half
public import TorchLean.Tensor.Numeric.InverseTrig
public import TorchLean.Tensor.Context
public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.Storage

/-!
# Native binary16 and bfloat16 as tensor scalars

FloatLib's native 16-bit carriers, `FloatLib.Floats.Native.Half` (IEEE 754 binary16) and
`FloatLib.Floats.Native.BFloat16`, are `Carrier format` for their two layouts: the 16-bit
interchange word of a value with one NaN, with conversions proved against FloatLib's reference
cast and arithmetic that computes in binary32 and rounds once more
(`FloatLib/Floats/Formats/IEEE754/Native/Carrier.lean`). A device tensor may hold any NaN word; it
reads back as the one NaN.

This module makes every `Carrier format` a TorchLean scalar: the instances of `InverseTrig`,
`Rounding`, `Numeric.Word`, `Numeric.NativeFormat`, `Numeric.QuotientArithmetic`, `Context`,
`Storage` and `FromFloat` are stated once, for any layout. Like FloatLib's arithmetic they compute
the binary32 meaning on the widened operands and round once to the format, as ATen does for these
dtypes; the transcendental functions are deterministic, not correctly rounded.

The CUDA trainer stores these scalars in ATen `float16` and `bfloat16` tensors through
`TorchLean.NN.TensorTransfer`. On the CPU these instances compute the arithmetic themselves.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Formats.BinaryInterchange (Model)
open FloatLib.Floats.Native (Carrier Format)

variable {format : Format}

/-- The binary32 inverse trigonometric functions, each rounded once. -/
instance : InverseTrig (Carrier format) :=
  ⟨fun y x => .ofFloat32 (Float32.atan2 y.val x.val), fun x => .ofFloat32 (Float32.atan x.val),
    fun x => .ofFloat32 (Float32.asin x.val), fun x => .ofFloat32 (Float32.acos x.val)⟩

/-- Binary32 rounding to an integral value, whose result the format holds exactly. -/
instance : Rounding (Carrier format) where
  floor x := .ofFloat32 (Float32.floor x.val)
  ceil x := .ofFloat32 (Float32.ceil x.val)
  trunc x := .ofFloat32 (Rounding.trunc x.val)
  round x := .ofFloat32 (Rounding.round x.val)
  fmod x y := .ofFloat32 (Rounding.fmod x.val y.val)

/-- The positive infinity word is the ones above the fraction field, below the sign. -/
private theorem shift_eq_infinity (format : Format) :
    (0x7FFF : UInt16) >>> format.fraction.toUInt16 <<< format.fraction.toUInt16 =
      format.infinity := by
  have hwidth := format.width_eq
  have hfraction : format.fraction % 16 = format.fraction := by omega
  have h : 32767 / 2 ^ format.fraction = 2 ^ format.exponent - 1 := by
    have he := Nat.two_pow_pos format.exponent
    have hf := Nat.two_pow_pos format.fraction
    have hle := Nat.le_mul_of_pos_left (2 ^ format.fraction) he
    rw [show 32767 = 2 ^ format.exponent * 2 ^ format.fraction - 1 by rw [← Nat.pow_add, hwidth]]
    refine Nat.div_eq_of_lt_le ?_ ?_
    · rw [Nat.sub_mul]; omega
    · rw [Nat.sub_add_cancel he]; omega
  apply UInt16.toNat_inj.1
  simp [Format.infinity, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, hfraction, h]

/-- The word of a native 16-bit value is its interchange word, with every operation on it in
`UInt16` arithmetic. A NaN word other than the format's one NaN is not the word of its value. -/
@[inline] instance : Numeric.Word (Carrier format) where
  width := 16
  toBits x := x.toBits.toBitVec
  ofBits b := .ofBits ⟨b⟩
  ofBits_toBits := Carrier.ofBits_toBits
  ofNatBits n := .ofBits n.toUInt16
  ofNatBits_eq _ := rfl
  pushLE out x := Bytes.pushUInt16LE out x.toBits
  pushLE_eq out x := Bytes.pushUInt16LE_eq out x.toBits
  readLE bytes offset := .ofBits (Bytes.uint16LE bytes offset)
  readLE_eq bytes offset := by
    show _ = Carrier.ofBits (Bytes.wordFromLE bytes offset 2).toUInt16
    rw [← Bytes.toNat_uint16LE, Nat.toUInt16, UInt16.ofNat_toNat]
  readLE? bytes offset :=
    let word : UInt16 := Bytes.uint16LE bytes offset
    let fraction := format.fraction.toUInt16
    if h : word &&& 0x7FFF ≤ (0x7FFF : UInt16) >>> fraction <<< fraction then
      some ⟨word, .inl (by rwa [← shift_eq_infinity])⟩
    else if h : word = format.nan then some ⟨word, .inr h⟩
    else none
  readLE?_eq bytes offset := by
    show _ = if (Carrier.ofBits (format := format)
        (Bytes.wordFromLE bytes offset 2).toUInt16).toBits.toNat = Bytes.wordFromLE bytes offset 2
      then some (Carrier.ofBits (Bytes.wordFromLE bytes offset 2).toUInt16) else none
    simp only [shift_eq_infinity, ← Bytes.toNat_uint16LE, Nat.toUInt16_eq, UInt16.ofNat_toNat,
      UInt16.toNat_inj]
    by_cases hle : Bytes.uint16LE bytes offset &&& 0x7FFF ≤ format.infinity
    · simp [Carrier.ofBits, hle]
    · by_cases hnan : Bytes.uint16LE bytes offset = format.nan
      · rw [hnan] at hle
        simp [Carrier.ofBits, hnan, hle]
      · simp [Carrier.ofBits, hle, hnan, Ne.symm hnan]

/-- The constants of a 16-bit layout from their words: the smallest positive normal value has
exponent field one and a zero fraction. -/
instance : Numeric.NativeFormat (Carrier format) where
  zero := .ofBits 0
  minNormal := .ofBits (2 ^ format.fraction).toUInt16
  negMinNormal := .ofBits (0x8000 ||| (2 ^ format.fraction).toUInt16)

@[inline] instance : Numeric.QuotientArithmetic (Carrier format) where
  supported := true
  addWithFlags x y := Numeric.NativeFormat.addWithFlags x y
  subWithFlags x y := Numeric.NativeFormat.subWithFlags x y
  mulWithFlags x y := Numeric.NativeFormat.mulWithFlags x y
  divWithFlags x y := Numeric.NativeFormat.divWithFlags x y
  encode x := (FloatLib.Floats.ExecFloat.Binary.toRat?
    (FloatLib.Floats.ExecFloat.Binary.ofFloat x.toFloat :
      FloatLib.Floats.Binary64)).map Numeric.Coefficients.scalar
  decode | .scalar x => some (.ofRat x)
  copyPrimal x _ := x

/--
A native 16-bit format as a tensor and model scalar.

The default safeguard is `1e-6` rounded once (a binary16 subnormal, about `1.01e-6`). Rational
constants round their exact value once. The pointwise operators compute their binary32 meaning on
the widened operands and round once to the format, as PyTorch's CPU loops do.
-/
@[inline] instance : Context (Carrier format) where
  decidableGT := inferInstance
  ratCast value := .ofRat value
  -- The exact rational of the 16-bit word against the unit `d / 2^32` of a 32-bit draw.
  unitBelow d x := Numeric.unitBelowModel d (Model.ofNatBits (fmt := format.model) x.toBits.toNat)
  unitCut := ⟨fun x => Numeric.unitCutModel (Model.ofNatBits (fmt := format.model) x.toBits.toNat),
    fun _ d _ => Numeric.unitCutModel_keeps _ d⟩
  binary64Tables := true
  sqrtNat n := .ofFloat32 (Context.sqrtNat (α := Float32) n)
  -- With precision `p = fraction + 1`, the binary32 quotient rounded to the format is the single
  -- rounding of `x / n` for `n ≤ 2 ^ (24 - p)`: a quotient off a midpoint of the format is at
  -- least `2 ^ (g - 1) / n` from it, beyond binary32's half spacing there. Larger counts can round
  -- twice, so they round the exact `x / n` once.
  divNat x n :=
    if n ≤ 2 ^ (23 - format.fraction) then .ofFloat32 (Algebraic.divNat x.val n) else
      match FloatLib.Floats.ExecFloat.Binary.toRat?
          (FloatLib.Floats.ExecFloat.Binary.ofFloat x.toFloat : FloatLib.Floats.Binary64) with
      | some q => if q = 0 then x else .ofRat (q / n)
      | none => .ofFloat32 (Algebraic.divNat x.val n)
  copysign x y := .ofFloat32 (Algebraic.copysign x.val y.val)
  hypot x y := .ofFloat32 (Context.hypot x.val y.val)
  -- `Numeric.mulDiv` in the format's own roundings, as ATen's `mul` and `div` round.
  mulDiv := Numeric.mulDiv
  sigmoid x := .ofFloat32 (Context.sigmoid x.val)
  log1p x := .ofFloat32 (Context.log1p x.val)
  expm1 x := .ofFloat32 (Context.expm1 x.val)
  expm1x x := .ofFloat32 (Context.expm1x x.val)
  expMul x w := .ofFloat32 (Context.expMul x.val w.val)
  quietNaN x := .ofFloat32 (Algebraic.quietNaN x.val)
  extremaTie x y z := .ofFloat32 (Algebraic.extremaTie x.val y.val z.val)
  tan x := .ofFloat32 (Context.tan x.val)
  exp2 x := .ofFloat32 (Context.exp2 x.val)
  log2 x := .ofFloat32 (Context.log2 x.val)
  log10 x := .ofFloat32 (Context.log10 x.val)
  asinh x := .ofFloat32 (Context.asinh x.val)
  acosh x := .ofFloat32 (Context.acosh x.val)
  atanh x := .ofFloat32 (Context.atanh x.val)

/-- Tensors of a native 16-bit format use ordinary array storage and equality of interchange
words. -/
instance : Storage (Carrier format) :=
  { instArrayStorage (Carrier format) with decEq? := some inferInstance }

/-- Round a binary64 value once to the format in `mode`, from its exact value. Zeros, infinities
and NaN convert exactly. -/
instance : FromFloat (Carrier format) where
  ofFloat x mode := match mode with
    | .nearest => .ofFloat x
    | mode =>
      match FloatLib.Floats.ExecFloat.Binary.toRat?
          (FloatLib.Floats.ExecFloat.Binary.ofFloat x : FloatLib.Floats.Binary64) with
      | some q => if q = 0 then .ofFloat x else
          .ofBits (Model.ofRat format.model q mode).toNatBits.toUInt16
      | none => .ofFloat x
  roundForValidation x := (Carrier.ofFloat (format := format) x).toFloat

end TorchLean
