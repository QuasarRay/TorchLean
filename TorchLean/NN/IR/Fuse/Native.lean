/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Through
public import FloatLib.Floats.Formats.IEEE754.Native.Compare
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import TorchLean.CUDA.Kernel.Scalar
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Tactic.FloatTwin

/-!
# Functions of one native value, by the tests a kernel makes

The rules of the pointwise operators call functions of the scalar type that branch in ways the
kernel language has no single operation for. At the native `Float32` and `Float` this module states
each of them by comparisons, NaN tests and sign tests, for every input, NaNs, infinities and both
zeros included:

- `relu_float32`: `Activation.relu x`, core's IEEE `maximum` with zero, is `x` above zero, `x` at a
  NaN, and `+0` elsewhere;
- `extrema_float32`: `Context.maximum` and `Context.minimum`, whose order of two equal zeros
  `copysign` decides, are one function of tests, `extremum`;
- `sigmoid_float32`: `Context.sigmoid x` is its ordinary quotient. The definition replays the
  quotient over exact rationals where the sum `1 + z` in its denominator raises a range flag, and
  for a finite `z` it raises none (`addSubFlags_one_add_float32`): the sum is finite, and it is
  zero where it is below the least normal value in magnitude, since the format has no value between
  `-1` and `-1` plus or minus that least value. A nonfinite `z` has no rational to replay. So the
  statement needs nothing of `exp`, which is opaque at the native types.

Each holds at `Float` too, with `float` for `float32` in its name.
-/

@[expose] public section

namespace TorchLean.IR.Fuse

open Kernel Numeric
open TorchLean.Roundoff
open FloatLib.Numerics (MathFunctions)
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (ofFloat32 ofFloat isFinite toReal toModel)
open Float.Model (UnpackedFloat)

/-- Two finite words whose exact sum rounds within the finite range have a finite sum, the
rounding of the exact sum. -/
theorem add_of_abs_roundAt_le {fmt : FloatFormat} {x y : Model fmt} (hx : Model.isFinite x = true)
    (hy : Model.isFinite y = true)
    (h : |Model.roundAt fmt (Model.toReal x + Model.toReal y)| ≤
      Model.toReal (Model.posMaxFinite fmt)) :
    Model.isFinite (Model.add x y) = true ∧
      Model.toReal (Model.add x y) = Model.roundAt fmt (Model.toReal x + Model.toReal y) := by
  obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite hx
  obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite hy
  rw [← Model.toReal_addDyadic_of_toDyadic?_some hdx hdy] at h ⊢
  rw [Model.add_eq_roundDyadic hdx hdy]
  exact (Model.roundDyadic_roundsTo fmt _).finite h

/-- **One plus a finite word.** Let `one` be a word of value one, `m` and `n` words that `-1`
absorbs (`-1 + m = -1` and `-1 + n = -1` in the format), and let the largest finite word absorb
`one`. Then for every finite `z` the sum `1 + z` is finite, and it is zero where it lies strictly
between `n` and `m`: rounding is monotone, so a `z` within them of `-1` is `-1`. -/
theorem one_add {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {one m n z s : Model fmt}
    (hs : s = Model.add one z)
    (hz : Model.isFinite z = true) (hm : Model.isFinite m = true) (hn : Model.isFinite n = true)
    (h1 : Model.isFinite one = true)
    (hone : Model.toReal one = 1)
    (hmax : Model.add (Model.posMaxFinite fmt) one = Model.posMaxFinite fmt)
    (hup : Model.add (Model.neg one) m = Model.neg one)
    (hdown : Model.add (Model.neg one) n = Model.neg one) :
    Model.isFinite s = true ∧ (Model.toReal n < Model.toReal s → Model.toReal s < Model.toReal m →
      Model.toReal s = 0) := by
  subst hs
  have hM : Model.isFinite (Model.posMaxFinite fmt) = true := Model.isFinite_posMaxFinite fmt
  have hneg : Model.isFinite (Model.neg one) = true := by rw [Model.isFinite_neg]; exact h1
  have hnegv : Model.toReal (Model.neg one) = -1 := by rw [Model.toReal_neg _ h1, hone]
  have hbound := abs_le.mp (Model.abs_toReal_le_posMaxFinite_of_isFinite z hz)
  have e1 := Model.toReal_add_eq_roundAt (Model.posMaxFinite fmt) one hfmt (by rw [hmax]; exact hM)
  have e2 := Model.toReal_add_eq_roundAt (Model.neg one) m hfmt (by rw [hup]; exact hneg)
  have e3 := Model.toReal_add_eq_roundAt (Model.neg one) n hfmt (by rw [hdown]; exact hneg)
  rw [hmax, hone] at e1
  rw [hup, hnegv] at e2
  rw [hdown, hnegv] at e3
  have hfix (w : Model fmt) (hw : Model.isFinite w = true) := Model.roundAt_toReal_eq w hw
  have hle : Model.roundAt fmt (1 + Model.toReal z) ≤ Model.toReal (Model.posMaxFinite fmt) :=
    (Model.roundAt_mono fmt (by linarith)).trans e1.ge
  have hge : -Model.toReal (Model.posMaxFinite fmt) ≤ Model.roundAt fmt (1 + Model.toReal z) := by
    have := Model.roundAt_mono fmt (show Model.toReal z ≤ 1 + Model.toReal z by linarith)
    rw [hfix z hz] at this
    linarith
  obtain ⟨hf, hv⟩ := add_of_abs_roundAt_le h1 hz (by rw [hone]; exact abs_le.mpr ⟨hge, hle⟩)
  refine ⟨hf, fun hlo hhi => ?_⟩
  rw [hv, hone] at hlo hhi ⊢
  have h2 : 1 + Model.toReal z < Model.toReal m := by
    by_contra h
    have := Model.roundAt_mono fmt (not_lt.mp h)
    rw [hfix m hm] at this
    linarith
  have h3 : Model.toReal n < 1 + Model.toReal z := by
    by_contra h
    have := Model.roundAt_mono fmt (not_lt.mp h)
    rw [hfix n hn] at this
    linarith
  have h4 := Model.roundAt_mono fmt (show Model.toReal z ≤ -1 + Model.toReal m by linarith)
  have h5 := Model.roundAt_mono fmt (show -1 + Model.toReal n ≤ Model.toReal z by linarith)
  rw [hfix z hz] at h4 h5
  have : Model.toReal z = -1 := le_antisymm (h4.trans e2.ge) (e3.le.trans h5)
  rw [this]
  simp

with_float_twin
/-- The native sum `1 + z` raises no range flag for a finite `z`: it is finite, and zero where it is
below the least normal value in magnitude. -/
theorem addSubFlags_one_add_float32 {z : Float32} (hz : z.isFinite = true) :
    NativeFormat.addSubFlags NativeFormat.zeroFlag (1 + z) = 0 := by
  have hzero : toReal (ofFloat32 (NativeFormat.zero : Float32) : Binary32) = 0 :=
    Model.toReal_eq_zero_of_isZero _ (by decide)
  obtain ⟨hf, hr⟩ := one_add (fmt := FloatFormat.binary32) (by decide)
    (one := ExecFloat.Binary.toModel (ofFloat32 (1 : Float32) : Binary32))
    (m := ExecFloat.Binary.toModel (ofFloat32 (NativeFormat.minNormal : Float32) : Binary32))
    (n := ExecFloat.Binary.toModel (ofFloat32 (NativeFormat.negMinNormal : Float32) : Binary32))
    (s := ExecFloat.Binary.toModel (ofFloat32 (1 + z) : Binary32))
    ((congrArg ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat32_add_of_isFinite 1 z
      (by decide) hz)).trans (ExecFloat.Binary.toModel_add _ _ .nearest))
    (by rw [← ExecFloat.Binary.isFinite_ofFloat32] at hz; exact hz)
    (by decide) (by decide) (by decide)
    ((congrArg toReal (by decide : (ofFloat32 (1 : Float32) : Binary32) = 1)).trans
      ExecFloat.Binary.toReal_one)
    (by decide) (by decide) (by decide)
  change isFinite (ofFloat32 (1 + z) : Binary32) = true at hf
  generalize (1 + z : Float32) = s at *
  have hs' : s.isFinite = true := by rwa [ExecFloat.Binary.isFinite_ofFloat32] at hf
  unfold NativeFormat.addSubFlags
  split_ifs with range
  · have hlt : s < NativeFormat.minNormal := by
      by_contra hn; simp [hn] at range
    have hgt : NativeFormat.negMinNormal < s := by
      by_contra hn; simp [hn] at range
    rw [← ExecFloat.Binary.ofFloat32_lt_iff,
      ExecFloat.Binary.lt_iff_toReal_lt hf (by decide)] at hlt
    rw [← ExecFloat.Binary.ofFloat32_lt_iff,
      ExecFloat.Binary.lt_iff_toReal_lt (by decide) hf] at hgt
    have h0 : toReal (ofFloat32 s : Binary32) = 0 := hr hgt hlt
    unfold NativeFormat.zeroFlag
    rw [← ExecFloat.Binary.ofFloat32_beq,
      ExecFloat.Binary.beq_eq_decide_toReal_eq hf (by decide), h0, hzero]
    simp
  · unfold NativeFormat.nonfiniteFlag
    have hd : isFinite (ofFloat32 (s - s) : Binary32) = true := by
      rw [ExecFloat.Binary.ofFloat32_sub_of_isFinite s s hs' hs']
      exact ExecFloat.Binary.isFinite_sub_self hf
    simp only [← ExecFloat.Binary.ofFloat32_beq, ExecFloat.Binary.beq_eq_decide_toReal_eq hd hd]
    simp
with_float_twin
/-- A native value that is not finite has no coefficient tree. -/
theorem encode_float32 {z : Float32} (hz : z.isFinite = false) :
    QuotientArithmetic.encode z = none := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at hz
  have h : (Model.toRat? (toModel (ofFloat32 z : Binary32))).isSome = false :=
    (Model.Algebraic.toRat?_isSome_eq_isFinite _).trans hz
  exact congrArg (Option.map Coefficients.scalar)
    (Option.not_isSome_iff_eq_none.mp (Bool.eq_false_iff.mp h))

with_float_twin
/-- **The native sigmoid is its ordinary quotient**, `1 / (1 + exp (-x))` where `x > 0` and
`exp x / (1 + exp x)` elsewhere, for every `x`: the sum raises no range flag for a finite
exponential, and `recover` returns the quotient where the exponential is not finite. -/
theorem sigmoid_float32 (x : Float32) :
    Context.sigmoid x =
      (if x > 0 then 1 else MathFunctions.exp (if x > 0 then -x else x)) /
        (1 + MathFunctions.exp (if x > 0 then -x else x)) := by
  change Numeric.sigmoid x = _
  unfold Numeric.sigmoid
  simp only [decide_eq_true_eq]
  generalize MathFunctions.exp (if x > 0 then -x else x) = z
  generalize (if x > 0 then 1 else z) = numerator
  change (if (NativeFormat.addSubFlags NativeFormat.zeroFlag (1 + z) == 0) = true then
    numerator / (1 + z) else _) = _
  split_ifs with h
  · rfl
  · cases hz : z.isFinite
    · unfold QuotientArithmetic.recover
      change (if _ then _ else dite _ _ _) = _
      split_ifs with h1 h2
      · rfl
      · have h3 := h2 2
        change (QuotientArithmetic.encode z).isSome = true at h3
        rw [encode_float32 hz] at h3
        cases h3
      · rfl
    · exact absurd (by rw [addSubFlags_one_add_float32 hz]; rfl) h

with_float_twin
/-- A native value is its unpacked value, packed. -/
theorem pack_unpack_float32 (x : Float32) :
    Float32.ofModel (Float32.Model.pack x.toModel.unpack) = x :=
  congrArg Float32.ofModel (Model.toFloat32Model_ofFloat32Model x.toModel)

with_float_twin
/-- **The native ReLU by tests**: `x` above zero, `x` at a NaN, and `+0` elsewhere. -/
theorem relu_float32 (x : Float32) :
    Activation.relu x =
      if 0 < x then x else if ScalarFunctions.test .nan x = true then x else 0 := by
  have h0 : (0 : Float32).toModel.unpack = .zero .positive := rfl
  have hx := pack_unpack_float32 x
  have hz : Float32.ofModel (Float32.Model.pack (.zero .positive)) = 0 := rfl
  change (if x.toModel.unpack.beq (0 : Float32).toModel.unpack = true then (0 : Float32) else
    Float32.ofModel (Float32.Model.pack (x.toModel.unpack.maximum (0 : Float32).toModel.unpack))) =
    if ((0 : Float32).toModel.unpack.compare x.toModel.unpack == some .lt) = true then x else
      if x.toModel.unpack.isNaN = true then x else 0
  rw [h0]
  generalize x.toModel.unpack = u at hx ⊢
  cases u with
  | notANumber =>
    simp_all [UnpackedFloat.beq, UnpackedFloat.compare, UnpackedFloat.maximum, UnpackedFloat.isNaN]
  | infinity s | zero s | finite s =>
    cases s <;> simp_all [UnpackedFloat.beq, UnpackedFloat.compare, UnpackedFloat.maximum,
      UnpackedFloat.le, UnpackedFloat.isNaN]

/-- **The sign bit of a word by its mask and by its shift**, at every width: both are zero, or the
mask leaves the sign bit alone and the shift leaves one. -/
theorem signBit_cases {n : Nat} (w : BitVec (n + 1)) :
    (w &&& BitVec.intMin (n + 1) = 0 ∧ w >>> n = 0) ∨
      (w &&& BitVec.intMin (n + 1) = BitVec.intMin (n + 1) ∧ w >>> n = 1) := by
  have mask i : (BitVec.intMin (n + 1)).getLsbD i = decide (n = i) := by
    simp [BitVec.getLsbD_intMin, eq_comm]
  cases h : w.getLsbD n
  · refine .inl ⟨?_, ?_⟩ <;> ext i hi
    · by_cases hn : n = i <;> simp_all [← BitVec.getLsbD_eq_getElem]
    · by_cases hn : i = 0 <;> simp_all [← BitVec.getLsbD_eq_getElem]
      exact BitVec.getLsbD_of_ge _ _ (by omega)
  · refine .inr ⟨?_, ?_⟩ <;> ext i hi
    · by_cases hn : n = i <;> simp_all [← BitVec.getLsbD_eq_getElem]
    · by_cases hn : i = 0 <;> simp_all [← BitVec.getLsbD_eq_getElem]
      exact BitVec.getLsbD_of_ge _ _ (by omega)

/-- The sign that `copysign` takes from a binary32 value that is not a NaN is its sign test. -/
theorem copysign_float32 {x : Float32} (hx : x.isNaN = false) :
    ((0 : Float32) > Algebraic.copysign 1 x ↔ ScalarFunctions.test .signBit x = true) ∧
      (Algebraic.copysign 1 x > 0 ↔ ScalarFunctions.test .signBit x = false) := by
  change (_ > Float32.ofBits (((1 : Float32).toBits &&& 0x7FFFFFFF) ||| (x.toBits &&& 0x80000000)) ↔
      (!x.isNaN && x.toBits >>> 31 != 0) = true) ∧
    (Float32.ofBits (((1 : Float32).toBits &&& 0x7FFFFFFF) ||| (x.toBits &&& 0x80000000)) > _ ↔
      (!x.isNaN && x.toBits >>> 31 != 0) = false)
  rw [hx]
  generalize x.toBits = w
  have : (w &&& 0x80000000 = 0 ∧ w >>> 31 = 0) ∨
      (w &&& 0x80000000 = 0x80000000 ∧ w >>> 31 = 1) := by
    simp only [← UInt32.toBitVec_inj]
    exact signBit_cases (n := 31) w.toBitVec
  rcases this with ⟨h, h'⟩ | ⟨h, h'⟩ <;> rw [h, h'] <;> decide

/-- The sign that `copysign` takes from a binary64 value that is not a NaN is its sign test. -/
theorem copysign_float {x : Float} (hx : x.isNaN = false) :
    ((0 : Float) > Algebraic.copysign 1 x ↔ ScalarFunctions.test .signBit x = true) ∧
      (Algebraic.copysign 1 x > 0 ↔ ScalarFunctions.test .signBit x = false) := by
  change (_ > Float.ofBits (((1 : Float).toBits &&& 0x7FFFFFFFFFFFFFFF) |||
        (x.toBits &&& 0x8000000000000000)) ↔ (!x.isNaN && x.toBits >>> 63 != 0) = true) ∧
    (Float.ofBits (((1 : Float).toBits &&& 0x7FFFFFFFFFFFFFFF) |||
        (x.toBits &&& 0x8000000000000000)) > _ ↔ (!x.isNaN && x.toBits >>> 63 != 0) = false)
  rw [hx]
  generalize x.toBits = w
  have : (w &&& 0x8000000000000000 = 0 ∧ w >>> 63 = 0) ∨
      (w &&& 0x8000000000000000 = 0x8000000000000000 ∧ w >>> 63 = 1) := by
    simp only [← UInt64.toBitVec_inj]
    exact signBit_cases (n := 63) w.toBitVec
  rcases this with ⟨h, h'⟩ | ⟨h, h'⟩ <;> rw [h, h'] <;> decide

/-- The extremum of `x` and `y` by tests: a NaN operand, `x` before `y`; else `y` where `p < q` and
`x` where `q < p`; and of two equal values `y` where `p` alone has the sign bit. At
`(p, q) = (x, y)` it is the IEEE maximum and at `(y, x)` the IEEE minimum (`extrema_float32`). -/
def extremum {α : Type} [LT α] [DecidableLT α] (nan signBit : α → Bool) (x y p q : α) : α :=
  if nan x = true then x else if nan y = true then y else if p < q then y else if q < p then x
  else if signBit p = true then (if signBit q = true then x else y) else x

with_float_twin
/-- **The native IEEE extrema by tests**: `Context.maximum` and `Context.minimum` are `extremum`. -/
theorem extrema_float32 (x y : Float32) :
    let extremum := extremum (α := Float32) (ScalarFunctions.test .nan)
      (ScalarFunctions.test .signBit) x y
    Context.maximum x y = extremum x y ∧ Context.minimum x y = extremum y x := by
  refine ⟨?_, ?_⟩ <;>
  · change (if x.isNaN then x else if y.isNaN then y else if _ < _ then y else if _ < _ then x else
      if _ ∧ _ then y else x) = if x.isNaN then x else if y.isNaN then y else _
    by_cases hx : x.isNaN
    · simp only [hx, ↓reduceIte]
    by_cases hy : y.isNaN
    · simp only [hx, hy, ↓reduceIte]
    rw [Bool.not_eq_true] at hx hy
    simp only [hx, hy, copysign_float32]
    cases ScalarFunctions.test Test.signBit x <;> cases ScalarFunctions.test Test.signBit y <;> simp

end TorchLean.IR.Fuse
