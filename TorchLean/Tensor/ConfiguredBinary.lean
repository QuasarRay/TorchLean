/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.Storage
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals
public import FloatLib.Floats.Formats.BinaryInterchange.KernelPath.Compare
public import TorchLean.Tensor.ConfiguredBinary.InverseTrigonometric
public import TorchLean.Tensor.ConfiguredBinary.Elementary
public import TorchLean.Tensor.ConfiguredBinary.Frexp
public import TorchLean.Tensor.ConfiguredBinary.Complex
public import TorchLean.Tensor.ConfiguredBinary.Erf

/-!
# Configured binary scalars for TorchLean specifications

FloatLib owns the binary formats, representations, arithmetic, and elementary-function class. The
`Context` dictionary `configuredBinaryContext` makes those formats the scalars of TorchLean's
tensors and models. Select a format with `FloatLib.Floats.ExecFloat.Binary`, including
formats wider than binary64. The descriptor carries proofs that the exponent width is at least two,
the fraction width and bias are positive, and the bias is at most the encoding's largest finite
exponent field. Concrete valid widths discharge these requirements automatically, while
parameterized formats must provide the proofs.

Integer and rational casts round their exact value once in the destination format. The `pow`
field is FloatLib's `ExecFloat.Binary.pow`, the model operation lifted without converting through
a native `Float`. For an IEEE descriptor, `exp`, `log`, `log1p`, `expm1`, `expm1x` and `expMul`
are FloatLib's correctly rounded functions, and the last four round `log (1 + x)`, `exp x - 1`,
`exp x - 1 - x` and `exp x * w` once. Other descriptors use FloatLib's deterministic
approximations for `exp` and `log`, the compensated defaults for `log1p` and `expm1`, and
`expm1 x - x` for `expm1x`. These, like `sin`, `cos`, `sinh`, `cosh` and `tanh` in every format,
carry no accuracy theorem. `tan`, `exp2`, `log2`, `log10`, `asinh`, `acosh` and `atanh` are the
real functions rounded once to nearest even, with the special values of C99 Annex F
(`TorchLean.Tensor.ConfiguredBinary.Elementary`).

Dimension roots use the ordinary cast-then-root schedule unless the count overflows. That branch
rounds the exact rational square root, so a representable root is not lost with the cast.
Division by a count (`divNat`) rounds the exact quotient once without casting the count, so a
count beyond the format's precision or range is used exactly. The pullbacks of means divide each
entry the same way.

The operations in this instance use FloatLib's CPU software arithmetic. FloatLib's instances compare
two values through the exact comparison of the decoded values (`Model.compare`) and take `max` and
`min` as IEEE `maximum` and `minimum` of the decoded values. Compiled code does all of these on the
two encodings instead. `compareValues` is FloatLib's comparison code `KernelPath.compareCode`, in
`UInt64` arithmetic for a format of at most 64 bits (`compareCodeFast.word`, equal to
`compareCodeFast` on the words of the format) and with the format's constants `2 ^ k` by a shift
otherwise (`compareCodeFast`). FloatLib's comparison and with it `==` (`comparisonFast`), `<` and
`≤` (`decidableLtFast`, `decidableLeFast`) and `max` and `min` (`extremumFast`, which keeps IEEE's
NaN and signed-zero rules) run on it, each installed by a `@[csimp]` theorem for every format
descriptor, and the elaborated instances stay FloatLib's. `configuredBinaryContextWith` is this
dictionary with other addition, subtraction, multiplication and division, and it is this dictionary
where they decode to FloatLib's model operations (`configuredBinaryContextWith_eq`), as the kernels
that instance search finds at a closed format do.
Custom computations can select configured GPU arithmetic through `Kernel`. This dictionary alone
supplies neither that execution path nor a `LawfulContext` or trainer/checkpoint encoding.

At a configured format the registered operators (`TorchLean.Op`) use FloatLib's correctly rounded
division and square root, `Rounding` (FloatLib's integral rounding in each direction and C's `fmod`
from the exact IEEE remainder), FloatLib's power function, the `InverseTrig` instance of
`TorchLean.Tensor.ConfiguredBinary.InverseTrigonometric`, whose functions round the real
function once in an IEEE format, FloatLib's `rootn` as the cube root (IEEE 754-2019 `rootn(x, 3)`,
which in an IEEE format rounds the real cube root once at a finite input with a finite result),
its `nextUp` and `nextDown` in `nextafter`, and its exact `logB` and `scaleB` in `frexp`, which an
IEEE format of exponent width at least three has (`TorchLean.Tensor.ConfiguredBinary.Frexp`).
`hypot` is FloatLib's, which rounds the exact norm once, and `FMA` is its fused multiply-add,
which rounds the exact `x y + z` once. `ComplexFunctions` is FloatLib's `ExecComplex` functions:
in an IEEE format, at a finite argument, each part of the result is the part of an exact result
rounded once, and that exact result is the function's value up to the branch-cut conventions of
`TorchLean.Tensor.ConfiguredBinary.Complex`.
Flooring division (`Tensor.floorDivide`) runs `divFloorSchedule` with the format's rounded
operations and `Rounding` functions, which gives the floor of the IEEE quotient at an infinite
dividend. Over the reals the schedule computes `⌊a / b⌋` (`divFloorSchedule_real`). The `Erf`
instance is FloatLib's `Model.erf` to nearest even (`TorchLean.Tensor.ConfiguredBinary.Erf`), so
`Op.erf` and `Op.gelu .none` have rules there.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

-- On IEEE descriptors, TorchLean uses FloatLib's correctly rounded `exp` and `log`.
attribute [instance high] ExecFloat.Binary.CorrectlyRounded.mathFunctions

/-- Storage that compares configured scalars by their encodings, as saved reverse programs need.
Numerical equality is too coarse there: signed zeros and NaNs must keep their distinct storage
representations. -/
instance configuredBinaryStorage : Storage Value :=
  { instArrayStorage Value with decEq? := some inferInstance }

namespace ConfiguredBinary

/-- The square root of the count `n`: the root of the cast count, or, where the cast overflows,
FloatLib's exact rational root rounded once, since the root can be representable when the count is
not. That branch also covers custom exponent biases and finite encodings. -/
def sqrtNat (n : Nat) : Value :=
  let input := Model.ofRat format (n : Rat) (status := true)
  if input.status.overflow then
    ExecFloat.Binary.ofModel (Model.AlgebraicRounding.sqrtRat format false (n : Rat))
  else
    ExecFloat.Binary.ofModel (Model.sqrt input.value)

/-- `x` divided by the count `n`, without casting `n`. For an IEEE descriptor, a finite `x` and a
positive `n`, the exact quotient `value(x) / n` is rounded once to nearest-even, and a zero `x`
keeps its sign. The count `0` gives `x / 0`, a nonfinite `x` over a positive `n` gives `x / 1`,
and the result carries no exception status. -/
def divNat (x : Value) (n : Nat) : Value :=
  if n = 0 then x / ExecFloat.Binary.ofModel (Model.ofRat format 0) else
    match ExecFloat.Binary.toRat? x with
    | some q => if q = 0 then x else ExecFloat.Binary.ofRat (q / n)
    | none => x / ExecFloat.Binary.ofModel (Model.ofRat format 1)

end ConfiguredBinary

/-- FloatLib's integral rounding in each direction, with ties to even for `round`, and C's `fmod`
from FloatLib's exact IEEE remainder. -/
instance configuredBinaryRounding : Rounding Value where
  floor x := ExecFloat.Binary.roundToIntegral x .down
  ceil x := ExecFloat.Binary.roundToIntegral x .up
  trunc x := ExecFloat.Binary.roundToIntegral x .towardZero
  round x := ExecFloat.Binary.roundToIntegral x .nearest
  fmod := fmodSchedule (ExecFloat.Binary.remainder · ·) ExecFloat.Binary.isZero
    ExecFloat.Binary.signBit ExecFloat.Binary.copySign

namespace ConfiguredBinary

/-- `2 ^ k`, by a `UInt64` shift when `k < 64`. -/
def compareCodeFast.twoPow (k : Nat) : Nat :=
  if k < 64 then ((1 : UInt64) <<< k.toUInt64).toNat else 2 ^ k

/-- `twoPow` is the power of two. -/
theorem compareCodeFast.twoPow_eq (k : Nat) : twoPow k = 2 ^ k := by
  unfold twoPow
  split
  · rw [UInt64.toNat_shiftLeft]
    simp only [UInt64.toNat_one, Nat.toUInt64_eq, UInt64.toNat_ofNat']
    rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 64), Nat.mod_eq_of_lt (by omega : k < 64),
      Nat.one_shiftLeft, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) (by omega))]
  · rfl

/-- FloatLib's `KernelPath.compareCode`, the comparison of two encodings as a number (`0` less,
`1` equal, `2` greater, `3` unordered), with the format's constants `2 ^ k` computed by a `UInt64`
shift when `k < 64` and by `Nat.pow` otherwise (`twoPow`; binary128's `2 ^ 127` and `2 ^ 112`).
Compiled code computes a `Nat` power or shift through the runtime's big-number code, about 100 ns
each, and `KernelPath.compareCode` computes the constants again at each call. -/
def compareCodeFast (format : FloatFormat) (a b : Nat) : Nat :=
  let signPos := format.expWidth + format.fracWidth
  let top := compareCodeFast.twoPow signPos
  let expTop := compareCodeFast.twoPow format.expWidth
  let fracTop := compareCodeFast.twoPow format.fracWidth
  let maxFinite := match format.encoding with
    | .ieee => (expTop - 2) * fracTop + (fracTop - 1)
    | .finiteMaxNaN => (expTop - 1) * fracTop + (fracTop - 1 - 1)
    | .finiteUnsignedZero | .finite => (expTop - 1) * fracTop + (fracTop - 1)
  let infMagnitude := match format.encoding with
    | .ieee => (expTop - 1) * fracTop
    | .finiteMaxNaN | .finiteUnsignedZero | .finite => top
  let nanFlag (sign magnitude : Nat) :=
    (1 - (1 - (magnitude - maxFinite + KernelPath.negZeroNaN format * (sign - magnitude)))) *
      (1 - (1 - (magnitude - infMagnitude + (infMagnitude - magnitude))))
  let key (sign magnitude : Nat) := top + magnitude - 2 * sign * magnitude
  let sa := a >>> signPos
  let sb := b >>> signPos
  let ua := a &&& (top - 1)
  let ub := b &&& (top - 1)
  bif Nat.beq (nanFlag sa ua + nanFlag sb ub) 0 then
    let ka := key sa ua
    let kb := key sb ub
    1 + (1 - (1 - (ka - kb))) - (1 - (1 - (kb - ka)))
  else 3

/-- Compiled code compares encodings by `compareCodeFast`. -/
@[csimp] theorem compareCode_eq_compareCodeFast :
    @KernelPath.compareCode = @compareCodeFast := by
  funext format a b
  simp only [KernelPath.compareCode, KernelPath.compareKey, KernelPath.nanFlag,
    KernelPath.nonFinite, KernelPath.infFlag, KernelPath.signPos, KernelPath.magnitudeMask,
    KernelPath.maxFinite, KernelPath.infMagnitude, FloatFormat.maxFiniteExpField,
    FloatFormat.Encoding.maxFiniteExponent, FloatFormat.maxFiniteFracField,
    FloatFormat.fracMaskNat, FloatFormat.expAllOnesNat, compareCodeFast,
    compareCodeFast.twoPow_eq, Bool.rec_eq, Bool.cond_eq_ite]
  cases format.encoding <;> rfl

/-- `compareCodeFast` on the words of a format of at most 64 bits, in `UInt64` arithmetic: the sign
`a >>> signPos`, the magnitude `a &&& (top - 1)` for `top = 2 ^ signPos`, a NaN by the format's
encoding, and the key `top + magnitude` at a clear sign and `top - magnitude` at a set one, which
no word of such a format overflows. `compareCodeFast.word_eq` proves it equal to `compareCodeFast`
on the words of the format. -/
def compareCodeFast.word (format : FloatFormat) (a b : UInt64) : Nat :=
  let signPos := (format.expWidth + format.fracWidth).toUInt64
  let top : UInt64 := 1 <<< signPos
  let infinity : UInt64 := top - ((1 : UInt64) <<< format.fracWidth.toUInt64)
  let nan (sign magnitude : UInt64) : Bool := match format.encoding with
    | .ieee => infinity < magnitude
    | .finiteMaxNaN => magnitude == top - 1
    | .finiteUnsignedZero => sign != 0 && magnitude == 0
    | .finite => false
  let sa := a >>> signPos
  let sb := b >>> signPos
  let ma := a &&& (top - 1)
  let mb := b &&& (top - 1)
  if nan sa ma || nan sb mb then 3 else
    let ka := if sa == 0 then top + ma else top - ma
    let kb := if sb == 0 then top + mb else top - mb
    if ka < kb then 0 else if ka == kb then 1 else 2

/-- A product of two clamped differences is one exactly when both differences are nonzero. -/
private theorem clamped_mul (X Y : Nat) :
    (1 - (1 - X)) * (1 - (1 - Y)) = if X ≠ 0 ∧ Y ≠ 0 then 1 else 0 := by
  by_cases hX : X = 0 <;> by_cases hY : Y = 0 <;> simp [hX, hY]
  omega

/-- The key of a sign of at most one. -/
private theorem key_of_le {T m s : Nat} (hs : s ≤ 1) :
    T + m - 2 * s * m = if s = 0 then T + m else T - m := by
  rcases (show s = 0 ∨ s = 1 by omega) with rfl | rfl <;> simp
  omega

/-- The code of two keys, from the NaN flags of two words that agree with two conditions. -/
private theorem code_of_flags {p q n m : Prop} [Decidable p] [Decidable q] [Decidable n]
    [Decidable m] (hp : p ↔ n) (hq : q ↔ m) (x y : Nat) :
    (if n ∨ m then 3 else if x < y then 0 else if x = y then 1 else 2) =
      if ((if p then 1 else 0) + (if q then 1 else 0)) = 0 then
        1 + (1 - (1 - (x - y))) - (1 - (1 - (y - x))) else 3 := by
  by_cases hn : n <;> by_cases hm : m <;> simp only [hp, hq, hn, hm, or_self, or_true, true_or,
    ↓reduceIte, Nat.add_zero, Nat.zero_add, Nat.one_ne_zero, Nat.add_eq_zero_iff, and_self]
  split_ifs <;> omega

/-- On the words of a format of at most 64 bits, `compareCodeFast.word` is `compareCodeFast`. -/
theorem compareCodeFast.word_eq {format : FloatFormat} {a b : Nat} (hw : format.bitWidth ≤ 64)
    (ha : a < 2 ^ format.bitWidth) (hb : b < 2 ^ format.bitWidth) :
    compareCodeFast.word format a.toUInt64 b.toUInt64 = compareCodeFast format a b := by
  have hE := format.expWidth_ge_two
  have hF := format.fracWidth_pos
  have hbw : format.bitWidth = format.expWidth + format.fracWidth + 1 := by
    simp only [FloatFormat.bitWidth]; omega
  rw [hbw] at ha hb hw
  have hS : format.expWidth + format.fracWidth < 64 := by omega
  have h64 : 2 ^ (format.expWidth + format.fracWidth + 1) ≤ 2 ^ 64 :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have toNat_of (n : Nat) (h : n < 2 ^ 64) : n.toUInt64.toNat = n := by
    simp only [Nat.toUInt64_eq, UInt64.toNat_ofNat']; exact Nat.mod_eq_of_lt h
  have hta := toNat_of a (by omega)
  have htb := toNat_of b (by omega)
  have hsp := toNat_of (format.expWidth + format.fracWidth) (by omega)
  have hfp := toNat_of format.fracWidth (by omega)
  have pow_of (k : Nat) (hk : k < 64) (hk' : k.toUInt64.toNat = k) :
      (((1 : UInt64) <<< k.toUInt64)).toNat = 2 ^ k := by
    rw [UInt64.toNat_shiftLeft, hk', Nat.mod_eq_of_lt hk]
    simp only [UInt64.toNat_one, Nat.one_shiftLeft]
    exact Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) hk)
  have hT := pow_of _ hS hsp
  have hP := pow_of _ (by omega) hfp
  have hT1 : (((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64) - 1).toNat =
      2 ^ (format.expWidth + format.fracWidth) - 1 := by
    rw [UInt64.toNat_sub_of_le _ _ (by
      rw [UInt64.le_iff_toNat_le, hT]; simpa using Nat.one_le_two_pow), hT]
    rfl
  have hsa : (a.toUInt64 >>> (format.expWidth + format.fracWidth).toUInt64).toNat =
      a >>> (format.expWidth + format.fracWidth) := by
    rw [UInt64.toNat_shiftRight, hta, hsp, Nat.mod_eq_of_lt hS]
  have hsb : (b.toUInt64 >>> (format.expWidth + format.fracWidth).toUInt64).toNat =
      b >>> (format.expWidth + format.fracWidth) := by
    rw [UInt64.toNat_shiftRight, htb, hsp, Nat.mod_eq_of_lt hS]
  have hma : (a.toUInt64 &&&
      ((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64) - 1).toNat =
      a % 2 ^ (format.expWidth + format.fracWidth) := by
    rw [UInt64.toNat_and, hta, hT1, Nat.and_two_pow_sub_one_eq_mod]
  have hmb : (b.toUInt64 &&&
      ((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64) - 1).toNat =
      b % 2 ^ (format.expWidth + format.fracWidth) := by
    rw [UInt64.toNat_and, htb, hT1, Nat.and_two_pow_sub_one_eq_mod]
  have hTmax : 2 ^ (format.expWidth + format.fracWidth) ≤ 2 ^ 63 :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have hmaT := Nat.mod_lt a (Nat.two_pow_pos (format.expWidth + format.fracWidth))
  have hmbT := Nat.mod_lt b (Nat.two_pow_pos (format.expWidth + format.fracWidth))
  have hPT : 2 ^ format.fracWidth ≤ 2 ^ (format.expWidth + format.fracWidth) :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have hadd (M : UInt64) (hM : M.toNat < 2 ^ (format.expWidth + format.fracWidth)) :
      ((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64 + M).toNat =
        2 ^ (format.expWidth + format.fracWidth) + M.toNat := by
    rw [UInt64.toNat_add, hT]; exact Nat.mod_eq_of_lt (by omega)
  have hsub (M : UInt64) (hM : M.toNat < 2 ^ (format.expWidth + format.fracWidth)) :
      ((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64 - M).toNat =
        2 ^ (format.expWidth + format.fracWidth) - M.toNat := by
    rw [UInt64.toNat_sub_of_le _ _ (by rw [UInt64.le_iff_toNat_le, hT]; omega), hT]
  have hinf : (((1 : UInt64) <<< (format.expWidth + format.fracWidth).toUInt64) -
      (1 : UInt64) <<< format.fracWidth.toUInt64).toNat =
      2 ^ (format.expWidth + format.fracWidth) - 2 ^ format.fracWidth := by
    rw [UInt64.toNat_sub_of_le _ _ (by rw [UInt64.le_iff_toNat_le, hT, hP]; omega), hT, hP]
  unfold compareCodeFast.word compareCodeFast
  simp only [compareCodeFast.twoPow_eq]
  have hsa1 : a >>> (format.expWidth + format.fracWidth) ≤ 1 := by
    rw [Nat.shiftRight_eq_div_pow]
    have : a < 2 ^ (format.expWidth + format.fracWidth) * 2 := by rw [← Nat.pow_succ]; exact ha
    exact Nat.lt_succ_iff.1 (Nat.div_lt_of_lt_mul this)
  have hsb1 : b >>> (format.expWidth + format.fracWidth) ≤ 1 := by
    rw [Nat.shiftRight_eq_div_pow]
    have : b < 2 ^ (format.expWidth + format.fracWidth) * 2 := by rw [← Nat.pow_succ]; exact hb
    exact Nat.lt_succ_iff.1 (Nat.div_lt_of_lt_mul this)
  have hT0 : 2 ^ (format.expWidth + format.fracWidth) =
      2 ^ format.expWidth * 2 ^ format.fracWidth := Nat.pow_add 2 _ _
  have hm1 : (2 ^ format.expWidth - 2) * 2 ^ format.fracWidth =
      2 ^ (format.expWidth + format.fracWidth) - 2 * 2 ^ format.fracWidth := by
    rw [Nat.sub_mul, ← hT0]
  have hm2 : (2 ^ format.expWidth - 1) * 2 ^ format.fracWidth =
      2 ^ (format.expWidth + format.fracWidth) - 2 ^ format.fracWidth := by
    rw [Nat.sub_mul, ← hT0, Nat.one_mul]
  have hPE : 4 ≤ 2 ^ format.expWidth := by
    calc 4 = 2 ^ 2 := rfl
      _ ≤ 2 ^ format.expWidth := Nat.pow_le_pow_right (by decide) hE
  have hPF : 2 ≤ 2 ^ format.fracWidth := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ format.fracWidth := Nat.pow_le_pow_right (by decide) hF
  have hTP : 4 * 2 ^ format.fracWidth ≤ 2 ^ (format.expWidth + format.fracWidth) := by
    rw [hT0]; exact Nat.mul_le_mul_right _ hPE
  cases henc : format.encoding <;>
    simp only [henc, KernelPath.negZeroNaN, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq,
      UInt64.lt_iff_toNat_lt, beq_iff_eq, ← UInt64.toNat_inj, bne_iff_ne, ne_eq,
      UInt64.toNat_zero, apply_ite UInt64.toNat, hadd _ (hma ▸ hmaT), hadd _ (hmb ▸ hmbT),
      hsub _ (hma ▸ hmaT), hsub _ (hmb ▸ hmbT), hinf, hT1, hma, hmb, hsa, hsb, hm1, hm2,
      Nat.and_two_pow_sub_one_eq_mod, clamped_mul, Bool.cond_eq_ite, Nat.beq_eq] <;>
    generalize a >>> (format.expWidth + format.fracWidth) = sa at * <;>
    generalize b >>> (format.expWidth + format.fracWidth) = sb at * <;>
    generalize a % 2 ^ (format.expWidth + format.fracWidth) = ma at * <;>
    generalize b % 2 ^ (format.expWidth + format.fracWidth) = mb at * <;>
    generalize 2 ^ (format.expWidth + format.fracWidth) = T at * <;>
    generalize 2 ^ format.fracWidth = P at * <;>
    generalize 2 ^ format.expWidth = Q at * <;>
    clear hta htb hsp hfp hT hP hT1 hsa hsb hma hmb hadd hsub hinf toNat_of pow_of h64 hT0 <;>
    (rw [key_of_le hsa1, key_of_le hsb1]
     refine code_of_flags ?_ ?_ _ _ <;>
       simp only [Nat.zero_mul, Nat.one_mul, Nat.add_zero, Bool.false_eq_true] <;>
       constructor <;> intro h <;> first | omega | exact h.elim)

/-- `x < y` when FloatLib's comparison of the encodings gives "less". -/
theorem lt_iff_compareCode (x y : Value) :
    x < y ↔ KernelPath.compareCode format (ExecFloat.Binary.toNatBits x)
      (ExecFloat.Binary.toNatBits y) = 0 := by
  rw [ExecFloat.Binary.lt_iff_compareLess, ExecFloat.compareLess,
    ExecFloat.Binary.compare_eq_compare_toModel, ← KernelPath.compareCode_eq,
    KernelPath.decodeOrdering_beq_lt, Nat.beq_eq]
  rfl

/-- `x ≤ y` when FloatLib's comparison of the encodings gives "less" or "equal". -/
theorem le_iff_compareCode (x y : Value) :
    x ≤ y ↔ KernelPath.compareCode format (ExecFloat.Binary.toNatBits x)
      (ExecFloat.Binary.toNatBits y) ≤ 1 := by
  rw [ExecFloat.Binary.le_iff_compareLessEqual, ExecFloat.compareLessEqual,
    ExecFloat.Binary.compare_eq_compare_toModel, ← KernelPath.compareCode_eq, ← Nat.ble_eq]
  unfold ExecFloat.Binary.toNatBits
  generalize KernelPath.compareCode .. = c
  rcases c with _ | _ | _ | c <;> rfl

/-- FloatLib's comparison code of two configured values, `KernelPath.compareCode` of their
encodings (`0` less, `1` equal, `2` greater, `3` unordered): on `UInt64` words for a format of at
most 64 bits (`compareCodeFast.word`) and by `compareCodeFast` otherwise. -/
@[inline] def compareValues (x y : Value) : Nat :=
  if format.bitWidth ≤ 64 then
    compareCodeFast.word format (ExecFloat.Binary.toNatBits x).toUInt64
      (ExecFloat.Binary.toNatBits y).toUInt64
  else compareCodeFast format (ExecFloat.Binary.toNatBits x) (ExecFloat.Binary.toNatBits y)

/-- `compareValues` is FloatLib's comparison code of the encodings, in every format. -/
theorem compareValues_eq (x y : Value) :
    compareValues x y = KernelPath.compareCode format (ExecFloat.Binary.toNatBits x)
      (ExecFloat.Binary.toNatBits y) := by
  rw [compareCode_eq_compareCodeFast]
  unfold compareValues
  split
  · exact compareCodeFast.word_eq ‹_› (Model.toNatBits_lt_two_pow _)
      (Model.toNatBits_lt_two_pow _)
  · rfl

/-- The comparison code of two configured values decodes to FloatLib's comparison of their
models. -/
theorem decodeOrdering_compareValues (x y : Value) :
    KernelPath.decodeOrdering (compareValues x y) =
      Model.compare (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y) := by
  rw [compareValues_eq]
  exact KernelPath.compareCode_eq _ _

/-- `x < y` decided on the encodings by `compareValues`. -/
def decidableLtFast (x y : Value) : Decidable (x < y) :=
  decidable_of_iff (compareValues x y = 0) (by
    rw [compareValues_eq]; exact (lt_iff_compareCode x y).symm)

/-- `x ≤ y` decided on the encodings by `compareValues`. -/
def decidableLeFast (x y : Value) : Decidable (x ≤ y) :=
  decidable_of_iff (compareValues x y ≤ 1) (by
    rw [compareValues_eq]; exact (le_iff_compareCode x y).symm)

/-- Compiled code decides `x < y` by `decidableLtFast`. -/
@[csimp] theorem instDecidableLtFamily_eq_decidableLtFast :
    @ExecFloat.Binary.instDecidableLtFamily = @decidableLtFast := by
  funext format plan code codec x y
  exact Subsingleton.elim _ _

/-- Compiled code decides `x ≤ y` by `decidableLeFast`. -/
@[csimp] theorem instDecidableLeFamily_eq_decidableLeFast :
    @ExecFloat.Binary.instDecidableLeFamily = @decidableLeFast := by
  funext format plan code codec x y
  exact Subsingleton.elim _ _

/-- FloatLib's comparison of configured values (`ExecFloat.Binary.instComparisonFamily`), on their
encodings: the order that `compareValues` codes. -/
@[instance_reducible] def comparisonFast :
    ExecFloat.Comparison (Configured.Family format code plan) where
  compare x y := KernelPath.decodeOrdering (compareValues x y)

/-- Compiled code compares configured values, and decides `==`, by `comparisonFast`. -/
@[csimp] theorem instComparisonFamily_eq_comparisonFast :
    @ExecFloat.Binary.instComparisonFamily = @comparisonFast := by
  funext format plan code codec
  unfold comparisonFast ExecFloat.Binary.instComparisonFamily
  congr
  funext x y
  exact (decodeOrdering_compareValues x y).symm

/-- IEEE `maximum` (`larger`) or `minimum` (FloatLib's `max` or `min`) on the encodings: the greater
or the lesser operand by `compareValues`; of two operands that compare equal, `y` where the sign of
`x` is `larger`, so `max (-0) (+0)` is `+0` and `min (+0) (-0)` is `-0`; and FloatLib's
`Model.maximum` or `Model.minimum` where an operand is a NaN. -/
def extremumFast (larger : Bool) (x y : Value) : Value :=
  match compareValues x y with
  | 0 => if larger then y else x
  | 1 => if ExecFloat.Binary.signBit x == larger then y else x
  | 2 => if larger then x else y
  | _ => ExecFloat.ModelCodec.liftBinary (Model := Model format) (plan := plan)
      (fun x y => if larger then Model.maximum x y else Model.minimum x y) x y

/-- Two models with an ordered comparison are not NaNs. -/
private theorem not_isNaN_of_compare_eq_some {x y : Model format} {o : Ordering}
    (h : Model.compare x y = some o) : Model.isNaN x = false ∧ Model.isNaN y = false := by
  have hnone : ¬(Model.isNaN x = true ∨ Model.isNaN y = true) := fun hn => by
    rw [(Model.compare_eq_none_iff x y).2 hn] at h; cases h
  constructor <;> cases h : Model.isNaN _ <;> simp_all

/-- `extremumFast` is FloatLib's `max` where `larger` and its `min` otherwise, IEEE `maximum` and
`minimum`, in every format. -/
theorem extremumFast_eq (larger : Bool) (x y : Value) :
    extremumFast larger x y = if larger then max x y else min x y := by
  apply ExecFloat.Binary.toModel_inj.1
  have hext : ExecFloat.Binary.toModel (if larger then max x y else min x y) =
      if larger then Model.maximum (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
      else Model.minimum (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y) := by
    cases larger <;> simp [ExecFloat.Binary.toModel_max, ExecFloat.Binary.toModel_min]
  rw [hext]
  have hc := decodeOrdering_compareValues x y
  unfold extremumFast
  generalize compareValues x y = c at hc
  generalize hx : ExecFloat.Binary.toModel x = mx at hc hext ⊢
  generalize hy : ExecFloat.Binary.toModel y = my at hc hext ⊢
  have hs : ExecFloat.Binary.signBit x = Model.signBit mx := by
    simp only [ExecFloat.Binary.signBit, hx]
  rcases c with _ | _ | _ | c
  · obtain ⟨hnx, hny⟩ := not_isNaN_of_compare_eq_some hc.symm
    rw [Model.maximum_eq_ite_totalOrder _ _ hnx hny, Model.minimum_eq_ite_totalOrder _ _ hnx hny,
      Model.totalOrder_of_compare_eq_lt hc.symm]
    cases larger <;> simp [hx, hy]
  · obtain ⟨hnx, hny⟩ := not_isNaN_of_compare_eq_some hc.symm
    by_cases hz : Model.isZero mx = true ∧ Model.isZero my = true
    · rw [Model.maximum_of_isZero hz.1 hz.2, Model.minimum_of_isZero hz.1 hz.2, hs]
      have ex := Model.eq_zero_of_isZero hz.1
      have ey := Model.eq_zero_of_isZero hz.2
      cases larger <;> cases hsx : Model.signBit mx <;>
        simp only [beq_self_eq_true, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte,
          beq_iff_eq, Bool.true_and, Bool.false_and, Bool.true_or, Bool.false_or, hx, hy] <;>
        first | exact ey | exact ex.trans (by rw [hsx])
    · have hxy := Model.eq_of_compare_eq_some_eq hc.symm hz
      subst hxy
      rw [Model.maximum_eq_ite_totalOrder _ _ hnx hny, Model.minimum_eq_ite_totalOrder _ _ hnx hny]
      have : x = y := ExecFloat.Binary.toModel_inj.1 (hx.trans hy.symm)
      subst this
      cases larger <;> simp [hx]
  · obtain ⟨hnx, hny⟩ := not_isNaN_of_compare_eq_some hc.symm
    rw [Model.maximum_eq_ite_totalOrder _ _ hnx hny, Model.minimum_eq_ite_totalOrder _ _ hnx hny,
      Model.totalOrder_eq_false_of_compare_eq_gt hc.symm]
    cases larger <;> simp [hx, hy]
  · show ExecFloat.Binary.toModel (ExecFloat.ModelCodec.liftBinary _ x y) = _
    rw [← hx, ← hy]
    exact ExecFloat.ModelCodec.decode_liftBinary _ x y

/-- IEEE `maximum` on the encodings, `extremumFast true`. -/
@[instance_reducible] def maxFast : Max Value := ⟨extremumFast true⟩

/-- IEEE `minimum` on the encodings, `extremumFast false`. -/
@[instance_reducible] def minFast : Min Value := ⟨extremumFast false⟩

/-- Compiled code takes FloatLib's `max` of configured values by `extremumFast true`. -/
@[csimp] theorem instMaxFamily_eq_maxFast : @ExecFloat.Binary.instMaxFamily = @maxFast := by
  funext format plan code codec
  show Max.mk _ = Max.mk _
  congr
  funext x y
  exact (extremumFast_eq true x y).symm

/-- Compiled code takes FloatLib's `min` of configured values by `extremumFast false`. -/
@[csimp] theorem instMinFamily_eq_minFast : @ExecFloat.Binary.instMinFamily = @minFast := by
  funext format plan code codec
  show Min.mk _ = Min.mk _
  congr
  funext x y
  exact (extremumFast_eq false x y).symm

/--
C's `nextafter`, which `torch.nextafter` (PyTorch 2.8 docs) and StableHLO's `next_after` follow: a
quiet NaN (the sum of the operands) where either is a NaN, `y` where `x == y` (so
`nextafter (-0) (+0)` is `+0`), and otherwise FloatLib's IEEE 754-2019 `nextUp` or `nextDown` of
`x` toward `y`, subnormals included.

We wrote it by hand from C99 7.12.11.3 (WG14 N1256), and its NaN result `x + y` is the one glibc's
`nextafterf` returns. PyTorch 2.8.0's CPU kernel calls `std::nextafter` in its scalar loop and
SLEEF's `nextafter` in the vectorized loop it runs on AVX2 and AVX-512 CPUs.
-/
def nextafter (x y : Value) : Value :=
  if ExecFloat.Binary.isNaN x || ExecFloat.Binary.isNaN y then x + y
  else if x == y then y
  else if x < y then ExecFloat.Binary.nextUp x else ExecFloat.Binary.nextDown x

end ConfiguredBinary

/-- FloatLib's `rootn x 3`, IEEE 754-2019 `rootn(x, 3)`: in an IEEE format, at a finite input
with a finite result, the real cube root rounded once (`toReal_rootn_eq_roundAt`). -/
instance configuredBinaryCbrt : Cbrt Value := ⟨(ExecFloat.Binary.rootn · 3)⟩

/-- C's `nextafter`, `ConfiguredBinary.nextafter`. -/
instance configuredBinaryNextAfter : NextAfter Value := ⟨ConfiguredBinary.nextafter⟩

/-- IEEE 754-2019's `fusedMultiplyAdd` (5.4.1), FloatLib's `ExecFloat.Binary.fma` with the default
attribute: the selected kernel `ExecFloat.fma`, whose capability computes FloatLib's
`Configured.Spec.fma` (`ConfiguredBinary.toModel_fma`), so the exact `x × y + z` rounded once to
nearest-even (`ConfiguredBinary.toReal_fma`), and a NaN where an operand is one or where an infinity
meets a zero in the product or opposite infinities meet in the sum (7.2). The reference itself
computes the same words through FloatLib's model. -/
instance configuredBinaryFMA : FMA Value := ⟨fun x y z => ExecFloat.Binary.fma x y z⟩

namespace ConfiguredBinary

/-- The configured fused multiply-add decodes to FloatLib's `Model.Spec.fma` of the decoded
operands. -/
theorem toModel_fma (x y z : Value) :
    ExecFloat.Binary.toModel (FMA.fma x y z) =
      Model.Spec.fma (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
        (ExecFloat.Binary.toModel z) := by
  change ExecFloat.Binary.toModel (ExecFloat.fma x y z) = _
  rw [ExecFloat.Proof.fma_eq_spec, ExecFloat.Spec.fma, ExecFloat.Fma.spec,
    ExecFloat.Capability.HasSpec.spec_eq (spec := Configured.Spec.fma)]
  simp [Configured.Spec.fma, ExecFloat.Binary.toModel, Configured.Family.toModel]

/-- In an IEEE format, a finite fused multiply-add is the exact `x y + z` rounded once to
nearest-even. -/
theorem toReal_fma (x y z : Value) (hresult : ExecFloat.Binary.isFinite (FMA.fma x y z) = true)
    (hformat : format.isIEEE = true) :
    ExecFloat.Binary.toReal (FMA.fma x y z) = Model.roundAt format
      (ExecFloat.Binary.toReal x * ExecFloat.Binary.toReal y + ExecFloat.Binary.toReal z) := by
  have h := Model.toReal_fma_eq_roundAt (ExecFloat.Binary.toModel x)
    (ExecFloat.Binary.toModel y) (ExecFloat.Binary.toModel z) hformat
    (by simpa only [ExecFloat.Binary.isFinite, toModel_fma, ← Model.Proof.fma_eq_spec]
      using hresult)
  simpa only [ExecFloat.Binary.toReal, toModel_fma, ← Model.Proof.fma_eq_spec] using h

end ConfiguredBinary

/-- FloatLib's complete interchange word of `format.bitWidth` bits, a bijection with the values. -/
instance configuredBinaryBits : Bits Value where
  toBits_ofBits b := congrArg Model.bits (ExecFloat.Binary.toModel_ofModel ⟨b⟩)

/--
The `Context` of any configured binary format, as a tensor and model scalar.

The default safeguard is the class default, the rational `1 / 1000000` rounded once by `ratCast`,
which the instance writes out because it checks that rounding for zero. A coarse format that
rounds it to zero uses its smallest positive subnormal (encoding word `1`): exponent width `3` and
fraction width `2` give `1/16`, and the minimal default-bias format with widths `2` and `1` gives
`1/2`. Such a large safeguard can materially change a guarded formula. It is a nonzero default,
neither machine epsilon nor an error bound, and callers should choose tolerances for their format
and problem.
-/
instance configuredBinaryContext : Context Value where
  natCast n := ExecFloat.Binary.ofModel (Model.ofRat format (n : Rat))
  ratCast value := ExecFloat.Binary.ofModel (Model.ofRat format value)
  sqrtNat := ConfiguredBinary.sqrtNat
  divNat := ConfiguredBinary.divNat
  pow := ExecFloat.Binary.pow
  defaultEpsilon :=
    let candidate : Value := ExecFloat.Binary.ofModel
      (Model.ofRat format (1 / 1000000 : Rat))
    if ExecFloat.Binary.isZero candidate then ExecFloat.Binary.ofNatBits 1 else candidate
  decidableGT := fun x y => inferInstanceAs (Decidable (x > y))
  -- The exact values; an infinity or a NaN has none, and only `+∞` is above a draw's unit.
  unitBelow d x := Numeric.unitBelowModel d (ExecFloat.Binary.toModel x)
  unitCut := ⟨fun x => Numeric.unitCutModel (ExecFloat.Binary.toModel x),
    fun _ d _ => Numeric.unitCutModel_keeps _ d⟩
  binary64Tables := true
  log1p x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.logp1 x
    else Numeric.log1p x
  expm1 x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expm1 x
    else Numeric.expm1 x
  expm1x x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expm1x x
    else Numeric.expm1 x - x
  expMul x w := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expMul x w
    else MathFunctions.exp x * w
  mulDiv := Numeric.mulDiv
  copysign := ExecFloat.Binary.copySign
  hypot := ExecFloat.Binary.hypot
  isNaN := ExecFloat.Binary.isNaN
  isInf := ExecFloat.Binary.isInfinite
  quietNaN x := ExecFloat.Binary.ofModel (Model.quietNaN (ExecFloat.Binary.toModel x))
  tan := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.tan
  exp2 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.exp2
  log2 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    (ConfiguredBinary.Elementary.logb 2 ·)
  log10 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    (ConfiguredBinary.Elementary.logb 10 ·)
  asinh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.asinh
  acosh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.acosh
  atanh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.atanh

/-- `configuredBinaryContext` with the addition, subtraction, multiplication and division `add`,
`sub`, `mul` and `div` in place of its own, such as the kernels that instance search finds at a
closed format. -/
@[instance_reducible] def configuredBinaryContextWith (add sub mul div : Value → Value → Value) :
    Context Value :=
  { configuredBinaryContext with add, sub, mul, div }

/-- Operations that decode to FloatLib's model operations at nearest-even leave the configured
context as it is. -/
theorem configuredBinaryContextWith_eq {add sub mul div : Value → Value → Value}
    (hadd : ∀ x y, ExecFloat.Binary.toModel (add x y) =
      Model.add (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y))
    (hsub : ∀ x y, ExecFloat.Binary.toModel (sub x y) =
      Model.sub (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y))
    (hmul : ∀ x y, ExecFloat.Binary.toModel (mul x y) =
      Model.mul (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y))
    (hdiv : ∀ x y, ExecFloat.Binary.toModel (div x y) =
      Model.div (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)) :
    configuredBinaryContextWith add sub mul div = configuredBinaryContext := by
  have ha : add = (· + ·) := funext fun x => funext fun y => ExecFloat.Binary.toModel_inj.1
    ((hadd x y).trans (ExecFloat.Binary.toModel_add x y .nearest).symm)
  have hs : sub = (· - ·) := funext fun x => funext fun y => ExecFloat.Binary.toModel_inj.1
    ((hsub x y).trans (ExecFloat.Binary.toModel_sub x y .nearest).symm)
  have hm : mul = (· * ·) := funext fun x => funext fun y => ExecFloat.Binary.toModel_inj.1
    ((hmul x y).trans (ExecFloat.Binary.toModel_mul x y .nearest).symm)
  have hd : div = (· / ·) := funext fun x => funext fun y => ExecFloat.Binary.toModel_inj.1
    ((hdiv x y).trans (ExecFloat.Binary.toModel_div x y .nearest).symm)
  subst ha hs hm hd
  rfl

namespace ConfiguredBinary

/-- A configured power decodes to `Model.pow` of the decoded operands. -/
theorem toModel_hPow (base exponent : Value) :
    ExecFloat.Binary.toModel (base ^ exponent : Value) =
      Model.pow (ExecFloat.Binary.toModel base) (ExecFloat.Binary.toModel exponent) :=
  ExecFloat.Binary.toModel_pow base exponent

/-! ## Correctly rounded transcendentals

Operators reach these functions through their `Context`. For an IEEE descriptor, each is
FloatLib's correctly rounded function. -/

/-- The exponential is FloatLib's correctly rounded one. -/
theorem exp_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    MathFunctions.exp (self := Context.toMathFunctions) x =
      ExecFloat.Binary.CorrectlyRounded.exp x :=
  ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE x

/-- The logarithm is FloatLib's correctly rounded one. -/
theorem log_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    MathFunctions.log (self := Context.toMathFunctions) x =
      ExecFloat.Binary.CorrectlyRounded.log x :=
  ExecFloat.Binary.CorrectlyRounded.mathFunctions_log_of_isIEEE x

/-- `log1p` is FloatLib's correctly rounded `logp1`, which rounds `log (1 + x)` once. -/
theorem log1p_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.log1p x = ExecFloat.Binary.CorrectlyRounded.logp1 x :=
  ite_eq_left hformat

/-- `expm1` is FloatLib's correctly rounded one, which rounds `exp x - 1` once. -/
theorem expm1_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.expm1 x = ExecFloat.Binary.CorrectlyRounded.expm1 x :=
  ite_eq_left hformat

/-- `expm1x` is FloatLib's correctly rounded one, which rounds `exp x - 1 - x` once. -/
theorem expm1x_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.expm1x x = ExecFloat.Binary.CorrectlyRounded.expm1x x :=
  ite_eq_left hformat

/-- `expMul` is FloatLib's `expMul`, which rounds `exp x * w` once. -/
theorem expMul_of_isIEEE (hformat : format.isIEEE = true) (x w : Value) :
    Context.expMul x w = ExecFloat.Binary.CorrectlyRounded.expMul x w :=
  ite_eq_left hformat

end ConfiguredBinary

end TorchLean
