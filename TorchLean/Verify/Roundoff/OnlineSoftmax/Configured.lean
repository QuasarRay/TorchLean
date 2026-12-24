/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.CorrectlyRounded
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.NF
public import TorchLean.Verify.Floats.Rounded
public import TorchLean.Verify.Roundoff.OnlineSoftmax

/-!
# The online softmax schedule at configured values and at rounded reals

The configured values of an IEEE format have the error laws of
`TorchLean.Verify.Roundoff.OnlineSoftmax` with nearest-even rounding and the correctly rounded
exponential (`ErrorLaws.configured`), and so have the rounded reals of a format on its grid
(`ErrorLaws.rounded`); both exponentials are one rounding of the real one (`round_exp_error`).
`onlineAverage_error` and `onlineAverage_blocks_error` are the configured instances of the bounds.
FlashAttention, for example, stores the weights in `bfloat16` for the matrix product while the
normalizer sums them in the working format, which is `roundSum = id` with `round = roundTo low`
(`roundTo`, `roundTo_contract`).

`onlineAverage_stored_error` compares the computation at the configured values with the exact sums
of the weights it stores (`storedStep`, `StoredInvariant`) instead of the exact weights, for any
`roundSum` and `round` with `|round x - roundSum x| ≤ δ roundSum x + ηs`: the output is within a
closed-form bound of `β z`, with `z` in the range `[lo, hi]` of the values and `|β - 1| ≤ δ + N ηs`.
Its exponents are `u (B + 2 T)` and `u (B + 1 + 2 T)` for every partition, with no shift term, since
the shifts are those of the stored weights. Summing the stored weights gives `β = 1`
(`onlineAverage_stored_error_of_eq`, `onlineAverage_roundTo_error`): the output is within the bound
of a point of `[lo, hi]`, the values' convex hull when `lo` and `hi` are their extremes, so constant
values are kept up to that bound. FlashAttention's algorithm meets the contract with the unit
roundoff and underflow allowance of `low` (`onlineAverage_id_roundTo_error`), so its output is
`β z` up to the bound, with `z ∈ [lo, hi]` and `|β - 1| ≤ uL + N ηL`.
`stored_closed_form_le_of_bounds` evaluates these bounds from upper bounds on their exponentials
and powers.

The stored-weight bounds are proved by hand from an invariant over all the keys seen
(`StoredInvariant`), stated with the termwise allowances of `TermwiseError`.
-/

@[expose] public section

namespace TorchLean.Softmax.Online

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open Softmax (onlineStep onlineAverage)
open TorchLean.Roundoff (toReal_foldl_maximum)

section Configured
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- In an IEEE format the scalar dictionary's exponential is the correctly rounded one. -/
theorem mathFunctions_exp_eq (hformat : format.isIEEE = true) :
    (MathFunctions.exp : Value → Value) = fun x => ExecFloat.Binary.CorrectlyRounded.exp x :=
  funext fun x => ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE x hformat

/-- The configured values of an IEEE format satisfy the laws, with FloatLib's rounding. -/
noncomputable def ErrorLaws.configured (hformat : format.isIEEE = true) : ErrorLaws Value where
  val := ExecFloat.Binary.toReal
  fin := ExecFloat.Binary.isFinite
  round := Model.roundAt format
  u := Model.unitRoundoffAt format
  η := Model.underflowErrorAt format
  maxFinite := Model.toReal (Model.posMaxFinite format)
  u_pos := Model.unitRoundoffAt_pos format
  u_lt_one := Model.unitRoundoffAt_lt_one format
  η_pos := Model.underflowErrorAt_pos format
  one_le_maxFinite := Model.one_le_toReal_posMaxFinite format
  round_error r := Model.mixedError_roundAt format r
  round_nonpos h := Model.roundAt_nonpos format h
  round_zero := Model.roundAt_zero format
  fin_zero := ExecFloat.Binary.isFinite_zero
  val_zero := ExecFloat.Binary.toReal_zero
  add_finite hx hy bound range := ExecFloat.Binary.isFinite_add_of_mixedError hx hy bound range
  add_rounding _ _ h := ExecFloat.Binary.add_rounding h
  sub_finite hx hy bound range := ExecFloat.Binary.isFinite_sub_of_mixedError hx hy bound range
  sub_rounding _ _ h := ExecFloat.Binary.sub_rounding h
  sub_eq_round _ _ h := ExecFloat.Binary.toReal_sub_eq_roundAt h
  mul_finite hx hy bound range := ExecFloat.Binary.isFinite_mul_of_mixedError hx hy bound range
  mul_rounding _ _ h := ExecFloat.Binary.mul_rounding h
  mul_finite_of_mem_Icc hs hx h01 :=
    ExecFloat.Binary.isFinite_mul_of_mixedError hs hx (.refl _) (by
      simp only [one_mul, add_zero, abs_mul]
      calc |ExecFloat.Binary.toReal _| * |ExecFloat.Binary.toReal _|
          ≤ 1 * |ExecFloat.Binary.toReal _| := by
            gcongr; rw [abs_of_nonneg h01.1]; exact h01.2
        _ ≤ _ := by simpa using ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hx)
  mul_of_abs_eq_one_left hx hy h := ExecFloat.Binary.toReal_mul_of_abs_toReal_eq_one_left hx hy h
  div_finite {x y x₀ r a} hx hy hy0 bound range := by
    have hzero : ExecFloat.Binary.isZero y = false := by
      rcases h : ExecFloat.Binary.isZero y
      · rfl
      · exact absurd ((ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hy).mp h) hy0
    exact ExecFloat.Binary.isFinite_div_of_mixedError hx hy hzero bound range
  div_rounding _ hy h := ExecFloat.Binary.div_rounding hy h
  maximum hx hy :=
    ⟨TorchLean.Roundoff.isFinite_maximum hx hy, TorchLean.Roundoff.toReal_maximum hx hy⟩
  context_fin h := TorchLean.Roundoff.context_isFinite_of_isFinite h
  exp_error {x} hx hx0 := by
    have hlt : Real.exp (ExecFloat.Binary.toReal x) <
        Model.Transcendentals.Certified.overflowThreshold format :=
      (Real.exp_le_one_iff.mpr hx0).trans_lt
        (Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat)
    rw [mathFunctions_exp_eq hformat,
      ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt hx hlt (budget := {})]
    exact ⟨ExecFloat.Binary.CorrectlyRounded.isFinite_exp hx hlt (budget := {}),
      round_exp_error hx0 (Model.mixedError_roundAt format)
        fun h => Model.roundAt_mem_Icc_zero_one format h⟩
  exp_zero {x} hx hx0 := by
    have hlt : Real.exp (ExecFloat.Binary.toReal x) <
        Model.Transcendentals.Certified.overflowThreshold format := by
      rw [hx0, Real.exp_zero]
      exact Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat
    rw [mathFunctions_exp_eq hformat,
      ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt hx hlt (budget := {}), hx0,
      Real.exp_zero, Model.roundAt_one format]

local notation "u" => Model.unitRoundoffAt format
local notation "η" => Model.underflowErrorAt format
local notation "maxFinite" => Model.toReal (Model.posMaxFinite format)

/-- The weight `exp (s - m)` of a key with score `s` against the running maximum `m`. -/
noncomputable def weight (m : ℝ) (e : Value × Value) : ℝ :=
  Real.exp (ExecFloat.Binary.toReal e.1 - m)

/-- For finite `x ≤ m` with `|x - m| ≤ maxFinite`, the rounded exponential of the rounded
difference `x - m` is finite, lies in `[0, 1]` and differs from `exp (x - m)` by at most
`exp (x - m) * (exp (u * (m - x) + u) - 1) + η`. -/
theorem exp_sub_error
    (hformat : format.isIEEE = true) {x m : Value}
    (hx : ExecFloat.Binary.isFinite x = true) (hm : ExecFloat.Binary.isFinite m = true)
    (hle : ExecFloat.Binary.toReal x ≤ ExecFloat.Binary.toReal m)
    (hrange : |ExecFloat.Binary.toReal x - ExecFloat.Binary.toReal m| ≤ maxFinite) :
    ExecFloat.Binary.isFinite (ExecFloat.Binary.CorrectlyRounded.exp (x - m)) = true ∧
      ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (x - m)) ∈ Set.Icc 0 1 ∧
      |ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (x - m)) -
          Real.exp (ExecFloat.Binary.toReal x - ExecFloat.Binary.toReal m)| ≤
        Real.exp (ExecFloat.Binary.toReal x - ExecFloat.Binary.toReal m) *
          (Real.exp (u * (ExecFloat.Binary.toReal m - ExecFloat.Binary.toReal x) + u) - 1) + η := by
  have h := (ErrorLaws.configured hformat).exp_sub_error hx hm hle hrange
  rw [mathFunctions_exp_eq hformat] at h
  exact h

/-- Online softmax over any partition of the keys into blocks of at most `B` keys, in any IEEE
format and with weights rounded by `round` with relative error `uL` and absolute error `ηL` on
`[0, 1]`, is finite and within `(1 + u) (Eo + |O / S| El) / (S - El) + u |O / S| + η` of the
softmax average `O / S`. It needs finite inputs, scores bounded by `K` with `2 K ≤ maxFinite`,
values bounded by `V`, `El < S` and the range conditions. `El` and `Eo` give each key's weight the
relative allowance `exp (u * (M - s) + c) - 1`, with `c` of `B + 3 T - 1` units in `El` and
`B + 3 T` units plus `uL` in `Eo` for `T` blocks, plus underflow residuals. -/
theorem onlineAverage_error (hformat : format.isIEEE = true) (round : Value → Value) {uL ηL : ℝ}
    (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1 ∧
        |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal x| ≤
          uL * |ExecFloat.Binary.toReal x| + ηL)
    (start : Value) (blocks : List (List (Value × Value))) {K V : ℝ} {B : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let N := blocks.flatten.length
    let T := blocks.length
    let M := blocks.flatten.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal start)
    let S := (blocks.flatten.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := (blocks.flatten.map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    let El := (blocks.flatten.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (blocks.flatten.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        |ExecFloat.Binary.toReal e.2| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + (u * (B + 3 * T) + uL)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V)
    (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 3 * T) + uL) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V) ≤
      maxFinite →
    El < S → (|O| + Eo) / (S - El) ≤ maxFinite →
    ExecFloat.Binary.isFinite
        (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id round start
          blocks) =
      true ∧
      |ExecFloat.Binary.toReal
          (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id round start
            blocks) -
        O / S| ≤ (1 + u) * ((Eo + |O / S| * El) / (S - El)) + u * |O / S| + η := by
  have h := (ErrorLaws.configured hformat).onlineAverage_error round huL hηL hround start blocks
    hK hV hstart hstartK hB hkeys
  rw [mathFunctions_exp_eq hformat] at h
  exact h

/-- Online softmax over blocks of `B` keys, started at the first key's score, is finite in any IEEE
format and within `(1 + u) (V (ao + al + ρl) + ρo) / (1 - al - ρl) + u V + η` of the softmax
average, given `2 K u ≤ 1`, `al + ρl < 1` and the range conditions. Here `T = ⌈N / B⌉`,
`al = (exp cl - 1) + 2 u exp cl log N` with `cl = u * (B + 3 T - 1)`, `ao` is the same expression
in `co = u * (B + 3 T) + uL`, and `ρl` and `ρo` are underflow residuals. -/
theorem onlineAverage_blocks_error (hformat : format.isIEEE = true) (round : Value → Value)
    {uL ηL : ℝ} (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1 ∧
        |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal x| ≤
          uL * |ExecFloat.Binary.toReal x| + ηL)
    {B : ℕ} (hB : 0 < B) (first : Value × Value) (rest : List (Value × Value)) {K V : ℝ}
    (hK : 2 * K ≤ maxFinite) (hKu : 2 * K * u ≤ 1) (hV : 0 ≤ V)
    (hkeys : ∀ e ∈ first :: rest, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let N := (first :: rest).length
    let T := (N + B - 1) / B
    let M := (first :: rest).foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal first.1)
    let S := ((first :: rest).map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := ((first :: rest).map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    let al := (Real.exp (u * (B + 3 * T - 1)) - 1) +
      2 * u * Real.exp (u * (B + 3 * T - 1)) * Real.log N
    let ao := (Real.exp (u * (B + 3 * T) + uL) - 1) +
      2 * u * Real.exp (u * (B + 3 * T) + uL) * Real.log N
    let ρl := T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let ρo := T * residualGrowth u η ^ T *
      blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V)
    (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 3 * T) + uL) + ρo ≤ maxFinite →
    al + ρl < 1 → (V + V * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    ExecFloat.Binary.isFinite (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x)
        id round first.1 (List.toChunks B (first :: rest))) = true ∧
      |ExecFloat.Binary.toReal (onlineAverage
          (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id round first.1
          (List.toChunks B (first :: rest))) - O / S| ≤
        (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η := by
  have h := (ErrorLaws.configured hformat).onlineAverage_blocks_error round huL hηL hround hB
    first rest hK hKu hV hkeys
  rw [mathFunctions_exp_eq hformat] at h
  exact h

/-- Round a value to the format `low` and read it back in the working format: the value a weight
takes when it is stored in `low` for the matrix product, as FlashAttention stores its
probabilities in `bfloat16` or `binary16`. -/
def roundTo (low : FloatFormat) (x : Value) : Value :=
  Configured.Family.ofModel
    (Model.cast low format (Model.cast format low (ExecFloat.Binary.toModel x)))

/-- Storing a finite value in `[0, 1]` in an IEEE format `low` whose grid the working format
contains is finite and decodes to `Model.roundAt low` of the value. -/
theorem toReal_roundTo (hformat : format.isIEEE = true) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent) {x : Value}
    (hx : ExecFloat.Binary.isFinite x = true) (h01 : ExecFloat.Binary.toReal x ∈ Set.Icc 0 1) :
    ExecFloat.Binary.isFinite (roundTo low x) = true ∧
      ExecFloat.Binary.toReal (roundTo low x) = Model.roundAt low (ExecFloat.Binary.toReal x) := by
  set m := ExecFloat.Binary.toModel x
  have hm : Model.isFinite m = true := hx
  have hreal : ExecFloat.Binary.toReal x = Model.toReal m := rfl
  rw [hreal] at h01 ⊢
  have habs : |Model.toReal m| ≤ 1 := by rw [abs_of_nonneg h01.1]; exact h01.2
  have hy : Model.isFinite (Model.cast format low m) = true :=
    Model.isFinite_cast_of_abs_toReal_le_posMaxFinite m hlow hm
      (habs.trans (Model.one_le_toReal_posMaxFinite low))
  have hyv := Model.cast_eq_roundAt hlow m hy
  have hy01 := Model.roundAt_mem_Icc_zero_one low h01
  rw [← hyv] at hy01
  have hz : Model.isFinite (Model.cast low format (Model.cast format low m)) = true :=
    Model.isFinite_cast_of_abs_toReal_le_posMaxFinite _ hformat hy
      ((by rw [abs_of_nonneg hy01.1]; exact hy01.2 : _ ≤ (1 : ℝ)).trans
        (Model.one_le_toReal_posMaxFinite format))
  have hzv := Model.cast_exact_of_gridExtension _ hformat hfrac hmin hz
  constructor
  · change Model.isFinite (Configured.Family.toModel (Configured.Family.ofModel _)) = true
    rw [Configured.Family.toModel_ofModel]; exact hz
  · change Model.toReal (Configured.Family.toModel (Configured.Family.ofModel _)) = _
    rw [Configured.Family.toModel_ofModel, hzv, hyv]

/-- Storing a weight in an IEEE format `low` whose grid the working format contains meets the
weight-rounding contract of `onlineAverage_error` with `uL` and `ηL` the unit roundoff and
underflow allowance of `low`. -/
theorem roundTo_contract (hformat : format.isIEEE = true) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent) (x : Value)
    (hx : ExecFloat.Binary.isFinite x = true) (h01 : ExecFloat.Binary.toReal x ∈ Set.Icc 0 1) :
    ExecFloat.Binary.isFinite (roundTo low x) = true ∧
      ExecFloat.Binary.toReal (roundTo low x) ∈ Set.Icc 0 1 ∧
      |ExecFloat.Binary.toReal (roundTo low x) - ExecFloat.Binary.toReal x| ≤
        Model.unitRoundoffAt low * |ExecFloat.Binary.toReal x| + Model.underflowErrorAt low := by
  obtain ⟨hfin, hval⟩ := toReal_roundTo hformat hlow hfrac hmin hx h01
  refine ⟨hfin, ?_, ?_⟩
  · rw [hval]; exact Model.roundAt_mem_Icc_zero_one low h01
  · rw [hval]; exact Model.abs_roundAt_sub_le_unitRoundoffAt low _

/-- The decoded weight `f (exp (s - m))` the computation stores for a key with score `s` against
the running maximum `m`. -/
noncomputable def storedWeight (f : Value → Value) (m : Value) (e : Value × Value) : ℝ :=
  ExecFloat.Binary.toReal (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)))

/-- The exact sums of the weights the computation stores: the running maximum and decoded scale
of `onlineStep`, the sums `L` of the weights `roundSum` and `W` of the weights `round`,
and the sum `O` of the weights `round` times the values, combined in exact arithmetic. -/
noncomputable def storedStep (roundSum round : Value → Value) (state : Value × ℝ × ℝ × ℝ)
    (block : List (Value × Value)) : Value × ℝ × ℝ × ℝ :=
  let m := block.foldl (fun m e => Context.maximum m e.1) state.1
  let scale := ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (state.1 - m))
  (m, scale * state.2.1 + (block.map (storedWeight roundSum m)).sum,
    scale * state.2.2.1 + (block.map (storedWeight round m)).sum,
    scale * state.2.2.2 +
      (block.map fun e => storedWeight round m e * ExecFloat.Binary.toReal e.2).sum)

/-- If `x` and `r` are within `Xa (exp c - 1) + ρ` and `Ra (exp cb - 1) + ρb` of exact sums `X`
and `R` with `|X| ≤ Xa` and `|R| ≤ Ra`, the rounded update `scale * x + r` is finite and within
`(scale Xa + Ra) (exp C - 1)` plus a residual of `scale * X + R`. Here `C` is any exponent at least
`c + 2 u` and `cb + u`, so the earlier allowance gains `2 u` in its exponent and the block's `u`. -/
theorem uniform_combine_error (hformat : format.isIEEE = true) {scale x r : Value}
    {X Xa R Ra c cb C ρ ρb : ℝ}
    (hsf : ExecFloat.Binary.isFinite scale = true)
    (hs01 : ExecFloat.Binary.toReal scale ∈ Set.Icc 0 1)
    (hx : ExecFloat.Binary.isFinite x = true)
    (hxe : |ExecFloat.Binary.toReal x - X| ≤ Xa * (Real.exp c - 1) + ρ) (hX : |X| ≤ Xa)
    (hr : ExecFloat.Binary.isFinite r = true)
    (hre : |ExecFloat.Binary.toReal r - R| ≤ Ra * (Real.exp cb - 1) + ρb) (hR : |R| ≤ Ra)
    (hc : 0 ≤ c) (hcb : 0 ≤ cb) (hC : c + 2 * u ≤ C) (hCb : cb + u ≤ C) (hρ : 0 ≤ ρ)
    (hρb : 0 ≤ ρb)
    (hrange : (ExecFloat.Binary.toReal scale * Xa + Ra) * Real.exp C +
      (1 + u) * ((1 + u) * ρ + η + ρb) ≤ maxFinite) :
    ExecFloat.Binary.isFinite (scale * x + r) = true ∧
      |ExecFloat.Binary.toReal (scale * x + r) - (ExecFloat.Binary.toReal scale * X + R)| ≤
        (ExecFloat.Binary.toReal scale * Xa + Ra) * (Real.exp C - 1) +
          (1 + u) * ((1 + u) * ρ + η + ρb) := by
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos format).le
  set α := ExecFloat.Binary.toReal scale with hα
  have hXa : 0 ≤ Xa := (abs_nonneg _).trans hX
  have hRa : 0 ≤ Ra := (abs_nonneg _).trans hR
  have hexpu : 1 + u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  have hxmax := ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hx
  have hmulFinite : ExecFloat.Binary.isFinite (scale * x) = true :=
    ExecFloat.Binary.isFinite_mul_of_mixedError hsf hx (.refl _) (by
      simp only [one_mul, add_zero, abs_mul]
      calc |α| * |ExecFloat.Binary.toReal x| ≤ 1 * |ExecFloat.Binary.toReal x| := by
            gcongr; rw [abs_of_nonneg hs01.1]; exact hs01.2
        _ ≤ _ := by simpa using hxmax)
  have hmul := (ExecFloat.Binary.mul_rounding hmulFinite).bound
  -- the product against the exact scaled sum
  have hz : |α * ExecFloat.Binary.toReal x - α * X| ≤ α * (Xa * (Real.exp c - 1) + ρ) := by
    rw [← mul_sub, abs_mul, abs_of_nonneg hs01.1]; exact mul_le_mul_of_nonneg_left hxe hs01.1
  have hαX : |α * X| ≤ α * Xa := by
    rw [abs_mul, abs_of_nonneg hs01.1]; exact mul_le_mul_of_nonneg_left hX hs01.1
  have hec : 0 ≤ Real.exp c - 1 := by linarith [Real.one_le_exp hc]
  have h2 : |α * ExecFloat.Binary.toReal x| ≤ α * Xa * Real.exp c + α * ρ := by
    have h := abs_add_le (α * ExecFloat.Binary.toReal x - α * X) (α * X)
    simp only [sub_add_cancel] at h
    have : α * (Xa * (Real.exp c - 1) + ρ) + α * Xa = α * Xa * Real.exp c + α * ρ := by ring
    linarith
  have hp : |ExecFloat.Binary.toReal (scale * x) - α * X| ≤
      α * Xa * (Real.exp (c + u) - 1) + (1 + u) * ρ + η := by
    have h3 : (1 + u) * Real.exp c ≤ Real.exp (c + u) := by
      rw [Real.exp_add, mul_comm]
      exact mul_le_mul_of_nonneg_left hexpu (Real.exp_pos c).le
    have h4 : 0 ≤ α * Xa := mul_nonneg hs01.1 hXa
    have h5 : α * ρ ≤ ρ := mul_le_of_le_one_left hρ hs01.2
    have h6 : u * |α * ExecFloat.Binary.toReal x| ≤ u * (α * Xa * Real.exp c + α * ρ) :=
      mul_le_mul_of_nonneg_left h2 hu
    have h7 : α * Xa * ((1 + u) * Real.exp c) ≤ α * Xa * Real.exp (c + u) :=
      mul_le_mul_of_nonneg_left h3 h4
    have h8 : u * (α * ρ) ≤ u * ρ := mul_le_mul_of_nonneg_left h5 hu
    calc |ExecFloat.Binary.toReal (scale * x) - α * X|
        ≤ |ExecFloat.Binary.toReal (scale * x) - α * ExecFloat.Binary.toReal x| +
          |α * ExecFloat.Binary.toReal x - α * X| := abs_sub_le _ _ _
      _ ≤ u * |α * ExecFloat.Binary.toReal x| + η + α * (Xa * (Real.exp c - 1) + ρ) :=
          add_le_add hmul hz
      _ ≤ _ := by nlinarith
  -- the sum before its rounding
  have hecb : 0 ≤ Real.exp cb - 1 := by linarith [Real.one_le_exp hcb]
  have hCu : Real.exp (c + u) ≤ Real.exp (C - u) := Real.exp_le_exp.mpr (by linarith)
  have hCb' : Real.exp cb ≤ Real.exp (C - u) := Real.exp_le_exp.mpr (by linarith)
  have hρm : 0 ≤ (1 + u) * ρ + η + ρb := by positivity
  have hsum : |(ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r) - (α * X + R)| ≤
      (α * Xa + Ra) * (Real.exp (C - u) - 1) + ((1 + u) * ρ + η + ρb) := by
    have h1 := abs_add_le (ExecFloat.Binary.toReal (scale * x) - α * X)
      (ExecFloat.Binary.toReal r - R)
    have h2 : α * Xa * (Real.exp (c + u) - 1) ≤ α * Xa * (Real.exp (C - u) - 1) :=
      mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg hs01.1 hXa)
    have h3 : Ra * (Real.exp cb - 1) ≤ Ra * (Real.exp (C - u) - 1) :=
      mul_le_mul_of_nonneg_left (by linarith) hRa
    have e1 : (ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r) - (α * X + R) =
        (ExecFloat.Binary.toReal (scale * x) - α * X) + (ExecFloat.Binary.toReal r - R) := by ring
    have e2 : (α * Xa + Ra) * (Real.exp (C - u) - 1) =
        α * Xa * (Real.exp (C - u) - 1) + Ra * (Real.exp (C - u) - 1) := by ring
    rw [e1, e2]
    linarith
  have hZ : |α * X + R| ≤ α * Xa + Ra := (abs_add_le _ _).trans (add_le_add hαX hR)
  have hsumabs : |ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r| ≤
      (α * Xa + Ra) * Real.exp (C - u) + ((1 + u) * ρ + η + ρb) := by
    have h := abs_add_le (ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r -
      (α * X + R)) (α * X + R)
    simp only [sub_add_cancel] at h
    have : (α * Xa + Ra) * (Real.exp (C - u) - 1) + (α * Xa + Ra) =
        (α * Xa + Ra) * Real.exp (C - u) := by ring
    linarith
  have hαXR : 0 ≤ α * Xa + Ra := add_nonneg (mul_nonneg hs01.1 hXa) hRa
  have hrange' : (α * Xa + Ra) * Real.exp (C - u) + ((1 + u) * ρ + η + ρb) ≤ maxFinite := by
    refine le_trans ?_ hrange
    have h1 : (α * Xa + Ra) * Real.exp (C - u) ≤ (α * Xa + Ra) * Real.exp C :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) hαXR
    have h2 : (1 + u) * ρ + η + ρb ≤ (1 + u) * ((1 + u) * ρ + η + ρb) :=
      le_mul_of_one_le_left hρm (by linarith)
    linarith
  have haddFinite : ExecFloat.Binary.isFinite (scale * x + r) = true :=
    ExecFloat.Binary.isFinite_add_of_mixedError hmulFinite hr (.refl _)
      (by simpa using hsumabs.trans hrange')
  refine ⟨haddFinite, ?_⟩
  have hadd := (ExecFloat.Binary.add_rounding haddFinite).bound
  have hround : |ExecFloat.Binary.toReal (scale * x + r) -
      (ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r)| ≤
      u * ((α * Xa + Ra) * Real.exp (C - u) + ((1 + u) * ρ + η + ρb)) := by
    have := mul_le_mul_of_nonneg_left hsumabs hu
    simp only [add_zero] at hadd
    linarith
  have hfin : (1 + u) * Real.exp (C - u) ≤ Real.exp C := by
    calc (1 + u) * Real.exp (C - u) ≤ Real.exp u * Real.exp (C - u) :=
          mul_le_mul_of_nonneg_right hexpu (Real.exp_pos _).le
      _ = Real.exp C := by rw [← Real.exp_add]; ring_nf
  have hfin' : (α * Xa + Ra) * ((1 + u) * Real.exp (C - u)) ≤ (α * Xa + Ra) * Real.exp C :=
    mul_le_mul_of_nonneg_left hfin hαXR
  have := abs_sub_le (ExecFloat.Binary.toReal (scale * x + r))
    (ExecFloat.Binary.toReal (scale * x) + ExecFloat.Binary.toReal r) (α * X + R)
  have e3 : u * ((α * Xa + Ra) * Real.exp (C - u) + ((1 + u) * ρ + η + ρb)) +
      ((α * Xa + Ra) * (Real.exp (C - u) - 1) + ((1 + u) * ρ + η + ρb)) =
      (α * Xa + Ra) * ((1 + u) * Real.exp (C - u)) - (α * Xa + Ra) +
        (1 + u) * ((1 + u) * ρ + η + ρb) := by ring
  have e4 : (α * Xa + Ra) * (Real.exp C - 1) = (α * Xa + Ra) * Real.exp C - (α * Xa + Ra) := by
    ring
  linarith

/-- Facts about one block's stored weights: the running maximum stays finite and bounded, its
decoded scale lies in `[0, 1]`, and so do the decoded stored weights of both sums. -/
theorem storedStep_weights (hformat : format.isIEEE = true) (roundSum round : Value → Value)
    (hroundSum : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (roundSum x) = true ∧
        ExecFloat.Binary.toReal (roundSum x) ∈ Set.Icc 0 1)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1)
    {m : Value} {block : List (Value × Value)} {K : ℝ} (hK : 2 * K ≤ maxFinite)
    (hm : ExecFloat.Binary.isFinite m = true) (hmK : |ExecFloat.Binary.toReal m| ≤ K)
    (hblock : ∀ e ∈ block, ExecFloat.Binary.isFinite e.1 = true ∧
      |ExecFloat.Binary.toReal e.1| ≤ K) :
    let m' := block.foldl (fun m e => Context.maximum m e.1) m
    ExecFloat.Binary.isFinite m' = true ∧ |ExecFloat.Binary.toReal m'| ≤ K ∧
      ExecFloat.Binary.toReal m ≤ ExecFloat.Binary.toReal m' ∧
      (∀ e ∈ block, ExecFloat.Binary.toReal e.1 ≤ ExecFloat.Binary.toReal m') ∧
      ExecFloat.Binary.isFinite (ExecFloat.Binary.CorrectlyRounded.exp (m - m')) = true ∧
      ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (m - m')) ∈ Set.Icc 0 1 ∧
      ∀ e ∈ block,
        ExecFloat.Binary.isFinite (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m')) = true ∧
        ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m')) ∈
          Set.Icc 0 1 ∧
        ExecFloat.Binary.isFinite (roundSum (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m'))) =
          true ∧
        ExecFloat.Binary.toReal (roundSum (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m'))) ∈
          Set.Icc 0 1 ∧
        ExecFloat.Binary.isFinite (round (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m'))) =
          true ∧
        ExecFloat.Binary.toReal (round (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m'))) ∈
          Set.Icc 0 1 := by
  intro m'
  obtain ⟨hm'f, hm'val⟩ := toReal_foldl_maximum Prod.fst block m hm (fun e he => (hblock e he).1)
  have hmm' : ExecFloat.Binary.toReal m ≤ ExecFloat.Binary.toReal m' := by
    rw [hm'val]; exact TorchLean.List.le_foldl_max_init block _ _
  have hm'block : ∀ e ∈ block, ExecFloat.Binary.toReal e.1 ≤ ExecFloat.Binary.toReal m' := by
    intro e he; rw [hm'val]
    exact TorchLean.List.le_foldl_max_of_mem block
        (fun e : Value × Value => ExecFloat.Binary.toReal e.1) he
  have hm'K : |ExecFloat.Binary.toReal m'| ≤ K := by
    rw [hm'val]; exact abs_foldl_max_le _ block _ hmK (fun e he => (hblock e he).2)
  have hsub (x : Value) (hx : |ExecFloat.Binary.toReal x| ≤ K) :
      |ExecFloat.Binary.toReal x - ExecFloat.Binary.toReal m'| ≤ maxFinite := by
    have := abs_sub (ExecFloat.Binary.toReal x) (ExecFloat.Binary.toReal m')
    linarith
  obtain ⟨hsf, hs01, -⟩ := exp_sub_error hformat hm hm'f hmm' (hsub m hmK)
  refine ⟨hm'f, hm'K, hmm', hm'block, hsf, hs01, fun e he => ?_⟩
  obtain ⟨hpf, hp01, -⟩ := exp_sub_error hformat (hblock e he).1 hm'f (hm'block e he)
    (hsub e.1 (hblock e he).2)
  exact ⟨hpf, hp01, (hroundSum _ hpf hp01).1, (hroundSum _ hpf hp01).2, (hround _ hpf hp01).1,
    (hround _ hpf hp01).2⟩

/-- For finite `x` and `m` with equal real values, the rounded exponential of `x - m` is finite
and decodes to exactly one. -/
theorem toReal_exp_sub_eq_one (hformat : format.isIEEE = true) {x m : Value}
    (hx : ExecFloat.Binary.isFinite x = true) (hm : ExecFloat.Binary.isFinite m = true)
    (hrange : |ExecFloat.Binary.toReal x - ExecFloat.Binary.toReal m| ≤ maxFinite)
    (heq : ExecFloat.Binary.toReal x = ExecFloat.Binary.toReal m) :
    ExecFloat.Binary.isFinite (ExecFloat.Binary.CorrectlyRounded.exp (x - m)) = true ∧
      ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (x - m)) = 1 := by
  have hdf : ExecFloat.Binary.isFinite (x - m) = true :=
    ExecFloat.Binary.isFinite_sub_of_mixedError hx hm (.refl _) (by simpa using hrange)
  have hd0 : ExecFloat.Binary.toReal (x - m) = 0 := by
    rw [ExecFloat.Binary.toReal_sub_eq_roundAt hdf, heq, sub_self, Model.roundAt_zero]
  have hthr : Real.exp (ExecFloat.Binary.toReal (x - m)) <
      Model.Transcendentals.Certified.overflowThreshold format := by
    rw [hd0, Real.exp_zero]
    exact Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat
  refine ⟨ExecFloat.Binary.CorrectlyRounded.isFinite_exp hdf hthr, ?_⟩
  rw [ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt hdf hthr, hd0, Real.exp_zero,
    Model.roundAt_one]

/-- If each stored weight `f (exp (s - m))` of a block is finite with decoded value in `[0, 1]`,
their rounded left-to-right sum is finite and within relative error `exp (u * block.length) - 1`
of the exact sum of the stored weights. -/
theorem foldl_storedWeight_error (hformat : format.isIEEE = true) (f : Value → Value)
    {m : Value} {block : List (Value × Value)}
    (hw : ∀ e ∈ block, ExecFloat.Binary.isFinite
      (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) = true ∧
        storedWeight f m e ∈ Set.Icc 0 1)
    (hrange : (block.length : ℝ) * Real.exp (u * block.length) ≤ maxFinite) :
    ExecFloat.Binary.isFinite (block.foldl
      (fun acc e => acc + f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) 0) = true ∧
      |ExecFloat.Binary.toReal (block.foldl
        (fun acc e => acc + f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) 0) -
        (block.map (storedWeight f m)).sum| ≤
        (block.map (storedWeight f m)).sum * (Real.exp (u * block.length) - 1) := by
  have h := (ErrorLaws.configured hformat).foldl_add_error
    (fun e => f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)))
    (storedWeight f m) (fun _ => 0) (fun _ => 1) 0 1 0 le_rfl block [] 0 0 0 le_rfl le_rfl
    ExecFloat.Binary.isFinite_zero (by simp [TermwiseError, ErrorLaws.configured])
    (fun e he => by
      have h := (hw e (by simpa using he)).2
      exact ⟨h.1, by simpa using h.2, by simp⟩)
    (fun e he => ⟨(hw e he).1, by simp [TermwiseError, storedWeight, ErrorLaws.configured]⟩)
    (by simpa [ErrorLaws.configured] using hrange)
  refine ⟨h.1, ?_⟩
  have h' := h.2.abs_sub_le (c := u * block.length) (fun _ _ => by simp [ErrorLaws.configured])
  simpa [ErrorLaws.configured] using h'

/-- With stored weights finite in `[0, 1]` and finite values bounded by `V`, the rounded
left-to-right sum of a block's products `f (exp (s - m)) * v` is finite and within
`V W (exp (u + u * block.length) - 1) + (1 + u) ^ block.length * (block.length * η)` of the exact
sum, where `W` is the exact sum of the stored weights. -/
theorem foldl_storedWeight_mul_error (hformat : format.isIEEE = true) (f : Value → Value)
    {m : Value} {block : List (Value × Value)} {V : ℝ}
    (hw : ∀ e ∈ block, ExecFloat.Binary.isFinite
      (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) = true ∧
        storedWeight f m e ∈ Set.Icc 0 1 ∧ ExecFloat.Binary.isFinite e.2 = true ∧
        |ExecFloat.Binary.toReal e.2| ≤ V)
    (hrange : (block.length : ℝ) * V * Real.exp (u + u * block.length) +
      (1 + u) ^ block.length * (block.length * η) ≤ maxFinite) :
    ExecFloat.Binary.isFinite (block.foldl
      (fun acc e => acc + f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2) 0) = true ∧
      |ExecFloat.Binary.toReal (block.foldl
        (fun acc e => acc + f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2) 0) -
        (block.map fun e => storedWeight f m e * ExecFloat.Binary.toReal e.2).sum| ≤
        V * (block.map (storedWeight f m)).sum * (Real.exp (u + u * block.length) - 1) +
          (1 + u) ^ block.length * (block.length * η) := by
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos format).le
  have hterms : ∀ e ∈ block, ExecFloat.Binary.isFinite
      (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2) = true ∧
      TermwiseError (ExecFloat.Binary.toReal
        (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2)) [e]
        (storedWeight f m) (fun e => ExecFloat.Binary.toReal e.2)
        (fun x => (fun _ => (0 : ℝ)) x + u) η := by
    intro e he
    have hq : ExecFloat.Binary.toReal (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) ∈
        Set.Icc 0 1 := (hw e he).2.1
    have hqf := (hw e he).1
    have hvf := (hw e he).2.2.1
    have hmulf : ExecFloat.Binary.isFinite
        (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2) = true :=
      ExecFloat.Binary.isFinite_mul_of_mixedError hqf hvf (.refl _) (by
        simp only [one_mul, add_zero, abs_mul]
        calc _ ≤ 1 * |ExecFloat.Binary.toReal e.2| := by
              gcongr; rw [abs_of_nonneg hq.1]; exact hq.2
          _ ≤ _ := by simpa using ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hvf)
    refine ⟨hmulf, ?_⟩
    have hb := (ExecFloat.Binary.mul_rounding hmulf).bound
    have hexp : u ≤ Real.exp u - 1 := by linarith [Real.add_one_le_exp u]
    have h0 : 0 ≤ ExecFloat.Binary.toReal
        (f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m))) *
        |ExecFloat.Binary.toReal e.2| := mul_nonneg hq.1 (abs_nonneg _)
    have h1 := mul_le_mul_of_nonneg_left hexp h0
    rw [abs_mul, abs_of_nonneg hq.1] at hb
    simp only [TermwiseError, storedWeight, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, add_zero, zero_add]
    linarith
  have h := (ErrorLaws.configured hformat).foldl_add_error
    (fun e => f (ExecFloat.Binary.CorrectlyRounded.exp (e.1 - m)) * e.2)
    (storedWeight f m) (fun _ => 0) (fun e => ExecFloat.Binary.toReal e.2) u V η hη
    block [] 0 u 0 le_rfl le_rfl ExecFloat.Binary.isFinite_zero
    (by simp [TermwiseError, ErrorLaws.configured])
    (fun e he => by
      have h := hw e (by simpa using he)
      exact ⟨h.2.1.1, by simpa using h.2.1.2, h.2.2.2⟩)
    hterms (by simpa [ErrorLaws.configured] using hrange)
  refine ⟨h.1, ?_⟩
  have h' := h.2.abs_sub_le (c := u + u * block.length) (fun _ _ => by simp [ErrorLaws.configured])
  simp only [List.nil_append, zero_add, ErrorLaws.configured] at h'
  have hWV := sum_map_mul_abs_le block (storedWeight f m) (fun e => ExecFloat.Binary.toReal e.2)
    (fun e he => (hw e he).2.1.1) (fun e he => (hw e he).2.2.2)
  have hexp : 0 ≤ Real.exp (u + u * block.length) - 1 := by
    have := Real.add_one_le_exp (u + u * block.length)
    have : 0 ≤ u * (block.length : ℝ) := mul_nonneg hu (Nat.cast_nonneg _)
    linarith
  have := mul_le_mul_of_nonneg_right hWV hexp
  linarith

/-- The invariant of online softmax after the keys `P` against the exact sums
`shadow = (m, L, W, O)` of its stored weights. The state and `shadow` share a finite running
maximum `m` bounded by `K` and at least every score seen, `L` and `W` lie in `[0, P.length]` with
`|W - L| ≤ δ L + P.length ηs`, and `O` lies in `[lo W, hi W]` with `|O| ≤ V W`. The computed
normalizer and weighted sum are finite and within `L (exp cl - 1) + ρl` and
`V W (exp co - 1) + ρo` of `L` and `O`, and `L, W ≥ 1` once a score seen equals the maximum. -/
def StoredInvariant (P : List (Value × Value)) (state : Value × Value × Value)
    (shadow : Value × ℝ × ℝ × ℝ) (K V lo hi δ ηs cl co ρl ρo : ℝ) : Prop :=
  shadow.1 = state.1 ∧ ExecFloat.Binary.isFinite state.1 = true ∧
    ExecFloat.Binary.isFinite state.2.1 = true ∧ ExecFloat.Binary.isFinite state.2.2 = true ∧
    |ExecFloat.Binary.toReal state.1| ≤ K ∧
    (∀ e ∈ P, ExecFloat.Binary.toReal e.1 ≤ ExecFloat.Binary.toReal state.1) ∧
    0 ≤ shadow.2.1 ∧ shadow.2.1 ≤ P.length ∧ 0 ≤ shadow.2.2.1 ∧ shadow.2.2.1 ≤ P.length ∧
    |shadow.2.2.2| ≤ V * shadow.2.2.1 ∧ lo * shadow.2.2.1 ≤ shadow.2.2.2 ∧
    shadow.2.2.2 ≤ hi * shadow.2.2.1 ∧
    |shadow.2.2.1 - shadow.2.1| ≤ δ * shadow.2.1 + P.length * ηs ∧
    |ExecFloat.Binary.toReal state.2.1 - shadow.2.1| ≤ shadow.2.1 * (Real.exp cl - 1) + ρl ∧
    |ExecFloat.Binary.toReal state.2.2 - shadow.2.2.2| ≤
      V * shadow.2.2.1 * (Real.exp co - 1) + ρo ∧
    ((∃ e ∈ P, ExecFloat.Binary.toReal e.1 = ExecFloat.Binary.toReal state.1) →
      1 ≤ shadow.2.1 ∧ 1 ≤ shadow.2.2.1)

/-- One block step preserves `StoredInvariant`: the allowances of the earlier sums gain `2 u` in
their exponents, while the block's normalizer starts at exponent `u * block.length` and its
weighted sum at `u * (block.length + 1)`. -/
theorem storedStep_invariant (hformat : format.isIEEE = true) (roundSum round : Value → Value)
    {δ ηs : ℝ} (hηs : 0 ≤ ηs)
    (hroundSum : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (roundSum x) = true ∧
        ExecFloat.Binary.toReal (roundSum x) ∈ Set.Icc 0 1)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1)
    (hroundSum_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (roundSum x) = 1)
    (hround_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (round x) = 1)
    (hdiff : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal (roundSum x)| ≤
        δ * ExecFloat.Binary.toReal (roundSum x) + ηs)
    {P block : List (Value × Value)} {state : Value × Value × Value}
    {shadow : Value × ℝ × ℝ × ℝ} {K V lo hi cl co ρl ρo Cl Co ρl' ρo' : ℝ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V)
    (hblock : ∀ e ∈ block, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ V)
    (hinv : StoredInvariant P state shadow K V lo hi δ ηs cl co ρl ρo) (hcl : 0 ≤ cl)
    (hco : 0 ≤ co) (hρl : 0 ≤ ρl) (hρo : 0 ≤ ρo) (hCl : cl + 2 * u ≤ Cl)
    (hCl' : u * block.length + u ≤ Cl) (hCo : co + 2 * u ≤ Co)
    (hCo' : u + u * block.length + u ≤ Co)
    (hρl' : (1 + u) * ((1 + u) * ρl + η) ≤ ρl')
    (hρo' : (1 + u) * ((1 + u) * ρo + η + (1 + u) ^ block.length * (block.length * η)) ≤ ρo')
    (hrangel : ((P.length + block.length : ℕ) : ℝ) * Real.exp Cl + ρl' ≤ maxFinite)
    (hrangeo : ((P.length + block.length : ℕ) : ℝ) * V * Real.exp Co + ρo' ≤ maxFinite) :
    StoredInvariant (P ++ block)
      (onlineStep (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) roundSum round
        state block)
      (storedStep roundSum round shadow block) K V lo hi δ ηs Cl Co ρl' ρo' := by
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos format).le
  obtain ⟨m, l, o⟩ := state
  obtain ⟨ms, L, W, O⟩ := shadow
  obtain ⟨hms, hmf, hlf, hof, hmK, hmP, hL0, hLP, hW0, hWP, hOV, hlo, hhi, hWL, hle, hoe, hatt⟩ :=
    hinv
  simp only at hms hmf hlf hof hmK hmP hL0 hLP hW0 hWP hOV hlo hhi hWL hle hoe hatt
  subst ms
  obtain ⟨hm'f, hm'K, hmm', hm'block, hsf, hs01, hw⟩ := storedStep_weights hformat roundSum round
    hroundSum hround hK hmf hmK (fun e he => ⟨(hblock e he).1, (hblock e he).2.2.1⟩)
  obtain ⟨-, hm'val⟩ := toReal_foldl_maximum Prod.fst block m hmf (fun e he => (hblock e he).1)
  set m' := block.foldl (fun m e => Context.maximum m e.1) m with hm'def
  have hcast : ((P.length + block.length : ℕ) : ℝ) = P.length + block.length := by push_cast; ring
  rw [hcast] at hrangel hrangeo
  have hn : (0 : ℝ) ≤ P.length := Nat.cast_nonneg _
  have hb : (0 : ℝ) ≤ block.length := Nat.cast_nonneg _
  have hub : 0 ≤ u * (block.length : ℝ) := mul_nonneg hu hb
  have hρl'0 : 0 ≤ ρl' := le_trans (by positivity) hρl'
  have hρo'b : (1 + u) ^ block.length * (block.length * η) ≤ ρo' := by
    refine le_trans ?_ hρo'
    have h0 : 0 ≤ (1 + u) * ρo + η := by positivity
    have h1 : 0 ≤ (1 + u) ^ block.length * (block.length * η) := by positivity
    have h2 := le_mul_of_one_le_left (add_nonneg h0 h1) (by linarith : (1 : ℝ) ≤ 1 + u)
    linarith
  -- the block sums
  have hlb := foldl_storedWeight_error hformat roundSum (m := m') (block := block)
    (fun e he => ⟨(hw e he).2.2.1, (hw e he).2.2.2.1⟩) (by
      have h1 : Real.exp (u * block.length) ≤ Real.exp Cl := Real.exp_le_exp.mpr (by linarith)
      have h2 := mul_le_mul (by linarith : (block.length : ℝ) ≤ P.length + block.length) h1
        (Real.exp_pos _).le (by linarith)
      linarith)
  have hob := foldl_storedWeight_mul_error hformat round (m := m') (block := block) (V := V)
    (fun e he => ⟨(hw e he).2.2.2.2.1, (hw e he).2.2.2.2.2, (hblock e he).2.1,
      (hblock e he).2.2.2.2.2⟩) (by
      have h1 : Real.exp (u + u * block.length) ≤ Real.exp Co := Real.exp_le_exp.mpr (by linarith)
      have h2 := mul_le_mul (mul_le_mul_of_nonneg_right
        (by linarith : (block.length : ℝ) ≤ P.length + block.length) hV) h1
        (Real.exp_pos _).le (mul_nonneg (by linarith) hV)
      linarith)
  have ht01 : ∀ e ∈ block, storedWeight roundSum m' e ∈ Set.Icc (0 : ℝ) 1 :=
    fun e he => (hw e he).2.2.2.1
  have hq01 : ∀ e ∈ block, storedWeight round m' e ∈ Set.Icc (0 : ℝ) 1 :=
    fun e he => (hw e he).2.2.2.2.2
  have hObV := sum_map_mul_abs_le block (storedWeight round m')
    (fun e => ExecFloat.Binary.toReal e.2) (fun e he => (hq01 e he).1)
    (fun e he => (hblock e he).2.2.2.2.2)
  have hObI := sum_map_mul_bounds block (storedWeight round m')
    (fun e => ExecFloat.Binary.toReal e.2) (fun e he => (hq01 e he).1)
    (fun e he => ⟨(hblock e he).2.2.2.1, (hblock e he).2.2.2.2.1⟩)
  have hR := rescaled_sums_bounds hs01 hηs hn ⟨hL0, hLP⟩ ⟨hW0, hWP⟩ hOV hlo hhi hWL
    (sum_map_mem_Icc block _ ht01) (sum_map_mem_Icc block _ hq01)
    ((abs_sum_le _ _ (fun e he => (hq01 e he).1)).trans hObV) hObI.1 hObI.2
    (abs_sum_map_sub_le block _ _ (fun e he => hdiff _ (hw e he).1 (hw e he).2.1))
  -- combine with the rescaled sums
  have hl' := uniform_combine_error hformat (ρb := 0) hsf hs01 hlf hle (abs_of_nonneg hL0).le
    hlb.1 (hlb.2.trans_eq (add_zero _).symm)
    (abs_of_nonneg (sum_map_mem_Icc block _ ht01).1).le hcl hub hCl hCl' hρl le_rfl (by
      have h1 := mul_le_mul_of_nonneg_right hR.1.2 (Real.exp_pos Cl).le
      have h2 : (1 + u) * ((1 + u) * ρl + η + 0) ≤ ρl' := by simpa using hρl'
      linarith)
  have ho' := uniform_combine_error hformat hsf hs01 hof hoe hOV hob.1 hob.2
    ((abs_sum_le _ _ (fun e he => (hq01 e he).1)).trans hObV) hco (by positivity) hCo hCo' hρo
    (by positivity) (by
      have h1 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hR.2.1.2 hV)
        (Real.exp_pos Co).le
      linarith)
  -- a block key at the updated maximum has stored weights one
  have hone_block : ∀ e ∈ block, ExecFloat.Binary.toReal e.1 = ExecFloat.Binary.toReal m' →
      1 ≤ (block.map (storedWeight roundSum m')).sum ∧
        1 ≤ (block.map (storedWeight round m')).sum := by
    intro e he heq
    obtain ⟨hpf, hp1⟩ := toReal_exp_sub_eq_one hformat (hblock e he).1 hm'f (by
      have := abs_sub (ExecFloat.Binary.toReal e.1) (ExecFloat.Binary.toReal m')
      linarith [(hblock e he).2.2.1]) heq
    have ht1 : storedWeight roundSum m' e = 1 := hroundSum_one _ hpf hp1
    have hq1 : storedWeight round m' e = 1 := hround_one _ hpf hp1
    exact ⟨ht1 ▸ List.single_le_sum (List.forall_mem_map.mpr fun x hx => (ht01 x hx).1) _
        (List.mem_map_of_mem he),
      hq1 ▸ List.single_le_sum (List.forall_mem_map.mpr fun x hx => (hq01 x hx).1) _
        (List.mem_map_of_mem he)⟩
  have hlen : ((P ++ block).length : ℝ) = P.length + block.length := by simp
  refine ⟨rfl, hm'f, hl'.1, ho'.1, hm'K, fun e he => ?_, hR.1.1, hlen ▸ hR.1.2, hR.2.1.1,
    hlen ▸ hR.2.1.2, hR.2.2.1, hR.2.2.2.1, hR.2.2.2.2.1, hlen ▸ hR.2.2.2.2.2, ?_, ?_, ?_⟩
  · rcases List.mem_append.mp he with he | he
    · exact (hmP e he).trans hmm'
    · exact hm'block e he
  · have h2 : (1 + u) * ((1 + u) * ρl + η + 0) ≤ ρl' := by simpa using hρl'
    exact le_trans hl'.2 (add_le_add le_rfl h2)
  · have e1 : ∀ a b : ℝ, (a * (V * W) + V * b) * (Real.exp Co - 1) =
        V * (a * W + b) * (Real.exp Co - 1) := fun a b => by ring
    exact le_trans ho'.2 (by rw [e1]; exact add_le_add le_rfl hρo')
  · rintro ⟨e, he, heq⟩
    have heq' : ExecFloat.Binary.toReal e.1 = ExecFloat.Binary.toReal m' := heq
    have hL1 := sum_map_mem_Icc block _ ht01
    have hW1 := sum_map_mem_Icc block _ hq01
    have hαL := mul_nonneg hs01.1 hL0
    have hαW := mul_nonneg hs01.1 hW0
    have key : 1 ≤ ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (m - m')) * L +
          (block.map (storedWeight roundSum m')).sum ∧
        1 ≤ ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (m - m')) * W +
          (block.map (storedWeight round m')).sum := by
      by_cases hmeq : ExecFloat.Binary.toReal m = ExecFloat.Binary.toReal m'
      · have hα1 : ExecFloat.Binary.toReal (ExecFloat.Binary.CorrectlyRounded.exp (m - m')) = 1 :=
          (toReal_exp_sub_eq_one hformat hmf hm'f (by
            have := abs_sub (ExecFloat.Binary.toReal m) (ExecFloat.Binary.toReal m')
            linarith) hmeq).2
        rw [hα1]
        rcases List.mem_append.mp he with he | he
        · obtain ⟨h1, h2⟩ := hatt ⟨e, he, heq'.trans hmeq.symm⟩
          constructor <;> linarith
        · obtain ⟨h1, h2⟩ := hone_block e he heq'
          constructor <;> linarith
      · rcases TorchLean.List.foldl_max_eq_init_or_mem block (fun e : Value × Value =>
            ExecFloat.Binary.toReal e.1) (ExecFloat.Binary.toReal m) with h | ⟨e', he', h⟩
        · exact absurd (hm'val.trans h).symm hmeq
        · obtain ⟨h1, h2⟩ := hone_block e' he' (hm'val.trans h).symm
          constructor <;> linarith
    exact key

/-- Folding the block steps from `t` blocks to `T` preserves `StoredInvariant` with the closed-form
allowances `u * (B + 2 t)` and `u * (B + 1 + 2 t)` and residuals `t (1 + u) ^ (2 t) η` and
`t (1 + u) ^ (2 t) (η + (1 + u) ^ B * (B * η))` after `t` blocks of at most `B` keys. -/
theorem foldl_storedStep_invariant (hformat : format.isIEEE = true)
    (roundSum round : Value → Value) {δ ηs : ℝ} (hηs : 0 ≤ ηs)
    (hroundSum : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (roundSum x) = true ∧
        ExecFloat.Binary.toReal (roundSum x) ∈ Set.Icc 0 1)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1)
    (hroundSum_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (roundSum x) = 1)
    (hround_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (round x) = 1)
    (hdiff : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal (roundSum x)| ≤
        δ * ExecFloat.Binary.toReal (roundSum x) + ηs)
    {K V lo hi : ℝ} {B N T : ℕ} (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V)
    (hrangel : (N : ℝ) * Real.exp (u * (B + 2 * T)) + T * (1 + u) ^ (2 * T) * η ≤ maxFinite)
    (hrangeo : (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) +
      T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η)) ≤ maxFinite) :
    ∀ (blocks : List (List (Value × Value))) (P : List (Value × Value))
      (state : Value × Value × Value) (shadow : Value × ℝ × ℝ × ℝ) (t : ℕ),
      t + blocks.length = T → (P ++ blocks.flatten).length ≤ N →
      (∀ block ∈ blocks, block.length ≤ B) →
      (∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
        ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
        lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
        |ExecFloat.Binary.toReal e.2| ≤ V) →
      StoredInvariant P state shadow K V lo hi δ ηs (u * (B + 2 * t)) (u * (B + 1 + 2 * t))
        (t * (1 + u) ^ (2 * t) * η) (t * (1 + u) ^ (2 * t) * (η + (1 + u) ^ B * (B * η))) →
      StoredInvariant (P ++ blocks.flatten)
        (blocks.foldl
          (onlineStep (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) roundSum
            round) state)
        (blocks.foldl (storedStep roundSum round) shadow) K V lo hi δ ηs (u * (B + 2 * T))
        (u * (B + 1 + 2 * T)) (T * (1 + u) ^ (2 * T) * η)
        (T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η)))
  | [], P, state, shadow, t, ht, _, _, _, hinv => by
      -- No block is left, so `t = T`.
      simp only [List.length_nil, add_zero] at ht
      subst ht
      simpa using hinv
  | block :: blocks, P, state, shadow, t, ht, hN, hB, hkeys, hinv => by
      have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
      have hη : 0 ≤ η := (Model.underflowErrorAt_pos format).le
      have htT : t + 1 ≤ T := by simp at ht; omega
      have hbB := hB block (List.mem_cons_self ..)
      have hPN : P.length + block.length ≤ N := by
        have := hN; simp only [List.length_append, List.flatten_cons] at this; omega
      have hT1 : ((t + 1 : ℕ) : ℝ) ≤ T := by exact_mod_cast htT
      have ht0 : (0 : ℝ) ≤ t := Nat.cast_nonneg t
      have hbBr : (block.length : ℝ) ≤ B := by exact_mod_cast hbB
      have hNl : ((P.length + block.length : ℕ) : ℝ) ≤ N := by exact_mod_cast hPN
      have hg1 : (1 : ℝ) ≤ 1 + u := by linarith
      have hpow : (1 + u) ^ (2 * (t + 1)) = (1 + u) ^ 2 * (1 + u) ^ (2 * t) := by ring
      have hpowT : (1 + u) ^ (2 * (t + 1)) ≤ (1 + u) ^ (2 * T) := pow_le_pow_right₀ hg1 (by omega)
      have h1g : 1 + u ≤ (1 + u) ^ 2 * (1 + u) ^ (2 * t) := by
        rw [← hpow]; exact le_self_pow₀ hg1 (by omega)
      have hQb : (1 + u) ^ block.length * (block.length * η) ≤ (1 + u) ^ B * (B * η) :=
        mul_le_mul (pow_le_pow_right₀ hg1 hbB) (mul_le_mul_of_nonneg_right hbBr hη)
          (by positivity) (by positivity)
      have hQ0 : 0 ≤ η + (1 + u) ^ B * (B * η) := by positivity
      have hub := mul_le_mul_of_nonneg_left hbBr hu
      have hut := mul_nonneg hu ht0
      -- One block step takes the invariant from `t` blocks to `t + 1`. Its allowance, residual
      -- and range premises follow from `t + 1 ≤ T` and the block's at most `B` keys.
      have hstep := storedStep_invariant hformat roundSum round hηs hroundSum hround hroundSum_one
        hround_one hdiff (P := P) (block := block) (state := state) (shadow := shadow)
        (Cl := u * (B + 2 * ((t + 1 : ℕ) : ℝ))) (Co := u * (B + 1 + 2 * ((t + 1 : ℕ) : ℝ)))
        (ρl' := ((t + 1 : ℕ) : ℝ) * (1 + u) ^ (2 * (t + 1)) * η)
        (ρo' := ((t + 1 : ℕ) : ℝ) * (1 + u) ^ (2 * (t + 1)) * (η + (1 + u) ^ B * (B * η)))
        hK hV (fun e he => hkeys e (List.mem_flatten.mpr ⟨block, List.mem_cons_self .., he⟩))
        hinv (by positivity) (by positivity) (by positivity) (by positivity)
        (by push_cast; linarith) (by push_cast; linarith) (by push_cast; linarith)
        (by push_cast; linarith)
        (by
          rw [hpow]; push_cast
          have := mul_le_mul_of_nonneg_right h1g hη
          linarith)
        (by
          rw [hpow]; push_cast
          have h2 := mul_le_mul_of_nonneg_left (by linarith : η + (1 + u) ^ block.length *
            (block.length * η) ≤ η + (1 + u) ^ B * (B * η)) (by linarith : (0 : ℝ) ≤ 1 + u)
          have h3 := mul_le_mul_of_nonneg_right h1g hQ0
          linarith)
        (by
          refine le_trans ?_ hrangel
          have h1 : Real.exp (u * (B + 2 * ((t + 1 : ℕ) : ℝ))) ≤ Real.exp (u * (B + 2 * T)) :=
            Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (by linarith) hu)
          have h2 := mul_le_mul hNl h1 (Real.exp_pos _).le (Nat.cast_nonneg N)
          have h3 := mul_le_mul_of_nonneg_right (mul_le_mul hT1 hpowT (by positivity)
            (Nat.cast_nonneg T)) hη
          linarith)
        (by
          refine le_trans ?_ hrangeo
          have h1 : Real.exp (u * (B + 1 + 2 * ((t + 1 : ℕ) : ℝ))) ≤
              Real.exp (u * (B + 1 + 2 * T)) :=
            Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (by linarith) hu)
          have h2 := mul_le_mul (mul_le_mul_of_nonneg_right hNl hV) h1 (Real.exp_pos _).le
            (mul_nonneg (Nat.cast_nonneg N) hV)
          have h3 := mul_le_mul_of_nonneg_right (mul_le_mul hT1 hpowT (by positivity)
            (Nat.cast_nonneg T)) hQ0
          linarith)
      -- The remaining blocks by recursion, from `t + 1`.
      have := foldl_storedStep_invariant hformat roundSum round hηs hroundSum hround hroundSum_one
        hround_one hdiff hK hV hrangel hrangeo blocks (P ++ block) _ _ (t + 1)
        (by simp at ht ⊢; omega) (by simpa [List.flatten_cons, List.append_assoc] using hN)
        (fun x hx => hB x (List.mem_cons_of_mem _ hx))
        (fun e he => hkeys e (by simp only [List.flatten_cons, List.mem_append]; exact Or.inr he))
        hstep
      simpa [List.flatten_cons, List.append_assoc] using this

/-- At the start of the fold, a finite maximum `start` bounded by `K` with empty sums satisfies
`StoredInvariant` for all nonnegative residuals. -/
theorem storedInvariant_nil {start : Value} {K V lo hi δ ηs cl co ρl ρo : ℝ}
    (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K) (hρl : 0 ≤ ρl) (hρo : 0 ≤ ρo) :
    StoredInvariant [] (start, 0, 0) (start, 0, 0, 0) K V lo hi δ ηs cl co ρl ρo :=
  ⟨rfl, hstart, ExecFloat.Binary.isFinite_zero, ExecFloat.Binary.isFinite_zero, hstartK,
    by simp, le_rfl, by simp, le_rfl, by simp, by simp, by simp, by simp, by simp,
    by simpa using hρl, by simpa using hρo, by simp⟩

/-- If a finite normalizer `l` and weighted sum `o` are within `L al + ρl` and `V W ao + ρo` of
exact sums `L, W ≥ 1` and `O ∈ [lo W, hi W]`, with `|W - L| ≤ ε L` and `V W ≤ V' L`, then `o / l`
is finite and within the closed-form bound of `β z`. Here `β z = (W / L) (O / W)`, with
`|β - 1| ≤ ε` and `z ∈ [lo, hi]`. -/
theorem div_stored_error (hformat : format.isIEEE = true) {l o : Value}
    {L W O V V' lo hi ε al ao ρl ρo : ℝ} (hlf : ExecFloat.Binary.isFinite l = true)
    (hof : ExecFloat.Binary.isFinite o = true) (hL1 : 1 ≤ L) (hW1 : 1 ≤ W)
    (hWL : |W - L| ≤ ε * L) (hOV : |O| ≤ V * W) (hVW : V * W ≤ V' * L) (hlo : lo * W ≤ O)
    (hhi : O ≤ hi * W) (hle : |ExecFloat.Binary.toReal l - L| ≤ L * al + ρl)
    (hoe : |ExecFloat.Binary.toReal o - O| ≤ V * W * ao + ρo) (hV' : 0 ≤ V') (hal : 0 ≤ al)
    (hao : 0 ≤ ao) (hρl : 0 ≤ ρl) (hρo : 0 ≤ ρo) (hsmall : al + ρl < 1)
    (hquot : (V' + V' * ao + ρo) / (1 - al - ρl) ≤ maxFinite) :
    ∃ β z : ℝ, z ∈ Set.Icc lo hi ∧ |β - 1| ≤ ε ∧ ExecFloat.Binary.isFinite (o / l) = true ∧
      |ExecFloat.Binary.toReal (o / l) - β * z| ≤
        (1 + u) * ((V' * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V' + η := by
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
  have hLpos : 0 < L := by linarith
  have hWpos : 0 < W := by linarith
  have hL0 : 0 ≤ L := hLpos.le
  have hcf := closed_form_le (O := O) (V := V') (unit := u) (under := η) hL1
    (show L * al + ρl ≤ L * (al + ρl) by linarith [le_mul_of_one_le_left hρl hL1])
    (show V * W * ao + ρo ≤ L * (V' * ao + ρo) by
      linarith [mul_le_mul_of_nonneg_right hVW hao, le_mul_of_one_le_left hρo hL1])
    (hOV.trans hVW) hsmall hal hao hρl hρo hV' hu (by linarith [mul_nonneg hL0 hal])
  have hdiv := (ErrorLaws.configured hformat).div_error hlf hof hle hoe hcf.1 (hcf.2.1.trans hquot)
  refine ⟨W / L, O / W, ⟨(le_div_iff₀ hWpos).mpr hlo, (div_le_iff₀ hWpos).mpr hhi⟩, ?_, hdiv.1,
    ?_⟩
  · have e1 : W / L - 1 = (W - L) / L := by field_simp
    rw [e1, abs_div, abs_of_pos hLpos, div_le_iff₀ hLpos]
    exact hWL
  · have e1 : W / L * (O / W) = O / L := by field_simp
    rw [e1]
    exact hdiv.2.trans hcf.2.2

/-- Online softmax over `T` blocks of at most `B` of `N` keys, whose stored weights meet
`|round x - roundSum x| ≤ δ roundSum x + ηs` on `[0, 1]`, is finite and within the closed-form
bound of `β z`, where `z ∈ [lo, hi]` is the average of the values with the stored weights `round`
and `|β - 1| ≤ δ + N ηs`. -/
theorem onlineAverage_stored_error (hformat : format.isIEEE = true)
    (roundSum round : Value → Value) {δ ηs : ℝ} (hδ : 0 ≤ δ) (hηs : 0 ≤ ηs)
    (hroundSum : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (roundSum x) = true ∧
        ExecFloat.Binary.toReal (roundSum x) ∈ Set.Icc 0 1)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1)
    (hroundSum_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (roundSum x) = 1)
    (hround_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (round x) = 1)
    (hdiff : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 →
      |ExecFloat.Binary.toReal (round x) - ExecFloat.Binary.toReal (roundSum x)| ≤
        δ * ExecFloat.Binary.toReal (roundSum x) + ηs)
    (start : Value) (blocks : List (List (Value × Value))) {K V lo hi : ℝ} {B N T : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ N) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hT : blocks.length = T)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let al := Real.exp (u * (B + 2 * T)) - 1
    let ao := Real.exp (u * (B + 1 + 2 * T)) - 1
    let ρl := T * (1 + u) ^ (2 * T) * η
    let ρo := T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η))
    let V' := V * (1 + δ + N * ηs)
    (N : ℝ) * Real.exp (u * (B + 2 * T)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) + ρo ≤ maxFinite →
    al + ρl < 1 → (V' + V' * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    ∃ β z : ℝ, z ∈ Set.Icc lo hi ∧ |β - 1| ≤ δ + N * ηs ∧
      ExecFloat.Binary.isFinite
        (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) roundSum round
          start blocks) = true ∧
      |ExecFloat.Binary.toReal
          (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) roundSum round
            start blocks) - β * z| ≤
        (1 + u) * ((V' * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V' + η := by
  intro al ao ρl ρo V' hrangel hrangeo hsmall hquot
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos format).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos format).le
  have hinv := foldl_storedStep_invariant hformat roundSum round hηs hroundSum hround
    hroundSum_one hround_one hdiff (B := B) (N := N) (T := T) (lo := lo) (hi := hi) hK hV
    hrangel hrangeo blocks [] (start, 0, 0) (start, 0, 0, 0) 0 (by simp [hT]) (by simpa using hN)
    hB hkeys (storedInvariant_nil hstart hstartK (by positivity) (by positivity))
  generalize blocks.foldl (storedStep roundSum round) (start, 0, 0, 0) = sh at hinv
  obtain ⟨ms, L, W, O⟩ := sh
  obtain ⟨-, hmf, hlf, hof, -, hmP, hL0, -, hW0, -, hOV, hlo, hhi, hWL, hle, hoe, hatt⟩ := hinv
  simp only at hL0 hW0 hOV hlo hhi hWL hle hoe hatt
  -- the final maximum is a score
  have hfst := foldl_onlineStep_fst (fun x => ExecFloat.Binary.CorrectlyRounded.exp x)
    roundSum round blocks (start, 0, 0)
  have hval := (toReal_foldl_maximum Prod.fst blocks.flatten start hstart
    (fun e he => (hkeys e he).1)).2
  rw [← hfst] at hval
  obtain ⟨hL1, hW1⟩ := hatt (by
    rcases TorchLean.List.foldl_max_eq_init_or_mem blocks.flatten (fun e : Value × Value =>
        ExecFloat.Binary.toReal e.1) (ExecFloat.Binary.toReal start) with h | ⟨e, he, h⟩
    · obtain ⟨e, he, hse⟩ := hstart_le
      refine ⟨e, by simpa using he, le_antisymm (hmP e (by simpa using he)) ?_⟩
      rw [hval, h]; exact hse
    · exact ⟨e, by simpa using he, (hval.trans h).symm⟩)
  have hlen := mul_le_mul_of_nonneg_right
    (by simpa using (Nat.cast_le (α := ℝ)).mpr hN :
      (([] ++ blocks.flatten : List (Value × Value)).length : ℝ) ≤ N) hηs
  have hNη := le_mul_of_one_le_left (mul_nonneg (Nat.cast_nonneg N) hηs) hL1
  have hal : 0 ≤ al := by
    have := Real.one_le_exp (by positivity : 0 ≤ u * (B + 2 * T))
    show 0 ≤ Real.exp (u * (B + 2 * T)) - 1; linarith
  have hao : 0 ≤ ao := by
    have := Real.one_le_exp (by positivity : 0 ≤ u * (B + 1 + 2 * T))
    show 0 ≤ Real.exp (u * (B + 1 + 2 * T)) - 1; linarith
  have hWL' : |W - L| ≤ (δ + N * ηs) * L := by linarith
  have hWle : W ≤ L * (1 + δ + N * ηs) := by linarith [(abs_le.mp hWL').2]
  have hVW : V * W ≤ V' * L := by
    have := mul_le_mul_of_nonneg_left hWle hV
    show V * W ≤ V * (1 + δ + N * ηs) * L
    linarith
  exact div_stored_error hformat hlf hof hL1 hW1 hWL' hOV hVW
    hlo hhi hle hoe (by positivity) hal hao (by positivity) (by positivity) hsmall hquot

/-- Online softmax that sums the weights it stores, `roundSum = round`, is finite and within the
closed-form bound of a value `z ∈ [lo, hi]`, the average of the values with the stored weights. -/
theorem onlineAverage_stored_error_of_eq (hformat : format.isIEEE = true) (round : Value → Value)
    (hround : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x ∈ Set.Icc 0 1 → ExecFloat.Binary.isFinite (round x) = true ∧
        ExecFloat.Binary.toReal (round x) ∈ Set.Icc 0 1)
    (hround_one : ∀ x : Value, ExecFloat.Binary.isFinite x = true →
      ExecFloat.Binary.toReal x = 1 → ExecFloat.Binary.toReal (round x) = 1)
    (start : Value) (blocks : List (List (Value × Value))) {K V lo hi : ℝ} {B N T : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ N) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hT : blocks.length = T)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let al := Real.exp (u * (B + 2 * T)) - 1
    let ao := Real.exp (u * (B + 1 + 2 * T)) - 1
    let ρl := T * (1 + u) ^ (2 * T) * η
    let ρo := T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η))
    (N : ℝ) * Real.exp (u * (B + 2 * T)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) + ρo ≤ maxFinite →
    al + ρl < 1 → (V + V * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    ∃ z ∈ Set.Icc lo hi,
      ExecFloat.Binary.isFinite
        (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) round round
          start blocks) = true ∧
      |ExecFloat.Binary.toReal
          (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) round round
            start blocks) - z| ≤
        (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η := by
  intro al ao ρl ρo hrangel hrangeo hsmall hquot
  have hV1 : V * (1 + 0 + N * 0) = V := by ring
  have h := onlineAverage_stored_error hformat round round le_rfl le_rfl hround hround hround_one
    hround_one (fun x _ _ => by simp) start blocks hK hV hstart hstartK hstart_le hN hB hT hkeys
    hrangel hrangeo hsmall (by rw [hV1]; exact hquot)
  obtain ⟨β, z, hz, hβ, hfin, hbound⟩ := h
  have hβ1 : β = 1 := by
    have : |β - 1| ≤ 0 := by simpa using hβ
    linarith [abs_nonpos_iff.mp this]
  refine ⟨z, hz, hfin, ?_⟩
  rw [hβ1, one_mul, hV1] at hbound
  exact hbound

/-- FlashAttention-2's algorithm sums the normalizer from the unrounded weights and stores the
weights in an IEEE format `low` for the weighted sum. Its output is finite and within the
closed-form bound of `β z` with `z ∈ [lo, hi]` and `|β - 1| ≤ uL + N ηL`, where `uL` and `ηL` are
the unit roundoff and underflow allowance of `low`. -/
theorem onlineAverage_id_roundTo_error (hformat : format.isIEEE = true) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent)
    (start : Value) (blocks : List (List (Value × Value))) {K V lo hi : ℝ} {B N T : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ N) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hT : blocks.length = T)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let uL := Model.unitRoundoffAt low
    let ηL := Model.underflowErrorAt low
    let al := Real.exp (u * (B + 2 * T)) - 1
    let ao := Real.exp (u * (B + 1 + 2 * T)) - 1
    let ρl := T * (1 + u) ^ (2 * T) * η
    let ρo := T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η))
    let V' := V * (1 + uL + N * ηL)
    (N : ℝ) * Real.exp (u * (B + 2 * T)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) + ρo ≤ maxFinite →
    al + ρl < 1 → (V' + V' * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    ∃ β z : ℝ, z ∈ Set.Icc lo hi ∧ |β - 1| ≤ uL + N * ηL ∧
      ExecFloat.Binary.isFinite
        (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id (roundTo low)
          start blocks) = true ∧
      |ExecFloat.Binary.toReal
          (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) id (roundTo low)
            start blocks) - β * z| ≤
        (1 + u) * ((V' * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V' + η :=
  onlineAverage_stored_error hformat id (roundTo low) (Model.unitRoundoffAt_pos low).le
    (Model.underflowErrorAt_pos low).le (fun _ hx h01 => ⟨hx, h01⟩)
    (fun x hx h01 => ⟨(roundTo_contract hformat hlow hfrac hmin x hx h01).1,
      (roundTo_contract hformat hlow hfrac hmin x hx h01).2.1⟩)
    (fun _ _ h => h)
    (fun x hx h1 => by
      rw [(toReal_roundTo hformat hlow hfrac hmin hx (by rw [h1]; simp)).2, h1, Model.roundAt_one])
    (fun x hx h01 => by
      have h := (roundTo_contract hformat hlow hfrac hmin x hx h01).2.2
      rw [abs_of_nonneg h01.1] at h
      exact h)
    start blocks hK hV hstart hstartK hstart_le hN hB hT hkeys

/-- Online softmax that stores its weights in an IEEE format `low` whose grid the working format
contains and sums the stored weights is finite and within the closed-form bound of some
`z ∈ [lo, hi]`. -/
theorem onlineAverage_roundTo_error (hformat : format.isIEEE = true) {low : FloatFormat}
    (hlow : low.isIEEE = true) (hfrac : low.fracWidth ≤ format.fracWidth)
    (hmin : format.minSubnormalExponent ≤ low.minSubnormalExponent)
    (start : Value) (blocks : List (List (Value × Value))) {K V lo hi : ℝ} {B N T : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : ExecFloat.Binary.isFinite start = true)
    (hstartK : |ExecFloat.Binary.toReal start| ≤ K)
    (hstart_le : ∃ e ∈ blocks.flatten, ExecFloat.Binary.toReal start ≤ ExecFloat.Binary.toReal e.1)
    (hN : blocks.flatten.length ≤ N) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hT : blocks.length = T)
    (hkeys : ∀ e ∈ blocks.flatten, ExecFloat.Binary.isFinite e.1 = true ∧
      ExecFloat.Binary.isFinite e.2 = true ∧ |ExecFloat.Binary.toReal e.1| ≤ K ∧
      lo ≤ ExecFloat.Binary.toReal e.2 ∧ ExecFloat.Binary.toReal e.2 ≤ hi ∧
      |ExecFloat.Binary.toReal e.2| ≤ V) :
    let al := Real.exp (u * (B + 2 * T)) - 1
    let ao := Real.exp (u * (B + 1 + 2 * T)) - 1
    let ρl := T * (1 + u) ^ (2 * T) * η
    let ρo := T * (1 + u) ^ (2 * T) * (η + (1 + u) ^ B * (B * η))
    (N : ℝ) * Real.exp (u * (B + 2 * T)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 1 + 2 * T)) + ρo ≤ maxFinite →
    al + ρl < 1 → (V + V * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    ∃ z ∈ Set.Icc lo hi,
      ExecFloat.Binary.isFinite
        (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) (roundTo low)
          (roundTo low) start blocks) = true ∧
      |ExecFloat.Binary.toReal
          (onlineAverage (fun x => ExecFloat.Binary.CorrectlyRounded.exp x) (roundTo low)
            (roundTo low) start blocks) - z| ≤
        (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η :=
  onlineAverage_stored_error_of_eq hformat (roundTo low)
    (fun x hx h01 => ⟨(roundTo_contract hformat hlow hfrac hmin x hx h01).1,
      (roundTo_contract hformat hlow hfrac hmin x hx h01).2.1⟩)
    (fun x hx h1 => by
      rw [(toReal_roundTo hformat hlow hfrac hmin hx (by rw [h1]; simp)).2, h1, Model.roundAt_one])
    start blocks hK hV hstart hstartK hstart_le hN hB hT hkeys

end Configured

section Rounded
variable (format : FloatFormat)

open FloatLib.Floats.Formats.Flocq in
/-- A rounded real is on the grid of `format`. -/
noncomputable def onGrid (x : Rounded format) : Bool :=
  @decide (GenericRepresentable binaryRadix (Model.fexpOf format) x.val) (Classical.dec _)

open FloatLib.Floats.Formats.Flocq in
theorem onGrid_iff (x : Rounded format) :
    onGrid format x = true ↔ GenericRepresentable binaryRadix (Model.fexpOf format) x.val := by
  simp [onGrid]

open FloatLib.Floats.Formats.Flocq in
theorem onGrid_ofReal (x : ℝ) : onGrid format (NF.ofReal x : Rounded format) = true :=
  (onGrid_iff format _).2 (Model.genericFormat_roundAt format x)

open FloatLib.Floats.Formats.Flocq in
/-- The rounded reals of every format satisfy the laws on the grid. -/
noncomputable def ErrorLaws.rounded : ErrorLaws (Rounded format) where
  val := (·.val)
  fin := onGrid format
  round := Model.roundAt format
  u := Model.unitRoundoffAt format
  η := Model.underflowErrorAt format
  maxFinite := Model.toReal (Model.posMaxFinite format)
  u_pos := Model.unitRoundoffAt_pos format
  u_lt_one := Model.unitRoundoffAt_lt_one format
  η_pos := Model.underflowErrorAt_pos format
  one_le_maxFinite := Model.one_le_toReal_posMaxFinite format
  round_error r := Model.mixedError_roundAt format r
  round_nonpos h := Model.roundAt_nonpos format h
  round_zero := Model.roundAt_zero format
  fin_zero := (onGrid_iff format _).2 (by rw [Rounded.val_zero]; exact genericRepresentable_zero)
  val_zero := Rounded.val_zero format
  add_finite _ _ _ _ := onGrid_ofReal format _
  add_rounding {x y} hx hy _ := by
    show MixedError (Model.roundAt format (x.val + y.val)) _ _ _
    exact MixedError.of_abs_sub_le_mul (Model.unitRoundoffAt_pos format).le
      (Model.abs_roundAt_add_sub_le_of_genericFormat format ((onGrid_iff format _).1 hx)
        ((onGrid_iff format _).1 hy))
  sub_finite _ _ _ _ := onGrid_ofReal format _
  sub_rounding {x y} hx hy _ := by
    show MixedError (Model.roundAt format (x.val - y.val)) _ _ _
    rw [sub_eq_add_neg]
    exact MixedError.of_abs_sub_le_mul (Model.unitRoundoffAt_pos format).le
      (Model.abs_roundAt_add_sub_le_of_genericFormat format ((onGrid_iff format _).1 hx)
        (genericRepresentable_neg _ ((onGrid_iff format _).1 hy)))
  sub_eq_round _ _ _ := rfl
  mul_finite _ _ _ _ := onGrid_ofReal format _
  mul_rounding _ _ _ := Model.mixedError_roundAt format _
  mul_finite_of_mem_Icc _ _ _ := onGrid_ofReal format _
  mul_of_abs_eq_one_left {x y} _ hy h := by
    show Model.roundAt format (x.val * y.val) = x.val * y.val
    have hy' := (onGrid_iff format _).1 hy
    rcases abs_eq (zero_le_one' ℝ) |>.1 h with h1 | h1 <;> rw [h1]
    · rw [one_mul]; exact Model.roundAt_of_genericFormat format hy'
    · rw [neg_one_mul]; exact Model.roundAt_of_genericFormat format (genericRepresentable_neg _ hy')
  div_finite _ _ _ _ _ := onGrid_ofReal format _
  div_rounding _ _ _ := Model.mixedError_roundAt format _
  maximum {x y} hx hy := by
    have hval : (Context.maximum x y).val = max x.val y.val := by
      rw [TorchLean.NF.maximum_eq_max, Rounded.val_max]
    refine ⟨?_, hval⟩
    rw [onGrid_iff, hval]
    rcases max_choice x.val y.val with h | h <;> rw [h]
    · exact (onGrid_iff format _).1 hx
    · exact (onGrid_iff format _).1 hy
  context_fin {x} _ := by
    have h : x - x = 0 := by
      show FloatLib.Floats.Formats.Flocq.NF.ofReal _ = FloatLib.Floats.Formats.Flocq.NF.ofReal _
      rw [sub_self]
    simp [Context.isFinite, Algebraic.isNaN, Algebraic.isInf, h]
  exp_error _ hx0 := ⟨onGrid_ofReal format _,
    round_exp_error hx0 (Model.mixedError_roundAt format)
      fun h => Model.roundAt_mem_Icc_zero_one format h⟩
  exp_zero {x} _ hx0 := by
    show Model.roundAt format (Real.exp x.val) = 1
    rw [hx0, Real.exp_zero, Model.roundAt_one format]

end Rounded

end TorchLean.Softmax.Online
