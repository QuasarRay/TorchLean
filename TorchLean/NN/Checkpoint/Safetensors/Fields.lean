/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module
public import FloatLib.Floats.Formats.BinaryInterchange.Dyadic.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Model.ExactValue
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Exact
import FloatLib.Floats.Formats.BinaryInterchange.KernelPath.Exact
import FloatLib.Floats.Formats.BinaryInterchange.KernelPath.Sum
import FloatLib.Numerics.Bitwise

/-!
# The exact value of a float word, and back, by its fields

`exactValue fmt w` is FloatLib's exact value (`Model.exactValue`) of the word `w` of the format
`fmt`, and `exactWord? fmt x` is the word of the IEEE format `fmt` whose exact value is the dyadic
`x`, both by shifts and sums of the sign, exponent and fraction fields. `exactValue_eq` and
`exactWord?_spec` prove them equal to the reference, a returned word to the nearest-even rounding
of `x` (`Model.roundDyadic`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors

open FloatLib.Floats.Formats.BinaryInterchange

/-- FloatLib's exact value of the word `w` of the format `fmt`, from the fields of the word: a
finite number other than `-0` is read by shifts, and any other word by `Model.exactValue`. -/
def exactValue (fmt : FloatFormat) (w : Nat) : Model.ExactValue :=
  let top := w >>> fmt.fracWidth
  let sign := top >>> fmt.expWidth
  let exponent := top - sign <<< fmt.expWidth
  let fraction := w - top <<< fmt.fracWidth
  if w = 0 then .finite ⟨false, 0, 0⟩
  else if 1 < sign ∨ exponent = 0 ∧ fraction = 0 ∨ (exponent + 1) >>> fmt.expWidth ≠ 0 then
    (Model.ofNatBits w : Model fmt).exactValue
  else if exponent = 0 then .finite ⟨sign == 1, fraction, fmt.minSubnormalExponent⟩
  else .finite ⟨sign == 1, 1 <<< fmt.fracWidth + fraction,
    (exponent : Int) - 1 + fmt.minSubnormalExponent⟩

/-- The word of the IEEE format `fmt` with the exact value `x`, from its fields: the significand of
`x` shifted to the last place of its binade, when no bit is lost and the binade is one of `fmt`.
Otherwise `none`, which does not say that `x` has no word. -/
def exactWord? (fmt : FloatFormat) (x : FloatLib.Numerics.Dyadic) : Option Nat :=
  let sign := if x.negative then 1 <<< fmt.expWidth else 0
  if x.significand = 0 then some (sign <<< fmt.fracWidth)
  else
    let place := x.exponent - fmt.minSubnormalExponent
    let binade := (place + x.significand.log2 - fmt.fracWidth).toNat
    let word (significand : Nat) : Option Nat :=
      let exponent := binade + significand >>> fmt.fracWidth
      if (exponent + 1) >>> fmt.expWidth = 0 then
        some ((sign + binade) <<< fmt.fracWidth + significand)
      else none
    match place - binade with
    | .ofNat s => word (x.significand <<< s)
    | .negSucc s =>
      let significand := x.significand >>> (s + 1)
      if significand <<< (s + 1) = x.significand then word significand else none

/-- The word with the given fields is the encoding of `Model.ofFields`. -/
private theorem fields_eq (fmt : FloatFormat) (sign : Bool) {exponent fraction : Nat}
    (he : exponent < 2 ^ fmt.expWidth) (hf : fraction < 2 ^ fmt.fracWidth) :
    ((if sign then 1 <<< fmt.expWidth else 0) + exponent) <<< fmt.fracWidth + fraction =
      (Model.ofFields fmt sign exponent fraction).toNatBits := by
  rw [KernelPath.toNatBits_ofFields fmt _ _ _ he hf, KernelPath.signPos]
  cases sign <;> simp [Nat.shiftLeft_eq, Nat.pow_add, Nat.add_mul, Nat.add_assoc]

/-- The exact value of a word that is not a zero and whose exponent field is not all ones, which is
finite in every encoding. -/
private theorem exactValue_ofFields (fmt : FloatFormat) (sign : Bool) {exponent fraction : Nat}
    (h0 : exponent ≠ 0 ∨ fraction ≠ 0) (he : exponent + 1 < 2 ^ fmt.expWidth)
    (hf : fraction < 2 ^ fmt.fracWidth) :
    (Model.ofFields fmt sign exponent fraction).exactValue =
      .finite ⟨sign, (if exponent = 0 then 0 else 2 ^ fmt.fracWidth) + fraction,
        ((exponent - 1 : Nat) : Int) + fmt.minSubnormalExponent⟩ := by
  have hfin : Model.isFinite (Model.ofFields fmt sign exponent fraction) = true := by
    rw [Model.isFinite_ofFields fmt _ _ _ (by omega) hf]
    cases fmt.encoding <;> simp [FloatFormat.expAllOnesNat] <;> omega
  refine Model.exactValue_eq_finite_of_toDyadic?_eq_some ?_
  rw [Model.toDyadic?_ofFields_of_isFinite fmt _ _ _ (by omega) hf hfin]
  simp only [Model.pow2_eq_two_pow, FloatFormat.minSubnormalExponent,
    FloatFormat.minNormalExponent, Int.ofNat_eq_natCast]
  by_cases he0 : exponent = 0
  · simp [he0, h0.resolve_left (not_not.2 he0)]
  · simp only [he0, ite_false]
    congr 2
    omega

/-- `exactValue` reads FloatLib's exact value of every word of every format. -/
theorem exactValue_eq (fmt : FloatFormat) (w : Nat) :
    exactValue fmt w = (Model.ofNatBits w : Model fmt).exactValue := by
  unfold exactValue
  extract_lets top sign exponent fraction
  have hE := Nat.two_pow_pos fmt.expWidth
  have hF := Nat.two_pow_pos fmt.fracWidth
  split
  · next hw =>
    have hfin : Model.isFinite (Model.ofFields fmt false 0 0) = true := by
      rw [Model.isFinite_ofFields fmt _ _ _ hE hF]
      cases fmt.encoding <;> simp [fmt.expAllOnesNat_pos.ne]
    have h := Model.toDyadic?_ofFields_of_isFinite fmt false 0 0 hE hF hfin
    rw [← Model.ofNatBits_toNatBits (Model.ofFields fmt false 0 0), ← fields_eq fmt _ hE hF] at h
    simpa [hw] using (Model.exactValue_eq_finite_of_toDyadic?_eq_some h).symm
  split
  · rfl
  next hcond =>
  simp only [not_or, not_not, Nat.shiftRight_eq_div_pow, Nat.div_eq_zero_iff_lt hE] at hcond
  obtain ⟨hs, hzero, hexponent⟩ := hcond
  have hfraction : fraction < 2 ^ fmt.fracWidth := by
    have := Nat.div_add_mod' w (2 ^ fmt.fracWidth)
    have := Nat.mod_lt w hF
    simp only [fraction, top, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    omega
  have hsplit (n k : Nat) : n = (n >>> k) <<< k + (n - (n >>> k) <<< k) := by
    have := Nat.div_mul_le_self n (2 ^ k)
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    omega
  have hw : w = ((if sign == 1 then 1 <<< fmt.expWidth else 0) + exponent) <<< fmt.fracWidth +
      fraction := by
    have hsign : (if sign == 1 then 1 <<< fmt.expWidth else 0) = sign <<< fmt.expWidth := by
      obtain h | h : sign = 0 ∨ sign = 1 := by clear_value sign; omega
      all_goals simp [h]
    rw [hsign]
    exact (hsplit w fmt.fracWidth).trans
      (congrArg (· <<< fmt.fracWidth + fraction) (hsplit top fmt.expWidth))
  clear_value sign exponent fraction
  rw [hw, fields_eq fmt _ (by omega) hfraction, Model.ofNatBits_toNatBits,
    exactValue_ofFields fmt _ (by tauto) hexponent hfraction]
  split
  · next he => simp [he]
  · next he =>
    rw [Nat.one_shiftLeft]
    congr 2
    omega

/-- A significand shifted left at an exponent lowered as much has the same value. -/
private theorem toRat_shiftLeft (negative : Bool) (m g : Nat) (e : Int) :
    (⟨negative, m <<< g, e - g⟩ : FloatLib.Numerics.Dyadic).toRat =
      (⟨negative, m, e⟩ : FloatLib.Numerics.Dyadic).toRat := by
  have h2 : (2 : Rat) ≠ 0 := by norm_num
  have hg : (2 : Rat) ^ (g : Int) ≠ 0 := zpow_ne_zero _ h2
  simp only [FloatLib.Numerics.Dyadic.toRat, FloatLib.Numerics.Dyadic.signedSignificand,
    Nat.shiftLeft_eq, zpow_sub₀ h2]
  cases negative <;> simp <;> field_simp

/-- A significand shifted left at an exponent lowered as much rounds to the same word. -/
private theorem round_shiftLeft (fmt : FloatFormat) (negative : Bool) (m g : Nat) (e : Int) :
    Model.roundDyadic fmt ⟨negative, m <<< g, e - g⟩ = Model.roundDyadic fmt ⟨negative, m, e⟩ := by
  show Model.Internal.Directed.roundDyadic fmt .nearest _ =
    Model.Internal.Directed.roundDyadic fmt .nearest _
  have h := KernelPath.roundDyadic_shiftLeft fmt .nearest negative m
    ((e - fmt.minSubnormalExponent).toNat + g)
    (((e - fmt.minSubnormalExponent).toNat + g - (e - fmt.minSubnormalExponent)).toNat) g (by omega)
  convert h using 3 <;> omega

/-- The word `exactWord?` forms has the exact value of its significand at the last place of its
binade, for a significand of at most `fracWidth + 1` bits, all of them above the lowest binade. -/
private theorem exactValue_word (fmt : FloatFormat) (sign : Bool) {binade m : Nat} (h0 : m ≠ 0)
    (hlt : m < 2 * 2 ^ fmt.fracWidth) (hge : binade ≠ 0 → 2 ^ fmt.fracWidth ≤ m)
    (he : binade + m / 2 ^ fmt.fracWidth + 1 < 2 ^ fmt.expWidth) :
    ∃ y : Model fmt, y.toNatBits =
        ((if sign then 1 <<< fmt.expWidth else 0) + binade) <<< fmt.fracWidth + m ∧
      y.exactValue = .finite ⟨sign, m, binade + fmt.minSubnormalExponent⟩ := by
  have hF := Nat.two_pow_pos fmt.fracWidth
  by_cases hm : m < 2 ^ fmt.fracWidth
  · obtain rfl : binade = 0 := by by_contra h; exact absurd (hge h) (by omega)
    rw [Nat.div_eq_of_lt hm] at he
    refine ⟨.ofFields fmt sign 0 m, (fields_eq fmt sign (by omega) hm).symm, ?_⟩
    simpa using exactValue_ofFields fmt sign (exponent := 0) (.inr h0) he hm
  · have hdiv : m / 2 ^ fmt.fracWidth = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
    refine ⟨.ofFields fmt sign (binade + 1) (m - 2 ^ fmt.fracWidth), ?_, ?_⟩
    · rw [← fields_eq fmt sign (by omega) (by omega)]
      simp only [Nat.shiftLeft_eq, ← Nat.add_assoc, Nat.add_mul, Nat.one_mul]
      omega
    · rw [exactValue_ofFields fmt sign (.inl (by omega)) (by omega) (by omega)]
      simp [Nat.add_sub_of_le (Nat.not_lt.1 hm)]

/-- The word `exactWord?` gives is the nearest-even rounding of `x`, and its exact value is `x`,
with the sign of `x`. -/
theorem exactWord?_spec {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {x : FloatLib.Numerics.Dyadic} {w : Nat} (h : exactWord? fmt x = some w) :
    (Model.roundDyadic fmt x).toNatBits = w ∧
      ∃ d, (Model.roundDyadic fmt x).exactValue = .finite d ∧ d.toRat = x.toRat ∧
        d.negative = x.negative := by
  -- It is enough to give the word `y` of a value that rounds as `x` does.
  have key {y : Model fmt} {d : FloatLib.Numerics.Dyadic} (hy : y.exactValue = .finite d)
      (hw : y.toNatBits = w) (hround : Model.roundDyadic fmt x = Model.roundDyadic fmt d)
      (hrat : d.toRat = x.toRat) (hneg : d.negative = x.negative) :
      (Model.roundDyadic fmt x).toNatBits = w ∧
        ∃ d, (Model.roundDyadic fmt x).exactValue = .finite d ∧ d.toRat = x.toRat ∧
          d.negative = x.negative := by
    have : Model.roundDyadic fmt x = y := hround.trans <|
      Model.Internal.Directed.roundDyadic_toDyadic? hfmt .nearest
        ((Model.exactValue_eq_finite_iff ..).1 hy)
    rw [this]
    exact ⟨hw, d, hy, hrat, hneg⟩
  obtain ⟨negative, m, e⟩ := x
  unfold exactWord? at h
  dsimp -zeta only at h
  extract_lets sign place binade word at h
  split at h
  · next hm =>
    cases h
    obtain rfl : m = 0 := hm
    have hF := Nat.two_pow_pos fmt.fracWidth
    have hfin : Model.isFinite (Model.ofFields fmt negative 0 0) = true := by
      rw [Model.isFinite_ofFields fmt _ _ _ (Nat.two_pow_pos _) hF,
        ((FloatFormat.isIEEE_eq_true_iff fmt).mp hfmt).1]
      simp [fmt.expAllOnesNat_pos.ne]
    refine key (y := .ofFields fmt negative 0 0) (d := ⟨negative, 0, 0⟩)
      (Model.exactValue_eq_finite_of_toDyadic?_eq_some ?_)
      (fields_eq fmt negative (Nat.two_pow_pos _) hF).symm ?_ ?_ rfl
    · rw [Model.toDyadic?_ofFields_of_isFinite fmt _ _ _ (Nat.two_pow_pos _) hF hfin]
      simp
    · exact (Model.Internal.Directed.roundDyadic_zero fmt .nearest negative e).trans
        (Model.Internal.Directed.roundDyadic_zero fmt .nearest negative 0).symm
    · simp [FloatLib.Numerics.Dyadic.toRat, FloatLib.Numerics.Dyadic.signedSignificand]
  next hm =>
  -- What `word` returns, for a significand that is `x` at the last place of its binade.
  have hword {m' : Nat} (hlog : binade ≠ 0 → m'.log2 = fmt.fracWidth)
      (hle : m'.log2 ≤ fmt.fracWidth) (h0 : m' ≠ 0) (h : word m' = some w) :
      ∃ y : Model fmt, y.toNatBits = w ∧
        y.exactValue = .finite ⟨negative, m', binade + fmt.minSubnormalExponent⟩ := by
    simp only [word, Nat.shiftRight_eq_div_pow, Nat.div_eq_zero_iff_lt (Nat.two_pow_pos _)] at h
    split at h
    · next he =>
      cases h
      have hlt : m' < 2 * 2 ^ fmt.fracWidth := by
        rw [← Nat.pow_succ']; exact (Nat.log2_lt h0).1 (Nat.lt_succ_of_le hle)
      exact exactValue_word fmt negative h0 hlt
        (fun hb => (Nat.le_log2 h0).1 (hlog hb).ge) he
    · cases h
  clear_value word
  split at h
  · next s hs =>
    rw [Int.ofNat_eq_natCast] at hs
    have hlog := Nat.log2_shiftLeft_of_ne_zero m s hm
    obtain ⟨y, hw, hy⟩ := hword (by omega) (by omega) (by simp [hm]) h
    have he : (binade : Int) + fmt.minSubnormalExponent = e - s := by omega
    rw [he] at hy
    exact key hy hw (round_shiftLeft ..).symm (toRat_shiftLeft ..) rfl
  · next s hs =>
    dsimp only at h
    split at h
    · next hexact =>
      generalize m >>> (s + 1) = m' at *
      have h0 : m' ≠ 0 := by rintro rfl; simp at hexact; exact hm hexact.symm
      have hlog := Nat.log2_shiftLeft_of_ne_zero m' (s + 1) h0
      rw [hexact] at hlog
      obtain ⟨y, hw, hy⟩ := hword (by omega) (by omega) h0 h
      have he : e = (binade : Int) + fmt.minSubnormalExponent - ((s + 1 : Nat) : Int) := by omega
      have hround := round_shiftLeft fmt negative m' (s + 1) (binade + fmt.minSubnormalExponent)
      have hrat := toRat_shiftLeft negative m' (s + 1) (binade + fmt.minSubnormalExponent)
      rw [hexact, ← he] at hround hrat
      exact key hy hw hround hrat.symm rfl
    · cases h

end TorchLean.Checkpoint.Safetensors
