/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Pointwise
public import TorchLean.NN.IR.Fuse.Entry
public import TorchLean.NN.Optimizer.Update

import TorchLean.Verify.Roundoff.NF.Optimizers

/-!
# The CUDA Adam step over the reals

The CUDA step of Adam and AdamW runs three pointwise formulas (`TorchLean.LibTorch.Pointwise`):
`adamFirstMomentOf`, `adamSecondMomentOf` and `adamParameterOf`. They branch on ranges, to keep an
update that the rounded quotient alone would lose, and associate their products by the branch.
Over the reals none of that shows: at the real arithmetic (`FMA ℝ`, `exactFunctions`) the three
compute the entries of `optim.AdamW.update`, whatever values stand for the format's infinity and
its least normal number (`adam_formulas_eq_update`), so every branch is one association of the same
real expression. What the device's rounded operations make of each branch is not part of the
statement; that the branch for a lost quotient always has a normal intermediate to go through, where
the update itself is in range, is `quotient_out_of_range`.
-/

@[expose] public section

namespace TorchLean.LibTorch.Pointwise

open Kernel
open FloatLib.Numerics (MathFunctions)

noncomputable section

/-- The functions and tests of a kernel at the reals: the functions of their context
(`IR.Fuse.unaryFn`), no NaN, and the sign of a negative number. -/
@[instance_reducible]
def exactFunctions : ScalarFunctions ℝ where
  unary := IR.Fuse.unaryFn
  test
    | .nan, _ => false
    | .signBit, x => decide (x < 0)

attribute [local instance] exactFunctions

/-- Over the reals `weightedQuotient` is `(m s / d) c` in each of its branches. -/
theorem weightedQuotient_eq (inf least m s d c : ℝ) :
    weightedQuotient inf least m s d c = .ok (m * s / d * c) := by
  have h : m * (s / d * c) = m * s * c / d := by ring
  have h' : m * s / d * c = m * s * c / d := by ring
  simp only [weightedQuotient, both_eq, h, h', bind, Except.bind, pure, Except.pure,
    Bool.cond_eq_ite, ite_self]

/-- Over the reals `adamParameterOf`, at the reciprocals of its denominators, is
`p' + (m / d₁) / (√(v / d₂) + ε) s` in each of its branches, with `p' = p + p w` where the decay
flag `f` is not zero and `p' = p` where it is. -/
theorem adamParameterOf_eq (inf least : ℝ) (read : Reader ℝ) (i : UInt64)
    {p m v d₁ d₂ ε f w s : ℝ} (hp : read 0 i = .ok p) (hm : read 1 i = .ok m)
    (hv : read 2 i = .ok v) (hc₁ : read 3 0 = .ok (1 / d₁)) (hd₁ : read 4 0 = .ok d₁)
    (hc₂ : read 5 0 = .ok (1 / d₂)) (hd₂ : read 6 0 = .ok d₂) (hε : read 7 0 = .ok ε)
    (hf : read 8 0 = .ok f) (hw : read 9 0 = .ok w) (hs : read 10 0 = .ok s) :
    adamParameterOf inf least read i =
      .ok ((if f = 0 then p else p + p * w) + m / d₁ / (√(v / d₂) + ε) * s) := by
  have hcor (d x : ℝ) : corrected inf (1 / d) d x = .ok (x / d) := by
    have : x * (1 / d) = x / d := by ring
    simp only [corrected, this, Bool.cond_eq_ite, ite_self]; rfl
  have hroot : (bif finite inf (v / d₂) then pure (sqrt (v / d₂))
      else bif decide (0 < d₂) then pure (sqrt v / sqrt d₂)
      else pure (sqrt (v / d₂)) : Except Error ℝ) = .ok √(v / d₂) := by
    have h : 0 < d₂ → √v / √d₂ = √(v / d₂) := fun h => (Real.sqrt_div' v h.le).symm
    change (bif _ then Except.ok √(v / d₂) else bif _ then Except.ok (√v / √d₂)
      else Except.ok √(v / d₂)) = _
    by_cases h' : 0 < d₂
    · simp [h h']
    · simp [h']
  have hstart : (bif f == 0 then pure p else pure (FMA.fma p w p) : Except Error ℝ) =
      .ok (if f = 0 then p else p + p * w) := by
    change (bif _ then Except.ok p else Except.ok (p * w + p)) = _
    by_cases h : f = 0 <;> simp [h, add_comm]
  simp only [adamParameterOf, hp, hm, hv, hc₁, hd₁, hc₂, hd₂, hε, hf, hw, hs, hcor, hroot, hstart,
    both_eq, weightedQuotient_eq, bind, Except.bind]
  generalize (if f = 0 then p else p + p * w) = q
  generalize m / d₁ = m'
  have e₁ : add √(v / d₂) ε = √(v / d₂) + ε := by
    change 1 * ε + _ = _; ring
  rw [e₁]
  generalize √(v / d₂) + ε = D
  have e₂ : add q (m' * s / D * 1) = q + m' / D * s := by
    change 1 * (m' * s / D * 1) + q = _; ring
  have e₃ : add (q * 0.25) (m' * s / D * 0.25) * 4.0 = q + m' / D * s := by
    change (1 * (m' * s / D * 0.25) + q * 0.25) * 4.0 = _; norm_num; ring
  have e₄ : FMA.fma (m' / D) s q = q + m' / D * s := add_comm _ _
  simp only [e₂, e₃, e₄, pure, Except.pure, Bool.cond_eq_ite, ite_self]
  cases finite inf (m' / D) <;> cases m' == 0 <;> cases D == 0 <;> rfl

/-- `quotient_out_of_range` for any thresholds: overflow at `Ω`, least normal value `l` and least
subnormal value `e`. -/
private theorem quotient_out_of_range_aux {Ω l e m s d : ℝ} (he : 0 < e) (hl0 : 0 < l) (hl1 : l < 1)
    (hΩ : 16 ≤ Ω) (hΩl : Ω * l ≤ 4) (h₁ : l ≤ (Ω * e) ^ 2) (h₂ : l ^ 2 < Ω * e ^ 2)
    (h₃ : 4 * l ^ 3 ≤ e ^ 2)
    (hm : |m| ∈ Set.Ico e Ω) (hs : |s| ∈ Set.Ico e Ω) (hd : |d| ∈ Set.Ico e Ω)
    (hq : |m / d| ∉ Set.Ico l Ω) (hp : |m * s| ∉ Set.Ico l Ω) (hr : |s / d| ∉ Set.Ico l Ω) :
    Ω ≤ |m * s / d| ∨ |m * s / d| < e / 2 := by
  simp only [Set.mem_Ico, not_and_or, not_le, not_lt, abs_mul, abs_div] at *
  generalize |m| = m at *
  generalize |s| = s at *
  generalize |d| = d at *
  obtain ⟨hm, hm'⟩ := hm; obtain ⟨hs, hs'⟩ := hs; obtain ⟨hd, hd'⟩ := hd
  have hd0 : 0 < d := he.trans_le hd
  have hm0 : 0 < m := he.trans_le hm
  have hs0 : 0 < s := he.trans_le hs
  have hΩ0 : 0 < Ω := by linarith
  rw [div_lt_iff₀ hd0, le_div_iff₀ hd0] at hq hr
  rw [le_div_iff₀ hd0, div_lt_iff₀ hd0]
  rcases hq with hq | hq <;> rcases hr with hr | hr <;> rcases hp with hp | hp
  · -- all three below: `(m s / d)² < l³`
    right
    by_contra h
    rw [not_lt] at h
    have a : (e / 2 * d) ^ 2 ≤ (m * s) * (m * s) := by rw [← sq]; gcongr
    have b : (m * s) * (m * s) < l * ((l * d) * (l * d)) := by gcongr
    nlinarith [sq_nonneg d, mul_pos hd0 hd0]
  · -- `m, s < l d < 4`
    exfalso
    have : l * d < 4 := by nlinarith
    nlinarith
  · -- `m s < l`, `s ≥ Ω d`, `m < l d`
    exfalso
    have a : e < l * d := hm.trans_lt hq
    have b : e * (Ω * d) < l := lt_of_le_of_lt (by gcongr) hp
    have c : e * (Ω * e) < l * l := by nlinarith
    nlinarith
  · exfalso
    have : l * d < 1 := by nlinarith
    nlinarith
  · exfalso
    have a : s * Ω < l * m := by nlinarith
    have b : s * (s * Ω) < s * (l * m) := by gcongr
    have c : e * (e * Ω) ≤ s * (s * Ω) := by gcongr
    nlinarith
  · exfalso
    have a : s * Ω < l * m := by nlinarith
    have : m * s < 4 := by nlinarith
    linarith
  · exfalso
    have a : Ω * e ≤ m := by nlinarith
    have b : Ω * e ≤ s := by nlinarith
    have : (Ω * e) ^ 2 ≤ m * s := by rw [sq]; gcongr
    linarith
  · left
    have : d < 1 := by nlinarith
    nlinarith

/-- **Where neither association of `m s / d` is normal, neither is the value.** In a format of
overflow threshold `2 ^ a`, least normal value `2 ^ b` and least subnormal value `2 ^ c`, take
magnitudes from `2 ^ c` to below `2 ^ a` with `|m / d|`, `|m s|` and `|s / d|` all outside the
normal range. Then the real `|m s / d|` is at least `2 ^ a` or below half of `2 ^ c`: past the
format's range on one side. So `weightedQuotient` has a normal product or quotient to go through
wherever the update is in range. The premises on the exponents hold in binary32
(`128, -126, -149`), binary64 (`1024, -1022, -1074`) and bfloat16 (`128, -126, -133`), and not in
binary16 (`16, -14, -24`), whose step computes these entries in binary32. -/
theorem quotient_out_of_range {a b c : ℤ} (hb : b < 0) (ha : 4 ≤ a) (h₀ : a + b ≤ 2)
    (h₁ : b ≤ 2 * (a + c)) (h₂ : 2 * b < a + 2 * c) (h₃ : 2 + 3 * b ≤ 2 * c) {m s d : ℝ}
    (hm : |m| ∈ Set.Ico ((2 : ℝ) ^ c) (2 ^ a)) (hs : |s| ∈ Set.Ico ((2 : ℝ) ^ c) (2 ^ a))
    (hd : |d| ∈ Set.Ico ((2 : ℝ) ^ c) (2 ^ a)) (hq : |m / d| ∉ Set.Ico ((2 : ℝ) ^ b) (2 ^ a))
    (hp : |m * s| ∉ Set.Ico ((2 : ℝ) ^ b) (2 ^ a))
    (hr : |s / d| ∉ Set.Ico ((2 : ℝ) ^ b) (2 ^ a)) :
    (2 : ℝ) ^ a ≤ |m * s / d| ∨ |m * s / d| < 2 ^ c / 2 := by
  have two : (1 : ℝ) < 2 := one_lt_two
  have hadd (x y : ℤ) : (2 : ℝ) ^ x * 2 ^ y = 2 ^ (x + y) := (zpow_add₀ two_ne_zero x y).symm
  have hpow (x : ℤ) (n : ℕ) : ((2 : ℝ) ^ x) ^ n = 2 ^ (x * n) := by
    rw [zpow_mul, zpow_natCast]
  have four : (4 : ℝ) = 2 ^ (2 : ℤ) := by norm_num
  refine quotient_out_of_range_aux (by positivity) (by positivity) ?_ ?_ ?_ ?_ ?_ ?_
    hm hs hd hq hp hr
  · exact zpow_lt_one_of_neg₀ two hb
  · exact (by norm_num : (16 : ℝ) = 2 ^ (4 : ℤ)).le.trans (zpow_le_zpow_right₀ two.le ha)
  · rw [hadd, four]; exact zpow_le_zpow_right₀ two.le h₀
  · rw [hadd, hpow]; exact zpow_le_zpow_right₀ two.le (by push_cast; omega)
  · rw [hpow, hpow, hadd]; exact zpow_lt_zpow_right₀ two (by push_cast; omega)
  · rw [hpow, hpow, four, hadd]; exact zpow_le_zpow_right₀ two.le (by push_cast; omega)

/-- The formats of the CUDA Adam step whose repair is computed in themselves meet the premises of
`quotient_out_of_range`; binary16 does not. -/
example : (∀ r ∈ ([(128, -126, -149), (1024, -1022, -1074), (128, -126, -133)] : List (ℤ × ℤ × ℤ)),
    r.2.1 < 0 ∧ 4 ≤ r.1 ∧ r.1 + r.2.1 ≤ 2 ∧ r.2.1 ≤ 2 * (r.1 + r.2.2) ∧
      2 * r.2.1 < r.1 + 2 * r.2.2 ∧ 2 + 3 * r.2.1 ≤ 2 * r.2.2) ∧
    ¬2 * (-14) < 16 + 2 * (-24) := by decide

open optim in
/-- **The CUDA Adam step is AdamW's over the reals.** At every entry `i` the three formulas,
reading the entries of the step's inputs and the constants the native bridge passes, give the
entries of `optim.AdamW.update`'s two moments and parameters, which at zero weight decay are
Adam's (`optim.AdamW.update_parameters_eq_adam`). It holds for every value of the thresholds `inf`
and `least`. -/
theorem adam_formulas_eq_update {s : Shape} (state : AdamW.State ℝ s) (p g : Tensor ℝ s)
    (inf least : ℝ) (i : Shape.Coord s) (j : UInt64) :
    let next := AdamW.update state p g
    let d₁ := 1 - state.powers.advance.first
    let d₂ := 1 - state.powers.advance.second
    let read (entries : List ℝ) : Reader ℝ := fun k _ => .ok (entries.getD k 0)
    adamFirstMomentOf (read [g i, state.firstMoment i, state.beta1, 1 - state.beta1]) j =
        .ok (next.state.firstMoment i) ∧
      adamSecondMomentOf inf (read [g i, state.secondMoment i, state.beta2, 1 - state.beta2]) j =
        .ok (next.state.secondMoment i) ∧
      adamParameterOf inf least (read [p i, next.state.firstMoment i, next.state.secondMoment i,
        1 / d₁, d₁, 1 / d₂, d₂, state.eps, if state.weightDecay = 0 then 0 else 1,
        -(state.lr * state.weightDecay), -state.lr]) j = .ok (next.parameters i) := by
  intro next d₁ d₂ read
  refine ⟨?_, ?_, ?_⟩
  · simp only [adamFirstMomentOf, read, bind, Except.bind, pure, Except.pure]
    congr 1
    simp [next, AdamW.update, Adam.update, Tensor.scale, add_comm]
  · simp only [adamSecondMomentOf, read, bind, Except.bind, pure, Except.pure]
    simp [next, AdamW.update, Adam.update, Tensor.scale, Optimizer.weightedSquare, add_comm]
    intro _
    ring
  · refine (adamParameterOf_eq inf least _ j rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl).trans ?_
    congr 1
    have hsqrt (x : ℝ) : MathFunctions.sqrt (max x 0) = √x := by
      change √(max x 0) = √x
      rcases le_total x 0 with h | h
      · rw [max_eq_right h, Real.sqrt_zero, Real.sqrt_eq_zero_of_nonpos h]
      · rw [max_eq_left h]
    have hz (x : ℝ) : Algebraic.isZero x = (x == 0) := rfl
    by_cases hw : state.weightDecay = 0 <;>
      simp [next, d₁, d₂, AdamW.update, Adam.update, Optimizer.decoupledDecay, hz, hw, hsqrt,
        Optimizer.correctMoment, Tensor.scale, Optimizer.correctedRMS, Optimizer.normalizedUpdate,
        Numeric.QuotientArithmetic.supported_real, div_eq_mul_inv, sub_eq_add_neg]

end

end TorchLean.LibTorch.Pointwise
