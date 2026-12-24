/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.IEEE754.Grid
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.RoundedDifference

/-!
# TwoSum is exact

Knuth's TwoSum computes the rounding error of an addition with five more additions and
subtractions, without comparing the operands. For two numbers of a binary format with at least
three bits, nearest-even rounding and gradual underflow, what it returns is the error itself
(`twoSum_exact`), on the grid of the format, where nothing overflows.
-/

@[expose] public section

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)
open FloatLib.Floats.Formats.BinaryInterchange.Model
open FloatLib.Floats.Formats.Flocq (genericRepresentable_neg)

variable {f : FloatFormat} {a b s : ℝ}

/-- A difference no larger than either operand is a grid number. -/
theorem onGrid_sub (ha : OnGrid f a) (hb : OnGrid f b) (h₁ : |a - b| ≤ |a|)
    (h₂ : |a - b| ≤ |b| ∨ ∃ x, b = roundAt f x ∧ |a - b| ≤ |x|) : OnGrid f (a - b) := by
  refine genericFormat_sub_of_halfUlpAt_le f ha hb (halfUlpAt_mono f h₁) ?_
  rcases h₂ with h₂ | ⟨x, rfl, h₂⟩
  · exact halfUlpAt_mono f h₂
  · exact (halfUlpAt_mono f h₂).trans (halfUlpAt_le_halfUlpAt_roundAt f x)

/-- **The first subtraction of FastTwoSum is exact**: with `|b| ≤ |a|`, the rounded sum less `a` is
a grid number. -/
theorem onGrid_rounded_sub (ha : OnGrid f a) (hb : OnGrid f b) (h : |b| ≤ |a|) :
    OnGrid f (roundAt f (a + b) - a) := by
  wlog ha0 : 0 ≤ a generalizing a b
  · have := this (genericRepresentable_neg _ ha) (genericRepresentable_neg _ hb)
      (by simpa using h) (by linarith)
    rw [← neg_add, roundAt_neg_nearest] at this
    have := genericRepresentable_neg _ this
    rwa [neg_sub_neg, neg_sub] at this
  rw [abs_of_nonneg ha0] at h
  obtain ⟨hb₁, hb₂⟩ := abs_le.1 h
  suffices OnGrid f (a - roundAt f (a + b)) by
    simpa using genericRepresentable_neg _ this
  rcases le_total 0 b with hb0 | hb0
  · have h₁ : a ≤ roundAt f (a + b) :=
      (roundAt_of_genericFormat _ ha).symm.le.trans (roundAt_mono f (by linarith))
    have h₂ : roundAt f (a + b) ≤ 2 * a :=
      (roundAt_mono f (by linarith)).trans (roundAt_of_genericFormat _ (onGrid_two_mul ha)).le
    refine onGrid_sub ha (genericFormat_roundAt f _) ?_ (.inl ?_) <;>
      rw [abs_of_nonpos (by linarith), abs_of_nonneg (by linarith)] <;> linarith
  · rcases le_total a (2 * -b) with h' | h'
    · have : roundAt f (a + b) = a + b := by
        have := roundAt_sub_eq_of_sterbenz f ha (genericRepresentable_neg _ hb) h' (by linarith)
        rwa [sub_neg_eq_add] at this
      rw [this, sub_add_cancel_left]
      exact genericRepresentable_neg _ hb
    · have h₁ : -b ≤ roundAt f (a + b) :=
        (roundAt_of_genericFormat f (genericRepresentable_neg _ hb)).symm.le.trans
          (roundAt_mono f (by linarith))
      have h₂ : roundAt f (a + b) ≤ a :=
        (roundAt_mono f (by linarith)).trans (roundAt_of_genericFormat _ ha).le
      refine onGrid_sub ha (genericFormat_roundAt f _) ?_ (.inr ⟨_, rfl, ?_⟩) <;>
        rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)] <;> linarith

/-- **TwoSum returns the rounding error of the sum.** -/
theorem twoSum_exact (hu : unitRoundoffAt f ≤ 1 / 8) (ha : OnGrid f a) (hb : OnGrid f b) :
    let s := roundAt f (a + b)
    let z := roundAt f (s - a)
    roundAt f (roundAt f (a - roundAt f (s - z)) + roundAt f (b - z)) = a + b - s := by
  wlog hb0 : 0 ≤ b generalizing a b
  · have := this (genericRepresentable_neg _ ha) (genericRepresentable_neg _ hb) (by linarith)
    dsimp only at this ⊢
    have e (x y : ℝ) : -x - -y = -(x - y) := by ring
    rw [← neg_add, roundAt_neg_nearest, e, roundAt_neg_nearest, e, roundAt_neg_nearest,
      e, roundAt_neg_nearest, e, roundAt_neg_nearest, ← neg_add, roundAt_neg_nearest] at this
    linarith
  intro s z
  have hs : OnGrid f s := genericFormat_roundAt f _
  have herr : OnGrid f (a + b - s) := onGrid_error ha hb
  rcases le_or_gt |b| |a| with h | h
  · have hz : z = s - a := roundAt_of_genericFormat _ (onGrid_rounded_sub ha hb h)
    rw [hz, sub_sub_cancel, roundAt_of_genericFormat _ ha, sub_self, roundAt_zero, zero_add,
      show b - (s - a) = a + b - s by ring, roundAt_of_genericFormat _ herr,
      roundAt_of_genericFormat _ herr]
  rw [abs_of_nonneg hb0] at h
  obtain ⟨h₁, h₂⟩ := abs_lt.1 h
  rcases le_or_gt |a| |s| with h' | h'
  · have hw : OnGrid f (s - z) := by
      have := onGrid_rounded_sub hs (genericRepresentable_neg _ ha) (by rwa [abs_neg])
      have := genericRepresentable_neg _ this
      rwa [neg_sub, ← sub_eq_add_neg] at this
    have hγ : OnGrid f (a - (s - z)) := by
      have := genericRepresentable_neg _ (onGrid_error hs (genericRepresentable_neg _ ha))
      rw [← sub_eq_add_neg, neg_sub] at this
      convert this using 1
      ring
    have he : |s - (a + b)| ≤ unitRoundoffAt f * |a + b| :=
      abs_roundAt_add_sub_le_of_genericFormat f ha hb
    have hab : |a + b| ≤ 2 * b := abs_le.2 ⟨by linarith, by linarith⟩
    have he' : |s - (a + b)| ≤ b / 4 := by
      calc _ ≤ 1 / 8 * |a + b| := he.trans (by gcongr)
        _ ≤ b / 4 := by linarith
    obtain ⟨h₃, h₄⟩ := abs_le.1 he'
    have hz : |z - (s - a)| ≤ |b - (s - a)| := abs_roundAt_sub_le_abs_sub f hb _
    have hz' : |b - (s - a)| ≤ b / 4 := by
      rw [show b - (s - a) = -(s - (a + b)) by ring, abs_neg]; exact he'
    obtain ⟨h₅, h₆⟩ := abs_le.1 (hz.trans hz')
    have hδ : OnGrid f (b - z) := by
      refine onGrid_sub hb (genericFormat_roundAt f _) ?_ (.inr ⟨s - a, rfl, ?_⟩)
      · rw [abs_of_nonneg hb0]
        exact abs_le.2 ⟨by linarith, by linarith⟩
      · rw [abs_of_nonneg (show 0 ≤ s - a by linarith)]
        exact abs_le.2 ⟨by linarith, by linarith⟩
    rw [roundAt_of_genericFormat _ hw, roundAt_of_genericFormat _ hγ, roundAt_of_genericFormat _ hδ,
      show a - (s - z) + (b - z) = a + b - s by ring, roundAt_of_genericFormat _ herr]
  · have ha0 : a < 0 := by
      by_contra hn
      have : a ≤ s := (roundAt_of_genericFormat _ ha).symm.le.trans (roundAt_mono f (by linarith))
      rw [abs_of_nonneg (not_lt.1 hn), abs_of_nonneg ((not_lt.1 hn).trans this)] at h'
      linarith
    have hs' : s = a + b := by
      have hle : b ≤ 2 * -a := by
        by_contra hn
        have : -a ≤ s := (roundAt_of_genericFormat f (genericRepresentable_neg _ ha)).symm.le.trans
          (roundAt_mono f (by linarith))
        rw [abs_of_neg ha0, abs_of_nonneg (by linarith)] at h'
        linarith
      have := roundAt_sub_eq_of_sterbenz f hb (genericRepresentable_neg _ ha) hle (by linarith)
      rw [sub_neg_eq_add, add_comm] at this
      exact this
    have hz : z = b := by
      show roundAt f (s - a) = b
      rw [hs', add_sub_cancel_left, roundAt_of_genericFormat _ hb]
    rw [hz, hs', add_sub_cancel_right, roundAt_of_genericFormat _ ha]
    simp

end TorchLean.IEEE754
