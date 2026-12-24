/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.HalfPrecision
public import TorchLean.Tensor.Random

/-!
# Support of seeded random tensors

Each coordinate of a seeded Spec random tensor is drawn from the generator's key and the
coordinate's row-major index. Masks contain only zero and one for every scalar type. Over the
reals, uniform draws lie in `[0, 1)`, and the keep probabilities zero and one give constant masks.
The keep test of a draw is exact: over the reals and in every lawful context
(`keepBit_eq_one_iff`), and against FloatLib's model of the value in Lean's `Float32`, the 16-bit
formats and the configured binary formats (`unitBelow_float32_iff`, `unitBelow_carrier_iff`,
`unitBelow_configured_iff`, from `Numeric.unitBelowModel_iff`).
-/

@[expose] public section

open TorchLean.Shape.Coord (linearize)

namespace TorchLean.Numeric

open FloatLib.Floats.Formats.BinaryInterchange

/-- The keep test of a binary value compares exact rationals: where the value is finite, the unit
of a draw is below it exactly when `d / 2^32` is below its real value. -/
theorem unitBelowModel_iff {fmt : FloatFormat} (d : Nat) {m : Model fmt}
    (hm : Model.isFinite m = true) :
    unitBelowModel d m = true ↔ (d : ℝ) / 2 ^ 32 < Model.toReal m := by
  have hsome : (Model.toRat? m).isSome = true := by
    rw [Model.Algebraic.toRat?_isSome_eq_isFinite]
    exact hm
  obtain ⟨q, hq⟩ := Option.isSome_iff_exists.1 hsome
  rw [Model.Algebraic.toReal_of_toRat?_eq_some hq]
  simp only [unitBelowModel, hq, decide_eq_true_iff]
  rw [← Rat.cast_lt (K := ℝ)]
  push_cast
  norm_num

end TorchLean.Numeric

namespace TorchLean.Random

open Shape (Coord)

/-- Reducing the generator word modulo a positive denominator gives a valid draw. -/
theorem sampleNat_lt (key : UInt64) (linearIndex : Nat) {denom : Nat} (hdenom : 0 < denom) :
    sampleNat key linearIndex denom < denom :=
  Nat.mod_lt _ hdenom

/-- Converting a natural draw to a real quotient gives a nonnegative value. -/
theorem sampleUnit_nonneg (u denom : Nat) : 0 ≤ sampleUnit (α := ℝ) u denom := by
  simpa [sampleUnit, Rat.cast_div] using
    (div_nonneg (Nat.cast_nonneg u) (Nat.cast_nonneg denom) : 0 ≤ (u : ℝ) / (denom : ℝ))

/-- A valid draw is strictly below one when the quotient is evaluated in the reals. -/
theorem sampleUnit_lt_one {u denom : Nat} (hu : u < denom) :
    sampleUnit (α := ℝ) u denom < 1 := by
  have hdenom : (0 : ℝ) < denom := Nat.cast_pos.mpr (Nat.zero_lt_of_lt hu)
  simpa [sampleUnit, Rat.cast_div] using (div_lt_one hdenom).mpr (Nat.cast_lt.mpr hu)

/-- Every branch of the keep decision `keepBit` returns zero or one. -/
theorem keepBit_eq_zero_or_eq_one {α : Type} [Context α] (keepProb : α) (u : Nat) :
    keepBit keepProb u = 0 ∨ keepBit keepProb u = 1 := by
  unfold keepBit
  split
  · split
    · split <;> simp
    · simp
  · simp

/-- A zero keep probability drops every draw. -/
@[simp] theorem keepBit_zero (u : Nat) : keepBit (0 : ℝ) u = 0 := by
  simp [keepBit]

/-- A unit keep probability keeps every draw, including at the sampling boundary. -/
@[simp] theorem keepBit_one (u : Nat) : keepBit (1 : ℝ) u = 1 := by
  simp [keepBit]

/-- Over the reals a 32-bit draw `u` is kept exactly when the keep probability is at least one, or
positive and above the fraction `u / 2^32`: for `0 < p < 1` the kept draws are the `u < ⌈2^32 p⌉`.
-/
theorem keepBit_eq_one_iff (p : ℝ) {u : Nat} (hu : u < 2 ^ 32) :
    keepBit p u = 1 ↔ 0 < p ∧ (1 ≤ p ∨ (u : ℝ) / 2 ^ 32 < p) := by
  have hbelow : Algebraic.unitBelow u p = true ↔ (u : ℝ) / 2 ^ 32 < p := by
    rw [LawfulContext.unitBelow_iff u p hu]
    norm_num
  unfold keepBit
  by_cases hp : (0 : ℝ) < p
  · by_cases h1 : p < 1
    · have hgt : p > 0 := hp
      have hgt1 : (1 : ℝ) > p := h1
      by_cases hd : (u : ℝ) / 2 ^ 32 < p
      · simp [hgt, hgt1, hbelow.mpr hd, hd]
      · have hf : Algebraic.unitBelow u p = false := by
          cases h : Algebraic.unitBelow u p
          · rfl
          · exact absurd (hbelow.mp h) hd
        simp [hgt, hgt1, hf, hd, not_le.mpr h1]
    · have hgt : p > 0 := hp
      have hn : ¬ (1 : ℝ) > p := h1
      simp [hgt, hn, not_lt.mp h1]
  · have hn : ¬ p > 0 := hp
    simp [hn]

section Exact

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- In Lean's `Float32` the keep test is exact: at a finite value, the unit of a draw is below it
exactly when `d / 2^32` is below the real value of its binary32 word. -/
theorem unitBelow_float32_iff (d : Nat) {x : Float32}
    (hx : ExecFloat.Binary.isFinite (ExecFloat.Binary.ofFloat32 x : Binary32) = true) :
    Algebraic.unitBelow d x = true ↔
      (d : ℝ) / 2 ^ 32 < ExecFloat.Binary.toReal (ExecFloat.Binary.ofFloat32 x : Binary32) :=
  Numeric.unitBelowModel_iff d hx

/-- In a native 16-bit format the keep test is exact: at a finite value, the unit of a draw is
below it exactly when `d / 2^32` is below the real value of its word in the format's model. -/
theorem unitBelow_carrier_iff {format : Native.Format} (d : Nat) {x : Native.Carrier format}
    (hx : Model.isFinite (Model.ofNatBits (fmt := format.model) x.toBits.toNat) = true) :
    Algebraic.unitBelow d x = true ↔
      (d : ℝ) / 2 ^ 32 < Model.toReal (Model.ofNatBits (fmt := format.model) x.toBits.toNat) :=
  Numeric.unitBelowModel_iff d hx

/-- In a configured binary format the keep test is exact: at a finite value, the unit of a draw
is below it exactly when `d / 2^32` is below its real value. -/
theorem unitBelow_configured_iff {format : FloatFormat} {plan : Configured.StoragePlan format}
    {code : Type} [ExecFloat.ModelCodec plan (Model format) code] (d : Nat)
    {x : ExecFloat (Configured.Family format code plan)} (hx : ExecFloat.Binary.isFinite x = true) :
    Algebraic.unitBelow d x = true ↔ (d : ℝ) / 2 ^ 32 < ExecFloat.Binary.toReal x :=
  Numeric.unitBelowModel_iff d hx

end Exact

/-- A uniform tensor coordinate is the source draw at its row-major index. -/
theorem uniform_apply {α : Type} [Storage α] [Context α] (key : UInt64) {s : Shape}
    (c : s.Coord) :
    uniform (α := α) key c =
      sampleUnit (sampleNat key (Coord.linearize c).val) (2 ^ 32) := by
  exact Tensor.get_ofCoordFn _ c

/-- Every seeded real uniform coordinate belongs to the half-open unit interval. -/
theorem uniform_mem_Ico (key : UInt64) {s : Shape} (c : s.Coord) :
    uniform (α := ℝ) key c ∈ Set.Ico (0 : ℝ) 1 := by
  rw [uniform_apply]
  exact ⟨sampleUnit_nonneg _ _, sampleUnit_lt_one (sampleNat_lt _ _ (by positivity))⟩

/-- A mask coordinate is the source keep decision at its row-major index. -/
theorem bernoulli_apply {α : Type} [Storage α] [Context α] (key : UInt64) (p : α)
    {s : Shape} (c : s.Coord) :
    bernoulli key p c = keepBit p (sampleNat key (Coord.linearize c).val) := by
  exact Tensor.get_ofCoordFn _ c

/-- Every seeded mask coordinate is binary, for every keep probability. -/
theorem bernoulli_eq_zero_or_eq_one {α : Type} [Storage α] [Context α]
    (key : UInt64) (p : α) {s : Shape} (c : s.Coord) :
    bernoulli key p c = 0 ∨ bernoulli key p c = 1 := by
  rw [bernoulli_apply]
  exact keepBit_eq_zero_or_eq_one _ _

/-- Every seeded real mask coordinate lies in the closed unit interval. -/
theorem bernoulli_mem_Icc (key : UInt64) (p : ℝ) {s : Shape} (c : s.Coord) :
    bernoulli key p c ∈ Set.Icc (0 : ℝ) 1 := by
  rcases bernoulli_eq_zero_or_eq_one key p c with h | h <;> simp [h]

/-- A seeded real mask at keep probability zero drops every coordinate. -/
@[simp] theorem bernoulli_zero_apply (key : UInt64) {s : Shape} (c : s.Coord) :
    bernoulli key (0 : ℝ) c = 0 := by
  simp only [bernoulli_apply, keepBit_zero]

/-- A seeded real mask at keep probability one keeps every coordinate. -/
@[simp] theorem bernoulli_one_apply (key : UInt64) {s : Shape} (c : s.Coord) :
    bernoulli key (1 : ℝ) c = 1 := by
  simp only [bernoulli_apply, keepBit_one]

end TorchLean.Random
