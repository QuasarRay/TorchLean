/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.BoundOps.Interval
public import TorchLean.Tensor.Context.Rational

/-!
# Exact rational endpoints

The scoped instances of `TorchLean.RationalAlgebraic` make `ℚ` an exact scalar of every bound
pass. `instBoundOpsRat` is `BoundOps.exact ℚ`, and `instLawfulBoundOpsRat` reads each rational as
itself in `ℝ`, so every directed law holds with equality. `instNonlinearBoundOpsRat` divides by an
interval that avoids zero exactly (the four corner quotients), bounds sigmoid by `[0, 1]` and tanh,
sine and cosine by `[-1, 1]`, gives a row of `n` entries the layer-normalization bound `⌈√n⌉`
(`ceilSqrt`), and gives no enclosure of exp, log and the square root, whose values leave `ℚ`.
`instLawfulNonlinearBoundOpsRat` proves these transfers sound.

With these instances the interval pass and the backward passes on graphs of registered operators
(`Op.runIBP`, `Op.outputBoxCROWN?`, `Op.crownBoxes`, `Op.runCROWN`) run in exact rational arithmetic
on every graph, and their theorems at a lawful scalar (`Op.Directed.encloses_of_run`,
`BoundRun.outputBox_encloses_of_run`, `Op.runCROWN_encloses`) hold for them at `ℚ`. The forward pass
reassociates the scalar's own arithmetic and is proved at `ℚ` by its cast to `ℝ`
(`TorchLean.Verify.Certificate.Rational.Forward`).
-/

@[expose] public section

open FloatLib.Numerics (Interval)

namespace TorchLean.RationalAlgebraic

open CROWN

/-- Rationals have no NaN, so the IEEE maximum `Context.maximum` is `max`. -/
theorem maximum_eq_max (a b : ℚ) : Context.maximum a b = max a b :=
  Context.maximum_eq_max (fun _ => by simp [Algebraic.isNaN]) (fun _ _ _ => rfl)
    (fun _ _ => Iff.rfl) a b

/-- Rationals have no NaN, so the IEEE minimum `Context.minimum` is `min`. -/
theorem minimum_eq_min (a b : ℚ) : Context.minimum a b = min a b :=
  Context.minimum_eq_min (fun _ => by simp [Algebraic.isNaN]) (fun _ _ _ => rfl)
    (fun _ _ => Iff.rfl) a b

/-- Rational certificate arithmetic is exact, `BoundOps.exact ℚ`. -/
scoped instance instBoundOpsRat : BoundOps ℚ := .exact ℚ

/-- The rational arithmetic dictionary satisfies the real enclosure laws. -/
noncomputable scoped instance instLawfulBoundOpsRat : LawfulBoundOps ℚ where
  toReal := fun q => (q : ℝ)
  lt_iff a b := (Rat.cast_lt (K := ℝ)).symm
  toReal_zero := Rat.cast_zero
  toReal_one := Rat.cast_one
  toReal_max a b := Rat.cast_max a b
  toReal_min a b := Rat.cast_min a b
  toReal_maximum a b := by rw [maximum_eq_max]; exact Rat.cast_max a b
  toReal_minimum a b := by rw [minimum_eq_min]; exact Rat.cast_min a b
  toReal_eq_of_beq h := by rw [beq_iff_eq.mp h]
  addDown_le a b := by simp [BoundOps.addDown]
  le_addUp a b := by simp [BoundOps.addUp]
  subDown_le a b := by simp [BoundOps.subDown]
  le_subUp a b := by simp [BoundOps.subUp]
  mulDown_le a b := by simp [BoundOps.mulDown]
  le_mulUp a b := by simp [BoundOps.mulUp]

/-- The least natural at least `√n`: `Nat.sqrt n` when `n` is its square and one more otherwise. -/
def ceilSqrt (n : Nat) : Nat :=
  if Nat.sqrt n * Nat.sqrt n = n then Nat.sqrt n else Nat.sqrt n + 1

/-- `√n ≤ ceilSqrt n`. -/
theorem sqrt_le_ceilSqrt (n : Nat) : Real.sqrt n ≤ ceilSqrt n := by
  unfold ceilSqrt
  split
  · rename_i h
    have hn : (n : ℝ) = (Nat.sqrt n : ℝ) * (Nat.sqrt n : ℝ) := by exact_mod_cast h.symm
    rw [hn, Real.sqrt_mul_self (Nat.cast_nonneg _)]
  · have hlt : n < (Nat.sqrt n + 1) * (Nat.sqrt n + 1) := Nat.lt_succ_sqrt n
    have hle : (n : ℝ) ≤ ((Nat.sqrt n + 1 : Nat) : ℝ) * ((Nat.sqrt n + 1 : Nat) : ℝ) := by
      exact_mod_cast hlt.le
    calc Real.sqrt n ≤ Real.sqrt (((Nat.sqrt n + 1 : Nat) : ℝ) * ((Nat.sqrt n + 1 : Nat) : ℝ)) :=
          Real.sqrt_le_sqrt hle
      _ = ((Nat.sqrt n + 1 : Nat) : ℝ) := Real.sqrt_mul_self (Nat.cast_nonneg _)

/-- Exact rational interval transfers. Division by an interval that avoids zero takes the smallest
and the largest of the four corner quotients, sigmoid gets `[0, 1]`, tanh, sine and cosine get
`[-1, 1]` and a layer-normalization row of `n` entries gets `ceilSqrt n`. Exp, log and the square
root give none. -/
scoped instance instNonlinearBoundOpsRat : NonlinearBoundOps ℚ where
  divBounds a b :=
    if Interval.isSeparatedFromZero b then
      some ⟨min (min (a.lo / b.lo) (a.lo / b.hi)) (min (a.hi / b.lo) (a.hi / b.hi)),
        max (max (a.lo / b.lo) (a.lo / b.hi)) (max (a.hi / b.lo) (a.hi / b.hi))⟩
    else none
  expBounds _ := none
  logBounds _ := none
  sqrtBounds _ := none
  sigmoidBounds _ := some ⟨0, 1⟩
  tanhBounds _ := some ⟨-1, 1⟩
  sinBounds _ := some ⟨-1, 1⟩
  cosBounds _ := some ⟨-1, 1⟩
  layerNormAbsBound n := some (ceilSqrt n : ℚ)

/-- A transfer to the constant interval `[lo, hi]` encloses every function with values there. -/
private theorem unaryEnclosure_const (f : ℝ → ℝ) (lo hi : ℚ) (hf : ∀ x, (lo : ℝ) ≤ f x ∧ f x ≤ hi) :
    UnaryEnclosure (α := ℚ) LawfulBoundOps.Contains f (fun _ => some ⟨lo, hi⟩) := by
  rintro I J x hout -
  cases Option.some.inj hout
  exact hf x

/-- A transfer that gives no interval encloses every function. -/
private theorem unaryEnclosure_none (f : ℝ → ℝ) :
    UnaryEnclosure (α := ℚ) LawfulBoundOps.Contains f (fun _ => none) := by
  rintro I J x hout -
  cases hout

/-- The exact rational transfers enclose their real functions. -/
scoped instance instLawfulNonlinearBoundOpsRat : LawfulNonlinearBoundOps ℚ where
  encloses :=
    { div := by
        rintro ⟨aLo, aHi⟩ ⟨bLo, bHi⟩ J x y hout ⟨hxLo, hxHi⟩ ⟨hyLo, hyHi⟩
        change (if Interval.isSeparatedFromZero (⟨bLo, bHi⟩ : Interval ℚ) then
          some ⟨min (min (aLo / bLo) (aLo / bHi)) (min (aHi / bLo) (aHi / bHi)),
            max (max (aLo / bLo) (aLo / bHi)) (max (aHi / bLo) (aHi / bHi))⟩
          else none) = some J at hout
        split at hout
        · rename_i hsep
          cases Option.some.inj hout
          have hside : (bHi : ℝ) < 0 ∨ 0 < (bLo : ℝ) := by
            simp only [Interval.isSeparatedFromZero, Bool.or_eq_true, decide_eq_true_eq] at hsep
            rcases hsep with h | h
            · exact Or.inr (by exact_mod_cast h)
            · exact Or.inl (by exact_mod_cast h)
          have h := FloatLib.Numerics.Interval.div_bounds_Icc (aLo : ℝ) aHi bLo bHi x y
            ⟨hxLo, hxHi⟩ ⟨hyLo, hyHi⟩ hside
          simp only [Set.mem_Icc, FloatLib.Numerics.Interval.minOfFour,
            FloatLib.Numerics.Interval.maxOfFour] at h
          change ((min (min (aLo / bLo) (aLo / bHi)) (min (aHi / bLo) (aHi / bHi)) : ℚ) : ℝ) ≤
              x / y ∧ x / y ≤
              ((max (max (aLo / bLo) (aLo / bHi)) (max (aHi / bLo) (aHi / bHi)) : ℚ) : ℝ)
          push_cast
          exact h
        · cases hout
      exp := unaryEnclosure_none Real.exp
      log := unaryEnclosure_none Real.log
      sqrt := unaryEnclosure_none Real.sqrt
      sigmoid := unaryEnclosure_const Real.sigmoid 0 1 fun x => by
        push_cast
        exact ⟨Real.sigmoid_nonneg x, Real.sigmoid_le_one x⟩
      tanh := unaryEnclosure_const Real.tanh (-1) 1 fun x => by
        push_cast
        exact ⟨(Real.neg_one_lt_tanh x).le, (Real.tanh_lt_one x).le⟩
      sin := unaryEnclosure_const Real.sin (-1) 1 fun x => by
        push_cast
        exact ⟨Real.neg_one_le_sin x, Real.sin_le_one x⟩
      cos := unaryEnclosure_const Real.cos (-1) 1 fun x => by
        push_cast
        exact ⟨Real.neg_one_le_cos x, Real.cos_le_one x⟩
      layerNormAbsBound := by
        intro n r hout
        cases Option.some.inj hout
        change ((0 : ℚ) : ℝ) ≤ Real.sqrt n ∧ Real.sqrt n ≤ (((ceilSqrt n : Nat) : ℚ) : ℝ)
        push_cast
        exact ⟨Real.sqrt_nonneg _, sqrt_le_ceilSqrt n⟩ }

end TorchLean.RationalAlgebraic
