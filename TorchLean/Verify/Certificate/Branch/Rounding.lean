/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Symbolic
public import TorchLean.Verify.Floats.IEEE754
public import TorchLean.Verify.Roundoff.Analysis.Mixed
public import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise

/-!
# Rounding errors of expressions

A run in a binary format computes each entry of a layer by rounded operations on the entries of its
operands. `Rounding.estimate` bounds the magnitude of the computed entry and its distance to the
value of the entry's expression at the exact values of the operands, from the boxes of the operands.
The bounds are natural numbers in the units of a `Rounding`: magnitudes in units of `2 ^ -scale` and
errors in units of `2 ^ -(scale + digits)`, where `2 ^ -digits` is the unit roundoff, so that one
rounding of a value of magnitude `m` adds `m` to the error.

`Rounded` relates a value of the format to an expression by that estimate, and `interprets_rounded`
proves that the operations of the layers keep the relation in every IEEE format. The estimate also
excludes overflow: a relation to an expression with an estimate makes the value finite.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open FloatLib.Floats.ExecFloat.Binary

/-- A bound of the magnitude of a computed value, and of its error. -/
structure Estimate where
  /-- The magnitude, in units of `2 ^ -scale`. -/
  magnitude : Nat
  /-- The error, in units of `2 ^ -(scale + digits)`. -/
  error : Nat
  deriving Repr

/-- A rounded arithmetic in the units of the estimates. -/
structure Rounding where
  /-- The scale of the magnitudes. -/
  scale : Nat
  /-- The unit roundoff is `2 ^ -digits`. -/
  digits : Nat
  /-- The error of a rounding below the normal range, in the units of errors. -/
  underflow : Nat
  /-- The largest finite value, in the units of magnitudes. -/
  limit : Nat
  deriving Repr

namespace Rounding

/-- The rounding to nearest of an IEEE format, with magnitudes in units of `2 ^ -scale`. -/
def ofFormat (format : FloatFormat) (scale : Nat) : Rounding where
  scale
  digits := format.fracWidth + 1
  underflow := 2 ^ (scale + format.fracWidth + format.minSubnormalExponent).toNat
  limit := if 0 ≤ format.maxNormalExponent then 2 ^ (format.maxNormalExponent.toNat + scale) else 0

/-- The estimate after one rounding of a value of magnitude at most `m` that carries the error
`c`, or none where it can overflow. -/
def round (ρ : Rounding) (m c : Nat) : Option Estimate :=
  if m ≤ ρ.limit then
    some ⟨m + (m + ρ.underflow) >>> ρ.digits + 1, c + (m + ρ.underflow)⟩
  else none

/-- The estimate holds for the computed value `t` of the exact value `v`. -/
structure Holds (ρ : Rounding) (est : Estimate) (t v : ℝ) : Prop where
  /-- The magnitude. -/
  magnitude : |t| * 2 ^ ρ.scale ≤ est.magnitude
  /-- The error. -/
  error : |t - v| * 2 ^ (ρ.scale + ρ.digits) ≤ est.error

/-- The rounding bounds that of the format. -/
structure Covers (ρ : Rounding) (format : FloatFormat) : Prop where
  /-- The unit roundoff. -/
  unit : Model.unitRoundoffAt format * 2 ^ ρ.digits = 1
  /-- The underflow error. -/
  underflow : Model.underflowErrorAt format * 2 ^ (ρ.scale + ρ.digits) ≤ ρ.underflow
  /-- The largest finite value. -/
  limit : (ρ.limit : ℝ) ≤ Model.toReal (Model.posMaxFinite format) * 2 ^ ρ.scale

theorem covers_ofFormat (format : FloatFormat) (scale : Nat) :
    (ofFormat format scale).Covers format where
  unit := by
    rw [Model.unitRoundoffAt_eq]
    simp only [ofFormat]
    rw [← zpow_natCast, ← zpow_add₀ (by norm_num)]
    simp
  underflow := by
    rw [Model.underflowErrorAt_eq]
    simp only [ofFormat]
    push_cast
    rw [← zpow_natCast, ← zpow_natCast, ← zpow_add₀ (by norm_num)]
    refine zpow_le_zpow_right₀ (by norm_num) ?_
    refine le_trans (le_of_eq ?_) (Int.self_le_toNat _)
    push_cast
    ring
  limit := by
    simp only [ofFormat]
    split
    · push_cast
      rw [pow_add]
      exact mul_le_mul_of_nonneg_right
        (IEEE754.two_pow_le_posMaxFinite (Int.toNat_of_nonneg ‹_›).le)
        (by positivity)
    · have := Model.toReal_posMaxFinite_nonneg format
      push_cast
      positivity

variable {ρ : Rounding} {format : FloatFormat}

/-- One rounding of a value within the range is finite and within its estimate. -/
theorem Covers.round (hρ : ρ.Covers format) {m c : Nat} {est : Estimate}
    (h : ρ.round m c = some est) {t v : ℝ} (hm : |t| * 2 ^ ρ.scale ≤ m)
    (hc : |t - v| * 2 ^ (ρ.scale + ρ.digits) ≤ c) :
    |t| ≤ Model.toReal (Model.posMaxFinite format) ∧ ρ.Holds est t v ∧
      ∀ {y : ℝ}, MixedError y t (Model.unitRoundoffAt format) (Model.underflowErrorAt format) →
        ρ.Holds est y v := by
  have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
  have hd : (0 : ℝ) < 2 ^ ρ.digits := by positivity
  unfold Rounding.round at h
  split at h
  · next hlim =>
    cases h
    have hlim : (m : ℝ) ≤ ρ.limit := by exact_mod_cast hlim
    refine ⟨le_of_mul_le_mul_right (hm.trans (hlim.trans hρ.limit)) hs,
      ⟨hm.trans (by
        have := Nat.cast_nonneg (α := ℝ) ((m + ρ.underflow) >>> ρ.digits)
        push_cast
        linarith), hc.trans (by
          push_cast
          have := Nat.cast_nonneg (α := ℝ) m
          have := Nat.cast_nonneg (α := ℝ) ρ.underflow
          linarith)⟩, fun {y} hy => ?_⟩
    have h1 : |y - t| * 2 ^ (ρ.scale + ρ.digits) ≤ m + ρ.underflow := by
      refine (mul_le_mul_of_nonneg_right hy.bound (by positivity)).trans ?_
      rw [add_mul]
      refine add_le_add ?_ hρ.underflow
      calc Model.unitRoundoffAt format * |t| * 2 ^ (ρ.scale + ρ.digits)
          = (Model.unitRoundoffAt format * 2 ^ ρ.digits) * (|t| * 2 ^ ρ.scale) := by
            rw [pow_add]; ring
        _ ≤ m := by rw [hρ.unit, one_mul]; exact hm
    constructor
    · have h2 : |y - t| * 2 ^ ρ.scale ≤ (m + ρ.underflow : ℝ) / 2 ^ ρ.digits := by
        rw [le_div_iff₀ hd, mul_assoc, ← pow_add]
        exact h1
      have h3 : ((m + ρ.underflow : ℕ) : ℝ) / 2 ^ ρ.digits <
          ((m + ρ.underflow) >>> ρ.digits : ℕ) + 1 := by
        rw [Nat.shiftRight_eq_div_pow, div_lt_iff₀ hd]
        exact_mod_cast Nat.lt_div_mul_add (a := m + ρ.underflow) (b := 2 ^ ρ.digits)
          (by positivity) |>.trans_eq (by ring)
      have h4 : |y| ≤ |t| + |y - t| := by
        have := abs_add_le t (y - t)
        rwa [add_sub_cancel] at this
      have h5 := mul_le_mul_of_nonneg_right h4 hs.le
      push_cast at h3 ⊢
      linarith
    · have h4 : |y - v| ≤ |t - v| + |y - t| := by
        have := abs_add_le (t - v) (y - t)
        rwa [show t - v + (y - t) = y - v by ring] at this
      have h5 := mul_le_mul_of_nonneg_right h4 (by positivity : (0 : ℝ) ≤ 2 ^ (ρ.scale + ρ.digits))
      push_cast
      linarith
  · cases h

/-- The magnitude of the exact value of an estimate. -/
theorem Holds.abs_le {est : Estimate} {t v : ℝ} (h : ρ.Holds est t v) :
    |v| * 2 ^ ρ.scale ≤ (est.magnitude + est.error >>> ρ.digits + 1 : ℕ) := by
  have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
  have hd : (0 : ℝ) < 2 ^ ρ.digits := by positivity
  have h1 : |t - v| * 2 ^ ρ.scale ≤ (est.error : ℝ) / 2 ^ ρ.digits := by
    rw [le_div_iff₀ hd, mul_assoc, ← pow_add]
    exact h.error
  have h2 : (est.error : ℝ) / 2 ^ ρ.digits < (est.error >>> ρ.digits : ℕ) + 1 := by
    rw [Nat.shiftRight_eq_div_pow, div_lt_iff₀ hd]
    exact_mod_cast Nat.lt_div_mul_add (a := est.error) (b := 2 ^ ρ.digits)
      (by positivity) |>.trans_eq (by ring)
  have h3 : |v| ≤ |t| + |t - v| := by
    have := abs_sub_abs_le_abs_sub v t
    rw [abs_sub_comm] at this
    linarith
  have h4 := mul_le_mul_of_nonneg_right h3 hs.le
  have := h.magnitude
  push_cast
  linarith

/-- The shift rounds the quotient down by less than one. -/
theorem le_shiftRight_add_one {x : ℝ} {n k : Nat} (h : x * 2 ^ k ≤ n) :
    x ≤ (n >>> k + 1 : ℕ) := by
  have hk : (0 : ℝ) < 2 ^ k := by positivity
  refine le_of_mul_le_mul_right (h.trans ?_) hk
  rw [Nat.shiftRight_eq_div_pow]
  exact_mod_cast (Nat.lt_div_mul_add (a := n) (b := 2 ^ k) (by positivity)).le.trans_eq (by ring)

/-- The magnitude and the error of a product, before it is rounded. -/
theorem Holds.mul {a b : Estimate} {t v t' v' : ℝ} (h : ρ.Holds a t v) (h' : ρ.Holds b t' v') :
    |t * t'| * 2 ^ ρ.scale ≤ ((a.magnitude * b.magnitude) >>> ρ.scale + 1 : ℕ) ∧
      |t * t' - v * v'| * 2 ^ (ρ.scale + ρ.digits) ≤
        ((a.magnitude * b.error + (b.magnitude + b.error >>> ρ.digits + 1) * a.error) >>>
          ρ.scale + 1 : ℕ) := by
  have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
  have hsd : (0 : ℝ) < 2 ^ (ρ.scale + ρ.digits) := by positivity
  constructor
  · refine le_shiftRight_add_one ?_
    rw [abs_mul]
    push_cast
    calc |t| * |t'| * 2 ^ ρ.scale * 2 ^ ρ.scale
        = (|t| * 2 ^ ρ.scale) * (|t'| * 2 ^ ρ.scale) := by ring
      _ ≤ a.magnitude * b.magnitude :=
        mul_le_mul h.magnitude h'.magnitude (by positivity) (by positivity)
  · refine le_shiftRight_add_one ?_
    have h1 : |t * t' - v * v'| ≤ |t| * |t' - v'| + |v'| * |t - v| := by
      rw [← abs_mul, ← abs_mul]
      refine le_trans (le_of_eq ?_) (abs_add_le _ _)
      congr 1
      ring
    calc |t * t' - v * v'| * 2 ^ (ρ.scale + ρ.digits) * 2 ^ ρ.scale
        ≤ (|t| * |t' - v'| + |v'| * |t - v|) * 2 ^ (ρ.scale + ρ.digits) * 2 ^ ρ.scale := by
          gcongr
      _ = (|t| * 2 ^ ρ.scale) * (|t' - v'| * 2 ^ (ρ.scale + ρ.digits)) +
          (|v'| * 2 ^ ρ.scale) * (|t - v| * 2 ^ (ρ.scale + ρ.digits)) := by ring
      _ ≤ a.magnitude * b.error + (b.magnitude + b.error >>> ρ.digits + 1 : ℕ) * a.error :=
          add_le_add (mul_le_mul h.magnitude h'.error (by positivity) (by positivity))
            (mul_le_mul h'.abs_le h.error (by positivity) (by positivity))
      _ = _ := by push_cast; ring

end Rounding

/-! ## Estimates of expressions -/

/-- The estimate of the entry that computes the expression, where the operands' values lie in the
integer boxes `box` in units of magnitudes. There is none where an operation can overflow, a divisor
can be zero or the argument of a square root negative, and for an operation whose rounding is not
bounded here. -/
def Rounding.estimate (ρ : Rounding) (box : Nat → Option (Int × Int)) : Expr → Option Estimate
  | .zero => some ⟨0, 0⟩
  | .code a => (box a).map fun (lo, hi) => ⟨max lo.natAbs hi.natAbs, 0⟩
  | .const q => some ⟨⌈|q| * 2 ^ ρ.scale⌉₊, 0⟩
  | .add e f => do
      let a ← estimate ρ box e
      let b ← estimate ρ box f
      ρ.round (a.magnitude + b.magnitude) (a.error + b.error)
  | .neg e => estimate ρ box e
  | .mul e f => do
      let a ← estimate ρ box e
      let b ← estimate ρ box f
      ρ.round ((a.magnitude * b.magnitude) >>> ρ.scale + 1)
        ((a.magnitude * b.error + (b.magnitude + b.error >>> ρ.digits + 1) * a.error) >>>
          ρ.scale + 1)
  | .inv (.code a) => do
      let (lo, hi) ← box a
      let least := max lo (-hi)
      if 0 < least then ρ.round (2 ^ (2 * ρ.scale) / least.toNat + 1) 0 else none
  | .sqrt (.code a) => do
      let (lo, hi) ← box a
      if 0 ≤ lo then ρ.round (Nat.sqrt (hi.toNat * 2 ^ ρ.scale) + 1) 0 else none
  | .inv _ | .sqrt _ => none
  | .relu e => estimate ρ box e
  | .max e f => do
      let a ← estimate ρ box e
      let b ← estimate ρ box f
      some ⟨max a.magnitude b.magnitude, max a.error b.error⟩

/-- The values `V` of the codes lie in the integer boxes. -/
def InBoxes (scale : Nat) (box : Nat → Option (Int × Int)) (V : Nat → ℝ) : Prop :=
  ∀ a lo hi, box a = some (lo, hi) → (lo : ℝ) ≤ V a * 2 ^ scale ∧ V a * 2 ^ scale ≤ hi

section Format

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The value `x` of the format computes the expression `e`: at a code it is finite and has the
code's value, and at any expression with an estimate it is finite and within the estimate. -/
structure Rounded (ρ : Rounding) (box : Nat → Option (Int × Int)) (V : Nat → ℝ) (x : Value)
    (e : Expr) : Prop where
  /-- At a code the value is exact. -/
  code : ∀ a, e = .code a → isFinite x = true ∧ toReal x = V a
  /-- The estimate holds. -/
  estimate : ∀ est, ρ.estimate box e = some est →
    isFinite x = true ∧ ρ.Holds est (toReal x) (e.eval V)

variable {ρ : Rounding} {box : Nat → Option (Int × Int)} {V : Nat → ℝ}
  {x y : ExecFloat (Configured.Family format code plan)} {e f : Expr}

/-- A finite value with the value of a code computes it. -/
theorem Rounded.ofCode (hbox : InBoxes ρ.scale box V) {a : Nat} (hx : isFinite x = true)
    (h : toReal x = V a) : Rounded ρ box V x (.code a) where
  code b hb := by cases hb; exact ⟨hx, h⟩
  estimate est hest := by
    obtain ⟨⟨lo, hi⟩, hb, rfl⟩ := Option.map_eq_some_iff.1 hest
    obtain ⟨h1, h2⟩ := hbox a lo hi hb
    refine ⟨hx, ⟨?_, by simp [h, Expr.eval]⟩⟩
    rw [h]
    have h3 := abs_le_max_abs_abs h1 h2
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ ρ.scale)] at h3
    refine h3.trans (le_of_eq ?_)
    push_cast [Nat.cast_natAbs]
    rfl

/-- A relation to an expression that is not a code. -/
theorem Rounded.ofEstimate (he : ∀ a, e ≠ .code a) (h : ∀ est, ρ.estimate box e = some est →
    isFinite x = true ∧ ρ.Holds est (toReal x) (e.eval V)) : Rounded ρ box V x e :=
  ⟨fun a ha => absurd ha (he a), h⟩

/-- A value that computes zero is a zero. -/
theorem Rounded.zero (h : Rounded ρ box V x .zero) : isFinite x = true ∧ toReal x = 0 := by
  obtain ⟨h1, h2⟩ := h.estimate _ rfl
  refine ⟨h1, ?_⟩
  have h3 := h2.magnitude
  have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
  have h4 : |toReal x| * 2 ^ ρ.scale ≤ 0 := by simpa using h3
  exact abs_nonpos_iff.1 (nonpos_of_mul_nonpos_left h4 hs)

/-- A finite value with the real value of another that computes `e` computes it too. -/
theorem Rounded.congr (h : Rounded ρ box V x e)
    (hy : isFinite x = true → isFinite y = true ∧ toReal y = toReal x) : Rounded ρ box V y e where
  code a ha := by
    obtain ⟨h1, h2⟩ := h.code a ha
    exact ⟨(hy h1).1, (hy h1).2.trans h2⟩
  estimate est hest := by
    obtain ⟨h1, h2⟩ := h.estimate est hest
    exact ⟨(hy h1).1, (hy h1).2 ▸ h2⟩

theorem Expr.add_cases (e f : Expr) :
    (e = .zero ∧ e + f = f) ∨ (f = .zero ∧ e + f = e) ∨ e + f = .add e f := by
  change _ ∨ _ ∨ Expr.plus e f = _
  cases e
  case zero => exact Or.inl ⟨rfl, rfl⟩
  all_goals cases f
  all_goals first
    | exact Or.inr (Or.inr rfl)
    | exact Or.inr (Or.inl ⟨rfl, rfl⟩)

theorem Expr.mul_cases (e f : Expr) :
    (e = .zero ∧ (∃ b, f = .code b) ∧ e * f = .zero) ∨
      ((∃ a, e = .code a) ∧ f = .zero ∧ e * f = .zero) ∨ e * f = .mul e f := by
  change _ ∨ _ ∨ Expr.times e f = _
  cases e <;> cases f
  all_goals first
    | exact Or.inr (Or.inr rfl)
    | exact Or.inl ⟨rfl, ⟨_, rfl⟩, rfl⟩
    | exact Or.inr (Or.inl ⟨⟨_, rfl⟩, rfl, rfl⟩)

theorem isZero_of_toReal (hx : isFinite x = true) (h : toReal x = 0) : isZero x = true :=
  (isZero_eq_true_iff_toReal_eq_zero hx).2 h

/-- The product of two estimates bounds an operation that rounds the product of two reals once. -/
theorem Rounded.ofProduct (hρ : ρ.Covers format) {t t' : ℝ} {a b : Estimate}
    (ha : ρ.Holds a t (e.eval V)) (hb : ρ.Holds b t' (f.eval V))
    (hae : ρ.estimate box e = some a) (hbf : ρ.estimate box f = some b) {est : Estimate}
    (hest : ρ.estimate box (Expr.mul e f) = some est)
    (hz : |t * t'| ≤ Model.toReal (Model.posMaxFinite format) → isFinite x = true ∧
      MixedError (toReal x) (t * t') (Model.unitRoundoffAt format)
        (Model.underflowErrorAt format)) :
    isFinite x = true ∧ ρ.Holds est (toReal x) ((Expr.mul e f).eval V) := by
  simp only [Rounding.estimate, hae, hbf, Option.bind_eq_bind, Option.bind_some] at hest
  obtain ⟨h1, h2⟩ := ha.mul hb
  obtain ⟨h3, -, h4⟩ := hρ.round hest h1 h2
  exact ⟨(hz h3).1, h4 (hz h3).2⟩

variable (hformat : format.isIEEE = true) (hρ : ρ.Covers format)
include hformat hρ

theorem Rounded.add (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f) :
    Rounded ρ box V (x + y) (e + f) := by
  rcases Expr.add_cases e f with ⟨rfl, h⟩ | ⟨rfl, h⟩ | h
  · rw [h]
    obtain ⟨h1, h2⟩ := hx.zero
    refine hy.congr fun h3 => ?_
    have h4 := isFinite_add_of_isZero_left (isZero_of_toReal h1 h2) h3 hformat
    refine ⟨h4, ?_⟩
    rw [toReal_add_eq_roundAt h4 hformat, h2, zero_add]
    exact Model.roundAt_toReal_eq (toModel y) h3
  · rw [h]
    obtain ⟨h1, h2⟩ := hy.zero
    refine hx.congr fun h3 => ?_
    have h4 := isFinite_add_of_isZero_right h3 (isZero_of_toReal h1 h2) hformat
    refine ⟨h4, ?_⟩
    rw [toReal_add_eq_roundAt h4 hformat, h2, add_zero]
    exact Model.roundAt_toReal_eq (toModel x) h3
  · rw [h]
    refine .ofEstimate (by simp) fun est hest => ?_
    obtain ⟨a, ha, hest⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨b, hb, hest⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨h1, h2⟩ := hx.estimate a ha
    obtain ⟨h3, h4⟩ := hy.estimate b hb
    obtain ⟨h5, -, h6⟩ := hρ.round hest (t := toReal x + toReal y) (v := e.eval V + f.eval V)
      (by
        have := mul_le_mul_of_nonneg_right (abs_add_le (toReal x) (toReal y))
          (by positivity : (0 : ℝ) ≤ 2 ^ ρ.scale)
        have := h2.magnitude
        have := h4.magnitude
        push_cast
        linarith)
      (by
        have := mul_le_mul_of_nonneg_right (abs_add_le (toReal x - e.eval V) (toReal y - f.eval V))
          (by positivity : (0 : ℝ) ≤ 2 ^ (ρ.scale + ρ.digits))
        have := h2.error
        have := h4.error
        rw [show toReal x + toReal y - (e.eval V + f.eval V) =
          toReal x - e.eval V + (toReal y - f.eval V) by ring]
        push_cast
        linarith)
    have h7 := isFinite_add_of_mixedError h1 h3 (.refl _) (by simpa using h5) hformat
    exact ⟨h7, h6 ((add_rounding h7 hformat).mono le_rfl (Model.underflowErrorAt_pos format).le)⟩

theorem Rounded.mul (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f) :
    Rounded ρ box V (x * y) (e * f) := by
  have hzero : isFinite (x * y) = true → toReal x * toReal y = 0 →
      Rounded ρ box V (x * y) .zero := fun h1 h2 => by
    refine .ofEstimate (by simp) fun est hest => ⟨h1, ?_⟩
    obtain rfl : ⟨0, 0⟩ = est := Option.some.inj hest
    have : toReal (x * y) = 0 := by
      rw [toReal_mul_eq_roundAt h1 hformat, h2, Model.roundAt_zero]
    constructor <;> simp [this, Expr.eval]
  rcases Expr.mul_cases e f with ⟨rfl, ⟨b, rfl⟩, h⟩ | ⟨⟨a, rfl⟩, rfl, h⟩ | h
  · rw [h]
    obtain ⟨h1, h2⟩ := hx.zero
    obtain ⟨h3, -⟩ := hy.code b rfl
    exact hzero (isFinite_mul_of_isZero_left (isZero_of_toReal h1 h2) h3 hformat) (by simp [h2])
  · rw [h]
    obtain ⟨h1, h2⟩ := hy.zero
    obtain ⟨h3, -⟩ := hx.code a rfl
    exact hzero (isFinite_mul_of_isZero_right h3 (isZero_of_toReal h1 h2) hformat) (by simp [h2])
  · rw [h]
    refine .ofEstimate (by simp) fun est hest => ?_
    obtain ⟨a, ha, -⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨b, hb, -⟩ := Option.bind_eq_some_iff.1 (Option.bind_eq_some_iff.1 hest).choose_spec.2
    obtain ⟨h1, h2⟩ := hx.estimate a ha
    obtain ⟨h3, h4⟩ := hy.estimate b hb
    exact Rounded.ofProduct hρ h2 h4 ha hb hest fun h5 => by
      have h6 := isFinite_mul_of_mixedError h1 h3 (.refl _) (by simpa using h5) hformat
      exact ⟨h6, mul_rounding h6 hformat⟩

omit hformat hρ in
theorem Rounded.neg (hx : Rounded ρ box V x e) : Rounded ρ box V (-x) (.neg e) := by
  refine .ofEstimate (by simp) fun est hest => ?_
  obtain ⟨h1, h2⟩ := hx.estimate est hest
  have h3 : toReal (-x) = -toReal x :=
    mixedError_zero_zero_iff.1 (mixedError_toReal_neg h1 (.refl _))
  refine ⟨by rw [isFinite_neg]; exact h1, ⟨?_, ?_⟩⟩
  · rw [h3, abs_neg]
    exact h2.magnitude
  · rw [h3, Expr.eval, neg_sub_neg, abs_sub_comm]
    exact h2.error

theorem Rounded.sub (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f) :
    Rounded ρ box V (x - y) (e + .neg f) := by
  rcases Expr.add_cases e (.neg f) with ⟨rfl, h⟩ | ⟨h, -⟩ | h
  · rw [h]
    obtain ⟨h1, h2⟩ := hx.zero
    refine hy.neg.congr fun h3 => ?_
    rw [isFinite_neg] at h3
    have h4 := isFinite_sub_of_isZero_left (isZero_of_toReal h1 h2) h3 hformat
    have h5 : toReal (-y) = -toReal y :=
      mixedError_zero_zero_iff.1 (mixedError_toReal_neg h3 (.refl _))
    refine ⟨h4, ?_⟩
    rw [toReal_sub_eq_roundAt h4 hformat, h2, zero_sub, ← h5]
    exact Model.roundAt_toReal_eq (toModel (-y)) (by rwa [← isFinite_neg] at h3)
  · cases h
  · rw [h]
    refine .ofEstimate (by simp) fun est hest => ?_
    obtain ⟨a, ha, hest⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨b, hb, hest⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨h1, h2⟩ := hx.estimate a ha
    obtain ⟨h3, h4⟩ := hy.estimate b hb
    obtain ⟨h5, -, h6⟩ := hρ.round hest (t := toReal x - toReal y) (v := e.eval V + -f.eval V)
      (by
        have := mul_le_mul_of_nonneg_right (abs_sub (toReal x) (toReal y))
          (by positivity : (0 : ℝ) ≤ 2 ^ ρ.scale)
        have := h2.magnitude
        have := h4.magnitude
        push_cast
        linarith)
      (by
        have := mul_le_mul_of_nonneg_right (abs_sub (toReal x - e.eval V) (toReal y - f.eval V))
          (by positivity : (0 : ℝ) ≤ 2 ^ (ρ.scale + ρ.digits))
        have := h2.error
        have := h4.error
        rw [show toReal x - toReal y - (e.eval V + -f.eval V) =
          toReal x - e.eval V - (toReal y - f.eval V) by ring]
        push_cast
        linarith)
    have h7 := isFinite_sub_of_mixedError h1 h3 (.refl _) (by simpa using h5) hformat
    exact ⟨h7, h6 ((sub_rounding h7 hformat).mono le_rfl (Model.underflowErrorAt_pos format).le)⟩

omit hformat hρ in
/-- The larger of two values is within the larger of the estimates. -/
theorem Rounded.ofMax {z : Value} {g : Expr} (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f)
    {σ : ℝ} (hσ : |σ| = 1) (hg : g.eval V = σ * max (e.eval V) (f.eval V))
    (hcode : ∀ a, g ≠ .code a)
    (hest : ρ.estimate box g = ρ.estimate box (Expr.max e f))
    (hz : isFinite x = true → isFinite y = true → isFinite z = true ∧
      toReal z = σ * max (toReal x) (toReal y)) : Rounded ρ box V z g := by
  refine .ofEstimate hcode fun est he => ?_
  rw [hest] at he
  obtain ⟨a, ha, he⟩ := Option.bind_eq_some_iff.1 he
  obtain ⟨b, hb, he⟩ := Option.bind_eq_some_iff.1 he
  cases he
  obtain ⟨h1, h2⟩ := hx.estimate a ha
  obtain ⟨h3, h4⟩ := hy.estimate b hb
  obtain ⟨h5, h6⟩ := hz h1 h3
  refine ⟨h5, ⟨?_, ?_⟩⟩ <;> rw [h6]
  · rw [abs_mul, hσ, one_mul]
    push_cast
    rcases max_choice (toReal x) (toReal y) with h | h <;> rw [h]
    · exact h2.magnitude.trans (le_max_left _ _)
    · exact h4.magnitude.trans (le_max_right _ _)
  · rw [hg, ← mul_sub, abs_mul, hσ, one_mul]
    push_cast
    refine (mul_le_mul_of_nonneg_right (abs_max_sub_max_le_max _ _ _ _) (by positivity)).trans ?_
    rcases max_choice |toReal x - e.eval V| |toReal y - f.eval V| with h | h <;> rw [h]
    · exact h2.error.trans (le_max_left _ _)
    · exact h4.error.trans (le_max_right _ _)

omit hformat hρ in
theorem Rounded.maximum (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f) :
    Rounded ρ box V (Context.maximum x y) (.max e f) :=
  hx.ofMax hy (σ := 1) (by simp) (by simp [Expr.eval]) (by simp) rfl fun h1 h2 =>
    ⟨Roundoff.isFinite_maximum h1 h2, (Roundoff.toReal_maximum h1 h2).trans (one_mul _).symm⟩

omit hformat hρ in
theorem Rounded.minimum (hx : Rounded ρ box V x e) (hy : Rounded ρ box V y f) :
    Rounded ρ box V (Context.minimum x y) (.min e f) := by
  refine hx.neg.ofMax hy.neg (σ := -1) (by simp) (by simp [Expr.min, Expr.eval])
    (by simp [Expr.min]) rfl fun h1 h2 => ?_
  rw [isFinite_neg] at h1 h2
  have hn : ∀ {z : Value}, isFinite z = true → toReal (-z) = -toReal z := fun h =>
    mixedError_zero_zero_iff.1 (mixedError_toReal_neg h (.refl _))
  refine ⟨Roundoff.isFinite_minimum h1 h2, (Roundoff.toReal_minimum h1 h2).trans ?_⟩
  rw [hn h1, hn h2, max_neg_neg]
  ring

omit hρ in
theorem Rounded.abs (hx : Rounded ρ box V x e) :
    Rounded ρ box V (Algebraic.abs x) (.max e (.neg e)) := by
  refine hx.ofMax hx.neg (σ := 1) (by simp) (by simp [Expr.eval]) (by simp) rfl fun h1 _ => ?_
  obtain ⟨h2, h3⟩ := Roundoff.isFinite_and_toReal_abs hformat h1
  refine ⟨h2, h3.trans ?_⟩
  rw [mixedError_zero_zero_iff.1 (mixedError_toReal_neg h1 (.refl _)), one_mul]
  rfl

omit hformat hρ in
/-- The ReLU of a finite value is finite and exact. -/
theorem toReal_relu (hx : isFinite x = true) : isFinite (Activation.relu x) = true ∧
    toReal (Activation.relu x) = max (toReal x) 0 := by
  unfold Activation.relu
  split
  · next h => simp [(beq_zero_iff.1 h).2]
  · exact ⟨ExecFloat.Binary.isFinite_max hx isFinite_zero,
      (IEEE754.toReal_maximum_eq_max hx isFinite_zero).trans (congrArg (max _) toReal_zero)⟩

omit hformat hρ in
theorem Rounded.relu (hx : Rounded ρ box V x e) :
    Rounded ρ box V (Activation.relu x) (.relu e) := by
  refine .ofEstimate (by simp) fun est hest => ?_
  obtain ⟨h1, h2⟩ := hx.estimate est hest
  obtain ⟨h3, h4⟩ := toReal_relu h1
  refine ⟨h3, ⟨?_, ?_⟩⟩ <;> rw [h4]
  · refine (mul_le_mul_of_nonneg_right ?_ (by positivity)).trans h2.magnitude
    rcases le_total (toReal x) 0 with h | h <;> simp [h]
  · refine (mul_le_mul_of_nonneg_right ?_ (by positivity)).trans h2.error
    exact (abs_max_sub_max_le_max _ _ _ _).trans (by simp)

theorem Rounded.divNat (hx : Rounded ρ box V x e) (n : Nat) :
    Rounded ρ box V (Algebraic.divNat x n) (.over e n) := by
  unfold Expr.over
  split
  · refine .ofEstimate (by simp) fun est hest => ?_
    obtain ⟨a, ha, hest⟩ := Option.bind_eq_some_iff.1 hest
    cases hest
  · next hn =>
    refine .ofEstimate (by simp) fun est hest => ?_
    obtain ⟨a, ha, -⟩ := Option.bind_eq_some_iff.1 hest
    obtain ⟨h1, h2⟩ := hx.estimate a ha
    have hn' : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
    have hdiv : toReal x * (1 / (n : ℝ)) = toReal x / n := by ring
    refine Rounded.ofProduct hρ h2 (t' := 1 / (n : ℝ)) ⟨?_, ?_⟩ ha rfl hest fun _ => ?_
    · have := Nat.le_ceil (|1 / (n : ℚ)| * 2 ^ ρ.scale)
      have h3 : ((|1 / (n : ℚ)| * 2 ^ ρ.scale : ℚ) : ℝ) ≤
          ((⌈|1 / (n : ℚ)| * 2 ^ ρ.scale⌉₊ : ℚ) : ℝ) := Rat.cast_le.2 this
      push_cast at h3 ⊢
      exact h3
    · simp [Expr.eval]
    · rw [hdiv]
      have h3 := Roundoff.isFinite_divNat hformat hn'.ne' h1
      exact ⟨h3, Roundoff.divNat_rounding hformat hn' h3⟩

omit hformat in
/-- The reciprocal of a code within its estimate, and the code is not zero. -/
theorem estimate_inv (hbox : InBoxes ρ.scale box V) {a : Nat} {est : Estimate}
    (hest : ρ.estimate box (Expr.inv (.code a)) = some est) :
    V a ≠ 0 ∧ |(V a)⁻¹| ≤ Model.toReal (Model.posMaxFinite format) ∧
      ρ.Holds est (V a)⁻¹ (V a)⁻¹ ∧ ∀ {y : ℝ}, MixedError y (V a)⁻¹ (Model.unitRoundoffAt format)
        (Model.underflowErrorAt format) → ρ.Holds est y (V a)⁻¹ := by
  obtain ⟨⟨lo, hi⟩, hb, hest⟩ := Option.bind_eq_some_iff.1 hest
  dsimp only at hest
  split at hest
  · next hl =>
    have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
    obtain ⟨h1, h2⟩ := hbox a lo hi hb
    have hleast : ((max lo (-hi)).toNat : ℝ) = (max lo (-hi) : ℤ) := by
      exact_mod_cast Int.toNat_of_nonneg hl.le
    have h3 : ((max lo (-hi)).toNat : ℝ) ≤ |V a| * 2 ^ ρ.scale := by
      rw [hleast, ← abs_of_pos hs, ← abs_mul]
      push_cast
      exact max_le (h1.trans (le_abs_self _)) ((neg_le_neg h2).trans (neg_le_abs _))
    have h4 : (0 : ℝ) < ((max lo (-hi)).toNat : ℝ) := by rw [hleast]; exact_mod_cast hl
    have h5 : 0 < |V a| := pos_of_mul_pos_left (h4.trans_le h3) hs.le
    have h6 : |(V a)⁻¹| * 2 ^ ρ.scale ≤
        (2 ^ (2 * ρ.scale) / (max lo (-hi)).toNat + 1 : ℕ) := by
      have h7 : |(V a)⁻¹| * 2 ^ ρ.scale ≤ (2 ^ (2 * ρ.scale) : ℝ) / (max lo (-hi)).toNat := by
        rw [abs_inv, le_div_iff₀ h4, inv_mul_eq_div, div_mul_eq_mul_div, div_le_iff₀ h5]
        calc (2 : ℝ) ^ ρ.scale * (max lo (-hi)).toNat ≤ 2 ^ ρ.scale * (|V a| * 2 ^ ρ.scale) :=
              mul_le_mul_of_nonneg_left h3 hs.le
          _ = _ := by ring
      refine h7.trans ?_
      have h8 := Nat.lt_div_mul_add (a := 2 ^ (2 * ρ.scale)) (b := (max lo (-hi)).toNat)
        (by exact_mod_cast h4)
      rw [div_le_iff₀ h4]
      exact_mod_cast h8.le.trans_eq (by ring)
    obtain ⟨h7, h8, h9⟩ := hρ.round hest h6 (v := (V a)⁻¹) (by simp)
    exact ⟨abs_pos.1 h5, h7, h8, h9⟩
  · cases hest

theorem Rounded.div (hbox : InBoxes ρ.scale box V) {a b : Nat} (hx : Rounded ρ box V x (.code a))
    (hy : Rounded ρ box V y (.code b)) :
    Rounded ρ box V (x / y) (.mul (.code a) (.inv (.code b))) := by
  refine .ofEstimate (by simp) fun est hest => ?_
  obtain ⟨p, hp, -⟩ := Option.bind_eq_some_iff.1 hest
  obtain ⟨q, hq, -⟩ := Option.bind_eq_some_iff.1 (Option.bind_eq_some_iff.1 hest).choose_spec.2
  obtain ⟨h1, h2⟩ := hx.estimate p hp
  obtain ⟨h3, h4⟩ := hy.code b rfl
  obtain ⟨h5, -, h6, -⟩ := estimate_inv (format := format) hρ hbox hq
  refine Rounded.ofProduct hρ h2 h6 hp hq hest fun h7 => ?_
  rw [← h4, ← div_eq_mul_inv] at h7 ⊢
  have h8 : isZero y = false := Bool.eq_false_iff.2 fun h =>
    h5 (h4.symm.trans ((isZero_eq_true_iff_toReal_eq_zero h3).1 h))
  have h9 := isFinite_div_of_mixedError h1 h3 h8 (.refl _) (by simpa using h7) hformat
  exact ⟨h9, div_rounding h3 h9 hformat⟩

theorem Rounded.reciprocal (hbox : InBoxes ρ.scale box V) {a : Nat}
    (hx : Rounded ρ box V x (.code a)) : Rounded ρ box V (1 / x) (.inv (.code a)) := by
  refine .ofEstimate (by simp) fun est hest => ?_
  obtain ⟨h1, h2⟩ := hx.code a rfl
  obtain ⟨h3, h4, -, h5⟩ := estimate_inv (format := format) hρ hbox hest
  have h6 : isZero x = false := Bool.eq_false_iff.2 fun h =>
    h3 (h2.symm.trans ((isZero_eq_true_iff_toReal_eq_zero h1).1 h))
  have h7 : toReal (1 : Value) / toReal x = (V a)⁻¹ := by
    rw [toReal_one hformat, h2, one_div]
  have h8 : isFinite ((1 : Value) / x) = true :=
    isFinite_div_of_mixedError (left := (1 : Value)) (isFinite_one hformat) h1 h6 (.refl _)
      (by rw [h7]; simpa using h4) hformat
  have h9 := div_rounding (left := (1 : Value)) h1 h8 hformat
  rw [h7] at h9
  exact ⟨h8, h5 h9⟩

omit hformat in
/-- The square root of a code within its estimate, and the code is not negative. -/
theorem estimate_sqrt (hbox : InBoxes ρ.scale box V) {a : Nat} {est : Estimate}
    (hest : ρ.estimate box (Expr.sqrt (.code a)) = some est) :
    0 ≤ V a ∧ ∀ {y : ℝ}, MixedError y √(V a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) → ρ.Holds est y √(V a) := by
  obtain ⟨⟨lo, hi⟩, hb, hest⟩ := Option.bind_eq_some_iff.1 hest
  dsimp only at hest
  split at hest
  · next h0 =>
    have hs : (0 : ℝ) < 2 ^ ρ.scale := by positivity
    obtain ⟨h1, h2⟩ := hbox a lo hi hb
    have h5 : 0 ≤ V a :=
      nonneg_of_mul_nonneg_left ((by exact_mod_cast h0 : (0 : ℝ) ≤ lo).trans h1) hs
    have h6 : |√(V a)| * 2 ^ ρ.scale ≤ (Nat.sqrt (hi.toNat * 2 ^ ρ.scale) + 1 : ℕ) := by
      have h7 : ((hi.toNat * 2 ^ ρ.scale : ℕ) : ℝ) ≤
          ((Nat.sqrt (hi.toNat * 2 ^ ρ.scale) + 1) ^ 2 : ℕ) := by
        exact_mod_cast (Nat.lt_succ_sqrt' _).le
      have h8 : (hi : ℝ) ≤ hi.toNat := by exact_mod_cast Int.self_le_toNat _
      rw [abs_of_nonneg (Real.sqrt_nonneg _)]
      refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
      rw [mul_pow, Real.sq_sqrt h5]
      push_cast at h7 ⊢
      refine le_trans ?_ h7
      calc V a * (2 ^ ρ.scale) ^ 2 = V a * 2 ^ ρ.scale * 2 ^ ρ.scale := by ring
        _ ≤ hi.toNat * 2 ^ ρ.scale := mul_le_mul_of_nonneg_right (h2.trans h8) hs.le
    exact ⟨h5, (hρ.round hest h6 (v := √(V a)) (by simp)).2.2⟩
  · cases hest

theorem Rounded.sqrt (hbox : InBoxes ρ.scale box V) {a : Nat} (hx : Rounded ρ box V x (.code a)) :
    Rounded ρ box V (MathFunctions.sqrt x) (.sqrt (.code a)) := by
  refine .ofEstimate (by simp) fun est hest => ?_
  obtain ⟨h1, h2⟩ := hx.code a rfl
  obtain ⟨h3, h4⟩ := estimate_sqrt (format := format) hρ hbox hest
  have h5 := isZero_or_signBit_eq_false_of_toReal_nonneg h1 (by rw [h2]; exact h3)
  have h6 : toModel (MathFunctions.sqrt x) = Model.sqrt (toModel x) :=
    ExecFloat.Binary.toModel_ofModel _
  have h7 := Model.mixedError_toReal_of_eq_roundAt
    (Model.toReal_sqrt_eq_roundAt (toModel x) hformat h1 h5)
  have h8 := Model.isFinite_sqrt_of_isFinite (toModel x) hformat h1 h5
  rw [← h6] at h7 h8
  change MixedError _ √(toReal x) _ _ at h7
  rw [h2] at h7
  exact ⟨h8, h4 h7⟩

omit hformat in
/-- The two products of `Expr.leaky` within their estimates. -/
theorem estimate_leaky {a b : Nat} {ea eb p q : Estimate}
    (hea : ρ.estimate box (.code a) = some ea) (heb : ρ.estimate box (.code b) = some eb)
    (hva : ρ.Holds ea (V a) (V a)) (hvb : ρ.Holds eb (V b) (V b))
    (hp : ρ.estimate box (.mul (.code a) (.code b)) = some p)
    (hq : ρ.estimate box
      (.mul (.relu (.code a)) (.add (.const 1) (.neg (.code b)))) = some q) :
    |V a * V b| * 2 ^ ρ.scale ≤ p.magnitude ∧
      |max (V a) 0 * (1 + -V b)| * 2 ^ ρ.scale ≤ q.magnitude := by
  have hs : (0 : ℝ) ≤ 2 ^ ρ.scale := by positivity
  obtain ⟨ea', hea', hp⟩ := Option.bind_eq_some_iff.1 hp
  obtain rfl : ea = ea' := Option.some.inj (hea.symm.trans hea')
  obtain ⟨eb', heb', hp⟩ := Option.bind_eq_some_iff.1 hp
  obtain rfl : eb = eb' := Option.some.inj (heb.symm.trans heb')
  refine ⟨(hρ.round hp (hva.mul hvb).1 (v := V a * V b)
    (by rw [sub_self, abs_zero, zero_mul]; positivity)).2.1.magnitude, ?_⟩
  obtain ⟨er, her, hq⟩ := Option.bind_eq_some_iff.1 hq
  obtain rfl : ea = er := Option.some.inj (hea.symm.trans her)
  obtain ⟨es, hes, hq⟩ := Option.bind_eq_some_iff.1 hq
  obtain ⟨en, hen, hes⟩ := Option.bind_eq_some_iff.1 hes
  obtain rfl : eb = en := Option.some.inj (heb.symm.trans hen)
  have h5 : |(1 : ℝ) + -V b| * 2 ^ ρ.scale ≤
      (⌈|(1 : ℚ)| * 2 ^ ρ.scale⌉₊ + eb.magnitude : ℕ) := by
    have h6 := mul_le_mul_of_nonneg_right (abs_add_le (1 : ℝ) (-V b)) hs
    have h7 : ((|(1 : ℚ)| * 2 ^ ρ.scale : ℚ) : ℝ) ≤
      ((⌈|(1 : ℚ)| * 2 ^ ρ.scale⌉₊ : ℚ) : ℝ) := Rat.cast_le.2 (Nat.le_ceil _)
    have h8 := hvb.magnitude
    rw [abs_neg, add_mul] at h6
    push_cast at h7 ⊢
    linarith
  have h6 : ρ.Holds ea (max (V a) 0) (max (V a) 0) := by
    refine ⟨(mul_le_mul_of_nonneg_right ?_ hs).trans hva.magnitude, by simp⟩
    rcases le_total (V a) 0 with h | h <;> simp [h]
  have h7 := (hρ.round hes h5 (v := 1 + -V b) (by simp)).2.1
  exact (hρ.round hq (h6.mul h7).1 (v := max (V a) 0 * (1 + -V b))
    (by rw [sub_self, abs_zero, zero_mul]; positivity)).2.1.magnitude

omit hformat hρ in
/-- A finite value is positive exactly when its real value is. -/
theorem pos_iff_toReal_pos (hx : isFinite x = true) : x > 0 ↔ 0 < toReal x := by
  have h := lt_iff_toReal_lt (isFinite_zero : isFinite (0 : Value) = true) hx
  rw [toReal_zero] at h
  exact h

theorem Rounded.leakyReLU {a b : Nat} (hx : Rounded ρ box V x (.code a))
    (hy : Rounded ρ box V y (.code b)) :
    Rounded ρ box V (letI : DecidableRel ((· > ·) : Value → Value → Prop) :=
      Algebraic.decidableGT; Activation.leakyReLU x y) (.leaky (.code a) (.code b)) := by
  refine .ofEstimate (by simp [Expr.leaky]) fun est hest => ?_
  obtain ⟨p, hp, hest⟩ := Option.bind_eq_some_iff.1 hest
  obtain ⟨q, hq, hest⟩ := Option.bind_eq_some_iff.1 hest
  obtain ⟨h1, h2⟩ := hx.code a rfl
  obtain ⟨h3, h4⟩ := hy.code b rfl
  obtain ⟨ea, hea, hp'⟩ := Option.bind_eq_some_iff.1 hp
  obtain ⟨eb, heb, -⟩ := Option.bind_eq_some_iff.1 hp'
  have hxa := (hx.estimate ea hea).2
  have hyb := (hy.estimate eb heb).2
  have hva : ρ.Holds ea (V a) (V a) := by rwa [h2] at hxa
  have hvb : ρ.Holds eb (V b) (V b) := by rwa [h4] at hyb
  obtain ⟨hprod, hrest⟩ := estimate_leaky hρ hea heb hva hvb hp hq
  have hv : (Expr.leaky (.code a) (.code b)).eval V = V a * V b + max (V a) 0 * (1 + -V b) := by
    simp [Expr.leaky, Expr.eval]
  rw [hv]
  have hgt := pos_iff_toReal_pos h1
  rw [h2] at hgt
  unfold Activation.leakyReLU
  split
  · next hpos =>
    have hpos := hgt.1 hpos
    rw [max_eq_left hpos.le] at hrest ⊢
    have hsum : V a * V b + V a * (1 + -V b) = V a := by ring
    refine ⟨h1, ?_⟩
    rw [hsum, h2]
    refine (hρ.round hest ?_ (by rw [sub_self, abs_zero, zero_mul]; positivity)).2.1
    have h5 := mul_le_mul_of_nonneg_right (abs_add_le (V a * V b) (V a * (1 + -V b)))
      (by positivity : (0 : ℝ) ≤ 2 ^ ρ.scale)
    rw [hsum] at h5
    push_cast
    linarith
  · next hneg =>
    have hneg : V a ≤ 0 := not_lt.1 (mt hgt.2 hneg)
    obtain ⟨h5, h6⟩ := Rounded.ofProduct (x := y * x) hρ hxa hyb hea heb hp fun h7 => by
      rw [mul_comm] at h7 ⊢
      have h8 := isFinite_mul_of_mixedError h3 h1 (.refl _) (by simpa using h7) hformat
      exact ⟨h8, mul_rounding h8 hformat⟩
    refine ⟨h5, ?_⟩
    rw [max_eq_right hneg, zero_mul, add_zero]
    exact (hρ.round hest (h6.magnitude.trans (by push_cast; simp))
      (h6.error.trans (by push_cast; simp))).2.1

/-- **The operations of the layers keep `Rounded`** in an IEEE format, whose units the rounding
`ρ` covers, where the codes' values lie in the boxes. -/
theorem interprets_rounded (hbox : InBoxes ρ.scale box V) :
    Interprets (Rounded (format := format) (plan := plan) (code := code) ρ box V) where
  zero := .ofEstimate (by exact fun a h => by cases h) fun est hest => by
    obtain rfl : ⟨0, 0⟩ = est := Option.some.inj hest
    exact ⟨isFinite_zero, by constructor <;> simp⟩
  add hx hy := hx.add hformat hρ hy
  mul hx hy := hx.mul hformat hρ hy
  detach hx := hx
  sub hx hy := hx.sub hformat hρ hy
  neg hx := hx.neg
  square hx := hx.mul hformat hρ hx
  abs hx := hx.abs hformat
  relu hx := hx.relu
  maximum hx hy := hx.maximum hy
  minimum hx hy := hx.minimum hy
  divNat n hx := hx.divNat hformat hρ n
  div hx hy := hx.div hformat hρ hbox hy
  reciprocal hx := hx.reciprocal hformat hρ hbox
  sqrt hx := hx.sqrt hformat hρ hbox
  leakyReLU hx hy := hx.leakyReLU hformat hρ hy

end Format

end TorchLean.Certificate.Branch
