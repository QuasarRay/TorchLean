/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Rounding

/-!
# The arithmetic of a run

One system describes the runs of a graph over the reals and in a binary format. `Semantics` is what
the compiler needs of a scalar type: the finite values and the reals that they are, a relation
between values and expressions that the operations of the layers keep (`Interprets`), and a bound of
the distance between a computed entry and the value of its expression (`roundingError`). The
compiler adds a constant of that size to the entry, so the value that the run computes solves the
system exactly.

`realSemantics` serves the reals with any rounding, since an exact entry is within every bound, and
`formatSemantics` an IEEE format with the rounding `Rounding.ofFormat`.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open TorchLean.Tensor
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open FloatLib.Floats.ExecFloat.Binary

/-! ## Integer boxes of codes -/

/-- The integer box of a known code, in units of `2 ^ -scale`. That of a constant is read off its
weight, and starts at zero or above where the constant does. -/
def Builder.intBox (B : Builder) (a : Nat) : Option (Int × Int) :=
  if a % 2 = 0 then
    if a / 2 < B.system.size then
      some (B.system.lo.getD (a / 2) 0, B.system.hi.getD (a / 2) 0)
    else none
  else (B.constants[a / 2]?).map fun c =>
    let radius : Int := (c.error >>> B.system.weightBits : Nat) + 1
    let lo := (c.weight - radius) * 2 ^ B.scale / 2 ^ B.system.weightBits
    let hi := (c.weight + radius) * 2 ^ B.scale / 2 ^ B.system.weightBits + 1
    (if 0 ≤ c.lo then max lo 0 else lo, hi)

theorem Builder.Valid.inBoxes {B : Builder} {V : Nat → ℝ} (h : B.Valid V) :
    InBoxes B.scale B.intBox V := by
  intro a lo hi ha
  unfold Builder.intBox at ha
  split at ha
  · next h0 =>
    split at ha
    · next hk =>
      cases ha
      obtain ⟨-, -, h1, h2⟩ := h.unknown_mem (a := a) (by simpa [Known, h0] using hk) h0
      rw [mul_comm]
      exact ⟨h1, h2⟩
    · cases ha
  · next h0 =>
    obtain ⟨c, hc, ha⟩ := Option.map_eq_some_iff.1 ha
    obtain ⟨hj, rfl⟩ := Array.getElem?_eq_some_iff.1 hc
    have hV := h.constant _ hj
    rw [show 2 * (a / 2) + 1 = a by omega] at hV
    generalize B.constants[a / 2] = c at ha hV
    dsimp only at ha
    set r := c.error >>> B.system.weightBits with hr
    have hb : (0 : ℝ) < 2 ^ B.system.weightBits := by positivity
    have hs : (0 : ℝ) < 2 ^ B.scale := by positivity
    have h1 : |2 ^ B.system.weightBits * V a - c.weight| ≤ (r : ℝ) + 1 := by
      have := Rounding.le_shiftRight_add_one hV.near
      push_cast at this
      exact this
    obtain ⟨h2, h3⟩ := abs_le.1 h1
    have hdiv : ∀ n : Int, ((n / 2 ^ B.system.weightBits : Int) : ℝ) * 2 ^ B.system.weightBits ≤ n ∧
        (n : ℝ) ≤ ((n / 2 ^ B.system.weightBits : Int) + 1 : ℝ) * 2 ^ B.system.weightBits :=
      fun n => by
        have h4 : (0 : Int) < 2 ^ B.system.weightBits := by positivity
        constructor
        · exact_mod_cast Int.ediv_mul_le n h4.ne'
        · exact_mod_cast (Int.lt_ediv_add_one_mul_self n h4).le
    have hlo : (((c.weight - ((r : Int) + 1)) * 2 ^ B.scale / 2 ^ B.system.weightBits : Int) : ℝ) ≤
        V a * 2 ^ B.scale := by
      refine le_of_mul_le_mul_right ((hdiv _).1.trans ?_) hb
      push_cast
      have := mul_le_mul_of_nonneg_right
        (show (c.weight : ℝ) - (r + 1) ≤ 2 ^ B.system.weightBits * V a by linarith) hs.le
      linarith
    cases ha
    constructor
    · split
      · next hc0 =>
        push_cast
        refine max_le (by exact_mod_cast hlo) (mul_nonneg (le_trans ?_ hV.lo) hs.le)
        exact_mod_cast hc0
      · exact hlo
    · refine le_of_mul_le_mul_right (le_trans ?_ ((hdiv
        ((c.weight + ((r : Int) + 1)) * 2 ^ B.scale)).2.trans (le_of_eq ?_))) hb
      · push_cast
        have := mul_le_mul_of_nonneg_right
          (show 2 ^ B.system.weightBits * V a ≤ (c.weight : ℝ) + (r + 1) by linarith) hs.le
        linarith
      · push_cast
        ring

/-! ## Semantics -/

/-- A bound of the distance between a computed entry and the value of its expression: none in the
reals, and that of the estimate where the arithmetic rounds. -/
def roundingError (rounding : Option Rounding) (box : Nat → Option (Int × Int)) (e : Expr) :
    Option ℚ :=
  match rounding with
  | none => some 0
  | some ρ => (ρ.estimate box e).map fun est => est.error / 2 ^ (ρ.scale + ρ.digits)

theorem roundingError_nonneg {rounding : Option Rounding} {box : Nat → Option (Int × Int)}
    {e : Expr} {δ : ℚ} (h : roundingError rounding box e = some δ) : 0 ≤ δ := by
  unfold roundingError at h
  split at h
  · exact (Option.some.inj h).le
  · obtain ⟨est, -, rfl⟩ := Option.map_eq_some_iff.1 h
    positivity

/-- What values of the scalar type `α` compute: the reals that the finite ones are, and the
expressions that they come within the rounding error of. The relation refers to boxes in the units
of the rounding, `2 ^ -scale`. -/
structure Semantics (α : Type) [Storage α] [Context α] (rounding : Option Rounding)
    (scale : Nat) where
  /-- The value is a real. -/
  Finite : α → Prop
  /-- The real that a finite value is. -/
  value : α → ℝ
  /-- The value computes the expression. -/
  Rel : (Nat → Option (Int × Int)) → (Nat → ℝ) → α → Expr → Prop
  /-- The operations of the layers keep the relation. -/
  interprets : ∀ {box V}, InBoxes scale box V → Interprets (Rel box V)
  /-- A finite value of a code computes it. -/
  code : ∀ {box V x a}, InBoxes scale box V → Finite x → value x = V a → Rel box V x (.code a)
  /-- A value that computes an expression is finite and within the rounding error of it. -/
  near : ∀ {box V x e δ}, Rel box V x e → roundingError rounding box e = some δ →
    Finite x ∧ |value x - e.eval V| ≤ δ

/-- The reals, for every rounding: the entries are exact. -/
noncomputable def realSemantics (rounding : Option Rounding) (scale : Nat) :
    Semantics ℝ rounding scale where
  Finite _ := True
  value x := x
  Rel _ V x e := x = e.eval V
  interprets _ := interprets_real _
  code _ _ h := h
  near h hδ := ⟨trivial, by
    rw [h, sub_self, abs_zero]
    exact_mod_cast roundingError_nonneg hδ⟩

/-- An IEEE format, with a rounding that covers its own. -/
noncomputable def formatSemantics {format : FloatFormat} {plan : Configured.StoragePlan format}
    {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code] (hformat : format.isIEEE = true)
    {ρ : Rounding} (hρ : ρ.Covers format) :
    Semantics (ExecFloat (Configured.Family format code plan)) (some ρ) ρ.scale where
  Finite x := isFinite x = true
  value := toReal
  Rel box V x e := Rounded ρ box V x e
  interprets hbox := interprets_rounded hformat hρ hbox
  code hbox h h' := .ofCode hbox h h'
  near h hδ := by
    obtain ⟨est, hest, rfl⟩ := Option.map_eq_some_iff.1 hδ
    obtain ⟨h1, h2⟩ := h.estimate est hest
    refine ⟨h1, ?_⟩
    push_cast
    rw [le_div_iff₀ (by positivity)]
    exact h2.error

/-! ## Entries with a rounding error -/

/-- The code of a value within `δ` of the expression. -/
def Builder.compileNear (B : Builder) (e : Expr) (δ : ℚ) : Except String (Builder × Nat) :=
  if δ = 0 then B.compile e
  else
    let (B, c) := B.pushConstant (-δ) δ
    B.compile (.add e (.code c))

theorem Builder.compileNear_sound {B : Builder} {V : Nat → ℝ} (h : B.Valid V) {e : Expr}
    (he : e.Codes B.Known) {δ : ℚ} {v : ℝ} (hv : |v - e.eval V| ≤ δ) {r : Builder × Nat}
    (hr : B.compileNear e δ = .ok r) : B.Compiles V r v := by
  unfold Builder.compileNear at hr
  split at hr
  · next h0 =>
    rw [h0, Rat.cast_zero] at hv
    rw [sub_eq_zero.1 (abs_nonpos_iff.1 hv)]
    exact Builder.compile_sound h he hr
  · obtain ⟨h1, h2⟩ := abs_le.1 hv
    refine (Builder.compiles_pushConstant h (lo := -δ) (hi := δ) (v := v - e.eval V)
      (by push_cast; exact h1) h2).bind fun V' hV' hB hk hval => ?_
    obtain ⟨h3, h4⟩ := hB.codes he
    have := Builder.compile_sound hV' (e := .add e (.code (B.pushConstant (-δ) δ).2)) ⟨h3, hk⟩ hr
    rwa [Expr.eval, h4, Expr.eval, hval, add_sub_cancel] at this

end TorchLean.Certificate.Branch
