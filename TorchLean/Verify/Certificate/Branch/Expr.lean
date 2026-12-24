/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.Verify.Certificate.Branch.Build
public import Mathlib.Data.Rat.Floor
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Rat.Cast.CharZero
import Mathlib.Data.Rat.Cast.Lemmas
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Expressions compiled to a system of unknowns

A `Builder` holds a system and a table of constants, each a real known to lie in an interval of
rationals. A code names one of them: `2 k` the unknown `k` and `2 j + 1` the constant `j`. An `Expr`
is an expression over codes with sums, products, reciprocals, square roots, `max` and ReLU, the
operations that a network without transcendental functions performs. `Builder.compile` turns an
expression into a code: an affine expression into one row, each ReLU and each maximum into a ReLU
unknown, a product of two unknowns and a reciprocal or square root of one into an unknown with a box
alone.

`Builder.Valid B V` says that the values `V` of the codes solve the system and lie in the constants'
intervals, and `Builder.Compiles` that a compiled code has the value of its expression at values
that extend `V`. `Builder.compile_sound` proves it.

A weight is rounded to the nearest multiple of `2 ^ -weightBits`. The distance to the constant,
times the largest magnitude of the unknown in its box, widens the row's constant.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

/-- A real known to lie between two rationals, and the weight that stands for it in a row. -/
structure Constant where
  /-- The lower end. -/
  lo : ℚ
  /-- The upper end. -/
  hi : ℚ
  /-- The weight, times `2 ^ weightBits`. -/
  weight : Int
  /-- The largest distance of `2 ^ weightBits` times the real to the weight, times
  `2 ^ weightBits`. -/
  error : Nat
  deriving Repr, Inhabited

namespace Constant

/-- The constant of an interval, at `bits` binary digits of the weight: the multiple of `2 ^ -bits`
nearest to the lower end. The divisions are of integers, so a network's weights take no `gcd`. -/
def ofBounds (bits : Nat) (lo hi : ℚ) : Constant :=
  let unit : Int := (1 <<< bits : Nat)
  let weight := (2 * (lo.num * unit) + lo.den) / (2 * lo.den)
  { lo, hi, weight
    error := (max (-((weight * hi.den - hi.num * unit) * unit / hi.den))
      (-((lo.num * unit - weight * lo.den) * unit / lo.den))).toNat }

/-- The real `x` lies in the interval and within the error of the weight. -/
structure Holds (bits : Nat) (c : Constant) (x : ℝ) : Prop where
  /-- The lower end is below. -/
  lo : (c.lo : ℝ) ≤ x
  /-- The upper end is above. -/
  hi : x ≤ c.hi
  /-- The weight is near. -/
  near : |2 ^ bits * x - c.weight| * 2 ^ bits ≤ c.error

theorem ofBounds_holds {bits : Nat} {lo hi : ℚ} {x : ℝ} (hlo : (lo : ℝ) ≤ x) (hhi : x ≤ hi) :
    (ofBounds bits lo hi).Holds bits x := by
  refine ⟨hlo, hhi, ?_⟩
  have hB : (0 : ℝ) < 2 ^ bits := by positivity
  have hunit : (((1 <<< bits : Nat) : Int) : ℝ) = 2 ^ bits := by simp [Nat.one_shiftLeft]
  -- A quotient rounded up is at least the quotient.
  have key : ∀ (q : ℚ) (n : Int) (r : ℝ), (n : ℝ) = -(r * q.den) →
      r ≤ ((-(n / (q.den : Int)) : Int) : ℝ) := fun q n r hr => by
    have hd : (0 : ℝ) < q.den := by exact_mod_cast q.pos
    have h : ((n / (q.den : Int) : Int) : ℝ) * q.den ≤ n := by
      exact_mod_cast Int.ediv_mul_le n (b := (q.den : Int)) (by exact_mod_cast q.pos.ne')
    push_cast at h ⊢
    nlinarith
  have hq : ∀ q : ℚ, (q.num : ℝ) = q * q.den := fun q => by
    exact ((eq_div_iff (by exact_mod_cast q.pos.ne')).1 (Rat.cast_def q)).symm
  simp only [ofBounds]
  generalize ((1 <<< bits : Nat) : Int) = unit at hunit
  generalize (2 * (lo.num * unit) + lo.den) / (2 * lo.den) = w
  have h1 := key hi ((w * hi.den - hi.num * unit) * unit)
    ((hi * 2 ^ bits - w) * 2 ^ bits) (by push_cast [hunit]; rw [hq hi]; ring)
  have h2 := key lo ((lo.num * unit - w * lo.den) * unit)
    ((w - lo * 2 ^ bits) * 2 ^ bits) (by push_cast [hunit]; rw [hq lo]; ring)
  refine le_trans ?_ (Int.cast_le (R := ℝ).2 (Int.self_le_toNat _))
  rw [Int.cast_max]
  rw [← abs_of_pos hB, ← abs_mul, abs_of_pos hB, abs_le']
  constructor
  · refine (le_max_left _ _).trans' (h1.trans' ?_)
    refine mul_le_mul_of_nonneg_right ?_ hB.le
    have := mul_le_mul_of_nonneg_left hhi hB.le
    linarith
  · refine (le_max_right _ _).trans' (h2.trans' ?_)
    rw [← neg_mul]
    refine mul_le_mul_of_nonneg_right ?_ hB.le
    have := mul_le_mul_of_nonneg_left hlo hB.le
    linarith

end Constant

/-- An expression over codes. -/
inductive Expr where
  /-- Zero. -/
  | zero
  /-- The value of a code. -/
  | code (a : Nat)
  /-- A rational. -/
  | const (q : ℚ)
  /-- A sum. -/
  | add (e f : Expr)
  /-- A negation. -/
  | neg (e : Expr)
  /-- A product. -/
  | mul (e f : Expr)
  /-- A reciprocal. -/
  | inv (e : Expr)
  /-- A square root. -/
  | sqrt (e : Expr)
  /-- A ReLU. -/
  | relu (e : Expr)
  /-- A maximum. -/
  | max (e f : Expr)
  deriving Inhabited

namespace Expr

/-- The value of an expression where the codes have the values `V`. -/
noncomputable def eval (V : Nat → ℝ) : Expr → ℝ
  | zero => 0
  | code a => V a
  | const q => q
  | add e f => eval V e + eval V f
  | neg e => -eval V e
  | mul e f => eval V e * eval V f
  | inv e => (eval V e)⁻¹
  | sqrt e => √(eval V e)
  | relu e => Max.max (eval V e) 0
  | max e f => Max.max (eval V e) (eval V f)

/-- Every code of the expression satisfies `p`. -/
def Codes (p : Nat → Prop) : Expr → Prop
  | zero | const _ => True
  | code a => p a
  | add e f | mul e f | max e f => e.Codes p ∧ f.Codes p
  | neg e | inv e | sqrt e | relu e => e.Codes p

instance Codes.decidable (p : Nat → Prop) [DecidablePred p] : (e : Expr) → Decidable (e.Codes p)
  | zero | const _ => .isTrue trivial
  | code a => inferInstanceAs (Decidable (p a))
  | add e f | mul e f | max e f =>
      have := decidable p e
      have := decidable p f
      inferInstanceAs (Decidable (e.Codes p ∧ f.Codes p))
  | neg e | inv e | sqrt e | relu e => decidable p e

theorem Codes.mono {p q : Nat → Prop} (h : ∀ a, p a → q a) : ∀ {e : Expr}, e.Codes p → e.Codes q
  | zero, _ | const _, _ => trivial
  | code a, he => h a he
  | add _ _, he | mul _ _, he | max _ _, he => ⟨he.1.mono h, he.2.mono h⟩
  | neg e, he | inv e, he | sqrt e, he | relu e, he => Codes.mono (e := e) h he

theorem eval_congr {V W : Nat → ℝ} : ∀ {e : Expr}, e.Codes (fun a => W a = V a) →
    e.eval W = e.eval V
  | zero, _ | const _, _ => rfl
  | code _, h => h
  | add _ _, h | mul _ _, h | max _ _, h => by
      simp only [eval, eval_congr h.1, eval_congr h.2]
  | neg e, h | inv e, h | sqrt e, h | relu e, h => by simp only [eval, eval_congr (e := e) h]

end Expr

/-- A system under construction and its table of constants. -/
structure Builder where
  /-- The unknowns so far. -/
  system : System := {}
  /-- The constants so far. -/
  constants : Array Constant := #[]
  /-- The binary scale of the boxes: an unknown of the system is `2 ^ scale` times the real value of
  its code. -/
  scale : Nat := 24

namespace Builder

/-- The unknowns of the system where the codes have the values `V`. -/
noncomputable def unknowns (B : Builder) (V : Nat → ℝ) (k : Nat) : ℝ := 2 ^ B.scale * V (2 * k)

/-- The code names an unknown or a constant of the builder. -/
def Known (B : Builder) (a : Nat) : Prop :=
  if a % 2 = 0 then a / 2 < B.system.size else a / 2 < B.constants.size

instance (B : Builder) : DecidablePred B.Known := fun _ => by
  unfold Known
  infer_instance

/-- The values `V` of the codes solve the system and lie in the constants' intervals. -/
structure Valid (B : Builder) (V : Nat → ℝ) : Prop where
  /-- The system is well formed. -/
  wellFormed : B.system.WellFormed
  /-- The unknowns solve the system. -/
  sat : B.system.Sat (B.unknowns V)
  /-- The constants hold. -/
  constant : ∀ j (h : j < B.constants.size),
    B.constants[j].Holds B.system.weightBits (V (2 * j + 1))

/-- The builder `B'` with values `V'` keeps every code of `B` and its value in `V`. -/
structure Extends (B : Builder) (V : Nat → ℝ) (B' : Builder) (V' : Nat → ℝ) : Prop where
  /-- The scale is kept. -/
  scale : B'.scale = B.scale
  /-- The scale of the weights is kept. -/
  weightBits : B'.system.weightBits = B.system.weightBits
  /-- The codes are kept. -/
  known : ∀ a, B.Known a → B'.Known a
  /-- The values are kept. -/
  value : ∀ a, B.Known a → V' a = V a

theorem Extends.refl (B : Builder) (V : Nat → ℝ) : B.Extends V B V :=
  ⟨rfl, rfl, fun _ h => h, fun _ _ => rfl⟩

theorem Extends.trans {B₁ B₂ B₃ : Builder} {V₁ V₂ V₃ : Nat → ℝ} (h : B₁.Extends V₁ B₂ V₂)
    (h' : B₂.Extends V₂ B₃ V₃) : B₁.Extends V₁ B₃ V₃ :=
  ⟨h'.scale.trans h.scale, h'.weightBits.trans h.weightBits, fun a ha => h'.known a (h.known a ha),
    fun a ha => (h'.value a (h.known a ha)).trans (h.value a ha)⟩

/-- The code `r.2` of the builder `r.1` has the value `v`, at values that keep those of `B`. -/
def Compiles (B : Builder) (V : Nat → ℝ) (r : Builder × Nat) (v : ℝ) : Prop :=
  ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ r.1.Known r.2 ∧ V' r.2 = v

/-! ## New codes -/

/-- A new constant. Its code is read before the push, which then owns the array and does not copy
it. -/
def pushConstant (B : Builder) (lo hi : ℚ) : Builder × Nat :=
  let code := 2 * B.constants.size + 1
  ({ B with constants := B.constants.push (.ofBounds B.system.weightBits lo hi) }, code)

/-- A new unknown. Its code is read before the push, as in `pushConstant`. -/
def pushUnknown (B : Builder) (lo hi : Int) (kind : Nat) (entries : List (Nat × Nat) := [])
    (constLo constHi : Int := 0) : Builder × Nat :=
  let code := 2 * B.system.size
  ({ B with system := B.system.push lo hi kind entries constLo constHi }, code)

variable {B : Builder} {V : Nat → ℝ}

theorem known_two_mul {k : Nat} : B.Known (2 * k) ↔ k < B.system.size := by
  simp [Known]

theorem known_two_mul_add_one {j : Nat} : B.Known (2 * j + 1) ↔ j < B.constants.size := by
  have h1 : (2 * j + 1) % 2 = 1 := by omega
  have h2 : (2 * j + 1) / 2 = j := by omega
  simp [Known, h1, h2]

/-- A code is `2 k` or `2 j + 1`. -/
theorem code_cases (a : Nat) :
    (a % 2 = 0 ∧ a = 2 * (a / 2)) ∨ (a % 2 = 1 ∧ a = 2 * (a / 2) + 1) := by
  omega

theorem compiles_pushConstant (h : B.Valid V) {lo hi : ℚ} {v : ℝ} (hlo : (lo : ℝ) ≤ v)
    (hhi : v ≤ hi) : B.Compiles V (B.pushConstant lo hi) v := by
  refine ⟨Function.update V (2 * B.constants.size + 1) v, ⟨h.wellFormed, ?_, fun j hj => ?_⟩,
    ⟨rfl, rfl, fun a ha => ?_, fun a ha => ?_⟩, ?_, by simp [pushConstant]⟩
  · have : (B.pushConstant lo hi).1.unknowns (Function.update V (2 * B.constants.size + 1) v) =
        B.unknowns V := by
      funext k
      simp only [unknowns, pushConstant]
      rw [Function.update_of_ne (by omega)]
    rw [this]
    exact h.sat
  · simp only [pushConstant, Array.size_push] at hj ⊢
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    · rw [Array.getElem_push_lt hj, Function.update_of_ne (by omega)]
      exact h.constant j hj
    · simp only [Array.getElem_push_eq, Function.update_self]
      exact Constant.ofBounds_holds hlo hhi
  · rcases code_cases a with ⟨h0, h1⟩ | ⟨h0, h1⟩
    · rw [h1, known_two_mul] at ha ⊢
      exact ha
    · rw [h1, known_two_mul_add_one] at ha ⊢
      simp only [pushConstant, Array.size_push]
      omega
  · refine Function.update_of_ne ?_ _ _
    rintro rfl
    rw [known_two_mul_add_one] at ha
    omega
  · simp [pushConstant, known_two_mul_add_one]

theorem compiles_pushUnknown (h : B.Valid V) {lo hi : Int} {kind : Nat}
    {entries : List (Nat × Nat)} {constLo constHi : Int} {v : ℝ}
    (hlo : (lo : ℝ) ≤ 2 ^ B.scale * v) (hhi : 2 ^ B.scale * v ≤ hi)
    (he : B.system.NewEquation (B.unknowns V) (2 ^ B.scale * v) kind entries constLo constHi) :
    B.Compiles V (B.pushUnknown lo hi kind entries constLo constHi) v := by
  have hself : (B.pushUnknown lo hi kind entries constLo constHi).1.unknowns
      (Function.update V (2 * B.system.size) v) B.system.size = 2 ^ B.scale * v := by
    simp [unknowns, pushUnknown]
  refine ⟨Function.update V (2 * B.system.size) v,
    ⟨h.wellFormed.push .., h.sat.push h.wellFormed (fun k hk => ?_) ?_ ?_ ?_, fun j hj => ?_⟩,
    ⟨rfl, rfl, fun a ha => ?_, fun a ha => ?_⟩, ?_, by simp [pushUnknown]⟩
  · simp only [unknowns, pushUnknown]
    rw [Function.update_of_ne (by omega)]
  · rw [hself]; exact hlo
  · rw [hself]; exact hhi
  · rw [hself]; exact he
  · rw [Function.update_of_ne (by omega)]
    exact h.constant j hj
  · rcases code_cases a with ⟨h0, h1⟩ | ⟨h0, h1⟩
    · rw [h1, known_two_mul] at ha ⊢
      simp only [pushUnknown, System.size_push]
      omega
    · rw [h1, known_two_mul_add_one] at ha ⊢
      exact ha
  · refine Function.update_of_ne ?_ _ _
    rintro rfl
    rw [known_two_mul] at ha
    omega
  · simp [pushUnknown, known_two_mul]

/-! ## Rows -/

/-- An affine expression being collected: the entries of its row (`System.push`), the interval of
its constant, and the largest error of the rounded weights, times `2 ^ (2 weightBits)` in the units
of the boxes. -/
structure Row where
  /-- The unknown and sign of each entry with the magnitude of its weight. -/
  entries : List (Nat × Nat) := []
  /-- The lower end of the constant. -/
  lo : ℚ := 0
  /-- The upper end of the constant. -/
  hi : ℚ := 0
  /-- The error of the weights. -/
  error : Nat := 0

/-- The row holds the value `v`: its entries name unknowns of the system, and some constant of its
interval with them comes within the error of `v`. -/
def Row.Holds (B : Builder) (V : Nat → ℝ) (r : Row) (v : ℝ) : Prop :=
  (∀ e ∈ r.entries, e.1 / 2 < B.system.size) ∧ ∃ c : ℝ, (r.lo : ℝ) ≤ c ∧ c ≤ r.hi ∧
    |2 ^ B.system.weightBits * (2 ^ B.scale * (v - c)) -
        System.entriesSum r.entries (B.unknowns V)| * 2 ^ B.system.weightBits ≤ r.error

theorem Row.holds_zero (B : Builder) (V : Nat → ℝ) : Row.Holds B V {} 0 :=
  ⟨by simp, 0, by simp, by simp, by simp [System.entriesSum]⟩

theorem Row.Holds.extend {r : Row} {v : ℝ} (h : r.Holds B V v) {B' : Builder} {V' : Nat → ℝ}
    (hB : B.Extends V B' V') : r.Holds B' V' v := by
  obtain ⟨h1, c, h2, h3, h4⟩ := h
  refine ⟨fun e he => known_two_mul.1 (hB.known _ (known_two_mul.2 (h1 e he))), c, h2, h3, ?_⟩
  rw [hB.scale, hB.weightBits]
  have : System.entriesSum r.entries (B'.unknowns V') =
      System.entriesSum r.entries (B.unknowns V) := by
    unfold System.entriesSum
    refine congrArg List.sum (List.map_congr_left fun e he => ?_)
    have : B'.unknowns V' (e.1 / 2) = B.unknowns V (e.1 / 2) := by
      unfold unknowns
      rw [hB.scale, hB.value _ (known_two_mul.2 (h1 e he))]
    simp only [System.signed, this]
  rw [this]
  exact h4

/-- The row with an entry of weight `w` on unknown `k`, within `error` of its real weight. -/
def Row.addEntry (r : Row) (k : Nat) (w : Int) (error : Nat) : Row :=
  { r with
    entries := if w = 0 then r.entries else
      (2 * k + (if w < 0 then 1 else 0), w.natAbs) :: r.entries
    error := r.error + error }

theorem Row.Holds.addEntry {r : Row} {v : ℝ} (h : r.Holds B V v) {k : Nat} (hk : k < B.system.size)
    {w : Int} {error : Nat} {u : ℝ}
    (hu : |2 ^ B.system.weightBits * (2 ^ B.scale * u) - w * B.unknowns V k| *
      2 ^ B.system.weightBits ≤ error) : (r.addEntry k w error).Holds B V (v + u) := by
  obtain ⟨h1, c, h2, h3, h4⟩ := h
  have hsum : System.entriesSum (r.addEntry k w error).entries (B.unknowns V) =
      System.entriesSum r.entries (B.unknowns V) + w * B.unknowns V k := by
    unfold Row.addEntry
    by_cases h0 : w = 0
    · simp [h0]
    · by_cases hneg : w < 0
      · have : ((w.natAbs : Nat) : ℝ) = -w := by
          rw [Nat.cast_natAbs, Int.cast_abs, abs_of_neg (by exact_mod_cast hneg)]
        simp only [h0, hneg, ite_true, ite_false, System.entriesSum, List.map_cons, List.sum_cons,
          System.signed_two_mul_add_one, this]
        ring
      · have : ((w.natAbs : Nat) : ℝ) = w := by
          rw [Nat.cast_natAbs, Int.cast_abs, abs_of_nonneg (by exact_mod_cast not_lt.1 hneg)]
        simp only [h0, hneg, ite_false, System.entriesSum, List.map_cons, List.sum_cons,
          Nat.add_zero, System.signed_two_mul, this]
        ring
  refine ⟨fun e he => ?_, c, h2, h3, ?_⟩
  · unfold Row.addEntry at he
    simp only at he
    split at he
    · exact h1 e he
    · rcases List.mem_cons.1 he with rfl | he
      · simp only
        split <;> omega
      · exact h1 e he
  · rw [hsum]
    have hB : (0 : ℝ) < 2 ^ B.system.weightBits := by positivity
    have := mul_le_mul_of_nonneg_right (abs_add_le
      (2 ^ B.system.weightBits * (2 ^ B.scale * (v - c)) -
        System.entriesSum r.entries (B.unknowns V))
      (2 ^ B.system.weightBits * (2 ^ B.scale * u) - w * B.unknowns V k)) hB.le
    rw [add_mul] at this
    refine le_trans (le_of_eq ?_) (this.trans ?_)
    · congr 2
      ring
    · unfold Row.addEntry
      push_cast
      linarith

/-- The row with a constant of an interval added. -/
def Row.addConstant (r : Row) (lo hi : ℚ) : Row := { r with lo := r.lo + lo, hi := r.hi + hi }

theorem Row.Holds.addConstant {r : Row} {v : ℝ} (h : r.Holds B V v) {lo hi : ℚ} {u : ℝ}
    (hlo : (lo : ℝ) ≤ u) (hhi : u ≤ hi) : (r.addConstant lo hi).Holds B V (v + u) := by
  obtain ⟨h1, c, h2, h3, h4⟩ := h
  refine ⟨h1, c + u, ?_, ?_, ?_⟩
  · simp only [Row.addConstant]; push_cast; linarith
  · simp only [Row.addConstant]; push_cast; linarith
  · rw [show v + u - (c + u) = v - c by ring]
    exact h4

/-! ## Operations on codes -/

/-- The interval of a constant's code. -/
def constant (B : Builder) (a : Nat) : Constant := B.constants.getD (a / 2) default

/-- The box of an unknown's code, as rationals. -/
def box (B : Builder) (a : Nat) : ℚ × ℚ :=
  if a % 2 = 0 then
    (B.system.lo.getD (a / 2) 0 / 2 ^ B.scale, B.system.hi.getD (a / 2) 0 / 2 ^ B.scale)
  else ((B.constant a).lo, (B.constant a).hi)

theorem Valid.constant_holds (h : B.Valid V) {a : Nat} (ha : B.Known a) (h1 : a % 2 = 1) :
    (B.constant a).Holds B.system.weightBits (V a) := by
  have hj : a / 2 < B.constants.size := by simpa [Known, h1] using ha
  have := h.constant _ hj
  rw [show 2 * (a / 2) + 1 = a by omega] at this
  have he : B.constant a = B.constants[a / 2] := by
    simp [Builder.constant, Array.getD_eq_getD_getElem?, hj]
  rwa [he]

theorem Valid.unknown_mem (h : B.Valid V) {a : Nat} (ha : B.Known a) (h0 : a % 2 = 0) :
    a / 2 < B.system.size ∧ B.unknowns V (a / 2) = 2 ^ B.scale * V a ∧
      (B.system.lo.getD (a / 2) 0 : ℝ) ≤ 2 ^ B.scale * V a ∧
      2 ^ B.scale * V a ≤ B.system.hi.getD (a / 2) 0 := by
  have hk : a / 2 < B.system.size := by simpa [Known, h0] using ha
  have he : B.unknowns V (a / 2) = 2 ^ B.scale * V a := by
    unfold unknowns
    rw [show 2 * (a / 2) = a by omega]
  exact ⟨hk, he, he ▸ (h.sat.inBox _ hk).1, he ▸ (h.sat.inBox _ hk).2⟩

/-- A code's value lies in its box. -/
theorem Valid.box_mem (h : B.Valid V) {a : Nat} (ha : B.Known a) :
    ((B.box a).1 : ℝ) ≤ V a ∧ V a ≤ (B.box a).2 := by
  have hs : (0 : ℝ) < 2 ^ B.scale := by positivity
  unfold box
  split
  · next h0 =>
    obtain ⟨-, -, h1, h2⟩ := h.unknown_mem ha h0
    push_cast
    exact ⟨(div_le_iff₀' hs).2 h1, (le_div_iff₀' hs).2 h2⟩
  · next h0 =>
    have := h.constant_holds ha (by omega)
    exact ⟨this.lo, this.hi⟩

/-- The row with a code added, negated when `neg` is set. -/
def Row.addCode (B : Builder) (r : Row) (neg : Bool) (a : Nat) : Row :=
  if a % 2 = 0 then
    r.addEntry (a / 2) (if neg then -2 ^ B.system.weightBits else 2 ^ B.system.weightBits) 0
  else
    let c := B.constant a
    if neg then r.addConstant (-c.hi) (-c.lo) else r.addConstant c.lo c.hi

/-- The sign of a term. -/
def sign (neg : Bool) : ℝ := if neg then -1 else 1

theorem Row.Holds.addCode {r : Row} {v : ℝ} (h : r.Holds B V v) (hB : B.Valid V) {a : Nat}
    (ha : B.Known a) (neg : Bool) : (r.addCode B neg a).Holds B V (v + sign neg * V a) := by
  unfold Row.addCode
  split
  · next h0 =>
    obtain ⟨hk, he, -, -⟩ := hB.unknown_mem ha h0
    refine h.addEntry hk (le_of_eq ?_)
    rw [he]
    cases neg <;> simp [sign]
  · next h0 =>
    have hc := hB.constant_holds ha (by omega)
    cases neg
    · simpa [sign] using h.addConstant hc.lo hc.hi
    · refine h.addConstant ?_ ?_ <;> simp only [sign, ite_true] <;> push_cast
      · linarith [hc.hi]
      · linarith [hc.lo]

/-- The least and the greatest of the four products of the ends of two intervals. -/
def products {K : Type} [Mul K] [Min K] [Max K] (a b : K × K) : K × K :=
  (min (min (a.1 * b.1) (a.1 * b.2)) (min (a.2 * b.1) (a.2 * b.2)),
    max (max (a.1 * b.1) (a.1 * b.2)) (max (a.2 * b.1) (a.2 * b.2)))

theorem products_mem {a b : ℝ × ℝ} {x y : ℝ} (hx : a.1 ≤ x ∧ x ≤ a.2) (hy : b.1 ≤ y ∧ y ≤ b.2) :
    (products a b).1 ≤ x * y ∧ x * y ≤ (products a b).2 := by
  unfold products
  have h1 : ∀ z, b.1 ≤ z → z ≤ b.2 → min (a.1 * z) (a.2 * z) ≤ x * z ∧
      x * z ≤ max (a.1 * z) (a.2 * z) := fun z _ _ => by
    rcases le_total 0 z with hz | hz
    · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right hx.1 hz),
        (mul_le_mul_of_nonneg_right hx.2 hz).trans (le_max_right _ _)⟩
    · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_right hx.2 hz),
        (mul_le_mul_of_nonpos_right hx.1 hz).trans (le_max_left _ _)⟩
  have h2 : min (x * b.1) (x * b.2) ≤ x * y ∧ x * y ≤ max (x * b.1) (x * b.2) := by
    rcases le_total 0 x with hz | hz
    · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left hy.1 hz),
        (mul_le_mul_of_nonneg_left hy.2 hz).trans (le_max_right _ _)⟩
    · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left hy.2 hz),
        (mul_le_mul_of_nonpos_left hy.1 hz).trans (le_max_left _ _)⟩
  have hb := hy.1.trans hy.2
  obtain ⟨h3, h4⟩ := h1 b.1 le_rfl hb
  obtain ⟨h5, h6⟩ := h1 b.2 hb le_rfl
  constructor
  · refine le_trans (le_min (le_trans ?_ h3) (le_trans ?_ h5)) h2.1
    · exact le_min ((min_le_left _ _).trans (min_le_left _ _))
        ((min_le_right _ _).trans (min_le_left _ _))
    · exact le_min ((min_le_left _ _).trans (min_le_right _ _))
        ((min_le_right _ _).trans (min_le_right _ _))
  · refine h2.2.trans (max_le (h4.trans ?_) (h6.trans ?_))
    · exact max_le ((le_max_left _ _).trans (le_max_left _ _))
        ((le_max_left _ _).trans (le_max_right _ _))
    · exact max_le ((le_max_right _ _).trans (le_max_left _ _))
        ((le_max_right _ _).trans (le_max_right _ _))

theorem products_cast (a b : ℚ × ℚ) :
    ((products a b).1 : ℝ) = (products ((a.1 : ℝ), (a.2 : ℝ)) ((b.1 : ℝ), (b.2 : ℝ))).1 ∧
      ((products a b).2 : ℝ) = (products ((a.1 : ℝ), (a.2 : ℝ)) ((b.1 : ℝ), (b.2 : ℝ))).2 := by
  simp only [products]
  push_cast
  exact ⟨rfl, rfl⟩

/-- An unknown with nothing but a box, from rational bounds of its value. -/
def pushBox (B : Builder) (lo hi : ℚ) : Builder × Nat :=
  B.pushUnknown ⌊lo * 2 ^ B.scale⌋ ⌈hi * 2 ^ B.scale⌉ 0

theorem compiles_pushBox (h : B.Valid V) {lo hi : ℚ} {v : ℝ} (hlo : (lo : ℝ) ≤ v) (hhi : v ≤ hi) :
    B.Compiles V (B.pushBox lo hi) v := by
  have hs : (0 : ℝ) < 2 ^ B.scale := by positivity
  refine compiles_pushUnknown h ?_ ?_ trivial
  · have h1 : ((⌊lo * 2 ^ B.scale⌋ : ℚ) : ℝ) ≤ ((lo * 2 ^ B.scale : ℚ) : ℝ) :=
      Rat.cast_le.2 (Int.floor_le _)
    push_cast at h1
    exact h1.trans ((mul_comm _ _).trans_le (mul_le_mul_of_nonneg_left hlo hs.le))
  · have h1 : ((hi * 2 ^ B.scale : ℚ) : ℝ) ≤ ((⌈hi * 2 ^ B.scale⌉ : ℚ) : ℝ) :=
      Rat.cast_le.2 (Int.le_ceil _)
    push_cast at h1
    exact ((mul_le_mul_of_nonneg_left hhi hs.le).trans_eq (mul_comm _ _)).trans h1

/-- The code of a row. A row without entries is a constant and a row that is one unknown is that
unknown. -/
def finish (B : Builder) (r : Row) : Builder × Nat :=
  let w := B.system.weightBits
  let e : ℚ := r.error / 2 ^ (2 * w)
  match r.entries with
  | [] => B.pushConstant (r.lo - e / 2 ^ B.scale) (r.hi + e / 2 ^ B.scale)
  | [(a, m)] =>
      if a % 2 = 0 ∧ m = 2 ^ w ∧ r.lo = 0 ∧ r.hi = 0 ∧ r.error = 0 then (B, a) else row w e
  | _ => row w e
where
  /-- The unknown of the row, with the box of its value by interval arithmetic. -/
  row (w : Nat) (e : ℚ) : Builder × Nat :=
    let constLo := ⌊r.lo * 2 ^ B.scale - e⌋
    let constHi := ⌈r.hi * 2 ^ B.scale + e⌉
    B.pushUnknown (B.system.entriesLeast 0 r.entries / 2 ^ w + constLo)
      (-(B.system.entriesLeast 1 r.entries / 2 ^ w) + constHi) 1 r.entries constLo constHi

theorem compiles_self (h : B.Valid V) {a : Nat} (ha : B.Known a) {v : ℝ} (hv : V a = v) :
    B.Compiles V (B, a) v := ⟨V, h, Extends.refl B V, ha, hv⟩

theorem compiles_finish (h : B.Valid V) {r : Row} {v : ℝ} (hr : r.Holds B V v) :
    B.Compiles V (B.finish r) v := by
  obtain ⟨h1, c, h2, h3, h4⟩ := hr
  have hs : (0 : ℝ) < 2 ^ B.scale := by positivity
  have hw : (0 : ℝ) < 2 ^ B.system.weightBits := by positivity
  set w := B.system.weightBits
  have h5 : |2 ^ w * (2 ^ B.scale * (v - c)) - System.entriesSum r.entries (B.unknowns V)| ≤
      2 ^ w * (r.error / 2 ^ (2 * w)) := by
    rw [← le_div_iff₀ hw] at h4
    refine h4.trans_eq ?_
    rw [two_mul, pow_add]
    field_simp
  obtain ⟨h6, h7⟩ := abs_le.1 h5
  have hrow : B.Compiles V (finish.row B r w (r.error / 2 ^ (2 * w))) v := by
    have hlo : ((⌊r.lo * 2 ^ B.scale - r.error / 2 ^ (2 * w)⌋ : Int) : ℝ) ≤
        r.lo * 2 ^ B.scale - r.error / 2 ^ (2 * w) := by
      have := Rat.cast_le (K := ℝ) |>.2 (Int.floor_le (r.lo * 2 ^ B.scale - r.error / 2 ^ (2 * w)))
      push_cast at this
      exact this
    have hhi : r.hi * 2 ^ B.scale + r.error / 2 ^ (2 * w) ≤
        ((⌈r.hi * 2 ^ B.scale + r.error / 2 ^ (2 * w)⌉ : Int) : ℝ) := by
      have := Rat.cast_le (K := ℝ) |>.2 (Int.le_ceil (r.hi * 2 ^ B.scale + r.error / 2 ^ (2 * w)))
      push_cast at this
      exact this
    have h8 : System.entriesSum r.entries (B.unknowns V) +
        2 ^ w * (⌊r.lo * 2 ^ B.scale - r.error / 2 ^ (2 * w)⌋ : Int) ≤
          2 ^ w * (2 ^ B.scale * v) := by
      have h9 := mul_le_mul_of_nonneg_left hlo hw.le
      have h10 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 hs.le) hw.le
      linarith
    have h9 : 2 ^ w * (2 ^ B.scale * v) ≤ System.entriesSum r.entries (B.unknowns V) +
        2 ^ w * (⌈r.hi * 2 ^ B.scale + r.error / 2 ^ (2 * w)⌉ : Int) := by
      have h9 := mul_le_mul_of_nonneg_left hhi hw.le
      have h10 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 hs.le) hw.le
      linarith
    have e0 := System.entriesLeast_le h.sat (Or.inl rfl) h1
    have e1 := System.entriesLeast_le h.sat (Or.inr rfl) h1
    have d0 := System.cast_div_pow_le (B.system.entriesLeast 0 r.entries) w
    have d1 := System.cast_div_pow_le (B.system.entriesLeast 1 r.entries) w
    simp only [ite_true, one_ne_zero, ite_false, one_mul, neg_mul] at e0 e1
    refine compiles_pushUnknown h ?_ ?_ ⟨h1, h8, h9⟩
    · refine le_of_mul_le_mul_left ?_ hw
      push_cast
      linarith
    · refine le_of_mul_le_mul_left ?_ hw
      push_cast
      linarith
  unfold finish
  simp only
  split
  · next he =>
    rw [he] at h6 h7
    simp only [System.entriesSum, List.map_nil, List.sum_nil, sub_zero] at h6 h7
    have h8 := le_of_mul_le_mul_left ((neg_mul_eq_mul_neg _ _).symm.trans_le h6) hw
    have h9 := le_of_mul_le_mul_left h7 hw
    refine compiles_pushConstant h ?_ ?_ <;> push_cast
    · rw [sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀' hs]
      have := mul_le_mul_of_nonneg_left h2 hs.le
      linarith
    · rw [← sub_le_iff_le_add', le_div_iff₀' hs]
      have := mul_le_mul_of_nonneg_left h3 hs.le
      linarith
  · next a m he =>
    split
    · next hc =>
      obtain ⟨ha, hm, hl, hh, hr0⟩ := hc
      have hk := h1 (a, m) (by simp [he])
      have hknown : B.Known a := by simpa [Known, ha] using hk
      refine compiles_self h hknown ?_
      rw [hr0] at h5
      rw [hl] at h2
      rw [hh] at h3
      have hc0 : c = 0 := le_antisymm (by simpa using h3) (by simpa using h2)
      have h10 := (h.unknown_mem hknown ha).2.1
      rw [he, hc0] at h5
      simp only [System.entriesSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
        System.signed, ha, ite_true, h10, hm, Nat.cast_zero, zero_div, mul_zero, sub_zero,
        add_zero] at h5
      have h11 := sub_eq_zero.1 (abs_nonpos_iff.1 h5)
      push_cast at h11
      exact (mul_left_cancel₀ hs.ne' (mul_left_cancel₀ hw.ne' h11)).symm
    · exact hrow
  · exact hrow

/-- A value that a builder extended by a compiled code keeps. -/
theorem Compiles.bind {r : Builder × Nat} {u v : ℝ} (h : B.Compiles V r u)
    {r' : Builder × Nat}
    (hr : ∀ V', r.1.Valid V' → B.Extends V r.1 V' → r.1.Known r.2 → V' r.2 = u →
      r.1.Compiles V' r' v) : B.Compiles V r' v := by
  obtain ⟨V', h1, h2, h3, h4⟩ := h
  obtain ⟨V'', h5, h6, h7, h8⟩ := hr V' h1 h2 h3 h4
  exact ⟨V'', h5, h2.trans h6, h7, h8⟩

/-- The code of the ReLU of a code: a constant's is a constant, and an unknown of one sign in its
box is itself or zero. -/
def relu (B : Builder) (a : Nat) : Builder × Nat :=
  let (lo, hi) := B.box a
  if 0 ≤ lo then (B, a)
  else if hi ≤ 0 then B.pushConstant 0 0
  else if a % 2 = 0 then
    B.pushUnknown 0 (max (B.system.hi.getD (a / 2) 0) 0) (a / 2 + 2)
  else B.pushConstant (max lo 0) (max hi 0)

theorem compiles_relu (h : B.Valid V) {a : Nat} (ha : B.Known a) :
    B.Compiles V (B.relu a) (max (V a) 0) := by
  obtain ⟨h1, h2⟩ := h.box_mem ha
  unfold relu
  simp only
  split
  · next h0 =>
    exact compiles_self h ha (max_eq_left (le_trans (by exact_mod_cast h0) h1)).symm
  · split
    · next h0 =>
      have : V a ≤ 0 := h2.trans (by exact_mod_cast h0)
      rw [max_eq_right this]
      exact compiles_pushConstant h (by simp) (by simp)
    · split
      · next h0 =>
        obtain ⟨hk, he, -, h4⟩ := h.unknown_mem ha h0
        have hs : (0 : ℝ) < 2 ^ B.scale := by positivity
        have hm : 2 ^ B.scale * max (V a) 0 = max (2 ^ B.scale * V a) 0 := by
          rw [mul_max_of_nonneg _ _ hs.le, mul_zero]
        refine compiles_pushUnknown h ?_ ?_ ⟨hk, by rw [he, hm]⟩ <;> rw [hm] <;> push_cast
        · exact le_max_right _ _
        · exact max_le_max_right _ h4
      · refine compiles_pushConstant h ?_ ?_ <;> push_cast
        · exact max_le_max_right _ h1
        · exact max_le_max_right _ h2

/-- The code of the reciprocal of a code whose box excludes zero. -/
def inverse (B : Builder) (a : Nat) : Except String (Builder × Nat) :=
  let (lo, hi) := B.box a
  if 0 < lo ∨ hi < 0 then
    .ok (if a % 2 = 0 then B.pushBox hi⁻¹ lo⁻¹ else B.pushConstant hi⁻¹ lo⁻¹)
  else .error "a division by a value whose bounds contain zero"

theorem compiles_inverse (h : B.Valid V) {a : Nat} (ha : B.Known a) {r : Builder × Nat}
    (hr : B.inverse a = .ok r) : B.Compiles V r (V a)⁻¹ := by
  obtain ⟨h1, h2⟩ := h.box_mem ha
  unfold inverse at hr
  simp only at hr
  split at hr
  · next h0 =>
    have hb : (((B.box a).2⁻¹ : ℚ) : ℝ) ≤ (V a)⁻¹ ∧ (V a)⁻¹ ≤ (((B.box a).1⁻¹ : ℚ) : ℝ) := by
      push_cast
      rcases h0 with h0 | h0
      · have h0 : (0 : ℝ) < (B.box a).1 := by exact_mod_cast h0
        exact ⟨inv_anti₀ (h0.trans_le h1) h2, inv_anti₀ h0 h1⟩
      · have h0 : ((B.box a).2 : ℝ) < 0 := by exact_mod_cast h0
        exact ⟨(inv_le_inv_of_neg h0 (h2.trans_lt h0)).2 h2,
          (inv_le_inv_of_neg (h2.trans_lt h0) ((h1.trans h2).trans_lt h0)).2 h1⟩
    cases hr
    split
    · exact compiles_pushBox h hb.1 hb.2
    · exact compiles_pushConstant h hb.1 hb.2
  · cases hr

/-- Rational bounds of the square root of a real between `lo` and `hi`, by integer square roots at
40 binary digits. -/
def rootBounds (lo hi : ℚ) : ℚ × ℚ :=
  (Nat.sqrt ⌊lo * 2 ^ 80⌋.toNat / 2 ^ 40, (Nat.sqrt ⌈hi * 2 ^ 80⌉.toNat + 1) / 2 ^ 40)

theorem rootBounds_mem {lo hi : ℚ} {x : ℝ} (hlo : (lo : ℝ) ≤ x) (hhi : x ≤ hi) :
    ((rootBounds lo hi).1 : ℝ) ≤ √x ∧ √x ≤ (rootBounds lo hi).2 := by
  have h2 : (0 : ℝ) < 2 ^ 40 := by positivity
  have hs : √x * 2 ^ 40 = √(x * 2 ^ 80) := by
    rw [Real.sqrt_mul' _ (by positivity), show (2 : ℝ) ^ 80 = (2 ^ 40) ^ 2 by norm_num,
      Real.sqrt_sq h2.le]
  simp only [rootBounds]
  push_cast
  rw [div_le_iff₀ h2, le_div_iff₀ h2, hs]
  constructor
  · rcases le_or_gt ⌊lo * 2 ^ 80⌋ 0 with h0 | h0
    · rw [Int.toNat_of_nonpos h0]
      simp
    · refine Real.le_sqrt_of_sq_le ?_
      have h3 : (((Nat.sqrt ⌊lo * 2 ^ 80⌋.toNat) ^ 2 : Nat) : ℝ) ≤ (⌊lo * 2 ^ 80⌋.toNat : ℝ) := by
        exact_mod_cast Nat.sqrt_le' _
      have h4 : ((⌊lo * 2 ^ 80⌋.toNat : Nat) : ℝ) = (⌊lo * 2 ^ 80⌋ : ℝ) := by
        exact_mod_cast Int.toNat_of_nonneg h0.le
      have h5 : ((⌊lo * 2 ^ 80⌋ : ℚ) : ℝ) ≤ ((lo * 2 ^ 80 : ℚ) : ℝ) :=
        Rat.cast_le.2 (Int.floor_le _)
      push_cast at h3 h5
      rw [h4] at h3
      exact h3.trans (h5.trans (mul_le_mul_of_nonneg_right hlo (by positivity)))
  · refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    have h3 : ((⌈hi * 2 ^ 80⌉.toNat : Nat) : ℝ) ≤
        (((Nat.sqrt ⌈hi * 2 ^ 80⌉.toNat + 1) ^ 2 : Nat) : ℝ) := by
      exact_mod_cast (Nat.lt_succ_sqrt' _).le
    have h4 : (⌈hi * 2 ^ 80⌉ : ℝ) ≤ (⌈hi * 2 ^ 80⌉.toNat : ℝ) := by
      exact_mod_cast Int.self_le_toNat _
    have h5 : ((hi * 2 ^ 80 : ℚ) : ℝ) ≤ ((⌈hi * 2 ^ 80⌉ : ℚ) : ℝ) := Rat.cast_le.2 (Int.le_ceil _)
    push_cast at h3 h5
    exact (mul_le_mul_of_nonneg_right hhi (by positivity)).trans (h5.trans (h4.trans h3))

/-- The code of the square root of a code. -/
def root (B : Builder) (a : Nat) : Builder × Nat :=
  let (lo, hi) := B.box a
  let (lo, hi) := rootBounds lo hi
  if a % 2 = 0 then B.pushBox lo hi else B.pushConstant lo hi

theorem compiles_root (h : B.Valid V) {a : Nat} (ha : B.Known a) :
    B.Compiles V (B.root a) √(V a) := by
  obtain ⟨h1, h2⟩ := h.box_mem ha
  obtain ⟨h3, h4⟩ := rootBounds_mem h1 h2
  unfold root
  simp only
  split
  · exact compiles_pushBox h h3 h4
  · exact compiles_pushConstant h h3 h4

/-- The row with the product of an unknown and a constant added. -/
def Row.addScaled (B : Builder) (r : Row) (neg : Bool) (a c : Nat) : Row :=
  let c := B.constant c
  r.addEntry (a / 2) (if neg then -c.weight else c.weight)
    (if c.error = 0 then 0 else
      c.error * max (B.system.hi.getD (a / 2) 0).natAbs (B.system.lo.getD (a / 2) 0).natAbs)

theorem Row.Holds.addScaled {r : Row} {v : ℝ} (h : r.Holds B V v) (hB : B.Valid V) {a c : Nat}
    (ha : B.Known a) (h0 : a % 2 = 0) (hc : B.Known c) (h1 : c % 2 = 1) (neg : Bool) :
    (r.addScaled B neg a c).Holds B V (v + sign neg * (V a * V c)) := by
  obtain ⟨hk, he, h2, h3⟩ := hB.unknown_mem ha h0
  have hh := hB.constant_holds hc h1
  unfold Row.addScaled
  simp only
  refine h.addEntry hk ?_
  set C := B.constant c
  set w := B.system.weightBits
  have habs : |2 ^ B.scale * V a| ≤
      (max (B.system.hi.getD (a / 2) 0).natAbs (B.system.lo.getD (a / 2) 0).natAbs : Nat) := by
    push_cast
    rw [Nat.cast_natAbs, Nat.cast_natAbs, Int.cast_abs, Int.cast_abs]
    exact (abs_le_max_abs_abs h2 h3).trans_eq (max_comm _ _)
  have hE : (((if C.error = 0 then 0 else C.error *
      max (B.system.hi.getD (a / 2) 0).natAbs (B.system.lo.getD (a / 2) 0).natAbs : Nat)) : ℝ) =
      C.error * (max (B.system.hi.getD (a / 2) 0).natAbs
        (B.system.lo.getD (a / 2) 0).natAbs : Nat) := by
    split
    · next h0 => simp [h0]
    · push_cast; rfl
  have hkey : |2 ^ w * (2 ^ B.scale * (sign neg * (V a * V c))) -
      ((if neg then -C.weight else C.weight : Int) : ℝ) * B.unknowns V (a / 2)| =
      |2 ^ w * V c - C.weight| * |2 ^ B.scale * V a| := by
    rw [he, ← abs_mul]
    cases neg
    · simp only [sign, Bool.false_eq_true, ite_false]
      congr 1; ring
    · simp only [sign, ite_true]
      rw [← abs_neg]
      push_cast
      congr 1; ring
  rw [hE, hkey, mul_right_comm]
  exact mul_le_mul hh.near habs (abs_nonneg _) (Nat.cast_nonneg _)

/-- A row holding `v` of a builder that extends `B`. -/
def Collects (B : Builder) (V : Nat → ℝ) (p : Builder × Row) (v : ℝ) : Prop :=
  ∃ V', p.1.Valid V' ∧ B.Extends V p.1 V' ∧ p.2.Holds p.1 V' v

/-- The row with the product of two codes added. The product of two unknowns is an unknown with a
box alone. -/
def Row.addProduct (B : Builder) (r : Row) (neg : Bool) (a b : Nat) : Builder × Row :=
  if a % 2 = 0 then
    if b % 2 = 0 then
      let (lo, hi) := products (B.box a) (B.box b)
      let (B, p) := B.pushBox lo hi
      (B, r.addCode B neg p)
    else (B, r.addScaled B neg a b)
  else if b % 2 = 0 then (B, r.addScaled B neg b a)
  else
    let (lo, hi) := products (B.box a) (B.box b)
    (B, if neg then r.addConstant (-hi) (-lo) else r.addConstant lo hi)

theorem Row.Holds.addProduct {r : Row} {v : ℝ} (h : r.Holds B V v) (hB : B.Valid V) {a b : Nat}
    (ha : B.Known a) (hb : B.Known b) (neg : Bool) :
    B.Collects V (r.addProduct B neg a b) (v + sign neg * (V a * V b)) := by
  have hp : ((products (B.box a) (B.box b)).1 : ℝ) ≤ V a * V b ∧
      V a * V b ≤ (products (B.box a) (B.box b)).2 := by
    rw [(products_cast _ _).1, (products_cast _ _).2]
    exact products_mem (hB.box_mem ha) (hB.box_mem hb)
  unfold Row.addProduct
  split
  · next h0 =>
    split
    · obtain ⟨V', h1, h2, h3, h4⟩ := compiles_pushBox hB hp.1 hp.2
      refine ⟨V', h1, h2, ?_⟩
      have := (h.extend h2).addCode h1 h3 neg
      rwa [h4] at this
    · exact ⟨V, hB, .refl B V, h.addScaled hB ha h0 hb (by omega) neg⟩
  · next h0 =>
    split
    · next h1 =>
      have := h.addScaled hB hb h1 ha (by omega) neg
      rw [mul_comm (V b)] at this
      exact ⟨V, hB, .refl B V, this⟩
    · refine ⟨V, hB, .refl B V, ?_⟩
      cases neg
      · simpa [sign] using h.addConstant hp.1 hp.2
      · refine h.addConstant ?_ ?_ <;> simp only [sign, ite_true] <;> push_cast <;>
          linarith [hp.1, hp.2]

/-! ## Expressions -/

/-- The code of an expression from its row, and a code's own. -/
def atom (B : Builder) (e : Expr) (row : Builder → Except String (Builder × Row)) :
    Except String (Builder × Nat) :=
  match e with
  | .code a => .ok (B, a)
  | _ => do
      let (B, r) ← row B
      return B.finish r

/-- Add an expression to a row, negated when `neg` is set. -/
def collect : Expr → Bool → Row → Builder → Except String (Builder × Row)
  | .zero, _, r, B => .ok (B, r)
  | .code a, neg, r, B => .ok (B, r.addCode B neg a)
  | .const q, neg, r, B => .ok (B, if neg then r.addConstant (-q) (-q) else r.addConstant q q)
  | .add e f, neg, r, B => do
      let (B, r) ← collect e neg r B
      collect f neg r B
  | .neg e, neg, r, B => collect e (!neg) r B
  | .mul e f, neg, r, B => do
      let (B, a) ← B.atom e (collect e false {})
      let (B, b) ← B.atom f (collect f false {})
      return r.addProduct B neg a b
  | .inv e, neg, r, B => do
      let (B, a) ← B.atom e (collect e false {})
      let (B, k) ← B.inverse a
      return (B, r.addCode B neg k)
  | .sqrt e, neg, r, B => do
      let (B, a) ← B.atom e (collect e false {})
      let (B, k) := B.root a
      return (B, r.addCode B neg k)
  | .relu e, neg, r, B => do
      let (B, a) ← B.atom e (collect e false {})
      let (B, k) := B.relu a
      return (B, r.addCode B neg k)
  | .max e f, neg, r, B => do
      let (B, b) ← B.atom f (collect f false {})
      let (B, d) ← collect e false (Row.addCode B {} true b) B
      let (B, a) := B.finish d
      let (B, k) := B.relu a
      return (B, (r.addCode B neg k).addCode B neg b)

/-- The code of an expression. -/
def compile (B : Builder) (e : Expr) : Except String (Builder × Nat) :=
  B.atom e (collect e false {})

theorem Collects.compiles_finish {p : Builder × Row} {v : ℝ} (h : B.Collects V p v) :
    B.Compiles V (p.1.finish p.2) v := by
  obtain ⟨V', h1, h2, h3⟩ := h
  obtain ⟨V'', h4, h5, h6, h7⟩ := Builder.compiles_finish h1 h3
  exact ⟨V'', h4, h2.trans h5, h6, h7⟩

/-- `collect` adds the signed value of the expression. -/
def CollectSound (e : Expr) : Prop :=
  ∀ ⦃neg : Bool⦄ ⦃r : Row⦄ ⦃B : Builder⦄ ⦃V : Nat → ℝ⦄ ⦃v : ℝ⦄ ⦃p : Builder × Row⦄,
    B.Valid V → e.Codes B.Known → r.Holds B V v → collect e neg r B = .ok p →
      B.Collects V p (v + sign neg * e.eval V)

theorem atom_sound {e : Expr} (ih : CollectSound e) {B : Builder} {V : Nat → ℝ} (h : B.Valid V)
    (he : e.Codes B.Known) {q : Builder × Nat} (hq : B.atom e (collect e false {}) = .ok q) :
    B.Compiles V q (e.eval V) := by
  unfold atom at hq
  split at hq
  · cases hq
    exact compiles_self h he rfl
  · obtain ⟨p, hp, hq⟩ := Except.bind_eq_ok_iff.1 hq
    cases hq
    have := (ih h he (Row.holds_zero B V) hp).compiles_finish
    simpa [sign] using this

/-- An expression over the codes of `B` keeps its value in an extension. -/
theorem Extends.codes {B' : Builder} {V' : Nat → ℝ} (h : B.Extends V B' V') {e : Expr}
    (he : e.Codes B.Known) : e.Codes B'.Known ∧ e.eval V' = e.eval V :=
  ⟨he.mono h.known, Expr.eval_congr (he.mono h.value)⟩

theorem collect_sound : ∀ (e : Expr), CollectSound e
  | .zero => by
      intro neg r B V v p h _ hr hp
      cases hp
      exact ⟨V, h, .refl B V, by simpa [Expr.eval] using hr⟩
  | .code a => by
      intro neg r B V v p h he hr hp
      cases hp
      exact ⟨V, h, .refl B V, hr.addCode h he neg⟩
  | .const q => by
      intro neg r B V v p h _ hr hp
      cases hp
      refine ⟨V, h, .refl B V, ?_⟩
      cases neg
      · simpa [sign, Expr.eval] using hr.addConstant (u := (q : ℝ)) le_rfl le_rfl
      · simpa [sign, Expr.eval] using hr.addConstant (lo := -q) (hi := -q) (u := -(q : ℝ))
          (by simp) (by simp)
  | .add e f => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3⟩ := collect_sound e h he.1 hr hp1
      obtain ⟨hf, hfv⟩ := h2.codes he.2
      obtain ⟨V2, h4, h5, h6⟩ := collect_sound f h1 hf h3 hp
      refine ⟨V2, h4, h2.trans h5, ?_⟩
      rw [hfv, add_assoc, ← mul_add] at h6
      exact h6
  | .neg e => by
      intro neg r B V v p h he hr hp
      have := collect_sound e h he hr hp
      have hs : sign (!neg) * e.eval V = sign neg * (Expr.neg e).eval V := by
        cases neg <;> simp [sign, Expr.eval]
      rwa [hs] at this
  | .mul e f => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3, h4⟩ := atom_sound (collect_sound e) h he.1 hp1
      obtain ⟨hf, hfv⟩ := h2.codes he.2
      obtain ⟨p2, hp2, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V2, h5, h6, h7, h8⟩ := atom_sound (collect_sound f) h1 hf hp2
      cases hp
      obtain ⟨V3, h9, h10, h11⟩ :=
        ((hr.extend h2).extend h6).addProduct h5 (h6.known _ h3) h7 neg
      refine ⟨V3, h9, (h2.trans h6).trans h10, ?_⟩
      rw [h6.value _ h3, h4, h8, hfv] at h11
      exact h11
  | .inv e => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3, h4⟩ := atom_sound (collect_sound e) h he hp1
      obtain ⟨p2, hp2, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V2, h5, h6, h7, h8⟩ := compiles_inverse h1 h3 hp2
      cases hp
      refine ⟨V2, h5, h2.trans h6, ?_⟩
      have := ((hr.extend h2).extend h6).addCode h5 h7 neg
      rwa [h8, h4] at this
  | .sqrt e => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3, h4⟩ := atom_sound (collect_sound e) h he hp1
      obtain ⟨V2, h5, h6, h7, h8⟩ := compiles_root h1 h3
      cases hp
      refine ⟨V2, h5, h2.trans h6, ?_⟩
      have := ((hr.extend h2).extend h6).addCode h5 h7 neg
      rwa [h8, h4] at this
  | .relu e => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3, h4⟩ := atom_sound (collect_sound e) h he hp1
      obtain ⟨V2, h5, h6, h7, h8⟩ := compiles_relu h1 h3
      cases hp
      refine ⟨V2, h5, h2.trans h6, ?_⟩
      have := ((hr.extend h2).extend h6).addCode h5 h7 neg
      rwa [h8, h4] at this
  | .max e f => by
      intro neg r B V v p h he hr hp
      obtain ⟨p1, hp1, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V1, h1, h2, h3, h4⟩ := atom_sound (collect_sound f) h he.2 hp1
      obtain ⟨hf, hfv⟩ := h2.codes he.1
      obtain ⟨p2, hp2, hp⟩ := Except.bind_eq_ok_iff.1 hp
      obtain ⟨V2, h5, h6, h7⟩ :=
        collect_sound e h1 hf ((Row.holds_zero _ V1).addCode h1 h3 true) hp2
      obtain ⟨V3, h8, h9, h10, h11⟩ := compiles_finish h5 h7
      obtain ⟨V4, h12, h13, h14, h15⟩ := compiles_relu h8 h10
      cases hp
      have h16 := (h6.trans h9).trans h13
      refine ⟨V4, h12, h2.trans h16, ?_⟩
      have := (((hr.extend h2).extend h16).addCode h12 h14 neg).addCode h12 (h16.known _ h3) neg
      rw [h15, h11, h16.value _ h3, h4, hfv] at this
      have hs : v + sign neg * max (0 + sign true * f.eval V + sign false * e.eval V) 0 +
          sign neg * f.eval V = v + sign neg * (Expr.max e f).eval V := by
        simp only [Expr.eval, sign, ite_true, Bool.false_eq_true, ite_false]
        rw [add_assoc, ← mul_add, ← max_add_add_right]
        congr 3 <;> ring
      rwa [hs] at this

/-- **A compiled code has the value of its expression.** -/
theorem compile_sound (h : B.Valid V) {e : Expr} (he : e.Codes B.Known) {r : Builder × Nat}
    (hr : B.compile e = .ok r) : B.Compiles V r (e.eval V) :=
  atom_sound (collect_sound e) h he hr

end Builder

end TorchLean.Certificate.Branch
