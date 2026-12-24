/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Absorption
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.HalfUlp
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Sterbenz
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Real

/-!
# Back from a finite result

A finite result of an addition, a subtraction or a product of the reference runtime's scalar at an
IEEE format has finite operands and is the nearest-even rounding of the exact result, so the values
of a program read back from its output: `finite_add`, `finite_sub`, `finite_mul` and `finite_div` go
through one operation, and `finite_fold_pick` and `finite_fold_add` through a row of a matrix
product with one `1` in it, or with `1` everywhere. The operations are those of the scalar's
`Context`, which a program on tensors uses.

`OnGrid f r` says that `r` is a number of the grid of the format `f`, with gradual underflow and no
largest exponent: finite values are (`representable`), and rounding keeps such a number
(`Model.roundAt_of_genericFormat`).
-/

@[expose] public section

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Floats.ExecFloat.Binary (isFinite toReal)

variable {f : FloatFormat}

attribute [local instance high] Algebraic.toAdd Algebraic.toSub Algebraic.toMul Algebraic.toDiv
  Algebraic.toZero Algebraic.toOne

section Operations

variable {a b : IR.Binary.Scalar f}

/-- A finite sum has finite terms and is the rounding of their exact sum. -/
theorem finite_add (hf : f.isIEEE = true) (h : isFinite (a + b) = true) :
    isFinite a = true ∧ isFinite b = true ∧
      toReal (a + b) = Model.roundAt f (toReal a + toReal b) :=
  have h' := FloatLib.Floats.ExecFloat.Binary.isFinite_of_isFinite_add (cap := _) h hf
  ⟨h'.1, h'.2, FloatLib.Floats.ExecFloat.Binary.toReal_add_eq_roundAt (cap := _) h hf⟩

/-- A finite difference has finite terms and is the rounding of their exact difference. -/
theorem finite_sub (hf : f.isIEEE = true) (h : isFinite (a - b) = true) :
    isFinite a = true ∧ isFinite b = true ∧
      toReal (a - b) = Model.roundAt f (toReal a - toReal b) :=
  have h' := FloatLib.Floats.ExecFloat.Binary.isFinite_of_isFinite_sub (cap := _) h hf
  ⟨h'.1, h'.2, FloatLib.Floats.ExecFloat.Binary.toReal_sub_eq_roundAt (cap := _) h hf⟩

/-- A finite product has finite factors and is the rounding of their exact product. -/
theorem finite_mul (hf : f.isIEEE = true) (h : isFinite (a * b) = true) :
    isFinite a = true ∧ isFinite b = true ∧
      toReal (a * b) = Model.roundAt f (toReal a * toReal b) :=
  have h' := FloatLib.Floats.ExecFloat.Binary.isFinite_of_isFinite_mul (cap := _) h hf
  ⟨h'.1, h'.2, FloatLib.Floats.ExecFloat.Binary.toReal_mul_eq_roundAt (cap := _) h hf⟩

/-- A finite quotient by a finite divisor has a finite dividend and is the rounding of the exact
quotient. -/
theorem finite_div (hf : f.isIEEE = true) (hb : isFinite b = true) (h : isFinite (a / b) = true) :
    isFinite a = true ∧ toReal (a / b) = Model.roundAt f (toReal a / toReal b) :=
  ⟨FloatLib.Floats.ExecFloat.Binary.isFinite_left_of_isFinite_div (cap := _) h hf,
    FloatLib.Floats.ExecFloat.Binary.toReal_div_eq_roundAt (cap := _) hb h hf⟩

end Operations

/-! ## The grid of a format -/

section Grid

open FloatLib.Floats.Formats.Flocq (GenericRepresentable genericRepresentable_neg
  genericRepresentable_flt_iff)
open FloatLib.Numerics (binaryRadix)

/-- `r` is a number of the grid of the format `f`: a multiple of its unit in the last place, with
gradual underflow and no largest exponent. -/
abbrev OnGrid (f : FloatFormat) (r : ℝ) : Prop :=
  GenericRepresentable binaryRadix (Model.fexpOf f) r

/-- A finite value is on the grid of its format. -/
theorem representable {a : IR.Binary.Scalar f} (h : isFinite a = true) : OnGrid f (toReal a) :=
  Model.toReal_genericFormat_of_isFinite _ h

/-- The error of rounding a sum of two grid numbers is a grid number. -/
theorem onGrid_error {a b : ℝ} (ha : OnGrid f a) (hb : OnGrid f b) :
    OnGrid f (a + b - Model.roundAt f (a + b)) := by
  have := genericRepresentable_neg _
    (FloatLib.Floats.Formats.Flocq.add_round_error_generic (fexp := Model.fexpOf f)
    (rnd := FloatLib.Floats.Formats.Flocq.nearestEven) ha hb)
  rwa [neg_sub] at this

/-- Twice a grid number is a grid number. -/
theorem onGrid_two_mul {a : ℝ} (ha : OnGrid f a) : OnGrid f (2 * a) := by
  have hp : (0 : ℤ) < f.fracWidth + 1 := by positivity
  obtain ⟨h, ⟨m, e⟩, h₁, h₂, h₃⟩ :=
    (genericRepresentable_flt_iff f.minSubnormalExponent (f.fracWidth + 1) hp a).1 ha
  refine (genericRepresentable_flt_iff f.minSubnormalExponent (f.fracWidth + 1) hp _).2
    ⟨h, ⟨m, e + 1⟩, ?_, h₂, h₃.trans (by simp)⟩
  rw [h₁]
  simp only [FloatLib.Floats.Formats.Flocq.toReal, FloatLib.Floats.Formats.Flocq.bpow_binaryRadix,
    zpow_add_one₀ (two_ne_zero' ℝ)]
  ring

/-- **A dyadic number of at most `p` bits is a grid number**, where its unit is not below the
smallest positive number of the format. -/
theorem onGrid_int_mul {n e : ℤ} (hn : |n| ≤ 2 ^ (f.fracWidth + 1))
    (he : f.minSubnormalExponent ≤ e) : OnGrid f (n * 2 ^ e) := by
  have hp : (0 : ℤ) < f.fracWidth + 1 := by positivity
  rcases hn.lt_or_eq with hn | hn
  · refine (genericRepresentable_flt_iff f.minSubnormalExponent (f.fracWidth + 1) hp _).2
      ⟨hp, ⟨n, e⟩, ?_, ?_, he⟩
    · simp [FloatLib.Floats.Formats.Flocq.toReal,
        FloatLib.Floats.Formats.Flocq.bpow_binaryRadix]
    · have h : n.natAbs < 2 ^ (f.fracWidth + 1) := by
        rw [← Nat.cast_lt (α := ℤ), Int.natCast_natAbs]
        exact_mod_cast hn
      exact h
  · have hb : OnGrid f (2 ^ ((f.fracWidth + 1 : ℕ) + e)) := by
      rw [← FloatLib.Floats.Formats.Flocq.bpow_binaryRadix]
      exact Model.genericFormat_bpow f (by omega)
    rw [zpow_add₀ two_ne_zero, zpow_natCast] at hb
    rcases abs_eq (by positivity) |>.1 hn with rfl | rfl
    · simpa using hb
    · simpa using genericRepresentable_neg _ hb

end Grid

/-! ## Back through a row of a matrix product -/

section Rows

variable {ι : Type} {A x : ι → IR.Binary.Scalar f}

/-- A row of zeros leaves the sum as it was. -/
theorem finite_fold_zero (hf : f.isIEEE = true) :
    ∀ {l : List ι} {s : IR.Binary.Scalar f}, (∀ k ∈ l, toReal (A k) = 0) →
      isFinite (l.foldl (fun s k => s + A k * x k) s) = true →
      isFinite s = true ∧ (∀ k ∈ l, isFinite (x k) = true) ∧
        toReal (l.foldl (fun s k => s + A k * x k) s) = toReal s
  | [], s, _, h => ⟨h, by simp, rfl⟩
  | k :: l, s, hA, h => by
      obtain ⟨h₁, hx, h₂⟩ := finite_fold_zero hf (fun j hj => hA j (List.mem_cons_of_mem _ hj)) h
      obtain ⟨hs, hp, h₃⟩ := finite_add hf h₁
      obtain ⟨-, hk, h₄⟩ := finite_mul hf hp
      refine ⟨hs, List.forall_mem_cons.2 ⟨hk, hx⟩, h₂.trans ?_⟩
      rw [h₃, h₄, hA k List.mem_cons_self, zero_mul, Model.roundAt_zero, add_zero,
        Model.roundAt_of_genericFormat _ (representable hs)]

/-- **A row with a one at `i` and zeros elsewhere reads entry `i`.** -/
theorem finite_fold_pick (hf : f.isIEEE = true) {l₁ l₂ : List ι} {i : ι} {s : IR.Binary.Scalar f}
    (h₁ : ∀ k ∈ l₁, toReal (A k) = 0) (h₂ : ∀ k ∈ l₂, toReal (A k) = 0) (hi : toReal (A i) = 1)
    (hs : toReal s = 0)
    (h : isFinite ((l₁ ++ i :: l₂).foldl (fun s k => s + A k * x k) s) = true) :
    isFinite (x i) = true ∧
      toReal ((l₁ ++ i :: l₂).foldl (fun s k => s + A k * x k) s) = toReal (x i) := by
  rw [List.foldl_append, List.foldl_cons] at h ⊢
  obtain ⟨h₃, -, e₃⟩ := finite_fold_zero hf h₂ h
  obtain ⟨h₄, h₅, e₄⟩ := finite_add hf h₃
  obtain ⟨-, h₆, e₅⟩ := finite_mul hf h₅
  obtain ⟨-, -, e₆⟩ := finite_fold_zero hf h₁ h₄
  refine ⟨h₆, e₃.trans ?_⟩
  rw [e₄, e₅, e₆, hs, hi, one_mul, zero_add,
    Model.roundAt_of_genericFormat _ (representable h₆),
    Model.roundAt_of_genericFormat _ (representable h₆)]

/-- **A row of ones adds the entries**, each partial sum rounded, from left to right. -/
theorem finite_fold_add (hf : f.isIEEE = true) :
    ∀ {l : List ι} {s : IR.Binary.Scalar f}, (∀ k ∈ l, toReal (A k) = 1) →
      isFinite (l.foldl (fun s k => s + A k * x k) s) = true →
      isFinite s = true ∧ (∀ k ∈ l, isFinite (x k) = true) ∧
        toReal (l.foldl (fun s k => s + A k * x k) s) =
          l.foldl (fun r k => Model.roundAt f (r + toReal (x k))) (toReal s)
  | [], s, _, h => ⟨h, by simp, rfl⟩
  | k :: l, s, hA, h => by
      obtain ⟨h₁, hx, h₂⟩ := finite_fold_add hf (fun j hj => hA j (List.mem_cons_of_mem _ hj)) h
      obtain ⟨hs, hp, h₃⟩ := finite_add hf h₁
      obtain ⟨-, hk, h₄⟩ := finite_mul hf hp
      refine ⟨hs, List.forall_mem_cons.2 ⟨hk, hx⟩, h₂.trans ?_⟩
      rw [List.foldl_cons, h₃, h₄, hA k List.mem_cons_self, one_mul,
        Model.roundAt_of_genericFormat _ (representable hk)]

end Rows

/-! ## The constants of binary32 -/

/-- The unit roundoff of binary32. -/
theorem unit_binary32 : Model.unitRoundoffAt .binary32 = 1 / 2 ^ 24 := by
  norm_num [Model.unitRoundoffAt, FloatLib.Floats.Formats.Flocq.bpow_binaryRadix,
    FloatFormat.binary32]

/-- Binary32's numbers from `1` on are `2⁻²³` apart. -/
theorem ulp_one_binary32 : Model.ulpAt .binary32 (Model.bpow 0) = 1 / 2 ^ 23 := by
  rw [Model.ulpAt_bpow]
  norm_num [Model.bpow, FloatLib.Floats.Formats.Flocq.bpow_binaryRadix, FloatFormat.binary32,
    FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]

/-- Adding at most `2⁻²⁴` to `1` gives `1` in binary32. -/
theorem rounded_one_add {d : ℝ} (h₀ : 0 ≤ d) (h₁ : d ≤ 1 / 2 ^ 24) :
    Model.roundAt .binary32 (1 + d) = 1 := by
  have h := Model.roundAt_bpow_add_eq_of_le .binary32 (k := 0) (b := d) (by decide)
    (by rw [ulp_one_binary32]; linarith) (by rw [ulp_one_binary32]; linarith)
  rwa [Model.bpow_zero] at h

end TorchLean.IEEE754
