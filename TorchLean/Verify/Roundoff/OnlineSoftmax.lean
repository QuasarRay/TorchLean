/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.List
public import TorchLean.Tensor.Numeric.Real
public import TorchLean.Verify.Roundoff.OnlineSoftmax.Real
public import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise
import FloatLib.Numerics.MixedError.Elementary

/-!
# The rounding error of the online softmax schedule

`Softmax.onlineAverage` is FlashAttention's forward schedule for one query, a pass over blocks of
keys keeping a running maximum, a normalizer and a weighted sum. Over the reals it computes the
two-pass value (`scaledDotProductAttention_online_eq` and `softmax_online_eq` in
`TorchLean.Verify.Roundoff.OnlineSoftmax.Real`), and here we bound its rounding error. The
running maximum is a fold of the IEEE `TorchLean.Context.maximum`, which on finite scores decodes to
the real maximum (`ErrorLaws.foldl_maximum`).

The rounding bounds are stated for the one-query iterator, whose inputs are the scores and values.
For `Tensor.scaledDotProductAttention` these are the computed scores and, with a multiplier, the
rounded products of the multiplier and the value. The online softmax weights of `Tensor.softmax`
divide a fresh exponential by the accumulated normalizer (`Softmax.onlineWeight`, an entry by
`Tensor.softmax_online_apply`). `ErrorLaws.onlineWeight_error` bounds such a weight against the
softmax weight of its key among the allowed keys (`ErrorLaws.onlineWeight_reference_eq`), with the
normalizer allowance of `ErrorLaws.onlineAverage_error` and one rounded shift, exponential and
division for the key itself. An entry of
`Tensor.softmax x dim mask (Softmax.Schedule.online blocks)` is such a weight for the scores and
mask of its fiber. `TorchLean.Verify.Roundoff.Analysis.Rules.OnlineSoftmax` registers their
instances, `onlineAverage_error` with `round = id`, at the configured values and at the rounded
reals as `roundoff` rules for `onlineWeight` and `onlineAttend`.

The bounds hold for every scalar with the laws `Λ : ErrorLaws σ`: a real value `val` and a
finiteness test `fin` under which `+ - * /` are rounded with unit roundoff `u` and underflow
allowance `η` and are finite below `maxFinite`, `Context.maximum` is the real maximum, and the
exponential of a nonpositive value is finite, in `[0, 1]`, within `u` and `η` of the real
exponential and one at zero. An exponential that is one rounding of the real one has these laws
(`round_exp_error`). `TorchLean.Verify.Roundoff.OnlineSoftmax.Configured` gives the laws of the
configured values of an IEEE format and of the rounded reals of a format on its grid, with the
configured instances of the bounds and the bounds against the stored weights. The weights may pass
through a rounding `round` before they multiply the values and through `roundSum` before the
normalizer adds them.

`ErrorLaws.onlineAverage_error` (with `roundSum = id`) bounds the computed output against the exact
softmax average `O / S` for every scalar with the laws, every partition of the keys into blocks of
at most `B` keys and every number of keys, with gradual underflow. With `M` the final running
maximum (the largest score when the start is a key's score), each key's weight `exp (s - M)`
contributes the relative allowance `exp (u * (M - s) + c) - 1` to one aggregate bound. A key first
seen against the maximum `m_k` has its shift `s - m_k` and the later changes `m_t - m_{t-1}`
rounded. Because the running maximum only grows, the bounds on these roundings add up to
`u * (M - s)`, the bound on the shift of a single pass. For `T` blocks the count `c` is
`B + 3 T - 1` unit roundoffs in the normalizer and `B + 3 T` plus the weight rounding's `uL` in the
weighted sum. Each later block charges the sums accumulated so far three roundings (the exponential,
the product and the sum), or only the sum when it does not raise the maximum, since the scale and
its product are then exact. Underflow allowances make up the remaining terms. The theorem needs
finite inputs, scores at most half the largest finite value in magnitude, values bounded by `V`, a
normalizer budget below the exact normalizer, and range conditions on these input-only quantities.

Started at a value at least every score, as when the maximum is computed in a first pass, the same
schedule is the blocked two-pass softmax, with `B + T + 1` and `B + T + 2` units. Both are
`ErrorLaws.onlineAverage_error_of_schedule`, which reads the output of one invariant over any
exponent schedule that grows by what each block charges
(`ErrorLaws.foldl_onlineStep_invariant_of_schedule`) through the quotient bound of a state with the
invariant (`ErrorLaws.div_error_of_invariant`). The uniform bounds differ by `2 u (T - 1)`: a later
block that raises the maximum adds two unit roundoffs to the exponent budget of the accumulated
sums, and the uniform online bound charges this at every block. One block of all keys is the
two-pass softmax with sequential sums. `ErrorLaws.onlineAverage_blocks_error` and
`ErrorLaws.onlineAverage_blocks_error_of_max` state both bounds in closed form for blocks of `B`
keys, through Gibbs' inequality `∑ w (M - s) ≤ S (log N - log S)` (`sum_exp_mul_sub_le`): with every
scaled shift `u * (M - s)` at most one, the normalizer's relative error is at most `(exp c - 1) + 2
u exp c log N` plus its underflow residual. `TorchLean.Verify.Roundoff.OnlineSoftmax.Binary32`
lists exact certificates of these bounds for `binary32` at real sizes (`blockedCertificates`,
`storedCertificates`) and proves every entry. It reads the online entries
(`BlockedCertificate.online_output`) and the stored-weight entries as bounds on the computed output.
The two-pass entry stays an evaluated closed form of `ErrorLaws.onlineAverage_blocks_error_of_max`.

The proof is by hand, for closed forms. `roundoff` states the fold's bound as a recurrence over the
blocks (`TorchLean.Verify.Roundoff.Analysis.OnlineSoftmax`), and a closed form needs an
invariant over all the keys seen (`ErrorLaws.Invariant`), stated with the termwise allowances of
`TermwiseError`.
-/

@[expose] public section

namespace TorchLean.Softmax.Online

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open Softmax (onlineStep onlineAverage)
open TorchLean.Roundoff (toReal_foldl_maximum)

/-- The error laws of a scalar's arithmetic that the online softmax bounds read: a real value and
a finiteness test, one rounding function with unit roundoff `u` and underflow allowance `η`, the
rounding of `+ - * /` of finite operands, the real maximum of `Context.maximum`, and an exponential
of a nonpositive value within `u` and `η` of the real one, exactly one at zero. -/
structure ErrorLaws (α : Type) [Context α] where
  /-- The real value of a scalar. -/
  val : α → ℝ
  /-- Whether a scalar is finite. -/
  fin : α → Bool
  /-- The rounding of a real result. -/
  round : ℝ → ℝ
  /-- The unit roundoff of `round`. -/
  u : ℝ
  /-- The underflow allowance of `round`. -/
  η : ℝ
  /-- The magnitude up to which a result of finite operands is finite. -/
  maxFinite : ℝ
  u_pos : 0 < u
  u_lt_one : u < 1
  η_pos : 0 < η
  one_le_maxFinite : 1 ≤ maxFinite
  round_error : ∀ r, MixedError (round r) r u η
  round_nonpos : ∀ {r : ℝ}, r ≤ 0 → round r ≤ 0
  round_zero : round 0 = 0
  fin_zero : fin 0 = true
  val_zero : val 0 = 0
  add_finite : ∀ {x y : α} {x₀ r a : ℝ}, fin x = true → fin y = true →
    MixedError (val x + val y) x₀ r a → (1 + r) * |x₀| + a ≤ maxFinite → fin (x + y) = true
  add_rounding : ∀ {x y : α}, fin x = true → fin y = true → fin (x + y) = true →
    MixedError (val (x + y)) (val x + val y) u 0
  sub_finite : ∀ {x y : α} {x₀ r a : ℝ}, fin x = true → fin y = true →
    MixedError (val x - val y) x₀ r a → (1 + r) * |x₀| + a ≤ maxFinite → fin (x - y) = true
  sub_rounding : ∀ {x y : α}, fin x = true → fin y = true → fin (x - y) = true →
    MixedError (val (x - y)) (val x - val y) u 0
  sub_eq_round : ∀ {x y : α}, fin x = true → fin y = true → fin (x - y) = true →
    val (x - y) = round (val x - val y)
  mul_finite : ∀ {x y : α} {x₀ r a : ℝ}, fin x = true → fin y = true →
    MixedError (val x * val y) x₀ r a → (1 + r) * |x₀| + a ≤ maxFinite → fin (x * y) = true
  mul_rounding : ∀ {x y : α}, fin x = true → fin y = true → fin (x * y) = true →
    MixedError (val (x * y)) (val x * val y) u η
  mul_finite_of_mem_Icc : ∀ {s x : α}, fin s = true → fin x = true →
    val s ∈ Set.Icc (0 : ℝ) 1 → fin (s * x) = true
  mul_of_abs_eq_one_left : ∀ {x y : α}, fin x = true → fin y = true → |val x| = 1 →
    val (x * y) = val x * val y
  div_finite : ∀ {x y : α} {x₀ r a : ℝ}, fin x = true → fin y = true → val y ≠ 0 →
    MixedError (val x / val y) x₀ r a → (1 + r) * |x₀| + a ≤ maxFinite → fin (x / y) = true
  div_rounding : ∀ {x y : α}, fin x = true → fin y = true → fin (x / y) = true →
    MixedError (val (x / y)) (val x / val y) u η
  maximum : ∀ {x y : α}, fin x = true → fin y = true →
    fin (Context.maximum x y) = true ∧ val (Context.maximum x y) = max (val x) (val y)
  context_fin : ∀ {x : α}, fin x = true → Context.isFinite x = true
  exp_error : ∀ {x : α}, fin x = true → val x ≤ 0 →
    fin (MathFunctions.exp x) = true ∧ val (MathFunctions.exp x) ∈ Set.Icc 0 1 ∧
      |val (MathFunctions.exp x) - Real.exp (val x)| ≤ u * Real.exp (val x) + η
  exp_zero : ∀ {x : α}, fin x = true → val x = 0 → val (MathFunctions.exp x) = 1

/-- A rounding with mixed error `(u, η)` that keeps `[0, 1]` takes the exponential of a nonpositive
`r` into `[0, 1]`, within `u * exp r + η` of it. -/
theorem round_exp_error {round : ℝ → ℝ} {u η r : ℝ} (hr : r ≤ 0)
    (herror : ∀ s, MixedError (round s) s u η)
    (hmem : ∀ {s : ℝ}, s ∈ Set.Icc (0 : ℝ) 1 → round s ∈ Set.Icc (0 : ℝ) 1) :
    round (Real.exp r) ∈ Set.Icc 0 1 ∧ |round (Real.exp r) - Real.exp r| ≤ u * Real.exp r + η :=
  ⟨hmem ⟨(Real.exp_pos r).le, Real.exp_le_one_iff.mpr hr⟩, by
    simpa [abs_of_pos (Real.exp_pos r)] using (herror (Real.exp r)).bound⟩

section General
variable {σ : Type} [Context σ] (Λ : ErrorLaws σ)

local notation "u" => Λ.u
local notation "η" => Λ.η
local notation "maxFinite" => Λ.maxFinite

/-- The residual of the weighted sum of zero values is at most the normalizer's. -/
theorem blockResidual_zero_le {a e : ℝ} {N B : ℕ} {C C' : ℝ} (ha : 0 ≤ a) (he : 0 ≤ e) :
    blockResidual a e N B 0 C (productResidual a e 0 0 0) ≤ blockResidual a e N B 1 C' e := by
  unfold blockResidual productResidual
  have : 0 ≤ (1 + a) ^ 2 * e * N * 1 * Real.exp C' := by positivity
  simp only [mul_zero, zero_mul, add_zero, zero_add, mul_one] at this ⊢
  nlinarith [this]

/-- A left fold of `max` from a start bounded by `K` over values bounded by `K` is bounded by
`K`. -/
theorem abs_foldl_max_le {κ : Type} (f : κ → ℝ) {K : ℝ} (l : List κ) (start : ℝ)
    (h : |start| ≤ K)
    (hl : ∀ e ∈ l, |f e| ≤ K) : |l.foldl (fun acc e => max acc (f e)) start| ≤ K :=
  abs_le.mpr ⟨(neg_le_of_abs_le h).trans (TorchLean.List.le_foldl_max_init l f start),
    TorchLean.List.foldl_max_le_of_le l f (le_of_abs_le h) fun e he => le_of_abs_le (hl e he)⟩

/-- Terms with weights `w` and exponents `a0 + c`, where `w * exp a0 ≤ 1` and `|g| ≤ V`, have
total magnitude at most `exp c` times `V` per term. -/
theorem sum_mul_exp_le {κ : Type} {w a0 g : κ → ℝ} {c V : ℝ} :
    ∀ (P : List κ), (∀ e ∈ P, 0 ≤ w e ∧ w e * Real.exp (a0 e) ≤ 1 ∧ |g e| ≤ V) →
      (P.map fun e => w e * |g e| * Real.exp (a0 e + c)).sum ≤ P.length * V * Real.exp c
  | [], _ => by simp
  | e :: P, h => by
      have he := h e (List.mem_cons_self ..)
      have ih := sum_mul_exp_le (c := c) P fun x hx => h x (List.mem_cons_of_mem _ hx)
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      push_cast
      have h1 : w e * |g e| * Real.exp (a0 e + c) ≤ V * Real.exp c := by
        rw [Real.exp_add]
        have hV : 0 ≤ V := (abs_nonneg _).trans he.2.2
        have := mul_le_mul he.2.2 he.2.1 (mul_nonneg he.1 (Real.exp_pos _).le) hV
        calc w e * |g e| * (Real.exp (a0 e) * Real.exp c) =
            |g e| * (w e * Real.exp (a0 e)) * Real.exp c := by ring
          _ ≤ V * 1 * Real.exp c := mul_le_mul_of_nonneg_right this (Real.exp_pos _).le
          _ = V * Real.exp c := by ring
      nlinarith

/-- The first component of the folded state is the running maximum over all keys. -/
theorem foldl_onlineStep_fst {α : Type} [Context α]
    (exp roundSum round : α → α) : ∀ (blocks : List (List (α × α))) (state : α × α × α),
      (blocks.foldl (onlineStep exp roundSum round) state).1 =
        blocks.flatten.foldl (fun m e => Context.maximum m e.1) state.1
  | [], _ => rfl
  | block :: blocks, state => by
      rw [List.foldl_cons, foldl_onlineStep_fst exp roundSum round blocks, List.flatten_cons,
        List.foldl_append]
      rfl

/-- The online softmax weight of an allowed key is the exponential of its score minus the running
maximum, divided by the normalizer, where the normalizer is finite. Both come from folding
`onlineStep` over the blocks of the allowed keys, with the running maximum starting at
`TorchLean.Softmax.onlineStart`. -/
theorem onlineWeight_eq {n : Nat}
    (blocks : Softmax.BlockPartition) (score : Fin n → σ) (allowed : Fin n → Bool) (j : Fin n)
    (hj : allowed j = true) (first : σ × σ) (rest : List (σ × σ))
    (hkeys : Softmax.onlineKeys score (fun _ => 0) allowed = first :: rest)
    (hfinite : Context.isFinite ((List.toChunks blocks.size (first :: rest)).foldl
      (onlineStep (fun x => MathFunctions.exp x) id id)
      (Softmax.onlineStart first rest, 0, 0)).2.1 = true) :
    Softmax.onlineWeight blocks score allowed j =
      MathFunctions.exp (score j -
          ((List.toChunks blocks.size (first :: rest)).foldl
            (onlineStep (fun x => MathFunctions.exp x) id id)
            (Softmax.onlineStart first rest, 0, 0)).1) /
        ((List.toChunks blocks.size (first :: rest)).foldl
          (onlineStep (fun x => MathFunctions.exp x) id id)
          (Softmax.onlineStart first rest, 0, 0)).2.1 := by
  rw [Softmax.onlineWeight_eq_div blocks score allowed hj (by
    simpa only [Softmax.onlineState, hkeys] using hfinite)]
  simp only [Softmax.onlineState, hkeys]

/-- A left fold of `max` from the value at any member of a list gives the same maximum. -/
theorem foldl_max_start_eq {ι : Type} (l : List ι) (f : ι → ℝ) {a b : ι} (ha : a ∈ l)
    (hb : b ∈ l) :
    l.foldl (fun m e => max m (f e)) (f a) = l.foldl (fun m e => max m (f e)) (f b) :=
  le_antisymm
    (TorchLean.List.foldl_max_le_of_le l f (TorchLean.List.le_foldl_max_of_mem l f ha)
      fun _ hi => TorchLean.List.le_foldl_max_of_mem l f hi)
    (TorchLean.List.foldl_max_le_of_le l f (TorchLean.List.le_foldl_max_of_mem l f hb)
      fun _ hi => TorchLean.List.le_foldl_max_of_mem l f hi)

namespace ErrorLaws

/-- A left fold of `Context.maximum` over finite values from a finite start is finite and has the
left fold of `max` over their real values. -/
theorem foldl_maximum {ι : Type} (f : ι → σ) :
    ∀ (l : List ι) (start : σ), Λ.fin start = true → (∀ i ∈ l, Λ.fin (f i) = true) →
      Λ.fin (l.foldl (fun acc i => Context.maximum acc (f i)) start) = true ∧
        Λ.val (l.foldl (fun acc i => Context.maximum acc (f i)) start) =
          l.foldl (fun acc i => max acc (Λ.val (f i))) (Λ.val start)
  | [], _, hstart, _ => ⟨hstart, rfl⟩
  | a :: l, start, hstart, hf => by
      have ha := hf a (List.mem_cons_self ..)
      obtain ⟨hstep, hval⟩ := Λ.maximum hstart ha
      obtain ⟨hfinite, hreal⟩ := foldl_maximum f l (Context.maximum start (f a)) hstep
        (fun i hi => hf i (List.mem_cons_of_mem _ hi))
      exact ⟨hfinite, by rw [List.foldl_cons, List.foldl_cons, hreal, hval]⟩

/-- A finite value is not an infinity. -/
theorem isInf_of_fin {x : σ} (h : Λ.fin x = true) : Algebraic.isInf x = false := by
  have h := Λ.context_fin h
  unfold Context.isFinite at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h.2

/-- For finite `x ≤ m` with `|x - m| ≤ maxFinite`, the exponential of the rounded difference
`x - m` is finite, lies in `[0, 1]` and differs from `exp (x - m)` by at most
`exp (x - m) * (exp (u * (m - x) + u) - 1) + η`. -/
theorem exp_sub_error
    {x m : σ}
    (hx : Λ.fin x = true) (hm : Λ.fin m = true)
    (hle : Λ.val x ≤ Λ.val m)
    (hrange : |Λ.val x - Λ.val m| ≤ maxFinite) :
    Λ.fin (MathFunctions.exp (x - m)) = true ∧
      Λ.val (MathFunctions.exp (x - m)) ∈ Set.Icc 0 1 ∧
      |Λ.val (MathFunctions.exp (x - m)) -
          Real.exp (Λ.val x - Λ.val m)| ≤
        Real.exp (Λ.val x - Λ.val m) *
          (Real.exp (u * (Λ.val m - Λ.val x) + u) - 1) + η := by
  set z := Λ.val x - Λ.val m with hz
  have hdfinite : Λ.fin (x - m) = true :=
    Λ.sub_finite hx hm (.refl _) (by simpa using hrange)
  have hd := (Λ.sub_rounding hx hm hdfinite).bound
  have hdval : Λ.val (x - m) = Λ.round z :=
    Λ.sub_eq_round hx hm hdfinite
  have hz0 : z ≤ 0 := by linarith
  have hd0 : Λ.val (x - m) ≤ 0 := by
    rw [hdval]; exact Λ.round_nonpos hz0
  obtain ⟨hpfinite, hp01, hround⟩ := Λ.exp_error hdfinite hd0
  refine ⟨hpfinite, hp01, ?_⟩
  set d := Λ.val (x - m)
  have hdz : |d - z| ≤ u * |z| := by simpa using hd
  have habsz : |z| = Λ.val m - Λ.val x := by
    rw [abs_of_nonpos hz0]; ring
  rw [habsz] at hdz
  have hshift : |Real.exp d - Real.exp z| ≤
      Real.exp z *
        (Real.exp (u * (Λ.val m - Λ.val x)) - 1) := by
    have : Real.exp d - Real.exp z = Real.exp z * (Real.exp (d - z) - 1) := by
      rw [mul_sub, ← Real.exp_add]; ring_nf
    rw [this, abs_mul, abs_of_pos (Real.exp_pos _)]
    refine mul_le_mul_of_nonneg_left ((abs_exp_sub_one_le_exp_abs_sub_one _).trans ?_)
      (Real.exp_pos _).le
    linarith [Real.exp_le_exp.mpr hdz]
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hed : Real.exp d ≤ Real.exp z *
      Real.exp (u * (Λ.val m - Λ.val x)) := by
    have := (abs_le.mp hshift).2; linarith
  have hexpu : 1 + u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  rw [Real.exp_add]
  have hEz := (Real.exp_pos z).le
  have hEm := (Real.exp_pos (u * (Λ.val m - Λ.val x))).le
  calc |Λ.val (MathFunctions.exp (x - m)) - Real.exp z|
      ≤ |Λ.val (MathFunctions.exp (x - m)) - Real.exp d| + |Real.exp d - Real.exp z| :=
        abs_sub_le _ _ _
    _ ≤ u * Real.exp d + η + Real.exp z *
        (Real.exp (u * (Λ.val m - Λ.val x)) - 1) := by
        linarith
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_left hexpu (mul_nonneg hEz hEm)]

/-- The weight `exp (s - m)` of a key with score `s` against the running maximum `m`. -/
noncomputable def weight (m : ℝ) (e : σ × σ) : ℝ :=
  Real.exp (Λ.val e.1 - m)

/-- The exponent `u * (m - s) + c` of the relative error allowed for a key with score `s`. -/
noncomputable def shift (c m : ℝ) (e : σ × σ) : ℝ :=
  u * (m - Λ.val e.1) + c

/-- Every weight is nonnegative. -/
theorem weight_nonneg (m : ℝ) (e : σ × σ) : 0 ≤ Λ.weight m e := (Real.exp_pos _).le

/-- A key's weight times its allowed factor `exp (u * (m - s) + c)` is at most `exp c`, since the
score is at most `m` and `u ≤ 1`. -/
theorem weight_mul_exp_shift_le {m c : ℝ} {e : σ × σ}
    (he : Λ.val e.1 ≤ m) :
    Λ.weight m e * Real.exp (Λ.shift c m e) ≤ Real.exp c := by
  unfold weight shift
  rw [← Real.exp_add, Real.exp_le_exp]
  have hu := (Λ.u_lt_one).le
  nlinarith

/-- Over keys with scores at most `m` and `|g e| ≤ V`, the terms
`weight m e * |g e| * exp (shift c m e)` sum to at most `P.length * V * exp c`. -/
theorem sum_magnitude_le {m c V : ℝ} {g : σ × σ → ℝ} :
    ∀ (P : List (σ × σ)), (∀ e ∈ P, Λ.val e.1 ≤ m ∧ |g e| ≤ V) →
      (P.map fun e => Λ.weight m e * |g e| * Real.exp (Λ.shift c m e)).sum ≤
        P.length * V * Real.exp c
  | [], _ => by simp
  | e :: P, h => by
      have he := h e (List.mem_cons_self ..)
      have ih := sum_magnitude_le (c := c) P fun x hx => h x (List.mem_cons_of_mem _ hx)
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      push_cast
      have h1 : Λ.weight m e * |g e| * Real.exp (Λ.shift c m e) ≤ V * Real.exp c := by
        calc Λ.weight m e * |g e| * Real.exp (Λ.shift c m e) =
            |g e| * (Λ.weight m e * Real.exp (Λ.shift c m e)) := by ring
          _ ≤ V * Real.exp c := mul_le_mul he.2 (Λ.weight_mul_exp_shift_le he.1)
              (mul_nonneg (Λ.weight_nonneg _ _) (Real.exp_pos _).le) ((abs_nonneg _).trans he.2)
      nlinarith

/-- Adding `d` to a shift adds `d` to its constant `c`. -/
theorem shift_add (c d m : ℝ) (e : σ × σ) : Λ.shift c m e + d = Λ.shift (c + d) m e := by
  unfold shift; ring

/-- In a left-to-right sum of rounded additions of terms with weights `w` and exponents `a0 + c`,
each term's exponent grows by `u` per addition. -/
theorem foldl_add_error (term : σ × σ → σ)
    (w a0 g : σ × σ → ℝ) (cterm V r : ℝ) (hr : 0 ≤ r) :
    ∀ (L P : List (σ × σ)) (acc : σ) (c ρ : ℝ), cterm ≤ c → 0 ≤ ρ →
      Λ.fin acc = true →
      TermwiseError (Λ.val acc) P w g (fun x => a0 x + c) ρ →
      (∀ e ∈ P ++ L, 0 ≤ w e ∧ w e * Real.exp (a0 e) ≤ 1 ∧ |g e| ≤ V) →
      (∀ e ∈ L, Λ.fin (term e) = true ∧
        TermwiseError (Λ.val (term e)) [e] w g (fun x => a0 x + cterm) r) →
      ((P.length + L.length : ℕ) : ℝ) * V * Real.exp (c + u * L.length) +
          (1 + u) ^ L.length * (ρ + L.length * r) ≤ maxFinite →
      Λ.fin (L.foldl (fun acc e => acc + term e) acc) = true ∧
        TermwiseError (Λ.val (L.foldl (fun acc e => acc + term e) acc))
          (P ++ L) w g (fun x => a0 x + (c + u * L.length))
          ((1 + u) ^ L.length * (ρ + L.length * r))
  | [], P, acc, c, ρ, _, _, hacc, h, _, _, _ => by simpa using And.intro hacc h
  | e :: L, P, acc, c, ρ, hc, hρ, hacc, h, hmem, hterms, hrange => by
      have hu : 0 ≤ u := (Λ.u_pos).le
      obtain ⟨htermFinite, hterm⟩ := hterms e (List.mem_cons_self ..)
      have hterm' : TermwiseError (Λ.val (term e)) [e] w g
          (fun x => a0 x + c) r :=
        hterm.mono (fun x _ => by linarith) le_rfl
          (fun x hx => (hmem x (List.mem_append_right _
            (List.mem_cons.mpr (Or.inl (by simpa using hx))))).1)
      have hsum := h.add hterm'
      have hmemP : ∀ x ∈ P ++ [e], 0 ≤ w x ∧ w x * Real.exp (a0 x) ≤ 1 ∧ |g x| ≤ V := by
        intro x hx; apply hmem; simp only [List.mem_append, List.mem_cons] at hx ⊢; tauto
      have hV : 0 ≤ V := (abs_nonneg _).trans (hmemP e (by simp)).2.2
      -- the exact sum of the computed operands is in range
      have hmag := sum_mul_exp_le (c := c) (P ++ [e]) hmemP
      have hz : |Λ.val acc + Λ.val (term e)| ≤
          ((P ++ [e]).length : ℝ) * V * Real.exp c + (ρ + r) := by
        have hZ := abs_sum_le w g (P := P ++ [e]) (fun x hx => (hmemP x hx).1)
        have hsplit : ((P ++ [e]).map fun x => w x * |g x| *
            (Real.exp (a0 x + c) - 1)).sum + ((P ++ [e]).map fun x => w x * |g x|).sum =
            ((P ++ [e]).map fun x => w x * |g x| * Real.exp (a0 x + c)).sum := by
          rw [← List.sum_map_add]; congr 1; apply List.map_congr_left; intro x _; ring
        unfold TermwiseError at hsum
        have := abs_add_le (Λ.val acc + Λ.val (term e) -
          ((P ++ [e]).map fun x => w x * g x).sum)
          ((P ++ [e]).map fun x => w x * g x).sum
        simp only [sub_add_cancel] at this
        linarith
      have hgrow : ((P ++ [e]).length : ℝ) * V * Real.exp c + (ρ + r) ≤ maxFinite := by
        refine le_trans ?_ hrange
        simp only [List.length_append, List.length_cons, List.length_nil]
        push_cast
        have h1 : Real.exp c ≤ Real.exp (c + u * (L.length + 1)) :=
          Real.exp_le_exp.mpr (by nlinarith)
        have h2 : (1 : ℝ) ≤ (1 + u) ^ (L.length + 1) := one_le_pow₀ (by linarith)
        have h3 : ρ + r ≤ ρ + (L.length + 1) * r := by nlinarith
        have h4 : 0 ≤ ρ + r := by linarith
        have h5 : ((P.length : ℝ) + 1) * V ≤ ((P.length : ℝ) + (L.length + 1)) * V := by
          nlinarith
        have h6 : ((P.length : ℝ) + 1) * V * Real.exp c ≤
            ((P.length : ℝ) + (L.length + 1)) * V * Real.exp (c + u * (L.length + 1)) :=
          mul_le_mul h5 h1 (Real.exp_pos _).le (by positivity)
        nlinarith
      have hfinite : Λ.fin (acc + term e) = true :=
        Λ.add_finite hacc htermFinite (.refl _)
          (by simpa using hz.trans hgrow)
      have hround := (Λ.add_rounding hacc htermFinite hfinite).bound
      have hnext := (hsum.round hround hu (fun x hx => (hmemP x hx).1)).congr
        (a' := fun x => a0 x + (c + u)) (fun x _ => rfl) (fun x _ => by ring)
      have hmem' : ∀ x ∈ (P ++ [e]) ++ L, 0 ≤ w x ∧ w x * Real.exp (a0 x) ≤ 1 ∧ |g x| ≤ V := by
        intro x hx; apply hmem; simpa using hx
      have hrange' : (((P ++ [e]).length + L.length : ℕ) : ℝ) * V *
          Real.exp (c + u + u * L.length) +
          (1 + u) ^ L.length * ((1 + u) * (ρ + r) + 0 + L.length * r) ≤ maxFinite := by
        refine le_trans ?_ hrange
        simp only [List.length_append, List.length_cons, List.length_nil]
        push_cast
        have e1 : c + u + u * L.length = c + u * (L.length + 1) := by ring
        rw [e1]
        have hpow : (1 + u) ^ L.length ≤ (1 + u) ^ (L.length + 1) :=
          pow_le_pow_right₀ (by linarith) (Nat.le_succ _)
        have hLr : 0 ≤ (L.length : ℝ) * r := by positivity
        have : (1 + u) ^ L.length * ((1 + u) * (ρ + r) + 0 + L.length * r) ≤
            (1 + u) ^ (L.length + 1) * (ρ + (L.length + 1) * r) := by
          rw [pow_succ]
          nlinarith [mul_le_mul_of_nonneg_right hpow hLr, pow_succ (1 + u) L.length]
        have e2 : ((P.length : ℝ) + 1 + L.length) = (P.length + (L.length + 1)) := by ring
        rw [e2]
        linarith
      obtain ⟨hfin, herr⟩ := foldl_add_error term w a0 g cterm V r hr L (P ++ [e])
        (acc + term e) (c + u) ((1 + u) * (ρ + r) + 0) (by linarith) (by positivity) hfinite
        hnext hmem' (fun x hx => hterms x (List.mem_cons_of_mem _ hx)) hrange'
      refine ⟨hfin, ?_⟩
      have happ : (P ++ [e]) ++ L = P ++ e :: L := by simp
      rw [happ] at herr
      refine herr.mono (fun x _ => ?_) ?_ (fun x hx => (hmem x hx).1) |>.congr
        (fun x _ => rfl) (fun x _ => rfl)
      · simp only [List.length_cons]; push_cast; linarith
      · simp only [List.length_cons]; push_cast
        have hpow : (1 + u) ^ L.length ≤ (1 + u) ^ (L.length + 1) :=
          pow_le_pow_right₀ (by linarith) (Nat.le_succ _)
        have hLr : 0 ≤ (L.length : ℝ) * r := by positivity
        rw [pow_succ]
        nlinarith [mul_le_mul_of_nonneg_right hpow hLr, pow_succ (1 + u) L.length]

/-- One block's update `scale * x + r` of a running sum, where `scale` is the rounded
`exp (m - m')`, `x` approximates the sum over the earlier keys `P` against the earlier maximum
`m`, and `r` the block's terms against the updated maximum `m'`. The block's terms gain `u` in their
exponents, and the earlier terms gain `3 u` beyond the shift, which telescopes, or `u` when the
maximum is unchanged and `scale` is exactly one. -/
theorem combine_error {m m' : ℝ} {scale x r : σ}
    {P L : List (σ × σ)} {g : σ × σ → ℝ} {V c cblock C ρ ρblock : ℝ}
    (hscale : Λ.fin scale = true ∧
      Λ.val scale ∈ Set.Icc 0 1 ∧
      |Λ.val scale - Real.exp (m - m')| ≤
        Real.exp (m - m') * (Real.exp (u * (m' - m) + u) - 1) + η)
    (hone : m = m' → Λ.val scale = 1) (hmm : m ≤ m')
    (hx : Λ.fin x = true)
    (hxe : TermwiseError (Λ.val x) P (Λ.weight m) g (Λ.shift c m) ρ)
    (hP : ∀ e ∈ P, Λ.val e.1 ≤ m ∧ |g e| ≤ V)
    (hr : Λ.fin r = true)
    (hre : TermwiseError (Λ.val r) L (Λ.weight m') g (Λ.shift cblock m') ρblock)
    (hL : ∀ e ∈ L, Λ.val e.1 ≤ m' ∧ |g e| ≤ V)
    (hC : c + (if m = m' then u else 3 * u) ≤ C) (hCblock : cblock + u ≤ C) (hρ : 0 ≤ ρ)
    (hρblock : 0 ≤ ρblock) (hV : 0 ≤ V)
    (hrange : ((P.length + L.length : ℕ) : ℝ) * V * Real.exp C +
      (1 + u) * ((1 + u) * (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) + η +
        ρblock) ≤ maxFinite) :
    Λ.fin (scale * x + r) = true ∧
      TermwiseError (Λ.val (scale * x + r)) (P ++ L) (Λ.weight m') g
        (Λ.shift C m')
        ((1 + u) * ((1 + u) * (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) + η +
          ρblock)) := by
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hu1 : u ≤ 1 := (Λ.u_lt_one).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  obtain ⟨hsf, hs01, hse⟩ := hscale
  have hmulFinite : Λ.fin (scale * x) = true := Λ.mul_finite_of_mem_Icc hsf hx hs01
  have hmag := Λ.sum_magnitude_le (c := c) P hP
  have hρmul : ρ ≤ (1 + u) * (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) + η := by
    have h1 : ρ ≤ Real.exp u * ρ := le_mul_of_one_le_left hρ (Real.one_le_exp hu)
    have h2 : 0 ≤ η * (P.length * V * Real.exp c + ρ) := by positivity
    nlinarith
  -- the earlier sum after its product with the scale, against the updated maximum
  have hmul : TermwiseError (Λ.val (scale * x)) P (Λ.weight m') g
      (Λ.shift (C - u) m')
      ((1 + u) * (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) + η) := by
    by_cases hmeq : m = m'
    · subst hmeq
      simp only [↓reduceIte] at hC
      have hexact : Λ.val (scale * x) = Λ.val x := by
        rw [Λ.mul_of_abs_eq_one_left hsf hx
          (by rw [hone rfl, abs_one]), hone rfl, one_mul]
      rw [hexact]
      exact hxe.mono (fun e _ => by unfold shift; linarith) hρmul (fun e _ => Λ.weight_nonneg _ _)
    · simp only [hmeq, ↓reduceIte] at hC
      have hscaled := (hxe.scale hse (Real.exp_pos _).le (fun e _ => Λ.weight_nonneg _ _)).congr
        (w' := Λ.weight m') (a' := Λ.shift (c + u) m')
        (fun e _ => by unfold weight; rw [← Real.exp_add]; ring_nf)
        (fun e _ => by unfold shift; ring)
      have hgrowth : Real.exp (m - m') * Real.exp (u * (m' - m) + u) ≤ Real.exp u := by
        rw [← Real.exp_add, Real.exp_le_exp]; nlinarith
      have hscaled' : TermwiseError (Λ.val scale * Λ.val x) P
          (Λ.weight m') g (Λ.shift (c + u) m')
          (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) :=
        hscaled.mono (fun _ _ => le_rfl) (by gcongr) (fun e _ => Λ.weight_nonneg _ _)
      exact ((hscaled'.round (Λ.mul_rounding hsf hx hmulFinite).bound hu
        (fun e _ => Λ.weight_nonneg _ _)).congr (fun _ _ => rfl)
        (fun e _ => Λ.shift_add _ _ _ e)).mono
        (fun e _ => by unfold shift; linarith) le_rfl (fun e _ => Λ.weight_nonneg _ _)
  have hblock := hre.mono (a' := Λ.shift (C - u) m') (fun e _ => by unfold shift; linarith) le_rfl
    (fun e _ => Λ.weight_nonneg _ _)
  have hsum := hmul.add hblock
  have hPL : ∀ e ∈ P ++ L, Λ.val e.1 ≤ m' ∧ |g e| ≤ V := by
    intro e he
    rcases List.mem_append.mp he with he | he
    · exact ⟨(hP e he).1.trans hmm, (hP e he).2⟩
    · exact hL e he
  have hzle := hsum.abs_le (fun e _ => Λ.weight_nonneg _ _)
  have hmagPL := Λ.sum_magnitude_le (c := C - u) (P ++ L) hPL
  have hlenV : ((P ++ L).length : ℝ) * V * Real.exp (C - u) ≤
      ((P.length + L.length : ℕ) : ℝ) * V * Real.exp C := by
    rw [List.length_append]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) (by positivity)
  have hres0 : 0 ≤ (1 + u) * (Real.exp u * ρ + η * (P.length * V * Real.exp c + ρ)) + η +
      ρblock := by positivity
  have haddFinite : Λ.fin (scale * x + r) = true :=
    Λ.add_finite hmulFinite hr (.refl _) (by
      simp only [one_mul, add_zero]
      refine hzle.trans (le_trans ?_ hrange)
      nlinarith)
  refine ⟨haddFinite, ?_⟩
  have hfinal := (hsum.round (Λ.add_rounding hmulFinite hr haddFinite).bound hu
    (fun e _ => Λ.weight_nonneg _ _)).congr (fun _ _ => rfl)
    (fun e _ => by rw [Λ.shift_add, sub_add_cancel])
  simpa using hfinal

/-- The state of online softmax after the keys `P`: the running maximum is finite, bounded by
`K` and at least every score seen, and the normalizer and weighted sum approximate their exact
values against it termwise. -/
def Invariant (P : List (σ × σ)) (state : σ × σ × σ) (K cl co ρl ρo : ℝ) :
    Prop :=
  Λ.fin state.1 = true ∧ Λ.fin state.2.1 = true ∧
    Λ.fin state.2.2 = true ∧ |Λ.val state.1| ≤ K ∧
    (∀ e ∈ P, Λ.val e.1 ≤ Λ.val state.1) ∧
    TermwiseError (Λ.val state.2.1) P (Λ.weight (Λ.val state.1))
      (fun _ => 1) (Λ.shift cl (Λ.val state.1)) ρl ∧
    TermwiseError (Λ.val state.2.2) P (Λ.weight (Λ.val state.1))
      (fun e => Λ.val e.2) (Λ.shift co (Λ.val state.1)) ρo

/-- One block step preserves `Invariant`, with the exponents of the earlier terms growing by
`3 u`, or by `u` when the block does not raise the running maximum. The block's terms start at
`u * (b + 2)` in the normalizer and at `u * (b + 3) + uL` in the weighted sum, where `b` is the
block's length. -/
theorem onlineStep_invariant (round : σ → σ) {uL ηL : ℝ} (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    {P block : List (σ × σ)} {state : σ × σ × σ} {K V cl co ρl ρo Cl Co : ℝ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V)
    (hblock : ∀ e ∈ block, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K)
    (hvalues : ∀ e ∈ P ++ block, |Λ.val e.2| ≤ V)
    (hinv : Λ.Invariant P state K cl co ρl ρo) (hρl : 0 ≤ ρl) (hρo : 0 ≤ ρo)
    (hCl : cl + (if Λ.val state.1 = Λ.val
      (block.foldl (fun m e => Context.maximum m e.1) state.1) then u else 3 * u) ≤ Cl)
    (hCl' : u * (block.length + 2) ≤ Cl)
    (hCo : co + (if Λ.val state.1 = Λ.val
      (block.foldl (fun m e => Context.maximum m e.1) state.1) then u else 3 * u) ≤ Co)
    (hCo' : u * (block.length + 3) + uL ≤ Co)
    (hrangel : ((P.length + block.length : ℕ) : ℝ) * 1 * Real.exp Cl +
      (1 + u) * ((1 + u) * (Real.exp u * ρl + η * (P.length * 1 * Real.exp cl + ρl)) + η +
        (1 + u) ^ block.length * (0 + block.length * η)) ≤ maxFinite)
    (hrangeo : ((P.length + block.length : ℕ) : ℝ) * V * Real.exp Co +
      (1 + u) * ((1 + u) * (Real.exp u * ρo + η * (P.length * V * Real.exp co + ρo)) + η +
        (1 + u) ^ block.length * (0 + block.length * productResidual u η uL ηL V)) ≤ maxFinite) :
    Λ.Invariant (P ++ block)
      (onlineStep (fun x => MathFunctions.exp x) id round state
        block)
      K Cl
      Co
      ((1 + u) * ((1 + u) * (Real.exp u * ρl + η * (P.length * 1 * Real.exp cl + ρl)) + η +
        (1 + u) ^ block.length * (0 + block.length * η)))
      ((1 + u) * ((1 + u) * (Real.exp u * ρo + η * (P.length * V * Real.exp co + ρo)) + η +
        (1 + u) ^ block.length * (0 + block.length * productResidual u η uL ηL V))) := by
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  obtain ⟨hmf, hlf, hof, hmK, hmP, hle, hoe⟩ := hinv
  obtain ⟨m, l, o⟩ := state
  simp only at hmf hlf hof hmK hmP hle hoe hCl hCo
  -- the running maximum
  obtain ⟨hm'f, hm'val⟩ := Λ.foldl_maximum Prod.fst block m hmf (fun e he => (hblock e he).1)
  set m' := block.foldl (fun m e => Context.maximum m e.1) m with hm'def
  set mR := Λ.val m
  set mR' := Λ.val m'
  have hmm' := TorchLean.List.le_foldl_max_init block
      (fun e : σ × σ => Λ.val e.1)
    mR
  have hm'block : ∀ e ∈ block, Λ.val e.1 ≤
      block.foldl (fun acc e => max acc (Λ.val e.1)) mR := fun e he =>
    TorchLean.List.le_foldl_max_of_mem block
        (fun e : σ × σ => Λ.val e.1) he
  rw [← hm'val] at hmm' hm'block
  have hm'K : |mR'| ≤ K := by
    rw [hm'val]; exact abs_foldl_max_le _ block mR hmK (fun e he => (hblock e he).2.2)
  have hsub (x : σ) (hx : |Λ.val x| ≤ K) :
      |Λ.val x - mR'| ≤ maxFinite := by
    have := abs_sub (Λ.val x) mR'
    linarith
  -- the scale, exactly one when the maximum is unchanged
  have hscale := Λ.exp_sub_error hmf hm'f hmm' (hsub m hmK)
  have hone : mR = mR' →
      Λ.val (MathFunctions.exp (m - m')) = 1 := by
    intro hmeq
    have hdf : Λ.fin (m - m') = true :=
      Λ.sub_finite hmf hm'f (.refl _)
        (by simpa using hsub m hmK)
    have hd0 : Λ.val (m - m') = 0 := by
      rw [Λ.sub_eq_round hmf hm'f hdf]
      change Λ.round (mR - mR') = 0
      rw [hmeq, sub_self, Λ.round_zero]
    exact Λ.exp_zero hdf hd0
  -- the normalizer's block sum
  have hlterms : ∀ e ∈ block,
      Λ.fin (MathFunctions.exp (e.1 - m')) = true ∧
      TermwiseError (Λ.val (MathFunctions.exp (e.1 - m')))
        [e] (Λ.weight mR') (fun _ => 1) (Λ.shift u mR') η := by
    intro e he
    obtain ⟨hf, -, hb⟩ := Λ.exp_sub_error (hblock e he).1 hm'f (hm'block e he)
      (hsub e.1 (hblock e he).2.2)
    refine ⟨hf, ?_⟩
    unfold TermwiseError weight shift
    simpa using hb
  have hpow0 : 0 ≤ (1 + u) ^ block.length := by positivity
  have hlres0 : 0 ≤ (1 + u) ^ block.length * (0 + block.length * η) := by positivity
  have hlold0 : 0 ≤ (1 + u) * (Real.exp u * ρl + η * (P.length * 1 * Real.exp cl + ρl)) + η := by
    positivity
  have hweight (e : σ × σ) (he : Λ.val e.1 ≤ mR') :
      0 ≤ Λ.weight mR' e ∧ Λ.weight mR' e * Real.exp (u * (mR' - Λ.val e.1)) ≤ 1 :=
    ⟨Λ.weight_nonneg _ _, by simpa [shift] using Λ.weight_mul_exp_shift_le (c := 0) he⟩
  have hlblock := Λ.foldl_add_error
    (fun e => MathFunctions.exp (e.1 - m'))
    (Λ.weight mR') (fun e => u * (mR' - Λ.val e.1))
    (fun _ => 1) u 1 η hη block [] 0 u 0 le_rfl le_rfl
    Λ.fin_zero (by simp [TermwiseError, Λ.val_zero])
    (fun e he => ⟨(hweight e (hm'block e (by simpa using he))).1,
      (hweight e (hm'block e (by simpa using he))).2, by simp⟩) hlterms (by
      refine le_trans ?_ hrangel
      have h1 : Real.exp (u + u * block.length) ≤ Real.exp Cl := Real.exp_le_exp.mpr (by linarith)
      have h2 : ((([] : List (σ × σ)).length + block.length : ℕ) : ℝ) ≤
          ((P.length + block.length : ℕ) : ℝ) := by simp
      have h3 : ((([] : List (σ × σ)).length + block.length : ℕ) : ℝ) * 1 *
          Real.exp (u + u * block.length) ≤ ((P.length + block.length : ℕ) : ℝ) * 1 * Real.exp Cl :=
        mul_le_mul (by simp) h1 (Real.exp_pos _).le (by positivity)
      nlinarith)
  -- the weighted sum's block terms
  have hoterms : ∀ e ∈ block,
      Λ.fin
        (round (MathFunctions.exp (e.1 - m')) * e.2) = true ∧
      TermwiseError (Λ.val
          (round (MathFunctions.exp (e.1 - m')) * e.2))
        [e] (Λ.weight mR') (fun e => Λ.val e.2) (Λ.shift (2 * u + uL) mR')
        (productResidual u η uL ηL V) := by
    intro e he
    obtain ⟨hpf, hp01, -⟩ := Λ.exp_sub_error (hblock e he).1 hm'f (hm'block e he)
      (hsub e.1 (hblock e he).2.2)
    obtain ⟨hqf, hq01, hqb⟩ := hround _ hpf hp01
    have hq := ((hlterms e he).2.round hqb huL (by simp [Λ.weight_nonneg])).mul_single
      (fun e => Λ.val e.2)
    have hvf := (hblock e he).2.1
    have hmulf : Λ.fin (round (MathFunctions.exp (e.1 - m')) * e.2) = true :=
      Λ.mul_finite_of_mem_Icc hqf hvf hq01
    refine ⟨hmulf, ?_⟩
    have hr := (hq.round (Λ.mul_rounding hqf hvf hmulf).bound hu
      (by simp [Λ.weight_nonneg])).congr (fun _ _ => rfl)
      (a' := Λ.shift (2 * u + uL) mR') (fun x _ => by unfold shift; ring)
    refine hr.mono (fun _ _ => le_rfl) ?_ (by simp [Λ.weight_nonneg])
    unfold productResidual
    have hv := hvalues e (List.mem_append_right _ he)
    gcongr
  have hores0 : 0 ≤ productResidual u η uL ηL V := by unfold productResidual; positivity
  have hoblock := Λ.foldl_add_error
    (fun e => round (MathFunctions.exp (e.1 - m')) * e.2)
    (Λ.weight mR') (fun e => u * (mR' - Λ.val e.1))
    (fun e => Λ.val e.2) (2 * u + uL) V (productResidual u η uL ηL V)
    hores0 block [] 0 (2 * u + uL) 0 le_rfl le_rfl
    Λ.fin_zero (by simp [TermwiseError, Λ.val_zero])
    (fun e he => ⟨(hweight e (hm'block e (by simpa using he))).1,
      (hweight e (hm'block e (by simpa using he))).2,
      hvalues e (List.mem_append_right _ (by simpa using he))⟩) hoterms (by
      refine le_trans ?_ hrangeo
      have h1 : Real.exp (2 * u + uL + u * block.length) ≤ Real.exp Co :=
        Real.exp_le_exp.mpr (by linarith)
      have h3 : ((([] : List (σ × σ)).length + block.length : ℕ) : ℝ) * V *
          Real.exp (2 * u + uL + u * block.length) ≤
            ((P.length + block.length : ℕ) : ℝ) * V * Real.exp Co :=
        mul_le_mul (mul_le_mul_of_nonneg_right (by simp) hV) h1 (Real.exp_pos _).le
          (by positivity)
      have hoold0 : 0 ≤ (1 + u) * (Real.exp u * ρo + η * (P.length * V * Real.exp co + ρo)) +
          η := by positivity
      have : 0 ≤ (1 + u) ^ block.length * (0 + block.length * productResidual u η uL ηL V) := by
        positivity
      nlinarith)
  -- combine
  have hlblock2 : TermwiseError (Λ.val (block.foldl
      (fun acc e => acc + MathFunctions.exp (e.1 - m')) 0))
      ([] ++ block) (Λ.weight mR') (fun _ => 1) (Λ.shift (u + u * block.length) mR')
      ((1 + u) ^ block.length * (0 + block.length * η)) := hlblock.2
  have hoblock2 : TermwiseError (Λ.val (block.foldl
      (fun acc e => acc + round (MathFunctions.exp (e.1 - m')) * e.2) 0))
      ([] ++ block) (Λ.weight mR') (fun e => Λ.val e.2)
      (Λ.shift (2 * u + uL + u * block.length) mR')
      ((1 + u) ^ block.length * (0 + block.length * productResidual u η uL ηL V)) := hoblock.2
  have hl' := Λ.combine_error hscale hone hmm' hlf hle
    (fun e he => ⟨hmP e he, by simp⟩) hlblock.1 (by simpa using hlblock2)
    (fun e he => ⟨hm'block e he, by simp⟩) hCl (by linarith) hρl hlres0 zero_le_one hrangel
  have ho' := Λ.combine_error hscale hone hmm' hof hoe
    (fun e he => ⟨hmP e he, hvalues e (List.mem_append_left _ he)⟩) hoblock.1
    (by simpa using hoblock2)
    (fun e he => ⟨hm'block e he, hvalues e (List.mem_append_right _ he)⟩) hCo (by linarith) hρo
    (by positivity) hV hrangeo
  refine ⟨hm'f, hl'.1, ho'.1, hm'K, fun e he => ?_, hl'.2, ho'.2⟩
  rcases List.mem_append.mp he with he | he
  · exact (hmP e he).trans hmm'
  · exact hm'block e he

/-- Folding the block steps preserves `Invariant` along any exponent schedule `cl`, `co`: from the
start exponents `cl 1 ≥ u (B + 2)` and `co 1 ≥ u (B + 3) + uL` of a first block of at most `B`
keys, each block adds at least `δ` to both exponents, where `δ` pays for the block's step: `3 u` for
a step that may raise the running maximum, or `u` when no score is above the start of the fold.
After `t` blocks the exponents are `cl t` and `co t` and the residuals `t * κ ^ t * Q`, where `κ` is
the `residualGrowth` and `Q` the `blockResidual` at the final exponents. -/
theorem foldl_onlineStep_invariant_of_schedule (round : σ → σ) {uL ηL : ℝ} (huL : 0 ≤ uL)
    (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    {K V δ : ℝ} {B N T : ℕ} (cl co : ℕ → ℝ) (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hδ : u ≤ δ)
    (hcl : ∀ t, cl t + δ ≤ cl (t + 1)) (hco : ∀ t, co t + δ ≤ co (t + 1))
    (hcl₁ : u * (B + 2) ≤ cl 1) (hco₁ : u * (B + 3) + uL ≤ co 1)
    (hrangel : (N : ℝ) * 1 * Real.exp (cl T) +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (cl T) η ≤ maxFinite)
    (hrangeo : (N : ℝ) * V * Real.exp (co T) +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (co T) (productResidual u η uL ηL V) ≤ maxFinite) :
    ∀ (blocks : List (List (σ × σ))) (P : List (σ × σ))
      (state : σ × σ × σ) (t : ℕ), t + blocks.length = T →
      (P ++ blocks.flatten).length ≤ N → (∀ block ∈ blocks, block.length ≤ B) →
      (∀ e ∈ blocks.flatten, Λ.fin e.1 = true ∧
        Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K) →
      (∀ e ∈ P ++ blocks.flatten, |Λ.val e.2| ≤ V) →
      (3 * u ≤ δ ∨ ∀ e ∈ blocks.flatten, Λ.val e.1 ≤ Λ.val state.1) →
      Λ.Invariant P state K (cl t) (co t)
        (t * residualGrowth u η ^ t * blockResidual u η N B 1 (cl T) η)
        (t * residualGrowth u η ^ t *
          blockResidual u η N B V (co T) (productResidual u η uL ηL V)) →
      Λ.Invariant (P ++ blocks.flatten)
        (blocks.foldl
          (onlineStep (fun x => MathFunctions.exp x) id round)
          state) K (cl T) (co T)
        (T * residualGrowth u η ^ T * blockResidual u η N B 1 (cl T) η)
        (T * residualGrowth u η ^ T *
          blockResidual u η N B V (co T) (productResidual u η uL ηL V))
  | [], P, state, t, ht, _, _, _, _, _, hinv => by
      simp only [List.length_nil, add_zero] at ht
      subst ht
      simpa using hinv
  | block :: blocks, P, state, t, ht, hN, hB, hkeys, hvalues, hraise, hinv => by
      have hu : 0 ≤ u := (Λ.u_pos).le
      have hη : 0 ≤ η := (Λ.η_pos).le
      have htT : t + 1 ≤ T := by simp at ht; omega
      have hκ := one_le_residualGrowth hu hη
      have hbB := hB block (List.mem_cons_self ..)
      have hPN : P.length + block.length ≤ N := by
        have := hN; simp only [List.length_append, List.flatten_cons] at this; omega
      -- the exponents grow along the schedule
      have hmono (c : ℕ → ℝ) (hc : ∀ t, c t + δ ≤ c (t + 1)) : Monotone c :=
        monotone_nat_of_le_succ fun s => by linarith [hc s, Λ.u_pos]
      have hupto (c : ℕ → ℝ) (hc : ∀ t, c t + δ ≤ c (t + 1)) {s : ℕ} (hs : s ≤ T) : c s ≤ c T :=
        hmono c hc hs
      have hfirst (c : ℕ → ℝ) (hc : ∀ t, c t + δ ≤ c (t + 1)) : c 1 ≤ c (t + 1) :=
        hmono c hc (by omega)
      -- the block raises the running maximum only when some score is above the fold's start
      have hsame (hmax : ∀ e ∈ (block :: blocks).flatten, Λ.val e.1 ≤ Λ.val state.1) :
          Λ.val state.1 = Λ.val (block.foldl (fun m e => Context.maximum m e.1) state.1) := by
        rw [(Λ.foldl_maximum Prod.fst block state.1 hinv.1 (fun e he =>
          (hkeys e (List.mem_flatten.mpr ⟨block, List.mem_cons_self .., he⟩)).1)).2]
        exact le_antisymm (TorchLean.List.le_foldl_max_init block _ _)
          (TorchLean.List.foldl_max_le_of_le block _ le_rfl fun e he =>
            hmax e (List.mem_flatten.mpr ⟨block, List.mem_cons_self .., he⟩))
      have hcharge (c : ℕ → ℝ) (hc : ∀ t, c t + δ ≤ c (t + 1)) :
          c t + (if Λ.val state.1 = Λ.val
            (block.foldl (fun m e => Context.maximum m e.1) state.1) then u else 3 * u) ≤
            c (t + 1) := by
        rcases hraise with h3 | hmax
        · split_ifs <;> linarith [hc t]
        · simp only [hsame hmax, ↓reduceIte]; linarith [hc t]
      have hT1 : ((t : ℝ) + 1) ≤ T := by exact_mod_cast htT
      have hres0 (r V' C : ℝ) (hr : 0 ≤ r) (hV' : 0 ≤ V') :
          0 ≤ (t : ℝ) * residualGrowth u η ^ t * blockResidual u η N B V' C r := by
        unfold blockResidual; have : 0 ≤ residualGrowth u η := by linarith
        positivity
      have hroV : 0 ≤ productResidual u η uL ηL V := by unfold productResidual; positivity
      -- residual after the step, bounded by the closed form at `t + 1`
      have hlstep := step_residual_le (n := P.length) (N := N) (b := block.length) (B := B)
        (t := t) (V := 1) (c := cl t) (C := cl T) (r := η)
        hu hη zero_le_one hη (by omega) hbB (hupto cl hcl (by omega)) le_rfl
      have hostep := step_residual_le (n := P.length) (N := N) (b := block.length) (B := B)
        (t := t) (V := V) (c := co t) (C := co T) (r := productResidual u η uL ηL V)
        hu hη hV hroV (by omega) hbB (hupto co hco (by omega)) le_rfl
      have hclose (V' C r : ℝ) (hr : 0 ≤ r) (hV' : 0 ≤ V') :
          ((t + 1 : ℕ) : ℝ) * residualGrowth u η ^ (t + 1) * blockResidual u η N B V' C r ≤
            T * residualGrowth u η ^ T * blockResidual u η N B V' C r := by
        have hQ : 0 ≤ blockResidual u η N B V' C r := by unfold blockResidual; positivity
        have : residualGrowth u η ^ (t + 1) ≤ residualGrowth u η ^ T :=
          pow_le_pow_right₀ hκ htT
        push_cast
        gcongr
      have hNl : ((P.length + block.length : ℕ) : ℝ) ≤ N := by exact_mod_cast hPN
      have hexpl : Real.exp (cl (t + 1)) ≤ Real.exp (cl T) :=
        Real.exp_le_exp.mpr (hupto cl hcl htT)
      have hexpo : Real.exp (co (t + 1)) ≤ Real.exp (co T) :=
        Real.exp_le_exp.mpr (hupto co hco htT)
      have hbBr : (block.length : ℝ) ≤ B := by exact_mod_cast hbB
      have hstep := Λ.onlineStep_invariant round huL hηL hround (P := P)
        (block := block) (state := state) (Cl := cl (t + 1)) (Co := co (t + 1)) hK hV
        (fun e he => hkeys e (List.mem_flatten.mpr ⟨block, List.mem_cons_self .., he⟩))
        (fun e he => hvalues e (by
          rcases List.mem_append.mp he with he | he
          · exact List.mem_append_left _ he
          · exact List.mem_append_right _
              (List.mem_flatten.mpr ⟨block, List.mem_cons_self .., he⟩)))
        hinv (hres0 _ _ _ hη zero_le_one) (hres0 _ _ _ hroV hV)
        (hcharge cl hcl) (by nlinarith [hfirst cl hcl]) (hcharge co hco)
        (by nlinarith [hfirst co hco])
        (by
          refine le_trans ?_ hrangel
          have := hlstep.trans (hclose 1 _ η hη zero_le_one)
          have h1 : ((P.length + block.length : ℕ) : ℝ) * 1 * Real.exp (cl (t + 1))
              ≤ N * 1 * Real.exp (cl T) := by gcongr
          linarith)
        (by
          refine le_trans ?_ hrangeo
          have := hostep.trans (hclose V _ _ hroV hV)
          have h1 : ((P.length + block.length : ℕ) : ℝ) * V * Real.exp (co (t + 1))
              ≤ N * V * Real.exp (co T) := by gcongr
          linarith)
      obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hstep
      have hinv' : Λ.Invariant (P ++ block) (onlineStep
          (fun x => MathFunctions.exp x) id round state block) K (cl (t + 1)) (co (t + 1))
          ((t + 1 : ℕ) * residualGrowth u η ^ (t + 1) * blockResidual u η N B 1 (cl T) η)
          ((t + 1 : ℕ) * residualGrowth u η ^ (t + 1) *
            blockResidual u η N B V (co T) (productResidual u η uL ηL V)) :=
        ⟨h1, h2, h3, h4, h5, h6.mono (fun _ _ => le_rfl) hlstep (fun _ _ => Λ.weight_nonneg _ _),
          h7.mono (fun _ _ => le_rfl) hostep (fun _ _ => Λ.weight_nonneg _ _)⟩
      have hraise' : 3 * u ≤ δ ∨ ∀ e ∈ blocks.flatten, Λ.val e.1 ≤ Λ.val
          (onlineStep (fun x => MathFunctions.exp x) id round state block).1 :=
        hraise.imp_right fun hmax e he =>
          (hmax e (by simp only [List.flatten_cons, List.mem_append]; exact Or.inr he)).trans
            (le_of_eq (hsame hmax))
      have := foldl_onlineStep_invariant_of_schedule round huL hηL hround cl co hK hV hδ hcl hco
        hcl₁ hco₁ hrangel hrangeo blocks (P ++ block) _ (t + 1) (by simp at ht ⊢; omega)
        (by simpa [List.flatten_cons, List.append_assoc] using hN)
        (fun x hx => hB x (List.mem_cons_of_mem _ hx))
        (fun e he => hkeys e (by simp only [List.flatten_cons, List.mem_append]; exact Or.inr he))
        (fun e he => hvalues e (by simpa [List.flatten_cons, List.append_assoc] using he))
        hraise' hinv'
      simpa [List.flatten_cons, List.append_assoc] using this

/-- Folding the block steps preserves `Invariant`, with closed-form exponents `u * (B + 3 t - 1)`
and `u * (B + 3 t) + uL` and residuals `t * κ ^ t * Q` after `t` blocks, where `κ` is the
`residualGrowth` and `Q` the `blockResidual`: `foldl_onlineStep_invariant_of_schedule` with three
unit roundoffs per block. -/
theorem foldl_onlineStep_invariant (round : σ → σ) {uL ηL : ℝ} (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    {K V : ℝ} {B N T : ℕ} (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V)
    (hrangel : (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤ maxFinite)
    (hrangeo : (N : ℝ) * V * Real.exp (u * (B + 3 * T) + uL) +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V) ≤
      maxFinite) :
    ∀ (blocks : List (List (σ × σ))) (P : List (σ × σ))
      (state : σ × σ × σ) (t : ℕ), t + blocks.length = T →
      (P ++ blocks.flatten).length ≤ N → (∀ block ∈ blocks, block.length ≤ B) →
      (∀ e ∈ blocks.flatten, Λ.fin e.1 = true ∧
        Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K) →
      (∀ e ∈ P ++ blocks.flatten, |Λ.val e.2| ≤ V) →
      Λ.Invariant P state K (u * (B + 3 * t - 1)) (u * (B + 3 * t) + uL)
        (t * residualGrowth u η ^ t * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η)
        (t * residualGrowth u η ^ t *
          blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V)) →
      Λ.Invariant (P ++ blocks.flatten)
        (blocks.foldl
          (onlineStep (fun x => MathFunctions.exp x) id round)
          state) K (u * (B + 3 * T - 1)) (u * (B + 3 * T) + uL)
        (T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η)
        (T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V)) :=
  fun blocks P state t ht hN hB hkeys hvalues =>
    Λ.foldl_onlineStep_invariant_of_schedule round huL hηL hround (δ := 3 * u)
      (fun t => u * (B + 3 * t - 1)) (fun t => u * (B + 3 * t) + uL) hK hV
      (by linarith [Λ.u_pos]) (fun _ => le_of_eq (by push_cast; ring))
      (fun _ => le_of_eq (by push_cast; ring)) (le_of_eq (by push_cast; ring))
      (le_of_eq (by push_cast; ring)) hrangel hrangeo blocks P state t ht hN hB hkeys hvalues
      (.inl le_rfl)

/-- If a finite normalizer and weighted sum are within `El` and `Eo` of `S` and `O`, with `El < S`
and `(|O| + Eo) / (S - El) ≤ maxFinite`, their rounded quotient is finite and within
`(1 + u) (Eo + |O / S| El) / (S - El) + u |O / S| + η` of `O / S`. -/
theorem div_error {l o : σ} {S O El Eo : ℝ}
    (hlf : Λ.fin l = true) (hof : Λ.fin o = true)
    (hl : |Λ.val l - S| ≤ El) (ho : |Λ.val o - O| ≤ Eo)
    (hden : El < S) (hquot : (|O| + Eo) / (S - El) ≤ maxFinite) :
    Λ.fin (o / l) = true ∧
      |Λ.val (o / l) - O / S| ≤
        (1 + u) * ((Eo + |O / S| * El) / (S - El)) + u * |O / S| + η := by
  have hu : 0 ≤ u := (Λ.u_pos).le
  obtain ⟨hlow, hratio⟩ := abs_div_sub_div_le hl ho hden
  have hEl : 0 ≤ El := (abs_nonneg _).trans hl
  have hpos : 0 < Λ.val l := by linarith
  have hzero : Λ.val l ≠ 0 := hpos.ne'
  have hquot' : |Λ.val o / Λ.val l| ≤
      maxFinite := by
    refine le_trans ?_ hquot
    rw [abs_div, abs_of_pos hpos]
    have ho' : |Λ.val o| ≤ |O| + Eo := by
      have := abs_add_le (Λ.val o - O) O
      simp only [sub_add_cancel] at this; linarith
    have hEo : 0 ≤ Eo := (abs_nonneg _).trans ho
    exact div_le_div₀ (by positivity) ho' (by linarith) hlow
  have hdivf : Λ.fin (o / l) = true :=
    Λ.div_finite hof hlf hzero (.refl _)
      (by simpa using hquot')
  have hround' := (Λ.div_rounding hof hlf hdivf).bound
  refine ⟨hdivf, ?_⟩
  set q := Λ.val o / Λ.val l
  have hq : |q| ≤ |O / S| + (Eo + |O / S| * El) / (S - El) := by
    have := abs_add_le (q - O / S) (O / S)
    simp only [sub_add_cancel] at this; linarith
  calc |Λ.val (o / l) - O / S|
      ≤ |Λ.val (o / l) - q| + |q - O / S| := abs_sub_le _ _ _
    _ ≤ u * |q| + η + (Eo + |O / S| * El) / (S - El) := add_le_add hround' hratio
    _ ≤ u * (|O / S| + (Eo + |O / S| * El) / (S - El)) + η + (Eo + |O / S| * El) / (S - El) := by
        gcongr
    _ = _ := by ring

/-- The output of a state with `Invariant` over the keys `keys`, at the exponents `cl` and `co`
with the residuals `ρl` and `ρo` and with running maximum `M`: the quotient of its weighted sum by
its normalizer is finite and within `(1 + u) (Eo + |O / S| El) / (S - El) + u |O / S| + η` of
`O / S`, where `S` and `O` are the exact normalizer and weighted sum of the keys against `M`, and
`El = ∑ exp (s - M) (exp (u (M - s) + cl) - 1) + ρl` and
`Eo = ∑ exp (s - M) |v| (exp (u (M - s) + co) - 1) + ρo` their allowances, when `El < S` and
`(|O| + Eo) / (S - El) ≤ maxFinite`. `onlineAverage_error_of_schedule` reads the output of
the online schedule this way. -/
theorem div_error_of_invariant {keys : List (σ × σ)} {state : σ × σ × σ}
    {K cl co ρl ρo M : ℝ} (hinv : Λ.Invariant keys state K cl co ρl ρo)
    (hM : Λ.val state.1 = M) :
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (keys.map fun e => Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + cl) - 1)).sum + ρl
    let Eo := (keys.map fun e => Real.exp (Λ.val e.1 - M) * |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + co) - 1)).sum + ρo
    El < S → (|O| + Eo) / (S - El) ≤ maxFinite →
    Λ.fin (state.2.2 / state.2.1) = true ∧
      |Λ.val (state.2.2 / state.2.1) - O / S| ≤
        (1 + u) * ((Eo + |O / S| * El) / (S - El)) + u * |O / S| + η := by
  intro S O El Eo hden hquot
  obtain ⟨-, hlf, hof, -, -, hle, hoe⟩ := hinv
  rw [hM] at hle hoe
  have hl : |Λ.val state.2.1 - S| ≤ El := by
    unfold TermwiseError weight shift at hle
    simpa [S, El] using hle
  have ho : |Λ.val state.2.2 - O| ≤ Eo := by
    unfold TermwiseError weight shift at hoe
    simpa [O, Eo] using hoe
  exact Λ.div_error hlf hof hl ho hden hquot

/-- Online softmax over any partition of the keys into blocks of at most `B` keys, for every scalar
with the laws `Λ` and with weights rounded by `round` with relative error `uL` and absolute error
`ηL` on `[0, 1]`, is finite and within `(1 + u) (Eo + |O / S| El) / (S - El) + u |O / S| + η` of the
softmax average `O / S`, for any exponent schedules `cl` and `co` that pay each block's step, as in
`foldl_onlineStep_invariant_of_schedule`. `M` is the largest of the starting value and the scores,
and `El` and `Eo` give each key's weight the relative allowance `exp (u * (M - s) + c) - 1`, with
`c` of `cl T` in `El` and `co T` in `Eo` for `T` blocks, plus underflow residuals. It needs finite
inputs, scores bounded by `K` with `2 K ≤ maxFinite`, values bounded by `V`, `El < S` and the range
conditions. `onlineAverage_error` is the schedule of three unit roundoffs per block. Started at a
value at least as large as every score, the fold never rescales and one unit roundoff per block is
enough (`δ = u`, `cl t = u * (B + t + 1)`, `co t = u * (B + t + 2) + uL`). -/
theorem onlineAverage_error_of_schedule (round : σ → σ) {uL ηL : ℝ}
    (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    (start : σ) (blocks : List (List (σ × σ))) {K V M δ : ℝ} {B : ℕ}
    (cl co : ℕ → ℝ) (hδ : u ≤ δ) (hcl : ∀ t, cl t + δ ≤ cl (t + 1))
    (hco : ∀ t, co t + δ ≤ co (t + 1)) (hcl₁ : u * (B + 2) ≤ cl 1)
    (hco₁ : u * (B + 3) + uL ≤ co 1)
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : Λ.fin start = true)
    (hstartK : |Λ.val start| ≤ K) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hkeys : ∀ e ∈ blocks.flatten, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K ∧
      |Λ.val e.2| ≤ V)
    (hM : blocks.flatten.foldl (fun m e => max m (Λ.val e.1)) (Λ.val start) = M)
    (hraise : 3 * u ≤ δ ∨ ∀ e ∈ blocks.flatten, Λ.val e.1 ≤ Λ.val start) :
    let N := blocks.flatten.length
    let T := blocks.length
    let S := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (blocks.flatten.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + cl T) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (cl T) η
    let Eo := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + (co T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (co T) (productResidual u η uL ηL V)
    (N : ℝ) * 1 * Real.exp (cl T) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (cl T) η ≤
      maxFinite →
    (N : ℝ) * V * Real.exp (co T) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (co T) (productResidual u η uL ηL V) ≤
      maxFinite →
    El < S → (|O| + Eo) / (S - El) ≤ maxFinite →
    Λ.fin
        (onlineAverage (fun x => MathFunctions.exp x) id round start
          blocks) =
      true ∧
      |Λ.val
          (onlineAverage (fun x => MathFunctions.exp x) id round start
            blocks) -
        O / S| ≤ (1 + u) * ((Eo + |O / S| * El) / (S - El)) + u * |O / S| + η := by
  intro N T S O El Eo hrangel hrangeo
  have hfold : Λ.val (blocks.foldl (onlineStep (fun x => MathFunctions.exp x) id round)
      (start, 0, 0)).1 = M := by
    rw [foldl_onlineStep_fst, ← hM]
    exact (Λ.foldl_maximum Prod.fst blocks.flatten start hstart (fun e he => (hkeys e he).1)).2
  exact Λ.div_error_of_invariant (Λ.foldl_onlineStep_invariant_of_schedule round huL hηL hround
    (B := B) (N := N) (T := T) cl co hK hV hδ hcl hco hcl₁ hco₁ hrangel hrangeo blocks []
    (start, 0, 0) 0 (by simp [T]) (by simp [N])
    hB (fun e he => ⟨(hkeys e he).1, (hkeys e he).2.1, (hkeys e he).2.2.1⟩)
    (fun e he => (hkeys e (by simpa using he)).2.2.2) hraise
    ⟨hstart, Λ.fin_zero, Λ.fin_zero, hstartK,
      by simp, by simp [TermwiseError, Λ.val_zero], by simp [TermwiseError, Λ.val_zero]⟩) hfold

/-- Online softmax over any partition of the keys into blocks of at most `B` keys, for every scalar
with the laws `Λ` and with weights rounded by `round` with relative error `uL` and absolute error
`ηL` on `[0, 1]`, is finite and within `(1 + u) (Eo + |O / S| El) / (S - El) + u |O / S| + η` of the
softmax average `O / S`. It needs finite inputs, scores bounded by `K` with `2 K ≤ maxFinite`,
values bounded by `V`, `El < S` and the range conditions. `El` and `Eo` give each key's weight the
relative allowance `exp (u * (M - s) + c) - 1`, with `c` of `B + 3 T - 1` units in `El` and `B + 3
T` units plus `uL` in `Eo` for `T` blocks, plus underflow residuals:
`onlineAverage_error_of_schedule` with three unit roundoffs per block. -/
theorem onlineAverage_error (round : σ → σ) {uL ηL : ℝ}
    (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    (start : σ) (blocks : List (List (σ × σ))) {K V : ℝ} {B : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : Λ.fin start = true)
    (hstartK : |Λ.val start| ≤ K) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hkeys : ∀ e ∈ blocks.flatten, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K ∧
      |Λ.val e.2| ≤ V) :
    let N := blocks.flatten.length
    let T := blocks.length
    let M := blocks.flatten.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val start)
    let S := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (blocks.flatten.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (blocks.flatten.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + (u * (B + 3 * T) + uL)) - 1)).sum +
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
    Λ.fin
        (onlineAverage (fun x => MathFunctions.exp x) id round start
          blocks) =
      true ∧
      |Λ.val
          (onlineAverage (fun x => MathFunctions.exp x) id round start
            blocks) -
        O / S| ≤ (1 + u) * ((Eo + |O / S| * El) / (S - El)) + u * |O / S| + η :=
  Λ.onlineAverage_error_of_schedule round huL hηL hround start blocks (δ := 3 * u)
    (fun t => u * (B + 3 * t - 1)) (fun t => u * (B + 3 * t) + uL) (by linarith [Λ.u_pos])
    (fun _ => le_of_eq (by push_cast; ring)) (fun _ => le_of_eq (by push_cast; ring))
    (le_of_eq (by push_cast; ring)) (le_of_eq (by push_cast; ring)) hK hV hstart hstartK hB hkeys
    rfl (.inl le_rfl)

/-- Under the premises of `onlineAverage_error`, the normalizer and the weighted sum of the state
after the blocks are finite: so the online attention output is the replay's quotient
(`Softmax.onlineAttend_eq_replay`). -/
theorem foldl_onlineStep_finite (round : σ → σ) {uL ηL : ℝ}
    (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    (start : σ) (blocks : List (List (σ × σ))) {K V : ℝ} {B : ℕ}
    (hK : 2 * K ≤ maxFinite) (hV : 0 ≤ V) (hstart : Λ.fin start = true)
    (hstartK : |Λ.val start| ≤ K) (hB : ∀ block ∈ blocks, block.length ≤ B)
    (hkeys : ∀ e ∈ blocks.flatten, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K ∧
      |Λ.val e.2| ≤ V) :
    let N := blocks.flatten.length
    let T := blocks.length
    (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + 3 * T) + uL) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T) + uL) (productResidual u η uL ηL V) ≤
      maxFinite →
    Λ.fin (blocks.foldl (onlineStep (fun x => MathFunctions.exp x) id round)
        (start, 0, 0)).2.1 = true ∧
      Λ.fin (blocks.foldl (onlineStep (fun x => MathFunctions.exp x) id round)
        (start, 0, 0)).2.2 = true := by
  intro N T hrangel hrangeo
  obtain ⟨-, hlf, hof, -⟩ := Λ.foldl_onlineStep_invariant round huL hηL hround (B := B)
    (N := N) (T := T) hK hV hrangel hrangeo blocks [] (start, 0, 0) 0 (by simp [T]) (by simp [N])
    hB (fun e he => ⟨(hkeys e he).1, (hkeys e he).2.1, (hkeys e he).2.2.1⟩)
    (fun e he => (hkeys e (by simpa using he)).2.2.2)
    ⟨hstart, Λ.fin_zero, Λ.fin_zero, hstartK,
      by simp, by simp [TermwiseError, Λ.val_zero], by simp [TermwiseError, Λ.val_zero]⟩
  exact ⟨hlf, hof⟩

/-- Online softmax over blocks of `B` keys, started at the first key's score, is finite for every
scalar with the laws `Λ` and within `(1 + u) (V (ao + al + ρl) + ρo) / (1 - al - ρl) + u V + η` of
the softmax average, given `2 K u ≤ 1`, `al + ρl < 1` and the range conditions. Here `T = ⌈N / B⌉`,
`al = (exp cl - 1) + 2 u exp cl log N` with `cl = u * (B + 3 T - 1)`, `ao` is the same expression in
`co = u * (B + 3 T) + uL`, and `ρl` and `ρo` are underflow residuals. -/
theorem onlineAverage_blocks_error (round : σ → σ)
    {uL ηL : ℝ} (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    {B : ℕ} (hB : 0 < B) (first : σ × σ) (rest : List (σ × σ)) {K V : ℝ}
    (hK : 2 * K ≤ maxFinite) (hKu : 2 * K * u ≤ 1) (hV : 0 ≤ V)
    (hkeys : ∀ e ∈ first :: rest, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K ∧
      |Λ.val e.2| ≤ V) :
    let N := (first :: rest).length
    let T := (N + B - 1) / B
    let M := (first :: rest).foldl (fun m e => max m (Λ.val e.1))
      (Λ.val first.1)
    let S := ((first :: rest).map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := ((first :: rest).map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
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
    Λ.fin (onlineAverage (fun x => MathFunctions.exp x)
        id round first.1 (List.toChunks B (first :: rest))) = true ∧
      |Λ.val (onlineAverage
          (fun x => MathFunctions.exp x) id round first.1
          (List.toChunks B (first :: rest))) - O / S| ≤
        (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η := by
  intro N T M S O al ao ρl ρo hrangel hrangeo hsmall hquot
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  have hkeysne : (first :: rest) ≠ [] := List.cons_ne_nil _ _
  have main := Λ.onlineAverage_error round huL hηL hround first.1
    (List.toChunks B (first :: rest)) hK hV (hkeys first (List.mem_cons_self ..)).1
    (hkeys first (List.mem_cons_self ..)).2.2.1 (TorchLean.List.length_le_of_mem_toChunks hB _)
    (by rw [TorchLean.List.flatten_toChunks]; exact hkeys)
  simp only [TorchLean.List.flatten_toChunks, TorchLean.List.length_toChunks hB] at main
  -- the largest score is a key's score
  have hattained : ∃ e ∈ first :: rest, Λ.val e.1 = M := by
    rcases TorchLean.List.foldl_max_eq_init_or_mem (first :: rest)
        (fun e => Λ.val e.1)
        (Λ.val first.1) with h | ⟨e, he, h⟩
    · exact ⟨first, List.mem_cons_self .., h.symm⟩
    · exact ⟨e, he, h.symm⟩
  have hshift : ∀ e ∈ first :: rest, Λ.val e.1 ≤ M ∧
      u * (M - Λ.val e.1) ≤ 1 := by
    intro e he
    have hle := TorchLean.List.le_foldl_max_of_mem (first :: rest)
      (fun e : σ × σ => Λ.val e.1)
      (acc := Λ.val first.1)
      he
    refine ⟨hle, ?_⟩
    have hMK : |M| ≤ K := abs_foldl_max_le _ _ _ (hkeys first (List.mem_cons_self ..)).2.2.1
      (fun e he => (hkeys e he).2.2.1)
    have := (hkeys e he).2.2.1
    have hdiff : M - Λ.val e.1 ≤ 2 * K := by
      have := abs_sub M (Λ.val e.1)
      linarith [le_abs_self (M - Λ.val e.1)]
    nlinarith
  have hT : 0 ≤ (B : ℝ) + 3 * T - 1 := by
    have : (1 : ℝ) ≤ B := by exact_mod_cast hB
    have : (0 : ℝ) ≤ T := by positivity
    linarith
  have hρ (V' C r : ℝ) (hV' : 0 ≤ V') (hr : 0 ≤ r) :
      0 ≤ (T : ℝ) * residualGrowth u η ^ T * blockResidual u η N B V' C r := by
    have := one_le_residualGrowth hu hη
    have : 0 ≤ residualGrowth u η := by linarith
    unfold blockResidual; positivity
  obtain ⟨hden, hquot', hfinal⟩ := budget_closed_form (first :: rest)
    (fun e => Λ.val e.1) (fun e => Λ.val e.2) (under := η)
    (cl := u * (B + 3 * T - 1)) (co := u * (B + 3 * T) + uL) (ρl := ρl) (ρo := ρo)
    (List.cons_ne_nil _ _) hu (mul_nonneg hu hT) (by positivity) (hρ _ _ _ zero_le_one hη)
    (hρ _ _ _ hV (by unfold productResidual; positivity)) hV hattained hshift
    (fun e he => (hkeys e he).2.2.2) hsmall
  obtain ⟨hfinite, hbound⟩ := main hrangel hrangeo hden (hquot'.trans hquot)
  exact ⟨hfinite, hbound.trans hfinal⟩

/-- Summed against a shift `start` equal to the largest score, the blocked two-pass softmax over
blocks of `B` keys satisfies the closed-form bound of `onlineAverage_blocks_error` with
`cl = u * (B + T + 1)` and `co = u * (B + T + 2) + uL`. -/
theorem onlineAverage_blocks_error_of_max (round : σ → σ)
    {uL ηL : ℝ} (huL : 0 ≤ uL) (hηL : 0 ≤ ηL)
    (hround : ∀ x : σ, Λ.fin x = true →
      Λ.val x ∈ Set.Icc 0 1 →
      Λ.fin (round x) = true ∧
        Λ.val (round x) ∈ Set.Icc 0 1 ∧
        |Λ.val (round x) - Λ.val x| ≤
          uL * |Λ.val x| + ηL)
    {B : ℕ} (hB : 0 < B) (first : σ × σ) (rest : List (σ × σ)) {K V : ℝ}
    (hK : 2 * K ≤ maxFinite) (hKu : 2 * K * u ≤ 1) (hV : 0 ≤ V)
    (hkeys : ∀ e ∈ first :: rest, Λ.fin e.1 = true ∧
      Λ.fin e.2 = true ∧ |Λ.val e.1| ≤ K ∧
      |Λ.val e.2| ≤ V)
    (start : σ) (hstart : Λ.fin start = true)
    (hmax : ∀ e ∈ first :: rest, Λ.val e.1 ≤ Λ.val start)
    (hattained : ∃ e ∈ first :: rest, Λ.val e.1 = Λ.val start) :
    let N := (first :: rest).length
    let T := (N + B - 1) / B
    let M := Λ.val start
    let S := ((first :: rest).map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := ((first :: rest).map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let al := (Real.exp (u * (B + T + 1)) - 1) +
      2 * u * Real.exp (u * (B + T + 1)) * Real.log N
    let ao := (Real.exp (u * (B + T + 2) + uL) - 1) +
      2 * u * Real.exp (u * (B + T + 2) + uL) * Real.log N
    let ρl := T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + T + 1)) η
    let ρo := T * residualGrowth u η ^ T *
      blockResidual u η N B V (u * (B + T + 2) + uL) (productResidual u η uL ηL V)
    (N : ℝ) * 1 * Real.exp (u * (B + T + 1)) + ρl ≤ maxFinite →
    (N : ℝ) * V * Real.exp (u * (B + T + 2) + uL) + ρo ≤ maxFinite →
    al + ρl < 1 → (V + V * ao + ρo) / (1 - al - ρl) ≤ maxFinite →
    Λ.fin (onlineAverage (fun x => MathFunctions.exp x)
        id round start (List.toChunks B (first :: rest))) = true ∧
      |Λ.val (onlineAverage
          (fun x => MathFunctions.exp x) id round start
          (List.toChunks B (first :: rest))) - O / S| ≤
        (1 + u) * ((V * (ao + al + ρl) + ρo) / (1 - al - ρl)) + u * V + η := by
  intro N T M S O al ao ρl ρo hrangel hrangeo hsmall hquot
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  have hkeysne : (first :: rest) ≠ [] := List.cons_ne_nil _ _
  have hMK : |M| ≤ K := by
    obtain ⟨e, he, hEq⟩ := hattained
    simp only [M]; rw [← hEq]; exact (hkeys e he).2.2.1
  have main := Λ.onlineAverage_error_of_schedule round huL hηL hround start
    (List.toChunks B (first :: rest)) (M := M) (fun t => u * (B + t + 1))
    (fun t => u * (B + t + 2) + uL) le_rfl (fun _ => le_of_eq (by push_cast; ring))
    (fun _ => le_of_eq (by push_cast; ring)) (le_of_eq (by push_cast; ring))
    (le_of_eq (by push_cast; ring)) hK hV hstart hMK
    (TorchLean.List.length_le_of_mem_toChunks hB _)
    (by rw [TorchLean.List.flatten_toChunks]; exact hkeys)
    (le_antisymm (TorchLean.List.foldl_max_le_of_le _ _ le_rfl
      (by rw [TorchLean.List.flatten_toChunks]; exact hmax))
      (TorchLean.List.le_foldl_max_init _ _ _))
    (.inr (by rw [TorchLean.List.flatten_toChunks]; exact hmax))
  simp only [TorchLean.List.flatten_toChunks, TorchLean.List.length_toChunks hB] at main
  have hshift : ∀ e ∈ first :: rest, Λ.val e.1 ≤ M ∧
      u * (M - Λ.val e.1) ≤ 1 := by
    intro e he
    refine ⟨hmax e he, ?_⟩
    have := (hkeys e he).2.2.1
    have hdiff : M - Λ.val e.1 ≤ 2 * K := by
      have := abs_sub M (Λ.val e.1)
      linarith [le_abs_self (M - Λ.val e.1)]
    nlinarith
  have hT : 0 ≤ (B : ℝ) + T + 1 := by positivity
  have hρ (V' C r : ℝ) (hV' : 0 ≤ V') (hr : 0 ≤ r) :
      0 ≤ (T : ℝ) * residualGrowth u η ^ T * blockResidual u η N B V' C r := by
    have := one_le_residualGrowth hu hη
    have : 0 ≤ residualGrowth u η := by linarith
    unfold blockResidual; positivity
  obtain ⟨hden, hquot', hfinal⟩ := budget_closed_form (first :: rest)
    (fun e => Λ.val e.1) (fun e => Λ.val e.2) (under := η)
    (cl := u * (B + T + 1)) (co := u * (B + T + 2) + uL) (ρl := ρl) (ρo := ρo)
    (List.cons_ne_nil _ _) hu (mul_nonneg hu hT) (by positivity) (hρ _ _ _ zero_le_one hη)
    (hρ _ _ _ hV (by unfold productResidual; positivity)) hV hattained hshift
    (fun e he => (hkeys e he).2.2.2) hsmall
  obtain ⟨hfinite, hbound⟩ := main hrangel hrangeo hden (hquot'.trans hquot)
  exact ⟨hfinite, hbound.trans hfinal⟩

/-- `onlineWeight_error` for the list `keys` of the allowed keys. -/
private theorem onlineWeight_error_of_keys (blocks : Softmax.BlockPartition) {n : Nat}
    (score : Fin n → σ) (allowed : Fin n → Bool) (j : Fin n) (hj : allowed j = true)
    (keys : List (σ × σ))
    (hkeys : Softmax.onlineKeys score (fun _ => 0) allowed = keys)
    {K : ℝ} {B : ℕ} (hK : 2 * K ≤ maxFinite)
    (hscore : ∀ i, allowed i = true →
      Λ.fin (score i) = true ∧ |Λ.val (score i)| ≤ K)
    (hB : ∀ block ∈ List.toChunks blocks.size keys, block.length ≤ B) :
    let N := keys.length
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (score j))
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let W := Real.exp (Λ.val (score j) - M)
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := W * (Real.exp (u * (M - Λ.val (score j)) + u) - 1) + η
    (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite →
    El < S → (W + Eo) / (S - El) ≤ maxFinite →
    Λ.fin (Softmax.onlineWeight blocks score allowed j) = true ∧
      |Λ.val (Softmax.onlineWeight blocks score allowed j) - W / S| ≤
        (1 + u) * ((Eo + W / S * El) / (S - El)) + u * (W / S) + η := by
  -- The key of `j` is in the list, so the list is not empty.
  have hjkey : (score j, (0 : σ)) ∈ keys := by
    rw [← hkeys]
    simp only [Softmax.onlineKeys, List.mem_map, List.mem_filter, List.mem_finRange,
      true_and]
    exact ⟨j, hj, rfl⟩
  obtain ⟨first, rest, rfl⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem hjkey)
  intro N T M S W El Eo hrangel hden hquot
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  have hmem : ∀ e ∈ first :: rest, ∃ i, allowed i = true ∧ e = (score i, 0) := by
    intro e he
    rw [← hkeys] at he
    simp only [Softmax.onlineKeys, List.mem_map, List.mem_filter, List.mem_finRange,
      true_and] at he
    obtain ⟨i, hi, rfl⟩ := he
    exact ⟨i, hi, rfl⟩
  have hflat := TorchLean.List.flatten_toChunks blocks.size (first :: rest)
  have hkeyfacts : ∀ e ∈ (List.toChunks blocks.size (first :: rest)).flatten,
      Λ.fin e.1 = true ∧ Λ.fin e.2 = true ∧
        |Λ.val e.1| ≤ K := by
    intro e he
    rw [hflat] at he
    obtain ⟨i, hi, rfl⟩ := hmem e he
    exact ⟨(hscore i hi).1, Λ.fin_zero, (hscore i hi).2⟩
  have hfirst := hkeyfacts first (by rw [hflat]; exact List.mem_cons_self ..)
  -- Run the online fold with zero values; its normalizer is within `El` of `S`. The keys carry
  -- the value 0, so the range premise of the output sum holds.
  have hrangeo : (N : ℝ) * 0 * Real.exp (u * (B + 3 * T) + 0) +
      T * residualGrowth u η ^ T *
        blockResidual u η N B 0 (u * (B + 3 * T) + 0) (productResidual u η 0 0 0) ≤
      maxFinite := by
    refine le_trans ?_ hrangel
    have h1 := blockResidual_zero_le (N := N) (B := B) (C := u * (B + 3 * T) + 0)
      (C' := u * (B + 3 * T - 1)) hu hη
    have h2 : 0 ≤ (T : ℝ) * residualGrowth u η ^ T := by
      have := one_le_residualGrowth hu hη; positivity
    have h3 : 0 ≤ (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h1 h2]
  have hinv := Λ.foldl_onlineStep_invariant id (uL := 0) (ηL := 0) le_rfl le_rfl
    (fun x hx h01 => ⟨hx, h01, by simp⟩) (B := B) (N := N) (T := T) (V := 0) hK le_rfl hrangel
    hrangeo (List.toChunks blocks.size (first :: rest)) [] (first.1, 0, 0) 0
    (by simp [T]) (by simp [N, hflat]) hB hkeyfacts
    (fun e he => by
      rw [List.nil_append, hflat] at he
      obtain ⟨i, -, rfl⟩ := hmem e he
      simp [Λ.val_zero])
    ⟨hfirst.1, Λ.fin_zero, Λ.fin_zero, hfirst.2.2,
      by simp, by simp [TermwiseError, Λ.val_zero], by simp [TermwiseError, Λ.val_zero]⟩
  obtain ⟨hmf, hlf, -, hMK, hle, hlerr, -⟩ := hinv
  set final := (List.toChunks blocks.size (first :: rest)).foldl
    (onlineStep (fun x => MathFunctions.exp x) id id) (first.1, 0, 0)
    with hfinal
  -- The fold's maximum is `M`, whichever key the fold of `max` starts from.
  have hM : Λ.val final.1 = M := by
    rw [foldl_onlineStep_fst, hflat]
    rw [(Λ.foldl_maximum Prod.fst (first :: rest) first.1 hfirst.1
      (fun e he => (hkeyfacts e (by rw [hflat]; exact he)).1)).2]
    exact foldl_max_start_eq (a := first) (b := (score j, 0)) (first :: rest)
      (fun e => Λ.val e.1) (List.mem_cons_self ..) hjkey
  rw [hM] at hlerr
  simp only [List.nil_append, hflat] at hlerr
  have hl : |Λ.val final.2.1 - S| ≤ El := by
    unfold TermwiseError weight shift at hlerr
    simpa [S, El, M] using hlerr
  have hjmem := hjkey
  have hsj := hscore j hj
  have hjle : Λ.val (score j) ≤ Λ.val final.1 :=
    hle (score j, 0) (by rw [List.nil_append, hflat]; exact hjmem)
  have hrange : |Λ.val (score j) - Λ.val final.1| ≤
      maxFinite := by
    obtain ⟨h1, h2⟩ := abs_le.mp hsj.2
    obtain ⟨h3, h4⟩ := abs_le.mp hMK
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  -- The key's rounded Λ.shift and exponential are within `Eo` of `W`; divide with rounding.
  obtain ⟨hof, -, hoerr⟩ := Λ.exp_sub_error hsj.1 hmf hjle hrange
  rw [hM] at hoerr
  have hW : 0 < W := Real.exp_pos _
  have hS : 0 < S := by
    simp only [S, List.map_cons, List.sum_cons]
    exact add_pos_of_pos_of_nonneg (Real.exp_pos _)
      (List.sum_nonneg fun x hx => by
        obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
        exact (Real.exp_pos _).le)
  have hdiv := Λ.div_error hlf hof hl hoerr hden (by rwa [abs_of_pos hW])
  rw [abs_of_pos (div_pos hW hS)] at hdiv
  rw [onlineWeight_eq blocks score allowed j hj first rest hkeys (by
      rw [Softmax.onlineStart_of_isInf_eq_false first rest (Λ.isInf_of_fin hfirst.1)]
      exact Λ.context_fin hlf),
    Softmax.onlineStart_of_isInf_eq_false first rest (Λ.isInf_of_fin hfirst.1)]
  exact hdiv

/-- For every scalar with the laws `Λ`, the online softmax weight of an allowed key `j` is finite
and within `(1 + u) (Eo + w El) / (S - El) + u w + η` of its softmax weight `w = exp (s_j - M) / S`
among the allowed keys (`onlineWeight_reference_eq`). The bound holds for every block size whose
blocks of the allowed keys have at most `B` keys, and size `0` makes one block of all of them. Here
`M` is the largest allowed score, `S` the sum of the shifted exponentials of the allowed keys, `El`
the normalizer's allowance of `onlineAverage_error` and `Eo` the allowance of the key's own rounded
shift and exponential. It needs finite allowed scores bounded by `K` with `2 K ≤ maxFinite`, the
normalizer's range condition, `El < S` and a range condition on the quotient. -/
theorem onlineWeight_error (blocks : Softmax.BlockPartition)
    {n : Nat} (score : Fin n → σ) (allowed : Fin n → Bool) (j : Fin n) (hj : allowed j = true)
    {K : ℝ} {B : ℕ} (hK : 2 * K ≤ maxFinite)
    (hscore : ∀ i, allowed i = true →
      Λ.fin (score i) = true ∧ |Λ.val (score i)| ≤ K)
    (hB : ∀ block ∈ List.toChunks blocks.size
      (Softmax.onlineKeys score (fun _ => 0) allowed), block.length ≤ B) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (score j))
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let W := Real.exp (Λ.val (score j) - M)
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := W * (Real.exp (u * (M - Λ.val (score j)) + u) - 1) + η
    (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite →
    El < S → (W + Eo) / (S - El) ≤ maxFinite →
    Λ.fin (Softmax.onlineWeight blocks score allowed j) = true ∧
      |Λ.val (Softmax.onlineWeight blocks score allowed j) - W / S| ≤
        (1 + u) * ((Eo + W / S * El) / (S - El)) + u * (W / S) + η :=
  onlineWeight_error_of_keys Λ blocks score allowed j hj _ rfl hK hscore hB

/-- The reference of `onlineWeight_error` is the softmax weight of the key among the allowed keys:
the shift by the running maximum cancels. -/
theorem onlineWeight_reference_eq {n : Nat} (score : Fin n → σ) (allowed : Fin n → Bool)
    (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (score j))
    Real.exp (Λ.val (score j) - M) /
        (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum =
      Real.exp (Λ.val (score j)) /
        ∑ i, if allowed i then Real.exp (Λ.val (score i)) else 0 := by
  intro keys M
  have hshift (x : ℝ) : Real.exp (x - M) = Real.exp x * Real.exp (-M) := by
    rw [← Real.exp_add]; ring_nf
  simp only [keys, Softmax.onlineKeys, List.map_map, Fin.sum_univ_def, List.sum_map_ite,
    Bool.decide_eq_true, List.sum_map_zero, add_zero, Function.comp_def, hshift,
    List.sum_map_mul_right]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

end ErrorLaws

end General

end TorchLean.Softmax.Online
