/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Nat.Bitwise
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Systems of affine and ReLU unknowns, and their backward bound

A `System` describes real unknowns `X 0, X 1, …` in order. Each has a box of integer endpoints and
at most one equation on earlier unknowns: an affine row with an interval for its constant, or the
ReLU of one of them (`System.Sat`). A network over a region of inputs is such a system, with its
inputs, intermediate entries and outputs as unknowns, so one bound serves them all.

`System.sweep` bounds a linear combination of the unknowns from below, by the backward pass of
CROWN. It holds one coefficient per unknown and visits the unknowns from the last to the first. An
affine row passes its coefficient to the unknowns of the row, a ReLU to its argument, and an unknown
with neither meets its coefficient with its box. Where the argument of a ReLU has both signs in its
box, a positive coefficient takes a line of slope between 0 and 1 below ReLU, which the caller
chooses, and a negative one a chord above it.

The arithmetic is exact. Coefficients are naturals, one for the positive and one for the negative
part of each unknown, and the constant is an integer. Weights are integers over `2 ^ weightBits`.
A coefficient is cut to an integer before it multiplies a row, and the part cut off meets the
unknown's own box, so no rounding is left out. `System.sweep_le` proves the bound at every real
solution of the system, for every choice of slopes.

The bound is that of CROWN (Zhang et al. 2018, arXiv:1811.00866, Sec. 3.2) with the free lower
slopes of α-CROWN (Xu et al. 2021, arXiv:2011.13824).
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

/-- `m * l` for naturals. Lean's compiled product of two small naturals divides to detect overflow,
so two factors whose product fits a word are multiplied as words. -/
@[inline] def wordMul (m l : Nat) : Nat :=
  if m < 4294967296 ∧ l < 2147483648 then (m.toUInt64 * l.toUInt64).toNat else m * l

/-- `wordMul` is the product. -/
@[simp] theorem wordMul_eq (m l : Nat) : wordMul m l = m * l := by
  unfold wordMul
  split
  · next h =>
    have h' : m * l < 4294967296 * 2147483648 := Nat.mul_lt_mul'' h.1 h.2
    rw [UInt64.toNat_mul, Nat.toUInt64_eq, Nat.toUInt64_eq, UInt64.toNat_ofNat',
      UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : m < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : l < 2 ^ 64), Nat.mod_eq_of_lt (by omega)]
  · rfl

/-- Unknowns in order, each with a box and at most one equation on earlier ones. -/
structure System where
  /-- The lower end of each unknown's box. -/
  lo : Array Int := #[]
  /-- The upper end of each unknown's box. -/
  hi : Array Int := #[]
  /-- The equation of each unknown: `0` for none, `1` for an affine row, and `j + 2` for the ReLU of
  unknown `j`. -/
  kind : Array Nat := #[]
  /-- The entries of the row of unknown `k` are those from `start[k]` to `start[k + 1]`. -/
  start : Array Nat := #[0]
  /-- The unknown and sign of each entry: `2 j` for `+` at unknown `j`, `2 j + 1` for `-`. -/
  key : Array Nat := #[]
  /-- The magnitude of each entry's weight, times `2 ^ weightBits`. -/
  mag : Array Nat := #[]
  /-- The lower end of each row's constant. -/
  constLo : Array Int := #[]
  /-- The upper end of each row's constant. -/
  constHi : Array Int := #[]
  /-- The binary scale of the weights. -/
  weightBits : Nat := 30

namespace System

/-- The number of unknowns. -/
def size (S : System) : Nat := S.kind.size

/-- The value of a key at `X`: `X j` at `2 j` and `-X j` at `2 j + 1`. -/
def signed (X : Nat → ℝ) (a : Nat) : ℝ := if a % 2 = 0 then X (a / 2) else -X (a / 2)

/-- The sum of the entries from `i` to `stop` at `X`, times `2 ^ weightBits`. -/
def entrySum (key mag : Array Nat) (X : Nat → ℝ) (i stop : Nat) : ℝ :=
  ∑ e ∈ Finset.Ico i stop, (mag.getD e 0 : ℝ) * signed X (key.getD e 0)

/-- The row of unknown `k` at `X`, times `2 ^ weightBits`. -/
def row (S : System) (X : Nat → ℝ) (k : Nat) : ℝ :=
  entrySum S.key S.mag X (S.start.getD k 0) (S.start.getD (k + 1) 0)

/-- The equation of unknown `k` at `X`: none, the affine row up to its constant's interval, or a
ReLU. -/
def Equation (S : System) (X : Nat → ℝ) (k : Nat) : Prop :=
  match S.kind.getD k 0 with
  | 0 => True
  | 1 => S.row X k + 2 ^ S.weightBits * S.constLo.getD k 0 ≤ 2 ^ S.weightBits * X k ∧
      2 ^ S.weightBits * X k ≤ S.row X k + 2 ^ S.weightBits * S.constHi.getD k 0
  | j + 2 => X k = max (X j) 0

/-- The equation of unknown `k` names only earlier unknowns. -/
def Ordered (S : System) (k : Nat) : Prop :=
  match S.kind.getD k 0 with
  | 0 => True
  | 1 => ∀ e, S.start.getD k 0 ≤ e → e < S.start.getD (k + 1) 0 → S.key.getD e 0 / 2 < k
  | j + 2 => j < k

/-- The unknown `k` lies in its box at `X`. -/
def InBox (S : System) (X : Nat → ℝ) (k : Nat) : Prop :=
  (S.lo.getD k 0 : ℝ) ≤ X k ∧ X k ≤ (S.hi.getD k 0 : ℝ)

/-- `X` solves the system: every unknown lies in its box and satisfies its equation, which names
only earlier unknowns. -/
structure Sat (S : System) (X : Nat → ℝ) : Prop where
  /-- Equations name earlier unknowns. -/
  ordered : ∀ k < S.size, S.Ordered k
  /-- Every unknown lies in its box. -/
  inBox : ∀ k < S.size, S.InBox X k
  /-- Every unknown satisfies its equation. -/
  equation : ∀ k < S.size, S.Equation X k

/-- Add `l` times the entries from `i` to `stop`, with their signs flipped when `flip` is `1`, to
the coefficients `acc`. -/
def addRow (key mag : Array Nat) (l flip stop i : Nat) (acc : Array Nat) : Array Nat :=
  if i < stop then
    addRow key mag l flip stop (i + 1)
      (acc.modify (key.getD i 0 ^^^ flip) (· + wordMul (mag.getD i 0) l))
  else acc
termination_by stop - i

/-- The state after unknown `k` passes on the coefficient `l`, negative when `flip` is `1`. A cut
coefficient goes to an affine row, and what is cut off meets the box. A ReLU passes the coefficient
to an argument that is nonnegative in its box, and nothing to one that is nonpositive. Otherwise a
positive coefficient passes the share `slope k / 256` of itself, and a negative one the share of the
chord, with the constant that keeps the line above ReLU at both ends of the box. An unknown without
an equation meets its coefficient with its box. -/
@[inline] def pass (S : System) (slope : Nat → Nat) (k flip l : Nat) (acc : Array Nat) (c : Int) :
    Array Nat × Int :=
  match S.kind.getD k 0 with
  | 0 => (acc, if flip = 0 then c + l * S.lo.getD k 0 else c - l * S.hi.getD k 0)
  | 1 =>
      let q := l >>> S.weightBits
      let r := l - q <<< S.weightBits
      let c := if r = 0 then c else
        if flip = 0 then c + r * S.lo.getD k 0 else c - r * S.hi.getD k 0
      let c := if flip = 0 then c + (q <<< S.weightBits : Nat) * S.constLo.getD k 0
        else c - (q <<< S.weightBits : Nat) * S.constHi.getD k 0
      (addRow S.key S.mag q flip (S.start.getD (k + 1) 0) (S.start.getD k 0) acc, c)
  | j + 2 =>
      let lo := S.lo.getD j 0
      let hi := S.hi.getD j 0
      if 0 ≤ lo then (acc.modify (2 * j + flip) (· + l), c)
      else if hi ≤ 0 then (acc, c)
      else if flip = 0 then (acc.modify (2 * j) (· + min l (l * slope k / 256)), c)
      else
        let share := min l (l * hi.toNat / (hi - lo).toNat)
        (acc.modify (2 * j + 1) (· + share), c + min (share * lo) ((share - l : Int) * hi))

/-- The backward sweep over the unknowns below its first argument, from the coefficients `acc` (at
`2 j` the positive and at `2 j + 1` the negative part of unknown `j`) and the constant `c`. -/
def sweep (S : System) (slope : Nat → Nat) : Nat → Array Nat → Int → Int
  | 0, _, c => c
  | k + 1, acc, c =>
      let p := acc.getD (2 * k) 0
      let m := acc.getD (2 * k + 1) 0
      if p = m then sweep S slope k acc c
      else
        let (acc, c) := if m < p then S.pass slope k 0 (p - m) acc c
          else S.pass slope k 1 (m - p) acc c
        sweep S slope k acc c

/-! ## The coefficients at a solution -/

/-- The first `m` coefficients of `acc` at `X`. -/
def partialSum (acc : Array Nat) (X : Nat → ℝ) (m : Nat) : ℝ :=
  ∑ a ∈ Finset.range m, (acc.getD a 0 : ℝ) * signed X a

theorem signed_two_mul (X : Nat → ℝ) (k : Nat) : signed X (2 * k) = X k := by
  simp [signed]

theorem signed_two_mul_add_one (X : Nat → ℝ) (k : Nat) : signed X (2 * k + 1) = -X k := by
  have h1 : (2 * k + 1) % 2 = 1 := by omega
  have h2 : (2 * k + 1) / 2 = k := by omega
  simp [signed, h1, h2]

/-- Flipping the last bit of a key negates its value. -/
theorem signed_xor_one (X : Nat → ℝ) (a : Nat) : signed X (a ^^^ 1) = -signed X a := by
  have hdiv : (a ^^^ 1) / 2 = a / 2 := by
    rw [Nat.xor_div_two]; simp
  have hmod : (a ^^^ 1) % 2 = (a + 1) % 2 := Nat.xor_mod_two_eq
  unfold signed
  rw [hdiv, hmod]
  rcases Nat.mod_two_eq_zero_or_one a with h | h
  · simp [h, show (a + 1) % 2 = 1 by omega]
  · simp [h, show (a + 1) % 2 = 0 by omega]

/-- The sums over the coefficients below `2 (k + 1)` split off those of unknown `k`. -/
theorem partialSum_succ (acc : Array Nat) (X : Nat → ℝ) (k : Nat) :
    partialSum acc X (2 * (k + 1)) = partialSum acc X (2 * k) +
      ((acc.getD (2 * k) 0 : ℝ) - acc.getD (2 * k + 1) 0) * X k := by
  unfold partialSum
  rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, Finset.sum_range_succ, Finset.sum_range_succ,
    signed_two_mul, signed_two_mul_add_one]
  ring

theorem getD_modify (acc : Array Nat) (i a v : Nat) (hi : i < acc.size) :
    (acc.modify i (· + v)).getD a 0 = acc.getD a 0 + if a = i then v else 0 := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify]
  by_cases h : i = a
  · subst h
    simp [hi]
  · simp [h, Ne.symm h]

/-- Adding `v` at key `i` below `m` adds `v` times the key's value. -/
theorem partialSum_modify (acc : Array Nat) (X : Nat → ℝ) {m i : Nat} (v : Nat) (him : i < m)
    (hi : i < acc.size) :
    partialSum (acc.modify i (· + v)) X m = partialSum acc X m + v * signed X i := by
  unfold partialSum
  simp only [getD_modify acc i _ v hi, Nat.cast_add, add_mul, Finset.sum_add_distrib]
  congr 1
  rw [Finset.sum_eq_single i]
  · simp
  · intro b _ hb
    simp [hb]
  · intro h
    exact absurd (Finset.mem_range.2 him) h

@[simp] theorem size_addRow (key mag : Array Nat) (l flip stop i : Nat) (acc : Array Nat) :
    (addRow key mag l flip stop i acc).size = acc.size := by
  fun_induction addRow with
  | case1 => simp_all
  | case2 => rfl

/-- `addRow` adds `±l` times the entries, when they name unknowns below `k`. -/
theorem partialSum_addRow (key mag : Array Nat) (X : Nat → ℝ) (l flip stop k : Nat)
    (hflip : flip = 0 ∨ flip = 1) (i : Nat) (acc : Array Nat) (hacc : 2 * k ≤ acc.size)
    (hkey : ∀ e, i ≤ e → e < stop → key.getD e 0 / 2 < k) :
    partialSum (addRow key mag l flip stop i acc) X (2 * k) =
      partialSum acc X (2 * k) +
        (if flip = 0 then (l : ℝ) else -l) * entrySum key mag X i stop := by
  fun_induction addRow with
  | case1 i acc h ih =>
    have hk := hkey i le_rfl h
    have hlt : key.getD i 0 ^^^ flip < 2 * k := by
      have : (key.getD i 0 ^^^ flip) / 2 = key.getD i 0 / 2 := by
        rcases hflip with rfl | rfl
        · simp
        · rw [Nat.xor_div_two]; simp
      omega
    rw [ih (by simpa using hacc) fun e he => hkey e (by omega),
      partialSum_modify acc X _ hlt (by omega)]
    have hsplit : entrySum key mag X i stop =
        (mag.getD i 0 : ℝ) * signed X (key.getD i 0) + entrySum key mag X (i + 1) stop := by
      unfold entrySum
      rw [Finset.sum_eq_sum_Ico_succ_bot h]
    rw [hsplit, wordMul_eq]
    rcases hflip with rfl | rfl
    · simp only [Nat.xor_zero, ite_true, Nat.cast_mul]
      ring
    · simp only [signed_xor_one, one_ne_zero, ite_false, Nat.cast_mul]
      ring
  | case2 i acc h =>
    simp [entrySum, Finset.Ico_eq_empty_of_le (not_lt.1 h)]

/-! ## Soundness of the sweep -/

/-- The chord above ReLU: `share · x + min (…) ≤ -l · relu x` at every point of the box, with the
share negated, whatever the share is. -/
theorem chord_le {l share lo hi x : ℝ} (h0 : 0 ≤ share) (hs : share ≤ l) (hlo : lo ≤ x)
    (hhi : x ≤ hi) :
    share * -x + min (share * lo) ((share - l) * hi) ≤ -l * max x 0 := by
  rcases le_total x 0 with h | h
  · rw [max_eq_right h]
    have : share * lo ≤ share * x := mul_le_mul_of_nonneg_left hlo h0
    have := min_le_left (share * lo) ((share - l) * hi)
    linarith
  · rw [max_eq_left h]
    have : (share - l) * hi ≤ (share - l) * x :=
      mul_le_mul_of_nonpos_left hhi (by linarith)
    have := min_le_right (share * lo) ((share - l) * hi)
    linarith

/-- Passing on the coefficient of unknown `k` keeps the number of coefficients and gives a lower
bound of what it replaces. -/
theorem pass_le {S : System} {X : Nat → ℝ} (h : S.Sat X) (slope : Nat → Nat) {k : Nat}
    (hk : k < S.size) {flip : Nat} (hflip : flip = 0 ∨ flip = 1) (l : Nat) (acc : Array Nat)
    (c : Int) (hacc : 2 * k ≤ acc.size) :
    (S.pass slope k flip l acc c).1.size = acc.size ∧
      ((S.pass slope k flip l acc c).2 : ℝ) +
          partialSum (S.pass slope k flip l acc c).1 X (2 * k) ≤
        c + partialSum acc X (2 * k) + (if flip = 0 then (l : ℝ) else -l) * X k := by
  obtain ⟨hlo, hhi⟩ := h.inBox k hk
  have he := h.equation k hk
  have ho := h.ordered k hk
  unfold Equation at he
  unfold Ordered at ho
  unfold pass
  have hl0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  split
  · refine ⟨rfl, ?_⟩
    rcases hflip with rfl | rfl
    · have := mul_le_mul_of_nonneg_left hlo hl0
      push_cast [ite_true]
      linarith
    · have := mul_le_mul_of_nonneg_left hhi hl0
      simp only [one_ne_zero, ite_false]
      push_cast
      linarith
  · next hkind =>
    rw [hkind] at he ho
    simp only at he ho
    refine ⟨by simp, ?_⟩
    simp only
    rw [partialSum_addRow S.key S.mag X _ flip _ k hflip _ acc hacc ho]
    set q := l >>> S.weightBits with hq
    have hqr : q <<< S.weightBits ≤ l := by
      rw [hq, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
      exact Nat.div_mul_le_self _ _
    have hW : ((q <<< S.weightBits : Nat) : ℝ) = q * 2 ^ S.weightBits := by
      rw [Nat.shiftLeft_eq]; push_cast; ring
    have hr : ((l - q <<< S.weightBits : Nat) : ℝ) = l - q * 2 ^ S.weightBits := by
      rw [Nat.cast_sub hqr, hW]
    have hr0 : (0 : ℝ) ≤ l - q * 2 ^ S.weightBits := hr ▸ Nat.cast_nonneg _
    have hq0 : (0 : ℝ) ≤ q := Nat.cast_nonneg q
    obtain ⟨he1, he2⟩ := he
    change S.row X k + _ ≤ _ at he1
    change _ ≤ S.row X k + _ at he2
    change _ + (partialSum acc X (2 * k) + _ * S.row X k) ≤ _
    rcases hflip with rfl | rfl
    · have h1 := mul_le_mul_of_nonneg_left he1 hq0
      have h2 := mul_le_mul_of_nonneg_left hlo hr0
      simp only [ite_true]
      split
      · next h0 =>
        have h0' : (l : ℝ) - q * 2 ^ S.weightBits = 0 := by rw [← hr, h0]; simp
        have h3 : (l : ℝ) * X k = q * 2 ^ S.weightBits * X k := by rw [sub_eq_zero.1 h0']
        rw [Int.cast_add, Int.cast_mul, Int.cast_natCast, hW]
        linarith
      · rw [Int.cast_add, Int.cast_add, Int.cast_mul, Int.cast_mul, Int.cast_natCast,
          Int.cast_natCast, hW, hr]
        linarith
    · have h1 := mul_le_mul_of_nonneg_left he2 hq0
      have h2 := mul_le_mul_of_nonneg_left hhi hr0
      simp only [one_ne_zero, ite_false]
      split
      · next h0 =>
        have h0' : (l : ℝ) - q * 2 ^ S.weightBits = 0 := by rw [← hr, h0]; simp
        have h3 : (l : ℝ) * X k = q * 2 ^ S.weightBits * X k := by rw [sub_eq_zero.1 h0']
        rw [Int.cast_sub, Int.cast_mul, Int.cast_natCast, hW]
        linarith
      · rw [Int.cast_sub, Int.cast_sub, Int.cast_mul, Int.cast_mul, Int.cast_natCast,
          Int.cast_natCast, hW, hr]
        linarith
  · next j hkind =>
    rw [hkind] at he ho
    simp only at he ho
    obtain ⟨hjlo, hjhi⟩ := h.inBox j (ho.trans hk)
    rw [he]
    have hsize : ∀ i v, (acc.modify i (· + v)).size = acc.size := fun i v => by simp
    simp only
    split
    · next h0 =>
      refine ⟨hsize _ _, ?_⟩
      have h0' : (0 : ℝ) ≤ X j := le_trans (by exact_mod_cast h0) hjlo
      rw [partialSum_modify acc X l (by rcases hflip with rfl | rfl <;> omega)
        (by rcases hflip with rfl | rfl <;> omega), max_eq_left h0']
      rcases hflip with rfl | rfl
      · rw [Nat.add_zero, signed_two_mul]; simp; linarith
      · rw [signed_two_mul_add_one]; simp; linarith
    · next h0 =>
      split
      · next h1 =>
        refine ⟨rfl, ?_⟩
        have h1' : X j ≤ 0 := hjhi.trans (by exact_mod_cast h1)
        rw [max_eq_right h1']
        simp
      · next h1 =>
        rcases hflip with rfl | rfl
        · refine ⟨hsize _ _, ?_⟩
          simp only [ite_true]
          rw [partialSum_modify acc X _ (by omega) (by omega), signed_two_mul]
          have hle : ((min l (l * slope k / 256) : Nat) : ℝ) ≤ l :=
            Nat.cast_le.2 (min_le_left _ _)
          have h2 : ((min l (l * slope k / 256) : Nat) : ℝ) * X j ≤ l * max (X j) 0 :=
            (mul_le_mul_of_nonneg_left (le_max_left _ _) (Nat.cast_nonneg _)).trans
              (mul_le_mul_of_nonneg_right hle (le_max_right _ _))
          linarith
        · refine ⟨hsize _ _, ?_⟩
          simp only [one_ne_zero, ite_false]
          rw [partialSum_modify acc X _ (by omega) (by omega), signed_two_mul_add_one]
          set share := min l (l * (S.hi.getD j 0).toNat /
            (S.hi.getD j 0 - S.lo.getD j 0).toNat) with hshare
          have hle : (share : ℝ) ≤ l := Nat.cast_le.2 (min_le_left _ _)
          have := chord_le (Nat.cast_nonneg share) hle hjlo hjhi
          push_cast
          linarith

/-- The sweep bounds from below the constant plus the coefficients at every solution. -/
theorem sweep_le {S : System} {X : Nat → ℝ} (h : S.Sat X) (slope : Nat → Nat) :
    ∀ (k : Nat), k ≤ S.size → ∀ (acc : Array Nat) (c : Int), 2 * k ≤ acc.size →
      (S.sweep slope k acc c : ℝ) ≤ c + partialSum acc X (2 * k)
  | 0, _, acc, c, _ => by simp [sweep, partialSum]
  | k + 1, hk, acc, c, hacc => by
      rw [partialSum_succ]
      unfold sweep
      simp only
      split
      · next heq =>
        rw [heq, sub_self, zero_mul, add_zero]
        exact sweep_le h slope k (by omega) acc c (by omega)
      · next hne =>
        by_cases hlt : acc.getD (2 * k + 1) 0 < acc.getD (2 * k) 0
        · simp only [hlt, ite_true]
          obtain ⟨hs, hp⟩ := pass_le h slope (by omega : k < S.size) (Or.inl rfl)
            (acc.getD (2 * k) 0 - acc.getD (2 * k + 1) 0) acc c (by omega)
          refine (sweep_le h slope k (by omega) _ _ (by omega)).trans (hp.trans ?_)
          rw [Nat.cast_sub hlt.le]
          simp only [ite_true]
          linarith
        · simp only [hlt, ite_false]
          obtain ⟨hs, hp⟩ := pass_le h slope (by omega : k < S.size) (Or.inr rfl)
            (acc.getD (2 * k + 1) 0 - acc.getD (2 * k) 0) acc c (by omega)
          refine (sweep_le h slope k (by omega) _ _ (by omega)).trans (hp.trans ?_)
          rw [Nat.cast_sub (not_lt.1 hlt)]
          simp only [one_ne_zero, ite_false]
          linarith

end System

end TorchLean.Certificate.Branch
