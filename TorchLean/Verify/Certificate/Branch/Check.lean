/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.System
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.FieldSimp

/-!
# Checking the leaves of a branch-and-bound proof

A complete verifier splits a region into leaves and bounds the property on each. Every split is a
`Cut`, a bound on one unknown of the system: a split of an input at a value, or the phase of a ReLU,
which is a cut of its argument at zero. A `Leaf` is a list of cuts with the slopes and multipliers
that its bounds take.

The checker trusts none of the verifier's numbers. `covers` splits the region along the leaves' own
cuts until each part lies in one leaf, so the leaves cover the region (`covers_sound`).
`System.forward` recomputes the box of every unknown in order, by interval arithmetic on its
equation and by a backward sweep at the unknowns that ReLUs read. `System.leafMargins` then bounds
each goal over the leaf. `System.margins` puts them together, and `System.margins_sound` proves that
the margins it returns are positive and hold at every real solution of the system.

A multiplier `w` of a cut `b ≤ X j` adds `w * (b - X j)`, which is not positive on the leaf, to the
bounded combination, as β-CROWN does (Wang et al. 2021, arXiv:2103.06624, Sec. 3.1).
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

/-- `xs.map f`, with `parallel` one task per entry. A task waits for no other task here: the caller
of a function that runs in a task passes `false`. -/
def mapTasks {α β : Type} (parallel : Bool) (f : α → β) (xs : Array α) : Array β :=
  if parallel then (xs.map fun x => Task.spawn fun _ => f x).map Task.get else xs.map f

/-- `mapTasks` is `map`. -/
@[simp] theorem mapTasks_eq {α β : Type} (parallel : Bool) (f : α → β) (xs : Array α) :
    mapTasks parallel f xs = xs.map f := by
  unfold mapTasks
  split
  · simp only [Array.map_map]
    rfl
  · rfl

/-- A bound on one unknown: `X unknown ≤ bound` for an upper cut and `bound ≤ X unknown` for a lower
one. -/
structure Cut where
  /-- The unknown. -/
  unknown : Nat
  /-- Whether the bound is above the unknown. -/
  upper : Bool
  /-- The bound. -/
  bound : Int
  deriving Repr, DecidableEq, Inhabited

namespace Cut

/-- `X` satisfies the cut. -/
def Holds (c : Cut) (X : Nat → ℝ) : Prop :=
  if c.upper then X c.unknown ≤ c.bound else (c.bound : ℝ) ≤ X c.unknown

/-- Every point of `c` satisfies `d`. -/
def implies (c d : Cut) : Bool :=
  c.unknown == d.unknown && c.upper == d.upper &&
    (if c.upper then decide (c.bound ≤ d.bound) else decide (d.bound ≤ c.bound))

/-- The cuts `c` and `d` meet at most at their common bound. -/
def excludes (c d : Cut) : Bool :=
  c.unknown == d.unknown && c.upper != d.upper &&
    (if c.upper then decide (c.bound ≤ d.bound) else decide (d.bound ≤ c.bound))

/-- The cut on the other side of the same bound. -/
def flip (c : Cut) : Cut := { c with upper := !c.upper }

theorem implies_sound {c d : Cut} (h : c.implies d = true) {X : Nat → ℝ} (hc : c.Holds X) :
    d.Holds X := by
  obtain ⟨k, u, b⟩ := c
  obtain ⟨k', u', b'⟩ := d
  simp only [implies, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨rfl, rfl⟩, h⟩ := h
  cases u <;>
    simp only [Holds, ite_true, Bool.false_eq_true, ite_false, decide_eq_true_eq] at h hc ⊢
  · exact le_trans (by exact_mod_cast h) hc
  · exact hc.trans (by exact_mod_cast h)

theorem holds_or_flip (c : Cut) (X : Nat → ℝ) : c.Holds X ∨ c.flip.Holds X := by
  obtain ⟨k, u, b⟩ := c
  cases u <;> simp only [Holds, flip, Bool.not_true, Bool.not_false, ite_true, Bool.false_eq_true,
    ite_false]
  · exact le_total _ _
  · exact le_total _ _

/-- The value that a multiplier of the cut scales: the bound minus the unknown at a lower cut, the
unknown minus the bound at an upper one. -/
theorem excess_nonpos {c : Cut} {X : Nat → ℝ} (h : c.Holds X) :
    System.signed X (2 * c.unknown + if c.upper then 0 else 1) +
      (if c.upper then -c.bound else c.bound : Int) ≤ 0 := by
  obtain ⟨k, u, b⟩ := c
  cases u
  · simp only [Holds, Bool.false_eq_true, ite_false] at h ⊢
    rw [System.signed_two_mul_add_one]
    linarith
  · simp only [Holds, ite_true, Nat.add_zero] at h ⊢
    rw [System.signed_two_mul]
    push_cast
    linarith

end Cut

/-! ## The cover -/

/-- The leaves that meet the cut `c`, each without the cuts that `c` implies. -/
def restrict (c : Cut) (leaves : List (List Cut)) : List (List Cut) :=
  leaves.filterMap fun leaf =>
    if leaf.any c.excludes then none else some (leaf.filter fun d => !c.implies d)

/-- How many leaves the cut `c` leaves on both of its sides. -/
def straddlers (c : Cut) (leaves : List (List Cut)) : Nat :=
  leaves.countP fun leaf => !leaf.any c.excludes && !leaf.any c.flip.excludes

/-- The cut of `leaf` to split at: the first that no leaf straddles, or else the first with the
fewest leaves on both sides. Any cut keeps the cover sound. -/
def splitCut (leaf : List Cut) (leaves : List (List Cut)) : Option Cut :=
  let rec
    /-- The cut to split at among the remaining ones and the best so far, with its number of leaves
    on both sides. -/
    go : List Cut → Option (Nat × Cut) → Option Cut
      | [], best => best.map (·.2)
      | c :: rest, best =>
          let n := straddlers c leaves
          if n = 0 then some c
          else go rest (match best with
            | some (m, d) => if n < m then some (n, c) else some (m, d)
            | none => some (n, c))
  go leaf none

/-- Whether the leaves, each a list of cuts, cover all of space: some leaf has no cut left, or both
sides of a cut of the first leaf are covered. The fuel bounds the depth of the splits. -/
def covers : Nat → List (List Cut) → Bool
  | _, [] => false
  | 0, leaves => leaves.any List.isEmpty
  | fuel + 1, leaf :: rest =>
      (leaf :: rest).any List.isEmpty ||
        match splitCut leaf (leaf :: rest) with
        | none => false
        | some c => covers fuel (restrict c (leaf :: rest)) &&
            covers fuel (restrict c.flip (leaf :: rest))

/-- A leaf that meets the cut and holds after it held before. -/
theorem restrict_sound {c : Cut} {leaves : List (List Cut)} {X : Nat → ℝ} (hc : c.Holds X)
    (h : ∃ leaf ∈ restrict c leaves, ∀ d ∈ leaf, d.Holds X) :
    ∃ leaf ∈ leaves, ∀ d ∈ leaf, d.Holds X := by
  obtain ⟨leaf', hmem, hleaf⟩ := h
  obtain ⟨leaf, hl, he⟩ := List.mem_filterMap.1 hmem
  split at he
  · cases he
  · cases he
    refine ⟨leaf, hl, fun d hd => ?_⟩
    by_cases hi : c.implies d = true
    · exact Cut.implies_sound hi hc
    · exact hleaf d (List.mem_filter.2 ⟨hd, by simpa using hi⟩)

private theorem exists_of_any_isEmpty {leaves : List (List Cut)} (X : Nat → ℝ)
    (h : leaves.any List.isEmpty = true) : ∃ leaf ∈ leaves, ∀ d ∈ leaf, d.Holds X := by
  obtain ⟨leaf, hl, he⟩ := List.any_eq_true.1 h
  exact ⟨leaf, hl, by simp [List.isEmpty_iff.1 he]⟩

/-- Every point satisfies the cuts of one leaf of a cover. -/
theorem covers_sound (X : Nat → ℝ) : ∀ {fuel : Nat} {leaves : List (List Cut)},
    covers fuel leaves = true → ∃ leaf ∈ leaves, ∀ d ∈ leaf, d.Holds X
  | _, [], h => by simp [covers] at h
  | 0, leaf :: rest, h => exists_of_any_isEmpty X (by simpa [covers] using h)
  | fuel + 1, leaf :: rest, h => by
      unfold covers at h
      rcases Bool.or_eq_true_iff.1 h with h | h
      · exact exists_of_any_isEmpty X h
      · split at h
        · cases h
        · next c _ =>
          obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.1 h
          rcases c.holds_or_flip X with hc | hc
          · exact restrict_sound hc (covers_sound X h1)
          · exact restrict_sound hc (covers_sound X h2)

/-! ## Boxes -/

/-- The slopes of a leaf: for the key of a bounded unknown (`2 j` below, `2 j + 1` above) and a ReLU
unknown `k`, the share of 256 of the line below that ReLU, and none for the slope of CROWN. -/
abbrev Slopes := Nat → Nat → Option Nat

namespace System

variable {S : System} {X : Nat → ℝ}

/-- The least value of a key over the boxes. -/
def least (S : System) (a : Nat) : Int :=
  if a % 2 = 0 then S.lo.getD (a / 2) 0 else -S.hi.getD (a / 2) 0

theorem least_le {a : Nat} (h : S.InBox X (a / 2)) : (S.least a : ℝ) ≤ signed X a := by
  unfold least signed
  split
  · exact h.1
  · push_cast
    linarith [h.2]

/-- The least value of a key, negated when `flip` is `1`, bounds it from below. -/
theorem least_xor_le {flip a : Nat} (hflip : flip = 0 ∨ flip = 1) (h : S.InBox X (a / 2)) :
    (S.least (a ^^^ flip) : ℝ) ≤ (if flip = 0 then 1 else -1) * signed X a := by
  rcases hflip with rfl | rfl
  · simpa using least_le h
  · have hdiv : (a ^^^ 1) / 2 = a / 2 := by
      rw [Nat.xor_div_two]; simp
    have := least_le (a := a ^^^ 1) (hdiv ▸ h)
    rw [signed_xor_one] at this
    simpa using this

/-- `c` plus the least value over the boxes of the entries from `i` to `stop`, negated when `flip`
is `1`. -/
def rowLeast (S : System) (flip stop i : Nat) (c : Int) : Int :=
  if i < stop then
    rowLeast S flip stop (i + 1) (c + S.mag.getD i 0 * S.least (S.key.getD i 0 ^^^ flip))
  else c
termination_by stop - i

theorem rowLeast_le {flip : Nat} (hflip : flip = 0 ∨ flip = 1) {stop : Nat} (i : Nat) (c : Int)
    (h : ∀ e, i ≤ e → e < stop → S.InBox X (S.key.getD e 0 / 2)) :
    (S.rowLeast flip stop i c : ℝ) ≤
      c + (if flip = 0 then 1 else -1) * entrySum S.key S.mag X i stop := by
  fun_induction rowLeast with
  | case1 i c hi ih =>
    refine (ih fun e he => h e (by omega)).trans ?_
    have hsplit : entrySum S.key S.mag X i stop =
        (S.mag.getD i 0 : ℝ) * signed X (S.key.getD i 0) +
          entrySum S.key S.mag X (i + 1) stop := by
      unfold entrySum
      rw [Finset.sum_eq_sum_Ico_succ_bot hi]
    have hbox := h i le_rfl hi
    have := mul_le_mul_of_nonneg_left (least_xor_le hflip hbox)
      (Nat.cast_nonneg (α := ℝ) (S.mag.getD i 0))
    rw [hsplit]
    push_cast
    linarith
  | case2 i c hi => simp [entrySum, Finset.Ico_eq_empty_of_le (not_lt.1 hi)]

/-- The system with the box of unknown `k` met with `[lo, hi]`. -/
def meet (S : System) (k : Nat) (lo hi : Int) : System :=
  { S with lo := S.lo.modify k (max · lo), hi := S.hi.modify k (min · hi) }

/-- An entry of a modified array is the entry, or its image at the modified position. -/
private theorem getD_modify_or (a : Array Int) (f : Int → Int) (k i : Nat) :
    (a.modify k f).getD i 0 = a.getD i 0 ∨ i = k ∧ (a.modify k f).getD i 0 = f (a.getD i 0) := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify]
  by_cases h : k = i
  · subst h
    by_cases hk : k < a.size
    · simp [hk]
    · simp [Array.getElem?_eq_none (not_lt.1 hk)]
  · simp [h]

/-- A solution stays one when it lies in the box that is met. -/
theorem Sat.meet (h : S.Sat X) {k : Nat} {lo hi : Int} (hlo : (lo : ℝ) ≤ X k)
    (hhi : X k ≤ hi) : (S.meet k lo hi).Sat X := by
  refine ⟨h.ordered, fun i hi' => ?_, h.equation⟩
  obtain ⟨h1, h2⟩ := h.inBox i hi'
  constructor
  · rcases getD_modify_or S.lo (max · lo) k i with he | ⟨rfl, he⟩
    · exact (congrArg (Int.cast (R := ℝ)) he).trans_le h1
    · refine (congrArg (Int.cast (R := ℝ)) he).trans_le ?_
      push_cast
      exact max_le h1 hlo
  · rcases getD_modify_or S.hi (min · hi) k i with he | ⟨rfl, he⟩
    · exact h2.trans_eq (congrArg (Int.cast (R := ℝ)) he).symm
    · refine le_of_le_of_eq ?_ (congrArg (Int.cast (R := ℝ)) he).symm
      push_cast
      exact le_min h2 hhi

/-- The system with the box of unknown `k` met with the values of its equation over the boxes. -/
def refresh (S : System) (k : Nat) : System :=
  match S.kind.getD k 0 with
  | 0 => S
  | 1 =>
      let i := S.start.getD k 0
      let stop := S.start.getD (k + 1) 0
      S.meet k (S.rowLeast 0 stop i 0 / 2 ^ S.weightBits + S.constLo.getD k 0)
        (-(S.rowLeast 1 stop i 0 / 2 ^ S.weightBits) + S.constHi.getD k 0)
  | j + 2 => S.meet k (max (S.lo.getD j 0) 0) (max (S.hi.getD j 0) 0)

/-- The quotient rounded down is at most the real one. -/
theorem cast_div_pow_le (a : Int) (n : Nat) : ((a / 2 ^ n : Int) : ℝ) * 2 ^ n ≤ a := by
  have h := Int.ediv_mul_le a (b := 2 ^ n) (by positivity)
  exact_mod_cast h

@[simp] theorem size_refresh (S : System) (k : Nat) : (S.refresh k).size = S.size := by
  unfold refresh
  split <;> rfl

theorem Sat.refresh (h : S.Sat X) (k : Nat) : (S.refresh k).Sat X := by
  by_cases hk : k < S.size
  · have he := h.equation k hk
    have ho := h.ordered k hk
    unfold Equation at he
    unfold Ordered at ho
    unfold System.refresh
    split
    · exact h
    · next hkind =>
      rw [hkind] at he ho
      simp only at he ho
      obtain ⟨he1, he2⟩ := he
      have hbox : ∀ e, S.start.getD k 0 ≤ e → e < S.start.getD (k + 1) 0 →
          S.InBox X (S.key.getD e 0 / 2) := fun e h1 h2 => h.inBox _ ((ho e h1 h2).trans hk)
      have h0 := rowLeast_le (S := S) (X := X) (Or.inl rfl) (S.start.getD k 0) 0 hbox
      have h1 := rowLeast_le (S := S) (X := X) (Or.inr rfl) (S.start.getD k 0) 0 hbox
      simp only [ite_true, one_ne_zero, ite_false, Int.cast_zero, zero_add, one_mul,
        neg_mul] at h0 h1
      change _ ≤ S.row X k at h0
      change _ ≤ -S.row X k at h1
      have hW : (0 : ℝ) < 2 ^ S.weightBits := by positivity
      refine h.meet ?_ ?_
      · have := cast_div_pow_le (S.rowLeast 0 (S.start.getD (k + 1) 0) (S.start.getD k 0) 0)
          S.weightBits
        refine le_of_mul_le_mul_left ?_ hW
        push_cast at this ⊢
        linarith
      · have := cast_div_pow_le (S.rowLeast 1 (S.start.getD (k + 1) 0) (S.start.getD k 0) 0)
          S.weightBits
        refine le_of_mul_le_mul_left ?_ hW
        push_cast at this ⊢
        linarith
    · next j hkind =>
      rw [hkind] at he ho
      simp only at he ho
      obtain ⟨h1, h2⟩ := h.inBox j (ho.trans hk)
      refine h.meet ?_ ?_ <;> rw [he] <;> push_cast
      · exact max_le_max_right _ h1
      · exact max_le_max_right _ h2
  · have : S.kind.getD k 0 = 0 := by
      rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (by simpa [size] using hk)]
      rfl
    unfold System.refresh
    rw [this]
    exact h

/-! ## Bounds of one unknown -/

/-- The slope of CROWN for the ReLU unknown `k`: all of the coefficient when the upper end of its
argument's box is the farther from zero, and none of it otherwise. -/
def adaptive (S : System) (k : Nat) : Nat :=
  match S.kind.getD k 0 with
  | j + 2 => if -S.lo.getD j 0 < S.hi.getD j 0 then 256 else 0
  | _ => 0

/-- A multiplier of a cut. -/
structure Dual where
  /-- The cut. -/
  cut : Cut
  /-- The multiplier, at the scale of the coefficients. -/
  weight : Nat
  deriving Repr

/-- The coefficients and the constant that start a sweep for `2 ^ bits` times the key `target`, with
the multipliers of cuts added. -/
def initial (S : System) (bits target : Nat) (duals : List Dual) : Array Nat × Int :=
  duals.foldl (fun (acc, c) d =>
      (acc.modify (2 * d.cut.unknown + if d.cut.upper then 0 else 1) (· + d.weight),
        c + d.weight * if d.cut.upper then -d.cut.bound else d.cut.bound))
    ((Array.replicate (2 * S.size) 0).modify target (· + 2 ^ bits), 0)

/-- A lower bound of `2 ^ bits` times the key `target`, by the sweep with the slopes `slope` where
they are given, those of CROWN elsewhere, and the multipliers `duals`. -/
def bound (S : System) (bits : Nat) (slope : Nat → Option Nat) (target : Nat)
    (duals : List Dual := []) : Int :=
  let (acc, c) := S.initial bits target duals
  let top := if duals.isEmpty then min (target / 2 + 1) S.size else S.size
  S.sweep (fun k => (slope k).getD (S.adaptive k)) top acc c

theorem partialSum_replicate (n m : Nat) (X : Nat → ℝ) :
    partialSum (Array.replicate n 0) X m = 0 := by
  unfold partialSum
  refine Finset.sum_eq_zero fun a _ => ?_
  have : (Array.replicate n 0).getD a 0 = 0 := by
    simp only [Array.getD_eq_getD_getElem?, Array.getElem?_replicate]
    split <;> rfl
  rw [this]
  simp

theorem initial_le {bits target : Nat} (ht : target < 2 * S.size) :
    ∀ {duals : List Dual}, (∀ d ∈ duals, d.cut.unknown < S.size ∧ d.cut.Holds X) →
      (S.initial bits target duals).1.size = 2 * S.size ∧
      ((S.initial bits target duals).2 : ℝ) +
        partialSum (S.initial bits target duals).1 X (2 * S.size) ≤
          2 ^ bits * signed X target := by
  intro duals
  induction duals using List.reverseRecOn with
  | nil =>
    intro _
    simp only [initial, List.foldl_nil]
    refine ⟨by simp, ?_⟩
    rw [partialSum_modify _ X _ ht (by simpa using ht), partialSum_replicate]
    simp
  | append_singleton l d ih =>
    intro h
    obtain ⟨hs, hle⟩ := ih fun d' hd => h d' (by simp [hd])
    obtain ⟨hd, hc⟩ := h d (by simp)
    have hstep : S.initial bits target (l ++ [d]) =
        ((S.initial bits target l).1.modify
            (2 * d.cut.unknown + if d.cut.upper then 0 else 1) (· + d.weight),
          (S.initial bits target l).2 +
            d.weight * if d.cut.upper then -d.cut.bound else d.cut.bound) := by
      simp [initial, List.foldl_append]
    have hi : (2 * d.cut.unknown + if d.cut.upper then 0 else 1) < 2 * S.size := by
      split <;> omega
    rw [hstep]
    refine ⟨by simpa using hs, ?_⟩
    simp only
    rw [partialSum_modify _ X _ hi (by omega)]
    have := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (α := ℝ) d.weight)
      (Cut.excess_nonpos hc)
    push_cast at this ⊢
    linarith

/-- A partial sum past the only coefficient reads no more. -/
theorem partialSum_initial_nil {bits target m : Nat} (ht : target < m) (hm : target < 2 * S.size) :
    partialSum (S.initial bits target []).1 X m = 2 ^ bits * signed X target := by
  simp only [initial, List.foldl_nil]
  rw [partialSum_modify _ X _ ht (by simpa using hm), partialSum_replicate]
  simp

/-- `bound` is at most `2 ^ bits` times the key at every solution on which the cuts hold. -/
theorem bound_le (h : S.Sat X) {bits target : Nat} (slope : Nat → Option Nat)
    (ht : target < 2 * S.size) {duals : List Dual}
    (hd : ∀ d ∈ duals, d.cut.unknown < S.size ∧ d.cut.Holds X) :
    (S.bound bits slope target duals : ℝ) ≤ 2 ^ bits * signed X target := by
  obtain ⟨hs, hle⟩ := initial_le (S := S) (bits := bits) ht hd
  unfold bound
  simp only
  split
  · next he =>
    obtain rfl := List.isEmpty_iff.1 he
    have hmin : min (target / 2 + 1) S.size = target / 2 + 1 := by omega
    rw [hmin]
    refine (sweep_le h _ _ (by omega) _ _ (by omega)).trans ?_
    rw [partialSum_initial_nil (by omega) ht]
    simp [initial]
  · exact (sweep_le h _ _ le_rfl _ _ (by omega)).trans hle

/-! ## The boxes of a leaf -/

/-- Consecutive unknowns that are boxed together. -/
structure Block where
  /-- The first unknown. -/
  first : Nat
  /-- The number of unknowns. -/
  count : Nat
  /-- Those to bound by a sweep, which no equation of the block may need. -/
  reads : Array Nat
  deriving Inhabited

/-- The blocks of the unknowns. A block ends before the first ReLU that reads one of its unknowns,
so the boxes that a sweep of the block reads are done, and it bounds by a sweep the unknowns that
ReLUs read. -/
def blocks (S : System) : Array Block := Id.run do
  let mut read := Array.replicate S.size false
  for kind in S.kind do
    if 2 ≤ kind then read := read.setIfInBounds (kind - 2) true
  let mut out := #[]
  let mut first := 0
  let mut reads := #[]
  for k in [0:S.size] do
    let kind := S.kind.getD k 0
    if first + 2 ≤ kind then
      out := out.push ⟨first, k - first, reads⟩
      first := k
      reads := #[]
    if read.getD k false then reads := reads.push k
  return out.push ⟨first, S.size - first, reads⟩

/-- The box of unknown `k` by two sweeps when its box has both signs, and none otherwise. -/
def tighten (S : System) (bits : Nat) (slopes : Slopes) (k : Nat) : Option (Int × Int) :=
  if k < S.size ∧ S.lo.getD k 0 < 0 ∧ 0 < S.hi.getD k 0 then
    some (S.bound bits (slopes (2 * k)) (2 * k) / 2 ^ bits,
      -(S.bound bits (slopes (2 * k + 1)) (2 * k + 1) / 2 ^ bits))
  else none

theorem tighten_sound (h : S.Sat X) {bits : Nat} {slopes : Slopes} {k : Nat} {lo hi : Int}
    (ht : S.tighten bits slopes k = some (lo, hi)) : (lo : ℝ) ≤ X k ∧ X k ≤ hi := by
  unfold tighten at ht
  split at ht
  · next hk =>
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj ht)
    have hB : (0 : ℝ) < 2 ^ bits := by positivity
    have h0 := bound_le h (bits := bits) (slopes (2 * k)) (target := 2 * k) (by omega)
      (duals := []) (by simp)
    have h1 := bound_le h (bits := bits) (slopes (2 * k + 1)) (target := 2 * k + 1) (by omega)
      (duals := []) (by simp)
    rw [signed_two_mul] at h0
    rw [signed_two_mul_add_one] at h1
    constructor
    · refine le_of_mul_le_mul_left ?_ hB
      have := cast_div_pow_le (S.bound bits (slopes (2 * k)) (2 * k)) bits
      linarith
    · refine le_of_mul_le_mul_left ?_ hB
      have := cast_div_pow_le (S.bound bits (slopes (2 * k + 1)) (2 * k + 1)) bits
      push_cast
      linarith
  · cases ht

/-- A property that every step keeps holds after a fold. -/
theorem foldl_keeps {β : Type} {P : System → Prop} {f : System → β → System}
    (hf : ∀ T b, P T → P (f T b)) : ∀ (l : List β) {T : System}, P T → P (l.foldl f T)
  | [], _, h => h
  | b :: l, _, h => foldl_keeps hf l (hf _ b h)

/-- The system with the boxes of the unknowns `ks` met with those of two sweeps each
(`System.tighten`). With `parallel` every unknown has its own task. -/
def tightenAll (S : System) (bits : Nat) (slopes : Slopes) (ks : Array Nat)
    (parallel : Bool) : System :=
  let box := fun k => (k, S.tighten bits slopes k)
  (mapTasks parallel box ks).foldl (fun S (k, box) => match box with
    | some (lo, hi) => S.meet k lo hi
    | none => S) S

theorem Sat.tightenAll (h : S.Sat X) (bits : Nat) (slopes : Slopes) (ks : Array Nat)
    (parallel : Bool) : (S.tightenAll bits slopes ks parallel).Sat X := by
  unfold System.tightenAll
  simp only [mapTasks_eq, ← Array.foldl_toList, Array.toList_map, List.foldl_map]
  refine foldl_keeps (P := (Sat · X)) (fun U k hU => ?_) _ h
  split
  · next lo hi heq =>
    obtain ⟨h2, h3⟩ := tighten_sound h heq
    exact hU.meet h2 h3
  · exact hU

/-- A property that meeting a box keeps is kept by `tightenAll`. -/
theorem tightenAll_keeps {P : System → Prop} (hP : ∀ T k lo hi, P T → P (T.meet k lo hi))
    (bits : Nat) (slopes : Slopes) (ks : Array Nat) (parallel : Bool) (h : P S) :
    P (S.tightenAll bits slopes ks parallel) := by
  unfold tightenAll
  rw [← Array.foldl_toList]
  refine foldl_keeps (P := P) (fun U ⟨k, box⟩ hU => ?_) _ h
  cases box with
  | none => exact hU
  | some b => exact hP U k b.1 b.2 hU

/-- The boxes of a block, by interval arithmetic and then by sweeps at the unknowns that ReLUs
read. It is part of the work on one leaf, which is one task. -/
def boxBlock (S : System) (bits : Nat) (slopes : Slopes) (b : Block) : System :=
  ((List.range' b.first b.count).foldl System.refresh S).tightenAll bits slopes b.reads
    (parallel := false)

theorem Sat.boxBlock (h : S.Sat X) (bits : Nat) (slopes : Slopes) (b : Block) :
    (S.boxBlock bits slopes b).Sat X :=
  (foldl_keeps (P := (Sat · X)) (fun _ k hT => hT.refresh k) _ h).tightenAll ..

/-- The boxes of all the unknowns, block by block. -/
def forward (S : System) (bits : Nat) (slopes : Slopes) (blocks : Array Block) : System :=
  blocks.foldl (fun S b => S.boxBlock bits slopes b) S

theorem Sat.forward (h : S.Sat X) (bits : Nat) (slopes : Slopes) (blocks : Array Block) :
    (S.forward bits slopes blocks).Sat X := by
  unfold System.forward
  rw [← Array.foldl_toList]
  exact foldl_keeps (P := (Sat · X)) (fun _ b hT => hT.boxBlock bits slopes b) _ h

/-- The system on the side of a cut. -/
def cut (S : System) (c : Cut) : System :=
  if c.upper then S.meet c.unknown (S.lo.getD c.unknown 0) c.bound
  else S.meet c.unknown c.bound (S.hi.getD c.unknown 0)

theorem Sat.cut (h : S.Sat X) {c : Cut} (hk : c.unknown < S.size) (hc : c.Holds X) :
    (S.cut c).Sat X := by
  obtain ⟨h1, h2⟩ := h.inBox _ hk
  unfold Cut.Holds at hc
  unfold System.cut
  split at hc
  · next hu => rw [ite_eq_left hu]; exact h.meet h1 hc
  · next hu => rw [ite_eq_right hu]; exact h.meet hc h2

@[simp] theorem size_cut (S : System) (c : Cut) : (S.cut c).size = S.size := by
  unfold cut
  split <;> rfl

theorem size_forward (S : System) (bits : Nat) (slopes : Slopes) (blocks : Array Block) :
    (S.forward bits slopes blocks).size = S.size := by
  unfold forward
  rw [← Array.foldl_toList]
  refine foldl_keeps (P := (size · = S.size)) (fun T b hT => ?_) _ rfl
  exact tightenAll_keeps (P := (size · = S.size)) (fun _ _ _ _ hU => hU) _ _ _ _
    (foldl_keeps (P := (size · = S.size)) (fun U k hU => (size_refresh U k).trans hU) _ hT)

end System

/-! ## Leaves -/

/-- A leaf of a branch-and-bound proof: the cuts that lead to it, and what its bounds take. -/
structure Leaf where
  /-- The cuts of the leaf. -/
  cuts : List Cut := []
  /-- Whether the boxes are computed again on the leaf. Otherwise they are those of the root, met
  with the cuts. -/
  rebox : Bool := false
  /-- The slopes. -/
  slopes : Slopes := fun _ _ => none
  /-- Per goal, the position of the alternative to bound and the weights of the cuts' multipliers,
  in the order of the cuts. A goal without an entry tries every alternative without multipliers. -/
  choices : Array (Nat × List Nat) := #[]

/-- What the margin `m` of a goal says at `X`: it is positive, and one of the goal's alternatives is
at least `m` over `2 ^ bits`. -/
def Margin (bits : Nat) (X : Nat → ℝ) (alternatives : Array Nat) (m : Int) : Prop :=
  0 < m ∧ ∃ k ∈ alternatives, (m : ℝ) ≤ 2 ^ bits * X k

/-- A smaller positive margin says less. -/
theorem Margin.mono {bits : Nat} {X : Nat → ℝ} {alternatives : Array Nat} {m m' : Int}
    (h : Margin bits X alternatives m) (h0 : 0 < m') (hle : m' ≤ m) :
    Margin bits X alternatives m' := by
  obtain ⟨-, k, hk, hm⟩ := h
  exact ⟨h0, k, hk, le_trans (by exact_mod_cast hle) hm⟩

/-- The least margin of each goal over the leaves, or none when a leaf has none. -/
def leastMargins : List (Option (Array Int)) → Option (Array Int)
  | [] => none
  | [ms] => ms
  | ms :: rest => do return Array.zipWith min (← ms) (← leastMargins rest)

namespace System

variable {S : System} {X : Nat → ℝ}

/-- The margin of a goal on the leaf with system `S`: a positive lower bound of `2 ^ bits` times one
of its alternatives, or none. -/
def leafMargin (S : System) (bits : Nat) (leaf : Leaf) (goal : Nat)
    (alternatives : Array Nat) : Option Int :=
  let margin? (i : Nat) (weights : List Nat) : Option Int :=
    match alternatives[i]? with
    | some k =>
        let b := S.bound bits (leaf.slopes (2 * k)) (2 * k)
          (leaf.cuts.zipWith Dual.mk weights)
        if k < S.size ∧ 0 < b then some b else none
    | none => none
  match leaf.choices[goal]? with
  | some (i, weights) => margin? i weights
  | none => (List.range alternatives.size).findSome? (margin? · [])

/-- A leaf margin is positive. -/
theorem leafMargin_pos {bits : Nat} {leaf : Leaf} {goal : Nat} {alternatives : Array Nat} {b : Int}
    (hb : S.leafMargin bits leaf goal alternatives = some b) : 0 < b := by
  unfold leafMargin at hb
  split at hb
  · grind
  · obtain ⟨i, -, hi⟩ := List.exists_of_findSome?_eq_some hb
    grind

/-- A leaf margin holds at every solution on which the cuts of the leaf hold. -/
theorem leafMargin_sound (h : S.Sat X) {bits : Nat} {leaf : Leaf}
    (hcuts : ∀ c ∈ leaf.cuts, c.unknown < S.size ∧ c.Holds X) {goal : Nat}
    {alternatives : Array Nat} {b : Int}
    (hb : S.leafMargin bits leaf goal alternatives = some b) : Margin bits X alternatives b := by
  have key : ∀ (i : Nat) (weights : List Nat), (match alternatives[i]? with
      | some k =>
          if k < S.size ∧ 0 < S.bound bits (leaf.slopes (2 * k)) (2 * k)
              (leaf.cuts.zipWith Dual.mk weights) then
            some (S.bound bits (leaf.slopes (2 * k)) (2 * k) (leaf.cuts.zipWith Dual.mk weights))
          else none
      | none => none) = some b → Margin bits X alternatives b := by
    intro i weights hi
    split at hi
    · next k hk =>
      split at hi
      · next hks =>
        cases hi
        refine ⟨hks.2, k, Array.mem_of_getElem? hk, ?_⟩
        have := bound_le h (bits := bits) (leaf.slopes (2 * k)) (target := 2 * k) (by omega)
          (duals := leaf.cuts.zipWith Dual.mk weights) (by
            intro d hd
            rw [← List.map_uncurry_zip_eq_zipWith] at hd
            obtain ⟨⟨c, w⟩, hcw, rfl⟩ := List.mem_map.1 hd
            exact hcuts c (List.of_mem_zip hcw).1)
        rwa [signed_two_mul] at this
      · cases hi
    · cases hi
  unfold leafMargin at hb
  split at hb
  · exact key _ _ hb
  · obtain ⟨i, -, hi⟩ := List.exists_of_findSome?_eq_some hb
    exact key _ _ hi

/-- The margins of the goals on a leaf, or none when a goal has none. -/
def leafMargins (S : System) (bits : Nat) (blocks : Array Block) (goals : List (Array Nat))
    (leaf : Leaf) : Option (Array Int) :=
  if leaf.cuts.all fun c => decide (c.unknown < S.size) then
    let S := leaf.cuts.foldl cut S
    let S := if leaf.rebox then S.forward bits leaf.slopes blocks else S
    (goals.zipIdx.mapM fun (alternatives, g) =>
      S.leafMargin bits leaf g alternatives).map List.toArray
  else none

theorem Sat.foldl_cut : ∀ {cuts : List Cut} {S : System}, S.Sat X →
    (∀ c ∈ cuts, c.unknown < S.size ∧ c.Holds X) →
      (cuts.foldl System.cut S).Sat X ∧ (cuts.foldl System.cut S).size = S.size
  | [], _, h, _ => ⟨h, rfl⟩
  | c :: cuts, S, h, hc => by
      obtain ⟨hk, hh⟩ := hc c (by simp)
      obtain ⟨h1, h2⟩ := Sat.foldl_cut (h.cut hk hh) (cuts := cuts) fun d hd => by
        rw [size_cut]; exact hc d (by simp [hd])
      exact ⟨h1, h2.trans (size_cut S c)⟩

theorem leafMargins_sound (h : S.Sat X) {bits : Nat} {blocks : Array Block}
    {goals : List (Array Nat)} {leaf : Leaf} (hcuts : ∀ c ∈ leaf.cuts, c.Holds X)
    {ms : Array Int} (hm : S.leafMargins bits blocks goals leaf = some ms) :
    List.Forall₂ (Margin bits X) goals ms.toList := by
  unfold leafMargins at hm
  split at hm
  · next hall =>
    have hall : ∀ c ∈ leaf.cuts, c.unknown < S.size ∧ c.Holds X := fun c hc =>
      ⟨by simpa using List.all_eq_true.1 hall c hc, hcuts c hc⟩
    obtain ⟨h1, hs1⟩ := h.foldl_cut hall
    simp only at hm
    generalize hT : (if leaf.rebox then
      (leaf.cuts.foldl System.cut S).forward bits leaf.slopes blocks
      else leaf.cuts.foldl System.cut S) = T at hm
    have h2 : T.Sat X ∧ T.size = S.size := by
      subst hT
      split
      · exact ⟨h1.forward .., (size_forward ..).trans hs1⟩
      · exact ⟨h1, hs1⟩
    obtain ⟨l, hl, rfl⟩ := Option.map_eq_some_iff.1 hm
    have h3 := List.mapM_eq_some_iff_forall₂.1 hl
    have h4 : List.Forall₂ (fun p m => Margin bits X p.1 m) goals.zipIdx l :=
      h3.imp fun p m hp => leafMargin_sound h2.1 (by rw [h2.2]; exact hall) hp
    have h5 := List.forall₂_map_left_iff (f := Prod.fst) (R := Margin bits X) |>.2 h4
    rwa [List.zipIdx_map_fst] at h5
  · cases hm

/-- A leaf has one margin per goal, and they are positive. -/
theorem leafMargins_length {bits : Nat} {blocks : Array Block} {goals : List (Array Nat)}
    {leaf : Leaf} {ms : Array Int} (hm : S.leafMargins bits blocks goals leaf = some ms) :
    ms.size = goals.length ∧ ∀ m ∈ ms, 0 < m := by
  unfold leafMargins at hm
  split at hm
  · obtain ⟨l, h, rfl⟩ := Option.map_eq_some_iff.1 hm
    obtain ⟨hl, hg⟩ := List.forall₂_iff_get.1 (List.mapM_eq_some_iff_forall₂.1 h)
    refine ⟨by simpa using hl.symm, fun m hm => ?_⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 (List.mem_toArray.1 hm)
    exact leafMargin_pos (hg i (hl ▸ hi) hi)
  · cases hm

/-- Whether the boxes of `S` imply the cut. -/
def implies (S : System) (c : Cut) : Bool :=
  decide (c.unknown < S.size) &&
    if c.upper then decide (S.hi.getD c.unknown 0 ≤ c.bound)
    else decide (c.bound ≤ S.lo.getD c.unknown 0)

theorem implies_sound (h : S.Sat X) {c : Cut} (hc : S.implies c = true) : c.Holds X := by
  simp only [implies, Bool.and_eq_true, decide_eq_true_eq] at hc
  obtain ⟨hk, hc⟩ := hc
  obtain ⟨h1, h2⟩ := h.inBox _ hk
  unfold Cut.Holds
  split at hc
  · next hu =>
    rw [ite_eq_left hu]
    exact h2.trans (by exact_mod_cast of_decide_eq_true hc)
  · next hu =>
    rw [ite_eq_right hu]
    exact le_trans (by exact_mod_cast of_decide_eq_true hc) h1

/-- Whether the boxes of `S` exclude the cut. -/
def refutes (S : System) (c : Cut) : Bool :=
  decide (c.unknown < S.size) &&
    if c.upper then decide (c.bound < S.lo.getD c.unknown 0)
    else decide (S.hi.getD c.unknown 0 < c.bound)

theorem not_refutes (h : S.Sat X) {c : Cut} (hc : c.Holds X) : S.refutes c = false := by
  refine Bool.eq_false_iff.2 fun hr => ?_
  simp only [refutes, Bool.and_eq_true, decide_eq_true_eq] at hr
  obtain ⟨hk, hr⟩ := hr
  obtain ⟨h1, h2⟩ := h.inBox _ hk
  unfold Cut.Holds at hc
  split at hc
  · next hu =>
    rw [ite_eq_left hu] at hr
    exact absurd (Int.cast_le.1 (h1.trans hc)) (not_le.2 (of_decide_eq_true hr))
  · next hu =>
    rw [ite_eq_right hu] at hr
    exact absurd (Int.cast_le.1 (hc.trans h2)) (not_le.2 (of_decide_eq_true hr))

/-- The margins of the goals over the region of `S`: the least over the leaves that the boxes do not
exclude, once all the leaves cover the region. The error says what failed. With `parallel` every
leaf has its own task. -/
def margins (S : System) (bits : Nat) (blocks : Array Block) (goals : List (Array Nat))
    (leaves : Array Leaf) (parallel : Bool) : Except String (Array Int) :=
  let cuts := leaves.toList.map fun leaf => leaf.cuts.filter fun c => !S.implies c
  if covers (cuts.foldl (fun n l => n + l.length) 0) cuts then
    let met := leaves.filter fun leaf => !leaf.cuts.any S.refutes
    let ms := (mapTasks parallel (S.leafMargins bits blocks goals) met).toList
    match leastMargins ms with
    | some r => .ok r
    | none => .error s!"no margin on {ms.countP (·.isNone)} of {met.size} leaves"
  else .error s!"the {leaves.size} leaves do not cover the region"

end System

/-- The least margins hold wherever those of some leaf do. -/
theorem leastMargins_le {goals : List (Array Nat)} :
    ∀ {l : List (Option (Array Int))} {r : Array Int}, leastMargins l = some r →
      (∀ o ∈ l, ∀ ms, o = some ms → ms.size = goals.length ∧ ∀ m ∈ ms, 0 < m) →
      r.size = goals.length ∧ (∀ m ∈ r, 0 < m) ∧
        ∀ o ∈ l, ∃ ms, o = some ms ∧ List.Forall₂ (· ≤ ·) r.toList ms.toList
  | [], _, h, _ => by cases h
  | [ms], r, h, hall => by
      obtain rfl : ms = some r := h
      obtain ⟨h1, h2⟩ := hall _ (by simp) r rfl
      exact ⟨h1, h2, fun o ho => ⟨r, by simpa using ho, List.forall₂_refl r.toList⟩⟩
  | ms :: b :: rest, r, h, hall => by
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.1 h
      obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.1 h
      cases h
      obtain ⟨h1, h2⟩ := hall ms (by simp) a ha
      obtain ⟨h3, h4, h5⟩ := leastMargins_le ht fun o ho => hall o (by simp [ho])
      have hlen : a.size = t.size := h1.trans h3.symm
      refine ⟨by simp [hlen, h3], fun m hm => ?_, fun o ho => ?_⟩
      · obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hm
        rw [Array.getElem_zipWith]
        exact lt_min (h2 _ (Array.getElem_mem _)) (h4 _ (Array.getElem_mem _))
      · rcases List.mem_cons.1 ho with rfl | ho
        · refine ⟨a, ha, List.forall₂_iff_get.2 ⟨by simp [hlen], fun i h1 h2 => ?_⟩⟩
          simp
        · obtain ⟨ms', hms', hle⟩ := h5 o ho
          refine ⟨ms', hms', ?_⟩
          obtain ⟨hl, hg⟩ := List.forall₂_iff_get.1 hle
          refine List.forall₂_iff_get.2 ⟨by simpa [hlen] using hl, fun i h1 h2 => ?_⟩
          have hi : i < t.toList.length := by rw [hl]; exact h2
          have := hg i hi h2
          simp only [List.get_eq_getElem, Array.getElem_toList, Array.getElem_zipWith] at this ⊢
          exact (min_le_right _ _).trans this

/-- **Margins hold.** The margins that `System.margins` returns are positive, and at every real
solution of the system each goal has an alternative at least its margin over `2 ^ bits`. -/
theorem System.margins_sound {S : System} {X : Nat → ℝ} (h : S.Sat X) {bits : Nat}
    {blocks : Array Block} {goals : List (Array Nat)} {leaves : Array Leaf} {parallel : Bool}
    {ms : Array Int} (hm : S.margins bits blocks goals leaves parallel = .ok ms) :
    List.Forall₂ (Margin bits X) goals ms.toList := by
  unfold System.margins at hm
  simp only at hm
  split at hm
  · next hcov =>
    split at hm
    · next r hr =>
      obtain rfl : r = ms := Except.ok.inj hm
      obtain ⟨cuts, hcuts, hhold⟩ := covers_sound X hcov
      obtain ⟨leaf, hleaf, rfl⟩ := List.mem_map.1 hcuts
      have hall : ∀ c ∈ leaf.cuts, c.Holds X := fun c hc => by
        by_cases hi : S.implies c = true
        · exact implies_sound h hi
        · exact hhold c (List.mem_filter.2 ⟨hc, by simpa using hi⟩)
      have hmet : leaf ∈ leaves.filter fun leaf => !leaf.cuts.any S.refutes := by
        refine Array.mem_filter.2 ⟨Array.mem_toList_iff.1 hleaf, ?_⟩
        rw [Bool.not_eq_true', List.any_eq_false]
        exact fun c hc => by rw [not_refutes h (hall c hc)]; exact Bool.false_ne_true
      generalize leaves.filter (fun leaf => !leaf.cuts.any S.refutes) = met at hr hmet
      have hlen : ∀ o ∈ (mapTasks parallel (S.leafMargins bits blocks goals) met).toList, ∀ l,
          o = some l → l.size = goals.length ∧ ∀ m ∈ l, 0 < m := by
        rintro o ho l rfl
        rw [mapTasks_eq, Array.toList_map] at ho
        obtain ⟨leaf', -, hl⟩ := List.mem_map.1 ho
        exact leafMargins_length hl
      obtain ⟨-, hpos, hle⟩ := leastMargins_le hr hlen
      obtain ⟨l, hl, hrl⟩ := hle (S.leafMargins bits blocks goals leaf) (by
        rw [mapTasks_eq, Array.toList_map]
        exact List.mem_map_of_mem (Array.mem_toList_iff.2 hmet))
      have hsound := leafMargins_sound h hall hl
      obtain ⟨hl1, hg1⟩ := List.forall₂_iff_get.1 hsound
      obtain ⟨hl2, hg2⟩ := List.forall₂_iff_get.1 hrl
      exact List.forall₂_iff_get.2 ⟨hl1.trans hl2.symm, fun i h1 h2 =>
        (hg1 i h1 (hl2 ▸ h2)).mono (hpos _ (Array.mem_toList_iff.1 (List.get_mem _ ⟨i, h2⟩)))
          (hg2 i h2 (hl2 ▸ h2))⟩
    · cases hm
  · cases hm

end TorchLean.Certificate.Branch
