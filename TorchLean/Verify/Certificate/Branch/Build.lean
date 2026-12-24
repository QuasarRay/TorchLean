/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Check
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith

/-!
# Building a system one unknown at a time

`System.push` appends an unknown with its box and its equation, and `System.Sat.push` proves that a
solution extends: where the new value lies in the box and satisfies the equation, the longer system
holds at the solution with that value added. The three forms used here are an unknown with a box
alone (`pushFree`), an affine row (`pushRow`), whose box is the interval of the row, and a ReLU
(`pushReLU`).
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

namespace System

/-- The arrays of the system have one entry per unknown and the rows lie in the entry arrays. -/
structure WellFormed (S : System) : Prop where
  /-- One lower end per unknown. -/
  lo : S.lo.size = S.size
  /-- One upper end per unknown. -/
  hi : S.hi.size = S.size
  /-- One lower constant per unknown. -/
  constLo : S.constLo.size = S.size
  /-- One upper constant per unknown. -/
  constHi : S.constHi.size = S.size
  /-- One row start per unknown and one more. -/
  start : S.start.size = S.size + 1
  /-- The rows end where the entries do. -/
  stop : S.start.getD S.size 0 = S.key.size
  /-- One magnitude per entry. -/
  mag : S.mag.size = S.key.size
  /-- Every row ends inside the entries. -/
  row_le : ∀ k < S.size, S.start.getD (k + 1) 0 ≤ S.key.size

/-- The system with one more unknown: its box, the code of its equation (`System.kind`), the entries
of its row and the interval of its constant. -/
def push (S : System) (lo hi : Int) (kind : Nat) (entries : List (Nat × Nat) := [])
    (constLo constHi : Int := 0) : System :=
  let key := entries.foldl (fun a e => a.push e.1) S.key
  { S with
    lo := S.lo.push lo, hi := S.hi.push hi, kind := S.kind.push kind
    mag := entries.foldl (fun a e => a.push e.2) S.mag
    start := S.start.push key.size
    key := key
    constLo := S.constLo.push constLo, constHi := S.constHi.push constHi }

variable {S : System} {X : Nat → ℝ}

@[simp] theorem size_push (S : System) (lo hi : Int) (kind : Nat) (entries : List (Nat × Nat))
    (constLo constHi : Int) :
    (S.push lo hi kind entries constLo constHi).size = S.size + 1 := by
  simp [push, size]

private theorem getD_append_lt (a b : Array Nat) {i : Nat} (h : i < a.size) :
    (a ++ b).getD i 0 = a.getD i 0 := by
  simp [Array.getD_eq_getD_getElem?, Array.getElem?_append_left h]

private theorem getD_push_lt {β : Type} (a : Array β) (b d : β) {i : Nat} (h : i < a.size) :
    (a.push b).getD i d = a.getD i d := by
  simp [Array.getD_eq_getD_getElem?, Array.getElem?_push, h.ne]

private theorem getD_push_self {β : Type} (a : Array β) (b d : β) {i : Nat} (h : i = a.size) :
    (a.push b).getD i d = b := by
  subst h
  simp [Array.getD_eq_getD_getElem?]

theorem WellFormed.push (h : S.WellFormed) (lo hi : Int) (kind : Nat) (entries : List (Nat × Nat))
    (constLo constHi : Int) : (S.push lo hi kind entries constLo constHi).WellFormed := by
  have hk : (S.push lo hi kind entries constLo constHi).key.size = S.key.size + entries.length := by
    simp [System.push]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, fun k hlt => ?_⟩
  · simp [System.push, size, h.lo]
  · simp [System.push, size, h.hi]
  · simp [System.push, size, h.constLo]
  · simp [System.push, size, h.constHi]
  · rw [size_push]; simp [System.push, h.start]
  · rw [size_push]
    exact getD_push_self _ _ _ h.start.symm
  · rw [hk]
    simp [System.push, h.mag]
  · rw [size_push] at hlt
    rcases Nat.lt_succ_iff_lt_or_eq.1 hlt with hlt | rfl
    · rw [hk]
      have : (S.push lo hi kind entries constLo constHi).start.getD (k + 1) 0 =
          S.start.getD (k + 1) 0 := getD_push_lt _ _ _ (by rw [h.start]; omega)
      rw [this]
      exact (h.row_le k hlt).trans (Nat.le_add_right _ _)
    · exact (getD_push_self _ _ _ h.start.symm).le

/-- Meeting a box keeps the arrays' sizes. -/
theorem WellFormed.meet (h : S.WellFormed) (k : Nat) (lo hi : Int) :
    (S.meet k lo hi).WellFormed := by
  refine ⟨?_, ?_, h.constLo, h.constHi, h.start, h.stop, h.mag, h.row_le⟩
  · exact (Array.size_modify ..).trans h.lo
  · exact (Array.size_modify ..).trans h.hi

/-- The sum of a row's entries at `X`, times `2 ^ weightBits`. -/
def entriesSum (entries : List (Nat × Nat)) (X : Nat → ℝ) : ℝ :=
  (entries.map fun e => (e.2 : ℝ) * signed X e.1).sum

/-- An equation of the system on the unknowns below `k` only reads those. -/
private theorem signed_congr {X Y : Nat → ℝ} {a n : Nat} (ha : a / 2 < n)
    (h : ∀ k < n, Y k = X k) : signed Y a = signed X a := by
  simp only [signed, h _ ha]

private theorem entrySum_append (S : System) (h : S.key.size = S.mag.size) (Y : Nat → ℝ) :
    ∀ (entries : List (Nat × Nat)),
      entrySum (S.key ++ (entries.map (·.1)).toArray) (S.mag ++ (entries.map (·.2)).toArray) Y
        S.key.size (S.key.size + entries.length) = entriesSum entries Y := by
  intro entries
  unfold entrySum entriesSum
  rw [Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel_left, ← Fin.sum_univ_fun_getElem,
    Finset.sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 : (S.mag ++ (entries.map (·.2)).toArray).getD (S.key.size + i.val) 0 =
      entries[i.val].2 := by
    rw [h]
    simp [Array.getD_eq_getD_getElem?]
  simp [h2, Array.getD_eq_getD_getElem?]

/-- What a new unknown of value `x` must satisfy: its equation on the unknowns before it. -/
def NewEquation (S : System) (X : Nat → ℝ) (x : ℝ) (kind : Nat) (entries : List (Nat × Nat))
    (constLo constHi : Int) : Prop :=
  match kind with
  | 0 => True
  | 1 => (∀ e ∈ entries, e.1 / 2 < S.size) ∧
      entriesSum entries X + 2 ^ S.weightBits * constLo ≤ 2 ^ S.weightBits * x ∧
      2 ^ S.weightBits * x ≤ entriesSum entries X + 2 ^ S.weightBits * constHi
  | j + 2 => j < S.size ∧ x = max (X j) 0

/-- **A solution extends.** The system with one more unknown holds at every `Y` that agrees with a
solution `X` on the unknowns before it, where the new value lies in its box and satisfies its
equation. -/
theorem Sat.push (h : S.Sat X) (hw : S.WellFormed) {Y : Nat → ℝ} (hY : ∀ k < S.size, Y k = X k)
    {lo hi : Int} (hlo : (lo : ℝ) ≤ Y S.size) (hhi : Y S.size ≤ hi) {kind : Nat}
    {entries : List (Nat × Nat)} {constLo constHi : Int}
    (he : S.NewEquation X (Y S.size) kind entries constLo constHi) :
    (S.push lo hi kind entries constLo constHi).Sat Y := by
  set T := S.push lo hi kind entries constLo constHi with hT
  have hkey : T.key = S.key ++ (entries.map (·.1)).toArray := by
    simp [hT, System.push]
  have hmag : T.mag = S.mag ++ (entries.map (·.2)).toArray := by
    simp [hT, System.push]
  have hbits : T.weightBits = S.weightBits := rfl
  have hstart : ∀ k ≤ S.size, T.start.getD k 0 = S.start.getD k 0 := fun k hk =>
    getD_push_lt _ _ _ (by rw [hw.start]; omega)
  have hstop : T.start.getD (S.size + 1) 0 = S.key.size + entries.length := by
    refine (getD_push_self _ _ _ hw.start.symm).trans ?_
    simp
  have hkind : ∀ k < S.size, T.kind.getD k 0 = S.kind.getD k 0 := fun k hk =>
    getD_push_lt _ _ _ hk
  have hkindn : T.kind.getD S.size 0 = kind := getD_push_self _ _ _ rfl
  have hrow : ∀ k < S.size, ∀ e, e < S.start.getD (k + 1) 0 →
      T.key.getD e 0 = S.key.getD e 0 ∧ T.mag.getD e 0 = S.mag.getD e 0 := fun k hk e he => by
    have hlt := he.trans_le (hw.row_le k hk)
    rw [hkey, hmag]
    exact ⟨getD_append_lt _ _ hlt, getD_append_lt _ _ (hw.mag ▸ hlt)⟩
  refine ⟨fun k hk => ?_, fun k hk => ?_, fun k hk => ?_⟩
  all_goals
    rw [hT, size_push] at hk
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
  · have ho := h.ordered k hk
    unfold Ordered at ho ⊢
    rw [hkind k hk]
    split at ho
    · trivial
    · intro e h1 h2
      rw [hstart k hk.le] at h1
      rw [hstart (k + 1) hk] at h2
      rw [(hrow k hk e h2).1]
      exact ho e h1 h2
    · exact ho
  · unfold Ordered
    rw [hkindn]
    unfold NewEquation at he
    split
    · trivial
    · intro e h1 h2
      rw [hstart _ le_rfl, hw.stop] at h1
      rw [hstop] at h2
      obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le h1
      have hi : i < entries.length := by omega
      have : T.key.getD (S.key.size + i) 0 = entries[i].1 := by
        rw [hkey]; simp [Array.getD_eq_getD_getElem?, hi]
      rw [this]
      exact he.1 _ (List.getElem_mem hi)
    · exact he.1
  · obtain ⟨h1, h2⟩ := h.inBox k hk
    unfold InBox
    rw [hY k hk, show T.lo.getD k 0 = S.lo.getD k 0 from getD_push_lt _ _ _ (hw.lo ▸ hk),
      show T.hi.getD k 0 = S.hi.getD k 0 from getD_push_lt _ _ _ (hw.hi ▸ hk)]
    exact ⟨h1, h2⟩
  · unfold InBox
    rw [show T.lo.getD S.size 0 = lo from getD_push_self _ _ _ hw.lo.symm,
      show T.hi.getD S.size 0 = hi from getD_push_self _ _ _ hw.hi.symm]
    exact ⟨hlo, hhi⟩
  · have ho := h.ordered k hk
    have hq := h.equation k hk
    unfold Ordered at ho
    unfold Equation at hq ⊢
    rw [hkind k hk]
    split at hq
    · trivial
    · next hk1 =>
      rw [hk1] at ho
      have hr : T.row Y k = S.row X k := by
        unfold row entrySum
        rw [hstart k hk.le, hstart (k + 1) hk]
        refine Finset.sum_congr rfl fun e hmem => ?_
        obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hmem
        obtain ⟨h3, h4⟩ := hrow k hk e h2
        rw [h3, h4, signed_congr (ho e h1 h2) fun j hj => hY j (hj.trans hk)]
      rw [hr, hbits, hY k hk,
        show T.constLo.getD k 0 = S.constLo.getD k 0 from getD_push_lt _ _ _ (hw.constLo ▸ hk),
        show T.constHi.getD k 0 = S.constHi.getD k 0 from getD_push_lt _ _ _ (hw.constHi ▸ hk)]
      exact hq
    · next j hkj =>
      rw [hkj] at ho
      simp only at ho ⊢
      rw [hY k hk, hY j (ho.trans hk)]
      exact hq
  · unfold Equation
    rw [hkindn]
    unfold NewEquation at he
    split
    · trivial
    · obtain ⟨h0, h1, h2⟩ := he
      have hr : T.row Y S.size = entriesSum entries X := by
        unfold row
        rw [hstart _ le_rfl, hstop, hw.stop, hkey, hmag, entrySum_append S hw.mag.symm]
        unfold entriesSum
        refine congrArg List.sum (List.map_congr_left fun e hmem => ?_)
        rw [signed_congr (h0 e hmem) hY]
      rw [hr, hbits,
        show T.constLo.getD S.size 0 = constLo from getD_push_self _ _ _ hw.constLo.symm,
        show T.constHi.getD S.size 0 = constHi from getD_push_self _ _ _ hw.constHi.symm]
      exact ⟨h1, h2⟩
    · next j =>
      simp only at he
      rw [hY j he.1]
      exact he.2

/-- The least value over the boxes of a row's entries, negated when `flip` is `1`. -/
def entriesLeast (S : System) (flip : Nat) (entries : List (Nat × Nat)) : Int :=
  entries.foldl (fun c e => c + e.2 * S.least (e.1 ^^^ flip)) 0

theorem entriesLeast_le (h : S.Sat X) {flip : Nat} (hflip : flip = 0 ∨ flip = 1)
    {entries : List (Nat × Nat)} (he : ∀ e ∈ entries, e.1 / 2 < S.size) :
    (S.entriesLeast flip entries : ℝ) ≤ (if flip = 0 then 1 else -1) * entriesSum entries X := by
  unfold entriesLeast entriesSum
  suffices ∀ (l : List (Nat × Nat)) (c : Int), (∀ e ∈ l, e.1 / 2 < S.size) →
      ((l.foldl (fun c e => c + e.2 * S.least (e.1 ^^^ flip)) c : Int) : ℝ) ≤
        c + (if flip = 0 then 1 else -1) * (l.map fun e => (e.2 : ℝ) * signed X e.1).sum by
    simpa using this entries 0 he
  intro l
  induction l with
  | nil => intro c _; simp
  | cons e l ih =>
    intro c hl
    refine (ih _ fun e' h' => hl e' (by simp [h'])).trans ?_
    have hbox := h.inBox _ (hl e (by simp))
    have := mul_le_mul_of_nonneg_left (least_xor_le hflip hbox) (Nat.cast_nonneg (α := ℝ) e.2)
    simp only [List.map_cons, List.sum_cons]
    push_cast
    linarith

end System

end TorchLean.Certificate.Branch
