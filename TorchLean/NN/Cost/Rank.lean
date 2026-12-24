/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Capsule

/-!
# Ranking kernels by evidence, then by predicted time

`Cost.rank table ok cost` orders the rows of a kernel table (`Backend.KernelTable`) that `ok`
admits: by evidence first (a proof before a proved model before a checked kernel,
`KernelEvidence.rank`), then by predicted time (`cost`, in nanoseconds, from `Cost.predict`), a
row without a prediction after every row with one, and the table's order among equals (the sort
is stable). `Cost.pick` is the first row. A run under a spec and `#explain` call it with the
predictions of their chip; the default execution path does not.

The theorems:

- `rank_perm` and `mem_rank`: the ranking holds exactly the admitted rows, each once.
- `rank_sorted`: every row comes before the rows after it in the order above. Hence
  `rank_evidence`, the evidence never gets stronger down the ranking, and `rank_cost`, among rows
  of the same evidence the predicted time never goes down.
- `pick_evidence`: the first row has the evidence `KernelTable.pick` would take, so ranking by
  time never trades a proof for speed; `pick_isSome` says a row is picked exactly where `pick`
  picks one.
-/

@[expose] public section

namespace TorchLean
namespace Cost

open Backend

/-- A predicted time before another: a smaller one first, and no prediction last. -/
def costLE : Option Nat → Option Nat → Bool
  | some a, some b => a ≤ b
  | some _, none => true
  | none, none => true
  | none, some _ => false

/-- **The order of the ranking**: stronger evidence first, then a smaller predicted time. -/
def rankLE (cost : KernelRow → Option Nat) (a b : KernelRow) : Bool :=
  a.evidence.rank < b.evidence.rank ||
    (a.evidence.rank == b.evidence.rank && costLE (cost a) (cost b))

/-- **The admitted rows of a kernel table, ranked**: by evidence, then by predicted time, in
table order among equals. -/
def rank (table : KernelTable) (ok : KernelRow → Bool) (cost : KernelRow → Option Nat) :
    List KernelRow :=
  (table.filter ok).mergeSort (rankLE cost)

/-- The row a node takes: the first of the ranking. -/
def pick (table : KernelTable) (ok : KernelRow → Bool) (cost : KernelRow → Option Nat) :
    Option KernelRow :=
  (rank table ok cost).head?

/-- `costLE` is transitive. -/
theorem costLE_trans {a b c : Option Nat} (h₁ : costLE a b) (h₂ : costLE b c) : costLE a c := by
  cases a <;> cases b <;> cases c <;> simp_all [costLE]; omega

/-- `costLE` is total. -/
theorem costLE_total (a b : Option Nat) : costLE a b || costLE b a := by
  cases a <;> cases b <;> simp [costLE]; omega

/-- `rankLE` is transitive. -/
theorem rankLE_trans (cost : KernelRow → Option Nat) {a b c : KernelRow}
    (h₁ : rankLE cost a b) (h₂ : rankLE cost b c) : rankLE cost a c := by
  simp only [rankLE, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at *
  rcases h₁ with h₁ | ⟨e₁, c₁⟩ <;> rcases h₂ with h₂ | ⟨e₂, c₂⟩
  · exact .inl (by omega)
  · exact .inl (by omega)
  · exact .inl (by omega)
  · exact .inr ⟨e₁.trans e₂, costLE_trans c₁ c₂⟩

/-- `rankLE` is total. -/
theorem rankLE_total (cost : KernelRow → Option Nat) (a b : KernelRow) :
    rankLE cost a b || rankLE cost b a := by
  have h := costLE_total (cost a) (cost b)
  simp only [rankLE, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at *
  rcases Nat.lt_trichotomy a.evidence.rank b.evidence.rank with lt | eq | gt
  · exact .inl (.inl lt)
  · rcases h with h | h
    · exact .inl (.inr ⟨eq, h⟩)
    · exact .inr (.inr ⟨eq.symm, h⟩)
  · exact .inr (.inl gt)

/-- The ranking is the admitted rows, reordered. -/
theorem rank_perm (table : KernelTable) (ok : KernelRow → Bool) (cost : KernelRow → Option Nat) :
    (rank table ok cost).Perm (table.filter ok) :=
  List.mergeSort_perm _ _

/-- A row is ranked exactly when it is in the table and admitted. -/
theorem mem_rank {table : KernelTable} {ok : KernelRow → Bool} {cost : KernelRow → Option Nat}
    {k : KernelRow} : k ∈ rank table ok cost ↔ k ∈ table ∧ ok k = true := by
  rw [(rank_perm table ok cost).mem_iff, List.mem_filter]

/-- Every ranked row comes before the rows after it in the order of `rankLE`. -/
theorem rank_sorted (table : KernelTable) (ok : KernelRow → Bool)
    (cost : KernelRow → Option Nat) :
    (rank table ok cost).Pairwise fun a b => rankLE cost a b = true :=
  List.pairwise_mergeSort (le := rankLE cost) (fun _ _ _ h₁ h₂ => rankLE_trans cost h₁ h₂)
    (rankLE_total cost) _

/-- Down the ranking the evidence never gets stronger: proved rows before checked ones. -/
theorem rank_evidence (table : KernelTable) (ok : KernelRow → Bool)
    (cost : KernelRow → Option Nat) :
    (rank table ok cost).Pairwise fun a b => a.evidence.rank ≤ b.evidence.rank :=
  (rank_sorted table ok cost).imp fun h => by
    simp only [rankLE, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h
    omega

/-- Among rows of the same evidence, the predicted time never goes down. -/
theorem rank_cost (table : KernelTable) (ok : KernelRow → Bool) (cost : KernelRow → Option Nat) :
    (rank table ok cost).Pairwise fun a b =>
      a.evidence.rank = b.evidence.rank → costLE (cost a) (cost b) = true :=
  (rank_sorted table ok cost).imp fun h e => by
    simp only [rankLE, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with h | ⟨-, h⟩
    · omega
    · exact h

/-- A row is picked exactly where `KernelTable.pick` picks one. -/
theorem pick_isSome {table : KernelTable} {ok : KernelRow → Bool}
    {cost : KernelRow → Option Nat} :
    (pick table ok cost).isSome ↔ (table.pick ok).isSome := by
  rw [KernelTable.pick_ok, pick, List.isSome_head?, ne_eq, ← List.isEmpty_iff, List.isEmpty_iff,
    ← List.length_eq_zero_iff, (rank_perm table ok cost).length_eq, List.length_eq_zero_iff,
    List.filter_eq_nil_iff]
  simp

/-- The picked row has the evidence `KernelTable.pick` takes: the strongest the table admits. -/
theorem pick_evidence {table : KernelTable} {ok : KernelRow → Bool}
    {cost : KernelRow → Option Nat} :
    (pick table ok cost).map (·.evidence.rank) = (table.pick ok).map (·.evidence.rank) := by
  unfold pick
  rcases hr : rank table ok cost with _ | ⟨k, rest⟩
  · have : (pick table ok cost).isSome = false := by simp [pick, hr]
    rw [← Bool.not_eq_true, pick_isSome, Bool.not_eq_true, Option.isSome_eq_false_iff,
      Option.isNone_iff_eq_none] at this
    simp [this]
  · obtain ⟨k', hk'⟩ := Option.isSome_iff_exists.mp
      (pick_isSome.mp (by simp [pick, hr] : (pick table ok cost).isSome))
    have hk : k ∈ table ∧ ok k = true := mem_rank.mp (hr ▸ List.mem_cons_self)
    have first : ∀ j ∈ rank table ok cost, k.evidence.rank ≤ j.evidence.rank := by
      have := rank_evidence table ok cost
      rw [hr, List.pairwise_cons] at this
      intro j hj
      rw [hr] at hj
      rcases List.mem_cons.mp hj with rfl | hj
      · exact le_rfl
      · exact this.1 j hj
    have mem' := KernelTable.pick_mem hk'
    have le₁ := KernelTable.pick_best hk' hk.1 hk.2
    have le₂ := first k' (mem_rank.mpr mem')
    simp only [List.head?_cons, Option.map_some, hk', Option.some.injEq]
    omega

end Cost
end TorchLean
