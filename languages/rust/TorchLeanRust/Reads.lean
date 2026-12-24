/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Aeneas
public import TorchLean.Verify.Reading.Basic

/-!
# Reading Rust results

Aeneas translates a Rust function into a Lean function over its own model of Rust's types: machine
integers of each width, `Vec`, slices and arrays as bounded lists, and `Result` for a panic, an
overflow, a failed bounds check or a loop that does not end. TorchLean's reading core
(`TorchLean.Verify.Reading.Basic`) reads Booleans, propositions, pairs, options and functions; this
module adds Aeneas's `Result`, which reads as an `Option`: `some` of the reading of the value it
returns, and `none` when it fails or diverges. The reading of a translated function is therefore a
total function: it has a value, possibly `none`, at every argument. Aeneas's other types, the exits
of a loop body (`ControlFlow`) among them, are structs and enums, read by `rust_reads`
(`TorchLeanRust.Types`).

The lemmas below are the rules for `ok`, `fail`, `div` and `bind`. A reading promises no run: a
function that always fails reads as `fun _ => none`. With a theorem that the reading is `some` on
the inputs a claim assumes, `refines_of_isSome` turns the reading into a refinement of FloatLib's
core that does promise one: on those inputs the function returns, with the value its reading gives.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading FloatLib.Numerics.Refine

/- Inside this namespace `Rel` is the reading relation, not Mathlib's `Rel`. -/
export TorchLean.Reading (Rel)

universe u v u' v'

/-- A result reads as an option: `some` of the reading of the value it returns, and `none` when it
fails (a panic, an overflow, a failed bounds check) or diverges. -/
instance {α : Type u} {α' : Type u'} [Reads α α'] : Reads (Result α) (Option α') :=
  ⟨fun r o => Option.Rel Rel (Option.ofResult r) o⟩

section Result

variable {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} [Reads α α'] [Reads β β']

/-- The option of a result that returns `x` is `some x`. -/
@[simp] theorem ofResult_ok (x : α) : Option.ofResult (Result.ok x) = some x := by
  simp [Option.ofResult]

/-- The option of a failed result is `none`. -/
@[simp] theorem ofResult_fail (e : Error) : Option.ofResult (Result.fail e : Result α) = none := by
  simp [Option.ofResult]

/-- The option of a diverging result is `none`. -/
@[simp] theorem ofResult_div : Option.ofResult (Result.div : Result α) = none := by
  simp [Option.ofResult]

/-- The option of a result is `some x` exactly when the result returns `x`. -/
theorem ofResult_eq_some {r : Result α} {x : α} : Option.ofResult r = some x ↔ r = Result.ok x := by
  cases r with
  | ret y => simp
  | vis e k => simp [Option.ofResult]
  | div => simp

/-- The option of a result is `none` exactly when the result returns no value. -/
theorem ofResult_eq_none {r : Result α} : Option.ofResult r = none ↔ ∀ x, r ≠ Result.ok x := by
  cases r with
  | ret y => simp
  | vis e k => simp [Option.ofResult]
  | div => simp

/-- The option of a sequence of two results is the sequence of their options. -/
theorem ofResult_bind (m : Result α) (k : α → Result β) :
    Option.ofResult (Std.bind m k) = (Option.ofResult m).bind fun x => Option.ofResult (k x) := by
  cases m with
  | ret x => simp
  | vis e k' => simp [Option.ofResult]
  | div => simp

/-- A result reads as an option when its own option does, value by value. -/
theorem rel_result_iff {r : Result α} {o : Option α'} :
    Rel r o ↔ Option.Rel Rel (Option.ofResult r) o :=
  Iff.rfl

/-- A result reads as `some x'` exactly when it returns a value read as `x'`. -/
theorem rel_some_iff {r : Result α} {x' : α'} :
    Rel r (some x') ↔ ∃ x, r = Result.ok x ∧ Rel x x' := by
  rw [rel_result_iff]
  constructor
  · intro h
    generalize ho : Option.ofResult r = o at h
    cases h with
    | some hx => exact ⟨_, ofResult_eq_some.mp ho, hx⟩
  · rintro ⟨x, rfl, hx⟩
    rw [ofResult_ok]
    exact Option.Rel.some hx

/-- A result reads as `none` exactly when it returns no value. -/
theorem rel_none_iff {r : Result α} : Rel r (none : Option α') ↔ ∀ x, r ≠ Result.ok x := by
  rw [rel_result_iff, ← ofResult_eq_none]
  constructor
  · intro h
    generalize ho : Option.ofResult r = o at h
    cases h
    rfl
  · intro h
    rw [h]
    exact Option.Rel.none

/-- A returned value reads as `some` of its reading. -/
theorem Rel.ok : Rel (Result.ok : α → Result α) (some : α' → Option α') := by
  intro x x' hx
  rw [rel_result_iff, ofResult_ok]
  exact Option.Rel.some hx

/-- A failure reads as `none`. -/
theorem Rel.fail (e : Error) : Rel (Result.fail e : Result α) (none : Option α') := by
  rw [rel_result_iff, ofResult_fail]
  exact Option.Rel.none

/-- A divergence reads as `none`. -/
theorem Rel.div : Rel (Result.div : Result α) (none : Option α') := by
  rw [rel_result_iff, ofResult_div]
  exact Option.Rel.none

/-- A sequence of two results reads as the sequence of their readings. -/
theorem Rel.bind : Rel (Std.bind : Result α → (α → Result β) → Result β)
    (Option.bind : Option α' → (α' → Option β') → Option β') := by
  intro m m' hm k k' hk
  rw [rel_result_iff] at hm
  rw [rel_result_iff, ofResult_bind]
  generalize Option.ofResult m = o at hm
  cases hm with
  | some hx => exact hk hx
  | none => exact Option.Rel.none

/-- **A reading promises a run where it is `some`.** If `f` reads as `f'`, and `f'` is `some` at
every argument that meets the assumption `P` (a theorem `∀ x', P x' → (f' x').isSome`), then `f`
returns on every argument whose reading meets `P`, with a value read as the one `f'` gives: `f`
refines `f'`, as a relation of allowed results, under the readings that meet `P`, at the level
"returns a value read as" (`rel_some_iff`). The reading alone promises no run. For a function of
several arguments, apply this to `Rel.app hf ha` at the arguments before the last. -/
theorem refines_of_isSome {f : α → Result β} {f' : α' → Option β'} (hf : Rel f f')
    {P : α' → Prop} (hsome : ∀ x', P x' → (f' x').isSome) :
    Refines (fun x x' => Rel x x' ∧ P x') (fun r y' => Rel r (some y')) (Spec.fn f)
      (fun x' y' => f' x' = some y') := by
  rintro x x' ⟨hx, hP⟩ _ rfl
  obtain ⟨y', hy'⟩ := Option.isSome_iff_exists.mp (hsome x' hP)
  have h : Rel (f x) (f' x') := hf hx
  rw [hy'] at h
  exact ⟨y', hy', h⟩

end Result

end TorchLean.Rust
