/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Derive
import all Init.Internal.Order.Basic

/-!
# Reading control flow

The readings of what every translated function is built from, tagged `reading` for
`rust_reads`:

- the `Result` monad: `ok` and `pure` read as `some`, `fail` as `none`, a sequence
  `do let x ← m; k x` as the sequence of the readings in `Option`, and `massert c` as `some ()`
  when the reading of `c` holds;
- `if c then t else e` reads as the `if` of the readings, and `¬`, `∧`, `∨`, `decide`, `=` on
  Booleans and the Boolean operations as themselves;
- pairs, `Option` and `ControlFlow`: their constructors, projections and the `casesOn` that a
  `match` on them compiles to, read by `rust_reads` as every struct and enum is;
- a loop: Aeneas's `loop body x` runs `body` from `x` while it returns `cont`, and reads as
  `Rust.loop` on the reading of `body`, the same iteration in `Option` (`loop_reads`). Both are
  least fixed points, so the reading is `none` exactly when an iteration fails or the loop does
  not end.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std TorchLean.Reading

universe u v w u' v' w'

section Monad

variable {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} [Reads α α'] [Reads β β']

/-- A result reads as `o` when each returns a value exactly when the other does, with the reading
of the one for the other. -/
theorem rel_result_of {r : Result α} {o : Option α'}
    (ok : ∀ x, r = Result.ok x → ∃ x', o = some x' ∧ Rel x x')
    (some : ∀ x', o = some x' → ∃ x, r = Result.ok x ∧ Rel x x') : Rel r o := by
  cases o with
  | none =>
    refine rel_none_iff.mpr fun x hx => ?_
    obtain ⟨x', hx', -⟩ := ok x hx
    cases hx'
  | some x' => exact rel_some_iff.mpr (some x' rfl)

/-- The reading of a result that returns `x` is `some` of a reading of `x`. -/
theorem rel_ok_iff {x : α} {o : Option α'} :
    Rel (Result.ok x) o ↔ ∃ x', o = some x' ∧ Rel x x' := by
  constructor
  · intro h
    cases o with
    | none => exact absurd rfl (rel_none_iff.mp h x)
    | some x' =>
      obtain ⟨y, hy, hx⟩ := rel_some_iff.mp h
      cases Result.ok_injective hy
      exact ⟨x', rfl, hx⟩
  · rintro ⟨x', rfl, hx⟩
    exact Rel.ok hx

attribute [reading] Rel.ok Rel.fail Rel.bind

/-- A value lifted into `Result` reads as `some` of its reading. -/
@[reading] theorem lift_reads : Rel (Std.lift : α → Result α) (some : α' → Option α') :=
  Rel.ok

end Monad

section MonadClass

variable {α β : Type u} {α' : Type u'} {β' : Type v'} [Reads α α'] [Reads β β']

/-- `pure x` in `Result` reads as `some` of the reading of `x`. -/
@[reading] theorem pure_reads : Rel (Pure.pure : α → Result α) (some : α' → Option α') :=
  Rel.ok

/-- `m >>= k` in `Result` reads as the sequence of the readings. -/
@[reading] theorem bind_class_reads :
    Rel (Bind.bind : Result α → (α → Result β) → Result β)
      (Option.bind : Option α' → (α' → Option β') → Option β') :=
  Rel.bind

end MonadClass

section Conditions

variable {α : Sort u} {α' : Sort u'} [Reads α α']

/-- `if c then t else e` reads as the `if` of the readings. -/
@[reading] theorem ite_reads {c c' : Prop} [Decidable c] [Decidable c'] (hc : Rel c c')
    {t e : α} {t' e' : α'} (ht : Rel t t') (he : Rel e e') :
    Rel (ite c t e) (ite c' t' e') := by
  have hc : c ↔ c' := hc
  by_cases h : c
  · rwa [ite_eq_left h, ite_eq_left (hc.mp h)]
  · rwa [ite_eq_right h, ite_eq_right (mt hc.mpr h)]

/-- `¬ c` reads as the negation of the reading of `c`. -/
@[reading] theorem not_reads : Rel Not Not :=
  fun _ _ h => not_congr h

/-- `c ∧ d` reads as the conjunction of the readings. -/
@[reading] theorem and_reads : Rel And And :=
  fun _ _ hc _ _ hd => and_congr hc hd

/-- `c ∨ d` reads as the disjunction of the readings. -/
@[reading] theorem or_reads : Rel Or Or :=
  fun _ _ hc _ _ hd => or_congr hc hd

/-- `True` reads as itself. -/
@[reading] theorem true_reads : Rel True True :=
  Iff.rfl

/-- `False` reads as itself. -/
@[reading] theorem false_reads : Rel False False :=
  Iff.rfl

/-- `decide c` reads as `decide` of the reading of `c`. -/
@[reading] theorem decide_reads {c c' : Prop} [Decidable c] [Decidable c'] (hc : Rel c c') :
    Rel (decide c) (decide c') :=
  decide_eq_decide.mpr hc

/-- An assertion reads as `some ()` when the reading of its condition holds. -/
@[reading] theorem massert_reads {c c' : Prop} [Decidable c] [Decidable c'] (hc : Rel c c') :
    Rel (massert c) (if c' then some () else none) := by
  have hc : c ↔ c' := hc
  unfold massert
  by_cases h : c
  · rw [ite_eq_left h, ite_eq_left (hc.mp h)]
    exact Rel.ok rfl
  · rw [ite_eq_right h, ite_eq_right (mt hc.mpr h)]
    exact Rel.fail _

/-- `()` reads as itself. -/
@[reading] theorem unit_reads : Rel () () :=
  rfl

/-- `true` reads as itself. -/
@[reading] theorem bool_true_reads : Rel true true :=
  rfl

/-- `false` reads as itself. -/
@[reading] theorem bool_false_reads : Rel false false :=
  rfl

/-- Equality of Booleans reads as itself. -/
@[reading] theorem bool_eq_reads : Rel (Eq : Bool → Bool → Prop) Eq := by
  rintro _ _ rfl _ _ rfl
  exact Iff.rfl

/-- `b && c` reads as itself. -/
@[reading] theorem bool_and_reads : Rel and and := by
  rintro _ _ rfl _ _ rfl
  rfl

/-- `b || c` reads as itself. -/
@[reading] theorem bool_or_reads : Rel or or := by
  rintro _ _ rfl _ _ rfl
  rfl

/-- `!b` reads as itself. -/
@[reading] theorem bool_not_reads : Rel not not := by
  rintro _ _ rfl
  rfl

end Conditions

/-! ## Pairs, options and the exits of a loop body

Their readings are the ones `rust_reads` gives every struct and enum (`TorchLeanRust.Types`):
TorchLean's core reads pairs and options, and a loop body's exit reads by the relation
`ControlFlow.Rel`, its constructors relating `cont` to `cont` and `done` to `done`. The names below
are those readings, stated as before. -/

rust_reads Prod
rust_reads Option
rust_reads ControlFlow

section Data

variable {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} {γ : Sort w} {γ' : Sort w'}
  [Reads α α'] [Reads β β'] [Reads γ γ']

/-- A pair reads as the pair of the readings (`Prod.mk.reads`). -/
theorem pair_reads : Rel (Prod.mk : α → β → α × β) (Prod.mk : α' → β' → α' × β') :=
  Prod.mk.reads

/-- The first component of a pair reads as the first component of its reading. -/
theorem fst_reads : Rel (Prod.fst : α × β → α) (Prod.fst : α' × β' → α') :=
  Prod.fst.reads

/-- The second component of a pair reads as the second component of its reading. -/
theorem snd_reads : Rel (Prod.snd : α × β → β) (Prod.snd : α' × β' → β') :=
  Prod.snd.reads

/-- A `match` on a pair reads as its branch at the components of the reading. -/
theorem pair_casesOn_reads :
    Rel (Prod.casesOn (motive := fun _ => γ) : α × β → (α → β → γ) → γ)
      (fun (p : α' × β') (branch : α' → β' → γ') => branch p.1 p.2) :=
  fun _ _ hp _ _ hbranch => Prod.casesOn.reads hp hbranch

/-- Aeneas's `uncurry f`, a function of a pair, reads as the reading of `f` at the components. -/
@[reading] theorem uncurry_reads :
    Rel (Std.uncurry : (α → β → γ) → α × β → γ)
      (fun (f : α' → β' → γ') (p : α' × β') => f p.1 p.2) := by
  rintro f f' hf ⟨a, b⟩ p' hp
  exact hf hp.1 hp.2

/-- `some x` reads as `some` of the reading of `x`. -/
theorem some_reads : Rel (some : α → Option α) (some : α' → Option α') :=
  Option.some.reads

/-- `none` reads as `none`. -/
theorem none_reads : Rel (none : Option α) (none : Option α') :=
  Option.none.reads

/-- A `match` on an option reads as the `match` on its reading. -/
theorem option_casesOn_reads :
    Rel (Option.casesOn (motive := fun _ => γ) : Option α → γ → (α → γ) → γ)
      (fun (o : Option α') (none : γ') (some : α' → γ') =>
        match o with
        | .none => none
        | .some x => some x) := by
  intro _ o' ho _ _ hn _ _ hs
  have h := Option.casesOn.reads ho hn hs
  cases o' <;> exact h

/-- `cont x`, the exit of a loop body that continues, reads as `cont` of the reading of `x`. -/
theorem cont_reads :
    Rel (ControlFlow.cont : α → ControlFlow α β) (ControlFlow.cont : α' → ControlFlow α' β') :=
  ControlFlow.cont.reads

/-- `done y`, the exit of a loop body that breaks, reads as `done` of the reading of `y`. -/
theorem done_reads :
    Rel (ControlFlow.done : β → ControlFlow α β) (ControlFlow.done : β' → ControlFlow α' β') :=
  ControlFlow.done.reads

/-- A `match` on the exit of a loop body reads as the `match` on its reading. -/
theorem controlFlow_casesOn_reads :
    Rel (ControlFlow.casesOn (motive := fun _ => γ) :
        ControlFlow α β → (α → γ) → (β → γ) → γ)
      (fun (c : ControlFlow α' β') (cont : α' → γ') (done : β' → γ') =>
        match c with
        | .cont x => cont x
        | .done y => done y) := by
  intro _ c' hc _ _ hk _ _ hd
  have h := ControlFlow.casesOn.reads hc hk hd
  cases c' <;> exact h

end Data

section Loop

variable {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} [Reads α α'] [Reads β β']

/-- The loop of readings: run `body` from `x` while it returns `cont`, and return the value of its
first `done`. It is `none` when an iteration is `none`, and when the iteration does not end (it is
the least fixed point of its equation `loop.eq_1`). -/
def loop (body : α → Option (ControlFlow α β)) (x : α) : Option β :=
  match body x with
  | some (.cont x) => loop body x
  | some (.done y) => some y
  | none => none
partial_fixpoint

unseal Result in
/-- "Every value the result returns satisfies `Q`" is admissible: the least upper bound of a chain
of results returns `y` only if a result of the chain does. -/
theorem admissible_ok (Q : β → Prop) :
    Lean.Order.admissible fun r : Result β => ∀ y, r = Result.ok y → Q y := by
  intro chain isChain all y hy
  exact all _ (Data.Coinductive.ITree.csup_ret_mem isChain hy) y rfl

/-- A loop that returns reads as a loop of readings that returns. -/
theorem loop_ok {body : α → Result (ControlFlow α β)} {body' : α' → Option (ControlFlow α' β')}
    (hbody : Rel body body') (x : α) (y : β) (h : Std.loop body x = Result.ok y) (x' : α')
    (hx : Rel x x') : ∃ y', loop body' x' = some y' ∧ Rel y y' := by
  refine Std.loop.fixpoint_induct body
    (fun f => ∀ x y, f x = Result.ok y →
      ∀ x', Rel x x' → ∃ y', loop body' x' = some y' ∧ Rel y y')
    (Lean.Order.admissible_pi _ fun x =>
      Lean.Order.admissible_apply
        (fun x r => ∀ y, r = Result.ok y →
          ∀ x', Rel x x' → ∃ y', loop body' x' = some y' ∧ Rel y y') x (admissible_ok _))
    ?_ x y h x' hx
  intro f ih x y h x' hx
  have hstep : Rel (body x) (body' x') := hbody hx
  cases hr : body x with
  | ret r =>
    rw [hr] at hstep
    obtain ⟨r', hr', hrr⟩ := rel_ok_iff.mp hstep
    simp only [hr, bind_ok] at h
    rw [loop.eq_1, hr']
    cases hrr with
    | cont hx => exact ih _ _ h _ hx
    | done hy =>
      cases Result.ok_injective h
      exact ⟨_, rfl, hy⟩
  | vis e k => simp [hr] at h
  | div => simp [hr] at h

/-- A loop of readings that returns is the reading of a loop that returns. -/
theorem loop_some {body : α → Result (ControlFlow α β)} {body' : α' → Option (ControlFlow α' β')}
    (hbody : Rel body body') (x' : α') (y' : β') (h : loop body' x' = some y') (x : α)
    (hx : Rel x x') : ∃ y, Std.loop body x = Result.ok y ∧ Rel y y' := by
  refine loop.partial_correctness body'
    (fun x' y' => ∀ x, Rel x x' → ∃ y, Std.loop body x = Result.ok y ∧ Rel y y') ?_ x' y' h x hx
  intro f ih x' y' h x hx
  have hstep : Rel (body x) (body' x') := hbody hx
  cases hr' : body' x' with
  | none =>
    rw [hr'] at h
    simp at h
  | some r' =>
    rw [hr'] at hstep h
    obtain ⟨r, hr, hrr⟩ := rel_some_iff.mp hstep
    rw [Std.loop.eq_1, hr, bind_ok]
    cases hrr with
    | cont hx => exact ih _ _ h _ hx
    | done hy =>
      cases h
      exact ⟨_, rfl, hy⟩

/-- Aeneas's `loop body x` reads as the loop of the reading of `body` from the reading of `x`. -/
@[reading] theorem loop_reads :
    Rel (Std.loop : (α → Result (ControlFlow α β)) → α → Result β)
      (loop : (α' → Option (ControlFlow α' β')) → α' → Option β') :=
  fun _ _ hbody x x' hx =>
    rel_result_of (fun y hy => loop_ok hbody x y hy x' hx)
      (fun y' hy' => loop_some hbody x' y' hy' x hx)

end Loop

end TorchLean.Rust
