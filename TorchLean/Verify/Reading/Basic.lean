/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Refine.Basic

/-!
# Readings of translated code

A translator that turns programs of another language into Lean functions models that language's
types in Lean: machine integers as bounded values, containers as bounded lists, a failure as a
value. `Reads ρ τ` names the type `τ` in which the values of such a model type `ρ` are read, and
`Rel x y` says that `y` is the reading of `x`:

- `Bool`, `Unit` and a proposition read as themselves, a proposition up to `↔`;
- a pair and an `Option` read componentwise;
- a function reads as a function that takes readings to readings.

The class is the index of a logical relation, and `Rel.app` and `Rel.lam` are its rules for an
application and a `fun`. A language package adds the instances of its model's types and the
readings of its primitives, tagged `reading`, and `TorchLean.Verify.Reading.Derive` reads a whole
translated definition with them. The Rust bridge in `languages/rust` is one such package.

At function types a reading is a refinement of FloatLib's one core: `Reading.rel_fn_iff` proves that
`Rel f g` is `Refines Rel Rel (Spec.fn f) (Spec.fn g)`, so every theorem `Rel f f.spec` that the
reader proves is a refinement, and composes with the others by `Refines.trans`.
-/

@[expose] public section

namespace TorchLean.Reading

open FloatLib.Numerics.Refine

universe u v u' v'

/-- Values of the type `ρ` of a translated program's model are read as values of `τ`. `τ` is
determined by `ρ`. -/
class Reads (ρ : Sort u) (τ : outParam (Sort v)) where
  /-- `Rel x y`: `y` is the reading of `x`. -/
  Rel : ρ → τ → Prop

export Reads (Rel)

/-- A proposition reads as an equivalent one. -/
instance : Reads Prop Prop := ⟨Iff⟩

/-- A Boolean reads as itself. -/
instance : Reads Bool Bool := ⟨Eq⟩

/-- The unit value reads as itself. -/
instance : Reads Unit Unit := ⟨Eq⟩

/-- A function reads as a function that takes a reading of each argument to a reading of the
result. -/
instance {α : Sort u} {α' : Sort u'} {β : Sort v} {β' : Sort v'} [Reads α α'] [Reads β β'] :
    Reads (α → β) (α' → β') :=
  ⟨fun f g => ∀ ⦃a a'⦄, Rel a a' → Rel (f a) (g a')⟩

/-- A pair reads componentwise. -/
instance {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} [Reads α α'] [Reads β β'] :
    Reads (α × β) (α' × β') :=
  ⟨fun p q => Rel p.1 q.1 ∧ Rel p.2 q.2⟩

/-- An option reads as the option of the reading of its value. -/
instance {α : Type u} {α' : Type u'} [Reads α α'] : Reads (Option α) (Option α') :=
  ⟨Option.Rel Rel⟩

section Structural

variable {α : Sort u} {α' : Sort u'} {β : Sort v} {β' : Sort v'} [Reads α α'] [Reads β β']

/-- A function applied to an argument reads as the reading of the function applied to the reading
of the argument. -/
theorem Rel.app {f : α → β} {f' : α' → β'} {a : α} {a' : α'} (hf : Rel f f') (ha : Rel a a') :
    Rel (f a) (f' a') :=
  hf ha

/-- A function reads as `f'` when it takes every value with a reading to a value read by `f'`. -/
theorem Rel.lam {f : α → β} {f' : α' → β'} (h : ∀ a a', Rel a a' → Rel (f a) (f' a')) :
    Rel f f' :=
  fun a a' ha => h a a' ha

end Structural

/-- **A reading is a refinement.** At function types, `Rel f g` is the refinement of the function
`g` by the function `f` under the readings of the arguments, at the readings of the results, so
every theorem `Rel f f.spec` is an instance of FloatLib's refinement core. -/
theorem rel_fn_iff {α : Type u} {α' : Type u'} {β : Type v} {β' : Type v'} [Reads α α'] [Reads β β']
    {f : α → β} {g : α' → β'} : Rel f g ↔ Refines Rel Rel (Spec.fn f) (Spec.fn g) :=
  Refines.fn_iff.symm

end TorchLean.Reading
