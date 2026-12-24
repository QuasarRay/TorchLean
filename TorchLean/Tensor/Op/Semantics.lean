/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Choice
public import FloatLib.Numerics.Refine.Level

/-!
# The allowed results of an operator

An operator semantics at a scalar `α` (`Op.Semantics α`) gives, for every registered operator, the
outputs it allows on erased inputs, as a FloatLib `Spec`. `S ≤ S'` when `S` refines `S'` to the
bits at every operator (FloatLib's `Refines Eq Level.bits`): every output `S` allows, `S'` allows.
Four builders give every semantics here:

- `Op.invokeSpec`, the operator table's: each operator's checked invocation (`Op.invoke`);
- `Op.allowed C`, under a set of choices `C`: the outputs of the operator run at a choice that `C`
  admits at it (`Op.invokeAt`);
- `Op.allowedWith fused C`, the same with the accumulate and fma coordinates of the choices read:
  at a plain choice (`Op.Choice.plain`: partial sums in the result's format, every product
  rounded) the run at the choice, and at any other choice `c` the outputs `fused c` allows;
- `Op.Semantics.relax near S`: each output of `S` relaxed to the outputs `near` relates to it.

`Op.allowed` is monotone in the choices (`Op.allowed_monotone`), and `Op.allowed_iff` says what an
allowed result is: the forward values of the rule of the operator at an admitted choice, on inputs
that read at its ports and pass the rule's value check. The table's semantics is below
`Op.allowed C` for every `C` that admits the own choice of each operator that passes its check
(`Op.invokeSpec_le_allowed`), such as the orders of any rule that set only orders
(`Op.invokeSpec_le_allowed_orderChoices`). The invocation of an operator at any choice refines the
operator under the orders `anyStart` admits (`Op.refines_allowed_withChoice`).

`Op.allowedWith` restricted to the plain choices is `Op.allowed` (`Op.allowedWith_plain`), whatever
`fused` is, and it is `Op.allowed` where `fused c` is the run at `c` (`Op.allowedWith_invokeAt`), so
nothing stated with `Op.allowed` changes. It is monotone in the choices and in `fused`
(`Op.allowedWith_mono`), and the table's semantics is below it under every `C` that admits the own
choice of each operator that passes its check (`Op.invokeSpec_le_allowedWith`): an operator's own
choice is plain. `fused` reads how the reductions of an operator may compute at a choice that keeps
partial sums in other formats or fuses products: the relational families
`Tensor.ReduceOrder.familyRel` with the step `Tensor.ReduceOrder.accumulate` for sums, and
`FusedDot.Dot.family` for dot products whose products may be fused, which `Op.dotSpec`
(`TorchLean/Tensor/Op/Dot.lean`) reads at `Op.contract` and `Op.matmul`.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics.Refine (Spec Refines Level.bits)

/-- The spec of a function into `Except`: on `a` it allows `b` exactly when `f a = .ok b`, and
nothing where `f` fails. -/
def Except.spec {ε α β : Type*} (f : α → Except ε β) : Spec α β := fun a b => f a = .ok b

variable {α : Type} [Storage α] {ins outs : List Port}

/-- An operator semantics at the scalar `α`: for every registered operator, the outputs it allows
on erased inputs. -/
structure Op.Semantics (α : Type) [Storage α] where
  /-- The outputs allowed at each operator, on erased inputs. -/
  allows : ∀ {ins outs : List Port}, Op ins outs →
    Spec (List (ErasedValue α)) (List (ErasedValue α))

/-- A semantics is read as its relations `Op.Semantics.allows`. -/
instance : CoeFun (Op.Semantics α) fun _ => ∀ {ins outs : List Port}, Op ins outs →
    Spec (List (ErasedValue α)) (List (ErasedValue α)) :=
  ⟨Op.Semantics.allows⟩

/-- `S ≤ S'`: at every operator `S` refines `S'` to the bits, so `S'` allows every output that `S`
allows. -/
instance : Preorder (Op.Semantics α) where
  le S S' := ∀ (ins outs : List Port) (op : Op ins outs), Refines Eq Level.bits (S op) (S' op)
  le_refl S := fun _ _ op => Refines.refl (S op)
  le_trans _ _ _ h h' := fun _ _ op =>
    ((h _ _ op).trans (h' _ _ op)).mono (fun a _ h => ⟨a, rfl, h⟩) fun _ _ ⟨_, h, h'⟩ => h.trans h'

/-- `S` with every output relaxed to the outputs that `near` relates to an output `S` allows. -/
def Op.Semantics.relax (near : List (ErasedValue α) → List (ErasedValue α) → Prop)
    (S : Op.Semantics α) : Op.Semantics α :=
  ⟨fun op xs ys => ∃ ys', S op xs ys' ∧ near ys ys'⟩

/-- A reflexive relaxation allows every output it relaxes. -/
theorem Op.Semantics.le_relax {near : List (ErasedValue α) → List (ErasedValue α) → Prop}
    (h : ∀ ys, near ys ys) (S : Op.Semantics α) : S ≤ S.relax near :=
  fun _ _ _ => Refines.of_le fun _ ys hs => ⟨ys, hs, h ys⟩

/-- Relaxing a larger semantics by a coarser relation allows more. -/
theorem Op.Semantics.relax_mono {near near' : List (ErasedValue α) → List (ErasedValue α) → Prop}
    (hn : ∀ a b, near a b → near' a b) {S S' : Op.Semantics α} (h : S ≤ S') :
    S.relax near ≤ S'.relax near' :=
  fun _ _ op => Refines.of_le fun _ ys ⟨ys', hs, hy⟩ =>
    let ⟨_, hs', hb⟩ := h _ _ op rfl hs
    ⟨ys', hb ▸ hs', hn ys ys' hy⟩

variable [Context α] [Op.Capabilities α]

/-- The operator table's semantics: each operator's checked invocation (`Op.invoke`). -/
def Op.invokeSpec : Op.Semantics α := ⟨fun op => Except.spec fun xs => op.invoke (.ok xs)⟩

/-- **The allowed results of an operator under the choices `C`**: on erased inputs, the outputs of
the operator run at a choice that `C` admits at it (`Op.invokeAt`). -/
def Op.allowed (C : Op.Choices) : Op.Semantics α :=
  ⟨fun op xs ys => ∃ c, C op c ∧ op.invokeAt c xs = .ok ys⟩

/-- More choices allow more results, at every operator. -/
theorem Op.allowed_monotone : Monotone (Op.allowed (α := α)) := fun _ _ h _ _ op =>
  Refines.of_le fun _ _ ⟨c, hc, hrun⟩ => ⟨c, h _ _ op c hc, hrun⟩

/-- **What an allowed result is**: the forward values of the rule of the operator at a choice that
`C` admits, at which the operator passes `Op.check` in the left fold, on inputs that read at its
ports and pass the rule's value check. -/
theorem Op.allowed_iff {C : Op.Choices} {op : Op ins outs} {xs ys : List (ErasedValue α)} :
    Op.allowed C op xs ys ↔ ∃ c vs rule, C op c ∧
      (op.withChoice c).withLeftFold.check = .ok () ∧ Port.Values.ofErased ins xs = .ok vs ∧
      (op.withChoice c).rule? (α := α) = some rule ∧ rule.validate vs = .ok () ∧
      ys = Port.Values.toErased outs (rule.forward vs) := by
  simp only [Op.allowed, Op.invokeAt_eq_ok_iff]
  exact ⟨fun ⟨c, hc, vs, rule, h⟩ => ⟨c, vs, rule, hc, h⟩,
    fun ⟨c, vs, rule, hc, h⟩ => ⟨c, hc, vs, rule, h⟩⟩

/-- The table's semantics allows only what `Op.allowed C` allows, for every `C` that admits, at each
operator that passes `Op.check`, a choice that keeps the operator as it is: its own choice
(`Op.invokeSpec_le_allowed`) or the empty one (`Op.withChoice_empty`). -/
theorem Op.invokeSpec_le_allowed_of_keeps {C : Op.Choices}
    (hC : ∀ {ins outs : List Port} (op : Op ins outs), op.check = .ok () →
      ∃ c, C op c ∧ op.withChoice c = op) :
    (Op.invokeSpec : Op.Semantics α) ≤ Op.allowed C := fun _ _ op => Refines.of_le fun _ _ h => by
  obtain ⟨_, _, _, hc, -⟩ := Op.invoke_eq_ok h
  obtain ⟨c, hcC, hkeep⟩ := hC op hc
  exact ⟨c, hcC, by rwa [Op.invokeAt_eq_invoke (by rwa [hkeep]), hkeep]⟩

/-- The table's semantics allows only what `Op.allowed C` allows, for every `C` that admits the
own choice of each operator that passes `Op.check`. -/
theorem Op.invokeSpec_le_allowed {C : Op.Choices}
    (hC : ∀ {ins outs : List Port} (op : Op ins outs), op.check = .ok () → C op op.ownChoice) :
    (Op.invokeSpec : Op.Semantics α) ≤ Op.allowed C :=
  Op.invokeSpec_le_allowed_of_keeps fun op hc => ⟨_, hC op hc, Op.withChoice_ownChoice op⟩

/-- The table's semantics allows only what the orders of any rule allow, every schedule kept. -/
theorem Op.invokeSpec_le_allowed_orderChoices (r : Op.OrderRule) :
    (Op.invokeSpec : Op.Semantics α) ≤ Op.allowed r.orderChoices :=
  Op.invokeSpec_le_allowed fun _ hc => r.orderChoices_own hc

/-- The invocation of an operator at any choice returns only results that the operator allows
under the orders `anyStart` admits: every member of the order family is a member of them. -/
theorem Op.refines_allowed_withChoice (op : Op ins outs) (c : Op.Choice) :
    Refines Eq Level.bits (Op.invokeSpec (α := α) (op.withChoice c))
      (Op.allowed Op.OrderRule.anyStart.choices op) := Refines.of_le fun _ _ h => by
  obtain ⟨_, _, _, hc, -⟩ := Op.invoke_eq_ok h
  exact ⟨c, Op.OrderRule.admits_anyStart.2 hc, by rwa [Op.invokeAt_eq_invoke hc]⟩

/-! ## Accumulation and contraction -/

/-- Whether a choice keeps the partial sums of its reductions in the format of the result and
rounds every product: its accumulate coordinate is empty and its fma coordinate off. These are the
choices `Op.invokeAt` computes. -/
def Op.Choice.plain (c : Op.Choice) : Bool := c.accumulate.isEmpty && !c.fma

/-- The plain choices `C` admits. -/
def Op.Choices.plain (C : Op.Choices) : Op.Choices := ⟨fun op c => C op c ∧ c.plain = true⟩

/-- The plain choices of `C` are among those of `C`. -/
theorem Op.Choices.plain_le (C : Op.Choices) : C.plain ≤ C := fun _ _ _ _ h => h.1

/-- **The allowed results with free accumulation and contraction.** Under the choices `C`: at a
plain choice `c` that `C` admits, the outputs of the operator run at `c`, as `Op.allowed`; at any
other choice `c` that `C` admits, the outputs `fused c` allows, the reading of the accumulate and
fma coordinates of `c`. -/
def Op.allowedWith (fused : Op.Choice → Op.Semantics α) (C : Op.Choices) : Op.Semantics α :=
  ⟨fun op xs ys => ∃ c, C op c ∧
    if c.plain = true then op.invokeAt c xs = .ok ys else fused c op xs ys⟩

/-- **Restricted to the plain choices, the builder is `Op.allowed`**, whatever `fused` is. -/
theorem Op.allowedWith_plain (fused : Op.Choice → Op.Semantics α) (C : Op.Choices) :
    Op.allowedWith fused C.plain = Op.allowed C.plain := by
  show Op.Semantics.mk _ = Op.Semantics.mk _
  congr
  funext ins outs op xs ys
  exact propext ⟨fun ⟨c, hc, h⟩ => ⟨c, hc, by simpa only [hc.2, ↓reduceIte] using h⟩,
    fun ⟨c, hc, h⟩ => ⟨c, hc, by simpa only [hc.2, ↓reduceIte] using h⟩⟩

/-- Read as the run at the choice, the coordinates change nothing: the builder is `Op.allowed`. -/
theorem Op.allowedWith_invokeAt (C : Op.Choices) :
    Op.allowedWith (fun c => ⟨fun op xs ys => op.invokeAt c xs = .ok ys⟩) C =
      (Op.allowed C : Op.Semantics α) := by
  show Op.Semantics.mk _ = Op.Semantics.mk _
  congr
  funext ins outs op xs ys
  exact propext ⟨fun ⟨c, hc, h⟩ => ⟨c, hc, by split at h <;> exact h⟩,
    fun ⟨c, hc, h⟩ => ⟨c, hc, by split <;> exact h⟩⟩

/-- More choices, and a reading that allows more at every choice, allow more results. -/
theorem Op.allowedWith_mono {fused fused' : Op.Choice → Op.Semantics α} {C C' : Op.Choices}
    (hf : ∀ c, fused c ≤ fused' c) (hC : C ≤ C') :
    Op.allowedWith fused C ≤ Op.allowedWith fused' C' :=
  fun _ _ op => Refines.of_le fun xs ys ⟨c, hc, h⟩ => ⟨c, hC _ _ op c hc, by
    split
    · next hp => simpa only [hp, ↓reduceIte] using h
    · next hp =>
      simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
      obtain ⟨_, h', rfl⟩ := hf c _ _ op rfl h
      exact h'⟩

/-- The plain choices of `C` allow only what the builder allows under `C`. -/
theorem Op.allowed_plain_le_allowedWith (fused : Op.Choice → Op.Semantics α) (C : Op.Choices) :
    Op.allowed C.plain ≤ Op.allowedWith fused C := by
  rw [← Op.allowedWith_plain fused C]
  exact Op.allowedWith_mono (fun _ => le_refl _) C.plain_le

/-- The table's semantics allows only what the builder allows under every `C` that admits the own
choice of each operator that passes `Op.check`: an operator's own choice is plain. -/
theorem Op.invokeSpec_le_allowedWith (fused : Op.Choice → Op.Semantics α) {C : Op.Choices}
    (hC : ∀ {ins outs : List Port} (op : Op ins outs), op.check = .ok () → C op op.ownChoice) :
    (Op.invokeSpec : Op.Semantics α) ≤ Op.allowedWith fused C :=
  le_trans (Op.invokeSpec_le_allowed (C := C.plain) fun op hc => ⟨hC op hc, rfl⟩)
    (Op.allowed_plain_le_allowedWith fused C)

end TorchLean
