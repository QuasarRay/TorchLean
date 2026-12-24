/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Program

/-!
# Retyping a typed program

`IR.Program.retype σ p` is the program `p` computed in the element types `σ` chooses, with a
conversion inserted wherever a step then reads a value of another type. For every program `p` and
every choice `σ : Nat → Option DType`:

* a step that computes at a scalar of its own and has one (an input, a constant, an operator
  other than a custom operation, a pullback; `Step.retypes`) takes the scalar `σ i` where it is
  given, and keeps its own where it is not;
* an assertion takes the new scalar of the value it passes on, where its port carries one;
* every other step keeps its type: a conversion its target, so a cast the frontend recorded keeps
  its format, a custom operation the scalar of its checked program, a call its declared signature,
  a platform index its `int32`;
* before each step, every operand that it reads at a port carrying a scalar, and whose new scalar
  is not the one the step reads it at, is converted once (`cast` to a value port of its shape,
  nearest, ties to even): an operator or a pullback reads its operands at its own scalar, a call
  at the types its signature declares, which in a checked program are the operands' own.

Boolean, integer and index values are never converted, and the program's outputs are its steps'
outputs at their new types. A step of the retyped program keeps the place of the step it comes
from among the others, after the conversions of its operands, so the steps of `p` keep their order.
`Program.retypeWith` also returns, for each step of the retyped program, the step of `p` it belongs
to (`origins`): a conversion belongs to the step that reads it. Names and payloads follow the
origins.

The retyped program reads its arguments at the new types of its input steps and its constants at
the new types of its constant steps: `castArguments` converts arguments to them, and
`Payload.retype` gives the payload of the retyped program, each constant converted
(`Value.castScalar`, nearest, ties to even) and nothing at a conversion.

The theorems hold for every program and every choice:

* `check_retype`: a program that passes the type check of a runtime `R`, retyped at scalars that
  `R` supports (`Retyping.Supported`), passes it;
* `retype_self`: a checked program retyped at its own scalars is itself, so a choice that names
  no new scalar changes no step.

`check_retype` rests on `check_eq_ok_iff` and `checkStep_eq_ok_iff`, which state what the type
check asks of a program and of each kind of step (`StepOk`).
-/

@[expose] public section

namespace TorchLean.IR.Program

open FloatLib.Floats.Formats.BinaryInterchange.Model (IEEERoundingMode)

/-! ## Operands and the type check, step by step -/

namespace Step

/-- Mapping a step's operands keeps the ports it produces. -/
@[simp] theorem outs_mapOperands (f : Ref → Ref) (n : Step) : (n.mapOperands f).outs = n.outs := by
  rcases n with (_ | _ | _) | _ | _ | _ | _ | _ <;> rfl

/-- Mapping a step's operands keeps the ports that carry its scalar. -/
@[simp] theorem ports_mapOperands (f : Ref → Ref) (n : Step) :
    (n.mapOperands f).ports = n.ports := by
  rcases n with (_ | _ | _) | _ | _ | _ | _ | _ <;> rfl

/-- Mapping a step's operands keeps the ports that must have a positive width. -/
@[simp] theorem widthPorts_mapOperands (f : Ref → Ref) (n : Step) :
    (n.mapOperands f).widthPorts = n.widthPorts := by
  rcases n with (_ | _ | _) | _ | _ | _ | _ | _ <;> rfl

/-- A map that fixes every operand of a step keeps the step. -/
theorem mapOperands_eq_self {f : Ref → Ref} {n : Step} (h : ∀ r ∈ n.operands, f r = r) :
    n.mapOperands f = n := by
  rcases n with (_ | _ | ⟨o, refs⟩) | ⟨rounding, source, port⟩ | ⟨name, args, signature, port⟩ |
    _ | ⟨o, inputs, cotangents⟩ | ⟨holds, value, port, message⟩
  · rfl
  · rfl
  · simp only [mapOperands, operands] at h ⊢
    rw [Array.map_congr_left h, Array.map_id']
  · simp only [mapOperands, operands, List.mem_toArray, List.mem_singleton] at h ⊢
    rw [h source rfl]
  · simp only [mapOperands, operands] at h ⊢
    rw [Array.map_congr_left h, Array.map_id']
  · rfl
  · simp only [mapOperands, operands, Array.mem_append, Array.mem_flatten] at h ⊢
    rw [Array.map_congr_left fun r hr => h r (.inl hr), Array.map_id']
    congr 1
    conv_rhs => rw [← Array.map_id' cotangents]
    refine Array.map_congr_left fun rs hrs => ?_
    rw [Array.map_congr_left fun r hr => h r (.inr ⟨rs, hrs, hr⟩), Array.map_id']
  · simp only [mapOperands, operands, List.mem_toArray, List.mem_cons, List.not_mem_nil,
      or_false] at h ⊢
    rw [h holds (.inl rfl), h value (.inr rfl)]

end Step

section Check

variable {p : Program} {R : Machine}

/-- **What the type check of a typed program asks**, as statements: at every step the scalar check
(`checkScalar`) and positive integer widths, at every step `checkStep`, every output naming an
existing output, some output, and input indices `0, …, arity - 1`, each once. -/
theorem check_eq_ok_iff :
    p.check R = .ok () ↔
      (∀ i (h : i < p.nodes.size), p.checkScalar R i p.nodes[i].step = .ok () ∧
        p.nodes[i].step.widthPorts.all (·.isWidthPositive) = true) ∧
      (∀ i (h : i < p.nodes.size), p.checkStep R i p.nodes[i].step = .ok ()) ∧
      (∀ r ∈ p.outputs, ∃ q, p.OutputBefore p.nodes.size r q) ∧
      p.outputs.isEmpty = false ∧
      (List.range p.inputIndices.length).all (fun k => p.inputIndices.count k == 1) = true := by
  unfold check
  constructor
  · intro h
    obtain ⟨_, h₁, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨⟨⟩, h₂, h⟩ := Except.bind_eq_ok_iff.1 h
    have hscalar : ∀ i (hi : i < p.nodes.size), p.checkScalar R i p.nodes[i].step = .ok () ∧
        p.nodes[i].step.widthPorts.all (·.isWidthPositive) = true := by
      intro i hi
      have k := forIn_eq_ok ?_ h₁ i (List.mem_range.2 hi)
      · simp only [Array.getElem?_eq_getElem hi] at k
        obtain ⟨u, k, hk⟩ := Except.bind_eq_ok_iff.1 k
        refine ⟨by cases u; exact k, ?_⟩
        by_contra hw
        simp [hw, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at hk
      · intro b
        split
        · intro hb
          obtain ⟨_, -, hb⟩ := Except.bind_eq_ok_iff.1 hb
          split at hb
          · cases hb
          · obtain ⟨_, -, hb⟩ := Except.bind_eq_ok_iff.1 hb
            cases hb
        · intro hb
          cases hb
    obtain ⟨hsteps, houts⟩ := Graph.checkWith_ok_iff.1 h₂
    refine ⟨hscalar, hsteps, houts, ?_⟩
    by_cases he : p.outputs.isEmpty = true
    · simp [he, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
    · simp only [he, Bool.false_eq_true, ↓reduceIte] at h
      refine ⟨by simpa using he, ?_⟩
      by_cases hi : (List.range p.inputIndices.length).all
          (fun k => p.inputIndices.count k == 1) = true
      · exact hi
      · simp [hi, throw, throwThe, MonadExceptOf.throw] at h
  · rintro ⟨hscalar, hsteps, houts, he, hi⟩
    refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun b hb => ?_, ?_⟩
    · have hb' := List.mem_range.1 hb
      obtain ⟨hc, hw⟩ := hscalar b hb'
      simp [Array.getElem?_eq_getElem hb', hc, hw, bind, Except.bind, pure, Except.pure]
    · refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, Graph.checkWith_ok_iff.2 ⟨hsteps, houts⟩, ?_⟩
      simp [he, hi, pure, Except.pure]

/-- A loop that throws where `c` holds and yields everywhere else passes exactly where `c` fails
at every element. -/
theorem forIn_throw_eq_ok {β : Type} {l : List β} {c : β → Bool} {msg : β → String} :
    (forIn l PUnit.unit fun x (_ : PUnit) =>
      if c x = true then do
        (throw (msg x) : Except String PUnit)
        pure (ForInStep.yield PUnit.unit)
      else pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔ ∀ x ∈ l, c x = false := by
  constructor
  · intro h x hx
    have k := forIn_eq_ok ?_ h x hx
    · by_contra hc
      simp only [Bool.not_eq_false] at hc
      simp [hc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at k
    · intro b
      by_cases hb : c b = true
      · simp [hb, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
      · simp [hb, pure, Except.pure]
  · intro h
    exact forIn_eq_ok_of fun x hx => by simp [h x hx, pure, Except.pure]

/-- A loop that yields where `c` holds and throws everywhere else passes exactly where `c` holds
at every element: `forIn_throw_eq_ok` at the negation of `c`. -/
theorem forIn_unless_eq_ok {β : Type} {l : List β} {c : β → Bool} {msg : β → String} :
    (forIn l PUnit.unit fun x (_ : PUnit) =>
      if c x = true then pure (ForInStep.yield PUnit.unit)
      else do
        (throw (msg x) : Except String PUnit)
        pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔ ∀ x ∈ l, c x = true := by
  have hbody : (fun x (_ : PUnit) =>
      if c x = true then (pure (ForInStep.yield PUnit.unit) : Except String _)
      else do
        (throw (msg x) : Except String PUnit)
        pure (ForInStep.yield PUnit.unit)) = fun x _ =>
      if (!c x) = true then do
        (throw (msg x) : Except String PUnit)
        pure (ForInStep.yield PUnit.unit)
      else pure (ForInStep.yield PUnit.unit) := by
    funext x _
    cases c x <;> rfl
  rw [hbody, forIn_throw_eq_ok]
  simp

/-- Whether a conversion can write a port of this kind: a value, a Boolean or an integer. -/
def castsTo : Port.Kind → Bool
  | .value | .bool | .integer .. => true
  | _ => false

/-- **What the check of step `n` at position `i` asks**, as a statement about the ports and
scalars of the outputs it reads (`checkStep_eq_ok_iff`): an operator node is well formed and reads
its value, frozen and detached inputs at its own scalar; a conversion reads an earlier output with
an element type and writes a value, Boolean or integer of its shape, both types supported; a call
has a name, one argument per declared parameter, supported declared types and arguments that
match them; a pullback reads its operator's inputs as an operator node does and at most one entry
of cotangents per output, each at the value port of that output's shape and the step's scalar; an
assertion reads a Boolean scalar and its value at its port, at its own scalar where the port
carries one. Every other step passes. -/
def StepOk (p : Program) (R : Machine) (i : Nat) : Step → Prop
  | .node (.op ⟨ins, outs, o⟩ refs) =>
      (IR.Node.op ⟨ins, outs, o⟩ refs).WellFormed (fun r q => p.portBefore i r = some q) ∧
        ∀ x ∈ refs.toList.zip ins, x.2.kind.isScalar = true → p.scalar x.1.node = p.scalar i
  | .node _ => True
  | .cast _ r port => ∃ t source target, p.typeBefore i r = some t ∧ t.dtype? = some source ∧
      castsTo port.kind = true ∧ (PortType.ofPort (p.scalar i) port).dtype? = some target ∧
      port.shape = t.port.shape ∧ R.isSupported source = true ∧ R.isSupported target = true
  | .call name refs signature _ => name.isAnonymous = false ∧ refs.size = signature.length ∧
      (∀ s ∈ signature, s.check R i = .ok ()) ∧
      ∀ x ∈ refs.toList.zip signature, ∃ t, p.typeBefore i x.1 = some t ∧
        x.2.port.isCompatibleWithSource t.port = true ∧ x.2.scalar = t.scalar
  | .platform _ => True
  | .pullback ⟨ins, outs, o⟩ refs cotangents =>
      (IR.Node.op ⟨ins, outs, o⟩ refs).WellFormed (fun r q => p.portBefore i r = some q) ∧
        (∀ x ∈ refs.toList.zip ins, x.2.kind.isScalar = true → p.scalar x.1.node = p.scalar i) ∧
        cotangents.size ≤ outs.length ∧
        ∀ x ∈ cotangents.toList.zip outs, ∀ r ∈ x.1,
          p.portBefore i r = some (.value x.2.shape) ∧ p.scalar r.node = p.scalar i
  | .assert holds value port _ => p.portBefore i holds = some ⟨.bool, []⟩ ∧
      p.portBefore i value = some port ∧
        (port.kind.isScalar = true → p.scalar value.node = p.scalar i)

/-- **The check of a step passes exactly when the step is as `StepOk` says.** -/
theorem checkStep_eq_ok_iff {i : Nat} {n : Step} : p.checkStep R i n = .ok () ↔ p.StepOk R i n := by
  rcases n with (_ | _ | ⟨⟨ins, outs, o⟩, refs⟩) | ⟨rd, r, port⟩ | ⟨name, refs, signature, port⟩ |
    _ | ⟨⟨ins, outs, o⟩, refs, cotangents⟩ | ⟨holds, value, port, m⟩
  · simp [checkStep, StepOk, IR.Node.check, pure, Except.pure, bind, Except.bind]
  · simp [checkStep, StepOk, IR.Node.check, pure, Except.pure, bind, Except.bind]
  · unfold checkStep
    rw [Except.bind_eq_ok_iff]
    simp only [StepOk]
    constructor
    · rintro ⟨u, hc, hloop⟩
      cases u
      obtain ⟨v, hloop, -⟩ := Except.bind_eq_ok_iff.1 hloop
      refine ⟨Node.check_ok_iff.1 hc, fun x hx hs => ?_⟩
      have := (forIn_throw_eq_ok.1 hloop) x hx
      simpa [hs] using this
    · rintro ⟨hwf, hs⟩
      refine ⟨(), Node.check_ok_iff.2 hwf,
        Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_throw_eq_ok.2 fun x hx => ?_, rfl⟩⟩
      by_cases h : x.2.kind.isScalar = true
      · simp [h, hs x hx h]
      · simp [h]
  · unfold checkStep
    simp only [StepOk]
    rcases ht : p.typeBefore i r with _ | t
    · simp [throw, throwThe, MonadExceptOf.throw]
    rcases hs : t.dtype? with _ | source
    · simp [hs, throw, throwThe, MonadExceptOf.throw]
    rcases hg : (PortType.ofPort (p.scalar i) port).dtype? with _ | target <;>
    rcases hk : port.kind with ((_ | _ | _) | _ | _ | _) <;>
    simp only [hs] <;>
    split_ifs <;> simp_all [castsTo, throw, throwThe, MonadExceptOf.throw, bind,
      Except.bind, pure, Except.pure]
  · unfold checkStep
    simp only [StepOk]
    by_cases hn : name.isAnonymous = true
    · simp [hn, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
    by_cases hl : refs.size = signature.length
    swap
    · simp [hn, hl, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
    simp only [hn, hl, Bool.false_eq_true, ↓reduceIte, true_and]
    constructor
    · intro h
      obtain ⟨_, h₂, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨_, h₃, -⟩ := Except.bind_eq_ok_iff.1 h
      refine ⟨fun s hs => ?_, fun x hx => ?_⟩
      · have k := forIn_eq_ok ?_ h₂ s hs
        · obtain ⟨u, k, -⟩ := Except.bind_eq_ok_iff.1 k
          exact k
        · intro b hb
          obtain ⟨_, -, hb⟩ := Except.bind_eq_ok_iff.1 hb
          cases hb
      · have k := forIn_eq_ok ?_ h₃ x hx
        · revert k
          cases ht : p.typeBefore i x.1 with
          | none => simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
          | some t =>
            by_cases hc : (x.2.port.isCompatibleWithSource t.port && x.2.scalar == t.scalar) = true
            · intro _
              simp only [Bool.and_eq_true, beq_iff_eq] at hc
              exact ⟨t, rfl, hc⟩
            · simp [hc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
        · intro b
          cases ht : p.typeBefore i b.1 with
          | none => simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
          | some t =>
            by_cases hc : (b.2.port.isCompatibleWithSource t.port && b.2.scalar == t.scalar) = true
            · simp [hc, pure, Except.pure]
            · simp [hc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
    · rintro ⟨hsig, hargs⟩
      refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit,
        forIn_eq_ok_of fun s hs => by simp [hsig s hs, bind, Except.bind, pure, Except.pure],
        Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun x hx => ?_, rfl⟩⟩
      obtain ⟨t, ht, hc, hs⟩ := hargs x hx
      simp [ht, hc, hs, pure, Except.pure]
  · simp [checkStep, StepOk, pure, Except.pure]
  · unfold checkStep
    simp only [StepOk, ← Array.forIn_toList]
    constructor
    · intro h
      obtain ⟨u, hc, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨v, hloop, h⟩ := Except.bind_eq_ok_iff.1 h
      have hs := forIn_throw_eq_ok.1 hloop
      by_cases hsz : cotangents.size ≤ outs.length
      swap
      · simp [hsz, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
      simp only [hsz, ↓reduceIte] at h
      obtain ⟨w, hcot, -⟩ := Except.bind_eq_ok_iff.1 h
      refine ⟨Node.check_ok_iff.1 (by cases u; exact hc), fun x hx hq => ?_, hsz,
        fun x hx r hr => ?_⟩
      · have := hs x hx
        simpa [hq] using this
      · have k := forIn_eq_ok ?_ hcot x hx
        · obtain ⟨_, k, -⟩ := Except.bind_eq_ok_iff.1 k
          have := forIn_unless_eq_ok.1 k r (Array.mem_toList_iff.2 hr)
          simpa using this
        · intro b hb
          obtain ⟨_, -, hb⟩ := Except.bind_eq_ok_iff.1 hb
          cases hb
    · rintro ⟨hwf, hs, hsz, hcot⟩
      refine Except.bind_eq_ok_iff.2 ⟨(), Node.check_ok_iff.2 hwf, Except.bind_eq_ok_iff.2
        ⟨PUnit.unit, forIn_throw_eq_ok.2 fun x hx => ?_, ?_⟩⟩
      · by_cases h : x.2.kind.isScalar = true
        · simp [h, hs x hx h]
        · simp [h]
      · simp only [hsz, ↓reduceIte]
        refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun x hx => ?_, rfl⟩
        refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_unless_eq_ok.2 fun r hr => ?_, rfl⟩
        obtain ⟨h₁, h₂⟩ := hcot x hx r (Array.mem_toList_iff.1 hr)
        simp [h₁, h₂]
  · unfold checkStep
    simp only [StepOk]
    by_cases h₁ : p.portBefore i holds = some ⟨.bool, []⟩ <;>
    by_cases h₂ : p.portBefore i value = some port <;>
    by_cases h₃ : port.kind.isScalar = true <;>
    by_cases h₄ : p.scalar value.node = p.scalar i <;>
    simp_all [throw, throwThe, MonadExceptOf.throw, bind, Except.bind, pure, Except.pure]

/-- **What the scalar check of a step asks**: a scalar exactly where the step has a port that
carries one, then a valid scalar element type that `R` supports. -/
theorem checkScalar_eq_ok_iff {i : Nat} {n : Step} :
    p.checkScalar R i n = .ok () ↔
      (∃ d, p.scalar i = some d ∧ n.ports.any (·.kind.isScalar) = true ∧
        R.checkScalar i d = .ok ()) ∨
      (p.scalar i = none ∧ n.ports.any (·.kind.isScalar) = false) := by
  unfold checkScalar
  cases hs : p.scalar i <;> cases ha : n.ports.any (·.kind.isScalar) <;>
    simp [throw, throwThe, MonadExceptOf.throw, pure, Except.pure]

/-- The scalar check of a type passes at one index exactly when it passes at another. -/
theorem Machine.checkScalar_index {i k : Nat} {d : DType}
    (h : R.checkScalar i d = .ok ()) : R.checkScalar k d = .ok () :=
  Machine.checkScalar_eq_ok.2 (Machine.checkScalar_eq_ok.1 h)

/-- The check of a declared type passes at one index exactly when it passes at another. -/
theorem PortType.check_index {t : PortType} {i k : Nat} (h : t.check R i = .ok ()) :
    t.check R k = .ok () := by
  unfold PortType.check at h ⊢
  by_cases hw : t.port.isWidthPositive = true
  · simp only [hw, ↓reduceIte] at h ⊢
    cases hs : t.scalar <;> cases hk : t.port.kind.isScalar <;> simp_all [pure, Except.pure,
      throw, throwThe, MonadExceptOf.throw]
    exact Machine.checkScalar_index h
  · simp [hw, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h

end Check

/-! ## The scalars a retyping chooses -/

/-- Whether a retyping sets the scalar of a step: an input, a constant, an operator other than a
custom operation, and a pullback, the steps that compute at a scalar of their own. -/
def Step.retypes : Step → Bool
  | .node (.op ⟨_, _, .custom ..⟩ _) => false
  | .node _ | .pullback .. => true
  | _ => false

/-- **The scalar a step takes when `σ` retypes it**, where `earlier` holds the new scalars of the
steps before it: `σ i` at a step that `Step.retypes` and has a scalar, where `σ` gives one; an
assertion the new scalar of the value it passes on, where its port carries one; and the step's own
scalar everywhere else. -/
def retypedScalar (σ : Nat → Option DType) (earlier : Array (Option DType)) (i : Nat)
    (n : Typed) : Option DType :=
  match n.step with
  | .assert _ value port _ =>
      if port.kind.isScalar then earlier.getD value.node n.scalar else n.scalar
  | step => if step.retypes && n.scalar.isSome then (σ i).or n.scalar else n.scalar

/-- The scalar each operand of a step must be read at, for a step that may convert its operands:
an operator or a pullback reads them at its scalar `d`, a call at the scalars of the program `p`
(in a checked program, the types its signature declares). A conversion, an assertion, an input, a
constant and a platform index convert nothing. -/
def readsAt (p : Program) (d : Option DType) : Step → Option (Ref → Option DType)
  | .node (.op ..) | .pullback .. => some fun _ => d
  | .call .. => some fun r => p.scalar r.node
  | _ => none

/-! ## The construction -/

/-- **A retyping in progress**: the steps written so far, the step of the original program each
of them belongs to, and for each original step done its position and its new scalar. -/
structure Retyping where
  /-- The steps written so far. -/
  steps : Array Typed := #[]
  /-- The original step each written step belongs to. -/
  origins : Array Nat := #[]
  /-- The position of each original step done. -/
  positions : Array Nat := #[]
  /-- The new scalar of each original step done. -/
  scalars : Array (Option DType) := #[]
  deriving Inhabited

namespace Retyping

variable (p : Program) (σ : Nat → Option DType)

/-- Where output `r` of an original step is in the retyped program: the same output of that
step's position, and `r` itself past the steps done. -/
def ref (st : Retyping) (r : Ref) : Ref := ⟨st.positions.getD r.node r.node, r.out⟩

/-- The port of operand `r` of the next original step where the step must first convert it to
`target`: an output of an earlier step, at a port that carries a scalar, whose new scalar is not
`target`. -/
def conversion? (st : Retyping) (r : Ref) (target : Option DType) : Option Port :=
  match p.portBefore st.positions.size r with
  | some q => if q.kind.isScalar && st.scalars.getD r.node none != target then some q else none
  | none => none

/-- The conversions the next original step `n` needs: each of its operands that `conversion?`
names, once, in the order they first appear, with its port and the scalar it is converted to. -/
def conversions (st : Retyping) (n : Typed) : List (Ref × Port × Option DType) :=
  match readsAt p (retypedScalar σ st.scalars st.positions.size n) n.step with
  | some target => n.step.operands.toList.eraseDups.filterMap fun r =>
      (conversion? p st r (target r)).map fun q => (r, q, target r)
  | none => []

/-- The step that converts operand `r` at port `q` of the next original step to `target`. -/
def castStep (st : Retyping) (c : Ref × Port × Option DType) : Typed :=
  ⟨.cast .nearest (st.ref c.1) (.value c.2.1.shape), c.2.2⟩

/-- Where the next original step reads operand `r`, given its conversions `cs`: the conversion
of `r` where `cs` has one, and otherwise `r`'s place (`ref`). -/
def operand (st : Retyping) (cs : List (Ref × Port × Option DType)) (r : Ref) : Ref :=
  match cs.findIdx? (·.1 == r) with
  | some k => ⟨st.steps.size + k, 0⟩
  | none => st.ref r

/-- **One original step**: the conversions of its operands, then the step reading them, at its
new scalar. -/
def add (st : Retyping) (n : Typed) : Retyping :=
  let cs := conversions p σ st n
  let d := retypedScalar σ st.scalars st.positions.size n
  { steps := (st.steps ++ (cs.map (castStep st)).toArray).push
      ⟨n.step.mapOperands (operand st cs), d⟩
    origins := (st.origins ++ Array.replicate cs.length st.positions.size).push
      st.positions.size
    positions := st.positions.push (st.steps.size + cs.length)
    scalars := st.scalars.push d }

/-- The retyping of every step of `p`, in order. -/
def run : Retyping := p.nodes.foldl (add p σ) {}

/-- The retyping of the first `j` steps of `p`. -/
def upTo (j : Nat) : Retyping := (p.nodes.toList.take j).foldl (add p σ) {}

variable {p σ}

/-- The retyping of every step is that of the first `p.nodes.size`. -/
theorem run_eq_upTo : run p σ = upTo p σ p.nodes.size := by
  have h : p.nodes.toList.take p.nodes.size = p.nodes.toList := List.take_of_length_le (by simp)
  simp only [run, upTo, h, Array.foldl_toList]

/-- One more step is one more `add`. -/
theorem upTo_succ {j : Nat} (hj : j < p.nodes.size) :
    upTo p σ (j + 1) = add p σ (upTo p σ j) p.nodes[j] := by
  simp only [upTo, List.take_add_one, List.foldl_append, Array.getElem?_toList,
    Array.getElem?_eq_getElem hj, Option.toList_some, List.foldl_cons, List.foldl_nil]

/-- What one step adds to the written steps: its conversions, then itself. -/
theorem add_steps (st : Retyping) (n : Typed) :
    (add p σ st n).steps = (st.steps ++ ((conversions p σ st n).map (castStep st)).toArray).push
      ⟨n.step.mapOperands (operand st (conversions p σ st n)),
        retypedScalar σ st.scalars st.positions.size n⟩ := rfl

/-- After the first `j` steps, `j` positions and scalars are known, and one origin per written
step. -/
theorem upTo_sizes {j : Nat} (hj : j ≤ p.nodes.size) :
    (upTo p σ j).positions.size = j ∧ (upTo p σ j).scalars.size = j ∧
      (upTo p σ j).origins.size = (upTo p σ j).steps.size := by
  induction j with
  | zero => exact ⟨rfl, rfl, rfl⟩
  | succ j ih =>
    obtain ⟨h₁, h₂, h₃⟩ := ih (by omega)
    rw [upTo_succ (by omega)]
    simp [add, h₁, h₂, h₃]

/-- Each step only appends: the written steps, positions, scalars and origins after `j` steps are
prefixes of those after `j'`. -/
theorem upTo_prefix {j j' : Nat} (h : j ≤ j') (h' : j' ≤ p.nodes.size) :
    (upTo p σ j).steps.toList <+: (upTo p σ j').steps.toList ∧
      (upTo p σ j).positions.toList <+: (upTo p σ j').positions.toList ∧
      (upTo p σ j).scalars.toList <+: (upTo p σ j').scalars.toList ∧
      (upTo p σ j).origins.toList <+: (upTo p σ j').origins.toList := by
  induction j', h using Nat.le_induction with
  | base => exact ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _⟩
  | succ j' hjj' ih =>
    obtain ⟨h₁, h₂, h₃, h₄⟩ := ih (by omega)
    rw [upTo_succ (by omega)]
    simp only [add, Array.toList_push, Array.toList_append]
    exact ⟨h₁.trans ((List.prefix_append _ _).trans (List.prefix_append _ _)),
      h₂.trans (List.prefix_append _ _), h₃.trans (List.prefix_append _ _),
      h₄.trans ((List.prefix_append _ _).trans (List.prefix_append _ _))⟩

/-- An entry of a prefix of an array is that entry of the array. -/
private theorem getElem?_of_prefix {α : Type} {a b : Array α} (h : a.toList <+: b.toList) {k : Nat}
    (hk : k < a.size) : b[k]? = a[k]? := by
  obtain ⟨t, ht⟩ := h
  rw [← Array.getElem?_toList, ← Array.getElem?_toList, ← ht,
    List.getElem?_append_left (by simpa using hk)]

/-- **The block of step `j`**: in the retyping of every step, the conversions of step `j` sit
right after the steps written before it, then step `j` itself, at its position and with its new
scalar. -/
theorem run_block {j : Nat} (hj : j < p.nodes.size) :
    (∀ c (hc : c < (conversions p σ (upTo p σ j) p.nodes[j]).length),
      (run p σ).steps[(upTo p σ j).steps.size + c]? =
        some (castStep (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])[c])) ∧
    (run p σ).steps[(upTo p σ j).steps.size +
        (conversions p σ (upTo p σ j) p.nodes[j]).length]? =
      some ⟨p.nodes[j].step.mapOperands
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])),
        retypedScalar σ (upTo p σ j).scalars j p.nodes[j]⟩ ∧
    (run p σ).positions[j]? =
      some ((upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length) ∧
    (run p σ).scalars[j]? = some (retypedScalar σ (upTo p σ j).scalars j p.nodes[j]) ∧
    (upTo p σ (j + 1)).steps.size =
      (upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length + 1 := by
  obtain ⟨hpos, hsc, -⟩ := upTo_sizes (p := p) (σ := σ) (j := j) (by omega)
  have hsucc := upTo_succ (σ := σ) hj
  obtain ⟨h₁, h₂, h₃, -⟩ := upTo_prefix (p := p) (σ := σ) (show j + 1 ≤ p.nodes.size by omega)
    le_rfl
  rw [← run_eq_upTo] at h₁ h₂ h₃
  have hsize : (upTo p σ (j + 1)).steps.size =
      (upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length + 1 := by
    rw [hsucc, add_steps]
    simp only [Array.size_push, Array.size_append, List.size_toArray, List.length_map]
  refine ⟨fun c hc => ?_, ?_, ?_, ?_, hsize⟩
  · rw [getElem?_of_prefix h₁ (by omega), hsucc, add_steps, Array.getElem?_push_lt (by simp; omega)]
    simp [Array.getElem_append_right]
  · rw [getElem?_of_prefix h₁ (by omega), hsucc, add_steps]
    simp [hpos]
  · rw [getElem?_of_prefix h₂ (by rw [hsucc]; simp [add, hpos]), hsucc]
    simp [add, Array.getElem_push, hpos]
  · rw [getElem?_of_prefix h₃ (by rw [hsucc]; simp [add, hsc]), hsucc]
    simp [add, Array.getElem_push, hpos, hsc]

/-- The positions and scalars known after the first `j` steps are those of the retyping of every
step, and the steps written so far too. -/
theorem upTo_run {j : Nat} (hj : j ≤ p.nodes.size) :
    (∀ k < (upTo p σ j).steps.size, (run p σ).steps[k]? = (upTo p σ j).steps[k]?) ∧
    (∀ r < j, (run p σ).positions[r]? = (upTo p σ j).positions[r]?) ∧
    (∀ r < j, (run p σ).scalars[r]? = (upTo p σ j).scalars[r]?) := by
  obtain ⟨hpos, hsc, -⟩ := upTo_sizes (p := p) (σ := σ) hj
  obtain ⟨h₁, h₂, h₃, -⟩ := upTo_prefix (p := p) (σ := σ) hj le_rfl
  rw [← run_eq_upTo] at h₁ h₂ h₃
  exact ⟨fun k hk => getElem?_of_prefix h₁ hk, fun r hr => getElem?_of_prefix h₂ (by omega),
    fun r hr => getElem?_of_prefix h₃ (by omega)⟩

/-- Steps before `j` sit before everything written for `j`: the position of step `r < j` is below
the number of steps written before `j`. -/
theorem position_lt {j r : Nat} (hj : j ≤ p.nodes.size) (hr : r < j) :
    ∃ k, (run p σ).positions[r]? = some k ∧ k < (upTo p σ j).steps.size := by
  obtain ⟨-, -, -, -, hsize⟩ := run_block (σ := σ) (show r < p.nodes.size by omega)
  obtain ⟨h₁, -, -, -⟩ := upTo_prefix (p := p) (σ := σ) (show r + 1 ≤ j by omega) hj
  have := h₁.length_le
  simp only [Array.length_toList] at this
  exact ⟨_, (run_block (σ := σ) (show r < p.nodes.size by omega)).2.2.1, by omega⟩

end Retyping

/-- **The retyped program and the origin of each of its steps**: the steps of `p` at the scalars
`σ` chooses, each after the conversions of its operands, the outputs at the new positions, and for
each step the step of `p` it belongs to. -/
def retypeWith (σ : Nat → Option DType) (p : Program) : Program × Array Nat :=
  let st := Retyping.run p σ
  ({ nodes := st.steps, outputs := p.outputs.map st.ref }, st.origins)

/-- **`p` retyped at the scalars `σ` chooses** (`retypeWith`). -/
def retype (σ : Nat → Option DType) (p : Program) : Program := (p.retypeWith σ).1

namespace Retyping

variable {p : Program} {σ : Nat → Option DType}

/-- The port of output `r` of the retyped program before step `k`. -/
theorem retype_portBefore {k : Nat} {r : Ref} :
    (p.retype σ).portBefore k r = if r.node < k then
      ((run p σ).steps[r.node]?).bind fun n => n.step.outs[r.out]? else none := rfl

/-- The scalar of step `k` of the retyped program. -/
theorem retype_scalar {k : Nat} :
    (p.retype σ).scalar k = ((run p σ).steps[k]?).bind (·.scalar) := rfl

/-- **An output of an earlier step, where the retyped program reads it**: where `p` has output `r`
before step `j` at port `q`, the retyped program has it at its place (`ref`) at the same port,
before every step written for step `j` or later, at the new scalar of its step. -/
theorem portBefore_ref {j : Nat} (hj : j ≤ p.nodes.size) {r : Ref} {q : Port}
    (hq : p.portBefore j r = some q) {k : Nat} (hk : (upTo p σ j).steps.size ≤ k) :
    (p.retype σ).portBefore k ((upTo p σ j).ref r) = some q ∧
      (p.retype σ).scalar ((upTo p σ j).ref r).node = (upTo p σ j).scalars.getD r.node none := by
  obtain ⟨hlt, n0, hn0, hq0⟩ := Graph.portBefore_eq_some_iff.1 hq
  have hr : r.node < p.nodes.size := by omega
  obtain ⟨-, himg, hpos, hsc, -⟩ := run_block (σ := σ) hr
  obtain ⟨pos, hpos', hposlt⟩ := position_lt (σ := σ) hj hlt
  obtain ⟨-, hP, hS⟩ := upTo_run (p := p) (σ := σ) hj
  rw [hpos] at hpos'
  cases hpos'
  have href : (upTo p σ j).ref r = ⟨(upTo p σ r.node).steps.size +
      (conversions p σ (upTo p σ r.node) p.nodes[r.node]).length, r.out⟩ := by
    simp only [ref, Array.getD_eq_getD_getElem?, ← hP r.node hlt, hpos, Option.getD_some]
  have hn : p.nodes[r.node] = n0 := by
    rw [Array.getElem?_eq_getElem hr] at hn0
    exact Option.some.inj hn0
  rw [href, retype_portBefore, retype_scalar, ite_eq_left (by dsimp only; omega), himg]
  refine ⟨?_, ?_⟩
  · simp only [Option.bind_some, Step.outs_mapOperands, hn]
    exact hq0
  · simp only [Option.bind_some, Array.getD_eq_getD_getElem?, ← hS r.node hlt, hsc,
      Option.getD_some]

/-- Every conversion of a step is one `conversion?` names, at the scalar the step reads it at. -/
theorem mem_conversions {st : Retyping} {n : Typed} {x : Ref × Port × Option DType}
    (hx : x ∈ conversions p σ st n) :
    x.1 ∈ n.step.operands ∧ ∃ target, readsAt p (retypedScalar σ st.scalars st.positions.size n)
      n.step = some target ∧ conversion? p st x.1 (target x.1) = some x.2.1 ∧
        x.2.2 = target x.1 := by
  unfold conversions at hx
  split at hx
  · rename_i target htarget
    obtain ⟨r, hr, hrx⟩ := List.mem_filterMap.1 hx
    obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.1 hrx
    exact ⟨Array.mem_toList_iff.1 (List.mem_eraseDups.1 hr), target, htarget, hq, rfl⟩
  · simp at hx

/-- An operand that `conversion?` names is converted. -/
theorem mem_conversions_of {st : Retyping} {n : Typed} {r : Ref} {q : Port}
    {target : Ref → Option DType}
    (ht : readsAt p (retypedScalar σ st.scalars st.positions.size n) n.step = some target)
    (hr : r ∈ n.step.operands) (hq : conversion? p st r (target r) = some q) :
    (r, q, target r) ∈ conversions p σ st n := by
  unfold conversions
  rw [ht]
  exact List.mem_filterMap.2 ⟨r, List.mem_eraseDups.2 (Array.mem_toList_iff.2 hr), by simp [hq]⟩

/-- **Where a step reads an operand**: at its conversion, where it has one, and otherwise at the
operand's place. -/
theorem operand_cases (st : Retyping) (n : Typed) (r : Ref) :
    (∃ c, ∃ hc : c < (conversions p σ st n).length, (conversions p σ st n)[c].1 = r ∧
      operand st (conversions p σ st n) r = ⟨st.steps.size + c, 0⟩) ∨
    (operand st (conversions p σ st n) r = st.ref r ∧ ∀ x ∈ conversions p σ st n, x.1 ≠ r) := by
  unfold operand
  cases h : (conversions p σ st n).findIdx? (·.1 == r) with
  | none =>
    refine .inr ⟨rfl, fun x hx hxr => ?_⟩
    have := List.findIdx?_eq_none_iff.1 h x hx
    simp [hxr] at this
  | some c =>
    obtain ⟨hc, hcr, -⟩ := List.findIdx?_eq_some_iff_getElem.1 h
    exact .inl ⟨c, hc, by simpa using hcr, rfl⟩

/-- The scalar of a step of `p` is the scalar of its typed step. -/
theorem scalar_eq {j : Nat} (hj : j < p.nodes.size) : p.scalar j = p.nodes[j].scalar := by
  simp [scalar, Array.getElem?_eq_getElem hj]

/-- A port that accepts an output carries a scalar exactly where the output does. -/
theorem compat_isScalar {q q' : Port} (h : q.isCompatibleWithSource q' = true) :
    q.kind.isScalar = q'.kind.isScalar := by
  simp only [Port.isCompatibleWithSource, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true] at h
  rcases h with h | ⟨⟨h₁, h₂⟩, -⟩
  · rw [h]
  · rw [h₁]
    rcases h₂ with h₂ | h₂ <;> rw [h₂] <;> rfl

/-- A port that accepts an output carrying a scalar accepts a value of its shape. -/
theorem compat_value {q q' : Port} (h : q.isCompatibleWithSource q' = true)
    (hs : q'.kind.isScalar = true) : q.isCompatibleWithSource (.value q'.shape) = true := by
  simp only [Port.isCompatibleWithSource, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true] at h ⊢
  rcases h with h | ⟨⟨-, h₂⟩, h₃⟩
  · rw [← h]
    rcases q' with ⟨(_ | _ | _) | _ | _ | _, s⟩ <;> simp_all [Port.Kind.isScalar, Port.value]
  · exact .inr ⟨⟨trivial, h₂⟩, h₃⟩

/-- The scalar the retyping of `p` under `σ` gives step `j`. -/
abbrev news (p : Program) (σ : Nat → Option DType) (j : Nat) (n : Typed) : Option DType :=
  retypedScalar σ (upTo p σ j).scalars j n

variable {R : Machine}

/-- **A retyping's choice that `R` supports**: every scalar it gives a step that has one is a
valid scalar element type that `R` supports. -/
def Supported (R : Machine) (p : Program) (σ : Nat → Option DType) : Prop :=
  ∀ i e, σ i = some e → (p.scalar i).isSome = true → R.checkScalar i e = .ok ()

/-- **The new scalars of a checked program**: a step with a scalar gets a scalar that `R`
supports, and a step without one gets none. -/
theorem news_ok (hp : p.check R = .ok ()) (hσ : Supported R p σ) {j : Nat}
    (hj : j < p.nodes.size) :
    (∀ d, p.scalar j = some d → ∃ e, news p σ j p.nodes[j] = some e ∧
      R.checkScalar j e = .ok ()) ∧
    (p.scalar j = none → news p σ j p.nodes[j] = none) := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  obtain ⟨hcheck, hsteps, -⟩ := check_eq_ok_iff.1 hp
  have hst := checkStep_eq_ok_iff.1 (hsteps j hj)
  have hcs := checkScalar_eq_ok_iff.1 (hcheck j hj).1
  rw [scalar_eq hj] at hcs ⊢
  simp only [news, retypedScalar]
  rcases hn : p.nodes[j].step with (_ | _ | _) | _ | _ | _ | _ | ⟨holds, value, port, m⟩
  case assert =>
    rw [hn] at hst hcs
    obtain ⟨-, hv, hvs⟩ := hst
    by_cases hport : port.kind.isScalar = true
    · simp only [hport, ↓reduceIte]
      obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hv
      have hvl : value.node < p.nodes.size := by omega
      have hsame := hvs hport
      rw [scalar_eq hvl, scalar_eq hj] at hsame
      obtain ⟨hpos, hscs, -⟩ := upTo_sizes (p := p) (σ := σ) (j := j) (by omega)
      obtain ⟨-, -, hS⟩ := upTo_run (p := p) (σ := σ) (j := j) (by omega)
      obtain ⟨-, -, -, hrun, -⟩ := run_block (σ := σ) hvl
      have hget : (upTo p σ j).scalars.getD value.node p.nodes[j].scalar =
          news p σ value.node p.nodes[value.node] := by
        simp only [Array.getD_eq_getD_getElem?, ← hS value.node hlt, hrun, Option.getD_some]
      rw [hget]
      obtain ⟨ih₁, ih₂⟩ := ih value.node hlt hvl
      rw [scalar_eq hvl] at ih₁ ih₂
      refine ⟨fun d hd => ?_, fun hd => ih₂ (hsame.trans hd)⟩
      obtain ⟨e, he, hok⟩ := ih₁ d (hsame.trans hd)
      exact ⟨e, he, Machine.checkScalar_index hok⟩
    · simp only [hport, Bool.false_eq_true, ↓reduceIte]
      refine ⟨fun d hd => ?_, fun hd => hd⟩
      rcases hcs with ⟨d', hd', -, hok⟩ | ⟨hd', -⟩
      · rw [hd] at hd'
        cases hd'
        exact ⟨d, hd, hok⟩
      · rw [hd] at hd'
        cases hd'
  all_goals
    refine ⟨fun d hd => ?_, fun hd => by simp [hd]⟩
    rcases hcs with ⟨d', hd', -, hok⟩ | ⟨hd', -⟩
    · rw [hd] at hd'
      cases hd'
      simp only [hd, Option.isSome_some, Bool.and_true]
      split
      · cases he : σ j with
        | none => exact ⟨d, by simp, hok⟩
        | some e =>
          refine ⟨e, by simp, hσ j e he ?_⟩
          rw [scalar_eq hj, hd]
          rfl
      · exact ⟨d, rfl, hok⟩
    · rw [hd] at hd'
      cases hd'

/-- **How step `j` of the retyped program reads an operand `r` of step `j` of `p`** at port `q`:
either at the same port, at the new scalar of its step, which is the scalar step `j` reads it at
where the port carries one; or, where the port carries a scalar that is not the one step `j` reads
it at, at its conversion, a value port of its shape at that scalar. -/
theorem operand_spec {j : Nat} (hj : j < p.nodes.size) {r : Ref} {q : Port}
    (hr : r ∈ p.nodes[j].step.operands) (hq : p.portBefore j r = some q) {k : Nat}
    (hk : (upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length ≤ k) :
    ((p.retype σ).portBefore k
        (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]) r) = some q ∧
      (p.retype σ).scalar
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]) r).node =
        (upTo p σ j).scalars.getD r.node none ∧
      ∀ target, readsAt p (news p σ j p.nodes[j]) p.nodes[j].step = some target →
        q.kind.isScalar = true → (upTo p σ j).scalars.getD r.node none = target r) ∨
    (q.kind.isScalar = true ∧
      (p.retype σ).portBefore k
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]) r) =
        some (.value q.shape) ∧
      ∃ target, readsAt p (news p σ j p.nodes[j]) p.nodes[j].step = some target ∧
        (p.retype σ).scalar
            (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]) r).node =
          target r) := by
  obtain ⟨hpos, -, -⟩ := upTo_sizes (p := p) (σ := σ) (j := j) (by omega)
  have hq' : p.portBefore (upTo p σ j).positions.size r = some q := by rw [hpos]; exact hq
  rcases operand_cases (p := p) (σ := σ) (upTo p σ j) p.nodes[j] r with
    ⟨c, hc, hcr, hop⟩ | ⟨hop, hnot⟩
  · refine .inr ?_
    have hmem := List.getElem_mem hc
    obtain ⟨-, target, ht, hconv, hx⟩ := mem_conversions hmem
    rw [hcr] at hconv hx
    simp only [conversion?, hq'] at hconv
    split at hconv
    · rename_i hcond
      cases hconv
      simp only [Bool.and_eq_true] at hcond
      refine ⟨hcond.1, ?_, target, by rw [hpos] at ht; exact ht, ?_⟩
      · rw [hop, retype_portBefore, ite_eq_left (by dsimp only; omega),
          (run_block (σ := σ) hj).1 c hc]
        simp [castStep, Step.outs]
      · rw [hop, retype_scalar, (run_block (σ := σ) hj).1 c hc]
        simp [castStep, hx]
    · cases hconv
  · refine .inl ⟨?_, ?_, fun target ht hs => ?_⟩
    · rw [hop]
      exact (portBefore_ref (Nat.le_of_lt hj) hq (Nat.le_trans (Nat.le_add_right _ _) hk)).1
    · rw [hop]
      exact (portBefore_ref (Nat.le_of_lt hj) hq (Nat.le_trans (Nat.le_add_right _ _) hk)).2
    · by_contra hne
      have hconv : conversion? p (upTo p σ j) r (target r) = some q := by
        simp only [conversion?, hq', hs, Bool.true_and, bne_iff_ne, ne_eq, hne,
          not_false_eq_true, ↓reduceIte]
      exact hnot _ (mem_conversions_of (by rw [hpos]; exact ht) hr hconv) rfl

/-- An element of the left list of a zip with a list at least as long has a partner in it. -/
private theorem exists_mem_zip {α β : Type} {l₁ : List α} {l₂ : List β} (h : l₁.length ≤ l₂.length)
    {a : α} (ha : a ∈ l₁) : ∃ b, (a, b) ∈ l₁.zip l₂ := by
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ha
  exact ⟨l₂[i], List.mem_iff_getElem.2 ⟨i, by simp; omega, by simp [List.getElem_zip]⟩⟩

/-- The ports a step produces are among the ports that can carry its scalar. -/
theorem Step.outs_subset_ports {n : Step} {q : Port} (h : q ∈ n.outs) : q ∈ n.ports := by
  rcases n with (_ | _ | _) | _ | _ | _ | _ | _ <;>
    simp_all [Step.outs, Step.ports, IR.Node.outs]

/-- The scalars after the first `j` steps are the new scalars of those steps. -/
theorem scalars_getD {j r : Nat} (hj : j ≤ p.nodes.size) (hr : r < j) :
    (upTo p σ j).scalars.getD r none = news p σ r p.nodes[r] := by
  obtain ⟨-, -, hS⟩ := upTo_run (p := p) (σ := σ) hj
  simp only [Array.getD_eq_getD_getElem?, ← hS r hr,
    (run_block (σ := σ) (show r < p.nodes.size by omega)).2.2.2.1, Option.getD_some]

/-- In a checked program, an output at a port that carries a scalar comes from a step with a
scalar that `R` supports. -/
theorem scalar_of_output (hp : p.check R = .ok ()) {j : Nat} {r : Ref} {q : Port}
    (hq : p.portBefore j r = some q) (hs : q.kind.isScalar = true) :
    ∃ d, p.scalar r.node = some d ∧ R.checkScalar r.node d = .ok () := by
  obtain ⟨hlt, n0, hn0, hq0⟩ := Graph.portBefore_eq_some_iff.1 hq
  have hr : r.node < p.nodes.size := (Array.getElem?_eq_some_iff.1 hn0).1
  have hn : p.nodes[r.node] = n0 := Option.some.inj ((Array.getElem?_eq_getElem hr).symm.trans hn0)
  rcases checkScalar_eq_ok_iff.1 ((check_eq_ok_iff.1 hp).1 r.node hr).1 with
    ⟨d, hd, -, hok⟩ | ⟨-, hany⟩
  · exact ⟨d, hd, hok⟩
  · have hmem : q ∈ p.nodes[r.node].step.ports := by
      rw [hn]
      exact Step.outs_subset_ports (List.mem_of_getElem? hq0)
    have := List.any_eq_false.1 hany q hmem
    simp [hs] at this

/-- **The scalar a checked step reads an operand at**: where step `j` of a checked program converts
its operands (`readsAt` at the scalar `d`) and reads `r` at a port that carries a scalar, it reads
`r` either at `d`, as an operator or a pullback does, whose operand then has the step's own
scalar, or at `r`'s own scalar, as a call does. -/
theorem readsAt_target (hp : p.check R = .ok ()) {j : Nat} (hj : j < p.nodes.size) {r : Ref}
    {q : Port} (hr : r ∈ p.nodes[j].step.operands) (hq : p.portBefore j r = some q)
    (hs : q.kind.isScalar = true) {d : Option DType} {target : Ref → Option DType}
    (ht : readsAt p d p.nodes[j].step = some target) :
    (target r = d ∧ p.scalar r.node = p.scalar j) ∨ target r = p.scalar r.node := by
  have hst := checkStep_eq_ok_iff.1 ((check_eq_ok_iff.1 hp).2.1 j hj)
  rcases hn : p.nodes[j].step with (_ | _ | ⟨⟨ins, outs, o⟩, refs⟩) | _ | ⟨name, refs, sig, port⟩ |
    _ | ⟨⟨ins, outs, o⟩, refs, cots⟩ | _ <;> rw [hn] at ht hst hr <;>
    simp only [readsAt, reduceCtorEq, Option.some.injEq] at ht
  · subst ht
    obtain ⟨⟨hwf, -⟩, hsc⟩ := hst
    obtain ⟨qin, hx⟩ := exists_mem_zip (le_of_eq hwf.length_eq) (Array.mem_toList_iff.2 hr)
    obtain ⟨q', hq', hc⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
    rw [hq] at hq'
    cases hq'
    exact .inl ⟨rfl, hsc _ hx ((compat_isScalar hc).trans hs)⟩
  · subst ht
    exact .inr rfl
  · subst ht
    obtain ⟨⟨hwf, -⟩, hsc, hsz, hcot⟩ := hst
    simp only [Step.operands, Array.mem_append, Array.mem_flatten] at hr
    rcases hr with hr | ⟨rs, hrs, hr⟩
    · obtain ⟨qin, hx⟩ := exists_mem_zip (le_of_eq hwf.length_eq) (Array.mem_toList_iff.2 hr)
      obtain ⟨q', hq', hc⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
      rw [hq] at hq'
      cases hq'
      exact .inl ⟨rfl, hsc _ hx ((compat_isScalar hc).trans hs)⟩
    · obtain ⟨qo, hx⟩ := exists_mem_zip (by simpa using hsz) (Array.mem_toList_iff.2 hrs)
      exact .inl ⟨rfl, (hcot _ hx r hr).2⟩

/-- **The scalar a step reads a converted operand at is one `R` supports**: in a checked program,
where step `j` reads operand `r` at a scalar port and converts operands, the scalar it reads `r`
at is a scalar that `R` supports. -/
theorem target_ok (hp : p.check R = .ok ()) (hσ : Supported R p σ) {j : Nat}
    (hj : j < p.nodes.size) {r : Ref} {q : Port} (hr : r ∈ p.nodes[j].step.operands)
    (hq : p.portBefore j r = some q) (hs : q.kind.isScalar = true) {target : Ref → Option DType}
    (ht : readsAt p (news p σ j p.nodes[j]) p.nodes[j].step = some target) :
    ∃ e, target r = some e ∧ R.checkScalar 0 e = .ok () := by
  obtain ⟨d₀, hd₀, hok₀⟩ := scalar_of_output hp hq hs
  rcases readsAt_target hp hj hr hq hs ht with ⟨htr, hsame⟩ | htr
  · obtain ⟨e, he, hok⟩ := (news_ok hp hσ hj).1 _ (hsame.symm.trans hd₀)
    exact ⟨e, htr.trans he, Machine.checkScalar_index hok⟩
  · exact ⟨d₀, htr.trans hd₀, Machine.checkScalar_index hok₀⟩

/-- The element type of a port that carries a scalar is the scalar it is given. -/
theorem dtype?_ofPort_scalar {d : Option DType} {q : Port} (hs : q.kind.isScalar = true) :
    (PortType.ofPort d q).dtype? = d := by
  rcases q with ⟨(_ | _ | _) | _ | _ | _, s⟩ <;> simp_all [PortType.ofPort, PortType.dtype?,
    Port.Kind.isScalar]

/-- A port that carries no scalar has the same type at every scalar. -/
theorem ofPort_nonscalar {d d' : Option DType} {q : Port} (hs : q.kind.isScalar = false) :
    PortType.ofPort d q = PortType.ofPort d' q := by
  simp [PortType.ofPort, hs]

/-- **Each step of `p` passes the type check where the retyped program writes it**, after its
conversions, at its new scalar. -/
theorem image_ok (hp : p.check R = .ok ()) (hσ : Supported R p σ) {j : Nat}
    (hj : j < p.nodes.size) :
    (p.retype σ).checkScalar R
        ((upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length)
        (p.nodes[j].step.mapOperands
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]))) = .ok () ∧
    (p.retype σ).StepOk R
        ((upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length)
        (p.nodes[j].step.mapOperands
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]))) := by
  obtain ⟨-, himg, -, -, -⟩ := run_block (σ := σ) hj
  have hscal : (p.retype σ).scalar
      ((upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length) =
        news p σ j p.nodes[j] := by
    rw [retype_scalar, himg]
    rfl
  obtain ⟨hcheck, hsteps, -⟩ := check_eq_ok_iff.1 hp
  have hcs0 := checkScalar_eq_ok_iff.1 (hcheck j hj).1
  have hst := checkStep_eq_ok_iff.1 (hsteps j hj)
  obtain ⟨hn₁, hn₂⟩ := news_ok hp hσ hj
  have hspec := fun {r : Ref} {q : Port} (hr : r ∈ p.nodes[j].step.operands)
      (hq : p.portBefore j r = some q) => operand_spec (σ := σ) hj hr hq le_rfl
  have hscalars : ∀ {r : Ref} {q : Port}, p.portBefore j r = some q →
      ∀ (hr : r.node < p.nodes.size),
        (upTo p σ j).scalars.getD r.node none = news p σ r.node p.nodes[r.node] :=
    fun hq _ => by
      obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hq
      exact scalars_getD (by omega) hlt
  refine ⟨?_, ?_⟩
  · apply checkScalar_eq_ok_iff.2
    rw [hscal, Step.ports_mapOperands]
    rw [scalar_eq hj] at hcs0
    rcases hcs0 with ⟨d, hd, hany, -⟩ | ⟨hd, hany⟩
    · obtain ⟨e, he, hok'⟩ := hn₁ d (by rw [scalar_eq hj]; exact hd)
      exact .inl ⟨e, he, hany, Machine.checkScalar_index hok'⟩
    · exact .inr ⟨hn₂ (by rw [scalar_eq hj]; exact hd), hany⟩
  generalize hf : operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j]) = f at hspec ⊢
  rcases hn : p.nodes[j].step with (_ | _ | ⟨⟨ins, outs, o⟩, refs⟩) | ⟨rd, r, port⟩ |
    ⟨name, refs, sig, port⟩ | _ | ⟨⟨ins, outs, o⟩, refs, cots⟩ | ⟨holds, value, port, m⟩ <;>
    rw [hn] at hst hspec <;> simp only [Step.mapOperands, StepOk, hscal]
  · -- an operator node
    obtain ⟨⟨hwf, hocheck⟩, hsc⟩ := hst
    refine ⟨⟨?_, hocheck⟩, ?_⟩
    · rw [Array.toList_map, List.forall₂_map_left_iff]
      refine List.forall₂_iff_zip.2 ⟨hwf.length_eq, fun {r qin} hx => ?_⟩
      obtain ⟨q₀, hq₀, hc₀⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
      rcases hspec (by simpa [Step.operands] using (List.of_mem_zip hx).1) hq₀ with
        ⟨h₁, -, -⟩ | ⟨hs, h₁, -⟩
      · exact ⟨q₀, h₁, hc₀⟩
      · exact ⟨_, h₁, compat_value hc₀ hs⟩
    · intro x hx hxs
      rw [Array.toList_map, List.zip_map_left, List.mem_map] at hx
      obtain ⟨⟨r, qin⟩, hx, rfl⟩ := hx
      obtain ⟨q₀, hq₀, hc₀⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
      have hq₀s : q₀.kind.isScalar = true := (compat_isScalar hc₀).symm.trans hxs
      rcases hspec (by simpa [Step.operands] using (List.of_mem_zip hx).1) hq₀ with
        ⟨-, h₂, h₃⟩ | ⟨-, -, target, ht, h₂⟩
      · exact h₂.trans (h₃ _ rfl hq₀s)
      · simp only [readsAt, Option.some.injEq] at ht
        subst ht
        exact h₂
  · -- a conversion
    obtain ⟨t, source, target, ht, hts, hk, htg, hsh, hss, hstg⟩ := hst
    obtain ⟨q₀, hq₀, rfl⟩ := Option.map_eq_some_iff.1 ht
    obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hq₀
    have hrl : r.node < p.nodes.size := by omega
    rcases hspec (by simp [Step.operands]) hq₀ with ⟨h₁, h₂, -⟩ | ⟨-, -, target', ht', -⟩
    · have hnews : news p σ j p.nodes[j] = p.scalar j := by
        simp [news, retypedScalar, hn, Step.retypes, scalar_eq hj]
      have hty : (p.retype σ).typeBefore
          ((upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length) (f r) =
            some (PortType.ofPort ((upTo p σ j).scalars.getD r.node none) q₀) := by
        simp only [typeBefore, h₁, h₂, Option.map_some]
      have hshape : port.shape =
          (PortType.ofPort ((upTo p σ j).scalars.getD r.node none) q₀).port.shape := hsh
      by_cases hq₀s : q₀.kind.isScalar = true
      · rw [dtype?_ofPort_scalar hq₀s] at hts
        obtain ⟨e, he, hok⟩ := (news_ok hp hσ hrl).1 source hts
        refine ⟨_, e, target, hty, ?_, hk, by rwa [hnews], hshape,
          (Machine.checkScalar_eq_ok.1 hok).2.2, hstg⟩
        rw [dtype?_ofPort_scalar hq₀s, hscalars hq₀ hrl, he]
      · refine ⟨_, source, target, hty, ?_, hk, by rwa [hnews], hshape, hss, hstg⟩
        rwa [ofPort_nonscalar (Bool.eq_false_iff.2 hq₀s)] at hts
    · simp [readsAt] at ht'
  · -- a call
    obtain ⟨hanon, hsize, hsig, hargs⟩ := hst
    refine ⟨hanon, by simpa using hsize, fun s hs => PortType.check_index (hsig s hs),
      fun x hx => ?_⟩
    rw [Array.toList_map, List.zip_map_left, List.mem_map] at hx
    obtain ⟨⟨r, s⟩, hx, rfl⟩ := hx
    simp only [Prod.map_apply, id_eq]
    obtain ⟨t, ht, hc, hsc⟩ := hargs (r, s) hx
    obtain ⟨q₀, hq₀, rfl⟩ := Option.map_eq_some_iff.1 ht
    rcases hspec (by simpa [Step.operands] using (List.of_mem_zip hx).1) hq₀ with
      ⟨h₁, h₂, h₃⟩ | ⟨hs₀, h₁, target, htg, h₂⟩
    · refine ⟨PortType.ofPort ((upTo p σ j).scalars.getD r.node none) q₀,
        by simp only [typeBefore, h₁, h₂, Option.map_some], hc, ?_⟩
      rw [hsc]
      by_cases hq₀s : q₀.kind.isScalar = true
      · simp only [PortType.ofPort, hq₀s, ↓reduceIte]
        exact (h₃ _ rfl hq₀s).symm
      · simp [PortType.ofPort, hq₀s]
    · simp only [readsAt, Option.some.injEq] at htg
      subst htg
      refine ⟨PortType.ofPort (p.scalar r.node) (.value q₀.shape),
        by simp only [typeBefore, h₁, h₂, Option.map_some], compat_value hc hs₀, ?_⟩
      rw [hsc]
      simp only [PortType.ofPort, hs₀, ↓reduceIte]
      rfl
  · -- a pullback
    obtain ⟨⟨hwf, hocheck⟩, hsc, hsz, hcot⟩ := hst
    refine ⟨⟨?_, hocheck⟩, ?_, by simpa using hsz, ?_⟩
    · rw [Array.toList_map, List.forall₂_map_left_iff]
      refine List.forall₂_iff_zip.2 ⟨hwf.length_eq, fun {r qin} hx => ?_⟩
      obtain ⟨q₀, hq₀, hc₀⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
      rcases hspec (by simp [Step.operands, Array.mem_append, (Array.mem_toList_iff.1
          (List.of_mem_zip hx).1)]) hq₀ with ⟨h₁, -, -⟩ | ⟨hs, h₁, -⟩
      · exact ⟨q₀, h₁, hc₀⟩
      · exact ⟨_, h₁, compat_value hc₀ hs⟩
    · intro x hx hxs
      rw [Array.toList_map, List.zip_map_left, List.mem_map] at hx
      obtain ⟨⟨r, qin⟩, hx, rfl⟩ := hx
      obtain ⟨q₀, hq₀, hc₀⟩ := (List.forall₂_iff_zip.1 hwf).2 hx
      have hq₀s : q₀.kind.isScalar = true := (compat_isScalar hc₀).symm.trans hxs
      rcases hspec (by simp [Step.operands, Array.mem_append, (Array.mem_toList_iff.1
          (List.of_mem_zip hx).1)]) hq₀ with ⟨-, h₂, h₃⟩ | ⟨-, -, target, ht, h₂⟩
      · exact h₂.trans (h₃ _ rfl hq₀s)
      · simp only [readsAt, Option.some.injEq] at ht
        subst ht
        exact h₂
    · intro x hx r hr
      rw [Array.toList_map, List.zip_map_left, List.mem_map] at hx
      obtain ⟨⟨rs, qo⟩, hx, rfl⟩ := hx
      simp only [Prod.map, id, Array.mem_map] at hr
      obtain ⟨r, hr, rfl⟩ := hr
      obtain ⟨hq₀, hsame⟩ := hcot _ hx r hr
      have hmem : r ∈ (Step.pullback ⟨ins, outs, o⟩ refs cots).operands := by
        simp only [Step.operands, Array.mem_append, Array.mem_flatten]
        exact .inr ⟨rs, Array.mem_toList_iff.1 (List.of_mem_zip hx).1, hr⟩
      rcases hspec hmem hq₀ with ⟨h₁, h₂, h₃⟩ | ⟨-, h₁, target, ht, h₂⟩
      · exact ⟨h₁, h₂.trans (h₃ _ rfl rfl)⟩
      · simp only [readsAt, Option.some.injEq] at ht
        subst ht
        exact ⟨by simpa [Port.value] using h₁, h₂⟩
  · -- an assertion
    obtain ⟨hh, hv, hvs⟩ := hst
    have hnil : ∀ r, f r = (upTo p σ j).ref r := fun r => by
      rw [← hf]
      simp [operand, conversions, hn, readsAt]
    obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hv
    have hk₀ : (upTo p σ j).steps.size ≤
        (upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length :=
      Nat.le_add_right _ _
    refine ⟨by rw [hnil]; exact (portBefore_ref (Nat.le_of_lt hj) hh hk₀).1,
      by rw [hnil]; exact (portBefore_ref (Nat.le_of_lt hj) hv hk₀).1, fun hps => ?_⟩
    rw [hnil, (portBefore_ref (Nat.le_of_lt hj) hv hk₀).2]
    obtain ⟨hpos, hsc, -⟩ := upTo_sizes (p := p) (σ := σ) (j := j) (by omega)
    simp only [news, retypedScalar, hn, hps, ↓reduceIte, Array.getD_eq_getD_getElem?,
      Array.getElem?_eq_getElem (show value.node < (upTo p σ j).scalars.size by omega),
      Option.getD_some]

/-- **Every conversion a retyping inserts passes the type check**: it reads an output of an
earlier step at a port that carries a scalar, at that step's new scalar, and writes a value of its
shape at the scalar its step reads it at, both scalars that `R` supports. -/
theorem cast_ok (hp : p.check R = .ok ()) (hσ : Supported R p σ) {j : Nat}
    (hj : j < p.nodes.size) {c : Nat}
    (hc : c < (conversions p σ (upTo p σ j) p.nodes[j]).length) :
    (p.retype σ).checkScalar R ((upTo p σ j).steps.size + c)
        (castStep (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])[c]).step = .ok () ∧
    (castStep (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])[c]).step.widthPorts.all
        (·.isWidthPositive) = true ∧
    (p.retype σ).StepOk R ((upTo p σ j).steps.size + c)
        (castStep (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])[c]).step := by
  obtain ⟨hpos, -, -⟩ := upTo_sizes (p := p) (σ := σ) (j := j) (by omega)
  have hmem := List.getElem_mem hc
  have hrun := (run_block (σ := σ) hj).1 c hc
  generalize (conversions p σ (upTo p σ j) p.nodes[j])[c] = x at hmem hrun ⊢
  obtain ⟨r, q, e⟩ := x
  obtain ⟨hr, target, ht, hconv, he⟩ := mem_conversions hmem
  simp only at hr hconv he
  rw [hpos] at ht
  simp only [conversion?, hpos] at hconv
  cases hq : p.portBefore j r with
  | none => simp [hq] at hconv
  | some q' =>
    simp only [hq] at hconv
    split at hconv
    · rename_i hcond
      cases hconv
      simp only [Bool.and_eq_true] at hcond
      obtain ⟨hs, -⟩ := hcond
      obtain ⟨e', he', hok⟩ := target_ok hp hσ hj hr hq hs ht
      have hscal : (p.retype σ).scalar ((upTo p σ j).steps.size + c) = e := by
        rw [retype_scalar, hrun]
        rfl
      obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hq
      have hrl : r.node < p.nodes.size := by omega
      obtain ⟨d₀, hd₀, -⟩ := scalar_of_output hp hq hs
      obtain ⟨e₀, he₀, hok₀⟩ := (news_ok hp hσ hrl).1 d₀ hd₀
      obtain ⟨hP, hS⟩ := portBefore_ref (σ := σ) (Nat.le_of_lt hj) hq
        (k := (upTo p σ j).steps.size + c) (Nat.le_add_right _ _)
      refine ⟨?_, rfl, ?_⟩
      · exact checkScalar_eq_ok_iff.2
          (.inl ⟨e', by rw [hscal, he, he'], rfl, Machine.checkScalar_index hok⟩)
      · simp only [castStep, StepOk]
        refine ⟨PortType.ofPort ((upTo p σ j).scalars.getD r.node none) q, e₀, e',
          by simp only [typeBefore, hP, hS, Option.map_some], ?_, rfl, ?_, rfl,
          (Machine.checkScalar_eq_ok.1 hok₀).2.2, (Machine.checkScalar_eq_ok.1 hok).2.2⟩
        · rw [dtype?_ofPort_scalar hs, scalars_getD (Nat.le_of_lt hj) hlt, he₀]
        · rw [hscal, he, he']
          rfl
    · cases hconv

/-- **Every step of the retyped program belongs to the block of one step of `p`**: the
conversions of that step, or the step itself. -/
theorem mem_block {k : Nat} (hk : k < (run p σ).steps.size) :
    ∃ j, ∃ hj : j < p.nodes.size, (upTo p σ j).steps.size ≤ k ∧
      k ≤ (upTo p σ j).steps.size + (conversions p σ (upTo p σ j) p.nodes[j]).length := by
  rw [run_eq_upTo] at hk
  suffices h : ∀ j ≤ p.nodes.size, k < (upTo p σ j).steps.size →
      ∃ j', ∃ hj : j' < p.nodes.size, (upTo p σ j').steps.size ≤ k ∧
        k ≤ (upTo p σ j').steps.size + (conversions p σ (upTo p σ j') p.nodes[j']).length from
    h _ le_rfl hk
  intro j
  induction j with
  | zero => intro _ h; simp [upTo] at h
  | succ j ih =>
    intro hj h
    rw [(run_block (σ := σ) (show j < p.nodes.size by omega)).2.2.2.2] at h
    by_cases hlt : k < (upTo p σ j).steps.size
    · exact ih (by omega) hlt
    · exact ⟨j, by omega, by omega, by omega⟩

/-- Mapping a step's operands keeps whether it is an input step, and its index. -/
theorem input_mapOperands (f : Ref → Ref) (s : Step) :
    (match s.mapOperands f with | .node (.input k _) => some k | _ => none) =
      (match s with | .node (.input k _) => some k | _ => none) := by
  rcases s with (_ | _ | _) | _ | _ | _ | _ | _ <;> rfl

end Retyping

open Retyping in
/-- **Retyping keeps the program's input steps**, in order, with their indices. -/
theorem inputIndices_retype (σ : Nat → Option DType) (p : Program) :
    (p.retype σ).inputIndices = p.inputIndices := by
  let g : Typed → Option Nat := fun n =>
    match n.step with | .node (.input k _) => some k | _ => none
  have key : ∀ j ≤ p.nodes.size,
      (upTo p σ j).steps.toList.filterMap g = (p.nodes.toList.take j).filterMap g := by
    intro j
    induction j with
    | zero => intro _; rfl
    | succ j ih =>
      intro hj
      have hcasts : (conversions p σ (upTo p σ j) p.nodes[j]).filterMap
          (g ∘ castStep (upTo p σ j)) = [] := by
        rw [List.filterMap_eq_nil_iff]
        intro x _
        rfl
      have hg : g ⟨p.nodes[j].step.mapOperands
          (operand (upTo p σ j) (conversions p σ (upTo p σ j) p.nodes[j])),
            retypedScalar σ (upTo p σ j).scalars (upTo p σ j).positions.size p.nodes[j]⟩ =
          g p.nodes[j] := input_mapOperands _ _
      rw [upTo_succ (show j < p.nodes.size by omega), add_steps, List.take_add_one,
        Array.getElem?_toList, Array.getElem?_eq_getElem (show j < p.nodes.size by omega)]
      simp only [Array.toList_push, Array.toList_append, List.filterMap_append, ih (by omega),
        Option.toList_some, List.filterMap_map, hcasts, List.append_nil, List.filterMap_cons, hg,
        List.filterMap_nil]
  have h := key p.nodes.size le_rfl
  rw [← run_eq_upTo, List.take_of_length_le (by simp)] at h
  exact h

open Retyping in
/-- **A checked program retyped at scalars that a runtime supports passes that runtime's check**
(`IR.Program.check`): for every program `p` that passes `p.check R` and every choice `σ` that
gives each step with a scalar either nothing or a valid scalar element type `R` supports, the
retyped program `p.retype σ` passes `check R`. Every step of `p` reads its operands at the scalars
it computes at or declares, through the conversions the retyping inserts. -/
theorem check_retype {R : Machine} {σ : Nat → Option DType} {p : Program}
    (hp : p.check R = .ok ()) (hσ : Supported R p σ) : (p.retype σ).check R = .ok () := by
  obtain ⟨-, -, houts, hne, hin⟩ := check_eq_ok_iff.1 hp
  have hnodes : (p.retype σ).nodes = (Retyping.run p σ).steps := rfl
  have hblock : ∀ k (x : Typed), (Retyping.run p σ).steps[k]? = some x →
      (p.retype σ).checkScalar R k x.step = .ok () ∧
        x.step.widthPorts.all (·.isWidthPositive) = true ∧ (p.retype σ).StepOk R k x.step := by
    intro k x hx
    have hk' : k < (Retyping.run p σ).steps.size := (Array.getElem?_eq_some_iff.1 hx).1
    obtain ⟨j, hj, hlo, hhi⟩ := mem_block hk'
    rcases Nat.lt_or_ge k ((upTo p σ j).steps.size +
        (conversions p σ (upTo p σ j) p.nodes[j]).length) with hlt | hge
    · obtain ⟨c, rfl⟩ : ∃ c, k = (upTo p σ j).steps.size + c :=
        ⟨k - (upTo p σ j).steps.size, by omega⟩
      have hc : c < (conversions p σ (upTo p σ j) p.nodes[j]).length := by omega
      rw [(run_block (σ := σ) hj).1 c hc, Option.some.injEq] at hx
      subst hx
      exact cast_ok hp hσ hj hc
    · obtain rfl : k = (upTo p σ j).steps.size +
          (conversions p σ (upTo p σ j) p.nodes[j]).length := by omega
      rw [(run_block (σ := σ) hj).2.1, Option.some.injEq] at hx
      subst hx
      obtain ⟨h₁, h₂⟩ := image_ok hp hσ hj
      refine ⟨h₁, ?_, h₂⟩
      rw [Step.widthPorts_mapOperands]
      exact ((check_eq_ok_iff.1 hp).1 j hj).2
  have hat : ∀ k (hk : k < (p.retype σ).nodes.size),
      (Retyping.run p σ).steps[k]? = some (p.retype σ).nodes[k] :=
    fun k hk => Array.getElem?_eq_getElem hk
  refine check_eq_ok_iff.2 ⟨fun k hk => ⟨(hblock k _ (hat k hk)).1, (hblock k _ (hat k hk)).2.1⟩,
    fun k hk => checkStep_eq_ok_iff.2 (hblock k _ (hat k hk)).2.2, ?_, ?_, ?_⟩
  · intro r' hr'
    obtain ⟨r, hr, rfl⟩ := Array.mem_map.1 hr'
    obtain ⟨q, hq⟩ := houts r hr
    have hq' : p.portBefore p.nodes.size r = some q := Graph.portBefore_eq_some_iff.2 hq
    obtain ⟨h₁, -⟩ := portBefore_ref (σ := σ) le_rfl hq' (k := (p.retype σ).nodes.size)
      (by rw [hnodes, run_eq_upTo])
    refine ⟨q, Graph.portBefore_eq_some_iff.1 ?_⟩
    rw [run_eq_upTo]
    exact h₁
  · simpa [retype, retypeWith] using hne
  · rw [inputIndices_retype]
    exact hin

namespace Retyping

variable {p : Program} {σ : Nat → Option DType} {R : Machine}

/-- In a checked program, a step that converts its operands, at its own scalar, reads each operand
that carries a scalar at the operand's own scalar. -/
theorem target_own (hp : p.check R = .ok ()) {j : Nat} (hj : j < p.nodes.size) {r : Ref}
    {q : Port} (hr : r ∈ p.nodes[j].step.operands) (hq : p.portBefore j r = some q)
    (hs : q.kind.isScalar = true) {target : Ref → Option DType}
    (ht : readsAt p (p.scalar j) p.nodes[j].step = some target) : target r = p.scalar r.node :=
  (readsAt_target hp hj hr hq hs ht).elim (fun h => h.1.trans h.2.symm) id

/-- The retyping of the first `j` steps of `p` at its own scalars: the first `j` steps themselves,
each at its own position with its own scalar. -/
def selfState (p : Program) (j : Nat) : Retyping where
  steps := (p.nodes.toList.take j).toArray
  origins := (List.range j).toArray
  positions := (List.range j).toArray
  scalars := ((p.nodes.toList.take j).map (·.scalar)).toArray

/-- **Retyping a checked program at its own scalars changes no step**: the retyping of its first
`j` steps is `selfState`. -/
theorem upTo_self (hp : p.check R = .ok ())
    (hσ : ∀ i d, σ i = some d → (p.scalar i).isSome = true → p.scalar i = some d) {j : Nat}
    (hj : j ≤ p.nodes.size) : upTo p σ j = selfState p j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have hjl : j < p.nodes.size := by omega
    rw [upTo_succ hjl, ih (by omega)]
    have hpos : (selfState p j).positions.size = j := by simp [selfState]
    have hsize : (selfState p j).steps.size = j := by simp [selfState]; omega
    have hscalars : ∀ r < j, (selfState p j).scalars.getD r none = p.scalar r := fun r hr => by
      simp [selfState, Array.getD_eq_getD_getElem?, hr,
        scalar_eq (show r < p.nodes.size by omega),
        Array.getElem?_eq_getElem (show r < p.nodes.size by omega)]
    -- the step keeps its scalar
    have hsc : retypedScalar σ (selfState p j).scalars j p.nodes[j] = p.nodes[j].scalar := by
      unfold retypedScalar
      split
      · rename_i holds value port m hn
        split
        · rename_i hport
          have hst := checkStep_eq_ok_iff.1 ((check_eq_ok_iff.1 hp).2.1 j hjl)
          rw [hn] at hst
          obtain ⟨-, hv, hvs⟩ := hst
          obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hv
          rw [Array.getD_eq_getD_getElem?, ← Array.getD_eq_getD_getElem?] at *
          have := hscalars value.node hlt
          rw [Array.getD_eq_getD_getElem?] at this
          simp only [Array.getD_eq_getD_getElem?]
          rw [show (selfState p j).scalars[value.node]?.getD p.nodes[j].scalar =
              (selfState p j).scalars[value.node]?.getD none by
            have hl : value.node < (selfState p j).scalars.size := by simp [selfState]; omega
            simp [Array.getElem?_eq_getElem hl]]
          rw [this, hvs hport, scalar_eq hjl]
        · rfl
      · split
        · rename_i hb
          simp only [Bool.and_eq_true] at hb
          cases he : σ j with
          | none => simp
          | some d =>
            have := hσ j d he (by rw [scalar_eq hjl]; exact hb.2)
            rw [scalar_eq hjl] at this
            simp [this]
        · rfl
    -- no operand is converted
    have hconv : conversions p σ (selfState p j) p.nodes[j] = [] := by
      unfold conversions
      rw [hpos, hsc, ← scalar_eq hjl]
      split
      · rename_i target ht
        rw [List.filterMap_eq_nil_iff]
        intro r hr
        simp only [Option.map_eq_none_iff]
        unfold conversion?
        rw [hpos]
        cases hq : p.portBefore j r with
        | none => rfl
        | some q =>
          simp only
          split
          · rename_i hcond
            simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hcond
            obtain ⟨hs, hne⟩ := hcond
            obtain ⟨hlt, -⟩ := Graph.portBefore_eq_some_iff.1 hq
            exact absurd ((hscalars r.node hlt).trans
              (target_own hp hjl (Array.mem_toList_iff.1 (List.mem_eraseDups.1 hr)) hq hs ht).symm)
              hne
          · rfl
      · rfl
    -- the step reads its operands where they are
    have hop : p.nodes[j].step.mapOperands (operand (selfState p j) []) = p.nodes[j].step :=
      Step.mapOperands_eq_self fun r _ => by
        simp only [operand, List.findIdx?_nil, ref, selfState, Array.getD_eq_getD_getElem?]
        by_cases hr : r.node < j
        · simp [hr]
        · simp [hr]
    simp only [add, hconv, hsc, hpos, hsize, hop, List.map_nil, List.length_nil,
      Array.replicate_zero, Nat.add_zero]
    simp only [selfState, List.take_add_one, Array.getElem?_toList,
      Array.getElem?_eq_getElem hjl, Option.toList_some, List.map_append, List.map_cons,
      List.map_nil, Retyping.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> apply Array.toList_inj.1 <;>
      simp [List.range_succ]

end Retyping

open Retyping in
/-- **A checked program retyped at its own scalars is itself**: where `σ` gives each step that has
a scalar nothing or its own scalar, `p.retype σ = p`, so a retyping that chooses nothing new
changes no step of any checked program. -/
theorem retype_self {R : Machine} {σ : Nat → Option DType} {p : Program} (hp : p.check R = .ok ())
    (hσ : ∀ i d, σ i = some d → (p.scalar i).isSome = true → p.scalar i = some d) :
    p.retype σ = p := by
  have h := upTo_self (σ := σ) hp hσ le_rfl
  rw [← run_eq_upTo] at h
  obtain ⟨⟨nodes, outputs⟩⟩ := p
  simp only [retype, retypeWith, h, selfState]
  congr
  · simp
  · conv_rhs => rw [← Array.map_id' outputs]
    refine Array.map_congr_left fun r _ => ?_
    simp only [ref, Array.getD_eq_getD_getElem?]
    by_cases hr : r.node < nodes.size
    · simp [hr]
    · simp [hr]

/-! ## Constants and arguments at the new types -/

/-- The entries of a tensor of the scalar `d` rounded to the scalar `e`, nearest, ties to even
(`Machine.castTensor`). -/
def castEntries (R : Machine) (d e : DType) {s : Shape}
    (x : @Tensor (R.Carrier d) s (R.storage d)) :
    Except String (@Tensor (R.Carrier e) s (R.storage e)) :=
  if h : d.isScalar = true ∧ e.isScalar = true then do
    let (y, _) ← R.castTensor d e .nearest (transportTensor (R.entry_carrier h.1).symm x)
    pure (transportTensor (R.entry_carrier h.2) y)
  else throw s!"IR: a conversion from {d} to {e}, which are not both scalars"

/-- **A value at a port that carries a scalar, converted to the scalar `e`**: its entries rounded
to `e` (`castEntries`) at the same port. A value already at `e`, and a Boolean, integer or index
value, is unchanged. -/
def Value.castScalar (R : Machine) (e : DType) : Value R → Except String (Value R)
  | ⟨⟨⟨.value, s⟩, some d⟩, x⟩ => if d = e then pure ⟨⟨⟨.value, s⟩, some d⟩, x⟩ else do
      pure ⟨⟨⟨.value, s⟩, some e⟩, ← castEntries R d e x⟩
  | ⟨⟨⟨.frozen, s⟩, some d⟩, x⟩ => if d = e then pure ⟨⟨⟨.frozen, s⟩, some d⟩, x⟩ else do
      pure ⟨⟨⟨.frozen, s⟩, some e⟩, ← castEntries R d e x⟩
  | ⟨⟨⟨.detached, s⟩, some d⟩, x⟩ => if d = e then pure ⟨⟨⟨.detached, s⟩, some d⟩, x⟩ else do
      pure ⟨⟨⟨.detached, s⟩, some e⟩, ← castEntries R d e x⟩
  | v => pure v

/-- **The payload of the retyped program**: each step's content at the step it belongs to, with a
constant converted to its step's new scalar (`Value.castScalar`), and nothing at a conversion. -/
def Payload.retype {R : Machine} (σ : Nat → Option DType) (p : Program) (P : Payload R) :
    Except String (Payload R) := do
  let st := Retyping.run p σ
  let contents ← (List.range st.steps.size).mapM fun k => do
    let o := st.origins.getD k 0
    if st.positions[o]? = some k then
      match P.content o, st.scalars[o]? with
      | .const v, some (some e) => pure (.const (← v.castScalar R e))
      | c, _ => pure c
    else pure .none
  pure { contents := contents.toArray, device := P.device }

/-- **Arguments of `p` for the program `q` that retypes it**: each argument at the scalar of the
input step of `p` that reads it, converted to the scalar of the same input step of `q`
(`Value.castScalar`). An argument of any other type is unchanged, so `q`'s own check
(`checkArguments`) takes one that is already at the type `q` reads, and refuses the rest. -/
def castArguments {R : Machine} (p q : Program) (args : Array (Value R)) :
    Except String (Array (Value R)) := do
  let types := (← p.argumentTypes 0).zip (← q.argumentTypes 0)
  unless types.length = args.size do
    throw s!"IR: {args.size} arguments for {types.length} inputs"
  (args.toList.zip types).toArray.mapM fun (a, t, t') => match t'.scalar with
    | some e => if a.type.scalar == t.scalar then a.castScalar R e else pure a
    | none => pure a

end TorchLean.IR.Program
