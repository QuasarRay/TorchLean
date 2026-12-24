/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Program.Step
public import TorchLean.NN.IR.Spec

/-!
# Specs of typed programs, composed from operator relations

A typed program (`IR.Program`) runs each step at its scalar on a runtime `R` (`IR.Program.step`).
`IR.Program.Semantics R` says what its operator and pullback steps may return: at each scalar with
arithmetic, an operator semantics (`TorchLean.Op.Semantics`) of forward invocations, and for each
operator a relation `near` between the outputs a step may return and those its computation returns
(`Eq` by default). `Semantics.table R` is the operator table's, and `Semantics.ofChoices R C` the
outputs `Op.allowed C` gives at every scalar under a set of choices `C` (`TorchLean.Op.Choices`).

`IR.Program.specAt S p P` checks the program and its payload, then runs its steps relationally
(`IR.runSpec`), step `i` under the semantics `S i`: an operator step that is not a custom one, at a
scalar with arithmetic, may return any outputs `S i` allows on its inputs read at that scalar
(`Program.opSpec`), and every other step its own outputs. Conversion flags are not part of the
spec. `IR.Program.spec S` is the case of one semantics at every step, and the choices a spec
resolves step by step (`IR.Choices`) give one semantics per step. One definition serves every
semantics:

- `Program.spec_table`: under the table's semantics the spec is the evaluator, flags forgotten;
- `Program.specAt_mono`, `Program.spec_mono`: program refinement composes from operator
  refinement, step by step;
- `Program.refines_specAt`, `Program.refines_spec`: the evaluator refines the spec under every
  semantics above the table's at each step, such as `Semantics.ofChoices R C` for choices `C` that
  admit each operator's own choice (`Semantics.table_le_ofChoices`).

`Program.run_eq_ok_iff` says what a run with any step function is: the checks, and the relational
run of the step function, flags forgotten.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics.Refine (Spec Refines Level.bits)
open FloatLib.Floats.ExecFloat (ConversionStatus)

namespace IR.Program

/-- **What the operator and pullback steps of typed programs on `R` may return**: at each scalar
with arithmetic, a semantics of forward invocations (`invoke`), and for each operator a relation
`near` between the outputs a step may return and those its computation returns. -/
structure Semantics (R : Machine) where
  /-- The outputs each operator allows at a scalar with arithmetic `ctx`. -/
  invoke : (d : DType) → Context (R.Carrier d) → @Op.Semantics (R.Carrier d) (R.storage d)
  /-- How far the outputs of a step of an operator may lie from those its computation returns. -/
  near : Operator → List (Value R) → List (Value R) → Prop := fun _ => Eq

variable {R : Machine}

/-- The table's semantics: each operator's checked invocation, and every step's own outputs. -/
def Semantics.table (R : Machine) : Semantics R :=
  ⟨fun d ctx => @Op.invokeSpec _ (R.storage d) ctx (R.capabilities d), fun _ => Eq⟩

/-- The outputs `Op.allowed C` gives at every scalar, with no relaxation. -/
def Semantics.ofChoices (R : Machine) (C : Op.Choices) : Semantics R :=
  ⟨fun d ctx => @Op.allowed _ (R.storage d) ctx (R.capabilities d) C, fun _ => Eq⟩

/-- `S ≤ S'`: at every scalar and arithmetic `S'` allows every invocation `S` allows, and relates
every pair of outputs `S` relates. -/
instance : Preorder (Semantics R) where
  le S S' := (∀ d ctx, letI := R.storage d; S.invoke d ctx ≤ S'.invoke d ctx) ∧
    ∀ o vs ws, S.near o vs ws → S'.near o vs ws
  le_refl S := ⟨fun d ctx => letI := R.storage d; le_refl (S.invoke d ctx), fun _ _ _ h => h⟩
  le_trans _ _ _ h h' := ⟨fun d ctx => letI := R.storage d; le_trans (h.1 d ctx) (h'.1 d ctx),
    fun o vs ws hn => h'.2 o vs ws (h.2 o vs ws hn)⟩

/-- The table's semantics is below the choices `C` at every scalar, where `C` admits the own
choice of each operator that passes `Op.check`. -/
theorem Semantics.table_le_ofChoices (R : Machine) {C : Op.Choices}
    (hC : ∀ {ins outs : List Port} (op : Op ins outs), op.check = .ok () → C op op.ownChoice) :
    Semantics.table R ≤ Semantics.ofChoices R C :=
  ⟨fun d ctx => @Op.invokeSpec_le_allowed _ (R.storage d) ctx (R.capabilities d) C hC,
    fun _ _ _ h => h⟩

variable (S : Semantics R) (p : Program) (P : Payload R) (args : Array (Value R))

/-- **What operator step `i` of `o` reading `refs` may return under `S`**: at a scalar `e` with
arithmetic `ctx` and an operator that is not a custom operation, the outputs `S.invoke e ctx`
allows on the inputs read and converted as `runOp` reads them; at a custom operation, or without
arithmetic or scalar, the step's own outputs. -/
def opSpec (i : Nat) (o : Operator) (refs : Array Ref) :
    Spec (Array (List (Value R))) (List (Value R)) := fun earlier ws =>
  match (Step.node (.op o refs)).custom?, p.scalar i with
  | none, some e => match R.arithmetic e with
    | some ctx => letI := R.storage e; ∃ inputs results,
        refs.toList.mapM (fun r => do (← r.read earlier).toErased (some e)) = .ok inputs ∧
          (S.invoke e ctx).allows o.2.2 inputs results ∧ ws = results.map (Value.ofErased (some e))
    | none => ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl)
  | _, _ => ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl)

/-- **What step `n` with id `i` may return under `S`**: at an operator step, outputs `S.near`
relates to outputs `opSpec` allows; at a pullback, outputs `S.near` relates to the step's own; at
every other step its own outputs (`Program.step`). Conversion flags are not part of the spec. -/
def stepSpec (i : Nat) : Step → Spec (Array (List (Value R))) (List (Value R))
  | .node (.op o refs) => fun earlier vs =>
      ∃ ws, S.near o vs ws ∧ opSpec S p P args i o refs earlier ws
  | .pullback o refs cots => fun earlier vs => ∃ ws fl, S.near o vs ws ∧
      p.step R P args earlier i (.pullback o refs cots) = .ok (ws, fl)
  | n => fun earlier vs => ∃ fl, p.step R P args earlier i n = .ok (vs, fl)

/-- **The traces of a typed program whose step `i` runs under `S i`**: its checks, and the tables of
the outputs of every step that a relational run of its steps allows, step `i` under `S i`. -/
def traces (S : Nat → Semantics R) (p : Program) (P : Payload R) :
    Spec (Array (Value R)) (Array (List (Value R))) := fun args values =>
  p.check R = .ok () ∧ P.check p = .ok () ∧ args.size = p.arity ∧
    runSpec (fun i => p.stepSpec (S i) P args i) (p.nodes.toList.map (·.step)) #[] values

/-- **The spec of a typed program whose step `i` runs under `S i`**: the tables of its traces, read
at its outputs. -/
def specAt (S : Nat → Semantics R) (p : Program) (P : Payload R) :
    Spec (Array (Value R)) (List (Value R)) := fun args outs =>
  ∃ values, p.traces S P args values ∧ p.outputs.toList.mapM (·.read values) = .ok outs

/-- **The spec of a typed program** under `S`: `specAt` with `S` at every step. -/
def spec : Spec (Array (Value R)) (List (Value R)) := p.specAt (fun _ => S) P

variable {S p P args}

/-- The operator of a step: that of an operator node or of a pullback, and `none` at any other
step, whose spec reads no semantics. -/
def Step.operator? : Step → Option Operator
  | .node (.op o _) | .pullback o _ _ => some o
  | _ => none

/-- **`S` allows at the operator `o` only what `S'` allows there**: every invocation of `o` at
every scalar with arithmetic, and the outputs `near` relates at `o`. -/
def Semantics.LeAt (S S' : Semantics R) (o : Operator) : Prop :=
  (∀ d ctx, letI := R.storage d; ∀ xs ys,
    (S.invoke d ctx).allows o.2.2 xs ys → (S'.invoke d ctx).allows o.2.2 xs ys) ∧
    ∀ vs ws, S.near o vs ws → S'.near o vs ws

/-- A semantics below another is below it at every operator. -/
theorem Semantics.leAt_of_le {S' : Semantics R} (h : S ≤ S') (o : Operator) : S.LeAt S' o :=
  ⟨fun d ctx _ _ hs => by
    let _ : Storage (R.Carrier d) := R.storage d
    obtain ⟨_, hs', rfl⟩ := h.1 d ctx _ _ o.2.2 rfl hs
    exact hs', h.2 o⟩

/-- **An operator step allows more under a semantics that allows more at its operator.** -/
theorem opSpec_mono_at {S' : Semantics R} {o : Operator} (h : S.LeAt S' o) (i : Nat)
    (refs : Array Ref) (earlier : Array (List (Value R))) (ws : List (Value R)) :
    opSpec S p P args i o refs earlier ws → opSpec S' p P args i o refs earlier ws := by
  unfold opSpec
  split
  · rename_i e hcus hsc
    split
    · rename_i ctx hctx
      rintro ⟨inputs, results, hin, hs, hws⟩
      exact ⟨inputs, results, hin, h.1 e ctx inputs results hs, hws⟩
    · exact fun hw => hw
  · exact fun hw => hw

/-- **A step allows more under a semantics that allows more at its operator**, and the same at a
step without one. -/
theorem stepSpec_mono_at {S' : Semantics R} {n : Step} (h : ∀ o ∈ n.operator?, S.LeAt S' o)
    (i : Nat) (earlier : Array (List (Value R))) (vs : List (Value R)) :
    p.stepSpec S P args i n earlier vs → p.stepSpec S' P args i n earlier vs := by
  unfold stepSpec
  split
  · rename_i o refs
    have ho := h o rfl
    rintro ⟨ws, hn, hs⟩
    exact ⟨ws, ho.2 _ _ hn, opSpec_mono_at ho i _ earlier ws hs⟩
  · rename_i o refs cots
    rintro ⟨ws, fl, hn, hs⟩
    exact ⟨ws, fl, (h o rfl).2 _ _ hn, hs⟩
  · exact fun hv => hv

/-- **A typed program has more traces under semantics that allow more at the operator of each of
its steps.** -/
theorem traces_mono_at {S S' : Nat → Semantics R} {p : Program} {P : Payload R}
    {args : Array (Value R)} {values : Array (List (Value R))}
    (h : ∀ i (hi : i < p.nodes.size), ∀ o ∈ p.nodes[i].step.operator?, (S i).LeAt (S' i) o)
    (hv : p.traces S P args values) : p.traces S' P args values :=
  let ⟨hc, hP, hs, hrun⟩ := hv
  ⟨hc, hP, hs, runSpec_mono_at _ (fun j hj pre vs hst => by
    simp only [List.length_map, Array.length_toList] at hj
    simp only [Array.size_empty, Nat.zero_add, List.getElem_map, Array.getElem_toList] at hst ⊢
    exact stepSpec_mono_at (h j hj) j pre vs hst) hrun⟩

/-- **What `S` allows at the operator `o`, some member of the family `T` with `Q` allows there**:
the outputs of each invocation of `o` with the outputs `S.near` relates to them, by one member, and
the outputs `S.near` relates to those a step runs as declared. -/
def Semantics.AmongAt {X : Type*} (S : Semantics R) (T : X → Semantics R) (Q : X → Prop)
    (o : Operator) : Prop :=
  (∀ d ctx, letI := R.storage d; ∀ xs ys vs, (S.invoke d ctx).allows o.2.2 xs ys →
    S.near o vs (ys.map (Value.ofErased (some d))) → ∃ x, Q x ∧
      ((T x).invoke d ctx).allows o.2.2 xs ys ∧
        (T x).near o vs (ys.map (Value.ofErased (some d)))) ∧
    ∀ vs ws, S.near o vs ws → ∃ x, Q x ∧ (T x).near o vs ws

/-- What a member with `Q` allows, a member with a weaker `Q'` allows. -/
theorem Semantics.AmongAt.imp {X : Type*} {T : X → Semantics R} {Q Q' : X → Prop} {o : Operator}
    (h : S.AmongAt T Q o) (hQ : ∀ x, Q x → Q' x) : S.AmongAt T Q' o :=
  ⟨fun d ctx xs ys vs hs hn => let ⟨x, hx, h⟩ := h.1 d ctx xs ys vs hs hn; ⟨x, hQ x hx, h⟩,
    fun vs ws hn => let ⟨x, hx, h⟩ := h.2 vs ws hn; ⟨x, hQ x hx, h⟩⟩

/-- **A step under a semantics that is among a family is a step under a member of it**, one with
`Q` at a step with an operator. -/
theorem stepSpec_among {X : Type*} [Nonempty X] {T : X → Semantics R} {Q : X → Prop} {n : Step}
    (h : ∀ o ∈ n.operator?, S.AmongAt T Q o) {i : Nat} {earlier : Array (List (Value R))}
    {vs : List (Value R)} (hs : p.stepSpec S P args i n earlier vs) :
    ∃ x, (∀ o ∈ n.operator?, Q x) ∧ p.stepSpec (T x) P args i n earlier vs := by
  unfold stepSpec at hs
  split at hs
  · rename_i o refs
    have ho := h o rfl
    obtain ⟨ws, hn, hs⟩ := hs
    have own (hw : ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl))
        (heq : ∀ S' : Semantics R, opSpec S' p P args i o refs earlier ws ↔
          ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl)) :
        ∃ x, (∀ o' ∈ (Step.node (.op o refs)).operator?, Q x) ∧
          p.stepSpec (T x) P args i (.node (.op o refs)) earlier vs := by
      obtain ⟨x, hQ, hx⟩ := ho.2 vs ws hn
      exact ⟨x, fun _ _ => hQ, ws, hx, (heq _).2 hw⟩
    cases hcus : (Step.node (.op o refs)).custom? with
    | some c =>
      have heq (S' : Semantics R) : opSpec S' p P args i o refs earlier ws ↔
          ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl) := by
        simp only [opSpec, hcus]
      exact own ((heq S).1 hs) heq
    | none =>
      cases hsc : p.scalar i with
      | none =>
        have heq (S' : Semantics R) : opSpec S' p P args i o refs earlier ws ↔
            ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl) := by
          simp only [opSpec, hcus, hsc]
        exact own ((heq S).1 hs) heq
      | some e =>
        cases har : R.arithmetic e with
        | none =>
          have heq (S' : Semantics R) : opSpec S' p P args i o refs earlier ws ↔
              ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl) := by
            simp only [opSpec, hcus, hsc, har]
          exact own ((heq S).1 hs) heq
        | some ctx =>
          simp only [opSpec, hcus, hsc, har] at hs
          obtain ⟨inputs, results, hin, hr, rfl⟩ := hs
          obtain ⟨x, hQ, hrx, hnx⟩ := ho.1 e ctx inputs results vs hr hn
          refine ⟨x, fun _ _ => hQ, _, hnx, ?_⟩
          simp only [opSpec, hcus, hsc, har]
          exact ⟨inputs, results, hin, hrx, rfl⟩
  · rename_i o refs cots
    obtain ⟨ws, fl, hn, hs⟩ := hs
    obtain ⟨x, hQ, hx⟩ := (h o rfl).2 vs ws hn
    exact ⟨x, fun _ _ => hQ, ws, fl, hx, hs⟩
  · rename_i hop hpull
    refine ⟨Classical.arbitrary X, fun o ho => ?_, ?_⟩
    · unfold Step.operator? at ho
      split at ho
      · exact absurd rfl (hop _ _)
      · exact absurd rfl (hpull _ _ _)
      · cases ho
    · unfold stepSpec
      split
      · exact absurd rfl (hop _ _)
      · exact absurd rfl (hpull _ _ _)
      · exact hs

/-- **A trace of a typed program whose steps' semantics are among families is a trace at one member
of the family per step**, one with `Q i` at each step `i` with an operator. -/
theorem traces_among {X : Type*} [Nonempty X] {S : Nat → Semantics R}
    {T : Nat → X → Semantics R} {Q : Nat → X → Prop} {p : Program} {P : Payload R}
    {args : Array (Value R)} {values : Array (List (Value R))}
    (h : ∀ i (hi : i < p.nodes.size), ∀ o ∈ p.nodes[i].step.operator?, (S i).AmongAt (T i) (Q i) o)
    (hv : p.traces S P args values) :
    ∃ x : Nat → X, (∀ i (hi : i < p.nodes.size), ∀ o ∈ p.nodes[i].step.operator?, Q i (x i)) ∧
      p.traces (fun i => T i (x i)) P args values := by
  obtain ⟨hc, hP, hs, hrun⟩ := hv
  obtain ⟨x, hQ, hx⟩ := runSpec_exists
    (Q := fun i x => ∀ (hi : i < p.nodes.size), ∀ o ∈ p.nodes[i].step.operator?, Q i x)
    (spec := fun i x => p.stepSpec (T i x) P args i) _ (fun j hj pre vs hst => by
      simp only [List.length_map, Array.length_toList] at hj
      simp only [Array.size_empty, Nat.zero_add, List.getElem_map, Array.getElem_toList] at hst ⊢
      obtain ⟨x, hQ, hx⟩ := stepSpec_among (h j hj) hst
      exact ⟨x, fun _ => hQ, hx⟩) hrun
  refine ⟨x, fun i hi o ho => ?_, hc, hP, hs, hx⟩
  have := hQ i (by simpa using hi)
  simp only [Array.size_empty, Nat.zero_add] at this
  exact this hi o ho

/-- A typed program has more traces under semantics that allow more at every step. -/
theorem traces_mono {S S' : Nat → Semantics R} (h : ∀ i, S i ≤ S' i) {p : Program}
    {P : Payload R} {args : Array (Value R)} {values : Array (List (Value R))}
    (hv : p.traces S P args values) : p.traces S' P args values :=
  traces_mono_at (fun i _ o _ => Semantics.leAt_of_le (h i) o) hv

/-- **Program refinement composes from operator refinement**, step by step, for every typed
program. -/
theorem specAt_mono {S S' : Nat → Semantics R} (h : ∀ i, S i ≤ S' i) (p : Program)
    (P : Payload R) : Refines Eq Level.bits (p.specAt S P) (p.specAt S' P) :=
  Refines.of_le fun _ _ ⟨values, hv, hout⟩ => ⟨values, traces_mono h hv, hout⟩

/-- **Program refinement composes from operator refinement**, for every typed program. -/
theorem spec_mono {S' : Semantics R} (h : S ≤ S') (p : Program) (P : Payload R) :
    Refines Eq Level.bits (p.spec S P) (p.spec S' P) :=
  specAt_mono (fun _ => h) p P

/-- Under the table's semantics an operator step allows exactly its own outputs. -/
theorem opSpec_table (i : Nat) (o : Operator) (refs : Array Ref)
    (earlier : Array (List (Value R))) (ws : List (Value R)) :
    opSpec (Semantics.table R) p P args i o refs earlier ws ↔
      ∃ fl, p.step R P args earlier i (.node (.op o refs)) = .ok (ws, fl) := by
  unfold opSpec
  split
  · rename_i e hcus hsc
    split
    · rename_i ctx hctx
      obtain ⟨ins, outs, f⟩ := o
      let _ : Storage (R.Carrier e) := R.storage e
      let _ : Context (R.Carrier e) := ctx
      let _ : Op.Capabilities (R.Carrier e) := R.capabilities e
      constructor
      · rintro ⟨inputs, results, hin, hs, rfl⟩
        refine ⟨{}, (step_op_arithmetic hsc hctx hcus).2 ⟨rfl, results, ?_, rfl⟩⟩
        rw [hin]
        exact hs
      · rintro ⟨fl, h⟩
        obtain ⟨-, outputs, hs, rfl⟩ := (step_op_arithmetic hsc hctx hcus).1 h
        obtain ⟨values, -, -, -, hin, -⟩ := Op.invoke_eq_ok hs
        exact ⟨values, outputs, hin, by show _ = _; rwa [hin] at hs, rfl⟩
    · exact Iff.rfl
  · exact Iff.rfl

/-- Under the table's semantics a step allows exactly its own outputs, flags forgotten. -/
theorem stepSpec_table (i : Nat) (n : Step) (earlier : Array (List (Value R)))
    (vs : List (Value R)) :
    p.stepSpec (Semantics.table R) P args i n earlier vs ↔
      ∃ fl, p.step R P args earlier i n = .ok (vs, fl) := by
  unfold stepSpec
  split
  · rename_i o refs
    exact ⟨fun ⟨_, hn, hs⟩ => hn ▸ (opSpec_table i o refs earlier _).1 hs,
      fun h => ⟨vs, rfl, (opSpec_table i o refs earlier vs).2 h⟩⟩
  · exact ⟨fun ⟨_, fl, hn, hs⟩ => ⟨fl, hn ▸ hs⟩, fun ⟨fl, hs⟩ => ⟨vs, fl, rfl, hs⟩⟩
  · exact Iff.rfl

/-- A fold of steps that merges their flags from `f₀` succeeds with the outputs `values` and some
flags exactly when the relational run of the steps, flags forgotten, allows `values`. -/
theorem foldlM_flags_eq_ok_iff
    {step : Array (List (Value R)) → Nat → Step →
      Except String (List (Value R) × ConversionStatus)} :
    ∀ (l : List Step) (earlier values : Array (List (Value R))) (f₀ : ConversionStatus),
      (∃ flags, l.foldlM (fun (earlier, flags) n => do
          let (vs, raised) ← step earlier earlier.size n
          pure (earlier.push vs, flags.merge raised)) (earlier, f₀) = .ok (values, flags)) ↔
        runSpec (fun i n e vs => ∃ fl, step e i n = .ok (vs, fl)) l earlier values
  | [], earlier, values, f₀ => by
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, runSpec]
      exact ⟨fun ⟨_, h, _⟩ => h.symm, fun h => ⟨f₀, h.symm, rfl⟩⟩
  | n :: rest, earlier, values, f₀ => by
      simp only [List.foldlM_cons, runSpec]
      constructor
      · rintro ⟨flags, h⟩
        obtain ⟨st, hst, h⟩ := Except.bind_eq_ok_iff.1 h
        obtain ⟨⟨vs, raised⟩, hs, hst⟩ := Except.bind_eq_ok_iff.1 hst
        cases hst
        exact ⟨vs, ⟨raised, hs⟩, (foldlM_flags_eq_ok_iff rest _ values _).1 ⟨flags, h⟩⟩
      · rintro ⟨vs, ⟨raised, hs⟩, hrest⟩
        obtain ⟨flags, h⟩ := (foldlM_flags_eq_ok_iff rest _ values (f₀.merge raised)).2 hrest
        exact ⟨flags, Except.bind_eq_ok_iff.2 ⟨(earlier.push vs, f₀.merge raised),
          Except.bind_eq_ok_iff.2 ⟨(vs, raised), hs, rfl⟩, h⟩⟩

/-- **A run of a typed program with any step function** succeeds with the outputs `values` of its
steps, and some flags, exactly when the program, its payload and the arguments pass their checks
and the relational run of the step function, flags forgotten, allows `values`. -/
theorem run_eq_ok_iff {p : Program} {P : Payload R} {args : Array (Value R)}
    {step : Array (List (Value R)) → Nat → Step →
      Except String (List (Value R) × ConversionStatus)} {values : Array (List (Value R))} :
    (∃ flags, p.run R P args step = .ok (values, flags)) ↔
      p.check R = .ok () ∧ P.check p = .ok () ∧ args.size = p.arity ∧
        runSpec (fun i n e vs => ∃ fl, step e i n = .ok (vs, fl)) (p.nodes.toList.map (·.step))
          #[] values := by
  cases hc : p.check R with
  | error e => simp [run, hc, bind, Except.bind]
  | ok u =>
    cases u
    cases hP : P.check p with
    | error e => simp [run, hc, hP, bind, Except.bind]
    | ok v =>
      cases v
      by_cases hs : args.size = p.arity
      · have hrun : p.run R P args step = (p.nodes.toList.map (·.step)).foldlM
            (fun (earlier, flags) n => do
              let (vs, raised) ← step earlier earlier.size n
              pure (earlier.push vs, flags.merge raised)) (#[], {}) := by
          simp only [run, hc, hP, hs]
          exact runFrom_flags step (p.nodes.toList.map (·.step)) #[] {}
        rw [hrun, foldlM_flags_eq_ok_iff]
        exact ⟨fun h => ⟨rfl, rfl, hs, h⟩, fun h => h.2.2.2⟩
      · simp [run, hc, hP, hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- **Under the table's semantics the traces of a typed program are its run**, flags forgotten, for
every program, payload and arguments. -/
theorem traces_table (p : Program) (P : Payload R) (args : Array (Value R))
    (values : Array (List (Value R))) :
    p.traces (fun _ => Semantics.table R) P args values ↔
      ∃ flags, p.run R P args = .ok (values, flags) := by
  rw [run_eq_ok_iff]
  exact and_congr Iff.rfl <| and_congr Iff.rfl <| and_congr Iff.rfl <| runSpec_congr
    (fun i n e vs => stepSpec_table (p := p) (P := P) (args := args) i n e vs) _

/-- **Under the table's semantics the spec of a typed program is its evaluator**, flags forgotten,
for every program, payload and arguments. -/
theorem spec_table (p : Program) (P : Payload R) (args : Array (Value R)) (outs : List (Value R)) :
    p.spec (Semantics.table R) P args outs ↔ ∃ flags, p.eval R P args = .ok (outs, flags) := by
  constructor
  · rintro ⟨values, hv, hout⟩
    obtain ⟨flags, hf⟩ := (traces_table p P args values).1 hv
    refine ⟨flags, ?_⟩
    rw [eval, hf]
    simp only [bind, Except.bind, hout, pure, Except.pure]
  · rintro ⟨flags, h⟩
    obtain ⟨⟨values, flags'⟩, hr, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨os, ho, h⟩ := Except.bind_eq_ok_iff.1 h
    cases h
    exact ⟨values, (traces_table p P args values).2 ⟨_, hr⟩, ho⟩

/-- The evaluator of a typed program refines its spec under every semantics above the table's at
each step, flags forgotten. -/
theorem refines_specAt {S : Nat → Semantics R} (hS : ∀ i, Semantics.table R ≤ S i)
    (p : Program) (P : Payload R) :
    Refines Eq Level.bits (Except.spec fun args => (p.eval R P args).map Prod.fst)
      (p.specAt S P) :=
  Refines.of_le (fun args outs h => (spec_table p P args outs).2 (by
      cases he : p.eval R P args with
      | error e => simp [he, Except.spec, Except.map] at h
      | ok r => exact ⟨r.2, by simp [he, Except.spec, Except.map] at h; rw [← h]⟩)) |>.trans
    (specAt_mono hS p P) |>.mono (fun _ _ h => ⟨_, h, rfl⟩) fun _ _ ⟨_, h, h'⟩ => h.trans h'

/-- The evaluator of a typed program refines its spec under every semantics above the table's,
flags forgotten. -/
theorem refines_spec {S : Semantics R} (hS : Semantics.table R ≤ S) (p : Program)
    (P : Payload R) :
    Refines Eq Level.bits (Except.spec fun args => (p.eval R P args).map Prod.fst) (p.spec S P) :=
  refines_specAt (fun _ => hS) p P

/-! ## Runs at chosen choices -/

variable (R) in
/-- **Step `i` at the choice `config i`**: an operator step at a scalar `e` with arithmetic, other
than a custom operation, runs its operator at the choice (`Op.invokeAt`) on its inputs read at `e`;
every other step runs as `Program.step` runs it. -/
def stepAt (p : Program) (P : Payload R) (args : Array (Value R)) (config : Nat → Op.Choice)
    (earlier : Array (List (Value R))) (i : Nat) :
    Step → Except String (List (Value R) × ConversionStatus)
  | .node (.op o refs) =>
      match (Step.node (.op o refs)).custom?, p.scalar i with
      | none, some e => match R.arithmetic e with
        | some ctx =>
            letI := R.storage e
            letI := ctx
            letI := R.capabilities e
            do
            let inputs ← refs.toList.mapM fun r => do (← r.read earlier).toErased (some e)
            let results ← o.2.2.invokeAt (config i) inputs
            pure (results.map (Value.ofErased (some e)), {})
        | none => p.step R P args earlier i (.node (.op o refs))
      | _, _ => p.step R P args earlier i (.node (.op o refs))
  | n => p.step R P args earlier i n

/-- **A step at a chosen choice returns what it allows** under the semantics whose operators allow
`Op.allowed (C i)` at every scalar, for every `C i` that admits the choice at every operator, and
whose `near` holds of each output and itself. -/
theorem stepAt_sound {config : Nat → Op.Choice} {S : Nat → Semantics R} {C : Nat → Op.Choices}
    (hS : ∀ i d ctx, letI := R.storage d; S i |>.invoke d ctx = @Op.allowed _ (R.storage d) ctx
      (R.capabilities d) (C i))
    (hC : ∀ i {ins outs : List Port} (f : Op ins outs), C i f (config i))
    (hnear : ∀ i o vs, (S i).near o vs vs) {earlier : Array (List (Value R))} {i : Nat} :
    ∀ {n : Step} {vs : List (Value R)} {fl : ConversionStatus},
      p.stepAt R P args config earlier i n = .ok (vs, fl) → p.stepSpec (S i) P args i n earlier vs
  | .node (.op o refs), vs, fl, h => by
      refine ⟨vs, hnear i o vs, ?_⟩
      unfold stepAt at h
      unfold opSpec
      cases hcus : (Step.node (.op o refs)).custom? with
      | some x =>
          simp only [hcus] at h ⊢
          exact ⟨fl, h⟩
      | none =>
        cases hsc : p.scalar i with
        | none =>
            simp only [hcus, hsc] at h ⊢
            exact ⟨fl, h⟩
        | some e =>
          cases har : R.arithmetic e with
          | none =>
              simp only [hcus, hsc, har] at h ⊢
              exact ⟨fl, h⟩
          | some ctx =>
              simp only [hcus, hsc, har] at h ⊢
              obtain ⟨inputs, hin, h⟩ := Except.bind_eq_ok_iff.1 h
              obtain ⟨results, hres, h⟩ := Except.bind_eq_ok_iff.1 h
              simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
              refine ⟨inputs, results, hin, ?_, h.1.symm⟩
              rw [hS i e ctx]
              exact ⟨config i, hC i o.2.2, hres⟩
  | .pullback o refs cotangents, vs, fl, h => ⟨vs, fl, hnear i o vs, h⟩
  | .node (.input _ _), _, fl, h | .node (.const _), _, fl, h | .cast .., _, fl, h
  | .call .., _, fl, h | .platform _, _, fl, h | .assert .., _, fl, h => ⟨fl, h⟩

/-- **A typed program run at chosen choices returns a trace it allows**: every successful run of
`Program.run` with `stepAt` is a trace of the program under semantics as in `stepAt_sound`. -/
theorem traces_of_run_stepAt {config : Nat → Op.Choice} {S : Nat → Semantics R}
    {C : Nat → Op.Choices}
    (hS : ∀ i d ctx, letI := R.storage d; S i |>.invoke d ctx = @Op.allowed _ (R.storage d) ctx
      (R.capabilities d) (C i))
    (hC : ∀ i {ins outs : List Port} (f : Op ins outs), C i f (config i))
    (hnear : ∀ i o vs, (S i).near o vs vs) {values : Array (List (Value R))}
    {flags : ConversionStatus}
    (h : p.run R P args (p.stepAt R P args config) = .ok (values, flags)) :
    p.traces S P args values :=
  let ⟨hc, hP, hs, hrun⟩ := run_eq_ok_iff.1 ⟨flags, h⟩
  ⟨hc, hP, hs, runSpec_mono (fun _ _ _ _ ⟨_, hst⟩ => stepAt_sound hS hC hnear hst) _ hrun⟩

end IR.Program

end TorchLean
