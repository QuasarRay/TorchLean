/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Settings
public import TorchLean.Verify.Run.Bound
public import TorchLean.Verify.Run.Capture

/-!
# Recorded runs of typed programs against settings

A capture document records a run of a typed program: the program, its arguments, its reference
outputs, and, where the producer gives them, a witness of what the implementation did at each step
(`TorchLean.Verify.Witness.Check`: orders, schedules and outputs per step) and the settings in
force under the frameworks' names (`Capture.Settings`). It does not record the values of every
step. `checkRecord S` checks such a record against the settings `S`:

* the record loads as a typed program (`TypedProgram.ofDocument`) and its arguments as inputs of
  the program (`TypedProgram.inputsOf`);
* `S` has no errors on the program (`Settings.errors`) and resolves on it into the choices of each
  step (`resolve`), which refuses, naming the line, a setting a step cannot honor and a value
  stored less precisely than its `dtype`;
* `Witness.checkDocument` runs the program once on the reference runtime, each step at the choice
  the witness gives where the step's resolved entry admits it, keeps the witnessed outputs of a
  step within its entry's steps, and compares the program's outputs with the recorded ones.

So every value of every step is recomputed from the arguments and the recorded choices. An
accepted record (`checkRecord_allowed`) is consistent with a trace the settings allow at every step
(`Recorded`: the document loads as the program and its arguments, and the trace's outputs match the
recorded ones, word for word with any two NaNs matching). A record whose outputs differ from that
run is rejected with the step and the reason, which is how a tampered output fails. `recordReport`
says what the record holds: its witness, if any, and its recorded settings, which are the
producer's and are not compared with `S` here.

A record that the witness check rejects is checked once more within the family bound
(`Witness.checkBoundDocument`): where the settings leave the order of a sum free and the record does
not say which order the sum ran in, the sum's recorded outputs need only lie within the family
bound of its inputs, in exact rationals. Such a record gets the verdict `withinBound`, which is
weaker than allowed (`BoundRecorded`, from `boundRecorded_of_check`): it is consistent with a trace
the settings allow at every other step.

A mean, a convolution, an attention or a normalization has no such bound. Where the settings leave
its order free and the record does not give one, the check has nothing to recompute its outputs by,
so a record whose other steps all check (`Witness.undecidedDocument`) gets the verdict `undecided`,
with these steps and those that check only within the family bound. A run under a plan names every
order it knows (`choiceWitness`), so only an order nobody knows leaves such a step undecided. So
does a sum with an entry that is not finite, whose finite entries are within the bound, and a
reduction or a function, such as `log`, that gives a NaN with another sign or payload than the
reference runtime's (`Witness.otherNaNs`): which NaN it is depends on the order and the processor,
and the settings do not speak of it. The verdict says neither that the settings allow the run nor
that they don't, and no theorem rests on it. -/

@[expose] public section

namespace TorchLean.IR

open IR.Program (Value Machine)

/-- **The verdict of the check of a record**: its run is one the settings allow, with how many steps
the check recomputed; or, which is weaker, it is one within the family bound of its sums; or the
record does not say enough to decide. -/
inductive Verdict where
  /-- The record is consistent with a run the settings allow (`checkRecord_allowed`). -/
  | allowed (steps : Nat)
  /-- The record is consistent with a run within the family bound of its sums
  (`boundRecorded_of_check`). -/
  | withinBound (steps : Nat)
  /-- The steps `u.orders` ran in an order the record does not give and the settings leave free, and
  the steps `u.nans` returned other NaNs than the reference runtime. Against their recorded outputs,
  the steps `u.bounded` check only within the family bound of their sums, and every other step
  checks. -/
  | undecided (u : Witness.Undecided)
  deriving DecidableEq, Repr

/-- How a verdict is printed. -/
def Verdict.text : Verdict → String
  | .allowed n => s!"allowed, {n} steps"
  | .withinBound n => s!"within the family bound, {n} steps"
  | .undecided u =>
    let clause (l : List Nat) (text : String → String) (one many : String) : List String :=
      if l.isEmpty then [] else
        [text s!"step{if l.length = 1 then "" else "s"} {", ".intercalate (l.map toString)}\
          {if l.length = 1 then one else many}"]
    "undecided: " ++ "; ".intercalate (
      clause u.orders (s!"the record does not give the order {·} ran in, and the settings leave it \
        free") "" "" ++
      clause u.nans (· ++ " with another sign or payload than the reference runtime's")
        " gives a NaN" " give NaNs" ++
      clause u.bounded (· ++ " only within the family bound") " checks" " check" ++
      ["every other step checks"])

/-- The inputs of the typed program `p` that the capture document records: its arguments, where
their types are those the program's input steps read (`IR.Program.checkArguments`). -/
def TypedProgram.inputsOf (p : TypedProgram) (document : Lean.Json) : Except String p.Inputs := do
  let args ← loadArguments Machine.reference document
  match h : p.program.checkArguments 0 (args.toList.map (·.type)) with
  | .ok () => pure ⟨args, h⟩
  | .error e => throw e

/-- **What a capture record is consistent with**: the document `text` loads as the typed program
`p` with the arguments of the input `a`, and the outputs of the trace `t` match its reference
outputs value by value, any two NaNs matching (`Capture.Match`). -/
def Recorded (text : String) (p : TypedProgram) (a : p.Inputs)
    (t : Array (List (Value Machine.reference))) : Prop :=
  ∃ document, Lean.Json.parse text = .ok document ∧ TypedProgram.ofDocument document = .ok p ∧
    loadArguments Machine.reference document = .ok a.1 ∧
    ∃ outs outs', loadOutputs Machine.reference document = .ok outs ∧
      p.program.outputs.toList.mapM (·.read t) = .ok outs' ∧
      List.Forall₂ (Capture.Match false) outs' outs.toList

/-- The first step of a record whose recorded hash the recomputed run does not give, if any: the
run of its program `p` that `Witness.checkDocument` checks, each step at the choice the record's
witness gives under the choices `A`. -/
def partsAt (document : Lean.Json) (p : TypedProgram) (A : IR.Choices) :
    Except String (Option Nat) := do
  let some hashes ← NodeHashes.ofDocument document | pure none
  let args ← loadArguments Machine.reference document
  let w ← match document.getObjVal? "witness" with
    | .ok json => Witness.ofJson p.program json
    | .error _ => pure #[]
  let (values, _) ← p.program.run Machine.reference p.payload args
    (Witness.step A p.program p.payload args w)
  pure (hashes.firstMismatch (← traceHashes values))

/-- **The check of a capture record against settings**: the record's program and arguments, the
choices the settings resolve on the program, and `Witness.checkDocument` under them, then
`Witness.checkBoundDocument`, then `Witness.undecidedDocument`. A refusal names the first step whose
recorded hash the recomputed run does not give (`partsAt`). -/
def checkRecord (S : Settings) (text : String) :
    Except String Verdict := do
  let document ← Lean.Json.parse text
  let p ← TypedProgram.ofDocument document
  let _ ← p.inputsOf document
  let A ← resolve S p
  match Witness.checkDocument document A false with
  | .ok () => pure (.allowed p.program.nodes.size)
  | .error e =>
    match Witness.checkBoundDocument document A false with
    | .ok () => pure (.withinBound p.program.nodes.size)
    | .error _ =>
      match (Witness.undecidedDocument document A false).toOption.filter fun u =>
          !(u.orders.isEmpty && u.nans.isEmpty) with
      | some u => pure (.undecided u)
      | none =>
        let parts := match partsAt document p A with
          | .ok (some i) => s!"; its hashes part from those of the recomputed run at step {i}"
          | _ => ""
        throw s!"the recorded outputs are not those of a run the settings allow: {e}{parts}"

/-- What the record of a run holds, for the verdict's report: its witness and its settings. -/
def recordReport (text : String) : String :=
  match Lean.Json.parse text with
  | .error _ => ""
  | .ok document =>
    let witness := match document.getObjVal? "witness" with
      | .ok w => match w.getObjValAs? (List Lean.Json) "steps" with
        | .ok steps => s!"a capture with a witness of {steps.length} steps"
        | .error _ => "a capture with a witness"
      | .error _ => "a capture without a witness, which names the choice of no step"
    let settings := match Capture.Settings.ofDocument document with
      | .ok (some s) =>
        let named := (s.requested.map fun (q : String × Lean.Json) =>
            s!"{q.1} = {q.2.compress} (requested)") ++
          (s.readBack.map fun (q : String × Lean.Json) => s!"{q.1} = {q.2.compress} (read back)")
        if named.isEmpty then "" else
          "\nits settings, the producer's, not compared with those of the check: " ++
            ", ".intercalate named
      | _ => ""
    s!"the record: {witness}; every step is recomputed on the reference runtime from the \
      arguments and the recorded choices, the program's own where it names none, but where the \
      verdict says otherwise{settings}"

/-- A loaded document's typed program is its program and payload for the device it records, as
`Witness.checkDocument` loads them. -/
theorem ofDocument_eq_ok {document : Lean.Json} {p : TypedProgram}
    (h : TypedProgram.ofDocument document = .ok p) :
    ∃ device fuel, loadDevice document = .ok device ∧
      loadFlow document device = .ok (.block (p.program, p.payload), fuel) := by
  unfold TypedProgram.ofDocument at h
  obtain ⟨device, hd, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨⟨flow, fuel⟩, hf, h⟩ := Except.bind_eq_ok_iff.1 h
  rcases flow with ⟨program, payload⟩ | _ | _ | _ | _ | _
  · obtain ⟨names, -, h⟩ := Except.bind_eq_ok_iff.1 h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨device, fuel, hd, hf⟩
  all_goals simp [throw, throwThe, MonadExceptOf.throw] at h

/-- The arguments of the inputs `inputsOf` reads are the document's. -/
theorem inputsOf_eq_ok {p : TypedProgram} {document : Lean.Json} {a : p.Inputs}
    (h : p.inputsOf document = .ok a) : loadArguments Machine.reference document = .ok a.1 := by
  unfold TypedProgram.inputsOf at h
  obtain ⟨args, ha, h⟩ := Except.bind_eq_ok_iff.1 h
  split at h
  · simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ha
  · cases h

/-- **An accepted record is consistent with a run the settings allow**, whoever produced
it. -/
theorem checkRecord_allowed {S : Settings} {text : String} {n : Nat}
    (h : checkRecord S text = .ok (.allowed n)) :
    ∃ p a t, Recorded text p a t ∧ programAllowed p (S.Admits p) a t := by
  unfold checkRecord at h
  obtain ⟨document, hdoc, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨p, hp, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨a, ha, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨A, hA, h⟩ := Except.bind_eq_ok_iff.1 h
  replace hA := choicesOf_of_resolve hA
  split at h
  · rename_i hc
    obtain ⟨device, program, payload, fuel, args, outs, hd, hf, hargs, houts, hcert⟩ :=
      Witness.checkDocument_sound hc
    obtain ⟨device', fuel', hd', hf'⟩ := ofDocument_eq_ok hp
    rw [hd] at hd'
    cases hd'
    rw [hf] at hf'
    simp only [Except.ok.injEq, Prod.mk.injEq, Flow.block.injEq] at hf'
    obtain ⟨⟨rfl, rfl⟩, -⟩ := hf'
    have hargs' := inputsOf_eq_ok ha
    rw [hargs] at hargs'
    cases hargs'
    obtain ⟨t, outs', ht, hout, hm⟩ := allowed_of_certified hA a hcert
    exact ⟨p, a, t, ⟨document, hdoc, hp, inputsOf_eq_ok ha, outs, outs', houts, hout, hm⟩, ht⟩
  · repeat' split at h
    all_goals cases h

/-- **The program of an accepted record stores its inputs, constants and calls as the
`dtype` settings say** (`KeepsFormats`), whichever verdict the record gets. -/
theorem checkRecord_keepsFormats {S : Settings} {text : String}
    {v : Verdict} (h : checkRecord S text = .ok v) :
    ∃ document p, Lean.Json.parse text = .ok document ∧
      TypedProgram.ofDocument document = .ok p ∧ KeepsFormats S p := by
  unfold checkRecord at h
  obtain ⟨document, hdoc, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨p, hp, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨a, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨A, hA, -⟩ := Except.bind_eq_ok_iff.1 h
  exact ⟨document, p, hdoc, hp, keepsFormats_of_choicesOf (choicesOf_of_resolve hA)⟩

/-- **What a record found within the family bound is consistent with**: a trace of its program on
its arguments, whose outputs match the recorded ones, with each step at one choice the settings
admit there, except that a step whose resolved choices leave the order of a sum free may return any
finite outputs within the family bound of its inputs (`boundSemantics`). -/
def BoundRecorded (S : Settings) (text : String) : Prop :=
  ∃ p a t A, Recorded text p a t ∧ choicesOf S p = .ok A ∧
    ∃ c : Nat → Op.Choice, (∀ i, atProgramOp p i fun _ => S.Admits p i (c i)) ∧
      p.program.traces (fun i => boundSemantics (programSemantics (c i))
        (Witness.freeSum (A.entry i))) p.payload a.1 t

/-- **A record found within the family bound is `BoundRecorded`**, whoever produced it. -/
theorem boundRecorded_of_check {S : Settings} {text : String} {n : Nat}
    (h : checkRecord S text = .ok (.withinBound n)) : BoundRecorded S text := by
  unfold checkRecord at h
  obtain ⟨document, hdoc, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨p, hp, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨a, ha, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨A, hA, h⟩ := Except.bind_eq_ok_iff.1 h
  replace hA := choicesOf_of_resolve hA
  split at h
  · cases h
  · split at h
    · rename_i hc
      obtain ⟨device, program, payload, fuel, args, outs, hd, hf, hargs, houts, hcert⟩ :=
        Witness.checkBoundDocument_sound hc
      obtain ⟨device', fuel', hd', hf'⟩ := ofDocument_eq_ok hp
      rw [hd] at hd'
      cases hd'
      rw [hf] at hf'
      simp only [Except.ok.injEq, Prod.mk.injEq, Flow.block.injEq] at hf'
      obtain ⟨⟨rfl, rfl⟩, -⟩ := hf'
      have hargs' := inputsOf_eq_ok ha
      rw [hargs] at hargs'
      cases hargs'
      obtain ⟨outs', ⟨values, ht, hout⟩, hm⟩ := hcert
      obtain ⟨c, hc, ht⟩ := IR.Program.traces_among
        (T := fun i c => boundSemantics (programSemantics c) (Witness.freeSum (A.entry i)))
        (Q := fun i c => ∀ hi : i < p.program.nodes.size, S.Admits p ⟨i, hi⟩ c)
        (fun _ hj _ ho =>
          boundSemantics_among ((among_of_choicesOf hA hj ho).imp fun _ hc _ => hc)) ht
      exact ⟨p, a, values, A, ⟨document, hdoc, hp, inputsOf_eq_ok ha, outs, outs', houts, hout,
        hm⟩, hA, c, fun i => atProgramOp_iff.2 fun o ho => hc i i.isLt o ho i.isLt, ht⟩
    · split at h <;> cases h

end TorchLean.IR
