/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Witness.Check
public import TorchLean.NN.IR.Program.Spec
public import FloatLib.Numerics.Refine.Certificate

/-!
# What a checked run is

`Witness.check` (`TorchLean.Verify.Witness.Check`) runs a program once on the reference runtime,
at the choices a witness gives, and compares its outputs with the claimed ones. This module says
what it proves, for every program, payload, arguments, choices and witness.

The resolved choices `A` (`IR.Choices`) give each step a semantics (`Witness.semantics A i`): its
operator allows the outputs `Op.allowedWith` gives under the step's entry at its element type, the
accumulation and contraction of its dot products read by `Op.dotSpec` in the reference runtime's
accumulator formats (`Witness.accumulators`), and an operator or pullback step allows outputs
within the entry's steps of those (`Witness.Near`). A program then allows what
`IR.Program.specAt` composes from these step by step, and the claimed outputs are certified when
they match outputs it allows (`Witness.Certified`): word by word, two NaNs of any sign and payload
matching unless `bitwise` is set (`Capture.Match`).

- `Witness.check_sound`: **the check is sound**; whatever produced the outputs and the witness, an
  accepted run is certified.
- `Witness.certificate`: the check as FloatLib's `Certificate`, so `Certificate.refines` gives
  that the outputs a producer returns with an accepted witness refine `Certified` to the bits.
- `Witness.check_eval`: **non-vacuity**; the reference runtime's own outputs pass with no witness
  under every choices whose entries keep every operator as it is, wherever every output has words.
- `Witness.certified_empty`: under the empty choices `{}` a certified run is one whose outputs
  match the evaluator's under the NaN policy, which is what `compare` checks.
- `Witness.checkDocument_sound`: a capture document that `Witness.checkDocument` accepts loads,
  and its reference outputs are certified on its arguments (`Witness.DocumentCertified`).
-/

@[expose] public section

namespace TorchLean.Witness

open Lean
open IR
open IR.Program (Value Machine)
open FloatLib.Numerics.Refine (Spec Certificate)
open FloatLib.Floats.ExecFloat (ConversionStatus)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- **`vs` within `k` steps of `ws`**: the same values, or, at a positive `k`, values whose words
lie within `k` steps of theirs, entry by entry (`near?`). -/
def Near (k : Nat) (vs ws : List (Value Machine.reference)) : Prop :=
  vs = ws ∨ (0 < k ∧ near? k vs ws = true)

/-- At `0` steps, values are near only themselves. -/
theorem near_zero : Near 0 = Eq := by
  funext vs ws
  simp [Near]

/-- Values within `k` steps are within every larger number of steps. -/
theorem Near.mono {k k' : Nat} (h : k ≤ k') {vs ws : List (Value Machine.reference)} :
    Near k vs ws → Near k' vs ws
  | .inl he => .inl he
  | .inr ⟨hk, hn⟩ => .inr ⟨by omega, near?_mono h hn⟩

/-- **The semantics of the resolved choices `A` at step `i`**: each operator allows the outputs
`Op.allowedWith` gives under the step's entry at its element type (`Choices.Entry.choices`), with
the accumulation and contraction of dot products read by `Op.dotSpec` in the reference runtime's
accumulator formats (`accumulators`), and an operator or pullback step allows outputs within the
entry's steps of those (`Near`). -/
def semantics (A : IR.Choices) (i : Nat) : Program.Semantics Machine.reference where
  invoke d ctx := @Op.allowedWith _ (Machine.reference.storage d) ctx
    (Machine.reference.capabilities d)
    (@Op.dotSpec _ (Machine.reference.storage d) ctx (Machine.reference.capabilities d)
      (accumulators d))
    ((A.entry i).choices d)
  near _ := Near (A.entry i).steps

/-- **Choices whose entry keeps every operator allow every step the reference runtime runs.** -/
theorem table_le_semantics {A : IR.Choices} {i : Nat} (hA : (A.entry i).KeepsOwn) :
    Program.Semantics.table Machine.reference ≤ semantics A i :=
  ⟨fun d ctx => @Op.invokeSpec_le_allowedWith _ (Machine.reference.storage d) ctx
      (Machine.reference.capabilities d) _ _ fun op hc => by
        show (A.entry i).admits d op op.ownChoice = true
        rw [Choices.Entry.admits_ownChoice]
        exact hA d op hc,
    fun _ _ _ h => .inl h⟩

/-- **The empty choices are the table's semantics** at every step: each operator as it is, and
the computed outputs. -/
theorem semantics_empty (i : Nat) :
    semantics {} i = Program.Semantics.table Machine.reference := by
  unfold semantics Program.Semantics.table
  rw [Choices.entry_empty]
  congr 1
  · funext d ctx
    unfold Op.allowedWith Op.invokeSpec
    congr 1
    funext ins outs op xs ys
    let _ := Machine.reference.storage d
    let _ := ctx
    let _ := Machine.reference.capabilities d
    apply propext
    constructor
    · rintro ⟨c, hc, hrun⟩
      obtain ⟨hw, hck, hacc, hfma, -⟩ := Choices.Entry.admits_empty_iff.1 hc
      have hp : c.plain = true := by simp [Op.Choice.plain, hacc, hfma]
      simp only [hp, ↓reduceIte] at hrun
      rw [Op.invokeAt_eq_invoke (by rw [hw]; exact hck), hw] at hrun
      exact hrun
    · intro h
      obtain ⟨_, _, _, hc, -⟩ := Op.invoke_eq_ok h
      refine ⟨{}, Choices.Entry.admits_empty_iff.2 ⟨Op.withChoice_empty op, hc, rfl, rfl, rfl⟩, ?_⟩
      have hp : ({} : Op.Choice).plain = true := rfl
      simp only [hp, ↓reduceIte]
      rw [Op.invokeAt_eq_invoke (by rw [Op.withChoice_empty]; exact hc), Op.withChoice_empty]
      exact h
  · funext _
    exact near_zero

/-- **What the check accepts**: claimed outputs `outs` that match, value by value, outputs the
program allows on `args` under the choices `A` (`Program.specAt` of `semantics A`). Without
`bitwise`, two NaNs match whatever their signs and payloads; witnessed outputs of a step are kept
by words (`near?`). -/
def Certified (A : IR.Choices) (p : Program) (P : Program.Payload Machine.reference)
    (bitwise : Bool) : Spec (Array (Value Machine.reference)) (List (Value Machine.reference)) :=
  fun args outs =>
    ∃ outs', p.specAt (semantics A) P args outs' ∧ List.Forall₂ (Capture.Match bitwise) outs' outs

section Steps

variable {A : IR.Choices} {p : Program} {P : Program.Payload Machine.reference}
  {args : Array (Value Machine.reference)} {w : Run}
  {earlier : Array (List (Value Machine.reference))} {i : Nat}

/-- A step run as declared is the program's step. -/
theorem declared_sound {c : Op.Choice} {n : Program.Step} {ws : List (Value Machine.reference)}
    {fl : ConversionStatus} (h : declared p P args c earlier i n = .ok (ws, fl)) :
    p.step Machine.reference P args earlier i n = .ok (ws, fl) := by
  unfold declared at h
  by_cases hc : (c.orders.isEmpty && c.schedules.isEmpty && c.plain) = true
  · simpa [hc] using h
  · simp [hc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h

/-- The arithmetic of a witnessed step is one its choice allows: the scalar's own without an
accumulator, and the accumulator format's, which the choice lists, with one. -/
theorem dotArith_mem {e : DType} [Context (Machine.reference.Carrier e)] {a : Option FloatFormat}
    {D : (γ : Type) × FusedDot.Dot (Machine.reference.Carrier e) γ} (h : dotArith e a = some D)
    {c : Op.Choice} (hc : c.accumulate = a.toList) :
    D ∈ (letI := Machine.reference.capabilities e; Op.Choice.dots (accumulators e) c) := by
  cases a with
  | none =>
      cases h
      simp [Op.Choice.dots, hc]
  | some G =>
      simp only [dotArith] at h
      simp [Op.Choice.dots, hc, h]

/-- **An operator step with a witness returns outputs its spec allows**: outputs the operator
gives at a choice the step's entry admits, run at it where it is plain and along the witnessed dot
tree and accumulator otherwise, or the step's own outputs where it runs as declared. -/
theorem opAt_sound {s : Step} {o : Operator} {refs : Array Ref}
    {ws : List (Value Machine.reference)} {fl : ConversionStatus}
    (h : opAt A p P args s earlier i o refs = .ok (ws, fl)) :
    p.opSpec (semantics A i) P args i o refs earlier ws := by
  unfold opAt at h
  unfold Program.opSpec
  cases hcus : (Program.Step.node (.op o refs)).custom? with
  | some x =>
      simp only [hcus] at h ⊢
      exact ⟨fl, declared_sound h⟩
  | none =>
    cases hsc : p.scalar i with
    | none =>
        simp only [hcus, hsc] at h ⊢
        exact ⟨fl, declared_sound h⟩
    | some e =>
      cases har : Machine.reference.arithmetic e with
      | none =>
          simp only [hcus, hsc, har] at h ⊢
          exact ⟨fl, declared_sound h⟩
      | some ctx =>
          simp only [hcus, hsc, har] at h ⊢
          by_cases hadm : (A.entry i).admits e o.2.2 s.choice = true
          · simp only [hadm, ↓reduceIte] at h
            obtain ⟨inputs, hin, h⟩ := Except.bind_eq_ok_iff.1 h
            let _ := Machine.reference.storage e
            let _ := ctx
            let _ := Machine.reference.capabilities e
            by_cases hp : s.choice.plain = true
            · simp only [hp, ↓reduceIte] at h
              obtain ⟨results, hres, h⟩ := Except.bind_eq_ok_iff.1 h
              simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
              refine ⟨inputs, results, hin, ⟨s.choice, hadm, ?_⟩, h.1.symm⟩
              simp only [hp, ↓reduceIte]
              exact hres
            · simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
              cases hn : o.2.2.dotCount? with
              | none => simp [hn, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
              | some n =>
                cases hD : dotArith e s.accumulate? with
                | none =>
                    simp [hn, hD, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
                | some D =>
                    simp only [hn, hD] at h
                    obtain ⟨results, hres, h⟩ := Except.bind_eq_ok_iff.1 h
                    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
                    refine ⟨inputs, results, hin, ⟨s.choice, hadm, ?_⟩, h.1.symm⟩
                    simp only [hp, Bool.false_eq_true, ↓reduceIte]
                    exact Op.invokeDot_sound (dotArith_mem hD rfl) hres
          · simp [hadm, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h

/-- **The outputs a step keeps lie within its steps of the computed ones.** -/
theorem keep_sound {k : Nat} {values? : Option (List (Value Machine.reference))}
    {ws vs : List (Value Machine.reference)} (h : keep k i values? ws = .ok vs) : Near k vs ws := by
  unfold keep at h
  cases values? with
  | none =>
      simp only [pure, Except.pure, Except.ok.injEq] at h
      exact .inl h.symm
  | some us =>
      simp only at h
      split at h
      · rename_i hn
        split at h
        · simp only [pure, Except.pure, Except.ok.injEq] at h
          exact .inl h.symm
        · rename_i hk
          simp only [pure, Except.pure, Except.ok.injEq] at h
          subst h
          exact .inr ⟨Nat.pos_of_ne_zero hk, hn⟩
      · simp [throw, throwThe, MonadExceptOf.throw] at h

/-- **Each step of a checked run returns outputs its spec allows** under the choices at that step
(`Program.stepSpec` of `semantics A i`). -/
theorem step_sound : ∀ {n : Program.Step} {vs : List (Value Machine.reference)}
    {fl : ConversionStatus}, step A p P args w earlier i n = .ok (vs, fl) →
      p.stepSpec (semantics A i) P args i n earlier vs
  | .node (.op o refs), vs, fl, h => by
      simp only [step] at h
      obtain ⟨⟨ws, fl'⟩, hop, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨vs', hk, h⟩ := Except.bind_eq_ok_iff.1 h
      simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, -⟩ := h
      exact ⟨ws, keep_sound hk, opAt_sound hop⟩
  | .pullback o refs cotangents, vs, fl, h => by
      simp only [step] at h
      obtain ⟨⟨ws, fl'⟩, hst, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨vs', hk, h⟩ := Except.bind_eq_ok_iff.1 h
      simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, -⟩ := h
      exact ⟨ws, fl', keep_sound hk, hst⟩
  | .node (.input _ _), _, fl, h | .node (.const _), _, fl, h | .cast .., _, fl, h
  | .call .., _, fl, h | .platform _, _, fl, h | .assert .., _, fl, h => ⟨fl, h⟩

/-- **Without a witness a step runs as the program's step**, at choices whose entry keeps every
operator as it is. -/
theorem step_empty (hA : (A.entry i).KeepsOwn) {n : Program.Step}
    {vs : List (Value Machine.reference)} {fl : ConversionStatus}
    (h : p.step Machine.reference P args earlier i n = .ok (vs, fl)) :
    step A p P args #[] earlier i n = .ok (vs, fl) := by
  have hat : Run.at #[] i = {} := by simp [Run.at]
  match n, h with
  | .node (.op ⟨ins, outs, op⟩ refs), h =>
      have hop : opAt A p P args {} earlier i ⟨ins, outs, op⟩ refs = .ok (vs, fl) := by
        have hch' : ({} : Step).choice = {} := rfl
        unfold opAt
        cases hcus : (Program.Step.node (.op ⟨ins, outs, op⟩ refs)).custom? with
        | some x => simpa [hcus, declared, hch', Op.Choice.plain] using h
        | none =>
          cases hsc : p.scalar i with
          | none => simpa [hcus, hsc, declared, hch', Op.Choice.plain] using h
          | some e =>
            cases har : Machine.reference.arithmetic e with
            | none => simpa [hcus, hsc, har, declared, hch', Op.Choice.plain] using h
            | some ctx =>
                simp only [har]
                obtain ⟨hfl, outputs, hinv, hvs⟩ :=
                  (Program.step_op_arithmetic hsc har hcus).1 h
                let _ := Machine.reference.storage e
                let _ := ctx
                let _ := Machine.reference.capabilities e
                obtain ⟨values, _, _, hc, hin, -⟩ := Op.invoke_eq_ok hinv
                have hadm : (A.entry i).admits e op {} = true := hA e op hc
                have hch : ({} : Step).choice = {} := rfl
                have hp : ({} : Op.Choice).plain = true := rfl
                rw [hin] at hinv
                have hrun : op.invokeAt {} values = .ok outputs := by
                  rw [Op.invokeAt_eq_invoke (by rw [Op.withChoice_empty]; exact hc),
                    Op.withChoice_empty]
                  exact hinv
                rw [hin]
                simp only [hch, hadm, hp, ↓reduceIte, hrun, hvs, hfl, bind, Except.bind, pure,
                  Except.pure]
      simp only [step, hat, hop, keep, bind, Except.bind, pure, Except.pure]
  | .pullback o refs cotangents, h =>
      simp only [step, hat, h, keep, bind, Except.bind, pure, Except.pure]
  | .node (.input _ _), h | .node (.const _), h | .cast .., h | .call .., h | .platform _, h
  | .assert .., h => exact h

end Steps

/-- **The check is sound**: whatever produced the claimed outputs `outs` and the witness `w`, a run
the check accepts is certified: each step of the checked run returns outputs its spec allows
(`step_sound`, along `Program.run_eq_ok_iff`), and the comparison gives `Capture.Match`
(`Capture.compareAll_match`). -/
theorem check_sound {A : IR.Choices} {p : Program} {P : Program.Payload Machine.reference}
    {bitwise : Bool} {args : Array (Value Machine.reference)}
    {outs : List (Value Machine.reference)} {w : Run}
    (h : check A p P bitwise args outs w = .ok ()) : Certified A p P bitwise args outs := by
  unfold check at h
  obtain ⟨⟨values, flags⟩, hrun, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨results, hres, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨hc, hP, hs, hspec⟩ := Program.run_eq_ok_iff.1 ⟨flags, hrun⟩
  exact ⟨results, ⟨values,
      ⟨hc, hP, hs, runSpec_mono (fun _ _ _ _ ⟨_, hst⟩ => step_sound hst) _ hspec⟩, hres⟩,
    Capture.compareAll_match h⟩

/-- **The certificate**: the check as FloatLib's `Certificate`, whose `Certificate.refines` gives
`Refines Eq Level.bits (accepted produce) (Certified A p P bitwise)` for any producer, and
`Certificate.refines_at` carries any refinement of `Certified` to the accepted outputs. -/
def certificate (A : IR.Choices) (p : Program) (P : Program.Payload Machine.reference)
    (bitwise : Bool) : Certificate Run (Certified A p P bitwise) where
  check args outs w := (Witness.check A p P bitwise args outs w).isOk
  sound args outs w h := check_sound (w := w) (by
    cases hc : Witness.check A p P bitwise args outs w with
    | error e => simp [hc, Except.isOk, Except.toBool] at h
    | ok u => rfl)

/-- **Non-vacuity**: the reference runtime's own outputs pass with no witness, under every choices
whose entries keep every operator as it is (such as the empty choices, `Choices.keepsOwn_empty`),
where every output has words (`compareResult` refuses index tuples). -/
theorem check_eval {A : IR.Choices} {p : Program} {P : Program.Payload Machine.reference}
    {bitwise : Bool} {args : Array (Value Machine.reference)}
    {outs : List (Value Machine.reference)}
    {flags : ConversionStatus} (hA : ∀ i, (A.entry i).KeepsOwn)
    (h : p.eval Machine.reference P args = .ok (outs, flags))
    (hw : ∀ v ∈ outs, v.words.isOk = true) : check A p P bitwise args outs #[] = .ok () := by
  obtain ⟨⟨values, flags'⟩, hrun, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨os, ho, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, -⟩ := h
  obtain ⟨hc, hP, hs, hspec⟩ := Program.run_eq_ok_iff.1 ⟨flags', hrun⟩
  obtain ⟨flags'', hrun'⟩ := (Program.run_eq_ok_iff (step := step A p P args #[])).2
    ⟨hc, hP, hs, runSpec_mono (fun i _ _ _ ⟨fl, hst⟩ => ⟨fl, step_empty (hA i) hst⟩) _ hspec⟩
  simp only [check, hrun', ho, bind, Except.bind]
  exact Capture.compareAll_self bitwise hw

/-- **At the empty choices, certified outputs are the evaluator's**: those that match, value by
value under the NaN policy, the outputs the evaluator returns, which is what `compare` checks. -/
theorem certified_empty {p : Program} {P : Program.Payload Machine.reference} {bitwise : Bool}
    {args : Array (Value Machine.reference)} {outs : List (Value Machine.reference)} :
    Certified {} p P bitwise args outs ↔ ∃ outs' flags,
      p.eval Machine.reference P args = .ok (outs', flags) ∧
        List.Forall₂ (Capture.Match bitwise) outs' outs := by
  have hs : semantics ({} : IR.Choices) = fun _ => Program.Semantics.table Machine.reference :=
    funext semantics_empty
  unfold Certified
  rw [hs]
  exact ⟨fun ⟨outs', hspec, hm⟩ =>
      let ⟨flags, he⟩ := (Program.spec_table p P args outs').1 hspec
      ⟨outs', flags, he, hm⟩,
    fun ⟨outs', flags, he, hm⟩ => ⟨outs', (Program.spec_table p P args outs').2 ⟨flags, he⟩, hm⟩⟩

/-- **A document certified**: it loads, as an artifact without control flow, for the device its
`"reference_platform"` names, with the tensors `tensors` of its tensors file, and its reference
outputs are `Certified` on its arguments. -/
def DocumentCertified (document : Json) (A : IR.Choices) (bitwise : Bool)
    (tensors : Tensors := ∅) : Prop :=
  ∃ device p P fuel args outs, loadDevice document = .ok device ∧
    loadFlow document device tensors = .ok (.block (p, P), fuel) ∧
    loadArguments Machine.reference document tensors = .ok args ∧
    loadOutputs Machine.reference document tensors = .ok outs ∧
    Certified A p P bitwise args outs.toList

/-- **The theorem behind `certify`**: a document that `checkDocument` accepts is certified. -/
theorem checkDocument_sound {document : Json} {A : IR.Choices} {bitwise : Bool}
    {tensors : Tensors} (h : checkDocument document A bitwise tensors = .ok ()) :
    DocumentCertified document A bitwise tensors := by
  unfold checkDocument at h
  obtain ⟨device, hd, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨⟨flow, fuel⟩, hf, h⟩ := Except.bind_eq_ok_iff.1 h
  rcases flow with ⟨p, P⟩ | _ | _ | _ | _ | _
  · obtain ⟨args, ha, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨outs, ho, h⟩ := Except.bind_eq_ok_iff.1 h
    refine ⟨device, p, P, fuel, args, outs, hd, hf, ha, ho, ?_⟩
    cases hwj : document.getObjVal? "witness" with
    | ok json =>
        simp only [hwj] at h
        obtain ⟨w, -, h⟩ := Except.bind_eq_ok_iff.1 h
        exact check_sound h
    | error e =>
        simp only [hwj, pure, Except.pure, bind, Except.bind] at h
        exact check_sound h
  all_goals simp [throw, throwThe, MonadExceptOf.throw] at h

end TorchLean.Witness
