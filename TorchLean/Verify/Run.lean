/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Kernels
public import TorchLean.Verify.Run.Registry
public import TorchLean.Verify.Run.Capture
public import TorchLean.Verify.Run.Check
public import TorchLean.NN.IR.Program.Retype
public import TorchLean.NN.IR.Replay.Session
public import TorchLean.NN.IR.StableHLO.Emit
public import TorchLean.NN.Subprocess
public import TorchLean.Verify.Reveal.Run
public meta import TorchLean.Verify.Run.Capture
public meta import TorchLean.Verify.Run.Registry

/-!
# Running a program under settings

`run p under S on B x` runs the typed program `p` on the input `x` on the backend `B`, under the
settings `S` (`IR.Settings`; `{}` for TorchLean's defaults). It does four things.

1. It resolves the whole plan before anything runs: the program the `dtype` settings of `S` choose
   (`retyped`: each step those settings are in force at retyped to the setting's element type
   through `IR.Program.retype`, with conversions where a step reads another type), refused where the
   backend does not compute in such a type, naming the step and the line; the choices `S` admits at
   each step (`resolve`, which refuses settings with errors on the program), and at each step a
   kernel of the backend's table that serves the step's operator and whose choices the step's entry
   admits (`Backend.Honors.within`), the one with the strongest evidence
   (`Backend.KernelTable.pick`). Every choice the picked kernel's runs may take is one the settings
   admit at the step (`pick_sound`). What it cannot honor it refuses, each refusal naming the step,
   the lines in force there and why the backend's kernels do not honor them.
2. It sets the backend's switches. The plan picks them: a switch is on where a kernel that needs it
   is picked, and allowing more is never a refusal.
3. It runs.
4. It records a capture (`TorchLean.Verify.Run.Capture`): the outputs, the choices made at each
   step, one hash per step with words, and the settings it set and those it read back under the
   frameworks' names. A run that used a checked kernel is then checked against `S` (`checkRecord`),
   and a failed check is an error naming the reason.

A backend is named after `on` and found by instance: `Runs P σ name`, for the programs `P` with
settings of type `σ`. There are three for typed programs, and a library adds one with an instance
for its programs and name.

* `lean`: TorchLean's evaluator on the reference runtime (`IR.Program.Machine.reference`: every
  binary format of FloatLib, Booleans and integers), each step at the choice the plan gives it.
  The evaluator's runs are proved allowed (`evaluatorRow`). Its table lists first the kernels
  registered with `@[kernel op]` that serve an operator step (`TorchLean.Verify.Run.Registry`), the
  proved before the checked, and the evaluator serves every step none of them honors. A step that
  picks a registered kernel runs the kernel (`stepWith`), at the choice it claims. A proved one is
  backed by its `OpKernel.Honors` instance, a claim about the program of its one operator, and its
  use at a step of another program is trusted (`docs/TRUST_BOUNDARIES.md`); a checked one makes the
  run checked.
* `cuda`: LibTorch on CUDA, through an eager session of the maintained CUDA profile at binary32 or
  binary64 (`runOnSession`), for a program whose steps are the nodes of one graph at one of these
  scalars. Its rows are the capsules the session selects, the reproducible product and the
  deterministic flat sum (`TorchLean.Verify.Run.Kernels`). It sets IEEE precision for binary32
  products and convolutions, never TF32, and turns on the reproducible product or deterministic mode
  where the plan picks their rows, and prints each of these settings with the plan.
* `xla`: XLA, on a CPU, a GPU or a TPU, through the StableHLO module that
  `IR.StableHLO.emitArtifact` writes, with the runtime that `TORCHLEAN_XLA` names (`xlaRuntime`),
  refused before anything runs where none is configured. Its row (`xlaRow`) is XLA's compiled code
  at every step the emitter writes, checked: some order of each reduction, fused products in
  products, convolutions and attention, and XLA's bound on a function where the op table states
  one. It sets XLA's flags (`xlaFlags`) and checks each run against `S`; where XLA adds a sum in
  another order than the plan's, the order of each sum step is revealed from XLA's compiled code
  of that sum (`xlaSumOrder`, `TorchLean.Reveal`) and witnessed. Where that
  does not settle the run and the settings leave the orders free, it is reported within the family
  bound of its sums, or as undecided where an operator has none, with why.

`run p under S on B x` is a term of type `IO Run`; `#eval` prints the plan and the capture's
outputs. `runUnder` is the function behind it, with `{ full := true }` for the full capture. The
capture's fingerprint records the hash of the choices the settings resolve to.
`#explain p under S on B` (`TorchLean.Verify.Run.Explain`) prints the plan without running.

The term reads the kernels registered where it is elaborated (`registeredKernels`) and passes them
in `RunOptions.kernels`; the CUDA backend runs none of them. The default path is unchanged: nothing
here runs unless `run` is called.
-/

@[expose] public section

namespace TorchLean.IR

open Lean
open TorchLean.Backend
open IR.Program (Value Machine)

/-! ## Plans -/

/-- One step of a plan: its id and how messages name it, the kernel that runs it and how the kernel
is backed (`none` at a step without an operator, which runs as declared), whether its runs are
checked, the choice it runs at where the kernel fixes one, and the settings in force there with
their lines. -/
structure Plan.Step where
  /-- The step's id. -/
  id : Nat
  /-- The step as messages name it. -/
  place : String
  /-- The op and the op kind of the step, as scopes name them; anonymous at a step without one. -/
  op : Lean.Name × Lean.Name := (.anonymous, .anonymous)
  /-- The kernel that runs it, `none` at a step without an operator. -/
  kernel? : Option String := none
  /-- How the kernel is backed. -/
  evidence : String := ""
  /-- Whether the runs of its kernel are checked. -/
  checked : Bool := false
  /-- The choice it runs at, where its kernel fixes one. -/
  choice? : Option Op.Choice := none
  /-- The choice the backend's entry of the operator is called at to run the kernel
  (`Backend.KernelRow.launch`). -/
  launch : Op.Choice := {}
  /-- Whether the run records the step's outputs (`Backend.Honors.recorded`): they lie some words
  from the ones the reference runtime computes, or its reductions run in an order of its own. -/
  recorded : Bool := false
  /-- The settings in force at the step, each with its line. -/
  lines : List String := []
  deriving Inhabited

/-- **The plan of a run**: its backend, its steps, the settings of the backend it sets, by the
names the backend gives them and with their values, and the trusted items the kernels it picks rest
on. -/
structure Plan where
  /-- The backend. -/
  backend : String
  /-- The steps, in order. -/
  steps : Array Plan.Step
  /-- The settings the run sets, each with its value. -/
  settings : List (String × String) := []
  /-- The trusted items the plan's kernels rest on beyond their evidence. -/
  trusted : List String := []
  deriving Inhabited

/-- Whether a step of the plan runs a checked kernel, so that the run is checked afterwards. -/
def Plan.checked (plan : Plan) : Bool := plan.steps.any (·.checked)

/-- **A run under settings**: its plan, its capture document, and the verdict of the check of a run
that used a checked kernel. -/
structure Run where
  /-- The plan it ran. -/
  plan : Plan
  /-- Its capture document. -/
  capture : Json
  /-- The verdict of its check, where it used a checked kernel. -/
  verdict? : Option String := none

/-- A run is printed as its plan's backend, its steps' kernels, its settings and its outputs. -/
instance : ToString Run where
  toString r :=
    let kernels := r.plan.steps.toList.filterMap fun s => s.kernel?.map (s!"{s.id}: {·}")
    s!"run on {r.plan.backend}: kernels {", ".intercalate kernels}; settings \
      {r.plan.settings}; outputs {(r.capture.getObjValD "reference_outputs").compress}" ++
      (r.verdict?.map ("; checked: " ++ ·)).getD ""

/-- How a run records: every operator step's outputs too where `full` (the full capture; the outputs
of a step whose kernel does not run at a known choice exactly, `Plan.Step.recorded`, are recorded
either way); and the kernels registered with `@[kernel op]` that the reference runtime may run
(`kernels`), which the `run` term reads where it is elaborated. -/
structure RunOptions where
  /-- Whether the capture holds every operator step's outputs. -/
  full : Bool := false
  /-- The registered kernels the reference runtime may run. -/
  kernels : List LeanKernel := []
  deriving Inhabited

/-- **A backend that runs the programs `P` under settings of type `σ`**, by its name after `on`:
what a run takes besides the program, its plan of a run of `p` under `S` with the options of the run
(or the refusals, each naming a step and its lines), and the run of a plan. -/
class Runs (P : Type) (σ : outParam Type) (backend : Lean.Name) where
  /-- What a run takes besides the program. -/
  Args : P → Type
  /-- The plan of a run, or the refusals. -/
  plan : σ → (p : P) → RunOptions → Except (List String) Plan
  /-- The run of a plan on an input. -/
  run : σ → (p : P) → Plan → Args p → RunOptions → IO Run

/-- **Run `p` on `x` on the backend `backend` under `S`**: the plan, refused before anything runs
where the backend cannot honor `S`, then the run, as `options` says it records. -/
def runUnder {P σ : Type} (backend : Lean.Name) [R : Runs P σ backend] (S : σ) (p : P)
    (x : R.Args p) (options : RunOptions := {}) : IO Run :=
  match R.plan S p options with
  | .error refusals => throw <| IO.userError
      (s!"run on {backend}: refused before running:\n" ++ "\n".intercalate refusals)
  | .ok plan => R.run S p plan x options

/-! ## Plans of typed programs -/

/-- **A backend of typed programs as its plan reads it**: its name, the settings every run of it
sets, the switches its kernels may need, by name, whether it runs a program and why not (naming a
step), its kernel table at a step under the step's entry of the resolved choices, the rows a step
takes where none of the table's honors its settings, and why no row serves a step. -/
structure Table where
  /-- The backend's name. -/
  name : String
  /-- The settings every run sets, each with its value. -/
  fixed : List (String × String) := []
  /-- The switches its rows may need. -/
  switches : List String := []
  /-- The element types it computes in, which `dtype` settings may choose. -/
  computes : DType → Bool := fun _ => true
  /-- Whether it runs the program, or the step it cannot run and why. -/
  supports : TypedProgram → Except (Nat × String) Unit := fun _ => pure ()
  /-- Its kernel table at a step of a program whose entry of the resolved choices is given. -/
  rows : (p : TypedProgram) → Fin p.program.nodes.size → IR.Choices.Entry → KernelTable
  /-- The rows a step takes where no row of its table honors its settings. -/
  fallback : (p : TypedProgram) → Fin p.program.nodes.size → KernelTable := fun _ _ => []
  /-- Why no row serves a step, where the backend knows: its refusal says so. -/
  missing : (p : TypedProgram) → Fin p.program.nodes.size → Option String := fun _ _ => none

/-- The rows that run an operator under the switches `active`: those that serve it and whose
settings hold there. A row of a kernel in an order of its own stands beside the row of the kernel a
switch puts in its place: that kernel's order is one of the family it claims. -/
def runnable (table : KernelTable) (active : List String) {ins outs : List Port}
    (op : Op ins outs) : KernelTable :=
  table.filter fun row => row.serves op && row.runsUnder active

/-- The lines of the settings in force at step `i`, each once, read from those of every step. -/
def stepLines (W : Array (Except String Won)) (i : Nat) : List String :=
  match wonAt W i with
  | .ok won => (won.flatMap fun x => x.2.map (·.line)).dedup
  | .error _ => []

/-- The op and the op kind of step `i` by the names kernels are registered under, anonymous at a
step without one. -/
def stepOp (p : TypedProgram) (i : Fin p.program.nodes.size) : Lean.Name × Lean.Name :=
  match p.program.nodes[i].step with
  | .node (.op ⟨_, _, op⟩ _) | .pullback ⟨_, _, op⟩ .. =>
      (.mkSimple op.specName, .mkSimple op.kind.word)
  | .cast .. => (`cast, `cast)
  | .call name .. => (name, `custom)
  | _ => (.anonymous, .anonymous)

/-- Why a table whose rows need a bound on the error of each operator's function has none for step
`i` of `p`: the op table states none for the runtime `b` at the step's precision
(`Op.Ulps.window?`). -/
def unboundedAt (b : Op.Ulps.Backend) (p : TypedProgram) (i : Fin p.program.nodes.size) :
    Option String := do
  let ⟨_, _, op⟩ ← programOp? p i
  let u ← op.ulpsEntry
  if (stepPrecision p i).any fun prec => (u.window? b prec).isSome then none
  else some "the op table states no bound on its function's error there"

/-- The plan of one step under the switches `active`, with the row it takes: at an operator step the
row of the table, else of its fallback, or the step as messages name it with its lines in force and
why each runnable row does not serve it. Every other step runs as declared, and so does a pullback,
whose settings `resolve` has checked. -/
def planStep (T : Table) (W : Array (Except String Won)) (A : IR.Choices) (p : TypedProgram)
    (active : List String) (i : Fin p.program.nodes.size) :
    Except (String × List String) (Plan.Step × Option KernelRow) :=
  let lines := stepLines W i
  let base : Plan.Step := { id := i.val, place := stepText p i, op := stepOp p i, lines }
  match programOp? p i, isPullback p i with
  | some ⟨_, _, op⟩, false =>
    let d := (p.program.scalar i.val).getD (.binary .binary32)
    let E := A.entry i.val
    let first := runnable (T.rows p i E) active op
    let later := runnable (T.fallback p i) active op
    -- the evaluator computes the outputs of the choice it runs at exactly
    let fixed (row : KernelRow) := (row.honors op).fix E d op { entryWitness E with steps := 0 }
    let ok (row : KernelRow) := (fixed row).within E d op
    match (KernelTable.pick first ok).or (KernelTable.pick later ok) with
    | some row =>
      let choice? := match fixed row with
        | .exactly c => some c
        | _ => none
      let unknown := choice?.isNone && Witness.freeOrder E ⟨_, _, op⟩ &&
        Witness.hasArithmetic p.program i
      .ok ({ base with
          kernel? := some row.name
          evidence := row.evidence.label ++
            if unknown then ", in an order not known here, so a run may leave the step undecided"
            else ""
          checked := row.evidence.rank == 2
          choice?
          launch := row.launch op
          recorded := (fixed row).recorded op }, some row)
    | none =>
      let rows := first ++ later
      .error (s!"{base.place}: no kernel of {T.name} honors the settings there \
          ({if lines.isEmpty then "the defaults" else "; ".intercalate lines})",
        if rows.isEmpty then
          [s!"{T.name} has no kernel for `{op.tag}`" ++ ((T.missing p i).map (": " ++ ·)).getD ""]
        else (rows.map fun row => s!"`{row.name}`: {(fixed row).why E op}").dedup)
  | _, _ => .ok (base, none)

/-- **The kernel a plan picks honors the settings**: at a step of `p` with an operator, where the
resolved choices of `S` are `A`, every choice the picked row's runs may take, once the plan fixes
them, is one `S` admits at the step (`Honors.within_sound`,
`Honors.shortcuts_of_within`, `nodeEntry_sound`). -/
theorem pick_sound {S : Settings} {p : TypedProgram} {A : IR.Choices}
    (hA : choicesOf S p = .ok A) {j : Nat} (hj : j < p.program.nodes.size) {o : Operator}
    (ho : programOp? p ⟨j, hj⟩ = some o) {rows : KernelTable} {d : DType} {witness : Op.Choice}
    {row : KernelRow}
    (h : KernelTable.pick rows (fun row =>
      ((row.honors o.2.2).fix (A.entry j) d o.2.2 witness).within (A.entry j) d o.2.2) = some row)
    {c : Op.Choice} (hc : ((row.honors o.2.2).fix (A.entry j) d o.2.2 witness).admits o.2.2 c) :
    S.Admits p ⟨j, hj⟩ c := by
  obtain ⟨won, hwon, hadm, -⟩ := nodeEntry_sound ho (nodeEntry_of_choicesOf hA ho)
  exact ⟨won, hwon, (hadm d c (Honors.within_sound (KernelTable.pick_mem h).2 hc)
    (Honors.shortcuts_of_within (KernelTable.pick_mem h).2 hc)).1⟩

/-! ## The formats `dtype` settings choose -/

/-- **The element types the `dtype` settings of `S` choose for the steps of `p`**, with their lines:
at each step that computes at a scalar of its own (`Step.retypes`: an input, a constant, an operator
other than a custom operation, a pullback) and has one, the first element type that the `dtype`
setting in force at the step itself names; nothing where none is in force there or it names none, as
`dtype = any`. A recorded conversion, a custom operation and a call keep their types, and a setting
at a part is read as a check. -/
def dtypeChoice (S : Settings) (p : TypedProgram) :
    Except String (Array (Option (DType × String))) := do
  let W := S.won p
  (List.finRange p.program.nodes.size).toArray.mapM fun (i : Fin _) => do
    let n := p.program.nodes[i]
    if !(n.step.retypes && n.scalar.isSome) then return none
    let won ← wonAt W i
    return (((won.lookup none).getD []).find? (·.key == `dtype)).bind fun d =>
      (d.code.dtypes?.bind (·.findSome? id)).map (·, d.line)

/-- **The typed program the `dtype` settings of `S` choose**: `p` retyped at the element types
`dtypeChoice` gives (`IR.Program.retype`), the names of each step at the steps that belong to it,
and its payload's constants at their new types (`IR.Program.Payload.retype`). Without a `dtype`
setting choosing a type, it is `p`. -/
def retyped (S : Settings) (p : TypedProgram) : Except String TypedProgram := do
  let choice ← dtypeChoice S p
  if choice.all (·.isNone) then return p
  let σ : Nat → Option DType := fun i => (choice[i]?.bind id).map (·.1)
  let (program, origins) := p.program.retypeWith σ
  let payload ← IR.Program.Payload.retype σ p.program p.payload
  pure { program, payload, names := { entries := origins.map p.names.get } }

/-- The steps whose `dtype` settings choose an element type the backend `T` does not compute in,
each naming the step and the line. -/
def dtypeRefusals (T : Table) (p : TypedProgram) (choice : Array (Option (DType × String))) :
    List String :=
  (List.finRange p.program.nodes.size).filterMap fun i => match choice[i.val]? with
    | some (some (d, line)) => if T.computes d then none
      else some s!"{stepText p i}: {T.name} does not compute in {dtypeText d} \
        ({line})"
    | _ => none

/-- Why a capture document cannot hold a value of type `t`: an index tuple, or a value of an element
type without words; `none` where it can. -/
def wordlessType? (t : Program.PortType) : Option String :=
  match t.dtype? with
  | none => some "index tuples, which have no words"
  | some d => match Reference.wordBound d with
    | .ok _ => none
    | .error _ => some s!"values in {dtypeText d}, which has no words"

/-- **Whether a capture document can record a run of `p`**, or the step it cannot hold and why: a
custom operation and a call have no form in it, and an input, a constant or an output of index
tuples, or in an element type without words, no words. Every run is recorded, so every backend
refuses such a program before anything runs. -/
def recordable (p : TypedProgram) : Except (Nat × String) Unit := do
  for h : i in [0:p.program.nodes.size] do
    let n := p.program.nodes[i]
    let held (what : String) (port : Port) : Except (Nat × String) Unit :=
      match wordlessType? (.ofPort n.scalar port) with
      | some why => throw (i, s!"a capture document does not hold {what} of {why}")
      | none => pure ()
    match n.step with
    | .node (.input _ port) => held "an input" port
    | .node (.const port) => held "a constant" port
    | .node (.op ⟨_, _, .custom name ..⟩ _) =>
        throw (i, s!"the custom operation `{name}` has no form in a capture document")
    | .call name .. => throw (i, s!"the call of `{name}` has no form in a capture document")
    | _ => pure ()
  for r in p.program.outputs do
    if let some why := (p.program.typeBefore p.program.nodes.size r).bind wordlessType? then
      throw (r.node, s!"a capture document does not hold an output of {why}")

/-- **The plan of a typed program on a backend**: the program the `dtype` settings of `S` choose
(`retyped`), the choices `S` resolves on it, then, for each assignment of the backend's switches,
each step's row (`planStep`); among the assignments under which every step has one, the one whose
rows have the strongest evidence in sum, with fewer switches on among equals. Refused: a `dtype`
setting that chooses an element type the backend does not compute in, settings that do not resolve,
a program no capture document can hold (`recordable`) or the backend does not run, and each step no
row serves under any assignment, with its lines and the reasons of every row it tried. -/
def planTyped (T : Table) (S : Settings) (p : TypedProgram) :
    Except (List String) Plan := do
  let choice ← (dtypeChoice S p).mapError ([·])
  let refusals := dtypeRefusals T p choice
  unless refusals.isEmpty do throw refusals
  let p ← (retyped S p).mapError ([·])
  match recordable p >>= fun _ => T.supports p with
  | .error (i, why) =>
    let lines := stepLines (S.won p) i
    throw [s!"step {i}: {why}" ++
      (if lines.isEmpty then "" else s!" (the settings there: {"; ".intercalate lines})")]
  | .ok () => pure ()
  let A ← (resolve S p).mapError ([·])
  let W := S.won p
  let steps (active : List String) := (List.finRange p.program.nodes.size).mapM fun i =>
    planStep T W A p active i
  let assignments := T.switches.sublists'
  let served := (assignments.map fun active => (active, steps active)).filterMap
    fun (active, r) => match r with
      | .ok xs => some (active, xs, (xs.filterMap (·.2)).foldl (· + ·.evidence.rank) 0)
      | .error _ => none
  match served.argmin (fun (active, _, score) => score * 16 + active.length) with
  | some (active, xs, _) =>
    pure { backend := T.name, steps := (xs.map (·.1)).toArray,
           settings := T.fixed ++ T.switches.map fun s => (s, toString (active.contains s)),
           trusted := ((xs.filterMap (·.2)).flatMap (·.trusted)).dedup }
  | none =>
    -- Each step no assignment serves, with the reasons under every assignment, each once.
    let errors := (List.finRange p.program.nodes.size).filterMap fun i =>
      let failed := assignments.filterMap fun active =>
        match planStep T W A p active i with
        | .error e => some e
        | .ok _ => none
      match failed with
      | (head, _) :: _ =>
        if failed.length == assignments.length then
          some (head ++ "; " ++ "; ".intercalate (failed.flatMap (·.2)).dedup)
        else none
      | [] => none
    throw (if errors.isEmpty then ["no assignment of the switches serves every step at once"]
      else errors)

/-! ## What a run records -/

/-- Whether a run under `plan` records the outputs of step `i` of `p`: with `full` every operator
step's, and otherwise those the plan names (`Plan.Step.recorded`), where they have words. -/
def Plan.records (plan : Plan) (p : TypedProgram) (full : Bool) (i : Nat) : Bool :=
  (full || plan.steps[i]?.any (·.recorded)) &&
    p.program.nodes[i]?.any fun n => (n.step matches .node (.op ..)) && !wordless n.step.outs

/-- The witness of a plan's choices: at each operator step, the choice it ran at where the kernel
fixes one (`choiceWitness`: every order, the operator's own included), and the step's outputs where
`values` has them. A step whose kernel runs in an order of its own names no order, and neither does
one that runs as declared, a custom operation or one at an element type without arithmetic
(`Program.stepAt`), which has none to name. -/
def planWitness (p : TypedProgram) (plan : Plan)
    (values : Nat → Option (List (Value Machine.reference))) : Witness.Run :=
  p.program.nodes.mapIdx fun i n => match n.step with
    | .node (.op ⟨_, _, op⟩ _) =>
      let atChoice := n.step.custom?.isNone && Witness.hasArithmetic p.program i
      let step : Witness.Step := match (plan.steps[i]?).bind (·.choice?) with
        | some c => if atChoice then choiceWitness op c (values i) else { values? := values i }
        | none => { values? := values i }
      if step.orders.isEmpty && step.schedules.isEmpty && step.dot?.isNone && step.values?.isNone &&
          step.accumulate?.isNone
      then none else some step
    | _ => none

/-- The verdict of the check of a run's capture against `S`, where the plan used a checked kernel;
a refused capture is an error naming the reason. -/
def Plan.verdict? (plan : Plan) (S : Settings) (capture : Json) : IO (Option String) := do
  if !plan.checked then return none
  match checkRecord S capture.compress with
  | .ok v => return some v.text
  | .error e =>
    throw <| IO.userError s!"run on {plan.backend}: the check of the run failed: {e}"

/-- The arguments of `p` in `args`, where their types are the ones its input steps read. -/
def TypedProgram.inputsOfArgs (p : TypedProgram) (args : Array (Value Machine.reference)) :
    Except String p.Inputs :=
  match h : p.program.checkArguments 0 (args.toList.map (·.type)) with
  | .ok () => pure ⟨args, h⟩
  | .error e => throw s!"run: {e}"

/-! ## `lean`: TorchLean's evaluator -/

/-- The operator and the element type of step `i` of `p` where a registered kernel may run it: an
operator step at a scalar, of an operator the runtime runs kernels at (`runsKernels`: a value,
frozen or detached port, no custom operation). -/
def kernelStep? (p : TypedProgram) (i : Fin p.program.nodes.size) : Option (Operator × DType) :=
  match p.program.nodes[i].step, p.program.scalar i.val with
  | .node (.op o _), some d => if runsKernels o then some (o, d) else none
  | _, _ => none

/-- The rows of the registered kernels `ks` that serve step `i` of `p` (`kernelStep?`) at a choice
that is `witnessable` (no fused products, at most one format of partial sums, no shortcut): each at
the choice it claims, with its evidence, proved or checked. A proved kernel's claim is of the
program of its one operator (`opProgram`), so at a step of any other program its row lists that the
plan trusts it there, and everywhere the compiled code its proof is not about
(`LeanKernel.trusted`).
-/
def registeredRows (ks : List LeanKernel) (p : TypedProgram) (i : Fin p.program.nodes.size) :
    KernelTable :=
  match kernelStep? p i with
  | some (o, d) => ks.filterMap fun k => ((k.serve d o).filter (witnessable ·.1)).map fun (c, _) =>
      { name := k.name.toString, serves := fun _ => true, honors := fun _ => .exactly c,
        evidence := k.evidence
        trusted := k.trusted ++
          if k.evidence.rank == 0 && p.program != (opProgram d o.2.2).program then
            [s!"`{k.name}` at a step of a larger program: it is proved for the program of its one \
              operator (docs/TRUST_BOUNDARIES.md)"]
          else [] }
  | none => []

/-- The table of `lean` with the registered kernels `ks`: at each step the kernels that serve it,
and TorchLean's evaluator, every step at the choice the plan gives, where none honors its
settings. -/
def leanTableWith (ks : List LeanKernel) : Table where
  name := "lean"
  computes := Machine.reference.isSupported
  rows p i _ := registeredRows ks p i
  fallback _ _ := [evaluatorRow]

/-- The runner of the registered kernel the plan picks at step `i`, if it picks one. -/
def kernelAt (ks : List LeanKernel) (p : TypedProgram) (plan : Plan) (i : Nat) :
    Option Runner := do
  let step ← plan.steps[i]?
  let name ← step.kernel?
  let k ← ks.find? (·.name.toString == name)
  if h : i < p.program.nodes.size then
    let (o, d) ← kernelStep? p ⟨i, h⟩
    (k.serve d o).map (·.2)
  else none

/-- **A run on the reference runtime**: the program the `dtype` settings choose (`retyped`), on the
arguments converted to its input types (`IR.Program.castArguments`), every step at the choice of
its plan step, by the registered kernel the plan picks there or by TorchLean's evaluator; the
outputs, the witness of the choices, with the outputs of each step the plan records
(`Plan.records`), and the hashes of every step with words (`traceHashes`). -/
def runLean (S : Settings) (p : TypedProgram) (plan : Plan)
    (args : Array (Value Machine.reference)) (options : RunOptions) : IO Run := do
  let given := p.program
  let p ← IO.ofExcept ((retyped S p).mapError (s!"run on lean: {·}"))
  let args ← IO.ofExcept (IR.Program.castArguments given p.program args)
  let a ← IO.ofExcept (p.inputsOfArgs args)
  let A ← IO.ofExcept ((resolve S p).mapError (s!"run on lean: {·}"))
  let cfg := fun i => ((plan.steps[i]?).bind (·.choice?)).getD {}
  let t ← match p.program.run Machine.reference p.payload a.1
      (stepWith p.program p.payload a.1 cfg (kernelAt options.kernels p plan)) with
    | .ok (t, _) => pure t
    | .error e => throw <| IO.userError s!"run on lean: {e}"
  let outs ← IO.ofExcept (p.program.outputs.toList.mapM fun (r : Ref) => r.read t)
  let witness := planWitness p plan fun i => if plan.records p options.full i then t[i]? else none
  let capture ← IO.ofExcept <| captureDocument p "lean" args (← IO.ofExcept (valuesJson outs))
    witness {} { steps := ← IO.ofExcept (traceHashes t) } A
  return { plan, capture, verdict? := ← plan.verdict? S capture }

/-- **`lean` runs typed programs**: on arguments of the reference runtime, by `planTyped` with
the table of the run's registered kernels (`leanTableWith`) and `runLean`. -/
instance : Runs TypedProgram Settings `lean where
  Args _ := Array (Value Machine.reference)
  plan S p options := planTyped (leanTableWith options.kernels) S p
  run := runLean

/-! ## `cuda`: LibTorch on CUDA -/

/-- The element type of a program the CUDA backend runs, and the step it cannot run: every step a
node of one graph at binary32 or binary64. -/
def cudaScalar (p : TypedProgram) : Except (Nat × String) DType := do
  match p.program.graph? with
  | some (_, some d) =>
    if d == DType.binary .binary32 || d == DType.binary .binary64 then pure d
    else throw (0, s!"the CUDA backend computes binary32 and binary64, not {dtypeText d}")
  | some (_, none) => throw (0, "the program has no scalar")
  | none =>
    let i := (p.program.nodes.toList.findIdx? fun n => !(n.step matches .node _)).getD 0
    throw (i, "the CUDA backend runs programs whose steps are the nodes of one graph at one \
      scalar, and this step is not one")

/-- The capsule the maintained CUDA profile selects for `op` without gradients, with the capsules
`refused` rejected, as a session of it does (`Session.Config.planOp`). -/
def cudaCapsule? (refused : Array Backend.Refusal) {ins outs : List Port} (op : Op ins outs) :
    Option KernelCapsule :=
  (({ backend := .maintained .cuda, refused } : Session.Config).planOp op
    (gradEnabled := false)).toOption.map (·.capsule)

/-- The settings every CUDA run sets beside its switches: those of `LibTorch.Switches` at their
defaults, IEEE precision for binary32 products and convolutions among them, so never TF32. -/
def cudaFixed : List (String × String) :=
  (({} : LibTorch.Switches).requested.filter fun q =>
    q.1 != reproducibleMatmulSetting && q.1 != deterministicSetting).map fun q =>
      (q.1, toString q.2)

/-- The table of `cuda` at a step, with the capsules `refused` rejected: the reproducible product,
the deterministic flat sum, and the row of the capsule the CUDA profile selects at the step's
precision for each choice the operator's entry may be called at (`launchChoices`), those that run at
one known choice first: where the settings leave an order free, a run the check can recompute comes
before one in an order of LibTorch's own. -/
def cudaTableWith (refused : Array Backend.Refusal) : Table where
  name := "cuda"
  fixed := cudaFixed
  switches := [reproducibleMatmulSetting, deterministicSetting]
  computes d := d == DType.binary .binary32 || d == DType.binary .binary64
  supports p := (cudaScalar p).map fun _ => ()
  rows p i E := [reproducibleMatmulRow, treeSumRow] ++ match programOp? p i with
    | some ⟨_, _, op⟩ =>
      let rows := (launchChoices E op).filterMap fun launch =>
        (cudaCapsule? refused (op.withChoice launch)).map fun c =>
          capsuleRow c launch (stepPrecision p i) E
      let (known, own) := rows.partition fun row => row.honors op matches .exactly _
      known ++ own
    | none => []
  missing := unboundedAt .cuda

/-- The table of `cuda` as `#explain` reads it: with no capsule refused. A run reads the refusals
of the backend it runs on (`Backend.Admission.current`), as its session does. -/
def cudaTable : Table := cudaTableWith #[]

/-- **The program a backend's session is handed under a plan**: `p` with each operator at the choice
its kernel's entry is called at (`Plan.Step.launch`). It is `p` where every kernel is reached by the
operator as declared. -/
def Plan.launched (plan : Plan) (p : TypedProgram) : TypedProgram :=
  { p with program := { p.program with nodes := p.program.nodes.mapIdx fun i n => match n.step with
      | .node (.op ⟨ins, outs, op⟩ refs) =>
        let launch := ((plan.steps[i]?).map (·.launch)).getD {}
        { n with step := .node (.op ⟨ins, outs, op.withChoice launch⟩ refs) }
      | _ => n } }

/-- A run on CUDA with the switches `switches`: they are set, the program runs on a CUDA session at
its scalar (`runOnSession`), each operator called as the plan says (`Plan.launched`), the settings
are read back, the capture of `p` is recorded, with the outputs of each step the plan records, and
the run is checked against `S` where the plan used a checked kernel. -/
def runCUDAWith (S : Settings) (p : TypedProgram) (plan : Plan)
    (args : Array (Value Machine.reference)) (options : RunOptions)
    (switches : LibTorch.Switches) : IO Run := do
  let d ← IO.ofExcept ((cudaScalar p).mapError (·.2))
  let A ← IO.ofExcept ((resolve S p).mapError (s!"run on cuda: {·}"))
  switches.apply
  let config : Session.Config :=
    { backend := .maintained .cuda, deterministic := switches.deterministic,
      reproducibleMatmul := switches.reproducibleMatmul }
  let skeleton ← IO.ofExcept do
    pure (Json.mkObj [("artifact", (← (plan.launched p).artifact).toJson),
      ("arguments", ← valuesJson args.toList)])
  let words ← if d == DType.binary .binary32 then
      runOnSession Float32 Float.toFloat32 config d skeleton
    else runOnSession Float id config d skeleton
  let readBack ← LibTorch.readSettings
  let values ← IO.ofExcept <| p.program.nodes.mapIdxM fun i n =>
    match words.steps[i]?.join with
    | some outs =>
      if plan.records p options.full i then
        some <$> (outs.zip n.step.outs).mapM fun ((_, _, w), q) =>
          (Program.PortType.ofPort n.scalar q).decode .reference w |>.map
            (⟨Program.PortType.ofPort n.scalar q, ·⟩)
      else pure none
    | none => pure none
  let settings : Capture.Settings :=
    { requested := Capture.Settings.ofBools switches.requested,
      readBack := Capture.Settings.ofBools readBack }
  let hashes := words.steps.toList.zipIdx.filterMap fun (outs?, i) =>
    outs?.map fun outs => (i, outputsHash outs)
  let capture ← IO.ofExcept <| captureDocument p "cuda" args words.outputs
    (planWitness p plan (values[·]?.join)) settings { steps := hashes } A
    (some (← LibTorch.version))
  return { plan, capture, verdict? := ← plan.verdict? S capture }

/-- **A run on CUDA**: the program the `dtype` settings choose (`retyped`) on the arguments
converted to its input types, a usable CUDA runtime first, the plan again with the capsules the
backend's admission record refuses, IEEE precision for binary32 products and convolutions and the
plan's switches set, the run (`runCUDAWith`), and the switches as they were before put back, also
when the run fails. -/
def runCUDA (S : Settings) (p : TypedProgram) (_ : Plan)
    (args : Array (Value Machine.reference)) (options : RunOptions) : IO Run := do
  let p' ← IO.ofExcept ((retyped S p).mapError (s!"run on cuda: {·}"))
  let args ← IO.ofExcept (IR.Program.castArguments p.program p'.program args)
  let _ ← IO.ofExcept (p'.inputsOfArgs args)
  LibTorch.requireNativeRuntime
  -- The plan again, with the capsules this backend's admission record refuses, as the session
  -- selects them.
  let refused ← Backend.Admission.current
  let plan ← match planTyped (cudaTableWith refused) S p with
    | .ok plan => pure plan
    | .error refusals => throw (IO.userError
        ("run on cuda: refused before running:\n" ++ "\n".intercalate refusals))
  let isOn (name : String) := plan.settings.lookup name == some "true"
  let switches : LibTorch.Switches :=
    { deterministic := isOn deterministicSetting,
      reproducibleMatmul := isOn reproducibleMatmulSetting }
  let previous ← LibTorch.Switches.read
  try runCUDAWith S p' plan args options switches finally previous.apply

/-- **`cuda` runs typed programs**: on arguments of the reference runtime, by `planTyped` with
`cudaTable` and `runCUDA`. It runs no kernel registered for the reference runtime. -/
instance : Runs TypedProgram Settings `cuda where
  Args _ := Array (Value Machine.reference)
  plan S p _ := planTyped cudaTable S p
  run := runCUDA

/-! ## `xla`: XLA through StableHLO -/

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- Whether XLA keeps the partial sums of `op` in binary32: those of an operator that adds or
multiplies terms (`Op.readsOrder`) in a format narrower than binary32. -/
def xlaWidens {ins outs : List Port} (op : Op ins outs) (format? : Option FloatFormat) : Bool :=
  op.readsOrder && format?.any (·.fracWidth < FloatFormat.binary32.fracWidth)

/-- **The choices XLA's compiled code may take at an operator** at a step of precision `prec`:
some order of each of its order sites that `anyStart` admits, as StableHLO leaves the order of
every reduction and contraction to the backend, its products fused where its kind's are
(`Op.Kind.fusesProducts`), and its outputs within XLA's bound on its function where the op table
states one (`Op.Ulps.window? .xla`), under the entry `E` of the step (`Honors.ownOrder`). `none` for
a function without such a bound, and for an operator whose partial sums XLA keeps in a wider format
(`xlaWidens`). -/
def xlaHonors {ins outs : List Port} (op : Op ins outs) (prec : Option Op.Ulps.Precision)
    (format? : Option FloatFormat) (E : Choices.Entry) : Option Honors := do
  let steps ← match op.ulpsEntry, prec with
    | none, _ => some 0
    | some u, some p => u.window? .xla p
    | some _, none => none
  if xlaWidens op format? then none
  pure (Honors.ownOrder E op steps op.kind.fusesProducts)

/-- **The row of XLA** at a step of precision `prec` and the entry `E`: it serves an operator that
StableHLO emission writes (`Op.stablehlo`) where `xlaHonors` gives its choices, takes them, and is
checked: that XLA's compiled code computes each operation of the module as the StableHLO
specification says, in the orders and with the fused products it chooses, is a trusted premise, and
every run that uses it is checked against the settings. -/
def xlaRow (prec : Option Op.Ulps.Precision) (format? : Option FloatFormat) (E : Choices.Entry) :
    KernelRow where
  name := "XLA"
  serves op := !(op.stablehlo matches .refused _) && (xlaHonors op prec format? E).isSome
  honors op := (xlaHonors op prec format? E).getD (.exactly {})
  trusted := ["XLA's compiler and runtime: the compiled module computes each StableHLO operation \
    as the specification says"]
  evidence := .checked "XLA's compiled code"

/-- The step of a typed program that StableHLO emission does not write, and why: a step whose
operator has no form, a conversion in a direction StableHLO's `convert` does not round in
(`StableHLO.converts`), a call, a pullback or an assertion, or a port of an element type StableHLO
has none for. -/
def xlaSupports (p : TypedProgram) : Except (Nat × String) Unit := do
  for h : i in [0:p.program.nodes.size] do
    let n := p.program.nodes[i]
    for port in n.step.outs do
      match StableHLO.portType (Program.PortType.ofPort n.scalar port) with
      | .ok _ => pure ()
      | .error e => throw (i, e)
    match n.step with
    | .node (.op ⟨_, _, op⟩ _) =>
        match op.stablehlo with
        | .refused why => throw (i, s!"`{op.tag}` has no StableHLO form: {why}")
        | _ => pure ()
    | .cast rounding source port =>
        let some t := p.program.typeBefore i source | throw (i, "the conversion reads no output")
        let types := do
          return (← StableHLO.portType t, ← StableHLO.portType (.ofPort n.scalar port))
        match types with
        | .ok (from?, to?) =>
          unless StableHLO.converts rounding from? to? do throw (i, StableHLO.conversionRefusal)
        | .error e => throw (i, e)
    | .call name .. => throw (i, s!"a call of `{name}` has no StableHLO form")
    | .pullback .. => throw (i, "a pullback step has no StableHLO form")
    | .assert .. => throw (i, "an assertion has no StableHLO form")
    | _ => pure ()

/-- The environment variable that configures the XLA runtime: the path of a Python interpreter
that imports JAX 0.12.1 or later and TorchLean's Python package (`languages/python`), which runs a
module with `python -m torchlean.stablehlo execute`. -/
def xlaRuntimeVariable : String := "TORCHLEAN_XLA"

/-- The environment variable that names the platform XLA runs on: `cpu` (the default), `cuda` or
`tpu`. -/
def xlaPlatformVariable : String := "TORCHLEAN_XLA_PLATFORM"

/-- **The XLA flags of a run**, each set to the value that keeps XLA's compiled code to each
operation's own format: no excess precision, no fast math, no fast minimum and maximum, and strict
dot and convolution math. -/
def xlaFlags : List (String × Bool) :=
  [("xla_allow_excess_precision", false), ("xla_cpu_enable_fast_math", false),
    ("xla_cpu_enable_fast_min_max", false), ("xla_cpu_strict_dot_conv_math", true),
    ("xla_gpu_enable_fast_min_max", false)]

/-- The table of `xla`: XLA's compiled code at every step StableHLO emission writes, in every
element type StableHLO has, under the flags `xlaFlags`. -/
def xlaTable : Table where
  name := "xla"
  fixed := xlaFlags.map (fun q => (q.1, toString q.2)) ++
    [("platform", s!"the one {xlaPlatformVariable} names, cpu by default")]
  computes d := (StableHLO.element d).toBool
  supports := xlaSupports
  rows p i E := [xlaRow (stepPrecision p i) (stepBinary p i) E]
  missing p i := unboundedAt .xla p i <|> do
    let ⟨_, _, op⟩ ← programOp? p i
    guard (xlaWidens op (stepBinary p i))
    some "XLA keeps partial sums narrower than binary32 in binary32"

/-- The configured XLA runtime and platform, or a refusal before anything runs that says how to
configure one. -/
def xlaRuntime : IO (String × StableHLO.Platform) := do
  let some python := (← IO.getEnv xlaRuntimeVariable).filter (!·.isEmpty)
    | throw <| IO.userError s!"run on xla: refused before running: no XLA runtime is configured; \
        set {xlaRuntimeVariable} to a Python interpreter that imports JAX 0.12.1 or later and \
        TorchLean's Python package (languages/python)"
  let platform ← match (← IO.getEnv xlaPlatformVariable).getD "cpu" with
    | "cpu" => pure StableHLO.Platform.cpu
    | "cuda" => pure .cuda
    | "tpu" => pure .tpu
    | other => throw <| IO.userError s!"run on xla: refused before running: \
        {xlaPlatformVariable} is {other}, not cpu, cuda or tpu"
  pure (python, platform)

/-- **The tree in which XLA adds a sum**, revealed by `TorchLean.Reveal` from XLA's compiled code of
the sum of step `i` alone, over the axes `dims` of its operand of type `t` at the element type `d`
(`StableHLO.sumProbe`), which the XLA runtime's kernel program runs on the probes
(`python -m torchlean.stablehlo reveal`): the revealed tree as an order (`Reveal.Record.order`). -/
def xlaSumOrder (python : String) (platform : StableHLO.Platform) (dir : System.FilePath)
    (flags : String) (i : Nat) (t : StableHLO.TensorType) (d : DType) (dims : List Nat) :
    IO (Except String Tensor.ReduceOrder) := do
  let module ← IO.ofExcept (StableHLO.sumProbe t dims)
  let path := dir / s!"probe-{i}.mlir"
  IO.FS.writeFile path module
  let n := (StableHLO.extents t.shape dims).foldl (· * ·) 1
  Reveal.Kernel.withProcess "env" #[s!"XLA_FLAGS={flags}", s!"JAX_PLATFORMS={platform.name}",
      python, "-m", "torchlean.stablehlo", "reveal", path.toString, d.describe, platform.name]
      fun k => do
    pure ((← k.reveal n).map (·.order))

/-- **A run on XLA**: the program the `dtype` settings choose (`retyped`), on the arguments
converted to its input types, a configured XLA runtime first; the module StableHLO emission writes
for it, at the accumulation types the resolved choices pin, returning the outputs of the steps the
plan records (`Plan.records`) after the program's; XLA's run of it on the configured platform with
the flags `xlaFlags`; and the capture of its outputs, checked against `S`, as every row of `xla` is
checked: allowed as recorded, where the steps recomputed in their own orders agree, or allowed once
the order of each sum is revealed and witnessed. Where an order is not revealed or the run is not
one of the revealed orders, and the settings leave the orders free, the verdict on the record as it
is stands, within the family bound of the program's sums or undecided, with why. -/
def runXLA (S : Settings) (p : TypedProgram) (plan : Plan)
    (args : Array (Value Machine.reference)) (options : RunOptions) : IO Run := do
  let (python, platform) ← xlaRuntime
  IO.FS.withTempDir fun dir => do
  let given := p.program
  let p ← IO.ofExcept ((retyped S p).mapError (s!"run on xla: {·}"))
  let args ← IO.ofExcept (IR.Program.castArguments given p.program args)
  let _ ← IO.ofExcept (p.inputsOfArgs args)
  let A ← IO.ofExcept ((resolve S p).mapError (s!"run on xla: {·}"))
  let artifact ← IO.ofExcept p.artifact
  -- the outputs of each recorded step, after the program's
  let recorded := (List.range p.program.nodes.size).filter (plan.records p options.full)
  let outsAt (i : Nat) : Nat := (p.program.nodes[i]?.map (·.step.outs.length)).getD 0
  let refs := recorded.flatMap fun i => (List.range (outsAt i)).map (Ref.mk i)
  let module ← IO.ofExcept <|
    (StableHLO.emitArtifact { artifact with outputs := artifact.outputs ++ refs.toArray }
      { platform, settings := StableHLO.Settings.ofChoices A }).mapError (s!"run on xla: {·}")
  let modulePath := dir / "module.mlir"
  let requestPath := dir / "request.json"
  IO.FS.writeFile modulePath module
  IO.FS.writeFile requestPath (Json.mkObj [("arguments", ← IO.ofExcept (valuesJson args.toList)),
    ("platform", Json.str platform.name)]).compress
  let flags := " ".intercalate (xlaFlags.map fun (name, v) => s!"--{name}={v}")
  let env : Array (String × Option String) :=
    #[("XLA_FLAGS", some flags), ("JAX_PLATFORMS", some platform.name)]
  let command : Array String :=
    #["-m", "torchlean.stablehlo", "execute", modulePath.toString, requestPath.toString]
  let out ← IO.Process.output { cmd := python, args := command, env }
  unless out.exitCode == 0 do
    throw <| IO.userError s!"run on xla: the XLA runtime failed ({out.exitCode}):\n{out.stderr}"
  let reply ← IO.ofExcept (Json.parse out.stdout)
  let all ← IO.ofExcept (reply.getObjValAs? (Array Json) "outputs")
  let count := artifact.outputs.size
  unless all.size == count + refs.length do
    throw <| IO.userError s!"run on xla: the XLA runtime returned {all.size} outputs, not \
      {count + refs.length}"
  let outputs := Json.arr (all.extract 0 count)
  let mut values : Array (Option (List (Value Machine.reference))) :=
    Array.replicate p.program.nodes.size none
  let mut next := count
  for i in recorded do
    let words := (all.extract next (next + outsAt i)).toList
    values := values.set! i (some (← IO.ofExcept (words.mapM (loadValue .reference ·))))
    next := next + outsAt i
  let jaxlib := (reply.getObjValAs? String "jaxlib").toOption
  let settings : Capture.Settings :=
    { requested := Capture.Settings.ofBools xlaFlags ++ [("platform", Json.str platform.name)] }
  let document (witness : Witness.Run) : IO Json := IO.ofExcept <|
    captureDocument p "xla" args outputs witness settings { steps := [] } A
      (jaxlib.map ("jaxlib " ++ ·))
  let planned := planWitness p plan (values[·]?.join)
  let capture ← document planned
  let first := checkRecord S capture.compress
  match first with
  | .ok (.allowed n) =>
    return { plan, capture, verdict? := some (Verdict.text (.allowed n)) }
  | _ =>
    -- XLA's sums may add in another order than the plan's: each sum's is revealed and witnessed,
    -- and where that does not settle the run, the weaker verdict on the record is the run's, with
    -- why.
    let failed (why? : Option String) : IO Run :=
      let why := (why?.map ("; " ++ ·)).getD ""
      match first with
      | .ok v => pure { plan, capture, verdict? := some (v.text ++ why) }
      | .error e => throw <| IO.userError s!"run on xla: the check of the run failed: {e}{why}"
    let mut witness := planned
    let mut revealed := 0
    let mut unrevealed : Option String := none
    for h : i in [0:p.program.nodes.size] do
      let n := p.program.nodes[i]
      match n.step, n.scalar with
      | .node (.op ⟨_, _, .reduce (s := s) .sum dims _ _ _⟩ _), some d =>
        let t ← IO.ofExcept (StableHLO.portType ⟨.value s, some d⟩)
        match ← xlaSumOrder python platform dir flags i t d (dims.map (·.val)) with
        | .ok o =>
          let step := (witness[i]?.join).getD
            { orders := [], schedules := [], dot? := none, values? := none }
          witness := witness.set! i (some { step with orders := [("order", o)] })
          revealed := revealed + 1
        | .error e => unrevealed := unrevealed <|> some s!"the order of the sum at step {i} is \
            not revealed: {e}"
      | _, _ => pure ()
    if unrevealed.isSome || revealed == 0 then return ← failed unrevealed
    let capture' ← document witness
    match checkRecord S capture'.compress with
    | .ok (.allowed n) =>
      let verdict := s!"{Verdict.text (.allowed n)}, with the order XLA adds \
        {if revealed == 1 then "its sum" else s!"each of its {revealed} sums"} in, revealed"
      return { plan, capture := capture', verdict? := some verdict }
    | .ok v => return { plan, capture := capture', verdict? := some v.text }
    | .error e => failed s!"with the orders XLA adds its sums in revealed: {e}"

/-- **`xla` runs typed programs**: on arguments of the reference runtime, by `planTyped` with
`xlaTable` and `runXLA`. -/
instance : Runs TypedProgram Settings `xla where
  Args _ := Array (Value Machine.reference)
  plan S p _ := planTyped xlaTable S p
  run := runXLA

end TorchLean.IR

/-! ## The term -/

namespace TorchLean.IR

open Lean Elab Term Meta

/-- The head of `run p under`, which reserves nothing: an identifier `run` keeps its meaning. -/
@[run_parser_attribute_hooks] meta def runKw : Parser.Parser := Parser.nonReservedSymbol "run" true

/-- `run p under S on B x`: run the program `p` on the input `x` on the backend `B` under the
settings `S`, refusing before anything runs what `B` cannot honor. `S` is a name or a term in
parentheses or braces, and `B` a backend's name. The head `run p under` is tried as a whole, so
`run 1 2` is still an application of `run`. -/
syntax (name := runUnderTerm) atomic(runKw term:max &" under ") term:max &" on " ident
  ppSpace term:max : term

/-- The backend named by `backend` for the programs `P` (`Runs`): the type of its settings and its
instance. -/
meta def backendOf (P : Expr) (backend : TSyntax `ident) : TermElabM (Expr × Expr) := do
  let σ ← mkFreshExprMVar (mkSort .one)
  let name := toExpr backend.getId
  let some runs ← observing? (synthInstance (← mkAppM ``Runs #[P, σ, name]))
    | throwErrorAt backend m!"no backend `{backend.getId}` runs programs of `{P}`: a backend is an \
        instance of `{← mkAppM ``Runs #[P, σ, name]}`"
  return (← instantiateMVars σ, runs)

/-- The `run … under … on …` term: the program, the backend by its name (`Runs`), the settings and
the input at the backend's types, as `runUnder`. -/
@[term_elab runUnderTerm] meta def elabRunUnder : TermElab := fun stx _ => do
  let p ← elabTerm stx[1] none
  let P ← whnfR (← inferType p)
  let (σ, runs) ← backendOf P ⟨stx[5]⟩
  let S ← elabTermEnsuringType stx[3] σ
  synthesizeSyntheticMVarsNoPostponing
  let S ← instantiateMVars S
  let backend := toExpr stx[5].getId
  let x ← elabTermEnsuringType stx[6] (← mkAppOptM ``Runs.Args #[P, σ, backend, runs, p])
  let options ← mkAppM ``RunOptions.mk #[toExpr false, ← registeredKernels]
  mkAppOptM ``runUnder #[P, σ, backend, runs, S, p, x, options]

end TorchLean.IR
