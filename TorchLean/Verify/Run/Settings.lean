/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed
public import TorchLean.NN.IR.Choices

/-!
# The settings of a run, and the choices they resolve

`IR.Settings` is what a run, a check and an export of a typed program are given: at each step, the
settings in force at the step and at its parts, each a `Code`, which gives its key, with its line.
The empty settings `{}` are TorchLean's defaults. `Settings.Admits S p i` is the choices they admit
at step `i`, with the defaults of the keys they leave unset (`programDefaults`).

`choicesOf S p` resolves the settings into the choices of each step (`IR.Choices`), the data that
the run check reads (`Witness.check`, and `torchlean_check certify --choices` on the command line).
At each operator and pullback step:

* at a pullback step, which runs its operator's rule as declared, with left folds, a `sum_order`
  setting must admit the left fold (`pullbackOk`);
* the order rule is `anyStart`; at each order site that a `sum_order` setting reads, the entry
  lists the orders that every such setting admits, among those the first of them lists, or the
  site's own order where none lists finitely many;
* at each schedule site that an `algorithm` setting reads, the entry lists the schedules that every
  such setting admits, beside the site's own, which every such setting must admit;
* the steps are the least of the `ulps` bounds, and of the op table's entry at a site where `ulps`
  is unset;
* a `rounding` setting must admit the direction the step rounds in (`stepRounding`);
* products may be fused unless an `fma` setting forbids it (`fusesProducts`), as TorchLean allows
  by default, and the partial sums are kept in the result's format, which every `accumulate`
  setting must name (`accumulateOwnTest`);
* the entry admits no shortcut, which `allow w` and `forbid w` of every shortcut word admit;
* a `dtype` setting at an operator step must pass `dtypeTest` on the step's element types: at each
  port its site reads that carries a scalar, the program stores the setting's own element type,
  exact reals, or an IEEE binary format that holds every finite value of the setting's (excess
  precision).

It refuses, naming the line and the step, a setting that cannot be decided, a setting that asks
every choice to take a shortcut or to fuse products, a direction an operator step or a conversion
cannot honor, an own schedule a setting excludes, an order setting that
excludes the left fold at a pullback, a `dtype` an operator step does not store its
values in, an `accumulate` that does not name the step's own format, two order or schedule sites of
one name, and a step at which the entry admits no choice, so an accepted resolution is never vacuous
at a step.

`traces_of_choicesOf`: under the resolved choices, every trace of the program
(`Witness.semantics`) is one the settings allow, so outputs `certify` accepts under them are those
of a run the settings allow (`allowed_of_certified`). The resolution is sound and incomplete: a
setting that lists no orders, since infinitely many meet it, resolves to the site's own order, one
that lists no schedules to the site's own schedule, and `accumulate` and the shortcut words to
partial sums in the result's format and no shortcut.
-/

@[expose] public section

namespace TorchLean.IR

open TorchLean.Tensor (ReduceOrder)
open FloatLib.Numerics (RoundingMode)

/-! ## Typed programs of capture documents -/

/-- The names of the steps of a capture document's artifact (`IR.Names`), none where it has no
artifact. -/
def documentNames (document : Lean.Json) : Except String Names :=
  match (document.getObjVal? "artifact").toOption with
  | some artifact => (Artifact.ofJson artifact).map (·.names)
  | none => pure {}

/-- **The typed program of a capture document**: its program and payload on the reference runtime
for the device its `"reference_platform"` names (`IR.loadDevice`, `IR.loadFlow`), with the names of
its artifact; an artifact with control flow is no typed program. -/
def TypedProgram.ofDocument (document : Lean.Json) : Except String TypedProgram := do
  let device ← loadDevice document
  let (flow, _) ← loadFlow document device
  match flow with
  | .block (program, payload) =>
      let names ← documentNames document
      pure { program, payload, names }
  | _ => throw "the artifact has control flow; a typed program is an artifact without it"

/-- The typed program of the capture document `text`, or why it has none. -/
def TypedProgram.ofText (text : String) : Except String TypedProgram := do
  TypedProgram.ofDocument (← Lean.Json.parse text)

/-! ## The sites a setting reads -/

/-- Whether a setting at the site `site` of a node reads the order or schedule site `name`: at the
node itself every site, at a part the site of the part's name. -/
def readsSite (site : Option Lean.Name) (name : String) : Bool :=
  match site with
  | none => true
  | some part => Code.sameName (.mkSimple name) part

section Sites

variable {ins outs : List Port} {op : Op ins outs} {c : Op.Choice} {site : Option Lean.Name}

/-- The order sites a setting reads are the operator's at the choice whose name it reads. -/
theorem mem_orderSites {s : String × ReduceOrder} :
    s ∈ orderSites op c site ↔ s ∈ (op.withChoice c).orders ∧ readsSite site s.1 = true := by
  cases site with
  | none => simp [orderSites, readsSite]
  | some part =>
    simp only [orderSites, readsSite, List.mem_filter]

/-- The schedule sites a setting reads are the operator's at the choice whose name it reads. -/
theorem mem_scheduleSites {s : String × Softmax.Schedule} :
    s ∈ scheduleSites op c site ↔ s ∈ (op.withChoice c).schedules ∧ readsSite site s.1 = true := by
  cases site with
  | none => simp [scheduleSites, readsSite]
  | some part =>
    simp only [scheduleSites, readsSite, List.mem_filter]

/-- The order sites at a choice are the operator's, each at the choice's order where it names
one. -/
theorem orders_withChoice (op : Op ins outs) (c : Op.Choice) :
    (op.withChoice c).orders = op.orders.map fun q => (q.1, (c.orders.lookup q.1).getD q.2) := by
  simp [Op.withChoice]

/-- The schedule sites at a choice are the operator's, each at the choice's schedule where it
names one. -/
theorem schedules_withChoice (op : Op ins outs) (c : Op.Choice) :
    (op.withChoice c).schedules =
      op.schedules.map fun q => (q.1, (c.schedules.lookup q.1).getD q.2) := by
  simp [Op.withChoice]

end Sites

/-- In a list with no name twice, `lookup` finds the value each name has. -/
theorem lookup_eq_of_mem {α : Type} {l : List (String × α)} (h : (l.map (·.1)).Nodup)
    {s : String} {x : α} (hx : (s, x) ∈ l) : l.lookup s = some x := by
  induction l with
  | nil => cases hx
  | cons q l ih =>
    rw [List.map_cons, List.nodup_cons] at h
    rcases List.mem_cons.1 hx with rfl | hx
    · simp [List.lookup]
    · have hne : (s == q.1) = false := by
        simp only [beq_eq_false_iff_ne]
        rintro rfl
        exact h.1 (List.mem_map_of_mem (f := (·.1)) hx)
      simp [List.lookup, hne, ih h.2 hx]

/-! ## Settings -/

/-- One setting: its line as messages name it, and what it admits. The line is for messages only:
what the setting says is its code. -/
structure Decided where
  /-- Its line, as messages name it: where it was written and what it sets. -/
  line : String
  /-- What it admits. -/
  code : Code

/-- The key or shortcut word a setting sets, such as `ulps`, which its code gives (`Code.key`). -/
def Decided.key (d : Decided) : Lean.Name := d.code.key

/-- The settings in force at each site of a step: at the step itself (`none`) and at its parts, by
name. -/
abbrev Won := List (Option Lean.Name × List Decided)

/-- **The choices the settings `won` admit at step `i`**: those every setting admits at its site,
and, for each key a site leaves unset, those the default of the key admits (`programDefaults`). -/
def Won.Admits (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) (c : Op.Choice) :
    Prop :=
  ∀ x ∈ won, (∀ d ∈ x.2, d.code.holdsAt p i x.1 c) ∧
    ∀ dflt ∈ programDefaults, dflt.1 ∉ x.2.map (·.key) → dflt.2 p i c

/-- **The settings of a run**: what is in force at each step of a program. They are a function of
the program, since a run that retypes its program reads them again on the retyped one. A step past
the end of `won` has no setting, so `{}` is TorchLean's defaults at every step. -/
structure Settings where
  /-- The settings in force at each step, or why they cannot be decided there. -/
  won : TypedProgram → Array (Except String Won) := fun _ => #[]
  /-- What is wrong with the settings on the program as a whole, such as a setting for a layer the
  program does not have; a run is refused where this is not empty. -/
  errors : TypedProgram → List String := fun _ => []

/-- The settings at step `i`, read from those of every step: none past the end. -/
def wonAt (W : Array (Except String Won)) (i : Nat) : Except String Won :=
  W[i]?.getD (.ok [(none, [])])

namespace Settings

/-- **The same settings at every step** of every program. -/
def every (ds : List Decided) : Settings where
  won p := Array.replicate p.program.nodes.size (.ok [(none, ds)])

/-- **The choices the settings admit at step `i`** of `p`: those its settings there admit, with
the defaults of the keys they leave unset; none where they cannot be decided. -/
def Admits (S : Settings) (p : TypedProgram) (i : Fin p.program.nodes.size) (c : Op.Choice) :
    Prop :=
  ∃ won, wonAt (S.won p) i = .ok won ∧ won.Admits p i c

/-- The same settings at every step admit there what they admit as a step's settings. -/
theorem every_admits {ds : List Decided} {p : TypedProgram} {i : Fin p.program.nodes.size}
    {c : Op.Choice} : (every ds).Admits p i c ↔ Won.Admits [(none, ds)] p i c := by
  simp [Admits, every, wonAt]

end Settings

namespace Code

/-- The test of an order setting. -/
def orderTest? : Code → Option (ReduceOrder → Bool)
  | .orders admits _ _ => some admits
  | _ => none

/-- The orders an order setting lists. -/
def orderList? : Code → Option (List ReduceOrder)
  | .orders _ listed _ => listed
  | _ => none

/-- The test of a schedule setting. -/
def scheduleTest? : Code → Option (Softmax.Schedule → Bool)
  | .schedules admits _ _ => some admits
  | _ => none

/-- The schedules a schedule setting lists. -/
def scheduleList? : Code → Option (List Softmax.Schedule)
  | .schedules _ listed _ => listed
  | _ => none

/-- The bound of a steps setting. -/
def bound? : Code → Option Nat
  | .steps k => some k
  | _ => none

/-- The test of a rounding setting. -/
def roundingTest? : Code → Option (RoundingMode → Bool)
  | .rounding admits => some admits
  | _ => none

/-- The test of an `fma` setting. -/
def fmaTest? : Code → Option (Bool → Bool)
  | .fma admits => some admits
  | _ => none

/-- The value of an `accumulate` setting, by element type. -/
def accumulate? : Code → Option DTypes
  | .accumulate v => some v
  | _ => none

/-- Whether a code asks every choice to take a shortcut or to fuse products: it does not admit a
choice that does not. -/
def requires : Code → Bool
  | .fma admits | .shortcut _ admits => !admits false
  | _ => false

end Code

/-- How messages write a rounding direction. -/
def directionText : RoundingMode → String
  | .nearest => "nearest_even"
  | .nearestAway => "nearest_away"
  | .towardZero => "toward_zero"
  | .up => "up"
  | .down => "down"
  | .away => "away"
  | .stochastic => "stochastic"

/-- The tests of the order settings of `won` that read the order site `name`. -/
def orderTests (won : Won) (name : String) : List (ReduceOrder → Bool) :=
  won.flatMap fun x => if readsSite x.1 name then x.2.filterMap (·.code.orderTest?) else []

/-- The lists of the order settings of `won` that read the order site `name`. -/
def orderLists (won : Won) (name : String) : List (List ReduceOrder) :=
  won.flatMap fun x => if readsSite x.1 name then x.2.filterMap (·.code.orderList?) else []

/-- The tests of the schedule settings of `won` that read the schedule site `name`. -/
def scheduleTests (won : Won) (name : String) : List (Softmax.Schedule → Bool) :=
  won.flatMap fun x => if readsSite x.1 name then x.2.filterMap (·.code.scheduleTest?) else []

/-- The lists of the schedule settings of `won` that read the schedule site `name`. -/
def scheduleLists (won : Won) (name : String) : List (List Softmax.Schedule) :=
  won.flatMap fun x => if readsSite x.1 name then x.2.filterMap (·.code.scheduleList?) else []

/-- The orders an entry lists at the order site `name` with the own order `own`: none where no
order setting reads it, and otherwise those of the first list (the own order where none lists
finitely many) that every order setting reading it admits. -/
def siteOrders (won : Won) (name : String) (own : ReduceOrder) :
    Option (String × List ReduceOrder) :=
  if (orderTests won name).isEmpty then none
  else some (name, ((orderLists won name).headD [own]).filter fun r =>
    (orderTests won name).all (· r))

/-- The schedules an entry lists at the schedule site `name`, beside its own: none where no
schedule setting reads it, and otherwise those of the first list that every schedule setting
reading it admits. -/
def siteSchedules (won : Won) (name : String) : Option (String × List Softmax.Schedule) :=
  if (scheduleTests won name).isEmpty then none
  else some (name, ((scheduleLists won name).headD []).filter fun σ =>
    (scheduleTests won name).all (· σ))

/-- Whether `won` leaves `ulps` unset at some site, where the default applies. -/
def ulpsUnset (won : Won) : Bool :=
  won.any fun x => !x.2.any (·.key == `ulps)

/-- The steps of an entry: the least of the bounds of the steps settings of `won`, and of `dflt`
where `ulps` is unset at some site; `0` where none bounds them. -/
def stepsBound (won : Won) (dflt : Nat) : Nat :=
  ((won.flatMap fun x => x.2.filterMap (·.code.bound?)) ++
    (if ulpsUnset won then [dflt] else [])).min?.getD 0

/-- Whether the settings of `won` let a step fuse products: no `fma` setting forbids it, as
TorchLean allows by default. -/
def fusesProducts (won : Won) : Bool :=
  won.all fun x => x.2.all fun d => d.code.fmaTest?.all (· true)

/-- **The entry of a step whose operator is `op`**, from the settings `won` that win at its sites
and the op table's default `dflt` of its steps: fused products where no `fma` setting forbids them,
partial sums in the result's format. -/
def entryOf {ins outs : List Port} (won : Won) (op : Op ins outs) (dflt : Nat) : Choices.Entry where
  rule := .anyStart
  orders := op.orders.filterMap fun q => siteOrders won q.1 q.2
  schedules := op.schedules.filterMap fun q => siteSchedules won q.1
  steps := stepsBound won dflt
  fma := fusesProducts won

/-- A choice an entry admits where it admits any: the first listed order at each listed order
site, every schedule its own, and the entry's steps. -/
def entryWitness (E : Choices.Entry) : Op.Choice where
  orders := E.orders.filterMap fun q => q.2.head?.map (q.1, ·)
  steps := E.steps

/-- Whether every rounding setting of `won` admits the direction `direction`. -/
def roundingOk (won : Won) (direction : RoundingMode) : Bool :=
  won.all fun x => x.2.all fun d => d.code.roundingTest?.all (· direction)

/-- **The checks of a step's entry**: no two order or schedule sites of one name, every schedule
setting admits the own schedule of each site it reads, every rounding setting admits the
direction `direction` the step rounds in, no setting requires a shortcut or fused products, which
no entry asks of every choice, and the entry admits its witness choice. -/
def entryOk {ins outs : List Port} (won : Won) (d : DType) (op : Op ins outs)
    (direction : RoundingMode) (E : Choices.Entry) : Bool :=
  decide (op.orders.map (·.1)).Nodup && decide (op.schedules.map (·.1)).Nodup &&
    op.schedules.all (fun q => (scheduleTests won q.1).all (· q.2)) &&
    roundingOk won direction && (won.all fun x => x.2.all fun d => !d.code.requires) &&
    E.admits d op (entryWitness E)

/-- Why a step's settings fail `roundingOk`: the first rounding setting that excludes the
direction. -/
def roundingError (won : Won) (direction : RoundingMode) (step : String) : String :=
  match (won.flatMap (·.2)).find? fun d => !(d.code.roundingTest?.all (· direction)) with
  | some d => s!"{d.line}: at {step}, which rounds {directionText direction}"
  | none => s!"{step}: a rounding setting excludes the direction it rounds in"

/-- **The `dtype` settings at a step**: every `dtype` setting of `won` passes `dtypeTest` at the
ports its site reads, at the step's element types. -/
def dtypeOk (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) : Bool :=
  won.all fun x => x.2.all fun d => d.code.dtypes?.all fun v =>
    dtypeTest v (stepPorts p i x.1) (p.program.scalar i.val)

/-- **The `accumulate` settings at a step**: every `accumulate` setting of `won` names the format
of the step's own element type (`accumulateOwnTest`), the one its partial sums are kept in. -/
def accumulateOk (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) : Bool :=
  won.all fun x => x.2.all fun d => d.code.accumulate?.all fun v =>
    accumulateOwnTest v (p.program.scalar i.val)

/-- Whether step `i` is a pullback, which runs the reverse-mode rule of its operator as declared. -/
def isPullback (p : TypedProgram) (i : Fin p.program.nodes.size) : Bool :=
  p.program.nodes[i].step matches .pullback ..

/-- **The order settings at a pullback**: a pullback adds its sums in left folds, whatever the order
of its operator, so every order setting that reads one of the operator's sites admits the left
fold there. Every other step passes. -/
def pullbackOk (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) {ins outs : List Port}
    (op : Op ins outs) : Bool :=
  !isPullback p i || op.orders.all fun q => (orderTests won q.1).all (· .leftFold)

/-- Why a step's settings fail `pullbackOk`: the first order setting that excludes the left fold. -/
def pullbackError (won : Won) (step : String) : String :=
  match (won.flatMap (·.2)).find? fun d => !(d.code.orderTest?.all (· .leftFold)) with
  | some d => s!"{d.line}: at {step}, a pullback, which runs as declared, its sums left folds"
  | none => s!"{step}: an order setting excludes the left folds of a pullback"

/-- Why a step's settings fail `accumulateOk`: the first `accumulate` setting whose test fails,
with the element type of the step's partial sums. -/
def accumulateError (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) (step : String) :
    String :=
  let own := ((p.program.scalar i.val).map dtypeText).getD "no scalar"
  match (won.flatMap fun x => x.2.filter fun d => !(d.code.accumulate?.all fun v =>
      accumulateOwnTest v (p.program.scalar i.val))).head? with
  | some d => s!"{d.line}: at {step}, which keeps its partial sums in {own}"
  | none => s!"{step}: an accumulate setting does not name {own}, the format of its partial sums"

/-- Why a step's settings fail `dtypeOk`: the first `dtype` setting whose test fails, with the
element type the step stores its values in. -/
def dtypeError (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) (step : String) :
    String :=
  let stored := ((p.program.scalar i.val).map dtypeText).getD "no scalar"
  match (won.flatMap fun x => x.2.filter fun d => !(d.code.dtypes?.all fun v =>
      dtypeTest v (stepPorts p i x.1) (p.program.scalar i.val))).head? with
  | some d => s!"{d.line}: at {step}, which stores its values in {stored}"
  | none => s!"{step}: a dtype setting fails at its values, stored in {stored}"

/-- Why a step's entry fails `entryOk`, as a message naming the step and the line. -/
def entryError {ins outs : List Port} (won : Won) (d : DType) (op : Op ins outs)
    (direction : RoundingMode) (E : Choices.Entry) (step : String) : String :=
  if !(decide (op.orders.map (·.1)).Nodup) then s!"{step}: two order sites of one name"
  else if !(decide (op.schedules.map (·.1)).Nodup) then s!"{step}: two schedule sites of one name"
  else match op.schedules.find? fun q => !(scheduleTests won q.1).all (· q.2) with
  | some q => s!"{step}: the settings exclude the schedule {repr q.2} the site `{q.1}` runs; the \
      choices list schedules beside a site's own"
  | none =>
    if !roundingOk won direction then roundingError won direction step
    else if let some r := (won.flatMap (·.2)).find? (·.code.requires) then
      s!"{r.line}: at {step}; a run is checked at the choices it records, and no choice is \
        required to take a shortcut or fuse products"
    else if !E.admits d op (entryWitness E) then
      s!"{step}: no choice meets the settings that win there"
    else s!"{step}: the entry is not accepted"

/-! ## Resolution -/

/-- The roles of a step's values that the structure of a program gives. A constant's role
(`params`, `buffers`, `constants`) is the frontend's (`IR.Names.Role`). -/
inductive ValueRole where
  /-- The program's inputs. -/
  | inputs
  /-- The values the program returns. -/
  | outputs
  /-- Every other value an operator computes. -/
  | activations
  /-- The cotangents a pullback computes. -/
  | grads
  deriving DecidableEq, Repr, Inhabited

/-- The role's word, the name of its constructor. -/
def ValueRole.word (r : ValueRole) : String := (ctor_name% ValueRole) r

/-- The role of the outputs of an operator at position `i` of a graph with outputs `outputs`:
`outputs` where the graph returns one of them, `activations` otherwise. -/
def opRole (outputs : Array Ref) (i : Nat) : ValueRole :=
  if outputs.any (·.node == i) then .outputs else .activations

/-- The role of the values of step `i`: the one its names list, and otherwise the one the structure
of the program gives; an unlisted constant is one of the `constants`. -/
def TypedProgram.role (p : TypedProgram) (i : Fin p.program.nodes.size) : String :=
  match (p.names.get i).role?, p.program.nodes[i].step with
  | some r, _ => r.name
  | none, .node (.input ..) => ValueRole.inputs.word
  | none, .node (.const _) => Names.Role.constants.name
  | none, .pullback .. => ValueRole.grads.word
  | none, _ => (opRole p.program.outputs i).word

/-- The op of step `i` as messages name it: an operator's name (`Op.specName`), of a graph node or
of a pullback, `cast` for a conversion, and a call's name; none for an input or a constant. -/
def TypedProgram.opName? (p : TypedProgram) (i : Fin p.program.nodes.size) : Option String :=
  match p.program.nodes[i].step with
  | .node (.op ⟨_, _, op⟩ _) | .pullback ⟨_, _, op⟩ .. => some op.specName
  | .cast .. => some "cast"
  | .call name .. => some name.toString
  | _ => none

/-- **How messages name step `i`**: its layer path where it has one, and otherwise its op, or the
role of its values, with the `let` or the call it was computed in. -/
def TypedProgram.place (p : TypedProgram) (i : Fin p.program.nodes.size) : String :=
  let e := p.names.get i
  let what := match p.opName? i with
    | some op => s!"a node of `{op}`"
    | none => s!"a node of role `{p.role i}`"
  match e.paths, e.lets, e.calls with
  | path :: _, _, _ => s!"node {".".intercalate path}"
  | [], x :: _, _ => s!"{what} in `{x}`"
  | [], [], f :: _ => s!"{what} in a call to `{f}`"
  | [], [], [] => what

/-- The default of the steps at step `i`: the op table's entry at its operator and precision. -/
def stepDefault (p : TypedProgram) (i : Fin p.program.nodes.size) : Nat :=
  match programOp? p i with
  | some ⟨_, _, op⟩ => ulpsDefault op (stepPrecision p i)
  | none => 0

/-- How messages name step `i`: its id, and its place where it has a layer path or an op. -/
def stepText (p : TypedProgram) (i : Fin p.program.nodes.size) : String :=
  if (p.names.get i).paths.isEmpty && (p.opName? i).isNone then s!"step {i.val}"
  else s!"step {i.val} ({p.place i})"

/-- Whether step `i` is a conversion, which rounds in its declared direction. -/
def isCast (p : TypedProgram) (i : Fin p.program.nodes.size) : Bool :=
  p.program.nodes[i].step matches .cast ..

/-- The entry of step `i` where its settings are `won?`: at a step with an operator, `entryOf` after
its checks (`entryOk`), those of its `dtype` and `accumulate` settings (`dtypeOk`, `accumulateOk`)
and those of a pullback (`pullbackOk`), and `none` at any other step,
whose run reads no choice: a conversion, whose recorded format no `dtype` setting overrides, after
the check of its `rounding` settings, and a step that stores a value it does not compute (an input,
a constant, a call) after the check of its `dtype` settings. -/
def nodeEntry (won? : Except String Won) (p : TypedProgram) (i : Fin p.program.nodes.size) :
    Except String (Option Choices.Entry) := do
  let won ← won?
  let step := stepText p i
  let direction := stepRounding p i
  let d := (p.program.scalar i.val).getD (.binary .binary32)
  match programOp? p i with
  | some ⟨_, _, op⟩ =>
      let E := entryOf won op (stepDefault p i)
      if entryOk won d op direction E && dtypeOk won p i && accumulateOk won p i &&
          pullbackOk won p i op then
        pure (some E)
      else if !entryOk won d op direction E then throw (entryError won d op direction E step)
      else if !dtypeOk won p i then throw (dtypeError won p i step)
      else if !accumulateOk won p i then throw (accumulateError won p i step)
      else throw (pullbackError won step)
  | none =>
      if isCast p i then
        if roundingOk won direction then pure none else throw (roundingError won direction step)
      else if dtypeOk won p i then pure none
      else throw (dtypeError won p i step)

/-- **The choices the settings resolve on `p`**: an entry per step, from its settings
(`nodeEntry`). -/
def choicesOf (S : Settings) (p : TypedProgram) : Except String IR.Choices := do
  let W := S.won p
  let entries ← (List.finRange p.program.nodes.size).mapM fun (i : Fin _) =>
    nodeEntry (wonAt W i) p i
  pure { entries := entries.toArray }

/-! ## Soundness -/

section Sound

variable {ins outs : List Port} {won : Won} {op : Op ins outs} {dflt : Nat}

/-- What an entry admits of a choice: its listed orders, its schedules and its steps. -/
theorem admits_parts {E : Choices.Entry} {d : DType} {c : Op.Choice}
    (h : E.admits d op c = true) :
    E.orders.all (fun site => ((op.withChoice c).orders.lookup site.1).all site.2.contains) =
        true ∧
      ((op.withChoice c).schedules.zip op.schedules).all
        (fun q => q.1.2 == q.2.2 || ((E.schedules.lookup q.1.1).getD []).contains q.1.2) = true ∧
      c.steps ≤ E.steps := by
  simp only [Choices.Entry.admits, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.2, h.1.1.1.2, h.2⟩

/-- **An entry of the resolution keeps every partial sum in the result's format**, and fuses
products only where no `fma` setting forbids it. -/
theorem accumulate_of_admits {d : DType} {c : Op.Choice}
    (h : (entryOf won op dflt).admits d op c = true) :
    c.accumulate = [] ∧ (c.fma = true → fusesProducts won = true) := by
  unfold Choices.Entry.admits at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨-, -⟩, -⟩, hfma⟩, hacc⟩, -⟩ := h
  refine ⟨?_, fun hc => by simpa [hc, entryOf] using hfma⟩
  cases hc : c.accumulate with
  | nil => rfl
  | cons G rest => simp [hc, entryOf, Choices.Accumulate.admits] at hacc

/-- The pairs of a list mapped by `f` with the list itself include each element with its image. -/
theorem mem_zip_map_self {α β : Type} {f : α → β} {l : List α} {x : α} (hx : x ∈ l) :
    (f x, x) ∈ (l.map f).zip l := by
  induction l with
  | nil => cases hx
  | cons y l ih =>
    rcases List.mem_cons.1 hx with rfl | hx
    · simp
    · simp [ih hx]

/-- A map of a list into its own names, or none, keeps no name twice where the list does not. -/
theorem nodup_filterMap_fst {α β : Type} {l : List (String × α)}
    {g : String × α → Option (String × β)} (hg : ∀ q x, g q = some x → x.1 = q.1)
    (h : (l.map (·.1)).Nodup) : ((l.filterMap g).map (·.1)).Nodup := by
  induction l with
  | nil => simp
  | cons q l ih =>
    rw [List.map_cons, List.nodup_cons] at h
    rw [List.filterMap_cons]
    cases hq : g q with
    | none => exact ih h.2
    | some x =>
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih h.2⟩
      rw [hg q x hq]
      intro hm
      obtain ⟨y, hy, hy1⟩ := List.mem_map.1 hm
      obtain ⟨z, hz, hzy⟩ := List.mem_filterMap.1 hy
      exact h.1 (List.mem_map.2 ⟨z, hz, (hg z y hzy).symm.trans hy1⟩)

/-- **At each order site of an admitted choice, its order is one that every order setting reading
the site admits.** -/
theorem orderTests_of_admits (hnd : (op.orders.map (·.1)).Nodup) {d : DType} {c : Op.Choice}
    (h : (entryOf won op dflt).admits d op c = true) {s : String × ReduceOrder}
    (hs : s ∈ (op.withChoice c).orders) : ∀ t ∈ orderTests won s.1, t s.2 = true := by
  obtain ⟨hord, -, -⟩ := admits_parts h
  rw [orders_withChoice, List.mem_map] at hs
  obtain ⟨q, hq, rfl⟩ := hs
  intro t ht
  have hne : (orderTests won q.1).isEmpty = false := by
    cases hl : orderTests won q.1 with
    | nil => simp [hl] at ht
    | cons _ _ => rfl
  have hmem : (q.1, ((orderLists won q.1).headD [q.2]).filter fun r =>
      (orderTests won q.1).all (· r)) ∈ (entryOf won op dflt).orders := by
    simp only [entryOf, List.mem_filterMap]
    exact ⟨q, hq, by simp [siteOrders, hne]⟩
  have hl := List.all_eq_true.1 hord _ hmem
  have hnd' : ((op.withChoice c).orders.map (·.1)).Nodup := by
    rw [orders_withChoice]
    simpa [List.map_map, Function.comp_def] using hnd
  rw [lookup_eq_of_mem hnd' (by rw [orders_withChoice]; exact List.mem_map_of_mem hq)] at hl
  simp only [Option.all_some, List.contains_iff_mem, List.mem_filter, List.all_eq_true] at hl
  exact hl.2 t ht

/-- **At each schedule site of an admitted choice, its schedule is one that every schedule setting
reading the site admits**, where they all admit the site's own. -/
theorem scheduleTests_of_admits (hnd : (op.schedules.map (·.1)).Nodup)
    (hown : ∀ q ∈ op.schedules, (scheduleTests won q.1).all (· q.2) = true) {d : DType}
    {c : Op.Choice} (h : (entryOf won op dflt).admits d op c = true) {s : String × Softmax.Schedule}
    (hs : s ∈ (op.withChoice c).schedules) : ∀ t ∈ scheduleTests won s.1, t s.2 = true := by
  obtain ⟨-, hsch, -⟩ := admits_parts h
  rw [schedules_withChoice] at hsch hs
  obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hs
  have hpair := List.all_eq_true.1 hsch _ (mem_zip_map_self (f := fun q =>
    (q.1, (c.schedules.lookup q.1).getD q.2)) hq)
  simp only [Bool.or_eq_true, beq_iff_eq] at hpair
  intro t ht
  rcases hpair with heq | hlisted
  · rw [heq]
    exact List.all_eq_true.1 (hown q hq) t ht
  · have hne : (scheduleTests won q.1).isEmpty = false := by
      cases hl : scheduleTests won q.1 with
      | nil => simp [hl] at ht
      | cons _ _ => rfl
    let L := ((scheduleLists won q.1).headD []).filter fun σ => (scheduleTests won q.1).all (· σ)
    have hmem : (q.1, L) ∈ (entryOf won op dflt).schedules := by
      simp only [entryOf, List.mem_filterMap]
      exact ⟨q, hq, by simp [siteSchedules, hne, L]⟩
    have hnd' : ((entryOf won op dflt).schedules.map (·.1)).Nodup :=
      nodup_filterMap_fst (fun q x hx => by
        unfold siteSchedules at hx
        split at hx
        · cases hx
        · cases hx; rfl) hnd
    rw [lookup_eq_of_mem hnd' hmem] at hlisted
    simp only [Option.getD_some, List.contains_iff_mem, List.mem_filter, List.all_eq_true,
      L] at hlisted
    exact hlisted.2 t ht

/-- A number in a list is at least the list's least element. -/
theorem getD_min?_le {l : List Nat} {k : Nat} (hk : k ∈ l) : l.min?.getD 0 ≤ k := by
  cases h : l.min? with
  | none => simp_all
  | some a => exact (List.min?_eq_some_iff.1 h).2 k hk

/-- **The steps of an admitted choice are within every steps setting and, where `ulps` is unset
at some site, within the default.** -/
theorem steps_of_admits {d : DType} {c : Op.Choice}
    (h : (entryOf won op dflt).admits d op c = true) :
    (∀ x ∈ won, ∀ d ∈ x.2, ∀ k, d.code.bound? = some k → c.steps ≤ k) ∧
      (ulpsUnset won = true → c.steps ≤ dflt) := by
  obtain ⟨-, -, hsteps⟩ := admits_parts h
  refine ⟨fun x hx d hd k hk => hsteps.trans (getD_min?_le (List.mem_append_left _
      (List.mem_flatMap.2 ⟨x, hx, List.mem_filterMap.2 ⟨d, hd, hk⟩⟩))),
    fun hu => hsteps.trans (getD_min?_le (List.mem_append_right _ (by simp [hu])))⟩

/-- **Every setting of a checked entry admits every choice the entry admits**, at the site it
wins at. -/
theorem decided_admits {direction : RoundingMode} {d' : DType}
    (hok : entryOk won d' op direction (entryOf won op dflt) = true) {d : DType} {c : Op.Choice}
    (h : (entryOf won op dflt).admits d op c = true) (hsc : c.shortcuts = [])
    {x : Option Lean.Name × List Decided} (hx : x ∈ won) {d : Decided} (hd : d ∈ x.2) :
    d.code.admitsAt (some ⟨ins, outs, op⟩) direction x.1 c = true := by
  simp only [entryOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hok
  obtain ⟨⟨⟨⟨⟨hnd, hnds⟩, hown⟩, hround⟩, hreq⟩, -⟩ := hok
  have hr := hreq x hx d hd
  cases hcode : d.code with
  | free _ => rfl
  | orders admits listed _ =>
    simp only [Code.admitsAt, List.all_eq_true]
    intro s hs
    obtain ⟨hs, hr⟩ := mem_orderSites.1 hs
    refine orderTests_of_admits hnd h hs admits (List.mem_flatMap.2 ⟨x, hx, ?_⟩)
    simp only [hr, ↓reduceIte, List.mem_filterMap]
    exact ⟨d, hd, by simp [hcode, Code.orderTest?]⟩
  | schedules admits listed _ =>
    simp only [Code.admitsAt, List.all_eq_true]
    intro s hs
    obtain ⟨hs, hr⟩ := mem_scheduleSites.1 hs
    refine scheduleTests_of_admits hnds (fun q hq => List.all_eq_true.2 (hown q hq)) h hs admits
      (List.mem_flatMap.2 ⟨x, hx, ?_⟩)
    simp only [hr, ↓reduceIte, List.mem_filterMap]
    exact ⟨d, hd, by simp [hcode, Code.scheduleTest?]⟩
  | steps k =>
    simp only [Code.admitsAt, decide_eq_true_eq]
    exact (steps_of_admits h).1 x hx d hd k (by simp [hcode, Code.bound?])
  | rounding admits =>
    have := List.all_eq_true.1 (List.all_eq_true.1 hround x hx) d hd
    simpa [hcode, Code.roundingTest?, Code.admitsAt] using this
  | dtype _ => rfl
  | fma admits =>
    rw [hcode] at hr
    simp only [Code.requires, Bool.not_not] at hr
    show admits c.fma = true
    cases hc : c.fma
    · exact hr
    · have hf := (accumulate_of_admits h).2 hc
      simp only [fusesProducts, List.all_eq_true] at hf
      simpa [hcode, Code.fmaTest?] using hf x hx d hd
  | shortcut w admits =>
    rw [hcode] at hr
    simp only [Code.requires, Bool.not_not] at hr
    simp only [Code.admitsAt, hsc, List.not_mem_nil, decide_false]
    exact hr
  | accumulate _ => rfl

end Sound

/-! ## The resolution is sound -/

section Resolution

variable {S : Settings} {p : TypedProgram}

/-- **The resolution is sound at a step with an operator**: every choice its entry admits that
takes no shortcut (`Op.Choice.shortcuts`, which no entry reads) is one its settings admit, and some
such choice has the entry's steps. -/
theorem nodeEntry_sound {won? : Except String Won} {i : Fin p.program.nodes.size}
    {E : Choices.Entry} {o : Operator} (ho : programOp? p i = some o)
    (h : nodeEntry won? p i = .ok (some E)) :
    ∃ won, won? = .ok won ∧
      (∀ d c, E.admits d o.2.2 c = true → c.shortcuts = [] →
        won.Admits p i c ∧ c.accumulate = []) ∧
      ∃ c, won.Admits p i c ∧ E.steps ≤ c.steps := by
  obtain ⟨ins, outs, op⟩ := o
  unfold nodeEntry at h
  obtain ⟨won, hwon, h⟩ := Except.bind_eq_ok_iff.1 h
  refine ⟨won, hwon, ?_⟩
  simp only [ho] at h
  split at h
  · rename_i hok
    simp only [Bool.and_eq_true] at hok
    obtain ⟨⟨⟨hok, hdt⟩, hacc⟩, -⟩ := hok
    simp only [pure, Except.pure, Except.ok.injEq, Option.some.injEq] at h
    subst h
    have key : ∀ d c, (entryOf won op (stepDefault p i)).admits d op c = true →
        c.shortcuts = [] → won.Admits p i c := by
      intro d c hc hsc x hx
      refine ⟨fun dd hdd => ?_, fun dflt hd hk => ?_⟩
      · cases hcode : dd.code with
        | dtype v =>
          have hv := List.all_eq_true.1 (List.all_eq_true.1 hdt x hx) dd hdd
          rw [hcode] at hv
          exact dtypeTest_sound (by simpa only [Code.dtypes?, Option.all_some] using hv)
        | accumulate v =>
          simp only [accumulateOk, List.all_eq_true] at hacc
          have hv := hacc x hx dd hdd
          rw [hcode] at hv
          simp only [Code.accumulate?, Option.all_some] at hv
          show accumulateIn (p.program.scalar i.val) (stepBinary p i.val) v c
          exact accumulateIn_of_test (accumulate_of_admits hc).1 hv
        | _ =>
          have hda := decided_admits hok hc hsc hx hdd
          rw [hcode, ← ho] at hda
          exact hda
      · simp only [programDefaults, List.mem_cons, List.mem_map] at hd
        rcases hd with rfl | rfl | ⟨w, -, rfl⟩
        · show atProgramOp p i fun op => c.steps ≤ ulpsDefault op (stepPrecision p i)
          rw [atProgramOp_iff, ho]
          intro o' ho'
          cases ho'
          have hdflt : stepDefault p i = ulpsDefault op (stepPrecision p i) := by
            simp [stepDefault, ho]
          rw [← hdflt]
          apply (steps_of_admits hc).2
          simp only [ulpsUnset, List.any_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq]
          exact ⟨x, hx, fun dd hdd hkey => hk (List.mem_map.2 ⟨dd, hdd, hkey⟩)⟩
        · show accumulateAny (stepBinary p i) c
          simp [accumulateAny, (accumulate_of_admits hc).1]
        · show w ∉ c.shortcuts
          simp [hsc]
    refine ⟨fun d c hc hsc => ⟨key d c hc hsc, (accumulate_of_admits hc).1⟩,
      entryWitness (entryOf won op (stepDefault p i)),
      key ((p.program.scalar i.val).getD (.binary .binary32)) _ ?_ rfl, le_refl _⟩
    simp only [entryOk, Bool.and_eq_true] at hok
    exact hok.2
  · repeat (first | cases h | split at h)

/-- **What the settings say of the values a program stores without computing them**: at every step
that has no operator and is no conversion (an input, a constant, a call), each `dtype` setting
admits the element type the step stores its values in. A run reads no choice at such a step, so this
is a condition of its own beside `programAllowed`. A conversion keeps the format it records. -/
def KeepsFormats (S : Settings) (p : TypedProgram) : Prop :=
  ∀ i : Fin p.program.nodes.size, programOp? p i = none → isCast p i = false →
    ∃ won, wonAt (S.won p) i = .ok won ∧ ∀ x ∈ won, ∀ d ∈ x.2, ∀ v, d.code = .dtype v →
      dtypeIn v (stepPorts p i x.1) (p.program.scalar i.val)

/-- The entries of the resolution are `nodeEntry` at each step. -/
theorem nodeEntry_ok_of_choicesOf {A : IR.Choices} (h : choicesOf S p = .ok A)
    (i : Fin p.program.nodes.size) :
    nodeEntry (wonAt (S.won p) i) p i = .ok (A.entries[i.val]?.join) := by
  unfold choicesOf at h
  obtain ⟨entries, hen, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [pure, Except.pure, Except.ok.injEq] at h
  subst h
  have hf := List.mapM_eq_ok_iff_forall₂.1 hen
  have hlen : i.val < entries.length := by
    rw [← hf.length_eq, List.length_finRange]; exact i.isLt
  have hrel := (List.forall₂_iff_get.1 hf).2 i.val (by simp) hlen
  simp only [List.get_eq_getElem, List.getElem_finRange] at hrel
  simpa [hlen] using hrel

/-- **A program whose choices resolve stores its values as the settings say** (`KeepsFormats`). -/
theorem keepsFormats_of_choicesOf {A : IR.Choices} (h : choicesOf S p = .ok A) :
    KeepsFormats S p := by
  intro i ho hcast
  have hE := nodeEntry_ok_of_choicesOf h i
  unfold nodeEntry at hE
  obtain ⟨won, hwon, hE⟩ := Except.bind_eq_ok_iff.1 hE
  refine ⟨won, hwon, fun x hx d hd v hv => ?_⟩
  simp only [ho, hcast, Bool.false_eq_true, ↓reduceIte] at hE
  split at hE
  · rename_i hdt
    have ht := List.all_eq_true.1 (List.all_eq_true.1 hdt x hx) d hd
    rw [hv] at ht
    exact dtypeTest_sound (by simpa only [Code.dtypes?, Option.all_some] using ht)
  · cases hE

/-- At a step with an operator, the resolution's entry is the step's entry of the resolved
choices. -/
theorem nodeEntry_of_choicesOf {A : IR.Choices} (h : choicesOf S p = .ok A)
    {i : Fin p.program.nodes.size} {o : Operator} (ho : programOp? p i = some o) :
    nodeEntry (wonAt (S.won p) i) p i = .ok (some (A.entry i)) := by
  have he := nodeEntry_ok_of_choicesOf h i
  have hsome : ∃ E, A.entries[i.val]?.join = some E := by
    obtain ⟨ins, outs, op⟩ := o
    unfold nodeEntry at he
    obtain ⟨won, -, he⟩ := Except.bind_eq_ok_iff.1 he
    simp only [ho] at he
    split at he
    · simp only [pure, Except.pure, Except.ok.injEq] at he
      exact ⟨_, he.symm⟩
    · repeat (first | cases he | split at he)
  obtain ⟨E, hE⟩ := hsome
  rw [he, hE, IR.Choices.entry, hE]
  rfl

/-- **Under the resolved choices, a step allows at its operator only what it allows at some choice
the settings admit there**: the choice it ran at, with the words its entry gives. -/
theorem among_of_choicesOf {A : IR.Choices} (h : choicesOf S p = .ok A) {j : Nat}
    (hj : j < p.program.nodes.size) {o : Operator}
    (ho : o ∈ p.program.nodes[j].step.operator?) :
    (Witness.semantics A j).AmongAt programSemantics (S.Admits p ⟨j, hj⟩) o := by
  have ho' : programOp? p ⟨j, hj⟩ = some o := ho
  obtain ⟨won, hwon, hadm, c₀, hc₀, hsteps⟩ := nodeEntry_sound ho' (nodeEntry_of_choicesOf h ho')
  refine ⟨fun d ctx xs ys vs hs hn => ?_, fun vs ws hn => ⟨c₀, ⟨won, hwon, hc₀⟩, hn.mono hsteps⟩⟩
  obtain ⟨c, hc, hrun⟩ := hs
  -- the run reads no shortcut and no number of words: it is the run at `c` with no shortcut and
  -- the entry's words, or its dot reading where `c` fuses products, with partial sums in the
  -- result's format, so whatever the accumulators
  let c' : Op.Choice := { c with shortcuts := [], steps := (A.entry j).steps }
  have hc' : (A.entry j).admits d o.2.2 c' = true := by
    have hc : (A.entry j).admits d o.2.2 c = true := hc
    simp only [IR.Choices.Entry.admits, Bool.and_eq_true, decide_eq_true_eq] at hc ⊢
    exact ⟨hc.1, le_refl _⟩
  obtain ⟨hw, hacc⟩ := hadm d c' hc' rfl
  exact ⟨c', ⟨won, hwon, hw⟩,
    @atChoice_of_base _ (IR.Program.Machine.reference.storage d) ctx
      (IR.Program.Machine.reference.capabilities d) (readingAt d) _ c' rfl hacc _ _ o.2.2 xs ys
      hrun,
    hn⟩

/-- **The resolution is sound**: under the choices the settings resolve on `p`, every trace of the
program is one it runs with each step at one choice, which the settings admit at a step with an
operator. -/
theorem traces_of_choicesOf {A : IR.Choices} (h : choicesOf S p = .ok A)
    {args : Array (IR.Program.Value IR.Program.Machine.reference)}
    {values : Array (List (IR.Program.Value IR.Program.Machine.reference))}
    (ht : p.program.traces (Witness.semantics A) p.payload args values) :
    ∃ c : Nat → Op.Choice, (∀ i, atProgramOp p i fun _ => S.Admits p i (c i)) ∧
      p.program.traces (fun i => programSemantics (c i)) p.payload args values :=
  let ⟨c, hc, ht⟩ := IR.Program.traces_among (T := fun _ => programSemantics)
    (Q := fun i c => ∀ hi : i < p.program.nodes.size, S.Admits p ⟨i, hi⟩ c)
    (fun _ hj _ ho => (among_of_choicesOf h hj ho).imp fun _ hc _ => hc) ht
  ⟨c, fun i => atProgramOp_iff.2 fun o ho => hc i i.isLt o ho i.isLt, ht⟩

/-- **Outputs certified under the resolved choices are those of a run the settings allow**: the
outputs, matched value by value under the NaN policy, of a trace whose every step ran at a choice
the settings admit there. -/
theorem allowed_of_certified {A : IR.Choices} (h : choicesOf S p = .ok A) {bitwise : Bool}
    (args : p.Inputs) {outs : List (IR.Program.Value IR.Program.Machine.reference)}
    (hc : Witness.Certified A p.program p.payload bitwise args.1 outs) :
    ∃ t outs', programAllowed p (S.Admits p) args t ∧
      p.program.outputs.toList.mapM (·.read t) = .ok outs' ∧
      List.Forall₂ (Capture.Match bitwise) outs' outs := by
  obtain ⟨outs', ⟨values, ht, hout⟩, hm⟩ := hc
  exact ⟨values, outs', ⟨traces_of_choicesOf h ht, by simp [hout, Except.isOk, Except.toBool]⟩,
    hout, hm⟩

end Resolution

/-- **The choices the settings resolve on `p`, for every frontend**: `choicesOf` where the settings
have no errors on `p`, and the errors otherwise. A run, a check, an export and the Python package
all resolve settings with it, so none accepts settings that another refuses. -/
def resolve (S : Settings) (p : TypedProgram) : Except String IR.Choices :=
  let errors := S.errors p
  if errors.isEmpty then choicesOf S p
  else throw ("the settings have errors on the run's program:\n" ++ "\n".intercalate errors)

/-- What `resolve` gives, `choicesOf` gives. -/
theorem choicesOf_of_resolve {S : Settings} {p : TypedProgram} {A : IR.Choices}
    (h : resolve S p = .ok A) : choicesOf S p = .ok A := by
  unfold resolve at h
  dsimp only at h
  split at h
  · exact h
  · cases h

end TorchLean.IR
