/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run
public meta import TorchLean.Verify.Run
public meta import TorchLean.Verify.Run.Registry
public meta import TorchLean.Tensor.Trust
public meta import Lean.Meta.Eval
public meta import Lean.Util.CollectAxioms

/-!
# `#explain p under S on B`

`#explain p under S on B` prints the plan a run of the program `p` under the settings `S` on the
backend `B` would run, without running it: for every step the kernel that runs it, how the kernel is
backed (proved, proved for its Lean model with the model's agreement checked, or checked on each
run), the choice it runs at where the kernel fixes one, the choice the backend's entry is called at
where it is neither the operator's own nor the one the kernel runs at, the settings in force there
with their lines and the kernels registered for its op with `@[kernel op]`, each proved or checked;
then the settings of the backend the run sets, each with its value, and the trusted items its
kernels rest on. Where the backend cannot honor `S`, it prints the refusals, each naming the step,
its lines and why no kernel honors them. It reads the backend's plan (`Runs.plan`), the same one
`run` resolves before running. On `lean` the registered kernels are as the reference runtime reads
them, at every operator step, one that runs as declared included: one whose operator the runtime
runs no kernel at (`runsKernels`) or whose choice is not witnessable serves no step, and it lists
the registrations it does not read, each with why.

It evaluates the settings, the program and the plan as compiled code, so the modules that define
them must be the current one or be imported with `meta import`. A term that uses an axiom beyond
`propext`, `Classical.choice` and `Quot.sound` is refused, as `#eval` refuses `sorry`.
-/

public meta section

namespace TorchLean.IR

open Lean Elab Command Meta Term

/-- How a choice is printed: each order site it sets in its order, each schedule site in its
schedule, the first entry of a site's name being the one it runs (`Op.withChoice`), how many words
its outputs may lie from the computed ones, whether it fuses products and the formats of its
partial sums; `the operator's own choice` for the empty choice. -/
def choiceText (c : Op.Choice) : String :=
  let first {β : Type} (l : List (String × β)) : List (String × β) :=
    l.foldl (fun acc q => if acc.any (·.1 == q.1) then acc else acc ++ [q]) []
  let orders := (first c.orders).map fun q =>
    s!"`{q.1}` in the {Backend.ReductionPolicy.orderLabel q.2} order"
  let schedules := (first c.schedules).map fun q => s!"`{q.1}` by {repr q.2}"
  let parts := orders ++ schedules ++ (if c.steps == 0 then [] else [s!"within {c.steps} words"]) ++
    (if c.fma then ["products fused"] else []) ++
    (if c.accumulate.isEmpty then []
      else [s!"partial sums in \
        {", ".intercalate (c.accumulate.map fun G => dtypeText (.binary G))}"])
  if parts.isEmpty then "the operator's own choice" else "the choice " ++ ", ".intercalate parts

/-- How a registered kernel is backed, `checked` or `proved`, and how the backend reads it where it
reads it otherwise than it is listed (`reading`): serving no step there, or not read, with why. -/
def kernelText (k : Kernel) (reading : Reading) : String :=
  let listed := if k.checked then "checked" else "proved"
  match reading with
  | .asListed => s!"`{k.decl}` ({listed})"
  | .unserved why => s!"`{k.decl}` ({listed}; it serves no step here, {why})"
  | .unread why => s!"`{k.decl}` (not read here: {why})"

/-- The kernels registered with `@[kernel op]` for the op or the op kind of a step, as a line of
the plan's text, empty where there are none, each as the backend reads it (`readings`). -/
def registeredText (op : Lean.Name × Lean.Name) (readings : Array (Lean.Name × Reading)) :
    MetaM String := do
  -- an op and its kind may share a word, so a kernel registered for it is listed once
  let ks := ((← kernelsFor op.1).toList ++ (← kernelsFor op.2).toList).eraseDups
  if ks.isEmpty then return ""
  return "\n    registered: " ++ ", ".intercalate (ks.map fun k =>
    kernelText k (((readings.find? (·.1 == k.decl)).map (·.2)).getD .asListed))

/-- The text of a plan, as `#explain` prints it, the registered kernels as the backend reads them
(`readings`). -/
def planText (name : String) (plan : Plan) (readings : Array (Lean.Name × Reading) := #[]) :
    MetaM String := do
  let steps ← plan.steps.toList.mapM fun s => do match s.kernel? with
    | some k =>
      return s!"{s.place}: {k}, {s.evidence}" ++
        (s.choice?.map (s!", at {choiceText ·}")).getD "" ++
        (if s.launch.orders.isEmpty || s.choice?.any (·.orders == s.launch.orders) then ""
          else s!", the backend's entry called at {choiceText s.launch}") ++
        (if s.lines.isEmpty then "" else s!"\n    {"\n    ".intercalate s.lines}") ++
        (← registeredText s.op readings)
    | none => return s!"{s.place}: runs as declared" ++ (← registeredText s.op readings)
  let switches := plan.settings.map fun (n, v) => s!"{n} = {v}"
  return s!"{name} on {plan.backend}:\n  " ++ "\n  ".intercalate steps ++
    s!"\nsets: {if switches.isEmpty then "nothing" else ", ".intercalate switches}" ++
    (if plan.trusted.isEmpty then "" else s!"\ntrusts: {"; ".intercalate plan.trusted}") ++
    (if plan.checked then "\nchecked after the run against the settings" else "")

/-- `#explain p under S on B`: the plan of a run of `p` under the settings `S` on the backend `B`,
or the refusals. -/
syntax (name := explainUnderCmd) "#explain " term:max &" under " term:max &" on " ident : command

/-- The compiled code of `evalClosed`: Lean's evaluator. -/
unsafe def evalClosedUnsafe (α : Type) (type e : Expr) : MetaM α := evalExpr α type e

/-- The value of the closed term `e` of type `type`, as Lean's evaluator computes it, at the type
`α` that `type` is the expression of. -/
@[implemented_by evalClosedUnsafe, trusted evaluator]
opaque evalClosed (α : Type) (type e : Expr) : MetaM α

/-- Evaluate the closed term `e` of type `type`, the settings and program of a command, as compiled
code, refused where it uses an axiom beyond `propext`, `Classical.choice` and `Quot.sound`: a
placeholder proof could crash the evaluator. -/
def evalPlan (α : Type) (type e : Expr) : MetaM α := do
  let e ← instantiateMVars e
  if e.hasFVar || e.hasMVar then
    throwError "the settings and the program must be closed, but they give{indentExpr e}"
  let used ← e.getUsedConstants.foldlM (fun acc c => return acc ++ (← collectAxioms c)) #[]
  if let some a := used.find? (!Axioms.standard.contains ·) then
    throwError "the settings and the program use the axiom `{a}`"
  evalClosed α type e

/-- The `#explain … under … on …` command. -/
@[command_elab explainUnderCmd] def elabExplainUnder : CommandElab := fun stx => liftTermElabM do
  let p ← elabTerm stx[1] none
  let P ← whnfR (← inferType p)
  let (σ, runs) ← backendOf P ⟨stx[5]⟩
  let S ← elabTermEnsuringType stx[3] σ
  synthesizeSyntheticMVarsNoPostponing
  let S ← instantiateMVars S
  let p ← instantiateMVars p
  let backend := stx[5].getId
  let planType ← mkAppM ``Except #[← mkAppM ``List #[mkConst ``String], mkConst ``Plan]
  let (kernels, readings) ← readRegisteredKernels
  let plan ← evalPlan (Except (List String) Plan) planType
    (← mkAppOptM ``Runs.plan #[P, σ, toExpr backend, runs, S, p,
      ← mkAppM ``RunOptions.mk #[toExpr false, kernels]])
  let name := s!"`{← ppExpr p}` under `{← ppExpr S}`"
  -- the reference runtime's reading of the registrations, and those it does not read, with why
  let readings := if backend == `lean then readings else #[]
  let unread := readings.toList.filterMap fun
    | (n, .unread why) => some s!"`{n}`, {why}"
    | _ => none
  let unreadText := if unread.isEmpty then "" else "\nnot read by lean: " ++ "; ".intercalate unread
  match plan with
  | .ok plan => logInfo ((← planText name plan readings) ++ unreadText)
  | .error refusals =>
    logInfo (s!"{name} on {backend}: refused before running:\n  " ++ "\n  ".intercalate refusals ++
      unreadText)

end TorchLean.IR
