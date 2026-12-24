/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Witness.Check
public import TorchLean.Verify.Capture.Settings
public import TorchLean.NN.IR.Names

/-!
# What a capture records about its run

`Capture.runRecord text` reads a capture document into what it records about the run that wrote it,
and nothing else (`Capture.RunRecord`):

* what wrote the document and where the run was: its frontend, its reference platform and its
  `jaxlib` version;
* the settings the run recorded under the frameworks' names (`Capture.Settings`);
* for each step of the program (`Capture.StepRecord`): its names, the binary format its values are
  stored in, and the reduction order and the softmax schedule each of its sites ran. The orders are
  the ones the witness names: a site it names none for ran in the program's own order or in one
  nobody knows (`Witness.Step`), so the capture does not say which. A schedule the witness does not
  name is the program's own. A document without a witness records neither.

An artifact with control flow holds its steps in blocks, so it has no list of steps here
(`RunRecord.steps? = none`). No capture records an error bound or determinism, and none is read off
outputs. The format of partial sums is in the witness of a step that names one
(`Witness.Step.accumulate?`), and is not read here.
-/

@[expose] public section

namespace TorchLean.Capture

open Lean TorchLean.IR
open TorchLean.Tensor (ReduceOrder)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- What a capture records about one step of its program. -/
structure StepRecord where
  /-- The names of the step. -/
  names : Names.Entry
  /-- The step. -/
  step : Program.Step
  /-- The binary format the step's values are stored in; `none` for another scalar. -/
  format? : Option FloatFormat
  /-- The reduction order each order site of the step's operator ran, in the order of the sites, as
  the capture's witness names them; `none` where it does not name one for every site. -/
  orders? : Option (List ReduceOrder)
  /-- The schedule each softmax site of the step's operator ran, the operator's own where the
  witness names no other; `none` without a witness. -/
  schedules? : Option (List Softmax.Schedule)

/-- The operator of a step; `none` for an input, a constant, a conversion or a pullback. -/
def StepRecord.op? (s : StepRecord) : Option Operator :=
  match s.step with
  | .node (.op o _) => some o
  | _ => none

/-- What a capture records about its run. -/
structure RunRecord where
  /-- The frontend that wrote the document. -/
  frontend? : Option String
  /-- The platform the reference run was on. -/
  platform? : Option String
  /-- The version of `jaxlib`, where JAX wrote it. -/
  jaxlib? : Option String
  /-- The settings the run recorded. -/
  settings? : Option Settings
  /-- How many steps the document's witness lists; `none` where it has no witness. -/
  witnessed? : Option Nat
  /-- What it records of each step; `none` where the artifact has control flow. -/
  steps? : Option (List StepRecord)

/-- What a program with names and a witness of its run records of step `n` at position `i`. -/
def stepRecord (p : IR.Program) (names : Names) (witness : Option Witness.Run) (n : Program.Step)
    (i : Nat) : StepRecord :=
  let sites {β : Type} (own : Operator → List (String × β)) : List (String × β) := match n with
    | .node (.op o _) => own o
    | _ => []
  { names := names.get i, step := n
    format? := match p.scalar i with
      | some (.binary f) => some f
      | _ => none
    orders? := witness.bind fun w =>
      (sites fun ⟨_, _, op⟩ => op.orders).mapM fun q => (w.at i).orders.lookup q.1
    schedules? := witness.map fun w =>
      (sites fun ⟨_, _, op⟩ => op.schedules).map fun q =>
        ((w.at i).schedules.lookup q.1).getD q.2 }

/-- **What a capture document records about its run.** -/
def runRecord (text : String) : Except String RunRecord := do
  let document ← Json.parse text
  let some artifact := (document.getObjVal? "artifact").toOption
    | throw "the document has no artifact, so it is no TorchLean capture"
  let str (key : String) : Option String := match document.getObjVal? key with
    | .ok (.str s) => some s
    | _ => none
  let settings ← Settings.ofDocument document
  let device := (loadDevice document).toOption.getD .cpu
  let (flow, _) ← loadFlow document device
  let head : RunRecord :=
    { frontend? := str "frontend", platform? := str "reference_platform"
      jaxlib? := str "jaxlib_version", settings? := settings, witnessed? := none, steps? := none }
  let .block (p, _) := flow | pure head
  let names := ((Artifact.ofJson artifact).map (·.names)).toOption.getD {}
  let witness ← match document.getObjVal? "witness" with
    | .ok json => some <$> Witness.ofJson p json
    | .error _ => pure none
  pure { head with
    witnessed? := witness.map fun w => (w.toList.filterMap id).length
    steps? := some (p.nodes.toList.zipIdx.map fun (n, i) => stepRecord p names witness n.step i) }

end TorchLean.Capture
