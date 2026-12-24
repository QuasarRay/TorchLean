/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Tactic.Einops.Report.Decode
public import TorchLean.Tensor.Tactic.Einops.Report.Decode

/-!
# Symbolic reports

Reports for checked plans whose dimensions are symbolic in the local context. Shapes, axes and
lengths stay symbolic in the report, and no concrete value is invented for them.
-/

public meta section

namespace TorchLean.Einops.Report

open Lean Lean.Elab Tactic Meta

/--
Assemble the report of a checked plan with symbolic local dimensions from the sections the caller
supplies: its types, the obligations its certificate discharges, the stages of its program and the
theorem that proves the program equal to `denotation` for every valid checked plan.
-/
def symbolic (operation : String)
    (typeEntries : List (String × String))
    (obligations stages : List String)
    (correctnessTheorem denotation : String) : String :=
  String.intercalate "\n" <|
    [s!"{operation} (symbolic checked plan)"] ++
      typeCheckSection typeEntries ++
      ["  Concrete shapes, axes, and lengths remain symbolic in the local \
          checked certificate."] ++
      formatSection "Discharged obligations" obligations ++
      stageSection stages ++
      correctnessSection correctnessTheorem denotation

end TorchLean.Einops.Report
