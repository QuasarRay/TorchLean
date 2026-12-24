import TorchLeanTest.CUDA.Parity
import TorchLean.NN.IR.Table

/-!
Print, as JSON, which routes run each constructor of the op table, in how many of its forms and on
what evidence. `scripts/figures.py --import-ops` saves the output in the data file of the plots.

  scripts/lake.sh env lean --run scripts/docs/op_coverage.lean

The forms of a constructor are the operators that the parity test of the CUDA routes decodes for
it: a sample, and the sample with each of its attribute forms. Those with a rule at no scalar
format (`Op.rule?`) don't count. A route is a list of the backend's implementation tables
(`Backend.Registry.maintained`), and it runs a form with the first capsule they offer, as the
planner does. The evidence is that of the capsule's claim about the values.
-/

open TorchLean Backend Lean
open FloatLib.Floats.Native (Half BFloat16)

/-- The routes, each with its tables in the planner's order. -/
def routes : List (String × List Implementation) :=
  [("lean", [Host.implementation, Reference.implementation]),
   ("libtorch.cuda", [LibTorch.implementation .cuda]),
   ("libtorch.libtorch", [LibTorch.implementation .libTorch]),
   ("generated.cuda", [LibTorch.generatedImplementation .cuda]),
   ("generated.libtorch", [LibTorch.generatedImplementation .libTorch])]

/-- The kind of evidence for a claim: its constructor. -/
def evidenceWord : Contract.Evidence → String
  | .sharedDefinition _ => "sharedDefinition"
  | .runtimeGuard _ => "runtimeGuard"
  | .testSuite _ => "testSuite"
  | .trustedBoundary _ => "trustedBoundary"
  | .notApplicable => "notApplicable"

/-- Whether an operator has a rule at the scalars with the capabilities `caps`
(`Op.isSome_rule?_iff`). -/
def hasRule {α : Type} (caps : Op.Capabilities α) {ins outs : List Port} (op : Op ins outs) :
    Bool :=
  op.isRuleAdmissible && decide (op.need.Available caps)

/-- Whether an operator has a rule at a native format or at a binary format of FloatLib. -/
def computes {ins outs : List Port} (op : Op ins outs) : Bool :=
  hasRule (inferInstance : Op.Capabilities Float) op ||
  hasRule (inferInstance : Op.Capabilities Float32) op ||
  hasRule (inferInstance : Op.Capabilities Half) op ||
  hasRule (inferInstance : Op.Capabilities BFloat16) op ||
  hasRule (IR.Reference.capabilities (.binary .binary32)) op

/-- The forms of the constructor `tag`. -/
def formsOf (tag : String) : List (Σ ins outs, Op ins outs) :=
  (TorchLeanTest.CUDA.Parity.generated.toList.filter (·.record.tag == tag)).filterMap fun c => do
    let op ← Op.decode c.record
    guard (computes op.2.2)
    return op

/-- The row of the constructor `r`. -/
def row (r : Op.Columns.Row) : Json :=
  let forms := formsOf r.tag
  let run := routes.filterMap fun (name, tables) =>
    let found := forms.filterMap fun ⟨_, _, op⟩ => tables.findSome? (·.capsule? op)
    if found.isEmpty then none else
      some (name, Json.mkObj [("forms", found.length),
        ("evidence", toJson (found.map (evidenceWord ·.valueContract.evidence)).eraseDups)])
  Json.mkObj [("tag", r.tag), ("kind", r.kindWords.headD ""), ("forms", forms.length),
    ("routes", Json.mkObj run)]

def main : IO Unit :=
  IO.println (Json.mkObj [("kinds", toJson (Op.Kind.all.map (·.word))),
    ("rows", Json.arr (Op.Columns.rows.map row).toArray)]).compress
