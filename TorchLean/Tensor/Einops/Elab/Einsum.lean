/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Einops.Elab.Einsum.Symbolic
-- The terms the elaborator builds run this program, also when `#eval` evaluates them.
public meta import TorchLean.Tensor.Einops.Ops.Einsum
public import TorchLean.Tensor.Einops.Elab.Einsum.Symbolic
public import TorchLean.Tensor.Einops.Elab.Syntax
public import TorchLean.Tensor.Einops.Ops.Einsum

/-!
# Elaboration of einsum

`einsum` contracts any positive number of operands, and their shapes may differ. Concrete shapes go
through the executable checker, whose result is rebuilt over the operands' dimension expressions
with decided invariants. Symbolic shapes keep their original `Nat` expressions while the elaborator
proves the repeated-label, broadcasting, source-occurrence and output-shape invariants
(`checkedEinsumExpr`).

The checked plan runs as the einsum on the operator table, `OpTable.Einsum.einsum` in the left fold,
which `OpTable.Einsum.einsum_eq_denoteEinsum` proves equal to `Semantics.denoteEinsum`. The table
lives at scalars in `Type`; at a scalar in a higher universe the einsum is `Semantics.denoteEinsum`
itself.
-/

public meta section

namespace TorchLean.Einops.Elab

open TorchLean.Tensor
open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

/--
Elaborate positive-arity einsum syntax to the einsum on the operator table of its checked plan.
Concrete checks give source diagnostics, and both routes keep the operands' dimension expressions.
-/
@[term_elab TorchLean.Einops.einsumStx]
def elabEinsum : TermElab := fun stx expectedType? => withRef stx do
  let `(einsum $tensorSyntax:term,* $sourceSyntax:str) := stx
    | throwUnsupportedSyntax
  withCommonScalarFamily "einsum" "operand" tensorSyntax.getElems fun
      inputTensors inputShapes scalarType storage => do
    synthesizeSyntheticMVarsNoPostponing
    let scalarLevel ← instantiateLevelMVars (← getDecLevel scalarType)
    let source := sourceSyntax.getString
    let parsedPattern ←
      match EinsumPattern.parse source with
      | .error diagnostic =>
          throwPatternDiagnostic "einsum" "pattern" source
            diagnostic.message diagnostic.span
      | .ok parsedPattern => pure parsedPattern
    let checkedValue? ←
      match ← concreteShapes? inputShapes with
      | some concreteInputShapes =>
          match EinsumPattern.check parsedPattern concreteInputShapes with
          | .error diagnostic =>
              throwPatternDiagnostic "einsum" "shape" source
                diagnostic.message diagnostic.span
          | .ok checked => pure (some checked)
      | none => pure none
    let (checked, _, compactOutputShape, outputShapeAgreement) ←
      checkedEinsumExpr source parsedPattern inputShapes expectedType? checkedValue?
    let checked ← sealPlan checked
    let compactResultType ←
      if scalarLevel == .zero then
        publicTensorType scalarType compactOutputShape storage
      else
        pure <| mkAppN (mkConst ``Tensor [scalarLevel]) #[
          scalarType, compactOutputShape, storage]
    if let some expectedType := expectedType? then
      unless ←
          withTransparency .reducible <|
            isDefEq compactResultType expectedType do
        throwError
          "einsum result has type {compactResultType}, but the expected type is\
            {indentExpr expectedType}"
    let shapes ← inputShapes.mapM fun dimensions => shapeExpr dimensions
    let inputs ← buildTensorFamily scalarType storage shapes inputTensors
    let result ←
      if scalarLevel == .zero then
        mkAppM ``OpTable.Einsum.einsum #[checked, inputs, mkConst ``ReduceOrder.leftFold]
      else
        mkAppM ``Semantics.denoteEinsum #[checked, inputs]
    let result ← mkAppM ``TorchLean.Tensor.castShape #[result, outputShapeAgreement]
    synthesizeSyntheticMVarsNoPostponing
    let result ← instantiateMVars result
    if result.hasMVar then
      throwError "internal error: generated einsum term contains unresolved metavariables"
    exposePublicTensorType result compactOutputShape expectedType?

end TorchLean.Einops.Elab
