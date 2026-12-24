/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Tactic.Einops.Report.Decode
public import TorchLean.Tensor.Tactic.Einops.Report.Decode

/-!
# Einsum reports

The `einops?` report for a concrete `einsum` certificate: the checked axes and lengths, the
obligations the certificate discharges, and the stages of the einsum on the operator table.
-/

public meta section

namespace TorchLean.Einops.Report

open Lean Lean.Elab Tactic Meta

/--
Decode a concrete einsum certificate into its axis analysis, its obligations and the stages of its
program on the operator table, whose correctness theorem is `correctnessTheorem`.
-/
def concreteEinsum
    (checked scalarType : Expr) (correctnessTheorem denotation : String) :
    MetaM (Option String) := do
  let checked ← whnfAll checked
  let some checkedFields :=
      constructorFields? checked ``Einsum.mk 10
    | return none
  let pattern := checkedFields[0]!
  let inputShapesExpression := checkedFields[1]!
  let axisLength := checkedFields[2]!
  let inputAxesExpression ←
    mkAppM ``EinsumPattern.inputAxes #[pattern, inputShapesExpression]
  let outputAxesExpression ←
    mkAppM ``EinsumPattern.outputAxes #[pattern, inputShapesExpression]
  let globalAxesExpression ←
    mkAppM ``EinsumPattern.globalAxes #[pattern, inputShapesExpression]
  let outputShapeExpression ←
    mkAppM ``Einsum.outputShape #[checked]
  let some inputShapes ←
      decodeExprList inputShapesExpression decodeNatList
    | return none
  let some inputAxes ←
      decodeExprList inputAxesExpression fun axes =>
        decodeExprList axes decodeEinsumAxis
    | return none
  let some outputAxes ←
      decodeExprList outputAxesExpression decodeEinsumAxis
    | return none
  let some globalAxes ←
      decodeExprList globalAxesExpression decodeEinsumAxis
    | return none
  let some outputShape ← decodeNatList outputShapeExpression
    | return none
  let scalarTypeDescription ← formatType scalarType
  let operandTypes ←
    inputShapes.mapM fun shape => concreteTensorType scalarType shape
  let outputType ← concreteTensorType scalarType outputShape
  let typeEntries :=
    [("Scalar type", scalarTypeDescription)] ++
      (operandTypes.mapIdx fun index type => (s!"Operand {index}", type)) ++
      [("Output tensor", outputType)]
  let mut lengths : List (Expr × Nat) := []
  for axis in globalAxes do
    let some length ← decodeNatLiteral (mkApp axisLength axis.1)
      | return none
    lengths := lengths.concat (axis.1, length)
  let some globalShape := axisShape? globalAxes lengths
    | return none
  let contractedAxes := axesNotIn globalAxes outputAxes
  let some contractedShape := axisShape? contractedAxes lengths
    | return none
  let operandLines :=
    (inputShapes.zip inputAxes).mapIdx fun index (shape, axes) =>
      s!"  Operand {index}: shape {shape}, axes {formatAxes axes}"
  let lengthDescriptions :=
    globalAxes.map fun axis =>
      s!"{axis.2} = {(lengths.lookup axis.1).getD 0}"
  let diagonalDescriptions :=
    inputAxes.zipIdx.filterMap fun (axes, index) =>
      let repeated := repeatedAxes axes
      if repeated.isEmpty then
        none
      else
        some s!"operand {index} on {formatAxes repeated}"
  let broadcastDetails :=
    (inputShapes.zip inputAxes).zipIdx.filterMap fun ((shape, axes), index) =>
      let broadcasts := broadcastDescriptions shape axes lengths
      if broadcasts.isEmpty then
        none
      else
        some s!"operand {index}: {String.intercalate ", " broadcasts}"
  let diagonalSummary :=
    if diagonalDescriptions.isEmpty then
      "none"
    else
      String.intercalate "; " diagonalDescriptions
  let broadcastSummary :=
    if broadcastDetails.isEmpty then
      "none"
    else
      String.intercalate "; " broadcastDetails
  let ellipsisAxes :=
    globalAxes.filter fun axis =>
      axis.1.isAppOfArity ``AxisLabel.ellipsis 2
  let ellipsisSummary :=
    if ellipsisAxes.isEmpty then
      "none"
    else
      formatAxes ellipsisAxes
  let rankObligations :=
    (inputShapes.zip inputAxes).mapIdx fun index (shape, axes) =>
      s!"Operand {index}: physical rank {shape.length} equals \
        its {axes.length} expanded logical labels."
  let obligations :=
    ["Grammar: every operand and the output use supported singleton logical \
        axes, with at most one ellipsis per expression.",
     s!"Operand count: {inputShapes.length} tensor operands match \
        {inputAxes.length} checked input expressions."] ++
      rankObligations ++
    [s!"Expanded ellipsis axes: {ellipsisSummary}.",
     s!"Repeated-label dimensions: {diagonalSummary}; every repeated \
        occurrence within an operand has the same physical length.",
     s!"Broadcast compatibility: {broadcastSummary}; every physical \
        dimension is either 1 or its resolved global logical length.",
     "Global lengths: every non-singleton logical length is witnessed by an \
        operand dimension.",
     "Output axes: labels are duplicate-free and every output label is \
        supplied by an input operand.",
     s!"Output derivation: {formatAxes outputAxes} has exact physical shape \
        {outputShape}."]
  let repeatedOperands :=
    inputAxes.zipIdx.filterMap fun (axes, index) =>
      if (repeatedAxes axes).isEmpty then none else some index
  let operandStage :=
    if repeatedOperands.isEmpty then
      "Read each operand at its own labels in the order of the global labels: Tensor.broadcast \
        of its axes of extent one and Tensor.permute, each left out when it moves nothing."
    else
      s!"Read each operand at its own labels in the order of the global labels: Tensor.gather \
        of the diagonal of operands {repeatedOperands}, and for the others Tensor.broadcast of \
        their axes of extent one and Tensor.permute, each left out when it moves nothing."
  let stages :=
    if contractedAxes.isEmpty then
      [operandStage,
       "Tensor.broadcast and the elementwise product Op.mul: the operands multiplied in source \
          order from one.",
       s!"Tensor.permute: into the output order {formatAxes outputAxes}."]
    else
      [operandStage,
       "Tensor.broadcast and the elementwise product Op.mul: the operands before the last \
          multiplied in source order from one.",
       s!"Tensor.contract: that product with the last operand over {formatAxes contractedAxes} \
          of shape {contractedShape}, in the left fold.",
       s!"Tensor.permute: into the output order {formatAxes outputAxes}."]
  return some <| String.intercalate "\n" <|
    ["einsum"] ++
      typeCheckSection typeEntries ++
      operandLines ++
    [s!"  Output: shape {outputShape}, axes {formatAxes outputAxes}",
     s!"  Contracted axes: {formatAxes contractedAxes}, shape {contractedShape}",
     s!"  Global logical axes: {formatAxes globalAxes}, shape {globalShape}",
     s!"  Inferred lengths: {String.intercalate ", " lengthDescriptions}",
     s!"  Repeated-label diagonals: {diagonalSummary}",
     s!"  Singleton broadcasts: {broadcastSummary}"] ++
      formatSection "Discharged obligations" obligations ++
      stageSection stages ++
      correctnessSection correctnessTheorem denotation

end TorchLean.Einops.Report
