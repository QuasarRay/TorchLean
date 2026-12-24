/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Tactic.Einops.Report.Decode
public import TorchLean.Tensor.Tactic.Einops.Report.Decode

/-!
# Transform reports

The `einops?` report for a concrete `rearrange`, `expand` or `reduce` certificate: the checked axes
and lengths, the obligations the certificate discharges, and the stages of the program on the
operator table that the plan runs.
-/

public meta section

namespace TorchLean.Einops.Report

open Lean Lean.Elab Tactic Meta

/-- The program that a checked transformation runs. -/
inductive TransformProgram where
  /-- `OpTable.rearrange`. -/
  | rearrange
  /-- `OpTable.expand`. -/
  | expand
  /-- `OpTable.reduce` with the `ReduceOp` named `op`. -/
  | reduce (op : String)
  /-- `OpTable.mean`. -/
  | mean
  /-- `OpTable.reduceFold`, a fold from a seed with a finalizer. -/
  | fold
  /-- `OpTable.reduceNonemptyFold`, a fold from the first entry of each fiber. -/
  | nonemptyFold
  /-- `OpTable.reduceWith`, a multiset aggregate. -/
  | aggregate

/--
Decode a concrete rearrange, expand, or reduce certificate into its normalized axes, discharged
obligations and the stages of its program `program`.
-/
def concreteTransform (operation : String) (program : TransformProgram)
    (checked inputScalarType outputScalarType : Expr)
    (supplementaryTypeEntries : List (String × String))
    (correctnessTheorem denotation : String)
    (nonemptyReduction := false) :
    MetaM (Option String) := do
  let checked ← whnfR checked
  let some checkedFields :=
      constructorFields? checked ``Transform.mk 4
    | return none
  let some planFields :=
      constructorFields? checkedFields[1]! ``TransformPlan.mk 3
    | return none
  let some normalizationFields :=
      constructorFields? planFields[0]! ``CheckedNormalization.mk 2
    | return none
  let some normalizedFields :=
      constructorFields? normalizationFields[0]!
        ``NormalForm.mk 7
    | return none
  let some inputShape ← decodeNatList normalizedFields[2]!
    | return none
  let some outputShape ← decodeNatList planFields[2]!
    | return none
  let inputScalarTypeDescription ← formatType inputScalarType
  let outputScalarTypeDescription ← formatType outputScalarType
  let inputTensorType ← concreteTensorType inputScalarType inputShape
  let outputTensorType ← concreteTensorType outputScalarType outputShape
  let scalarTypeEntries :=
    if operation = "rearrange" ∨ operation = "expand" then
      [("Scalar type", inputScalarTypeDescription)]
    else
      [("Input scalar type", inputScalarTypeDescription),
       ("Output scalar type", outputScalarTypeDescription)]
  let typeEntries :=
    scalarTypeEntries ++ supplementaryTypeEntries ++
      [("Input tensor", inputTensorType),
       ("Output tensor", outputTensorType)]
  let some ellipsisRank ← decodeNatLiteral normalizedFields[3]!
    | return none
  let some inputGroups ←
      decodeExprList normalizedFields[5]! fun group =>
        decodeExprList group decodeTransformAxis
    | return none
  let some outputGroups ←
      decodeExprList normalizedFields[6]! fun group =>
        decodeExprList group decodeTransformAxis
    | return none
  let inputAxes := inputGroups.flatten
  let outputAxes := outputGroups.flatten
  let allAxes := uniqueAxes (inputAxes ++ outputAxes)
  let mut lengths : List (Expr × Nat) := []
  for axis in allAxes do
    let some length ←
        decodeNatLiteral (mkApp planFields[1]! axis.1)
      | return none
    lengths := lengths.concat (axis.1, length)
  let some elementaryInputShape := axisShape? inputAxes lengths
    | return none
  let some elementaryOutputShape := axisShape? outputAxes lengths
    | return none
  let reducedAxes := axesNotIn inputAxes outputAxes
  let reducedShape := (axisShape? reducedAxes lengths).getD []
  let lengthDescriptions :=
    allAxes.map fun axis =>
      let length := (lengths.lookup axis.1).getD 0
      s!"{axis.2} = {length}"
  let literalAxes :=
    allAxes.filterMap fun axis =>
      if axis.1.isAppOfArity ``AxisLabel.anonymous 2 then
        some axis.2
      else
        none
  let literalSummary :=
    if literalAxes.isEmpty then
      "none"
    else
      String.intercalate ", " literalAxes
  let axisRelation :=
    if operation = "rearrange" then
      "Axis relation: input and output contain exactly the same elementary axes."
    else if operation = "expand" then
      "Axis relation: every input axis is preserved; only output axes may be introduced."
    else
      "Axis relation: every retained output axis comes from the input."
  let mut obligations :=
    ["Grammar: both sides have at most one ellipsis, every output ellipsis \
        is sourced by the input, and grouping is normalized.",
     s!"Rank: {inputShape.length} input dimensions reconstruct \
        {inputGroups.length} normalized groups; the ellipsis expands to \
        {ellipsisRank} axes.",
     s!"Anonymous literal axes: {literalSummary}; every literal length agrees \
        with its inferred logical length.",
     s!"Input reconstruction: grouped elementary lengths give exactly \
        {inputShape}.",
     s!"Output derivation: grouped elementary lengths give exactly \
        {outputShape} at rank {outputShape.length}.",
     axisRelation]
  if nonemptyReduction then
    obligations := obligations ++
      [s!"Nonempty reduction: fiber shape {reducedShape} has \
          certified positive size {reducedShape.prod}."]
  let reshapeIn :=
    s!"Tensor.reshape: physical input {inputShape} to elementary {elementaryInputShape} on \
      {formatAxes inputAxes}."
  let reshapeOut :=
    s!"Tensor.reshape: elementary {elementaryOutputShape} to physical output {outputShape}."
  let permuteKept :=
    s!"Tensor.permute: kept axes into the output order {formatAxes outputAxes}, left out when \
      the orders agree."
  let stages :=
    match program with
    | .rearrange =>
        [reshapeIn,
         s!"Tensor.permute: {formatAxes inputAxes} to {formatAxes outputAxes}, left out when \
            the orders agree.",
         reshapeOut]
    | .expand =>
        let introducedAxes := axesNotIn outputAxes inputAxes
        [reshapeIn,
         "Tensor.permute: the input axes into their order in the output, left out when it \
            agrees.",
         s!"Tensor.broadcast: to the elementary output axes {formatAxes outputAxes}, repeating \
            along {formatAxes introducedAxes}.",
         reshapeOut]
    | .reduce op =>
        [reshapeIn,
         s!"Tensor.reduce {op}: over the removed axes {formatAxes reducedAxes} of shape \
            {reducedShape}, in row-major order.",
         permuteKept, reshapeOut]
    | .mean =>
        [reshapeIn,
         s!"Tensor.mean: over the removed axes {formatAxes reducedAxes} of shape \
            {reducedShape}, dividing once by {reducedShape.prod}.",
         permuteKept, reshapeOut]
    | .fold =>
        [reshapeIn,
         s!"Fold the {reducedShape.prod} entries of each fiber over {formatAxes reducedAxes} \
            in row-major order from the seed, then apply the finalizer to the result and the \
            fiber size."]
    | .nonemptyFold =>
        [reshapeIn,
         s!"Fold the {reducedShape.prod} entries of each fiber over {formatAxes reducedAxes} \
            in row-major order from its first entry."]
    | .aggregate =>
        [reshapeIn,
         s!"Apply the aggregate to the multiset of the {reducedShape.prod} entries of each \
            fiber over {formatAxes reducedAxes}."]
  return some <| String.intercalate "\n" <|
    [operation] ++
      typeCheckSection typeEntries ++
    [s!"  Physical shape: {inputShape} -> {outputShape}",
     s!"  Normalized axes: {formatAxisGroups inputGroups} -> {formatAxisGroups outputGroups}",
     s!"  Inferred lengths: {String.intercalate ", " lengthDescriptions}"] ++
      formatSection "Discharged obligations" obligations ++
      stageSection stages ++
      correctnessSection correctnessTheorem denotation

end TorchLean.Einops.Report
