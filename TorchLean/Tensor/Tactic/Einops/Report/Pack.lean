/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Tactic.Einops.Report.Decode
public import TorchLean.Tensor.Tactic.Einops.Report.Decode

/-!
# Pack reports

The `einops?` report for a concrete `pack` or `unpack` certificate: the segment metadata, the
discharged obligations, the stages of the program on the operator table (reshapes and one
`Tensor.cat` for `pack`, a `Tensor.slice` and a reshape for each component of `unpack`) and the
correctness theorem. Unpack returns a component-indexed function, which slices a component when it
is evaluated.
-/

public meta section

namespace TorchLean.Einops.Report

open Lean Lean.Elab Tactic Meta

/-- Decode concrete pack or unpack metadata into its segment-level report. -/
def concretePack (operation : String)
    (checked scalarType : Expr) :
    MetaM (Option String) := do
  let inputShapesExpression ←
    mkAppM ``Pack.inputShapes #[checked]
  let leadingShapeExpression ←
    mkAppM ``Pack.leadingShape #[checked]
  let trailingShapeExpression ←
    mkAppM ``Pack.trailingShape #[checked]
  let metadataExpression ←
    mkAppM ``Pack.starShapes #[checked]
  let segmentLengthsExpression ←
    mkAppM ``Pack.segmentLengths #[checked]
  let outputShapeExpression ←
    mkAppM ``Pack.packedShape #[checked]
  let some inputShapes ←
      decodeExprList inputShapesExpression decodeNatList
    | return none
  let some leadingShape ← decodeNatList leadingShapeExpression
    | return none
  let some trailingShape ← decodeNatList trailingShapeExpression
    | return none
  let some metadata ← decodeExprList metadataExpression decodeNatList
    | return none
  let some segmentLengths ← decodeNatList segmentLengthsExpression
    | return none
  let some outputShape ← decodeNatList outputShapeExpression
    | return none
  let scalarTypeDescription ← formatType scalarType
  let componentTypes ←
    inputShapes.mapM fun shape => concreteTensorType scalarType shape
  let packedType ← concreteTensorType scalarType outputShape
  let componentTypeEntries :=
    componentTypes.mapIdx fun index type => (s!"Component {index}", type)
  let typeEntries :=
    if operation = "pack" then
      [("Scalar type", scalarTypeDescription)] ++
        componentTypeEntries ++
        [("Packed output tensor", packedType)]
    else
      [("Scalar type", scalarTypeDescription),
       ("Packed input tensor", packedType)] ++
        componentTypeEntries
  let componentDetails :=
    (inputShapes.zip (metadata.zip segmentLengths)).mapIdx
      fun index (shape, starShape, segmentLength) =>
        s!"Component {index}: {shape} = \
          {leadingShape} ++ {starShape} ++ \
          {trailingShape}; packed segment length \
          {segmentLength}."
  let mut segmentStart := 0
  let mut partitionDetails : List String := []
  for (segmentLength, component) in segmentLengths.zipIdx do
    let segmentEnd := segmentStart + segmentLength
    partitionDetails := partitionDetails.concat <|
      s!"Component {component}: packed-axis interval \
        [{segmentStart}, {segmentEnd})."
    segmentStart := segmentEnd
  let decompositionDetails :=
    if componentDetails.isEmpty then
      ["Component decomposition: the checked family is empty."]
    else
      componentDetails
  let obligations :=
    [s!"Grammar: exactly one `*` separates {leadingShape.length} fixed \
        leading axes from {trailingShape.length} fixed trailing axes.",
     s!"Fixed ranks: leading shape {leadingShape} has rank \
        {leadingShape.length}; trailing shape {trailingShape} \
        has rank {trailingShape.length}.",
     s!"Component count: {inputShapes.length} component shapes, metadata \
        entries, and segment lengths agree."] ++
      decompositionDetails ++
      partitionDetails ++
    [s!"Packed-axis partition: segment lengths \
        {segmentLengths} sum exactly to {segmentLengths.sum}.",
     s!"Output derivation: prefix ++ packed axis ++ suffix gives \
        {outputShape}."]
  let stages :=
    if operation = "pack" then
      [s!"Tensor.reshape: each component's star shape in {metadata} to one axis of its \
          segment length in {segmentLengths}, between the fixed prefix {leadingShape} and \
          suffix {trailingShape}.",
       s!"Tensor.cat: the components along the packed axis, producing {outputShape}."]
    else
      [s!"Tensor.slice: segment k of the packed axis of {outputShape}, starting at the sum of \
          the earlier segment lengths in {segmentLengths}.",
       s!"Tensor.reshape: each segment to its component shape in {inputShapes}."]
  let (correctnessTheorem, denotation) :=
    if operation = "pack" then
      (Report.relativeName LoweringEntry.pack.correctness,
        Report.relativeName LoweringEntry.pack.denotation)
    else
      (Report.relativeName LoweringEntry.unpack.correctness,
        Report.relativeName LoweringEntry.unpack.denotation)
  let shapeLine :=
    if operation = "pack" then
      s!"  Component shapes: {inputShapes}"
    else
      s!"  Packed shape: {outputShape}"
  let resultLine :=
    if operation = "pack" then
      s!"  Packed shape: {outputShape}"
    else
      s!"  Component shapes: {inputShapes}"
  return some <| String.intercalate "\n" <|
    [operation] ++
      typeCheckSection typeEntries ++
      [shapeLine, resultLine,
       s!"  Fixed prefix / suffix: {leadingShape} / \
          {trailingShape}",
       s!"  Star metadata: {metadata}",
       s!"  Segment lengths: {segmentLengths}"] ++
      formatSection "Discharged obligations" obligations ++
      stageSection stages ++
      correctnessSection correctnessTheorem denotation

end TorchLean.Einops.Report
