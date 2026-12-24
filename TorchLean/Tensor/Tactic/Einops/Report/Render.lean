/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Tactic.Einops.Report.Einsum
public meta import TorchLean.Tensor.Tactic.Einops.Report.Pack
public meta import TorchLean.Tensor.Tactic.Einops.Report.ParseShape
public meta import TorchLean.Tensor.Tactic.Einops.Report.Symbolic
public meta import TorchLean.Tensor.Tactic.Einops.Report.Transform
public import TorchLean.Tensor.Tactic.Einops.Report.Einsum
public import TorchLean.Tensor.Tactic.Einops.Report.Pack
public import TorchLean.Tensor.Tactic.Einops.Report.ParseShape
public import TorchLean.Tensor.Tactic.Einops.Report.Symbolic
public import TorchLean.Tensor.Tactic.Einops.Report.Transform

/-!
# Report rendering

`renderApplication` sends each reflected application to its operation-specific report, with the
`Status` of its checks. When the dimensions are not concrete, the concrete decoder returns `none`
and a symbolic report takes its place. The reduction order of a table reduction, a mean or an einsum
is read in weak head normal form, so an order defined as the left fold has the left fold's report.
One in another order, and an application that no report covers, is `unsupported`: no correctness
theorem is claimed for it. One whose order does not reduce to a constructor, such as a variable, is
`unverified`.
-/

public meta section

namespace TorchLean.Einops

open Lean Lean.Elab Tactic Meta

namespace Report

/-- What the checks of a reported operation established. -/
inductive Status where
  /-- The checked plan, its program on the operator table and the correctness theorem of its
  arguments. -/
  | verified
  /-- The `parse_shape` grammar, rank, dimensions and returned metadata. -/
  | verifiedMetadata
  /-- The metadata checker returned an error. -/
  | rejected
  /-- An argument that the checks read does not reduce: the metadata checker's result, or a
  reduction order. -/
  | unverified
  /-- A recognized program whose arguments the report's correctness theorems do not cover, such
  as one in an order other than the left fold. -/
  | unsupported
  deriving BEq

/-- The label of a status. -/
def Status.label : Status → String
  | .verified | .verifiedMetadata => "Verified"
  | .rejected => "Rejected"
  | .unverified => "Unverified"
  | .unsupported => "Unsupported"

/-- One line saying what the checks of a status established. -/
def Status.summary : Status → String
  | .verified => "Verified: checked plan, its program on the operator table, and semantic \
      correctness."
  | .verifiedMetadata => "Verified: grammar, rank, dimensions, and returned metadata."
  | .rejected => "Rejected: the metadata checker returned an error."
  | .unverified =>
    "Unverified: an argument the checks read, the metadata checker's result or the reduction \
      order, does not reduce."
  | .unsupported =>
    "Unsupported: the report has no correctness theorem for these arguments, and nothing is \
      verified."

/-- The status of a program in the reduction order `order`: `none` in the left fold, which the
reports cover. -/
private def orderStatus? (order : Expr) (operation : String) :
    MetaM (Option (Status × String)) := do
  let order ← whnf order
  if order.isConstOf ``Tensor.ReduceOrder.leftFold then
    return none
  if ← isConstructorApp order then
    return some (.unsupported, s!"{operation} in an order other than the left fold")
  return some (.unverified, s!"{operation} in an order that does not reduce")

/-- The types of a rearrange or expand with symbolic dimensions. -/
private def movementTypes (scalarType : String) : List (String × String) :=
  [("Scalar type", scalarType),
   ("Input tensor", s!"checked.InputTensor {scalarType}"),
   ("Output tensor", s!"checked.OutputTensor {scalarType}")]

/-- The types of a reduction with symbolic dimensions, with the entries `extra` of its step or
aggregate. -/
private def reductionTypes (inputScalarType outputScalarType : String)
    (extra : List (String × String)) : List (String × String) :=
  [("Input scalar type", inputScalarType), ("Output scalar type", outputScalarType)] ++ extra ++
    [("Input tensor", s!"checked.InputTensor {inputScalarType}"),
     ("Output tensor", s!"checked.OutputTensor {outputScalarType}")]

/-- The obligations that a checked plan of a transformation discharges at symbolic dimensions. -/
private def transformObligations (axisRelation : String) (extra : List String := []) :
    List String :=
  ["Grammar, ellipsis expansion, literal-axis lengths, and grouped shape equations are \
      certified by the checked plan.",
   axisRelation] ++ extra

/-- The axis relation of a reduction. -/
private def reductionRelation : String :=
  "Axis relation: every retained output axis comes from the input."

/-- The obligation of a reduction without a seed. -/
private def nonemptyObligation : String :=
  "The reduction-fiber cardinality is certified positive, so its first row-major entry exists."

/-- Render a reduction of the plan `checked` that runs `program`, with its correctness theorem and
denotation. -/
private def renderReduction (operation : String) (program : TransformProgram)
    (checked inputScalar outputScalar : Expr) (extra : List (String × String))
    (correctness denotation : Name) (nonempty : Bool) (stages : List String) :
    MetaM (Status × String) := do
  let inputScalarType ← formatType inputScalar
  let outputScalarType ← formatType outputScalar
  return (.verified, (← concreteTransform operation program checked inputScalar outputScalar
      extra (relativeName correctness) (relativeName denotation) nonempty).getD <|
    symbolic operation (reductionTypes inputScalarType outputScalarType extra)
      (transformObligations reductionRelation (if nonempty then [nonemptyObligation] else []))
      stages (relativeName correctness) (relativeName denotation))

/--
Render the checked types, obligations, program stages and correctness theorem of a recognized
operation, with the status of its checks: `unsupported` for an application that no report covers.
-/
def renderApplication (expression : Expr) : MetaM (Status × String) := do
  let arguments := expression.getAppArgs
  let reshapeIn := "Tensor.reshape: the physical input to its elementary axes"
  let reshapeOut := "Tensor.reshape: the elementary output axes to the physical output"
  if LoweringEntry.rearrange.isApp expression then
    let scalarType ← formatType arguments[0]!
    let entry := LoweringEntry.rearrange
    return (.verified, (← concreteTransform "rearrange" .rearrange arguments[2]!
        arguments[0]! arguments[0]! [] (relativeName entry.correctness)
        (relativeName entry.denotation)).getD <|
      symbolic "rearrange" (movementTypes scalarType)
        (transformObligations
          "Axis relation: input and output contain exactly the same elementary axes.")
        [reshapeIn, "Tensor.permute: the elementary axes into the output order", reshapeOut]
        (relativeName entry.correctness) (relativeName entry.denotation))
  else if LoweringEntry.expand.isApp expression then
    let scalarType ← formatType arguments[0]!
    let entry := LoweringEntry.expand
    return (.verified, (← concreteTransform "expand" .expand arguments[2]!
        arguments[0]! arguments[0]! [] (relativeName entry.correctness)
        (relativeName entry.denotation)).getD <|
      symbolic "expand" (movementTypes scalarType)
        (transformObligations
          "Axis relation: every input elementary axis is preserved; only output axes may be \
            introduced."
          ["Every introduced axis has a certified symbolic length."])
        [reshapeIn, "Tensor.permute: the input axes into their order in the output",
         "Tensor.broadcast: to the elementary output axes", reshapeOut]
        (relativeName entry.correctness) (relativeName entry.denotation))
  else if LoweringEntry.reduce.isApp expression then
    if let some report ← orderStatus? arguments[7]! "reduce" then
      return report
    let op ← whnf arguments[2]!
    let opName := (op.constName?.map fun name => name.lastComponentAsString).getD "op"
    let seed ← withTransparency .all <| whnf <|
      mkApp3 (mkConst ``Tensor.ReduceOp.Scalar.seed) arguments[2]! arguments[0]! arguments[3]!
    let seeded := seed.isAppOfArity ``Option.some 2
    let (correctness, denotation) :=
      if seeded then
        (``OpTable.reduce_eq_denoteOrderedReduce, ``Semantics.denoteOrderedReduce)
      else
        (``OpTable.reduce_eq_denoteOrderedReduceNonempty,
          ``Semantics.denoteOrderedReduceNonempty)
    renderReduction s!"reduce {opName}" (.reduce opName) arguments[4]! arguments[0]!
      arguments[0]! [] correctness denotation (!seeded)
      [reshapeIn, s!"Tensor.reduce {opName}: over the removed axes in row-major order",
       "Tensor.permute: the kept axes into the output order", reshapeOut]
  else if LoweringEntry.mean.isApp expression then
    if let some report ← orderStatus? arguments[5]! "mean" then
      return report
    let entry := LoweringEntry.mean
    renderReduction "reduce mean" .mean arguments[3]! arguments[0]! arguments[0]! []
      entry.correctness entry.denotation true
      [reshapeIn, "Tensor.mean: over the removed axes, dividing once by the fiber size",
       "Tensor.permute: the kept axes into the output order", reshapeOut]
  else if LoweringEntry.reduceFold.isApp expression then
    let entry := LoweringEntry.reduceFold
    renderReduction "reduce (fold)" .fold arguments[8]! arguments[0]! arguments[3]!
      [("Accumulator type", ← formatType arguments[2]!),
       ("Fold step", ← inferredType arguments[5]!),
       ("Seed", ← inferredType arguments[6]!),
       ("Finalizer", ← inferredType arguments[7]!)]
      entry.correctness entry.denotation false
      [reshapeIn, "Fold the entries of each fiber in row-major order from the seed, then apply \
        the finalizer to the result and the fiber size"]
  else if LoweringEntry.reduceNonemptyFold.isApp expression then
    let entry := LoweringEntry.reduceNonemptyFold
    renderReduction "reduce (nonempty fold)" .nonemptyFold arguments[3]! arguments[0]!
      arguments[0]! [("Fold step", ← inferredType arguments[2]!)]
      entry.correctness entry.denotation true
      [reshapeIn, "Fold the entries of each fiber in row-major order from its first entry"]
  else if LoweringEntry.reduceWith.isApp expression then
    let entry := LoweringEntry.reduceWith
    renderReduction "reduce (aggregate)" .aggregate arguments[5]! arguments[0]! arguments[2]!
      [("Aggregate", ← inferredType arguments[4]!)]
      entry.correctness entry.denotation false
      [reshapeIn, "Apply the aggregate to the multiset of the entries of each fiber"]
  else if LoweringEntry.einsum.isApp expression ||
      LoweringEntry.einsumDenotation.isApp expression then
    let onTable := LoweringEntry.einsum.isApp expression
    let entry := if onTable then LoweringEntry.einsum else LoweringEntry.einsumDenotation
    if onTable then
      if let some report ← orderStatus? arguments[8]! "einsum" then
        return report
    let (checked, scalar) :=
      if onTable then (arguments[0]!, arguments[1]!) else (arguments[6]!, arguments[0]!)
    let scalarType ← formatType scalar
    let stages :=
      if onTable then
        ["Read each operand at its own labels in the order of the global labels: \
            Tensor.broadcast, Tensor.permute or the diagonal Tensor.gather",
         "Tensor.broadcast and the elementwise product Op.mul: the operands multiplied in \
            source order from one",
         "Tensor.contract: over the contracted labels, in the left fold",
         "Tensor.permute: into the output order"]
      else
        ["The ordered products of the operands at every global coordinate, summed over the \
            contracted coordinates in row-major order"]
    return (.verified, (← concreteEinsum checked scalar (relativeName entry.correctness)
        (relativeName entry.denotation)).getD <|
      symbolic "einsum"
        [("Scalar type", scalarType),
         ("Input tensor family", s!"checked.InputTensors {scalarType}"),
         ("Output tensor", s!"checked.OutputTensor {scalarType}")]
        ["Operand count, supported grammar, expanded ranks, repeated-label dimensions, and \
            singleton broadcasting are certified.",
         "Every global logical length is witnessed by an input operand.",
         "Output labels are duplicate-free, input-sourced, and determine the symbolic output \
            shape."]
        stages (relativeName entry.correctness) (relativeName entry.denotation))
  else if LoweringEntry.pack.isApp expression || LoweringEntry.unpack.isApp expression then
    let isPack := LoweringEntry.pack.isApp expression
    let entry := if isPack then LoweringEntry.pack else LoweringEntry.unpack
    let operation := if isPack then "pack" else "unpack"
    let scalarType ← formatType arguments[0]!
    let typeEntries :=
      if isPack then
        [("Scalar type", scalarType),
         ("Input component family", s!"checked.InputTensors {scalarType}"),
         ("Packed output tensor", s!"checked.OutputTensor {scalarType}")]
      else
        [("Scalar type", scalarType),
         ("Packed input tensor", s!"checked.OutputTensor {scalarType}"),
         ("Output component family", s!"checked.InputTensors {scalarType}")]
    let stages :=
      if isPack then
        ["Tensor.reshape: each star region to one axis of its segment length",
         "Tensor.cat: the components along the packed axis"]
      else
        ["Tensor.slice: each segment of the packed axis",
         "Tensor.reshape: each segment to its component shape"]
    return (.verified, (← concretePack operation arguments[2]! arguments[0]!).getD <|
      symbolic operation typeEntries
        ["The fixed leading and trailing ranks match the pattern.",
         "Every component shape decomposes into the shared prefix, its star region, and the \
            shared suffix.",
         "Star-region sizes form an exact ordered partition of the packed axis."]
        stages (relativeName entry.correctness) (relativeName entry.denotation))
  else if LoweringEntry.parseShape.isApp expression then
    if let some report ← concreteParseShape arguments[0]! arguments[1]! then
      return (.verifiedMetadata, report)
    let result ← whnfAll expression
    let succeeded := result.isAppOfArity ``Except.ok 3
    let rejected := result.isAppOfArity ``Except.error 3
    let operation :=
      if succeeded then "parse_shape (symbolic metadata check)"
      else if rejected then "parse_shape (rejected metadata check)"
      else "parse_shape (unverified metadata check)"
    let status : Status :=
      if succeeded then .verifiedMetadata else if rejected then .rejected else .unverified
    let shapeType ← inferredType arguments[1]!
    let checkerResultType ← inferredType expression
    let obligations ←
      if succeeded then
        pure <| formatSection "Discharged obligations"
          ["The checker reduces to success; its correctness theorems \
              certify grammar, rank, ellipsis, literal, unit-axis, and \
              unique-name requirements.",
           "Returned dimension expressions remain symbolic in the local context."]
      else if rejected then
        pure <| formatSection "Check status"
          [s!"The checker rejects this input: {← ppExpr result.getAppArgs[2]!}"]
      else
        pure <| formatSection "Check status"
          ["The checker result remains symbolic. Success has not been established.",
           "Correctness theorems require a proof that checking returns `Except.ok`."]
    return (status, String.intercalate "\n" <|
        [operation] ++
          typeCheckSection [
            ("Structural shape metadata", shapeType),
            ("Checker result", checkerResultType),
            ("Scalar type",
              "arbitrary and erased before this metadata check")] ++
          obligations ++
          formatSection "Correctness"
            ["Successful checking yields ordered, duplicate-free bindings \
                whose lengths agree with their physical dimensions."])
  else
    return (.unsupported, "Unsupported einops application")

end Report

end TorchLean.Einops
