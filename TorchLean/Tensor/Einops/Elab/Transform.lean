/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Einops.Elab
-- The terms the elaborators build run these programs, also when `#eval` evaluates them.
public meta import TorchLean.Tensor.Einops.Ops.Transform
public meta import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Einops.Elab
public import TorchLean.Tensor.Einops.Elab.Syntax
public import TorchLean.Tensor.Einops.Ops.Transform
public import TorchLean.Tensor.Reduce

/-!
# Elaboration of transformations and parse-shape expressions

The elaborators for `rearrange`, `expand`, `reduce` and `parse_shape` each take one of two
paths to a checked plan. With concrete dimensions the executable checker runs and reports
source-located diagnostics; an expected output type of literal dimensions joins its shape equations
when the input alone leaves an axis unknown. Symbolic dimensions produce the same checked
transformation type from the same equations (`NormalForm.shapeEquations`), solved by the checker's
solver (`ShapeSolver.solve`) over their `Nat` expressions, with every equation used proved in the
caller's Lean context.

The plan then runs as its program on the operator table (`TorchLean.Einops.OpTable`):
`rearrange` and `expand` as `OpTable.rearrange` and `OpTable.expand` at every scalar type, and the
built-in reductions `sum`, `prod`, `min` and `max` as `OpTable.reduce` with the `ReduceOp` of
`Tensor.reduce` wherever the scalar is in `Type` and has its `ReduceOp.Scalar` instance, so `min`
and `max` are IEEE 754-2019 `minimum` and `maximum` for every scalar with a `Context`. Each folds
every fiber from left to right in row-major order. A scalar without that instance (such as `Nat` for
`min` and `max`, or a type above `Type`) folds with its own `+`, `*`, `Min` or `Max` through
`OpTable.reduceFold` or `OpTable.reduceNonemptyFold`, and so do `any` and `all` on Booleans.

`mean` divides the `sum` fold by the fiber size: by the cast size at a division ring of
characteristic zero (`OpTable.reduceFold`, which `Semantics.denoteOrderedReduce_mean` rewrites to
`Reduction.mean`), and otherwise at a scalar in `Type` with an `Algebraic` instance as
`OpTable.mean`, which divides with `TorchLean.Algebraic.divNat` as `Tensor.mean` does
(`OpTable.mean_eq_denoteOrderedReduce_of_pos`; `TorchLean.Tensor.Einops.Lowering.Reduce.Mean` proves
it equal to `Reduction.mean` under `LawfulContext`). A scalar with neither is rejected. A fold
without a seed, such as `min` and `max`, starts from the first entry of each fiber, so it and `mean`
require nonempty fibers. A custom reducer consumes the `Multiset` of a fiber through
`OpTable.reduceWith` and may return a different scalar type, so it exposes no accumulation order.
-/

public meta section

namespace TorchLean.Einops.Elab

open TorchLean.Tensor
open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta
/--
Parse a transformation pattern and report failures against the original
source span.
-/
private def parsedTransformPattern (operation source : String) :
    TermElabM TransformPattern :=
  match TransformPattern.parse source with
  | .error diagnostic =>
      throwPatternDiagnostic operation "pattern" source
        diagnostic.message diagnostic.span
  | .ok pattern => pure pattern

/--
Reject duplicate or unused supplementary axis lengths before solving symbolic
shape equations.
-/
private def validateSymbolicSupplementary (operation source : String)
    (pattern : TransformPattern)
    (normalized : NormalForm)
    (supplementary : List (String × Expr)) : TermElabM Unit := do
  let names := supplementary.map Prod.fst
  unless names.Nodup do
    throwPatternDiagnostic operation "shape" source
      "an axis length was supplied more than once" pattern.span
  let usedNames :=
    (normalized.inputAxes ++ normalized.outputAxes).filterMap fun axis =>
      match axis with
      | .named name => some name
      | _ => none
  for name in names do
    unless name ∈ usedNames do
      throwPatternDiagnostic operation "shape" source
        s!"supplied axis length '{name}' is not used by the transformation"
        pattern.span

/--
Recover the one unknown factor of a grouped physical dimension. When the dimension is written as a
product that contains the known lengths, `Einops.Elab.explicitMissingFactor?` reads off the
remaining factor. Otherwise the factor is the quotient by the known product, after proofs that this
product is positive and divides the dimension.
-/
private def inferredAxisExpression (dimension : Expr)
    (knownLengths : List Expr) : TermElabM Expr := do
  if knownLengths.isEmpty then
    return dimension
  if let some factor ← explicitMissingFactor? dimension knownLengths then
    return factor
  let knownProduct ← natProductExpr knownLengths
  let positive ← mkAppM ``LT.lt #[mkNatLit 0, knownProduct]
  let _ ←
    certifyGeneratedInvariant "that the known grouped-axis product is positive"
      positive
  let remainder ← mkAppM ``Nat.mod #[dimension, knownProduct]
  let divisible ← mkEq remainder (mkNatLit 0)
  let _ ←
    certifyGeneratedInvariant "that the physical dimension is exactly divisible"
      divisible
  mkAppM ``Nat.div #[dimension, knownProduct]

/--
The shape solver over the `Nat` expressions of a symbolic shape, run by `ShapeSolver.solve` as the
checker runs it over `Nat`: an equation whose axes all have lengths is proved with the plan, and the
one unknown axis of an equation gets the factor that `inferredAxisExpression` certifies, or waits
when it certifies none. So it assigns an axis only when every other factor of its equation is
known, and never invents a decomposition of an underdetermined product.
-/
private def symbolicShapeSolver : ShapeSolver TermElabM Expr where
  check _ _ := pure ()
  infer equation known := do
    try
      pure (some (← inferredAxisExpression equation.dimension known))
    catch _ =>
      pure none

/--
Build the total axis-length function stored by a transformation plan. Unresolved axes map to
zero, and the caller rejects them before this point.
-/
private def axisLengthExpr (assignments : List (AxisId × Expr)) :
    MetaM Expr := do
  let mut partialAxisLengths ←
    mkAppM ``PartialAxisLengths.seed #[
      Lean.toExpr ([] : SupplementaryLengths)]
  for (axis, length) in assignments do
    partialAxisLengths ←
      mkAppM ``PartialAxisLengths.set #[
        partialAxisLengths, Lean.toExpr axis, length]
  withLocalDeclD `axis (mkConst ``AxisId) fun axis => do
    let assignedLength ← mkAppM' partialAxisLengths #[axis]
    let totalLength ←
      mkAppM ``Option.getD #[assignedLength, mkNatLit 0]
    mkLambdaFVars #[axis] totalLength

/--
Reuse rank-only normalization data with the caller's symbolic input shape and
rebuild its structural validity certificate.
-/
private def reifySymbolicNormalization
    (normalization : CheckedNormalization) (inputShape : Expr) :
    MetaM Expr := do
  let normalized := normalization.normalForm
  let normalizedExpr ←
    mkAppM ``NormalForm.mk #[
      Lean.toExpr normalized.kind,
      Lean.toExpr normalized.source,
      inputShape,
      Lean.toExpr normalized.ellipsisRank,
      Lean.toExpr normalized.ellipsisAxes,
      Lean.toExpr normalized.inputGroups,
      Lean.toExpr normalized.outputGroups]
  let normalizedValid ←
    buildCertificate ``NormalForm.Valid.mk
      #[normalizedExpr] #[] 13
  mkAppM ``CheckedNormalization.mk #[
    normalizedExpr, normalizedValid]

/--
Construct a checked transformation whose dimensions may contain arbitrary
natural-number expressions.

Normalization depends only on the statically visible rank, so it is first run
against a dummy shape of that rank. The resulting structural certificate is
then reified with the actual symbolic input shape. Input dimensions, supplied
axis lengths, and a statically visible expected output shape form a finite
system of product equations. Every equation used by the final plan is proved
in the caller's local context.
-/
private def symbolicCheckedTransformExpr (operation source : String)
    (kind : TransformKind) (pattern : TransformPattern)
    (dimensions : List Expr) (supplementary : List (String × Expr))
    (expectedType? : Option Expr) : TermElabM (Expr × Expr) := do
  let dummyShape := List.replicate dimensions.length 1
  let normalization ←
    match TransformPattern.normalize kind pattern dummyShape with
    | .error diagnostic =>
        throwPatternDiagnostic operation "shape" source
          diagnostic.message diagnostic.span
    | .ok ⟨normalization, _⟩ => pure normalization
  let normalized := normalization.normalForm
  validateSymbolicSupplementary operation source pattern normalized supplementary
  let inputShape ← shapeExpr dimensions
  let mut outputDimensions : List Expr := []
  let mut expectedOutputShape? : Option Expr := none
  if let some expectedShape ← expectedTensorShape? expectedType? then
    if let some expectedDimensions ← staticListElements? expectedShape then
      if expectedDimensions.length = normalized.outputGroups.length then
        outputDimensions := expectedDimensions
        expectedOutputShape? := some expectedShape
  let equations := normalized.shapeEquations dimensions outputDimensions
  let (resolved, _) ←
    symbolicShapeSolver.solve equations.length equations
      (AxisId.seedLength mkNatLit supplementary)
  let axes := (normalized.inputAxes ++ normalized.outputAxes).eraseDups
  let unresolved := axes.filter fun axis => (resolved axis).isNone
  let assignments := axes.filterMap fun axis => (resolved axis).map (axis, ·)
  unless unresolved.isEmpty do
    let axes := String.intercalate ", " (unresolved.map AxisLabel.description)
    throwPatternDiagnostic operation "shape" source
      s!"could not determine {axes}; supply an axis length or an expected \
        output tensor type that determines it"
      pattern.span
  let axisLength ← axisLengthExpr assignments
  let inferredOutputDimensions ←
    normalized.outputGroups.mapM fun group => do
      axisProductExpr assignments group
  let inferredOutputShape ← shapeExpr inferredOutputDimensions
  let outputShape := expectedOutputShape?.getD inferredOutputShape
  let checkedNormalization ←
    reifySymbolicNormalization normalization inputShape
  let plan ←
    mkAppM ``TransformPlan.mk #[
      checkedNormalization, axisLength, outputShape]
  let literalAxes ←
    mkAppM ``TransformPlan.isLiteralAxisAssignmentValid #[plan]
  let hLiteralAxes ←
    certifyGeneratedInvariant "that anonymous axes retain their literal lengths"
      (← mkEq literalAxes (mkConst ``Bool.true))
  let inferredInputShape ←
    mkAppM ``TransformPlan.inferredInput #[plan]
  let hInputShape ←
    certifyGeneratedInvariant
      "that the logical input axes reconstruct the tensor shape"
      (← mkEq inferredInputShape inputShape)
  let planInferredOutputShape ←
    mkAppM ``TransformPlan.inferredOutput #[plan]
  let hOutputShape ←
    certifyGeneratedInvariant
      "that the logical output axes reconstruct the result shape"
      (← mkEq outputShape planInferredOutputShape)
  let planValid ←
    buildCertificate ``TransformPlan.Valid.mk #[plan]
      #[hLiteralAxes, hInputShape, hOutputShape] 0
  let kindExpr := Lean.toExpr kind
  let checked ← mkAppOptM ``Transform.mk
    #[some kindExpr, some plan, some planValid, some (← mkEqRefl kindExpr)]
  return (checked, outputShape)

/--
Rebuild a concrete checker result with kernel-checked validity proofs.

The elaborator has already run the checker, so the rebuilt term records its normalization,
axis lengths and output shape, then decides the normalization and plan invariants.
-/
private def reifyCheckedTransform {kind : TransformKind} (checked : Transform kind) :
    TermElabM Expr := do
  let normalized := checked.plan.normalization.normalForm
  let normalizedExpr := Lean.toExpr normalized
  let normalizedValid ←
    buildCertificate ``NormalForm.Valid.mk
      #[normalizedExpr] #[] 13
  let normalization ←
    mkAppM ``CheckedNormalization.mk #[
      normalizedExpr,
      normalizedValid]
  let mut partialAxisLengths ←
    mkAppM ``PartialAxisLengths.seed #[
      Lean.toExpr ([] : SupplementaryLengths)]
  for axis in checked.plan.allAxes.eraseDups do
    partialAxisLengths ←
      mkAppM ``PartialAxisLengths.set #[
        partialAxisLengths,
        Lean.toExpr axis,
        Lean.toExpr (checked.plan.axisLength axis)]
  let axisLength ←
    withLocalDeclD `axis (mkConst ``AxisId) fun axis => do
      let assignedLength ← mkAppM' partialAxisLengths #[axis]
      let totalLength ←
        mkAppM ``Option.getD #[assignedLength, mkNatLit 0]
      mkLambdaFVars #[axis] totalLength
  let plan ←
    mkAppM ``TransformPlan.mk #[
      normalization,
      axisLength,
      Lean.toExpr checked.plan.outputShape]
  let planValid ←
    buildCertificate ``TransformPlan.Valid.mk
      #[plan] #[] 3
  let kindExpr := Lean.toExpr kind
  mkAppOptM ``Transform.mk
    #[some kindExpr, some plan, some planValid, some (← mkEqRefl kindExpr)]

/--
Construct kernel-checked evidence that a reflected reduction plan has
positive fibers.
-/
private def certifyPositiveReductionFiber (checked : Expr) : TermElabM Expr := do
  let fiberSize ←
    mkAppM ``Transform.reductionFiberSize #[checked]
  let positive ← mkAppM ``LT.lt #[mkNatLit 0, fiberSize]
  certifyGeneratedInvariant "that every reduction fiber is nonempty" positive

/--
Choose one dimension of the concrete witness for the structural `parse_shape` checker. A
position holding a single numeric axis gets its literal length, and every other position gets
`1`.
-/
private def parseShapeDummyDimension :
    Option CompositeAxis → Nat
  | none => 1
  | some axis =>
      match axis.semanticAxes with
      | [] => 1
      | [item] =>
          match item.value with
          | .anonymous value _ => value
          | _ => 1
      | _ => 1

/--
Emit the ordered `(name, dimension)` bindings selected by a checked
`parse_shape` expression.
-/
private def parseShapeBindingsExpr
    (expanded : List (Option CompositeAxis))
    (dimensions : List Expr) : MetaM Expr := do
  let mut bindings : List Expr := []
  for (patternAxis, dimension) in expanded.zip dimensions do
    match patternAxis with
    | some axis =>
        match axis.semanticAxes with
        | [item] =>
            match item.value with
            | .named name =>
                unless name == "_" do
                  bindings := bindings.concat <|
                    ← mkAppM ``Prod.mk #[Lean.toExpr name, dimension]
            | _ => pure ()
        | _ => pure ()
    | none => pure ()
  let bindingType ← mkAppM ``Prod #[mkConst ``String, mkConst ``Nat]
  mkListLit bindingType bindings

/--
Elaborate the input, supplementary lengths, parser, checker, and reflected
certificate shared by rearrange, expand, and reduce.

Returning ordinary values in a tuple keeps the metaprogramming path shared
without adding another public plan representation.
-/
private def elaborateTransform (operation : String)
    (kind : TransformKind) (tensorSyntax : Syntax)
    (sourceSyntax : TSyntax `str)
    (lengthSyntax : Array (TSyntax `einopsAxisLength))
    (expectedType? : Option Expr) :
    TermElabM
      (Expr × Expr × Option (Transform kind) × Expr × Expr) := do
  let (tensor, scalarType, _, dimensions) ← elaborateTensor tensorSyntax
  let supplementary ← supplementaryExpr lengthSyntax
  let source := sourceSyntax.getString
  let pattern ← parsedTransformPattern operation source
  let concreteShape? ← concreteNatExpressions? dimensions
  let concreteSupplementary? ← concreteSupplementary? supplementary
  match concreteShape?, concreteSupplementary? with
  | some concreteShape, some concreteSupplementary =>
      let concrete (checked : Transform kind) :
          TermElabM (Expr × Expr × Option (Transform kind) × Expr × Expr) := do
        let checkedExpr ← sealPlan (← reifyCheckedTransform checked)
        let outputShape := Lean.toExpr checked.plan.outputShape
        return (tensor, scalarType, some checked, checkedExpr, outputShape)
      match TransformPattern.check kind pattern concreteShape concreteSupplementary with
      | .ok checked => concrete checked
      | .error diagnostic =>
          if diagnostic.code = .cannotInferAxis ||
              diagnostic.code = .missingAxisLength then
            if let some expectedShape ← expectedTensorShape? expectedType? then
              -- An expected output of literal dimensions joins the checker's shape equations.
              if let some expectedDimensions ← staticListElements? expectedShape then
                if let some expectedOutput ← concreteNatExpressions? expectedDimensions then
                  match TransformPattern.check kind pattern concreteShape concreteSupplementary
                      expectedOutput with
                  | .ok checked => return ← concrete checked
                  | .error _ =>
                      throwPatternDiagnostic operation "shape" source
                        diagnostic.message diagnostic.span
              try
                let (checked, outputShape) ←
                  symbolicCheckedTransformExpr operation source kind pattern
                    dimensions supplementary expectedType?
                return (tensor, scalarType, none, checked, outputShape)
              catch _ =>
                throwPatternDiagnostic operation "shape" source
                  diagnostic.message diagnostic.span
            else
              throwPatternDiagnostic operation "shape" source
                diagnostic.message diagnostic.span
          else
            throwPatternDiagnostic operation "shape" source
              diagnostic.message diagnostic.span
  | _, _ =>
      let (checked, outputShape) ←
        symbolicCheckedTransformExpr operation source kind pattern dimensions
          supplementary expectedType?
      return (tensor, scalarType, none, checked, outputShape)

/--
Elaborate `parse_shape`, returning named symbolic dimensions only after the
pattern's rank, literals, ellipsis, and wildcard obligations are proved.
-/
@[term_elab TorchLean.Einops.parse_shapeStx]
def elabParseShape : TermElab := fun stx expectedType? => withRef stx do
  let `(parse_shape $tensorSyntax:term $sourceSyntax:str) := stx
    | throwUnsupportedSyntax
  let (_, _, _, dimensions) ← elaborateTensor tensorSyntax
  let source := sourceSyntax.getString
  let parsedExpression ←
    match Expression.parse source .parseShape with
    | .error diagnostic =>
        throwPatternDiagnostic "parse_shape" "pattern" source
          diagnostic.message diagnostic.span
    | .ok expression => pure expression
  let expanded :=
    ParseShape.expandEllipsis parsedExpression dimensions.length
  let dummyShape :=
    if expanded.length == dimensions.length then expanded.map parseShapeDummyDimension
    else List.replicate dimensions.length 1
  let checkedShape :=
    (← concreteNatExpressions? dimensions).getD dummyShape
  match ParseShape.check parsedExpression checkedShape with
  | .error diagnostic =>
      throwPatternDiagnostic "parse_shape" "shape" source
        diagnostic.message diagnostic.span
  | .ok _ => pure ()
  let inputShape ← shapeExpr dimensions
  let axesMatch ←
    mkAppM ``List.Forall₂ #[
      mkConst ``ParseShape.AxisMatches,
      Lean.toExpr expanded,
      inputShape]
  let hAxesMatch ←
    certifyGeneratedInvariant
      "that parse_shape literals agree with the tensor dimensions"
      axesMatch
  let result ← parseShapeBindingsExpr expanded dimensions
  -- The rank-compatible witness makes every structural parser/checker
  -- decision reducible, while `hAxesMatch` checks the actual dimensions.
  let checkedResult ←
    mkAppM ``ParseShape.check #[
      Lean.toExpr parsedExpression, Lean.toExpr checkedShape]
  let structuralEvidence ← extractSuccessfulResult checkedResult
  let structuralEvidenceType ← inferType structuralEvidence
  let result :=
    mkLet `parseShapeStructuralCheck structuralEvidenceType
      structuralEvidence result (nondep := true)
  let result :=
    mkLet `parseShapeAxesMatch axesMatch hAxesMatch result
      (nondep := true)
  ensureHasType expectedType? result


/--
Elaborate a rearrangement or expand as the program `program` of the operator table
(`OpTable.rearrange` or `OpTable.expand`) applied to its checked plan of kind `kind`.
-/
private def elabMovement (operation : String) (kind : TransformKind)
    (tensorSyntax : Syntax) (sourceSyntax : TSyntax `str)
    (lengthSyntax : Array (TSyntax `einopsAxisLength)) (expectedType? : Option Expr)
    (program : Name) : TermElabM Expr := do
  let (tensor, _, _, checked, outputShape) ←
    elaborateTransform operation kind tensorSyntax sourceSyntax lengthSyntax expectedType?
  let result ← mkAppM program #[checked, tensor]
  let result ← castTensorToCompactShape result outputShape
  exposePublicTensorType result outputShape expectedType?

/-- Elaborate rearrangement syntax to `OpTable.rearrange` of its checked plan. -/
@[term_elab TorchLean.Einops.rearrangeStx]
def elabRearrange : TermElab := fun stx expectedType? => withRef stx do
  let `(rearrange $tensorSyntax:term $sourceSyntax:str
      $[with $lengthSyntax:einopsAxisLength,*]?) := stx
    | throwUnsupportedSyntax
  let lengthSyntax :=
    match lengthSyntax with
    | none => #[]
    | some entries => entries.getElems
  elabMovement "rearrange" .rearrange tensorSyntax sourceSyntax lengthSyntax
    expectedType? ``OpTable.rearrange

/-- Elaborate expand syntax to `OpTable.expand` of its checked plan, including symbolic new-axis
lengths. -/
@[term_elab TorchLean.Einops.expandStx]
def elabExpand : TermElab := fun stx expectedType? => withRef stx do
  let `(expand $tensorSyntax:term $sourceSyntax:str
      $[with $lengthSyntax:einopsAxisLength,*]?) := stx
    | throwUnsupportedSyntax
  let lengthSyntax :=
    match lengthSyntax with
    | none => #[]
    | some entries => entries.getElems
  elabMovement "expand" .expand tensorSyntax sourceSyntax lengthSyntax
    expectedType? ``OpTable.expand

/--
Elaborate built-in or user-supplied reduction syntax to a reduction of its checked plan: on the
operator table where the table has the reduction at the scalar, and otherwise as a fold or an
aggregate of each fiber, proving nonemptiness for reducers without an empty case.
-/
@[term_elab TorchLean.Einops.reduceStx]
def elabReduce : TermElab := fun stx expectedType? => withRef stx do
  let `(reduce $tensorSyntax:term $sourceSyntax:str
      by $reduction:einopsReduction
      $[with $lengthSyntax:einopsAxisLength,*]?) := stx
    | throwUnsupportedSyntax
  let reductionName? :=
    match reduction with
    | `(einopsReduction| $name:ident) => some name.getId.eraseMacroScopes
    | _ => none
  let lengthSyntax :=
    match lengthSyntax with
    | none => #[]
    | some entries => entries.getElems
  let (tensor, scalarType, concreteChecked?, checked, outputShape) ←
    elaborateTransform "reduce" .reduce tensorSyntax sourceSyntax lengthSyntax
      expectedType?
  let scalarType ← whnf (← instantiateMVars scalarType)
  let level ← instantiateLevelMVars (← getDecLevel scalarType)
  let scalarInstance (className : Name) : TermElabM Expr := do
    let instanceType ← mkAppM className #[scalarType]
    withRef reduction <| synthInstance instanceType
  let ensureBooleanInput (reductionName : Name) : TermElabM Unit := do
    unless ← isDefEq scalarType (mkConst ``Bool) do
      throwErrorAt reduction
        "einops reduction '{reductionName}' requires a Boolean tensor, but \
          the input scalar type is{indentExpr scalarType}"
  let scalarBinaryFunction (operation : Name) : TermElabM Expr :=
    withLocalDeclD `total scalarType fun total =>
      withLocalDeclD `value scalarType fun value => do
        let body ← mkAppM operation #[total, value]
        mkLambdaFVars #[total, value] body
  let identityFinalizer : TermElabM Expr :=
    withLocalDeclD `total scalarType fun total =>
      withLocalDeclD `cardinality (mkConst ``Nat) fun cardinality =>
        mkLambdaFVars #[total, cardinality] total
  let rejectEmptyFibers (reductionName : Name) : TermElabM Unit := do
    if let some checkedValue := concreteChecked? then
      if checkedValue.reductionFiberSize = 0 then
        throwErrorAt reduction
          "einops reduction '{reductionName}' is undefined on empty \
            fibers: the product of the removed-axis lengths is zero"
  -- The table's `ReduceOp.Scalar` instance of `reduceOp` at the scalar, which exists only for a
  -- scalar in `Type`.
  let tableInstance? (reduceOp : Name) : TermElabM (Option Expr) := do
    unless level == .zero do
      return none
    let instanceType :=
      mkApp2 (mkConst ``ReduceOp.Scalar) (mkConst reduceOp) scalarType
    try some <$> synthInstance instanceType catch _ => pure none
  -- The seed of a table instance, read from its field, so that einops and `Tensor.reduce` start
  -- from one seed.
  let instanceSeed (reduceOp : Name) (reduceInstance : Expr) : TermElabM (Option Expr) := do
    let seed ← whnf <|
      mkApp3 (mkConst ``ReduceOp.Scalar.seed) (mkConst reduceOp) scalarType reduceInstance
    if seed.isAppOfArity ``Option.some 2 then
      pure (some seed.appArg!)
    else if seed.isAppOfArity ``Option.none 1 then
      pure none
    else
      throwError "internal error: the seed of{indentExpr reduceInstance}\nis not a constructor"
  -- `OpTable.reduce reduceOp` of the plan, given the proof that a reduction without a seed has
  -- nonempty fibers: from the positive fiber size, or, with a seed, from the seed itself.
  let tableReduction (reduceOp : Name) (reduceInstance : Expr) (seeded : Bool) :
      TermElabM Expr := do
    let seed :=
      mkApp3 (mkConst ``ReduceOp.Scalar.seed) (mkConst reduceOp) scalarType reduceInstance
    let isNone ← mkAppM ``Option.isNone #[seed]
    let hypothesisType ← mkEq isNone (mkConst ``Bool.true)
    let fiberPositive ←
      mkAppM ``LT.lt #[mkNatLit 0, ← mkAppM ``Transform.reductionFiberSize #[checked]]
    let nonempty ←
      if seeded then
        let hSeed ←
          mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.false))
            (← mkEq isNone (mkConst ``Bool.false))
        withLocalDeclD `hNoSeed hypothesisType fun hNoSeed => do
          let contradiction ← mkEqTrans (← mkEqSymm hSeed) hNoSeed
          let body ← mkAppOptM ``absurd #[none, some fiberPositive, some contradiction,
            some (mkConst ``Bool.false_ne_true)]
          mkLambdaFVars #[hNoSeed] body
      else
        let hPositive ← certifyPositiveReductionFiber checked
        withLocalDeclD `hNoSeed hypothesisType fun hNoSeed =>
          mkLambdaFVars #[hNoSeed] hPositive
    mkAppOptM ``OpTable.reduce #[some scalarType, none, some (mkConst reduceOp),
      some reduceInstance, some checked, some tensor, some nonempty,
      some (mkConst ``ReduceOrder.leftFold)]
  -- The fold of a fiber with `step` from `initial`, finished by `finish`.
  let foldReduction (step initial finish : Expr) : TermElabM Expr :=
    mkAppM ``OpTable.reduceFold #[step, initial, finish, checked, tensor]
  -- The fold of a nonempty fiber with `step` from its first entry.
  let nonemptyFoldReduction (reductionName : Name) (step : Expr) : TermElabM Expr := do
    rejectEmptyFibers reductionName
    let hPositive ← certifyPositiveReductionFiber checked
    mkAppM ``OpTable.reduceNonemptyFold #[step, checked, hPositive, tensor]
  let elaborateCustomReduction : TermElabM Expr := do
    let aggregateSyntax :=
      match reduction with
      | `(einopsReduction| $name:ident) => name.raw
      | `(einopsReduction| ($aggregate:term)) => aggregate.raw
      | _ => reduction.raw
    let inputMultisetType ← mkAppM ``Multiset #[scalarType]
    let outputScalarType ← mkFreshTypeMVar
    let aggregateType ← mkArrow inputMultisetType outputScalarType
    let aggregate ←
      withRef aggregateSyntax <|
        elabTerm aggregateSyntax (some aggregateType)
    synthesizeSyntheticMVarsNoPostponing
    let aggregate ← instantiateMVars aggregate
    mkAppM ``OpTable.reduceWith #[aggregate, checked, tensor]
  -- At a division ring of characteristic zero the mean divides by the count cast to the scalar,
  -- the form that `Semantics.denoteOrderedReduce_mean` rewrites to `Reduction.mean`. Every other
  -- scalar in `Type` with an `Algebraic` instance takes the table's `Tensor.mean`, which divides
  -- with `Algebraic.divNat`: in a binary format it rounds the exact quotient once, where dividing
  -- by the count rounded to the format rounds twice at a count above `2 ^ 24` (binary32) or
  -- `2 ^ 53` (binary64) that the format does not represent.
  let elaborateMean : TermElabM Expr := do
    rejectEmptyFibers `mean
    let divisionRing? ← try
        let _ ← scalarInstance ``DivisionRing
        let additiveMonoidWithOne ← scalarInstance ``AddMonoidWithOne
        let charZeroType ←
          mkAppOptM ``CharZero #[some scalarType, some additiveMonoidWithOne]
        let _ ← withRef reduction <| synthInstance charZeroType
        pure (some ())
      catch _ => pure none
    if divisionRing?.isSome then
      let _ ← certifyPositiveReductionFiber checked
      let (step, initial) ←
        match ← tableInstance? ``ReduceOp.sum with
        | some reduceInstance =>
            match ← instanceSeed ``ReduceOp.sum reduceInstance with
            | some seed =>
                pure (mkApp3 (mkConst ``ReduceOp.Scalar.step) (mkConst ``ReduceOp.sum)
                  scalarType reduceInstance, seed)
            | none =>
                throwErrorAt reduction
                  "einops reduction 'mean' sums from the seed of `ReduceOp.Scalar .sum`, which \
                    is `none` at{indentExpr scalarType}"
        | none => pure (← scalarBinaryFunction ``HAdd.hAdd, ← Expr.ofNat scalarType 0)
      let finish ←
        withLocalDeclD `total scalarType fun total =>
          withLocalDeclD `cardinality (mkConst ``Nat) fun cardinality => do
            let result ← mkAppM ``HDiv.hDiv #[total, ← mkCoe scalarType cardinality]
            mkLambdaFVars #[total, cardinality] result
      return ← foldReduction step initial finish
    unless level == .zero do
      throwErrorAt reduction
        "einops reduction 'mean' needs a division ring of characteristic zero or an \
          `Algebraic` scalar in `Type`, but the input scalar type is{indentExpr scalarType}"
    let algebraic ← scalarInstance ``Algebraic
    let _ ← certifyPositiveReductionFiber checked
    mkAppOptM ``OpTable.mean #[some scalarType, none, some algebraic, some checked,
      some tensor, some (mkConst ``ReduceOrder.leftFold)]
  let result ←
    match reductionName? with
    | some `any =>
        ensureBooleanInput `any
        foldReduction (mkConst ``Bool.or) (mkConst ``Bool.false) (← identityFinalizer)
    | some `all =>
        ensureBooleanInput `all
        foldReduction (mkConst ``Bool.and) (mkConst ``Bool.true) (← identityFinalizer)
    | some `mean => elaborateMean
    | some reductionName =>
        let builtin? : Option (Name × Name × Name × Option Nat) :=
          match reductionName with
          | `sum => some (``ReduceOp.sum, ``Add, ``HAdd.hAdd, some 0)
          | `prod => some (``ReduceOp.prod, ``Mul, ``HMul.hMul, some 1)
          | `min => some (``ReduceOp.min, ``Min, ``min, none)
          | `max => some (``ReduceOp.max, ``Max, ``max, none)
          | _ => none
        match builtin? with
        | some (reduceOp, className, operation, fallbackSeed) =>
            match ← tableInstance? reduceOp with
            | some reduceInstance =>
                let seeded := (← instanceSeed reduceOp reduceInstance).isSome
                unless seeded do
                  rejectEmptyFibers reductionName
                tableReduction reduceOp reduceInstance seeded
            | none =>
                let _ ← scalarInstance className
                let step ← scalarBinaryFunction operation
                match fallbackSeed with
                | some seed =>
                    foldReduction step (← Expr.ofNat scalarType seed) (← identityFinalizer)
                | none => nonemptyFoldReduction reductionName step
        | none => elaborateCustomReduction
    | none => elaborateCustomReduction
  let result ← castTensorToCompactShape result outputShape
  exposePublicTensorType result outputShape expectedType?

end TorchLean.Einops.Elab
