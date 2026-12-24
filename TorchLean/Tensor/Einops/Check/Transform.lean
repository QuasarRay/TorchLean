/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.AxisTuple
public import TorchLean.Tensor.Einops.Check.NormalForm

/-!
# Transformation plans and executable checking

`TransformPattern.check` resolves the elementary-axis lengths of a `rearrange`, `expand`
or `reduce` pattern from its shape equations (`NormalForm.shapeEquations`): each input group
multiplies to its input dimension and, when an expected output shape is given, each output group
to its output dimension. Supplied lengths and anonymous numeric axes seed the solution. Passes over
the equations in order infer the one unknown axis of an equation by exact division until none waits
(`ShapeSolver.solve`), so an axis an output dimension determines can resolve an input group with two
unknown factors. The elaborator runs the same solver over the `Nat` expressions of a symbolic shape,
with its own arithmetic. The checker then checks the literal lengths and the input shape of the plan
it builds, which gives the proofs of `TransformPlan.Valid`.

`TransformPlan` stores the mathematical data that semantics and lowering
consume: a normalized pattern, a total axis-length function and the physical
output shape. Supplied lengths and partial assignments belong to the checking algorithm and stay out
of the plan, so elaborators build plans from symbolic `Nat` expressions too.

When the known factors of a group multiply to zero and its dimension is zero, the equation holds at
every length of its unknown factor. It waits for another equation to give that length, as an output
dimension can, and the checker rejects the pattern with a diagnostic when none does. The reference
implementation reaches that case only through an accidental integer division by zero.
-/

public section

namespace TorchLean.Einops

/-- User-supplied lengths for named axes. -/
abbrev SupplementaryLengths := List (String × Nat)

namespace SupplementaryLengths

/-- Names in a supplementary-length list, preserving user order. -/
@[expose] def names (lengths : SupplementaryLengths) : List String :=
  lengths.map Prod.fst

end SupplementaryLengths

/-- A possibly incomplete assignment of elementary-axis lengths. -/
abbrev PartialAxisLengths := AxisId → Option Nat

/--
The length of an axis before any shape equation is solved, over any type `δ` of dimensions: an
anonymous numeric axis has its value, read by `ofNat`, and a named axis its supplied length. The
checker seeds its solution with it at `Nat` (`PartialAxisLengths.seed`), and the symbolic
elaborator at dimension expressions.
-/
@[expose] def AxisId.seedLength {δ : Type} (ofNat : Nat → δ)
    (supplementary : List (String × δ)) : AxisId → Option δ
  | .named name => supplementary.lookup name
  | .anonymous value _ => some (ofNat value)
  | .ellipsis _ => none

namespace PartialAxisLengths

/-- Seed an assignment from anonymous literals and named supplementary lengths. -/
@[expose] def seed (supplementary : SupplementaryLengths) : PartialAxisLengths :=
  AxisId.seedLength (fun value => value) supplementary

/-- Update one elementary-axis length. -/
@[expose] def set (lengths : PartialAxisLengths) (axis : AxisId) (length : Nat) :
    PartialAxisLengths :=
  fun candidate => if candidate = axis then some length else lengths candidate

end PartialAxisLengths

/--
The semantic data of a checked transformation.

Axis lengths are total because every resolution obligation is discharged before
a plan is built, so the checker's temporary `Option`-valued assignment never
reaches semantics, lowering or symbolic elaboration.
-/
structure TransformPlan where
  /-- Parsed and ellipsis-expanded transformation with structural proofs. -/
  normalization : CheckedNormalization
  /-- Total length assignment for every logical elementary axis. -/
  axisLength : AxisId → Nat
  /-- Physical output induced by grouped output axes (`Valid.outputShape_eq`). It is stored, not
  computed, so that a symbolic plan carries the output shape the caller's expected type writes. -/
  outputShape : Shape

namespace TransformPlan

/-- The normalized transformation underlying a checked plan. -/
@[expose] def normalized (plan : TransformPlan) : NormalForm :=
  plan.normalization.normalForm

/-- The structural facts of the normalized transformation, which its normalization carries. -/
theorem valid_normalized (plan : TransformPlan) : plan.normalized.Valid :=
  plan.normalization.valid

/-- Input axes followed by output axes, so an axis on both sides appears twice. -/
@[expose] def allAxes (plan : TransformPlan) : List AxisId :=
  plan.normalized.inputAxes ++ plan.normalized.outputAxes

/-- Input dimensions reconstructed from resolved elementary-axis lengths. -/
@[expose] def inferredInput (plan : TransformPlan) : Shape :=
  AxisTuple.groupedShape plan.axisLength plan.normalized.inputGroups

/-- Output dimensions reconstructed from resolved elementary-axis lengths. -/
@[expose] def inferredOutput (plan : TransformPlan) : Shape :=
  AxisTuple.groupedShape plan.axisLength plan.normalized.outputGroups

/-- Whether every anonymous numeric axis keeps its literal length. -/
@[expose] def isLiteralAxisAssignmentValid (plan : TransformPlan) : Bool :=
  plan.allAxes.all fun axis =>
    match axis with
    | .anonymous value _ => plan.axisLength axis == value
    | _ => true

/-- The semantic facts certified for every transformation plan, beyond the structural facts of its
normalization (`valid_normalized`). -/
structure Valid (plan : TransformPlan) : Prop where
  /-- Every anonymous numeric axis retains the length written in the pattern. -/
  isLiteralAxisAssignmentValid_eq_true : plan.isLiteralAxisAssignmentValid = true
  /-- Resolved logical-axis lengths reconstruct the physical input shape. -/
  inferredInput_eq : plan.inferredInput = plan.normalized.inputShape
  /-- The stored output shape is exactly the shape induced by the output groups. -/
  outputShape_eq : plan.outputShape = plan.inferredOutput

end TransformPlan

/-- A transformation of kind `kind` bundled with every invariant required by semantics and
lowering. -/
structure Transform (kind : TransformKind) where
  /-- Total semantic plan produced by shape checking. -/
  plan : TransformPlan
  /-- Proof that all lengths and physical shapes agree with the normalized pattern. -/
  valid : plan.Valid
  /-- The normalized pattern obeys the axis rules of `kind`. -/
  kind_eq : plan.normalized.kind = kind

namespace Transform

/-- Rearrange preserves every input elementary axis in its output. -/
theorem input_subset_of_rearrange (checked : Transform .rearrange) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.inputAxes →
      axis ∈ checked.plan.normalized.outputAxes :=
  checked.plan.valid_normalized.input_subset_of_rearrange checked.kind_eq

/-- Rearrange introduces no output elementary axis absent from its input. -/
theorem output_subset_of_rearrange (checked : Transform .rearrange) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.outputAxes →
      axis ∈ checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.output_subset_of_rearrange checked.kind_eq

/-- The elementary output axes of a rearrange are a permutation of its input axes. -/
theorem outputAxes_perm_of_rearrange (checked : Transform .rearrange) :
    checked.plan.normalized.outputAxes.Perm checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.outputAxes_perm_of_rearrange checked.kind_eq

/-- Expand retains every input elementary axis and may add new output axes. -/
theorem input_subset_of_expand (checked : Transform .expand) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.inputAxes →
      axis ∈ checked.plan.normalized.outputAxes :=
  checked.plan.valid_normalized.input_subset_of_expand checked.kind_eq

/-- Reduce retains only elementary axes already present in its input. -/
theorem output_subset_of_reduce (checked : Transform .reduce) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.outputAxes →
      axis ∈ checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.output_subset_of_reduce checked.kind_eq

end Transform

/-- Whether every supplied name occurs in the normalized pattern. -/
private def supplementaryUsed (normalized : NormalForm)
    (supplementary : SupplementaryLengths) : Bool :=
  let names := (normalized.inputAxes ++ normalized.outputAxes).filterMap fun axis =>
    match axis with
    | .named name => some name
    | _ => none
  supplementary.all fun item => names.contains item.1

/--
One equation of the shapes of a transformation, over dimensions of type `δ`: the lengths of the
axes of `group` multiply to `dimension`, a dimension of the input or of the expected output.
-/
structure ShapeEquation (δ : Type) where
  /-- The elementary axes of one group. -/
  group : List AxisId
  /-- The physical dimension the group spans. -/
  dimension : δ
  /-- Whether `dimension` is an input dimension rather than an expected output dimension. -/
  input : Bool

/--
The shape equations of a normalized transformation: one per input group and, rank for rank, one per
output group of the expected output dimensions, which may be empty. `TransformPattern.check` solves
them over `Nat`, and the elaborator over `Nat` expressions of a symbolic shape.
-/
@[expose] def NormalForm.shapeEquations {δ : Type} (normalized : NormalForm)
    (inputDimensions outputDimensions : List δ) : List (ShapeEquation δ) :=
  (normalized.inputGroups.zip inputDimensions).map (fun pair => ⟨pair.1, pair.2, true⟩) ++
    (normalized.outputGroups.zip outputDimensions).map fun pair => ⟨pair.1, pair.2, false⟩

/--
The arithmetic through which the shape solver reads a dimension type `δ`, in a monad `m`: `check`
reads an equation whose axes all have lengths, and `infer` gives the length of the one unknown axis
of an equation from the lengths of its other axes, or `none` when the equation waits for another
one. The checker solves over `Nat` (`natShapeSolver`), and the elaborator over the `Nat`
expressions of a symbolic shape, so both routes run one solver (`ShapeSolver.solve`).
-/
structure ShapeSolver (m : Type → Type) (δ : Type) where
  /-- Read an equation from the lengths of all its axes. -/
  check : ShapeEquation δ → List δ → m Unit
  /-- The length of the one unknown axis of an equation from the lengths of its other axes, or
  `none` when the equation waits. -/
  infer : ShapeEquation δ → List δ → m (Option δ)

namespace ShapeSolver

variable {m : Type → Type} [Monad m] {δ : Type} (solver : ShapeSolver m δ)

/-- Give `axis` the length `length`. -/
@[expose] def assign (lengths : AxisId → Option δ) (axis : AxisId) (length : δ) :
    AxisId → Option δ :=
  fun candidate => if candidate = axis then some length else lengths candidate

/--
One pass over shape equations in order. An equation whose axes all have lengths is checked, one
with a single axis of unknown length gives it the length that `infer` reads from the others unless
`infer` makes it wait, and one with more unknown axes waits. The result is the extended lengths
and the waiting equations.
-/
def pass : List (ShapeEquation δ) → (AxisId → Option δ) →
    m ((AxisId → Option δ) × List (ShapeEquation δ))
  | [], lengths => pure (lengths, [])
  | equation :: equations, lengths => do
      match equation.group.filter (fun axis => (lengths axis).isNone) with
      | [] =>
          solver.check equation (equation.group.filterMap lengths)
          pass equations lengths
      | [unknown] =>
          let known := (equation.group.filter fun axis => axis != unknown).filterMap lengths
          match ← solver.infer equation known with
          | some length => pass equations (assign lengths unknown length)
          | none =>
              let (result, waiting) ← pass equations lengths
              pure (result, equation :: waiting)
      | _ =>
          let (result, waiting) ← pass equations lengths
          pure (result, equation :: waiting)

/--
Solve shape equations in passes until none waits. Another pass runs only when fewer equations wait
than were solved, so `fuel`, the number of equations, bounds the passes. The result is the
extended lengths and the equations that still wait, none when the system is solved.
-/
def solve : (fuel : Nat) → List (ShapeEquation δ) → (AxisId → Option δ) →
    m ((AxisId → Option δ) × List (ShapeEquation δ))
  | fuel, equations, lengths => do
      let (result, waiting) ← solver.pass equations lengths
      match waiting, fuel with
      | [], _ => pure (result, [])
      | first :: rest, fuel + 1 =>
          if (first :: rest).length < equations.length then
            solve fuel (first :: rest) result
          else
            pure (result, first :: rest)
      | first :: rest, 0 => pure (result, first :: rest)

end ShapeSolver

/--
The shape solver of the checker over `Nat`, reporting a mismatch at the span of its side: `left`
for an input equation and `right` for an expected output one. An equation whose axes all have
lengths needs their product to be its dimension. The one unknown axis of an equation gets the
quotient of the dimension by the product of the others when it divides the dimension. Beside a zero
product of the others in a zero dimension it waits, since every length satisfies its equation, and
a nonzero dimension there is a mismatch.
-/
def natShapeSolver (left right : Span) : ShapeSolver CheckResult Nat where
  check equation lengths :=
    let side := if equation.input then "input" else "output"
    if lengths.prod = equation.dimension then
      pure ()
    else
      .error
        { code := .dimensionMismatch
          message :=
            s!"{side} dimension {equation.dimension} does not equal expected product " ++
              s!"{lengths.prod}"
          span := if equation.input then left else right }
  infer equation known :=
    let side := if equation.input then "input" else "output"
    let span := if equation.input then left else right
    let dimension := equation.dimension
    let knownProduct := known.prod
    if knownProduct = 0 then
      if dimension = 0 then
        pure none
      else
        .error
          { code := .dimensionMismatch
            message := s!"nonzero {side} dimension {dimension} has a zero known product"
            span }
    else if dimension % knownProduct = 0 then
      pure (some (dimension / knownProduct))
    else
      .error
        { code := .dimensionMismatch
          message :=
            s!"{side} dimension {dimension} is not divisible by known product {knownProduct}"
          span }

/-- Explain why a normalized axis has no resolved length. -/
private def missingAxisMessage : AxisId → String
  | .named name => s!"axis '{name}' requires a supplied length"
  | .anonymous value _ => s!"anonymous axis {value} unexpectedly has no literal length"
  | .ellipsis index => s!"ellipsis axis {index} could not be inferred"

/--
Normalize a transformation pattern against a concrete input shape and resolve every axis length from
the shape equations (`NormalForm.shapeEquations`), the supplied named-axis lengths and, when it is
given, the expected output shape.

Each supplied name must occur in the pattern and be given once. Output axes that neither the input
nor the expected output determines need a supplied length.
-/
def TransformPattern.check (kind : TransformKind) (pattern : TransformPattern)
    (inputShape : Shape) (supplementary : SupplementaryLengths := [])
    (expectedOutput : Option Shape := none) : CheckResult (Transform kind) := do
  let ⟨normalization, hKind⟩ ← normalize kind pattern inputShape
  if supplementary.names.Nodup then
    let normalized := normalization.normalForm
    if supplementaryUsed normalized supplementary = true then
      let outputDimensions ←
        match expectedOutput with
        | none => pure []
        | some output =>
            if output.length = normalized.outputGroups.length then
              pure output
            else
              .error
                { code := .dimensionMismatch
                  message :=
                    s!"expected output rank {output.length} does not equal the pattern's " ++
                      s!"output rank {normalized.outputGroups.length}"
                  span := pattern.right.span }
      let equations := normalized.shapeEquations normalized.inputShape outputDimensions
      let (resolved, waiting) ←
        (natShapeSolver pattern.left.span pattern.right.span).solve equations.length equations
          (PartialAxisLengths.seed supplementary)
      if let first :: _ := waiting then
        .error
          { code := .cannotInferAxis
            message :=
              if (first.group.filter fun axis => (resolved axis).isNone).length = 1 then
                "a missing factor cannot be inferred from a zero product"
              else
                s!"a composite {if first.input then "input" else "output"} axis has more " ++
                  "than one unknown factor"
            span := if first.input then pattern.left.span else pattern.right.span }
      match normalized.outputAxes.find? (fun axis => (resolved axis).isNone) with
      | some axis =>
          .error
            { code := .missingAxisLength
              message := missingAxisMessage axis
              span := pattern.right.span }
      | none =>
          let axisLength := fun axis => (resolved axis).getD 0
          let output := AxisTuple.groupedShape axisLength normalized.outputGroups
          let plan : TransformPlan :=
            { normalization
              axisLength
              outputShape := output }
          -- The solver keeps every seeded length and solves every equation, so these checks pass.
          if hLiteral : plan.isLiteralAxisAssignmentValid = true then
            if hInput : plan.inferredInput = plan.normalized.inputShape then
              .ok ⟨plan, { isLiteralAxisAssignmentValid_eq_true := hLiteral
                           inferredInput_eq := hInput
                           outputShape_eq := rfl }, hKind⟩
            else
              .error
                { code := .invariantFailed
                  message := "the resolved axis lengths do not reconstruct the input shape"
                  span := pattern.left.span }
          else
            .error
              { code := .invariantFailed
                message := "an anonymous axis does not keep its literal length"
                span := pattern.span }
    else
      .error
        { code := .unusedAxisLength
          message := "a supplied axis length is not used by the transformation"
          span := pattern.span }
  else
    .error
      { code := .duplicateAxisLength
        message := "an axis length was supplied more than once"
        span := pattern.span }

end TorchLean.Einops
