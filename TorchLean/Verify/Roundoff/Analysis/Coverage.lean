/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.Roundoff.Analysis.Coverage.Analysis

/-!
# Roundoff coverage of registered operators

`#roundoff_coverage family := operator, ...` runs `roundoff` on every route of the declarations it
is given, as `TorchLean.Verify.Roundoff.Analysis.Routes` reads them from their code, and
records the outcome of each. A registered operator may also be listed with some attributes fixed, as
`TorchLean.Op.reduce (order := Tensor.ReduceOrder.pairwise)`: it then has its routes once more with
those attributes the given terms, named after them and the route (`order .pairwise sum forward`). An
entry may also name a definition it awaits a numerical rule for, as `TorchLean.Op.mulDivJet (k := 2)
awaiting TorchLean.Numeric.QuotientArithmetic.rational`: while no rule mentions that definition, a
route that applies it, directly or through the definitions it uses, is recorded as unsupported
without being analyzed (`coverOperator.awaitedUnsupported?`), since the analysis could only unfold
the definition. The entry `every M` lists the public definitions of the imported modules `M` and
under it whose value is the scalar or a tensor, and that no earlier coverage has recorded
(`moduleFunctions`). It fails with an error when a module whose source lies under `M` in the package
is not imported (`unimportedModules`). A route that applies an already registered operator
specification to local variables shares that specification's outcome.

Each route is analyzed universally over the declaration's shapes and parameters, at one
coordinate of the tensor or at the scalar it computes, for a configured scalar over an arbitrary
format with the hypothesis that the format is IEEE, once for an absolute bound and once for a
mixed bound. A reduction order is the left fold, unless the entry fixes the attribute. The theorem
keeps an instance or a hypothesis of the route, such as the scalar's storage or the hypothesis that
the format is IEEE, only where its statement or proof uses it (`dropUnused`): one without the IEEE
hypothesis holds at every format, the float8 formats whose encodings are not IEEE included. A
successful analysis is declared as a theorem named after the declaration it bounds,
`TorchLean.Roundoff.<declaration>.<route>_<kind>` (`theoremName`), unless the theorem of an earlier
route, in this module or one it imports, has the same statement: the route then records that
theorem (`sameStatement?`), so identical routes, such as the two gradients of `add` or an operator
and the tensor function it applies, share one theorem. Within one command the analyses are
memoized: a route with the same computation and contracts as an earlier route, at the same scalar
and mode, is not analyzed again and records the earlier outcome (`Analyses`). The premises of a
theorem are classified as finite inputs, finite intermediate values, range conditions on inputs,
conditions on computed values and others. A theorem whose budget or reference decodes a computed
value, or whose proof uses an enclosure in place of a rounding theorem, is recorded with that
caveat: it holds, but it is not an a priori bound.

A route that reads an index, an integer word or a Boolean, such as the indices of a sort or a
comparison (`Observation`), is read exactly instead (`coverDiscrete`). Its theorem,
`TorchLean.Roundoff.<declaration>.<route>_exact`, says that the entry is the one computed from the
real values of the inputs, under the hypothesis that the inputs it reads are finite where the proof
uses it: between finite configured values, between finite native `Float32` values (whose real
values are those of their binary32 imports), and between any rounded reals, a comparison or a
classification is the one of their real values (`Discrete`). The record of the mixed mode is the
absolute one. A selection of two indices that an ordered fold applies partially
(`ReduceOrder.pick`) is read as its definition, so that the reading compares the entries
themselves.

A configured route whose analysis exceeds the heartbeat budget of a declaration is analyzed once
more when the operations its definitions call have propagation theorems. A route whose first
analysis succeeds is not analyzed again and keeps its theorem. A propagation theorem is the analysis
of a route of such an operation, found within two levels of tensor-returning definitions, under the
hypothesis that each input tensor or scalar lies within real budgets of real references, so that its
reference reads those references instead of the input. An input tensor that its statement reads at
one coordinate only, as `TorchLean.Normalization.normalizedFibers` reads its scale and shift at the
broadcast position of the output coordinate, is bounded at that coordinate alone, with a real
reference and real budgets (`localizeBounds`); one read at several coordinates, or otherwise, keeps
its bound at every coordinate. The second analysis applies these
theorems as rules and supplies their hypotheses from the analysis of the arguments. A proof that
takes one of them from its own conditions, as `roundoff` binds the premises it does not discharge,
is rejected. The second analysis and the reading of its proof each have a heartbeat budget of their
own.
The propagation theorems and auxiliary lemmas a proof uses, directly or through those it keeps, are
declared with it. A propagation theorem whose statement an earlier one has, generated in the module
or declared in it or in one it imports, is not declared again: the composite applies the earlier
one (`recordPropagation`), whose own arms and primitive theorems it reads, as the declaring module
recorded them (`propagationExtension`). Its record names the propagation theorems, inherits their
primitive theorems and says whether its reference decodes a computed value.
`#roundoff_propagation mode := operation, ...` declares the propagation theorems of every
configured route of the listed operations in one mode, absolute or mixed, outside any composite,
each unless an earlier one has its statement.

A declaration may take functions over the scalar, such as the fields of the operator specifications
that `TorchLean.VJPOp.compose` composes, or the fields of a capability instance the scalar does not
provide, such as the `InverseTrig` of `TorchLean.Tensor.atan2`. A route that applies one is analyzed
under a contract for it: a real model, a domain on the arguments' real values and budgets, each a
variable of the theorem, and the hypothesis that at finite arguments in the domain its result is
finite with mixed error `(u, η)` against the model, or in absolute analysis differs from the model
by at most `ε`. Its arguments are scalars, tensors, vectors `ι → α` and pairs of these, read at
each coordinate and part, and data without the scalar, such as the exponent of `Frexp.ldexp` or the
function and the derivative orders of `SpecialFunctions.deriv`, which the model and the domain
take unchanged and on which the types of later arguments may depend. Mixed analysis reads the
hypothesis as it reads a generated theorem. The theorem keeps the contracts its proof uses. They
are recorded as the premise class `function contract`, and the conditions on their domains as
`contract domain`. Such a theorem holds for every function that meets its contract and says nothing
about one that does not. A native `Float32` route reads the arguments and results of a contract
through their binary32 imports, and a rounded FP32 route through `NF.val`, with no finiteness
premise: a rounded real is a real number. The functions of Lean's `Float32` that call the host's C
library, such as `Float32.exp`, are opaque constants, and a native route that applies one is
analyzed under its contract too, with the real function it computes as the fixed model
(`hostFunctions`): its domain and budgets stand for the accuracy that the host library documents.

A command first runs without analyzing anything, recording the routes it would analyze, and then
analyzes them in that order (`Prefetch`): a route of a scalar and mode that the command has analyzed
a route of in its own thread takes an analysis started in a task of its own ahead of it, at most
`analysesAhead` at a time, from the environment the command had then. The route adopts the
declarations, messages and traces of that analysis as if it had run in the command's thread
(`adoptAnalysis`). The analyses run in parallel, each counting the recursion depths it caught on
its own, so that what it keeps does not depend on the others; the second analyses of the routes
over the heartbeat budget, and those of native routes without the host contracts, run in the
command's thread.

Each analysis is recorded for later builds of the module, in the directory `roundoff-routes` of the
build (`saveRecord`): one that finds a theorem with the statement and proof of the theorem, the
declarations of the module that these use and what is found of the theorem but its printed reference
(`Description`), and a route that gets no theorem, as its analysis found none or the theorem found
could not be declared, with its status and reason. A later build takes the record of a route
instead of analyzing it again when the record has the route's computation and the key of what it
records (`lookupRecord`). The key of a theorem (`recordKey`) is the Lean version, the
content hashes of what the module loads of the imported modules other than TorchLean's and of those
of TorchLean under `TorchLean.Verify.Roundoff` (FloatLib, Mathlib, the rules and the code of
this analysis), which an edit of their documentation keeps, the meaning of the definitions of
TorchLean and FloatLib the computation uses, with their reducibility and the names of their
binders, the names of the rules registered and the options, among them `torchlean.compiledCoverage`,
which
`-K compiledCoverage=true` sets, so that a compiled analysis and an interpreted one never take each
other's records (each replaces the other's). The kernel checks the theorem of a record, and a record
that no longer checks gives way to an analysis, so this key may leave out some of what decides the
route, such as a simplification lemma or an instance of TorchLean outside these modules. Nothing
checks a failure, so its key also holds what else the search reads (`searchInputs`): the statements
of the registered rules, the registered extensions of the analysis, the propagation theorems of this
module and of the modules it imports, what FloatLib's analysis reads to prepare its rules
(`rulesHash`: the unification hints, the changes to the instance table, the `@[csimp]` rules and
the reducibility this module gives to a declaration), and the entries of the default simplification
set, the congruence lemmas and the instances, with their priorities, wherever they are registered,
each with its meaning when this module or one of TorchLean's modules outside
`TorchLean.Verify.Roundoff` declares it. A recorded failure spares a search. What the key does
not hold, such as another kind of registration (a default instance, a simproc, a `positivity`
extension) or a limit an analysis reached (the heartbeats it spends, which depend on what earlier
analyses left in caches, or the recursion depth), can leave a route without the theorem a fresh
analysis would find, or with the status (`unsupported` or `failed`) and reason of an earlier
analysis, until a build analyzes the route again; it never makes a statement stronger. Neither a
recorded failure nor a recorded theorem takes the macro scopes its analysis took, so a statement
analyzed later in the command can name its bound variables otherwise than in a build that analyzed
every route. With the environment variable `TORCHLEAN_ROUNDOFF_FRESH` set, no record is read. The
record of a route that the propagation theorems of its callees decide keeps those its proof applies:
an imported one by name, and one this module generated with its statement, proof and auxiliary
lemmas, which a later build declares before the route's theorem.

The analysis also uses the rules of thirteen modules in `Rules/`. `Tensor` has the tensor reads and
shape casts, `Softmax` the softmax reads, `OnlineSoftmax` the bounds of the online softmax schedule,
`Products` the replays of scaled products and `Movement` the data-movement reads. `Ordering` has the
cumulative products, extrema and sorts, `Reduction` the reductions and scatters, `Composite` the
composites along any axes and `Broadcast` the bounds on broadcast reductions at each backend.
`Convolution` has the convolution and pooling reads, `Literal` the literals, `Power` the powers and
`Elementwise` the elementwise reads, the exact integral roundings and the reads of the rounded
reals. It also uses the softmax normalization and pullback of
`TorchLean.Verify.Roundoff.Analysis.SoftmaxReplay`.

Native `Float32`, read into binary32 through `ExecFloat.Binary.ofFloat32`, and the rounded reals
`Rounded .binary32` are analyzed once each, for an absolute bound (`CoverageScalar.modes`).
The entries are stored in an environment extension, which the coverage check of
`scripts/checks/Library.lean` reads.
-/

public meta section

namespace TorchLean.Roundoff

open Lean Meta Elab Term Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff
  (caughtDepths conjuncts decodedValue? isFiniteness mentions normalizeRule primitiveRoundings
    primitiveEnclosures roundoffRules Session)

/-! ## Discrete routes -/

/-- The rules of a discrete reading (`Discrete`), with `>` and `≥` read as `<` and `≤`, a
selection of two indices as its definition and the reading of a tensor built from its
coordinates. -/
def discreteRules : Array Name :=
  #[``Discrete.decide_lt, ``Discrete.decide_le, ``Discrete.beq, ``Discrete.isNaN,
    ``Discrete.isInf, ``Discrete.decide_lt_val, ``Discrete.decide_le_val, ``Discrete.beq_val,
    ``Discrete.isNaN_val, ``Discrete.isInf_val, ``Discrete.decide_lt_native,
    ``Discrete.decide_le_native, ``Discrete.beq_native, ``Discrete.isNaN_native,
    ``Discrete.isInf_native, ``Discrete.pick_eq, ``gt_iff_lt, ``ge_iff_le, ``Tensor.get_ofCoordFn]

/-- The definitions of TorchLean, other than instances and projections, that compute a Boolean
and that `term` applies to a floating-point scalar, such as the comparisons of `Context` and the
order `Tensor.sortLE` of two entries, with the definitions of TorchLean of a Boolean that their
bodies use. A discrete reading unfolds them, so that its rules read the comparisons they make. -/
def comparisonDefinitions (term : Expr) : MetaM (Array Name) := do
  let environment ← getEnv
  -- A definition of TorchLean of a Boolean, other than an instance or a projection.
  let comparison? (constant : Name) : MetaM (Option DefinitionVal) := do
    unless constant.getRoot == `TorchLean && !constant.isInternal do return none
    let some (.defnInfo info) := environment.find? constant | return none
    if (← isInstance constant) || (← isProjectionFn constant) then return none
    forallTelescope info.type fun _ result => do
      return if (← whnfR result).isConstOf ``Bool then some info else none
  let applied ← IO.mkRef (#[] : Array DefinitionVal)
  discard <| Meta.transform term (pre := fun part => do
    let some constant := part.getAppFn.constName? | return .continue
    if (← applied.get).any (·.name == constant) then return .continue
    let some info ← comparison? constant | return .continue
    if ← part.getAppArgs.anyM fun argument => do isFloatScalar (← inferType argument) then
      applied.modify (·.push info)
    return .continue)
  let mut pending ← applied.get
  let mut found := pending.map (·.name)
  while let some info := pending.back? do
    pending := pending.pop
    for constant in info.value.getUsedConstants do
      if found.contains constant then continue
      let some used ← comparison? constant | continue
      found := found.push constant
      pending := pending.push used
  return found

/-- A comparison or classification of scalars of a backend in `term`, configured, native or
rounded, outside its proofs, or `none`. A proof, such as the bound of a list index, keeps the
comparisons of the term it was elaborated for, which do not change what the term computes. -/
def scalarComparison? (term : Expr) : MetaM (Option Expr) := do
  let term ← withoutProofs term
  let classifications := #[``ExecFloat.Binary.isNaN, ``ExecFloat.Binary.isInfinite,
    ``ExecFloat.Binary.isZero, ``Float32.isNaN, ``Float32.isInf, ``Float32.isFinite]
  let comparisons := #[``LT.lt, ``LE.le, ``GT.gt, ``GE.ge, ``BEq.beq, ``bne, ``Ord.compare, ``Eq,
    ``Ne, ``Algebraic.isNaN, ``Algebraic.isInf, ``Context.isGreater]
  (applicationsOf (classifications ++ comparisons) term).findM? fun application => do
    if classifications.any application.isAppOf then return true
    let some type := application.getAppArgs[0]? | return false
    isFloatScalar type

/-- Whether `type` may hold configured or native floating-point values (`hasFieldOf`): a tensor of
them, a function to them and a structure `Sample` with a field `value : Float32` do, though the
name `Sample` mentions none, and a type whose head is a variable may. A class holds none. -/
private def holdsValues (type : Expr) : MetaM Bool :=
  forallTelescope type fun _ result => do
    let result ← instantiateMVars result
    if (← isClass? result).isSome then return false
    let value (part : Expr) := part.isAppOf ``ExecFloat || part.isConstOf ``Float32
    pure (result.find? value).isSome <||> hasFieldOf scalarHead value true result

/-- The application or abstraction in `term`, outside its proofs, that uses a configured or native
floating-point value other than through its real value, or `none`. The values are those of the
variables `inputs` and of the variables that `term` binds. `ExecFloat.Binary.toReal` reads the
real value of a configured value, and of the binary32 import `ExecFloat.Binary.ofFloat32` of a
native one; a tensor or a structure of values is used through the entries and the fields that
`term` reads of it (`Tensor.get`, `Tensor.getFlat`, projections). A field of a value itself, such
as `Float32.toModel` or the code of a configured value, is its representation, a use other than
through its real value. The two zeros of a format have one real value, so a term with no such use
reads them alike. -/
def nonrealUse? (inputs : Array Expr) (term : Expr) : MetaM (Option Expr) := do
  let context ← getLCtx
  -- Whether `part` depends on a value: on an input or on a variable that `term` binds.
  let dependent (part : Expr) : Bool := part.hasAnyFVar fun id =>
    inputs.contains (.fvar id) || !context.contains id
  -- The argument of `application` whose real value, entry or field it reads.
  let read? (application : Expr) : MetaM (Option Nat) := do
    let some name := application.getAppFn.constName? | return none
    let arity := application.getAppNumArgs
    if name == ``ExecFloat.Binary.toReal then return some (arity - 1)
    if name == ``ExecFloat.Binary.ofFloat32 && arity ≥ 2 then return some (arity - 2)
    if (name == ``Tensor.get || name == ``Tensor.getFlat) && arity == 5 then return some 3
    let some field ← getProjectionFnInfo? name | return none
    if field.fromClass || arity != field.numParams + 1 then return none
    -- A field of a value itself, such as `Float32.toModel`, is its representation.
    let scalar ← scalarHead (← inferType (application.getArg! field.numParams))
    if scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 then return none
    return some field.numParams
  let found ← IO.mkRef none
  discard <| Meta.transform term (pre := fun part => do
    if (← found.get).isSome || !dependent part || (← isProof part) then return .done part
    match part with
    | .lam .. =>
      if ← lambdaTelescope part fun _ body => do
          pure (dependent body) <&&> holdsValues (← inferType body) then
        found.set part
        return .done part
      return .continue
    | .app .. =>
      let read ← read? part
      for position in [:part.getAppNumArgs] do
        let argument := part.getArg! position
        if read == some position || !dependent argument || (← isProof argument) then continue
        if ← holdsValues (← inferType argument) then
          found.set part
          return .done part
      return .continue
    | .proj _ _ record =>
      -- A field of a value itself, as `Float32.toModel` reads it, is its representation.
      let scalar ← scalarHead (← inferType record)
      if scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 then
        found.set part
        return .done part
      return .continue
    | _ => return .continue)
  found.get

/-- The exact reading of the discrete route `computation`: the theorem that the entry it reads is
the one computed from the real values of the inputs, under the hypothesis that each tensor and
scalar input of the configured or native scalar is finite where its proof uses it, with its proof
and the number of binders before that hypothesis. The reading rewrites with `discreteRules` and
unfolds the comparisons (`comparisonDefinitions`) and the tensor definitions it reaches, at most
four levels deep. A comparison or classification of scalars that no rule reads in the reals is the
error, and so is a use of a configured or native input other than through its real value
(`nonrealUse?`), such as its bits or the exponent of `frexp`. -/
def discreteTheorem (computation : Expr) : TermElabM (Except String (Expr × Expr × Nat)) :=
  lambdaTelescope computation fun arguments body => do
    -- The finiteness of a value of the configured or native scalar `type`.
    let finite? (type value : Expr) : MetaM (Option Expr) := do
      if type.isAppOf ``ExecFloat then
        return some (← mkEq (← mkAppM ``ExecFloat.Binary.isFinite #[value]) (mkConst ``Bool.true))
      if type.isConstOf ``Float32 then
        return some (← mkEq (mkApp (mkConst ``Float32.isFinite) value) (mkConst ``Bool.true))
      return none
    let mut premises := #[]
    for argument in arguments do
      let type ← scalarHead (← inferType argument)
      if let some premise ← finite? type argument then
        premises := premises.push premise
      else if type.isAppOfArity ``Tensor 3 then
        let scalar ← scalarHead type.getAppArgs[0]!
        let coordinate ← mkAppM ``Shape.Coord #[type.getAppArgs[1]!]
        let some premise ← withLocalDeclD `index coordinate fun index => do
            let some entry ← finite? scalar (← mkAppM ``Tensor.get #[argument, index]) |
              return none
            return some (← mkForallFVars #[index] entry) | continue
        premises := premises.push premise
    withLocalDeclsDND (premises.map (`hfinite, ·)) fun hypotheses => do
      let mut rules : SimpTheorems := {}
      for rule in discreteRules do rules ← rules.addConst rule
      for hypothesis in hypotheses do
        rules ← rules.add (.fvar hypothesis.fvarId!) #[] hypothesis
      let mut unfolded : NameSet := {}
      let mut result : Simp.Result := { expr := body }
      for round in [:4] do
        let definitions := ((← comparisonDefinitions result.expr) ++
          (← tensorDefinitions result.expr)).filter (!unfolded.contains ·)
        -- The rules apply at least once, also with nothing to unfold, as `beq_native` to `x == y`
        -- of `Float32`.
        if round > 0 && definitions.isEmpty then break
        for definition in definitions do
          rules ← rules.addDeclToUnfold definition
          unfolded := unfolded.insert definition
        let context ← Simp.mkContext (simpTheorems := #[rules, ← getSimpTheorems])
          (congrTheorems := ← getSimpCongrTheorems)
        result ← result.mkEqTrans (← simp result.expr context).1
      if let some residue ← scalarComparison? result.expr then
        return .error s!"roundoff: no exact rule reads `{← ppExpr residue}` in the reals"
      let inputs ← arguments.filterM fun argument => do
        pure !(← argument.fvarId!.getBinderInfo).isInstImplicit <&&>
          holdsValues (← inferType argument)
      if let some use ← nonrealUse? inputs result.expr then
        return .error s!"roundoff: `{← ppExpr use}` uses an input other than through its real value"
      let proof ← instantiateMVars (← result.getProof)
      let conclusion ← mkEq body result.expr
      -- The hypotheses the proof uses are one condition, their conjunction. A proof inside the
      -- reading, such as the bound of a list index, may use them too.
      let used := hypotheses.filter fun hypothesis =>
        proof.containsFVar hypothesis.fvarId! || conclusion.containsFVar hypothesis.fvarId!
      if used.isEmpty then
        return .ok (← mkForallFVars arguments conclusion, ← mkLambdaFVars arguments proof,
          arguments.size)
      let types ← used.mapM fun hypothesis => inferType hypothesis
      let condition := types.pop.foldr mkAnd types.back!
      withLocalDeclD `hfinite condition fun hypothesis => do
        let mut rest := hypothesis
        let mut parts := #[]
        for _ in [:used.size - 1] do
          parts := parts.push (← mkAppM ``And.left #[rest])
          rest ← mkAppM ``And.right #[rest]
        let proof := proof.replaceFVars used (parts.push rest)
        let conclusion := conclusion.replaceFVars used (parts.push rest)
        let binders := arguments.push hypothesis
        return .ok (← mkForallFVars binders conclusion, ← mkLambdaFVars binders proof,
          arguments.size)

/-- Analyze the discrete route `computation` (`discreteTheorem`), declare its theorem as `name`
unless the theorem of an earlier route has its statement (`sameStatement?`), and describe the
outcome. The theorem keeps the implicit arguments, instances and hypotheses of the computation
only where its statement or proof uses them (`dropUnused`), so a theorem whose values are Booleans
or indices takes no format, storage plan or code. -/
def coverDiscrete (entry : CoverageEntry) (computation : Expr) (name : Name) (ref : Syntax) :
    TermElabM CoverageEntry := do
  let saved ← saveState
  let outcome ← tryCatchRuntimeEx (Except.ok <$> do
      match ← discreteTheorem computation with
      | .error reason => return Except.error reason
      | .ok (type, proof, arity) =>
        let optional ← lambdaTelescope computation fun arguments _ =>
          optionalArguments arguments
        let (proof, type, kept, _) ← dropUnused proof type arity optional
        if let some earlier ← sameStatement? type then return .ok (Sum.inl earlier)
        addDecl (.thmDecl { name, levelParams := [], type, value := proof })
        addDocStringCore name s!"Exact reading of the `{entry.routeText}` route of \
          `{entry.operator}` from the real values of its inputs, for the {entry.scalar} scalar, \
          generated by `#roundoff_coverage`.{(entry.route.map (·.sampleNote)).getD ""}"
        addDeclarationRangesFromSyntax name ref
        return .ok (Sum.inr (type, proof, kept.size)))
    (pure ∘ Except.error)
  match outcome with
  | .error error =>
    let reason ← failureReason error
    saved.restore
    return { entry with status := .failed, reason }
  | .ok (.error reason) =>
    saved.restore
    return { entry with status := .unsupported, reason }
  | .ok (.ok (.inl earlier)) => return entry.reusing earlier
  | .ok (.ok (.inr (type, proof, arity))) =>
    describeTheorem { entry with evidence := name, status := .conditional } arity type proof #[]

/-- Whether a numerical rule of the analysis mentions a constant that `p` holds of: a registered
`roundoff_rule`, a rounding law or exact operation of a registered extension, or an import of one
into it. -/
def coverOperator.awaitedUnsupported?.isMentionedByRule (p : Name → Bool) : CoreM Bool := do
  let environment ← getEnv
  let extension ← Roundoff.extension
  let rules := roundoffRules.getState environment ++ extension.roundings.map (·.2) ++
    extension.exactOperations.map (·.1)
  return extension.imports.any (p ·.target) || rules.any fun rule =>
    (environment.find? rule).any fun info => (info.type.find? (·.constName?.any p)).isSome

/-- The outcomes of the routes one `#roundoff_coverage` command has analyzed, by `AnalysisKey`. -/
abbrev Analyses := IO.Ref (Std.HashMap AnalysisKey CoverageEntry)

/-- A route that a `#roundoff_coverage` command analyzes: its key, the arguments of `coverRoute`
its analysis reads, and the syntax it is reported at. -/
structure PlannedAnalysis where
  /-- The route's key in `Analyses`. -/
  key : AnalysisKey
  /-- The computation, under its contracts. -/
  computation : Expr
  /-- Whether the analysis is mixed. -/
  mixed : Bool
  /-- The positions of the contract binders. -/
  added : Array Nat
  /-- The positions and labels of the contract hypotheses. -/
  hypotheses : Array (Nat × String)
  /-- The syntax of the command's entry. -/
  ref : Syntax
  /-- The name of the route's theorem. -/
  name : Name

/-- The number of analyses that a `#roundoff_coverage` command runs in tasks of their own ahead of
its routes. It is fixed, as the environment each one starts from depends on it. -/
def analysesAhead : Nat := 8

/-- The analyses of one `#roundoff_coverage` command that run in tasks of their own ahead of their
routes: those not started yet, in the command's order, and those started and not yet taken by
their route, by key. An analysis starts once the command has analyzed a route of its scalar and
mode in its own thread, so that it finds the rules that analysis prepared (`Session.prepare`) and
the equations it realized, and at most `analysesAhead` are started at a time. -/
structure Prefetch where
  /-- The analyses not started yet, in the command's order. -/
  pending : Array PlannedAnalysis := #[]
  /-- The analyses started and not yet taken by their route. -/
  started : Std.HashMap AnalysisKey (Task (Except Exception TaskAnalysis)) := {}
  /-- The scalars and modes of the routes analyzed in the command's own thread. -/
  prepared : Array (String × Bool) := #[]

/-- Record that the command analyzed a route of the scalar and mode `inline?`, if any, in its own
thread, and start (`startAnalysis`) the first pending analyses of scalars and modes so analyzed
whose outcomes neither `analyses` holds nor an earlier build recorded (`lookupRecord`), while fewer
than `analysesAhead` are started. -/
def startAnalyses (prefetch : IO.Ref Prefetch) (analyses : Analyses) (records : Records)
    (inline? : Option (String × Bool)) : CommandElabM Unit := do
  let state ← prefetch.get
  let state := match inline? with
    | some kind => if state.prepared.contains kind then state
      else { state with prepared := state.prepared.push kind }
    | none => state
  let done ← analyses.get
  let (started, pending) ← liftTermElabM <| state.pending.foldlM (init := (state.started, #[]))
    fun (started, pending) planned => do
      if done.contains planned.key || started.contains planned.key then
        return (started, pending)
      if (← lookupRecord records planned.name planned.key).found?.isSome then
        return (started, pending)
      let prepared := state.prepared.contains (planned.key.1, planned.mixed)
      unless prepared && started.size < analysesAhead do return (started, pending.push planned)
      return (started.insert planned.key (← startAnalysis planned.computation planned.mixed
        planned.added planned.hypotheses planned.ref), pending)
  prefetch.set { state with pending, started }

/-- Whether `computation` uses the constant `awaited`, directly or through the values of the
definitions it uses. The search is breadth first, so that a near use is found before the
definitions of the scalar's arithmetic are expanded. -/
def coverOperator.awaitedUnsupported?.isConstantUsed (computation : Expr) (awaited : Name) :
    CoreM Bool := do
  let environment ← getEnv
  let mut queue := computation.getUsedConstants
  let mut reached : NameSet := queue.foldl (·.insert ·) {}
  let mut index := 0
  while index < queue.size do
    let constant := queue[index]!
    index := index + 1
    if constant == awaited then return true
    let some (.defnInfo info) := environment.find? constant | continue
    for used in info.value.getUsedConstants do
      unless reached.contains used do
        reached := reached.insert used
        queue := queue.push used
  return false

/-- The reason the route `computation` of an entry awaiting a numerical rule for `awaited` is
unsupported, without its analysis: no numerical rule mentions `awaited`
(`coverOperator.awaitedUnsupported?.isMentionedByRule`), and the route applies it
(`coverOperator.awaitedUnsupported?.isConstantUsed`), so the analysis could read it only by
unfolding it. -/
def coverOperator.awaitedUnsupported? (awaited : Name) (computation : Expr) :
    CoreM (Option String) := do
  if ← coverOperator.awaitedUnsupported?.isMentionedByRule (· == awaited) then return none
  unless ← coverOperator.awaitedUnsupported?.isConstantUsed computation awaited do return none
  return some s!"roundoff: not analyzed: the route applies `{awaited}`, which no numerical rule \
    mentions, and its `#roundoff_coverage` entry awaits a rule for it"

/-- Analyze every route of `operator` for every backend and mode, and record each. A route that
applies a registered operator specification to local variables is recorded with that
specification's outcome instead of being analyzed again, and so is one whose computation is that of
a route in `analyses`, with that route's outcome. Every route is analyzed under the contracts of
the functions its variables supply, and a native route also under those of the `hostFunctions`,
unless it fails under them only. A route that applies `awaited?` is recorded unsupported without an
analysis while no rule mentions it (`coverOperator.awaitedUnsupported?`). A discrete route is read
exactly (`coverDiscrete`), once for both modes. The attributes in `fixed` are the given terms. A
route takes the analysis that `prefetch` started for it, if any, and otherwise the outcome that an
earlier build recorded for it (`lookupRecord`), if any; it records the outcome of its analysis.
With `plan?`, no route is analyzed or read: each is recorded as conditional, and pushed to `plan?`
unless it is discrete or recorded unsupported for `awaited?`. -/
def coverOperator (family operator : Name) (ref : Syntax) (analyses : Analyses)
    (records : Records) (prefetch : IO.Ref Prefetch)
    (plan? : Option (IO.Ref (Array PlannedAnalysis)))
    (fixed : Array (Name × Term) := #[]) (awaited? : Option Name := none) :
    CommandElabM Unit := do
  let record (entry : CoverageEntry) := modifyEnv (coverageExtension.addEntry · entry)
  for backend in #[CoverageScalar.configured, .native, .rounded] do
    let base : CoverageEntry :=
      { family, operator, scalar := backend.label, mode := "", status := .unsupported }
    let outcome ← liftTermElabM <|
      tryCatchRuntimeEx (Except.ok <$> operatorRoutes backend operator fixed)
        (pure ∘ Except.error)
    match outcome with
    | .error error =>
      record { base with status := .failed, reason := ← liftTermElabM (failureReason error) }
    | .ok none => record { base with reason := "the scalar type is fixed" }
    | .ok (some #[]) => record { base with reason := "its definition records no readable tensor" }
    | .ok (some routes) =>
      for route in routes do
        -- Each route is analyzed in a metavariable context of its own, so a universe that the
        -- route leaves open, as one of a type other than the scalar's, is fixed at 0.
        let route := { route with
          computation := route.computation.replaceLevel fun | .mvar _ => some .zero | _ => none }
        let awaitedReason? ← match awaited? with
          | some awaited =>
            liftCoreM (coverOperator.awaitedUnsupported? awaited route.computation)
          | none => pure none
        for mixed in backend.modes do
          let mode := if mixed then "mixed" else "absolute"
          let entry := { base with route := some route.name, mode }
          let recorded := coverageExtension.getState (← getEnv)
          let link? := route.link?.filter (·.1 != operator)
          let linked := link?.bind fun (target, targetRoute) =>
            recorded.find? fun previous =>
              previous.operator == target && previous.route == some targetRoute &&
                previous.scalar == entry.scalar && previous.mode == entry.mode
          match linked, awaitedReason? with
          | some previous, _ =>
            record { previous with family, operator, route := some route.name, link? }
          | none, some reason => record { entry with reason }
          | none, none =>
            if route.observation != .real then
              -- The exact reading does not depend on the mode: the mixed one is the absolute one.
              if mixed then
                if let some absolute := recorded.findRev? fun previous =>
                    previous.operator == operator && previous.route == some route.name &&
                      previous.scalar == entry.scalar && previous.mode == "absolute" then
                  record { absolute with mode }
                  continue
              if plan?.isSome then
                record { entry with status := .conditional }
                continue
              record (← liftTermElabM <| withRef ref <| coverDiscrete entry route.computation
                (theoremName operator (exactSuffix route.name backend)) ref)
              continue
            let name :=
              theoremName operator (theoremSuffix route.name backend mixed)
            let cover (hosted : Bool) := do
              -- The contracts are bound apart, so that the analysis keeps its own heartbeat budget.
              let (computation, added, hypotheses) ← liftTermElabM <|
                withContracts backend route.computation mixed
                  (fun computation added hypotheses => pure (computation, added, hypotheses)) hosted
              let key := (entry.scalar, mixed, computation, added, hypotheses)
              if let some earlier := (← analyses.get)[key]? then return entry.reusing earlier
              if let some plan := plan? then
                plan.modify (·.push { key, computation, mixed, added, hypotheses, ref, name })
                let planned := { entry with status := .conditional }
                analyses.modify (·.insert key planned)
                return planned
              let started? ← prefetch.modifyGet fun state =>
                (state.started[key]?, { state with started := state.started.erase key })
              let lookup ← liftCoreM <| lookupRecord records name key
              let recorded? := if started?.isSome then none else lookup.found?.map (·.outcome)
              let (covered, recording?) ← liftTermElabM <| withRef ref <|
                coverRoute entry computation mixed name ref added hypotheses started? recorded?
              if let (some file, some outcome) := (lookup.file?, recording?) then
                try saveRecord file { key := lookup.keyOf outcome, computation, outcome }
                catch _ => pure ()
              analyses.modify (·.insert key covered)
              -- A recorded route prepares nothing for the analyses started after it.
              startAnalyses prefetch analyses records
                (if started?.isNone && recorded?.isNone then some (entry.scalar, mixed) else none)
              return covered
            let covered ← cover true
            -- A native route that the host contracts take past an unread host function to a
            -- failure, such as the heartbeat budget, keeps its outcome without those contracts.
            if (backend matches .native) && covered.status == .failed then
              let bare ← cover false
              if bare.status != .failed then
                record { bare with reason := s!"{bare.reason}; under the contracts of the \
                  host functions: {covered.reason}" }
                continue
            record covered

/-- The public definitions of the imported modules `root` and under it that return a tensor or a
value of one of their type parameters, as the scalar of a generic function is (`isValueFunction`,
which selects their value routes), in name order. Instances, projections, auxiliary declarations
and the declarations that an earlier `#roundoff_coverage` has recorded, in this module or one it
imports, are left out. -/
def moduleFunctions (root : Name) : CommandElabM (Array Name) := do
  let env ← getEnv
  let recorded := coverageExtension.getState env
  let mut found := #[]
  for (name, info) in env.constants.map₁ do
    unless info matches .defnInfo _ do continue
    let some index := env.getModuleIdxFor? name | continue
    unless root.isPrefixOf env.header.moduleNames[index.toNat]! do continue
    if isPrivateName name || name.isInternalDetail || isAuxRecursor env name ||
        isNoConfusion env name || isInstanceCore env name ||
        (env.getProjectionFnInfo? name).isSome || recorded.any (·.operator == name) then
      continue
    if ← liftTermElabM <| isValueFunction name then found := found.push name
  return found.qsort (·.toString < ·.toString)

/-- The modules `root` and under it whose sources lie in the package of the file being elaborated,
named by their paths, or none when that file's path does not end in its module's path, as for an
anonymous input. The package directory is that path without its module's path. -/
def sourceModules (root : Name) : CommandElabM (Option (Array Name)) := do
  let file ← getFileName
  let modulePath := System.mkFilePath ((← getMainModule).components.map (·.toString))
  let suffix := (modulePath.addExtension "lean").toString
  unless file.endsWith suffix do return none
  let directory := System.FilePath.mk (file.dropEnd suffix.length).toString /
    System.mkFilePath (root.components.map (·.toString))
  let mut modules := #[]
  if ← (directory.addExtension "lean").pathExists then modules := modules.push root
  if ← directory.isDir then
    for path in ← directory.walkDir do
      if path.extension == some "lean" then
        let relative := System.FilePath.mk
          ((path.withExtension "").toString.drop (directory.toString.length + 1)).toString
        modules := modules.push (relative.components.foldl Name.str root)
  return some (modules.qsort Name.lt)

/-- The modules under `root` with sources in the package of the file being elaborated
(`sourceModules`) that it does not import, directly or not. `every root` fails with an error
while there is one, since `moduleFunctions` sees the imported modules only. -/
def unimportedModules (root : Name) : CommandElabM (Array Name) := do
  let imported := (← getEnv).header.moduleNames
  return ((← sourceModules root).getD #[]).filter (!imported.contains ·)

/-- An entry of `#roundoff_coverage`: a declaration or a registered operator with some attributes
fixed, as `Op.reduce (order := Tensor.ReduceOrder.pairwise)`, either of them awaiting a numerical
rule for a definition, as `Op.mulDivJet (k := 2) awaiting Numeric.QuotientArithmetic.rational`, or
`every M`,
the declarations `moduleFunctions M` finds. -/
syntax roundoffCoverageTargetStx := (&"every " ident) <|>
  (ident (" (" ident " := " term ")")* (&" awaiting " ident)?)

/-- `#roundoff_coverage family := operator, ...` analyzes every route of each registered operator
with `roundoff` and records the outcome, by family. An operator listed with fixed attributes has
those routes again with the attributes fixed, one awaiting a numerical rule for a definition records
the routes that apply it unsupported, without their analysis, while no rule mentions it
(`coverOperator.awaitedUnsupported?`), and `every M` stands for each scalar or tensor function of
the modules `M` and those under it (`moduleFunctions`), which must all be imported
(`unimportedModules`). -/
syntax (name := roundoffCoverageStx) "#roundoff_coverage"
    (ppLine ident " := " roundoffCoverageTargetStx,+)+ :
  command

@[command_elab roundoffCoverageStx, inherit_doc roundoffCoverageStx]
def elabCoverage : CommandElab
  | `(#roundoff_coverage $[$families := $entries,*]*) => do
    let prefetch ← IO.mkRef ({} : Prefetch)
    let records ← liftCoreM Records.ofBuild
    let run (plan? : Option (IO.Ref (Array PlannedAnalysis))) : CommandElabM Unit := do
      let analyses ← IO.mkRef {}
      for family in families, group in entries do
        for entry in group.getElems do
          -- One `if let` for each alternative of `roundoffCoverageTargetStx`: a `match` over the
          -- two quotations recognises the first alternative only.
          if let `(roundoffCoverageTargetStx| every $root:ident) := entry then
            let unimported ← unimportedModules root.getId
            unless unimported.isEmpty do
              throwErrorAt root "`every {root.getId}` sees the imported modules only, and these \
                modules under it are not imported: {unimported}"
            let names ← moduleFunctions root.getId
            if names.isEmpty then
              throwErrorAt root "no imported module under {root.getId} has such a function"
            for name in names do
              coverOperator family.getId name entry analyses records prefetch plan?
          else if let `(roundoffCoverageTargetStx| $operator:ident $[ ($names := $values)]*
              $[awaiting $awaited?]?) := entry then
            let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo operator
            let awaited? ← awaited?.mapM (liftCoreM <| realizeGlobalConstNoOverloadWithInfo ·)
            coverOperator family.getId name entry analyses records prefetch plan?
              (names.map (·.getId) |>.zip values) awaited?
          else throwUnsupportedSyntax
    -- The command runs once without analyses, recording the routes it would analyze and leaving
    -- nothing else behind, and then with them, started ahead of their routes (`Prefetch`).
    let plan ← IO.mkRef #[]
    let saved ← get
    run plan
    set saved
    prefetch.set { pending := ← plan.get }
    run none
  | _ => throwUnsupportedSyntax

/-- Declare, as `TorchLean.Roundoff.<callee>.<route>_<kind>_of_input_bounds`, the propagation
theorem (`propagationTheoremOf`) of every configured route of `callee` in this mode, after the
propagation theorems its proof applies, unless an earlier one has its statement
(`recordPropagation`), which is declared instead if it is not yet, and then nothing the analysis
added is kept. A route whose theorem an analysis earlier in this module generated, as an arm of a
composite, is not analyzed again: that theorem is declared if it is not yet. Nor is one whose
theorem an imported module declared: that theorem is applied (`recordDeclared`), as the analysis of
a composite applies it (`calleePropagations`). Each analysis has a heartbeat budget of its own, and
one that fails is an error. -/
def declarePropagations (callee : Name) (mixed : Bool) (ref : Syntax) : TermElabM Unit := do
  let routes ← withCurrHeartbeats do
    return (← operatorRoutes .configured callee).filter (!·.isEmpty)
  let some routes := routes | throwError "roundoff: {callee} has no configured routes"
  for route in routes do
    let name := theoremName callee (propagationSuffix route.name mixed)
    -- The analysis of a composite earlier in this module may have generated it as an arm.
    if let some earlier ← propagationTheorem? name then
      restorePropagations ((← propagationClosure #[earlier.proof] earlier.auxiliary).push name)
      continue
    if (← getEnv).contains name then
      -- An imported module declared this route's propagation theorem: apply it.
      unless (propagationExtension.getState (← getEnv)).any (·.name == name) do
        throwErrorAt ref "roundoff: {name} is declared, but not as a propagation theorem"
      recordDeclared name
      continue
    let base ← getEnv
    let generated ← withCurrHeartbeats <|
      propagationTheoremOf base route mixed
    let applied ← recordPropagation name generated
    if applied != name then
      -- The earlier theorem is applied instead, so nothing this analysis added is kept.
      setEnv base
      let some earlier ← propagationTheorem? applied |
        throwError "roundoff: no propagation theorem {applied}"
      restorePropagations ((← propagationClosure #[earlier.proof] earlier.auxiliary).push applied)
      continue
    restorePropagations (← propagationClosure #[generated.proof] generated.auxiliary)
    restoreDeclarations generated.auxiliary
    addDecl (.thmDecl { name, levelParams := [], type := generated.type, value := generated.proof })
    modifyEnv (propagationExtension.addEntry · (generated.toDeclaredPropagation name))
    addDocStringCore name "Error bound of a route of an operation under the hypothesis that each \
      input lies within real budgets of real references: a propagation theorem declared by \
      `#roundoff_propagation`."
    addDeclarationRangesFromSyntax name ref

/-- `#roundoff_propagation mode := operation, ...` declares, under `TorchLean.Roundoff.<operation>`,
the propagation theorems of every configured route of each operation in `mode`, `absolute` or
`mixed`, as the second analysis of a composite declares those of its callees
(`calleePropagations`), each unless an earlier one has its statement. -/
syntax (name := roundoffPropagationStx) "#roundoff_propagation"
    (ppLine ident " := " ident,+)+ : command

@[command_elab roundoffPropagationStx, inherit_doc roundoffPropagationStx]
def elabPropagation : CommandElab
  | `(#roundoff_propagation $[$modes := $groups,*]*) => do
    for mode in modes, group in groups do
      let mixed ← match mode.getId with
        | `absolute => pure false
        | `mixed => pure true
        | _ => throwErrorAt mode "#roundoff_propagation: the mode is `absolute` or `mixed`"
      for operation in group.getElems do
        let callee ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo operation
        liftTermElabM <| withRef operation <| declarePropagations callee mixed operation
  | _ => throwUnsupportedSyntax

end TorchLean.Roundoff
