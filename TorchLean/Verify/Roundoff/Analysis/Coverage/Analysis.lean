/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.Roundoff.Analysis.Coverage.Statements

/-!
# Analysis, composition and recorded routes of the roundoff coverage analysis

The analysis of one route of `#roundoff_coverage`
(`TorchLean.Verify.Roundoff.Analysis.Coverage`) on the statements of
`TorchLean.Verify.Roundoff.Analysis.Coverage.Statements`: the proof the analysis generates
(`generateProof`), the composition of a route from the propagation theorems of its callees, and the
records of what the analyses found, theorems and failures, which a later build of the module takes
instead of analyzing the route again (`lookupRecord`, `coverRoute`).
-/

public meta section

namespace TorchLean.Roundoff

open Lean Meta Elab Term Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff
  (caughtDepths conjuncts decodedValue? isFiniteness mentions normalizeRule primitiveRoundings
    primitiveEnclosures roundoffRules rulesHash Session)

/-! ## Analysis -/

/-- The proof `roundoff_proof%` generates for `computation`, in mixed mode or not. The
elaboration records no info trees: nothing in the source corresponds to the generated terms. -/
def generateProof (computation : Expr) (mixed : Bool) : TermElabM Expr :=
  withEnableInfoTree false do
    let term ← exprToSyntax computation
    let generated ← if mixed then `(roundoff_proof% mixed $term) else `(roundoff_proof% $term)
    let proof ← withoutErrToSorry <| elabTerm generated none
    synthesizeSyntheticMVarsNoPostponing
    instantiateMVars proof

/-- The message of a failed analysis on one line. -/
def failureReason (error : Exception) : TermElabM String := do
  if error.isMaxHeartbeat then
    return "the analysis exceeded the default heartbeat budget of a declaration"
  let text ← error.toMessageData.toString
  return " ".intercalate (text.splitOn "\n" |>.map (·.trimAscii.toString) |>.filter (· ≠ ""))

/-- The last component of the name of a route's theorem: `forward_error` and
`forward_mixedError` for the configured scalar, `forward_nativeError` and `forward_roundedError`
for the other scalars, after the route's identifier words (`RouteName.identifierWords`), as
`blocked_forward_error`. -/
def theoremSuffix (route : RouteName) (backend : CoverageScalar) (mixed : Bool) : Name :=
  let kind := match backend, mixed with
    | .configured, false => "error"
    | .configured, true => "mixedError"
    | .native, _ => "nativeError"
    | .rounded, _ => "roundedError"
  .mkSimple ("_".intercalate (route.identifierWords ++ [kind]))

/-- The last component of the name of a discrete route's theorem: `indices_exact` for the
configured scalar, and `indices_nativeExact` and `indices_roundedExact` for the other scalars. -/
def exactSuffix (route : RouteName) (backend : CoverageScalar) : Name :=
  let kind := match backend with
    | .configured => "exact"
    | .native => "nativeExact"
    | .rounded => "roundedExact"
  .mkSimple ("_".intercalate (route.identifierWords ++ [kind]))

/-! ## Composition -/

/-- The name of the propagation theorem of `route` in this mode, with the same kinds as
`theoremSuffix`: `value_error_of_input_bounds` or `value_mixedError_of_input_bounds`. -/
def propagationSuffix (route : RouteName) (mixed : Bool) : Name :=
  .mkSimple ("_".intercalate (route.identifierWords ++ [if mixed then "mixedError" else "error"]) ++
    "_of_input_bounds")

/-- The name of the theorem `suffix` about `declaration`: `TorchLean.Roundoff`, the name of
`declaration` less its root `TorchLean`, and `suffix`, as `TorchLean.Roundoff.Op.exp.forward_error`
for `forward_error` of `TorchLean.Op.exp`. It depends only on the declaration, never on the module
or namespace that runs `#roundoff_coverage`. -/
def theoremName (declaration suffix : Name) : Name :=
  `TorchLean.Roundoff ++ declaration.replacePrefix `TorchLean .anonymous ++ suffix

/-- The record of the first route recorded by `#roundoff_coverage`, in this module or one it
imports, whose theorem's statement is `type`. -/
def sameStatement? (type : Expr) : CoreM (Option CoverageEntry) := do
  let environment ← getEnv
  return (coverageExtension.getState environment).find? fun entry =>
    (environment.find? entry.evidence).any (·.type == type)

/-- The record of the route `entry` that records the theorem of the earlier route `earlier`: the
operator, route, scalar and mode of `entry` with the theorem of `earlier` and the description
`describeTheorem` gave it from the proof of its declaring module, which a module importing it
cannot read. -/
def CoverageEntry.reusing (entry earlier : CoverageEntry) : CoverageEntry :=
  { earlier with
    family := entry.family, operator := entry.operator, route := entry.route,
    scalar := entry.scalar, mode := entry.mode, link? := entry.link? }

/-- Whether `type`, reduced by `reduce`, may have a part that is `holds`: it has one, it is a
function type whose result may, or it is an inductive type, other than those in `visited`, one of
whose constructors has a field whose type may. A structure `Box` with a field `get : Unit → Sample`
may, where `Sample` has a field `value : Float32`. A proposition has none. A type whose head is a
variable, such as the type `S` of a value `s : S`, may when `unknown`. A definition that does not
reduce, such as `Shape.Coord s` at a variable `s`, is read as having none. -/
partial def hasFieldOf (reduce : Expr → MetaM Expr) (holds : Expr → Bool) (unknown : Bool)
    (type : Expr) (visited : NameSet := {}) : MetaM Bool := do
  let type ← reduce type
  if (type.find? holds).isSome then return true
  if type.isForall then
    return ← forallTelescope type fun _ result => hasFieldOf reduce holds unknown result visited
  if ← isProp type then return false
  let .const name levels := type.getAppFn |
    return unknown && (type.getAppFn.isFVar || type.getAppFn.isMVar)
  if visited.contains name then return false
  let some (.inductInfo info) := (← getEnv).find? name | return false
  let parameters := type.getAppArgs.extract 0 info.numParams
  info.ctors.anyM fun constructor => do
    let fields ← inferType (mkAppN (mkConst constructor levels) parameters)
    forallTelescopeReducing fields fun fields _ => fields.anyM fun field => do
      hasFieldOf reduce holds unknown (← inferType field) (visited.insert name)

/-- Whether `type` may hold values of `scalar` (`hasFieldOf`, reducing by `whnf`), reading a type
whose head is a variable as holding none. -/
def isScalarContainingType (scalar type : Expr) (visited : NameSet := {}) : MetaM Bool :=
  hasFieldOf whnf (· == scalar) false type visited

/-- `computation` with, after each input that is a tensor over its scalar or a scalar, real
references and budgets (functions of the coordinate for a tensor) and the hypothesis `hinput`
that the input lies within them: `|toReal (input c) - inputReference c| ≤ inputError c` at every
coordinate, or in mixed analysis `MixedError (toReal (input c)) (inputReference c)
(inputRelative c) (inputAbsolute c)`, with the positions of these hypotheses among its binders.
There is none when another argument may hold values of the scalar (`isScalarContainingType`), such
as an optional tensor or a family of tensors, whose error it would not bound. -/
def withInputBounds (computation : Expr) (mixed : Bool) : MetaM (Option (Expr × Array Nat)) :=
  lambdaTelescope computation fun arguments body => do
    let observe := body.appFn!
    let scalar ← inferType body.appArg!
    let rec bind (index : Nat) (binders : Array Expr) (bounds : Array Nat) :
        MetaM (Option (Expr × Array Nat)) := do
      if h : index < arguments.size then
        let input := arguments[index]
        let binders := binders.push input
        let declaration ← input.fvarId!.getDecl
        let type ← instantiateMVars declaration.type
        if declaration.binderInfo.isInstImplicit || (← isProp type) ||
            !(← isScalarContainingType scalar type) then
          return ← bind (index + 1) binders bounds
        let whnfType ← whnfR type
        let tensor := whnfType.isAppOfArity ``Tensor 3 &&
          whnfType.getAppArgs[0]! == scalar
        unless tensor || type == scalar do return none
        -- A tensor is read at a coordinate, with the storage its type names. A scalar is its value.
        let read ← if tensor then do
            let get ← mkConstWithFreshMVarLevels ``Tensor.get
            let (parameters, _, _) ← forallMetaTelescopeReducing (← inferType get) (some 4)
            unless ← isDefEq parameters[3]! input do
              throwError "roundoff: the input {input} is not read as a tensor of its type"
            instantiateMVars (mkAppN get parameters)
          else pure input
        let coordinate? ← if tensor then
            forallTelescope (← inferType read) fun points _ => some <$> inferType points[0]!
          else pure none
        let real ← match coordinate? with
          | some coordinate => mkArrow coordinate (mkConst ``Real)
          | none => pure (mkConst ``Real)
        let stem := declaration.userName.eraseMacroScopes.toString
        let parts := if mixed then #["Reference", "Relative", "Absolute"]
          else #["Reference", "Error"]
        withLocalDeclsDND (parts.map fun part => (.mkSimple (stem ++ part), real)) fun reals => do
          let boundAt (value : Expr) (values : Array Expr) : MetaM Expr := do
            if mixed then
              mkAppM ``FloatLib.Numerics.MixedError #[value, values[0]!, values[1]!, values[2]!]
            else
              let difference ← mkAppM ``HSub.hSub #[value, values[0]!]
              mkAppM ``LE.le #[← mkAppM ``abs #[difference], values[1]!]
          let statement ← match coordinate? with
            | some coordinate => withLocalDeclD `c coordinate fun point => do
                mkForallFVars #[point]
                  (← boundAt (mkApp observe (mkApp read point)) (reals.map (mkApp · point)))
            | none => boundAt (mkApp observe read) reals
          withLocalDeclD (.mkSimple ("h" ++ stem)) statement fun hypothesis =>
            let binders := binders ++ reals
            bind (index + 1) (binders.push hypothesis) (bounds.push binders.size)
      else return some (← mkLambdaFVars binders body, bounds)
    bind 0 #[] #[]

/-- The tensor-returning definitions, other than instances, among the constants of `term`. -/
def tensorDefinitions (term : Expr) : MetaM (Array Name) := do
  let mut found := #[]
  for constant in term.getUsedConstants do
    let some (.defnInfo info) := (← getEnv).find? constant | continue
    if constant.isInternal || (← isInstance constant) then continue
    let returnsTensor ← forallTelescope info.type fun _ result => do
      let result ← whnfR result
      return result.isAppOf ``Tensor || (result.isAppOf ``Prod &&
        (result.find? fun part => part.isConstOf ``Tensor).isSome)
    if returnsTensor then found := found.push constant
  return found

/-- The definition producing the container that the observed value `body` reads, through
projections of a tuple. -/
partial def readProducer? (body : Expr) : Option Name :=
  let rec producer : Expr → Option Name
    | .proj _ _ inner => producer inner.consumeMData
    | term =>
      if term.isAppOf ``Prod.fst || term.isAppOf ``Prod.snd then
        producer term.appArg!.consumeMData
      else term.getAppFn.constName?
  let read := body.appArg!.consumeMData
  if read.isAppOfArity ``Tensor.get 5 then
    producer read.getAppArgs[3]!.consumeMData
  else none

/-- `constant` after the definitions it calls among `calls`, after those already in `state`. -/
private partial def callOrder (calls : Std.HashMap Name (Array Name)) (constant : Name)
    (state : NameSet × Array Name) : NameSet × Array Name :=
  if state.1.contains constant then state else
  let state := (state.1.insert constant, state.2)
  let (seen, order) := ((calls.get? constant).getD #[]).foldl
    (fun state callee => callOrder calls callee state) state
  (seen, order.push constant)

/-- The tensor-returning definitions that the definitions of the observed computation call,
within `depth` levels of their values by the shortest path, each after the ones it calls: the
operations a composite is built from. The search passes through tensor-returning definitions only,
and the definition producing the observed container, the composite itself, is not among them. -/
def callees (computation : Expr) (depth : Nat := 2) : MetaM (Array Name) := do
  let body ← lambdaTelescope computation fun _ body => pure body
  let roots ← tensorDefinitions body
  -- Breadth first, so that each definition is expanded with the most levels left to it.
  let mut queue := roots.map (·, depth)
  let mut reached : NameSet := roots.foldl (·.insert ·) {}
  let mut calls : Std.HashMap Name (Array Name) := {}
  let mut index := 0
  while index < queue.size do
    let (constant, left) := queue[index]!
    index := index + 1
    if left == 0 then continue
    let found ← match (← getEnv).find? constant |>.bind (·.value?) with
      | some value => tensorDefinitions value
      | none => pure #[]
    calls := calls.insert constant found
    for callee in found do
      unless reached.contains callee do
        reached := reached.insert callee
        queue := queue.push (callee, left - 1)
  let order := (roots.foldl (fun state root => callOrder calls root state) ({}, #[])).2
  let own := readProducer? body
  return order.filter (some · != own)

/-- Whether the propagation theorem `name`, read as the analysis indexes it, with the bound of a
mixed statement and its reads normalized by `session`, serves a composite: it bounds a read of a
tensor that an operation produces, not of one of its inputs, which would match every read, and its
reference reads an input reference, unlike that of a constant. -/
def isCompositePropagationRule (session : Session) (name : Name) : MetaM Bool := do
  let rule ← mkConstWithFreshMVarLevels name
  let bound ← forallTelescopeReducing (← inferType rule) fun arguments conclusion => do
    if conclusion.isAppOfArity ``And 2 then
      mkLambdaFVars arguments (← mkAppM ``And.right #[mkAppN rule arguments])
    else pure rule
  let normalized ← normalizeRule session bound
  forallTelescopeReducing (← inferType normalized) fun binders conclusion => do
    let conclusion := Tactic.instantiateOuterLets conclusion
    let some { computed := observed, reference, budgets, .. } := boundParts? conclusion |
      return false
    -- An exact reading has no budgets to compose.
    if budgets.isEmpty then return false
    unless observed.isAppOf ``ExecFloat.Binary.toReal && observed.isApp do return false
    let read := observed.appArg!.consumeMData
    unless read.isAppOfArity ``Tensor.get 5 do return false
    unless read.getAppArgs[3]!.consumeMData.getAppFn.isConst do return false
    let references ← binders.filterM fun binder => do
      return (← binder.fvarId!.getUserName).toString.endsWith "Reference"
    return references.any fun binder => reference.containsFVar binder.fvarId!

/-- `term` without metadata, eta expansion and the transports `Eq.mpr`, `Eq.mp`, `cast` and `id`
around it. -/
partial def stripTransports (term : Expr) : Expr :=
  let term := term.consumeMData.eta
  if term.isAppOfArity ``Eq.mpr 4 || term.isAppOfArity ``Eq.mp 4 || term.isAppOfArity ``cast 4 ||
      term.isAppOfArity ``id 2 then stripTransports term.appArg!
  else term

/-- Whether `term` is one of the conditions a generated theorem binds together, as `roundoff`
binds the premises it does not discharge: up to transports, a left part of a chain of right parts
of their conjunction. -/
partial def isCondition (term : Expr) : Bool :=
  let rec evidence (term : Expr) : Bool :=
    let term := stripTransports term
    if term.isBVar || term.isFVar then true
    else term.isAppOfArity ``And.right 3 && evidence term.appArg!
  let term := stripTransports term
  term.isAppOfArity ``And.left 3 && evidence term.appArg!

/-- The propagation theorems among `generated` whose input-bound hypotheses an application in
`term` takes from conditions (`isCondition`), after those in `state`. -/
private partial def conditionedPropagations
    (generated : Std.HashMap (Name × Name) PropagationTheorem)
    (module : Name) (term : Expr) (state : Std.HashSet Expr × Array Name) :
    Std.HashSet Expr × Array Name :=
  if state.1.contains term then state else
  let found : Bool := match term.getAppFn with
    | .const name _ => (generated.get? (module, name)).any fun arm =>
        !state.2.contains name && arm.bounds.any fun position =>
          (term.getAppArgs[position]?.map isCondition).getD false
    | _ => false
  let state := (state.1.insert term, if found then state.2.push term.getAppFn.constName! else
    state.2)
  match term with
  | .app function argument =>
    conditionedPropagations generated module argument
      (conditionedPropagations generated module function state)
  | .lam _ type body _ | .forallE _ type body _ =>
    conditionedPropagations generated module body
      (conditionedPropagations generated module type state)
  | .letE _ type value body _ =>
    conditionedPropagations generated module body
      (conditionedPropagations generated module value
        (conditionedPropagations generated module type state))
  | .mdata _ inner | .proj _ _ inner => conditionedPropagations generated module inner state
  | _ => state

/-- The propagation theorems whose input-bound hypotheses `proof`, with its `let` bindings
substituted and its applied functions reduced, and the auxiliary lemmas `auxiliary` take from
their conditions instead of an analysis of the input: the bounds they did not supply. -/
def unsuppliedBounds (proof : Expr) (auxiliary : Array ConstantInfo := #[]) :
    MetaM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  let bodies := auxiliary.foldl (fun bodies info => bodies ++ info.value?.toArray) #[proof]
  let mut state := ({}, #[])
  for body in bodies do
    let body ← Core.betaReduce (← zetaReduce (← instantiateMVars body))
    state := conditionedPropagations generated module body state
  return state.2

/-- `name` and the declarations its type and value use, after those in `state`, that `environment`
holds and are not `known`, other than the propagation theorems of `generated`, each after the ones
it uses. -/
private partial def addedFrom (environment : Environment) (known : Name → Bool)
    (generated : Std.HashMap (Name × Name) PropagationTheorem) (module name : Name)
    (state : NameSet × Array ConstantInfo) : NameSet × Array ConstantInfo :=
  if state.1.contains name || known name || generated.contains (module, name) then state
  else
    let state := (state.1.insert name, state.2)
    match environment.find? name with
    | none => state
    | some info =>
      let used := info.type.getUsedConstants ++ (info.value?.map (·.getUsedConstants)).getD #[]
      let (seen, order) := used.foldl
        (fun state name => addedFrom environment known generated module name state) state
      (seen, order.push info)

/-- The declarations that the constants of `terms` use, directly or through others, that the
environment holds and are not `known`, other than propagation theorems, each after the ones it
uses. -/
def declarationsUsed (known : Name → Bool) (terms : Array Expr) : CoreM (Array ConstantInfo) := do
  let environment ← getEnv
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return (terms.foldl (fun state term => term.getUsedConstants.foldl
    (fun state name => addedFrom environment known generated module name state) state)
    ({}, #[])).2

/-- The declarations that the constants of `terms` use, directly or through others, that the
environment holds and `base` does not, other than propagation theorems, each after the ones it
uses: the auxiliary lemmas, such as those of simplification sets, that an analysis added. -/
def addedDeclarations (base : Environment) (terms : Array Expr) :
    CoreM (Array ConstantInfo) :=
  declarationsUsed base.contains terms

/-- The matchers whose splitter or equation `name` may be, given the auxiliary lemmas
`declarations`. `Match.getEquationsFor` declares them, when a case analysis splits an application
of the matcher, under the private prefix of the current module after removing the matcher's own
(`mkPrivateName`), so their names do not tell apart private matchers of one name in different
modules. The matcher is the constant of that name, with or without a private prefix, that a
declaration of `declarations` under the same prefix uses: the left side of each equation applies
it, as does the splitter of a matcher without overlapping patterns. When none does, as for the
splitter of a matcher with overlapping patterns alone, they are the matchers of that name under no
private prefix or the private prefix of one of the modules of `environment`. -/
def auxiliaryMatchers (environment : Environment) (declarations : Array ConstantInfo)
    (name : Name) : Array Name :=
  match privateToUserName? name with
  | some (.str matcher suffix) =>
    if suffix == "splitter" || suffix.startsWith "eq_" then
      let used := declarations.foldl (init := #[]) fun used info =>
        if info.name.getPrefix == name.getPrefix then
          used ++ info.type.getUsedConstants ++ (info.value?.map (·.getUsedConstants)).getD #[]
        else used
      match used.find? fun constant =>
          privateToUserName constant == matcher && isMatcherCore environment constant with
      | some found => #[found]
      | none =>
        let candidates := (environment.allImportedModuleNames.push environment.mainModule).map
          (mkPrivateNameCore · matcher)
        (candidates.push matcher).filter (isMatcherCore environment)
    else #[]
  | _ => #[]

/-- Declare again those of the auxiliary lemmas `declarations` that the environment does not hold,
as a restored state lacks them. The splitter and equations of a matcher are realized again
(`Match.getEquationsFor`) instead: declared by `addDecl`, they would be in the environment without
the matcher's entry in the equations' extension, so every later case analysis of the matcher would
fail. Their matcher is the one `auxiliaryMatchers` finds. A reserved name (a `congr_simp` lemma,
say) is realized again by its action: declared by `addDecl`, it would lack its entry in
`congrKindsExt`, and Lean would panic on the next use of the lemma. Each one realized must have the
statement recorded. -/
def restoreDeclarations (declarations : Array ConstantInfo) : CoreM Unit := do
  for declaration in declarations do
    if (← getEnv).contains declaration.name then continue
    match auxiliaryMatchers (← getEnv) declarations declaration.name with
    | #[] =>
      if isReservedName (← getEnv) declaration.name then
        executeReservedNameAction declaration.name
        if let some realized := (← getEnv).find? declaration.name then
          unless realized.type == declaration.type do
            throwError "roundoff: {declaration.name}, realized again as a reserved name, has \
              another statement than the one recorded"
          continue
    | #[matcher] =>
      discard <| (Match.getEquationsFor matcher).run'
      if let some realized := (← getEnv).find? declaration.name then
        unless realized.type == declaration.type do
          throwError "roundoff: {declaration.name}, realized again from {matcher}, has another \
            statement than the one recorded"
        continue
    | matchers =>
      throwError "roundoff: {declaration.name} may be the splitter of any of {matchers}"
    match declaration with
    | .thmInfo value => addDecl (.thmDecl value)
    | .defnInfo value => addDecl (.defnDecl value)
    | _ => throwError "roundoff: {declaration.name} is no theorem or definition to declare again"

/-- Declare the propagation theorems `arms`, in their order, that the environment does not hold,
each after the auxiliary lemmas its proof uses. -/
def restorePropagations (arms : Array Name) : CoreM Unit := do
  for arm in arms do
    if (← getEnv).contains arm then continue
    let some generated ← propagationTheorem? arm |
      throwError "roundoff: no propagation theorem {arm}"
    restoreDeclarations generated.auxiliary
    addDecl (.thmDecl
      { name := arm, levelParams := [], type := generated.type, value := generated.proof })
    modifyEnv (propagationExtension.addEntry · (generated.toDeclaredPropagation arm))
    addDocStringCore arm "Error bound of a route of an operation under the hypothesis that each \
      input lies within real budgets of real references: a propagation theorem generated by \
      `#roundoff_coverage`."

/-- `term`, under binders whose `let` values are `values` (`none` for other binders), with these
values substituted, or `none` when it uses the variable of another binder. -/
def closeTerm (values : Array (Option Expr)) (term : Expr) : Option Expr := Id.run do
  if !term.hasLooseBVars then return some term
  if term.looseBVarRange > values.size then return none
  for index in [0:term.looseBVarRange] do
    if term.hasLooseBVar index && values[values.size - 1 - index]!.isNone then return none
  return some (term.instantiateRev (values.map (·.getD (.sort .zero))))

private partial def readSites.go (targets : Array FVarId) (values : Array (Option Expr))
    (term : Expr) : StateT (Array Expr × Std.HashSet Expr) Option Unit := do
  unless term.hasFVar do return
  if !term.hasLooseBVars then
    if (← get).2.contains term then return
    modify fun (sites, seen) => (sites, seen.insert term)
  if let .fvar id := term.getAppFn then
    if targets.contains id then
      let #[site] := term.getAppArgs | failure
      let some site := closeTerm values site | failure
      modify fun (sites, seen) => (sites.push site, seen)
      return
  match term with
  | .app function argument =>
    readSites.go targets values function
    readSites.go targets values argument
  | .lam _ type body _ | .forallE _ type body _ =>
    readSites.go targets values type
    readSites.go targets (values.push none) body
  | .letE _ type value body _ =>
    readSites.go targets values type
    readSites.go targets values value
    readSites.go targets (values.push (closeTerm values value)) body
  | .mdata _ inner | .proj _ _ inner => readSites.go targets values inner
  | _ => pure ()

/-- The coordinates at which `term` applies the functions `targets`, with its `let` variables
replaced by their values, or `none` when it uses one of them otherwise. -/
def readSites (targets : Array FVarId) (term : Expr) : Option (Array Expr) :=
  ((readSites.go targets #[] term).run (#[], {})).map (·.2.1)

/-- `term` with each application of one of the functions `targets` replaced by the matching entry
of `values`. -/
def replaceReads (targets : Array FVarId) (values : Array Expr) (term : Expr) : Expr :=
  term.replace fun part => match part.getAppFn with
    | .fvar id => if part.isApp then (targets.idxOf? id).map (values[·]!) else none
    | _ => none

/-- The propagation theorem `type`, whose input bounds sit at `bounds` among its first `arity`
binders, with each tensor input that its statement reads at one coordinate only bounded at that
coordinate. That bound, a real reference, real budgets and their hypothesis, comes after the other
binders, and the proof applies `proof` to the input's values updated at the coordinate
(`abs_sub_update_le`, or `mixedError_update` when `mixed`). -/
def localizeBounds (type proof : Expr) (arity : Nat) (bounds : Array Nat) (mixed : Bool) :
    MetaM (Expr × Expr × Array Nat) :=
  forallBoundedTelescope type arity fun binders statement => do
    if binders.size != arity then return (type, proof, bounds)
    let parts := if mixed then 3 else 2
    let mut localized : Array (Nat × Expr) := #[]
    for position in bounds do
      if position < parts then continue
      let hypothesis := binders[position]!
      unless (← inferType hypothesis).isForall do continue
      let functions := (binders.extract (position - parts) position).map (·.fvarId!)
      let some sites := readSites functions statement | continue
      let some site := sites[0]? | continue
      unless ← sites.allM (isDefEq site ·) do continue
      -- Another binder whose type names the input's references keeps them universal.
      let dropped := functions.push hypothesis.fvarId!
      let elsewhere ← binders.anyM fun binder => do
        if dropped.contains binder.fvarId! then return false
        return dropped.any (← inferType binder).containsFVar
      unless elsewhere do localized := localized.push (position, site)
    if localized.isEmpty then return (type, proof, bounds)
    let mut declarations : Array (Name × BinderInfo × (Array Expr → MetaM Expr)) := #[]
    for (position, site) in localized do
      let hypothesis := binders[position]!
      let olds := binders.extract (position - parts) position
      for old in olds do
        declarations := declarations.push (← old.fvarId!.getUserName, .default,
          fun _ => pure (mkConst ``Real))
      let start := declarations.size - parts
      let targets := olds.map (·.fvarId!)
      let body := (← inferType hypothesis).bindingBody!.instantiate1 site
      declarations := declarations.push (← hypothesis.fvarId!.getUserName, .default,
        fun added => pure (replaceReads targets (added.extract start (start + parts)) body))
    let attempt : MetaM (Expr × Expr × Array Nat) := withLocalDecls declarations fun added => do
      let mut reals := #[]
      let mut functions := #[]
      let mut replacements : Array (FVarId × Expr) := #[]
      let mut equations := #[]
      for (position, site) in localized, index in [0:localized.size] do
        let hypothesis := binders[position]!
        let bound ← inferType hypothesis
        let coordinate := bound.bindingDomain!
        let targets := (binders.extract (position - parts) position).map (·.fvarId!)
        let points := added.extract (index * (parts + 1)) (index * (parts + 1) + parts)
        let value ← withLocalDeclD `c coordinate fun c => do
          let some { computed, .. } := boundParts? (bound.bindingBody!.instantiate1 c) |
            throwError "roundoff: the input bound {bound} bounds no value"
          mkLambdaFVars #[c] computed
        let level ← getLevel coordinate
        let decidable := mkApp (mkConst ``Classical.typeDecidableEq [level]) coordinate
        let transfer := if mixed then ``mixedError_update else ``abs_sub_update_le
        let point := added[index * (parts + 1) + parts]!
        let transferred := mkAppN (mkConst transfer [level])
          (#[coordinate, decidable, value, site] ++ points |>.push point)
        let updated ← forallBoundedTelescope (← inferType transferred) (some 1) fun c bound => do
          let some { reference, budgets, .. } := boundParts? bound |
            throwError "roundoff: the transferred bound {bound} has no budgets"
          (#[reference] ++ budgets).mapM fun part => return (← mkLambdaFVars c part).eta
        for function in updated, real in points do
          let arguments := function.getAppArgs
          unless function.isAppOfArity ``Function.update 6 do
            throwError "roundoff: {function} is no update"
          equations := equations.push (mkAppN
            (mkConst ``Function.update_self function.getAppFn.constLevels!)
            #[arguments[0]!, arguments[1]!, arguments[2]!, site, real, arguments[3]!])
        reals := reals ++ points
        functions := functions ++ targets
        replacements := (replacements ++ targets.zip updated).push (hypothesis.fvarId!, transferred)
      let localStatement := replaceReads functions reals statement
      let dropped := replacements.map (·.1)
      if dropped.any localStatement.containsFVar then
        throwError "roundoff: the statement reads a localized input otherwise"
      let arguments := binders.map fun binder =>
        ((replacements.find? (·.1 == binder.fvarId!)).map (·.2)).getD binder
      -- `mkAppN` does not check that the replacements have the types of the binders they fill.
      let mut remaining := type
      for argument in arguments, binder in binders do
        let .forallE _ domain body _ := remaining | throwError "roundoff: too many arguments"
        if dropped.contains binder.fvarId! then
          unless ← isDefEq (← inferType argument) domain do
            throwError "roundoff: {argument} does not fill {binder}"
        remaining := body.instantiate1 argument
      let mut equality ← mkEqRefl (← mkLambdaFVars reals localStatement)
      for equation in equations do
        equality ← mkCongr equality equation
      let value ← mkExpectedTypeHint (← mkEqMP equality (mkAppN proof arguments)) localStatement
      let kept := binders.filter (!dropped.contains ·.fvarId!)
      let positions := bounds.map fun position =>
        match localized.findIdx? (·.1 == position) with
        | some index => kept.size + (index + 1) * (parts + 1) - 1
        | none => (kept.idxOf? binders[position]!).getD position
      let all := kept ++ added
      return (← mkForallFVars all localStatement, ← mkLambdaFVars all value, positions)
    try attempt catch error =>
      if ← isTracingEnabledFor `roundoff then
        addTrace `roundoff m!"the input bounds stay universal: {error.toMessageData}"
      return (type, proof, bounds)

/-- The propagation theorem of the configured route `route` of a callee: the analysis of its
computation under the input bounds of `withInputBounds`, with the lemmas added since `base`. A
route that reads a discrete entry has none. The
analysis must take no function contract and apply the input bounds of the propagation theorems it
uses. The theorem keeps every input bound and, only where its statement or proof uses them, the
other implicit arguments, instances and hypotheses of the route (`dropUnused`); the bounds of inputs
it reads at one coordinate only are taken there (`localizeBounds`). -/
def propagationTheoremOf (base : Environment) (route : Route) (mixed : Bool) :
    TermElabM PropagationTheorem := do
  unless route.observation == .real do
    throwError "roundoff: the route reads a discrete entry exactly, with no error to propagate"
  let (computation, added) ← withContracts .configured route.computation mixed
    fun computation added _ => pure (computation, added)
  unless added.isEmpty do throwError "roundoff: the route applies a function under a contract"
  let some (lifted, bounds) ← withInputBounds computation mixed |
    throwError "roundoff: an argument holds values of the scalar but is no tensor or scalar"
  let proof ← generateProof lifted mixed
  let type ← instantiateMVars (← inferType proof)
  let (arity, optional) ← lambdaTelescope lifted fun binders _ =>
    return (binders.size, (← optionalArguments binders).filter (!bounds.contains ·))
  let (proof, type, kept, _) ← dropUnused proof type arity optional
  let bounds := bounds.filterMap kept.idxOf?
  let auxiliary ← addedDeclarations base #[type, proof]
  let unsupplied ← unsuppliedBounds proof auxiliary
  unless unsupplied.isEmpty do throwError "roundoff: the input bounds of {unsupplied} are premises"
  let arms ← usedPropagations #[type, proof] auxiliary
  let (type, proof, bounds) ← localizeBounds type proof kept.size bounds mixed
  return { type, proof, bounds, propagations := arms, auxiliary,
           primitives := primitivesOf #[proof] auxiliary }

/-- The propagation theorems of the callees of `computation` (`callees`) in this mode, registered
as rules, and why the others are not generated. Each is the propagation theorem
(`propagationTheoremOf`) of a configured route of a callee, analyzed with its own heartbeat budget
and declared under `theoremName` with `propagationSuffix`, or an earlier
one with its statement (`recordPropagation`), or the one that an imported module declared under
that name. A callee contributes when every route of it has one
and serves a composite (`isCompositePropagationRule`). -/
def calleePropagations (base : Environment) (computation : Expr) (mixed : Bool) :
    TermElabM (Array Name × Array String) := do
  let module ← getMainModule
  let reason (error : Exception) : TermElabM String := failureReason error
  -- The search, each callee's routes and each analysis have heartbeat budgets of their own.
  let found ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats (callees computation))
    (pure ∘ Except.error)
  if let .error error := found then return (#[], #[s!"the search for callees: {← reason error}"])
  let .ok found := found | return (#[], #[])
  let mut arms := #[]
  let mut failures := #[]
  for callee in found do
    let routes ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
          return (← operatorRoutes .configured callee).filter (!·.isEmpty))
        (pure ∘ Except.error)
    if let .error error := routes then
      failures := failures.push s!"{callee}: {← reason error}"
      continue
    let .ok (some routes) := routes | continue
    -- A rule makes its producer a boundary of normalization, so a callee is an arm only when
    -- every route of it has a propagation theorem: the analysis would not read the others.
    let rules := hash (roundoffRules.getState (← getEnv))
    let mut theorems := #[]
    let mut failure? := none
    for route in routes do
      let mut name ← propagationName
        (theoremName callee (propagationSuffix route.name mixed))
      if (← propagationTheorem? name).isNone then
        if (← getEnv).contains name then
          -- An imported module declared this route's propagation theorem: apply it.
          unless (propagationExtension.getState (← getEnv)).any (·.name == name) do
            failure? := some s!"{name}: declared by other means"
            break
          recordDeclared name
        else
          if let some known := (← propagationFailures.get).get? (module, name, rules) then
            failure? := some known
            break
          match ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats
              (propagationTheoremOf base route mixed))
              (pure ∘ Except.error) with
          | .ok generated => name ← recordPropagation name generated
          | .error error =>
            let known := s!"{name}: {← reason error}"
            propagationFailures.modify (·.insert (module, name, rules) known)
            failure? := some known
            break
      let declared ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
          let some generated ← propagationTheorem? name | return
          restorePropagations
            ((← propagationClosure #[generated.proof] generated.auxiliary).push name))
        (pure ∘ Except.error)
      if let .error error := declared then
        failure? := some s!"{name}: {← reason error}"
        break
      theorems := theorems.push name
    if let some failure := failure? then
      failures := failures.push failure
      continue
    -- The analysis indexes a rule by its normalized statement, so that is the one to check.
    let before := roundoffRules.getState (← getEnv)
    modifyEnv (roundoffRules.modifyState · (· ++ theorems))
    let checked ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
        let session ← Roundoff.Session.prepare
        theorems.findM? fun name => return !(← isCompositePropagationRule session name))
      (pure ∘ Except.error)
    let rejected? ← match checked with
      | .ok rejected? => pure <| rejected?.map fun name =>
        s!"{name}: its normalized conclusion does not read an operation"
      | .error error => do pure (some s!"{callee}: {← reason error}")
    if let some failure := rejected? then
      modifyEnv (roundoffRules.modifyState · fun _ => before)
      failures := failures.push failure
      continue
    arms := arms ++ theorems
  return (arms, failures)

/-- The analysis of a route: the statement and proof `roundoff_proof%` generates for `computation`
without the binders at `added` and those of `optionalArguments` that neither uses (`dropUnused`),
the number of binders kept and the labels of the contract hypotheses at `hypotheses` among them. -/
def analyzeRoute (computation : Expr) (mixed : Bool) (added : Array Nat)
    (hypotheses : Array (Nat × String)) : TermElabM (Expr × Expr × Nat × Array String) := do
  let proof ← generateProof computation mixed
  let type ← instantiateMVars (← inferType proof)
  let (arity, optional) ← lambdaTelescope computation fun arguments _ =>
    return (arguments.size, added ++ (← optionalArguments arguments))
  let (proof, type, kept, functions) ← dropUnused proof type arity optional hypotheses
  return (type, proof, kept.size, functions)

/-- A route's analysis (`analyzeRoute`) run in a task of its own: its outcome, the declarations
that the proof uses and the analysis added (`addedDeclarations`), and the messages and traces it
logged. -/
structure TaskAnalysis where
  /-- The analysis or the error it stopped at. -/
  outcome : Except Exception (Expr × Expr × Nat × Array String)
  /-- The declarations the analysis added that its statement and proof use. -/
  added : Array ConstantInfo
  /-- The messages it logged. -/
  messages : MessageLog
  /-- The traces it recorded. -/
  traces : PersistentArray TraceElem

/-- Start `analyzeRoute` in a task, from the current environment, with a heartbeat budget of its
own, fresh metavariable and elaboration states and a count of caught recursion depths of its own
(`caughtDepths`), as `coverRoute` analyzes a route. The environment holds that count as a
reference, and FloatLib's memo tables keep a failure only when the count did not change during its
computation, so a count shared with the other tasks and the command would make what an analysis
keeps, and the reason it fails with, depend on their timing. -/
def startAnalysis (computation : Expr) (mixed : Bool) (added : Array Nat)
    (hypotheses : Array (Nat × String)) (ref : Syntax) :
    TermElabM (Task (Except Exception TaskAnalysis)) := do
  let context ← read
  let state ← get
  let metaContext ← readThe Meta.Context
  let metaState ← getThe Meta.State
  let analysis : TermElabM TaskAnalysis := withRef ref do
    let depths ← IO.mkRef 0
    modifyEnv (caughtDepths.setState · (some depths))
    let base ← getEnv
    let outcome ← tryCatchRuntimeEx (Except.ok <$> analyzeRoute computation mixed added hypotheses)
      (pure ∘ Except.error)
    let added ← match outcome with
      | .ok (type, proof, _) => addedDeclarations base #[type, proof]
      | .error _ => pure #[]
    let core ← getThe Core.State
    return { outcome, added, messages := core.messages, traces := core.traceState.traces }
  let run ← withCurrHeartbeats <| Core.wrapAsync (cancelTk? := none) fun () => do
    modify fun core => { core with messages := {}, traceState := {} }
    (analysis.run' context state).run' metaContext metaState
  BaseIO.asTask (run ()).toBaseIO

/-- The outcome of an analysis that `startAnalysis` started, with its traces and, when it
succeeded, its messages and the declarations it added, as if it had run here. An interruption of
the task interrupts the command, as one of an analysis run here does: it is no outcome. -/
def adoptAnalysis (task : Task (Except Exception TaskAnalysis)) :
    TermElabM (Except Exception (Expr × Expr × Nat × Array String)) := do
  match ← IO.wait task with
  | .error error => if error.isInterrupt then throw error else return .error error
  | .ok analysis =>
    modifyTraceState fun state => { state with traces := state.traces ++ analysis.traces }
    let .ok result := analysis.outcome | return analysis.outcome
    modifyThe Core.State fun state => { state with messages := state.messages ++ analysis.messages }
    tryCatchRuntimeEx (do restoreDeclarations analysis.added; return .ok result)
      (pure ∘ Except.error)

/-! ## Recorded routes -/

namespace Meaning

/-- Whether the constants of the module `module` count as definitions whose meaning
`meaningHash` follows, for the record of a route (`recordKey`): those of TorchLean and FloatLib. -/
def isTrackedModule (module : Name) : Bool :=
  module.getRoot.toString.startsWith "TorchLean" || module.getRoot == `FloatLib

/-- The constants that `terms` use, each once, in the order of their first use. -/
def usedConstantsInOrder (terms : Array Expr) : Array Name :=
  terms.foldl (init := #[]) fun names term =>
    term.getUsedConstants.foldl (init := names) fun names name =>
      if names.contains name then names else names.push name

/-- The hash of `term` with the names and binder infos of its binders, each in its place, which
`Expr.hash` leaves out: a reader that opens a binder sees its name, as `isCompositePropagationRule`
reads the names of a propagation theorem's references and FloatLib's analysis those of some local
declarations. A subterm of depth under 8 is hashed directly and a deeper one once, so the hash
depends on the term alone, not on how it is shared. -/
partial def binderHash (term : Expr) : UInt64 :=
  mixHash term.hash ((binders term).run' {}).run
where
  /-- `binders` of a term, computed without the memo. -/
  direct (term : Expr) : UInt64 :=
    match term with
    | .forallE name type body info =>
      mixHash (mixHash 3 (hash (name, info))) (mixHash (direct type) (direct body))
    | .lam name type body info =>
      mixHash (mixHash 5 (hash (name, info))) (mixHash (direct type) (direct body))
    | .letE name type value body _ =>
      mixHash (mixHash 7 (hash name)) (mixHash (direct type) (mixHash (direct value) (direct body)))
    | .app function argument => mixHash 11 (mixHash (direct function) (direct argument))
    | .mdata _ inner | .proj _ _ inner => mixHash 13 (direct inner)
    | _ => 0
  /-- The names and binder infos of the binders of `term`, mixed in the places they have. -/
  binders (term : Expr) : StateM (Std.HashMap ExprStructEq UInt64) UInt64 := do
    match term with
    | .forallE .. | .lam .. | .letE .. | .app .. | .mdata .. | .proj .. =>
      if term.approxDepth < 8 then return direct term
      if let some found := (← get)[(term : ExprStructEq)]? then return found
      let found ← match term with
        | .forallE name type body info =>
          pure (mixHash (mixHash 3 (hash (name, info))) (mixHash (← binders type) (← binders body)))
        | .lam name type body info =>
          pure (mixHash (mixHash 5 (hash (name, info))) (mixHash (← binders type) (← binders body)))
        | .letE name type value body _ =>
          pure (mixHash (mixHash 7 (hash name))
            (mixHash (← binders type) (mixHash (← binders value) (← binders body))))
        | .app function argument =>
          pure (mixHash 11 (mixHash (← binders function) (← binders argument)))
        | .mdata _ inner | .proj _ _ inner => pure (mixHash 13 (← binders inner))
        | _ => pure 0
      modify (·.insert term found)
      return found
    | _ => return 0

mutual

/-- The hash of what the constant `name` means: its name, its reducibility, its type, its value
when it is a definition and the types of its constructors when it is an inductive type, each with
the names of its binders (`binderHash`), mixed by `mixMeaningHashes` with the meaning of the
constants these use. The proofs of theorems are left out. `cache` holds the meanings computed so
far. -/
partial def meaningHash (cache : IO.Ref (Std.HashMap Name UInt64))
    (name : Name) : MetaM UInt64 := do
  if let some hash := (← cache.get)[name]? then return hash
  -- A constant whose meaning uses itself, which only unsafe code does, hashes itself as `0`.
  cache.modify (·.insert name 0)
  let some info := (← getEnv).find? name | return 0
  let (parts, block) : Array Expr × Array Name ← match info with
    | .defnInfo definition => pure (#[info.type, definition.value], #[])
    | .opaqueInfo definition => pure (#[info.type, definition.value], #[])
    | .inductInfo type => do
      let constructors ← type.ctors.toArray.mapM fun c => return (← getConstInfo c).type
      pure (#[info.type] ++ constructors, type.all.toArray)
    | _ => pure (#[info.type], #[])
  -- The analysis unfolds a definition by its reducibility.
  let own := mixHash (Hashable.hash name) (hash (← getReducibilityStatus name).toAttrString)
  let hash ← mixMeaningHashes cache (parts.foldl (mixHash · <| binderHash ·) own) parts
    (block.push name)
  cache.modify (·.insert name hash)
  return hash

/-- `hash` mixed with the `meaning` of each constant that `terms` use, in the order of their first
use, but those of `skip` and those that come neither from a module of TorchLean or FloatLib nor
from the current file. -/
partial def mixMeaningHashes (cache : IO.Ref (Std.HashMap Name UInt64)) (hash : UInt64)
    (terms : Array Expr) (skip : Array Name := #[]) : MetaM UInt64 := do
  let env ← getEnv
  let mut hash := hash
  for used in usedConstantsInOrder terms do
    if skip.contains used then continue
    unless (env.getModuleIdxFor? used).all
        (isTrackedModule env.allImportedModuleNames[·]!) do continue
    hash := mixHash hash (← meaningHash cache used)
  return hash

end


end Meaning

/-- A route's scalar, mode, computation, and the positions and labels of the contracts it is
analyzed under. -/
abbrev AnalysisKey := String × Bool × Expr × Array Nat × Array (Nat × String)

/-- A propagation theorem that the theorem of a composed route applies, as the route's record
keeps it: its name and, unless an imported module declared it, the theorem this module generated
(`PropagationTheorem`). -/
structure RecordedArm where
  /-- The name the theorem is applied under. -/
  name : Name
  /-- The theorem generated in this module, or `none` for an imported one. -/
  generated? : Option PropagationTheorem

/-- What the analysis of a route found, as `coverRoute` records it for a later build. A theorem is
recorded with its statement and proof, the number of binders it keeps, the labels of the contract
hypotheses among them, the declarations of this module that the statement and proof use, each after
the ones it uses, its description (`Description`) when this route declared it, and the propagation
theorems its proof applies, each after the ones it applies, when its callees' propagation theorems
decided it. A route that gets no theorem, as its analysis found none or the theorem found could
not be declared, is recorded with its status, `unsupported` or `failed`, and the reason given. -/
inductive RecordedOutcome where
  /-- The analysis found a theorem. -/
  | analysis (type proof : Expr) (kept : Nat) (functions : Array String)
      (declarations : Array ConstantInfo) (description? : Option Description)
      (arms : Array RecordedArm)
  /-- The route got no theorem. -/
  | failure (status : CoverageStatus) (reason : String)

/-- The record of a route's analysis: the key of what the analysis read (`RecordLookup.keyOf`),
the computation it analyzed and what it found. -/
structure RouteRecord where
  /-- The key of what the analysis read. -/
  key : UInt64
  /-- The computation analyzed. -/
  computation : Expr
  /-- What the analysis found. -/
  outcome : RecordedOutcome

/-- Whether the analysis runs compiled, which `-K compiledCoverage=true` sets for the coverage
modules (`lakefile.lean`). Nothing reads it but the record keys, through the options they hold:
compiled code spends heartbeats otherwise, by which the analysis decides some of its steps, so a
build of either kind never takes the other's records. -/
register_option torchlean.compiledCoverage : Bool := {
  defValue := false
  descr := "whether the roundoff coverage analysis runs compiled, as `-K compiledCoverage=true` \
    sets it; only the keys of its records read it"
}

/-- The meanings (`Meaning.meaningHash`) of the constants that the record keys of this module
have read so far. -/
initialize recordMeanings : IO.Ref (Std.HashMap Name UInt64) ← IO.mkRef {}

/-- The part of the record keys of this module that its imports fix (`importsFingerprint`), once
computed. -/
initialize recordFingerprint : IO.Ref (Option UInt64) ← IO.mkRef none

/-- Whether the record keys read what the module `module` declares through the content hashes of
the imports (`importsFingerprint`): those of every module but TorchLean's outside
`TorchLean.Verify.Roundoff` and those of the coverage modules, which only run the analysis. -/
def isFingerprinted (module : Name) : Bool :=
  !module.getRoot.toString.startsWith "TorchLean" ||
    (`TorchLean.Verify.Roundoff).isPrefixOf module &&
      !(`TorchLean.Verify.Roundoff.Coverage).isPrefixOf module

/-- The part of a record key that the imports of this module fix: the version of Lean, the name of
the module and the content hashes that Lake writes beside the parts of the imported modules that
this module loads, as the search path finds them, but those of TorchLean outside
`TorchLean.Verify.Roundoff`: their exported data and code (`.olean.hash`, `.ir.hash`), and for
an `import all` their private and server data too (`.olean.private.hash`, `.olean.server.hash`),
or the size and modification time of a part that has no such hash. A Lake build loads the files
that the search path finds; a module elaborated with import artifacts of its own elsewhere is keyed
by those of the search path. These hashes cover FloatLib's analysis, Mathlib, and the rules and
routes of the roundoff analysis; an edit of the documentation of an imported module changes only its
private and server data, and keeps the records. -/
def importsFingerprint : CoreM UInt64 := do
  if let some fingerprint ← recordFingerprint.get then return fingerprint
  let environment ← getEnv
  let mut fingerprint := mixHash (hash Lean.githash) (hash environment.mainModule)
  for imported in environment.header.modules do
    let module := imported.module
    unless isFingerprinted module do continue
    let olean ← findOLean module
    let parts := ["olean", "ir"] ++ if imported.importAll then ["olean.private", "olean.server"]
      else []
    for part in parts do
      let artifact := olean.withExtension part
      let path : System.FilePath := s!"{artifact}.hash"
      if ← path.pathExists then
        fingerprint := mixHash fingerprint (← IO.FS.readFile path).hash
      else if ← artifact.pathExists then
        -- Without Lake's content hash, the artifact's size and modification time stand for it.
        let metadata ← artifact.metadata
        fingerprint := mixHash fingerprint
          (hash (metadata.byteSize, metadata.modified.sec, metadata.modified.nsec))
  recordFingerprint.set (some fingerprint)
  return fingerprint

/-- The key of the record of a theorem that the analysis of the route whose analysis key is `key`
found: the part that the imports fix (`importsFingerprint`), the route's scalar, mode, computation
and contracts, the meaning of the definitions of TorchLean and FloatLib that the computation uses
(`Meaning.mixMeaningHashes`), the names of the rules registered and the options. The kernel checks
the theorem of such a record again, so the key need not hold every input of the analysis. -/
def recordKey (key : AnalysisKey) : CoreM UInt64 := do
  let (scalar, mixed, computation, added, hypotheses) := key
  let rules := (roundoffRules.getState (← getEnv)).foldl (mixHash · ·.hash) 0
  let meaning ← (Meaning.mixMeaningHashes recordMeanings 0 #[computation]).run'
  return #[← importsFingerprint, hash scalar, hash mixed, computation.hash, hash added,
    hash hypotheses, meaning, rules, hash (toString (← getOptions))].foldl mixHash 0

/-- The hash of the statement of the constant `name` in `environment`: its name and its type with
the names and binder infos of all its binders (`Meaning.binderHash`), which a reader of it sees, as
`isCompositePropagationRule` reads the names of a propagation theorem's references; `0` when there
is no such constant. The binders that unfolding a definition of the statement shows are in its
meaning (`Meaning.meaningHash`), which `searchInputs` holds beside this hash where the content
hashes of the imports leave the declaration out (`isFingerprinted`). -/
def statementHash (environment : Environment) (name : Name) : UInt64 :=
  match environment.find? name with
  | some info => mixHash (Hashable.hash name) (Meaning.binderHash info.type)
  | none => 0

/-- The part of the key of a recorded failure that the environment of a `#roundoff_coverage`
command fixes, besides the key of a theorem (`recordKey`): what else the search reads that may
decide a route. These are the statement of each registered rule and the meaning of each registered
extension of the analysis (`Meaning.meaningHash`), each in the order of registration, each
propagation theorem that this module or one it imports declares, with its statement, input bounds
and the propagation and primitive theorems it applies, what FloatLib's analysis reads to prepare
its rules (`rulesHash`: the unification hints, the changes to the instance table, the limits of
instance resolution, which rules are `@[csimp]` theorems and the reducibility that this module gives
to any declaration), and every entry of the default simplification set (its origin, priority,
direction and whether it permutes), the definitions it unfolds, the congruence lemmas (with their
priorities) and the instances (with their priorities), with the erased lemmas and instances,
wherever they are registered. Of a declaration of this module or of a module whose declarations the
content hashes of the imports leave out (`isFingerprinted`), each of these, the rules and the
propagation theorems among them, holds its meaning too, which follows the constants it uses. The
simplification entries, congruence lemmas and instances are each hashed as a sum, in no order.
Every cached meaning is computed again, since a later attribute, such as a reducibility, can change
it, also of an imported constant. -/
def searchInputs : CoreM UInt64 := do
  let environment ← getEnv
  recordMeanings.set {}
  let meaning (name : Name) : CoreM UInt64 := (Meaning.meaningHash recordMeanings name).run'
  -- The meaning of `name` when it is declared in this module or in one that `importsFingerprint`
  -- leaves out, and `0` for any other, whose meaning that fingerprint holds.
  let own (name : Name) : CoreM UInt64 := match environment.getModuleIdxFor? name with
    | some index =>
      if isFingerprinted environment.header.moduleNames[index.toNat]! then pure 0 else meaning name
    | none => meaning name
  let rules ← (roundoffRules.getState environment).foldlM (init := 0) fun hash rule =>
    return mixHash (mixHash hash (statementHash environment rule)) (← own rule)
  let extensions ← (FloatLib.Floats.Formats.BinaryInterchange.Roundoff.extensions.getState
    environment).names.foldlM (init := 0) fun hash name => return mixHash hash (← meaning name)
  let propagations ← (propagationExtension.getState environment).foldlM (init := 0)
    fun hash declared => do
      let meaning ← own declared.name
      return mixHash hash (Hashable.hash (statementHash environment declared.name, meaning,
        declared.bounds, declared.propagations, declared.primitives))
  let simplifications ← getSimpTheorems
  let simpEntry (sum : UInt64) (entry : SimpTheorem) : CoreM UInt64 := do
    let declared ← match entry.origin with
      | .decl name .. => own name
      | _ => pure 0
    return sum + Hashable.hash (entry.origin, entry.priority, entry.post, entry.perm, declared)
  let lemmas ← simplifications.post.foldValuesM simpEntry
    (← simplifications.pre.foldValuesM simpEntry 0)
  let unfolded ← simplifications.toUnfold.foldM (init := 0) fun sum name =>
    return sum + mixHash (Hashable.hash name) (← own name)
  let congruences ← (← getSimpCongrTheorems).lemmas.foldM (init := 0) fun sum _ entries =>
    entries.foldlM (init := sum) fun sum entry => return sum + Hashable.hash (entry.theoremName,
      entry.funName, entry.hypothesesPos, entry.priority) + (← own entry.theoremName)
  let instances := Meta.instanceExtension.getState environment
  let instanceSum ← instances.instanceNames.foldM (init := 0) fun sum name entry =>
    return sum + Hashable.hash (name, entry.priority) + (← own name)
  let erased := simplifications.erased.fold (init := 0) (· + Hashable.hash ·) +
    instances.erased.fold (init := 0) (· + Hashable.hash ·)
  return #[rules, extensions, propagations, ← rulesHash, lemmas, unfolded, congruences, instanceSum,
    erased].foldl mixHash 0

/-- The directory of the records of this module: `roundoff-routes/<module>` in the build that holds
the olean of `TorchLean.Verify.Roundoff.Analysis.Coverage`, beside its `lib` directory, or
`none` when no directory of the search path holds that olean. -/
def recordDirectory? : CoreM (Option System.FilePath) := do
  for root in ← searchPathRef.get do
    let olean := modToFilePath root `TorchLean.Verify.Roundoff.Analysis.Coverage "olean"
    if ← olean.pathExists then
      let build := (root.parent.bind (·.parent)).getD root
      return some (build / "roundoff-routes" / (← getMainModule).toString)
  return none

/-- The file, in the directory of records `directory`, of the record of the route `name` whose
analysis key is `key`. -/
def recordFile (directory : System.FilePath) (name : Name) (key : AnalysisKey) : System.FilePath :=
  let (scalar, mixed, _, added, hypotheses) := key
  directory / s!"{hash (name, scalar, mixed, added, hypotheses)}.olean"

/-- `description` as the arguments of `_route.description`: its status, budget size, whether it
uses the IEEE hypothesis, the number of premise classes and of caveats, each class and its count,
each caveat and each primitive. -/
def encodeDescription (description : Description) : Expr :=
  mkAppN (mkConst `_route.description) (#[
      mkStrLit (if description.status == .proved then "proved" else "conditional"),
      mkRawNatLit description.budgetSize, mkRawNatLit (if description.usesIEEE then 1 else 0),
      mkRawNatLit description.premiseCounts.size, mkRawNatLit description.caveats.size] ++
    description.premiseCounts.flatMap (fun (kind, count) => #[mkStrLit kind, mkRawNatLit count]) ++
    description.caveats.map mkStrLit ++ description.primitives.map (Lean.mkConst ·))

/-- The description that `encodeDescription` wrote as `value`, if it is one. -/
def decodeDescription? (value : Expr) : Option Description := do
  let arguments := value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let text (position : Nat) : Option String := match arguments[position]? with
    | some (.lit (.strVal value)) => some value
    | _ => none
  let status ← match ← text 0 with
    | "proved" => some CoverageStatus.proved
    | "conditional" => some .conditional
    | _ => none
  let budgetSize ← natural 1
  let usesIEEE := (← natural 2) == 1
  let classCount ← natural 3
  let caveatCount ← natural 4
  let premiseCounts ← (Array.range classCount).mapM fun index =>
    return (← text (5 + 2 * index), ← natural (6 + 2 * index))
  let start := 5 + 2 * classCount
  let caveats ← (Array.range caveatCount).mapM (text <| start + ·)
  let primitives ← (arguments.extract (start + caveatCount)).mapM fun
    | .const name _ => some name
    | _ => none
  return { status, budgetSize, premiseCounts, caveats, primitives, usesIEEE }

/-- `arms` as the arguments of `_route.arms`: for each, its name and whether this module generated
it, and for a generated one the positions of its input bounds, the propagation theorems and
primitive theorems its proof uses and its auxiliary lemmas, each list after its length. -/
def encodeArms (arms : Array RecordedArm) : Expr :=
  mkAppN (mkConst `_route.arms) <| arms.flatMap fun arm =>
    match arm.generated? with
    | none => #[Lean.mkConst arm.name, mkRawNatLit 0]
    | some generated =>
      #[Lean.mkConst arm.name, mkRawNatLit 1, mkRawNatLit generated.bounds.size] ++
        generated.bounds.map mkRawNatLit ++ #[mkRawNatLit generated.propagations.size] ++
        generated.propagations.map (Lean.mkConst ·) ++ #[mkRawNatLit generated.primitives.size] ++
        generated.primitives.map (Lean.mkConst ·) ++ #[mkRawNatLit generated.auxiliary.size] ++
        generated.auxiliary.map (Lean.mkConst ·.name)

/-- The propagation theorems that `encodeArms` wrote as `value`, each generated one with its
statement, proof and auxiliary lemmas from `constants`, if it is such a value. -/
def decodeArms? (constants : Std.HashMap Name ConstantInfo) (value : Expr) :
    Option (Array RecordedArm) := Id.run do
  let arguments := value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let constant (position : Nat) : Option Name := match arguments[position]? with
    | some (.const name _) => some name
    | _ => none
  -- The list of `count` names after the length at `position`, and the position after it.
  let names (position : Nat) : Option (Array Name × Nat) := do
    let count ← natural position
    return (← (Array.range count).mapM (constant <| position + 1 + ·), position + 1 + count)
  let mut position := 0
  let mut arms := #[]
  while position < arguments.size do
    let (some name, some generated) := (constant position, natural (position + 1)) |
      return none
    position := position + 2
    if generated == 0 then
      arms := arms.push { name, generated? := none }
      continue
    let some (.thmInfo statement) := constants[name]? | return none
    let some count := natural position | return none
    let some bounds := (Array.range count).mapM (natural <| position + 1 + ·) | return none
    position := position + 1 + count
    let some (propagations, next) := names position | return none
    let some (primitives, next) := names next | return none
    let some (auxiliary, next) := names next | return none
    position := next
    let some auxiliary := auxiliary.mapM (constants[·]?) | return none
    let generated : PropagationTheorem :=
      { type := statement.type, proof := statement.value, bounds, propagations, auxiliary,
        primitives }
    arms := arms.push { name, generated? := some generated }
  return some arms

/-- The propagation theorems among `arms` that this module generated, each after its auxiliary
lemmas, as the record of a route keeps them: each constant once, and none of `declarations`, as an
auxiliary lemma may serve several of them. -/
def armConstants (declarations : Array ConstantInfo) (arms : Array RecordedArm) :
    Array ConstantInfo := Id.run do
  let mut seen : NameSet := declarations.foldl (·.insert ·.name) {}
  let mut constants := #[]
  for arm in arms do
    let some generated := arm.generated? | continue
    let statement : ConstantInfo := .thmInfo
      { name := arm.name, levelParams := [], type := generated.type, value := generated.proof }
    for info in generated.auxiliary.push statement do
      unless seen.contains info.name do
        seen := seen.insert info.name
        constants := constants.push info
  return constants

/-- The name of the status `status` of a route that got no theorem, as a recorded failure keeps
it (`decodeFailure?`). -/
def failureStatusName (status : CoverageStatus) : String :=
  if status == .unsupported then "unsupported" else "failed"

/-- The recorded failure that `saveRecord` wrote as the arguments `value` of `_route.failure`, the
name of the status (`failureStatusName`) and the reason, if it is one. -/
def decodeFailure? (value : Expr) : Option RecordedOutcome :=
  match value.getAppArgs with
  | #[.lit (.strVal status), .lit (.strVal reason)] =>
    if status == failureStatusName .unsupported then some (.failure .unsupported reason)
    else if status == failureStatusName .failed then some (.failure .failed reason)
    else none
  | _ => none

/-- Write `record` to `file`, as the constants of an olean: the computation as the type of an
axiom, a note with the key, and what the analysis found. A theorem is written as its declarations,
the statement and proof as a theorem, its description as the arguments of a definition
(`encodeDescription`), the propagation theorems it applies that this module generated
(`armConstants`), and all it applies as the arguments of a definition (`encodeArms`), and its
note holds the number of binders, the number of declarations and the labels too. A failure is
written as the name of its status and its reason, the arguments of a definition. It is written to
a file of its own first and then renamed, so that a record is read whole or not at all. -/
def saveRecord (file : System.FilePath) (record : RouteRecord) : IO Unit := do
  let computation : ConstantInfo := .axiomInfo
    { name := `_route.computation, levelParams := [], type := record.computation,
      isUnsafe := false }
  let definition (name : Name) (value : Expr) : ConstantInfo := .defnInfo
    { name, levelParams := [], type := .sort .zero, hints := .opaque, safety := .safe, value }
  let note (kept count : Nat) (functions : Array String) : ConstantInfo :=
    definition `_route.note (mkAppN (mkConst `_route.note) (#[mkRawNatLit record.key.toNat,
      mkRawNatLit kept, mkRawNatLit count] ++ functions.map mkStrLit))
  let constants := match record.outcome with
    | .analysis type proof kept functions declarations description? arms =>
      let statement : Array ConstantInfo :=
        #[.thmInfo { name := `_route.theorem, levelParams := [], type, value := proof }] ++
          (description?.toArray.map (definition `_route.description <| encodeDescription ·)) ++
          armConstants declarations arms ++
          (if arms.isEmpty then #[] else #[definition `_route.arms (encodeArms arms)])
      declarations.push computation ++ statement |>.push (note kept declarations.size functions)
    | .failure status reason =>
      #[computation, definition `_route.failure (mkAppN (mkConst `_route.failure)
        #[mkStrLit (failureStatusName status), mkStrLit reason]), note 0 0 #[]]
  if let some directory := file.parent then IO.FS.createDirAll directory
  let written := file.addExtension s!"{← IO.Process.getPID}"
  saveModuleData written `_route
    { isModule := false, imports := #[], constNames := constants.map (·.name), constants,
      extraConstNames := #[], entries := #[] }
  IO.FS.rename written file

/-- The record that `saveRecord` wrote to `file`, if the file holds one. -/
def loadRecord? (file : System.FilePath) : IO (Option RouteRecord) := do
  unless ← file.pathExists do return none
  -- The record's terms stay in the region that holds them, which is never freed.
  let (data, _) ← readModuleData file
  let some (.defnInfo note) := data.constants.back? | return none
  let arguments := note.value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let (some key, some kept, some count) := (natural 0, natural 1, natural 2) | return none
  let functions := (arguments.extract 3).filterMap fun
    | .lit (.strVal value) => some value
    | _ => none
  let some (.axiomInfo computation) := data.constants[count]? | return none
  let named : Std.HashMap Name ConstantInfo :=
    data.constants.foldl (fun named info => named.insert info.name info) {}
  if let some failure := named[`_route.failure]? then
    let some outcome := failure.value?.bind decodeFailure? | return none
    return some { key := key.toUInt64, computation := computation.type, outcome }
  let some (.thmInfo statement) := data.constants[count + 1]? | return none
  let description? := match named[`_route.description]? with
    | some (.defnInfo description) => decodeDescription? description.value
    | _ => none
  let some arms := (match named[`_route.arms]? with
    | some (.defnInfo arms) => decodeArms? named arms.value
    | some _ => none
    | none => some #[]) | return none
  return some { key := key.toUInt64, computation := computation.type,
                outcome := .analysis statement.type statement.value kept functions
                  (data.constants.extract 0 count) description? arms }

/-- Where the record of a route goes, the keys it has, and the record an earlier build left there
with its key and the route's computation, if any (`lookupRecord`). -/
structure RecordLookup where
  /-- The file of the record, if there is a build directory for it. -/
  file? : Option System.FilePath
  /-- The key of a record of a theorem (`recordKey`). -/
  key : UInt64
  /-- The key of a record of a failure: `key` with the rest of what the search reads
  (`searchInputs`). -/
  failureKey : UInt64
  /-- The record an earlier build left, with its key and this computation. -/
  found? : Option RouteRecord

/-- The key of a record of `outcome`: that of a theorem (`RecordLookup.key`), whose record the
kernel checks again, or that of a failure (`RecordLookup.failureKey`), which nothing checks. -/
def RecordLookup.keyOf (lookup : RecordLookup) : RecordedOutcome → UInt64
  | .analysis .. => lookup.key
  | .failure .. => lookup.failureKey

/-- The records that one `#roundoff_coverage` command reads and writes: their directory, the part
of a failure's key that the environment of the command fixes (`searchInputs`), and the lookups
(`lookupRecord`) of its routes so far, by analysis key. -/
structure Records where
  /-- The directory of the records, if there is a build directory for them. -/
  directory? : Option System.FilePath
  /-- What the search reads in the environment of the command (`searchInputs`). -/
  searched : UInt64
  /-- The lookups so far, by analysis key. -/
  lookups : IO.Ref (Std.HashMap AnalysisKey RecordLookup)

/-- The records of a `#roundoff_coverage` command of this module, in its build's directory of
records (`recordDirectory?`), with what the search reads in the environment now. -/
def Records.ofBuild : CoreM Records :=
  return { directory? := ← recordDirectory?, searched := ← searchInputs, lookups := ← IO.mkRef {} }

/-- The lookup of the record of the route `name` whose analysis key is `key`, once per key in
`records`. The record an earlier build left is used only when it has the route's computation and
the key of what it records (`RecordLookup.keyOf`), and not at all while the environment variable
`TORCHLEAN_ROUNDOFF_FRESH` is set. -/
def lookupRecord (records : Records) (name : Name) (key : AnalysisKey) : CoreM RecordLookup := do
  if let some lookup := (← records.lookups.get)[key]? then return lookup
  let file? := records.directory?.map (recordFile · name key)
  let theoremKey ← recordKey key
  let fresh := (← IO.getEnv "TORCHLEAN_ROUNDOFF_FRESH").isSome
  let record? ← match file? with
    | some file => if fresh then pure none else (do try loadRecord? file catch _ => pure none)
    | none => pure none
  let lookup : RecordLookup :=
    { file?, key := theoremKey, failureKey := mixHash theoremKey records.searched, found? := none }
  let lookup := { lookup with found? := record?.filter fun record =>
    record.key == lookup.keyOf record.outcome && record.computation == key.2.2.1 }
  records.lookups.modify (·.insert key lookup)
  return lookup

/-- Analyze one route, declare its theorem as `name` when the analysis succeeds, and describe the
outcome. An analysis whose statement the theorem of an earlier route has (`sameStatement?`)
records that theorem, with that route's description of it (`CoverageEntry.reusing`), instead of
declaring another. The theorem keeps the binders at `added`, those of the contracts of functions,
whose hypotheses are at `hypotheses`, and the implicit arguments, instances and hypotheses of the
computation (`optionalArguments`) only where its statement or proof uses them. A configured route
over the heartbeat budget, and only such a route, is analyzed once more when its callees have
propagation theorems (`calleePropagations`), with these as rules, keeping the ones its proof
applies (`propagationClosure`) as its arms, unless an earlier route has its statement. That
analysis and the reading of its proof each have a budget of their own. The first analysis is the
one `started?` runs, if it is given (`adoptAnalysis`). With `recorded?`, what an earlier build
found (`RecordedOutcome`) stands for the analysis. A theorem is declared after the propagation
theorems it applies, the kernel checking them, it and its declarations here, and described as
recorded but for its reference, which is printed again, unless that fails, when the route is
analyzed. A failure is the route's outcome as it was recorded, and nothing is analyzed. The
outcome comes with what to record of it: its theorem or failure, and nothing for a recorded one. -/
def coverRoute (entry : CoverageEntry) (computation : Expr) (mixed : Bool) (name : Name)
    (ref : Syntax) (added : Array Nat := #[]) (hypotheses : Array (Nat × String) := #[])
    (started? : Option (Task (Except Exception TaskAnalysis)) := none)
    (recorded? : Option RecordedOutcome := none) :
    TermElabM (CoverageEntry × Option RecordedOutcome) := do
  -- A recorded failure stands for the analysis, which ends as it ended.
  if let some (.failure status reason) := recorded? then
    return ({ entry with status, reason }, none)
  let saved ← saveState
  let base ← getEnv
  let analyze := analyzeRoute computation mixed added hypotheses
  let declare (result : Expr × Expr × Nat × Array String) := do
    addDecl (.thmDecl { name, levelParams := [], type := result.1, value := result.2.1 })
    addDocStringCore name s!"Bound on the {entry.mode} error of the `{entry.routeText}` route of \
      `{entry.operator}` against its real reference, for the {entry.scalar} scalar, generated \
      by `#roundoff_coverage`.{(entry.route.map (·.sampleNote)).getD ""}"
    return (name, result)
  let reuse (result : Expr × Expr × Nat × Array String) := do
    match ← sameStatement? result.1 with
    | some earlier => pure (earlier.evidence, result)
    | none => declare result
  let replayed? ← match recorded? with
    | some (.analysis type proof kept functions declarations _ recordedArms) =>
      let known ← generatedPropagations.get
      let replay := withOptions (Elab.async.set · false) do
        -- The propagation theorems this module generated stay its own for the routes after it,
        -- as when they were generated, unless it has generated them again.
        let module ← getMainModule
        for arm in recordedArms do
          match arm.generated? with
          | none => recordDeclared arm.name
          | some generated =>
            unless (← generatedPropagations.get).contains (module, arm.name) do
              generatedPropagations.modify (·.insert (module, arm.name) generated)
        restorePropagations (recordedArms.map (·.name))
        restoreDeclarations declarations
        reuse (type, proof, kept, functions)
      match ← tryCatchRuntimeEx (some <$> replay) fun _ => pure none with
      | some generated => pure (some generated)
      | none => do saved.restore; generatedPropagations.set known; pure none
    | _ => pure none
  let (known?, recordedArms) : Option Description × Array Name := match replayed?, recorded? with
    | some _, some (.analysis _ _ _ _ _ description? arms) => (description?, arms.map (·.name))
    | _, _ => (none, #[])
  let mut generated ← match replayed? with
    | some generated => pure (.ok generated)
    | none => do
      let analyzed ← match started? with
        | some task => adoptAnalysis task
        | none => tryCatchRuntimeEx (Except.ok <$> analyze) (pure ∘ Except.error)
      match analyzed with
      | .ok result => tryCatchRuntimeEx (Except.ok <$> reuse result) (pure ∘ Except.error)
      | .error error => pure (.error error)
  let mut arms := recordedArms
  let mut auxiliary := #[]
  let mut composed := ""
  let mut scope? := none
  if let .error error := generated then
    if error.isMaxHeartbeat && entry.scalar == CoverageScalar.configured.label then
      saved.restore
      -- Later declarations get the macro scopes the first attempt left, as without a second one.
      let scope := (← getThe Core.State).nextMacroScope
      scope? := some scope
      try
        let (candidates, failures) ← calleePropagations base computation mixed
        if ← isTracingEnabledFor `roundoff then
          for failure in failures do
            addTrace `roundoff m!"no propagation theorem for {name}: {failure}"
        let missing := if failures.isEmpty then "" else
          s!" ({failures.size} callees whose propagation theorems failed)"
        if candidates.isEmpty then
          unless failures.isEmpty do
            composed := s!"; no propagation theorem of its callees{missing}"
        else
          -- The propagation theorems and auxiliary lemmas the proof uses are kept, and nothing
          -- else of the attempt.
          let attempt ← tryCatchRuntimeEx (Except.ok <$> do
              let result ← withCurrHeartbeats analyze
              withCurrHeartbeats do
                let kept ← addedDeclarations base #[result.1, result.2.1]
                let unsupplied ← unsuppliedBounds result.2.1 kept
                unless unsupplied.isEmpty do
                  throwError "roundoff: the input bounds of {unsupplied} are premises"
                return (result, ← propagationClosure #[result.1, result.2.1] kept, kept))
            (pure ∘ Except.error)
          saved.restore
          match attempt with
          | .ok (result, used, kept) =>
            match ← sameStatement? result.1 with
            | some earlier => generated := .ok (earlier.evidence, result)
            | none =>
              arms := used
              auxiliary := kept
              generated ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
                  restorePropagations used
                  restoreDeclarations kept
                  declare result)
                (pure ∘ Except.error)
          | .error second =>
            composed := s!"; with the propagation theorems of {candidates.size} routes of its \
              callees as rules{missing}: {← failureReason second}"
      finally
        modifyThe Core.State fun state => { state with nextMacroScope := scope }
  let (described, description?) ← match generated with
    | .error error => do
      let reason := (← failureReason error) ++ composed
      saved.restore
      let unsupported := reason.startsWith "roundoff: no numerical rule" ||
        reason.startsWith "roundoff: no proved arithmetic rule"
      pure ({ entry with status := if unsupported then .unsupported else .failed, reason }, none)
    | .ok (evidence, type, proof, arity, functions) => do
      if evidence == name then addDeclarationRangesFromSyntax name ref
      -- A theorem of an earlier route keeps that route's description, not one of this proof.
      match (coverageExtension.getState (← getEnv)).find? (·.evidence == evidence) with
      | some earlier => pure (entry.reusing earlier, none)
      | none =>
        let entry := { entry with evidence, status := .conditional, propagations := arms }
        tryCatchRuntimeEx (do
            let described ← withCurrHeartbeats <|
              describeTheorem entry arity type proof functions auxiliary known?
            pure (described, some described.description))
          fun error => return ({ entry with
            caveats := #[s!"the statement was not classified: {← failureReason error}"] }, none)
  -- Describing a composed theorem prints it, which takes macro scopes too.
  if let some scope := scope? then
    modifyThe Core.State fun state => { state with nextMacroScope := scope }
  if replayed?.isSome then return (described, none)
  match generated with
  | .error _ => return (described, some (.failure described.status described.reason))
  | .ok (_, type, proof, kept, functions) =>
    let environment ← getEnv
    let declarations ← declarationsUsed (environment.getModuleIdxFor? · |>.isSome) #[type, proof]
    let recordedArms : Array RecordedArm ← arms.mapM fun name => do
      if (environment.getModuleIdxFor? name).isSome then return { name, generated? := none }
      return { name, generated? := ← propagationTheorem? name }
    return (described,
      some (.analysis type proof kept functions declarations description? recordedArms))

end TorchLean.Roundoff
