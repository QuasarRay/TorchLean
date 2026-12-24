/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reading.Basic
public meta import Lean.Elab.Command
public meta import Lean.Elab.Tactic.ElabTerm
public meta import Lean.Meta.Match.MatcherInfo

/-!
# Reading a translated definition

`readDeclaration f` reads the definition `f` that a translator wrote: it defines `f.spec`, a
function on the readings of the arguments of `f` (`TorchLean.Verify.Reading.Basic`), and proves
`f.reads : Rel f f.spec`. For a function of one argument that is

  `∀ x x', Rel x x' → Rel (f x) (f.spec x')`.

The reading is computed from the definition of `f`, one subterm at a time:

- a variable bound in `f` reads as the variable of its reading;
- `fun x => b` reads as `fun x' => b'`, and `let x := v; b` as `let x' := v'; b'`;
- an application `c a₁ … aₙ` of a constant reads by a theorem tagged `reading`, a statement
  `Rel (c a₁ … aₖ) c'` whose premises `Rel t ?t'` are read in turn, applied to the readings of the
  remaining arguments (`Rel.app`). The theorems `f.reads` of the definitions read so far are
  tagged, so a call reads as a call of the callee's `spec`;
- a `match` is unfolded to the `casesOn` of its type, which reads by such a theorem, and a
  reducible constant without a theorem is unfolded, as is a method of a reducible instance.

The reading fails, and adds nothing, when a constant has no tagged theorem: the error names it.
`readAll ns` reads every definition of the namespace `ns`, each after the definitions it mentions,
skips those it cannot read, and reports which were read and why the others were not. Nothing here
depends on the source language: a language package gives its commands over `readDeclaration` and
`readAll`, as the Rust bridge's `rust_reads` and `rust_reads_all`.
-/

public meta section

namespace TorchLean.Reading

open Lean Meta Elab Command

/-- The theorems tagged `reading`, by the head constant of the left-hand side of their conclusion
`Rel lhs rhs`. -/
structure Readings where
  /-- The tagged theorems about a constant, in the order they were tagged. -/
  byHead : NameMap (Array Name) := {}
  deriving Inhabited

/-- The extension holding the theorems tagged `reading`. -/
initialize readingsExt : SimpleScopedEnvExtension (Name × Name) Readings ←
  registerSimpleScopedEnvExtension {
    addEntry := fun s (head, thm) =>
      { byHead := s.byHead.insert head ((s.byHead.getD head #[]).push thm) }
    initial := {}
  }

/-- The two sides of `Rel lhs rhs`. -/
def matchRel? (e : Expr) : Option (Expr × Expr) :=
  if e.isAppOfArity ``Reads.Rel 5 then some (e.getArg! 3, e.getArg! 4) else none

/-- The head constant of the left-hand side of a theorem `∀ …, Rel lhs rhs`. -/
def readingHead (thm : Name) : MetaM Name := do
  let info ← getConstInfo thm
  forallTelescope info.type fun _ concl => do
    let some (lhs, _) := matchRel? concl
      | throwError "the conclusion of `{thm}` is not of the form `Rel lhs rhs`"
    let .const head _ := lhs.getAppFn
      | throwError "the left-hand side of `{thm}` is not an application of a constant"
    pure head

/-- `@[reading]` tags a theorem `∀ …, Rel (c a₁ … aₖ) c'` as the reading of the constant `c`. Its
hypotheses of the form `Rel t ?t'` are read in turn when it is used, its instance arguments are
synthesized, and its other arguments must be determined by those. -/
initialize registerBuiltinAttribute {
  «name» := `reading
  descr := "the reading of a constant of translated code"
  applicationTime := .afterTypeChecking
  add := fun thm _ kind => do
    let head ← (readingHead thm).run' {} {}
    readingsExt.add (head, thm) kind
}

/-- The variables bound in the term being read, each with the variable of its reading and the
proof that it is read so. -/
structure ReadContext where
  /-- A variable of the translated code ↦ the variable of its reading and the proof of `Rel`. -/
  vars : FVarIdMap (Expr × Expr) := {}

/-- The monad of `readTerm`. -/
abbrev ReadM := ReaderT ReadContext MetaM

/-- The type in which values of the type `ρ` are read, with its `Reads` instance. -/
def readingType (ρ : Expr) : MetaM (Expr × Expr) := do
  let u ← getLevel ρ
  let v ← mkFreshLevelMVar
  let τ ← mkFreshExprMVar (mkSort v)
  let inst ←
    try synthInstance (mkApp2 (mkConst ``Reads [u, v]) ρ τ)
    catch _ => throwError "no reading for the type{indentExpr ρ}"
  pure (← instantiateMVars τ, inst)

/-- `Rel x x'`, at the `Reads` instance of the type of `x`. -/
def mkRel (x x' : Expr) : MetaM Expr := do
  let ρ ← inferType x
  let τ ← inferType x'
  let u ← getLevel ρ
  let v ← getLevel τ
  let inst ← synthInstance (mkApp2 (mkConst ``Reads [u, v]) ρ τ)
  pure (mkApp5 (mkConst ``Reads.Rel [u, v]) ρ τ inst x x')

mutual

/-- The reading `e'` of the term `e` of translated code and a proof of `Rel e e'`. -/
partial def readTerm (e : Expr) : ReadM (Expr × Expr) := do
  let e := (← instantiateMVars e).consumeMData.headBeta
  match e with
  | .fvar fvarId =>
    match (← read).vars.get? fvarId with
    | some reading => pure reading
    | none => throwError "no reading for the variable{indentExpr e}"
  | .lam .. => readLambda e
  | .letE .. => readLet e
  | .app .. | .const .. => readApp e
  | _ => throwError "no reading for the term{indentExpr e}"

/-- `fun x => b` reads as `fun x' => b'`, where `b'` is the reading of `b` under `Rel x x'`. -/
partial def readLambda (e : Expr) : ReadM (Expr × Expr) := do
  let .lam binder type body info := e | unreachable!
  let (type', _) ← readingType type
  withLocalDecl binder info type fun x =>
  withLocalDecl (binder.appendAfter "'") info type' fun x' => do
  withLocalDeclD (binder.appendAfter "_reads") (← mkRel x x') fun h => do
    let (body', proof) ← withReader
      (fun context => { context with vars := context.vars.insert x.fvarId! (x', h) })
      (readTerm (body.instantiate1 x))
    let e' ← mkLambdaFVars #[x'] body'
    let proof ← mkLambdaFVars #[x, x', h] proof
    pure (e', ← mkAppOptM ``Rel.lam #[none, none, none, none, none, none, e, e', proof])

/-- `let x := v; b` reads as `let x' := v'; b'`. -/
partial def readLet (e : Expr) : ReadM (Expr × Expr) := do
  let .letE binder type value body _ := e | unreachable!
  let (value', valueProof) ← readTerm value
  withLetDecl binder type value fun x => do
  withLetDecl (binder.appendAfter "'") (← inferType value') value' fun x' => do
  withLetDecl (binder.appendAfter "_reads") (← mkRel x x') valueProof fun h => do
    let (body', proof) ← withReader
      (fun context => { context with vars := context.vars.insert x.fvarId! (x', h) })
      (readTerm (body.instantiate1 x))
    pure (← mkLetFVars #[x'] body', ← mkLetFVars #[x, x', h] proof)

/-- The reading of `f a₁ … aₙ` from the reading `f'` of `f`: `f' a₁' … aₙ'`. -/
partial def readArgs (f' proof : Expr) (args : Array Expr) : ReadM (Expr × Expr) := do
  let mut f' := f'
  let mut proof := proof
  for arg in args do
    let (arg', argProof) ← readTerm arg
    proof ← mkAppM ``Rel.app #[proof, argProof]
    f' := (mkApp f' arg').headBeta
  pure (f', proof)

/-- Fill the arguments `ms` of a tagged theorem that unifying its left-hand side left open: a
hypothesis `Rel t ?t'` by reading `t`, an instance argument by synthesis. The passes repeat while
one of them fills an argument, since an instance such as `Decidable ?c'` waits for the reading
that determines `?c'`. A premise takes the one reading `readTerm` finds for `t`, with no search
over others. -/
partial def fillPremises (thm : Name) (ms : Array Expr) (infos : Array BinderInfo) :
    ReadM Unit := do
  let mut progress := true
  while progress do
    progress := false
    for m in ms, info in infos do
      if ← m.mvarId!.isAssigned then continue
      let type ← instantiateMVars (← inferType m)
      if info.isInstImplicit then
        if let .some inst ← trySynthInstance type then
          if ← isDefEq m inst then progress := true
      else if let some (x, x') := matchRel? type then
        unless x.hasExprMVar do
          let (reading, proof) ← readTerm x
          unless ← isDefEq x' reading do
            throwError "`{thm}` expects the reading{indentExpr x'}\nof{indentExpr x}\n\
              which reads as{indentExpr reading}"
          unless ← isDefEq m proof do
            throwError "the reading of{indentExpr x}\ndoes not fit `{thm}`"
          progress := true
  -- An instance `Reads ρ ?τ` left open: `ρ` has no reading.
  for m in ms do
    unless ← m.mvarId!.isAssigned do
      let type ← instantiateMVars (← inferType m)
      if type.isAppOfArity ``Reads 2 then
        throwError "no reading for the type{indentExpr (type.getArg! 0)}"
  for m in ms do
    unless ← m.mvarId!.isAssigned do
      throwError "`{thm}` leaves the argument{indentExpr (← inferType m)}\nopen"

/-- Read `e`, an application of the head constant of the tagged theorem `thm`, by `thm`: `none`
when its left-hand side does not match. -/
partial def readBy (thm : Name) (e : Expr) : ReadM (Option (Expr × Expr)) := do
  let info ← getConstInfo thm
  let levels ← mkFreshLevelMVarsFor info
  let (ms, infos, conclusion) ← forallMetaTelescope (info.instantiateTypeLevelParams levels)
  let some (lhs, rhs) := matchRel? conclusion | return none
  let args := e.getAppArgs
  let arity := lhs.getAppNumArgs
  if arity > args.size then return none
  unless ← isDefEq lhs (mkAppN e.getAppFn args[:arity]) do return none
  fillPremises thm ms infos
  let proof ← instantiateMVars (mkAppN (mkConst thm levels) ms)
  some <$> readArgs (← instantiateMVars rhs) proof args[arity:]

/-- An application of a constant reads by a tagged theorem about that constant, the last one tagged
first: the first whose left-hand side matches and whose premises are read decides, and when a
theorem matches but a premise has no reading, that failure is the error. Only a constant with no
matching theorem is unfolded: a `match` to the `casesOn` it compiles to, a reducible constant to
its definition, and a projection of a reducible structure to the field. The proof read from the
unfolded term is stated about the term itself, since Lean's unifier does not unfold a `match`
back. -/
partial def readApp (e : Expr) : ReadM (Expr × Expr) := do
  let f := e.getAppFn
  let .const head _ := f
    | do
      let (f', proof) ← readTerm f
      return ← readArgs f' proof e.getAppArgs
  let mut failure? : Option Exception := none
  for thm in ((readingsExt.getState (← getEnv)).byHead.getD head #[]).reverse do
    let saved ← (saveState : MetaM Meta.SavedState)
    try
      if let some reading ← readBy thm e then return reading
      saved.restore
    catch ex =>
      saved.restore
      if failure?.isNone then failure? := some ex
  if let some ex := failure? then throw ex
  if (← isMatcher head) || (← isReducible head) then
    if let some e' ← delta? e then
      let (reading, proof) ← readTerm (← Core.betaReduce e')
      return (reading, ← mkExpectedTypeHint proof (← mkRel e reading))
  if ← isProjectionFn head then
    -- A method of an instance that is a reducible structure: the method's definition.
    let e' ← whnfR e
    if e' != e then return ← readTerm e'
  throwError "no reading for the constant `{head}`"

end

/-- The parameters of a translated function that stay parameters of its reading: the type
parameters, each with the type `T'` its values are read in and an instance of `Reads T T'`. -/
structure Generics where
  /-- The type parameters of the function. -/
  types : Array Expr
  /-- The types their values are read in, one per type parameter. -/
  readings : Array Expr
  /-- The instances `Reads T T'`. -/
  instances : Array Expr

/-- Run `k` on the definition `value` of a translated function with its leading type parameters
introduced, each `T` with `T'` and `[Reads T T']`, after those of `generics`. -/
partial def withGenerics {α : Type} (value : Expr) (k : Generics → Expr → MetaM α)
    (generics : Generics := { types := #[], readings := #[], instances := #[] }) : MetaM α := do
  match value with
  | .lam binder type body _ =>
    if type.isSort then
      withLocalDecl binder .implicit type fun T =>
      withLocalDecl (binder.appendAfter "'") .implicit type fun T' => do
        let u ← getLevel T
        withLocalDecl `inst .instImplicit (mkApp2 (mkConst ``Reads [u, u]) T T') fun inst =>
          withGenerics (body.instantiate1 T) k
            { types := generics.types.push T, readings := generics.readings.push T',
              instances := generics.instances.push inst }
    else k generics value
  | _ => k generics value

/-- The name of the reading of the translated function `f`, and of its theorem. -/
def specName (f : Name) : Name := f ++ `spec

@[inherit_doc specName] def readsName (f : Name) : Name := f ++ `reads

/-- Add the definition `f.spec` and the theorem `f.reads : Rel f f.spec`, tagged `reading`, for the
translated function `f`. Inside a module the definition of `f.spec` is exported, so that the
modules that import this one compute with the reading. On a failure `f.spec` may stay;
`readDeclaration` adds nothing then. -/
def declareReading (f : Name) : MetaM Unit := do
  let .defnInfo info ← getConstInfo f
    | throwError "`{f}` is not a definition"
  let value := info.value
  if value.hasSorry then
    throwError "the translation of `{f}` is incomplete (`sorry`)"
  let levels := info.levelParams.map mkLevelParam
  let (statement, proof) ← withGenerics value fun generics body => do
    let (body', proof) ← (readTerm body).run {}
    let body' ← Core.betaReduce (← instantiateMVars body')
    let spec ← mkLambdaFVars generics.readings body'
    if spec.hasMVar || spec.hasFVar then
      throwError "the reading of `{f}` is not a closed term:{indentExpr spec}"
    -- Exported with its definition, so that the modules that import this one compute with it.
    withExporting <| addDecl <| .defnDecl {
      «name» := specName f, levelParams := info.levelParams, type := ← inferType spec,
      value := spec, hints := .abbrev, safety := .safe }
    setReducibleAttribute (specName f)
    -- The theorem states `Rel (f T…) (f.spec T'…)`, with `f.spec` in place of its value.
    let lhs := mkAppN (mkConst f levels) generics.types
    let specApp := mkAppN (mkConst (specName f) levels) generics.readings
    let binders := generics.types ++ generics.readings ++ generics.instances
    let statement ← mkForallFVars binders (← mkRel lhs specApp)
    let proof ← mkLambdaFVars binders (← mkExpectedTypeHint proof (← mkRel lhs body'))
    pure (← instantiateMVars statement, ← instantiateMVars proof)
  if statement.hasMVar || proof.hasMVar then
    throwError "the reading of `{f}` is not determined:{indentExpr statement}"
  addDecl <| .thmDecl {
    «name» := readsName f, levelParams := info.levelParams, type := statement, value := proof }
  readingsExt.add (f, readsName f) .global

/-- Read the translated function `f`: add `f.spec` and `f.reads : Rel f f.spec`, tagged `reading`,
or, when `f` cannot be read, add nothing, not the `spec` either, and fail with the reason. -/
def readDeclaration (f : Name) : CommandElabM Unit := do
  let saved ← get
  try
    liftTermElabM <| declareReading f
  catch ex =>
    set saved
    throw ex

/-- The definitions (`def`) whose names start with `ns`, each after the ones its definition
mentions, without the auxiliary ones, the matchers and the readings this module adds. A type alias
or an instance is among them. Definitions that do not mention each other come in the order of
their names. -/
partial def translatedDefinitions (ns : Name) : MetaM (Array Name) := do
  let env ← getEnv
  let mut candidates : Array Name := #[]
  for (c, info) in env.constants.toList do
    unless ns.isPrefixOf c && c != ns do continue
    unless info matches .defnInfo _ do continue
    if c.isInternalDetail || (← isMatcher c) then continue
    if c.getString! == "spec" || c.getString! == "reads" then continue
    candidates := candidates.push c
  candidates := candidates.qsort fun a b => a.toString < b.toString
  let isCandidate : NameSet := candidates.foldl (·.insert ·) {}
  let rec visit (c : Name) : StateT (NameSet × Array Name) MetaM Unit := do
    if (← get).1.contains c then return
    modify fun (seen, order) => (seen.insert c, order)
    if let .defnInfo info ← getConstInfo c then
      let used := info.value.getUsedConstants.filter isCandidate.contains
      for callee in used.qsort fun a b => a.toString < b.toString do
        visit callee
    modify fun (seen, order) => (seen, order.push c)
  let (_, (_, order)) ← (candidates.forM visit).run ({}, #[])
  pure order

/-- What `readAll` did: the definitions it read, in order, and the others, each with the reason it
could not read them, on one line. -/
structure Report where
  /-- The definitions read. -/
  read : Array Name := #[]
  /-- The definitions not read, with the reason. -/
  failed : Array (Name × String) := #[]

/-- Read every definition whose name starts with `ns` (`translatedDefinitions`), each after the
definitions it mentions, so that a function is read after the functions it calls. A definition
that cannot be read is skipped and adds nothing: a type alias and an instance are among those. -/
def readAll (ns : Name) : CommandElabM Report := do
  let mut report : Report := {}
  for f in ← liftTermElabM (translatedDefinitions ns) do
    try
      readDeclaration f
      report := { report with read := report.read.push f }
    catch ex =>
      let reason := (← ex.toMessageData.toString).replace "\n" " "
      report := { report with failed := report.failed.push (f, reason) }
  return report

end TorchLean.Reading
