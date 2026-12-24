/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Reads
public import TorchLean.Verify.Reading.Derive
public meta import Lean.Elab.Command
public meta import Lean.PrettyPrinter

/-!
# Reading structures and enums

Aeneas translates a Rust struct to a Lean `structure` and an enum to an `inductive`, with the
same fields over its model of Rust's types: a `struct Point { x: u32, y: u32 }` becomes a
structure with two fields of type `U32`. `readType T` reads any such type `T`, a structure or an
inductive type with type parameters and without indices or recursion, in one pass, with no
per-type code:

- the type of its readings. When every field reads as its own type at the readings of the type
  parameters, as a field of type `T`, `Option T` or `Bool` does, `T` reads as `T` itself at those
  readings (`Option α` as `Option α'`). Otherwise the command declares `T.spec`, with the same
  constructors and fields over the readings of the fields: `Point.spec` has two fields of type `ℕ`;
- `Rel x y`, by an instance `T.instReads`: for a structure, every field of `y` is a reading of the
  same field of `x`; for another type, the inductive relation `T.Rel` with one constructor per
  constructor of `T`, which relates a value to a value of the same constructor whose fields read
  its fields;
- the readings of the constructors (`T.C.reads : Rel T.C T.spec.C`), of the projections of a
  structure (`T.x.reads`) and of a `match` (`T.casesOn.reads`), tagged `reading`, so that
  `rust_reads` reads a function that builds, reads or matches on values of `T`.

A type that already has a reading, as `Prod` and `Option` have in TorchLean's core, keeps it and
gets only the readings, provided its relation has one of the forms above: the conjunction of the
fields for a structure, or an inductive relation with one constructor per constructor. Each proof
is one term per form, checked when the declaration is added. A type with one constructor and no
field reads its `match` as the branch, since all its values are equal up to eta.

`translatedTypes ns` lists the inductive types of a namespace, each after the types its fields
mention, for `rust_reads_all`.
-/

public meta section

namespace TorchLean.Rust

open Lean Meta Elab Command Term TorchLean.Reading

/-- What `readType` uses of an inductive type `T`. -/
structure TypeShape where
  /-- The type. -/
  type : Name
  /-- The names of its type parameters. -/
  params : Array Name
  /-- Whether each type parameter is a `Type _`, else a `Sort _`. -/
  isType : Array Bool
  /-- The constructors, each with the names of its fields and the syntax of their readings. -/
  ctors : Array (Name × Array Name × Array Term)
  /-- Whether every field reads in its own type at the readings of the type parameters. -/
  same : Bool
  /-- The projections of a structure, in field order, and none for another type. -/
  projections : Array Name
  /-- The type `T` reads in, when an instance of `Reads` already reads it. -/
  existing : Option Name
  /-- The inductive relation of that instance, when it is not the conjunction of the fields. -/
  existingRel : Option Name

/-- The name of the type of the readings of `T`, when it is not `T` itself. -/
def typeSpecName (T : Name) : Name := T ++ `spec

/-- The name of the inductive relation of a type `T` that is not a structure. -/
def relName (T : Name) : Name := T ++ `Rel

/-- The name of field `j` in a generated declaration: its own name, or `a{j}` when it has none. -/
def fieldName (userName : Name) (j : Nat) : Name :=
  if userName.hasMacroScopes || !userName.isAtomic || userName.isAnonymous then
    Name.mkSimple s!"a{j}"
  else userName

/-- Run `k` with a reading `α'` of each type parameter `α` and an instance `Reads α α'`. -/
partial def withReadingParams {β : Type} (params : Array Expr) (primed : Array Name)
    (k : Array Expr → TermElabM β) (i : Nat := 0) (readings : Array Expr := #[]) :
    TermElabM β := do
  if h : i < params.size then
    let p := params[i]
    withLocalDecl primed[i]! .implicit (← inferType p) fun p' => do
      let u ← getLevel p
      withLocalDecl `inst .instImplicit (mkApp2 (mkConst ``Reads [u, u]) p p') fun _ =>
        withReadingParams params primed k (i + 1) (readings.push p')
  else k readings

/-- The type `T` reads in and the inductive relation of its instance, when an instance of `Reads`
already reads `self`, an application of `T` to its parameters. -/
def existingReading (self : Expr) : TermElabM (Option Name × Option Name) := do
  let u ← getLevel self
  let v ← mkFreshLevelMVar
  let τ ← mkFreshExprMVar (mkSort v)
  let .some inst ← trySynthInstance (mkApp2 (mkConst ``Reads [u, v]) self τ) | return (none, none)
  let τ ← instantiateMVars τ
  let v ← instantiateLevelMVars v
  let rel ← withLocalDeclD `x self fun x => withLocalDeclD `y τ fun y => do
    let rel := mkApp5 (mkConst ``Reads.Rel [u, v]) self τ inst x y
    let e ← withTransparency .instances <| whnf rel
    let some r := e.getAppFn.constName? | return none
    if r == ``And || r == ``True || !(← isInductive r) then return none
    return some r
  return (τ.getAppFn.constName?, rel)

/-- Read the shape of `T`: its type parameters, and the reading of each field of each
constructor, at a reading `α'` of each type parameter `α`. It fails when `T` has indices, is
recursive or one of several mutual types, has a parameter that is not a type, has a field whose
type mentions another field, or has a field without a reading. -/
def analyze (T : Name) : TermElabM TypeShape := do
  let info ← getConstInfoInduct T
  unless info.numIndices == 0 do throwError "`{T}` has indices"
  unless info.all.length == 1 do throwError "`{T}` is one of several mutually inductive types"
  if info.isRec then throwError "`{T}` is recursive"
  let levels := info.levelParams.map mkLevelParam
  forallBoundedTelescope (info.type.instantiateLevelParams info.levelParams levels)
      info.numParams fun params _ => do
    let mut isType := #[]
    let mut names := #[]
    for p in params do
      let .sort u ← whnf (← inferType p)
        | throwError "the parameter `{p}` of `{T}` is not a type"
      isType := isType.push u.dec.isSome
      names := names.push (← p.fvarId!.getUserName).eraseMacroScopes
    withReadingParams params (names.map (·.appendAfter "'")) fun readings => do
      let (existing, existingRel) ← existingReading (mkAppN (mkConst T levels) params)
      let mut ctors := #[]
      let mut same := true
      for ctor in info.ctors do
        let cinfo ← getConstInfoCtor ctor
        let type ← instantiateForall
          (cinfo.type.instantiateLevelParams cinfo.levelParams levels) params
        let (fieldNames, fieldTypes, fieldsSame) ← forallTelescopeReducing type fun fs _ => do
          let mut fieldNames := #[]
          let mut fieldTypes := #[]
          let mut fieldsSame := true
          for f in fs, j in [0:fs.size] do
            let fieldType ← inferType f
            if fieldType.hasAnyFVar (fs.contains <| .fvar ·) then
              throwError "the field {j} of `{ctor}` has a type that mentions another field"
            let reading ← instantiateMVars (← readingType fieldType).1
            if reading != fieldType.replaceFVars params readings then fieldsSame := false
            fieldNames := fieldNames.push (fieldName (← f.fvarId!.getUserName) j)
            fieldTypes := fieldTypes.push
              (← withOptions (pp.fullNames.set · true) (PrettyPrinter.delab reading))
          pure (fieldNames, fieldTypes, fieldsSame)
        same := same && fieldsSame
        ctors := ctors.push (ctor, fieldNames, fieldTypes)
      let env ← getEnv
      let projections :=
        if isStructure env T then (getStructureFields env T).map (T ++ ·) else #[]
      pure { type := T, params := names, isType, ctors, same, projections, existing, existingRel }

/-- The declaration name `n`. -/
def declIdOf (n : Name) : CommandElabM (TSyntax ``Lean.Parser.Command.declId) :=
  `(Lean.Parser.Command.declId| $(mkIdent n):ident)

/-- The identifier `n` as a term. -/
def identTerm (n : Name) : Term := ⟨(mkIdent n).raw⟩

/-- A documentation comment. -/
def docComment (text : String) : TSyntax ``Lean.Parser.Command.docComment :=
  ⟨mkNode ``Lean.Parser.Command.docComment #[mkAtom "/--",
    mkNode ``Lean.Parser.Command.commentBody #[mkAtom (" " ++ text), mkAtom "-/"]]⟩

/-- `@c a₁ … aₙ`. -/
def explicitApp (c : Name) (args : Array Name) : CommandElabM Term :=
  `(@$(mkIdent c) $(args.map identTerm)*)

/-- Conjunct `j` of `n` of the proof `h`: `h.2.….2.1`, or `h.2.….2` for the last. -/
def conjunct (h : Term) (j n : Nat) : CommandElabM Term := do
  let mut path := h
  for _ in [0:j] do path ← `($path.2)
  unless j + 1 == n do path ← `($path.1)
  pure path

/-- `_ _ h₁ … _ _ hₙ`: the binders of a proof of `Rel f g` at `n` arguments. -/
def relBinders (hs : Array Ident) : Array Term :=
  hs.foldl (fun acc h => acc ++ #[identTerm `_, identTerm `_, ⟨h.raw⟩]) #[]

/-- The names of the premises on the fields of a constructor. -/
def premiseNames (fields : Array Name) : Array Ident :=
  fields.map fun n => mkIdent (n.appendBefore "h_")

/-- Elaborate a generated declaration, and fail with its first error instead of logging it. The
declaration has no source position, so it records no info tree, and linters do not read it. -/
def elabGenerated (stx : Syntax) : CommandElabM Unit := do
  let before := (← get).messages
  let trees := (← get).infoState.trees
  modify fun s => { s with messages := {} }
  elabCommand stx
  let produced := (← get).messages
  modify fun s => { s with messages := before ++ produced, infoState.trees := trees }
  if let some error := produced.toList.find? (·.severity == .error) then
    throwError error.data

/-- The scope `readType` elaborates in: the root namespace, nothing opened, no section variables,
and the visibility and attributes of `scope`. -/
def rootScope (scope : Scope) : Scope :=
  { scope with
    currNamespace := .anonymous
    openDecls := []
    varDecls := #[]
    varUIds := #[]
    includedVars := []
    omittedVars := [] }

/-- Whether `readType` already read `T`. -/
def typeRead (T : Name) : CoreM Bool :=
  return (← getEnv).contains (T ++ `casesOn ++ `reads)

/-- Read the inductive type `T` (see the module docstring): declare the type of its readings when
it is not `T` itself, the relation and the instance when no instance reads `T` yet, and the
readings of its constructors, projections and `match`, tagged `reading`. Each declaration is
elaborated as it would be written by hand, in the root namespace with nothing opened and no section
variables, from syntax without a source position, so that linters of the command that reads `T` do
not read the declarations. -/
def readType (T : Name) : CommandElabM Unit :=
  withReader (fun context => { context with ref := .missing }) <| withScope rootScope do
  if ← liftCoreM (typeRead T) then throwError "`{T}` is already read"
  let shape ← liftTermElabM (analyze T)
  if let some R := shape.existing then
    unless R == T do
      throwError "`{T}` already reads as `{R}`, a type with other constructors"
  if shape.existing.isSome && shape.projections.isEmpty && shape.existingRel.isNone then
    throwError "the reading of `{T}` is neither an inductive relation nor, for a structure, the \
      conjunction of the readings of its fields"
  let primed := shape.params.map (·.appendAfter "'")
  let structural := !shape.projections.isEmpty && shape.existingRel.isNone
  let rel := shape.existingRel.getD (relName T)
  let short (c : Name) : Name := Name.mkSimple c.getString!
  -- The type of the readings.
  let reading ← match shape.existing with
    | some R => pure R
    | none =>
      if shape.same then pure T else
      let R := typeSpecName T
      let binders ← (shape.params.zip shape.isType).mapM fun (p, isType) => do
        let a := mkIdent (p.appendAfter "'")
        if isType then `(bracketedBinder| ($a : Type _)) else `(bracketedBinder| ($a : Sort _))
      let doc := docComment s!"The readings of the values of `{T}`: its constructors, with the \
        readings of its fields."
      if structural then
        let (_, names, types) := shape.ctors[0]!
        let fields ← (names.zip types).mapM fun (n, t) =>
          `(Lean.Parser.Command.structSimpleBinder| $(mkIdent n):ident : $t)
        elabGenerated (← `(command|
          $doc:docComment
          structure $(← declIdOf R):declId $binders* where
            $[$fields]*))
      else
        let ctors ← shape.ctors.mapM fun (c, names, types) => do
          let fields ← (names.zip types).mapM fun (n, t) => `(bracketedBinder| ($(mkIdent n) : $t))
          `(Lean.Parser.Command.ctor| | $(mkIdent (short c)):ident $fields*)
        elabGenerated (← `(command|
          $doc:docComment
          inductive $(← declIdOf R):declId $binders* where
            $ctors:ctor*))
      pure R
  let mut binders : Array (TSyntax ``Lean.Parser.Term.bracketedBinder) := #[]
  for p in shape.params do
    let (a, a') := (mkIdent p, mkIdent (p.appendAfter "'"))
    binders := binders ++ #[← `(bracketedBinder| {$a : Sort _}),
      ← `(bracketedBinder| {$a' : Sort _}), ← `(bracketedBinder| [Reads $a $a'])]
  let self ← explicitApp T shape.params
  let selfReading ← explicitApp reading primed
  -- The relation and the instance.
  if shape.existing.isNone then
    let instDoc := docComment s!"A value of `{T}` reads as a value of `{reading}` with the same \
      constructor and fields that read its fields."
    if structural then
      let (_, names, _) := shape.ctors[0]!
      let (x, y) := (mkIdent `x, mkIdent `y)
      let conjuncts ← names.mapM fun n =>
        `(Reads.Rel ($x).$(mkIdent n):ident ($y).$(mkIdent n):ident)
      let body ← match conjuncts.back? with
        | none => `(True)
        | some last => conjuncts.pop.foldrM (fun c acc => `($c ∧ $acc)) last
      elabGenerated (← `(command|
        $instDoc:docComment
        @[expose] instance $(← declIdOf (T ++ `instReads)):declId $binders* :
            Reads $self $selfReading :=
          ⟨fun $x $y => $body⟩))
    else
      let ctors ← shape.ctors.mapM fun (c, names, _) => do
        let lefts := names.map fun n => mkIdent (n.appendAfter "₀")
        let rights := names.map fun n => mkIdent (n.appendAfter "₁")
        let mut fields : Array (TSyntax ``Lean.Parser.Term.bracketedBinder) := #[]
        for a in lefts, b in rights, h in premiseNames names do
          fields := fields ++ #[← `(bracketedBinder| {$a : _}), ← `(bracketedBinder| {$b : _}),
            ← `(bracketedBinder| ($h : Reads.Rel $a $b))]
        let lhs ← `(@$(mkIdent c) $(shape.params.map identTerm)*
          $(lefts.map fun a => (⟨a.raw⟩ : Term))*)
        let rhs ← `(@$(mkIdent (reading ++ short c)) $(primed.map identTerm)*
          $(rights.map fun b => (⟨b.raw⟩ : Term))*)
        let doc := docComment s!"`{c}` relates to `{reading ++ short c}` with fields that read \
          its fields."
        `(Lean.Parser.Command.ctor|
          | $doc:docComment $(mkIdent (short c)):ident $fields* : $(identTerm `Rel) $lhs $rhs)
      let doc := docComment s!"`{rel} x y`: `y` has the constructor of `x`, and its fields read \
        the fields of `x`."
      elabGenerated (← `(command|
        $doc:docComment
        inductive $(← declIdOf rel):declId $binders* : $self → $selfReading → Prop where
          $ctors:ctor*))
      elabGenerated (← `(command|
        $instDoc:docComment
        @[expose] instance $(← declIdOf (T ++ `instReads)):declId $binders* :
            Reads $self $selfReading :=
          ⟨$(identTerm rel)⟩))
  -- The readings of the constructors.
  for (c, names, _) in shape.ctors do
    let hs := premiseNames names
    let proof ← if structural then
        match hs.back? with
        | none => `(trivial)
        | some last =>
          if hs.size == 1 then `(fun _ _ $last => $last)
          else `(fun $(relBinders hs)* => ⟨$(hs.map fun h => (⟨h.raw⟩ : Term)),*⟩)
      else if hs.isEmpty then pure (identTerm (rel ++ short c))
      else `(fun $(relBinders hs)* => $(identTerm (rel ++ short c))
        $(hs.map fun h => (⟨h.raw⟩ : Term))*)
    let doc := docComment s!"`{c}` reads as `{reading ++ short c}`."
    elabGenerated (← `(command|
      $doc:docComment
      @[reading] theorem $(← declIdOf (c ++ `reads)):declId $binders* :
          Reads.Rel $(← explicitApp c shape.params) $(← explicitApp (reading ++ short c) primed) :=
        $proof))
  -- The readings of the projections of a structure.
  for proj in shape.projections, j in [0:shape.projections.size] do
    let h := mkIdent `h
    let doc := docComment s!"The field `{proj}` reads as the field `{reading ++ short proj}` of \
      the reading."
    elabGenerated (← `(command|
      $doc:docComment
      @[reading] theorem $(← declIdOf (proj ++ `reads)):declId $binders* :
          Reads.Rel $(← explicitApp proj shape.params)
            $(← explicitApp (reading ++ short proj) primed) :=
        fun _ _ $h => $(← conjunct h j shape.projections.size)))
  -- The reading of a `match`, at its scrutinee and its branches. A type with one constructor and
  -- no field has one value up to Lean's eta, which leaves the scrutinee unassigned when the reader
  -- matches the left-hand side: its `match` reads as its branch, at any scrutinee.
  let (γ, γ', x, y, hx) := (mkIdent `γ, mkIdent `γ', mkIdent `x, mkIdent `y, mkIdent `hx)
  if shape.ctors.size == 1 && (shape.ctors[0]!.2.1.isEmpty) then
    let (k', hk) := (mkIdent `k', mkIdent `hk)
    let doc := docComment s!"A `match` on a value of `{T}`, which has one value, reads as its \
      branch."
    elabGenerated (← `(command|
      $doc:docComment
      @[reading] theorem $(← declIdOf (T ++ `casesOn ++ `reads)):declId $binders*
          {$γ : Sort _} {$γ' : Sort _} [Reads $γ $γ'] :
          Reads.Rel (@$(mkIdent (T ++ `casesOn)) $(shape.params.map identTerm)*
              (fun _ => $γ))
            (fun (_ : $selfReading) ($k' : $γ') => $k') :=
        fun _ _ _ _ _ $hk => $hk))
    return
  let ks := (List.range shape.ctors.size).toArray.map fun i => mkIdent (Name.mkSimple s!"k{i}")
  let ks' := ks.map fun k => mkIdent (k.getId.appendAfter "'")
  let hks := ks.map fun k => mkIdent (k.getId.appendBefore "h")
  let mut casesBinders := binders ++ #[← `(bracketedBinder| {$γ : Sort _}),
    ← `(bracketedBinder| {$γ' : Sort _}), ← `(bracketedBinder| [Reads $γ $γ']),
    ← `(bracketedBinder| {$x : $self}), ← `(bracketedBinder| {$y : $selfReading}),
    ← `(bracketedBinder| ($hx : Reads.Rel $x $y))]
  for k in ks, k' in ks', hk in hks do
    casesBinders := casesBinders ++ #[← `(bracketedBinder| {$k : _}),
      ← `(bracketedBinder| {$k' : _}), ← `(bracketedBinder| ($hk : Reads.Rel $k $k'))]
  let lhs ← `(@$(mkIdent (T ++ `casesOn)) $(shape.params.map identTerm)*
    (fun _ => $γ) $x $(ks.map fun k => (⟨k.raw⟩ : Term))*)
  let rhs ← `(@$(mkIdent (reading ++ `casesOn)) $(primed.map identTerm)*
    (fun _ => $γ') $y $(ks'.map fun k => (⟨k.raw⟩ : Term))*)
  let proof ← if structural then
      let (_, names, _) := shape.ctors[0]!
      let args ← (List.range names.size).toArray.mapM fun j => conjunct hx j names.size
      `($(hks[0]!) $args*)
    else
      let alts ← (shape.ctors.zip hks).mapM fun ((c, names, _), hk) => do
        let hs := (premiseNames names).map fun h => (⟨h.raw⟩ : Term)
        `(Lean.Parser.Term.matchAltExpr| | _, _, $(identTerm (rel ++ short c)) $hs* => $hk $hs*)
      `(match $x:ident, $y:ident, $hx:ident with $alts:matchAlt*)
  let doc := docComment s!"A `match` on a value of `{T}` reads as the `match` on its reading, \
    with the readings of the branches."
  elabGenerated (← `(command|
    $doc:docComment
    @[reading] theorem $(← declIdOf (T ++ `casesOn ++ `reads)):declId $casesBinders* :
        Reads.Rel $lhs $rhs :=
      $proof))

/-- The inductive types whose names start with `ns`, each after the types of the namespace its
constructors mention, without the ones `readType` declares. Types that do not mention each other
come in the order of their names. -/
partial def translatedTypes (ns : Name) : MetaM (Array Name) := do
  let env ← getEnv
  let mut candidates : Array Name := #[]
  for (c, info) in env.constants.toList do
    unless ns.isPrefixOf c && c != ns do continue
    let .inductInfo _ := info | continue
    if c.isInternalDetail || c.getString! == "spec" || c.getString! == "Rel" then continue
    candidates := candidates.push c
  candidates := candidates.qsort fun a b => a.toString < b.toString
  let isCandidate : NameSet := candidates.foldl (·.insert ·) {}
  let rec visit (c : Name) : StateT (NameSet × Array Name) MetaM Unit := do
    if (← get).1.contains c then return
    modify fun (seen, order) => (seen.insert c, order)
    if let .inductInfo info ← getConstInfo c then
      for ctor in info.ctors do
        let used := (← getConstInfo ctor).type.getUsedConstants.filter
          fun d => d != c && isCandidate.contains d
        for d in used.qsort fun a b => a.toString < b.toString do
          visit d
    modify fun (seen, order) => (seen, order.push c)
  let (_, (_, order)) ← (candidates.forM visit).run ({}, #[])
  pure order

end TorchLean.Rust
