/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command
public meta import FloatLib.Util.Declaration

/-!
# Plain options

An option type is a type whose values configure a run, a model or a computation, such as
`Backend.Selection`, `Precision`, `nn.ViT.Pooling` or `nn.Mode`. The examples, the guide and the
documentation write a value of an option type plainly, without a leading dot and without the
type's name, in one of three ways:

* as a word: `pooling := cls`, `mode := eval`, `device := cuda`, `shortcut := projection 2`.
  A word is a constant `Words.c : Word c` of a library's words namespace (TorchLean's is
  `TorchLean.Options.Words`, so `TorchLean.Options.Words.cls`), which configuration code opens
  (`open TorchLean.Options.Words`), library modules never open and proofs never use. The table of
  every option type with a value `c` coerces the word to that value: a value without arguments
  through `Coe`, a constructor with arguments through `CoeFun`. The coercion unfolds when the term
  elaborates, so `pooling := cls` is `nn.ViT.Pooling.cls` in the elaborated term. `declareWords`
  declares a library's words once, upstream of its tables: the words are one list, and every
  table finds them;
* as FloatLib's format, for a value that holds one: `precision := binary32` is FloatLib's
  `FloatFormat.binary32`, which the file opens by name
  (`open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary32)`), and the table's row
  from it gives `Precision.binary32`. A format has no word: its only name is FloatLib's;
* as an object that a coercion turns into the value: a device or a backend profile for a backend
  selection, an operator of the op table for an activation kind (`activation := Op.relu`).

A value whose name is no word is written with its type's name, as `Loss.Reduction.sum`: its name
is also a declaration that a configuration file sees where the word would be used (`Tensor.sum`
once `TorchLean.Tensor` is open), so a word would make `sum` ambiguous there, or it is Lean's own
(`none`), or a setting of an option type is called so (`backend`), or several option types have a
constructor of that name with arguments. The options check (`TorchLean.Options.check`) measures
each of these against the files and keeps the list of words complete. A word needs the type it
coerces to: a local variable or a declaration of the current namespace with its name shadows it,
and a value of a type with parameters given as a positional argument, whose parameters the value
itself decides, as `autograd.Model.Loss.mse` for `autograd.Model.grad`, keeps its name. A proof (a
theorem, a lemma or an example) writes every value with its type's name: proofs never use a word.

`plain_options T where rows` declares the table of the option type `T`: it registers `T`, and
generates the coercions from the words to its values. A row adds a coercion:

* `| ↑S => f`, the coercion `instance : Coe S T := ⟨f⟩` from every value of the type `S`, as
  from a device to a backend selection, or from every FloatLib binary format to an IR dtype;
* `| o => v`, the coercion `instance : CoeDep _ o T := ⟨v⟩` from the object `o`, as from
  `Op.relu` to `Activation.Kind.relu` or from FloatLib's `FloatFormat.binary64` to
  `Precision.binary64`. The implicit arguments of the head of `o` that come before its explicit
  ones become implicit arguments of the instance, so `Op.relu` coerces at every shape. Binders
  written before `o` are the instance's too, as for a scalar type with its classes. A row whose
  object is one of FloatLib's formats (a constant of a type of `formatTypes`) makes `v` a value
  that holds that one format: it is written by FloatLib's name and gets no word.

Binders before `T`, which is written without parentheses, are those of the option type, as
`plain_options {α : Type} [Storage α] {s : Shape} Backend α s where …` for `optim.Muon.Backend`,
and every instance of a row takes them.

The command refuses an object whose head takes an instance argument before its explicit ones, such
as the tensor operator `Tensor.relu`: written as an option, it would leave the instance problems of
an unknown scalar, which Lean reports as stuck once the coercion has replaced the object. The
operators of the op table (`Op.relu`) take only their shapes implicitly, so they coerce.
-/

@[expose] public section

namespace TorchLean.Options

/-- A word of the option tables: the plain name `name` of the values of that name of every option
type whose table has one. A word coerces to such a value where the value's type is expected. -/
structure Word (name : Lean.Name) : Type where
  /-- The word. -/
  mk ::
  deriving Inhabited

end TorchLean.Options

end

public meta section

namespace TorchLean.Options

open Lean Meta Elab Term Command

/-- How one value of an option type is written in user-facing files. -/
structure Spelling where
  /-- The constant that builds the value: a constructor of the option type or a definition in its
  namespace. -/
  value : Name
  /-- The spelling, as text: a word, an object, FloatLib's name of a format, or a description of a
  coerced type. -/
  text : String
  /-- The FloatLib format that a row reads, for a value that holds that one format (`binary32` for
  `Precision.binary32`), `none` otherwise. -/
  format? : Option Name := none
  deriving Inhabited, BEq, Repr

/-- The table of one option type. -/
structure Entry where
  /-- The head constant of the option type. -/
  type : Name
  /-- The module that declares the table. -/
  module : Name := .anonymous
  /-- The documentation comment of the table, empty without one. -/
  doc : String := ""
  /-- The spellings its rows and words give. -/
  spellings : Array Spelling := #[]
  deriving Inhabited, BEq, Repr

/-- The tables, in declaration order. -/
initialize optionsExt : SimplePersistentEnvExtension Entry (Array Entry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- Every declared table, in declaration order. -/
def tables (env : Environment) : Array Entry :=
  optionsExt.getState env

/-- One entry of a library's list of words: a declared word, or a name that is left out of the
words, with the reason. -/
structure WordEntry where
  /-- The name of the word, as `cls`. -/
  name : Name
  /-- The words namespace of the library whose list it is, as `TorchLean.Options.Words`. -/
  root : Name
  /-- The constant that is the word, as `TorchLean.Options.Words.cls`, or `none` for a name left
  out. -/
  word? : Option Name := none
  /-- Why a name is left out, empty for a word. -/
  reason : String := ""
  deriving Inhabited, BEq, Repr

/-- The words and the names left out of them, in declaration order. -/
initialize wordsExt : SimplePersistentEnvExtension WordEntry (Array WordEntry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- Every word and every name left out of the words, in declaration order. -/
def wordEntries (env : Environment) : Array WordEntry :=
  wordsExt.getState env

/-- The types of FloatLib's formats. A row of a table whose object is a constant of one of these
types, as `FloatFormat.binary32`, reads that format, and the row's value holds that one format: it
is written by FloatLib's name of the format and gets no word. Any constant of these types counts,
so a library's own `def single : FloatFormat` would count too; every row that TorchLean declares
reads FloatLib's own constant, and the rows will read FloatLib's one name table
(`Formats/Names.lean`) once it lands. -/
def formatTypes : List Name :=
  [`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat,
    `FloatLib.Floats.Formats.DecimalInterchange.Format]

/-- The constant that is the word `name`, if a library declared it. -/
def wordOf? (env : Environment) (name : Name) : Option Name :=
  (wordEntries env).findSome? fun e => if e.name == name then e.word? else none

/-- The type `Word name` of the word `name`. -/
def wordType (name : Name) : Expr :=
  mkApp (mkConst ``Word) (toExpr name)

/-- Add a definition with an exposed body, so that importing modules unfold it, compile it, and
give it a docstring and the declaration range of `ref`. -/
def addExposed (ref : Syntax) (name : Name) (levelParams : List Name) (type value : Expr)
    (doc : String) : CommandElabM Unit := liftTermElabM do
  let decl := Declaration.defnDecl
    (mkDefinitionValEx name levelParams type value .abbrev .safe [name])
  addDecl decl (forceExpose := true)
  compileDecl decl (logErrors := false)
  addDocStringCore name doc
  addDeclarationRangesFromSyntax name ref

/-- Declare the words `names` of a library in its words namespace `root`: `root.c : Word c` for
each `c`, so that the tables coerce it to their values named `c` where a configuration file opens
`root` (TorchLean's words namespace is `TorchLean.Options.Words`). `except` lists the names that a
table has values of but that stay out of the words, each with the reason; the options check reads
it. A word that some library declared already is refused: a table uses that one, whichever
library's it is. -/
def declareWords (root : Name) (names : Array Name) (except : Array (Name × String) := #[]) :
    CommandElabM Unit := do
  let ref ← getRef
  for c in names do
    if let some other := wordOf? (← getEnv) c then
      throwError "declareWords: `{c}` is the word `{other}` already"
    let name := root ++ c
    if (← getEnv).contains name then
      throwError "declareWords: `{name}` is declared already"
    let doc := s!"The word `{c}`: where a value of an option type is expected whose table has a \
      value `{c}`, it is that value (`TorchLean.Options`)."
    addExposed ref name [] (wordType c) (mkApp (mkConst ``Word.mk) (toExpr c)) doc
    modifyEnv (wordsExt.addEntry · { name := c, root, word? := some name })
  for (c, reason) in except do
    modifyEnv (wordsExt.addEntry · { name := c, root, reason })

/-- One row of a table: a coercion from a type, or a coercion from an object. -/
syntax optionRow := ppLine "| " (("↑" term:max " => " term) <|>
  ((ppSpace bracketedBinder)* term " => " term))

/-- Declare the table of an option type and register it for the options check (see the module
documentation): the coercions from the words to its values, and the coercions that its rows give,
from types (`| ↑S => f`) and from objects (`| o => v`). -/
syntax (name := plainOptions) (docComment)? "plain_options" (ppSpace bracketedBinder)* ppSpace
  term (" where" optionRow+)? : command

/-- The head constant of a type, through its applications. -/
def typeHead (type : Expr) : MetaM Name := do
  let type ← whnfR type
  let .const name _ := type.getAppFn
    | throwError "plain_options: `{type}` is not an application of a named type"
  return name

/-- The number of implicit and strict implicit binders that the type of `c` begins with, and
whether an instance binder comes before its first explicit binder. -/
def leadingImplicits (c : Name) : MetaM (Nat × Bool) := do
  let info ← getConstInfo c
  forallTelescopeReducing info.type fun xs _ => do
    let mut count := 0
    for x in xs do
      match ← x.fvarId!.getBinderInfo with
      | .implicit | .strictImplicit => count := count + 1
      | .instImplicit => return (count, true)
      | .default => return (count, false)
    return (count, false)

/-- The head identifier of an object and its arguments, or `none` when the head is no
identifier. -/
def objectParts (o : Term) : Option (Ident × Array Syntax) :=
  let raw := o.raw
  let (head, args) :=
    if raw.isOfKind ``Parser.Term.app then (raw[0], raw[1].getArgs) else (raw, #[])
  if head.isIdent then some (⟨head⟩, args) else none

/-- A name for a generated instance from a piece of text: its letters and digits, each word
capitalized. -/
def instanceSuffix (text : String) : String :=
  let words := (text.splitOn ".").flatMap (·.splitOn " ")
  String.join <| words.map fun w =>
    let w := String.ofList (w.toList.filter Char.isAlphanum)
    w.capitalize

/-- The constant that a value of the option type is built by: the head of `v`, a dot form `.c`
read in the namespace of `type`. -/
def valueHead (type : Name) (v : Term) : CommandElabM Name := do
  let raw := v.raw
  let head := if raw.isOfKind ``Parser.Term.app then raw[0] else raw
  if head.isOfKind ``Parser.Term.dotIdent then
    return type ++ head[1].getId
  if head.isIdent then
    let resolved ← liftTermElabM <| observing? <| realizeGlobalConstNoOverloadWithInfo head
    return resolved.getD head.getId
  if head.isOfKind ``Parser.Term.fun then
    let body := head[1][1]
    let inner := if body.getNumArgs > 3 then body[3] else body
    let innerHead := if inner.isOfKind ``Parser.Term.app then inner[0] else inner
    if innerHead.isOfKind ``Parser.Term.dotIdent then
      return type ++ innerHead[1].getId
  return .anonymous

/-- The identifier that declares `name` from the current namespace, which must be `name`'s
namespace or one around it: the table of a type is declared in or around the type's
namespace. -/
def declaredIdent (ref : Syntax) (name : Name) : CommandElabM Ident := do
  let current ← getCurrNamespace
  unless current.isPrefixOf name.getPrefix do
    throwErrorAt ref "plain_options: `{name}` is declared in its namespace or around it, not in \
      `{current}`"
  return mkIdentFrom ref (name.replacePrefix current .anonymous)

/-- The source text of a piece of syntax, or its reprint. -/
def sourceText (stx : Syntax) : CommandElabM String := do
  let fileMap ← getFileMap
  match stx.getPos?, stx.getTailPos? with
  | some start, some stop =>
    return (String.Pos.Raw.extract fileMap.source start stop).trimAscii.toString
  | _, _ => return (stx.reprint.getD (toString stx)).trimAscii.toString

/-- Whether `c` is a definition that derived instances and the equation compiler generate, as
`T.ofNat` and `T.toCtorIdx`, rather than a value that a user writes. -/
def isGenerated (env : Environment) (c : Name) : Bool :=
  let last := c.componentsRev.head!.toString
  c.isInternalDetail || isPrivateName c || isAuxRecursor env c || isNoConfusion env c ||
    last == "ofNat" || last == "toCtorIdx" || last == "ctorIdx" || last.startsWith "inst"

/-- The number of explicit arguments of `c` as a value of the option type `type` that a word can
stand for, or `none` when it is no such value: its type ends in `type`; a definition (`isCtor`
false) takes no explicit argument that mentions `type`; a value with no explicit argument has
every implicit argument occur in its type, since an instance could not find it otherwise; and a
definition is computable, since only proofs name another one, and they use no word. -/
def valueArity? (type c : Name) (isCtor : Bool) : MetaM (Option Nat) := do
  if !isCtor && isNoncomputable (← getEnv) c then return none
  forallTelescopeReducing (← getConstInfo c).type fun xs body => do
    if (← whnfR body).getAppFn.constName? != some type then return none
    let mut explicit := 0
    let mut found := true
    for x in xs do
      let bi ← x.fvarId!.getBinderInfo
      if bi.isExplicit then
        explicit := explicit + 1
        if !isCtor && (← inferType x).getUsedConstants.contains type then return none
      else if !bi.isInstImplicit && !body.containsFVar x.fvarId! then
        found := false
    if explicit == 0 && !found then return none
    return some explicit

/-- The values of the option type `type` that the words can stand for, each with its number of
explicit arguments (`valueArity?`): its constructors, and the definitions in its namespace, of
this module or of one it imports, as the parameters `Reveal.Params.binary32` or the policy
`Backend.AssurancePolicy.checked`. -/
def wordValues (type : Name) : MetaM (Array (Name × Nat)) := do
  let env ← getEnv
  let mut candidates : Array (Name × Bool) := #[]
  if let some (.inductInfo info) := env.find? type then
    for c in info.ctors do candidates := candidates.push (c, true)
  let isValue (name : Name) (info : ConstantInfo) : Bool :=
    name.getPrefix == type && info matches .defnInfo _ && !isGenerated env name
  for (name, info) in env.constants.map₂.toList do
    if isValue name info then candidates := candidates.push (name, false)
  candidates := env.constants.map₁.fold (init := candidates) fun acc name info =>
    if isValue name info then acc.push (name, false) else acc
  let mut out := #[]
  for (c, isCtor) in candidates do
    let some n ← valueArity? type c isCtor | continue
    out := out.push (c, n)
  return out

/-- Walk the type `type` of the term `e`: bind its implicit and instance arguments, give each
explicit argument its default (an `optParam`), and call `k` with the bound arguments, the applied
term and its type. `none` when an explicit argument has no default. -/
partial def withDefaults {α : Type} (type e : Expr) (k : Array Expr → Expr → Expr → MetaM α)
    (xs : Array Expr := #[]) : MetaM (Option α) := do
  match type with
  | .forallE n d b bi =>
    if bi.isExplicit then
      if d.isAppOfArity ``optParam 2 then
        withDefaults (b.instantiate1 d.appArg!) (mkApp e d.appArg!) k xs
      else return none
    else
      withLocalDecl n bi d fun x => withDefaults (b.instantiate1 x) (mkApp e x) k (xs.push x)
  | _ => some <$> k xs e type

/-- Generate the coercions from the words to the values of `type`, and return the spellings:
`Coe (Word c) T` for a value without explicit arguments, or whose explicit arguments all have
defaults (the value at its defaults, as `objective := mse`), and `CoeFun (Word c) _` for one
with arguments. A value in `formats`, which a row from one of FloatLib's formats reaches, gets no
coercion from a word: its only spelling is FloatLib's name of the format. -/
def wordCoercions (ref : Syntax) (type : Name) (formats : Array Name := #[]) :
    CommandElabM (Array Spelling) := do
  let values ← liftTermElabM <| wordValues type
  let mut out := #[]
  for (v, arity) in values do
    if formats.contains v then continue
    let c := Name.mkSimple v.componentsRev.head!.toString
    let some word := wordOf? (← getEnv) c | continue
    let suffix := c.toString.capitalize
    let shown := v.replacePrefix `TorchLean .anonymous
    -- the value itself, at the defaults of its explicit arguments
    let plain ← liftTermElabM do
      let info ← getConstInfo v
      let us := info.levelParams.map Level.param
      let r ← withDefaults info.type (.const v us) fun xs e body => do
        -- an implicit argument that the type does not show could not be found by an instance
        for x in xs do
          if !(← x.fvarId!.getBinderInfo).isInstImplicit && !body.containsFVar x.fvarId! then
            return none
        let w := wordType c
        let fn ← withLocalDeclD `w w fun x => mkLambdaFVars #[x] e
        let inst ← mkAppM ``Coe.mk #[fn]
        let instType ← mkForallFVars xs (← mkAppM ``Coe #[w, body])
        return some (instType, ← mkLambdaFVars xs inst, info.levelParams)
      return r.join
    if let some (instType, instValue, levels) := plain then
      let name := type ++ .mkSimple s!"instCoeWord{suffix}"
      addExposed ref name levels instType instValue
        s!"The word `{c}` is `{shown}` where a `{type}` is expected (`plain_options`)."
      liftTermElabM do
        setReducibilityStatus name .instanceReducible
        addInstance name .global 1000
    if arity > 0 then
      let name := type ++ .mkSimple s!"instCoeFunWord{suffix}"
      let (instType, instValue, levels) ← liftTermElabM do
        let info ← getConstInfo v
        let us := info.levelParams.map Level.param
        let w := wordType c
        let γ := Expr.lam `w w info.type .default
        let fn := Expr.lam `w w (.const v us) .default
        return (← mkAppM ``CoeFun #[w, γ], ← mkAppOptM ``CoeFun.mk #[w, γ, fn],
          info.levelParams)
      addExposed ref name levels instType instValue
        s!"The word `{c}` applied to arguments is `{shown}` (`plain_options`)."
      liftTermElabM do
        setReducibilityStatus name .instanceReducible
        addInstance name .global 1000
    out := out.push ⟨v, (word.componentsRev.head!).toString, none⟩
  return out

@[command_elab plainOptions, inherit_doc plainOptions]
def elabPlainOptions : CommandElab := fun stx => do
  let doc ← match stx[0].getOptional? with
    | some d => pure (← getDocStringText ⟨d⟩).trimAscii.toString
    | none => pure ""
  let typeBinders : Array (TSyntax ``Parser.Term.bracketedBinder) := stx[2].getArgs.map (⟨·⟩)
  let typeStx : Term := ⟨stx[3]⟩
  let rows := if stx[4].isNone then #[] else stx[4][1].getArgs
  if (wordEntries (← getEnv)).isEmpty then
    throwError "plain_options: no words are declared here; import \
      `TorchLean.Tensor.Options.Words`, whose words every table coerces"
  let head ← runTermElabM fun _ => do
    if typeStx.raw.isIdent && typeBinders.isEmpty then
      -- a type former, as `Op` or `autograd.Model.Loss`, names the option type by itself
      realizeGlobalConstNoOverloadWithInfo typeStx
    else
      elabBinders typeBinders fun _ => do
        let type ← elabType typeStx
        typeHead type
  let mut entry : Entry := { type := head, module := (← getEnv).mainModule, doc }
  let mut used : Std.HashSet String := {}
  for row in rows do
    let body := row[1]
    let first := body[0]
    if first.isAtom && first.getAtomVal == "↑" then
      let source : Term := ⟨body[1]⟩
      let f : Term := ⟨body[3]⟩
      let text ← sourceText source
      let name ← declaredIdent row (head ++ .mkSimple s!"instCoe{instanceSuffix text}")
      let doc := FloatLib.Floats.ExecFloat.generatedDoc
        s!" A value of `{text}` is written as itself where a `{head}` is expected \
          (`plain_options`). "
      elabCommand (← `($doc:docComment
        instance $name:ident $typeBinders* : Coe $source $typeStx := ⟨$f⟩))
      let value ← valueHead head f
      let spelling : Spelling := ⟨value, s!"a value of `{text}`", none⟩
      entry := { entry with spellings := entry.spellings.push spelling }
    else
      let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := first.getArgs.map (⟨·⟩)
      let o : Term := ⟨body[1]⟩
      let v : Term := ⟨body[3]⟩
      let text ← sourceText o
      let some (objHead, args) := objectParts o
        | throwErrorAt o "plain_options: write the object as a constant applied to arguments"
      let resolved ← liftTermElabM <| observing? <| realizeGlobalConstNoOverloadWithInfo objHead
      let (object, implicitBinders) ← match resolved with
        | some c =>
          let (count, inst) ← liftTermElabM <| leadingImplicits c
          if inst then
            throwErrorAt o "plain_options: `{c}` takes an instance argument before its explicit \
              ones, which an option value leaves unsolved; name an object without one, as an \
              operator of the op table"
          let vars := (List.range count).toArray.map fun i => mkIdent (.mkSimple s!"a{i}")
          let explicitHead := mkNode ``Parser.Term.explicit #[mkAtom "@", objHead]
          let applied : Term := if vars.isEmpty then o
            else ⟨mkNode ``Parser.Term.app #[explicitHead, mkNullNode (vars.map (·.raw) ++ args)]⟩
          let bs ← vars.mapM fun x => `(bracketedBinder| {$x:ident})
          pure (applied, bs)
        | none => pure (o, #[])
      let mut suffix := instanceSuffix text
      while used.contains suffix do suffix := suffix ++ "'"
      used := used.insert suffix
      let name ← declaredIdent o (head ++ .mkSimple s!"instCoeDep{suffix}")
      let doc := FloatLib.Floats.ExecFloat.generatedDoc
        s!" `{text}` is written as itself where a `{head}` is expected (`plain_options`). "
      let all := typeBinders ++ binders ++ implicitBinders
      elabCommand (← `($doc:docComment
        instance $name:ident $all* : CoeDep _ $object $typeStx := ⟨$v⟩))
      let value ← valueHead head v
      -- a row from one of FloatLib's formats: the value holds that format, written by its name
      let format? ← match resolved with
        | some c =>
          if args.isEmpty then
            liftTermElabM do
              let t ← whnfR (← getConstInfo c).type
              pure <| if t.getAppFn.constName?.any formatTypes.contains then some c else none
          else pure none
        | none => pure none
      let spelling : Spelling := match format? with
        | some c => ⟨value, c.componentsRev.head!.toString, some c⟩
        | none => ⟨value, text, none⟩
      entry := { entry with spellings := entry.spellings.push spelling }
  let formats := entry.spellings.filterMap fun sp => sp.format?.map fun _ => sp.value
  let words ← wordCoercions stx head formats
  entry := { entry with spellings := entry.spellings ++ words }
  modifyEnv (optionsExt.addEntry · entry)

end TorchLean.Options
