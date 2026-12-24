/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command
public meta import Lean.Linter.Basic

/-!
# Patterns that leave out a field with a default

A constructor written with a leading dot in a pattern is elaborated as an application, and an
explicit field with a default that the pattern leaves out gets the default: an `optParam`, or an
`autoParam` whose type is not a proposition (its tactic runs). For `c (a : Nat) (o : Bool := false)`
the pattern `.c a` is `.c a false`. It matches `o = false` only, and every other value of `o` goes
on to a later alternative, often a catch-all, without any message. Lean refuses the other
spellings itself: a constructor named in full (`T.c a`), an anonymous constructor (`⟨a⟩`) and a
structure instance without `..` must give every field. The operator table has such fields, the
reduction orders of `Op` (`order`, `denominator`, ...), the element `e` of the arithmetic
operators and data movements, and attributes such as the bounds of `clamp`, so `| .linear => ...`
matches the left fold only.

The linter `linter.patternDefaults` makes such a pattern an error in every file that loads this
module, TorchLean's own and downstream code alike. A file loads it when it imports it, or imports
a module that imports it publicly (directly or through public imports; every import of a file
that is not a module counts as public). Every module of TorchLean that declares a constructor with
such a field imports it publicly (`TorchLean.Tensor.Op.Table` for the operators,
`TorchLean.Tensor.Scatter`, `TorchLean.NN.IR.DType`, `TorchLean.NN.Profiler.Capture` and
`TorchLean.NN.Trainer.Scheduler`), so every file that can name one of those constructors runs the
linter; `check`, which the repository lint runs, fails on a module that declares one and does not
pass this module on to its importers. The error names the field and its default. The pattern then
writes the field: `_` or a name if the alternative is for every value, or the value it is for
(`.linear leftFold`); `..` writes `_` for every remaining field.

It reads the patterns that Lean elaborated, from the command's information trees. Lean elaborates
every pattern as an alternative of a `match`, which `fun` alternatives, definitions by equations,
`let` and `have` patterns, the patterns of `do` blocks, `if let`, `matches`, tactic `match` and
`intro` all become, and it records each dotted constructor of a pattern as a term information
without an elaborator (`Lean.Elab.Term.savePatternInfo`). So the linter reads a pattern however it
was written: by hand, by a macro (one that writes the pattern, the `match` or the whole command),
or by an elaborator that elaborates syntax it built. An error at a generated pattern is reported
where the macro or elaborator was called, and says so. It does not read an inaccessible term
`.(e)`, which is a term; a pattern of a command that already has an error; or a pattern that Lean
did not elaborate: a `fun`, `let`, `have`, `for` or `intro` pattern that a default makes partial is
already Lean's own "missing cases" error. A term that leaves a field out gets its default as
before: only patterns are read. Only `set_option linter.patternDefaults false` turns it off; it
does not read `linter.all`.
-/

meta section

open Lean Elab Command Meta

namespace TorchLean.Patterns

/-- Make a constructor pattern written with a leading dot that leaves out an explicit field with a
default an error: Lean fills the default in, so the pattern matches that value only. -/
public register_option linter.patternDefaults : Bool := {
  defValue := true
  descr := "make a constructor pattern that leaves out a field with a default an error: Lean \
    fills the default in, so the pattern matches that value only"
}

/-- A binder of the type of a constant: its name, whether it is explicit, and its default: an
`optParam`'s value, or `none` for an `autoParam` whose type is not a proposition. -/
structure Binder where
  /-- The binder's name. -/
  name : Name
  /-- Whether the binder is explicit. -/
  explicit : Bool
  /-- `some (some v)` for an `optParam` with default `v`, `some none` for an `autoParam` of a type
  that is not a proposition, and `none` for every other binder. -/
  default? : Option (Option Expr)

/-- The binders of the type of the constant `c`, in order. -/
def binders (c : Name) : MetaM (Array Binder) := do
  forallTelescope (← getConstInfo c).type fun xs _ => xs.mapM fun x => do
    let d ← x.fvarId!.getDecl
    let default? ← match d.type.getOptParamDefault? with
      | some v => pure (some (some v))
      | none =>
        if d.type.isAutoParam && !(← isProp d.type.cleanupAnnotations) then pure (some none)
        else pure none
    return { name := d.userName, explicit := d.binderInfo.isExplicit, default? }

/-- The explicit binders of `bs` that the arguments `args` of a dotted constructor leave out: none
after `..`, and otherwise those that no named argument gives, after the first ones that the
positional arguments fill. -/
def leftOut (bs : Array Binder) (args : Array Syntax) : Array Binder :=
  if args.any (·.isOfKind ``Lean.Parser.Term.ellipsis) then #[] else
    let named := args.filterMap fun a =>
      if a.isOfKind ``Lean.Parser.Term.namedArgument then some a[1].getId.eraseMacroScopes
      else none
    let positional := (args.filter (!·.isOfKind ``Lean.Parser.Term.namedArgument)).size
    let open_ := bs.filter fun b => b.explicit && !named.contains b.name
    open_.extract positional open_.size

/-- A constructor written with a leading dot in a pattern: the dotted name (`.c`), its arguments,
and the head constant of the term Lean elaborated it to. -/
structure Dotted where
  /-- The dotted name, a `dotIdent` node. -/
  head : Syntax
  /-- The arguments written after it. -/
  args : Array Syntax
  /-- The head constant of the elaborated pattern. -/
  const : Name

/-- The dotted constructor of the term information `ti` of a pattern: its syntax is a dotted name
or the application of one, its term an application of a constant, and it has no elaborator, as
the informations that `Lean.Elab.Term.savePatternInfo` records. -/
def dotted? (ti : TermInfo) : Option Dotted := Id.run do
  unless ti.elaborator.isAnonymous && ti.expr.isApp do return none
  let stx := ti.stx
  let (head, args) ←
    if stx.isOfKind ``Lean.Parser.Term.dotIdent then pure (stx, #[])
    else if stx.isOfKind ``Lean.Parser.Term.app &&
        stx[0].isOfKind ``Lean.Parser.Term.dotIdent then
      pure (stx[0], stx[1].getArgs)
    else return none
  let some c := ti.expr.getAppFn.constName? | return none
  return some { head, args, const := c }

/-- Whether the information tree `t`, under its context nodes, is the information of a term that
an elaborator elaborated. -/
partial def elaborated (t : InfoTree) : Bool :=
  match t with
  | .context _ t => elaborated t
  | .node (.ofTermInfo ti) _ => !ti.elaborator.isAnonymous
  | _ => false

/-- The dotted constructors of the patterns in the information tree `t`: those of `dotted?`, not
inside an inaccessible term `.(e)`. An information without an elaborator that holds the one of an
elaborator for its term is a term whose elaboration was postponed, not a pattern, and is skipped. -/
partial def collect (t : InfoTree) (acc : Array Dotted) : Array Dotted :=
  match t with
  | .context _ t => collect t acc
  | .node (.ofTermInfo ti) children =>
    if ti.stx.isOfKind ``Lean.Parser.Term.inaccessible then acc else
    let acc := match dotted? ti with
      | some d => if children.any elaborated then acc else acc.push d
      | none => acc
    children.foldl (fun acc c => collect c acc) acc
  | .node _ children => children.foldl (fun acc c => collect c acc) acc
  | .hole _ => acc

/-- The key of an identifier: its position, its end and its name. A generated identifier has the
position of the call that generated it, and its name carries the call's macro scopes. -/
def key (id : Syntax) : String :=
  s!"{id.getPos?}:{id.getTailPos?}:{id.getId}"

/-- The constants that Lean resolved the identifiers of the information tree `t` to, by `key`.
Lean records the resolution of a dotted name even in a pattern. -/
partial def resolved (t : InfoTree) (acc : Std.HashMap String (Array Name)) :
    Std.HashMap String (Array Name) :=
  match t with
  | .context _ t => resolved t acc
  | .node (.ofTermInfo ti) children =>
    let id? := if ti.stx.isIdent then some ti.stx
      else if ti.stx.isOfKind ``Lean.Parser.Term.dotIdent then some ti.stx[1] else none
    let acc := match ti.expr.constName?, id? with
      | some c, some id => acc.insert (key id) ((acc.getD (key id) #[]).push c)
      | _, _ => acc
    children.foldl (fun acc c => resolved c acc) acc
  | .node _ children => children.foldl (fun acc c => resolved c acc) acc
  | .hole _ => acc

/-- Whether `linter.patternDefaults` runs under the options `opts`: the value of its own option,
`true` unless it is set. It does not read `linter.all`, so that option does not turn it off. -/
public def enabled (opts : Options) : Bool :=
  linter.patternDefaults.get opts

/-- The linter `linter.patternDefaults` (see the module docstring). -/
public def linter : Linter where
  run := withSetOptionIn fun stx => withRef stx do
    unless enabled (← getOptions) do return
    if (← get).messages.hasErrors then return
    let trees ← getInfoTrees
    let mut found := #[]
    for t in trees do found := collect t found
    if found.isEmpty then return
    let dottedName (d : Dotted) : Name := d.head[1].getId.eraseMacroScopes
    let names : Std.HashMap String (Array Name) :=
      if found.all fun d => (dottedName d).isSuffixOf d.const then {}
      else trees.foldl (fun acc t => resolved t acc) {}
    let mut seen : Std.HashSet String := {}
    let mut cache : Std.HashMap Name (Array Binder) := {}
    for d in found do
      let k := s!"{key d.head[1]}:{d.args}"
      if seen.contains k then continue
      seen := seen.insert k
      -- the elaborated head, or else (a `match_pattern` function, which Lean unfolds) the
      -- constant Lean resolved the dotted name to
      let name := dottedName d
      let const? := if name.isSuffixOf d.const then some d.const
        else ((names.getD (key d.head[1]) #[]).filter (name.isSuffixOf ·))[0]?
      let some const := const? | continue
      let bs ← match cache[const]? with
        | some bs => pure bs
        | none => do
          let bs ← liftTermElabM (binders const)
          cache := cache.insert const bs
          pure bs
      let generated := !(d.head.getHeadInfo matches .original ..)
      for b in leftOut bs d.args do
        let some v := b.default? | continue
        let filled := match v with
          | some v => m!"`{v}`"
          | none => m!"the value its tactic gives"
        let note := if generated then
            m!"\nNote: a macro or an elaborator called here wrote this pattern: write the field \
              where it builds the pattern."
          else m!""
        logErrorAt d.head m!"`{d.head}` leaves out the field `{b.name}`, which has a default, so \
          Lean fills in {filled}: this pattern matches that value only, and every other one goes \
          on to a later alternative. Write the field: `_` or a name if the alternative is for \
          every value, or the value it is for.{note}\n\
          Note: `set_option linter.patternDefaults false` turns this check off."

initialize addLinter linter

/-- Whether a file that imports the module `m` loads `target`, in `env`: `m` is `target`, or one
of the imports of `m` that its importers load too (`Import.isExported`: a `public` import of a
module, and every import of a file that is not a module) is `target` or passes it on. The state
holds the modules already answered. The file being elaborated imports what the header of `env`
lists. -/
partial def exports (env : Environment) (target m : Name) :
    StateM (Std.HashMap Name Bool) Bool := do
  if m == target then return true
  if let some b := (← get)[m]? then return b
  modify (·.insert m false)
  let imports :=
    if m == env.mainModule then env.header.imports
    else match env.getModuleIdx? m with
      | some i => env.header.moduleData[i.toNat]!.imports
      | none => #[]
  let mut found := false
  for i in imports do
    if i.isExported then
      if ← exports env target i.module then
        found := true
        break
  modify (·.insert m found)
  return found

/-- Fail unless every constructor declared in a module under `roots` (a module is under a root
when the root is a prefix of its name) that has an explicit field with a default, as the linter
reads them, is declared in a module that passes the module of `linter.patternDefaults` on to its
importers (`exports`): then every file that can name the constructor runs the linter. A module
that imports it privately (`import` or `meta import` in a module) runs the linter itself, but a
module that imports that module does not. On success it logs how many such constructors it read. -/
public def check (roots : List Name) : CommandElabM Unit := do
  let env ← getEnv
  let some home := (env.getModuleIdxFor? ``TorchLean.Patterns.linter).map
      (env.header.moduleNames[·.toNat]!)
    | throwError "`TorchLean.Patterns.check` runs in a file that imports the module of \
        `linter.patternDefaults`"
  let moduleOf (n : Name) : Name := match env.getModuleIdxFor? n with
    | some i => env.header.moduleNames[i.toNat]!
    | none => env.mainModule
  let isCtor (ci : ConstantInfo) : Bool := match ci with
    | .ctorInfo _ => true
    | _ => false
  let pick (acc : Array Name) (n : Name) (ci : ConstantInfo) : Array Name :=
    if isCtor ci && roots.any (·.isPrefixOf (moduleOf n)) then acc.push n else acc
  let ctors := env.constants.map₂.foldl (init := env.constants.map₁.fold (init := #[]) pick) pick
  let mut read := 0
  let mut missing : Array MessageData := #[]
  let mut answered : Std.HashMap Name Bool := {}
  for c in ctors.qsort (·.toString < ·.toString) do
    let fields := (← liftTermElabM (binders c)).filter fun b => b.explicit && b.default?.isSome
    if fields.isEmpty then continue
    read := read + 1
    let m := moduleOf c
    let (loads, s) := (exports env home m).run answered
    answered := s
    unless loads do
      let names := ", ".intercalate (fields.toList.map fun b => s!"`{b.name}`")
      missing := missing.push m!"`{c}` (the fields {names}) in `{m}`"
  unless missing.isEmpty do
    throwError m!"these constructors have a field with a default, but their modules do not pass \
      `{home}` on to their importers, so a file that matches on them does not run \
      `linter.patternDefaults`: import it there publicly (`public meta import {home}`):\n\
      {MessageData.joinSep missing.toList "\n"}"
  logInfo m!"constructors under {roots} with a field that has a default: {read}, each declared \
    in a module that passes `{home}` on to its importers"

end TorchLean.Patterns
