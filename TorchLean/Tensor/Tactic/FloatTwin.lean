/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import Lean.Elab.Command
public meta import Lean.Meta.Basic

/-!
# A law at both native carriers

`with_float_twin d` elaborates the declaration `d`, written at the native `Float32`, and then the
same declaration at the native `Float`: `Float32`, `Binary32`, `binary32` and `float32` spelled
`Float`, `Binary64`, `binary64` and `float` in its names, terms and documentation. It checks first
that each identifier of the twin names the respelled declarations of the identifier it comes from,
and after it that the statement of the twin names no binary32 declaration. Lean checks the proof of
the twin as it is stated, so the command adds nothing to what is trusted.
-/

public meta section

namespace TorchLean.Roundoff

open Lean Elab Command

/-- `s` with `Float32`, `Binary32`, `binary32` and `float32` spelled `Float`, `Binary64`,
`binary64` and `float`. -/
private def binary64Spelling (s : String) : String :=
  let s := (s.replace "Float32" "Float").replace "Binary32" "Binary64"
  (s.replace "binary32" "binary64").replace "float32" "float"

/-- `n` with each string component respelled by `binary64Spelling`. -/
private def binary64Name.components : Name → Name
  | .str p s => .str (binary64Name.components p) (binary64Spelling s)
  | .num p k => .num (binary64Name.components p) k
  | .anonymous => .anonymous

/-- `n` with the components of its name respelled by `binary64Spelling`, its macro scopes and the
module of a private name kept. -/
private def binary64Name (n : Name) : Name :=
  let view := extractMacroScopes n
  let name := match privatePrefix? view.name with
    | some pre => pre ++ binary64Name.components (privateToUserName view.name)
    | none => binary64Name.components view.name
  { view with name }.review

/-- `stx` with each identifier and token respelled by `binary64Spelling`, and the declarations and
namespaces that Lean resolved an identifier to in advance respelled by `binary64Name`. -/
private partial def binary64Syntax : Syntax → Syntax
  | .node info kind args => .node info kind (args.map binary64Syntax)
  | .atom info value => .atom info (binary64Spelling value)
  | .ident info raw value preresolved =>
    .ident info (binary64Spelling raw.toString).toRawSubstring (binary64Name value)
      (preresolved.map fun
        | .decl n fields => .decl (binary64Name n) (fields.map binary64Spelling)
        | .namespace ns => .namespace (binary64Name ns))
  | .missing => .missing

/-- The declarations, each with the fields it is followed by, that the identifier `stx` names:
those that Lean resolved it to in advance, as in a syntax quotation, or else those that its name
resolves to in the current scope. -/
private def elabWithFloatTwin.checkNames.declarationsOf (stx : Syntax) :
    CommandElabM (List (Name × List String)) :=
  match stx with
  | .ident _ _ n preresolved =>
    match preresolved.filterMap fun | .decl c fields => some (c, fields) | .namespace _ => none with
    | [] => resolveGlobalName n
    | declarations => pure declarations
  | _ => pure []

/-- Declarations with the fields that follow them, as in `` `Float` and then `.toBits` ``. -/
private def elabWithFloatTwin.checkNames.describe (declarations : List (Name × List String)) :
    MessageData :=
  .joinSep (declarations.map fun (c, fields) =>
    fields.foldl (fun m field => m!"{m} and then `.{field}`") m!"`{c}`") ", "

/-- Throw unless each identifier of `stx` names in `binary64Syntax stx` the declarations it names
with each respelled by `binary64Name`, and each of them is declared. -/
private partial def elabWithFloatTwin.checkNames (stx : Syntax) : CommandElabM Unit := do
  match stx with
  | .node _ _ args => args.forM checkNames
  | .ident .. =>
    let expected := (← checkNames.declarationsOf stx).map fun (c, fields) =>
      (binary64Name c, fields.map binary64Spelling)
    let twin := binary64Syntax stx
    let found ← checkNames.declarationsOf twin
    if let some (c, _) := found.find? (!(← getEnv).contains ·.1) then
      throwErrorAt stx "with_float_twin: `{twin}` names `{c}`, which is not declared"
    unless expected.all found.contains && found.all expected.contains do
      throwErrorAt stx "with_float_twin: `{twin}` names {checkNames.describe found} where `{stx}` \
        names {checkNames.describe expected} respelled"
  | _ => pure ()

/-- The first declaration of `pending`, or of the definitions other than instances that they
unfold to, reducible ones and those of types, whose name `binary64Name` respells: a declaration at
binary32, or an abbreviation or a type defined as one. A definition is of a type when its declared
type reduces to a sort under its binders, as `Type` itself or a definition of `Type` does. -/
private partial def elabWithFloatTwin.checkStatement.binary32Declaration? (visited : NameSet) :
    List Name → MetaM (Option Name)
  | [] => pure none
  | c :: pending => do
    if visited.contains c then return ← binary32Declaration? visited pending
    if binary64Name c != c then return some c
    let env ← getEnv
    let unfolded ← match env.find? c with
      | some (.defnInfo d) =>
        if Meta.isInstanceCore env c then pure []
        else if getReducibilityStatusCore env c matches .reducible then
          pure d.value.getUsedConstants.toList
        else do
          let ofType ← Meta.withTransparency .all <| Meta.forallTelescopeReducing d.type
            fun _ body => do return (← Meta.whnf body).isSort
          pure (if ofType then d.value.getUsedConstants.toList else [])
      | _ => pure []
    binary32Declaration? (visited.insert c) (unfolded ++ pending)

/-- Throw unless the statement of the declaration that the command `stx` declares names no binary32
declaration (`checkStatement.binary32Declaration?`). -/
private def elabWithFloatTwin.checkStatement (stx : Syntax) : CommandElabM Unit := do
  let some declId := stx.find? (·.isOfKind ``Parser.Command.declId)
    | throwErrorAt stx "with_float_twin: the command declares no named declaration"
  let name ← resolveGlobalConstNoOverload declId[0]
  let some info := (← getEnv).find? name | return
  for c in info.type.getUsedConstants do
    if let some d ← liftTermElabM (checkStatement.binary32Declaration? {} [c]) then
      if d == c then
        throwErrorAt stx m!"with_float_twin: the statement of the twin names `{.ofConstName c}`, a \
          declaration at binary32"
      throwErrorAt stx m!"with_float_twin: the statement of the twin names `{.ofConstName c}`, \
        which unfolds to `{.ofConstName d}`"

/-- `with_float_twin d` elaborates the declaration `d`, written at the native `Float32`, and then
`d` with `Float32`, `Binary32`, `binary32` and `float32` spelled `Float`, `Binary64`, `binary64`
and `float` in each identifier and token and in each declaration that Lean resolved an identifier
to in advance, as in a syntax quotation: the same declaration at the native `Float`, its
documentation included. Before either, it checks that each identifier of the second names the
declarations that the identifier of `d` names, each so respelled, and fails otherwise: when a
respelled identifier names another declaration in scope, or no declaration where the identifier of
`d` names one. A command that mentions none of the four spellings fails too. After both, it fails
when the statement of the second, as Lean elaborated it, names a declaration whose name would be
respelled, or a definition other than an instance, reducible or of a type (one whose declared type
reduces to a sort), that unfolds to one: an abbreviation of `Float32`, or a type defined as
`Float32`, at `Type` or at a definition of it, gives no twin at binary32. Numerals are not
respelled, and Lean checks the proof of the twin as it is stated. The command is scoped to
`TorchLean.Roundoff`. -/
scoped syntax (name := withFloatTwin) "with_float_twin" ppLine command : command

@[command_elab withFloatTwin, inherit_doc withFloatTwin]
def elabWithFloatTwin : CommandElab := fun stx => do
  let twin := binary64Syntax stx[1]
  if twin.structEq stx[1] then
    throwError "with_float_twin: the command mentions none of Float32, Binary32, binary32 and \
      float32"
  elabWithFloatTwin.checkNames stx[1]
  elabCommand stx[1]
  elabCommand twin
  elabWithFloatTwin.checkStatement twin

end TorchLean.Roundoff

end
