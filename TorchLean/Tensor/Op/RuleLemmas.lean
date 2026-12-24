/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule
public meta import Lean.Elab.Command
public meta import FloatLib.Util.Declaration

/-!
# Equation lemmas read from the arms of `Op.rule?`

`rule_lemmas` declares the equation lemmas of the arms of `Op.rule?`. A lemma `Op.rule?_name` is
given by its binders and an operator `op`; its statement is `op.rule? (α := α) = v`, where `α` is
the scalar variable in scope and `v` is the arm of `Op.rule?` that `op` selects, read from the
definition (`rule_arm%`), and its proof is `rfl`. So no statement restates an arm, and an arm
changes in one place. The command has two forms:

```
rule_lemmas [Op.Capabilities α] {s : Shape} for relu sigmoid
rule_lemmas
  /-- The rule of `Op.neg` at integer words: two's-complement negation. -/
  | neg_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.neg (s := s) (.integer signed width)
```

The first declares `Op.rule?_c` for each constructor `Op.c` it lists, at the binders and the
operator `Op.c` applied to each variable of the binders as the argument of that name, as
`Op.relu (s := s)`.
The second declares `Op.rule?_name` for each entry, at its binders and operator. A lemma without a
documentation comment gets the comment "The rule of `Op.c`." for the constructor `Op.c` of its
operator, with ", where the scalar has `C`" before the period for each instance binder `[C α]` of a
class other than `Op.Capabilities`, as `[Rounding α]`. The module of each operator family under
`TorchLean.Tensor.Op.Table` declares its lemmas with it. The coverage check of
`scripts/checks/Library.lean` and `op_deriv` find them by these names.

`rule_arm%` unfolds `Op.rule?` once and then reduces each match on the operator and on the
capabilities that the selected arm reads (`Op.Capabilities.rounding?` and the like) until it reaches
`some` or `none`; it fails at an arm stuck elsewhere, as the `bitcast` arms that test the width of
the scalar's words, whose lemmas take that test as a premise and are proved by hand. The right side
is the arm as the definition stores it, with the definition's own matches and auxiliary proofs, so a
proof that rewrites with a lemma sees the term that unfolding `Op.rule?` gives.
-/

public meta section

namespace TorchLean.Op.RuleLemmas

open Lean Meta Elab Term Command

/-- The arm of `Op.rule?` that the application `e` of `Op.rule?` to an operator selects: the
definition unfolded once, then each match reduced while one reduces. -/
partial def armOf (e : Expr) : MetaM Expr := do
  let some unfolded ← unfoldDefinition? e
    | throwError "rule_arm%: `{e}` does not unfold"
  go unfolded.headBeta
where
  /-- Reduce the match at the head of `e`, again and again. -/
  go (e : Expr) : MetaM Expr := do
    match ← reduceMatcher? e with
    | .reduced reduced => go reduced.headBeta
    | _ => return e

/-- `rule_arm% e`, for an application `e` of `Op.rule?` to an operator, is the equation of `e` with
the arm of `Op.rule?` that the operator selects (`armOf`), which must be built by `some` or `none`.
`rule_lemmas` states its lemmas with it. -/
syntax (name := ruleArm) "rule_arm% " term:max : term

@[term_elab ruleArm, inherit_doc ruleArm]
def elabRuleArm : TermElab := fun stx _ => do
  let lhs ← elabTerm stx[1] none
  synthesizeSyntheticMVarsNoPostponing
  let lhs ← instantiateMVars lhs
  unless lhs.isAppOfArity ``TorchLean.Op.rule? 7 do
    throwErrorAt stx[1] "rule_arm%: `{lhs}` is no application of `Op.rule?` to an operator"
  if lhs.hasMVar then
    throwErrorAt stx[1] "rule_arm%: `{lhs}` has unassigned metavariables"
  let rhs ← armOf lhs
  unless rhs.isAppOfArity ``Option.some 2 || rhs.isAppOfArity ``Option.none 1 do
    throwErrorAt stx[1] "rule_arm%: the arm of `{lhs.appArg!}` is not built by `some` or `none`:{
      indentExpr rhs}"
  mkEq lhs rhs

/-- An entry of the table form of `rule_lemmas`: an optional documentation comment, the name after
`rule?_`, the binders and the operator. -/
syntax ruleLemma := ppLine atomic((docComment)? "| ") ident (ppSpace bracketedBinder)* " : " term

/-- Declare equation lemmas of the arms of `Op.rule?` from a table: one `Op.rule?_name` per entry
`| name binders : op`, stating `op.rule? (α := α) = v` for the arm `v` that `op` selects
(`rule_arm%`), proved by `rfl`. See the module documentation. -/
syntax (name := ruleLemmasTable) "rule_lemmas" ruleLemma+ : command

/-- Declare one equation lemma `Op.rule?_c` of `Op.rule?` per constructor `Op.c` listed after
`for`, at the binders and the operator `Op.c` applied to each variable of the binders as the
argument of that name. See the module documentation. -/
syntax (name := ruleLemmasFor) "rule_lemmas" (ppSpace bracketedBinder)* " for" (ppSpace ident)+ :
  command

/-- The variables that the binder `binder` declares, none for an instance binder. -/
def binderVariables (binder : TSyntax ``Parser.Term.bracketedBinder) : Array Ident :=
  if binder.raw.isOfKind ``Parser.Term.instBinder then #[]
  else binder.raw[1].getArgs.filterMap fun x => if x.isIdent then some ⟨x⟩ else none

/-- The classes `C` of the instance binders `[C α]` among `binders` other than `Op.Capabilities`. -/
def capabilityClasses (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) : Array Name :=
  binders.filterMap fun binder => do
    guard (binder.raw.isOfKind ``Parser.Term.instBinder)
    let type := binder.raw[2]
    let head := if type.isOfKind ``Parser.Term.app then type[0] else type
    guard head.isIdent
    guard (head.getId != `Op.Capabilities && head.getId != ``TorchLean.Op.Capabilities)
    return head.getId

/-- The constructor name that the operator `op` is written with: its head identifier, without `@`
and without the namespace `TorchLean`. -/
def operatorName? (op : Term) : Option Name :=
  let head := if op.raw.isOfKind ``Parser.Term.app then op.raw[0] else op.raw
  let head := if head.isOfKind ``Parser.Term.explicit then head[1] else head
  if head.isIdent then some (head.getId.replacePrefix `TorchLean .anonymous) else none

/-- Declare `Op.rule?_name` at `binders` for the operator `op`, with the documentation comment
`doc?` or the default one of the module documentation. -/
def declareRuleLemma (ref : Syntax) (doc? : Option (TSyntax ``Parser.Command.docComment))
    (name : Ident) (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) (op : Term) :
    CommandElabM Unit := withRef ref do
  let doc ← match doc? with
    | some doc => pure doc
    | none =>
      let some operator := operatorName? op
        | throwErrorAt op "rule_lemmas: name the operator by its constructor, or document the lemma"
      let classes := (capabilityClasses binders).toList.map fun c =>
        s!", where the scalar has `{c}`"
      pure (FloatLib.Floats.ExecFloat.generatedDoc
        s!" The rule of `{operator}`{String.join classes}. ")
  let target := ``TorchLean.Op ++ .mkSimple s!"rule?_{name.getId}"
  let current ← getCurrNamespace
  unless current.isPrefixOf ``TorchLean.Op do
    throwErrorAt name
      "rule_lemmas: `{target}` is declared in `TorchLean.Op` or around it, not in `{current}`"
  let declared := mkIdentFrom name (target.replacePrefix current .anonymous)
  let scalar := mkIdent `α
  elabCommand (← `($doc:docComment
    theorem $declared $binders* : rule_arm% (TorchLean.Op.rule? (α := $scalar) $op) := rfl))

@[command_elab ruleLemmasTable, inherit_doc ruleLemmasTable]
def elabRuleLemmasTable : CommandElab := fun stx => do
  for entry in stx[1].getArgs do
    let doc? := entry[0].getOptional?.map (⟨·⟩)
    let binders := entry[3].getArgs.map (⟨·⟩)
    declareRuleLemma entry doc? ⟨entry[2]⟩ binders ⟨entry[5]⟩

@[command_elab ruleLemmasFor, inherit_doc ruleLemmasFor]
def elabRuleLemmasFor : CommandElab := fun stx => do
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := stx[1].getArgs.map (⟨·⟩)
  let bound := binders.flatMap binderVariables
  for constructor in stx[3].getArgs do
    let constructor : Ident := ⟨constructor⟩
    let arguments ← bound.mapM fun x => `(Parser.Term.namedArgument| ($x:ident := $x))
    let head := mkIdentFrom constructor (``TorchLean.Op ++ constructor.getId)
    let op ← `($head $(arguments.map (⟨·.raw⟩))*)
    declareRuleLemma constructor none constructor binders op

end TorchLean.Op.RuleLemmas
