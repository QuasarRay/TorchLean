/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command

/-!
# The casing check

The constructors of an inductive proposition are proofs, so their names are snake_case, as the
names of theorems are and as in `Or.inl` and `Relation.ReflTransGen.tail`.

`Casing.check roots` reads every inductive type declared in a module under `roots` (a module is
under a root when the root is a prefix of its name), and in the current file when its module is
under one, whose type ends in `Prop`: `Prop` or `As → Prop` after unfolding, whatever its
parameters and indices, structures and classes of `Prop` included. It fails on each constructor
whose name after the inductive's has an uppercase letter, and gives its snake_case form. The
`below` predicates that Lean generates for structural recursion on proofs repeat their
predicate's constructors, so they are left out.

In a file that is not a module, as `scripts/checks/Library.lean`, the check also reads the private
inductive types of the imported modules, which a module does not import.
-/

public meta section

namespace TorchLean.Casing

open Lean Meta Elab Command

/-- Whether `name` is a `below` predicate that Lean generated for structural recursion on the
proofs of the inductive type it extends (`Foo.below`, or `Foo.below_1` for a nested one). -/
def isBelow (env : Environment) : Name → Bool
  | .str parent s =>
    (s == "below" || s.startsWith "below_") && (env.find? parent matches some (.inductInfo _))
  | _ => false

/-- `s` in snake_case: every letter lowercase, with an underscore before each uppercase letter
that follows a lowercase letter or a digit, or that starts a word after a run of uppercase ones
(`stepCase` is `step_case`, `ofIEEE` is `of_ieee`, `HTTPServer` is `http_server`). -/
def snakeCase (s : String) : String := Id.run do
  let cs := s.toList.toArray
  let mut out := ""
  for i in [0:cs.size] do
    let c := cs[i]!
    if c.isUpper && i > 0 then
      let before := cs[i - 1]!
      let after := cs.getD (i + 1) ' '
      if before.isLower || before.isDigit || (before.isUpper && after.isLower) then
        out := out.push '_'
    out := out.push c.toLower
  return out

/-- Fail unless every constructor of an inductive proposition declared under `roots` (see the
module docstring) is snake_case, naming each that is not with its module and its snake_case
form; otherwise log how many constructors of how many inductive propositions were checked. -/
def check (roots : List Name) : CommandElabM Unit := do
  let env ← getEnv
  let under (module : Name) : Bool := roots.any (·.isPrefixOf module)
  let mut inductives : Array InductiveVal := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    if under module then
      for c in data.constants do
        if let .inductInfo info := c then inductives := inductives.push info
  if under env.mainModule then
    inductives := env.constants.map₂.foldl (init := inductives) fun acc _ c =>
      if let .inductInfo info := c then acc.push info else acc
  let (propositions, constructors, offenders) ← liftTermElabM do
    let mut propositions : Nat := 0
    let mut constructors : Nat := 0
    let mut offenders : Array (Name × Name × String) := #[]
    for info in inductives do
      if info.name.hasMacroScopes || isBelow env info.name then continue
      unless ← isPropFormerType info.type do continue
      propositions := propositions + 1
      for ctor in info.ctors do
        constructors := constructors + 1
        let own := (ctor.replacePrefix info.name .anonymous).toString (escape := false)
        if own.any Char.isUpper then
          let module := (← findModuleOf? ctor).getD env.mainModule
          offenders := offenders.push (privateToUserName ctor, module, snakeCase own)
    return (propositions, constructors, offenders)
  unless offenders.isEmpty do
    let lines := (offenders.qsort (·.1.toString < ·.1.toString)).toList.map
      fun (ctor, module, snake) => m!"`{ctor}` ({module}): `{snake}`"
    throwError m!"the constructors of inductive propositions are proofs, so their names are \
      snake_case, as in `Or.inl` and `Relation.ReflTransGen.tail`; these are not, each with its \
      snake_case form:\n{MessageData.joinSep lines "\n"}"
  logInfo m!"the {constructors} constructors of the {propositions} inductive propositions under \
    {roots} are snake_case"

end TorchLean.Casing
