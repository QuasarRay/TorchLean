/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command

/-!
# The injectivity names check

Mathlib's naming conventions keep two names for injectivity: `f_injective` for a theorem whose
conclusion is `Function.Injective f`, the form they ask for where it can be written, and `f_inj`
for the iff `f a = f b ↔ a = b`, also under hypotheses, as `Nat.mul_left_inj`. A one-way fact
`f a = f b → a = b` takes neither: it is named after its conclusion and its hypotheses, as any
theorem is (`C_of_A_of_B`), as `BitVec.eq_of_toNat_eq` and `Nat.eq_of_mul_eq_mul_left` are.

`Injectivity.check roots` reads the theorems that the environment has of the imported modules
under `roots` (a module is under a root when the root is a prefix of its name), and those of the
current file when its module is under one. The words of a theorem's name that describe its
conclusion are the words of its last component, split at `_` and each without trailing primes and
subscript digits, that come before the first `of` (`eq_of_toUInt64_eq` concludes `eq`). The check
reads each theorem whose last such word is `inj` or `injective`, and the head of its conclusion
after its binders and hypotheses (binders behind reducible definitions included), as written or
with reducible definitions unfolded. That head is right when it is the one the last word names: an
iff for `inj`; for `injective`, a predicate named `Injective` or `Injective2`
(`Function.Injective`, `Function.Injective2`, `Module.Injective`) or an iff whose left side is one
(`Set.image_injective`). It is also right when the name gives it another way, as Mathlib's names
do: one of the words is the head's name with a lowercase first letter, a connective
(`Set.injOn_iff_injective`, `Fintype.not_injective_of_card_lt`) or a predicate written first
(`exists_`, `isOpen_`), or the theorem's namespace ends in the head's name
(`Summable.comp_injective`). An equation, as written or behind a reducible definition, is never
right, so a one-way fact `f a = f b → a = b` named `_inj` or `_injective` fails whatever its other
words. The check fails on each theorem whose head is not right, and says which name its conclusion
takes. The one-way theorems `C.inj` that Lean generates for a constructor `C` keep their name, as
in Mathlib, so they are left out, as are auxiliary declarations.

Which theorems of the imported modules the environment has depends on the file. A file that is not a
module, as `scripts/checks/Library.lean`, has every module it imports, directly or not, with its
public and private theorems. A module has the public theorems of the modules it imports and of the
modules these reach by `public import`, and also the private ones of a module it imports with
`import all`, whose own imports count as its own; of a module that it reaches only through another
module's plain `import` it has no theorem (Lean states the rules at `Lean.importModulesCore`). A
module exports each public theorem as an axiom, unless the theorem was added with `forceExpose`, as
the auxiliary `_simp` lemmas are. The check reads such an axiom as the theorem it was declared as
(`Lean.wasOriginallyTheorem`), and no other axiom: not a definition, which a module exports as an
axiom too.
-/

public meta section

namespace TorchLean.Injectivity

open Lean Meta Elab Command

/-- The words of the last component of `name` that describe its conclusion: its words, split at
`_` and each without trailing primes and subscript digits, before the first `of` (`mul_left_inj'`
has `mul`, `left` and `inj`, and `eq_of_toUInt64_eq` has `eq`). -/
def conclusionWords : Name → List String
  | .str _ s =>
    let strip (word : String) : String := String.ofList
      (word.toList.reverse.dropWhile fun c => c == '\'' || ('₀' ≤ c && c ≤ '₉')).reverse
    ((s.splitOn "_").map strip).takeWhile (· != "of")
  | _ => []

/-- The last word of `name`'s conclusion (see `conclusionWords`) when it is `inj` or `injective`,
the two words Mathlib's naming conventions keep for injectivity; `none` for any other name, which
the check does not read. -/
def suffix? (name : Name) : Option String :=
  (conclusionWords name).getLast?.filter fun word => word == "inj" || word == "injective"

/-- The conclusion of `type` after its binders and hypotheses, reading through reducible
definitions to find them: the constants at its head as written and with reducible definitions
unfolded, and, when it is an iff, the constant at the head of its left side. -/
def conclusion (type : Expr) : MetaM (List Name × Option Name) :=
  withReducible <| forallTelescopeReducing type fun _ body => do
    let unfolded ← whnfR body
    let left ← if unfolded.isAppOfArity ``Iff 2 then
        pure (← whnfR unfolded.appFn!.appArg!).getAppFn.constName?
      else pure none
    return ([body.getAppFn.constName?, unfolded.getAppFn.constName?].filterMap id, left)

/-- Whether `head` is an injectivity predicate: one named `Injective` or `Injective2`, as
`Function.Injective`, `Function.Injective2` and `Module.Injective` are. -/
def isInjective : Name → Bool
  | .str _ s => s == "Injective" || s == "Injective2"
  | _ => false

/-- Whether a conclusion with the heads `heads`, and `left` at the left side of an iff, has the head
that the last word `suffix` of its name gives: an iff for `inj`; for `injective`, a predicate named
`Injective` or `Injective2` (see `isInjective`) or an iff whose left side is one. An equation, as
written or behind a reducible definition, never has it. -/
def namedBySuffix (suffix : String) (heads : List Name) (left : Option Name) : Bool :=
  !heads.contains ``Eq && (if suffix == "inj" then heads.contains ``Iff
    else heads.any isInjective || (heads.contains ``Iff && left.any isInjective))

/-- Whether `name` gives one of the heads `heads` of its conclusion another way, as Mathlib's names
do: one of its conclusion words (see `conclusionWords`) is the head's name with a lowercase first
letter, a connective (`iff`, `and`, `or`, `not`) or a predicate written first (`exists`, `isOpen`),
or its namespace ends in the head's name (dot notation, as `Summable.comp_injective`). An equation,
as written or behind a reducible definition, is never given this way. -/
def namedOtherwise (name : Name) (heads : List Name) : Bool :=
  let words := conclusionWords name
  !heads.contains ``Eq && heads.any fun head => match head, name.getPrefix with
    | .str _ s, .str _ space => words.contains s.decapitalize || space == s
    | .str _ s, _ => words.contains s.decapitalize
    | _, _ => false

/-- The name that a theorem whose conclusion has the head `head` takes: `_inj` for an iff,
`_injective` for a predicate named `Injective` or `Injective2`, `_injOn` for `Set.InjOn`, and
otherwise one after its conclusion and hypotheses, unless the fact can be stated as
`Function.Injective f`. -/
def advice (head : Option Name) : String :=
  let oneWay := "name a one-way fact after its conclusion and hypotheses, as `eq_of_f_eq`, or \
    state `Function.Injective f`"
  match head with
  | some ``Iff => "name an iff `_inj`"
  | some `Set.InjOn => "name `Set.InjOn` `_injOn`"
  | some head => if isInjective head then s!"name `{head}` `_injective`" else oneWay
  | none => oneWay

/-- Fail unless every theorem under `roots` that the environment has (see the module docstring)
whose name's conclusion ends in `inj` or `injective` has the head of its conclusion that its name
gives, naming each that does not with its module, what it concludes and the name its conclusion
takes; otherwise log how many theorems of each kind were checked. -/
def check (roots : List Name) : CommandElabM Unit := do
  let env ← getEnv
  let under (module : Name) : Bool := roots.any (·.isPrefixOf module)
  -- the name and statement of a theorem, or of the axiom that a module exports in its place
  let statement? : ConstantInfo → Option (Name × Expr)
    | .thmInfo info => some (info.name, info.type)
    | .axiomInfo info =>
      if wasOriginallyTheorem env info.name then some (info.name, info.type) else none
    | _ => none
  let mut theorems : Array (Name × Expr) := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    if under module then
      for c in data.constants do
        if let some statement := statement? c then theorems := theorems.push statement
  if under env.mainModule then
    theorems := env.constants.map₂.foldl (init := theorems) fun acc _ c =>
      if let some statement := statement? c then acc.push statement else acc
  let (iffs, injectives, others, offenders) ← liftTermElabM do
    let mut iffs : Nat := 0
    let mut injectives : Nat := 0
    let mut others : Nat := 0
    let mut offenders : Array (Name × Name × MessageData) := #[]
    for (declName, type) in theorems do
      let name := privateToUserName declName
      if name.isInternalDetail || name.hasMacroScopes then continue
      if let .str ctor "inj" := declName then
        if env.isConstructor ctor then continue
      let some suffix := suffix? name | continue
      let (heads, left) ← conclusion type
      if namedBySuffix suffix heads left then
        if suffix == "inj" then iffs := iffs + 1 else injectives := injectives + 1
      else if namedOtherwise name heads then
        others := others + 1
      else
        let module := (← findModuleOf? declName).getD env.mainModule
        let head := heads.getLast?
        let concludes := match head with
          | some head => m!"`{head}`"
          | none => m!"no constant"
        offenders := offenders.push (name, module,
          m!"named `_{suffix}`, concludes {concludes}: {advice head}")
    return (iffs, injectives, others, offenders)
  unless offenders.isEmpty do
    let lines := (offenders.qsort (·.1.toString < ·.1.toString)).toList.map
      fun (name, module, why) => m!"`{name}` ({module}): {why}"
    throwError m!"Mathlib's naming conventions keep `_inj` for an iff `f a = f b ↔ a = b` and \
      `_injective` for `Function.Injective f`; these theorems conclude otherwise:\n\
      {MessageData.joinSep lines "\n"}"
  logInfo m!"the {iffs} theorems named `_inj` under {roots} conclude with an iff, the \
    {injectives} named `_injective` with an injectivity predicate or an iff whose left side is \
    one, and {others} more with the head that another word of their name or their namespace gives"

end TorchLean.Injectivity
