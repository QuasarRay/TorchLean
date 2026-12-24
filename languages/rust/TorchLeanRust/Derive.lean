/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Types
public meta import Batteries.Linter.Basic
public meta import TorchLean.Verify.Axioms

/-!
# Reading a translated crate

`rust_reads f` reads the function `f` that Aeneas translated from Rust: it defines `f.spec`, a
function on the readings of the arguments of `f`, and proves `f.reads : Rel f f.spec`, with
TorchLean's reader (`TorchLean.Verify.Reading.Derive`) and the readings tagged `reading`. For a
function of one argument that is

  `∀ x x', Rel x x' → Rel (f x) (f.spec x')`,

and at a result type `Rel (f x) (f.spec x')` says that `f x` returns a value read as `y'` exactly
when `f.spec x'` is `some y'` (`rel_some_iff`, `rel_none_iff`). On a struct or an enum,
`rust_reads T` reads the type (`TorchLeanRust.Types`): the type of its readings, `Rel` on it and the
readings of its constructors, fields and `match`.

The command fails, and adds nothing, when a constant in the definition of `f` has no tagged
reading, and when the reading depends on an axiom other than `propext`, `Classical.choice` and
`Quot.sound`: the error names the constant or the axioms. Inside a module the check sees the
proofs of the imported modules that the module sees; `languages/rust/scripts/Axioms.lean` checks
every theorem.

`rust_reads_all ns` reads every struct and enum of the namespace `ns` and then every definition,
each after the ones it mentions, skips those it cannot read, and reports which were read and why
the others were not.
-/

public meta section

namespace TorchLean.Rust

open Lean Elab Command

/-- The axioms that the theorem `thm` depends on other than `propext`, `Classical.choice` and
`Quot.sound`. -/
def extraAxioms (thm : Name) : CommandElabM (Array Name) := do
  return (← collectAxioms thm).filter (!TorchLean.Axioms.standard.contains ·)

/-- Read the translated function `f` and check the axioms of its reading: on any failure, add
nothing. -/
def readFunction (f : Name) : CommandElabM Unit := do
  let saved ← get
  Reading.readDeclaration f
  let extra ← extraAxioms (Reading.readsName f)
  unless extra.isEmpty do
    set saved
    throwError "the reading of `{f}` depends on the axioms {extra}"

/-- Read the struct or enum `T` (`readType`): on a failure, add nothing. -/
def readStruct (T : Name) : CommandElabM Unit := do
  let saved ← get
  try readType T catch ex => set saved; throw ex

/-- Whether `c` is declared by Lean, Aeneas or `readType` for a type rather than translated from
Rust code: a recursor, `casesOn`, `noConfusion` and the other auxiliary declarations of an
inductive type, a structure's projection, an instance, and the declarations under a type read by
`readType`. -/
def isGenerated (c : Name) : CoreM Bool := do
  let env ← getEnv
  if env.isAutoDecl c || Meta.isInstanceCore env c then return true
  if (← isProjectionFn c) then return true
  let rec underType : Name → Bool
    | .str p s =>
      ((s == "spec" || s == "Rel") && (env.find? p matches some (.inductInfo _))) || underType p
    | .num p _ => underType p
    | .anonymous => false
  return underType c

/-- What `readNamespace` did: the structs and enums and the definitions it read, in order, and
the others, each with the reason it could not read them, on one line. -/
structure Report where
  /-- The types read. -/
  types : Array Name := #[]
  /-- The types not read, with the reason. -/
  typesFailed : Array (Name × String) := #[]
  /-- The definitions read. -/
  read : Array Name := #[]
  /-- The definitions not read, with the reason. -/
  failed : Array (Name × String) := #[]

/-- One line of the reason of a failure. -/
def reason (ex : Exception) : CommandElabM String :=
  return (← ex.toMessageData.toString).replace "\n" " "

/-- Read every struct and enum whose name starts with `ns` (`translatedTypes`) that is not read
yet, and then every definition (`Reading.translatedDefinitions`), each after the ones it mentions.
One that cannot be read, or whose reading depends on an axiom other than `propext`,
`Classical.choice` and `Quot.sound`, is skipped and adds nothing. Declarations generated for types
(`isGenerated`) are neither read nor reported. -/
def readNamespace (ns : Name) : CommandElabM Report := do
  let mut report : Report := {}
  for T in ← liftTermElabM (translatedTypes ns) do
    if ← liftCoreM (typeRead T) then continue
    try
      readStruct T
      report := { report with types := report.types.push T }
    catch ex =>
      report := { report with typesFailed := report.typesFailed.push (T, ← reason ex) }
  for f in ← liftTermElabM (Reading.translatedDefinitions ns) do
    if ← liftCoreM (isGenerated f) then continue
    -- A type alias reads through instance search.
    if ← liftTermElabM (return (← Meta.whnf (← getConstInfo f).type).isSort) then continue
    try
      readFunction f
      report := { report with read := report.read.push f }
    catch ex =>
      report := { report with failed := report.failed.push (f, ← reason ex) }
  return report

/-- `rust_reads f` reads the translated function `f`: it adds `f.spec`, the reading of `f` as a
function on the readings of its arguments, and the theorem `f.reads : Rel f f.spec`, which later
readings use at the calls of `f`. On a struct or an enum `T` it reads the type (`readType`). It
fails, and adds nothing, when a constant in the definition of `f` has no theorem tagged `reading`
or the reading depends on an axiom other than `propext`, `Classical.choice` and `Quot.sound`. -/
elab "rust_reads " f:ident : command => do
  let f ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo f
  let read := if (← getEnv).find? f matches some (.inductInfo _) then readStruct f
    else readFunction f
  tryCatch read fun
    | .error _ msg => throwError m!"rust_reads: {msg}"
    | ex => throw ex

/-- `rust_reads_all ns` reads every struct and enum and then every definition whose name starts
with `ns` (the full name of a namespace, taken as written), each after the ones it mentions, so
that a function is read after the types it uses and the functions it calls (`readNamespace`). A
declaration that cannot be read is skipped. The command reports the numbers read and, on one line
each, the others with the reason, and logs the same as one line of JSON after the marker
`rust_reads_all:`. -/
elab "rust_reads_all " ns:ident : command => do
  let ns := ns.getId
  let report ← readNamespace ns
  let failures (items : Array (Name × String)) : Json :=
    Json.arr (items.map fun (f, reason) =>
      Json.mkObj [("name", toJson f.toString), ("reason", toJson reason)])
  let json := Json.mkObj [
    ("namespace", toJson ns.toString),
    ("types", toJson (report.types.map (·.toString))),
    ("types_failed", failures report.typesFailed),
    ("read", toJson (report.read.map (·.toString))),
    ("failed", failures report.failed)]
  logInfo m!"rust_reads_all: {json.compress}"
  let lines := (report.typesFailed ++ report.failed).toList.map fun (f, reason) => s!"{f}: {reason}"
  logInfo m!"{report.read.size} of {report.read.size + report.failed.size} definitions and \
    {report.types.size} of {report.types.size + report.typesFailed.size} types of `{ns}` read\
    {String.join (lines.map ("\n" ++ ·))}"

end TorchLean.Rust
