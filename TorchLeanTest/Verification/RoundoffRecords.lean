/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLean.Verify.Roundoff.Analysis.Coverage
meta import TorchLean.Verify.Roundoff.Analysis.Coverage

/-!
# The records of roundoff analyses

`#roundoff_coverage` records what the analysis of each route found for a later build of the
module: a theorem, or the status and reason of a route that got none
(`TorchLean.Roundoff.saveRecord`).
The checks run the coverage of two functions of this module, `sumOf`, whose routes the analysis
bounds, and `throughMystery`, whose routes apply a function that no rule reads, with their records
in a directory of their own. Each run starts from the same state, as a later build of the module
starts from its imports, and the state is restored at the end.

1. A run that takes every outcome from the records of a first run makes the same coverage entries,
   the bounded routes and the unsupported ones alike, so the coverage summary counts them as before.
2. A failure is not analyzed again: with its record rewritten to another reason, a run reports
   that reason. A recorded `failed` status reads back as `failed`.
3. The key of a failure holds what else the search reads (`searchInputs`), unlike the key of a
   theorem: it changes with the statement of a registered rule and with a declared propagation
   theorem, each at the same name, with the name of a bound variable that the statement of a
   propagation theorem shows only once a definition of this module is unfolded, and with a
   simplification lemma of an imported module registered here at a priority of its own. With a
   propagation theorem declared, a run analyzes the failed routes again and still takes the
   theorems from their records; with one more rule registered, it analyzes every route again. The
   keys of both kinds follow the option `torchlean.compiledCoverage`, so a compiled analysis never
   takes an interpreted one's records.
-/

namespace TorchLeanTest.Verification.RoundoffRecords

/-- The sum of two scalars: its routes round one addition, which the analysis bounds. -/
@[expose] public def sumOf {α : Type} [Add α] (x y : α) : α := x + y

/-- A function that no numerical rule reads. -/
public opaque mystery {α : Type} [Inhabited α] : α → α

/-- `mystery` of a scalar: its routes apply `mystery`, so the analysis finds no theorem. -/
@[expose] public def throughMystery {α : Type} [Inhabited α] (x : α) : α := mystery x

end TorchLeanTest.Verification.RoundoffRecords

meta section

namespace TorchLeanTest.Verification.RoundoffRecords

open Lean Meta Elab Command TorchLean.Roundoff
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff (roundoffRules)

/-- What the coverage summary and the library check read of a coverage entry, as one line. -/
def printed (entry : CoverageEntry) : String :=
  let status := match entry.status with
    | .proved => "proved" | .conditional => "conditional" | .unsupported => "unsupported"
    | .failed => "failed"
  s!"{entry.family} {entry.operator} {entry.routeText} {entry.scalar} {entry.mode} {status} \
    {entry.evidence} {entry.reference} {entry.budgetSize} {entry.premiseCounts} {entry.caveats} \
    {entry.primitives} {entry.usesIEEE} {entry.functions} {entry.reason} {entry.propagations} \
    {entry.link?.map (·.1)}"

/-- The coverage entries that `#roundoff_coverage` makes for `sumOf` and `throughMystery`, with the
records in `directory` and the part of a failure's key that the environment fixes `searched`, and
the lookups of the run. -/
def run (directory : System.FilePath) (searched : UInt64) :
    CommandElabM (Array CoverageEntry × Std.HashMap AnalysisKey RecordLookup) := do
  let records : Records := { directory? := some directory, searched, lookups := ← IO.mkRef {} }
  let analyses ← IO.mkRef {}
  let prefetch ← IO.mkRef {}
  let before := (coverageExtension.getState (← getEnv)).size
  for operator in [``sumOf, ``throughMystery] do
    coverOperator `records operator (← getRef) analyses records prefetch none
  return ((coverageExtension.getState (← getEnv)).extract before, ← records.lookups.get)

/-- The modification times of the records in `directory`, by file. -/
def modified (directory : System.FilePath) : IO (Array (String × IO.FS.SystemTime)) := do
  let mut times := #[]
  for entry in ← directory.readDir do
    times := times.push (entry.fileName, (← entry.path.metadata).modified)
  return times.qsort (·.1 < ·.1)

-- A run from the records makes the entries of an analysis, writes no record, and a failure taken
-- from its record is not analyzed again.
run_cmd IO.FS.withTempDir fun directory => do
  let saved ← get
  let searched ← liftCoreM searchInputs
  let (fresh, _) ← run directory searched
  set saved
  unless fresh.any fun entry => entry.operator == ``sumOf && !entry.evidence.isAnonymous do
    throwError "no route of sumOf has a theorem: {fresh.map printed}"
  let failures := fresh.filter (·.operator == ``throughMystery)
  unless !failures.isEmpty && failures.all fun entry =>
      entry.status == .unsupported && entry.evidence.isAnonymous && !entry.reason.isEmpty do
    throwError "the routes of throughMystery are not all unsupported: {failures.map printed}"
  let written ← modified directory
  unless written.size == fresh.size do
    throwError "{written.size} records for {fresh.size} routes"
  let (warm, lookups) ← run directory searched
  set saved
  unless warm.map printed == fresh.map printed do
    throwError "the entries from the records are {warm.map printed}, not {fresh.map printed}"
  unless (← modified directory) == written do throwError "a run from the records wrote records"
  -- Each failure's record, rewritten with another reason, gives that reason.
  let marker := "the reason of the record"
  for (_, lookup) in lookups.toList do
    let (some file, some found) := (lookup.file?, lookup.found?) | continue
    if found.outcome matches .failure .. then
      saveRecord file { key := lookup.failureKey, computation := found.computation,
                        outcome := .failure .unsupported marker }
  let (marked, _) ← run directory searched
  set saved
  let expected := fresh.map fun entry =>
    if entry.operator == ``throughMystery then { entry with reason := marker } else entry
  unless marked.map printed == expected.map printed do
    throwError "the entries from the rewritten records are {marked.map printed}"
  -- A recorded `failed` status reads back with its key, computation and reason.
  let file := directory / "failed.olean"
  saveRecord file { key := 7, computation := mkConst ``True, outcome := .failure .failed marker }
  match ← loadRecord? file with
  | some { key, computation, outcome := .failure .failed reason } =>
    unless key == 7 && computation == mkConst ``True && reason == marker do
      throwError "the failed record reads back as {key}, {computation}, {reason}"
  | _ => throwError "a recorded failed status does not read back as failed"

/-- A theorem of this module named `name` with statement `type` and proof `value`. -/
def declareTheorem (name : Name) (type value : Expr) : CoreM Unit :=
  addDecl (.thmDecl { name, levelParams := [], type, value })

/-- The statements `True` and `1 = 1`, with their proofs. -/
def statements : MetaM (Array (Expr × Expr)) :=
  return #[(mkConst ``True, mkConst ``True.intro),
    (← mkEq (mkNatLit 1) (mkNatLit 1), ← mkEqRefl (mkNatLit 1))]

-- The key of a failure changes with the statement of a registered rule and with a declared
-- propagation theorem, each at the same name; the key of a theorem reads the rules' names only.
run_cmd liftTermElabM do
  let saved ← saveState
  let name := `TorchLeanTest.Verification.RoundoffRecords.input
  let unregistered ← searchInputs
  -- The two parts of the keys with `name` declared at each statement and registered by `register`.
  let keys (register : TermElabM Unit) : TermElabM (Array UInt64) := do
    let found ← (← statements).mapM fun (type, value) => do
      saved.restore
      declareTheorem name type value
      register
      return (← searchInputs, hash (roundoffRules.getState (← getEnv)))
    saved.restore
    unless found[0]!.2 == found[1]!.2 do
      throwError "the names of the rules differ at the two statements"
    return found.map (·.1)
  let rules ← keys (modifyEnv (roundoffRules.modifyState · (·.push name)))
  let propagations ← keys (modifyEnv (propagationExtension.addEntry ·
    { name, bounds := #[], propagations := #[], primitives := #[] }))
  -- A propagation theorem whose statement is a definition of this module, `∀ n : Nat, n = n`,
  -- with its bound variable named `nReference` or `n`, which only unfolding the statement shows.
  let unfolded ← #[`nReference, `n].mapM fun binder => do
    saved.restore
    let statement := `TorchLeanTest.Verification.RoundoffRecords.bounds
    let nat := mkConst ``Nat
    let body := mkApp3 (mkConst ``Eq [.one]) nat (.bvar 0) (.bvar 0)
    addDecl <| .defnDecl
      { name := statement, levelParams := [], type := .sort .zero,
        value := .forallE binder nat body .default, hints := .abbrev, safety := .safe }
    declareTheorem name (mkConst statement)
      (.lam binder nat (mkApp2 (mkConst ``Eq.refl [.one]) nat (.bvar 0)) .default)
    modifyEnv (propagationExtension.addEntry ·
      { name, bounds := #[], propagations := #[], primitives := #[] })
    searchInputs
  saved.restore
  for (what, found) in [("rule", rules), ("propagation theorem", propagations),
      ("bound variable that the unfolded statement of a propagation theorem shows", unfolded)] do
    unless found[0]! != found[1]! && !found.contains unregistered do
      throwError "the key of a failure does not follow the {what}: {found}, {unregistered}"
  -- A simplification lemma of an imported module, registered here at a priority of its own.
  saved.restore
  addSimpTheorem simpExtension ``Nat.add_zero (post := true) (inv := false) .global (prio := 1234)
  unless (← searchInputs) != unregistered do
    throwError "the key of a failure does not follow a registered simplification lemma"
  saved.restore
  -- A compiled analysis (`-K compiledCoverage=true`) never takes an interpreted one's records.
  let key : AnalysisKey := ("configured", false, mkConst ``True, #[], #[])
  let compiled ← withOptions (·.setBool `torchlean.compiledCoverage true) (recordKey key)
  unless compiled != (← recordKey key) do
    throwError "the key of a record does not follow torchlean.compiledCoverage"

-- With a propagation theorem declared, the failed routes are analyzed again and the theorems are
-- taken from their records. With one more rule registered, every route is analyzed again.
run_cmd IO.FS.withTempDir fun directory => do
  let saved ← get
  let (fresh, _) ← run directory (← liftCoreM searchInputs)
  set saved
  let written ← modified directory
  let name := `TorchLeanTest.Verification.RoundoffRecords.declared
  liftTermElabM do
    let (type, value) := (← statements)[0]!
    declareTheorem name type value
    modifyEnv (propagationExtension.addEntry ·
      { name, bounds := #[], propagations := #[], primitives := #[] })
  let (again, _) ← run directory (← liftCoreM searchInputs)
  set saved
  unless again.map printed == fresh.map printed do
    throwError "the entries with a propagation theorem declared are {again.map printed}"
  let rewritten := (← modified directory).filter (!written.contains ·)
  let failures := fresh.filter (·.operator == ``throughMystery)
  unless rewritten.size == failures.size do
    throwError "{rewritten.size} records written again for {failures.size} failed routes"
  let written ← modified directory
  -- The last registered rule once more: the rules change, and with them both keys.
  let some rule := (roundoffRules.getState (← getEnv)).back? | throwError "no registered rule"
  modifyEnv (roundoffRules.modifyState · (·.push rule))
  let (again, _) ← run directory (← liftCoreM searchInputs)
  set saved
  unless again.map printed == fresh.map printed do
    throwError "the entries with one more rule registered are {again.map printed}"
  let rewritten := (← modified directory).filter (!written.contains ·)
  unless rewritten.size == fresh.size do
    throwError "{rewritten.size} records written again for {fresh.size} routes"

end TorchLeanTest.Verification.RoundoffRecords

end
