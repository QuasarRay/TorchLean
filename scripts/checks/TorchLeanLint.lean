/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Init.System.IO

/-!
# TorchLeanLint

TorchLean's lint driver, wired into Lake as `lintDriver := "torchlean_lint"` and run with
`scripts/lake.sh lint` locally. CI can run the same command. It runs the checks listed in
`checks`, and `main` stops at the first check that fails.

Its first check is repository policy: forbidden constructs (unverified proof stubs, unexpected
axioms, native decision procedures, etc.), whitespace hygiene, line length and consistent file
headers. Every finding of `scripts/checks/repo_lint.py` is an error, so any finding fails the lint.
The second check runs the tests of its banned words (`scripts/checks/test_repo_lint.py`): each is
refused in code and passes in a comment or a string. The third runs the tests of the import graph's
layering gate (`scripts/checks/test_dependency_audit.py`): an import of a higher library, a module
that the library check does not reach and an import of another package's import-only module are
refused, and the gate's command line fails on them. The fourth, the layering gate in
`scripts/checks/dependency_audit.py`, fails the lint only on errors. The fifth,
`scripts/checks/libtorch_abi.py`, checks the ATen operators and torch C functions that the sources
of the LibTorch bridge call against the lists of `docs/TRUST_BOUNDARIES.md`. The sixth runs the
tests of `scripts/lake_inputs.py` (`scripts/checks/test_lake_inputs.py`), which tells
`scripts/lake.sh` when Lake must elaborate the lakefiles again. The seventh runs the tests of the
eighth, `scripts/checks/csimp_calls.py`, which fails where the C that Lean generated for the
libraries and their dependencies calls a definition that a `@[csimp]` theorem of the libraries
replaces. The ninth check, the library check `scripts/checks/Library.lean`, runs the trust check
(every `@[extern]` and `@[implemented_by]` declaration has `@[trusted]`, and the generated parts of
`docs/TRUST_BOUNDARIES.md` are what the environment gives), the comparison of the outcomes of the
`#roundoff_coverage` analyses with their baseline, the environment linters of Batteries and Mathlib
(`#lint`) on the library, the axiom check on every theorem of the libraries and the coverage check
on the `#roundoff_coverage` registrations. It imports the
libraries, so the `needs` of `torchlean_lint` in `lakefile.lean` makes Lake build them, with the C
that the eighth check reads, before it runs the driver.
-/

@[expose] public section

/-- The checks `scripts/lake.sh lint` runs before the library check, in order: the repository
policy, the tests of its banned words, the tests of the import graph's layering gate, the gate
itself, the LibTorch bridge's ABI lists, the tests of the record of Lake's configuration inputs,
and the tests of the check of calls that a `@[csimp]` theorem replaces and the check. -/
def checks : List (String × Array String) := [
  ("python3", #["scripts/checks/repo_lint.py"]),
  ("python3", #["-B", "scripts/checks/test_repo_lint.py"]),
  ("python3", #["-B", "scripts/checks/test_dependency_audit.py"]),
  ("python3", #["-B", "scripts/checks/dependency_audit.py", "--fail-on-error"]),
  ("python3", #["-B", "scripts/checks/libtorch_abi.py"]),
  ("python3", #["-B", "scripts/checks/test_lake_inputs.py"]),
  ("python3", #["-B", "scripts/checks/test_csimp_calls.py"]),
  ("python3", #["-B", "scripts/checks/csimp_calls.py"])
]

/-- The library check, `scripts/checks/Library.lean`. -/
def libraryCheck : System.FilePath := "scripts/checks/Library.lean"

/-- Run `cmd` with `args`, forward its output and throw if it exits with a nonzero status. -/
def runCheck (cmd : String) (args : Array String) : IO Unit := do
  let out ← IO.Process.output { cmd := cmd, args := args }
  if !out.stdout.isEmpty then
    IO.print out.stdout
  if !out.stderr.isEmpty then
    IO.eprint out.stderr
  if out.exitCode != 0 then
    throw <| IO.userError
      s!"command failed ({out.exitCode}): {cmd} {String.intercalate " " args.toList}"

/-- Entry point of `scripts/lake.sh lint`: runs each check in order, forwards its output and throws
at the first check that exits with a nonzero status. -/
def main : IO Unit := do
  for (cmd, args) in checks do
    runCheck cmd args
  runCheck "lean" #[libraryCheck.toString]
