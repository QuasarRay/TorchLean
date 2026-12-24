/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Conformance
public import TorchLean.NN.IR.Table
public import TorchLean.NN.IR.StableHLO.Emit

/-!
# The checker's command line

`TorchLean.Check.run` is the command line of the checker. The executable `torchlean_check`
runs it (`TorchLean.Verify.Check.Main`), and so does `verify ir`, so both print the same report for
the same document. It checks a capture document with `TorchLean.Capture.check`,
with the tensors of the safetensors file its `"tensors"` member names beside it
(`TorchLean.IR.readDocument`), under the resolved choices of `--choices <file>`
(`TorchLean.IR.Choices.ofJson`; the empty choices without it), writes Lean's op table
(`TorchLean.IR.opTableOfNames`), writes the op schema (`TorchLean.IR.opSchema` of `Op.schema`), from
which `scripts/checks/op_schema.py` generates the Python package's operator records, or writes the
conformance kit (`TorchLean.Conformance.run`): every case of the parts it names, every part when it
names none, each case run first, so that a written kit passes on this checker. It also writes the
StableHLO module of a document's artifact (`--stablehlo`, `TorchLean.IR.StableHLO.emitJson`), for
the platform `--platform` names and at the accumulation types the resolved choices of `--choices`
pin (`StableHLO.Settings.ofChoices`). It imports the checker's modules only, not the example
workflows of `verify`.
-/

@[expose] public section

namespace TorchLean.Check

open TorchLean Lean

/-- The usage of the checker's command line. -/
def usage : String := "\n".intercalate [
  "usage: torchlean_check [--bitwise] [--choices <choices.json>] <document.json> \
    [types|execute|compare|certify]...",
  "       torchlean_check --op-table <table.json> <dtype>...",
  "       torchlean_check --op-schema <schema.json>",
  "       torchlean_check --kit <directory> [part]...",
  "       torchlean_check --stablehlo [--platform cpu|cuda|tpu] [--choices <choices.json>] \
    <document.json> <module.mlir>",
  "(`verify ir` takes the same arguments)"]

/-- Run `Capture.check` on the capture document at `path` and the tensors file beside it
(`IR.readDocument`) with `requests`, `types` if none, the NaN policy `bitwise` and the resolved
choices `choices`, print its JSON report and fail unless every check passed. -/
def checkIR (path : String) (requests : List String) (bitwise : Bool)
    (choices : IR.Choices := {}) : IO Unit := do
  let (artifact, tensors) ← IR.readDocument path
  let requests := if requests.isEmpty then #["types"] else requests.toArray
  let report := Capture.check artifact requests bitwise choices tensors
  IO.println report.compress
  unless (← IO.ofExcept ((← IO.ofExcept (report.getObjVal? "ok")).getBool?)) do
    throw (IO.userError "one or more IR checks failed; see the JSON report")

/-- The options before a document, in any order: `--bitwise`, and `--choices <file>`, whose
resolved choices are read by `IR.Choices.ofJson`. Then the document's path and its requests. Any
other option fails with `usage`. -/
def checkOptions (bitwise : Bool) (choices : IR.Choices) : List String → IO Unit
  | "--bitwise" :: args => checkOptions true choices args
  | "--choices" :: path :: args => do
      let choices ← IO.ofExcept ((IR.Choices.ofJson (← Json.readFile path)).mapError
        (s!"torchlean_check: {path}: " ++ ·))
      checkOptions bitwise choices args
  | path :: requests =>
      if path.startsWith "--" then throw (IO.userError usage)
      else checkIR path requests bitwise choices
  | [] => throw (IO.userError usage)

/-- `--stablehlo`: the options `--platform` (`cpu`, `cuda` or `tpu`) and `--choices <file>` (the
resolved choices, `IR.Choices.ofJson`), in any order, then the document's path and the module's,
which gets the StableHLO module of the document's artifact (`IR.StableHLO.emitJson`). -/
def stablehlo (platform : IR.StableHLO.Platform) (choices : IR.Choices) : List String → IO Unit
  | "--platform" :: name :: args => do
      let platform ← match name with
        | "cpu" => pure .cpu
        | "cuda" => pure .cuda
        | "tpu" => pure .tpu
        | _ => throw (IO.userError
            s!"torchlean_check --stablehlo: no platform {name}; cpu, cuda or tpu")
      stablehlo platform choices args
  | "--choices" :: path :: args => do
      let choices ← IO.ofExcept ((IR.Choices.ofJson (← Json.readFile path)).mapError
        (s!"torchlean_check: {path}: " ++ ·))
      stablehlo platform choices args
  | [document, module] => do
      let (json, tensors) ← IR.readDocument document
      let text ← IO.ofExcept ((IR.StableHLO.emitJson json
        { platform, settings := IR.StableHLO.Settings.ofChoices choices } tensors).mapError
          (s!"torchlean_check --stablehlo: {document}: " ++ ·))
      IO.FS.writeFile module text
  | _ => throw (IO.userError "usage: torchlean_check --stablehlo [--platform cpu|cuda|tpu] \
      [--choices <choices.json>] <document.json> <module.mlir>")

/-- The checker's command line: `--op-table <table.json> <dtype>...` writes the op table at those
element types (`IR.opTableOfNames`), `--op-schema <schema.json>` writes the op schema
(`IR.opSchema Op.schema`), `--kit <directory> [part]...` writes the conformance kit on the
host's hardware threads, at most 8 (`Conformance.run`), and prints the number of cases and what
the kit leaves out, `--stablehlo [--platform P] [--choices <file>] <document.json> <module.mlir>`
writes the StableHLO module of the document's artifact for the platform `P` (`cpu` by default),
at the accumulation types of the choices (`stablehlo`), and
`[--bitwise] [--choices <file>] <document.json> [request]...` checks the document (`checkIR`). A
leading `ir`, the command of the `verify` executable that is this one, is skipped, so both
executables take the same command line. -/
def run : List String → IO Unit
  | "ir" :: args => run args
  | "--op-table" :: args => do
      let path :: names@(_ :: _) := args
        | throw (IO.userError "usage: torchlean_check --op-table <table.json> <dtype>...")
      IO.FS.writeFile path ((← IO.ofExcept (IR.opTableOfNames names)).compress)
  | "--op-schema" :: args => do
      let [path] := args
        | throw (IO.userError "usage: torchlean_check --op-schema <schema.json>")
      IO.FS.writeFile path (IR.opSchema Op.schema).compress
  | "--kit" :: args => do
      let directory :: names := args
        | throw (IO.userError "usage: torchlean_check --kit <directory> [part]...")
      let jobs := max 1 (min 8 (System.Platform.Internal.getHardwareConcurrency ()).toNat)
      let summary ← Conformance.run jobs (some directory) names
      for reason in summary.omitted do
        IO.println s!"omitted {reason}"
      IO.println s!"conformance kit: {summary.cases} cases written to {directory}, each passed; \
        {summary.omitted.size} omitted"
  | "--stablehlo" :: args => stablehlo .cpu {} args
  | args => checkOptions false {} args

end TorchLean.Check
