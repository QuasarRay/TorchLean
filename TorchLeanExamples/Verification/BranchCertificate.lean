/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Parser
public import TorchLean.Verify.Certificate.Branch.Export
public import TorchLean.Verify.Certificate.Branch.Load
public import TorchLean.Verify.Certificate.Branch.Proof

/-!
# `verify -- certificate`

The command checks a VNN-LIB property of an imported ONNX network from the proof of a complete
verifier. It reads the network (`Network.load`), the property (`VNNLib.Document.parse`) and the
proof (`Proof.ofJson`), recomputes every bound in exact arithmetic (`Network.verify`) and prints one
JSON line per arithmetic with the verdict. Without a proof every region is one leaf with the slopes
of CROWN.

With `--system` it writes the bound system of a region instead (`Compiled.toArrays`), for the
program that searches for a proof.

An accepted verdict in the network's own format, an IEEE one such as `float32`, is the hypothesis of
`Network.verify_sound` and `Network.verify_argmax`, and an accepted verdict in the `reals` that of
`verify_sound_real`.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.BranchCertificate

open Lean (Json)
open TorchLean TorchLean.Certificate.Branch
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- The help text. -/
def usage : String := String.intercalate "\n" [
  "Usage:",
  "  scripts/lake.sh exe verify -- certificate [--network <document.json>",
  "    --property <file.vnnlib>]",
  "    [--proof <proof.json>] [--slopes <file>]",
  "    [--arithmetic reals|<format>|both] [--system <prefix>]",
  "",
  "  --network     document of the ONNX importer (python3 -m torchlean.onnx), with the tensors",
  "                file it names beside it",
  "  --property    VNN-LIB file: a box of inputs and the unsafe outputs",
  "  --proof       branch-and-bound proof (scripts/verification/branch/prove.py)",
  "  --slopes      its slope file (default: the proof's path with .slopes, if it exists)",
  "  --arithmetic  arithmetic of the runs to certify: the reals, the binary format the network",
  "                computes in, by its name such as float32, or both (default)",
  "  --system      write the system of every region as <prefix>.<region>.json and .bin instead,",
  "                with the boxes of a check without a proof, for the format unless reals is given",
  "",
  "Without options it checks a bundled network from a proof that splits ReLUs.",
  "Prints one JSON line per arithmetic. The exit code is 0 when every line is accepted."]

/-- The bundled network, property and proof. -/
def bundled : String := "TorchLeanExamples/Verification/Branch/"

/-- The files of a check. -/
structure Options where
  /-- The network's document. -/
  network : System.FilePath
  /-- The property. -/
  property : System.FilePath
  /-- The proof. -/
  proof : Option System.FilePath
  /-- The slope file. -/
  slopes : Option System.FilePath
  /-- The arithmetic to check: `reals`, the name of the network's format, or `both`. -/
  arithmetic : String
  /-- Where to write the systems of the regions, instead of checking. -/
  system : Option String

/-- The options of a command line, those of the bundled check where it is empty. -/
def Options.parse (args : List String) : Except String Options := do
  let args := if args.isEmpty then ["--network", bundled ++ "network.json", "--property",
    bundled ++ "property.vnnlib", "--proof", bundled ++ "proof.json"] else args
  let (network, args) ← CLI.takeFlagValue? args "network"
  let (property, args) ← CLI.takeFlagValue? args "property"
  let (proof, args) ← CLI.takeFlagValue? args "proof"
  let (slopes, args) ← CLI.takeFlagValue? args "slopes"
  let (arithmetic, args) ← CLI.takeFlagValue? args "arithmetic"
  let (system, args) ← CLI.takeFlagValue? args "system"
  CLI.checkNoArgs args
  let some network := network | throw "missing --network"
  let some property := property | throw "missing --property"
  if slopes.isSome && proof.isNone then
    throw "--slopes gives the slope file of a proof, so it needs --proof"
  .ok { network, property
        proof := proof.map (·), slopes := slopes.map (·)
        arithmetic := arithmetic.getD "both", system }

/-- For each check of a network in `format`, whether it covers the runs in the format. The theorems
about those runs need an IEEE format. -/
def Options.rounded (o : Options) (format : FloatFormat) : Except String (Array Bool) := do
  let name := toString (IR.DType.binary format)
  let checks ← if o.arithmetic = "reals" then pure #[false]
    else if o.arithmetic = "both" then pure #[false, true]
    else if o.arithmetic = name then pure #[true]
    else throw s!"the network computes in {name}: --arithmetic is reals, {name} or both, not \
      {o.arithmetic}"
  if checks.contains true && !format.isIEEE then
    throw s!"runs in {name} are not certified, since it is not an IEEE format; use \
      --arithmetic reals"
  pure checks

/-- A margin at the scale `2 ^ -bits` as a decimal number. -/
def marginToJson (bits : Nat) (m : Int) : Json :=
  Lean.toJson (Float.scaleB (Float.ofInt m) (-(bits : Int)))

/-- The verdict of one check in `arithmetic` as a JSON object: the least margin over the regions and
the margin of every conjunction of every region, or the reason of the refusal. -/
def verdict (arithmetic : String) (scales : Scales) (seconds : Float) :
    Except String (List (Array Int)) → Json
  | .ok ms =>
      let bits := scales.coefficient + scales.box
      let least := ms.toArray.flatten.foldl (fun l m => some (l.elim m (min m)))
        (none : Option Int)
      Json.mkObj [("arithmetic", arithmetic), ("accepted", true),
        ("regions", ms.length), ("margin", (least.map (marginToJson bits)).getD Json.null),
        ("margins", Lean.toJson (ms.map (·.map (marginToJson bits)))),
        ("seconds", Lean.toJson seconds)]
  | .error reason =>
      Json.mkObj [("arithmetic", arithmetic), ("accepted", false),
        ("reason", reason), ("seconds", Lean.toJson seconds)]

/-- Write the system of every region, with the boxes that a check without a proof computes. -/
def writeSystems {format : FloatFormat} (network : Network format) (rounded : Bool)
    (scales : Scales) (property : VNNLib.Document) (path : String) : IO Unit := do
  let model ← IO.ofExcept network.exact
  let regions := (← IO.ofExcept property.regions).zipIdx
  let many := regionTasks ≤ regions.length
  let write := fun ((r, i) : VNNLib.Region × Nat) => do
    let C ← IO.ofExcept <| compileRegion (if rounded then some format else none) model scales
      (({} : Prover).slopes i) r !many
    let (header, bytes) := C.toArrays model.graph
    IO.FS.writeFile s!"{path}.{i}.json" header.compress
    IO.FS.writeBinFile s!"{path}.{i}.bin" bytes
  if many then
    let tasks ← regions.mapM fun r => IO.asTask (write r)
    for task in tasks do IO.ofExcept task.get
  else
    regions.forM write

/-- Read the files, run each check and print its verdict. The result says whether all accept. -/
def check (o : Options) : IO Bool := do
  let (document, tensors) ← IR.readDocument o.network
  let ⟨format, network⟩ ← IO.ofExcept <| Network.load document tensors
  let checks ← IO.ofExcept <| o.rounded format
  let property ← IO.ofExcept <| VNNLib.Document.parse (← IO.FS.readFile o.property)
  let proof ← match o.proof with
    | none => pure {}
    | some path => do
        let slopes := o.slopes.getD (path.toString ++ ".slopes")
        let bytes ← if o.slopes.isSome || (← slopes.pathExists) then IO.FS.readBinFile slopes
          else pure .empty
        IO.ofExcept <| Proof.ofJson (← IO.ofExcept <| Json.parse (← IO.FS.readFile path)) bytes
  if let some path := o.system then
    writeSystems network (checks.contains true) proof.scales property path
    return true
  let mut all := true
  for rounded in checks do
    let start ← IO.monoMsNow
    let result ← IO.lazyPure fun _ => network.verify rounded proof.scales property proof.prover
    let seconds := ((← IO.monoMsNow) - start).toFloat / 1000
    let arithmetic := if rounded then toString (IR.DType.binary format) else "reals"
    IO.println (verdict arithmetic proof.scales seconds result).compress
    all := all && result.isOk
  pure all

/-- The command `verify -- certificate`. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  match Options.parse args with
  | .error e => throw <| IO.userError s!"certificate: {e}\n\n{usage}"
  | .ok o => unless ← check o do throw <| IO.userError "certificate: not accepted"

end TorchLeanExamples.Verification.BranchCertificate
