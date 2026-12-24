/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Cost.Probes
public import TorchLean.NN.Cost.Report
public import TorchLean.NN.IR.Imported

/-!
# `torchlean cost`

- `cost fit --device cpu|cuda|libtorch --out CHIP.json [--name NAME] [--formats P,...]
  [--arithmetics A,...] [--quick] [--samples FILE] [--from FILE]` runs the micro-benchmarks of
  `Plan.default` (with `--formats` and `--arithmetics`, the matrix products at those run
  precisions and arithmetics instead; `--quick`, the smallest sizes and one chain length only),
  prints every sample, fits the chip (`Cost.fit`), writes its file, and prints each sample's
  measured and predicted time. `--samples` also writes the samples (`Sample.toJson`), and `--from`
  fits the samples of such a file without measuring. The name defaults to the device's
  description.
- `cost report --chip CHIP.json TRACE.json [--measured-ms MS] [--precision P]
  [--arithmetic A] [--nodes N]` reads a profiled run's trace (`TORCHLEAN_PROFILE=DIR`, with
  `TORCHLEAN_PROFILE_COUNTS=1` for the node counts and, on a device with a tracer,
  `TORCHLEAN_PROFILE_KERNELS=1` for its kernels) and prints the predicted step beside the
  profiled one and, given `--measured-ms`, the unprofiled one (`Cost.compare`). `--precision`
  and `--arithmetic` name the run's format, for nodes whose scalar has no native dtype.
- `cost predict --chip CHIP.json DOC.json [--precision P] [--arithmetic A]` predicts each
  operator node of a capture document's graph from the op table and the shapes alone
  (`Cost.predictGraph`), without running it: the device's launches and calls are not counted.

Exit codes: 0 on success, 1 when a fit or a report fails, 2 for bad arguments.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Cost

open TorchLean
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary32)

/-- The usage text. -/
def usage : String :=
  "\n".intercalate
    ["usage: torchlean cost fit --device cpu|cuda|libtorch --out CHIP.json [--name NAME] \
        [--formats P,...] [--arithmetics A,...] [--quick] [--samples FILE] [--from FILE]",
      "       torchlean cost report --chip CHIP.json TRACE.json [--measured-ms MS] \
        [--precision P] [--arithmetic A] [--nodes N]",
      "       torchlean cost predict --chip CHIP.json DOC.json [--precision P] [--arithmetic A]"]

/-- The comma-separated values of a flag, each parsed. -/
def listFlag {α : Type} (args : List String) (key : String) (parse : String → Except String α) :
    Except String (Option (List α) × List String) := do
  let (v?, args) ← CLI.takeFlagValue? args key
  return (← v?.mapM fun v => (v.splitOn ",").mapM (parse ·.trimAscii.toString), args)

/-- The run's format from `--precision` and `--arithmetic`. -/
def formatFlags (args : List String) : Except String (Cost.Format × Arithmetic × List String) := do
  let (p, args) ← Precision.parseAndStrip args
  let (a, args) ← Arithmetic.parseAndStrip args
  return (.ofPrecision p a, a, args)

/-- The name of the chip of a device: its runtime and capability, or the CPU's model. -/
def describe : Backend.Device → IO String
  | .cuda => do return s!"cuda {← Profiler.describeDevices [(← LibTorch.currentDevice).toNat]}"
  | .cpu | .libTorch => do
    let model ← try
        let text ← IO.FS.readFile "/proc/cpuinfo"
        pure <| (text.splitOn "\n").findSome? fun line =>
          if line.startsWith "model name" then
            (line.splitOn ":").getLast?.map (·.trimAscii.toString)
          else none
      catch _ => pure none
    return s!"cpu {model.getD System.Platform.target}"

/-- `cost fit`. -/
def fitCommand (args : List String) : IO UInt32 := do
  let parsed : Except String _ := do
    let (device?, args) ← CLI.takeFlagValue? args "device"
    let device ← Backend.Device.parse (device?.getD "cpu")
    let (out?, args) ← CLI.takeFlagValue? args "out"
    let (name?, args) ← CLI.takeFlagValue? args "name"
    let (formats?, args) ← listFlag args "formats" Precision.parse
    let (arithmetics?, args) ← listFlag args "arithmetics" Arithmetic.parse
    let (quick, args) ← CLI.takeBoolFlag args "quick"
    let (samplesOut?, args) ← CLI.takeFlagValue? args "samples"
    let (from?, args) ← CLI.takeFlagValue? args "from"
    unless args.isEmpty do throw s!"cost fit: unexpected arguments {args}"
    let some out := out? | throw "cost fit: --out CHIP.json is required"
    pure (device, out, name?, formats?, arithmetics?, quick, samplesOut?, from?)
  match parsed with
  | .error e => IO.eprintln s!"{e}\n{usage}"; return 2
  | .ok (device, out, name?, formats?, arithmetics?, quick, samplesOut?, from?) =>
    let base := Plan.default device
    let formats := match formats?, arithmetics? with
      | none, none => base.formats
      | ps, as => (ps.getD [binary32]).flatMap fun p => (as.getD [Arithmetic.native]).map (p, ·)
    let plan := if quick then
        { base with formats, gemmSizes := base.gemmSizes.take 1
                    copySizes := base.copySizes.take 1, uploadSizes := base.uploadSizes.take 1
                    chains := [4] }
      else { base with formats }
    let samples ← match from? with
      | some path => do
        let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
        let items ← IO.ofExcept (Profiler.Codec.readArray "$" json)
        IO.ofExcept (items.toList.mapIdxM fun i j => Cost.Sample.ofJson s!"$[{i}]" j)
      | none => do
        IO.println s!"cost fit: {device.cliName}, formats {formats.map fun (p, a) =>
          (Cost.Format.ofPrecision p a).key}"
        plan.samples
    if let some path := samplesOut? then
      IO.FS.writeFile path ((Lean.Json.arr (samples.map (·.toJson)).toArray).pretty ++ "\n")
    let name ← match name? with
      | some n => pure n
      | none => describe device
    match Cost.fit device.cliName name samples with
    | .error e => IO.eprintln e; return 1
    | .ok chip =>
      chip.write out
      for s in samples do
        let p := (s.work.predict chip).toOption.getD 0
        IO.println s!"  {s.name}: measured {Cost.Summary.duration s.seconds}, predicted \
          {Cost.Summary.duration p} ({Cost.Summary.percent ((p - s.seconds) / s.seconds)})"
      IO.println s!"cost fit: {chip.quality.samples} samples, relative error \
        {Cost.Summary.percent chip.quality.rmsError} rms, \
        {Cost.Summary.percent chip.quality.maxError} at most; wrote {out}"
      IO.println chip.toJson.pretty
      return 0

/-- `cost report`. -/
def reportCommand (args : List String) : IO UInt32 := do
  let parsed : Except String _ := do
    let (chip?, args) ← CLI.takeFlagValue? args "chip"
    let (measured, args) ← CLI.takeNonnegativeFloatFlag args "cost report" "measured-ms" 0
    let (nodes, args) ← CLI.takeNatFlag args "nodes" (default := 12)
    let (format, arithmetic, args) ← formatFlags args
    let some chip := chip? | throw "cost report: --chip CHIP.json is required"
    let [trace] := args | throw "cost report: give one trace file"
    pure (chip, trace, if measured == 0 then none else some (measured / 1000), nodes, format,
      arithmetic)
  match parsed with
  | .error e => IO.eprintln s!"{e}\n{usage}"; return 2
  | .ok (chipPath, trace, measured?, nodes, format, arithmetic) =>
    let chip ← Cost.Chip.load chipPath
    let steps := Cost.steps (← Cost.loadTrace trace) arithmetic format
    match Cost.compare chip steps measured? with
    | .error e => IO.eprintln e; return 1
    | .ok summary => IO.println (summary.text nodes); return 0

/-- `cost predict`. -/
def predictCommand (args : List String) : IO UInt32 := do
  let parsed : Except String _ := do
    let (chip?, args) ← CLI.takeFlagValue? args "chip"
    let (format, _, args) ← formatFlags args
    let some chip := chip? | throw "cost predict: --chip CHIP.json is required"
    let [doc] := args | throw "cost predict: give one capture document"
    pure (chip, doc, format)
  match parsed with
  | .error e => IO.eprintln s!"{e}\n{usage}"; return 2
  | .ok (chipPath, doc, format) =>
    let chip ← Cost.Chip.load chipPath
    let (json, tensors) ← IR.readDocument doc
    let m ← IO.ofExcept (IR.Imported.ofDocument json tensors)
    let work := Cost.ofGraph m.graph format
    match Cost.predictGraph chip m.graph format with
    | .error e => IO.eprintln e; return 1
    | .ok (times, total) =>
      for (n, t) in work.nodes.zip times.toList do
        IO.println s!"  {n.name}: {Cost.Summary.duration t}"
      IO.println s!"cost: {times.size} operator nodes at {format.key} on `{chip.name}`: \
        {Cost.Summary.duration total} predicted, launches and calls of the device not counted"
      return 0

/-- The entry point of `torchlean cost`. -/
def main (args : List String) : IO UInt32 := do
  match args with
  | "fit" :: rest => fitCommand rest
  | "report" :: rest => reportCommand rest
  | "predict" :: rest => predictCommand rest
  | _ => IO.eprintln usage; return 2

end TorchLeanExamples.Bench.Cost
