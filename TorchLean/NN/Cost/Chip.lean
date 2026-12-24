/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Law
public import TorchLean.NN.Arithmetic
public import TorchLean.NN.Profiler.Export

/-!
# Chips and formats

A `Chip` is the constants of the cost law for one device: a peak FLOP rate for each format it
runs, and the seconds per unit of every other term (`Term`). It is data, written by `cost fit`
from measurements (`TorchLean.Cost.Fit`) and read back by every prediction, never written by
hand. Each device, the CPU evaluator included, is one such file.

A `Format` is what a node computes in, as a chip's FLOP rates are keyed: FloatLib's name of the
format, its width in bits from FloatLib's descriptor (`FloatFormat.bitWidth`), and the arithmetic
that carries it (`native` hardware or Lean floats, or FloatLib's software `ieee`). `Format.key`
is the name with the arithmetic when it is not `native`, so `binary32` and `binary32 ieee` have
rates of their own. `Format.ofPrecision` takes TorchLean's run precision and arithmetic; any
other format is a `Format` with its own name and width.

The chip file (`Chip.toJson`, schema `torchlean-cost-chip-1`) holds the device, the chip's name,
`flops_per_s` by format key, and one field per other term named after it (`Term.name`): a
throughput per second (`bytes_per_s`, `staged_per_s`) or a latency in nanoseconds
(`launches_ns`, `aten_calls_ns`, ...), as `Term.throughput` says, and the fit's quality. A rate
of zero is a term no sample measured; it costs nothing. `Chip.ofJson` reads a file strictly:
every field is required, unknown fields are rejected, and each error names its JSON path.
-/

@[expose] public section

namespace TorchLean
namespace Cost

open Lean
open Profiler.Codec

/-- What a node computes in, as a chip's FLOP rates are keyed. -/
structure Format where
  /-- FloatLib's name of the format, such as `binary32`. -/
  name : String
  /-- Its width in bits. -/
  bits : Nat
  /-- The arithmetic that carries it: `native` or `ieee`. -/
  arithmetic : String := "native"
  deriving DecidableEq, Repr, Inhabited

namespace Format

/-- The key of the format's FLOP rate: its name, followed by the arithmetic unless that is
`native`. -/
def key (f : Format) : String :=
  if f.arithmetic == Arithmetic.native.cliName then f.name else s!"{f.name} {f.arithmetic}"

/-- The bytes of one scalar: the width rounded up to whole bytes. -/
def bytes (f : Format) : Nat := (f.bits + 7) / 8

/-- The format of a run precision under an arithmetic, with the width of FloatLib's descriptor. -/
def ofPrecision (p : Precision) (a : Arithmetic := .native) : Format :=
  { name := p.cliName, bits := p.format.bitWidth, arithmetic := a.cliName }

end Format

/-- How well a fit matches its own samples. -/
structure Quality where
  /-- The samples fitted. -/
  samples : Nat := 0
  /-- The root mean square of the relative errors. -/
  rmsError : Float := 0
  /-- The largest relative error. -/
  maxError : Float := 0
  /-- The terms no sample measured, whose constants are zero. -/
  unfitted : List Term := []
  deriving Repr, Inhabited

/-- The constants of the cost law for one device. -/
structure Chip where
  /-- The device: `cuda`, `cpu`, or another backend's name. -/
  device : String
  /-- The chip: a GPU's name and capability, or the CPU's model. -/
  name : String
  /-- The peak FLOPs per second of each format the chip was fitted at, by `Format.key`. -/
  peaks : List (String × Float)
  /-- The seconds one unit of each term costs; the entry of `flops` is unused. -/
  seconds : Terms Float
  /-- How the fit matched its samples. -/
  quality : Quality := {}
  deriving Inhabited

namespace Chip

/-- The name of the chip file format. -/
def schema : String := "torchlean-cost-chip-1"

/-- The field of a term other than FLOPs: its name with `_per_s` for a throughput, `_ns` for a
latency. -/
def field (t : Term) : String := t.name ++ if t.throughput then "_per_s" else "_ns"

/-- The terms with a field of their own, every term but FLOPs. -/
def fieldTerms : List Term := Term.all.filter (· != .flops)

/-- The value written for `seconds` of a term: its rate per second for a throughput (zero for an
unmeasured one), nanoseconds for a latency. -/
def written (t : Term) (seconds : Float) : Float :=
  if t.throughput then (if seconds == 0 then 0 else 1 / seconds) else seconds * 1e9

/-- The seconds per unit of a written value, the inverse of `written`. -/
def read (t : Term) (value : Float) : Float :=
  if t.throughput then (if value == 0 then 0 else 1 / value) else value / 1e9

/-- **The constants of the law for a node at format `key`**: `1 / peak` for FLOPs and the chip's
seconds for every other term. A format the chip was not fitted at is an error, unless the node
does no FLOPs (`flops = 0`), whose time does not depend on the rate. -/
def theta (c : Chip) (key : String) (flops : Nat := 1) : Except String (Terms Float) := do
  let flop ← match c.peaks.lookup key with
    | some peak => pure (if peak == 0 then 0 else 1 / peak)
    | none => if flops == 0 then pure 0 else
        throw s!"the chip `{c.name}` ({c.device}) has no FLOP rate for `{key}`; fit one with \
          `cost fit` at that format (fitted: {", ".intercalate (c.peaks.map (·.1))})"
  return fun t => if t == .flops then flop else c.seconds t

/-- The chip file. -/
def toJson (c : Chip) : Json :=
  Json.mkObj <|
    [("schema", .str schema), ("device", .str c.device), ("chip", .str c.name),
      ("flops_per_s", Json.mkObj (c.peaks.map fun (k, r) => (k, Lean.toJson r)))] ++
    fieldTerms.map (fun t => (field t, Lean.toJson (written t (c.seconds t)))) ++
    [("fit", Json.mkObj
      [("samples", nat c.quality.samples), ("rms_error", Lean.toJson c.quality.rmsError),
        ("max_error", Lean.toJson c.quality.maxError),
        ("unfitted", .arr (c.quality.unfitted.map (.str ·.name)).toArray)])]

/-- The number at `path`. -/
def readFloat (path : String) (j : Json) : Except String Float :=
  match j with
  | .num n => pure n.toFloat
  | _ => throw s!"{path}: expected a number, found {brief j}"

/-- The chip of a chip file, read strictly. -/
def ofJson (j : Json) : Except String Chip := do
  let o ← readObject "$" (["schema", "device", "chip", "flops_per_s", "fit"] ++
    fieldTerms.map field) j
  let s ← readString "$.schema" (← Profiler.Codec.field "$" o "schema")
  unless s == schema do throw s!"$.schema: expected `{schema}`, found `{s}`"
  let device ← readString "$.device" (← Profiler.Codec.field "$" o "device")
  let name ← readString "$.chip" (← Profiler.Codec.field "$" o "chip")
  let peaks ← match ← Profiler.Codec.field "$" o "flops_per_s" with
    | .obj m => m.toList.mapM fun (k, v) => return (k, ← readFloat s!"$.flops_per_s.{k}" v)
    | v => throw s!"$.flops_per_s: expected an object, found {brief v}"
  let values ← fieldTerms.mapM fun t => do
    return (t, read t (← readFloat s!"$.{field t}" (← Profiler.Codec.field "$" o (field t))))
  let q ← readObject "$.fit" ["samples", "rms_error", "max_error", "unfitted"]
    (← Profiler.Codec.field "$" o "fit")
  let quality : Quality :=
    { samples := ← readNat "$.fit.samples" (← Profiler.Codec.field "$.fit" q "samples")
      rmsError := ← readFloat "$.fit.rms_error" (← Profiler.Codec.field "$.fit" q "rms_error")
      maxError := ← readFloat "$.fit.max_error" (← Profiler.Codec.field "$.fit" q "max_error")
      unfitted := ← (← readArray "$.fit.unfitted" (← Profiler.Codec.field "$.fit" q "unfitted"))
        |>.toList.mapIdxM fun i v =>
          readName s!"$.fit.unfitted[{i}]" "term" Term.all Term.name v }
  return { device, name, peaks, quality, seconds := fun t => (values.lookup t).getD 0 }

/-- Write the chip file at `path`. -/
def write (c : Chip) (path : System.FilePath) : IO Unit :=
  IO.FS.writeFile path (c.toJson.pretty ++ "\n")

/-- Read the chip file at `path`. -/
def load (path : System.FilePath) : IO Chip := do
  match Json.parse (← IO.FS.readFile path) >>= ofJson with
  | .ok c => pure c
  | .error e => throw <| IO.userError s!"{path}: {e}"

end Chip

end Cost
end TorchLean
