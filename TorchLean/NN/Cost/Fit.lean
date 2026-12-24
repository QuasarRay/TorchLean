/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Work

/-!
# Fitting a chip

`Cost.fit` finds a chip's constants from measured samples: each `Sample` is the work of one run
(`Work`, counted) and the seconds it took. The constants are the peak FLOP rate of every format
the samples compute in and the seconds per unit of every other term (`Term`), about a dozen in
all. The micro-benchmarks of `cost fit` give samples that each make one term dominate (a matrix
product per format, a copy, an empty kernel, a call that launches nothing, a host step), and
the fit takes them all at once.

For a fixed choice, per node, of whether its compute or its memory traffic is the longer, the
law is linear in the constants, so the fit alternates two steps until the choices stop changing:
the nonnegative least-squares constants for the choices, with every sample weighted by the
inverse of its measured time so that the relative errors are minimized; then each node's choice
at those constants. It starts from the constants of the law with the maximum replaced by a sum.
The least-squares step is Lawson and Hanson's active-set method on the normal equations, with each
column scaled to unit length. A term no sample counts has the constant zero and is listed as
unfitted.

`Quality` reports the fit against its own samples, with the law's maximum: the root mean square
and the largest relative error. `Sample.toJson` and `Sample.ofJson` keep the samples of a fit in a
file, so that the chip can be fitted again from them. Nothing about a fit is proved; `fit` is
numerical code tested on samples generated from known constants, which it recovers.
-/

@[expose] public section

namespace TorchLean
namespace Cost

/-- A measured run: its counted work and the seconds it took. -/
structure Sample where
  /-- The sample's name in reports. -/
  name : String
  /-- The counted work. -/
  work : Work
  /-- The measured seconds, positive. -/
  seconds : Float

namespace Sample

open Lean Profiler.Codec

/-- Counts as an object with one field per term, by name. -/
def countsJson (x : Terms Nat) : Json := Json.mkObj (Term.all.map fun t => (t.name, nat (x t)))

/-- The counts of an object with one field per term, read strictly. -/
def readCounts (path : String) (j : Json) : Except String (Terms Nat) := do
  let o ← readObject path (Term.all.map Term.name) j
  let values ← Term.all.mapM fun t => do
    return (t, ← readNat s!"{path}.{t.name}" (← field path o t.name))
  return fun t => (values.lookup t).getD 0

/-- A sample as JSON: its name, measured seconds, nodes and rest. -/
def toJson (s : Sample) : Json :=
  Json.mkObj [("name", .str s.name), ("seconds", Lean.toJson s.seconds),
    ("nodes", .arr (s.work.nodes.map fun n => Json.mkObj
      [("name", .str n.name), ("format", .str n.format), ("counts", countsJson n.counts)]).toArray),
    ("rest", countsJson s.work.rest)]

/-- The sample of `toJson`, read strictly. -/
def ofJson (path : String) (j : Json) : Except String Sample := do
  let o ← readObject path ["name", "seconds", "nodes", "rest"] j
  let seconds ← match ← field path o "seconds" with
    | .num n => pure n.toFloat
    | v => throw s!"{path}.seconds: expected a number, found {brief v}"
  let nodes ← (← readArray s!"{path}.nodes" (← field path o "nodes")).toList.mapIdxM fun i n => do
    let q := s!"{path}.nodes[{i}]"
    let m ← readObject q ["name", "format", "counts"] n
    return { name := ← readString s!"{q}.name" (← field q m "name")
             format := ← readString s!"{q}.format" (← field q m "format")
             counts := ← readCounts s!"{q}.counts" (← field q m "counts") }
  return { name := ← readString s!"{path}.name" (← field path o "name"), seconds
           work := { nodes, rest := ← readCounts s!"{path}.rest" (← field path o "rest") } }

end Sample

namespace Fit

/-- The format keys of the samples' nodes that do FLOPs, in order of first appearance. -/
def formats (samples : List Sample) : Array String :=
  samples.foldl (fun acc s => s.work.nodes.foldl (fun acc n =>
    if n.counts .flops == 0 || acc.contains n.format then acc else acc.push n.format) acc) #[]

/-- The column of a term other than FLOPs, after the formats' columns. -/
def column (formats : Array String) (t : Term) : Nat :=
  formats.size + Chip.fieldTerms.idxOf t

/-- The number of unknowns: one per format and one per other term. -/
def width (formats : Array String) : Nat := formats.size + Chip.fieldTerms.length

/-- The design row of a sample: per node its FLOPs in its format's column when `compute n` and
its bytes in the bytes column otherwise (both when `both`), and every overhead count in its
term's column. -/
def row (formats : Array String) (compute : Node → Bool) (both : Bool) (s : Sample) :
    Array Float := Id.run do
  let mut r := Array.replicate (width formats) 0.0
  for n in s.work.nodes do
    let f := (n.counts .flops).toFloat
    let b := (n.counts .bytes).toFloat
    let k := formats.idxOf n.format
    if (both || compute n) && k < formats.size then r := r.modify k (· + f)
    if both || !compute n then r := r.modify (column formats .bytes) (· + b)
  let x := s.work.counts
  for t in Term.overheads do
    r := r.modify (column formats t) (· + (x t).toFloat)
  return r

/-- The solution of the square system `a x = b` by Gaussian elimination with partial pivoting; an
unknown whose pivot is below `1e-13` (a column that depends on the others) is zero. -/
def solve (a : Array (Array Float)) (b : Array Float) : Array Float := Id.run do
  let n := b.size
  let mut a := a
  let mut b := b
  for k in [0:n] do
    let mut p := k
    for i in [k + 1:n] do
      if Float.abs (a[i]!)[k]! > Float.abs (a[p]!)[k]! then p := i
    if p != k then
      let (ak, ap) := (a[k]!, a[p]!)
      a := (a.set! k ap).set! p ak
      let (bk, bp) := (b[k]!, b[p]!)
      b := (b.set! k bp).set! p bk
    let pivot := (a[k]!)[k]!
    if Float.abs pivot < 1e-13 then continue
    for i in [k + 1:n] do
      let f := (a[i]!)[k]! / pivot
      a := a.set! i ((Array.range n).map fun j => (a[i]!)[j]! - f * (a[k]!)[j]!)
      b := b.set! i (b[i]! - f * b[k]!)
  let mut x := Array.replicate n 0.0
  for step in [0:n] do
    let k := n - 1 - step
    let pivot := (a[k]!)[k]!
    if Float.abs pivot < 1e-13 then continue
    let known := (List.range n).foldl
      (fun acc j => if j > k then acc + (a[k]!)[j]! * x[j]! else acc) 0.0
    x := x.set! k ((b[k]! - known) / pivot)
  return x

/-- Nonnegative least squares, `min ‖A z - y‖` over `z ≥ 0`, for the rows `A` and targets `y`, by
Lawson and Hanson's active-set method on the normal equations with the columns scaled to unit
length. A column of zeros gets zero. -/
def nnls (rows : Array (Array Float)) (targets : Array Float) (m : Nat) : Array Float := Id.run do
  let norms := (Array.range m).map fun j =>
    Float.sqrt (rows.foldl (fun acc r => acc + r[j]! * r[j]!) 0.0)
  let scaled := rows.map fun r => (Array.range m).map fun j =>
    if norms[j]! == 0.0 then 0.0 else r[j]! / norms[j]!
  let gram := (Array.range m).map fun i => (Array.range m).map fun j =>
    scaled.foldl (fun acc r => acc + r[i]! * r[j]!) 0.0
  let rhs := (Array.range m).map fun i =>
    (scaled.zip targets).foldl (fun acc (r, y) => acc + r[i]! * y) 0.0
  let gradient (z : Array Float) : Array Float := (Array.range m).map fun i =>
    rhs[i]! - (List.range m).foldl (fun acc k => acc + (gram[i]!)[k]! * z[k]!) 0.0
  -- The least-squares solution with the unknowns outside `passive` held at zero.
  let restricted (passive : List Nat) : Array Float := Id.run do
    let ps := passive.toArray
    let sub := ps.map fun i => ps.map fun j => (gram[i]!)[j]!
    let x := solve sub (ps.map (rhs[·]!))
    let mut z := Array.replicate m 0.0
    for (i, k) in ps.zipIdx do z := z.set! i x[k]!
    return z
  let columns := (List.range m).filter (norms[·]! > 0.0)
  let mut passive : List Nat := []
  let mut z := Array.replicate m 0.0
  for _ in [0:4 * m + 4] do
    let w := gradient z
    let candidates := columns.filter fun j => !passive.contains j && w[j]! > 1e-12
    let some t := candidates.foldl (fun best j => match best with
      | some b => if w[j]! > w[b]! then some j else some b
      | none => some j) none
      | break
    passive := passive ++ [t]
    for _ in [0:4 * m + 4] do
      let s := restricted passive
      if passive.all (s[·]! > 0.0) then
        z := s
        break
      let alpha := passive.foldl (fun acc j =>
        if s[j]! ≤ 0.0 then min acc (z[j]! / (z[j]! - s[j]!)) else acc) 1.0
      z := (Array.range m).map fun j => z[j]! + alpha * (s[j]! - z[j]!)
      passive := passive.filter (z[·]! > 1e-15)
  return (Array.range m).map fun j => if norms[j]! == 0.0 then 0.0 else z[j]! / norms[j]!

/-- The chip of the unknowns `z`. -/
def chipOf (device name : String) (formats : Array String) (z : Array Float) : Chip where
  device := device
  name := name
  peaks := formats.toList.zipIdx.map fun (k, i) => (k, if z[i]! == 0.0 then 0.0 else 1 / z[i]!)
  seconds := fun t => if t == .flops then 0 else z[column formats t]!

/-- The relative error of a prediction. -/
def relative (predicted measured : Float) : Float := (predicted - measured) / measured

/-- Whether node `n`'s compute is at least its memory traffic at chip `c`. -/
def computeBound (c : Chip) (n : Node) : Bool :=
  match c.theta n.format (n.counts .flops) with
  | .ok θ => (n.counts .flops).toFloat * θ .flops ≥ (n.counts .bytes).toFloat * θ .bytes
  | .error _ => false

end Fit

open Fit in
/-- **Fit a chip** named `name` on device `device` to `samples`: the constants that minimize the
relative errors of the law (module docstring), with the fit's quality on its own samples. Fails
when there is no sample or a sample's time is not positive. -/
def fit (device name : String) (samples : List Sample) : Except String Chip := do
  if samples.isEmpty then throw "cost fit: no samples"
  if let some s := samples.find? (·.seconds ≤ 0) then
    throw s!"cost fit: the sample `{s.name}` took {s.seconds} s"
  let formats := Fit.formats samples
  let m := width formats
  -- Each row and target divided by the measured time: least squares on the relative errors.
  let solveFor (compute : Node → Bool) (both : Bool) : Chip :=
    let rows := samples.toArray.map fun s => (row formats compute both s).map (· / s.seconds)
    chipOf device name formats (nnls rows (rows.map fun _ => 1.0) m)
  let choices (c : Chip) : Array (Array Bool) :=
    samples.toArray.map fun s => s.work.nodes.toArray.map (computeBound c)
  let mut chip := solveFor (fun _ => true) true
  for _ in [0:20] do
    let before := choices chip
    let next := solveFor (computeBound chip) false
    chip := next
    if choices next == before then break
  let errors := samples.map fun s => match s.work.predict chip with
    | .ok p => relative p s.seconds
    | .error _ => 0
  let unfitted := Term.all.filter fun t => t != .flops &&
    samples.all fun s => s.work.counts t == 0
  return { chip with quality :=
    { samples := samples.length, unfitted
      rmsError := Float.sqrt ((errors.map fun e => e * e).sum / errors.length.toFloat)
      maxError := errors.foldl (fun acc e => max acc (Float.abs e)) 0 } }

end Cost
end TorchLean
