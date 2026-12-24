/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Trace

/-!
# Predicted against measured

`Cost.compare chip steps measured?` predicts every step of a profiled run (`Cost.steps`) at a
chip and sets the prediction beside what was measured: the median predicted step, the median
step as profiled, and, when given, the step measured without the profiler (`measured?`, the
benchmark's own timing), with the relative error against the unprofiled step when there is one
and against the profiled step otherwise. A profiled step pays for its spans, so it is longer
than the unprofiled one; its counts are the same. `Summary.text` prints the comparison, the parts
of the predicted step (`parts`: compute or memory, whichever the law takes for each node, then
each overhead) and the nodes that take the most predicted time.

`parts_sum`: the parts of a node add up to its predicted time, for any constants and counts over
an ordered semiring.
-/

@[expose] public section

namespace TorchLean
namespace Cost

section Parts

variable {α : Type} [Add α] [Mul α] [Zero α] [Max α] [LE α] [DecidableRel (α := α) (· ≤ ·)]

/-- **The parts of a node's predicted time**: its compute when that is at least its memory
traffic, else its memory traffic, then each overhead, by name. -/
def parts (θ x : Terms α) : List (String × α) :=
  let c := x .flops * θ .flops
  let m := x .bytes * θ .bytes
  [("compute", if m ≤ c then c else 0), ("memory", if m ≤ c then 0 else m)] ++
    Term.overheads.map fun t => (t.name, x t * θ t)

end Parts

/-- The parts of a node add up to its predicted time. -/
theorem parts_sum {α : Type} [Semiring α] [LinearOrder α] (θ x : Terms α) :
    ((parts θ x).map (·.2)).sum = time θ x := by
  simp only [parts, time, List.map_append, List.map_cons, List.map_nil, List.sum_append,
    List.sum_cons, List.sum_nil, add_zero, List.map_map, Function.comp_def]
  congr 1
  split
  · rw [add_zero, max_eq_left ‹_›]
  · rw [zero_add, max_eq_right (le_of_lt (not_le.mp ‹_›))]

/-- The median of times, `0` for none. -/
def median (xs : Array Float) : Float :=
  let s := xs.qsort (· < ·)
  s.getD (s.size / 2) 0

/-- A profiled run predicted at a chip. -/
structure Summary where
  /-- The chip. -/
  chip : Chip
  /-- The steps. -/
  steps : Nat
  /-- The median predicted seconds of a step. -/
  predicted : Float
  /-- The median host seconds of a step, profiled. -/
  profiled : Float
  /-- The seconds of a step measured without the profiler, when given. -/
  measured? : Option Float
  /-- The parts of the predicted time of a step, averaged over the steps. -/
  parts : List (String × Float)
  /-- Per node name and format: calls per step and predicted seconds per step, most first. -/
  nodes : List (String × String × Float × Float)

namespace Summary

/-- The relative error of the prediction: against the unprofiled step when it was measured,
against the profiled one otherwise. -/
def error (s : Summary) : Float :=
  let m := s.measured?.getD s.profiled
  if m == 0 then 0 else (s.predicted - m) / m

/-- Seconds in the largest unit that keeps them at least 1 (`Profiler.formatNs`). -/
def duration (x : Float) : String :=
  Profiler.formatNs (x * 1e9).round.toUInt64.toNat

/-- A relative error in percent with two decimals and its sign. -/
def percent (x : Float) : String :=
  s!"{if x < 0 then "-" else "+"}{Profiler.decimals (Float.abs x * 1e4).round.toUInt64.toNat 100}%"

/-- The comparison as text, with the `limit` nodes of most predicted time. -/
def text (s : Summary) (limit : Nat := 12) : String :=
  let against := match s.measured? with
    | some m => s!", measured {duration m} unprofiled"
    | none => ""
  let head := s!"cost: {s.steps} steps at chip `{s.chip.name}` ({s.chip.device}): predicted \
    {duration s.predicted} per step (median), profiled {duration s.profiled}{against}, error \
    {percent s.error}"
  let parts := ", ".intercalate
    ((s.parts.filter (·.2 > 0)).map fun (n, x) => s!"{n} {duration x}")
  let rows := (s.nodes.take limit).map fun (name, fmt, calls, x) =>
    s!"  {name} ({fmt}): {Profiler.decimals (calls * 100).round.toUInt64.toNat 100} per step, \
      {duration x}"
  "\n".intercalate ([head, s!"parts of a step: {parts}", "nodes by predicted time per step:"] ++
    rows)

end Summary

/-- **Predict the steps of a profiled run at chip `c`** and set them beside the profiled and, when
given, the unprofiled measured step (`measured?`, seconds). -/
def compare (c : Chip) (steps : List Step) (measured? : Option Float := none) :
    Except String Summary := do
  if steps.isEmpty then throw "cost: the run has no step spans"
  let predicted ← steps.mapM fun st => st.work.predict c
  let n := steps.length.toFloat
  let mut parts : List (String × Float) := []
  let mut nodes : Std.HashMap (String × String) (Float × Float) := {}
  for st in steps do
    for node in st.work.nodes ++ [{ format := "", counts := st.work.rest }] do
      let θ ← c.theta node.format (node.counts .flops)
      let x := node.counts.toFloat
      for (name, v) in Cost.parts θ x do
        parts := match parts.lookup name with
          | some _ => parts.map fun (k, w) => if k == name then (k, w + v / n) else (k, w)
          | none => parts ++ [(name, v / n)]
      unless node.name.isEmpty do
        let (calls, t) := nodes.getD (node.name, node.format) (0, 0)
        nodes := nodes.insert (node.name, node.format) (calls + 1 / n, t + time θ x / n)
  let rows := nodes.toList.map (fun ((name, fmt), (calls, t)) => (name, fmt, calls, t))
  return { chip := c, steps := steps.length, predicted := median predicted.toArray
           profiled := median (steps.toArray.map fun st => st.hostNs.toFloat / 1e9), measured?
           parts
           nodes := rows.toArray.qsort (fun a b => a.2.2.2 > b.2.2.2) |>.toList }

end Cost
end TorchLean
