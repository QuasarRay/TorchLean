/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.IR.Schema
public import TorchLean.NN.IR.Table
public import TorchLean.Verify.Capture
public meta import TorchLean.Tensor.Op.Columns
import TorchLean.Verify.Roundoff.Elementary
import TorchLean.Verify.Roundoff.InverseTrigonometric
import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise
import TorchLean.Verify.Roundoff.Analysis.Rules.Native
import FloatLib.Floats.Formats.BinaryInterchange.Configured.CorrectlyRounded

/-!
# The columns of the op table

`failures` checks the columns on an operator of every constructor (`samples`, decoded from
`TorchLeanTest.IR.Schema.records`), on `Op.Columns.rows`, on the accuracy column and on the op
table JSON, and `run` runs it when the suite runs:

* one row per constructor in declaration order, each with kinds of `Op.Kind.all`, and no two
  constructors share a spec name;
* every operator's kind, spec name, port, stage, attribute and axis names are among its row's, with
  one name per port, and an operator named like a kind is of that kind;
* the stages an attribute chooses (flash's under the online schedule) and the names that depend on
  attributes (`sum`, `amax`, `conv2d`);
* every accuracy entry belongs to a `function` constructor, every bound has a source, the default
  counts only bounds from the correctly rounded value, and the capture checker's XLA windows are
  the column's.

Below it, the theorems and references the accuracy column names exist, and the override check
refuses an override of no constructor.
-/

@[expose] public section

namespace TorchLeanTest.OpTable.Columns

open TorchLean Lean

/-- An operator of every constructor, decoded from its version 21 record. -/
def samples : List (Σ ins outs, Op ins outs) :=
  TorchLeanTest.IR.Schema.records.filterMap Op.decode

/-- Whether `name` is `pattern`, or an instance of it where `pattern` holds the hole `{r}` (a rank)
or `{i}` (a position) that a run of digits fills. -/
def instanceOf (pattern name : String) : Bool :=
  pattern == name || ["{r}", "{i}"].any fun hole =>
    match pattern.splitOn hole with
    | [pre, post] =>
      name.startsWith pre && name.endsWith post && name.length > pre.length + post.length &&
        ((name.toList.drop pre.length).take (name.length - pre.length - post.length)).all
          Char.isDigit
    | _ => false

/-- Whether every name of `names` is one of `possible` or an instance of one. -/
def within (names possible : List String) : Bool :=
  names.all fun n => possible.any (instanceOf · n)

/-- Whether an operator fits its constructor's row. -/
def fits (o : Σ ins outs, Op ins outs) : Bool :=
  match Op.Columns.rows.find? (·.tag == o.2.2.tag) with
  | some r =>
    r.kindWords.contains o.2.2.kind.word && within [o.2.2.specName] r.names &&
      within o.2.2.inputNames r.inputs && within o.2.2.outputNames r.outputs &&
      within (o.2.2.stages.map (·.name)) (r.stages.map (·.name)) &&
      o.2.2.attributes.map (·.name) == r.attributes && within (o.2.2.axes.map (·.name)) r.axes &&
      o.2.2.inputNames.length == o.1.length && o.2.2.outputNames.length == o.2.1.length &&
      Op.Kind.all.all fun k => o.2.2.specName != k.word || o.2.2.kind == k
  | none => false

/-- The stage names of masked attention under `schedule`. -/
def attentionStages (schedule : Softmax.Schedule) : List String :=
  (Op.scaledDotProductAttention (batch := [2]) (rows := 4) (keys := 6) (depth := 8) (width := 8)
    .masked schedule).stages.map (·.name)

/-- The names of the checks that fail. -/
def failures : List String :=
  let rows := Op.Columns.rows
  let entries := Op.Ulps.table
  let flash := ["row_max", "probs", "row_sum", "out_acc", "lse"]
  let kinds := Op.Kind.all.map (·.word)
  [("rows", rows.map (·.tag) == Op.schema.map (·.tag) &&
      rows.all fun r => !r.kindWords.isEmpty && r.kindWords.all kinds.contains),
    ("unique names", (rows.flatMap (·.names)).Nodup),
    ("operators", samples.length == TorchLeanTest.IR.Schema.records.length && samples.all fits),
    ("flash stages", flash.all (attentionStages (.online ⟨2⟩)).contains &&
      !flash.any (attentionStages .twoPass).contains),
    ("attribute names", samples.any (fun o => o.2.2.tag == "conv" && o.2.2.specName == "conv2d") &&
      (samples.filter (·.2.2.tag == "reduce")).all fun o =>
        ["sum", "prod", "amax", "amin"].contains o.2.2.specName),
    ("accuracy entries", (entries.map (·.1)).Nodup && entries.all fun (tag, u) =>
      (rows.find? (·.tag == tag)).any (·.kindWords == [Op.Kind.function.word]) &&
        !u.bounds.isEmpty && u.bounds.all fun b => match b.source with
          | .proved theorems => !theorems.isEmpty
          | .documented title link | .measured title link =>
            !title.isEmpty && link.startsWith "https://"),
    ("defaults", ((Op.Ulps.find? "rsqrt").bind (·.default? .binary32)) == some 2 &&
      ((Op.Ulps.find? "exp").bind (·.default? .ieee)) == some 0),
    ("XLA windows",
      [IR.DType.binary .binary16, .binary .bfloat16, .binary .binary32,
          .binary .binary64].all fun d =>
      [XLA.Behavior.reciprocalSquareRoot, .power, .subnormal].all fun b =>
        XLA.Behavior.window b d == if d != .binary .binary32 && d != .binary .binary64 then none
          else if b == .reciprocalSquareRoot then some 2 else if b == .power then some 1 else none),
    ("JSON", match IR.opTable [.binary .binary32] with
      | .obj fields => (fields.get? "columns").any (fun
          | .obj rows => rows.size == Op.schema.length
          | _ => false) &&
        (fields.get? "kinds").any (· == Lean.toJson (Op.Kind.all.map Op.Kind.word))
      | _ => false)].filterMap fun (name, ok) => if ok then none else some name

-- The theorems of every proved bound and the reference of every checkable entry exist.
open Lean Elab Command in
run_cmd do
  for (tag, u) in Op.Ulps.table do
    for n in u.reference?.toList ++ u.bounds.flatMap fun b => match b.source with
        | .proved theorems => theorems
        | _ => [] do
      unless (← getEnv).contains n do throwError "op columns: {tag} names {n}, which does not exist"

/-- error: op columns: an override names sofmax, which is no constructor of Op -/
#guard_msgs in
run_meta Op.Columns.checkOverrides (← getConstInfoInduct ``Op).ctors [{ ctor := "sofmax" }]

/--
info: 'TorchLean.Op.inputNames_length' depends on axioms: [propext, Classical.choice,
  Quot.sound]
-/
#guard_msgs (whitespace := lax) in #print axioms Op.inputNames_length

/-- The suite's check: every check of `failures` passes. -/
def run : IO Unit := do
  unless failures.isEmpty do
    throw (IO.userError s!"op columns: these checks fail: {failures}")
  let bounds := Op.Ulps.table.foldl (fun n (_, u) => n + u.bounds.length) 0
  IO.println s!"op columns: {Op.Columns.rows.length} constructors, {Op.Kind.all.length} kinds, \
    {Op.Ulps.table.length} accuracy entries with {bounds} bounds, each with its source"

end TorchLeanTest.OpTable.Columns
