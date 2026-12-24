/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Pointwise
public import TorchLean.NN.IR.Artifact
public import TorchLean.Tensor.Op.Columns

/-!
# The op table of the Python captures

`TorchLean.IR.opTable dtypes` is the JSON of the facts that the Python captures read from Lean. It
holds the format name, the wire version, the version of the flow format (`Flow.formatVersion`), the
JSON of each element type of `dtypes` and the codes that the codec writes for division rounding,
GELU approximation, reductions, pools, scatters, square root policies, bitcast sides and cast
sources. It also holds the typed forms of the pointwise operators (`Pointwise.entries`,
`Pointwise.Entry.form?`) between the element types of `dtypes`, their steps encoded at the shape
`[]` and written as templates (`Pointwise.Template`): each field `.shape []` of a step's record is
the variable `{"operand_shape": null}`, the shape of the operands, and every other field is the
record's. Python sets the variable to the shape of the node it lowers and leaves the literal fields,
and `Pointwise.Entry.form?_records` (`TorchLean.NN.IR.Table.Templates`) proves that this gives the
records of the form at that shape, at every shape of every rank, empty extents included.
The table also holds the kinds, names and accuracy of every constructor (`Op.Columns.rows`): under
`kinds` every op kind, and under `columns`, by tag, the op kinds and spec names the constructor may
take, the names of its ports, its stages with what each is, the names of its attributes and axes,
and its accuracy entry (`Op.ulpsEntry`): the function's range, order and exact points, each
backend's bound at each precision with its source and what it is counted from, and the default
`ulps` at each precision.
`opTableOfNames` reads the element types from their names (`DType.ofName`) and returns the table.
The tool `verify ir --op-table` and the Python binding `op_table` call it on names given at run
time. Compiled code never applies `opTable` to a literal list, since Lean computes such a closed
term when the module is initialized.

`IR.opSchema` is the JSON of the op schema (`Op.schema`): for every tag the fields of its record in
order, each with its binder, the word of its kind, its default and whether it is optional, and the
propositions, equations and ports of the constructor as Lean prints them. The word of a kind is the
key of every field of that kind (`Json.ofOpField_kind`). `torchlean_check --op-schema` writes it,
and the Python package's operator records are generated from it.
-/

@[expose] public section

open Lean

namespace TorchLean.IR

/-- The element type named `name`: one that the JSON reader (`DType.ofJson`) reads from the
string, such as `float32` or `bool`, or for `int<w>` and `uint<w>` the integer type of width `w`.
It is rejected unless it is valid and `DType.describe` gives `name` back. -/
def DType.ofName (name : String) : Except String DType := do
  let word (signed : Bool) (digits : List Char) : Except String DType :=
    match (String.ofList digits).toNat? with
    | some width => pure (.integer signed (some width))
    | none => throw s!"IR element type: no element type is named {name}"
  let d ← (match DType.ofJson (.str name), name.toList with
    | .ok d, _ => pure d
    | .error _, 'u' :: 'i' :: 'n' :: 't' :: digits => word false digits
    | .error _, 'i' :: 'n' :: 't' :: digits => word true digits
    | .error message, _ => throw message)
  if d.describe = name ∧ d.isValid then pure d
  else throw s!"IR element type: no element type is named {name}"

/-- An element type read from a name is valid and describes as that name. -/
theorem DType.ofName_ok {name : String} {d : DType} (h : DType.ofName name = .ok d) :
    d.describe = name ∧ d.isValid = true := by
  unfold DType.ofName at h
  obtain ⟨d', -, h⟩ := Except.bind_eq_ok_iff.1 h
  split at h
  · next hd =>
      cases h
      exact hd
  · cases h

end TorchLean.IR

namespace TorchLean.IR.Pointwise

/-- A field of a step's template in the op table: the operands' shape, which a capture sets to the
shape of the node it lowers, or a field of the record. -/
inductive Template.Field where
  /-- The shape of the pointwise operator's operands and result. -/
  | operandShape
  /-- A field that does not depend on the shape. -/
  | literal (field : Op.Wire.Field)
  deriving DecidableEq, Repr

/-- The record of a step of a form with the shape of the operands left as a variable. -/
structure Template where
  /-- The format version. -/
  version : Nat
  /-- The constructor's name. -/
  tag : String
  /-- The fields, in binder order. -/
  fields : List Template.Field
  deriving DecidableEq, Repr

namespace Template

/-- The template of the record `w` of a step at the shape `[]`: each field `.shape []` is the shape
of the operands. -/
def ofRecord (w : Op.Wire) : Template :=
  ⟨w.version, w.tag, w.fields.map fun f => if f = .shape [] then .operandShape else .literal f⟩

/-- The record of the template `t` at the operand shape `s`. -/
def instantiate (s : Shape) (t : Template) : Op.Wire :=
  ⟨t.version, t.tag, t.fields.map fun
    | .operandShape => .shape s
    | .literal f => f⟩

/-- The JSON of the template `t`: the object `Json.ofOpRecord` writes for a record, with the shape
of the operands written `{"operand_shape": null}`. -/
def toJson (t : Template) : Json :=
  Json.mkObj [("version", Lean.toJson t.version), ("tag", Lean.toJson t.tag),
    ("fields", Json.arr (t.fields.map fun
      | .operandShape => Json.mkObj [("operand_shape", Json.null)]
      | .literal f => Json.ofOpField f).toArray)]

end Template

end TorchLean.IR.Pointwise

namespace TorchLean.IR

/-- The op table at the element types `dtypes`, each named by `DType.describe`, with the versions
of the codec records, of control-flow artifacts and of the capture documents the checker reads
(`documentVersion`), the forms of the pointwise operators at the shape `[]`
(`Pointwise.Entry.form?`), their steps written as templates (`Pointwise.Template.toJson`), the op
kinds and the columns of every constructor (`Op.Columns.rows`). -/
def opTable (dtypes : List DType) : Json :=
  Json.mkObj [("format", Json.str formatName),
    ("version", Lean.toJson Op.Wire.formatVersion),
    ("flow_version", Lean.toJson Flow.formatVersion),
    ("document_version", Lean.toJson documentVersion),
    ("dtypes", Json.mkObj (dtypes.map fun d => (d.describe, d.toJson))),
    ("codes", codes),
    ("pointwise", Json.mkObj (names.map fun name => (name, Json.arr
      ((Pointwise.entries.filter (·.name == name)).map (entry dtypes)).toArray))),
    ("kinds", Lean.toJson (Op.Kind.all.map Op.Kind.word)),
    ("columns", Json.mkObj (Op.Columns.rows.map fun r => (r.tag, row r)))]
where
  /-- The JSON of a bound's source: its status, and the theorems or the title and link. -/
  source : Op.Ulps.Source → List (String × Json)
    | s@(.proved theorems) => [("status", Json.str s.status),
        ("theorems", Lean.toJson (theorems.map toString))]
    | s@(.documented title link) | s@(.measured title link) =>
      [("status", Json.str s.status), ("title", Json.str title), ("link", Json.str link)]
  /-- The JSON of an end of a range: `null` where it is unbounded, else the rational, followed by
  `*pi` for a multiple of `π`. -/
  rangeEnd : Op.Ulps.End → Json
    | .unbounded => Json.null
    | .rat q => Json.str (toString q)
    | .pi q => Json.str s!"{q}*pi"
  /-- The JSON of an accuracy entry: the function, whether a checker can compare runs with the
  correctly rounded value and with which function, the range, the order and the exact points, the
  default at each precision, and the bounds. -/
  ulps (u : Op.Ulps) : Json :=
    Json.mkObj [("function", Json.str u.function), ("checkable", Json.bool u.checkable),
      ("reference", match u.reference? with
        | some n => Json.str (toString n)
        | none => Json.null),
      ("range", Json.arr #[rangeEnd u.range.1, rangeEnd u.range.2]),
      ("monotone", Json.str u.monotone.word),
      ("points", Json.arr (u.points.map fun p => Json.mkObj
        [("input", Json.str p.input.word), ("output", Json.str p.output.word)]).toArray),
      ("default", Json.mkObj ([Op.Ulps.Precision.binary32, .binary64, .ieee].map fun p =>
        (p.word, match u.default? p with
          | some w => Lean.toJson w
          | none => Json.null))),
      ("bounds", Json.arr (u.bounds.map fun b => Json.mkObj ([
        ("backend", Json.str b.backend.word), ("precision", Json.str b.precision.word),
        ("words", Lean.toJson b.words), ("against", Json.str b.against.word)] ++
          source b.source)).toArray)]
  /-- The JSON of a constructor's columns. -/
  row (r : Op.Columns.Row) : Json :=
    Json.mkObj [("kinds", Lean.toJson r.kindWords), ("names", Lean.toJson r.names),
      ("inputs", Lean.toJson r.inputs), ("outputs", Lean.toJson r.outputs),
      ("stages", Json.arr (r.stages.map fun st => Json.mkObj
        [("name", Json.str st.name), ("doc", Json.str st.doc)]).toArray),
      ("attributes", Lean.toJson r.attributes), ("axes", Lean.toJson r.axes),
      ("ulps", match Op.Ulps.find? r.tag with
        | some u => ulps u
        | none => Json.null)]
  /-- The codes that the codec (`TorchLean.Op.Wire`) writes for division rounding modes, GELU
  approximations, reductions, pools (`avg` the average counting padding, `avg_exclude_pad` the one
  that does not), scatter reductions, square root policies, the bounds and tie rules of a clamp,
  the sides of a bitcast and the Boolean and index sources of a cast: each a natural, or the field
  the codec writes where that is not a natural (`code`). The cast code of an index below `bound` is
  `index` plus `bound` (`Op.Wire.castSourceField_index`). -/
  codes : Json :=
    Json.mkObj [
      ("div", Json.mkObj [
        ("none", Lean.toJson (Op.Wire.divRoundingCode DivRounding.none)),
        ("trunc", Lean.toJson (Op.Wire.divRoundingCode DivRounding.trunc)),
        ("floor", Lean.toJson (Op.Wire.divRoundingCode DivRounding.floor))]),
      ("gelu", Json.mkObj [
        ("none", Lean.toJson
          (Op.Wire.geluApproximationCode GELUApproximation.none)),
        ("tanh", Lean.toJson
          (Op.Wire.geluApproximationCode GELUApproximation.tanh))]),
      ("reduce", Json.mkObj [
        ("sum", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.sum)),
        ("prod", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.prod)),
        ("max", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.max)),
        ("min", Lean.toJson (Op.Wire.reduceOpCode Tensor.ReduceOp.min))]),
      ("pool", Json.mkObj [
        ("max", Lean.toJson (Op.Wire.poolOpCode Tensor.PoolOp.max)),
        ("avg", Lean.toJson (Op.Wire.poolOpCode (Tensor.PoolOp.avg true))),
        ("avg_exclude_pad", Lean.toJson (Op.Wire.poolOpCode (Tensor.PoolOp.avg false)))]),
      ("clamp", Json.mkObj [
        ("below", Lean.toJson (Op.Wire.clampBoundsCode .below)),
        ("above", Lean.toJson (Op.Wire.clampBoundsCode .above)),
        ("both", Lean.toJson (Op.Wire.clampBoundsCode .both))]),
      ("clamp_ties", Json.mkObj [
        ("interior", code (Op.Wire.clampTiesField .interior)),
        ("closed", code (Op.Wire.clampTiesField .closed)),
        ("split", code (Op.Wire.clampTiesField .split))]),
      ("scatter", Json.mkObj [
        ("replace", Lean.toJson
          (Op.Wire.scatterOpCode Tensor.ScatterOp.replace)),
        ("sum", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .sum))),
        ("prod", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .prod))),
        ("max", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .max))),
        ("min", Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .min))),
        ("sum_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .sum false))),
        ("prod_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .prod false))),
        ("max_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .max false))),
        ("min_exclude_self",
          Lean.toJson (Op.Wire.scatterOpCode (Tensor.ScatterOp.reduce .min false)))]),
      ("sqrt", Json.mkObj [
        ("unclamped", Lean.toJson (Op.Wire.sqrtPolicyCode Tensor.SqrtPolicy.unclamped)),
        ("clampNegative", Lean.toJson
          (Op.Wire.sqrtPolicyCode Tensor.SqrtPolicy.clampNegative))]),
      ("word", Json.mkObj [
        ("scalar", Lean.toJson (Op.Wire.bitcastSideCode Op.BitcastSide.scalar)),
        ("unsigned", Lean.toJson (Op.Wire.bitcastSideCode (Op.BitcastSide.integer false))),
        ("signed", Lean.toJson (Op.Wire.bitcastSideCode (Op.BitcastSide.integer true)))]),
      ("cast", Json.mkObj [
        ("bool", code (Op.Wire.castSourceField Op.CastSource.bool)),
        ("index", code (Op.Wire.castSourceField (Op.CastSource.index 0)))])]
  /-- A field of a record as the table lists it: a natural as itself, another field as
  `Json.ofOpField` writes it. -/
  code : Op.Wire.Field → Json
    | .nat value => Lean.toJson value
    | field => Json.ofOpField field
  /-- The JSON of an argument of a step: `["operand", k]`, `["zero"]` or `["node", j]`. -/
  arg : Pointwise.Arg → Json
    | .operand k => Json.arr #[Json.str "operand", Lean.toJson k]
    | .zero => Json.arr #[Json.str "zero"]
    | .node j => Json.arr #[Json.str "node", Lean.toJson j]
  /-- The JSON of a form: the element type its steps run at, whether a step reads the zero tensor,
  and the template of each step's wire record (`Pointwise.Template.ofRecord`) with its arguments. -/
  form (f : Pointwise.Fragment) (e : DType) : Json :=
    Json.mkObj [("at", Json.str e.describe),
        ("zero", Json.bool (Pointwise.Fragment.isZeroOperandUsed f)),
      ("steps", Json.arr (f.map fun (o, args) => Json.mkObj [
        ("record", (Pointwise.Template.ofRecord (Op.encode o)).toJson),
        ("args", Json.arr (args.map arg).toArray)]).toArray)]
  /-- The JSON of the entry `op`: its keyword or null, its arity and its forms by operand type and
  result type, without the pairs that have no form. -/
  entry (dtypes : List DType) (op : Pointwise.Entry) : Json :=
    Json.mkObj [
      ("keyword", match op.keyword with
        | some (key, value) => Json.arr #[Json.str key, Json.str value]
        | none => Json.null),
      ("arity", Lean.toJson op.arity),
      ("forms", Json.mkObj <| dtypes.filterMap fun operand =>
        let results := dtypes.filterMap fun d =>
          (op.form? operand d []).map fun (f, e) => (d.describe, form f e)
        if results.isEmpty then none else some (operand.describe, Json.mkObj results))]
  /-- The names of the pointwise operators, each once, in the order of `Pointwise.entries`. -/
  names : List String :=
    Pointwise.entries.foldl
      (fun acc op => if acc.contains op.name then acc else acc ++ [op.name]) []

/-- The op table at the element types named `names` (`DType.ofName`). It is rejected when `names` is
empty, as `verify ir --op-table` rejects it. -/
def opTableOfNames (names : List String) : Except String Json :=
  if names.isEmpty then
    .error "op table: give at least one element type name"
  else do
    let dtypes ← names.mapM DType.ofName
    pure (opTable dtypes)

/-- A table that `opTableOfNames` returns is `opTable` at the element types read from the names. -/
theorem opTableOfNames_ok {names : List String} {json : Json}
    (h : opTableOfNames names = .ok json) :
    ∃ dtypes, names.mapM DType.ofName = .ok dtypes ∧ json = opTable dtypes := by
  unfold opTableOfNames at h
  split at h
  · cases h
  obtain ⟨dtypes, hd, h⟩ := Except.bind_eq_ok_iff.1 h
  cases h
  exact ⟨dtypes, hd, rfl⟩

end TorchLean.IR

namespace TorchLean.Op.Wire

/-- The word of a field kind, its constructor's name: the name of the constructor of `Field` that
it uses, and the key of a field's JSON (`Json.ofOpField_kind`). -/
def Field.Kind.word (k : Field.Kind) : String := (ctor_name% Field.Kind) k

end TorchLean.Op.Wire

namespace TorchLean.Json

/-- The JSON of every field is an object whose one key is the word of the field's kind
(`Op.Wire.Field.Kind.word`). So a producer that writes, for a binder, a field of the kind the op
schema lists writes the key that `opField` reads. -/
theorem ofOpField_kind (f : Op.Wire.Field) :
    ∃ value, ofOpField f = Json.mkObj [(f.kind.word, value)] := by
  cases f with
  | element e => obtain (_ | _) | _ := e <;> exact ⟨_, rfl⟩
  | _ => exact ⟨_, rfl⟩

end TorchLean.Json

namespace TorchLean.Op.Schema

/-- The JSON of a field of an op schema entry: its `binder`, its `kind` by its word (the key of the
field's JSON, `Json.ofOpField_kind`), null where the value decides the kind, its `default` as
`Json.ofOpField` writes it, null where the binder has none, and whether it is `optional`. -/
def Field.toJson (f : Op.Schema.Field) : Json :=
  Json.mkObj [("binder", Json.str f.binder),
    ("kind", match f.kind with
      | some k => Json.str k.word
      | none => Json.null),
    ("default", match f.default with
      | some d => Json.ofOpField d
      | none => Json.null),
    ("optional", Json.bool f.optional)]

/-- The JSON of an op schema entry: its `tag`, its `fields` in record order (`Field.toJson`), and
the propositions it `decides`, the equations it `solves` and its `inputs` and `outputs`, each as
Lean prints it. -/
def toJson (s : Op.Schema) : Json :=
  Json.mkObj [("tag", Json.str s.tag), ("fields", Json.arr (s.fields.map Field.toJson).toArray),
    ("decides", Lean.toJson s.decides), ("solves", Lean.toJson s.solves),
    ("inputs", Json.str s.inputs), ("outputs", Json.str s.outputs)]

end TorchLean.Op.Schema

namespace TorchLean.IR

/-- The op schema document of the entries `schema` (`Op.schema` for the registered operators):
the format name, the wire version and the JSON of each entry (`Op.Schema.toJson`), in order.
`torchlean_check --op-schema` writes it, and `scripts/checks/op_schema.py` generates the Python
package's operator records (`languages/python/torchlean/_ops.py`) from it. -/
def opSchema (schema : List Op.Schema) : Json :=
  Json.mkObj [("format", Json.str formatName), ("version", Lean.toJson Op.Wire.formatVersion),
    ("ops", Json.arr (schema.map Op.Schema.toJson).toArray)]

end TorchLean.IR
