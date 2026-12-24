/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
public import TorchLean.NN.IR.Flow
public import TorchLean.NN.IR.Names
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.NN.IR.Tensors
import all Lean.Data.Json.Basic
import all Lean.Data.Json.FromToJson.Basic
import Std.Data.TreeMap.Raw.Lemmas
import TorchLean.Tensor.Rep.Traversal.Sequence

/-!
# Operator graph artifacts (`torchlean.ir`)

An artifact is the serialized form of a typed program (`IR.Program`): its steps and the data of
its constants, written as one JSON object. In Lean an `Artifact` is a graph of `Artifact.Step`s,
each a typed step (`Program.Typed`, a step with its scalar type) together with, at a constant step,
the entries of the constant's tensor. `Artifact.program` drops the constant data and returns the
typed program.

## The JSON format

An artifact without control flow is an object

```json
{"format": "torchlean.ir", "nodes": [...], "scalars": [...], "constants": [...],
 "outputs": [[2, 0]]}
```

whose arrays `nodes`, `scalars` and `constants` are parallel columns with one entry per step: the
step, its element type (`DType.toJson`) or null, and for a constant step the entries of its tensor
in row-major order, each encoded as a natural number (for a floating-point value, its bit
representation; `Program.PortType.decode` gives the encoding of each port type), null at every
other step. A constant's entries are an array of words or, in a capture document of version 2,
the name of an entry of the document's tensors file (`Tensors.words`), which `Artifact.ofJson`
reads from the tensors it is given. A step is identified by its position in `nodes`, an output by
the pair `[step, output]`, and `outputs` lists the outputs the program returns.

An artifact may also have the member `"names"`, the names of its steps by position (`IR.Names`:
layer paths, calls, `let` names, phase and role). `Artifact.toJson` writes it only for an artifact
with names, so an artifact without names has exactly the members above, and `Artifact.ofJson`
reads an object with it or without it. Loading and running an artifact read no names.

A step is an object with exactly one key, which names its form:

* `{"input": {"index": 0, "port": P}}`, a graph input read at port `P`;
* `{"const": P}`, a constant, whose entries are in the `constants` column;
* `{"op": {"record": R, "inputs": [[0, 0], [1, 0]]}}`, a registered operator on the listed outputs;
* `{"cast": {"rounding": "nearestEven", "source": [0, 0], "port": P}}`, a conversion with an IEEE
  rounding mode;
* `{"call": {"name": N, "inputs": [[0, 0]], "signature": [T], "port": P}}`, a call of a function
  registered under the name `N`;
* `{"platform": {"choices": [["cpu"], ["cuda"], null]}}`, JAX's `platform_index`, each choice a list
  of device names (`Backend.Device.cliName`) or null for the default;
* `{"pullback": {"record": R, "inputs": [[0, 0]], "cotangents": [[[1, 0]]]}}`, the pullback of an
  operator's rule;
* `{"assert": {"holds": [3, 0], "value": [2, 0], "port": P, "message": M}}`, a check left to run
  time, PyTorch's `_assert_scalar`.

An operator record `R` is the operator's wire record (`Op.encode`) in the JSON that `ofOpRecord`
writes, `{"version": 21, "tag": ..., "fields": [...]}`, where 21 is `Op.Wire.formatVersion` and each
field is a one-key object naming its form (`opField` and `ofOpField`). A declared type `T` is
`{"port": P, "scalar": D}`. A port is `{"value": [2, 3]}` (or `frozen`, `detached`, `bool`) with its
shape, `{"index": {"bounds": [4], "shape": [2]}}` or
`{"integer": {"signed": true, "width": 32, "shape": [2]}}`. Every object must have exactly the keys
of its form, so a missing or an unknown key is an error.

## Decoding and loading

Decoding is structural. `Artifact.ofJson` checks the format name, decodes each record with
`Op.decode` and each element type with `DType.ofJsonUnchecked`, and rejects columns of different
lengths, but it checks no reference, port or constant against the steps.
`Artifact.ofJson_toJson` proves that decoding the JSON of any artifact returns that artifact, from
the round trips of an operator's record (`opOfJson_ofOpRecord`),
`DType.ofJsonUnchecked_toJson` and `Json.leanName_ofLeanName`, whatever tensors it is given, since
`Artifact.toJson` writes every constant as an array of words. These round trips are about `Json`
values, so printing JSON as text and parsing it back are outside them.

`Artifact.load` does the semantic checks for one runtime (`Program.Machine`) and builds the
payload: it type-checks the program, decodes the constants (`PortType.decode`), takes the custom
operations and calls from a registry (`Program.Env`), and fixes the device that the platform steps
read. `Artifact.load_ok` proves that the program of an artifact it accepts passes `Program.check`
and its payload `Payload.check`. `Artifact.loadProgram` does the checks of `Artifact.load` at the
reference runtime with no registered custom operations or calls without decoding the constants: it
checks the count and the bounds of each constant's words (`PortType.checkWords`, computing each
tensor's bound once), under which `PortType.decode .reference` reads them
(`PortType.decode_of_checkWords`), and `Artifact.loadProgram_ok` proves that its program is the
artifact's and passes `Program.check .reference`. In the other direction `Program.Value.words`
gives the element type, shape and words of a value of the reference runtime
(`Program.Value.words_eq_ok`), and `Artifact.ofGraph` writes the artifact of a graph at one element
type, every node with a value port a step at it, whose program is that graph again
(`Artifact.program_graph?_ofGraph`).

## Control flow

A program with branches and loops is a `FlowArtifact`: a flow (`IR.Flow`) whose blocks are
artifacts, together with the fuel of its loops. Its JSON is
`{"format": "torchlean.ir", "version": 1, "fuel": 64, "flow": F}`, where 1 is `Flow.formatVersion`.
A flow `F` is an array whose first element names its form: `["block", A]` with an artifact `A` as
above, `["skip"]`, `["seq", F, G]`, `["cond", F, ...]` with one flow per branch, `["scan", n, F]`
and `["while", T, B]` with a test `T` and a body `B`. An artifact without control flow keeps the
plain format. `FlowArtifact.ofJson` checks the format name and the flow version,
`FlowArtifact.ofJson_toJson` proves the same round trip, and `FlowArtifact.load` loads every block
with `Artifact.load`; `FlowArtifact.load_ok` proves the facts of `Artifact.load_ok` for each block.
`FlowArtifact.loadPrograms` checks every block with `Artifact.loadProgram`
(`FlowArtifact.loadPrograms_ok`).
-/

@[expose] public section

open Lean TorchLean.Json
open TorchLean.Tensor (ReduceOrder)
open TorchLean.Numeric (shiftRight_eq_zero_iff)
open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Json

/-- The tree of a reduction order from `null` (the start value), an index (that entry) or a pair
`[left, right]` of trees. -/
def orderTree : Json → Except String (ReductionTree (Option Nat))
  | .null => return .leaf none
  | .arr ⟨[left, right]⟩ => return .node (← orderTree left) (← orderTree right)
  | .arr _ => throw "IR import: a reduction tree node has two entries"
  | json => return .leaf (some (← nat "op field.order.tree" json))

/-- The JSON `orderTree` reads for a tree. -/
def ofOrderTree : ReductionTree (Option Nat) → Json
  | .leaf none => Json.null
  | .leaf (some i) => toJson i
  | .node left right => Json.arr #[ofOrderTree left, ofOrderTree right]

/-- A reduction order from its JSON: `"leftFold"`, `"pairwise"`, `"halving"`, `{"blocked": 4}`,
`{"tree": [[null, 0], 1]}` (`orderTree`), `["split", 4, inner, outer]`,
`["stride", 4, inner, outer]`, `["reverse", order]` or `["grid", 256, 65535]`, with the orders
inside written the same way. -/
def reduceOrder : Json → Except String ReduceOrder
  | .str "leftFold" => return .leftFold
  | .str "pairwise" => return .pairwise
  | .str "halving" => return .halving
  | .str name => throw s!"IR import: a reduction order of unknown form {name}"
  | .arr ⟨[.str "split", width, inner, outer]⟩ =>
      return .split (← nat "op field.order" width) (← reduceOrder inner) (← reduceOrder outer)
  | .arr ⟨[.str "stride", lanes, inner, outer]⟩ =>
      return .stride (← nat "op field.order" lanes) (← reduceOrder inner) (← reduceOrder outer)
  | .arr ⟨[.str "reverse", order]⟩ => return .reverse (← reduceOrder order)
  | .arr ⟨[.str "grid", width, blocks]⟩ =>
      return .grid (← nat "op field.order" width) (← nat "op field.order" blocks)
  | .arr _ => throw "IR import: a reduction order array is [\"split\", width, inner, outer], \
      [\"stride\", lanes, inner, outer], [\"reverse\", order] or [\"grid\", width, blocks]"
  | value => do
      let [(kind, inner)] := (← object "op field.order" value).toList
        | throw s!"IR import: a reduction order has one key, its form, not {value.compress}"
      match kind with
      | "blocked" => return .blocked (← nat "op field.order" inner)
      | "tree" => return .ofTree (← orderTree inner)
      | kind => throw s!"IR import: a reduction order of unknown form {kind}"

/-- The JSON `reduceOrder` reads for an order. -/
def ofReduceOrder : ReduceOrder → Json
  | .leftFold => "leftFold"
  | .pairwise => "pairwise"
  | .halving => "halving"
  | .blocked width => Json.mkObj [("blocked", toJson width)]
  | .ofTree tree => Json.mkObj [("tree", ofOrderTree tree)]
  | .split width inner outer =>
      Json.arr #["split", toJson width, ofReduceOrder inner, ofReduceOrder outer]
  | .stride lanes inner outer =>
      Json.arr #["stride", toJson lanes, ofReduceOrder inner, ofReduceOrder outer]
  | .reverse order => Json.arr #["reverse", ofReduceOrder order]
  | .grid width blocks => Json.arr #["grid", toJson width, toJson blocks]

/-- One field of a registered operator's codec record, from an object with exactly one key, the
field's form: `{"shape": [2, 3]}`, `{"shapes": [[2], []]}`, `{"nat": 1}`, `{"nats": [0, 2]}`,
`{"pairs": [[0, 1]]}`, `{"bool": true}`, `{"name": "relu"}`, `{"element": "scalar"}`, `{"element":
"bool"}` or `{"element": {"integer": {"signed": true, "width": 32}}}`, and `{"order": "leftFold"}`
or any other order `reduceOrder` reads, such as `{"order": {"blocked": 4}}` or `{"order": ["split",
32, "pairwise", "leftFold"]}`. -/
def opField (json : Json) : Except String Op.Wire.Field := do
  let [(form, value)] := (← object "op field" json).toList
    | throw s!"IR import: an operator field has exactly one key, its form, not {json.compress}"
  match form with
  | "shape" => return .shape (← shape "op field" value)
  | "shapes" => return .shapes (← shapes "op field" value).toList
  | "nat" => return .nat (← nat "op field" value)
  | "nats" => return .nats (← nats "op field" value).toList
  | "pairs" =>
      let pairs ← (← array "op field" value).mapM fun pair => do
        let #[i, j] ← array "op field" pair
          | throw "IR import: an operator field pair has two entries"
        pure (← nat "op field" i, ← nat "op field" j)
      return .pairs pairs.toList
  | "bool" =>
      let .bool b := value | typeError "op field" "Boolean" value
      return .bool b
  | "name" => return .name (← string "op field" value)
  | "element" =>
      match value with
      | .str "scalar" => return .element .scalar
      | .str "bool" => return .element .bool
      | .str name => throw s!"IR import: an operator element of unknown form {name}"
      | _ =>
          let integer ← exactObject "op field.element" ["integer"] value
          let word ← exactObject "op field.element.integer" ["signed", "width"]
            (← field "op field.element" "integer" integer)
          return .element (.integer (← boolField "op field.element.integer" "signed" word)
            (← natField "op field.element.integer" "width" word))
  | "order" => return .order (← reduceOrder value)
  | form => throw s!"IR import: an operator field of unknown form {form}"

/-- The object `opField` reads for a field. -/
def ofOpField : Op.Wire.Field → Json
  | .shape value => Json.mkObj [("shape", toJson value)]
  | .shapes value => Json.mkObj [("shapes", toJson value)]
  | .nat value => Json.mkObj [("nat", toJson value)]
  | .nats value => Json.mkObj [("nats", toJson value)]
  | .pairs value => Json.mkObj [("pairs", toJson (value.map fun (i, j) => [i, j]))]
  | .bool value => Json.mkObj [("bool", toJson value)]
  | .name value => Json.mkObj [("name", toJson value)]
  | .element .scalar => Json.mkObj [("element", "scalar")]
  | .element .bool => Json.mkObj [("element", "bool")]
  | .element (.integer signed width) => Json.mkObj [("element", Json.mkObj [("integer",
      Json.mkObj [("signed", toJson signed), ("width", toJson width)])])]
  | .order order => Json.mkObj [("order", ofReduceOrder order)]

/-- A registered operator's codec record, `{"version": 21, "tag": "argmax", "fields": [...]}`. -/
def opRecord (json : Json) : Except String Op.Wire := do
  let o ← object "op" json
  let version ← nat "op.version" (← field "op" "version" o)
  let tag ← string "op.tag" (← field "op" "tag" o)
  let fields ← (← array "op.fields" (← field "op" "fields" o)).mapM opField
  pure ⟨version, tag, fields.toList⟩

/-- The object `opRecord` reads for a record. -/
def ofOpRecord (record : Op.Wire) : Json :=
  Json.mkObj [("version", toJson record.version), ("tag", toJson record.tag),
    ("fields", Json.arr (record.fields.map ofOpField).toArray)]

/-- A natural field reads back. -/
theorem opField_nat (n : Nat) : opField (ofOpField (.nat n)) = .ok (.nat n) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rw [nat_toJson]
  rfl

/-- A Boolean field reads back. -/
theorem opField_bool (b : Bool) : opField (ofOpField (.bool b)) = .ok (.bool b) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rfl

/-- A name field reads back. -/
theorem opField_name (s : String) : opField (ofOpField (.name s)) = .ok (.name s) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rfl

/-- A field of naturals reads back. -/
theorem opField_nats (l : List Nat) : opField (ofOpField (.nats l)) = .ok (.nats l) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rw [nats_toJson]
  simp [pure, Except.pure]

/-- A shape field reads back. -/
theorem opField_shape (s : Shape) : opField (ofOpField (.shape s)) = .ok (.shape s) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind, shape]
  rw [nats_toJson]
  simp [pure, Except.pure]

/-- A field of shapes reads back. -/
theorem opField_shapes (l : List Shape) : opField (ofOpField (.shapes l)) = .ok (.shapes l) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind,
    shapes, toJson_list, array, List.mapM_toArray, List.mapM_map]
  rw [show shape "op field" ∘ toJson = (pure ·) from
    funext (shape_toJson _), List.mapM_pure]
  simp [Functor.map, Except.map, pure, Except.pure]

/-- A field of pairs reads back. -/
theorem opField_pairs (l : List (Nat × Nat)) :
    opField (ofOpField (.pairs l)) = .ok (.pairs l) := by
  unfold opField
  dsimp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rw [toJson_list]
  dsimp only [array]
  rw [List.mapM_toArray, List.mapM_map, List.mapM_map,
    congrArg (List.mapM · l) (funext fun x => (?_ : _ = pure x)), List.mapM_pure]
  · simp [Functor.map, Except.map, pure, Except.pure]
  · rw [Function.comp_apply, Function.comp_apply, toJson_list]
    rfl

/-- An element field reads back. -/
theorem opField_element (e : Op.Element) :
    opField (ofOpField (.element e)) = .ok (.element e) := by
  unfold opField
  match e with
  | .integer signed width =>
      have hinteger := exactObject_ofList (ctx := "op field.element") (keys := ["integer"])
        (l := [("integer", Json.mkObj [("signed", toJson signed), ("width", toJson width)])])
        (by simp) rfl
      have hword := exactObject_ofList (ctx := "op field.element.integer")
        (keys := ["signed", "width"]) (l := [("signed", toJson signed), ("width", toJson width)])
        (by simp) rfl
      have hfield : field "op field.element" "integer" (Std.TreeMap.Raw.ofList
          [("integer", Json.mkObj [("signed", toJson signed), ("width", toJson width)])] compare) =
          .ok (Json.mkObj [("signed", toJson signed), ("width", toJson width)]) :=
        field_ofList (by simp) (by simp)
      have hsigned : field "op field.element.integer" "signed" (Std.TreeMap.Raw.ofList
          [("signed", toJson signed), ("width", toJson width)] compare) = .ok (toJson signed) :=
        field_ofList (by simp) (by simp)
      have hwidth : field "op field.element.integer" "width" (Std.TreeMap.Raw.ofList
          [("signed", toJson signed), ("width", toJson width)] compare) = .ok (toJson width) :=
        field_ofList (by simp) (by simp)
      simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind] at *
      simp (disch := simp) only [hinteger, hfield, hword, boolField, natField, hsigned, hwidth,
        bind, Except.bind, nat_toJson]
      rfl
  | .scalar | .bool =>
      simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
      rfl

/-- The tree of a reduction order reads back. -/
theorem orderTree_ofOrderTree (t : ReductionTree (Option Nat)) :
    orderTree (ofOrderTree t) = .ok t := by
  induction t with
  | leaf i =>
      cases i with
      | none => rfl
      | some i =>
          have h : toJson i = Json.num (JsonNumber.fromNat i) := rfl
          rw [ofOrderTree, h, orderTree]
          · rw [← h, nat_toJson]
            rfl
          all_goals simp
  | node l r hl hr =>
      rw [ofOrderTree, orderTree, hl, hr]
      rfl

/-- A reduction order reads back. -/
theorem reduceOrder_ofReduceOrder (order : ReduceOrder) :
    reduceOrder (ofReduceOrder order) = .ok order := by
  induction order with
  | blocked width =>
      unfold reduceOrder
      simp only [ofReduceOrder, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
      rw [nat_toJson]
      rfl
  | ofTree t =>
      unfold reduceOrder
      simp only [ofReduceOrder, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
      rw [orderTree_ofOrderTree]
      rfl
  | split width inner outer hinner houter =>
      rw [ofReduceOrder, reduceOrder, nat_toJson, hinner, houter]
      rfl
  | stride lanes inner outer hinner houter =>
      rw [ofReduceOrder, reduceOrder, nat_toJson, hinner, houter]
      rfl
  | reverse order horder =>
      rw [ofReduceOrder, reduceOrder, horder]
      rfl
  | grid width blocks =>
      rw [ofReduceOrder, reduceOrder, nat_toJson, nat_toJson]
      rfl
  | leftFold | pairwise | halving => rfl

/-- An order field reads back. -/
theorem opField_order (order : ReduceOrder) :
    opField (ofOpField (.order order)) = .ok (.order order) := by
  unfold opField
  simp only [ofOpField, Json.mkObj, object, toList_ofList_singleton, bind, Except.bind]
  rw [reduceOrder_ofReduceOrder]
  rfl

/-- Every operator field reads back from the JSON `ofOpField` writes. -/
theorem opField_ofOpField (f : Op.Wire.Field) : opField (ofOpField f) = .ok f := by
  cases f with
  | shape s => exact opField_shape s
  | shapes l => exact opField_shapes l
  | nat n => exact opField_nat n
  | nats l => exact opField_nats l
  | pairs l => exact opField_pairs l
  | bool b => exact opField_bool b
  | name s => exact opField_name s
  | element e => exact opField_element e
  | order o => exact opField_order o

/-- Every wire record reads back from the JSON `ofOpRecord` writes. -/
theorem opRecord_ofOpRecord (w : Op.Wire) : opRecord (ofOpRecord w) = .ok w := by
  rcases w with ⟨version, tag, fields⟩
  have hv : field "op" "version" (Std.TreeMap.Raw.ofList [("version", toJson version),
      ("tag", toJson tag), ("fields", Json.arr (fields.map ofOpField).toArray)] compare) =
      .ok (toJson version) :=
      field_ofList (by simp) (by simp)
  have ht : field "op" "tag" (Std.TreeMap.Raw.ofList [("version", toJson version),
      ("tag", toJson tag), ("fields", Json.arr (fields.map ofOpField).toArray)] compare) =
      .ok (toJson tag) :=
      field_ofList (by simp) (by simp)
  have hf : field "op" "fields" (Std.TreeMap.Raw.ofList [("version", toJson version),
      ("tag", toJson tag), ("fields", Json.arr (fields.map ofOpField).toArray)] compare) =
      .ok (Json.arr (fields.map ofOpField).toArray) :=
      field_ofList (by simp) (by simp)
  simp (disch := simp) only [opRecord, ofOpRecord, Json.mkObj, object, bind, Except.bind, hv, ht,
    hf, nat_toJson, string, array, List.mapM_toArray, List.mapM_map]
  rw [show opField ∘ ofOpField = (pure ·) from funext opField_ofOpField, List.mapM_pure]
  simp [Functor.map, Except.map, pure, Except.pure, toJson]

end TorchLean.Json

namespace TorchLean.Port

/-- The JSON of a port, one key naming the element sort: `{"value": [2, 3]}` (or `frozen`,
`detached`, `bool`) with the shape, `{"index": {"bounds": [4], "shape": [2]}}` or
`{"integer": {"signed": true, "width": 32, "shape": [2]}}`. -/
def toJson (p : Port) : Json :=
  match p.kind with
  | .value => Json.mkObj [("value", Lean.toJson p.shape)]
  | .frozen => Json.mkObj [("frozen", Lean.toJson p.shape)]
  | .detached => Json.mkObj [("detached", Lean.toJson p.shape)]
  | .bool => Json.mkObj [("bool", Lean.toJson p.shape)]
  | .index bounds => Json.mkObj [("index", Json.mkObj [("bounds", Lean.toJson bounds),
      ("shape", Lean.toJson p.shape)])]
  | .integer signed width => Json.mkObj [("integer", Json.mkObj [("signed", Json.bool signed),
      ("width", Lean.toJson width), ("shape", Lean.toJson p.shape)])]

/-- The port of the JSON `Port.toJson` writes. -/
def ofJson (json : Json) : Except String Port := do
  let [(dtype, value)] := (← object "port" json).toList
    | throw s!"IR import: a port has exactly one key, its element sort, not {json.compress}"
  match dtype with
  | "value" => pure ⟨.value, ← Json.shape "port" value⟩
  | "frozen" => pure ⟨.frozen, ← Json.shape "port" value⟩
  | "detached" => pure ⟨.detached, ← Json.shape "port" value⟩
  | "bool" => pure ⟨.bool, ← Json.shape "port" value⟩
  | "index" =>
      let o ← exactObject "port" ["bounds", "shape"] value
      pure ⟨.index (← nats "port.bounds" (← field "port" "bounds" o)).toList,
        ← Json.shape "port.shape" (← field "port" "shape" o)⟩
  | "integer" =>
      let o ← exactObject "port" ["signed", "width", "shape"] value
      let .bool signed ← field "port" "signed" o
        | throw s!"IR import: the signedness of an integer port is a Boolean"
      pure ⟨.integer signed (← nat "port.width" (← field "port" "width" o)),
        ← Json.shape "port.shape" (← field "port" "shape" o)⟩
  | other => throw s!"IR import: unknown element sort {other}"

/-- Decoding the JSON of a port returns it. -/
theorem ofJson_toJson (p : Port) : Port.ofJson (Port.toJson p) = .ok p := by
  rcases p with ⟨d, s⟩
  cases d with
  | index bounds =>
      have hb : field "port" "bounds" (Std.TreeMap.Raw.ofList [("bounds", Lean.toJson bounds),
          ("shape", Lean.toJson s)] compare) = .ok (Lean.toJson bounds) :=
      field_ofList (by simp) (by simp)
      have hs : field "port" "shape" (Std.TreeMap.Raw.ofList [("bounds", Lean.toJson bounds),
          ("shape", Lean.toJson s)] compare) = .ok (Lean.toJson s) :=
      field_ofList (by simp) (by simp)
      simp (disch := simp) only [Port.toJson, Port.ofJson, Json.mkObj, object,
        toList_ofList_singleton, bind, Except.bind, exactObject_ofList, hb, hs, nats_toJson,
        shape_toJson]
      simp [pure, Except.pure]
  | integer signed width =>
      have hb : field "port" "signed" (Std.TreeMap.Raw.ofList [("signed", Json.bool signed),
          ("width", Lean.toJson width), ("shape", Lean.toJson s)] compare) =
          .ok (Json.bool signed) :=
      field_ofList (by simp) (by simp)
      have hw : field "port" "width" (Std.TreeMap.Raw.ofList [("signed", Json.bool signed),
          ("width", Lean.toJson width), ("shape", Lean.toJson s)] compare) =
          .ok (Lean.toJson width) :=
      field_ofList (by simp) (by simp)
      have hs : field "port" "shape" (Std.TreeMap.Raw.ofList [("signed", Json.bool signed),
          ("width", Lean.toJson width), ("shape", Lean.toJson s)] compare) =
          .ok (Lean.toJson s) :=
      field_ofList (by simp) (by simp)
      simp (disch := simp) only [Port.toJson, Port.ofJson, Json.mkObj, object,
        toList_ofList_singleton, bind, Except.bind, exactObject_ofList, hb, hw, hs, nat_toJson,
        shape_toJson]
      simp [pure, Except.pure]
  | _ =>
      try cases ‹Port.Role›
      all_goals
        simp only [Port.toJson, Port.ofJson, Json.mkObj, object, toList_ofList_singleton, bind,
          Except.bind, shape_toJson]
        rfl

end TorchLean.Port

namespace TorchLean.IR

/-- The JSON of a reference: `[node, out]`. -/
def Ref.toJson (r : Ref) : Json := Json.arr #[Lean.toJson r.node, Lean.toJson r.out]

/-- The reference of the JSON `Ref.toJson` writes. -/
def Ref.ofJson (json : Json) : Except String Ref := do
  let xs ← array "ref" json
  if h : xs.size = 2 then
    pure ⟨← nat "ref" xs[0], ← nat "ref" xs[1]⟩
  else throw s!"IR import: a reference has two entries, not {json.compress}"

/-- Decoding the JSON of a reference returns it. -/
theorem Ref.ofJson_toJson (r : Ref) : Ref.ofJson r.toJson = .ok r := by
  simp only [Ref.toJson, Ref.ofJson, array, bind, Except.bind]
  simp [nat_toJson, NatPolicy.admits, pure, Except.pure]

/-- The operator of the JSON that `ofOpRecord` writes of its wire record, decoded with `Op.decode`.
A record of a version other than `Op.Wire.formatVersion` is refused with both versions. -/
def opOfJson (json : Json) : Except String (Σ ins outs, Op ins outs) := do
  discard <| exactObject "op" ["version", "tag", "fields"] json
  let record ← opRecord json
  unless record.version = Op.Wire.formatVersion do
    throw s!"IR import: the record {record.tag} has version {record.version}, not \
      {Op.Wire.formatVersion}; capture the program again with this version of TorchLean"
  let some operator := Op.decode record
    | throw s!"IR import: the record {record.tag} does not decode"
  pure operator

/-- Decoding the JSON of an operator's wire record returns the operator. -/
theorem opOfJson_ofOpRecord (o : Σ ins outs, Op ins outs) :
    opOfJson (ofOpRecord (Op.encode o)) = .ok o := by
  have hv : (Op.encode o).version = Op.Wire.formatVersion := by
    by_contra h
    exact Option.some_ne_none o ((Op.decode_encode o).symm.trans (ite_eq_right h))
  have hx : exactObject "op" ["version", "tag", "fields"] (ofOpRecord (Op.encode o)) = .ok _ :=
    exactObject_ofList (by simp) rfl
  simp only [opOfJson, bind, Except.bind, hx, opRecord_ofOpRecord, hv, Op.decode_encode]
  rfl

/-- The JSON of a node, one key naming its form: `{"input": {"index": 0, "port": P}}`,
`{"const": P}`, or `{"op": {"record": R, "inputs": [[0, 0], [1, 0]]}}` with `R` the operator's
wire record (`ofOpRecord`). -/
def Node.toJson : Node → Json
  | .input index p => Json.mkObj [("input", Json.mkObj [("index", Lean.toJson index),
      ("port", Port.toJson p)])]
  | .const p => Json.mkObj [("const", Port.toJson p)]
  | .op o refs => Json.mkObj [("op", Json.mkObj [("record", ofOpRecord (Op.encode o)),
      ("inputs", Json.arr (refs.map Ref.toJson))])]

/-- The node of the JSON `Node.toJson` writes, its record decoded with `opOfJson`. -/
def Node.ofJson (json : Json) : Except String Node := do
  let [(form, value)] := (← object "node" json).toList
    | throw s!"IR import: a node has exactly one key, its form, not {json.compress}"
  match form with
  | "input" =>
      let o ← exactObject "node" ["index", "port"] value
      pure (.input (← nat "node.index" (← field "node" "index" o))
        (← Port.ofJson (← field "node" "port" o)))
  | "const" => pure (.const (← Port.ofJson value))
  | "op" =>
      let o ← exactObject "node" ["record", "inputs"] value
      let operator ← opOfJson (← field "node" "record" o)
      pure (.op operator (← (← array "node.inputs" (← field "node" "inputs" o)).mapM Ref.ofJson))
  | other => throw s!"IR import: unknown node form {other}"

end TorchLean.IR

namespace TorchLean.IR

/-- Decoding the JSON of a node returns it. -/
theorem Node.ofJson_toJson (n : Node) : Node.ofJson n.toJson = .ok n := by
  cases n with
  | input index p =>
      have hi : field "node" "index" (Std.TreeMap.Raw.ofList [("index", Lean.toJson index),
          ("port", Port.toJson p)] compare) = .ok (Lean.toJson index) :=
      field_ofList (by simp) (by simp)
      have hp : field "node" "port" (Std.TreeMap.Raw.ofList [("index", Lean.toJson index),
          ("port", Port.toJson p)] compare) = .ok (Port.toJson p) :=
      field_ofList (by simp) (by simp)
      simp (disch := simp) only [Node.toJson, Node.ofJson, Json.mkObj, object,
        toList_ofList_singleton, bind, Except.bind, exactObject_ofList, hi, hp, nat_toJson,
        Port.ofJson_toJson]
      rfl
  | const p =>
      simp only [Node.toJson, Node.ofJson, Json.mkObj, object, toList_ofList_singleton, bind,
        Except.bind, Port.ofJson_toJson]
      rfl
  | op o refs =>
      have hr : field "node" "record" (Std.TreeMap.Raw.ofList
          [("record", ofOpRecord (Op.encode o)),
            ("inputs", Json.arr (refs.map Ref.toJson))] compare) =
          .ok (ofOpRecord (Op.encode o)) :=
      field_ofList (by simp) (by simp)
      have hin : field "node" "inputs" (Std.TreeMap.Raw.ofList
          [("record", ofOpRecord (Op.encode o)),
            ("inputs", Json.arr (refs.map Ref.toJson))] compare) =
          .ok (Json.arr (refs.map Ref.toJson)) :=
      field_ofList (by simp) (by simp)
      have hmap : (refs.map Ref.toJson).mapM Ref.ofJson = .ok refs :=
        Json.mapM_map_eq_ok Ref.ofJson_toJson refs
      simp (disch := simp) only [Node.toJson, Node.ofJson, Json.mkObj, object,
        toList_ofList_singleton, bind, Except.bind, exactObject_ofList, hr, hin,
        opOfJson_ofOpRecord, array, hmap]
      rfl

/-- The format name of artifacts. -/
def formatName : String := "torchlean.ir"

/-! ### Typed programs -/

/-- The JSON of a step's scalar: its element type, or null. -/
def scalarToJson : Option DType → Json
  | some d => d.toJson
  | none => .null

/-- The scalar of the JSON `scalarToJson` writes, its element type read structurally
(`DType.ofJsonUnchecked`). -/
def scalarOfJson : Json → Except String (Option DType)
  | .null => pure none
  | json => some <$> DType.ofJsonUnchecked json

/-- Decoding the JSON of a step's scalar returns it. -/
theorem scalarOfJson_scalarToJson : (s : Option DType) → scalarOfJson (scalarToJson s) = .ok s
  | none => rfl
  | some d => by
      have h : d.toJson ≠ .null := by cases d <;> simp [DType.toJson, Json.mkObj]
      simp only [scalarToJson, scalarOfJson]
      rw [DType.ofJsonUnchecked_toJson]
      rfl

/-- The JSON of a typed port: `{"port": P, "scalar": D}`, the scalar null where it has none. -/
def Program.PortType.toJson (t : Program.PortType) : Json :=
  Json.mkObj [("port", Port.toJson t.port), ("scalar", scalarToJson t.scalar)]

/-- The typed port of the JSON `Program.PortType.toJson` writes. -/
def Program.PortType.ofJson (json : Json) : Except String Program.PortType := do
  let o ← exactObject "typed" ["port", "scalar"] json
  pure ⟨← Port.ofJson (← field "typed" "port" o), ← scalarOfJson (← field "typed" "scalar" o)⟩

/-- Decoding the JSON of a typed port returns it. -/
theorem Program.PortType.ofJson_toJson (t : Program.PortType) :
    Program.PortType.ofJson t.toJson = .ok t := by
  rcases t with ⟨port, scalar⟩
  have hp : field "typed" "port" (Std.TreeMap.Raw.ofList [("port", Port.toJson port),
      ("scalar", scalarToJson scalar)] compare) = .ok (Port.toJson port) :=
    field_ofList (by simp) (by simp)
  have hs : field "typed" "scalar" (Std.TreeMap.Raw.ofList [("port", Port.toJson port),
      ("scalar", scalarToJson scalar)] compare) = .ok (scalarToJson scalar) :=
    field_ofList (by simp) (by simp)
  simp (disch := simp) only [Program.PortType.toJson, Program.PortType.ofJson, Json.mkObj,
    exactObject_ofList, bind, Except.bind, hp, hs,
    Port.ofJson_toJson, scalarOfJson_scalarToJson]
  rfl

/-- The JSON of a choice of a platform step: the names of its devices
(`Backend.Device.cliName`), or null for the default. -/
def platformChoiceToJson : Option (List Backend.Device) → Json
  | some devices => Json.arr (devices.toArray.map (Json.str ·.cliName))
  | none => .null

/-- The device of a name that `Backend.Device.parse` reads. -/
def deviceOfJson (json : Json) : Except String Backend.Device := do
  Backend.Device.parse (← string "node.choices" json)

/-- The choice of the JSON `platformChoiceToJson` writes. -/
def platformChoiceOfJson : Json → Except String (Option (List Backend.Device))
  | .null => pure none
  | json => do pure (some (← (← array "node.choices" json).mapM deviceOfJson).toList)

/-- Decoding the JSON of a choice of a platform step returns it. -/
theorem platformChoiceOfJson_toJson :
    (c : Option (List Backend.Device)) → platformChoiceOfJson (platformChoiceToJson c) = .ok c
  | none => rfl
  | some devices => by
      have h : (devices.toArray.map (Json.str ·.cliName)).mapM deviceOfJson =
          .ok devices.toArray :=
        Json.mapM_map_eq_ok (fun d => by cases d <;> rfl) devices.toArray
      simp only [platformChoiceToJson, platformChoiceOfJson, array, bind, Except.bind, h]
      rfl

/-- The JSON of a step: an operator-graph node as `Node.toJson` writes it,
`{"cast": {"rounding": R, "source": [i, o], "port": P}}` with `R` one of the names of
`ofRounding`, `{"call": {"name": N, "inputs": [[i, o]], "signature": [T], "port": P}}` with
`N` the name's components (`Json.ofLeanName`) and `T` the declared types,
`{"platform": {"choices": [C]}}` with each choice as `platformChoiceToJson` writes it, or
`{"pullback": {"record": R, "inputs": [[i, o]], "cotangents": [[[i, o]]]}}` with `R` the
operator's wire record (`ofOpRecord`) and at most one array of outputs per output of the
operator, or `{"assert": {"holds": [i, o], "value": [i, o], "port": P, "message": M}}`. -/
def Program.Step.toJson : Program.Step → Json
  | .node n => n.toJson
  | .cast rounding source port => Json.mkObj [("cast", Json.mkObj [
      ("rounding", ofRounding rounding), ("source", source.toJson),
      ("port", Port.toJson port)])]
  | .call name args signature port => Json.mkObj [("call", Json.mkObj [
      ("name", Json.ofLeanName name), ("inputs", Json.arr (args.map Ref.toJson)),
      ("signature", Json.arr (signature.map Program.PortType.toJson).toArray),
      ("port", Port.toJson port)])]
  | .platform choices => Json.mkObj [("platform", Json.mkObj [
      ("choices", Json.arr (choices.toArray.map platformChoiceToJson))])]
  | .pullback o inputs cotangents => Json.mkObj [("pullback", Json.mkObj [
      ("record", ofOpRecord (Op.encode o)), ("inputs", Json.arr (inputs.map Ref.toJson)),
      ("cotangents", Json.arr (cotangents.map fun rs => Json.arr (rs.map Ref.toJson)))])]
  | .assert holds value port message => Json.mkObj [("assert", Json.mkObj [
      ("holds", holds.toJson), ("value", value.toJson), ("port", Port.toJson port),
      ("message", Json.str message)])]

/-- The outputs of the JSON array of outputs `Program.Step.toJson` writes for one cotangent of a
pullback. -/
def cotangentOfJson (json : Json) : Except String (Array Ref) := do
  (← array "node.cotangents" json).mapM Ref.ofJson

/-- The step of the JSON `Program.Step.toJson` writes. -/
def Program.Step.ofJson (json : Json) : Except String Program.Step := do
  let [(form, value)] := (← object "node" json).toList
    | throw s!"IR import: a node has exactly one key, its form, not {json.compress}"
  match form with
  | "cast" =>
      let o ← exactObject "node" ["rounding", "source", "port"] value
      pure (.cast (← rounding (← field "node" "rounding" o))
        (← Ref.ofJson (← field "node" "source" o)) (← Port.ofJson (← field "node" "port" o)))
  | "call" =>
      let o ← exactObject "node" ["name", "inputs", "signature", "port"] value
      let nameJson ← field "node" "name" o
      discard <| array "node.name" nameJson
      let name ← Json.leanName nameJson
      let args ← (← array "node.inputs" (← field "node" "inputs" o)).mapM Ref.ofJson
      let signature ← (← array "node.signature" (← field "node" "signature" o)).mapM
        Program.PortType.ofJson
      pure (.call name args signature.toList (← Port.ofJson (← field "node" "port" o)))
  | "platform" =>
      let o ← exactObject "node" ["choices"] value
      let choices ← (← array "node.choices" (← field "node" "choices" o)).mapM
        platformChoiceOfJson
      pure (.platform choices.toList)
  | "pullback" =>
      let o ← exactObject "node" ["record", "inputs", "cotangents"] value
      let operator ← opOfJson (← field "node" "record" o)
      let inputs ← (← array "node.inputs" (← field "node" "inputs" o)).mapM Ref.ofJson
      let cotangents ← (← array "node.cotangents" (← field "node" "cotangents" o)).mapM
        cotangentOfJson
      pure (.pullback operator inputs cotangents)
  | "assert" =>
      let o ← exactObject "node" ["holds", "value", "port", "message"] value
      pure (.assert (← Ref.ofJson (← field "node" "holds" o))
        (← Ref.ofJson (← field "node" "value" o)) (← Port.ofJson (← field "node" "port" o))
        (← string "node.message" (← field "node" "message" o)))
  | _ => .node <$> IR.Node.ofJson json

/-- On the JSON of an operator-graph node, `Program.Step.ofJson` is `IR.Node.ofJson` wrapped in
`.node`. -/
theorem Program.Step.ofJson_node (n : IR.Node) :
    Program.Step.ofJson n.toJson = .node <$> IR.Node.ofJson n.toJson := by
  cases n <;> rfl

/-- Decoding the JSON of a step returns it. -/
theorem Program.Step.ofJson_toJson (n : Program.Step) :
    Program.Step.ofJson n.toJson = .ok n := by
  cases n with
  | node n =>
      rw [show (Program.Step.node n).toJson = n.toJson from rfl, Program.Step.ofJson_node,
        IR.Node.ofJson_toJson]
      rfl
  | cast rounding source port =>
      have hr : field "node" "rounding" (Std.TreeMap.Raw.ofList [
          ("rounding", ofRounding rounding), ("source", source.toJson),
          ("port", Port.toJson port)] compare) = .ok (ofRounding rounding) :=
        field_ofList (by simp) (by simp)
      have hs : field "node" "source" (Std.TreeMap.Raw.ofList [
          ("rounding", ofRounding rounding), ("source", source.toJson),
          ("port", Port.toJson port)] compare) = .ok source.toJson :=
        field_ofList (by simp) (by simp)
      have hp : field "node" "port" (Std.TreeMap.Raw.ofList [
          ("rounding", ofRounding rounding), ("source", source.toJson),
          ("port", Port.toJson port)] compare) = .ok (Port.toJson port) :=
        field_ofList (by simp) (by simp)
      simp (disch := simp) only [Program.Step.toJson, Program.Step.ofJson, Json.mkObj, object,
        toList_ofList_singleton, exactObject_ofList, bind,
        Except.bind, hr, hs, hp, rounding_ofRounding, Ref.ofJson_toJson, Port.ofJson_toJson]
      rfl
  | call name args signature port =>
      have hn : field "node" "name" (Std.TreeMap.Raw.ofList [
          ("name", Json.ofLeanName name), ("inputs", Json.arr (args.map Ref.toJson)),
          ("signature", Json.arr (signature.map Program.PortType.toJson).toArray),
          ("port", Port.toJson port)] compare) = .ok (Json.ofLeanName name) :=
        field_ofList (by simp) (by simp)
      have hi : field "node" "inputs" (Std.TreeMap.Raw.ofList [
          ("name", Json.ofLeanName name), ("inputs", Json.arr (args.map Ref.toJson)),
          ("signature", Json.arr (signature.map Program.PortType.toJson).toArray),
          ("port", Port.toJson port)] compare) = .ok (Json.arr (args.map Ref.toJson)) :=
        field_ofList (by simp) (by simp)
      have hg : field "node" "signature" (Std.TreeMap.Raw.ofList [
          ("name", Json.ofLeanName name), ("inputs", Json.arr (args.map Ref.toJson)),
          ("signature", Json.arr (signature.map Program.PortType.toJson).toArray),
          ("port", Port.toJson port)] compare) =
          .ok (Json.arr (signature.map Program.PortType.toJson).toArray) :=
        field_ofList (by simp) (by simp)
      have hp : field "node" "port" (Std.TreeMap.Raw.ofList [
          ("name", Json.ofLeanName name), ("inputs", Json.arr (args.map Ref.toJson)),
          ("signature", Json.arr (signature.map Program.PortType.toJson).toArray),
          ("port", Port.toJson port)] compare) = .ok (Port.toJson port) :=
        field_ofList (by simp) (by simp)
      have hsig : (signature.map Program.PortType.toJson).toArray.mapM Program.PortType.ofJson =
          .ok signature.toArray := by
        rw [← List.map_toArray]
        exact Json.mapM_map_eq_ok Program.PortType.ofJson_toJson signature.toArray
      simp (disch := simp) only [Program.Step.toJson, Program.Step.ofJson, Json.mkObj, object,
        toList_ofList_singleton, exactObject_ofList, bind,
        Except.bind, hn, hi, hg, hp, Json.leanName_ofLeanName, array,
        Json.mapM_map_eq_ok Ref.ofJson_toJson, hsig, Port.ofJson_toJson]
      rfl
  | platform choices =>
      have hc : field "node" "choices" (Std.TreeMap.Raw.ofList [
          ("choices", Json.arr (choices.toArray.map platformChoiceToJson))] compare) =
          .ok (Json.arr (choices.toArray.map platformChoiceToJson)) :=
        field_ofList (by simp) (by simp)
      simp (disch := simp) only [Program.Step.toJson, Program.Step.ofJson, Json.mkObj, object,
        toList_ofList_singleton, exactObject_ofList, bind, Except.bind, hc, array,
        Json.mapM_map_eq_ok platformChoiceOfJson_toJson]
      rfl
  | pullback o inputs cotangents =>
      have hr : field "node" "record" (Std.TreeMap.Raw.ofList [
          ("record", ofOpRecord (Op.encode o)), ("inputs", Json.arr (inputs.map Ref.toJson)),
          ("cotangents", Json.arr (cotangents.map fun rs => Json.arr (rs.map Ref.toJson)))]
          compare) = .ok (ofOpRecord (Op.encode o)) :=
        field_ofList (by simp) (by simp)
      have hi : field "node" "inputs" (Std.TreeMap.Raw.ofList [
          ("record", ofOpRecord (Op.encode o)), ("inputs", Json.arr (inputs.map Ref.toJson)),
          ("cotangents", Json.arr (cotangents.map fun rs => Json.arr (rs.map Ref.toJson)))]
          compare) = .ok (Json.arr (inputs.map Ref.toJson)) :=
        field_ofList (by simp) (by simp)
      have hc : field "node" "cotangents" (Std.TreeMap.Raw.ofList [
          ("record", ofOpRecord (Op.encode o)), ("inputs", Json.arr (inputs.map Ref.toJson)),
          ("cotangents", Json.arr (cotangents.map fun rs => Json.arr (rs.map Ref.toJson)))]
          compare) = .ok (Json.arr (cotangents.map fun rs => Json.arr (rs.map Ref.toJson))) :=
        field_ofList (by simp) (by simp)
      have hcot : (cotangents.map fun rs => Json.arr (rs.map Ref.toJson)).mapM cotangentOfJson =
          .ok cotangents :=
        Json.mapM_map_eq_ok (fun rs => by
          simp only [cotangentOfJson, array, bind, Except.bind,
            Json.mapM_map_eq_ok Ref.ofJson_toJson]) cotangents
      simp (disch := simp) only [Program.Step.toJson, Program.Step.ofJson, Json.mkObj, object,
        toList_ofList_singleton, exactObject_ofList, bind, Except.bind, hr, hi, hc,
        opOfJson_ofOpRecord, array, Json.mapM_map_eq_ok Ref.ofJson_toJson,
        hcot]
      rfl
  | «assert» holds value port message =>
      have hh : field "node" "holds" (Std.TreeMap.Raw.ofList [
          ("holds", holds.toJson), ("value", value.toJson), ("port", Port.toJson port),
          ("message", Json.str message)] compare) = .ok holds.toJson :=
        field_ofList (by simp) (by simp)
      have hv : field "node" "value" (Std.TreeMap.Raw.ofList [
          ("holds", holds.toJson), ("value", value.toJson), ("port", Port.toJson port),
          ("message", Json.str message)] compare) = .ok value.toJson :=
        field_ofList (by simp) (by simp)
      have hp : field "node" "port" (Std.TreeMap.Raw.ofList [
          ("holds", holds.toJson), ("value", value.toJson), ("port", Port.toJson port),
          ("message", Json.str message)] compare) = .ok (Port.toJson port) :=
        field_ofList (by simp) (by simp)
      have hm : field "node" "message" (Std.TreeMap.Raw.ofList [
          ("holds", holds.toJson), ("value", value.toJson), ("port", Port.toJson port),
          ("message", Json.str message)] compare) = .ok (Json.str message) :=
        field_ofList (by simp) (by simp)
      simp (disch := simp) only [Program.Step.toJson, Program.Step.ofJson, Json.mkObj, object,
        toList_ofList_singleton, exactObject_ofList, bind, Except.bind, hh, hv, hp, hm,
        Ref.ofJson_toJson, Port.ofJson_toJson, string]
      rfl

/-- A step of an artifact: a typed step and, at a constant step, the entries of its tensor in
row-major order, each encoded as a natural number (as `PortType.decode` reads them), none at every
other step. -/
structure Artifact.Step where
  /-- The typed step. -/
  typed : Program.Typed
  /-- The encoded entries of a constant step's tensor. -/
  words : Option (Array Nat)
  deriving DecidableEq, Repr

/-- A typed program with the data of its constants: a graph of artifact steps, and the names of
its steps (`IR.Names`), none by default. Nothing that loads or runs an artifact reads the names. -/
structure Artifact extends Graph Artifact.Step where
  /-- The names of the steps, by position. -/
  names : Names := {}
  deriving DecidableEq, Repr

/-- The program of an artifact: its typed steps and its outputs. -/
def Artifact.program (a : Artifact) : Program := ⟨⟨a.nodes.map (·.typed), a.outputs⟩⟩

/-- The JSON of a step's encoded entries: their array, or null. -/
def wordsToJson : Option (Array Nat) → Json
  | some words => Lean.toJson words.toList
  | none => .null

/-- The encoded entries of the step `s`: null, an array of words (the JSON `wordsToJson` writes),
or, at a constant step, the name of an entry of `tensors` that holds the constant's type
(`Tensors.words`). -/
def wordsOfJson (s : Program.Typed) (json : Json) (tensors : Tensors := ∅) :
    Except String (Option (Array Nat)) :=
  match json, s.step with
  | .null, _ => pure none
  | .str name, .node (.const port) =>
      some <$> tensors.words "artifact.constants" (Program.PortType.ofPort s.scalar port)
        (.str name)
  | json, _ => some <$> nats "artifact.constants" json

/-- Decoding the JSON of a step's encoded entries returns them, whatever the step and the
tensors. -/
theorem wordsOfJson_wordsToJson (s : Program.Typed) (w : Option (Array Nat))
    (tensors : Tensors := ∅) : wordsOfJson s (wordsToJson w) tensors = .ok w := by
  cases w with
  | none => rfl
  | some words =>
      simp only [wordsToJson, toJson_list, wordsOfJson]
      rw [← toJson_list, nats_toJson]
      rfl

/-- An artifact's step from its entries of the columns `nodes` (decoded), `scalars` (decoded) and
`constants`, with its encoded entries read by `wordsOfJson`. -/
def Artifact.Step.ofColumns (tensors : Tensors) :
    (Program.Step × Option DType) × Json → Except String Artifact.Step
  | ((step, scalar), json) => do pure ⟨⟨step, scalar⟩, ← wordsOfJson ⟨step, scalar⟩ json tensors⟩

/-- The members of the JSON of an artifact without its names: the format name and the columns of
its steps, each step, its scalar (`scalarToJson`) and its encoded entries or null
(`wordsToJson`). -/
def Artifact.columns (a : Artifact) : List (String × Json) :=
  [("format", Json.str formatName),
    ("nodes", Json.arr ((a.nodes.map (·.typed.step)).map Program.Step.toJson)),
    ("outputs", Json.arr (a.outputs.map Ref.toJson)),
    ("scalars", Json.arr ((a.nodes.map (·.typed.scalar)).map scalarToJson)),
    ("constants", Json.arr ((a.nodes.map (·.words)).map wordsToJson))]

/-- The JSON of an artifact: `{"format": "torchlean.ir", "nodes": [...], "outputs": [...],
"scalars": [...], "constants": [...]}` (`Artifact.columns`), with `"names"` (`Names.toJson`) only
where the artifact has names, so an artifact without names is written as before. -/
def Artifact.toJson (a : Artifact) : Json :=
  Json.mkObj (a.columns ++ if a.names.entries.isEmpty then [] else [("names", a.names.toJson)])

/-- The columns of steps, paired by position, read back as the steps. -/
theorem Artifact.Step.mapM_ofColumns (nodes : Array Artifact.Step) (tensors : Tensors) :
    (((nodes.map (·.typed.step)).zip (nodes.map (·.typed.scalar))).zip
      ((nodes.map (·.words)).map wordsToJson)).mapM (Artifact.Step.ofColumns tensors) =
        .ok nodes := by
  have h : ((nodes.map (·.typed.step)).zip (nodes.map (·.typed.scalar))).zip
      ((nodes.map (·.words)).map wordsToJson) =
        nodes.map fun s => ((s.typed.step, s.typed.scalar), wordsToJson s.words) := by
    apply Array.ext <;> simp
  rw [h]
  refine Json.mapM_map_eq_ok (fun s => ?_) nodes
  simp only [Artifact.Step.ofColumns, wordsOfJson_wordsToJson]
  rfl

/-- The keys of the JSON of an artifact, with `"names"` where `named`. -/
def Artifact.keys (named : Bool) : List String :=
  ["format", "nodes", "outputs", "scalars", "constants"] ++ if named then ["names"] else []

/-- The artifact of the JSON `Artifact.toJson` writes, rejected where its columns have different
lengths, with each constant named by an entry of `tensors` read from it at the constant's type
(`wordsOfJson`). An object
without `"names"` has no names. Decoding is structural: nothing else is checked against the steps
(`Artifact.load` checks, and reads no names). -/
def Artifact.ofJson (json : Json) (tensors : Tensors := ∅) : Except String Artifact := do
  let named := (← object "artifact" json).contains "names"
  let o ← exactObject "artifact" (Artifact.keys named) json
  let name ← string "artifact.format" (← field "artifact" "format" o)
  unless name = formatName do throw s!"IR import: format {name}, not {formatName}"
  let nodes ← (← array "artifact.nodes" (← field "artifact" "nodes" o)).mapM Program.Step.ofJson
  let outputs ← (← array "artifact.outputs" (← field "artifact" "outputs" o)).mapM Ref.ofJson
  let scalars ← (← array "artifact.scalars" (← field "artifact" "scalars" o)).mapM scalarOfJson
  let constants ← array "artifact.constants" (← field "artifact" "constants" o)
  unless scalars.size = nodes.size ∧ constants.size = nodes.size do
    throw s!"IR import: {nodes.size} nodes, {scalars.size} scalars and {constants.size} word \
      entries"
  let steps ← ((nodes.zip scalars).zip constants).mapM (Artifact.Step.ofColumns tensors)
  let names ← if named then field "artifact" "names" o >>= Names.ofJson else pure {}
  pure { nodes := steps, outputs, names }

/-- An object whose members are those of an artifact's columns and, exactly where it holds
`"names"`, the JSON of the artifact's names, decodes to the artifact, whatever the tensors. -/
theorem Artifact.ofJson_members (a : Artifact) {tensors : Tensors} {l : List (String × Json)}
    {named : Bool}
    (hd : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq))
    (hmem : ∀ {k v}, (k, v) ∈ a.columns → (k, v) ∈ l)
    (hkeys : l.map Prod.fst = Artifact.keys named)
    (hnames : (if named then field "artifact" "names" (Std.TreeMap.Raw.ofList l compare) >>=
      Names.ofJson else pure {}) = (.ok a.names : Except String Names)) :
    Artifact.ofJson (.obj (Std.TreeMap.Raw.ofList l compare)) tensors = .ok a := by
  rcases a with ⟨⟨nodes, outputs⟩, names⟩
  have hf {k : String} {v : Json} (h : (k, v) ∈ Artifact.columns ⟨⟨nodes, outputs⟩, names⟩) :
      field "artifact" k (Std.TreeMap.Raw.ofList l compare) = .ok v :=
    field_ofList hd (hmem h)
  have hc : (Std.TreeMap.Raw.ofList l compare).contains "names" = named := by
    rw [Std.TreeMap.Raw.contains_ofList, hkeys]
    cases named <;> simp [Artifact.keys]
  simp only [Artifact.ofJson, object, hc, exactObject_ofList hd hkeys, bind, Except.bind,
    hf (k := "format") (v := Json.str formatName) (by simp [Artifact.columns]),
    hf (k := "nodes") (v := Json.arr ((nodes.map (·.typed.step)).map Program.Step.toJson))
      (by simp [Artifact.columns]),
    hf (k := "outputs") (v := Json.arr (outputs.map Ref.toJson)) (by simp [Artifact.columns]),
    hf (k := "scalars") (v := Json.arr ((nodes.map (·.typed.scalar)).map scalarToJson))
      (by simp [Artifact.columns]),
    hf (k := "constants") (v := Json.arr ((nodes.map (·.words)).map wordsToJson))
      (by simp [Artifact.columns]),
    string, array, Json.mapM_map_eq_ok Program.Step.ofJson_toJson,
    Json.mapM_map_eq_ok Ref.ofJson_toJson, Json.mapM_map_eq_ok scalarOfJson_scalarToJson,
    Artifact.Step.mapM_ofColumns]
  simp only [↓reduceIte, Array.size_map, and_self]
  cases named
  · simp only [Bool.false_eq_true, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hnames ⊢
    subst hnames
    rfl
  · simp only [↓reduceIte] at hnames ⊢
    rcases hfn : field "artifact" "names" (Std.TreeMap.Raw.ofList l compare) with e | v <;>
      simp only [hfn, bind, Except.bind, reduceCtorEq] at hnames ⊢
    rw [hnames]
    rfl

/-- Decoding the JSON of any artifact returns it, whatever the tensors. -/
theorem Artifact.ofJson_toJson (a : Artifact) (tensors : Tensors := ∅) :
    Artifact.ofJson a.toJson tensors = .ok a := by
  unfold Artifact.toJson Json.mkObj
  by_cases h : a.names.entries.isEmpty
  · simp only [h, ↓reduceIte, List.append_nil]
    refine Artifact.ofJson_members a (named := false) (by simp [Artifact.columns]) id
      (by simp [Artifact.columns, Artifact.keys]) ?_
    rcases a with ⟨g, ⟨es⟩⟩
    simp only [Array.isEmpty_iff] at h
    subst h; rfl
  · simp only [h, Bool.false_eq_true, ↓reduceIte]
    have hd : (a.columns ++ [("names", a.names.toJson)]).Pairwise
        (fun a b => ¬ compare a.1 b.1 = .eq) := by simp [Artifact.columns]
    refine Artifact.ofJson_members a (named := true) hd (List.mem_append_left _)
      (by simp [Artifact.columns, Artifact.keys]) ?_
    have hf : field "artifact" "names" (Std.TreeMap.Raw.ofList
        (a.columns ++ [("names", a.names.toJson)]) compare) = .ok a.names.toJson :=
      field_ofList hd (by simp)
    rw [hf]
    exact Names.ofJson_toJson _

/-- The tensor of a typed port from its encoded entries in row-major order. At a value, frozen or
detached port each entry is an interchange word of the port's scalar type, decoded by `R.read`
(for a floating-point type, its bit representation); at a Boolean port it is zero or one; at an
integer port it is a bit pattern below `2 ^ width`, as the shift by the width tells
(`Numeric.shiftRight_eq_zero_iff`); and at an index port each entry takes `bounds.length` components
(component `k` of entry `j` at position `j * bounds.length + k`), each below its bound. A count that
does not match the shape is an error. -/
def Program.PortType.decode (R : Program.Machine) : (t : Program.PortType) → Array Nat →
    Except String (t.Carrier R)
  | ⟨⟨.value, s⟩, some d⟩, words | ⟨⟨.frozen, s⟩, some d⟩, words
  | ⟨⟨.detached, s⟩, some d⟩, words =>
      letI := R.storage d
      do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      Tensor.generateFlatM s fun j => R.read d words[j.val]!
  | ⟨⟨.value, _⟩, none⟩, _ | ⟨⟨.frozen, _⟩, none⟩, _ | ⟨⟨.detached, _⟩, none⟩, _ =>
      throw "IR artifact: a value port without a scalar"
  | ⟨⟨.bool, s⟩, _⟩, words => do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      Tensor.generateFlatM s fun j => match words[j.val]! with
        | 0 => pure false
        | 1 => pure true
        | _ => throw "IR artifact: a Boolean word is zero or one"
  | ⟨⟨.integer _ width, s⟩, _⟩, words => do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      Tensor.generateFlatM s fun j =>
        if h : words[j.val]! >>> width = 0 then pure (BitVec.ofNatLT _ (shiftRight_eq_zero_iff.1 h))
        else throw "IR artifact: a word exceeds its integer width"
  | ⟨⟨.index bounds, s⟩, _⟩, words => do
      unless words.size = s.size * bounds.length do
        throw "IR artifact: the component count does not match the index tensor"
      Tensor.generateFlatM s fun j =>
        Port.IndexTuple.ofComponents bounds fun k => (words[j.val * bounds.length + k]! : Int)

/-- The checks of `PortType.decode .reference` on the encoded entries of a tensor, without decoding
them: the count, as `decode` checks it, and each entry against the bound of the port's type,
computed once per tensor: `Reference.wordBound` at a value, frozen or detached port, 2 at a Boolean
port and `2 ^ width` at an integer port. A word out of bounds gives `decode`'s error. An index
port, whose components each have their own bound, is decoded. -/
def Program.PortType.checkWords : (t : Program.PortType) → Array Nat → Except String Unit
  | ⟨⟨.value, s⟩, some d⟩, words | ⟨⟨.frozen, s⟩, some d⟩, words
  | ⟨⟨.detached, s⟩, some d⟩, words => do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      unless words.isEmpty do
        let bound ← Reference.wordBound d
        if let some word := words.find? (bound ≤ ·) then discard (Reference.read d word)
  | ⟨⟨.value, _⟩, none⟩, _ | ⟨⟨.frozen, _⟩, none⟩, _ | ⟨⟨.detached, _⟩, none⟩, _ =>
      throw "IR artifact: a value port without a scalar"
  | ⟨⟨.bool, s⟩, _⟩, words => do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      unless words.all (· < 2) do throw "IR artifact: a Boolean word is zero or one"
  | ⟨⟨.integer _ width, s⟩, _⟩, words => do
      unless words.size = s.size do
        throw "IR artifact: the word count does not match the tensor shape"
      let bound := 2 ^ width
      unless words.all (· < bound) do throw "IR artifact: a word exceeds its integer width"
  | t@⟨⟨.index _, _⟩, _⟩, words => discard (t.decode .reference words)

/-- The words `PortType.checkWords` accepts are words that `PortType.decode .reference` reads. -/
theorem Program.PortType.decode_of_checkWords {t : Program.PortType} {words : Array Nat}
    (h : t.checkWords words = .ok ()) : (t.decode .reference words).isOk = true := by
  have hmem (s : Shape) (hs : words.size = s.size) (j : Fin s.size) : words[j.val]! ∈ words := by
    rw [getElem!_pos words j.val (by omega)]
    exact Array.getElem_mem _
  have hfail {α : Type} {m : String} {x : Except String α} (hx : x = .error m) :
      (discard x : Except String Unit) ≠ .ok () := by
    subst hx; simp [discard, Functor.mapConst, Except.map]
  rcases t with ⟨⟨kind, s⟩, d⟩
  cases kind with
  | scalar role =>
      cases d with
      | none => cases role <;> simp [checkWords, throw, throwThe, MonadExceptOf.throw] at h
      | some d =>
          cases role <;>
          · by_cases hs : words.size = s.size
            swap
            · simp [checkWords, hs, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
            simp only [decode, hs, ↓reduceIte]
            refine @Tensor.generateFlatM_isOk_of_forall _ _ (Machine.reference.storage d) _ _
              fun j => ?_
            have hw := hmem s hs j
            by_cases he : words.isEmpty = true
            · simp only [Array.isEmpty_iff] at he
              simp [he] at hw
            cases hb : Reference.wordBound d with
            | error e =>
                simp [checkWords, hs, he, hb, bind, Except.bind] at h
            | ok bound =>
                cases hf : words.find? (bound ≤ ·) with
                | some word =>
                    have hw' := Array.find?_some hf
                    have hr : (Reference.read d word).isOk = false := by
                      cases hr' : (Reference.read d word).isOk
                      · rfl
                      · obtain ⟨b, hb', hlt⟩ := Reference.read_isOk.1 hr'
                        rw [hb] at hb'; cases hb'; simp at hw'; omega
                    cases hr' : Reference.read d word with
                    | error e =>
                        simp only [checkWords, hs, he, hb, hf, ↓reduceIte, bind, Except.bind,
                          Bool.false_eq_true] at h
                        exact absurd h (hfail hr')
                    | ok v => rw [hr'] at hr; cases hr
                | none =>
                    have hlt : words[j.val]! < bound := by
                      have := Array.find?_eq_none.1 hf _ hw
                      simpa using this
                    exact Reference.read_isOk.2 ⟨bound, hb, hlt⟩
  | bool =>
      by_cases hs : words.size = s.size
      swap
      · simp [checkWords, hs, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
      cases hall : words.all (· < 2) with
      | false => simp_all [checkWords, throw, throwThe, MonadExceptOf.throw]
      | true =>
          simp only [decode, hs, ↓reduceIte, pure, Except.pure]
          apply Tensor.generateFlatM_isOk_of_forall
          intro j
          have hlt : words[j.val]! < 2 := by
            have := Array.all_eq_true_iff_forall_mem.1 hall _ (hmem s hs j)
            simpa using this
          generalize words[j.val]! = w at hlt
          rcases w with _ | _ | w
          · rfl
          · rfl
          · omega
  | integer signed width =>
      by_cases hs : words.size = s.size
      swap
      · simp [checkWords, hs, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
      cases hall : words.all (· < 2 ^ width) with
      | false => simp_all [checkWords, throw, throwThe, MonadExceptOf.throw]
      | true =>
          simp only [decode, hs, ↓reduceIte, pure, Except.pure]
          apply Tensor.generateFlatM_isOk_of_forall
          intro j
          have hlt : words[j.val]! < 2 ^ width := by
            have := Array.all_eq_true_iff_forall_mem.1 hall _ (hmem s hs j)
            simpa using this
          have hshift : words[j.val]! >>> width = 0 := shiftRight_eq_zero_iff.2 hlt
          simp [hshift, Except.isOk, Except.toBool]
  | index bounds =>
      cases hd : decode .reference ⟨⟨.index bounds, s⟩, d⟩ words with
      | error e =>
          simp only [checkWords] at h
          exact absurd h (hfail hd)
      | ok x => rfl

/-- The program of an artifact and its payload under `R` for a program that runs on `device`, the
custom operations and calls taken from `env`. The checks run in this order: (1) the program passes
`Program.check R`; (2) step by step, a constant step has words that `PortType.decode` reads at its
type and no other step has words, a custom step has an operation registered under its name with the
step's scalar, input shapes and output shape, and a call has an implementation registered under its
name with exactly the declared signature and result type; (3) the payload passes `Payload.check`. -/
def Artifact.load (R : Program.Machine) (env : Program.Env R) (a : Artifact)
    (device : Backend.Device := .cpu) : Except String (Program × Program.Payload R) := do
  let p := a.program
  p.check R
  let contents ← a.nodes.mapIdxM fun i s => do
    match s.typed.step, s.words with
    | .node (.const port), some words =>
        let t := Program.PortType.ofPort s.typed.scalar port
        let tensor ← (t.decode R words).mapError (s!"IR artifact: step {i}: " ++ ·)
        pure (.const ⟨t, tensor⟩)
    | .node (.const _), none => throw s!"IR artifact: step {i}: a constant without words"
    | _, some _ => throw s!"IR artifact: step {i}: words for a step that reads no constant"
    | .node (.op ⟨_, _, .custom name inputs output⟩ _), none =>
        let some c := env.custom name
          | throw s!"IR artifact: step {i}: no operation registered for the custom operator {name}"
        unless some c.scalar = s.typed.scalar && c.inputs = inputs && c.output = output do
          throw s!"IR artifact: step {i}: {name} is registered at another scalar or interface"
        pure (.custom c)
    | .call name _ signature port, none =>
        let some c := env.call name
          | throw s!"IR artifact: step {i}: no implementation registered for {name}"
        unless c.inputs = signature && c.output = Program.PortType.ofPort s.typed.scalar port do
          throw s!"IR artifact: step {i}: {name} is registered with another signature"
        pure (.call c)
    | _, none => pure .none
  let P : Program.Payload R := ⟨contents, device⟩
  P.check p
  pure (p, P)

/-- An artifact that `Artifact.load` accepts gives back its own program, which passes
`Program.check R`, with a payload that passes `Payload.check` on it. -/
theorem Artifact.load_ok {R : Program.Machine} {env : Program.Env R} {a : Artifact}
    {device : Backend.Device} {p : Program} {P : Program.Payload R}
    (h : a.load R env device = .ok (p, P)) :
    p = a.program ∧ p.check R = .ok () ∧ P.check p = .ok () := by
  unfold Artifact.load at h
  obtain ⟨⟨⟩, hc, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨contents, -, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨⟨⟩, hP, h⟩ := Except.bind_eq_ok_iff.1 h
  cases h
  exact ⟨rfl, hc, hP⟩

/-- The checks of `Artifact.load` at the reference runtime with no registered custom operations or
calls, without decoding the constants: (1) the program passes `Program.check .reference`; (2) step
by step, a constant step has words that `PortType.checkWords` accepts at its type, so that
`PortType.decode .reference` reads them (`PortType.decode_of_checkWords`), no other step has words,
and no step is a custom operation or a call, which the empty registry has none of. The errors are
those of `Artifact.load`. It returns the artifact's program. -/
def Artifact.loadProgram (a : Artifact) : Except String Program := do
  let p := a.program
  p.check .reference
  a.nodes.size.forM fun i _ => do
    let s := a.nodes[i]
    match s.typed.step, s.words with
    | .node (.const port), some words =>
        ((Program.PortType.ofPort s.typed.scalar port).checkWords words).mapError
          (s!"IR artifact: step {i}: " ++ ·)
    | .node (.const _), none => throw s!"IR artifact: step {i}: a constant without words"
    | _, some _ => throw s!"IR artifact: step {i}: words for a step that reads no constant"
    | .node (.op ⟨_, _, .custom name _ _⟩ _), none =>
        throw s!"IR artifact: step {i}: no operation registered for the custom operator {name}"
    | .call name _ _ _, none =>
        throw s!"IR artifact: step {i}: no implementation registered for {name}"
    | _, none => pure ()
  pure p

/-- The program `Artifact.loadProgram` returns is the artifact's, and it passes
`Program.check .reference`. -/
theorem Artifact.loadProgram_ok {a : Artifact} {p : Program} (h : a.loadProgram = .ok p) :
    p = a.program ∧ p.check .reference = .ok () := by
  unfold Artifact.loadProgram at h
  obtain ⟨⟨⟩, hc, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨⟨⟩, -, h⟩ := Except.bind_eq_ok_iff.1 h
  cases h
  exact ⟨rfl, hc⟩

/-- The element type, shape and complete words of a value under the reference runtime: its
entries (`Program.Value.entries`) written by `Reference.write`, so a binary value keeps its
signed zeros and NaN payloads and an integer value its two's-complement words. -/
def Program.Value.words (v : IR.Program.Value .reference) :
    Except String (DType × Shape × Array Nat) := do
  let ⟨d, s, y⟩ ← v.entries
  let entries := @Tensor.toArray _
    (IR.Program.Machine.reference.entryStorage d) s y
  pure (d, s, ← entries.mapM fun x =>
    Reference.write d (cast (IR.Program.entry_reference d) x))

/-- The entries of a value are of its element type and its port's shape. -/
theorem Program.Value.entries_eq_ok {R : IR.Program.Machine} {v : IR.Program.Value R}
    {e : Σ d : DType, Σ s : Shape, @Tensor (IR.Program.Entry R.Carrier d) s (R.entryStorage d)}
    (h : v.entries = .ok e) : v.type.dtype? = some e.1 ∧ v.type.port.shape = e.2.1 := by
  obtain ⟨⟨⟨k, s⟩, sc⟩, x⟩ := v
  cases k with
  | bool =>
      simp only [IR.Program.Value.entries, pure, Except.pure, Except.ok.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  | integer signed width =>
      simp only [IR.Program.Value.entries, pure, Except.pure, Except.ok.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  | index bounds => simp [IR.Program.Value.entries, throw, throwThe, MonadExceptOf.throw] at h
  | scalar role =>
      cases sc with
      | none =>
          cases role <;>
            simp [IR.Program.Value.entries, throw, throwThe, MonadExceptOf.throw] at h
      | some d =>
          cases role <;>
          · simp only [IR.Program.Value.entries] at h
            split at h
            · simp only [pure, Except.pure, Except.ok.injEq] at h
              subst h
              exact ⟨rfl, rfl⟩
            · simp [throw, throwThe, MonadExceptOf.throw] at h

/-- A value of index tuples has no entries, so no words. -/
theorem Program.Value.words_index {v : IR.Program.Value .reference} {bounds : List Nat}
    (hk : v.type.port.kind = .index bounds) {r : DType × Shape × Array Nat}
    (h : v.words = .ok r) : False := by
  obtain ⟨⟨⟨k, s⟩, sc⟩, x⟩ := v
  simp only at hk
  subst hk
  simp [Program.Value.words, IR.Program.Value.entries, throw, throwThe, MonadExceptOf.throw,
    bind, Except.bind] at h

/-- An array that a map into `Except` turns into `ys` has the size of `ys`. -/
private theorem size_of_mapM_eq_ok {α β ε : Type} {f : α → Except ε β} {xs : Array α}
    {ys : Array β} (h : xs.mapM f = .ok ys) : ys.size = xs.size := by
  rw [Array.mapM_eq_mapM_toList] at h
  cases hl : xs.toList.mapM f with
  | error e => simp [hl, Functor.map, Except.map] at h
  | ok l =>
      simp only [hl, Functor.map, Except.map, Except.ok.injEq] at h
      subst h
      simpa using (List.mapM_eq_ok_iff_forall₂.1 hl).length_eq.symm

/-- **The words of a value are of its element type and shape**, one word per entry. -/
theorem Program.Value.words_eq_ok {v : IR.Program.Value .reference} {d : DType} {s : Shape}
    {a : Array Nat} (h : v.words = .ok (d, s, a)) :
    v.type.dtype? = some d ∧ v.type.port.shape = s ∧ a.size = Shape.size s := by
  unfold Program.Value.words at h
  obtain ⟨⟨d', s', y⟩, he, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨ws, hws, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl⟩ := h
  obtain ⟨hd, hs⟩ := Program.Value.entries_eq_ok he
  exact ⟨hd, hs, (size_of_mapM_eq_ok hws).trans
    (@Tensor.toArray_size _ (IR.Program.Machine.reference.entryStorage _) _ _)⟩

/-- The scalar of the step of a graph node at the element type `d`: `d` at a node with a value,
frozen or detached port, and none at a node of Boolean, integer or index ports only, as
`Program.checkScalar` asks. -/
def Artifact.nodeScalar (d : DType) (n : Node) : Option DType :=
  if (Program.Step.node n).ports.any (·.kind.isScalar) then some d else none

/-- The artifact of a graph at the element type `d` of the reference runtime: every node a step,
at `d` where it has a value, frozen or detached port (`nodeScalar`), and every constant written as
the words of its value (`Program.Value.words`). A custom node, a constant without a value or of
another port, and a constant without words, such as one of index tuples, are refused with the
node's id. -/
def Artifact.ofGraph (g : Graph) (d : DType)
    (payload : @Payload (Reference.Carrier d) (Reference.storage d)) : Except String Artifact :=
  letI := Reference.storage d
  do
  let words ← g.nodes.mapIdxM fun i n => match n with
    | .const port => do
        let some c := payload.const? i
          | throw s!"IR artifact: node {i}: a constant without a value"
        unless c.1 == port do throw s!"IR artifact: node {i}: a constant of another port"
        let (_, _, w) ← (Program.Value.ofErased (R := .reference) (some d) c).words
        pure (some w)
    | .op ⟨_, _, .custom name _ _⟩ _ =>
        throw s!"IR artifact: node {i}: the custom operation {name} has no step at a scalar"
    | _ => pure none
  pure { nodes := g.nodes.mapIdx fun i n => ⟨⟨.node n, Artifact.nodeScalar d n⟩, words[i]?.join⟩,
         outputs := g.outputs }

/-- **The program of the artifact of a graph is that graph at `d`**, where some node has a value,
frozen or detached port (`Program.graph?` of a graph of Boolean, integer and index steps only gives
no scalar). -/
theorem Artifact.program_graph?_ofGraph {g : Graph} {d : DType}
    {payload : @Payload (Reference.Carrier d) (Reference.storage d)} {a : Artifact}
    (h : Artifact.ofGraph g d payload = .ok a)
    (hv : g.nodes.any (fun n => (Program.Step.node n).ports.any (·.kind.isScalar)) = true) :
    a.program.graph? = some (g, some d) := by
  obtain ⟨nodes, outputs⟩ := g
  unfold Artifact.ofGraph at h
  obtain ⟨words, -, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [pure, Except.pure, Except.ok.injEq] at h
  subst h
  have hnodes : ((nodes.mapIdx fun i n =>
      (⟨⟨.node n, Artifact.nodeScalar d n⟩, words[i]?.join⟩ : Artifact.Step)).map (·.typed)) =
      nodes.map fun n => (⟨.node n, Artifact.nodeScalar d n⟩ : Program.Typed) := by
    apply Array.ext <;> simp
  have hsteps : ∀ l : List Node, (l.map Program.Step.node).mapM Program.Step.node? = some l := by
    intro l
    induction l with
    | nil => rfl
    | cons n l ih => simp [List.mapM_cons, Program.Step.node?, ih]
  have hd : ∀ e ∈ nodes.toList.filterMap (Artifact.nodeScalar d), e = d := by
    intro e he
    obtain ⟨n, -, hn⟩ := List.mem_filterMap.1 he
    unfold Artifact.nodeScalar at hn
    split at hn
    · exact (Option.some.inj hn).symm
    · cases hn
  have hne : nodes.toList.filterMap (Artifact.nodeScalar d) ≠ [] := by
    rw [← Array.any_toList] at hv
    obtain ⟨n, hn, hp⟩ := List.any_eq_true.1 hv
    refine List.ne_nil_of_mem (a := d) (List.mem_filterMap.2 ⟨n, hn, ?_⟩)
    simp [Artifact.nodeScalar, hp]
  unfold Program.graph?
  simp only [Artifact.program, hnodes, Array.toList_map, List.map_map, Function.comp_def,
    hsteps, Option.bind_eq_bind, Option.bind_some]
  obtain ⟨e, l, hl⟩ := List.exists_cons_of_ne_nil hne
  have he : e = d := hd e (by rw [hl]; exact List.mem_cons_self)
  subst he
  simp only [List.filterMap_map, Function.comp_def] at hl ⊢
  rw [hl]
  simpa using fun x hx => hd x (hl ▸ List.mem_cons_of_mem e hx)

/-- The version of the flow wire format (`FlowArtifact`), which `FlowArtifact.ofJson` requires. -/
def Flow.formatVersion : Nat := 1

mutual

/-- The JSON of a flow, each block `b` as `block b`: `["block", B]`, `["skip"]`, `["seq", F, G]`,
`["cond", F, ...]` with one flow per branch, `["scan", n, F]` and `["while", T, F]`. -/
def Flow.toJson {β : Type} (block : β → Json) : Flow β → Json
  | .block b => .arr ⟨[.str "block", block b]⟩
  | .skip => .arr ⟨[.str "skip"]⟩
  | .seq f g => .arr ⟨[.str "seq", Flow.toJson block f, Flow.toJson block g]⟩
  | .cond fs => .arr ⟨.str "cond" :: Flow.branchesToJson block fs⟩
  | .scan n body => .arr ⟨[.str "scan", Lean.toJson n, Flow.toJson block body]⟩
  | .whileLoop test body =>
      .arr ⟨[.str "while", Flow.toJson block test, Flow.toJson block body]⟩

/-- The JSON of each branch of a `cond`. -/
def Flow.branchesToJson {β : Type} (block : β → Json) : List (Flow β) → List Json
  | [] => []
  | f :: fs => Flow.toJson block f :: Flow.branchesToJson block fs

end

mutual

/-- The flow of the JSON `Flow.toJson` writes, each block read by `block`. -/
def Flow.ofJson {β : Type} (block : Json → Except String β) : Json → Except String (Flow β)
  | .arr ⟨[.str "block", b]⟩ => do pure (.block (← block b))
  | .arr ⟨[.str "skip"]⟩ => pure .skip
  | .arr ⟨[.str "seq", f, g]⟩ => do pure (.seq (← Flow.ofJson block f) (← Flow.ofJson block g))
  | .arr ⟨.str "cond" :: fs⟩ => do pure (.cond (← Flow.branchesOfJson block fs))
  | .arr ⟨[.str "scan", n, body]⟩ => do
      pure (.scan (← nat "flow.scan" n) (← Flow.ofJson block body))
  | .arr ⟨[.str "while", test, body]⟩ => do
      pure (.whileLoop (← Flow.ofJson block test) (← Flow.ofJson block body))
  | _ => throw "IR import: a flow is an array of its form's name and its parts"
termination_by structural json => json

/-- The branches of a `cond` from their JSON. -/
def Flow.branchesOfJson {β : Type} (block : Json → Except String β) :
    List Json → Except String (List (Flow β))
  | [] => pure []
  | f :: fs => do pure ((← Flow.ofJson block f) :: (← Flow.branchesOfJson block fs))
termination_by structural fs => fs

end

mutual

/-- Decoding the JSON of a flow returns it, where decoding the JSON of each block returns it. -/
theorem Flow.ofJson_toJson {β : Type} {block : β → Json} {read : Json → Except String β}
    (h : ∀ b, read (block b) = .ok b) : ∀ f : Flow β, Flow.ofJson read (f.toJson block) = .ok f
  | .block b => by simp [Flow.toJson, Flow.ofJson, h, bind, Except.bind, pure, Except.pure]
  | .skip => rfl
  | .seq f g => by
      simp [Flow.toJson, Flow.ofJson, Flow.ofJson_toJson h f, Flow.ofJson_toJson h g, bind,
        Except.bind, pure, Except.pure]
  | .cond fs => by
      simp [Flow.toJson, Flow.ofJson, Flow.branchesOfJson_branchesToJson h fs, bind, Except.bind,
        pure, Except.pure]
  | .scan n body => by
      simp [Flow.toJson, Flow.ofJson, Flow.ofJson_toJson h body, nat_toJson, NatPolicy.admits,
        bind, Except.bind, pure, Except.pure]
  | .whileLoop test body => by
      simp [Flow.toJson, Flow.ofJson, Flow.ofJson_toJson h test, Flow.ofJson_toJson h body, bind,
        Except.bind, pure, Except.pure]

/-- Decoding the JSON of a `cond`'s branches returns them. -/
theorem Flow.branchesOfJson_branchesToJson {β : Type} {block : β → Json}
    {read : Json → Except String β} (h : ∀ b, read (block b) = .ok b) :
    ∀ fs : List (Flow β), Flow.branchesOfJson read (Flow.branchesToJson block fs) = .ok fs
  | [] => rfl
  | f :: fs => by
      simp [Flow.branchesToJson, Flow.branchesOfJson, Flow.ofJson_toJson h f,
        Flow.branchesOfJson_branchesToJson h fs, bind, Except.bind, pure, Except.pure]

end

/-- A typed program with branches and loops: a flow (`IR.Flow`) of artifacts, each run on the
state as its arguments, and the fuel of its loops, the most iterations each `whileLoop` runs each
time it is entered (`Flow.eval`). -/
structure FlowArtifact where
  /-- The flow of artifacts. -/
  flow : Flow Artifact
  /-- The fuel of its loops. -/
  fuel : Nat

/-- The JSON of a flow artifact: `{"format": "torchlean.ir", "version": 1, "fuel": n,
"flow": F}`, with the flow version `Flow.formatVersion` and each block of `F` an artifact's JSON
(`Artifact.toJson`). -/
def FlowArtifact.toJson (a : FlowArtifact) : Json :=
  Json.mkObj [("format", Json.str formatName), ("version", Lean.toJson Flow.formatVersion),
    ("fuel", Lean.toJson a.fuel), ("flow", a.flow.toJson Artifact.toJson)]

/-- The flow artifact of the JSON `FlowArtifact.toJson` writes, of flow version
`Flow.formatVersion` only, with each constant named by an entry of `tensors` read from it.
Decoding is structural, as for `Artifact.ofJson`. -/
def FlowArtifact.ofJson (json : Json) (tensors : Tensors := ∅) : Except String FlowArtifact := do
  let o ← exactObject "artifact" ["format", "version", "fuel", "flow"] json
  let name ← string "artifact.format" (← field "artifact" "format" o)
  unless name = formatName do throw s!"IR import: format {name}, not {formatName}"
  let version ← nat "artifact.version" (← field "artifact" "version" o)
  unless version = Flow.formatVersion do
    throw s!"IR import: flow version {version}, not {Flow.formatVersion}"
  let fuel ← nat "artifact.fuel" (← field "artifact" "fuel" o)
  pure ⟨← Flow.ofJson (Artifact.ofJson · tensors) (← field "artifact" "flow" o), fuel⟩

/-- Decoding the JSON of any flow artifact returns it, whatever the tensors. -/
theorem FlowArtifact.ofJson_toJson (a : FlowArtifact) (tensors : Tensors := ∅) :
    FlowArtifact.ofJson a.toJson tensors = .ok a := by
  rcases a with ⟨flow, fuel⟩
  have hf : field "artifact" "format" (Std.TreeMap.Raw.ofList [("format", Json.str formatName),
      ("version", Lean.toJson Flow.formatVersion), ("fuel", Lean.toJson fuel),
      ("flow", flow.toJson Artifact.toJson)] compare) = .ok (Json.str formatName) :=
    field_ofList (by simp) (by simp)
  have hv : field "artifact" "version" (Std.TreeMap.Raw.ofList [("format", Json.str formatName),
      ("version", Lean.toJson Flow.formatVersion), ("fuel", Lean.toJson fuel),
      ("flow", flow.toJson Artifact.toJson)] compare) = .ok (Lean.toJson Flow.formatVersion) :=
    field_ofList (by simp) (by simp)
  have hu : field "artifact" "fuel" (Std.TreeMap.Raw.ofList [("format", Json.str formatName),
      ("version", Lean.toJson Flow.formatVersion), ("fuel", Lean.toJson fuel),
      ("flow", flow.toJson Artifact.toJson)] compare) = .ok (Lean.toJson fuel) :=
    field_ofList (by simp) (by simp)
  have hl : field "artifact" "flow" (Std.TreeMap.Raw.ofList [("format", Json.str formatName),
      ("version", Lean.toJson Flow.formatVersion), ("fuel", Lean.toJson fuel),
      ("flow", flow.toJson Artifact.toJson)] compare) = .ok (flow.toJson Artifact.toJson) :=
    field_ofList (by simp) (by simp)
  simp (disch := simp) only [FlowArtifact.toJson, FlowArtifact.ofJson, Json.mkObj,
    exactObject_ofList, bind, Except.bind, hf, hv, hu, hl, string, nat_toJson,
    Flow.ofJson_toJson (block := Artifact.toJson) (read := (Artifact.ofJson · tensors))
      (fun a => Artifact.ofJson_toJson a tensors)]
  rfl

/-- The flow of a flow artifact's programs and payloads under `R` for a program that runs on
`device`, each block loaded by `Artifact.load` with the custom operations and calls of `env`, in
order. -/
def FlowArtifact.load (R : Program.Machine) (env : Program.Env R) (a : FlowArtifact)
    (device : Backend.Device := .cpu) : Except String (Flow (Program × Program.Payload R)) :=
  a.flow.mapM (·.load R env device)

/-- Each block of the flow that `FlowArtifact.load` returns is a block's program, which passes
`Program.check R`, with a payload that passes `Payload.check` on it. -/
theorem FlowArtifact.load_ok {R : Program.Machine} {env : Program.Env R} {a : FlowArtifact}
    {device : Backend.Device} {flow : Flow (Program × Program.Payload R)}
    (h : a.load R env device = .ok flow) :
    ∀ b ∈ flow.blocks, ∃ c ∈ a.flow.blocks, b.1 = c.program ∧ b.1.check R = .ok () ∧
      b.2.check b.1 = .ok () := by
  intro b hb
  obtain ⟨c, hc, hl⟩ := Flow.mapM_blocks h b hb
  exact ⟨c, hc, Artifact.load_ok hl⟩

/-- The flow of a flow artifact's programs, each block checked by `Artifact.loadProgram`, in order,
with nothing beside each program: the checks of `FlowArtifact.load` at the reference runtime with no
registered custom operations or calls, without decoding the constants. -/
def FlowArtifact.loadPrograms (a : FlowArtifact) : Except String (Flow (Program × Unit)) :=
  a.flow.mapM fun b => do pure (← b.loadProgram, ())

/-- Each program of the flow that `FlowArtifact.loadPrograms` returns is a block's program, which
passes `Program.check .reference`. -/
theorem FlowArtifact.loadPrograms_ok {a : FlowArtifact} {flow : Flow (Program × Unit)}
    (h : a.loadPrograms = .ok flow) :
    ∀ b ∈ flow.blocks, ∃ c ∈ a.flow.blocks, b.1 = c.program ∧ b.1.check .reference = .ok () := by
  intro b hb
  obtain ⟨c, hc, hl⟩ := Flow.mapM_blocks h b hb
  obtain ⟨p, hp, hl⟩ := Except.bind_eq_ok_iff.1 hl
  cases hl
  exact ⟨c, hc, Artifact.loadProgram_ok hp⟩

end TorchLean.IR
