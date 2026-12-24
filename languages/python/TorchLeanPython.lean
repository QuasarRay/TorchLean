/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import Nerodia
import TorchLean.Verify.Capture
import TorchLean.NN.IR.Builder
import TorchLean.NN.IR.Table
import TorchLean.Tensor.Op.Pointwise.Real

open scoped Nerodia

/-!
# The extension `torchlean._native`

The optional compiled part of the Python package `torchlean`. `check` calls the same checker as
`torchlean_check` and `verify ir`, and `op_table` returns the op table that the Python captures
read, the JSON of `torchlean_check --op-table` (`TorchLean.IR.opTableOfNames`).

A document crosses the boundary as its JSON text, and its tensors as the bytes of the safetensors
file beside it (`TorchLean.IR.Tensors.ofDocument`), so the boundary stays independent of Python's
tensor representations. Everything else is a Python value: the element types are a list of names,
and what to check is a `dict`, which `toJson` reads as `json.dumps` would write it. Graph execution
and the scope of each finding stay in the Lean checker. Python calls the compiled checker, so a
result also relies on the native compiler and the FFI boundary.
-/

py_module "torchlean._native"

namespace TorchLeanPython

open Lean (Json)
open Nerodia (PyIO PyObject raisePyTypeError raisePyValueError)
open TorchLean.IR (Choices Tensors)

/-- The value of `result`, or Python `ValueError` with the message `label: error`. -/
def orValueError {α : Type} (label : String) : Except String α → PyIO α
  | .ok value => pure value
  | .error message => raisePyValueError s!"{label}: {message}"

/-- The JSON of the Python value `value`, which errors call `what`: the JSON that `json.dumps`
writes for `None`, a `bool`, an `int`, a finite `float`, a `str`, a `list` or `tuple` of such
values and a `dict` from `str` to them. Any other value or key raises Python `TypeError`, and an
infinite or NaN `float`, or lists and dicts nested deeper than the given depth (as one that holds
itself is), `ValueError`. -/
def toJson (what : String) (value : PyObject) : Nat → PyIO Json
  | 0 => raisePyValueError s!"{what} is nested too deeply"
  | depth + 1 => do
    if value ⦂ none then
      return .null
    else if h : value ⦂ Nerodia.bool then
      return .bool (value.attachType h).toBool
    else if h : value ⦂ Nerodia.int then
      return Lean.toJson (value.attachType h).toInt
    else if value ⦂ Nerodia.float then
      orValueError what (Json.parse (← (← value.float).repr).toString)
    else if h : value ⦂ Nerodia.str then
      return .str (value.attachType h).toString
    else if h : value ⦂ Nerodia.list then
      items depth (← (value.attachType h).getArray)
    else if h : value ⦂ Nerodia.tuple then
      items depth (value.attachType h).toArray
    else if h : value ⦂ Nerodia.dict then
      let dict := value.attachType h
      let mut members := []
      for key in ← (← dict.getKeys).getArray do
        let some member ← dict.getDictItem? key | continue
        if h : key ⦂ Nerodia.str then
          let name := (key.attachType h).toString
          members := (name, ← toJson s!"{what}.{name}" member depth) :: members
        else
          raisePyTypeError s!"{what} has a key that is not a str"
      return Json.mkObj members
    else
      raisePyTypeError s!"{what} has no JSON: it is of type {← (← value.getType).getQualName}"
where
  /-- The JSON array of the Python values `values`. -/
  items (depth : Nat) (values : Array PyObject) : PyIO Json :=
    .arr <$> values.mapIdxM fun i item => toJson s!"{what}[{i}]" item depth

/-- What `check` is asked: the arguments of `TorchLean.Capture.check` beside the document. -/
structure Request where
  /-- The checks to run, in order. -/
  checks : Array String
  /-- Whether `compare` and `certify` compare the words of NaNs too. -/
  bitwise : Bool
  /-- The resolved choices that `certify` checks under. -/
  choices : Choices

/-- The request of a JSON object with exactly the keys `checks`, an array of strings, `bitwise`, a
Boolean, and `choices`, the JSON of resolved choices (`TorchLean.IR.Choices.ofJson`) or null for
the empty ones. -/
def Request.ofJson (json : Json) : Except String Request := do
  let o ← TorchLean.Json.exactObject "request" ["bitwise", "checks", "choices"] json
  let choices ← match ← TorchLean.Json.field "request" "choices" o with
    | .null => pure {}
    | choices => Choices.ofJson choices
  return {
    checks := (← TorchLean.Json.strings "request.checks"
      (← TorchLean.Json.field "request" "checks" o)).toArray
    bitwise := ← TorchLean.Json.boolField "request" "bitwise" o
    choices }

/-- Run the IR checker on a capture document and return its compact JSON report, the one
`torchlean_check` prints. `document` is the document's JSON as UTF-8 text, and `tensors` holds the
bytes of the safetensors file its "tensors" member names, or None where it names none. `request` is
a dict with exactly the keys "checks" (a list of names), "bitwise" (a bool) and "choices" (the dict
of resolved choices, or None for the empty ones). Text that is not UTF-8, malformed JSON, a
document of a version the checker does not read, and tensors or a request that do not decode raise
ValueError. A request holding a value without JSON raises TypeError. -/
@[py_module_fn "check"]
def check (document : ByteArray) (tensors : Option ByteArray) (request : Nerodia.PyDict) :
    PyIO String := do
  let some text := String.fromUTF8? document
    | raisePyValueError "the document is not UTF-8 text"
  let document ← orValueError "invalid document JSON" (Json.parse text)
  let tensors ← orValueError "invalid document" (Tensors.ofDocument document tensors)
  let request ← orValueError "invalid request"
    (Request.ofJson (← toJson "request" request.toPyObject 100))
  return (TorchLean.Capture.check document request.checks request.bitwise request.choices
    tensors).compress

/-- The op table of the element types with the names `dtypes`: the JSON that
`torchlean_check --op-table` writes. No name, or a name of no element type, raises ValueError. -/
@[py_module_fn "op_table"]
def opTable (dtypes : Array String) : PyIO String := do
  match TorchLean.IR.opTableOfNames dtypes.toList with
  | .ok table => return table.compress
  | .error message => raisePyValueError message

end TorchLeanPython
