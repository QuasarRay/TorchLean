/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Choices

/-!
# StableHLO emission

`IR.StableHLO.emitArtifact` writes a typed artifact as a StableHLO module in MLIR's generic form,
`emitFlowArtifact` an artifact with control flow and `emitJson` either one from its JSON: a
function `@main` whose arguments are the program's inputs in argument order and whose results are
its outputs. XLA compiles such a module for its CPU, GPU and TPU backends, so this is how a
TorchLean program runs on any of them.

## One column of the op table

How each operator is written is one column of `Op`, `Op.stablehlo` (`Form`), defined once over
every constructor:

* `plain`: one operation of the StableHLO specification. These are the operators that the
  StableHLO importer (`languages/python/torchlean/stablehlo.py`) reads back as the same operator:
  the elementwise arithmetic, comparisons, logical and bitwise operators, `select`, the data
  movements `broadcast`, `reshape`, `permute`, `slice`, `cat`, `pad` and `flip`, a sum, product,
  maximum or minimum over axes, `contract`, `bitcast` and the functions with an operation of their
  own (`exp`, `tanh`, ...).
* `composite`: a `stablehlo.composite` named `torchlean.<tag>` whose attribute `step` holds the
  step's artifact JSON and `scalar` its scalar, with a decomposition into operations of the
  specification, which XLA runs. The importer reads such a composite as its step, so the round trip
  keeps the operator, its attributes and its orders.
* `refused`: the reason, naming the operator. Nothing is dropped: a step that has no form refuses
  the whole program, and the error names the step and its operator.

Index tuples are integer tensors in the IR's layout (`Port.irShape`). A `decodeIndex` step writes
nothing: its tuples are the words it reads, at their own integer type, which a later operator reads
at its index port, and an operator writes an index output at the type of the `encodeIndex` steps
that read it, as the captures write them (`_artifact.lower`). A `broadcastedIota` is written where
a step reads it: `stablehlo.iota` at the type of the `cast` that reads it, or as `i64` indices.

## What the module computes

A plain or composite form computes the operator on every input where it returns a result. Where the
program fails, at an index outside its bound, an integer division by zero or a while loop out of
fuel, the module's results are not specified: StableHLO has no failure. The specification leaves
some choices to the backend, and the module leaves them to XLA:

* the order of a reduction, a contraction, a convolution and every sum inside a composite: any
  order, whatever order the step names (`stablehlo.reduce` and `stablehlo.dot_general` fix none);
* the accuracy of a function such as `exp`: XLA's own approximation;
* the order of updates that a scatter writes to one entry.

So a module computes the program under these freedoms, and `run … on xla` checks every run against
its spec. A `dot_general` and a `convolution` carry the precision `Options.precision` (`HIGHEST` by
default, products and sums in the operands' format on every backend, a TPU included) and, where a
step's entry of the resolved choices pins one format for its partial sums, that accumulation type
in its `algorithm` attribute.

## Control flow

A flow (`IR.Flow`) is written in place: a block's steps on the state, `seq` one after the other, a
`cond` as `stablehlo.case` on the state's first value as a 32-bit index (both select the last
branch at an index out of range), a `whileLoop` as `stablehlo.while` with the test and the body as
its regions, and a `scan` as a `stablehlo.while` with a counter. A loop runs until its test fails:
the fuel of the artifact is not written, so XLA runs on where the program fails out of fuel.

## Names

Each operation carries the first layer path of its step's names (`IR.Names`) as its location,
`loc("model/dense")`, which the importer reads back as that path.
-/

@[expose] public section

namespace TorchLean.IR.StableHLO

open Lean
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-! ## Types -/

/-- The StableHLO element type of a binary format, where the specification has one: the IEEE
formats binary16, bfloat16, binary32 and binary64, OCP's E5M2 and E4M3, the FNUZ formats and the MX
element formats E2M1, E2M3 and E3M2. -/
def binaryElement? (F : FloatFormat) : Option String :=
  [(FloatFormat.binary16, "f16"), (FloatFormat.bfloat16, "bf16"), (FloatFormat.binary32, "f32"),
    (FloatFormat.binary64, "f64"), (FloatFormat.e5m2, "f8E5M2"), (FloatFormat.e4m3, "f8E4M3FN"),
    (FloatFormat.e4m3fnuz, "f8E4M3FNUZ"), (FloatFormat.e5m2fnuz, "f8E5M2FNUZ"),
    (FloatFormat.e2m1, "f4E2M1FN"), (FloatFormat.e2m3, "f6E2M3FN"),
    (FloatFormat.e3m2, "f6E3M2FN")].lookup F

/-- The widths of StableHLO's integer types. -/
def integerWidths : List Nat := [2, 4, 8, 16, 32, 64]

/-- The StableHLO element type of an element type: a binary format by `binaryElement?`, Booleans as
`i1`, and an integer type of a width StableHLO has as `i<w>` (signed) or `ui<w>`. -/
def element : DType → Except String String
  | .bool => pure "i1"
  | .integer signed (some w) =>
      if integerWidths.contains w then pure s!"{if signed then "i" else "ui"}{w}"
      else throw s!"StableHLO has no {w}-bit integer type"
  | .binary F => match binaryElement? F with
      | some e => pure e
      | none => throw s!"StableHLO has no element type for {(DType.binary F).describe}"
  | d => throw s!"StableHLO has no element type for {d.describe}"

/-- A tensor type: its shape and its element type. -/
structure TensorType where
  /-- The shape. -/
  shape : Shape
  /-- The element type, as StableHLO spells it. -/
  element : String
  /-- The binary format of a floating-point element type. -/
  format? : Option FloatFormat := none
  deriving DecidableEq, Inhabited

/-- The type as MLIR prints it: `tensor<5x3xf32>`, `tensor<i1>`. -/
def TensorType.text (t : TensorType) : String :=
  "tensor<" ++ String.join (t.shape.map (s!"{·}x")) ++ t.element ++ ">"

/-- Whether the element type is a floating-point one. -/
def TensorType.isFloat (t : TensorType) : Bool := t.element.startsWith "f" || t.element == "bf16"

/-- Whether the element type is an unsigned integer type or the Booleans. -/
def TensorType.isUnsigned (t : TensorType) : Bool := t.element.startsWith "ui" || t.element == "i1"

/-- The same type at another shape. -/
def TensorType.withShape (t : TensorType) (s : Shape) : TensorType := { t with shape := s }

/-- The same shape at another element type. -/
def TensorType.withElement (t : TensorType) (e : String) : TensorType := { t with element := e }

/-- The type of a typed port: its scalar's element type at a value, frozen or detached port,
Booleans, its integer type, and `i64` components for index tuples, at the IR's layout
(`Port.irShape`). -/
def portType : Program.PortType → Except String TensorType
  | ⟨p@⟨.scalar _, _⟩, some d⟩ => do
      pure ⟨p.irShape, ← element d, match d with | .binary F => some F | _ => none⟩
  | ⟨⟨.scalar _, _⟩, none⟩ => throw "a value port without a scalar"
  | ⟨p@⟨.bool, _⟩, _⟩ => pure ⟨p.irShape, "i1", none⟩
  | ⟨p@⟨.integer signed w, _⟩, _⟩ => do pure ⟨p.irShape, ← element (.integer signed (some w)), none⟩
  | ⟨p@⟨.index _, _⟩, _⟩ => pure ⟨p.irShape, "i64", none⟩

/-! ## Writing a module -/

/-- A value of the module: its SSA name and its type. -/
structure Value where
  /-- The SSA name, such as `%12` or `%7#1`. -/
  name : String
  /-- The type. -/
  type : TensorType
  deriving Inhabited

/-- The state of a module being written: the next SSA number, the lines of the region being
written and the private functions written so far, the decompositions of composites. -/
structure Writer where
  /-- The next SSA number. -/
  next : Nat := 0
  /-- The lines of the region being written. -/
  lines : Array String := #[]
  /-- The indentation of those lines. -/
  indent : Nat := 4
  /-- The private functions. -/
  functions : Array String := #[]
  /-- The location of the operations being written, by `loc`. -/
  loc : String := ""
  deriving Inhabited

/-- Writing a module: the writer's state, failing with a message. -/
abbrev M := StateT Writer (Except String)

/-- A fresh SSA number. -/
def fresh : M Nat := modifyGet fun s => (s.next, { s with next := s.next + 1 })

/-- `n` spaces. -/
def spaces (n : Nat) : String := String.ofList (List.replicate n ' ')

/-- Append a line to the region being written. -/
def line (text : String) : M Unit :=
  modify fun s => { s with lines := s.lines.push (spaces s.indent ++ text) }

/-- A string as an MLIR string literal: quoted, with `\` and `"` escaped. -/
def quote (s : String) : String :=
  "\"" ++ (s.replace "\\" "\\\\").replace "\"" "\\\"" ++ "\""

/-- The operand list, the type list and the results of an operation, as MLIR writes them. -/
def typeList (ts : List TensorType) : String := ", ".intercalate (ts.map (·.text))

/-- **One operation in MLIR's generic form**: `name` on `operands`, with its properties (the
inherent attributes, `<{...}>`), its regions and its result types; its results as values. -/
def operation (name : String) (operands : List Value) (results : List TensorType)
    (properties : List String := []) (regions : List String := []) : M (List Value) := do
  let k ← fresh
  let lhs := match results.length with
    | 0 => ""
    | 1 => s!"%{k} = "
    | n => s!"%{k}:{n} = "
  let props := if properties.isEmpty then "" else " <{" ++ ", ".intercalate properties ++ "}>"
  let regs := if regions.isEmpty then "" else " (" ++ ", ".intercalate regions ++ ")"
  let out := match results with
    | [t] => t.text
    | ts => "(" ++ typeList ts ++ ")"
  let loc := (← get).loc
  let located := if loc.isEmpty then "" else s!" loc({quote loc})"
  line s!"{lhs}{quote name}({", ".intercalate (operands.map (·.name))}){props}{regs} : \
    ({typeList (operands.map (·.type))}) -> {out}{located}"
  pure <| match results with
    | [t] => [⟨s!"%{k}", t⟩]
    | ts => ts.zipIdx.map fun (t, j) => ⟨s!"%{k}#{j}", t⟩

/-- One operation of one result. -/
def op1 (name : String) (operands : List Value) (result : TensorType)
    (properties : List String := []) (regions : List String := []) : M Value := do
  match ← operation name operands [result] properties regions with
  | [v] => pure v
  | _ => throw s!"{name}: one result expected"

/-- **A region** whose block takes arguments of the types `args` and returns what `body` gives,
written as MLIR text with its own lines, and the types it returns; the writer's lines are kept. A
block without arguments has no header. -/
def regionWith (args : List TensorType) (body : List Value → M (List Value)) :
    M (String × List TensorType) := do
  let saved := (← get).lines
  let indent := (← get).indent
  modify fun s => { s with lines := #[], indent := indent + 4 }
  let params ← args.mapM fun t => do pure (⟨s!"%{← fresh}", t⟩ : Value)
  let results ← body params
  line s!"{quote "stablehlo.return"}({", ".intercalate (results.map (·.name))}) : \
    ({typeList (results.map (·.type))}) -> ()"
  let s ← get
  set { s with lines := saved, indent := indent }
  let head := if params.isEmpty then [] else [spaces (indent + 2) ++ "^bb0(" ++
    ", ".intercalate (params.map fun v => s!"{v.name}: {v.type.text}") ++ "):"]
  pure ("{\n" ++ "\n".intercalate (head ++ s.lines.toList) ++ "\n" ++
    spaces indent ++ "}", results.map (·.type))

/-- `regionWith`'s text. -/
def region (args : List TensorType) (body : List Value → M (List Value)) : M String := do
  pure (← regionWith args body).1

/-- **A private function** `@name` of the arguments `args` that returns what `body` gives, appended
to the module's functions. -/
def function (name : String) (args : List TensorType) (body : List Value → M (List Value)) :
    M (List TensorType) := do
  let saved := (← get).lines
  let indent := (← get).indent
  let loc := (← get).loc
  modify fun s => { s with lines := #[], indent := 4, loc := "" }
  let params ← args.mapM fun t => do pure (⟨s!"%{← fresh}", t⟩ : Value)
  let results ← body params
  line s!"{quote "func.return"}({", ".intercalate (results.map (·.name))}) : \
    ({typeList (results.map (·.type))}) -> ()"
  let s ← get
  let sig := ", ".intercalate (params.map fun v => s!"{v.name}: {v.type.text}")
  let text := s!"  func.func private @{name}({sig}) -> ({typeList (results.map (·.type))}) \{\n" ++
    "\n".intercalate s.lines.toList ++ "\n  }"
  set { s with lines := saved, indent := indent, loc, functions := s.functions.push text }
  pure (results.map (·.type))

/-! ## Constants -/

/-- Fail with the message of `e`, or return its value. -/
def lift {α : Type} (e : Except String α) : M α :=
  match e with
  | .ok a => pure a
  | .error message => throw message

/-- The bits of an element of the type: a sign bit, the exponent and the fraction of its binary
format, the width of an integer type, and one for Booleans. -/
def TensorType.bits (t : TensorType) : Nat :=
  match t.format? with
  | some F => 1 + F.expWidth + F.fracWidth
  | none => if t.element == "i1" then 1
    else (String.ofList (t.element.toList.dropWhile fun c => c == 'u' || c == 'i')).toNat?.getD 64

/-- Two hexadecimal digits of a byte. -/
def hexByte (b : Nat) : String :=
  let digit (d : Nat) : Char := "0123456789ABCDEF".toList.getD d '0'
  String.ofList [digit (b / 16 % 16), digit (b % 16)]

/-- A word as the hexadecimal digits of its bytes, the lowest first, as many bytes as its width
needs. -/
def hexWord (bits w : Nat) : String :=
  String.join ((List.range ((bits + 7) / 8)).map fun j => hexByte (w >>> (8 * j) % 256))

/-- The nested list of a tensor's entries, row-major, as MLIR writes a `dense` attribute. -/
def nested : Shape → List String → String
  | [], xs => xs.headD "[]"
  | n :: rest, xs =>
      let size := rest.foldl (· * ·) 1
      "[" ++ ", ".intercalate ((List.range n).map fun i =>
        nested rest ((xs.drop (i * size)).take size)) ++ "]"

/-- The text of an entry of a `dense` attribute: `true` or `false` for a Boolean, and otherwise
the hexadecimal string of the little-endian words. -/
def entries (t : TensorType) (words : List Nat) : String :=
  if t.element == "i1" then
    nested t.shape (words.map fun w => if w == 0 then "false" else "true")
  else if words.isEmpty then nested t.shape []
  else quote ("0x" ++ String.join (words.map (hexWord t.bits)))

/-- **The `dense` attribute of a constant of type `t`**, from its words as the artifact's constants
store them (`PortType.decode`): Booleans as `true` and `false`, and every other element type as
the hexadecimal string of its little-endian words, which MLIR reads word for word. -/
def dense (t : TensorType) (words : Array Nat) : String :=
  s!"dense<{entries t words.toList}> : {t.text}"

/-- A constant of type `t` whose entries are all the word `w` (a splat). -/
def fill (t : TensorType) (w : Nat) : M Value :=
  let body := if t.element == "i1" then (if w == 0 then "false" else "true")
    else quote ("0x" ++ hexWord t.bits w)
  op1 "stablehlo.constant" [] t [s!"value = dense<{body}> : {t.text}"]

/-- The values a decomposition fills a tensor with: `+0`, one, `+∞`, `-∞`, and the least and the
greatest value of an integer type. -/
inductive Special where
  /-- `+0`, and zero. -/
  | zero
  /-- One. -/
  | one
  /-- `+∞`. -/
  | inf
  /-- `-∞`. -/
  | negInf
  /-- The least value of an integer type. -/
  | least
  /-- The greatest value of an integer type. -/
  | greatest
  deriving DecidableEq, Repr

/-- The word of `+∞` in the type's format: IEEE formats only. -/
def TensorType.infinity (t : TensorType) : Except String Nat :=
  match t.format? with
  | some F => if F.isIEEE then pure (((1 <<< F.expWidth) - 1) <<< F.fracWidth)
      else throw s!"{t.element} has no infinity"
  | none => throw s!"{t.element} has no infinity"

/-- The word of a special value in the type, where it has one: a binary format's from its
fields, `+∞` and `-∞` in an IEEE format only, and an integer type's in two's complement. -/
def TensorType.word (t : TensorType) : Special → Except String Nat
  | .zero => pure 0
  | .one => pure <| match t.format? with
      | some F => F.exponentBias <<< F.fracWidth
      | none => 1
  | .inf => t.infinity
  | .negInf => do pure ((← t.infinity) + (1 <<< (t.bits - 1)))
  | .least => pure (if t.isUnsigned then 0 else 1 <<< (t.bits - 1))
  | .greatest => pure (if t.isUnsigned then (1 <<< t.bits) - 1 else (1 <<< (t.bits - 1)) - 1)

/-- A constant of type `t` filled with a special value. -/
def special (t : TensorType) (v : Special) : M Value := do fill t (← lift (t.word v))

/-! ## Operations of the specification -/

/-- A list of naturals as MLIR's `array<i64: ...>`. -/
def i64s (xs : List Nat) : String :=
  "array<i64" ++ (if xs.isEmpty then "" else ": " ++ ", ".intercalate (xs.map toString)) ++ ">"

/-- A list of naturals as MLIR's `[...]`, as dimension numbers write them. -/
def dimList (xs : List Nat) : String := "[" ++ ", ".intercalate (xs.map toString) ++ "]"

/-- The Boolean type of a shape. -/
def TensorType.bool (s : Shape) : TensorType := ⟨s, "i1", none⟩

/-- The axes of a shape of rank `rank` other than `dims`, in order. -/
def others (rank : Nat) (dims : List Nat) : List Nat := (List.range rank).filter (!dims.contains ·)

/-- The extents of `s` at the axes `axes`. -/
def extents (s : Shape) (axes : List Nat) : Shape := axes.map (s.getD · 0)

namespace Value

/-- The value at the shape `s`, the same entries in row-major order. -/
def reshape (v : Value) (s : Shape) : M Value :=
  if v.type.shape == s then pure v else op1 "stablehlo.reshape" [v] (v.type.withShape s)

/-- The value converted to the type `t`, as `stablehlo.convert` rounds. -/
def convert (v : Value) (t : TensorType) : M Value :=
  if v.type == t then pure v else op1 "stablehlo.convert" [v] t

/-- The value broadcast to the shape `s`, its axis `i` placed at axis `dims[i]`. -/
def broadcastTo (v : Value) (s : Shape) (dims : List Nat) : M Value :=
  if v.type.shape == s && dims == List.range s.length then pure v
  else op1 "stablehlo.broadcast_in_dim" [v] (v.type.withShape s)
    [s!"broadcast_dimensions = {i64s dims}"]

/-- The axes of the value permuted: axis `i` of the result is axis `perm[i]` of the value. -/
def transpose (v : Value) (perm : List Nat) : M Value :=
  if perm == List.range perm.length then pure v
  else op1 "stablehlo.transpose" [v] (v.type.withShape (extents v.type.shape perm))
    [s!"permutation = {i64s perm}"]

end Value

/-- An elementwise operation of one type. -/
def map (name : String) (xs : List Value) : M Value := do
  let some x := xs.head? | throw s!"{name}: no operand"
  op1 name xs x.type

/-- `stablehlo.compare` in the direction `dir` (`EQ`, `NE`, `LT`, `LE`, `GT`, `GE`), comparing
floating-point values as IEEE 754 does, integers as signed or unsigned by their type and Booleans
as unsigned. -/
def compare (dir : String) (a b : Value) : M Value :=
  let kind := if a.type.isFloat then "FLOAT" else if a.type.isUnsigned then "UNSIGNED" else "SIGNED"
  op1 "stablehlo.compare" [a, b] (TensorType.bool a.type.shape)
    [s!"comparison_direction = #stablehlo<comparison_direction {dir}>",
      s!"compare_type = #stablehlo<comparison_type {kind}>"]

/-- `stablehlo.select`: `a` where `p` holds, else `b`. -/
def select (p a b : Value) : M Value := op1 "stablehlo.select" [p, a, b] a.type

/-- **A reduction** of `x` over the axes `dims` by the binary operation `name` from `init`, a 0-d
value: `stablehlo.reduce`, whose order is the backend's. -/
def reduceWith (name : String) (x init : Value) (dims : List Nat) : M Value := do
  let body ← region [init.type, init.type] fun
    | [a, b] => do pure [← op1 name [a, b] init.type]
    | _ => throw "reduce: a body of two arguments"
  let rank := x.type.shape.length
  op1 "stablehlo.reduce" [x, init] (x.type.withShape (extents x.type.shape (others rank dims)))
    [s!"dimensions = {i64s (dims.mergeSort (· ≤ ·))}"] [body]

/-- The binary operation and the start of a reduction `op` of `Tensor.ReduceOp` at the type `t`:
`+0` for a sum, one for a product, and the least and the greatest value (`-∞` and `+∞` in an IEEE
format) for a maximum and a minimum, which start from the first entry in TorchLean and the fibers
of which are never empty (`Op.reduce`'s proof). -/
def reduceOp (op : Tensor.ReduceOp) (t : TensorType) : Except String (String × Special) :=
  match op with
  | .sum => pure ("stablehlo.add", .zero)
  | .prod => pure ("stablehlo.multiply", .one)
  | .max => pure ("stablehlo.maximum", if t.isFloat then .negInf else .least)
  | .min => pure ("stablehlo.minimum", if t.isFloat then .inf else .greatest)

/-- The 0-d value of a special value at the element type of `t`. -/
def specialScalar (t : TensorType) (v : Special) : M Value := special (t.withShape []) v

/-- `stablehlo.iota` along `dim` at the type `t`. -/
def iota (t : TensorType) (dim : Nat) : M Value :=
  op1 "stablehlo.iota" [] t [s!"iota_dimension = {dim} : i64"]

/-! ## The column of the op table -/

/-- The settings a step is written under: the accumulation type of its products, where its entry
of the resolved choices pins one format for its partial sums (`Choices.Accumulate.formats`). -/
structure Settings where
  /-- The StableHLO element type of the partial sums, written as the `accumulation_type` of a
  `dot_general`'s `algorithm`; none for the backend's default. -/
  accumulation : Option String := none
  deriving Inhabited

/-- **The settings of each step under the resolved choices `A`** (`IR.Choices`): the accumulation
type where the step's entry pins one binary format with a StableHLO type for its partial sums. -/
def Settings.ofChoices (A : IR.Choices) (i : Nat) : Settings :=
  match (A.entry i).accumulate with
  | .formats [F] => { accumulation := binaryElement? F }
  | _ => {}

/-- **How an operator is written in StableHLO**, given its operands and its result types:
* `plain emit`: one operation of the StableHLO specification, which the StableHLO importer reads
  back as the operator itself;
* `composite body`: a composite `torchlean.<tag>` that holds the step, with the decomposition
  `body`;
* `refused reason`: no form, for the reason given. -/
inductive Form where
  /-- One operation of the specification. -/
  | plain (emit : List Value → List TensorType → M (List Value))
  /-- A composite whose decomposition is `body`. -/
  | composite (body : List Value → List TensorType → M (List Value))
  /-- No form, and why. -/
  | refused (reason : String)
  deriving Inhabited

namespace Form

/-- The operation `name`, elementwise or with the properties given. -/
def op (name : String) (properties : List String := []) : Form :=
  .plain fun xs rs => operation name xs rs properties

/-- One composite result from the operands. -/
def single (f : List Value → TensorType → M Value) : Form :=
  .composite fun xs rs => match rs with
    | [r] => do pure [← f xs r]
    | _ => throw "one result expected"

/-- A comparison in the direction `dir`. -/
def compare (dir : String) : Form :=
  .plain fun xs _ => match xs with
    | [a, b] => do pure [← StableHLO.compare dir a b]
    | _ => throw "a comparison of two operands"

end Form

/-- The dimension numbers `#stablehlo.<kind><...>` with the fields given, a list left out where it
is empty. -/
def dimensionNumbers (kind : String) (lists : List (String × List Nat))
    (scalars : List (String × Nat) := []) : String :=
  let fields := (lists.filter (!·.2.isEmpty)).map (fun (k, v) => s!"{k} = {dimList v}") ++
    scalars.map fun (k, v) => s!"{k} = {v}"
  s!"#stablehlo.{kind}<{", ".intercalate fields}>"

/-- The precision of every `dot_general` and `convolution`: `HIGHEST`, products and sums in the
operands' format on every backend. -/
def highest : String :=
  "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"

/-- **A `dot_general`** of `a` and `b` paired along `dims` and batched along `batch`, the result of
type `r`: batch axes, then the other axes of `a`, then those of `b` (`Shape.contract`), with the
accumulation type of `settings` where it names one. -/
def dotGeneral (settings : Settings) (a b : Value) (dims batch : List (Nat × Nat))
    (r : TensorType) : M Value :=
  let numbers := dimensionNumbers "dot" [("lhs_batching_dimensions", batch.map (·.1)),
    ("rhs_batching_dimensions", batch.map (·.2)), ("lhs_contracting_dimensions", dims.map (·.1)),
    ("rhs_contracting_dimensions", dims.map (·.2))]
  let algorithm := settings.accumulation.map fun acc =>
    s!"algorithm = #stablehlo.dot_algorithm<lhs_precision_type = {a.type.element}, \
      rhs_precision_type = {b.type.element}, accumulation_type = {acc}, lhs_component_count = 1, \
      rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>"
  -- An algorithm fixes the precision of its products itself, and StableHLO then asks for the
  -- default precision.
  let precision := if algorithm.isSome then
      "precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]"
    else highest
  op1 "stablehlo.dot_general" [a, b] r
    ([s!"dot_dimension_numbers = {numbers}", precision] ++ algorithm.toList)

/-- **A `gather`** of `x` at the index tuples `idx` along the operand axes `dims`, with the batch
pairs `batch` (operand axis, index axis), the result of type `r`: the index axes, then the other
axes of `x` (`Op.gather`). StableHLO's start indices are clamped into the operand; the program's
index tuples are inside it on its domain. -/
def gather (x idx : Value) (dims : List Nat) (batch : List (Nat × Nat)) (r : TensorType) :
    M Value := do
  let s := x.type.shape
  let rankT := r.shape.length - (s.length - dims.length - batch.length)
  let pairs := batch.mergeSort (fun p q => p.1 ≤ q.1)
  let rest := others s.length (dims ++ pairs.map (·.1))
  let numbers := dimensionNumbers "gather" [("offset_dims", rest.zipIdx.map (·.2 + rankT)),
    ("collapsed_slice_dims", dims.mergeSort (· ≤ ·)),
    ("operand_batching_dims", pairs.map (·.1)), ("start_indices_batching_dims", pairs.map (·.2)),
    ("start_index_map", dims)] [("index_vector_dim", rankT)]
  let sizes := (List.range s.length).map fun a => if rest.contains a then s.getD a 0 else 1
  op1 "stablehlo.gather" [x, idx] r
    [s!"dimension_numbers = {numbers}", s!"slice_sizes = {i64s sizes}",
      "indices_are_sorted = false"]

/-- **A `scatter`** into `base` of `updates` at the index tuples `idx` along `dims`, each update
combined with its entry by the binary operation `update` (`none` keeps the update): the order of
updates to one entry is the backend's. -/
def scatter (base idx updates : Value) (dims : List Nat) (update : Option String) : M Value := do
  let s := base.type.shape
  let rest := others s.length dims
  let rankT := updates.type.shape.length - rest.length
  let numbers := dimensionNumbers "scatter" [("update_window_dims", rest.zipIdx.map (·.2 + rankT)),
    ("inserted_window_dims", dims.mergeSort (· ≤ ·)), ("scatter_dims_to_operand_dims", dims)]
    [("index_vector_dim", rankT)]
  let scalar := base.type.withShape []
  let body ← region [scalar, scalar] fun
    | [old, new] => match update with
      | none => pure [new]
      | some name => do pure [← op1 name [old, new] scalar]
    | _ => throw "scatter: a body of two arguments"
  op1 "stablehlo.scatter" [base, idx, updates] base.type
    [s!"scatter_dimension_numbers = {numbers}", "indices_are_sorted = false",
      "unique_indices = false"] [body]

/-- Whether `a` comes before `b` in `Op.sort`'s order: for floating-point values, IEEE `<` with
every NaN after every other value (`>` with every NaN first when `descending`), so that equal
values, `-0` and `+0` and two NaNs keep their input order in a stable sort; integers and Booleans
by their type's order. -/
def before (descending : Bool) (a b : Value) : M Value := do
  let strict ← StableHLO.compare (if descending then "GT" else "LT") a b
  if !a.type.isFloat then return strict
  let (first, second) := if descending then (a, b) else (b, a)
  let nan ← StableHLO.compare "NE" first first
  let number ← StableHLO.compare "EQ" second second
  op1 "stablehlo.or" [strict, ← op1 "stablehlo.and" [nan, number] strict.type] strict.type

/-- **The stable sort** of `x` along `dim` with the index of each entry, the indices of type
`index`: `stablehlo.sort` of `x` and an iota along `dim` by `before`, which compares the values
only. -/
def sort (x : Value) (dim : Nat) (descending : Bool) (index : TensorType) :
    M (Value × Value) := do
  let positions ← iota index dim
  let compare ← region [x.type.withShape [], x.type.withShape [], index.withShape [],
      index.withShape []] fun
    | [a, b, _, _] => do pure [← before descending a b]
    | _ => throw "sort: a comparator of four arguments"
  match ← operation "stablehlo.sort" [x, positions] [x.type, index]
      [s!"dimension = {dim} : i64", "is_stable = true"] [compare] with
  | [values, indices] => pure (values, indices)
  | _ => throw "sort: two results expected"

/-- The prefix of `x` of `k` entries along `dim`. -/
def prefixAlong (x : Value) (dim k : Nat) : M Value :=
  let s := x.type.shape
  op1 "stablehlo.slice" [x] (x.type.withShape (s.set dim k))
    [s!"start_indices = {i64s (s.map fun _ => 0)}",
      s!"limit_indices = {i64s (s.zipIdx.map fun (n, a) => if a == dim then k else n)}",
      s!"strides = {i64s (s.map fun _ => 1)}"]

/-- The axes of a reduction, keeping or removing them: the operand reduced over `dims` by
`op` and, where `keepdim`, reshaped to keep each reduced axis at extent one. -/
def reduceAxes (op : Tensor.ReduceOp) (x : Value) (dims : List Nat) (r : TensorType) : M Value := do
  let (name, start) ← lift (reduceOp op x.type)
  let reduced ← reduceWith name x (← specialScalar x.type start) dims
  reduced.reshape r.shape

/-- The unsigned integer type of the element's width, at the same shape. -/
def TensorType.words (t : TensorType) : TensorType := ⟨t.shape, s!"ui{t.bits}", none⟩

/-- The integer type of `w` bits, signed or not, at the shape `s`. -/
def integerType (s : Shape) (signed : Bool) (w : Nat) : TensorType :=
  ⟨s, s!"{if signed then "i" else "ui"}{w}", none⟩

/-- **The sign of `y` on the magnitude of `x`**, exactly: the words of `x` without their sign bit
and the sign bit of `y`'s words. -/
def copysign (x y : Value) : M Value := do
  let t := x.type.words
  let a ← op1 "stablehlo.bitcast_convert" [x] t
  let b ← op1 "stablehlo.bitcast_convert" [y] t
  let sign ← fill t (1 <<< (x.type.bits - 1))
  let magnitude ← fill t ((1 <<< (x.type.bits - 1)) - 1)
  let w ← op1 "stablehlo.or" [← op1 "stablehlo.and" [a, magnitude] t,
    ← op1 "stablehlo.and" [b, sign] t] t
  op1 "stablehlo.bitcast_convert" [w] x.type

/-- **The high half of the product** of two integer words of `w < 64` bits, in two's complement
where signed: the product at twice the width, shifted right by `w` and narrowed. -/
def mulhi (a b : Value) (signed : Bool) (w : Nat) : M Value := do
  unless 2 * w ≤ 64 do throw s!"StableHLO has no {2 * w}-bit integer type for the product"
  let wide := integerType a.type.shape signed (2 * w)
  let p ← op1 "stablehlo.multiply" [← a.convert wide, ← b.convert wide] wide
  let shift ← fill wide w
  let high ← op1 (if signed then "stablehlo.shift_right_arithmetic"
    else "stablehlo.shift_right_logical") [p, shift] wide
  high.convert a.type

/-- **Integer division** of the type's words, rounded toward zero (`stablehlo.divide`), or toward
`-∞` when `floor`: the truncated quotient less one where the remainder is nonzero and its sign is
not the divisor's. At a zero divisor the program fails, and the result is unspecified. -/
def integerDivide (a b : Value) (floor : Bool) : M Value := do
  let q ← op1 "stablehlo.divide" [a, b] a.type
  if !floor || a.type.isUnsigned then return q
  let r ← op1 "stablehlo.remainder" [a, b] a.type
  let zero ← fill a.type 0
  let nonzero ← StableHLO.compare "NE" r zero
  let differ ← StableHLO.compare "NE" (← StableHLO.compare "LT" r zero)
    (← StableHLO.compare "LT" b zero)
  let fix ← op1 "stablehlo.and" [nonzero, differ] nonzero.type
  select fix (← op1 "stablehlo.subtract" [q, ← fill a.type 1] a.type) q

end TorchLean.IR.StableHLO

namespace TorchLean

open IR.StableHLO

/-- **The StableHLO form of an operator** (`IR.StableHLO.Form`), the op table's column for XLA,
under the settings of its step: one operation of the StableHLO specification (`plain`), a composite
`torchlean.<tag>` that holds the step with its decomposition (`composite`), or none, with the reason
(`refused`), as for the operators whose meaning is an algorithm of TorchLean's own, such as the
softmaxes with their exact replay, the norms and attention, and for the random draws of TorchLean's
keyed generator. The section "Operator entries" of `docs/TRUST_BOUNDARIES.md`, which the lint
generates from this function, gives the form of every constructor at each case of its
attributes. -/
def Op.stablehlo {ins outs : List Port} (op : Op ins outs) (settings : Settings := {}) : Form :=
  match op with
  -- Elementwise arithmetic and functions with an operation of their own.
  | .add _ => .op "stablehlo.add"
  | .sub _ => .op "stablehlo.subtract"
  | .mul _ => .op "stablehlo.multiply"
  | .neg _ => .op "stablehlo.negate"
  | .maximum _ => .op "stablehlo.maximum"
  | .minimum _ => .op "stablehlo.minimum"
  | .fma => .op "stablehlo.fma"
  | .fmod => .op "stablehlo.remainder"
  | .atan2 => .op "stablehlo.atan2"
  | .abs => .op "stablehlo.abs"
  | .exp => .op "stablehlo.exponential"
  | .expm1 => .op "stablehlo.exponential_minus_one"
  | .log => .op "stablehlo.log"
  | .log1p => .op "stablehlo.log_plus_one"
  | .tanh => .op "stablehlo.tanh"
  | .sigmoid => .op "stablehlo.logistic"
  | .sqrt .unclamped => .op "stablehlo.sqrt"
  | .rsqrt => .op "stablehlo.rsqrt"
  | .cbrt => .op "stablehlo.cbrt"
  | .sin => .op "stablehlo.sine"
  | .cos => .op "stablehlo.cosine"
  | .tan => .op "stablehlo.tan"
  | .asin => .op "chlo.asin"
  | .acos => .op "chlo.acos"
  | .atan => .op "chlo.atan"
  | .asinh => .op "chlo.asinh"
  | .acosh => .op "chlo.acosh"
  | .atanh => .op "chlo.atanh"
  | .sinh => .op "chlo.sinh"
  | .cosh => .op "chlo.cosh"
  | .erf => .op "chlo.erf"
  | .nextafter => .op "chlo.next_after"
  | .sign => .op "stablehlo.sign"
  | .floor => .op "stablehlo.floor"
  | .ceil => .op "stablehlo.ceil"
  | .round => .op "stablehlo.round_nearest_even"
  | .isFinite => .op "stablehlo.is_finite"
  | .select _ => .op "stablehlo.select"
  | .div .none .scalar => .op "stablehlo.divide"
  | .div .trunc (.integer _ _) => .single fun xs _ => match xs with
      | [a, b] => integerDivide a b false
      | _ => throw "div: two operands"
  | .div .floor (.integer _ _) => .single fun xs _ => match xs with
      | [a, b] => integerDivide a b true
      | _ => throw "div: two operands"
  | .div .. => .refused "a division of floats rounded toward zero or -∞ is computed from the \
      exact quotient, and of integers it has no true division"
  -- Comparisons, logic and bits.
  | .eq _ => .compare "EQ"
  | .ne _ => .compare "NE"
  | .lt _ => .compare "LT"
  | .le _ => .compare "LE"
  | .gt _ => .compare "GT"
  | .ge _ => .compare "GE"
  | .logicalNot | .bitwiseNot => .op "stablehlo.not"
  | .logicalAnd | .bitwiseAnd => .op "stablehlo.and"
  | .logicalOr | .bitwiseOr => .op "stablehlo.or"
  | .logicalXor | .bitwiseXor => .op "stablehlo.xor"
  | .bitwiseLeftShift => .op "stablehlo.shift_left"
  | .shiftRight true => .op "stablehlo.shift_right_arithmetic"
  | .shiftRight false => .op "stablehlo.shift_right_logical"
  | .populationCount => .op "stablehlo.popcnt"
  | .countLeadingZeros => .op "stablehlo.count_leading_zeros"
  | .mulhi (signed := signed) (width := w) => .single fun xs _ => match xs with
      | [a, b] => IR.StableHLO.mulhi a b signed w
      | _ => throw "mulhi: two operands"
  | .bitcast .. => .op "stablehlo.bitcast_convert"
  | .isNaN => .single fun xs _ => match xs with
      | [x] => IR.StableHLO.compare "NE" x x
      | _ => throw "isNaN: one operand"
  | .isInf => .single fun xs _ => match xs with
      | [x] => do
        let inf ← IR.StableHLO.special x.type .inf
        IR.StableHLO.compare "EQ" (← op1 "stablehlo.abs" [x] x.type) inf
      | _ => throw "isInf: one operand"
  | .copysign => .single fun xs _ => match xs with
      | [x, y] => IR.StableHLO.copysign x y
      | _ => throw "copysign: two operands"
  -- Elementwise formulas.
  | .relu => .single fun xs _ => match xs with
      | [x] => do
        let zero ← fill x.type 0
        op1 "stablehlo.add" [← op1 "stablehlo.maximum" [x, zero] x.type, zero] x.type
      | _ => throw "relu: one operand"
  | .square => .single fun xs _ => match xs with
      | [x] => op1 "stablehlo.multiply" [x, x] x.type
      | _ => throw "square: one operand"
  | .reciprocal => .single fun xs _ => match xs with
      | [x] => do op1 "stablehlo.divide" [← IR.StableHLO.special x.type .one, x] x.type
      | _ => throw "reciprocal: one operand"
  | .trunc => .single fun xs _ => match xs with
      | [x] => do
        let negative ← IR.StableHLO.compare "LT" x (← fill x.type 0)
        IR.StableHLO.select negative (← map "stablehlo.ceil" [x]) (← map "stablehlo.floor" [x])
      | _ => throw "trunc: one operand"
  | .frac => .single fun xs _ => match xs with
      | [x] => do
        let negative ← IR.StableHLO.compare "LT" x (← fill x.type 0)
        let whole ← IR.StableHLO.select negative (← map "stablehlo.ceil" [x])
          (← map "stablehlo.floor" [x])
        op1 "stablehlo.subtract" [x, whole] x.type
      | _ => throw "frac: one operand"
  | .pow _ _ => .single fun xs r => op1 "stablehlo.power" xs r
  | .scale => .single fun xs r => match xs with
      | [x, c] => do op1 "stablehlo.multiply" [x, ← c.broadcastTo r.shape []] r
      | _ => throw "scale: two operands"
  | .fullLike => .single fun xs r => match xs with
      | [_, c] => c.broadcastTo r.shape []
      | _ => throw "fullLike: two operands"
  | .detach => .single fun xs _ => match xs with
      | [x] => pure x
      | _ => throw "detach: one operand"
  | .straightThrough => .single fun xs _ => match xs with
      | [x, _] => pure x
      | _ => throw "straightThrough: two operands"
  -- Data movement.
  | .broadcast dims .. =>
      .op "stablehlo.broadcast_in_dim"
        [s!"broadcast_dimensions = {i64s (List.ofFn fun i => (dims i).val)}"]
  | .reshape .. => .op "stablehlo.reshape"
  | .permute perm .. =>
      .op "stablehlo.transpose" [s!"permutation = {i64s (List.ofFn fun i => (perm i).val)}"]
  | .flip dims _ => .op "stablehlo.reverse" [s!"dimensions = {i64s (dims.map (·.val))}"]
  | .cat dim .. => .op "stablehlo.concatenate" [s!"dimension = {dim.val} : i64"]
  | .pad (s := s) low high interior _ => .op "stablehlo.pad"
      [s!"edge_padding_low = {i64s (List.ofFn low)}",
        s!"edge_padding_high = {i64s (List.ofFn high)}",
        s!"interior_padding = {i64s (List.ofFn interior)}"]
  | .slice (s := s) dims starts stops steps .. =>
      let range (a : Nat) : Nat × Nat × Nat :=
        match (dims.map (·.val)).idxOf? a with
        | some j => (starts.getD j 0, stops.getD j (s.getD a 0), steps.getD j 1)
        | none => (0, s.getD a 0, 1)
      let axes := List.range s.length
      .op "stablehlo.slice" [s!"start_indices = {i64s (axes.map (range · |>.1))}",
        s!"limit_indices = {i64s (axes.map (range · |>.2.1))}",
        s!"strides = {i64s (axes.map (range · |>.2.2))}"]
  | .indexAt dim index => .single fun xs r => match xs with
      | [x] => do
        let s := x.type.shape
        let piece ← op1 "stablehlo.slice" [x] (x.type.withShape (s.set dim.val 1))
          [s!"start_indices = {i64s (s.zipIdx.map fun (_, a) =>
              if a == dim.val then index.val else 0)}",
            s!"limit_indices = {i64s (s.zipIdx.map fun (n, a) =>
              if a == dim.val then index.val + 1 else n)}",
            s!"strides = {i64s (s.map fun _ => 1)}"]
        piece.reshape r.shape
      | _ => throw "indexAt: one operand"
  -- Reductions and contractions.
  | .reduce op dims keepdim _ order =>
      match keepdim, order with
      | false, .leftFold => .plain fun xs rs => match xs, rs with
          | [x], [r] => do pure [← reduceAxes op x (dims.map (·.val)) r]
          | _, _ => throw "reduce: one operand"
      | _, _ => .single fun xs r => match xs with
          | [x] => reduceAxes op x (dims.map (·.val)) r
          | _ => throw "reduce: one operand"
  | .mean dims _ _ => .single fun xs r => match xs with
      | [x] => do
        let axes := dims.map (·.val)
        let sum ← reduceAxes .sum x axes r
        let count := max 1 ((extents x.type.shape axes).foldl (· * ·) 1)
        let n ← (← fill (integerType [] true 64) count).convert (r.withShape [])
        op1 "stablehlo.divide" [sum, ← n.broadcastTo r.shape []] r
      | _ => throw "mean: one operand"
  | .contract dims batchDims _ order =>
      let pairs (l : List (Fin _ × Fin _)) := l.map fun p => (p.1.val, p.2.val)
      let emit : List Value → List TensorType → M (List Value) := fun xs rs => match xs, rs with
        | [a, b], [r] => do pure [← dotGeneral settings a b (pairs dims) (pairs batchDims) r]
        | _, _ => throw "contract: two operands"
      match order with
      | .leftFold => .plain emit
      | _ => .composite emit
  | .linear .. => .single fun xs r => match xs with
      | [w, b, x] => do
        let lead := x.type.shape.dropLast
        let y ← dotGeneral settings x w [(lead.length, 1)] [] r
        op1 "stablehlo.add" [y, ← b.broadcastTo r.shape [lead.length]] r
      | _ => throw "linear: three operands"
  | .matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m) (n := n) (p := p)
      lv rv .. => .single fun xs r => match xs with
      | [a, b] => do
        let place (lead : Shape) : List Nat :=
          (List.range lead.length).map (· + (batch.length - lead.length))
        let a ← a.reshape (batchA ++ [m, n])
        let a ← a.broadcastTo (batch ++ [m, n]) (place batchA ++ [batch.length, batch.length + 1])
        let b ← b.reshape (batchB ++ [n, p])
        let b ← b.broadcastTo (batch ++ [n, p]) (place batchB ++ [batch.length, batch.length + 1])
        let k := batch.length
        let y ← dotGeneral settings a b [(k + 1, k)] ((List.range k).map fun i => (i, i))
          (r.withShape (batch ++ [m, p]))
        let _ := (lv, rv)
        y.reshape r.shape
      | _ => throw "matmul: two operands"
  | .embedding => .single fun xs r => match xs with
      | [table, idx] => IR.StableHLO.gather table idx [0] [] r
      | _ => throw "embedding: two operands"
  | .gather dims batchDims .. => .single fun xs r => match xs with
      | [x, idx] =>
        IR.StableHLO.gather x idx (dims.map (·.val)) (batchDims.map fun q => (q.1.val, q.2.val)) r
      | _ => throw "gather: two operands"
  | .scatter .replace dims .. => .single fun xs _ => match xs with
      | [base, idx, updates] => IR.StableHLO.scatter base idx updates (dims.map (·.val)) none
      | _ => throw "scatter: three operands"
  | .scatter (.reduce op true) dims .. => .single fun xs _ => match xs with
      | [base, idx, updates] => do
        let (name, _) ← lift (reduceOp op base.type)
        IR.StableHLO.scatter base idx updates (dims.map (·.val)) (some name)
      | _ => throw "scatter: three operands"
  | .scatter .. => .refused "a scatter that leaves out the base entries its updates land on"
  | .sort dim descending _ => .composite fun xs rs => match xs, rs with
      | [x], [_, index] => do
        let (values, indices) ← IR.StableHLO.sort x dim.val descending index
        pure [values, indices]
      | _, _ => throw "sort: one operand, two results"
  | .topk k dim _ largest => .composite fun xs rs => match xs, rs with
      | [x], [_, index] => do
        let (values, indices) ← IR.StableHLO.sort x dim.val largest (index.withShape x.type.shape)
        pure [← prefixAlong values dim.val k, ← prefixAlong indices dim.val k]
      | _, _ => throw "topk: one operand, two results"
  | .conv (s := s) (k := k) (r := n) dims stride padLow padHigh dilation groups .. =>
      .single fun xs r => match xs with
      | [w, b, x] => do
        let input := (List.finRange (n + 2)).map fun i => (dims.input i).val
        let kernel := (List.finRange (n + 2)).map fun i => (dims.kernel i).val
        let out := Shape.conv s k dims stride padLow padHigh (fun _ => 1) dilation 1
        let x ← x.reshape s
        let numbers := s!"#stablehlo.conv<raw input_batch_dimension = {input.getD 0 0}, \
          input_feature_dimension = {input.getD 1 0}, \
          input_spatial_dimensions = {dimList (input.drop 2)}, \
          kernel_input_feature_dimension = {kernel.getD 1 0}, \
          kernel_output_feature_dimension = {kernel.getD 0 0}, \
          kernel_spatial_dimensions = {dimList (kernel.drop 2)}, \
          output_batch_dimension = {input.getD 0 0}, \
          output_feature_dimension = {input.getD 1 0}, \
          output_spatial_dimensions = {dimList (input.drop 2)}>"
        let padding := (List.ofFn padLow).zip (List.ofFn padHigh)
        let y ← op1 "stablehlo.convolution" [x, w] (r.withShape out)
          [s!"dimension_numbers = {numbers}", s!"window_strides = {i64s (List.ofFn stride)}",
            s!"padding = dense<{nested [padding.length, 2]
              (padding.flatMap fun (l, h) => [toString l, toString h])}> : \
              tensor<{padding.length}x2xi64>",
            s!"rhs_dilation = {i64s (List.ofFn dilation)}",
            s!"feature_group_count = {groups} : i64", "batch_group_count = 1 : i64", highest]
        let biased ← op1 "stablehlo.add" [y, ← b.broadcastTo out [input.getD 1 0]] y.type
        biased.reshape r.shape
      | _ => throw "conv: three operands"
  -- Conversions and indices, which the program writer also folds (`emitStep`).
  | .cast _ => .single fun xs r => match xs with
      | [x] => x.convert r
      | _ => throw "cast: one operand"
  | .encodeIndex .. | .decodeIndex .. => .single fun xs r => match xs with
      | [x] => x.convert r
      | _ => throw "one operand"
  | .broadcastedIota _ dim => .single fun _ r => iota r dim.val
  -- Refused, with the reason.
  | .rand _ | .randn _ | .bernoulli _ => .refused "its draws are those of TorchLean's keyed \
      generator, which has no StableHLO form here"
  | .custom .. => .refused "a custom node runs its own checked program"
  | .softmax .. | .logSoftmax .. | .maskedSoftmax .. => .refused "TorchLean's softmax replays a \
      stalled sum exactly (`Softmax.normalizeWeights`) and its log-softmax keeps a pivot and a \
      `log1p` normalizer, which no decomposition here reproduces"
  | .layerNorm .. | .batchNorm .. | .batchNormRunning .. => .refused "a norm's statistics follow \
      TorchLean's own schedule, which no decomposition here reproduces"
  | .scaledDotProductAttention .. | .attentionFromScores .. | .multiheadAttention .. =>
      .refused "attention follows TorchLean's softmax and schedules, which no decomposition here \
        reproduces"
  | op => .refused s!"no StableHLO decomposition is written for `{op.tag}`"

end TorchLean

namespace TorchLean.IR.StableHLO

open Lean
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-! ## Programs -/

/-- The XLA platform a module is written for, which a platform step reads: the CPU, CUDA GPUs or
a TPU, which no choice of the IR's devices names. -/
inductive Platform where
  /-- XLA's CPU backend. -/
  | cpu
  /-- XLA's GPU backend on CUDA. -/
  | cuda
  /-- A TPU. -/
  | tpu
  deriving DecidableEq, Repr, Inhabited

/-- The IR's device of a platform, none for a TPU. -/
def Platform.device? : Platform → Option Backend.Device
  | .cpu => some .cpu
  | .cuda => some .cuda
  | .tpu => none

/-- The platform's name, as JAX names it. -/
def Platform.name : Platform → String
  | .cpu => "cpu"
  | .cuda => "cuda"
  | .tpu => "tpu"

/-- What a module is written for: the platform, which a platform step reads, and the settings of
each step of a program without control flow, by step id. -/
structure Options where
  /-- The platform. -/
  platform : Platform := .cpu
  /-- The settings of each step. -/
  settings : Nat → Settings := fun _ => {}

/-- The choice a platform step selects on `platform`: the last choice naming its device, or else
the last default, as JAX's `platform_index` selects it (`Program.Step.platformChoice`). -/
def platformChoice (choices : List (Option (List Backend.Device))) (platform : Platform) :
    Option Nat :=
  match platform.device? with
  | some d => Program.Step.platformChoice choices d
  | none => (choices.zipIdx.filterMap fun (c, k) => if c.isNone then some k else none).getLast?

/-- What a reference holds in the module being written: a value, or the indices along `dim` of a
`broadcastedIota` of shape `shape`, written where a step reads them. -/
inductive Held where
  /-- A value. -/
  | value (v : Value)
  /-- The indices of a `broadcastedIota`. -/
  | iota (shape : Shape) (dim : Nat)
  deriving Inhabited

/-- The value a step reads from a held reference at the type `t`: the value itself, or the iota at
`t`. -/
def Held.read (h : Held) (t : TensorType) : M Value :=
  match h with
  | .value v => pure v
  | .iota shape dim => StableHLO.iota (t.withShape shape) dim

/-- The location of step `i` from its names: its first layer path, segment by segment. -/
def locationOf (names : Names) (i : Nat) : String :=
  "/".intercalate ((names.get i).paths.headD [])

/-- The integer type that every `encodeIndex` step reading output `out` of step `i` writes, where
there is at least one and all agree: the type that step's index output is written at. -/
def encodedAt (a : Artifact) (i out : Nat) : Option TensorType :=
  let readers := a.nodes.toList.filterMap fun n => match n.typed.step with
    | .node (.op ⟨_, _, .encodeIndex (s := s) bounds signed width⟩ refs) =>
        if refs.toList.contains ⟨i, out⟩ then
          some (integerType (Port.irShape ⟨.index bounds, s⟩) signed width)
        else none
    | _ => none
  match readers with
  | t :: rest => if rest.all (· == t) then some t else none
  | [] => none

/-- The composite of a step: `stablehlo.composite` named `torchlean.<tag>` with the step's JSON
and scalar as its attributes `step` and `scalar`, the decomposition a private function. -/
def composite (tag : String) (step scalar : Json) (operands : List Value)
    (results : List TensorType) (body : List Value → List TensorType → M (List Value)) :
    M (List Value) := do
  let name := s!"torchlean.{tag}.{← fresh}"
  let types ← function name (operands.map (·.type)) fun ps => body ps results
  unless types == results do
    throw s!"{tag}: the decomposition returns {typeList types}, not {typeList results}"
  operation "stablehlo.composite" operands results
    [s!"name = {quote s!"torchlean.{tag}"}",
      s!"composite_attributes = \{step = {quote step.compress}, scalar = {quote scalar.compress}}",
      s!"decomposition = @{name}"]

/-- The type of a port of a step at the step's scalar. -/
def stepType (scalar : Option DType) (p : Port) : M TensorType :=
  lift (portType (Program.PortType.ofPort scalar p))

/-- Whether StableHLO's `convert` from `source` to `target` rounds in the direction `rounding`: to
nearest even into a floating-point type, toward zero from one into an integer or Boolean type, and
not at all between two of the latter. -/
def converts (rounding : FloatLib.Floats.Formats.BinaryInterchange.Model.IEEERoundingMode)
    (source target : TensorType) : Bool :=
  !(source.isFloat || target.isFloat) || match rounding with
    | .nearest => target.isFloat
    | .towardZero => source.isFloat && !target.isFloat
    | _ => false

/-- Why a conversion that `converts` refuses has no StableHLO form. -/
def conversionRefusal : String :=
  "StableHLO's convert rounds to nearest even into a floating-point type and toward zero into an \
    integer type, and this conversion rounds otherwise"

/-- **The values of step `i`** of the artifact `a`, whose arguments are `args` and whose earlier
steps hold `held`. A `decodeIndex` step holds the words it reads; an `encodeIndex` step converts
its tuples to its integer type, which an index output written at that type already has; a
`broadcastedIota` holds its indices, and a `cast` of them is one `stablehlo.iota` at its type; every
other operator is written by its form (`Op.stablehlo`); a conversion is `stablehlo.convert`, which
rounds to nearest even into a floating-point type and toward zero into an integer type; and a
platform step is a composite of the constant index its choices select on the platform. A call, a
pullback or an assertion has no form. -/
def emitStep (o : Options) (a : Artifact) (args : Array Value) (held : Array (Array Held))
    (i : Nat) (n : Artifact.Step) : M (Array Held) := do
  let read (r : Ref) : M Held := match held[r.node]? >>= (·[r.out]?) with
    | some h => pure h
    | none => throw s!"no output {r.out} of step {r.node}"
  let scalar := n.typed.scalar
  match n.typed.step with
  | .node (.input k port) => do
      let some v := args[k]? | throw s!"no argument {k}"
      unless v.type == (← stepType scalar port) do throw s!"argument {k} has another type"
      pure #[.value v]
  | .node (.const port) => do
      let t ← stepType scalar port
      let words := n.words.getD #[]
      pure #[.value (← op1 "stablehlo.constant" [] t [s!"value = {dense t words}"])]
  | .node (.op ⟨_, _, .decodeIndex ..⟩ refs) => do
      let some r := refs[0]? | throw s!"decodeIndex reads one operand"
      pure #[← read r]
  | .node (.op ⟨_, _, .encodeIndex (s := s) bounds signed width⟩ refs) => do
      let some r := refs[0]? | throw s!"encodeIndex reads one operand"
      let t := integerType (Port.irShape ⟨.index bounds, s⟩) signed width
      pure #[.value (← (← (← read r).read (t.withElement "i64")).convert t)]
  | .node (.op ⟨_, _, .broadcastedIota s dim⟩ _) => pure #[.iota s dim.val]
  | .node (.op ⟨_, _, .cast (s := s) (.index bound)⟩ refs) => do
      let some r := refs[0]? | throw s!"cast reads one operand"
      let t ← stepType scalar (.value s)
      match ← read r with
      | .iota shape dim => pure #[.value (← iota (t.withShape shape) dim)]
      | h => pure #[.value (← (← h.read (← stepType scalar (.index [bound] s))).convert t)]
  | .node (.op ⟨ins, outs, op⟩ refs) => do
      let operands ← (refs.toList.zip ins).mapM fun (r, p) => do
        (← read r).read (← stepType scalar p)
      let results ← outs.zipIdx.mapM fun (p, k) => match p.kind with
        | .index _ => do pure ((encodedAt a i k).getD (← stepType scalar p))
        | _ => stepType scalar p
      let values ← match op.stablehlo (o.settings i) with
        | .plain emit => emit operands results
        | .composite body =>
            composite op.tag (Program.Step.toJson n.typed.step) (scalarToJson scalar) operands
              results body
        | .refused why => throw s!"`{op.tag}`: {why}"
      pure (values.toArray.map .value)
  | .cast rounding source port => do
      let t ← stepType scalar port
      let x ← (← read source).read t
      unless converts rounding x.type t do throw conversionRefusal
      pure #[.value (← x.convert t)]
  | .platform choices => do
      let some k := platformChoice choices o.platform
        | throw s!"no choice of the platform step names {o.platform.name}"
      let t ← stepType none Program.Step.platformPort
      let values ← composite "platform" (Program.Step.toJson n.typed.step) (scalarToJson scalar) []
        [t] fun _ _ => do pure [← fill t k]
      pure (values.toArray.map .value)
  | .call name .. => throw s!"a call of `{name}` has no StableHLO form"
  | .pullback .. => throw s!"a pullback step has no StableHLO form"
  | .assert .. => throw s!"an assertion has no StableHLO form, as StableHLO has no \
      failure"

/-- **The outputs of an artifact** on the arguments `args`, each step written in turn
(`emitStep`) at its location (`locationOf`). -/
def emitBlock (o : Options) (a : Artifact) (args : Array Value) : M (List Value) := do
  let mut held : Array (Array Held) := #[]
  for h : i in [0:a.nodes.size] do
    modify fun s => { s with loc := locationOf a.names i }
    let outs ← tryCatch (emitStep o a args held i a.nodes[i]) fun e => throw s!"step {i}: {e}"
    held := held.push outs
  modify fun s => { s with loc := "" }
  let p := a.program
  a.outputs.toList.mapM fun r => do
    let some h := held[r.node]? >>= (·[r.out]?) | throw s!"no output {r.out} of step {r.node}"
    let some port := p.portBefore p.nodes.size r
      | throw s!"no port of output {r.out} of step {r.node}"
    h.read (← stepType (p.scalar r.node) port)

/-- The types of the arguments of an artifact, in argument order. -/
def argumentTypes (a : Artifact) : Except String (List TensorType) := do
  (← a.program.argumentTypes 0).zipIdx.mapM fun (t, k) =>
    (portType t).mapError (s!"argument {k}: " ++ ·)

/-! ## Control flow -/

/-- The 32-bit index of a `cond`, from the state's first value: the value itself where it is an
`i32` scalar, and otherwise the value converted. The case selects its last branch at an `i32`
outside `[0, count)`, as `IR.Flow.branchOf` does. `i32` holds every value of a narrower type, which
may not hold `count - 1`, and in a type of 32 bits or more an index outside `[0, count)` is first
replaced by `count - 1`. -/
def caseIndex (v : Value) (count : Nat) : M Value := do
  let t32 := integerType [] true 32
  if v.type == t32 then return v
  if v.type.bits < 32 then return ← v.convert t32
  let last ← fill v.type (count - 1)
  let outside ← op1 "stablehlo.or" [← StableHLO.compare "LT" v (← fill v.type 0),
    ← StableHLO.compare "GT" v last] (TensorType.bool [])
  (← select outside last v).convert t32

mutual

/-- **The state after a flow** on the state `state`: a block's outputs on it (`emitBlock`), `skip`
the state, `seq` one flow after the other, a `cond` a `stablehlo.case` on its first value
(`caseIndex`) whose branch `k` is branch `k` of the flow on the rest of the state, a `whileLoop` a
`stablehlo.while` with the test and the body as its regions, and a `scan` of `n` iterations a
`stablehlo.while` with a counter from `0` to `n`. -/
def emitFlow (o : Options) : Flow Artifact → List Value → M (List Value)
  | .block a, state => emitBlock { o with settings := fun _ => {} } a state.toArray
  | .skip, state => pure state
  | .seq f g, state => do emitFlow o g (← emitFlow o f state)
  | .cond fs, state => match state with
    | i :: rest => do
      let index ← caseIndex i fs.length
      let (regions, types) ← emitBranches o fs rest
      operation "stablehlo.case" [index] types [] regions
    | [] => throw "a cond on an empty state"
  | .whileLoop test body, state => do
    let types := state.map (·.type)
    let cond ← region types fun s => do
      match ← emitFlow o test s with
      | [holds] => pure [holds]
      | _ => throw "a while loop's test returns one value"
    let step ← region types (emitFlow o body)
    operation "stablehlo.while" state types [] [cond, step]
  | .scan length body, state => do
    let counter := integerType [] true 64
    let types := counter :: state.map (·.type)
    let zero ← fill counter 0
    let cond ← region types fun
      | k :: _ => do pure [← StableHLO.compare "LT" k (← fill counter length)]
      | [] => throw "scan: a counter"
    let step ← region types fun
      | k :: s => do
        pure ((← op1 "stablehlo.add" [k, ← fill counter 1] counter) :: (← emitFlow o body s))
      | [] => throw "scan: a counter"
    match ← operation "stablehlo.while" (zero :: state) types [] [cond, step] with
    | _ :: final => pure final
    | [] => throw "scan: a counter"

/-- The regions of the branches of a `cond`, each the branch on `state`, and the types they
return, which must agree. -/
def emitBranches (o : Options) : List (Flow Artifact) → List Value →
    M (List String × List TensorType)
  | [], _ => pure ([], [])
  | f :: fs, state => do
    let (text, types) ← regionWith [] fun _ => emitFlow o f state
    let (rest, restTypes) ← emitBranches o fs state
    unless fs.isEmpty || restTypes == types do
      throw "the branches of a cond return values of different types"
    pure (text :: rest, types)

end

/-! ## Modules -/

/-- **The module of one public function `@main`** of arguments of the types `args`, whose body
`body` writes and whose results it returns, and the private functions the body wrote. -/
def moduleOf (args : List TensorType) (body : List Value → M (List Value)) :
    Except String String := do
  let write : M (List Value × List Value) := do
    let params := args.zipIdx.map fun (t, k) => (⟨s!"%arg{k}", t⟩ : Value)
    let results ← body params
    line s!"{quote "func.return"}({", ".intercalate (results.map (·.name))}) : \
      ({typeList (results.map (·.type))}) -> ()"
    pure (params, results)
  let ((params, results), w) ← write.run {}
  let signature := ", ".intercalate (params.map fun v => s!"{v.name}: {v.type.text}")
  pure <| "module @torchlean {\n" ++
    s!"  func.func public @main({signature}) -> ({typeList (results.map (·.type))}) \{\n" ++
    "\n".intercalate w.lines.toList ++ "\n  }\n" ++
    String.join (w.functions.toList.map (· ++ "\n")) ++ "}\n"

/-- **The StableHLO module of an artifact without control flow**: its program checked under the
reference runtime (`Program.check`), then `@main` of its arguments in argument order returning its
outputs, each step written by `emitStep`. -/
def emitArtifact (a : Artifact) (o : Options := {}) : Except String String := do
  a.program.check .reference
  moduleOf (← argumentTypes a) fun args => emitBlock o a args.toArray

/-- **The StableHLO module of an artifact with control flow**: `@main` of the arguments of its
first block, returning the state the flow ends with (`emitFlow`). -/
def emitFlowArtifact (a : FlowArtifact) (o : Options := {}) : Except String String := do
  let some first := a.flow.blocks.head? | throw "StableHLO: a flow without a block"
  for b in a.flow.blocks do b.program.check .reference
  moduleOf (← argumentTypes first) fun args => emitFlow o a.flow args

/-- **The StableHLO module of an artifact's JSON** (`Artifact.toJson` or `FlowArtifact.toJson`),
or of the artifact of a capture document that holds one under `"artifact"`, with the constants
named by entries of `tensors` read from it. -/
def emitJson (json : Json) (o : Options := {}) (tensors : Tensors := ∅) :
    Except String String := do
  let json := (json.getObjVal? "artifact").toOption.getD json
  if (json.getObjVal? "flow").isOk then emitFlowArtifact (← FlowArtifact.ofJson json tensors) o
  else emitArtifact (← Artifact.ofJson json tensors) o

/-- **The probe module of a sum** over the axes `dims` of a value of type `t`, which
`TorchLean.Reveal` runs to reveal the tree in which XLA adds a fiber of the sum: `@main` of a vector
of the fiber's entries in binary64, held exactly in `t`'s format, which it converts to that format,
places as the first fiber of a value of type `t` whose other entries are `+0`, sums over `dims` as
a step's `reduce` is written (`reduceWith` from `+0`), and returns the first entry of, converted to
binary64. -/
def sumProbe (t : TensorType) (dims : List Nat) : Except String String :=
  let s := t.shape
  let reduced := dims.mergeSort (· ≤ ·)
  let kept := others s.length reduced
  let fiber := extents s reduced
  let n := fiber.foldl (· * ·) 1
  let f64 : TensorType := ⟨[], "f64", some FloatFormat.binary64⟩
  moduleOf [f64.withShape [n]] fun
    | [x] => do
      let x ← (← x.convert (t.withShape [n])).reshape (kept.map (fun _ => 1) ++ fiber)
      let x ← if kept.isEmpty then pure x else
        op1 "stablehlo.pad" [x, ← specialScalar t .zero] (t.withShape (extents s kept ++ fiber))
          [s!"edge_padding_low = {i64s (s.map fun _ => 0)}",
            s!"edge_padding_high = {i64s ((extents s kept).map (· - 1) ++ fiber.map fun _ => 0)}",
            s!"interior_padding = {i64s (s.map fun _ => 0)}"]
      let x ← x.transpose ((List.range s.length).map fun a => (kept ++ reduced).idxOf a)
      let r ← reduceWith "stablehlo.add" x (← specialScalar t .zero) reduced
      let first ← if kept.isEmpty then pure r else do
        let piece ← op1 "stablehlo.slice" [r] (r.type.withShape (kept.map fun _ => 1))
          [s!"start_indices = {i64s (kept.map fun _ => 0)}",
            s!"limit_indices = {i64s (kept.map fun _ => 1)}",
            s!"strides = {i64s (kept.map fun _ => 1)}"]
        piece.reshape []
      pure [← first.convert f64]
    | _ => throw "sumProbe: one argument"

end TorchLean.IR.StableHLO

plain_options TorchLean.IR.StableHLO.Platform
