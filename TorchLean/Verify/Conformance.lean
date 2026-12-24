/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Pointwise
public import TorchLean.Tensor.Op.Schema
public import TorchLean.Verify.Capture

/-!
# The conformance kit

A case of the kit (`Conformance.Case`) is a request on a capture document and the report it must
get: the checks of `Capture.check`, the NaN policy, the resolved choices (`IR.Choices`), the
verdict and the status of each check. The kit has four parts:

- **pointwise** (`Conformance.pointwise`): every entry of `IR.Pointwise.entries` at every binary
  format the frameworks name (`Conformance.formats`) where it has a form (`Entry.form?`), on the
  probes of the format (`Model.probes`). Every operand takes every probe and every two operands
  every pair of probes, the others at `+0`, so at one and two operands that is every tuple of
  probes (`Conformance.tuples`). The reference outputs are the evaluator's, and `compare` passes.
  On the tuple of the first output word that moves one step up (`Model.nextUp`) to another word
  that is no NaN, that word moved fails `compare` and `certify`, and with the moved outputs
  witnessed at the output step and one step allowed there it passes `certify`.
- **orders** (`Conformance.orders`): a binary32 sum whose program says left fold and whose
  claimed output is the pairwise sum (`Conformance.order`). `compare` and `certify` without
  choices fail; `certify` passes with the pairwise order witnessed under covering orders. A tree
  that reads the start value twice fails under covering orders and passes under `anyStart`. An
  order also witnessed at a step without a reduction fails, and so does the pairwise order at a step
  whose own entry pins it.
- **trace** (`Conformance.trace`): an `exp` and then a sum, with the `exp` outputs one step up
  (`Conformance.traced`). `certify` passes with those outputs witnessed and one step allowed at
  the `exp` step, and fails without the witness or without the step; `compare` fails.
- **types** (`Conformance.types`): a valid document, whose `types` and `compare` pass, and nine
  mutations of it that must fail `types`: a record of version 20, an unknown tag, an extra field,
  a field of another kind, an axis at the rank, a permutation that is not a bijection, a key at
  `2^64`, a reference to a later step, and a constant without words.

The reference outputs of a document are computed once, by the evaluator (`Program.eval`), and the
cases that move an output read only the tuple of that output, so a function that is slow at some
probe (the tangent of the largest binary64) runs there once per format. A part gives its cases
when it is built (`Conformance.Part.build`) and lists what it leaves out with the reason
(`Conformance.Built.omitted`): an entry without a form at a format, or without an output word
that moves. Nothing is skipped silently.

`Conformance.run` builds the parts on a number of threads, runs every case (`Case.run`) and
writes each as JSON (`Case.toJson`) with an index, and fails naming every case whose report is not
the one the case gives. `torchlean_check --kit <dir>` and `TorchLeanTest.Conformance` call it, so
the kit a checker writes passes on that checker. A passing case says that the checker gives
that report on that document, and nothing about other documents.

The orders and trace cases are runs written as Lean terms (`Conformance.Claim`): the program, its
arguments, the claimed outputs, the witness and the choices, as an exporter quotes them. Their
documents are written from those terms, and `TorchLeanTest.Verification.Kernel` proves the same
claims certified by `decide +kernel` on their run check (`Claim.check`), with no JSON for the
kernel to read. This module imports the check and not its soundness theorems, so the checker
executable that writes the kit links no proof module for it.

## JSON

A case is `{"format": "torchlean.conformance", "version": 1, "name": N, "document": D,
"checks": [C, ...], "bitwise": B, "choices": A, "ok": B, "statuses": [S, ...]}`, with the
choices as `IR.Choices.toJson` writes them, and the index of a written kit is
`{"format": "torchlean.conformance", "version": 1, "cases": [N, ...], "omitted": [R, ...]}`.
A case named `N` is the file `N.json` beside the index `index.json`.
-/

@[expose] public section

namespace TorchLean.Conformance

open Lean TorchLean.IR
open IR.Program (Value Machine)
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

/-- The name of the JSON format of a case and of a kit's index. -/
def formatName : String := "torchlean.conformance"

/-- The version of the JSON of a case and of a kit's index. -/
def formatVersion : Nat := 1

/-! ## Cases -/

/-- One case of the kit: the checks `checks` of `Capture.check` on `document`, under the NaN
policy `bitwise` and the resolved choices `choices`, and the verdict `ok` and the statuses, one
per check in order, that its report must have. -/
structure Case where
  /-- The name, also the name of the case's file. -/
  name : String
  /-- The capture document. -/
  document : Json
  /-- The checks requested. -/
  checks : Array String
  /-- The NaN policy of `compare` and `certify`. -/
  bitwise : Bool := false
  /-- The resolved choices of `certify`. -/
  choices : Choices := {}
  /-- The verdict the report must have. -/
  ok : Bool
  /-- The status the report must give each check, in order. -/
  statuses : Array String

/-- The report of `Capture.check` on the case. -/
def Case.report (c : Case) : Json :=
  Capture.check c.document c.checks c.bitwise c.choices

/-- **The case's check**: its report has the case's verdict and statuses, or an error naming the
case and the findings of the report. -/
def Case.run (c : Case) : Except String Unit := do
  let report := c.report
  let findings := report.getObjValD "checks"
  let ok ← report.getObjValAs? Bool "ok"
  let statuses ← (← findings.getArr?).mapM (·.getObjValAs? String "status")
  unless ok == c.ok && statuses == c.statuses do
    throw s!"conformance: {c.name}: the report has ok {ok} and statuses {statuses}, not \
      {c.ok} and {c.statuses}: {findings.compress}"

/-- The JSON of the case (module documentation). -/
def Case.toJson (c : Case) : Json :=
  Json.mkObj [("format", Lean.toJson formatName), ("version", Lean.toJson formatVersion),
    ("name", Lean.toJson c.name), ("document", c.document), ("checks", Lean.toJson c.checks),
    ("bitwise", Lean.toJson c.bitwise), ("choices", c.choices.toJson), ("ok", Lean.toJson c.ok),
    ("statuses", Lean.toJson c.statuses)]

/-! ## Runs written as Lean terms -/

/-- The tensor of shape `s` in the binary format `f` whose entries are the words `words` in
row-major order, and `+0` past their end. -/
def binary (f : FloatFormat) (s : Shape) (words : Array Nat) : Value Machine.reference :=
  ⟨⟨.value s, some (.binary f)⟩, @Tensor.ofFlatFn _ (Reference.storage (.binary f)) s
    fun j => ExecFloat.Binary.ofNatBits (words.getD j.val 0)⟩

/-- **A run to certify, written as Lean terms**: a program on the CPU with no constants, custom
operations or calls, its arguments, the outputs claimed for it, the witness of the run, the
resolved choices and the NaN policy. -/
structure Claim where
  /-- The program. -/
  program : Program
  /-- The arguments. -/
  arguments : Array (Value Machine.reference)
  /-- The claimed outputs. -/
  outputs : List (Value Machine.reference)
  /-- The witness of the run. -/
  witness : Witness.Run := #[]
  /-- The resolved choices. -/
  choices : Choices := {}
  /-- The NaN policy. -/
  bitwise : Bool := false

namespace Claim

/-- The payload of the claim's program: no content at any step, on the CPU. -/
def payload (c : Claim) : Program.Payload Machine.reference :=
  ⟨c.program.nodes.map fun _ => .none, .cpu⟩

/-- The run check of the claim (`Witness.check`). -/
def check (c : Claim) : Except String Unit :=
  Witness.check c.choices c.program c.payload c.bitwise c.arguments c.outputs c.witness

/-- The claim with the outputs the reference runtime computes for its program on its arguments
(`Program.eval`). -/
def evaluated (c : Claim) : Except String Claim := do
  let (outputs, _) ← c.program.eval Machine.reference c.payload c.arguments
  pure { c with outputs }

/-- The capture document of the claim: its program as an artifact, its arguments, its claimed
outputs as the reference outputs, and its witness where it witnesses a step. -/
def document (c : Claim) : Except String Json := do
  let artifact : Artifact :=
    { nodes := c.program.nodes.map (⟨·, none⟩), outputs := c.program.outputs }
  let witness ← if c.witness.any (·.isSome) then pure [("witness", ← Witness.toJson c.witness)]
    else pure []
  pure (Json.mkObj ([("artifact", artifact.toJson),
    ("arguments", Json.arr (← c.arguments.mapM valueToJson)),
    ("reference_outputs", Json.arr (← c.outputs.toArray.mapM valueToJson))] ++ witness))

/-- The case of the claim's document: the checks `checks`, the claim's choices and NaN policy,
and the verdict and statuses the report must have. -/
def case (c : Claim) (name : String) (checks : Array String) (ok : Bool)
    (statuses : Array String) : Except String Case := do
  pure { name, document := ← c.document, checks, bitwise := c.bitwise, choices := c.choices, ok,
         statuses }

end Claim

/-- The program that runs `steps` in order at the element type `d`, every step a node with the
scalar `d` where it has a value, frozen or detached port, and returns the first output of the last
one. -/
def program (d : DType) (steps : List Node) : Program :=
  { nodes := (steps.map fun n => (Program.Typed.mk (.node n)
      (if (Program.Step.node n).ports.any (·.kind.isScalar) then some d else none))).toArray
    outputs := #[⟨steps.length - 1, 0⟩] }

/-- The sum of a vector of `n` entries in the order `o`. -/
def sum (n : Nat) (o : Tensor.ReduceOrder) : Operator :=
  ⟨_, _, Op.reduce (s := [n]) .sum (List.finRange _) false (fun h => absurd h (by decide)) o⟩

/-- The witness that step `i` of a program of `n` steps ran as `s`. -/
def witnessAt (n i : Nat) (s : Witness.Step) : Witness.Run :=
  (Array.replicate n none).set! i (some s)

/-- The choices with the entry `e` at step `i` of a program of `n` steps and the default `d`. -/
def entryAt (n i : Nat) (e : Choices.Entry) (d : Choices.Entry := {}) : Choices :=
  { default := d, entries := (Array.replicate n none).set! i (some e) }

/-- **The order case**: the binary32 entries `1, 2^24, 1, -2^24, 1, 1, 1, 1`, whose left fold is
`4` and whose pairwise sum is `5`, under a program that sums them by the left fold, with the
claimed output `5`, the pairwise order witnessed at the sum, and the covering orders. -/
def order : Claim where
  program := program (.binary .binary32) [.input 0 (.value [8]), .op (sum 8 .leftFold) #[⟨0, 0⟩]]
  arguments := #[binary .binary32 [8] #[0x3F800000, 0x4B800000, 0x3F800000, 0xCB800000,
    0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000]]
  outputs := [binary .binary32 [] #[0x40A00000]]
  witness := witnessAt 2 1 { orders := [("order", .pairwise)] }
  choices := { default := { rule := .covering } }

/-- **The trace case**: the exponential of the binary32 vector `[0, 0]`, then its sum by the
left fold, with the `exp` outputs one step up from `1` witnessed and one step allowed at the
`exp` step, and the claimed output their sum, `2` one step up. -/
def traced : Claim where
  program := program (.binary .binary32)
    [.input 0 (.value [2]), .op ⟨_, _, Op.exp (s := [2])⟩ #[⟨0, 0⟩],
      .op (sum 2 .leftFold) #[⟨1, 0⟩]]
  arguments := #[binary .binary32 [2] #[0, 0]]
  outputs := [binary .binary32 [] #[0x40000001]]
  witness := witnessAt 3 1 { values? := some [binary .binary32 [2] #[0x3F800001, 0x3F800001]] }
  choices := entryAt 3 1 { steps := 1 }

/-! ## Parts -/

/-- A built part of the kit: its cases, and what it leaves out, each with the reason. -/
structure Built where
  /-- The cases. -/
  cases : Array Case := #[]
  /-- What the part leaves out, each with the reason. -/
  omitted : Array String := #[]

/-- A part of the kit, built on demand. -/
structure Part where
  /-- The name, which the cases' names start with. -/
  name : String
  /-- Build the part's cases. -/
  build : Unit → Except String Built

/-- The orders part (module documentation). -/
def orders : Part where
  name := "orders"
  build _ := do
    let padded := Tensor.ReduceOrder.ofTree
      (.node (.leaf none) ((Tensor.ReduceOrder.pairwise.tree 8).map (·.map Fin.val)))
    let anyStart : Choices := { default := { rule := .anyStart } }
    pure { cases := #[
      ← { order with witness := #[], choices := {} }.case "orders-pinned"
          #["compare", "certify"] false #["failed", "failed"],
      ← order.case "orders-covering" #["certify"] true #["certified"],
      ← { order with witness := witnessAt 2 1 { orders := [("order", padded)] } }.case
          "orders-padded-covering" #["certify"] false #["failed"],
      ← { order with
            witness := witnessAt 2 1 { orders := [("order", padded)] }
            choices := anyStart }.case
          "orders-padded-anyStart" #["certify"] true #["certified"],
      ← { order with
            witness := (witnessAt 2 1 { orders := [("order", .pairwise)] }).set! 0
              (some { orders := [("order", .pairwise)] }) }.case
          "orders-no-reduction" #["certify"] false #["failed"],
      ← { order with choices := entryAt 2 1 {} { rule := .covering } }.case "orders-pinned-step"
          #["certify"] false #["failed"]] }

/-- The trace part (module documentation). -/
def trace : Part where
  name := "trace"
  build _ := do
    pure { cases := #[
      ← traced.case "trace-witnessed" #["certify"] true #["certified"],
      ← traced.case "trace-compare" #["compare"] false #["failed"],
      ← { traced with witness := #[] }.case "trace-unwitnessed" #["certify"] false #["failed"],
      ← { traced with choices := {} }.case "trace-no-step" #["certify"] false #["failed"]] }

/-- `json` with the value at `path` replaced by `f` of it, each step of the path an object key
(`.inl`) or an array position (`.inr`); `json` itself where the path leads nowhere. -/
def edit (f : Json → Json) : List (String ⊕ Nat) → Json → Json
  | [], json => f json
  | .inl key :: path, json => json.setObjVal! key (edit f path (json.getObjValD key))
  | .inr i :: path, .arr values => .arr (values.modify i (edit f path))
  | .inr _ :: _, json => json

/-- The position of the field of the binder `binder` in the records of `tag` (`Op.schema`). -/
def fieldOf (tag binder : String) : Except String Nat := do
  let some schema := Op.schema.find? (·.tag == tag)
    | throw s!"conformance: no operator is tagged {tag}"
  let some i := schema.fields.findIdx? (·.binder == binder)
    | throw s!"conformance: {tag} has no binder {binder}"
  pure i

/-- The artifact of the types part: at binary32 an input and a constant of shape `[2, 3]`, their
sum, its axes exchanged, the softmax of that along its last axis, and a uniform draw of shape
`[2]` from the key `7`. Its steps are, in order, `input`, `const`, `add`, `permute`, `softmax`
and `rand`. -/
def typesArtifact : Artifact where
  nodes := #[⟨⟨.node (.input 0 (.value [2, 3])), some (.binary .binary32)⟩, none⟩,
    ⟨⟨.node (.const (.value [2, 3])), some (.binary .binary32)⟩,
      some #[0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000]⟩,
    ⟨⟨.node (.op ⟨_, _, Op.add (s := [2, 3])⟩ #[⟨0, 0⟩, ⟨1, 0⟩]), some (.binary .binary32)⟩, none⟩,
    ⟨⟨.node (.op ⟨_, _, Op.permute (s := [2, 3]) (Shape.adjacentSwap [2, 3] 0) [3, 2]
      (by rw [Shape.permute_adjacentSwap])⟩ #[⟨2, 0⟩]), some (.binary .binary32)⟩, none⟩,
    ⟨⟨.node (.op ⟨_, _, Op.softmax (s := [3, 2]) ⟨1, by decide⟩⟩ #[⟨3, 0⟩]),
      some (.binary .binary32)⟩, none⟩,
    ⟨⟨.node (.op ⟨_, _, Op.rand (s := [2]) 7⟩ #[]), some (.binary .binary32)⟩, none⟩]
  outputs := #[⟨4, 0⟩, ⟨5, 0⟩]

/-- The types part (module documentation), on `typesArtifact` at the arguments
`1, -1, 2, -2, +0, -0` with the reference outputs of the evaluator. -/
def types : Part where
  name := "types"
  build _ := do
    let (p, P) ← typesArtifact.load .reference ⟨fun _ => none, fun _ => none⟩
    let x := binary .binary32 [2, 3]
      #[0x3F800000, 0xBF800000, 0x40000000, 0xC0000000, 0, 0x80000000]
    let (outputs, _) ← p.eval Machine.reference P #[x]
    let document := Json.mkObj [("artifact", typesArtifact.toJson),
      ("arguments", Json.arr #[← valueToJson x]),
      ("reference_outputs", Json.arr (← outputs.toArray.mapM valueToJson))]
    let record (i : Nat) (path : List (String ⊕ Nat)) :=
      [.inl "artifact", .inl "nodes", .inr i, .inl "op", .inl "record"] ++ path
    let field (i : Nat) (tag binder : String) (kind : String) (value : Json) :
        Except String (Json → Json) := do
      pure (edit (fun _ => Json.mkObj [(kind, value)])
        (record i [.inl "fields", .inr (← fieldOf tag binder)]))
    let mutations : List (String × (Json → Json)) := [
      ("version-20", edit (fun _ => Lean.toJson (20 : Nat)) (record 2 [.inl "version"])),
      ("unknown-tag", edit (fun _ => Lean.toJson "noSuchOperator") (record 2 [.inl "tag"])),
      ("extra-field", edit (fun fields => match fields with
        | .arr values => .arr (values.push (Json.mkObj [("nat", Lean.toJson (0 : Nat))]))
        | json => json) (record 2 [.inl "fields"])),
      ("field-kind", ← field 2 "add" "s" "nat" (Lean.toJson (6 : Nat))),
      ("axis-at-rank", ← field 4 "softmax" "dim" "nat" (Lean.toJson (2 : Nat))),
      ("permutation", ← field 3 "permute" "perm" "nats" (Lean.toJson [(0 : Nat), 0])),
      ("key-overflow", ← field 5 "rand" "key" "nat" (Lean.toJson (2 ^ 64 : Nat))),
      ("later-reference", edit (fun _ => Lean.toJson [[(0 : Nat), 0], [5, 0]])
        [.inl "artifact", .inl "nodes", .inr 2, .inl "op", .inl "inputs"]),
      ("missing-constant", edit (fun _ => .null) [.inl "artifact", .inl "constants", .inr 1])]
    let valid : Case :=
      { name := "types-valid", document, checks := #["types", "compare"], ok := true
        statuses := #["checked", "compared"] }
    let mutated := mutations.map fun (name, mutate) => ({
        name := s!"types-{name}", document := mutate document, checks := #["types"], ok := false
        statuses := #["failed"] } : Case)
    pure { cases := #[valid] ++ mutated.toArray }

/-- The binary formats the frameworks name, at which the pointwise part runs every entry:
binary16, bfloat16, binary32 and binary64. -/
def formats : List FloatFormat := [.binary16, .bfloat16, .binary32, .binary64]

/-- The argument tuples of `k` operands over `words`: the tuple of the first word, every operand
at every other word, and every two operands at every pair of other words, the others at the first
word, each tuple once. At `k ≤ 2` operands these are all `words.length ^ k` tuples. -/
def tuples (k : Nat) : List Nat → List (List Nat)
  | [] => []
  | base :: others =>
    let tuple (changes : List (Nat × Nat)) :=
      (List.range k).map fun i => (changes.lookup i).getD base
    let positions := List.range k
    tuple [] :: positions.flatMap (fun i => others.map fun a => tuple [(i, a)]) ++
      positions.flatMap fun i => (positions.filter (i < ·)).flatMap fun j =>
        others.flatMap fun a => others.map fun b => tuple [(i, a), (j, b)]

/-- The claim of the pointwise entry `op` at the binary format `f` on the argument tuples `ts`:
an input per operand, an input holding `+0` where the entry's form reads the zero tensor, and the
nodes of its form at the shape `[ts.length]` (`Entry.form?`), the outputs the evaluator's. -/
def pointwiseClaim (op : Pointwise.Entry) (f : FloatFormat) (ts : List (List Nat)) :
    Except String Claim := do
  let s : Shape := [ts.length]
  let some (form, _) := op.form? (.binary f) (.binary f) s
    | throw s!"no form at {DType.describe (.binary f)}"
  let zero := form.isZeroOperandUsed
  let inputs := (List.range (op.arity + if zero then 1 else 0)).map (Node.input · (.value s))
  let some nodes := form.nodes ((List.range op.arity).map (⟨·, 0⟩)) ⟨op.arity, 0⟩ inputs.length
    | throw s!"the form reads more than {op.arity} operands"
  let operand (j : Nat) := binary f s (ts.map (·.getD j 0)).toArray
  let arguments := ((List.range op.arity).map operand).toArray ++
    if zero then #[binary f s (Array.replicate ts.length 0)] else #[]
  ({ program := program (.binary f) (inputs ++ nodes), arguments, outputs := [] } :
    Claim).evaluated

/-- The name of the pointwise part of the entry `op` at the binary format `f`:
`pointwise-div-rounding_mode-floor-float32` for the flooring division at binary32. -/
def pointwiseName (op : Pointwise.Entry) (f : FloatFormat) : String :=
  s!"pointwise-{op.name}{(op.keyword.map fun (k, v) => s!"-{k}-{v}").getD ""}-\
    {DType.describe (.binary f)}"

/-- The pointwise part of the entry `op` at the binary format `f` (module documentation). -/
def pointwise (op : Pointwise.Entry) (f : FloatFormat) : Part where
  name := pointwiseName op f
  build _ := do
    let name := pointwiseName op f
    let ts := tuples op.arity ((Model.probes f).map Model.toNatBits).eraseDups
    if (op.form? (.binary f) (.binary f) [ts.length]).isNone then
      return { omitted := #[s!"{name}: no form at {DType.describe (.binary f)}"] }
    let all ← pointwiseClaim op f ts
    let compare ← all.case s!"{name}-compare" #["compare"] true #["compared"]
    let some output := all.outputs.head? | throw s!"{name}: no output"
    let (_, _, words) ← output.words
    let moved (w : Nat) : Nat := (Model.nextUp (Model.ofNatBits w : Model f)).toNatBits
    let isNaN (w : Nat) : Bool := (Model.ofNatBits w : Model f).isNaN
    let movable (w : Nat) : Bool := moved w != w && !isNaN w && !isNaN (moved w)
    let some t := words.findIdx? movable
      | return { cases := #[compare], omitted := #[s!"{name}: no output word moves one step"] }
    let one ← pointwiseClaim op f [ts.getD t []]
    let some single := one.outputs.head? | throw s!"{name}: no output at the moved tuple"
    let (_, _, singleWords) ← single.words
    let some w := singleWords[0]? | throw s!"{name}: no output at the moved tuple"
    let up := binary f [1] #[moved w]
    let last := one.program.nodes.size - 1
    let shifted := { one with outputs := [up] }
    pure { cases := #[compare,
      ← shifted.case s!"{name}-moved" #["compare", "certify"] false #["failed", "failed"],
      ← { shifted with
            witness := witnessAt one.program.nodes.size last { values? := some [up] }
            choices := entryAt one.program.nodes.size last { steps := 1 } }.case
          s!"{name}-moved-witnessed" #["certify"] true #["certified"]] }

/-- **The parts of the kit**: orders, trace, types, and the pointwise part of every entry at every
format of `formats`. -/
def parts : List Part :=
  [orders, trace, types] ++ Pointwise.entries.flatMap fun op => formats.map (pointwise op)

/-! ## Running and writing the kit -/

/-- What `run` did: the number of cases that passed, and what the parts leave out. -/
structure Summary where
  /-- The number of cases, every one of which passed. -/
  cases : Nat
  /-- What the parts leave out, each with the reason. -/
  omitted : Array String

/-- **Build the parts named by a prefix in `names`, or every part when `names` is empty, on
`jobs` threads, run every case, and write each case to `directory` when it is given**, with the
index (module documentation). It fails, naming every case whose report is not the case's and
every part that failed to build. -/
def run (jobs : Nat) (directory : Option System.FilePath := none) (names : List String := []) :
    IO Summary := do
  let selected := (parts.filter fun p => names.isEmpty || names.any (p.name.startsWith ·)).toArray
  if selected.isEmpty then
    throw <| IO.userError s!"conformance: no part of the kit is named {names}"
  if let some dir := directory then IO.FS.createDirAll dir
  let results ← IO.mkRef (Array.replicate selected.size (none : Option (Except String Built)))
  let next ← IO.mkRef 0
  let worker : IO Unit := do
    repeat
      let index ← next.modifyGet fun i => (i, i + 1)
      let some part := selected[index]? | break
      let outcome : Except String Built := do
        let built ← part.build ()
        let failures := built.cases.filterMap fun c => match c.run with
          | .ok () => none
          | .error e => some e
        unless failures.isEmpty do throw ("\n".intercalate failures.toList)
        pure built
      if let (.ok built, some dir) := (outcome, directory) then
        for c in built.cases do
          IO.FS.writeFile (dir / s!"{c.name}.json") c.toJson.compress
      results.modify (·.set! index (some outcome))
  let tasks ← (List.range (max 1 (min jobs selected.size))).mapM fun _ =>
    IO.asTask worker .dedicated
  for task in tasks do
    if let .error e := ← IO.wait task then throw e
  let mut cases : Array String := #[]
  let mut omitted : Array String := #[]
  let mut errors : Array String := #[]
  for (part, outcome) in selected.zip (← results.get) do
    match outcome with
    | some (.ok built) =>
        cases := cases ++ built.cases.map (·.name)
        omitted := omitted ++ built.omitted
    | some (.error e) => errors := errors.push s!"{part.name}: {e}"
    | none => errors := errors.push s!"{part.name}: not built"
  unless errors.isEmpty do
    throw <| IO.userError ("\n".intercalate errors.toList)
  if let some dir := directory then
    IO.FS.writeFile (dir / "index.json") (Json.mkObj [("format", Lean.toJson formatName),
      ("version", Lean.toJson formatVersion), ("cases", Lean.toJson cases),
      ("omitted", Lean.toJson omitted)]).compress
  pure { cases := cases.size, omitted }

end TorchLean.Conformance
