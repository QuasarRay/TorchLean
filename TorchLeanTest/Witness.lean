/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Witness
public import TorchLean.Verify.Capture
public import TorchLean.Verify.Conformance
public import TorchLean.Verify.Capture.Error
public import TorchLean.Verify.Capture.Settings
public import TorchLean.Verify.Reveal.Native
public import TorchLean.Verify.Reveal.Run
public meta import TorchLean.Verify.Witness.Check
public meta import TorchLean.Verify.Conformance
public meta import TorchLean.Verify.Capture.Settings

/-!
# Witnesses, the certify request and capture settings

The JSON of resolved choices and of capture settings reads back, through text too, and the
decoders reject another version, an unknown key and a name listed twice. The witness of the
conformance kit's binary32 trace (an `exp`, then a sum) decodes, and the decoder rejects ids out of
order or out of range, an order at a step without one, a site the operator lacks and outputs at an
input step. `near?` is checked one step apart in binary16, bfloat16, binary32 and binary64. The
kit's trace cases (`TorchLeanTest.Conformance`) check that the trace is certified with its
witnessed outputs under one step and refused without them or at no step.

The certify request: `Capture.check` without choices is the old call (row A23). `run` checks that
on the ten recorded block documents of
`TorchLeanTest/IR` `certify` with the empty choices gives `compare`'s verdict, under both NaN
policies, and that a changed reference word fails both; that the five flow documents are refused
as unsupported; and that the order revealed from a Lean pairwise fold, as a witness
(`Witness.ofOrders`), certifies a sum whose program says left fold under the covering orders,
which `compare` and the uncertified run refuse.
-/

@[expose] public section

namespace TorchLeanTest.Witness

open Lean TorchLean TorchLean.IR
open TorchLean.IR.Program (Value Machine)

/-! ## Resolved choices and settings -/

-- The old call is the call with the empty choices.
example (d : Json) (r : Array String) (b : Bool) : Capture.check d r b = Capture.check d r b {} :=
  rfl

/-- Choices with a default and one entry of each kind of setting. -/
def choices : Choices :=
  { default := { rule := .covering, steps := 1 }
    entries := #[none, some
      { rule := .anyStart, orders := [("order", [.pairwise, .leftFold])]
        schedules := [("schedule", [.online ⟨64⟩, .twoPass])], steps := 2 }] }

-- The JSON of any choices reads back, and so does its text.
example : Choices.ofJson choices.toJson = .ok choices := Choices.ofJson_toJson choices
#guard match Json.parse choices.toJson.compress >>= Choices.ofJson with
  | .ok c => c == choices
  | .error _ => false
-- Another version, an unknown key and an unknown rule are rejected.
#guard (Choices.ofJson (choices.toJson.setObjVal! "version" (toJson 2))).toOption.isNone
#guard (Choices.ofJson (choices.toJson.setObjVal! "witness" .null)).toOption.isNone
#guard (Choices.ofJson (choices.toJson.setObjVal! "default"
  ((Choices.Entry.toJson {}).setObjVal! "rule" "free"))).toOption.isNone

/-- Settings that a PyTorch run requested and read back. -/
def settings : Capture.Settings :=
  { requested := [("torch.get_float32_matmul_precision", "highest")]
    readBack := [("torch.backends.cuda.matmul.allow_tf32", false),
      ("torch.backends.cudnn.benchmark", false)] }

example : Capture.Settings.ofJson settings.toJson = .ok settings :=
  Capture.Settings.ofJson_toJson settings (by decide) (by decide)
#guard match Capture.Settings.ofDocument (Json.mkObj [("settings", settings.toJson)]) with
  | .ok (some s) => s == settings
  | _ => false
#guard Capture.Settings.ofDocument (Json.mkObj []) matches .ok none
-- A name listed twice is rejected.
#guard (Capture.Settings.ofJson ({ settings with
  requested := settings.requested ++ settings.requested } :
    Capture.Settings).toJson).toOption.isNone

-- The error budget is one of FloatLib's certificates.
example (bound : Rat)
    (produce : FloatLib.Numerics.Refine.Spec ((Json × IR.Tensors) × Json × IR.Tensors)
      (Unit × Unit)) :=
  (Capture.errorBound bound).refines produce

/-! ## A witnessed trace -/

/-- The trace of the conformance kit: input `0`, its exponential, and the sum of that, at binary32
(`TorchLean.Conformance.traced`, whose certify cases the kit runs). -/
def trace : Program := Conformance.traced.program

/-- A binary32 vector of two entries from its words. -/
def vector (a b : Nat) : Json := tensorToJson (.binary .binary32) [2] #[a, b]

/-- The witness of the kit's trace, that the `exp` step gave `1` one step up twice. -/
def witness : Json := (Witness.toJson Conformance.traced.witness).toOption.getD .null

/-- `Witness.ofJson` on `trace`. -/
def decode (steps : Json) : Except String Witness.Run :=
  Witness.ofJson trace (Json.mkObj [("version", toJson 1), ("steps", steps)])

#guard match decode (witness.getObjValD "steps") with
  | .ok w =>
      w.size == 3 && (Witness.Run.at w 1).values?.isSome && (Witness.Run.at w 2).orders.isEmpty
  | .error _ => false
#guard match decode (Json.arr #[Json.arr #[toJson 2, Json.mkObj [("orders",
    Json.mkObj [("order", "pairwise")])]]]) with
  | .ok w => (Witness.Run.at w 2).orders == [("order", .pairwise)]
  | .error _ => false
-- Ids out of order or out of range, an order where there is none, a site the operator lacks,
-- outputs at an input step, an unknown key and another version are rejected.
#guard (decode (Json.arr #[Json.arr #[toJson 2, Json.mkObj []],
  Json.arr #[toJson 1, Json.mkObj []]])).toOption.isNone
#guard (decode (Json.arr #[Json.arr #[toJson 3, Json.mkObj []]])).toOption.isNone
#guard (decode (Json.arr #[Json.arr #[toJson 1, Json.mkObj [("orders",
  Json.mkObj [("order", "pairwise")])]]])).toOption.isNone
#guard (decode (Json.arr #[Json.arr #[toJson 2, Json.mkObj [("orders",
  Json.mkObj [("lanes", "pairwise")])]]])).toOption.isNone
#guard (decode (Json.arr #[Json.arr #[toJson 0, Json.mkObj [("values",
  Json.arr #[vector 0 0])]]])).toOption.isNone
#guard (decode (Json.arr #[Json.arr #[toJson 1, Json.mkObj [("order", .null)]]])).toOption.isNone
#guard (Witness.ofJson trace (witness.setObjVal! "version" (toJson 2))).toOption.isNone
-- A witness reads back from its JSON.
#guard match decode (witness.getObjValD "steps") >>= Witness.toJson with
  | .ok json => json == witness
  | .error _ => false

/-- Whether the binary words `a` and `b` of `format`, as scalars, lie within `k` steps. -/
def near (format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat) (k a b : Nat) : Bool :=
  match loadValue Machine.reference (tensorToJson (.binary format) [] #[a]),
    loadValue Machine.reference (tensorToJson (.binary format) [] #[b]) with
  | .ok v, .ok w => Witness.near? k [v] [w]
  | _, _ => false

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat) in
-- At the least normal word of each format, the next word is one step away and the one after two.
#guard [FloatFormat.binary16, FloatFormat.bfloat16, FloatFormat.binary32,
    FloatFormat.binary64].all fun f =>
  let w := 2 ^ f.fracWidth
  near f 1 w (w + 1) && near f 0 w w && !near f 0 w (w + 1) && !near f 1 w (w + 2) &&
    near f 2 w (w + 2)

/-! ## Recorded documents and a revealed order -/

/-- The ten recorded documents of `TorchLeanTest/IR` without control flow. -/
def blocks : List String := ["backward", "item_arithmetic", "moe", "random", "reductions", "scales",
  "scatter", "select_and_scatter", "top_k", "tuple_ops"]

/-- The five recorded documents with control flow. -/
def flows : List String := ["integer_division", "item", "nonzero", "platform", "while_batched"]

/-- The status of the finding of `request` in a report. -/
def status (report : Json) (request : String) : Option String := do
  let checks ← (report.getObjValD "checks").getArr?.toOption
  let finding ← checks.find? (·.getObjValD "name" == .str request)
  (finding.getObjValAs? String "status").toOption

/-- The document with its first reference word replaced by another word. -/
def changed (document : Json) : Option Json := do
  let outputs ← (document.getObjValD "reference_outputs").getArr?.toOption
  let first ← outputs[0]?
  let bits ← (first.getObjValAs? (Array Nat) "bits").toOption
  let word ← bits[0]?
  let first := first.setObjVal! "bits" (toJson (bits.set! 0 (if word == 0 then 1 else 0)))
  pure (document.setObjVal! "reference_outputs" (Json.arr (outputs.set! 0 first)))

/-- The sum of a vector of eight entries in the order `o`. -/
def sum8 (o : Tensor.ReduceOrder) :=
  Op.reduce (s := [8]) .sum (List.finRange _) false (fun h => absurd h (by decide)) o

/-- Input `0` and its sum in the order `o`. -/
def sumGraph (o : Tensor.ReduceOrder) : Graph where
  nodes := #[.input 0 (.value [8]), .op ⟨_, _, sum8 o⟩ #[⟨0, 0⟩]]
  outputs := #[⟨1, 0⟩]

/-- The binary32 entries `1, 2^24, 1, -2^24, 1, 1, 1, 1`, whose left fold is `4` and pairwise sum
`5`. -/
def entries : Json :=
  tensorToJson (.binary .binary32) [8] #[0x3F800000, 0x4B800000, 0x3F800000, 0xCB800000,
    0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000]

/-- A graph payload of no constant and no custom program at binary32. -/
def noPayload :
    @Payload (Reference.Carrier (.binary .binary32)) (Reference.storage (.binary .binary32)) :=
  @Payload.mk _ (Reference.storage (.binary .binary32)) (fun _ => none) fun _ => none

/-- The capture document of the left-fold sum of `entries` with the reference output of the sum
in the order `o`. -/
def sumDocument (o : Tensor.ReduceOrder) : Except String Json := do
  let artifact ← Artifact.ofGraph (sumGraph .leftFold) (.binary .binary32) noPayload
  let (p, P) ← (← Artifact.ofGraph (sumGraph o) (.binary .binary32) noPayload).load .reference
    ⟨fun _ => none, fun _ => none⟩
  let (outs, _) ← p.eval Machine.reference P #[← loadValue Machine.reference entries]
  pure (Json.mkObj [("artifact", artifact.toJson), ("arguments", Json.arr #[entries]),
    ("reference_outputs", Json.arr (← outs.mapM valueToJson).toArray)])

/-- The pairwise sum of `Float` values, as a kernel to reveal. -/
def pairs : Reveal.Kernel Float :=
  Reveal.Kernel.ofFn
    { implementation := "pairwise", library := "lean", version := "1", device := "cpu"
      dtype := "binary64" }
    (Reveal.float .binary64) fun n x => Tensor.ReduceOrder.pairwise.fold n (· + ·) 0 x

/-- Check the agreement of `certify` and `compare` on the recorded documents, the refusal of the
flow documents, and a revealed order as a witness. -/
def run : IO Unit := do
  for name in blocks do
    let path : System.FilePath := s!"TorchLeanTest/IR/{name}.json"
    let document ← Json.readFile path
    let some other := changed document
      | throw <| IO.userError s!"{path}: no reference word to change"
    for bitwise in [false, true] do
      for (doc, expected) in [(document, none), (other, some "failed")] do
        let report := Capture.check doc #["compare", "certify"] bitwise
        let compare := status report "compare"
        let certify := status report "certify"
        unless (compare == some "compared") == (certify == some "certified") &&
            (expected.isNone || compare == expected && certify == expected) do
          throw <| IO.userError s!"{path} (bitwise {bitwise}): compare {compare}, certify \
            {certify}: {report.compress}"
  for name in flows do
    let path : System.FilePath := s!"TorchLeanTest/IR/{name}.json"
    let report := Capture.check (← Json.readFile path) #["certify"]
    unless status report "certify" == some "unsupported" do
      throw <| IO.userError s!"{path}: certify is not unsupported: {report.compress}"
  let record ← IO.ofExcept (← pairs.reveal 8)
  let document ← IO.ofExcept (sumDocument record.order)
  let (p, _) ← IO.ofExcept (load document)
  let witness ← IO.ofExcept (Witness.toJson (Witness.ofOrders p fun i =>
    if i = 1 then some record.order else none))
  let covering : Choices := { default := { rule := .covering } }
  let certify (doc : Json) (A : Choices) := status (Capture.check doc #["certify"] true A) "certify"
  unless status (Capture.check document #["compare"] true) "compare" == some "failed" &&
      certify (document.setObjVal! "witness" witness) covering == some "certified" &&
      certify document covering == some "failed" &&
      certify (document.setObjVal! "witness" witness) {} == some "failed" do
    throw <| IO.userError s!"the revealed order {repr record.order} does not certify the sum alone"

end TorchLeanTest.Witness
