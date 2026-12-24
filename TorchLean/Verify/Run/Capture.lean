/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed
public import TorchLean.Verify.Witness.Check
public import TorchLean.Verify.Capture.Settings

/-!
# The capture of a run under settings

A run under settings (`TorchLean.Verify.Run`) records what it did as a capture document of the typed
program it ran, in the form TorchLean's checker and loaders read (`TorchLean.NN.IR.Loaded`):

* `"artifact"`: the program's steps, the words of its constants and the names of its steps
  (`TypedProgram.artifact`);
* `"arguments"` and `"reference_outputs"`: the inputs and the outputs of the run, as element type,
  shape and words;
* `"witness"`: the choices made at each step where they are known, the order of each order site and
  the schedule of each schedule site (`Witness.Run`), and with the full capture every operator
  step's outputs;
* `"settings"`: the settings the run set and those it read back, under the frameworks' names
  (`Capture.Settings`);
* `"node_hashes"`: one hash of the outputs of each step whose outputs have words (`NodeHashes`),
  so that a check that recomputes the run from the arguments and the choices can name the first
  step where the two part; a step that returns index tuples, such as the token ids an embedding
  reads, has no words and no hash;
* `"fingerprint"`: what the run ran at and with (`Fingerprint`): the hash of the resolved choices,
  the hash of the program's artifact with its weights, the backend, Lean's version, the platform and
  the torch runtime.

By default a capture holds the outputs, the choices and the hashes, and the checker recomputes
every other value; the full capture holds every operator step's outputs too. A step's hash is the
64-bit FNV-1a hash of its outputs' shapes and words (`outputsHash`), which reads every byte of a
word and which anyone can recompute from the words.

`NodeHashes.ofJson` reads the member back, and `NodeHashes.firstMismatch` names the first step
whose recorded hash a recomputed run does not give, which a refused record's check reports
(`checkRecord`).
-/

@[expose] public section

namespace TorchLean.IR

open Lean
open IR.Program (Value Machine)

/-! ## Hashes of outputs -/

/-- The 64-bit FNV-1a offset basis. -/
def fnvBasis : UInt64 := 14695981039346656037

/-- The 64-bit FNV-1a prime. -/
def fnvPrime : UInt64 := 1099511628211

/-- 64-bit FNV-1a over the `bytes` little-endian bytes of the word `w`. -/
def fnvWord (h : UInt64) (w : Nat) (bytes : Nat := 8) : UInt64 :=
  (List.range bytes).foldl (fun h k => (h ^^^ ((w >>> (8 * k)) % 256).toUInt64) * fnvPrime) h

/-- The bytes a hash reads of a word of the element type `d`: eight for each 64 bits of its width,
rounded up, so every bit of a word is hashed. -/
def wordBytes (d : DType) : Nat :=
  let bits := match d with
    | .binary f => f.bitWidth
    | .integer _ (some width) => width
    | _ => 1
  8 * ((bits + 63) / 64)

/-- **The hash of a step's outputs**: 64-bit FNV-1a over, for each output in order, its rank and its
extents, each as eight little-endian bytes, and then its words, each as the little-endian bytes of
its element type (`wordBytes`: eight for a word of at most 64 bits, sixteen for one of binary128).
-/
def outputsHash (outs : List (DType × Shape × Array Nat)) : UInt64 :=
  outs.foldl (init := fnvBasis) fun h (d, s, words) =>
    words.foldl (fnvWord · · (wordBytes d)) (s.foldl fnvWord (fnvWord h s.length))

/-- The hash as sixteen lowercase hexadecimal digits. -/
def hashText (h : UInt64) : String :=
  let digits := Nat.toDigits 16 h.toNat
  String.ofList (List.replicate (16 - digits.length) '0' ++ digits)

/-- Whether a step has an output of index tuples, which has no words (`Program.Value.words`), so
that a capture holds neither its hash nor its outputs. -/
def wordless (outs : List Port) : Bool := outs.any (·.kind matches .index _)

/-- The hashes of the steps of a trace of the reference runtime, by step id: of every step but
those with an output of index tuples (`wordless`). -/
def traceHashes (t : Array (List (Value Machine.reference))) :
    Except String (List (Nat × UInt64)) :=
  t.toList.zipIdx.filterMapM fun (vs, i) =>
    if wordless (vs.map (·.type.port)) then pure none
    else do pure (some (i, outputsHash (← vs.mapM (·.words))))

/-- **The hashes a capture records**: one per step, by step id. -/
structure NodeHashes where
  /-- The hash of each listed step's outputs. -/
  steps : List (Nat × UInt64)
  deriving BEq, Inhabited, Repr

namespace NodeHashes

/-- The version of the JSON of the hashes. -/
def formatVersion : Nat := 1

/-- The name of the hash. -/
def algorithm : String := "fnv1a-64"

/-- The JSON of one step's hash: `[id, "hex"]`. -/
def ofStep (q : Nat × UInt64) : Json := .arr #[Lean.toJson q.1, .str (hashText q.2)]

/-- The members of the JSON of the hashes. -/
def fields (h : NodeHashes) : List (String × Json) :=
  [("algorithm", .str algorithm), ("steps", .arr (h.steps.toArray.map ofStep)),
    ("version", Lean.toJson formatVersion)]

/-- The JSON of the hashes:
`{"version": 1, "algorithm": "fnv1a-64", "steps": [[id, "hex"], ...]}`. -/
def toJson (h : NodeHashes) : Json := Json.mkObj h.fields

/-- The `"node_hashes"` member of a capture document that records the hashes `h`. -/
def member (h : NodeHashes) : String × Json := ("node_hashes", h.toJson)

/-- A hash from its sixteen hexadecimal digits. -/
def ofHex (ctx : String) (s : String) : Except String UInt64 := do
  unless s.length == 16 do throw s!"JSON: {ctx}: a hash is sixteen hexadecimal digits, not {s}"
  s.toList.foldlM (init := (0 : UInt64)) fun acc c => do
    let d ← if c.isDigit then pure (c.toNat - '0'.toNat)
      else if 'a' ≤ c && c ≤ 'f' then pure (c.toNat - 'a'.toNat + 10)
      else throw s!"JSON: {ctx}: {c} is no lowercase hexadecimal digit"
    pure (acc * 16 + d.toUInt64)

/-- One step's hash from the JSON `ofStep` writes. -/
def step (json : Json) : Except String (Nat × UInt64) := do
  let xs ← TorchLean.Json.array "node_hashes.steps" json
  if h : xs.size = 2 then
    pure (← TorchLean.Json.nat "node_hashes.steps" xs[0],
      ← ofHex "node_hashes.steps" (← xs[1].getStr?))
  else throw s!"JSON: node_hashes.steps: a hash is [id, hex], not {json.compress}"

/-- The hashes of the JSON `NodeHashes.toJson` writes, of version `formatVersion` and algorithm
`algorithm`. -/
def ofJson (json : Json) : Except String NodeHashes := do
  let o ← TorchLean.Json.exactObject "node_hashes" ["algorithm", "steps", "version"] json
  let version ← TorchLean.Json.natField "node_hashes" "version" o
  unless version = formatVersion do
    throw s!"node_hashes: version {version}, not {formatVersion}"
  let name ← (← TorchLean.Json.field "node_hashes" "algorithm" o).getStr?
  unless name == algorithm do throw s!"node_hashes: the hash {name}, not {algorithm}"
  pure { steps := (← (← TorchLean.Json.array "node_hashes.steps"
    (← TorchLean.Json.field "node_hashes" "steps" o)).mapM step).toList }

/-- The hashes of a capture document's `"node_hashes"` member, `none` where it has none. -/
def ofDocument (document : Json) : Except String (Option NodeHashes) :=
  match document.getObjVal? "node_hashes" with
  | .ok json => some <$> ofJson json
  | .error _ => pure none

/-- The first listed step whose hash in `h` is not the one `recomputed` gives, if any. -/
def firstMismatch (h : NodeHashes) (recomputed : List (Nat × UInt64)) : Option Nat :=
  (h.steps.find? fun (i, x) => recomputed.lookup i != some x).map (·.1)

end NodeHashes

/-! ## The fingerprint -/

/-- **What a capture ran at and with**: the hash of the choices its settings resolved to on the
program (`choices`), the hash of the program's artifact, which holds its weights (`program`), the
backend, Lean's version and the platform, and the torch runtime where one ran (`torch?`). It is a
record for whoever compares two captures. A check does not read it: it resolves its own settings on
the recorded program. -/
structure Fingerprint where
  /-- The hash (`jsonHash`) of the JSON of the resolved choices (`IR.Choices.toJson`), which the
  Python package computes the same way. -/
  choices : String
  /-- The hash of the program's artifact, its constants included. -/
  program : String
  /-- The backend the run ran on. -/
  backend : String
  /-- `Lean.versionString` of the program that ran. -/
  lean : String := Lean.versionString
  /-- `System.Platform.target`. -/
  platform : String := System.Platform.target
  /-- The release of the torch runtime, where one ran. -/
  torch? : Option String := none
  deriving BEq, Inhabited, Repr

namespace Fingerprint

/-- The version of the JSON of a fingerprint. -/
def formatVersion : Nat := 1

/-- The hash of a JSON value: 64-bit FNV-1a over the bytes of its compact text. -/
def jsonHash (json : Json) : String :=
  hashText (json.compress.toUTF8.foldl (fun h b => (h ^^^ b.toUInt64) * fnvPrime) fnvBasis)

/-- The JSON of a fingerprint: `{"version": 1, "hash": "fnv1a-64", "choices": hex,
"program": hex, "backend": name, "lean": version, "platform": target, "torch": release or null}`. -/
def toJson (f : Fingerprint) : Json :=
  Json.mkObj [("backend", .str f.backend), ("choices", .str f.choices),
    ("hash", .str NodeHashes.algorithm),
    ("lean", .str f.lean), ("platform", .str f.platform), ("program", .str f.program),
    ("torch", (f.torch?.map Json.str).getD .null),
    ("version", Lean.toJson formatVersion)]

/-- The `"fingerprint"` member of a capture document. -/
def member (f : Fingerprint) : String × Json := ("fingerprint", f.toJson)

end Fingerprint

/-! ## The document -/

/-- **The artifact of a typed program**: its steps with the words of each constant
(`Program.Value.words`), its outputs and its names. A step whose payload is a custom operation or
a call, which a document cannot hold, is refused with its id. -/
def TypedProgram.artifact (p : TypedProgram) : Except String Artifact := do
  let nodes ← p.program.nodes.mapIdxM fun i t => match p.payload.content i with
    | .const v => do pure ⟨t, some (← v.words).2.2⟩
    | .custom _ | .call _ =>
        throw s!"capture: step {i}: a custom operation or a call has no form in a capture document"
    | .none => pure ⟨t, none⟩
  pure { nodes, outputs := p.program.outputs, names := p.names }

/-- The JSON of values of the reference runtime, as element type, shape and words
(`tensorToJson`). -/
def valuesJson (vs : List (Value Machine.reference)) : Except String Json := do
  pure (.arr (← vs.mapM fun v => do
    let (d, s, w) ← v.words
    pure (tensorToJson d s w)).toArray)

/-- **The capture document of a run of `p` on `backend`**: its artifact, the arguments `args`, the
outputs `outputs` (already in the JSON of tensors), the witness `witness`, the settings `settings`,
the hashes `hashes` and the fingerprint, with the resolved choices `choices` and the torch runtime
`torch?`, and the device the program's platform steps read where it is not the CPU. -/
def captureDocument (p : TypedProgram) (backend : String) (args : Array (Value Machine.reference))
    (outputs : Json) (witness : Witness.Run) (settings : Capture.Settings) (hashes : NodeHashes)
    (choices : IR.Choices) (torch? : Option String := none) : Except String Json := do
  let artifact := (← p.artifact).toJson
  let fingerprint : Fingerprint :=
    { choices := Fingerprint.jsonHash choices.toJson, program := Fingerprint.jsonHash artifact,
      backend, torch? }
  let platform := if p.payload.device == .cpu then []
    else [("reference_platform", Json.str p.payload.device.cliName)]
  pure (Json.mkObj ([("artifact", artifact), ("arguments", ← valuesJson args.toList),
    ("reference_outputs", outputs), ("witness", ← Witness.toJson witness), settings.member,
    hashes.member, fingerprint.member] ++ platform))

end TorchLean.IR
