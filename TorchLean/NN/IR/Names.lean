/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
import all Lean.Data.Json.Basic
import all Lean.Data.Json.FromToJson.Basic

/-!
# Names of program steps

A program's steps are numbered, and the frontends that wrote it often knew more: the module a step
ran in, the functions it was computed in, the `let` it was bound by. `Names` keeps that knowledge
beside the program, one `Names.Entry` per step by position, or no entries at all. Nothing that
checks, runs or differentiates a program reads it, so a program with names runs as the same
program without them.

An entry holds
- `paths`: the layer paths of the step, segment by segment, one for each name the frontend gives
  it (a module reachable by two paths has both);
- `calls`: the functions it was computed in, innermost first;
- `lets`: the `let` names of the values it computes, innermost first;
- `phase?`: `forward` or `backward`, where the frontend marks the phase;
- `role?`: `params`, `buffers` or `constants`, for a constant the frontend lists as a parameter, a
  buffer or a lifted constant.

A name the frontend does not give stays absent: an empty list or `none`. Inputs, outputs and
activations are what the program's structure says they are, so they are not recorded here.

A recorder that runs code collects names as regions (`Names.Frame`): a layer path segment, a call
of a named function or a `let` value, each around the steps recorded inside it. `Entry.enter` adds
one region to a step's entry, and `Names.ofSpans` builds the entries of a recording from the
regions it closed, innermost first.

## JSON

The sidecar is the optional `"names"` member of an artifact of format `torchlean.ir`:

```json
{"version": 1, "paths": [[], [["model", "layers", "0", "mlp"]]], "calls": [[], []],
 "let": [[], []], "phase": [null, "forward"], "role": [null, null]}
```

Its five columns run parallel to each other, one entry per step: a list of paths, a list of
function names, a list of `let` names, a phase or null and a role or null. `version` is
`Names.formatVersion`. `Names.ofJson` rejects another version, columns of different lengths and an
unknown or a missing key, and checks nothing against the steps. `Names.ofJson_toJson` proves that
decoding the JSON of any sidecar returns it.
-/

@[expose] public section

open Lean

namespace TorchLean.Json

/-- Decoding the encodings of an array returns the array when `dec` inverts `enc`. -/
theorem mapM_map_eq_ok {β γ : Type} {enc : β → γ} {dec : γ → Except String β}
    (h : ∀ x, dec (enc x) = .ok x) (xs : Array β) : (xs.map enc).mapM dec = .ok xs := by
  rw [Array.mapM_map, show dec ∘ enc = (pure ·) from funext h, Array.mapM_pure]
  simp [pure, Except.pure]

/-- The JSON array of a list of strings. -/
def ofStrings (l : List String) : Json := .arr (l.toArray.map Json.str)

/-- The list of strings of a JSON array of strings. -/
def strings (ctx : String) (json : Json) : Except String (List String) := do
  pure (← (← array ctx json).mapM (string ctx)).toList

/-- A list of strings reads back from its JSON array. -/
theorem strings_ofStrings (ctx : String) (l : List String) : strings ctx (ofStrings l) = .ok l := by
  simp only [strings, ofStrings, array, bind, Except.bind]
  rw [mapM_map_eq_ok (dec := string ctx) (fun _ => rfl)]
  simp [pure, Except.pure]

/-- The JSON of an optional word of a finite type: its name, or null. -/
def ofWord {β : Type} (name : β → String) : Option β → Json
  | some b => .str (name b)
  | none => .null

/-- An optional word of a finite type, every value of which `all` lists, by its name, or none from
null. -/
def word {β : Type} (all : List β) (name : β → String) (ctx : String) :
    Json → Except String (Option β)
  | .null => pure none
  | .str s => match all.find? (name · == s) with
    | some b => pure (some b)
    | none => throw s!"JSON: {ctx}: unknown name {s}"
  | json => typeError ctx "a name or null" json

/-- An optional word reads back from its JSON when looking each value's name up in `all` finds that
value. -/
theorem word_ofWord {β : Type} {all : List β} {name : β → String} {ctx : String}
    (h : ∀ b, all.find? (name · == name b) = some b) (b? : Option β) :
    word all name ctx (ofWord name b?) = .ok b? := by
  cases b? with
  | none => rfl
  | some b => simp [ofWord, word, h, pure, Except.pure]

end TorchLean.Json

namespace TorchLean.IR

namespace Names

/-- The phase of the computation a step belongs to. -/
inductive Phase where
  /-- The forward computation, such as JAX's steps under `jvp(…)` and outside `transpose(…)`. -/
  | forward
  /-- The backward computation, such as JAX's steps under `transpose(…)`. -/
  | backward
  deriving DecidableEq, Repr, Inhabited

/-- What a constant step holds for the model, where the frontend lists it. -/
inductive Role where
  /-- A parameter: PyTorch's `named_parameters()`, an ONNX initializer read as a weight, a model
  slot of a Lean model that is trainable or frozen. -/
  | params
  /-- A buffer: PyTorch's `named_buffers()`, an ONNX initializer read only as running statistics,
  a buffer slot of a Lean model. -/
  | buffers
  /-- A constant the frontend lifted out of the code, such as torch.export's lifted tensor
  constants. -/
  | constants
  deriving DecidableEq, Repr, Inhabited

/-- Every phase. -/
def Phase.all : List Phase := [.forward, .backward]

/-- The name of a phase, as specs and the JSON write it. -/
def Phase.name : Phase → String
  | .forward => "forward"
  | .backward => "backward"

/-- Every role. -/
def Role.all : List Role := [.params, .buffers, .constants]

/-- The name of a role, as specs and the JSON write it. -/
def Role.name : Role → String
  | .params => "params"
  | .buffers => "buffers"
  | .constants => "constants"

/-- The names of one step. A field is empty where the frontend gives no such name. -/
structure Entry where
  /-- The layer paths, segment by segment, one for each name of the step. -/
  paths : List (List String) := []
  /-- The functions the step was computed in, innermost first. -/
  calls : List String := []
  /-- The `let` names of the values the step computes, innermost first. -/
  lets : List String := []
  /-- The phase, where the frontend marks it. -/
  phase? : Option Phase := none
  /-- The role of a constant, where the frontend lists it. -/
  role? : Option Role := none
  deriving DecidableEq, Repr, Inhabited

/-- A region of a recording: the steps recorded inside it get its name. -/
inductive Frame where
  /-- A layer, by the path segment it adds, such as `"0"` for the first layer of a sequence. -/
  | layer (segment : String)
  /-- A call of the named function. -/
  | call (fn : String)
  /-- The computation of the value of a `let`, by its name. -/
  | value (name : String)
  deriving DecidableEq, Repr, Inhabited

/-- The entry of a step of the region `frame` whose entry inside the region is `e`: a layer segment
goes before every path (a step with no path gets the one-segment path), a call or a `let` name after
the ones inside it. -/
def Entry.enter (e : Entry) : Frame → Entry
  | .layer segment => { e with paths := match e.paths with
      | [] => [[segment]]
      | paths => paths.map (segment :: ·) }
  | .call fn => { e with calls := e.calls ++ [fn] }
  | .value name => { e with lets := e.lets ++ [name] }

end Names

/-- The names of a program's steps: entry `i` names step `i`, and a step past the last entry has no
names. No entries at all is a program without names. -/
structure Names where
  /-- The entries, by step. -/
  entries : Array Names.Entry := #[]
  deriving DecidableEq, Repr, Inhabited

namespace Names

/-- The entry of step `i`: none past the last entry. -/
def get (n : Names) (i : Nat) : Entry := n.entries.getD i {}

/-- The names of the `size` steps of a recording from the regions it closed, each a range of steps
`[start, stop)` and its frame, in the order they closed, so a region closes before the regions
around it. No regions give no entries. -/
def ofSpans (size : Nat) (spans : Array (Nat × Nat × Frame)) : Names :=
  if spans.isEmpty then {} else
    ⟨spans.foldl (init := Array.replicate size {}) fun entries (start, stop, frame) =>
      (List.range' start (stop - start)).foldl (init := entries) fun entries i =>
        entries.modify i (·.enter frame)⟩

/-- The names along a renumbering: entry `j` of the result is the first nonempty entry of `n` among
the steps `i` with `node i = j`, for the `size` steps of the result and the steps `i < count` of
`n`. No entries give no entries. -/
def along (n : Names) (size count : Nat) (node : Nat → Nat) : Names :=
  if n.entries.isEmpty then {} else
    ⟨(List.range count).foldl (init := Array.replicate size {}) fun entries i =>
      if entries.getD (node i) {} = {} then entries.modify (node i) fun _ => n.get i
      else entries⟩

/-- The names with the role of step `i` set to `role`, where the sidecar has an entry for it. -/
def setRole (n : Names) (i : Nat) (role : Role) : Names :=
  ⟨n.entries.modify i fun e => { e with role? := some role }⟩

/-- The version of the JSON of a sidecar, which `Names.ofJson` requires. -/
def formatVersion : Nat := 1

/-- The entries of five columns: entry `i` holds row `i` of each, the columns past the first
read as empty where they are shorter. -/
def ofColumns (paths : Array (List (List String))) (calls lets : Array (List String))
    (phases : Array (Option Phase)) (roles : Array (Option Role)) : Array Entry :=
  Array.ofFn (n := paths.size) fun i =>
    ⟨paths[i], calls.getD i [], lets.getD i [], phases.getD i none, roles.getD i none⟩

/-- The columns of entries give back the entries. -/
theorem ofColumns_columns (es : Array Entry) :
    ofColumns (es.map (·.paths)) (es.map (·.calls)) (es.map (·.lets)) (es.map (·.phase?))
      (es.map (·.role?)) = es := by
  apply Array.ext
  · simp [ofColumns]
  · intro i h₁ h₂
    simp [ofColumns, Array.getD, h₂]

open TorchLean.Json

/-- The JSON of a list of paths: an array of string arrays. -/
def pathsToJson (paths : List (List String)) : Json := .arr (paths.toArray.map ofStrings)

/-- The list of paths of the JSON `pathsToJson` writes. -/
def pathsOfJson (json : Json) : Except String (List (List String)) := do
  pure (← (← array "names.paths" json).mapM (strings "names.paths")).toList

/-- A list of paths reads back from its JSON. -/
theorem pathsOfJson_pathsToJson (paths : List (List String)) :
    pathsOfJson (pathsToJson paths) = .ok paths := by
  simp only [pathsOfJson, pathsToJson, array, bind, Except.bind]
  rw [mapM_map_eq_ok (strings_ofStrings "names.paths")]
  simp [pure, Except.pure]

/-- Looking a phase's name up finds the phase. -/
theorem Phase.find_name (p : Phase) : Phase.all.find? (Phase.name · == p.name) = some p := by
  cases p <;> rfl

/-- Looking a role's name up finds the role. -/
theorem Role.find_name (r : Role) : Role.all.find? (Role.name · == r.name) = some r := by
  cases r <;> rfl

/-- The members of the JSON of a sidecar: its version and one column per field of its entries. -/
def fields (n : Names) : List (String × Json) :=
  [("version", Lean.toJson formatVersion),
    ("paths", .arr (n.entries.map (pathsToJson ·.paths))),
    ("calls", .arr (n.entries.map (ofStrings ·.calls))),
    ("let", .arr (n.entries.map (ofStrings ·.lets))),
    ("phase", .arr (n.entries.map (ofWord Phase.name ·.phase?))),
    ("role", .arr (n.entries.map (ofWord Role.name ·.role?)))]

/-- The JSON of a sidecar: `{"version": 1, "paths": [...], "calls": [...], "let": [...],
"phase": [...], "role": [...]}`, one column per field of its entries (`fields`). -/
def toJson (n : Names) : Json := Json.mkObj n.fields

/-- The sidecar of the JSON `Names.toJson` writes, of version `formatVersion`, rejected where its
columns have different lengths. -/
def ofJson (json : Json) : Except String Names := do
  let o ← exactObject "names" ["version", "paths", "calls", "let", "phase", "role"] json
  let version ← natField "names" "version" o
  unless version = formatVersion do
    throw s!"IR import: names version {version}, not {formatVersion}"
  let paths ← (← array "names.paths" (← field "names" "paths" o)).mapM pathsOfJson
  let calls ← (← array "names.calls" (← field "names" "calls" o)).mapM (strings "names.calls")
  let lets ← (← array "names.let" (← field "names" "let" o)).mapM (strings "names.let")
  let phases ← (← array "names.phase" (← field "names" "phase" o)).mapM
    (word Phase.all Phase.name "names.phase")
  let roles ← (← array "names.role" (← field "names" "role" o)).mapM
    (word Role.all Role.name "names.role")
  unless calls.size = paths.size ∧ lets.size = paths.size ∧ phases.size = paths.size ∧
      roles.size = paths.size do
    throw s!"IR import: names columns of {paths.size}, {calls.size}, {lets.size}, \
      {phases.size} and {roles.size} entries"
  pure ⟨ofColumns paths calls lets phases roles⟩

/-- Decoding the JSON of any sidecar returns it. -/
theorem ofJson_toJson (n : Names) : ofJson n.toJson = .ok n := by
  have hv : field "names" "version" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (Lean.toJson formatVersion) := field_ofList (by simp [fields]) (by simp [fields])
  have hp : field "names" "paths" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (.arr ((n.entries.map (·.paths)).map pathsToJson)) :=
    field_ofList (by simp [fields]) (by simp [fields])
  have hc : field "names" "calls" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (.arr ((n.entries.map (·.calls)).map ofStrings)) :=
    field_ofList (by simp [fields]) (by simp [fields])
  have hl : field "names" "let" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (.arr ((n.entries.map (·.lets)).map ofStrings)) :=
    field_ofList (by simp [fields]) (by simp [fields])
  have hph : field "names" "phase" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (.arr ((n.entries.map (·.phase?)).map (ofWord Phase.name))) :=
    field_ofList (by simp [fields]) (by simp [fields])
  have hr : field "names" "role" (Std.TreeMap.Raw.ofList n.fields compare) =
      .ok (.arr ((n.entries.map (·.role?)).map (ofWord Role.name))) :=
    field_ofList (by simp [fields]) (by simp [fields])
  have ho : exactObject "names" ["version", "paths", "calls", "let", "phase", "role"]
      (.obj (Std.TreeMap.Raw.ofList n.fields compare)) =
      .ok (Std.TreeMap.Raw.ofList n.fields compare) :=
    exactObject_ofList (by simp [fields]) (by simp [fields])
  simp only [toJson, ofJson, Json.mkObj, ho, natField, hv, hp, hc, hl, hph, hr, array, bind,
    Except.bind, mapM_map_eq_ok pathsOfJson_pathsToJson,
    mapM_map_eq_ok (strings_ofStrings _), mapM_map_eq_ok (word_ofWord Phase.find_name),
    mapM_map_eq_ok (word_ofWord Role.find_name)]
  rw [nat_toJson]
  simp [ofColumns_columns, pure, Except.pure]

end Names

end TorchLean.IR
