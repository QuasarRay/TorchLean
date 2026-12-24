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
# The settings a run records

A capture of a run records the settings in force under the frameworks' own names: what the run
asked for (`Settings.requested`) and what it read back while it ran (`Settings.readBack`), such as
PyTorch's `torch.get_float32_matmul_precision()`, `torch.backends.cuda.matmul.allow_tf32`,
`torch.backends.cudnn.allow_tf32`,
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`,
`torch.are_deterministic_algorithms_enabled()`, `torch.backends.cudnn.benchmark`, the enabled SDPA
backends and the autocast state, or JAX's `XLA_FLAGS`. Each value is the JSON value the framework
gives. `Capture.Settings` is the format of the document's optional `"settings"` member, decoded and
encoded here. The member is a record for whoever compares two runs: no check depends on it, and a
document need not have it.

## JSON

```json
{"version": 1,
 "requested": [["torch.get_float32_matmul_precision", "highest"]],
 "read_back": [["torch.backends.cuda.matmul.allow_tf32", false],
               ["torch.backends.cudnn.benchmark", false]]}
```

Each list holds `[name, value]` pairs, each name once. `Settings.ofJson` rejects another version, a
missing or an unknown key and a name listed twice, and `Settings.ofJson_toJson` proves that decoding
the JSON of settings whose names are each listed once returns them. `Settings.ofDocument` reads the
member of a capture document, `none` where it has none. A run writes the member as
`Settings.member`, and `Settings.ofDocument_mkObj` proves that a document
built from members with distinct names reads it back.
-/

@[expose] public section

open Lean TorchLean.Json

namespace TorchLean.Capture

/-- The settings a run records under the frameworks' own names: those it set and those it read
back while it ran, each with its value. -/
structure Settings where
  /-- The settings the run set, by the framework's name, with the value it set. -/
  requested : List (String × Json) := []
  /-- The settings the run read back while it ran, by the framework's name, with the value read. -/
  readBack : List (String × Json) := []
  deriving BEq, Inhabited

namespace Settings

/-- The version of the JSON of settings, which `Settings.ofJson` requires. -/
def formatVersion : Nat := 1

/-- Boolean settings under their names, as JSON values. -/
def ofBools (l : List (String × Bool)) : List (String × Json) :=
  l.map fun (name, v) => (name, .bool v)

/-- The JSON of one named value: `[name, value]`. -/
def ofNamed (q : String × Json) : Json := .arr #[.str q.1, q.2]

/-- One named value from the JSON `ofNamed` writes. -/
def named (ctx : String) (json : Json) : Except String (String × Json) := do
  let xs ← array ctx json
  if h : xs.size = 2 then pure (← string ctx xs[0], xs[1])
  else throw s!"JSON: {ctx}: a setting is [name, value], not {json.compress}"

/-- One named value reads back from its JSON. -/
theorem named_ofNamed (ctx : String) (q : String × Json) : named ctx (ofNamed q) = .ok q := by
  simp [named, ofNamed, array, string, bind, Except.bind, pure, Except.pure]

/-- Named values from a JSON array of `[name, value]` pairs, each name once. -/
def namedList (ctx : String) (json : Json) : Except String (List (String × Json)) := do
  let l := (← (← array ctx json).mapM (named ctx)).toList
  unless decide (l.map (·.1)).Nodup do
    throw s!"JSON: {ctx}: a setting is listed twice"
  pure l

/-- Named values, each name once, read back from the JSON array of their pairs. -/
theorem namedList_ofNamed (ctx : String) {l : List (String × Json)} (h : (l.map (·.1)).Nodup) :
    namedList ctx (.arr (l.toArray.map ofNamed)) = .ok l := by
  have hl : List.mapM (named ctx ∘ ofNamed) l = .ok l := by
    rw [show named ctx ∘ ofNamed = (pure ·) from funext (named_ofNamed ctx), List.mapM_pure]
    simp [pure, Except.pure]
  simp [namedList, array, bind, Except.bind, hl, h, pure, Except.pure, Functor.map, Except.map]

/-- The members of the JSON of settings. -/
def fields (s : Settings) : List (String × Json) :=
  [("read_back", .arr (s.readBack.toArray.map ofNamed)),
    ("requested", .arr (s.requested.toArray.map ofNamed)),
    ("version", Lean.toJson formatVersion)]

/-- The JSON of settings: `{"version": 1, "requested": [[name, value], ...],
"read_back": [[name, value], ...]}` (`fields`). -/
def toJson (s : Settings) : Json := Json.mkObj s.fields

/-- The settings of the JSON `Settings.toJson` writes, of version `formatVersion`, with exactly its
keys and each name once per list. -/
def ofJson (json : Json) : Except String Settings := do
  let o ← exactObject "settings" ["read_back", "requested", "version"] json
  let version ← natField "settings" "version" o
  unless version = formatVersion do
    throw s!"IR import: settings version {version}, not {formatVersion}"
  pure { requested := ← namedList "settings.requested" (← field "settings" "requested" o),
         readBack := ← namedList "settings.read_back" (← field "settings" "read_back" o) }

/-- Decoding the JSON of settings whose names are each listed once returns them. -/
theorem ofJson_toJson (s : Settings) (hr : (s.requested.map (·.1)).Nodup)
    (hb : (s.readBack.map (·.1)).Nodup) : ofJson s.toJson = .ok s := by
  have hd : s.fields.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) := by simp [fields]
  have ho : exactObject "settings" ["read_back", "requested", "version"]
      (.obj (Std.TreeMap.Raw.ofList s.fields compare)) =
      .ok (Std.TreeMap.Raw.ofList s.fields compare) := exactObject_ofList hd (by simp [fields])
  have hv : field "settings" "version" (Std.TreeMap.Raw.ofList s.fields compare) =
      .ok (Lean.toJson formatVersion) := field_ofList hd (by simp [fields])
  have hreq : field "settings" "requested" (Std.TreeMap.Raw.ofList s.fields compare) =
      .ok (.arr (s.requested.toArray.map ofNamed)) := field_ofList hd (by simp [fields])
  have hback : field "settings" "read_back" (Std.TreeMap.Raw.ofList s.fields compare) =
      .ok (.arr (s.readBack.toArray.map ofNamed)) := field_ofList hd (by simp [fields])
  simp only [toJson, ofJson, Json.mkObj, ho, natField, hv, hreq, hback, bind, Except.bind,
    namedList_ofNamed _ hr, namedList_ofNamed _ hb]
  rw [nat_toJson]
  simp [pure, Except.pure]

/-- The settings of a capture document's optional `"settings"` member, `none` where it has none. -/
def ofDocument (document : Json) : Except String (Option Settings) :=
  match document.getObjVal? "settings" with
  | .ok json => some <$> ofJson json
  | .error _ => pure none

/-- The `"settings"` member of a capture document that records the settings `s`. -/
def member (s : Settings) : String × Json := ("settings", s.toJson)

/-- **A written capture document reads its settings back**: a document whose members have distinct
names, `member s` among them, holds the settings `s`, where each name is listed once in each of
`s`'s lists. -/
theorem ofDocument_mkObj {l : List (String × Json)} {s : Settings}
    (distinct : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq)) (hmem : s.member ∈ l)
    (hr : (s.requested.map (·.1)).Nodup) (hb : (s.readBack.map (·.1)).Nodup) :
    ofDocument (Json.mkObj l) = .ok (some s) := by
  have hf := field_ofList (ctx := "") distinct hmem
  simp only [field] at hf
  have hget : (Json.mkObj l).getObjVal? "settings" = .ok s.toJson := by
    simp only [Json.mkObj, Json.getObjVal?]
    split at hf <;> simp_all [pure, Except.pure]
  simp [ofDocument, hget, ofJson_toJson s hr hb, Functor.map, Except.map]

end Settings

end TorchLean.Capture
