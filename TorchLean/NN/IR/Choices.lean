/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Artifact
public import TorchLean.Tensor.Op.Dot
import all Lean.Data.Json.Basic
import all Lean.Data.Json.FromToJson.Basic

/-!
# The choices a spec resolves for the steps of a program

A spec leaves each step of a program some freedom: the orders its reductions may run in, the
schedules of its attention, how many steps of its format its outputs may lie from the ones
computed at a choice, whether its dot products may fuse products, and the formats their partial
sums may be kept in. `IR.Choices` is that freedom resolved step by step, as data: an entry for each
step id and a default entry for the steps without one (`Choices.entry`). The run check of
`TorchLean.Verify.Witness` reads it, so a run is checked against a spec's choices without the spec.

An entry (`Choices.Entry`) admits the choice `c` at the operator `op` of a step of element type `d`
(`Entry.admits`, and `Entry.choices d` as a set of choices) when
- its order rule admits `c` at `op` (`Op.OrderRule`: `pinned` keeps the operator's own orders,
  `covering` also admits every order that reads each entry and the start value once, `anyStart`
  every order `Op.check` accepts, all orders at an operator whose reductions start from an
  identity);
- each order site it lists holds one of the orders listed for it in `op` at `c`;
- each schedule site of `op` at `c` holds the operator's own schedule or one the entry lists for it;
- `c` fuses products (`c.fma`) only where the entry's `fma` lets it;
- `c` keeps the partial sums in formats the entry's `accumulate` admits (`Choices.Accumulate`:
  `own`, the result's format; `any`, every format that holds the result's format exactly; or the
  listed formats): with `c.accumulate` empty, the result's own format, which an operator without
  reductions always has, and otherwise each listed format, only at an operator whose entries are
  dot products (`Op.dotCount?`), which `Op.dotSpec` reads;
- `c.steps` is at most the entry's `steps`.

The empty entry admits exactly the operator as it is (`Entry.admits_empty_iff`), and an entry that
lists no order site and admits the result's format admits every operator that passes its check as
it is, at the empty choice (`Entry.keepsOwn_of_orders_nil`), so the empty choices keep every step
(`Choices.keepsOwn_empty`).

## JSON

```json
{"version": 1, "default": E, "entries": [null, E, ...]}
```

holds the default entry and one entry or `null` (the default) per step id. An entry is
`{"rule": "covering", "orders": [["order", ["pairwise", "leftFold"]]],
"schedules": [["schedule", ["twoPass", {"online": 64}]]], "steps": 1, "fma": true,
"accumulate": "any"}`, with every key present: the rule by its name (`Op.OrderRule.name`), the
listed sites as `[site, [value, ...]]` pairs, orders as the op records write them
(`Json.reduceOrder`), schedules as `"twoPass"` or `{"online": size}` (`Json.schedule`), and the
accumulate setting as `"own"`, `"any"` or an array of binary element types (`DType.toJson`).
`Choices.ofJson` rejects another version and a missing or an unknown key, and
`Choices.ofJson_toJson` proves that decoding the JSON of any choices returns them.
-/

@[expose] public section

open Lean
open TorchLean.Tensor (ReduceOrder)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

namespace TorchLean.Json

/-- A softmax schedule from its JSON: `"twoPass"`, or `{"online": size}` for the online schedule
over blocks of `size` keys. -/
def schedule (json : Json) : Except String Softmax.Schedule :=
  match json with
  | .str "twoPass" => pure .twoPass
  | json => do
      let o ← exactObject "schedule" ["online"] json
      pure (.online ⟨← natField "schedule" "online" o⟩)

/-- The JSON `schedule` reads for a schedule. -/
def ofSchedule : Softmax.Schedule → Json
  | .twoPass => "twoPass"
  | .online blocks => Json.mkObj [("online", toJson blocks.size)]

/-- A schedule reads back from its JSON. -/
theorem schedule_ofSchedule (σ : Softmax.Schedule) : schedule (ofSchedule σ) = .ok σ := by
  cases σ with
  | twoPass => rfl
  | online blocks =>
      have ho : exactObject "schedule" ["online"]
          (.obj (Std.TreeMap.Raw.ofList [("online", toJson blocks.size)] compare)) =
          .ok (Std.TreeMap.Raw.ofList [("online", toJson blocks.size)] compare) :=
        exactObject_ofList (by simp) (by simp)
      have hf : field "schedule" "online"
          (Std.TreeMap.Raw.ofList [("online", toJson blocks.size)] compare) =
          .ok (toJson blocks.size) := field_ofList (by simp) (by simp)
      simp only [schedule, ofSchedule, Json.mkObj, ho, natField, hf, bind, Except.bind]
      rw [nat_toJson]
      rfl

/-- The JSON of one listed site: `[site, [value, ...]]`. -/
def ofSite {α : Type} (enc : α → Json) (site : String × List α) : Json :=
  .arr #[.str site.1, .arr (site.2.toArray.map enc)]

/-- One listed site from the JSON `ofSite` writes. -/
def site {α : Type} (dec : Json → Except String α) (ctx : String) (json : Json) :
    Except String (String × List α) := do
  let xs ← array ctx json
  if h : xs.size = 2 then
    pure (← string ctx xs[0], (← (← array ctx xs[1]).mapM dec).toList)
  else throw s!"JSON: {ctx}: a site is [name, [value, ...]], not {json.compress}"

/-- A listed site reads back from its JSON where `dec` inverts `enc`. -/
theorem site_ofSite {α : Type} {enc : α → Json} {dec : Json → Except String α}
    (h : ∀ x, dec (enc x) = .ok x) (ctx : String) (s : String × List α) :
    site dec ctx (ofSite enc s) = .ok s := by
  have hl : List.mapM (dec ∘ enc) s.2 = .ok s.2 := by
    rw [show dec ∘ enc = (pure ·) from funext h, List.mapM_pure]
    simp [pure, Except.pure]
  simp only [site, ofSite, array, bind, Except.bind]
  simp [string, hl, pure, Except.pure, Functor.map, Except.map]

/-- The JSON of a binary format: its element type (`IR.DType.toJson`). -/
def ofFloatFormat (F : FloatFormat) : Json := (IR.DType.binary F).toJson

/-- A binary format from its JSON: a binary element type (`IR.DType.ofJsonUnchecked`). -/
def floatFormat (ctx : String) (json : Json) : Except String FloatFormat := do
  match ← IR.DType.ofJsonUnchecked json with
  | .binary F => pure F
  | d => throw s!"JSON: {ctx}: {d} is no binary format"

/-- A binary format reads back from its JSON. -/
theorem floatFormat_ofFloatFormat (ctx : String) (F : FloatFormat) :
    floatFormat ctx (ofFloatFormat F) = .ok F := by
  simp only [floatFormat, ofFloatFormat, IR.DType.ofJsonUnchecked_toJson, bind, Except.bind, pure,
    Except.pure]

end TorchLean.Json

namespace TorchLean.IR

variable {ins outs : List Port}

/-- The formats in which a spec lets the partial sums of the dot products of a step be kept. -/
inductive Choices.Accumulate where
  /-- The format of the result, as the operator computes. -/
  | own
  /-- Every format that holds each value of the result's format exactly (`FloatFormat.Extends`),
  the result's own included. -/
  | any
  /-- The listed formats, the result's own only where it is listed. -/
  | formats (fs : List FloatFormat)
  deriving DecidableEq, Repr, Inhabited

/-- Whether the setting lets a dot product at the element type `d` keep its partial sums in `G`,
and `none` for the result's own format. -/
def Choices.Accumulate.admits : Choices.Accumulate → DType → Option FloatFormat → Bool
  | .own, _, G => G.isNone
  | .any, _, none => true
  | .any, .binary F, some G => decide (F.Extends G)
  | .any, _, some _ => false
  | .formats fs, .binary F, none => fs.contains F
  | .formats _, _, none => false
  | .formats fs, _, some G => fs.contains G

/-- What a spec admits at one step of a program: the orders its reductions may run in, the
schedules its attention may run, how many steps of its format each output entry may lie from
the one computed at the choice, whether its dot products may fuse products and the formats their
partial sums may be kept in. -/
structure Choices.Entry where
  /-- Which orders the reductions may run in: the operator's own (`pinned`), also every covering
  order (`covering`), or also the orders that read an identity start any number of times
  (`anyStart`). -/
  rule : Op.OrderRule := .pinned
  /-- At each listed order site, the only orders it may run in. -/
  orders : List (String × List ReduceOrder) := []
  /-- At each listed schedule site, the schedules it may run beside its own. A schedule site that
  is not listed keeps the operator's own schedule. -/
  schedules : List (String × List Softmax.Schedule) := []
  /-- How many steps of its format each output entry may lie from the one computed at the
  choice: `0` for the computed entry. -/
  steps : Nat := 0
  /-- Whether a product of a dot product may be fused into the addition that takes it
  (`Op.dotSpec`). -/
  fma : Bool := false
  /-- The formats the partial sums of a dot product may be kept in. -/
  accumulate : Choices.Accumulate := .own
  deriving DecidableEq, Repr, Inhabited

/-- The choices a spec resolves for the steps of a program, by step id: entry `i` for step `i`, and
the default for a step without one. -/
structure Choices where
  /-- The entry of a step that has none of its own. -/
  default : Choices.Entry := {}
  /-- The entries by step id, `none` for a step that takes the default. -/
  entries : Array (Option Choices.Entry) := #[]
  deriving DecidableEq, Repr, Inhabited

namespace Choices

/-- The entry of step `i`: its own, or the default. -/
def entry (A : Choices) (i : Nat) : Entry := (A.entries[i]?.join).getD A.default

/-- Every step of the empty choices has the empty entry. -/
@[simp] theorem entry_empty (i : Nat) : ({} : Choices).entry i = {} := by
  simp [entry]

namespace Accumulate

open TorchLean.Json

/-- The JSON of an accumulate setting: `"own"`, `"any"`, or the array of its formats
(`Json.ofFloatFormat`). -/
def toJson : Accumulate → Json
  | .own => "own"
  | .any => "any"
  | .formats fs => .arr (fs.toArray.map ofFloatFormat)

/-- The accumulate setting of the JSON `Accumulate.toJson` writes. -/
def ofJson : Json → Except String Accumulate
  | .str "own" => pure .own
  | .str "any" => pure .any
  | json => do
      pure (.formats (← (← array "choices entry.accumulate" json).mapM
        (floatFormat "choices entry.accumulate")).toList)

/-- Decoding the JSON of any accumulate setting returns it. -/
theorem ofJson_toJson (a : Accumulate) :
    Accumulate.ofJson a.toJson = .ok a := by
  cases a with
  | own => rfl
  | any => rfl
  | formats fs =>
    simp only [Accumulate.toJson]
    unfold Accumulate.ofJson
    simp only [array, mapM_map_eq_ok (floatFormat_ofFloatFormat _), bind, Except.bind, pure,
      Except.pure]

end Accumulate

namespace Entry

/-- **Whether the entry admits the choice `c` at the operator `op` of a step of element type
`d`**: the rule admits `c` at `op`, each listed order site holds a listed order in `op` at `c`, each
schedule site of `op` at `c` holds the operator's own schedule or one listed for the site, `c`
fuses products only where the entry lets it, `c` keeps the partial sums in formats the entry admits
(`Accumulate.admits`: the result's own at an operator with reductions where `c.accumulate` is
empty, which an operator without one always admits, and each listed format at an operator whose
entries are dot products, `Op.dotCount?`), and `c.steps` is at most the entry's `steps`. -/
def admits (E : Entry) (d : DType) (op : Op ins outs) (c : Op.Choice) : Bool :=
  let op' := op.withChoice c
  E.rule.admits op c &&
    E.orders.all (fun site => (op'.orders.lookup site.1).all site.2.contains) &&
    (op'.schedules.zip op.schedules).all
      (fun q => q.1.2 == q.2.2 || ((E.schedules.lookup q.1.1).getD []).contains q.1.2) &&
    (!c.fma || E.fma) &&
    (if c.accumulate.isEmpty then op.orders.isEmpty || E.accumulate.admits d none
      else op.dotCount?.isSome && c.accumulate.all fun G => E.accumulate.admits d (some G)) &&
    decide (c.steps ≤ E.steps)

/-- The choices the entry admits at each operator of a step of element type `d`, as a set of
choices. -/
def choices (E : Entry) (d : DType) : Op.Choices := ⟨fun op c => E.admits d op c = true⟩

/-- The entry admits every operator that passes its check as it is, at the empty choice, at every
element type. -/
def KeepsOwn (E : Entry) : Prop :=
  ∀ (d : DType) {ins outs : List Port} (op : Op ins outs), op.check = .ok () →
    E.admits d op {} = true

/-- Pairs of a list with itself are pairs of equal elements. -/
private theorem mem_zip_self {α : Type} {l : List α} {q : α × α} (h : q ∈ l.zip l) :
    q.1 = q.2 := by
  induction l with
  | nil => simp at h
  | cons a l ih =>
      simp only [List.zip_cons_cons, List.mem_cons] at h
      rcases h with rfl | h
      · rfl
      · exact ih h

/-- A map of a list of pairs that keeps the first components is the list where each pair of the map
and the list agrees in its second component. -/
private theorem map_eq_self_of_zip {α β : Type} [BEq β] [LawfulBEq β] {f : α × β → β} :
    ∀ {l : List (α × β)},
      ((l.map fun p => (p.1, f p)).zip l).all (fun q => q.1.2 == q.2.2) = true →
        (l.map fun p => (p.1, f p)) = l
  | [], _ => rfl
  | (a, b) :: l, h => by
      simp only [List.map_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true,
        beq_iff_eq] at h
      simp only [List.map_cons, h.1, map_eq_self_of_zip h.2]

/-- An entry admits an operator's own choice exactly where it admits the empty choice: at both the
operator is itself (`Op.withChoice_ownChoice`, `Op.withChoice_empty`). -/
theorem admits_ownChoice (E : Entry) (d : DType) (op : Op ins outs) :
    E.admits d op op.ownChoice = E.admits d op {} := by
  cases hr : E.rule <;>
    simp only [admits, hr, Op.OrderRule.admits, Op.withChoice_ownChoice, Op.withChoice_empty] <;>
    rfl

/-- **An entry that lists no order site and admits the result's format keeps every operator**:
whatever its rule, schedules, steps and fused products, it admits every operator that passes its
check as it is. -/
theorem keepsOwn_of_orders_nil {E : Entry} (h : E.orders = [])
    (hacc : ∀ d, E.accumulate.admits d none = true) : E.KeepsOwn := by
  intro d ins outs op hc
  have hr : E.rule.admits op {} = true := by
    cases E.rule <;> simp [Op.OrderRule.admits, hc, Except.isOk, Except.toBool]
  have hs : ((op.withChoice {}).schedules.zip op.schedules).all
      (fun q => q.1.2 == q.2.2 || ((E.schedules.lookup q.1.1).getD []).contains q.1.2) = true := by
    rw [Op.withChoice_empty, List.all_eq_true]
    intro q hq
    simp [mem_zip_self hq]
  simp only [admits, hr, h, hs, List.all_nil, Bool.and_true, Bool.true_and]
  simp [hacc d]

/-- **The empty entry admits exactly the operator as it is**: a choice that changes no site, at an
operator that passes its check, with partial sums in the format of the result, every product
rounded and no steps, at every element type. -/
theorem admits_empty_iff {d : DType} {op : Op ins outs} {c : Op.Choice} :
    ({} : Entry).admits d op c = true ↔
      op.withChoice c = op ∧ op.check = .ok () ∧ c.accumulate = [] ∧ c.fma = false ∧
        c.steps = 0 := by
  constructor
  · intro h
    simp only [admits, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨⟨hrule, -⟩, hsched⟩, hfma⟩, hacc⟩, hsteps⟩ := h
    have hfma' : c.fma = false := by simpa using hfma
    have hacc' : c.accumulate = [] := by
      by_contra hne
      simp only [List.isEmpty_iff, hne, ↓reduceIte, Bool.and_eq_true, List.all_eq_true] at hacc
      obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ hne
      simp [Accumulate.admits] at hacc
      exact hacc.2 x hx
    simp only [Op.OrderRule.admits, Bool.and_eq_true, beq_iff_eq] at hrule
    obtain ⟨hord, hcheck⟩ := hrule
    have hcheck' : (op.withChoice c).check = .ok () := by
      cases hx : (op.withChoice c).check <;> simp_all [Except.isOk, Except.toBool]
    have hsch : (op.withChoice c).schedules = op.schedules := by
      have hmap : (op.withChoice c).schedules =
          op.schedules.map fun p => (p.1, (c.schedules.lookup p.1).getD p.2) := by
        simp only [Op.withChoice, Op.schedules_mapSchedules, Op.schedules_mapOrders]
      rw [hmap] at hsched ⊢
      refine map_eq_self_of_zip (β := Softmax.Schedule)
        (f := fun p => (c.schedules.lookup p.1).getD p.2) ?_
      simpa using hsched
    have hw := Op.withChoice_eq_self_iff.2 ⟨hord, hsch⟩
    exact ⟨hw, hw ▸ hcheck', hacc', hfma', by omega⟩
  · rintro ⟨hw, hc, hacc, hfma, hsteps⟩
    have hr : Op.OrderRule.pinned.admits op c = true := by
      simp [Op.OrderRule.admits, hw, hc, Except.isOk, Except.toBool]
    have hs : ((op.withChoice c).schedules.zip op.schedules).all
        (fun q => q.1.2 == q.2.2 ||
          ((([] : List (String × List Softmax.Schedule)).lookup q.1.1).getD []).contains q.1.2) =
          true := by
      rw [hw, List.all_eq_true]
      intro q hq
      simp [mem_zip_self hq]
    simp only [admits, hr, hs, hacc, hfma, hsteps]
    simp [Accumulate.admits]

/-! ## JSON -/

open TorchLean.Json

/-- The members of the JSON of an entry. -/
def fields (E : Entry) : List (String × Json) :=
  [("accumulate", E.accumulate.toJson),
    ("fma", .bool E.fma),
    ("orders", .arr (E.orders.toArray.map (ofSite ofReduceOrder))),
    ("rule", .str E.rule.name),
    ("schedules", .arr (E.schedules.toArray.map (ofSite ofSchedule))),
    ("steps", Lean.toJson E.steps)]

/-- The JSON of an entry: `{"rule": R, "orders": [[site, [o, ...]], ...],
"schedules": [[site, [σ, ...]], ...], "steps": k, "fma": b, "accumulate": A}` (`fields`). -/
def toJson (E : Entry) : Json := Json.mkObj E.fields

/-- The entry of the JSON `Entry.toJson` writes, with exactly its keys. -/
def ofJson (json : Json) : Except String Entry := do
  let o ← exactObject "choices entry"
    ["accumulate", "fma", "orders", "rule", "schedules", "steps"] json
  let name ← string "choices entry.rule" (← field "choices entry" "rule" o)
  let some rule := Op.OrderRule.ofName? name
    | throw s!"JSON: choices entry.rule: no order rule named {name}"
  let orders ← (← array "choices entry.orders" (← field "choices entry" "orders" o)).mapM
    (site reduceOrder "choices entry.orders")
  let schedules ← (← array "choices entry.schedules"
    (← field "choices entry" "schedules" o)).mapM (site schedule "choices entry.schedules")
  pure { rule, orders := orders.toList, schedules := schedules.toList,
         steps := ← natField "choices entry" "steps" o,
         fma := ← boolField "choices entry" "fma" o,
         accumulate := ← Accumulate.ofJson (← field "choices entry" "accumulate" o) }

/-- Decoding the JSON of any entry returns it. -/
theorem ofJson_toJson (E : Entry) : ofJson E.toJson = .ok E := by
  have hd : E.fields.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) := by simp [fields]
  have ho : exactObject "choices entry"
      ["accumulate", "fma", "orders", "rule", "schedules", "steps"]
      (.obj (Std.TreeMap.Raw.ofList E.fields compare)) =
      .ok (Std.TreeMap.Raw.ofList E.fields compare) := exactObject_ofList hd (by simp [fields])
  have hr : field "choices entry" "rule" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok (.str E.rule.name) := field_ofList hd (by simp [fields])
  have hor : field "choices entry" "orders" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok (.arr (E.orders.toArray.map (ofSite ofReduceOrder))) :=
    field_ofList hd (by simp [fields])
  have hsc : field "choices entry" "schedules" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok (.arr (E.schedules.toArray.map (ofSite ofSchedule))) :=
    field_ofList hd (by simp [fields])
  have hst : field "choices entry" "steps" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok (Lean.toJson E.steps) := field_ofList hd (by simp [fields])
  have hfm : field "choices entry" "fma" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok (.bool E.fma) := field_ofList hd (by simp [fields])
  have hac : field "choices entry" "accumulate" (Std.TreeMap.Raw.ofList E.fields compare) =
      .ok E.accumulate.toJson := field_ofList hd (by simp [fields])
  simp only [toJson, ofJson, Json.mkObj, ho, hr, hor, hsc, natField, hst, boolField, hfm, hac,
    string, array, bind, Except.bind, Op.OrderRule.ofName?_name, Accumulate.ofJson_toJson,
    mapM_map_eq_ok (site_ofSite reduceOrder_ofReduceOrder "choices entry.orders"),
    mapM_map_eq_ok (site_ofSite schedule_ofSchedule "choices entry.schedules")]
  rw [nat_toJson]
  simp [pure, Except.pure]

end Entry

/-- The empty choices keep every step: every entry is the empty one, which lists no order site. -/
theorem keepsOwn_empty (i : Nat) : (({} : Choices).entry i).KeepsOwn := by
  rw [entry_empty]
  exact Entry.keepsOwn_of_orders_nil rfl fun _ => rfl

open TorchLean.Json

/-- The version of the JSON of choices, which `Choices.ofJson` requires. -/
def formatVersion : Nat := 1

/-- The JSON of one step's entry: its entry, or `null` for the default. -/
def entryToJson : Option Entry → Json
  | some e => e.toJson
  | none => .null

/-- One step's entry from the JSON `entryToJson` writes. -/
def entryOfJson : Json → Except String (Option Entry)
  | .null => pure none
  | json => some <$> Entry.ofJson json

/-- One step's entry reads back from its JSON. -/
theorem entryOfJson_entryToJson : (e : Option Entry) → entryOfJson (entryToJson e) = .ok e
  | none => rfl
  | some e => by
      simp only [entryToJson, Entry.toJson, Json.mkObj, entryOfJson]
      rw [← Json.mkObj, ← Entry.toJson, Entry.ofJson_toJson]
      rfl

/-- The members of the JSON of choices. -/
def fields (A : Choices) : List (String × Json) :=
  [("default", A.default.toJson), ("entries", .arr (A.entries.map entryToJson)),
    ("version", Lean.toJson formatVersion)]

/-- The JSON of choices: `{"version": 1, "default": E, "entries": [null, E, ...]}` (`fields`). -/
def toJson (A : Choices) : Json := Json.mkObj A.fields

/-- The choices of the JSON `Choices.toJson` writes, of version `formatVersion`, with exactly its
keys. -/
def ofJson (json : Json) : Except String Choices := do
  let o ← exactObject "choices" ["default", "entries", "version"] json
  let version ← natField "choices" "version" o
  unless version = formatVersion do
    throw s!"IR import: choices version {version}, not {formatVersion}"
  let default ← Entry.ofJson (← field "choices" "default" o)
  let entries ← (← array "choices.entries" (← field "choices" "entries" o)).mapM entryOfJson
  pure { default, entries }

/-- Decoding the JSON of any choices returns them. -/
theorem ofJson_toJson (A : Choices) : ofJson A.toJson = .ok A := by
  have hd : A.fields.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) := by simp [fields]
  have ho : exactObject "choices" ["default", "entries", "version"]
      (.obj (Std.TreeMap.Raw.ofList A.fields compare)) =
      .ok (Std.TreeMap.Raw.ofList A.fields compare) := exactObject_ofList hd (by simp [fields])
  have hv : field "choices" "version" (Std.TreeMap.Raw.ofList A.fields compare) =
      .ok (Lean.toJson formatVersion) := field_ofList hd (by simp [fields])
  have hdef : field "choices" "default" (Std.TreeMap.Raw.ofList A.fields compare) =
      .ok A.default.toJson := field_ofList hd (by simp [fields])
  have hen : field "choices" "entries" (Std.TreeMap.Raw.ofList A.fields compare) =
      .ok (.arr (A.entries.map entryToJson)) := field_ofList hd (by simp [fields])
  simp only [toJson, ofJson, Json.mkObj, ho, natField, hv, hdef, hen, array, bind, Except.bind,
    Entry.ofJson_toJson, mapM_map_eq_ok entryOfJson_entryToJson]
  rw [nat_toJson]
  simp [pure, Except.pure]

end Choices

end TorchLean.IR
