/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.JSON
public import TorchLean.Verify.Certificate.Branch.Property

/-!
# Branch-and-bound proofs from complete verifiers

`Proof` is the certificate of a complete verifier in terms of the network's graph, and
`Proof.prover` reads it as an untrusted `Prover`. A proof has one part per region of the property
(`RegionProof`):
the slopes that bound the arguments of the ReLUs over the region, and one search per unsafe
conjunction, a list of leaves that cover the region.

A leaf is a list of cuts. A cut bounds one entry of a node: a split of the network's input at a
value, or the phase of a ReLU, which is a cut at zero of an entry of the ReLU's argument. The leaf
names the inequality that it refutes, with a multiplier for each cut.

Slopes are bytes in a file of their own, `b` for the share `(b + b / 128) / 256` of the line below
a ReLU. A `SlopeTable` places them: rows are the bounded quantities and columns the entries of one
ReLU node. A slope that no table gives is CROWN's.

The JSON form (`Proof.ofJson`) is

```
{ "format": "torchlean.branch-proof", "version": 1,
  "scales": { "box": 24, "weight": 28, "coefficient": 52 },
  "regions": [ { "slopes": [ table, … ], "sweep": true, "trees": [ [ leaf, … ], … ] }, … ] }
leaf  = { "cuts": [ [node, entry, upper, bound], … ], "rebox": false, "slopes": [ table, … ],
          "choice": [inequality, [multiplier, …]] }
table = { "node": n | "conjunction": g, "upper": false, "rows": [ … ], "relu": r,
          "columns": [ … ], "offset": o }
```

where `upper` of a cut is 1 for a bound above and 0 for one below, a bound is an integer in units of
`2 ^ -box` and a multiplier one in units of `2 ^ -coefficient`. The rows of a table for a node are
entries of that node, and those of a table for a conjunction are positions of its inequalities.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open Lean (Json)

/-- A cut of an entry of a node. -/
structure EntryCut where
  /-- The node. -/
  node : Nat
  /-- The entry, by its flat index. -/
  entry : Nat
  /-- Whether the bound is above the entry. -/
  upper : Bool
  /-- The bound, in units of `2 ^ -box`. -/
  bound : Int
  deriving Repr

/-- What the rows of a slope table bound. -/
inductive Bounded where
  /-- Entries of a node. -/
  | node (id : Nat)
  /-- Left-hand sides of the inequalities of an unsafe conjunction. -/
  | conjunction (index : Nat)
  deriving Repr

/-- The slopes of the entries of one ReLU node in the bounds of some quantities. -/
structure SlopeTable where
  /-- What the rows bound. -/
  bounded : Bounded
  /-- Whether the bounds are upper ones. -/
  upper : Bool
  /-- The bounded entries or inequalities, one per row. -/
  rows : Array Nat
  /-- The ReLU node. -/
  relu : Nat
  /-- The entries of the ReLU node, one per column. -/
  columns : Array Nat
  /-- The position of the first byte. Rows follow one another. -/
  offset : Nat
  deriving Repr

/-- A leaf of the search. -/
structure LeafProof where
  /-- The cuts. -/
  cuts : Array EntryCut := #[]
  /-- Whether every box is computed again on the leaf. -/
  rebox : Bool := false
  /-- The slopes of the leaf. -/
  slopes : Array SlopeTable := #[]
  /-- The inequality to refute and the multipliers of the cuts. Without it every inequality is
  tried, with no multipliers. -/
  choice : Option (Nat × List Nat) := none
  deriving Repr

/-- The proof of a region. -/
structure RegionProof where
  /-- The slopes of the bounds over the whole region. -/
  slopes : Array SlopeTable := #[]
  /-- Whether sweeps tighten the boxes of the region. Otherwise they are those of the intervals. -/
  sweep : Bool := true
  /-- The leaves for each unsafe conjunction. A conjunction without a list has one leaf. -/
  trees : Array (Array LeafProof) := #[]
  deriving Repr

/-- A proof of a property, with the bytes of its slopes. -/
structure Proof where
  /-- The scales. -/
  scales : Scales := {}
  /-- The regions, in the order of `VNNLib.Document.regions`. A region without a proof is one leaf
  with the slopes of CROWN. -/
  regions : Array RegionProof := #[]
  /-- The bytes of the slopes. -/
  bytes : ByteArray := .empty

/-! ## Resolving a proof on a system -/

/-- The unknown of an entry of a node, where it is one. -/
def Table.unknown? (T : Table) (node entry : Nat) : Option Nat :=
  match T.read ⟨node, 0⟩ with
  | .ok t => if h : entry < t.shape.size then
      let a := t.tensor.getFlat ⟨entry, h⟩
      if a % 2 = 0 then some (a / 2) else none
    else none
  | .error _ => none

/-- For the key of a bounded unknown, the tables with a row for it: the column of each ReLU unknown,
and the position of the first byte of the row. -/
abbrev SlopeRows := Std.HashMap Nat (List (Std.HashMap Nat Nat × Nat))

/-- The rows of slope tables, where `goals` holds the unknowns of the conjunctions' inequalities. -/
def slopeRows (tables : Array SlopeTable) (T : Table) (goals : Array (Array Nat) := #[]) :
    SlopeRows :=
  tables.foldl (init := ∅) fun rows t =>
    let columns : Std.HashMap Nat Nat := (t.columns.zipIdx).foldl (init := ∅) fun m (e, c) =>
      match T.unknown? t.relu e with
      | some k => m.insert k c
      | none => m
    (t.rows.zipIdx).foldl (init := rows) fun rows (e, r) =>
      let unknown := match t.bounded with
        | .node id => T.unknown? id e
        | .conjunction g => (goals[g]?).bind (·[e]?)
      match unknown with
      | some k => rows.alter (2 * k + if t.upper then 1 else 0) fun l =>
          some ((columns, t.offset + r * t.columns.size) :: l.getD [])
      | none => rows

/-- The slopes that rows place in the bytes. The rows are an argument, since a definition that
returns a function runs its whole body at every application. -/
def SlopeRows.slopes (rows : SlopeRows) (bytes : ByteArray) : Slopes := fun key k =>
  (rows.getD key []).findSome? fun (columns, offset) => do
    let b := (← bytes[offset + (← columns[k]?)]?).toNat
    some (b + b / 128)

/-- The cuts of a leaf on the unknowns, with the positions kept. An entry that is a constant of the
system has no cut. Without it the leaf is larger, so the cover stays sound. -/
def LeafProof.cutsOn (l : LeafProof) (T : Table) : List (Nat × Cut) :=
  (l.cuts.zipIdx.toList).filterMap fun (c, i) =>
    (T.unknown? c.node c.entry).map fun k => (i, ⟨k, c.upper, c.bound⟩)

/-- A leaf on the unknowns of a system. -/
def LeafProof.resolve (l : LeafProof) (bytes : ByteArray) (C : Compiled) : Leaf :=
  let cuts := l.cutsOn C.table
  let rows := slopeRows l.slopes C.table C.goals.toArray
  { cuts := cuts.map (·.2)
    rebox := l.rebox
    slopes := rows.slopes bytes
    choices := l.choice.toArray.map fun (i, weights) =>
      let weights := weights.toArray
      (i, cuts.map fun (p, _) => weights.getD p 0) }

/-- The proof as an untrusted source of slopes and leaves. The slopes for node `j` are those of the
nodes that it reads. -/
def Proof.prover (P : Proof) (M : ExactModel) : Prover where
  slopes i :=
    let region := P.regions.getD i {}
    fun T => if !region.sweep then none else
      let reads : Array Nat := match (M.graph.nodes[T.size]? : Option IR.Node) with
        | some (.op _ refs) => refs.map (·.node)
        | _ => #[]
      let rows := slopeRows (region.slopes.filter fun t => match t.bounded with
        | .node id => reads.contains id
        | .conjunction _ => false) T
      some (rows.slopes P.bytes)
  leaves i C g := ((P.regions.getD i {}).trees.getD g #[{}]).map (·.resolve P.bytes C)

/-! ## The JSON form

Every object is refused with a key that its reader does not know (`Json.checkKeys`). -/

/-- The list under `key`, each entry read by `f`, and empty where the object has no such key. -/
def arrayField {α : Type} (f : Json → Except String α) (json : Json) (key : String) :
    Except String (Array α) :=
  match json.getObjVal? key with
  | .ok v => do (← v.getArr?).mapM f
  | .error _ => .ok #[]

/-- The Boolean under `key`, and `default` where the object has no such key. -/
def boolField (json : Json) (key : String) (default : Bool) : Except String Bool :=
  match json.getObjVal? key with
  | .ok v => v.getBool?
  | .error _ => .ok default

/-- A cut `[node, entry, upper, bound]`. -/
def EntryCut.ofJson (json : Json) : Except String EntryCut := do
  match (← json.getArr?).toList with
  | [node, entry, upper, bound] =>
      .ok ⟨← node.getNat?, ← entry.getNat?, (← upper.getNat?) == 1, ← bound.getInt?⟩
  | _ => .error "a cut is [node, entry, upper, bound]"

/-- A slope table. -/
def SlopeTable.ofJson (json : Json) : Except String SlopeTable := do
  TorchLean.Json.checkKeys "slope table"
    ["node", "conjunction", "upper", "rows", "relu", "columns", "offset"] json
  let bounded ← match json.getObjVal? "node" with
    | .ok id => Bounded.node <$> id.getNat?
    | .error _ => Bounded.conjunction <$> json.getObjValAs? Nat "conjunction"
  .ok { bounded
        upper := ← json.getObjValAs? Bool "upper"
        rows := ← arrayField Json.getNat? json "rows"
        relu := ← json.getObjValAs? Nat "relu"
        columns := ← arrayField Json.getNat? json "columns"
        offset := ← json.getObjValAs? Nat "offset" }

/-- An inequality and the multipliers of the cuts, `[inequality, [multiplier, …]]`. -/
def choiceOfJson (json : Json) : Except String (Nat × List Nat) := do
  match (← json.getArr?).toList with
  | [i, weights] => .ok (← i.getNat?, (← (← weights.getArr?).mapM Json.getNat?).toList)
  | _ => .error "a choice is [inequality, multipliers]"

/-- A leaf. -/
def LeafProof.ofJson (json : Json) : Except String LeafProof := do
  TorchLean.Json.checkKeys "leaf" ["cuts", "rebox", "slopes", "choice"] json
  .ok { cuts := ← arrayField EntryCut.ofJson json "cuts"
        rebox := ← boolField json "rebox" false
        slopes := ← arrayField SlopeTable.ofJson json "slopes"
        choice := ← match json.getObjVal? "choice" with
          | .ok c => some <$> choiceOfJson c
          | .error _ => .ok none }

/-- The proof of a region. -/
def RegionProof.ofJson (json : Json) : Except String RegionProof := do
  TorchLean.Json.checkKeys "region" ["slopes", "sweep", "trees"] json
  .ok { slopes := ← arrayField SlopeTable.ofJson json "slopes"
        sweep := ← boolField json "sweep" true
        trees := ← arrayField (fun t => do (← t.getArr?).mapM LeafProof.ofJson) json "trees" }

/-- A proof from its JSON form and the bytes of its slopes. -/
def Proof.ofJson (json : Json) (bytes : ByteArray) : Except String Proof := do
  unless (← json.getObjValAs? String "format") == "torchlean.branch-proof" do
    throw "not a branch-and-bound proof"
  unless (← json.getObjValAs? Nat "version") == 1 do
    throw "a branch-and-bound proof of another version"
  TorchLean.Json.checkKeys "proof" ["format", "version", "scales", "regions"] json
  let scales ← json.getObjVal? "scales"
  TorchLean.Json.checkKeys "scales" ["box", "weight", "coefficient"] scales
  .ok { scales := ⟨← scales.getObjValAs? Nat "box", ← scales.getObjValAs? Nat "weight",
          ← scales.getObjValAs? Nat "coefficient"⟩
        regions := ← arrayField RegionProof.ofJson json "regions"
        bytes }

end TorchLean.Certificate.Branch
