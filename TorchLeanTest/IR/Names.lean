/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.IR.Loaded
public import TorchLean.NN.IR.Order
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.NN.Autograd.Frontend
public import TorchLean.NN.Builder
public import TorchLean.NN.Sequential.Literal
public import TorchLean.NN.IR.Imported
public meta import TorchLean.NN.IR.Lowering
public meta import TorchLean.NN.IR.Loaded
public meta import TorchLean.NN.IR.Order
public meta import TorchLean.NN.IR.Program.Graph
public meta import TorchLean.NN.Autograd.Frontend
public meta import TorchLean.NN.Builder
public meta import TorchLean.NN.Sequential.Literal
public meta import TorchLean.NN.IR.Imported

/-!
# Names of program steps

The names sidecar (`TorchLean.IR.Names`) on each of its paths:

* JSON: a sidecar and an artifact with names read back (`Names.ofJson_toJson`,
  `Artifact.ofJson_toJson` prove it for all), an artifact without names writes no `"names"`, and a
  document of the old format reads with no names and writes back as it was.
* Loading reads no names: a document with names loads to the program of the same document
  without them, and its graph (`Program.graph?`) and the graph's setters (`Graph.withLeftFold`)
  keep the step positions the names refer to (`Program.step_graph?`).
* A Lean function recorded with `record_named_function%`: its `let` values and the functions it
  calls name the steps lowered from it (`IR.lowerForward`), innermost first, and the function
  itself is a call. The recording's theorem is checked as for `record_function%`.
* An `nn.Sequential` model lowered with `IR.lowerSequential`: each layer's steps have the layer
  path of its index, and the constants that read the model's parameters have the role `params`.
* A capture read as a model (`Imported.bundle`) keeps the artifact's names, and so does its lifted
  form (`Imported.ofDocument`).
-/

@[expose] public section

namespace TorchLeanTest.IR.Names
open TorchLean TorchLean.IR

/-! ## JSON -/

/-- Two entries: a layer path with a call and a `let` name, and a backward parameter. -/
def sidecar : IR.Names :=
  ⟨#[{ paths := [["model", "layers", "0", "mlp"]], calls := ["laplacian"], lets := ["lap"] },
    { paths := [["w"], ["alias", "w"]], phase? := some .backward, role? := some .params }]⟩

#guard (Names.ofJson sidecar.toJson).toOption == some sidecar

/-- `x + x` on `[2]` at binary64, as an artifact without names. -/
def plain : Artifact :=
  { nodes := #[⟨⟨.node (.input 0 (.value [2])), some (.binary .binary64)⟩, none⟩,
      ⟨⟨.node (.op ⟨_, _, Op.add (s := [2])⟩ #[⟨0, 0⟩, ⟨0, 0⟩]), some (.binary .binary64)⟩, none⟩]
    outputs := #[⟨1, 0⟩] }

/-- The same artifact with names on both steps. -/
def named : Artifact := { plain with names := ⟨#[{}, { paths := [["double"]] }]⟩ }

#guard (Artifact.ofJson named.toJson).toOption == some named
#guard (Artifact.ofJson plain.toJson).toOption == some plain

/-- The member names of a JSON object. -/
def members : Lean.Json → List String
  | .obj o => o.toList.map (·.1)
  | _ => []

-- Without names an artifact is written in the old format, with exactly its five members, and a
-- document of the old format reads with no names and writes back unchanged.
#guard members plain.toJson == ["constants", "format", "nodes", "outputs", "scalars"]
#guard members named.toJson == ["constants", "format", "names", "nodes", "outputs", "scalars"]
#guard ((Artifact.ofJson plain.toJson).toOption.map (·.names)) == some {}
#guard ((Artifact.ofJson plain.toJson).toOption.map (·.toJson)) == some plain.toJson

/-- A capture document of an artifact, with no declared types. -/
def document (a : Artifact) : Lean.Json := Lean.Json.mkObj [("artifact", a.toJson)]

-- The program loaded from a document with names is the one loaded without them.
#guard ((IR.load (document named)).toOption.map (·.1)) ==
  ((IR.load (document plain)).toOption.map (·.1))

/-! ## Positions kept by the graph and its setters -/

/-- The graph of the program of `named`. -/
def namedGraph : Option Graph := (named.program.graph?).map (·.1)

-- One graph node per step, so entry `i` of the names is node `i`'s (`Program.step_graph?`).
#guard (namedGraph.map (·.nodes.size)) == some named.nodes.size
#guard (namedGraph.map (·.withLeftFold.nodes.size)) == some named.nodes.size

/-- The graph's setters change no position: the left-fold setter maps each node in place. -/
example (g : Graph) (i : Nat) : (g.withLeftFold.nodes[i]?).isSome = (g.nodes[i]?).isSome := by
  simp [Graph.withLeftFold]

-- A capture read as a model keeps the artifact's names, node `j` being step `j`, and so does its
-- lifted form, since `Graph.liftConsts` keeps every node at its position.
#guard ((Imported.bundle (document named)).toOption.map (·.names)) == some named.names
#guard ((Imported.ofDocument (document named)).toOption.map (·.names)) == some named.names

/-! ## Lean functions -/

/-- The square of `tanh`, through a `let`. -/
def energy (u : Tensor Float [3]) : Tensor Float [3] :=
  let s := Tensor.tanh u
  s * s

/-- One step: `u` plus its `energy`, through a `let`. -/
def step (u : Tensor Float [3]) : Tensor Float [3] :=
  let lap := energy u
  u + lap

/-- `step` recorded with its names. -/
def stepRecording : autograd.Recording Float [3] [3] :=
  { program := record_named_function% step }

/-- `step` lowered from its recording. -/
def stepLowered : Except String (LoweredGraph Float) :=
  IR.lowerForward (paramShapes := []) (fun {_} _ _ x => stepRecording.program x) .nil

/-- The tag of node `i`'s operator, and `input` or `const` for the other nodes. -/
def tag (g : Graph) (i : Nat) : String :=
  match g.nodes[i]? with
  | some (.op ⟨_, _, o⟩ _) => o.tag
  | some (.input ..) => "input"
  | some (.const _) => "const"
  | none => ""

/-- Each node's tag with its calls and `let` names. -/
def stepNames : Option (List (String × List String × List String)) :=
  stepLowered.toOption.map fun b =>
    (List.range b.graph.nodes.size).map fun i =>
      (tag b.graph i, (b.names.get i).calls, (b.names.get i).lets)

#guard stepNames == some [
  ("input", [], []),
  ("tanh", ["TorchLeanTest.IR.Names.energy", "TorchLeanTest.IR.Names.step"], ["s", "lap"]),
  ("mul", ["TorchLeanTest.IR.Names.energy", "TorchLeanTest.IR.Names.step"], ["lap"]),
  ("add", ["TorchLeanTest.IR.Names.step"], [])]

/-- The same function recorded without names lowers to the same graph, with no names. -/
def stepPlain : Except String (LoweredGraph Float) :=
  IR.lowerForward (paramShapes := []) (fun {_} _ _ x =>
    ({ program := record_function% step } :
      autograd.Recording Float [3] [3]).program x) .nil

#guard (stepPlain.toOption.map (·.graph)) == (stepLowered.toOption.map (·.graph))
#guard (stepPlain.toOption.map (·.names)) == some {}

/-! ## Layer paths of `nn` models -/

/-- `Linear(2 → 3)`, ReLU, `Linear(3 → 1)`. -/
def model : nn.Sequential [2] [1] :=
  nn.build 0 nn.Sequential![nn.linear 2 3, nn.op .relu, nn.linear 3 1]

/-- `model` lowered with its layer paths. -/
def modelLowered : Except String (LoweredGraph Float) :=
  IR.lowerSequential model model.initState

/-- Each node's tag with its paths and role. -/
def modelNames : Option (List (String × List (List String) × Option Names.Role)) :=
  modelLowered.toOption.map fun b =>
    (List.range b.graph.nodes.size).map fun i =>
      (tag b.graph i, (b.names.get i).paths, (b.names.get i).role?)

-- Every node of layer `i` has the path `i`, its weights the role `params`, and the input none.
#guard (modelNames.map fun l => l.map (·.2)) == some [
  ([], none), ([["0"]], some .params), ([["0"]], some .params), ([["0"]], none),
  ([["1"]], none),
  ([["2"]], some .params), ([["2"]], some .params), ([["2"]], none)]

-- The named lowering is the plain one with names.
#guard (modelLowered.toOption.map (·.graph)) ==
  ((IR.lowerForward (model.forward) model.initState model.roles).toOption.map (·.graph))

/-- Under the pure interpreter, which has no named regions, the named forward is the forward. -/
example (mode : nn.Mode) (ps : Pack (Ops.Ref (m := Id) (α := Float)) model.stateShapes)
    (x : Ops.Ref (m := Id) (α := Float) [2]) :
    model.forwardStateNamed 0 mode ps x = model.forwardState mode ps x :=
  nn.Sequential.forwardStateNamed_eq _ _ rfl _ _ _

end TorchLeanTest.IR.Names
