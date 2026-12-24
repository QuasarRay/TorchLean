/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Evaluator
public import TorchLean.Verify.Run.FunctionProgram
public import TorchLean.Verify.Run.Pinned
public import TorchLeanTest.IR.Names
public meta import TorchLean.Verify.Run.Function
public meta import TorchLeanTest.IR.Names

/-!
# Lean tensor code with the graph it computes

A heat step on a periodic grid of four points, `heatStep u = u + rate * laplacian u` through
`let lap := laplacian u`, with `let neighbors := …` inside `laplacian`, its energy, a function to a
scalar, and the three-layer model of the layer-path tests, each recorded with a graph that computes
it (`TorchLean.Verify.Run.Function`):

* the graph of the recorded heat step keeps the names of its `let` values and of the functions each
  node was computed in, `heatStep` itself included;
* the trace of the graph on `u` ends in `heatStep u`, is allowed under all choices that admit the
  empty one, and is the only one allowed where the choices pin every node to its run
  (`TensorFunction.trace_of_allowed`);
* the evaluator returns a result on every input of the graph (`evaluator_returns`);
* a code that is no function of a tensor, and a type that is no model, are refused by name.
-/

@[expose] public section

namespace TorchLeanTest.Run.Function

open TorchLean TorchLean.IR

/-! ## A heat step -/

/-- The neighbours of each point of a periodic grid of four points: `1` beside the diagonal. -/
def adjacency : Tensor Float [4, 4] := Tensor.ofCoordFn fun c =>
  if (c.1.val + 1) % 4 = c.2.1.val ∨ (c.2.1.val + 1) % 4 = c.1.val then 1 else 0

/-- Twice the identity's diagonal, entry by entry. -/
def two : Tensor Float [4, 1] := Tensor.full _ 2

/-- The time step over the squared grid spacing. -/
def rate : Tensor Float [4, 1] := Tensor.full _ 0.25

/-- The discrete Laplacian of a periodic grid of four points. -/
def laplacian (u : Tensor Float [4, 1]) : Tensor Float [4, 1] :=
  let neighbors := Tensor.matmul adjacency u
  neighbors - two * u

/-- One explicit step of the heat equation. -/
def heatStep (u : Tensor Float [4, 1]) : Tensor Float [4, 1] :=
  let lap := laplacian u
  u + rate * lap

/-- The energy of a state, a function to a scalar. -/
def energy (u : Tensor Float [4, 1]) : Float := Tensor.sum (u * u)

/-! ## Recording -/

/-- `recorded% f` is the `TensorFunction` of the tensor code `f`. -/
elab "recorded% " f:term : term => do recordTensorFunction (← Lean.Elab.Term.elabTerm f none)

/-- `recordedModel% m` is the `TensorFunction` of the model `m` at its initial state. -/
elab "recordedModel% " m:term : term => do modelTensorFunction (← Lean.Elab.Term.elabTerm m none)

/-- The heat step with its graph. -/
def heat : TensorFunction Float [4, 1] [4, 1] := recorded% heatStep

/-- The energy with its graph. -/
def heatEnergy : TensorFunction Float [4, 1] Shape.scalar := recorded% energy

/-- The model of the layer-path tests with its graph. -/
def model := recordedModel% TorchLeanTest.IR.Names.model

example : heat.run = heatStep := rfl
example (u : Tensor Float [4, 1]) : heatEnergy.run u = Tensor.scalar (energy u) := rfl

/-- Each node's `let` values and the functions it was computed in. -/
def names (g : LoweredGraph Float) : List (List String × List String) :=
  (List.range g.graph.nodes.size).map fun i => let e := g.names.get i; (e.lets, e.calls)

-- The input has no name; the product and its matrix were computed for `neighbors` inside `lap`, the
-- rest of the Laplacian for `lap`; the rate, its product and the sum in `heatStep` alone.
#guard (names heat.graph).map (·.1) == [[], ["neighbors", "lap"], ["neighbors", "lap"], ["lap"],
  ["lap"], ["lap"], [], [], []]
#guard (names heat.graph).map (·.2.length) == [0, 2, 2, 2, 2, 2, 1, 1, 1]
-- The model's nodes have the layer paths of its indices: the last layer has a weight, a bias and a
-- product.
#guard ((List.range model.graph.graph.nodes.size).filter fun i =>
  (model.graph.names.get i).paths.any (["2"].isPrefixOf ·)).length == 3

/-! ## Runs of the graph -/

/-- **The graph's trace on `u` is allowed, and its output is `heatStep u`.** -/
example (u : Tensor Float [4, 1]) :
    graphAllowed heat.graph (fun _ _ => True) (heat.input u) (heat.trace u) ∧
      heat.graph.graph.outputs.toList.mapM (·.read (heat.trace u)) =
        .ok [⟨.value [4, 1], heatStep u⟩] :=
  ⟨heat.allowed_trace (fun _ => trivial) u, heat.outputs_trace u⟩

/-- **The evaluator returns a result on every input** of the energy's graph. -/
example (a : Inputs (α := Float) heatEnergy.graph.graph) :
    ∃ t, evaluator heatEnergy.graph a (some t) :=
  (evaluator_returns (g := heatEnergy.graph) (by decide +kernel) a).1

/-- **Where the empty choice is the only one, an allowed trace of the energy is the energy's**, at
the tensor the input holds, whatever else its list holds. -/
example (hnear : ∀ vs ws : List (ErasedValue Float), Stored.near 0 vs ws → vs = ws)
    {a : Inputs (α := Float) heatEnergy.graph.graph} {t : Array (List (ErasedValue Float))}
    (h : graphAllowed heatEnergy.graph (fun _ c => c = {}) a t) :
    ∃ u, t = heatEnergy.trace u :=
  let ⟨u, _, h⟩ := heatEnergy.trace_of_allowed hnear (by decide +kernel)
    (C := fun _ c => c = {}) (by rintro i _ rfl; exact pins_empty (by revert i; decide +kernel)) h
  ⟨u, h⟩

/-! ## Refusals -/

/-- error: `rate` is no function of a tensor -/
#guard_msgs in
example := recorded% rate

/-- error: `heatStep` is of type `Tensor Float [4, 1] → Tensor Float [4, 1]`, no `nn.Sequential` -/
#guard_msgs in
example := recordedModel% heatStep

end TorchLeanTest.Run.Function
