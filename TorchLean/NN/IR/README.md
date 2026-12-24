# `TorchLean/NN/IR`

We use the same intermediate representation (IR) for models we write in Lean and computations we
import from PyTorch, JAX, StableHLO or ONNX. This lets us reuse the code for execution,
verification, visualization and export.

A graph (`IR.Graph`) is a list of nodes in evaluation
order, where a node's id is its position, and a list of outputs. A node is a graph input, a
constant of the payload, or a registered operator of `TorchLean.Op` with one reference per input
port. The structural check `Graph.check` accepts exactly the well-formed graphs
(`Graph.check_ok_iff`). Typed programs (`IR.Program`) extend graphs with element types,
conversions and calls, and flows (`IR.Flow`) add branches and loops over blocks.

The graph is the hub. A model is a graph with its payload and the constant nodes that read its
state (`IR.LoweredGraph`), whether it was lowered from Lean (`IR.lowerForward`) or read from a
capture document (`IR.Imported.bundle`), and `LoweredGraph.lift` gives the same model with its
state as graph inputs (`IR.Imported`), which runs and trains at every scalar. Each of them, and
every artifact, may also carry the names of its nodes (`IR.Names`): the module paths, functions and
`let` names that the frontend or the Lean program gives them, which every transformation keeps and
no check reads. A typed program's
steps become graph nodes by one translation (`IR.Program.Step.toNode`), and a replay of a graph
under the checked pure interpreter gives the outputs of `Graph.run` (`IR.Replay.run_rel`). The typed
view (`IR.Graph.typedWith`, `TorchLean/NN/IR/Typed.lean`) replays a graph into the typed graph
builder: its forward is `Graph.eval` (`Graph.typedWith_forward`), and over `ℝ` a graph of smooth
operators gives a smooth typed graph, so the reverse-mode theorems of typed graphs apply to it
(`Graph.typedWith_vjp_eq_fderiv`). The tangent graph (`IR.Graph.tangent`) computes the typed view's
forward mode where the rules of its operators agree with their forward-mode rules
(`Graph.tangent_jvp`, `TorchLean/NN/IR/Typed/Tangent.lean`).

The graph is also where specs live. `IR.Graph.spec S` and `IR.Program.spec S` are what a graph and
a typed program may return when each operator may return what an operator semantics `S` allows,
composed by one relational run (`IR.runSpec`, `IR.runSpec_refines`). Under the operator table's
semantics they are `Graph.eval` and `Program.eval` (`IR.Graph.spec_invokeSpec`,
`IR.Program.spec_table`), and over the reals the order freedom of a graph is its left fold
(`IR.Graph.spec_real`). Under `Op.allowed C` each operator may return its outputs at any choice `C`
admits, and the order rules give three specs: `pinned` keeps every operator's own orders,
`covering` admits every order that reads each entry and the start value once, and `anyStart` also
the orders that read an identity start value any number of times. TorchLean's evaluator is the
pinned member, and its model of LibTorch's deterministic CUDA sum is in the `anyStart` family
(`LibTorch.reduceSumTree_mem_allowed`), with the native sum's agreement checked on fixtures.

## An example

`tanh (relu x)` on a vector of three entries, built as a graph and run:

```lean
import TorchLean.NN.IR.Builder
import TorchLean.NN.IR.Eval
import TorchLean.Tensor.Literal
open TorchLean

def graph : Except String IR.Graph :=
  let (b, x) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (b, r) := b.op (Op.relu (s := [3])) [x]
  let (b, y) := b.op (Op.tanh (s := [3])) r
  b.build y.toArray

def x : Tensor Float [3] := [-1.0, 0.5, 2.0]

#eval do
  let g ← graph
  match ← g.eval ({} : IR.Payload Float) [⟨.value [3], x⟩] with
  | [⟨⟨.value, [3]⟩, y⟩] => pure (Tensor.pretty y)
  | _ => throw "expected one vector"
```

`build` returns the graph only after `Graph.check` accepts it, and `Graph.eval` runs each node by
the rule of its operator.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the IR with the rest of the NN layer. A file imports
the modules that declare the names it uses, such as `TorchLean.NN.IR.Eval` for `Graph.eval`.

- `TorchLean.IR.load` and `TorchLean.IR.loadFlow` (`TorchLean/NN/IR/Loaded.lean`) load the
  document of a PyTorch, JAX or StableHLO capture as a checked program or flow, and
  `TorchLean.JAX.load` (`TorchLean/NN/JAX.lean`) loads a Jaxpr capture. The captures themselves
  are written by the Python package in [`languages/python/`](../../../languages/python/README.md).
- `TorchLean.IR.lowerForward` (`TorchLean/NN/IR/Lowering.lean`) records a `TorchLean.Program` and
  returns the checked graph of registered operators it recorded, with its payload.
- `TorchLean.nn.einops` (`TorchLean/NN/IR/Einops.lean`) runs a checked einops plan in a model as
  the registered operators of its lowering, so `lowerForward` records it like any other operator.
- `TorchLean.IR.opTable` (`TorchLean/NN/IR/Table.lean`) is the op table that the Python captures
  read.
- `TorchLean.IR.StableHLO.emitJson` (`TorchLean/NN/IR/StableHLO/Emit.lean`) writes an artifact as a
  StableHLO module that XLA compiles for a CPU, a GPU or a TPU, each operator by its column
  `Op.stablehlo`, and the StableHLO importer reads the module back as the same graph.
- `TorchLean.IR.Graph.tangent` (`TorchLean/NN/IR/Tangent.lean`) appends the forward-mode tangent of
  every node, by the rules of `IR.Tangent.rule`, and `TorchLean.IR.Replay.run`
  (`TorchLean/NN/IR/Replay.lean`) runs graph nodes through any interpreter of the `Ops` interface,
  an eager session's tape included; the forward-mode interpreter `Dual.M`
  (`TorchLean/NN/Dual/Ops.lean`) runs those rules this way.

## Documentation

[`docs/IR.md`](../../../docs/IR.md) is the reference: the JSON artifact, the shape rule of each
operation, and what each operator of core ATen and of JAX means when it is imported.
[`languages/python/README.md`](../../../languages/python/README.md) lists how each StableHLO operation is imported or
why it is rejected. The guide's pages [Graph IR][ir], [Registered Operators][ops],
[IR and Compilers][compilers] and [StableHLO][stablehlo] cover the IR with examples.

[ir]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/
[ops]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/
[compilers]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/IR-and-Compilers/
[stablehlo]: https://lean-dojo.github.io/TorchLean/blueprint/PyTorch-JAX-and-StableHLO/StableHLO/
