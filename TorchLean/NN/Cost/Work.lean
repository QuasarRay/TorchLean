/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Cost.Chip
public import TorchLean.NN.IR.Graph
public import TorchLean.Tensor.Op.Work

/-!
# The work of nodes, graphs and runs

What the law reads (`Cost.time`), counted:

- `Cost.ofOp o f` is one application of a registered operator at format `f`, from the op table
  and the shapes alone: its FLOPs and transcendental evaluations (`Op.work`), the bytes of its
  ports at the format's width (`Port.bytes`, with `Format.bytes` from FloatLib's descriptor),
  and one host node. What a device adds to that (launches, ATen calls, native calls) is counted
  on a run, by the counters of the capsule dispatch and the profiler (`TorchLean.NN.Cost.Trace`).
- `Cost.ofGraph g f` is the operator nodes of a hub graph (`IR.Graph`), in the order they run.
- A `Work` is the work of a run, a step or a graph: its nodes, each with the key of its format's
  rate, and the overheads of the whole that no node carries (`rest`).

`Work.predict` applies the law at a chip's constants to every node and to the rest, and adds:
the time of the nodes run one after another (`Cost.total`). `Cost.predict` is one operator and
`Cost.predictGraph` a graph, node by node.
-/

@[expose] public section

namespace TorchLean
namespace Cost

/-- The counts of a node as numbers. -/
def Terms.toFloat (x : Terms Nat) : Terms Float := fun t => (x t).toFloat

/-- **One application of `o` at format `f`**: its FLOPs and transcendental evaluations
(`Op.work`, none for `custom`), the bytes of its input and output ports at the width of `f`, and
one host node. -/
def ofOp {ins outs : List Port} (o : Op ins outs) (f : Format) : Terms Nat
  | .flops => o.work.flops.getD 0 + o.work.transcendentals
  | .bytes => ((ins ++ outs).map (·.bytes f.bytes)).sum
  | .nodes => 1
  | _ => 0

/-- A node of a run: the key of its format's rate and its counts. -/
structure Node where
  /-- The node's name in reports, such as an operator's wire tag. -/
  name : String := ""
  /-- The key of its format's FLOP rate (`Format.key`). -/
  format : String
  /-- Its counts. -/
  counts : Terms Nat

/-- The work of a run, a step or a graph: its nodes, in the order they ran, and the overheads of
the whole that no node carries. -/
structure Work where
  /-- The nodes. -/
  nodes : List Node := []
  /-- Overheads outside every node, such as the native calls of an optimizer update. -/
  rest : Terms Nat := 0

/-- The operator nodes of a hub graph at format `f`, in the order they run, with `extra j` added
to node `j`: the counts a device adds, when they are known. -/
def ofGraph (g : IR.Graph) (f : Format) (extra : Nat → Terms Nat := fun _ => 0) : Work where
  nodes := g.nodes.toList.zipIdx.filterMap fun (n, j) => match n with
    | .op ⟨_, _, o⟩ _ => some { name := o.tag, format := f.key, counts := ofOp o f + extra j }
    | _ => none

namespace Work

/-- The predicted seconds of each node at chip `c`, in order. -/
def nodeTimes (c : Chip) (w : Work) : Except String (Array Float) :=
  w.nodes.toArray.mapM fun n => return time (← c.theta n.format (n.counts .flops)) n.counts.toFloat

/-- **The predicted seconds of the work at chip `c`**: the law at each node's constants, plus the
law at the rest, added up. -/
def predict (c : Chip) (w : Work) : Except String Float := do
  let rest := time (← c.theta "" 0) w.rest.toFloat
  return (← w.nodeTimes c).foldl (· + ·) rest

/-- The counts of the whole: every node's and the rest's, added. -/
def counts (w : Work) : Terms Nat := (w.nodes.map (·.counts)).sum + w.rest

end Work

/-- The predicted seconds of one application of `o` at format `f` on chip `c`, with the counts
`extra` a device adds. -/
def predict {ins outs : List Port} (c : Chip) (f : Format) (o : Op ins outs)
    (extra : Terms Nat := 0) : Except String Float := do
  return time (← c.theta f.key (ofOp o f .flops)) (ofOp o f + extra).toFloat

/-- The predicted seconds of each operator node of `g` and of the whole graph, at format `f` on
chip `c`, with `extra j` added to node `j`. -/
def predictGraph (c : Chip) (g : IR.Graph) (f : Format) (extra : Nat → Terms Nat := fun _ => 0) :
    Except String (Array Float × Float) := do
  let w := ofGraph g f extra
  let times ← w.nodeTimes c
  return (times, times.foldl (· + ·) 0)

end Cost
end TorchLean
