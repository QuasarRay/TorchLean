/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.Tensor.Op.Table.Rule

/-!
# The IR evaluator at a scalar, compiled once

`evalAt` is the IR evaluator at a scalar type. It is neither inlined nor specialized, so a test that
runs it at a concrete scalar calls the generic evaluator, compiled once, instead of compiling a copy
of it for that scalar. The rules it runs come from `TorchLean.Op.rule?`, which is never specialized.
-/

@[expose] public section

namespace TorchLeanTest.Harness
open TorchLean

/-- The values of the outputs of `graph` on `inputs` at `α` under `payload`, empty by default, or
the first error. -/
@[noinline, nospecialize]
def Rule.evalAt {α : Type} [Storage α] [Context α] [Op.Capabilities α] (graph : IR.Graph)
    (inputs : List (ErasedValue α)) (payload : IR.Payload α := {}) :
    Except String (List (ErasedValue α)) :=
  graph.eval payload inputs

end TorchLeanTest.Harness
