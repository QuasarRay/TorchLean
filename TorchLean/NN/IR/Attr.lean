/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Port

/-!
# Reading the outputs of typed graph steps

`Port.Values.get` reads output `k` of a list of values. The typed graphs of
`TorchLean.NN.IR.OpGraph` read each argument of a step with it.
-/

@[expose] public section

namespace TorchLean

/-- The output `k` of a list of values. -/
def Port.Values.get {α : Type} [Storage α] :
    {ps : List Port} → Port.Values α ps → (k : Fin ps.length) →
    (ps.get k).Carrier α
  | _ :: _, (x, _), ⟨0, _⟩ => x
  | _ :: _, (_, xs), ⟨k + 1, h⟩ => Port.Values.get xs ⟨k, Nat.lt_of_succ_lt_succ h⟩

end TorchLean
