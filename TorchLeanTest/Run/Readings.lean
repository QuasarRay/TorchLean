/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Program.Real
public import TorchLean.NN.IR.Program.Retype
public import TorchLean.Verify.Conformance
public import TorchLean.Verify.Run.Constants
public import TorchLean.Verify.Run.Softmax
public meta import TorchLean.NN.IR.Program.Real
public meta import TorchLean.NN.IR.Program.Retype
public meta import TorchLean.Verify.Conformance
public meta import TorchLean.Verify.Run.Constants
public meta import TorchLean.Verify.Run.Softmax

/-!
# Reading nodes, constants and programs over the reals

What a proof about a graph reads off its nodes, on small instances: which operators are a softmax or
an attention with rows, with a mask or without batch axes (`TorchLean.Verify.Run.Softmax`), which
constants are a mask or a zero (`TorchLean.Verify.Run.Constants`), and that a program retyped at the
reals is one graph at the scalar `real`, a premise of `IR.Program.run_real_graph?`, and one retyped
at a format still passes the check of its runtime (`IR.Program.check_retype`).
-/

@[expose] public section

namespace TorchLeanTest.Run.Readings

open TorchLean TorchLean.IR

/-! ## Softmax and attention -/

/-- A softmax over the last axis of two rows of three. -/
abbrev rows := Op.softmax (s := [2, 3]) ⟨1, by decide⟩

/-- A softmax over an axis of no entries. -/
abbrev noRows := Op.softmax (s := [2, 0]) ⟨1, by decide⟩

/-- A masked softmax. -/
abbrev maskedRows := Op.maskedSoftmax (s := [2, 3]) ⟨1, by decide⟩

/-- Attention of two queries over `keys` keys, with the batch axes `batch`. -/
abbrev attention (batch : Shape) (keys : Nat) (masking : Op.Masking) :=
  Op.scaledDotProductAttention (batch := batch) (rows := 2) (keys := keys) (depth := 4)
    (width := 5) masking .twoPass

#guard isRowSoftmax rows && !isRowSoftmax noRows && !isRowSoftmax maskedRows
#guard isMaskedSoftmax maskedRows && !isMaskedSoftmax rows
#guard isAttention (attention [] 3 .masked) && isAttention (attention [7] 0 .unmasked)
#guard !isAttention rows
#guard isMaskedAttention (attention [] 3 .masked) && !isMaskedAttention (attention [7] 3 .masked)
#guard !isMaskedAttention (attention [] 3 .unmasked)
#guard isRowAttention (attention [7] 3 .unmasked) && !isRowAttention (attention [7] 0 .unmasked)
#guard !isRowAttention (attention [7] 3 .masked)

/-! ## Constants -/

/-- A graph of three constants, a mask, a zero and a one, in binary32. -/
def constants : LoweredGraph (Binary.Scalar .binary32) where
  graph := { nodes := #[.const ⟨.bool, [2]⟩, .const (.value []), .const (.value [])]
             outputs := #[] }
  payload := { const? := fun i => match i with
    | 0 => some ⟨⟨.bool, [2]⟩, Tensor.ofFlatFn fun j => j.val == 1⟩
    | 1 => some ⟨.value [], Tensor.scalar 0⟩
    | 2 => some ⟨.value [], Tensor.scalar 1⟩
    | _ => none }

#guard ((constMask? constants 0).map fun ⟨s, x⟩ => (s, x.toArray)) == some ([2], #[false, true])
#guard (constMask? constants 1).isNone && (constMask? constants 3).isNone
#guard zeroConst constants 1 && !zeroConst constants 2 && !zeroConst constants 0
#guard maskIndex (attention [] 3 .masked) == some 4 && maskIndex rows == none
#guard (padOf? (Op.pad (s := [3]) (fun _ => 1) (fun _ => 2)
    (fun _ => 0))).any fun ⟨s, low, high, _⟩ =>
  s == [3] && (List.ofFn low, List.ofFn high) == ([1], [2])

/-! ## Over the reals -/

/-- `x + x` in binary32. -/
def double : Program :=
  Conformance.program (.binary .binary32) [.input 0 (.value [2]),
    .op ⟨_, _, Op.add (s := [2])⟩ #[⟨0, 0⟩, ⟨0, 0⟩]]

/-- `double` with every step at the reals. -/
def realDouble : Program := (double.retypeWith fun _ => some .real).1

-- Retyped at the reals, the program is one graph at the scalar `real`.
#guard (realDouble.graph?.map (·.2)) == some (some .real)

/-- **A program that passes a runtime's check passes it at all scalars the runtime supports**:
`double` at binary64 on the reference runtime, by `IR.Program.check_retype`. -/
example : (double.retype fun _ => some (.binary .binary64)).check .reference = .ok () :=
  Program.check_retype (by rfl) fun _ e he _ => by
    obtain rfl : DType.binary .binary64 = e := by simpa using he
    rfl

end TorchLeanTest.Run.Readings
