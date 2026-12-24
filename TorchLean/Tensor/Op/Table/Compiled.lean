/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule

/-!
# The rule table compiled at the native scalars

`Op.rule?` is compiled once for every scalar type, so its loops call each addition and each read of
a buffer through the scalar's instances and box every result. `Op.RuleTable α` is the type of the
same table as a value: for every capability record and operator, a rule with the proof that it is
the one of `Op.rule?`. `Op.RuleTable.generic` is `Op.rule?` itself, and `Op.RuleTable.binary64` and
`Op.RuleTable.binary32` are its definition unfolded at `Float` and `Float32`, which the compiler
then compiles at that type: the loop families the arms call (contractions, windows, scans,
reductions, movement and pointwise maps) run on unboxed values with the machine's operations. Each
equation holds by `rfl`, so a compiled table performs the operations of `Op.rule?` in its order and
a proof about `Op.rule?` is a proof about it.

`TensorTransfer.rules` holds the table of a scalar type, and the CPU tape of a session records its
rules (`Backend.Host.rule?`). A scalar type written by hand gets a compiled table by the definition
of `binary32` at its own type.
-/

@[expose] public section

namespace TorchLean

/-- The rule table of `α` as a value: the rule of every operator at every capability record, with
the proof that it is that of `Op.rule?`. -/
abbrev Op.RuleTable (α : Type) [Storage α] [Context α] : Type :=
  (caps : Op.Capabilities α) → {ins outs : List Port} → (op : Op ins outs) →
    {rule? : Option (Op.Rule α ins outs) // rule? = Op.rule? op}

namespace Op.RuleTable

/-- `Op.rule?` itself, compiled once for every scalar type. -/
@[nospecialize]
def generic {α : Type} [Storage α] [Context α] : Op.RuleTable α :=
  fun _ {_ _} op => ⟨Op.rule? op, rfl⟩

-- `delta` gives `rfl` the arms of `Op.rule?` at this scalar type to take as the rule, so the
-- compiler sees them there; a call of `Op.rule?` would be the generic table.
/-- `Op.rule?` compiled at `Float`. -/
@[nospecialize]
def binary64 : Op.RuleTable Float := by
  intro caps ins outs op
  refine ⟨?rule, ?eq⟩
  case eq => delta Op.rule?; exact rfl

/-- `Op.rule?` compiled at `Float32`. -/
@[nospecialize]
def binary32 : Op.RuleTable Float32 := by
  intro caps ins outs op
  refine ⟨?rule, ?eq⟩
  case eq => delta Op.rule?; exact rfl

end Op.RuleTable

end TorchLean
