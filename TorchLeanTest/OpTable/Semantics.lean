/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Semantics
public meta import TorchLean.Tensor.Op.Semantics

/-!
# Order rules and the allowed results of an operator

The order rules at the sum of a vector of three entries in the left fold: `pinned` refuses the
pairwise order there and `covering` accepts it, `covering` refuses an order whose tree reads the
start value twice, and `anyStart` accepts that order at the sum and refuses it at a running
maximum. The rules' names are read back. In binary64 the sum of `1`, `10^16` and `-10^16` is `0`
in the left fold and `1` in the pairwise order, two results `covering` allows. The table's
semantics is below that of every order rule, and a rule above another allows more.
-/

@[expose] public section

namespace TorchLeanTest.OpTable.Semantics

open TorchLean
open TorchLean.Tensor (ReduceOrder)

/-- The sum of a vector of three entries, in the left fold. -/
def sum := Op.reduce (s := [3]) .sum (List.finRange _) false (fun h => absurd h (by decide))

/-- The running maximum along a vector of three entries, in the left fold. -/
def runningMax := Op.cummax (s := [3]) ⟨0, by decide⟩

/-- The order `(s ∘ x₀) ∘ ((x₁ ∘ x₂) ∘ s)`, which reads the start value twice. -/
def twoStarts : ReduceOrder :=
  .ofTree (.node (.node (.leaf none) (.leaf (some 0)))
    (.node (.node (.leaf (some 1)) (.leaf (some 2))) (.leaf none)))

/-- The choice of the order `o` at the site `order`. -/
def choose (o : ReduceOrder) : Op.Choice := { orders := [("order", o)] }

#guard !Op.OrderRule.pinned.admits sum (choose .pairwise)
#guard Op.OrderRule.pinned.admits sum (choose .leftFold)
#guard Op.OrderRule.covering.admits sum (choose .pairwise)
#guard !Op.OrderRule.covering.admits sum (choose twoStarts)
#guard Op.OrderRule.anyStart.admits sum (choose twoStarts)
#guard !Op.OrderRule.anyStart.admits runningMax (choose twoStarts)
#guard Op.OrderRule.anyStart.admits runningMax (choose .pairwise)

example : Op.OrderRule.ofName? "covering" = some .covering := rfl
example : Op.OrderRule.ofName? "orders" = none := rfl
example : Op.OrderRule.anyStart.name = "anyStart" := rfl

/-- The vector `1, 10^16, -10^16` in binary64. -/
def entries : Tensor Float [3] :=
  Tensor.ofFn fun i => if i.val = 0 then 1 else if i.val = 1 then 1e16 else -1e16

/-- The sum of `entries` run at the order `o`, as one binary64 number. -/
def total (o : ReduceOrder) : Option Float :=
  match sum.invokeAt (choose o) [⟨.value [3], entries⟩] with
  | .ok [v] => (Port.read (.value []) v).toOption.map Tensor.item
  | _ => none

-- `(0 + 1) + 10^16` rounds to `10^16`, and `(0 + 1) + (10^16 - 10^16)` is `1`.
#guard total .leftFold == some 0
#guard total .pairwise == some 1

section Semantics

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

-- The table's semantics allows only what every order rule allows.
example (r : Op.OrderRule) : (Op.invokeSpec : Op.Semantics α) ≤ Op.allowed r.choices :=
  Op.invokeSpec_le_allowed fun _ hc => r.admits_own hc

-- `anyStart` allows every result `pinned` allows.
example :
    (Op.allowed Op.OrderRule.pinned.choices : Op.Semantics α) ≤
      Op.allowed Op.OrderRule.anyStart.choices :=
  Op.allowed_monotone (le_trans Op.OrderRule.pinned_le_covering Op.OrderRule.covering_le_anyStart)

end Semantics

end TorchLeanTest.OpTable.Semantics
