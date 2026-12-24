/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Reference
public import TorchLean.NN.IR.Pointwise
public meta import TorchLean.NN.IR.Pointwise
public meta import TorchLean.Tensor.Op.Schedule

/-!
# Order and schedule sites

At each of the ten operators whose records always write their order site
(`Op.Layout.requiredOrderSites`), for all its attributes and every order, by `rfl`: its orders, the
operator in the left fold and the reduction order of its reference contract
(`Backend.Reference.reduction`). `TorchLeanTest/OpTable/Binders.lean` checks the sites of the
layers, attention operators and losses. The schedule site of `scaledDotProductAttention` is read and
set, and its three order sites are listed at the left fold. No operator of
`TorchLean.IR.Pointwise.entries` at the shape `[3]` has an order site. The generators read and set
two named sites and an optional one of an inductive type of their own, and refuse a site that a
later binder depends on. -/

@[expose] public section

namespace TorchLeanTest.OpTable.Schedule

open TorchLean
open TorchLean.Tensor (ReduceOrder)

variable {s t batchA batchB batch : Shape} {m n p : Nat}

section OrderSites

variable (o : ReduceOrder)

example (op : Tensor.ReduceOp) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d) :
    (Op.reduce op dims keepdim h o).orders = [("order", o)] ∧
      (Op.reduce op dims keepdim h o).withLeftFold = Op.reduce op dims keepdim h ∧
      Backend.Reference.reduction (Op.reduce op dims keepdim h o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dims : List (Fin s.rank)) (keepdim : Bool) :
    (Op.mean dims keepdim o).orders = [("order", o)] ∧
      (Op.mean dims keepdim o).withLeftFold = Op.mean dims keepdim ∧
      Backend.Reference.reduction (Op.mean dims keepdim o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dims batchDims : List (Fin s.rank × Fin t.rank))
    (h : Shape.ContractValid s t dims batchDims) :
    (Op.contract dims batchDims h o).orders = [("order", o)] ∧
      (Op.contract dims batchDims h o).withLeftFold = Op.contract dims batchDims h ∧
      Backend.Reference.reduction (Op.contract dims batchDims h o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (bA : Shape.CanBroadcastTo batchA batch) (bB : Shape.CanBroadcastTo batchB batch) :
    (Op.matmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o).orders = [("order", o)] ∧
      (Op.matmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o).withLeftFold =
        Op.matmul lv rv hl hr bA bB ∧
      Backend.Reference.reduction (Op.matmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o) =
        .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (bA : Shape.CanBroadcastTo batchA batch) (bB : Shape.CanBroadcastTo batchB batch) :
    (Op.scaledMatmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o).orders = [("order", o)] ∧
      (Op.scaledMatmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o).withLeftFold =
        Op.scaledMatmul lv rv hl hr bA bB ∧
      Backend.Reference.reduction
        (Op.scaledMatmul (m := m) (n := n) (p := p) lv rv hl hr bA bB o) = .fixedOrExact o :=
  ⟨rfl, rfl, rfl⟩

example (op : Tensor.PoolOp) (window : Shape.Window s.rank) (ceilMode : Bool) :
    (Op.pool op window ceilMode o).orders = [("order", o)] ∧
      (Op.pool op window ceilMode o).withLeftFold = Op.pool op window ceilMode ∧
      Backend.Reference.reduction (Op.pool op window ceilMode o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dim : Fin s.rank) :
    (Op.cumsum dim o).orders = [("order", o)] ∧ (Op.cumsum dim o).withLeftFold = Op.cumsum dim ∧
      Backend.Reference.reduction (Op.cumsum dim o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dim : Fin s.rank) :
    (Op.cumprod dim o).orders = [("order", o)] ∧
      (Op.cumprod dim o).withLeftFold = Op.cumprod dim ∧
      Backend.Reference.reduction (Op.cumprod dim o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dim : Fin s.rank) :
    (Op.cummax dim o).orders = [("order", o)] ∧ (Op.cummax dim o).withLeftFold = Op.cummax dim ∧
      Backend.Reference.reduction (Op.cummax dim o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (dim : Fin s.rank) :
    (Op.cummin dim o).orders = [("order", o)] ∧ (Op.cummin dim o).withLeftFold = Op.cummin dim ∧
      Backend.Reference.reduction (Op.cummin dim o) = .fixed o :=
  ⟨rfl, rfl, rfl⟩

-- The one order of an operator with one order site.
example (dim : Fin s.rank) : (Op.cumsum dim o).order? = some o := rfl

end OrderSites

-- An operator without an order site keeps the left fold's reduction order, as before.
example (dim : Fin s.rank) : (Op.batchNormRunning dim).orders = [] ∧
    (Op.batchNormRunning dim).order? = none ∧
    Backend.Reference.reduction (Op.batchNormRunning dim) = .fixed .leftFold :=
  ⟨rfl, rfl, rfl⟩

example (masking : Op.Masking) (schedule : Softmax.Schedule) {rows keys depth width : Nat} :
    (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
        (width := width) masking schedule).schedules = [("schedule", schedule)] ∧
      (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
        (width := width) masking schedule).mapSchedules (fun _ _ => .twoPass) =
        Op.scaledDotProductAttention masking .twoPass ∧
      (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
        (width := width) masking schedule).orders =
        [("scores", .leftFold), ("denominator", .leftFold), ("values", .leftFold)] :=
  ⟨rfl, rfl, rfl⟩

-- The operators of the pointwise family at the shape `[3]`, at the scalar, at Booleans, at integers
-- and at binary32 and int32, have no order site.
#guard IR.Pointwise.entries.all fun e =>
  (((e.atScalar [3]).getD []) ++ ((e.atInteger [3]).getD [])).all (fun f => f.1.2.2.orders.isEmpty)
    && ((e.atBool [3]).all fun o => o.2.2.orders.isEmpty)
    && ([IR.DType.binary .binary32, .integer true (some 32)].all fun d =>
      (e.atDType d [3]).all fun o => o.2.2.orders.isEmpty)

/-- An inductive type with no site, an optional site and two named sites. -/
inductive Sites where
  /-- No site. -/
  | plain (n : Nat)
  /-- One optional site. -/
  | one (order : ReduceOrder := .leftFold)
  /-- Two named sites, the second optional. -/
  | two (scores : ReduceOrder) (k : Nat) (values : ReduceOrder := .pairwise)

example : (get_order% Sites) (.two .halving 3) = [("scores", .halving), ("values", .pairwise)] :=
  rfl
example : (get_order% Sites) (.plain 2) = [] := rfl
example : (get_order% Sites) .one = [("order", .leftFold)] := rfl
example : (set_order% Sites) (.two .halving 3) (fun s o => if s = "values" then .leftFold else o) =
    .two .halving 3 .leftFold := rfl
example : (get_schedule% Sites) (.two .halving 3) = [] := rfl

/-- A site that a later binder depends on. -/
inductive Pinned where
  /-- An order with a proof about it. -/
  | pin (order : ReduceOrder) (h : order = .leftFold)

/-- error: TorchLeanTest.OpTable.Schedule.Pinned.pin: a later binder depends on the site order -/
#guard_msgs in
example : Pinned → (String → ReduceOrder → ReduceOrder) → Pinned := set_order% Pinned

end TorchLeanTest.OpTable.Schedule
