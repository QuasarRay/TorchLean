/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Wire
public meta import Lean.Elab.Command

/-!
# Order and schedule sites of the registered operators

An *order site* of an operator is a binder of type `Tensor.ReduceOrder` of its constructor, named
by the binder, and a *schedule site* is one of type `Softmax.Schedule`. `reduce`, `mean`,
`contract`, `matmul`, `scaledMatmul`, `pool`, `cumsum`, `cumprod`, `cummax` and `cummin` have one
order site each, `order`, and `scaledDotProductAttention` has one schedule site, `schedule`.

`get_order% T` and `set_order% T` are built from the declaration of an inductive type `T`, as
`ctor_name%` builds `Op.tag`: one `casesOn` of `T` whose case of a constructor lists its binders
of type `Tensor.ReduceOrder` by name, or replaces each by a function of its name and value.
`get_schedule%` and `set_schedule%` do the same for `Softmax.Schedule`. A new constructor, or a
new site of a constructor, needs no edit here.

- `Op.orders` lists an operator's order sites with their orders, in binder order, and
  `Op.mapOrders op f` replaces the order `o` at each site `s` by `f s o`. `Op.schedules` and
  `Op.mapSchedules` do the same for schedule sites.
- `Op.setOrder op o` sets every order site to `o`, and `Op.withLeftFold` sets every one to the
  left fold. `Op.order?` is the order of an operator whose order sites all hold one order.
- `Op.orders_mapOrders`, `Op.mapOrders_mapOrders`, `Op.mapOrders_lookup` and `Op.tag_mapOrders`
  hold at every constructor. `Op.withLeftFold_eq_iff`: two operators agree in the left fold
  exactly when one is the other with its orders mapped.
- `Op.padsStart`: whether an operator's reductions start from an identity of their step.
- `Op.check`: the attribute check, `Op.checkCovers` with the coverage of the orders dropped where
  the reductions start from an identity, so that an operator passes it at every order there, the
  grid of the CUDA sum (`Tensor.ReduceOrder.grid`) among them. `Op.check_withLeftFold`: an
  operator that passes it passes it in the left fold.
-/

public meta section

open Lean Elab Term Meta

namespace TorchLean.Op

/-- The fields among `fields` of the constructor `ctor` whose type is `site` once `optParam` and
the other annotations are removed, each with its binder name, in binder order. It fails at such a
field without a name, at two of one name, and at one that the type of a later field or the
constructor's result type `result` depends on. -/
def siteFields (site : Expr) (ctor : Name) (fields : Array Expr) (result : Expr) :
    MetaM (Array (String × Expr)) := do
  let mut sites := #[]
  for h : i in [0:fields.size] do
    let field := fields[i]
    let decl ← field.fvarId!.getDecl
    unless ← withReducible (isDefEq decl.type.cleanupAnnotations site) do continue
    let name := decl.userName.eraseMacroScopes
    if name.isAnonymous then
      throwError "{ctor}: a binder of type {site} without a name"
    let key := name.toString (escape := false)
    if sites.any (·.1 == key) then
      throwError "{ctor}: two binders of type {site} named {key}"
    let later ← (fields.extract (i + 1) fields.size).anyM fun g => do
      return (← g.fvarId!.getType).containsFVar field.fvarId!
    if later || result.containsFVar field.fvarId! then
      throwError "{ctor}: a later binder depends on the site {key}"
    sites := sites.push (key, field)
  return sites

/-- The term `fun params indices (x : T params indices) extras => T.casesOn x cases` of the
inductive type `T` named by `t`, into `result (T params indices)`. The case of each constructor
`c` is `case mk fields sites extras`, where `mk` applies `c` to the parameters and given fields,
and `sites` are the fields of type `site` (`siteFields`). -/
def siteCases (t : Ident) (site : Expr) (extras : Array (Name × Expr))
    (result : Expr → MetaM Expr)
    (case : (Array Expr → Expr) → Array Expr → Array (String × Expr) → Array Expr → MetaM Expr) :
    TermElabM Expr := do
  let ind ← getConstInfoInduct (← realizeGlobalConstNoOverloadWithInfo t)
  let levels := ind.levelParams.map mkLevelParam
  forallTelescope ind.type fun args _ => do
    let params := args.extract 0 ind.numParams
    let indices := args.extract ind.numParams args.size
    let value := mkAppN (Lean.mkConst ind.name levels) args
    let target ← result value
    withLocalDeclD `x value fun x =>
    withLocalDeclsD (extras.map fun (n, type) => (n, fun _ => pure type)) fun extra => do
      let motive ← mkLambdaFVars indices
        (← withLocalDeclD `y value fun y => mkLambdaFVars #[y] target)
      let cases ← ind.ctors.toArray.mapM fun c => do
        let ctor := mkAppN (Lean.mkConst c levels) params
        forallTelescope (← inferType ctor) fun fields ctorResult => do
          let sites ← siteFields site c fields ctorResult
          mkLambdaFVars fields (← case (mkAppN ctor ·) fields sites extra)
      let body := mkAppN (Lean.mkConst (mkCasesOnName ind.name) ((← getLevel target) :: levels))
        (params ++ #[motive] ++ indices ++ #[x] ++ cases)
      mkLambdaFVars (args.push x ++ extra) body

/-- The function from the values of an inductive type to the list of their constructor's fields
of type `site`, each with its binder name, in binder order. -/
def siteGetter (t : Ident) (site : Expr) : TermElabM Expr := do
  let entry ← mkAppM ``Prod #[Lean.mkConst ``String, site]
  siteCases t site #[] (fun _ => mkAppM ``List #[entry]) fun _ _ sites _ => do
    mkListLit entry
      (← sites.toList.mapM fun (key, field) => mkAppM ``Prod.mk #[mkStrLit key, field])

/-- The function from a value of an inductive type and `f : String → site → site` to the value
with each field `v` of type `site`, of binder name `s`, replaced by `f s v`. -/
def siteSetter (t : Ident) (site : Expr) : TermElabM Expr := do
  let map ← mkArrow (Lean.mkConst ``String) (← mkArrow site site)
  siteCases t site #[(`f, map)] pure fun mk fields sites extra => do
    pure <| mk <| fields.map fun field =>
      match sites.find? (·.2 == field) with
      | some (key, _) => mkApp2 extra[0]! (mkStrLit key) field
      | none => field

end TorchLean.Op

open TorchLean.Op

/-- `get_order% T` is the function from the values of the inductive type `T` to the binders of
type `Tensor.ReduceOrder` of their constructors (an `optParam` included), each with its binder
name, in binder order: one `casesOn` of `T`, built from the constructors' types. -/
elab "get_order% " t:ident : term => siteGetter t (Lean.mkConst ``TorchLean.Tensor.ReduceOrder)

/-- `set_order% T` is the function that, given a value of the inductive type `T` and
`f : String → Tensor.ReduceOrder → Tensor.ReduceOrder`, replaces each binder `o` of type
`Tensor.ReduceOrder` of its constructor, of binder name `s`, by `f s o`, and keeps the other
fields. -/
elab "set_order% " t:ident : term => siteSetter t (Lean.mkConst ``TorchLean.Tensor.ReduceOrder)

/-- `get_schedule% T` is `get_order% T` for the binders of type `Softmax.Schedule`. -/
elab "get_schedule% " t:ident : term => siteGetter t (Lean.mkConst ``TorchLean.Softmax.Schedule)

/-- `set_schedule% T` is `set_order% T` for the binders of type `Softmax.Schedule`. -/
elab "set_schedule% " t:ident : term => siteSetter t (Lean.mkConst ``TorchLean.Softmax.Schedule)

end

@[expose] public section

namespace TorchLean

open Tensor (ReduceOrder)

variable {ins outs : List Port}

/-- The order sites of the operator with their orders: each binder of type `Tensor.ReduceOrder` of
its constructor, named by the binder, in binder order (`get_order%`). -/
def Op.orders (op : Op ins outs) : List (String × ReduceOrder) := (get_order% Op) ins outs op

/-- The operator with the order `o` at each order site `s` replaced by `f s o`, and every other
attribute kept (`set_order%`). -/
def Op.mapOrders (op : Op ins outs) (f : String → ReduceOrder → ReduceOrder) : Op ins outs :=
  (set_order% Op) ins outs op f

/-- The schedule sites of the operator with their schedules: each binder of type
`Softmax.Schedule` of its constructor, named by the binder, in binder order (`get_schedule%`). -/
def Op.schedules (op : Op ins outs) : List (String × Softmax.Schedule) :=
  (get_schedule% Op) ins outs op

/-- The operator with the schedule `σ` at each schedule site `s` replaced by `f s σ`, and every
other attribute kept (`set_schedule%`). -/
def Op.mapSchedules (op : Op ins outs) (f : String → Softmax.Schedule → Softmax.Schedule) :
    Op ins outs :=
  (set_schedule% Op) ins outs op f

/-- The operator with every order site set to `o`. -/
def Op.setOrder (op : Op ins outs) (o : ReduceOrder) : Op ins outs := op.mapOrders fun _ _ => o

/-- The operator with the order of its reductions, if it has one, set to the left fold: every
order site set to `Tensor.ReduceOrder.leftFold`. -/
def Op.withLeftFold (op : Op ins outs) : Op ins outs := op.setOrder .leftFold

/-- The order of the operator's reductions: `some o` when the operator has an order site and every
order site holds `o`, and `none` at an operator without one or with two sites in two orders. -/
def Op.order? (op : Op ins outs) : Option ReduceOrder :=
  match op.orders with
  | [] => none
  | p :: rest => if rest.all (·.2 == p.2) then some p.2 else none

/-- The orders of an operator with its orders mapped are the mapped orders. -/
@[simp] theorem Op.orders_mapOrders (op : Op ins outs) (f : String → ReduceOrder → ReduceOrder) :
    (op.mapOrders f).orders = op.orders.map fun p => (p.1, f p.1 p.2) := by
  cases op <;> rfl

/-- Mapping the orders twice maps them by the composition. -/
@[simp] theorem Op.mapOrders_mapOrders (op : Op ins outs)
    (f g : String → ReduceOrder → ReduceOrder) :
    (op.mapOrders f).mapOrders g = op.mapOrders fun s o => g s (f s o) := by
  cases op <;> rfl

/-- Setting each order site to the order its name has in the operator's own orders gives the
operator back, whatever the order `d` given for a name it lacks. -/
theorem Op.mapOrders_lookup (op : Op ins outs) (d : String → ReduceOrder → ReduceOrder) :
    op.mapOrders (fun s o => (op.orders.lookup s).getD (d s o)) = op := by
  cases op <;> rfl

/-- An operator without an order site is kept by every map of its orders. -/
theorem Op.mapOrders_of_orders_eq_nil {op : Op ins outs} (h : op.orders = [])
    (f : String → ReduceOrder → ReduceOrder) : op.mapOrders f = op := by
  have keep := Op.mapOrders_lookup op f
  rw [h] at keep
  exact keep

/-- Mapping the orders keeps the constructor, so the wire tag. -/
@[simp] theorem Op.tag_mapOrders (op : Op ins outs) (f : String → ReduceOrder → ReduceOrder) :
    (op.mapOrders f).tag = op.tag := by
  cases op <;> rfl

/-- An operator with its orders mapped is the operator in the left fold. -/
@[simp] theorem Op.withLeftFold_mapOrders (op : Op ins outs)
    (f : String → ReduceOrder → ReduceOrder) : (op.mapOrders f).withLeftFold = op.withLeftFold :=
  Op.mapOrders_mapOrders op f fun _ _ => .leftFold

/-- Two operators agree in the left fold exactly when one is the other with its orders mapped. -/
theorem Op.withLeftFold_eq_iff {op op' : Op ins outs} :
    op'.withLeftFold = op.withLeftFold ↔ ∃ f, op' = op.mapOrders f := by
  constructor
  · intro h
    refine ⟨fun s _ => (op'.orders.lookup s).getD .leftFold, ?_⟩
    have h' := congrArg (Op.mapOrders · fun s _ => (op'.orders.lookup s).getD .leftFold) h
    simp only [Op.withLeftFold, Op.setOrder, Op.mapOrders_mapOrders] at h'
    exact ((Op.mapOrders_lookup op' fun _ _ => .leftFold).symm.trans h')
  · rintro ⟨f, rfl⟩
    exact Op.withLeftFold_mapOrders op f

/-- A check, as a function of one order, that passes in the left fold wherever it passes. -/
private def Op.KeepsLeftFold (check : ReduceOrder → Except String Unit) : Prop :=
  ∀ o, check o = .ok () → check .leftFold = .ok ()

/-- The coverage check of an order site passes in the left fold. -/
private theorem Op.keepsLeftFold_checkOrder (label : String) (n : Nat) :
    Op.KeepsLeftFold fun o => Op.checkOrder label o n :=
  fun _ _ => (Op.checkOrder_eq_ok _ _ _).2 (ReduceOrder.covers_leftFold _)

/-- A check that reads no order, run before one that passes in the left fold wherever it passes,
gives one that does too. -/
private theorem Op.keepsLeftFold_bind (first : Except String Unit)
    {check : ReduceOrder → Except String Unit} (h : Op.KeepsLeftFold check) :
    Op.KeepsLeftFold fun o => first >>= fun _ => check o := by
  intro o ho
  cases first with
  | error e => cases ho
  | ok u => exact h o ho

/-- An operator that passes `Op.checkCovers` passes it in the left fold. -/
theorem Op.checkCovers_withLeftFold {op : Op ins outs} (hc : op.checkCovers = .ok ()) :
    op.withLeftFold.checkCovers = .ok () := by
  cases op with
  -- The operators whose check runs attribute checks before the coverage of their order.
  | reduce _ _ _ _ order | mean _ _ order | pool _ _ _ order | cosineLoss _ _ order
  | convTranspose _ _ _ _ _ _ _ order =>
      exact Op.keepsLeftFold_bind _ (Op.keepsLeftFold_checkOrder _ _) order hc
  | _ => first | rfl | exact hc

/-- Whether the operator's reductions start from an identity of their step, so that an order may
read the start value at any number of leaves: every operator with an order site but those whose
rules replay a sum exactly after range loss or an absorbed nonzero term (`scaledMatmul`,
`softmax`, `maskedSoftmax`, `distillLoss` and the attention operators), and `cummax` and `cummin`,
whose start, the first index, is no identity of `Tensor.ReduceOrder.pick`. -/
def Op.padsStart : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .scaledMatmul .. | _, _, .cummax .. | _, _, .cummin .. | _, _, .softmax ..
  | _, _, .maskedSoftmax .. | _, _, .distillLoss .. | _, _, .scaledDotProductAttention ..
  | _, _, .multiheadAttention .. | _, _, .attentionFromScores .. => false
  | _, _, op => !op.orders.isEmpty

/-- Mapping the orders keeps whether the reductions start from an identity. -/
@[simp] theorem Op.padsStart_mapOrders (op : Op ins outs)
    (f : String → ReduceOrder → ReduceOrder) : (op.mapOrders f).padsStart = op.padsStart := by
  cases op <;> rfl

/-- The attribute check of an operator: `Op.checkCovers`, which also requires every order site to
cover the entries it folds, except where the operator's reductions start from an identity of their
step (`Op.padsStart`). There an order may read the start value at any number of leaves, and over an
associative and commutative step every order computes the left fold
(`Tensor.ReduceOrder.fold_eq_leftFold`), so the operator is checked in the left fold and passes at
every order, the grid of the CUDA sum (`Tensor.ReduceOrder.grid`) among them. A recorder runs it
before reading any input, and decoding a wire record does not. -/
def Op.check (op : Op ins outs) : Except String Unit :=
  if op.padsStart then op.withLeftFold.checkCovers else op.checkCovers

/-- An operator that passes `Op.checkCovers` passes `Op.check`. -/
theorem Op.check_of_checkCovers {op : Op ins outs} (h : op.checkCovers = .ok ()) :
    op.check = .ok () := by
  unfold Op.check
  split
  · exact Op.checkCovers_withLeftFold h
  · exact h

/-- An operator that passes `Op.check` passes `Op.checkCovers` in the left fold. -/
theorem Op.checkCovers_withLeftFold_of_check {op : Op ins outs} (h : op.check = .ok ()) :
    op.withLeftFold.checkCovers = .ok () := by
  unfold Op.check at h
  split at h
  · exact h
  · exact Op.checkCovers_withLeftFold h

/-- An operator that passes `Op.check` passes it in the left fold. -/
theorem Op.check_withLeftFold {op : Op ins outs} (hc : op.check = .ok ()) :
    op.withLeftFold.check = .ok () :=
  Op.check_of_checkCovers (Op.checkCovers_withLeftFold_of_check hc)

/-- The sum over every axis passes the attribute check of `Op.reduce`. -/
theorem Op.check_reduce_sum_finRange (shape : Shape) :
    (Op.reduce (s := shape) .sum (List.finRange shape.rank) false
      (fun h => absurd h (by decide))).check = .ok () := by
  refine Op.check_of_checkCovers ?_
  show ((unless (List.finRange shape.rank).Nodup do throw "reduce requires distinct axes") >>=
      fun _ => Op.checkOrder "reduce" .leftFold
        (Shape.size (shape.selectAxes (List.finRange shape.rank)))) = .ok ()
  simp [Op.checkOrder, List.nodup_finRange]

end TorchLean
