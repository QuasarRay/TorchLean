/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Schedule
public import TorchLean.Tensor.Op.Run

/-!
# Choices at an operator

An operator leaves an implementation some freedom: the order of each reduction, the
schedule of an attention, how far an output may lie from the computed one, how sums accumulate, and
the shortcuts the run takes (the words of `TorchLean.Verify.Run.Shortcut`, which settings of a run
read). `Op.Choice` is one point of that freedom. `Op.Choices`, a set of choices at each operator, is
the form in which settings constrain operators: `Op.allowed` (`TorchLean.Tensor.Op.Semantics`) gives
the outputs an operator may return under it.

`op.withChoice c` is the operator with the orders and schedules of `c` at its sites, and
`op.ownChoice` the choice that gives the operator back (`Op.withChoice_ownChoice`).

The order rules say which orders a choice may take: `Op.OrderRule.pinned` the operator's own,
`covering` also every order that covers its count (`Op.checkCovers`), and `anyStart` every order
the attribute check `Op.check` accepts, which at an operator whose reductions start from an
identity (`Op.padsStart`) is every order. `Op.OrderRule.admits` decides a rule at
an operator and a choice, `Op.OrderRule.choices` is the set it admits, `Op.OrderRule.orderChoices`
the part of it that sets only orders, and `Op.OrderRule.name` and
`Op.OrderRule.ofName?` are the rules' names in JSON documents. The rules are ordered by the
choices they admit, `pinned ≤ covering ≤ anyStart`, and each admits an operator's own choice where
the operator passes its check (`Op.OrderRule.admits_own`).

`Op.invokeAt op c` runs the stages of `Op.invoke` at `op.withChoice c`, with the attribute check in
the left fold, so that the choice's orders need not cover the counts they fold. At a choice where
the operator passes its check it is that invocation (`Op.invokeAt_eq_invoke`), and
`Op.invokeAt_eq_ok_iff` says what a successful run is.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- One way to run an operator: an order at each order site, a schedule at each schedule site, how
far its outputs may lie from the computed ones, and how its sums accumulate. -/
structure Op.Choice where
  /-- The order of each order site the choice sets, by the site's name (`Op.orders`). A site it
  does not name keeps the operator's own order. -/
  orders : List (String × Tensor.ReduceOrder) := []
  /-- The schedule of each schedule site the choice sets, by the site's name (`Op.schedules`). A
  site it does not name keeps the operator's own schedule. -/
  schedules : List (String × Softmax.Schedule) := []
  /-- How many steps of its format each output entry may lie from the one computed at the choice,
  `0` for the computed entry. `Op.invokeAt` returns the computed outputs. -/
  steps : Nat := 0
  /-- The formats the partial sums of a reduction may be kept in, each partial sum in one of them
  (`Tensor.ReduceOrder.accumulate`), and `[]` for the format of the result. `Op.invokeAt` keeps
  them in the format of the result, and `Op.allowedWith` reads the other choices; at the operators
  whose entries are dot products, `Op.dotSpec` keeps all the partial sums of one dot product in one
  of the formats. -/
  accumulate : List FloatFormat := []
  /-- Whether a product and the sum that adds it may be rounded once, as at the pair leaves of a
  `FusedDot.Witness`. `Op.invokeAt` rounds each, and `Op.allowedWith` reads the other choices. -/
  fma : Bool := false
  /-- The shortcuts the run takes at the operator, by the words of
  `TorchLean.Verify.Run.Shortcut` (`tf32`, `reciprocal`, `flush_denormals`, ...), in any order.
  `Op.invokeAt`, `Op.allowed` and `Op.allowedWith` take none; that module says what each allows. -/
  shortcuts : List Lean.Name := []
  deriving DecidableEq, Repr, Inhabited

/-- A set of choices at each operator: the form in which a spec's settings constrain how an
operator may run. -/
structure Op.Choices where
  /-- Whether the set admits the choice at the operator. -/
  admits : ∀ {ins outs : List Port}, Op ins outs → Op.Choice → Prop

/-- A set of choices is read as its predicate `Op.Choices.admits`. -/
instance : CoeFun Op.Choices fun _ => ∀ {ins outs : List Port}, Op ins outs → Op.Choice → Prop :=
  ⟨Op.Choices.admits⟩

/-- Sets of choices ordered by inclusion at every operator: `C ≤ C'` when `C'` admits every choice
that `C` admits. -/
instance : Preorder Op.Choices where
  le C C' := ∀ (ins outs : List Port) (op : Op ins outs) (c : Op.Choice), C op c → C' op c
  le_refl _ := fun _ _ _ _ h => h
  le_trans _ _ _ h h' := fun _ _ op c hc => h' _ _ op c (h _ _ op c hc)

variable {ins outs : List Port}

/-- The operator at the choice `c`: each order site and each schedule site that `c` names set to
the order or schedule `c` gives it, and every other attribute kept. -/
def Op.withChoice (op : Op ins outs) (c : Op.Choice) : Op ins outs :=
  (op.mapOrders fun s o => (c.orders.lookup s).getD o).mapSchedules
    fun s σ => (c.schedules.lookup s).getD σ

/-- The operator's own choice: its orders and schedules at their sites. -/
def Op.ownChoice (op : Op ins outs) : Op.Choice :=
  { orders := op.orders, schedules := op.schedules }

/-- The operator at its own choice is the operator. -/
@[simp] theorem Op.withChoice_ownChoice (op : Op ins outs) : op.withChoice op.ownChoice = op := by
  cases op <;> rfl

/-- The operator at the own choice of the operator with its orders mapped is that operator. -/
theorem Op.withChoice_ownChoice_mapOrders (op : Op ins outs)
    (f : String → Tensor.ReduceOrder → Tensor.ReduceOrder) :
    op.withChoice (op.mapOrders f).ownChoice = op.mapOrders f := by
  cases op <;> rfl

/-- Mapping the orders keeps the schedules. -/
@[simp] theorem Op.schedules_mapOrders (op : Op ins outs)
    (f : String → Tensor.ReduceOrder → Tensor.ReduceOrder) :
    (op.mapOrders f).schedules = op.schedules := by
  cases op <;> rfl

/-- Mapping the schedules keeps the orders. -/
@[simp] theorem Op.orders_mapSchedules (op : Op ins outs)
    (g : String → Softmax.Schedule → Softmax.Schedule) :
    (op.mapSchedules g).orders = op.orders := by
  cases op <;> rfl

/-- The schedules of an operator with its schedules mapped are the mapped schedules. -/
@[simp] theorem Op.schedules_mapSchedules (op : Op ins outs)
    (g : String → Softmax.Schedule → Softmax.Schedule) :
    (op.mapSchedules g).schedules = op.schedules.map fun p => (p.1, g p.1 p.2) := by
  cases op <;> rfl

/-- Mapping the schedules twice maps them by the composition. -/
@[simp] theorem Op.mapSchedules_mapSchedules (op : Op ins outs)
    (g h : String → Softmax.Schedule → Softmax.Schedule) :
    (op.mapSchedules g).mapSchedules h = op.mapSchedules fun s σ => h s (g s σ) := by
  cases op <;> rfl

/-- Setting each schedule site to the schedule its name has in the operator's own schedules gives
the operator back, whatever the schedule `d` given for a name it lacks. -/
theorem Op.mapSchedules_lookup (op : Op ins outs)
    (d : String → Softmax.Schedule → Softmax.Schedule) :
    op.mapSchedules (fun s σ => (op.schedules.lookup s).getD (d s σ)) = op := by
  cases op <;> rfl

/-- For any kind of site whose maps compose and whose own values give the operator back, a map
of the values at the sites that keeps the list of sites keeps the operator. -/
private theorem Op.map_eq_self_of_sites {σ : Type} {sites : Op ins outs → List (String × σ)}
    {map : Op ins outs → (String → σ → σ) → Op ins outs}
    (hmap : ∀ op f g, map (map op f) g = map op fun s v => g s (f s v))
    (hlookup : ∀ op (d : String → σ → σ),
      map op (fun s v => ((sites op).lookup s).getD (d s v)) = op)
    {op : Op ins outs} {f : String → σ → σ} (h : sites (map op f) = sites op) : map op f = op := by
  have keep := hlookup (map op f) fun _ v => v
  rw [h, hmap] at keep
  exact keep.symm.trans (hlookup op f)

/-- A map of the orders that keeps the list of orders keeps the operator. -/
theorem Op.mapOrders_eq_self {op : Op ins outs}
    {f : String → Tensor.ReduceOrder → Tensor.ReduceOrder}
    (h : (op.mapOrders f).orders = op.orders) : op.mapOrders f = op :=
  Op.map_eq_self_of_sites Op.mapOrders_mapOrders Op.mapOrders_lookup h

/-- A map of the schedules that keeps the list of schedules keeps the operator. -/
theorem Op.mapSchedules_eq_self {op : Op ins outs}
    {g : String → Softmax.Schedule → Softmax.Schedule}
    (h : (op.mapSchedules g).schedules = op.schedules) : op.mapSchedules g = op :=
  Op.map_eq_self_of_sites Op.mapSchedules_mapSchedules Op.mapSchedules_lookup h

/-- **The operator at a choice is the operator exactly where it has the operator's orders and
schedules**: a choice changes nothing but its sites. -/
theorem Op.withChoice_eq_self_iff {op : Op ins outs} {c : Op.Choice} :
    op.withChoice c = op ↔
      (op.withChoice c).orders = op.orders ∧ (op.withChoice c).schedules = op.schedules := by
  refine ⟨fun h => by rw [h]; exact ⟨rfl, rfl⟩, fun ⟨ho, hs⟩ => ?_⟩
  unfold Op.withChoice at ho hs ⊢
  rw [Op.orders_mapSchedules] at ho
  rw [Op.mapOrders_eq_self ho] at hs ⊢
  exact Op.mapSchedules_eq_self hs

/-- The operator at the empty choice, which names no site, is the operator. -/
@[simp] theorem Op.withChoice_empty (op : Op ins outs) : op.withChoice {} = op :=
  Op.withChoice_eq_self_iff.2 ⟨by simp [Op.withChoice], by simp [Op.withChoice]⟩

/-- A choice keeps whether the reductions start from an identity. -/
@[simp] theorem Op.padsStart_withChoice (op : Op ins outs) (c : Op.Choice) :
    (op.withChoice c).padsStart = op.padsStart := by
  cases op <;> rfl

/-- The orders a spec lets an implementation run an operator's reductions in. -/
inductive Op.OrderRule where
  /-- The operator's own order at every order site. -/
  | pinned
  /-- Also every order at which the operator passes `Op.checkCovers`, where each order reads every
  entry and the start value once. -/
  | covering
  /-- Every order at which the operator passes `Op.check`: also every order at an operator whose
  reductions start from an identity of their step (`Op.padsStart`), whose tree may read the start
  value at any number of leaves, or at none. -/
  | anyStart
  deriving DecidableEq, Repr, Inhabited

namespace Op.OrderRule

private theorem isOk_eq_true {x : Except String Unit} : x.isOk = true ↔ x = .ok () := by
  cases x <;> simp [Except.isOk, Except.toBool]

/-- Whether the rule admits the choice `c` at `op`: at `pinned`, where `c` keeps every order of
`op` and `op` at `c` passes `Op.check`; at `covering`, also where `op` at `c` passes
`Op.checkCovers`; at `anyStart`, where `op` at `c` passes `Op.check`. -/
def admits (r : Op.OrderRule) (op : Op ins outs) (c : Op.Choice) : Bool :=
  match r with
  | .pinned => (op.withChoice c).orders == op.orders && (op.withChoice c).check.isOk
  | .covering =>
      (op.withChoice c).orders == op.orders && (op.withChoice c).check.isOk ||
        (op.withChoice c).checkCovers.isOk
  | .anyStart => (op.withChoice c).check.isOk

/-- The choices the rule admits at every operator. -/
def choices (r : Op.OrderRule) : Op.Choices := ⟨fun op c => r.admits op c = true⟩

/-- The rules ordered by the choices they admit: `r ≤ r'` when `r'` admits every choice `r` admits,
at every operator. -/
instance : Preorder Op.OrderRule := Preorder.lift choices

/-- `covering` admits every choice `pinned` admits. -/
theorem pinned_le_covering : Op.OrderRule.pinned ≤ .covering := by
  intro _ _ op c h
  simp only [choices, admits, Bool.or_eq_true] at h ⊢
  exact .inl h

/-- A choice that `anyStart` admits is one at which the operator passes `Op.check`. -/
theorem admits_anyStart {op : Op ins outs} {c : Op.Choice} :
    anyStart.admits op c = true ↔ (op.withChoice c).check = .ok () :=
  isOk_eq_true

/-- `covering` admits every choice at which the operator passes `Op.checkCovers`. -/
theorem admits_covering_of_checkCovers {op : Op ins outs} {c : Op.Choice}
    (h : (op.withChoice c).checkCovers = .ok ()) : covering.admits op c = true := by
  simp [admits, h, Except.isOk, Except.toBool]

/-- `anyStart` admits every choice `covering` admits. -/
theorem covering_le_anyStart : Op.OrderRule.covering ≤ .anyStart := by
  intro _ _ op c h
  simp only [choices, admits, Bool.or_eq_true, Bool.and_eq_true] at h ⊢
  rcases h with ⟨-, h⟩ | h
  · exact h
  · exact isOk_eq_true.2 (Op.check_of_checkCovers (isOk_eq_true.1 h))

/-- Every rule admits an operator's own choice where the operator passes `Op.check`. -/
theorem admits_own (r : Op.OrderRule) {op : Op ins outs} (hc : op.check = .ok ()) :
    r.admits op op.ownChoice = true := by
  cases r <;> simp [admits, hc, Except.isOk, Except.toBool]

/-- The choices the rule admits that set only orders: at each the operator is the operator with
its orders mapped (`Op.withLeftFold_eq_iff`), every schedule kept. -/
def orderChoices (r : Op.OrderRule) : Op.Choices :=
  ⟨fun op c => r.admits op c = true ∧ (op.withChoice c).withLeftFold = op.withLeftFold⟩

/-- A rule that admits more choices admits more choices that set only orders. -/
theorem orderChoices_monotone : Monotone orderChoices := fun _ _ h _ _ op c hc =>
  ⟨h _ _ op c hc.1, hc.2⟩

/-- Every rule admits an operator's own choice, which sets only orders, where the operator passes
`Op.check`. -/
theorem orderChoices_own (r : Op.OrderRule) {op : Op ins outs} (hc : op.check = .ok ()) :
    r.orderChoices op op.ownChoice :=
  ⟨r.admits_own hc, by rw [Op.withChoice_ownChoice]⟩

/-- The covering orders that set only orders are among those of `anyStart`. -/
theorem covering_orderChoices_le_anyStart : covering.orderChoices ≤ anyStart.orderChoices :=
  orderChoices_monotone covering_le_anyStart

/-- The rule's name in JSON documents, the name of its constructor: `"pinned"`, `"covering"` or
`"anyStart"`. -/
def name (r : Op.OrderRule) : String := (ctor_name% Op.OrderRule) r

/-- The rule of a name, and `none` at a name of no rule. -/
def ofName? (s : String) : Option Op.OrderRule := [pinned, covering, anyStart].find? (·.name == s)

/-- Every rule is read back from its name. -/
theorem ofName?_name (r : Op.OrderRule) : ofName? r.name = some r := by
  cases r <;> rfl

end Op.OrderRule

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- The operator run at the choice `c` on erased inputs: the stages of `Op.invoke` at
`op.withChoice c`, with the attribute check in the left fold, so that the choice's orders need not
cover the counts they fold. It is neither inlined nor specialized at its callers. -/
@[noinline, nospecialize]
def Op.invokeAt (op : Op ins outs) (c : Op.Choice) (inputs : List (ErasedValue α)) :
    Except String (List (ErasedValue α)) := do
  (op.withChoice c).withLeftFold.check
  let some rule := (op.withChoice c).rule? (α := α) | throw Op.noRule
  let xs ← Port.Values.ofErased ins inputs
  let prepared ← rule.check xs (Port.Flags.all ins)
  pure (Port.Values.toErased outs prepared.value)

/-- At a choice where the operator passes `Op.check`, the run at the choice is the invocation of
the operator at the choice. -/
theorem Op.invokeAt_eq_invoke {op : Op ins outs} {c : Op.Choice}
    (h : (op.withChoice c).check = .ok ()) (inputs : List (ErasedValue α)) :
    op.invokeAt c inputs = (op.withChoice c).invoke (.ok inputs) := by
  simp only [Op.invokeAt, Op.invoke, Op.checkedRule, Op.check_withLeftFold h, h]
  cases (op.withChoice c).rule? (α := α) <;> rfl

/-- A run at a choice succeeds exactly when the operator at the choice passes `Op.check` in the
left fold and has a rule, and the inputs read at its ports and pass the rule's value check. Its
outputs are then the rule's forward values. -/
theorem Op.invokeAt_eq_ok_iff {op : Op ins outs} {c : Op.Choice}
    {inputs outputs : List (ErasedValue α)} :
    op.invokeAt c inputs = .ok outputs ↔ ∃ xs rule,
      (op.withChoice c).withLeftFold.check = .ok () ∧ Port.Values.ofErased ins inputs = .ok xs ∧
      (op.withChoice c).rule? (α := α) = some rule ∧ rule.validate xs = .ok () ∧
      outputs = Port.Values.toErased outs (rule.forward xs) := by
  constructor
  · intro h
    unfold Op.invokeAt at h
    cases hc : (op.withChoice c).withLeftFold.check with
    | error e => rw [hc] at h; cases h
    | ok u =>
      cases u
      cases hs : (op.withChoice c).rule? (α := α) with
      | none => simp [hc, hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
      | some rule =>
        cases hx : Port.Values.ofErased ins inputs with
        | error e => simp [hc, hs, hx, bind, Except.bind] at h
        | ok xs =>
          cases hv : rule.validate xs with
          | error e => simp [hc, hs, hx, hv, Op.Rule.check_eq, bind, Except.bind] at h
          | ok v =>
            cases v
            simp only [hc, hs, hx, hv, Op.Rule.check_eq, bind, Except.bind, pure, Except.pure,
              Except.ok.injEq] at h
            exact ⟨xs, rule, rfl, rfl, rfl, hv, by rw [← h, rule.prepare_value]⟩
  · rintro ⟨xs, rule, hc, hx, hs, hv, rfl⟩
    simp only [Op.invokeAt, hc, hs, hx, hv, Op.Rule.check_eq, bind, Except.bind, pure, Except.pure,
      rule.prepare_value]

end TorchLean
