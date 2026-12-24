/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.List
public import TorchLean.Verify.Floats.IEEE754.Family
public import TorchLean.Verify.Floats.IEEE754.Order
public import TorchLean.Verify.Roundoff.Analysis
public import TorchLean.Verify.Roundoff.Analysis.Rules.Convolution
public import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise
public import TorchLean.Verify.Roundoff.Analysis.Rules.Ordering
public import TorchLean.Verify.Roundoff.Analysis.Rules.Reduction
public import TorchLean.Verify.Floats.Rounded
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Numerics.Reduction.Error
public import FloatLib.Numerics.MixedError.Basic
public meta import TorchLean.Verify.Roundoff.Analysis.Rules
public import FloatLib.Tactic.Roundoff.Extension
public import TorchLean.Tensor.Reduce.Order.Matmul

import TorchLean.Tensor.Reduce.TreeError
import TorchLean.Tensor.Reduce.ZeroStart

/-!
# Reductions in an order for `roundoff`

An operator in an order other than the left fold (`Tensor.ReduceOrder`) computes each output entry
as `order.fold n step start value`, the order's tree over the entries. The program rewrites of
`orderedReads` read an entry of an operator in its order as that fold:
`Tensor.reduce_sum_apply_eq_fold` and its companions for products, maxima and minima,
`Tensor.contract_apply_eq_fold`, `Tensor.matmul_apply_eq_fold` for two matrices,
`Tensor.cumprod_apply_eq_fold`, `Tensor.pool_sum_apply_eq_fold`, `Tensor.pool_avg_apply_eq_fold`,
their adaptive companions `Tensor.adaptivePool_sum_apply_eq_fold` and
`Tensor.adaptivePool_avg_apply_eq_fold`, and `Tensor.matmulCommonBatch_apply_eq_fold` at every
batch (`TorchLean/Tensor/Reduce/Order/Matmul.lean`). A cumulative sum reads
its scan through its definition. A value of a running maximum or minimum in an order is the input
at the index the order selects (`Tensor.cummax_fst_apply`, `Tensor.cummin_fst_apply`, at every
order), so it carries the input's error there and adds none.

These reads hold in every order, the left fold included, so they are program rewrites one priority
below the default rather than registered rules: a registered equality on a coordinate rewrites the
program at the default priority, and at equal priority the rewrite with a variable order would come
first. This module imports the modules that register the left-fold reads of the same operators
(`Tensor.reduce_sum_apply` and its companions, `Tensor.contract_apply`, `Tensor.matmul_apply`,
`Tensor.matmulCommonBatch_apply`, `Tensor.cumprod_apply`, `Tensor.pool_sum_apply`,
`Tensor.pool_avg_apply`, `Tensor.adaptivePool_sum_apply`, `Tensor.adaptivePool_avg_apply`), so that
wherever these reads apply, an entry in the left fold is read as the operator's own loop and an
entry in another order, which those do not match, as its fold.
An entry of a sum is read by the laws of its sum before any program rewrite, and a sum whose laws
do not apply is unfolded, so `orderedReads` also gives the sums of `Tensor.reduce` a law for each
order but the left fold, `Tensor.reduce_sum_apply_eq_fold` at that constructor of `ReduceOrder`:
`Tensor.reduce_sum_pairwise_apply` at `pairwise`, `Tensor.reduce_sum_split_apply` at `split` and
so on. The command `reduce_sum_order_laws` states them from the constructors and
`reduce_sum_order_laws%` lists them for the sum, so an order added to `ReduceOrder` has its law.
Without them, an entry of a sum over the last axis of a matrix in `pairwise`, read at a coordinate
pair, as in the statistics of `Tensor.rmsNorm` and `Tensor.layerNorm`, unfolds to a tree that no
rule reads.

A map that commutes with the step on the values a fold combines commutes with the fold:
`ReduceOrder.map_fold_of_forall` when a property of the entries that the step keeps gives the
commutation, `ReduceOrder.map_fold_of_operands` when a property of the result of the mapped step
passes to its operands. With an associative and commutative mapped step, the image of a fold in an
order that regroups the left fold is the image of the left fold
(`ReduceOrder.map_fold_eq_leftFold`), in particular a fold of `Option.merge` from `none` in every
order (`ReduceOrder.map_fold_merge_eq_leftFold`).

The rules bound a sum in every format of the configured binary family on an IEEE descriptor, with
the depth `d` of the order's tree at `n` entries in place of the `n` steps of the left fold: a
finite fold is within `((1 + u) ^ d - 1) · (|start| + ∑ |value i|)` of the exact left fold of the
entries' values from the start's value, stated absolutely and as a mixed error.

- `abs_pairwise_sum_zero_sub_le`, `mixedError_pairwise_sum_zero`: `pairwise` from the start
  value `0`, at depth `⌈log₂ n⌉`, since the root adds the balanced tree's sum to zero exactly
  (`TorchLean.IEEE754.abs_fold_pairwise_sub_sum_le`). Every entry of a sum, a mean, a contraction,
  a matrix product, a pool or a cumulative sum is such a sum.
- `abs_pairwise_sum_sub_le`, `mixedError_pairwise_sum`: `pairwise` from any start value, at depth
  `⌈log₂ n⌉ + 1` (`TorchLean.IEEE754.abs_fold_pairwise_sub_le`).
- `abs_ordered_sum_zero_sub_le`, `mixedError_ordered_sum_zero`: every order from the start value
  `0`, with no coverage premise, at the depth of the order's tree without its start leaves
  (`ReduceOrder.pruneDepth`), since an addition of a zero rounds nothing
  (`TorchLean.IEEE754.abs_fold_add_sub_sum_le`). That depth is at most `n - 1`, below the left
  fold's `n` steps, and at most `gridPruneDepth` at a grid, so the CUDA sum `cudaTree`, the default
  order of model sums and means, is bounded at least as tightly as the left fold.
- `abs_ordered_sum_sub_le`, `mixedError_ordered_sum`: every order under the premise that it
  covers the `n` entries, `order.isCover n = true` (`ReduceOrder.covers_of_isCover`), at the depth
  of its tree (`TorchLean.IEEE754.abs_fold_add_sub_le`).

The rules are tried in this order, so a sum from zero takes the depth of the balanced tree and
`pairwise` keeps its logarithmic depth. Every rule of this
module states coverage as `order.isCover n = true`, which `rfl` proves at `pairwise` and `blocked w`
at every count and width, so the roundoff discharger closes it there; at a given tree it is decided
when the tree and the count are known, and is otherwise a premise of the bound. The left fold never
reaches the rules: its entries are read as the operators' own loops.

A sum of rounded reals (`Rounded`) in an order is the order's fold of the values with each addition
rounded to the format, and a rounding moves a real `t` by at most `u · |t| + η`, the underflow term
`η` included, since `Rounded` keeps no representability invariant. `abs_fold_round_add_sub_sum_le`
bounds such a fold of reals in every order that covers its `n` entries, and in every order from
zero, by `((1 + u) ^ d - 1) · (|start| + ∑ |value i|) + m · (1 + u) ^ d · η`, `m` the count of
additions of the order's tree (`n` where the order covers the entries), from FloatLib's
`ReductionTree.abs_eval_sub_exact_le_mixedBudget` and
`TorchLean.ReductionTree.mixedBudget_le_depth`, and `abs_rounded_ordered_sum_sub_le` states it for
rounded reals at every format, with its `pairwise` cases tried first: from zero
`abs_rounded_pairwise_sum_zero_sub_le`, at depth `max ⌈log₂ n⌉ 1`, and from any start value
`abs_rounded_pairwise_sum_sub_le`, at depth `⌈log₂ n⌉ + 1`. From two entries on, the root adds the
rounded sum of the balanced tree, a value on the format's grid, to zero, which rounds nothing; a
single entry is rounded once there, since a rounded real need not lie on the grid. From zero, every
order, a grid among them, has `abs_rounded_ordered_sum_zero_sub_le`, at the depth of its whole
tree: an entry off the grid is rounded where a lane adds it to zero.

A maximum or minimum has no start value: in an order it folds `Option.merge` of the step from `none`
over the entries (`Tensor.reduce_max_apply_eq_fold`). The IEEE maximum and minimum of finite values
decode to the real `max` and `min`, which are associative and commutative, and `none` is an identity
of the merged step at every start leaf, so on finite entries a maximum or minimum in any order, a
grid among them, has the real value of the loop from the first entry through the others, the left
fold of `Tensor.reduce` (`ReduceOrder.map_fold_merge_eq_leftFold`; `toReal_ordered_maximum`,
`toReal_ordered_minimum`). The stored values can differ, in the sign of a zero. The rules rewrite
such a fold to that loop, whose analysis applies. A rounded real is never a
NaN, so the maximum and minimum of rounded reals in an order have the value of that loop at every
entry (`val_rounded_ordered_maximum`, `val_rounded_ordered_minimum`), and the largest magnitude
`Tensor.maxAbs` of rounded reals is the left fold of the real `max` of their absolute values
(`val_maxAbs_rounded`, an instance of `obs_maxAbs`). The tie test of an entry against a maximum or
minimum fold of rounded reals, which the backward and jvp of `reduce` and the backward of `scatter`
take, is `<` tests of the entry against the folded entries in their linear order, since an entry
below none of them equals one that is not below it (`isExtremumTie_foldl_maximum_nf` and its minimum
and scatter forms, from `ExtremumOrder.isExtremumTie_foldl_maximum` of `Rules.Reduction`), program
rewrites of `roundedTieReads`. An equality test would reach the index analysis as one of the reals.

The import of a native binary32 sum in an order is the binary32 sum of the imports in that order
when that sum is finite (`toReal_ofFloat32_fold_add`), since a finite configured sum has finite
operands; the sum rules then bound it. A sum from the native zero imports as a sum from the
configured zero (`toReal_ofFloat32_fold_add_zero`), which the rules from zero read.

A product in an order that covers its `n` entries rounds `n` times, as the left fold does, so its
relative error is the left fold's `(1 + u) ^ n - 1` in every order; only the absolute error from
underflow depends on the tree. `productBudget` gives the budget of one rounded product from those
of its operands, and `mixedError_ordered_prod` folds it over the order's tree: a finite product is
the left fold of the values with relative error `(1 + u) ^ n - 1` (`productBudget_relative`,
`ReduceOrder.nodeCount_tree_of_covers`) and the absolute error of that fold, with
`abs_ordered_prod_sub_le` as an absolute bound. It is `mixedError_fold_mul`, which folds the budget
over the tree of every carrier whose products have the mixed error of one rounding wherever a
property of the result, here finiteness, holds; rounded reals have it everywhere, and
`abs_rounded_ordered_prod_sub_le` is their bound. The import of a native binary32 product in an
order is the binary32 product of the imports (`toReal_ofFloat32_fold_mul`).
-/

public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Tensor

namespace ReduceOrder

/-- A map `f` that takes `step` to `step'` on values where `p` holds, a property that `step` keeps,
takes a fold of such values to the fold of their images, and `p` holds of the fold. -/
theorem map_fold_of_forall {β γ : Type*} {p : β → Prop} (order : ReduceOrder) (n : Nat)
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ} (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y)) (start : β)
    (value : Fin n → β) (hstart : p start) (hvalue : ∀ i, p (value i)) :
    p (order.fold n step start value) ∧
      f (order.fold n step start value) = order.fold n step' (f start) fun i => f (value i) := by
  have key : ∀ t : ReductionTree (Option (Fin n)),
      p (t.eval step (·.elim start value)) ∧ f (t.eval step (·.elim start value)) =
        t.eval step' (·.elim (f start) fun i => f (value i)) := by
    intro t
    induction t with
    | leaf o =>
      cases o with
      | none => exact ⟨hstart, rfl⟩
      | some i => exact ⟨hvalue i, rfl⟩
    | node a b ha hb =>
      refine ⟨hp _ _ ha.1 hb.1, ?_⟩
      simp only [ReductionTree.eval]
      rw [hstep _ _ ha.1 hb.1, ha.2, hb.2]
  exact key _

/-- A map `f` that takes `step` to `step'` on values whose images satisfy `p`, where `p` of a result
of `step'` gives `p` of both operands, takes a fold to the fold of the images when `p` holds of
that fold. -/
theorem map_fold_of_operands {β γ : Type*} {p : γ → Prop} (order : ReduceOrder) (n : Nat)
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hstep : ∀ x y, p (f x) → p (f y) → f (step x y) = step' (f x) (f y))
    (hoperands : ∀ x y, p (step' x y) → p x ∧ p y) (start : β) (value : Fin n → β)
    (h : p (order.fold n step' (f start) fun i => f (value i))) :
    f (order.fold n step start value) = order.fold n step' (f start) fun i => f (value i) := by
  have key : ∀ t : ReductionTree (Option (Fin n)),
      p (t.eval step' (·.elim (f start) fun i => f (value i))) →
        f (t.eval step (·.elim start value)) =
          t.eval step' (·.elim (f start) fun i => f (value i)) := by
    intro t
    induction t with
    | leaf o => intro _; cases o <;> rfl
    | node a b ha hb =>
      intro h
      simp only [ReductionTree.eval] at h ⊢
      obtain ⟨hpa, hpb⟩ := hoperands _ _ h
      rw [hstep _ _ (by rw [ha hpa]; exact hpa) (by rw [hb hpb]; exact hpb), ha hpa, hb hpb]
  exact key _ h

/-- Under the premises of `map_fold_of_forall`, with `step'` associative and commutative, the image
of a fold in an order that regroups the left fold of the images (`ReduceOrder.Folds`: it covers its
entries, or the image of the start value is an identity of `step'`) is the image of the left
fold. -/
theorem map_fold_eq_leftFold {β γ : Type*} {p : β → Prop} {order : ReduceOrder} {n : Nat}
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y))
    (hassoc : ∀ x y z, step' (step' x y) z = step' x (step' y z))
    (hcomm : ∀ x y, step' x y = step' y x) (start : β) (value : Fin n → β) (hstart : p start)
    (hvalue : ∀ i, p (value i)) (hfold : order.Folds n step' (f start)) :
    f (order.fold n step start value) =
      f ((List.finRange n).foldl (fun acc i => step acc (value i)) start) := by
  rw [← fold_leftFold, (map_fold_of_forall order n f hp hstep start value hstart hvalue).2,
    (map_fold_of_forall leftFold n f hp hstep start value hstart hvalue).2]
  exact fold_eq_leftFold hfold hassoc hcomm _

/-- Under the premises of `map_fold_eq_leftFold`, the image of the fold of `Option.merge step`
from `none` over `n > 0` entries, in any order, is the image of the loop from entry `0` through the
others in index order: `none`, read at every start leaf, is an identity of the merged step. -/
theorem map_fold_merge_eq_leftFold {β γ : Type*} {p : β → Prop} {order : ReduceOrder} {n : Nat}
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y))
    (hassoc : ∀ x y z, step' (step' x y) z = step' x (step' y z))
    (hcomm : ∀ x y, step' x y = step' y x) (hn : 0 < n) (value : Fin n → β)
    (hvalue : ∀ i, p (value i)) :
    f ((order.fold n (Option.merge step) none fun i => some (value i)).getD (value ⟨0, hn⟩)) =
      f ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) => step acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) := by
  have : Std.Associative step' := ⟨hassoc⟩
  have : Std.Commutative step' := ⟨hcomm⟩
  have h := map_fold_eq_leftFold (p := fun o => ∀ v ∈ o, p v) (order := order) (Option.map f)
    (step := Option.merge step) (step' := Option.merge step')
    (fun x y hx hy => by
      cases x with
      | none => simpa using hy
      | some a =>
        cases y with
        | none => simpa using hx
        | some b => simpa using hp a b (hx a rfl) (hy b rfl))
    (fun x y hx hy => by
      cases x <;> cases y
      · rfl
      · rfl
      · rfl
      · exact congrArg some (hstep _ _ (hx _ rfl) (hy _ rfl)))
    (Std.Associative.assoc (op := Option.merge step'))
    (Std.Commutative.comm (op := Option.merge step')) none (fun i => some (value i)) (by simp)
    (fun i v hv => by
      rw [Option.mem_def, Option.some_inj] at hv
      exact hv ▸ hvalue i) (.inr fun x => by cases x <;> rfl)
  rw [← fold_leftFold, fold_leftFold_merge hn, Option.map_some] at h
  obtain ⟨a, ha, hfa⟩ := Option.map_eq_some_iff.1 h
  rw [ha, Option.getD_some, hfa]

end ReduceOrder

end TorchLean.Tensor

meta section

namespace TorchLean.Roundoff

open Lean Meta

/-- The constructors of `Tensor.ReduceOrder` other than `leftFold`, the orders whose sums of
`Tensor.reduce` `orderedReads` reads by a law. -/
private def foldOrders : MetaM (List Name) :=
  return (← getConstInfoInduct ``Tensor.ReduceOrder).ctors.filter
    (· != ``Tensor.ReduceOrder.leftFold)

/-- The law that reads a sum of `Tensor.reduce` in the order of the constructor `order`:
`Tensor.reduce_sum_pairwise_apply` for `pairwise`. -/
private def foldOrderLaw (order : Name) : Name :=
  (``Tensor.reduce_sum_apply_eq_fold).getPrefix ++
    .mkSimple s!"reduce_sum_{order.getString!}_apply"

/-- State and prove `foldOrderLaw order`, `Tensor.reduce_sum_apply_eq_fold` at the constructor
`order` of `Tensor.ReduceOrder`, whose fields it takes in the place of the order, declared at the
syntax being elaborated. -/
private def addFoldOrderLaw (order : Name) : MetaM Unit := do
  let info ← getConstInfo ``Tensor.reduce_sum_apply_eq_fold
  let law := foldOrderLaw order
  let (statement, proof, fields) ← forallTelescope info.type fun xs _ => do
    let some i ← xs.findIdxM? fun x => return (← inferType x).isConstOf ``Tensor.ReduceOrder
      | throwError "`Tensor.reduce_sum_apply_eq_fold` takes no order"
    forallTelescope (← getConstInfoCtor order).type fun fields _ => do
      let proof := mkAppN (.const info.name (info.levelParams.map mkLevelParam))
        (xs.set! i (mkAppN (.const order []) fields))
      let binders := xs.extract 0 i ++ fields ++ xs.extract (i + 1)
      return (← mkForallFVars binders (← inferType proof), ← mkLambdaFVars binders proof,
        ← fields.mapM fun field => field.fvarId!.getUserName)
  addDecl <| .thmDecl ⟨⟨law, info.levelParams, statement⟩, proof, [law]⟩
  let applied := " ".intercalate (order.getString! :: fields.toList.map toString)
  addDocStringCore law s!"`reduce_sum_apply_eq_fold` in `{applied}`."
  Elab.addDeclarationRangesFromSyntax law (← getRef)

end TorchLean.Roundoff

end

open Lean Elab Command in
/-- `reduce_sum_order_laws` states the law `foldOrderLaw` of each order but the left fold. -/
local elab "reduce_sum_order_laws" : command => liftTermElabM do
  for order in ← TorchLean.Roundoff.foldOrders do TorchLean.Roundoff.addFoldOrderLaw order

open Lean Elab Term in
/-- `reduce_sum_order_laws%` is the laws that `reduce_sum_order_laws` states, in the order of the
constructors, each read from its left side to its right. -/
local elab "reduce_sum_order_laws%" : term =>
  return toExpr ((← TorchLean.Roundoff.foldOrders).toArray.map fun order =>
    (TorchLean.Roundoff.foldOrderLaw order, false))

reduce_sum_order_laws

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toReal isFinite ofFloat32)
open Tensor (ReduceOrder)

/-- A sum in an order that covers its `n` terms, or in any order from zero, with each addition
rounded by `fl` of mixed error `u * |t| + η`, is within
`((1 + u) ^ d - 1) * (|start| + ∑ |value i|) + m * (1 + u) ^ d * η` of the exact sum, `d` the depth
and `m` the count of nodes of the order's tree (`n` where it covers the terms,
`ReduceOrder.nodeCount_tree_of_covers`). -/
theorem abs_fold_round_add_sub_sum_le {fl : ℝ → ℝ} {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfl : ∀ t, |fl t - t| ≤ u * |t| + η) {order : ReduceOrder} {n : ℕ} (start : ℝ)
    (hcov : order.Covers n ∨ start = 0) (value : Fin n → ℝ) :
    |order.fold n (fun s t => fl (s + t)) start value - (start + ∑ i, value i)| ≤
      ((1 + u) ^ (order.tree n).depth - 1) * (|start| + ∑ i, |value i|) +
        (order.tree n).nodeCount * (1 + u) ^ (order.tree n).depth * η := by
  have hsum : ∀ g : ℝ → ℝ, g 0 = 0 →
      ((order.tree n).eval (· + ·) fun o => g (o.elim start value)) =
        g start + ∑ i, g (value i) := fun g hg => by
    rcases hcov with h | rfl
    · exact ReduceOrder.eval_add_tree_eq_add_sum h fun o => g (o.elim start value)
    · rw [ReduceOrder.eval_add_tree_eq_sum order n _ (by simp [hg]), hg, zero_add]
      rfl
  have hlocal := (order.tree n).abs_eval_sub_exact_le_mixedBudget (fun s t => fl (s + t))
    (·.elim start value) id u η hu (ReductionTree.AllNodes.of_forall _ _ _ fun x y => by
      have := mul_le_mul_of_nonneg_left (abs_add_le x y) hu
      simp only [id]
      linarith [hfl (x + y)])
  have hbudget :=
    TorchLean.ReductionTree.mixedBudget_le_depth (fun o => o.elim start value) hu hη (order.tree n)
  rw [ReductionTree.sumAbs, hsum (fun v => |v|) abs_zero] at hbudget
  rw [show (order.tree n).eval (· + ·) (id ∘ (·.elim start value)) = start + ∑ i, value i from
    hsum id rfl] at hlocal
  exact hlocal.trans hbudget

section Sums

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
  [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A finite sum in an order that covers its `n` entries is within `((1 + u) ^ d - 1)` times the
absolute sum of the left fold of the values, `d` the depth of the order's tree. -/
theorem abs_ordered_sum_sub_le {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (order.fold n (· + ·) start value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
  exact IEEE754.abs_fold_add_sub_le (ReduceOrder.covers_of_isCover hcov) start value hresult
    hformat

/-- A finite sum of `n` entries from zero in any order is within `((1 + u) ^ d - 1)` times the
absolute sum of the left fold of the values, `d` the depth of the order's tree without its start
leaves (`ReduceOrder.pruneDepth`, at most `n - 1`): an addition of a zero rounds nothing
(`IEEE754.abs_fold_add_sub_sum_le`), so the order need not cover its entries. -/
theorem abs_ordered_sum_zero_sub_le (order : ReduceOrder) (n : Nat) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) 0 value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (order.fold n (· + ·) 0 value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal (0 : Value))| ≤
      ((1 + Model.unitRoundoffAt format) ^ order.pruneDepth n - 1) *
        (|toReal (0 : Value)| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum, ExecFloat.Binary.toReal_zero, abs_zero,
    zero_add, zero_add]
  exact IEEE754.abs_fold_add_sub_sum_le order n ExecFloat.Binary.toReal_zero value hresult hformat

/-- A finite pairwise sum of `n` entries from zero is within `((1 + u) ^ ⌈log₂ n⌉ - 1)` times the
absolute sum of the left fold of the values: the root adds the balanced tree's sum to zero, which
rounds nothing (`IEEE754.abs_fold_pairwise_sub_sum_le`). -/
theorem abs_pairwise_sum_zero_sub_le (n : Nat) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) 0 value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (ReduceOrder.pairwise.fold n (· + ·) 0 value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal (0 : Value))| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 n - 1) *
        (|toReal (0 : Value)| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum, ExecFloat.Binary.toReal_zero, abs_zero,
    zero_add, zero_add]
  exact IEEE754.abs_fold_pairwise_sub_sum_le n value hresult hformat

/-- A finite pairwise sum of `n` entries is within `((1 + u) ^ (⌈log₂ n⌉ + 1) - 1)` times the
absolute sum of the left fold of the values. -/
theorem abs_pairwise_sum_sub_le (n : Nat) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (ReduceOrder.pairwise.fold n (· + ·) start value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (Nat.clog 2 n + 1) - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
  exact IEEE754.abs_fold_pairwise_sub_le n start value hresult hformat

/-- `abs_ordered_sum_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_ordered_sum {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (order.fold n (· + ·) start value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)) 0
      (((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_ordered_sum_sub_le hcov start value hresult hformat)

/-- `abs_ordered_sum_zero_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_ordered_sum_zero (order : ReduceOrder) (n : Nat) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) 0 value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (order.fold n (· + ·) 0 value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal (0 : Value))) 0
      (((1 + Model.unitRoundoffAt format) ^ order.pruneDepth n - 1) *
        (|toReal (0 : Value)| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_ordered_sum_zero_sub_le order n value hresult hformat)

/-- `abs_pairwise_sum_zero_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_pairwise_sum_zero (n : Nat) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) 0 value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (ReduceOrder.pairwise.fold n (· + ·) 0 value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal (0 : Value))) 0
      (((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 n - 1) *
        (|toReal (0 : Value)| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_pairwise_sum_zero_sub_le n value hresult hformat)

/-- `abs_pairwise_sum_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_pairwise_sum (n : Nat) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (ReduceOrder.pairwise.fold n (· + ·) start value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)) 0
      (((1 + Model.unitRoundoffAt format) ^ (Nat.clog 2 n + 1) - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_pairwise_sum_sub_le n start value hresult hformat)

attribute [roundoff_rule] abs_pairwise_sum_zero_sub_le abs_pairwise_sum_sub_le
  abs_ordered_sum_zero_sub_le abs_ordered_sum_sub_le mixedError_pairwise_sum_zero
  mixedError_pairwise_sum mixedError_ordered_sum_zero mixedError_ordered_sum

end Sums

/-- The budget of a rounded product from those of its operands `x` and `y`, each the absolute
value of an exact operand, a relative error and an absolute error: the mixed error of the exact
product (`MixedError.mul`) after one rounding of relative error `u` and absolute error `η`
(`MixedError.trans`). -/
def productBudget (u η : ℝ) (x y : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (x.1 * y.1, (1 + u) * (x.2.1 + y.2.1 + x.2.1 * y.2.1) + u,
    (1 + u) * ((1 + y.2.1) * x.2.2 * y.1 + (1 + x.2.1) * y.2.2 * x.1 + x.2.2 * y.2.2) + η)

/-- Over a tree whose leaves have no relative error, the relative error of `productBudget` is
`(1 + u) ^ k - 1`, `k` the tree's nodes. -/
theorem productBudget_relative (u η : ℝ) {ι : Type} (t : ReductionTree ι)
    (leaf : ι → ℝ × ℝ × ℝ) (hleaf : ∀ i, (leaf i).2.1 = 0) :
    (t.eval (productBudget u η) leaf).2.1 = (1 + u) ^ t.nodeCount - 1 := by
  induction t with
  | leaf i => simp [ReductionTree.eval, ReductionTree.nodeCount, hleaf]
  | node a b ha hb =>
    simp only [ReductionTree.eval, ReductionTree.nodeCount, productBudget, ha, hb]
    ring

/-- Over a tree whose steps each keep a property `ok` of their result for their operands and have
the mixed error of one rounding, `u` and `η`, at the real product of their operands' observations,
a tree whose value has `ok` has the mixed error that `productBudget` accumulates over it from leaves
with no error, at the real product over its leaves, whose magnitude is the budget's first part. -/
theorem mixedError_eval_mul {β ι : Type*} [Mul β] (obs : β → ℝ) (ok : β → Prop) {u η : ℝ}
    (hstep : ∀ x y : β, ok (x * y) → ok x ∧ ok y ∧ MixedError (obs (x * y)) (obs x * obs y) u η)
    (t : ReductionTree ι) (leaf : ι → β) (h : ok (t.eval (· * ·) leaf)) :
    (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).1 =
        |t.eval (· * ·) fun i => obs (leaf i)| ∧
      MixedError (obs (t.eval (· * ·) leaf)) (t.eval (· * ·) fun i => obs (leaf i))
        (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).2.1
        (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).2.2 := by
  induction t with
  | leaf i => exact ⟨rfl, .refl _⟩
  | node a b ha hb =>
    simp only [ReductionTree.eval] at h ⊢
    obtain ⟨hfa, hfb, hround⟩ := hstep _ _ h
    obtain ⟨hma, hea⟩ := ha hfa
    obtain ⟨hmb, heb⟩ := hb hfb
    refine ⟨by rw [productBudget, hma, hmb, abs_mul], ?_⟩
    have step := hround.trans (hea.mul heb)
    rw [← hma, ← hmb] at step
    exact step

/-- `mixedError_eval_mul` over the tree of an order that covers its `n` entries: the observation
of a product with `ok` is the left fold of the observed values with the left fold's relative error
`(1 + u) ^ n - 1` and the absolute error that `productBudget` accumulates over the order's tree. -/
theorem mixedError_fold_mul {β : Type*} [Mul β] (obs : β → ℝ) (ok : β → Prop) {u η : ℝ}
    (hstep : ∀ x y : β, ok (x * y) → ok x ∧ ok y ∧ MixedError (obs (x * y)) (obs x * obs y) u η)
    {order : ReduceOrder} {n : Nat} (hcov : order.Covers n) (start : β) (value : Fin n → β)
    (h : ok (order.fold n (· * ·) start value)) :
    MixedError (obs (order.fold n (· * ·) start value))
      ((List.finRange n).foldl (fun product i => product * obs (value i)) (obs start))
      ((1 + u) ^ n - 1)
      (order.fold n (productBudget u η) (|obs start|, 0, 0)
        fun i => (|obs (value i)|, 0, 0)).2.2 := by
  have hleaf : (fun o : Option (Fin n) => (|obs (o.elim start value)|, (0 : ℝ), (0 : ℝ))) =
      (·.elim (|obs start|, 0, 0) fun i => (|obs (value i)|, 0, 0)) :=
    funext fun o => by cases o <;> rfl
  have hrel := productBudget_relative u η (order.tree n)
    (·.elim (|obs start|, 0, 0) fun i => (|obs (value i)|, 0, 0)) fun o => by cases o <;> rfl
  rw [ReduceOrder.nodeCount_tree_of_covers hcov] at hrel
  have herr := (mixedError_eval_mul obs ok hstep (order.tree n) (·.elim start value) h).2
  have hobs : (fun o : Option (Fin n) => obs (o.elim start value)) =
      (·.elim (obs start) fun i => obs (value i)) :=
    funext fun o => by cases o <;> rfl
  rw [hleaf, hobs, hrel] at herr
  have hfold := ReduceOrder.fold_eq_leftFold (step := fun x y : ℝ => x * y) (start := obs start)
    (.inl hcov) mul_assoc mul_comm fun i => obs (value i)
  rw [ReduceOrder.fold_leftFold] at hfold
  rw [← hfold]
  exact herr

section Products

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
  [cap : ExecFloat.Mul (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.mul]

local notation "Value" => ExecFloat (Configured.Family format code plan)

local notation "Budget" =>
  productBudget (Model.unitRoundoffAt format) (Model.underflowErrorAt format)

/-- A finite product in an order that covers its `n` entries is the left fold of the values with
the left fold's relative error `(1 + u) ^ n - 1` and the absolute error that `productBudget`
accumulates over the order's tree. -/
theorem mixedError_ordered_prod {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· * ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (order.fold n (· * ·) start value))
      ((List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start))
      ((1 + Model.unitRoundoffAt format) ^ n - 1)
      (order.fold n Budget (|toReal start|, 0, 0) fun i => (|toReal (value i)|, 0, 0)).2.2 :=
  mixedError_fold_mul toReal (fun v => isFinite v = true)
    (fun _ _ h => ⟨(ExecFloat.Binary.isFinite_of_isFinite_mul h hformat).1,
      (ExecFloat.Binary.isFinite_of_isFinite_mul h hformat).2,
      ExecFloat.Binary.mul_rounding h hformat⟩) (ReduceOrder.covers_of_isCover hcov) start value
    hresult

/-- `mixedError_ordered_prod` as an absolute error. -/
theorem abs_ordered_prod_sub_le {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· * ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (order.fold n (· * ·) start value) -
        (List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) *
          |(List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start)| +
        (order.fold n Budget (|toReal start|, 0, 0) fun i => (|toReal (value i)|, 0, 0)).2.2 :=
  (mixedError_ordered_prod hcov start value hresult hformat).bound

attribute [roundoff_rule] abs_ordered_prod_sub_le mixedError_ordered_prod

end Products

section Extrema

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- On finite entries the IEEE maximum of `n > 0` entries in any order, folded from no start
value, has the real value of the loop from the first entry through the others. -/
theorem toReal_ordered_maximum {order : ReduceOrder} {n : Nat} (hn : 0 < n)
    (value : Fin n → Value) (hvalue : ∀ i, isFinite (value i) = true) :
    toReal ((order.fold n (Option.merge Context.maximum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)) =
      toReal ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.maximum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun v : Value => isFinite v = true)
    (step := Context.maximum) (step' := max) toReal
    (fun _ _ => isFinite_maximum) (fun _ _ => toReal_maximum) max_assoc max_comm hn value hvalue

/-- On finite entries the IEEE minimum of `n > 0` entries in any order, folded from no start
value, has the real value of the loop from the first entry through the others. -/
theorem toReal_ordered_minimum {order : ReduceOrder} {n : Nat} (hn : 0 < n)
    (value : Fin n → Value) (hvalue : ∀ i, isFinite (value i) = true) :
    toReal ((order.fold n (Option.merge Context.minimum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)) =
      toReal ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.minimum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun v : Value => isFinite v = true)
    (step := Context.minimum) (step' := min) toReal
    (fun _ _ => isFinite_minimum) (fun _ _ => toReal_minimum) min_assoc min_comm hn value hvalue

attribute [roundoff_rule] toReal_ordered_maximum toReal_ordered_minimum

end Extrema

/-- The import of a native binary32 sum in an order is the binary32 sum of the imports in that
order, when that sum is finite. -/
theorem toReal_ofFloat32_fold_add (order : ReduceOrder) (n : Nat) (start : Float32)
    (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· + ·) (ofFloat32 start : Binary32)
      fun i => ofFloat32 (value i)) = true) :
    toReal (ofFloat32 (order.fold n (· + ·) start value) : Binary32) =
      toReal (order.fold n (· + ·) (ofFloat32 start : Binary32) fun i => ofFloat32 (value i)) :=
  congrArg toReal (ReduceOrder.map_fold_of_operands order n (p := fun v => isFinite v = true)
    (fun x : Float32 => (ofFloat32 x : Binary32))
    (fun x y hx hy => ExecFloat.Binary.ofFloat32_add_of_isFinite x y
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
      ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy))
    (fun _ _ h => ExecFloat.Binary.isFinite_of_isFinite_add h) start value hresult)

/-- The import of a native binary32 sum in an order from zero is the binary32 sum of the imports
in that order from zero, when that sum is finite: the native zero imports as the configured one. -/
theorem toReal_ofFloat32_fold_add_zero (order : ReduceOrder) (n : Nat) (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· + ·) (0 : Binary32) fun i => ofFloat32 (value i)) = true) :
    toReal (ofFloat32 (order.fold n (· + ·) 0 value) : Binary32) =
      toReal (order.fold n (· + ·) (0 : Binary32) fun i => ofFloat32 (value i)) :=
  toReal_ofFloat32_fold_add order n 0 value hresult

attribute [roundoff_rule] toReal_ofFloat32_fold_add_zero toReal_ofFloat32_fold_add

/-- The import of a native binary32 product in an order is the binary32 product of the imports
in that order, when that product is finite. -/
@[roundoff_rule]
theorem toReal_ofFloat32_fold_mul (order : ReduceOrder) (n : Nat) (start : Float32)
    (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· * ·) (ofFloat32 start : Binary32)
      fun i => ofFloat32 (value i)) = true) :
    toReal (ofFloat32 (order.fold n (· * ·) start value) : Binary32) =
      toReal (order.fold n (· * ·) (ofFloat32 start : Binary32) fun i => ofFloat32 (value i)) :=
  congrArg toReal (ReduceOrder.map_fold_of_operands order n (p := fun v => isFinite v = true)
    (fun x : Float32 => (ofFloat32 x : Binary32))
    (fun x y hx hy => ExecFloat.Binary.ofFloat32_mul_of_isFinite x y
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
      ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy))
    (fun _ _ h => ExecFloat.Binary.isFinite_of_isFinite_mul h) start value hresult)

section RoundedReals

open FloatLib.Floats.Formats.Flocq (NF)

variable {format : FloatFormat}

local notation "Budget" =>
  productBudget (Model.unitRoundoffAt format) (Model.underflowErrorAt format)

/-- A sum of rounded reals in an order that covers its `n` entries is within
`((1 + u) ^ d - 1) · (|start| + ∑ |value i|) + n · (1 + u) ^ d · η` of the left fold of the
values, `d` the depth of the order's tree: its value is the order's fold of the values with each
addition rounded to the format (`abs_fold_round_add_sub_sum_le`), whose tree has `n` nodes
(`ReduceOrder.nodeCount_tree_of_covers`). -/
theorem abs_rounded_ordered_sum_sub_le {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (start : Rounded format) (value : Fin n → Rounded format) :
    |(order.fold n (· + ·) start value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
          (|start.val| + ∑ i, |(value i).val|) +
        n * (1 + Model.unitRoundoffAt format) ^ (order.tree n).depth *
          Model.underflowErrorAt format := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum,
    (ReduceOrder.map_fold_of_forall (p := fun _ => True) order n NF.val (step := (· + ·))
      (step' := fun s t => Model.roundAt format (s + t)) (fun _ _ _ _ => trivial)
      (fun x y _ _ => Rounded.val_add x y) start value trivial fun _ => trivial).2]
  have h := abs_fold_round_add_sub_sum_le (Model.unitRoundoffAt_pos format).le
    (Model.underflowErrorAt_pos format).le (Model.abs_roundAt_sub_le_unitRoundoffAt format)
    start.val (.inl (ReduceOrder.covers_of_isCover hcov)) (fun i => (value i).val)
  rwa [ReduceOrder.nodeCount_tree_of_covers (ReduceOrder.covers_of_isCover hcov)] at h

/-- A sum of rounded reals from zero in any order is within
`((1 + u) ^ d - 1) · ∑ |value i| + m · (1 + u) ^ d · η` of the left fold of the values, `d` the
depth and `m` the count of additions of the order's tree, start leaves included: a rounded real need
not lie on the format's grid, so an addition of a zero may round it
(`abs_fold_round_add_sub_sum_le`). -/
theorem abs_rounded_ordered_sum_zero_sub_le (order : ReduceOrder) (n : Nat)
    (value : Fin n → Rounded format) :
    |(order.fold n (· + ·) 0 value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) (0 : Rounded format).val| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
          (|(0 : Rounded format).val| + ∑ i, |(value i).val|) +
        (order.tree n).nodeCount * (1 + Model.unitRoundoffAt format) ^ (order.tree n).depth *
          Model.underflowErrorAt format := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum,
    (ReduceOrder.map_fold_of_forall (p := fun _ => True) order n NF.val (step := (· + ·))
      (step' := fun s t => Model.roundAt format (s + t)) (fun _ _ _ _ => trivial)
      (fun x y _ _ => Rounded.val_add x y) 0 value trivial fun _ => trivial).2]
  exact abs_fold_round_add_sub_sum_le (Model.unitRoundoffAt_pos format).le
    (Model.underflowErrorAt_pos format).le (Model.abs_roundAt_sub_le_unitRoundoffAt format)
    (0 : Rounded format).val (.inr (Rounded.val_zero format)) _

/-- `abs_rounded_ordered_sum_sub_le` in `pairwise` from the start value `0`, at depth
`max ⌈log₂ n⌉ 1`: from two entries on, the root adds the rounded sum of the balanced tree, a value
on the format's grid, to zero, which rounds nothing, and a single entry is rounded once there,
since a rounded real need not lie on the grid. -/
theorem abs_rounded_pairwise_sum_zero_sub_le (n : Nat) (value : Fin n → Rounded format) :
    |(ReduceOrder.pairwise.fold n (· + ·) 0 value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) (0 : Rounded format).val| ≤
      ((1 + Model.unitRoundoffAt format) ^ max (Nat.clog 2 n) 1 - 1) *
          (|(0 : Rounded format).val| + ∑ i, |(value i).val|) +
        n * (1 + Model.unitRoundoffAt format) ^ max (Nat.clog 2 n) 1 *
          Model.underflowErrorAt format := by
  have hu : 0 ≤ Model.unitRoundoffAt format := (Model.unitRoundoffAt_pos format).le
  have hη : 0 ≤ Model.underflowErrorAt format := (Model.underflowErrorAt_pos format).le
  have hbase : 1 ≤ 1 + Model.unitRoundoffAt format := le_add_of_nonneg_right hu
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum,
    (ReduceOrder.map_fold_of_forall (p := fun _ => True) ReduceOrder.pairwise n NF.val
      (step := (· + ·)) (step' := fun s t => Model.roundAt format (s + t))
      (fun _ _ _ _ => trivial) (fun x y _ _ => Rounded.val_add x y) 0 value trivial
      fun _ => trivial).2, Rounded.val_zero, abs_zero, zero_add, zero_add]
  cases n with
  | zero =>
    have h0 : ReduceOrder.pairwise.fold 0 (fun s t => Model.roundAt format (s + t)) (0 : ℝ)
        (fun i => (value i).val) = 0 := rfl
    rw [h0]
    simp only [Finset.univ_eq_empty, Finset.sum_empty, sub_zero, abs_zero, mul_zero,
      CharP.cast_eq_zero, zero_mul, add_zero, le_refl]
  | succ m =>
    let leaf : Option (Fin (m + 1)) → ℝ := fun o => o.elim 0 fun i => (value i).val
    let fl : ℝ → ℝ → ℝ := fun s t => Model.roundAt format (s + t)
    let balanced := ReduceOrder.span (ReduceOrder.position (m + 1)) 0 m
    have hfold : ReduceOrder.pairwise.fold (m + 1) fl 0 (fun i => (value i).val) =
        fl 0 (balanced.eval fl leaf) := rfl
    have hleaves : balanced.leaves = (List.finRange (m + 1)).map some := by
      rw [ReduceOrder.leaves_span, ← List.range_eq_range', ReduceOrder.map_position_range]
    have hexact : balanced.eval (· + ·) (id ∘ leaf) = ∑ i, (value i).val := by
      rw [ReductionTree.eval_add_eq_sum, hleaves, List.map_map, Fin.sum_univ_def]
      rfl
    have habs : balanced.sumAbs (id ∘ leaf) = ∑ i, |(value i).val| := by
      rw [ReductionTree.sumAbs, ReductionTree.eval_add_eq_sum, hleaves, List.map_map,
        Fin.sum_univ_def]
      rfl
    have hdepth : balanced.depth ≤ max (Nat.clog 2 (m + 1)) 1 :=
      (ReduceOrder.depth_span_le _ 0 m _ (Nat.le_pow_clog Nat.one_lt_two _)).trans
        (le_max_left _ _)
    have hnodes : (balanced.nodeCount : ℝ) ≤ (m + 1 : ℕ) := by
      have h := ReductionTree.length_leaves balanced
      rw [hleaves, List.length_map, List.length_finRange] at h
      exact_mod_cast (show balanced.nodeCount ≤ m + 1 by omega)
    have hlocal := balanced.abs_eval_sub_exact_le_mixedBudget fl leaf id
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) hu
      (ReductionTree.AllNodes.of_forall _ _ _ fun x y => by
        have := mul_le_mul_of_nonneg_left (abs_add_le x y) hu
        simp only [id, fl]
        linarith [Model.abs_roundAt_sub_le_unitRoundoffAt format (x + y)])
    have hbudget := TorchLean.ReductionTree.mixedBudget_le_depth (id ∘ leaf) hu hη balanced
    rw [habs] at hbudget
    rw [hexact] at hlocal
    have hd := pow_le_pow_right₀ hbase hdepth
    have hgrow : ((1 + Model.unitRoundoffAt format) ^ balanced.depth - 1) *
          ∑ i, |(value i).val| + balanced.nodeCount *
            (1 + Model.unitRoundoffAt format) ^ balanced.depth * Model.underflowErrorAt format ≤
        ((1 + Model.unitRoundoffAt format) ^ max (Nat.clog 2 (m + 1)) 1 - 1) *
          ∑ i, |(value i).val| + ((m + 1 : ℕ) : ℝ) *
            (1 + Model.unitRoundoffAt format) ^ max (Nat.clog 2 (m + 1)) 1 *
            Model.underflowErrorAt format := by
      refine add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hd 1)
        (Finset.sum_nonneg fun i _ => abs_nonneg _)) ?_
      refine mul_le_mul_of_nonneg_right (mul_le_mul hnodes hd (by positivity) (by positivity)) hη
    rw [hfold]
    cases m with
    | zero =>
      -- One entry: the root rounds it once.
      have hb : balanced.eval fl leaf = (value 0).val := by
        simp [balanced, ReduceOrder.span, ReductionTree.eval, leaf, ReduceOrder.position]
      rw [hb]
      simp only [fl, zero_add, Fin.sum_univ_one, Nat.reduceAdd, Nat.clog_one_right, zero_le_one,
        max_eq_right, pow_one, add_sub_cancel_left, Nat.cast_one, one_mul]
      have h1 := Model.abs_roundAt_sub_le_unitRoundoffAt format (value 0).val
      nlinarith [abs_nonneg (value 0).val]
    | succ k =>
      -- From two entries on the balanced tree ends in a rounding, which the root keeps.
      have hnode : ∃ a b, balanced = .node a b := by
        simp only [balanced, ReduceOrder.span]
        exact ⟨_, _, rfl⟩
      obtain ⟨a, b, hab⟩ := hnode
      have hgrid : fl 0 (balanced.eval fl leaf) = balanced.eval fl leaf := by
        simp only [fl, zero_add]
        rw [hab, ReductionTree.eval]
        exact Model.roundAt_of_genericFormat format (Model.genericFormat_roundAt format _)
      rw [hgrid]
      exact hlocal.trans (hbudget.trans hgrow)

/-- `abs_rounded_ordered_sum_sub_le` in `pairwise`, at depth `⌈log₂ n⌉ + 1`. -/
theorem abs_rounded_pairwise_sum_sub_le (n : Nat) (start : Rounded format)
    (value : Fin n → Rounded format) :
    |(ReduceOrder.pairwise.fold n (· + ·) start value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ (Nat.clog 2 n + 1) - 1) *
          (|start.val| + ∑ i, |(value i).val|) +
        n * (1 + Model.unitRoundoffAt format) ^ (Nat.clog 2 n + 1) *
          Model.underflowErrorAt format := by
  have hd := pow_le_pow_right₀ (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le)
    (ReduceOrder.depth_pairwise_le n)
  refine (abs_rounded_ordered_sum_sub_le (order := .pairwise) rfl start value).trans
    (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hd 1) (by positivity)) ?_)
  rw [mul_right_comm, mul_right_comm _ (_ ^ (Nat.clog 2 n + 1))]
  exact mul_le_mul_of_nonneg_left hd
    (mul_nonneg (Nat.cast_nonneg _) (Model.underflowErrorAt_pos format).le)

/-- A product of rounded reals in an order that covers its `n` entries is within the left fold's
relative error `(1 + u) ^ n - 1` of the left fold of the values, plus the absolute error that
`productBudget` accumulates over the order's tree (`mixedError_fold_mul`): each product rounds the
real product of its operands' values once. -/
theorem abs_rounded_ordered_prod_sub_le {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (start : Rounded format) (value : Fin n → Rounded format) :
    |(order.fold n (· * ·) start value).val -
        (List.finRange n).foldl (fun product i => product * (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) *
          |(List.finRange n).foldl (fun product i => product * (value i).val) start.val| +
        (order.fold n Budget (|start.val|, 0, 0) fun i => (|(value i).val|, 0, 0)).2.2 :=
  (mixedError_fold_mul NF.val (fun _ => True) (fun x y _ => ⟨trivial, trivial,
    Model.mixedError_roundAt format (x.val * y.val)⟩) (ReduceOrder.covers_of_isCover hcov) start
    value trivial).bound

attribute [roundoff_rule] abs_rounded_pairwise_sum_zero_sub_le abs_rounded_pairwise_sum_sub_le
  abs_rounded_ordered_sum_zero_sub_le abs_rounded_ordered_sum_sub_le
  abs_rounded_ordered_prod_sub_le

/-- The IEEE maximum of `n > 0` rounded reals in any order, folded from no start
value, has the value of the loop from the first entry through the others. -/
theorem val_rounded_ordered_maximum {order : ReduceOrder} {n : Nat} (hn : 0 < n)
    (value : Fin n → Rounded format) :
    ((order.fold n (Option.merge Context.maximum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)).val =
      ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.maximum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)).val :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun _ : Rounded format => True)
    (step := Context.maximum) (step' := max)
    NF.val (fun _ _ _ _ => trivial)
    (fun x y _ _ => val_maximum_rounded x y) max_assoc max_comm hn value fun _ => trivial

/-- The IEEE minimum of `n > 0` rounded reals in any order, folded from no start
value, has the value of the loop from the first entry through the others. -/
theorem val_rounded_ordered_minimum {order : ReduceOrder} {n : Nat} (hn : 0 < n)
    (value : Fin n → Rounded format) :
    ((order.fold n (Option.merge Context.minimum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)).val =
      ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.minimum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)).val :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun _ : Rounded format => True)
    (step := Context.minimum) (step' := min)
    NF.val (fun _ _ _ _ => trivial)
    (fun x y _ _ => val_minimum_rounded x y) min_assoc min_comm hn value fun _ => trivial

attribute [roundoff_rule] val_rounded_ordered_maximum val_rounded_ordered_minimum

/-- `Tensor.maxAbs` of rounded reals, which are never NaN, has the value of the left fold of the
real `max` over the values of the entries' absolute values, from `0` (`obs_maxAbs`). -/
theorem val_maxAbs_rounded [Storage (Rounded format)] {shape : Shape}
    (input : Tensor (Rounded format) shape) :
    (Tensor.maxAbs input).val =
      input.foldl (fun (largest : ℝ) value => max largest (MathFunctions.abs value).val) 0 := by
  rw [obs_maxAbs NF.val (fun value => (MathFunctions.abs value).val) (fun _ => True) input trivial
    (fun _ _ => beq_self_eq_true _) (fun _ _ => ⟨trivial, rfl⟩)
    (fun a b _ _ => ⟨trivial, Rounded.val_max a b⟩) (fun _ => trivial), Rounded.val_zero]

attribute [roundoff_rule] val_maxAbs_rounded

end RoundedReals

section RoundedTies

open FloatLib.Floats.Formats.Flocq (NF ValidExp)
open Tensor (isExtremumTie ScatterOp)

variable {β : FloatLib.Numerics.Radix} {fexp : ℤ → ℤ} {rnd : ℝ → ℤ} [ValidExp fexp]

/-- `<` of rounded reals by their linear order (`Flocq.NF.instLinearOrder`), whose comparisons the
index analysis reads; `a < b` at a `Context` scalar elaborates through `Algebraic.toLT`. -/
local notation:50 a:51 " <ₙ " b:51 => @LT.lt _ Preorder.toLT a b

/-- A rounded real is never a NaN, and its order is its own linear order. -/
theorem extremumOrder_nf : ExtremumOrder fun x : NF β fexp rnd => x where
  lt_iff _ _ := Iff.rfl
  beq_eq _ _ := rfl
  beq_of_isNaN h := by simp [Algebraic.isNaN] at h
  not_lt_of_isNaN h := by simp [Algebraic.isNaN] at h
  isNaN_quietNaN _ := rfl
  extremaTie _ _ _ := rfl

/-- Where `p` fails or `x` is not below `y`, `x` equals `y`, in either orientation, exactly where
`y` is not below `x`: the entry step of the four tie rewrites below, over any linear order. -/
private theorem and_decide_eq_congr {α : Type*} [LinearOrder α] {x y : α} {p : Bool}
    (h : (!p || !decide (x < y)) = true) :
    (p && decide (x = y)) = (p && !decide (y < x)) ∧
      (p && decide (y = x)) = (p && !decide (y < x)) := by
  cases p
  · exact ⟨rfl, rfl⟩
  · have hyx : y ≤ x := not_lt.1 (by simpa using h)
    simp only [Bool.true_and, ← decide_not, decide_eq_decide]
    exact ⟨eq_comm.trans hyx.not_lt_iff_eq.symm, hyx.not_lt_iff_eq.symm⟩

/-- A test `X` and a test `q` of every entry, then a test `s` or a test `t` of some entry, keeps
its value when `s` becomes `s'` where `X` holds and `t` becomes `t'` at the entries where `q`
holds: the shape of the four tie rewrites below. -/
private theorem and_all_and_or_any_congr {ι : Type*} {X s s' : Bool} {l : List ι}
    {q t t' : ι → Bool} (hs : X = true → s = s') (ht : ∀ i ∈ l, q i = true → t i = t' i) :
    ((X && l.all q) && (s || l.any t)) = ((X && l.all q) && (s' || l.any t')) := by
  cases X
  · rfl
  · cases hq : l.all q
    · rfl
    · rw [List.all_eq_true] at hq
      have hany : l.any t = l.any t' := Bool.eq_iff_iff.2 <| by
        simp only [List.any_eq_true]
        exact exists_congr fun i => and_congr_right fun hi => by rw [ht i hi (hq i hi)]
      rw [hs rfl, hany]

/-- The tie test of `a` against the left fold of `Context.maximum` over the rounded reals `g i`,
from `b`: whether `a` is below none of them and one of them is not below `a`. A program rewrite of
the `reduce .max` backward and jvp sites. -/
theorem isExtremumTie_foldl_maximum_nf {ι : Type} (a b : NF β fexp rnd) (g : ι → NF β fexp rnd)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.maximum acc (g i)) b) =
      ((!decide (a <ₙ b) && l.all fun i => !decide (a <ₙ g i)) &&
        (!decide (b <ₙ a) || l.any fun i => !decide (g i <ₙ a))) := by
  rw [extremumOrder_nf.isExtremumTie_foldl_maximum]
  split_ifs with hc
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (fun h => (and_decide_eq_congr (p := true) h).1)
      fun _ _ h => (and_decide_eq_congr (p := true) h).1

/-- The tie test of `a` against the left fold of `Context.minimum` over the rounded reals `g i`,
from `b`: whether none of them is below `a` and `a` is not below one. A program rewrite of the
`reduce .min` backward and jvp sites. -/
theorem isExtremumTie_foldl_minimum_nf {ι : Type} (a b : NF β fexp rnd) (g : ι → NF β fexp rnd)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.minimum acc (g i)) b) =
      ((!decide (b <ₙ a) && l.all fun i => !decide (g i <ₙ a)) &&
        (!decide (a <ₙ b) || l.any fun i => !decide (a <ₙ g i))) := by
  rw [extremumOrder_nf.isExtremumTie_foldl_minimum]
  split_ifs with hc
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (fun h => (and_decide_eq_congr (p := true) h).2)
      fun _ _ h => (and_decide_eq_congr (p := true) h).2

/-- The tie test of `a` against an entry of `scatter (.reduce .max includeSelf)` over the rounded
reals `g i` with `p i`: as in `isExtremumTie_foldl_maximum_nf` over them and the base `b`, or
over them alone where the entry leaves out the base. A program rewrite of the
`scatter (.reduce .max)` backward sites. -/
theorem isExtremumTie_scatterMax_nf {n : Nat} {includeSelf : Bool}
    (a b : NF β fexp rnd) (p : Fin n → Prop) [DecidablePred p] (g : Fin n → NF β fexp rnd) :
    scatter_tie% .max (List.finRange n) (a <ₙ b) (a <ₙ g i) (b <ₙ a) (g i <ₙ a) := by
  rw [extremumOrder_nf.isExtremumTie_scatterMax (fun _ => rfl) a b p g _ (List.nodup_finRange n)]
  split_ifs with hs hc hc
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (fun h => (and_decide_eq_congr (p := true) h).1)
      fun _ _ h => (and_decide_eq_congr h).1
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (X := true) (s := false) (s' := false) (fun _ => rfl)
      fun _ _ h => (and_decide_eq_congr h).1

/-- The tie test of `a` against an entry of `scatter (.reduce .min includeSelf)` over the rounded
reals `g i` with `p i`: as in `isExtremumTie_foldl_minimum_nf` over them and the base `b`, or
over them alone where the entry leaves out the base. A program rewrite of the
`scatter (.reduce .min)` backward sites. -/
theorem isExtremumTie_scatterMin_nf {n : Nat} {includeSelf : Bool}
    (a b : NF β fexp rnd) (p : Fin n → Prop) [DecidablePred p] (g : Fin n → NF β fexp rnd) :
    scatter_tie% .min (List.finRange n) (b <ₙ a) (g i <ₙ a) (a <ₙ b) (a <ₙ g i) := by
  rw [extremumOrder_nf.isExtremumTie_scatterMin (fun _ => rfl) a b p g _ (List.nodup_finRange n)]
  split_ifs with hs hc hc
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (fun h => (and_decide_eq_congr (p := true) h).2)
      fun _ _ h => (and_decide_eq_congr h).2
  · exact absurd hc (by simp)
  · exact and_all_and_or_any_congr (X := true) (s := false) (s' := false) (fun _ => rfl)
      fun _ _ h => (and_decide_eq_congr h).2

end RoundedTies

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The reads of an entry of an operator in an order as the order's fold, program rewrites one
priority below the default, so that the registered left-fold reads of the same operators, program
rewrites at the default priority, come first at the left fold. -/
def orderedReads : Extension where
  programRewrites := #[(``Tensor.reduce_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_prod_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_max_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_min_apply_eq_fold, eval_prio default - 1),
    (``Tensor.contract_apply_eq_fold, eval_prio default - 1),
    (``Tensor.matmul_apply_eq_fold, eval_prio default - 1),
    (``Tensor.matmulCommonBatch_apply_eq_fold, eval_prio default - 1),
    (``Tensor.cumprod_apply_eq_fold, eval_prio default - 1),
    (``Tensor.pool_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.pool_avg_apply_eq_fold, eval_prio default - 1),
    (``Tensor.adaptivePool_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.adaptivePool_avg_apply_eq_fold, eval_prio default - 1)]
  sums := #[
    { head := ``Tensor.reduce, entries := true, laws := reduce_sum_order_laws% }]

attribute [roundoff_extension] orderedReads

/-- The tie tests of the maximum and minimum folds of `reduce` and `scatter` over rounded reals as
order tests of the folded entries, program rewrites at the default priority. -/
def roundedTieReads : Extension where
  programRewrites := #[(``isExtremumTie_foldl_maximum_nf, eval_prio default),
    (``isExtremumTie_foldl_minimum_nf, eval_prio default),
    (``isExtremumTie_scatterMax_nf, eval_prio default),
    (``isExtremumTie_scatterMin_nf, eval_prio default)]

attribute [roundoff_extension] roundedTieReads

end TorchLean.Roundoff
