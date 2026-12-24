/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Tensor.Reduce.TreeError
public import TorchLean.Verify.LibTorch.TreeSum
public meta import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLeanTest.Tensor.ReduceOrder
public meta import TorchLeanTest.Tensor.ReduceOrder

/-!
# Regroupings of the left fold

`Tensor.ReduceOrder.fold_eq_leftFold` and the order lemmas of `TorchLean/Tensor/Reduce/Order.lean`
take `ReduceOrder.Folds`, which holds when the order covers its count or the start value is an
identity of the step; over `ℝ` the sums, products, maxima, minima, means, pools and cumulative sums
and products need no premise. Each `example` below is the statement a lemma had when it took
coverage, or a lemma that was removed, proved from what replaces it:

- `nodeCount_tree` by `nodeCount_tree_of_covers`, the alias `Roundoff.mixedBudget_le_depth` by
  `TorchLean.ReductionTree.mixedBudget_le_depth`, `eval_eq_of_perm` by FloatLib's
  `ReductionTree.eval_eq_of_perm`, and `IR.forall₂_getElem?`, stated at `Type`, by
  `TorchLean.List.forall₂_getElem?`, which holds at every universe;
- `fold_eq_leftFold` and the seventeen lemmas over coverage (`reduce_eq_leftFold` to
  `cumprod_eq_leftFold_real`), each from its new form at `.inl` of the coverage or with no premise;
- the equations of the old bodies of `isPermRange`, which sorted the list, and of `schedule`,
  `tree` and `isCover` at `ofTree`, which decided `List.Perm` and `Covers`.

The order `ofTree twoStarts` of `TorchLeanTest/Tensor/ReduceOrder.lean` reads the start value at two
leaves, `cudaTree` at one leaf in each lane and `ofTree balanced8` at none, so none of them
covers its count; all give the left fold from an identity. `ofTree balanced8` is the balanced tree
over eight entries alone, of depth `3`, against `4` for `pairwise` (`depth_pairwise`). The `#guard`s
compare `isPermRange` with the old body on permutations of `0, …, m - 1` for every `m ≤ 60`, on each
of them with one entry repeated, raised past `m`, dropped or added, and on random lists of random
lengths, fold `ofTree twoStarts` against the left fold, and evaluate both depths.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Folds

open TorchLean TorchLean.Tensor
open TorchLean.Tensor.ReduceOrder
open FloatLib.Numerics (ReductionTree)
open TorchLeanTest.Tensor.ReduceOrder (twoStarts)

/-! ## Deleted statements -/

example {order : ReduceOrder} {n : Nat} (hcov : order.Covers n) :
    (order.tree n).nodeCount = n :=
  nodeCount_tree_of_covers hcov

example {α : Type*} (value : α → ℝ) {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (t : ReductionTree α) :
    t.mixedBudget value u η ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs value + t.nodeCount * (1 + u) ^ t.depth * η :=
  TorchLean.ReductionTree.mixedBudget_le_depth value hu hη t

example {γ β : Type*} {a b : ReductionTree γ} (h : a.leaves.Perm b.leaves)
    {step : β → β → β} (hassoc : ∀ x y z, step (step x y) z = step x (step y z))
    (hcomm : ∀ x y, step x y = step y x) (value : γ → β) :
    a.eval step value = b.eval step value :=
  have : Std.Associative step := ⟨hassoc⟩
  have : Std.Commutative step := ⟨hcomm⟩
  ReductionTree.eval_eq_of_perm step h value

example {β γ : Type} {rel : β → γ → Prop} {l : List β} {l' : List γ}
    (h : List.Forall₂ rel l l') (i : Nat) : Option.Rel rel l[i]? l'[i]? :=
  TorchLean.List.forall₂_getElem? h i

/-! ## The order lemmas over coverage -/

example {β : Type*} {order : ReduceOrder} {n : Nat} (hcov : order.Covers n)
    {step : β → β → β} (hassoc : ∀ x y z, step (step x y) z = step x (step y z))
    (hcomm : ∀ x y, step x y = step y x) (start : β) (value : Fin n → β) :
    order.fold n step start value = leftFold.fold n step start value :=
  fold_eq_leftFold (.inl hcov) hassoc hcomm value

section

variable {α : Type} [Storage α] {s t : Shape}

example {order : ReduceOrder} (op : ReduceOp) [ReduceOp.Scalar op α]
    (hassoc : ∀ x y z : α, ReduceOp.Scalar.step (op := op) (ReduceOp.Scalar.step (op := op) x y) z =
      ReduceOp.Scalar.step (op := op) x (ReduceOp.Scalar.step (op := op) y z))
    (hcomm : ∀ x y : α, ReduceOp.Scalar.step (op := op) x y = ReduceOp.Scalar.step (op := op) y x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce op x dims keepdim h order = reduce op x dims keepdim h :=
  reduce_eq_leftFold op hassoc hcomm x dims keepdim h fun _ _ => .inl hcov

example [Context α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    mean x dims keepdim order = mean x dims keepdim :=
  mean_eq_leftFold hassoc hcomm x dims keepdim (.inl hcov)

example [AddCommSemigroup α] [Mul α] [Zero α] {order : ReduceOrder}
    (x : Tensor α s) (y : Tensor α t) (dims batchDims : List (Fin s.rank × Fin t.rank))
    (out : Shape) (h : Shape.ContractValid s t dims batchDims)
    (hout : out = s.contract t dims batchDims)
    (hcov : order.Covers (Shape.size ((dims.map Prod.fst).map s.extent))) :
    contract x y dims batchDims out h hout order = contract x y dims batchDims out h hout :=
  contract_eq_leftFold x y dims batchDims out h hout (.inl hcov)

example [AddCommSemigroup α] [Mul α] [Zero α]
    {order : ReduceOrder} {batch : Shape} {m n p : Nat} (A : Tensor α (batch ++ [m, n]))
    (B : Tensor α (batch ++ [n, p])) (hcov : order.Covers n) :
    matmulCommonBatch A B order = matmulCommonBatch A B :=
  matmulCommonBatch_eq_leftFold A B (.inl hcov)

example [AddCommSemigroup α] [Mul α] [Zero α] {order : ReduceOrder}
    {batchA batchB batch : Shape} {m n p : Nat} (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (A : Tensor α (batchA ++ [m, n]))
    (B : Tensor α (batchB ++ [n, p])) (hcov : order.Covers n) :
    batchMatmul broadcastA broadcastB A B order = batchMatmul broadcastA broadcastB A B :=
  batchMatmul_eq_leftFold broadcastA broadcastB A B (.inl hcov)

example {order : ReduceOrder} {step : α → α → α}
    (hassoc : ∀ x y z, step (step x y) z = step x (step y z)) (hcomm : ∀ x y, step x y = step y x)
    (init : α) (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    order.scan step init x dim = ReduceOrder.leftFold.scan step init x dim :=
  ReduceOrder.scan_eq_leftFold hassoc hcomm init x dim (.inl hcov)

example [Add α] [Zero α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    cumsum x dim order = cumsum x dim :=
  cumsum_eq_leftFold hassoc hcomm x dim (.inl hcov)

example [Mul α] [One α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x * y * z = x * (y * z)) (hcomm : ∀ x y : α, x * y = y * x)
    (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    cumprod x dim order = cumprod x dim :=
  cumprod_eq_leftFold hassoc hcomm x dim (.inl hcov)

example [Context α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank) (ceilMode : Bool)
    (hcov : order.Covers (Shape.size (s.poolWindow window))) :
    pool op x window ceilMode order = pool op x window ceilMode :=
  pool_eq_leftFold hassoc hcomm op x window ceilMode (.inl hcov)

end

section Real

variable {s : Shape} {order : ReduceOrder}

example (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (_hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .sum x dims keepdim (order := order) = reduce .sum x dims keepdim :=
  reduce_sum_eq_leftFold_real x dims keepdim

example (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (_hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .prod x dims keepdim (order := order) = reduce .prod x dims keepdim :=
  reduce_prod_eq_leftFold_real x dims keepdim

example (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : ∀ d ∈ dims, 0 < s.extent d) (_hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .max x dims keepdim (fun _ => h) order = reduce .max x dims keepdim (fun _ => h) :=
  reduce_max_eq_leftFold_real x dims keepdim h

example (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : ∀ d ∈ dims, 0 < s.extent d) (_hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .min x dims keepdim (fun _ => h) order = reduce .min x dims keepdim (fun _ => h) :=
  reduce_min_eq_leftFold_real x dims keepdim h

example (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (_hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    mean x dims keepdim order = mean x dims keepdim :=
  mean_eq_leftFold_real x dims keepdim

example (op : PoolOp) (x : Tensor ℝ s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (_hcov : order.Covers (Shape.size (s.poolWindow window))) :
    pool op x window ceilMode order = pool op x window ceilMode :=
  pool_eq_leftFold_real op x window ceilMode

example (x : Tensor ℝ s) (dim : Fin s.rank)
    (_hcov : order.Covers (s.extent dim)) : cumsum x dim order = cumsum x dim :=
  cumsum_eq_leftFold_real x dim

example (x : Tensor ℝ s) (dim : Fin s.rank)
    (_hcov : order.Covers (s.extent dim)) : cumprod x dim order = cumprod x dim :=
  cumprod_eq_leftFold_real x dim

end Real

/-! ## Orders that do not cover their count -/

example : ¬(ofTree twoStarts).Covers 2 := fun h => absurd (isCover_iff.2 h) (by decide)

example (value : Fin 2 → Nat) :
    (ofTree twoStarts).fold 2 (· + ·) 0 value = leftFold.fold 2 (· + ·) 0 value :=
  fold_eq_leftFold (.inr Nat.zero_add) Nat.add_assoc Nat.add_comm value

/-- In exact arithmetic the deterministic CUDA sum is the left fold from zero, although its order
reads the start value in every lane. -/
example (n : Nat) (value : Fin n → ℝ) :
    cudaTree.fold n (· + ·) 0 value = leftFold.fold n (· + ·) 0 value :=
  fold_eq_leftFold (.inr zero_add) add_assoc add_comm value

#guard (List.range 6).all fun k =>
  let value := fun i : Fin 2 => 10 * k + i.val + 1
  (ofTree twoStarts).fold 2 (· + ·) 0 value == leftFold.fold 2 (· + ·) 0 value

/-- The balanced tree over entries `0, …, 7`, with no start leaf. -/
def balanced8 : ReductionTree (Option Nat) :=
  let pair (i : Nat) : ReductionTree (Option Nat) := .node (.leaf (some i)) (.leaf (some (i + 1)))
  .node (.node (pair 0) (pair 2)) (.node (pair 4) (pair 6))

example (value : Fin 8 → ℝ) :
    (ofTree balanced8).fold 8 (· + ·) 0 value = leftFold.fold 8 (· + ·) 0 value :=
  fold_eq_leftFold (.inr zero_add) add_assoc add_comm value

#guard ((ofTree balanced8).tree 8).depth == 3 && (pairwise.tree 8).depth == 4 &&
  Nat.clog 2 (8 + 1) == 4

/-! ## The old bodies of `isPermRange`, `schedule`, `tree` and `isCover` -/

/-- The old body of `isPermRange`: sort the list and compare it with `0, …, m - 1`. -/
def isPermRangeBySorting (l : List Nat) (m : Nat) : Bool :=
  l.mergeSort == List.range m

private theorem isPermRangeBySorting_iff {l : List Nat} {m : Nat} :
    isPermRangeBySorting l m = true ↔ l.Perm (List.range m) := by
  rw [isPermRangeBySorting, beq_iff_eq]
  refine ⟨fun h => h ▸ (List.mergeSort_perm l _).symm, fun h => ?_⟩
  refine List.Perm.eq_of_pairwise (le := fun a b : Nat => decide (a ≤ b) = true)
    (fun a b _ _ hab hba => Nat.le_antisymm (of_decide_eq_true hab) (of_decide_eq_true hba))
    (List.pairwise_mergeSort (fun a b c hab hbc => ?_) (fun a b => ?_) l)
    (List.pairwise_lt_range.imp fun hab => decide_eq_true (Nat.le_of_lt hab))
    ((List.mergeSort_perm l _).trans h)
  · exact decide_eq_true (Nat.le_trans (of_decide_eq_true hab) (of_decide_eq_true hbc))
  · simp only [Bool.or_eq_true, decide_eq_true_eq]
    omega

example (l : List Nat) (m : Nat) : isPermRange l m = (l.mergeSort == List.range m) :=
  Bool.eq_iff_iff.2 (isPermRange_iff.trans isPermRangeBySorting_iff.symm)

example (t : ReductionTree (Option Nat)) :
    (ofTree t).schedule = fun m =>
      let kept :=
        (prune (fun x : Option Nat => x.bind fun i => if i < m then some i else none) t).getD
          (.leaf 0)
      if kept.leaves.Perm (List.range m) then kept else ReductionSchedule.chain m :=
  funext fun _ => if_congr isPermRange_iff rfl rfl

example (t : ReductionTree (Option Nat)) (n : Nat) :
    (ofTree t).tree n =
      let kept := (prune (entry n) t).getD (.leaf none)
      if (kept.leaves.filterMap id).Perm (List.finRange n) then kept
      else .node (.leaf none) (.leftChain none ((List.finRange n).map some)) :=
  if_congr isPermRange_map_val_iff rfl rfl

example (t : ReductionTree (Option Nat)) (n : Nat) :
    (ofTree t).isCover n = decide ((ofTree t).Covers n) :=
  Bool.eq_iff_iff.2 (isCover_iff.trans decide_eq_true_iff.symm)

/-- One step of a 64-bit linear congruential generator. -/
def lcg (s : Nat) : Nat := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64

/-- A permutation of `0, …, m - 1` by Fisher-Yates from the generator at `seed`. -/
def shuffle (m seed : Nat) : List Nat := Id.run do
  let mut a := Array.range m
  let mut s := lcg seed
  for k in [0:m] do
    let i := m - 1 - k
    s := lcg s
    a := a.swapIfInBounds i ((s / 2048) % (i + 1))
  return a.toList

/-- A permutation of `0, …, m - 1` and the lists one change away from it: an entry repeated, an
entry raised past `m`, an entry dropped and an entry added. -/
def nearPermutations (m seed : Nat) : List (List Nat) :=
  let p := shuffle m seed
  let k := lcg (seed + 1) % (m + 1)
  [p, p.set k (p.getD ((k + 1) % (m + 1)) 0), p.set k (m + k), p.eraseIdx k, p ++ [k],
    p.insertIdx k m]

/-- Lists of random lengths below `2 m + 2` with random entries below `2 m + 1`. -/
def randomLists (m seed : Nat) : List (List Nat) :=
  (List.range 4).map fun j =>
    let len := lcg (seed * 7 + j) % (2 * m + 2)
    (List.range len).map fun i => lcg (lcg (seed * 131 + j * 17 + i)) % (2 * m + 1)

#guard (List.range 61).all fun m => (List.range 8).all fun seed =>
  (nearPermutations m seed ++ randomLists m seed).all fun l =>
    isPermRange l m == isPermRangeBySorting l m

#guard (List.range 61).all fun m => isPermRange (shuffle m 3) m && !isPermRange [m] m

end TorchLeanTest.Tensor.Folds
