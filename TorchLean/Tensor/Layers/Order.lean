/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Attention.Order
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Reduce.Order

/-!
# Layers in every order, over the reals

The layers that add terms take a `Tensor.ReduceOrder` for each of their sums: `Linear.forward` and
`Linear.batchForward`, `Tensor.conv` in its direct schedule, `Tensor.convTranspose`,
`Softmax.normalizeWeights` and the softmaxes built on it, `LogSoftmax.vec` and the log-softmaxes,
`Attention.weights`, `Attention.weightedValues`, `Attention.online`,
`Tensor.scaledDotProductAttention`, `MultiheadAttention.forward` and the losses. In the left fold,
the default, each computes what it computed before it took an order: by definition, or through one
lemma where it keeps its own loop there (`Softmax.checkedSum_leftFold`,
`Tensor.ConvSchedule.entry_leftFold_eq_fold`, `Tensor.convTranspose_apply_eq_fold`,
`Tensor.ReduceOrder.sumList_eq_fold`). In every order, an entry of a linear map is the order's
fold of its products, then the bias (`Linear.forward_apply_eq_fold`,
`Linear.batchForward_apply_eq_fold`).

Under an associative and commutative addition with zero as a left identity, the direct sum of a
convolution is the same in every order (`Tensor.ConvSchedule.entry_leftFold_order`). Over `ℝ` the
orders do not matter, since there addition is associative and commutative with zero as
an identity and the checked replays are off (`Numeric.QuotientArithmetic.supported_real`): each
layer here, in every choice of its orders, is the layer in the left fold. The attention layers read
their scores through `Attention.scaledMatmul`, whose lemma takes an order that covers the depth
(`Attention.scaledMatmul_eq_leftFold_real`). The norms' theorems are in
`TorchLean.Tensor.Layers.Normalization` (`Tensor.layerNorm_eq_leftFold_real`,
`Tensor.batchNorm_eq_leftFold_real`).
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open Tensor

variable {s : Shape} {order : ReduceOrder}

/-! ## Sums -/

/-- Over `ℝ`, a sum of a list in every order is the left fold. -/
theorem Tensor.ReduceOrder.sumList_eq_leftFold_real {β : Type*} (f : β → ℝ) (l : List β) :
    order.sumList f l = ReduceOrder.leftFold.sumList f l :=
  order.sumList_eq_leftFold f l add_assoc add_comm zero_add

/-- Over `ℝ`, the sum of every entry in every order is the left fold. -/
theorem Tensor.sum_eq_leftFold_real (x : Tensor ℝ s) : Tensor.sum x order = Tensor.sum x := by
  simp only [Tensor.sum, reduce_sum_eq_leftFold_real]

/-- Over `ℝ`, a contraction in every order is the left fold. -/
theorem Tensor.contract_eq_leftFold_real {t : Shape} (x : Tensor ℝ s) (y : Tensor ℝ t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims) :
    contract x y dims batchDims out h hout order = contract x y dims batchDims out h hout :=
  contract_eq_leftFold x y dims batchDims out h hout (.inr zero_add)

/-- Over `ℝ`, the product of two matrices in every order is the left fold. -/
theorem Tensor.matmul_matrix_eq_leftFold_real {m n p : Nat} (a : Tensor ℝ [m, n])
    (b : Tensor ℝ [n, p]) : Tensor.matmul a b order = Tensor.matmul a b :=
  contract_eq_leftFold a b _ _ _ _ _ (.inr zero_add)

/-! ## The convolutions' sums in every order -/

section Convolution

variable {α : Type}

/-- In every order, the left fold included, the direct sum of `ConvSchedule.leftFold` is the fold
of the order over the products. -/
theorem Tensor.ConvSchedule.entry_leftFold_eq_fold [Add α] [Mul α] [Zero α] (n : Nat)
    (a b : Fin n → α) (order : ReduceOrder) :
    ConvSchedule.leftFold.entry n a b order = order.fold n (· + ·) 0 fun i => a i * b i := by
  cases order
  case leftFold => rw [ReduceOrder.fold_leftFold]; rfl
  all_goals rfl

/-- Under an associative and commutative addition with zero as a left identity, the direct sum of
`ConvSchedule.leftFold` is the same in every order. -/
theorem Tensor.ConvSchedule.entry_leftFold_order [Add α] [Mul α] [Zero α]
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (hzero : ∀ x : α, 0 + x = x) (n : Nat) (a b : Fin n → α) (order : ReduceOrder) :
    ConvSchedule.leftFold.entry n a b order = ConvSchedule.leftFold.entry n a b := by
  rw [entry_leftFold_eq_fold, entry_leftFold_eq_fold]
  exact ReduceOrder.fold_eq_leftFold (.inr hzero) hassoc hcomm _

/-- In every order, the left fold included, an entry of `convTranspose` is the fold of the order
over the products of the input entries landing on it and the kernel entries. -/
theorem Tensor.convTranspose_apply_eq_fold [Storage α] [Add α] [Mul α] [Zero α] {t : Shape}
    (x : Tensor α s) (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (order : ReduceOrder)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord) :
    (convTranspose x w dims stride padLow padHigh outputPadding dilation groups order) o =
      order.fold _ (· + ·) 0 fun i =>
        convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
            (Shape.Coord.unlinearize i) *
          w (convTransposeKernel dims o (Shape.Coord.unlinearize i)) := by
  rw [Tensor.convTranspose, Tensor.get_ofCoordFn]
  cases order
  case leftFold => rw [ReduceOrder.fold_leftFold]
  all_goals rfl

end Convolution

/-! ## The linear maps' sums in every order -/

section Linear

variable {α : Type} [Storage α] [Add α] [Mul α] [Zero α]

/-- In every order, entry `i` of the affine map of one sample is the order's fold, from zero, of the
products `W i k * x k`, then the bias `b i`. -/
theorem Linear.forward_apply_eq_fold {inDim outDim : Nat} (m : Linear α inDim outDim)
    (x : Tensor α [inDim]) (order : ReduceOrder) (c : Shape.Coord [outDim]) :
    Linear.forward m x order c =
      order.fold inDim (· + ·) 0 (fun k => m.weight (c.1, k, ()) * x (k, ())) + m.bias c := by
  simp only [Linear.forward, Tensor.add_apply]
  rw [Tensor.contract_apply_eq_fold]
  congr 1
  have cast : ∀ {k : Nat} (h : k = inDim) (g : Fin k → α),
      order.fold k (· + ·) 0 g = order.fold inDim (· + ·) 0 (g ∘ Fin.cast h.symm) := by
    intro k h g; subst h; rfl
  have vector : ∀ {n : Nat} (i : Fin (Shape.size [n])),
      (Shape.Coord.unlinearize (s := [n]) i).1.val = i.val := by
    intro n i
    simp [Shape.Coord.unlinearize, Shape.Coord.equivFin, finProdFinEquiv, Fin.divNat]
    rfl
  rw [cast (k := Shape.size (List.map (Shape.extent [outDim, inDim])
    (List.map Prod.fst (Shape.matvecDims outDim inDim)))) (Shape.size_vector inDim)]
  congr 1
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  funext k
  refine congrArg₂ HMul.hMul (congrArg m.weight.get ?_) (congrArg x.get ?_)
  · refine Shape.Coord.ext_index (s := [outDim, inDim]) fun j hj => ?_
    match j, hj with
    | 0, _ => exact hc 0
    | 1, _ => exact vector _
    | j + 2, hj => exact absurd hj (by simp [Shape.rank_eq_length])
  · refine Shape.Coord.ext_index (s := [inDim]) fun j hj => ?_
    match j, hj with
    | 0, _ => exact vector _
    | j + 1, hj => exact absurd hj (by simp [Shape.rank_eq_length])

/-- In every order, the entry of `Linear.batchForward` at a coordinate is the order's fold, from
zero, of the products of the weight's row with the input's slice at the coordinate's leading
part, then the bias. -/
theorem Linear.batchForward_apply_eq_fold (lead : Shape) {inDim outDim : Nat}
    (m : Linear α inDim outDim) (x : Tensor α (lead ++ [inDim])) (order : ReduceOrder)
    (c : (lead ++ [outDim]).Coord) :
    Linear.batchForward lead m x order c =
      let split := Shape.Coord.appendEquiv lead [outDim] c
      order.fold inDim (· + ·) 0 (fun k => m.weight (split.2.1, k, ()) *
        x ((Shape.Coord.appendEquiv lead [inDim]).symm (split.1, (k, ())))) + m.bias split.2 := by
  simp only [Linear.batchForward, Tensor.mapLeading_apply, Linear.forward_apply_eq_fold,
    Tensor.batchSlice_apply]

end Linear

/-! ## Linear maps and convolutions -/

/-- Over `ℝ`, the affine map of one sample in every order is the left fold. -/
theorem Linear.forward_eq_leftFold_real {inDim outDim : Nat} (m : Linear ℝ inDim outDim)
    (x : Tensor ℝ [inDim]) : Linear.forward m x order = Linear.forward m x := by
  simp only [Linear.forward, Tensor.contract_eq_leftFold_real]

/-- Over `ℝ`, the affine map at every index of a leading shape in every order is the left fold. -/
theorem Linear.batchForward_eq_leftFold_real (leading : Shape) {inDim outDim : Nat}
    (m : Linear ℝ inDim outDim) (x : Tensor ℝ (leading ++ [inDim])) :
    Linear.batchForward leading m x order = Linear.batchForward leading m x := by
  simp only [Linear.batchForward, Linear.forward_eq_leftFold_real]

/-- Over `ℝ`, a convolution in the direct schedule in every order is the left fold. -/
theorem Tensor.conv_eq_leftFold_real {t : Shape} (x : Tensor ℝ s) (w : Tensor ℝ t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid .leftFold
        order =
      conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid := by
  simp only [conv, ConvSchedule.entry_leftFold_order (α := ℝ) (fun a b c => add_assoc a b c)
    (fun a b => add_comm a b) (fun a => zero_add a)]

/-- Over `ℝ`, a transposed convolution in every order is the left fold. -/
theorem Tensor.convTranspose_eq_leftFold_real {t : Shape} (x : Tensor ℝ s) (w : Tensor ℝ t)
    {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    convTranspose x w dims stride padLow padHigh outputPadding dilation groups order =
      convTranspose x w dims stride padLow padHigh outputPadding dilation groups :=
  Tensor.ext fun o => by
    rw [convTranspose_apply_eq_fold _ _ _ _ _ _ _ _ _ order,
      convTranspose_apply_eq_fold _ _ _ _ _ _ _ _ _ .leftFold]
    exact ReduceOrder.fold_eq_leftFold (.inr zero_add) add_assoc add_comm _

/-! ## Softmaxes -/

/-- Over `ℝ`, the normalizer of softmax weights in every order is the left fold's. -/
theorem Softmax.normalizeWeights_eq_leftFold_real {n : Nat} (values : Tensor ℝ [n]) :
    Softmax.normalizeWeights values order = Softmax.normalizeWeights values := by
  simp only [Softmax.normalizeWeights, Numeric.QuotientArithmetic.supported_real, Bool.not_false,
    ↓reduceIte, Tensor.sum_eq_leftFold_real]

/-- Over `ℝ`, the softmax of one fiber in every order is the left fold's. -/
theorem Softmax.vec_eq_leftFold_real {n : Nat} (t : Tensor ℝ [n])
    (mask : Option (Tensor Bool [n])) : Softmax.vec t mask order = Softmax.vec t mask := by
  unfold Softmax.vec
  split <;> simp only [Softmax.normalizeWeights_eq_leftFold_real]

/-- Over `ℝ`, the last-axis softmax in every order is the left fold's. -/
theorem Softmax.innermost_eq_leftFold_real (x : Tensor ℝ s) (mask : Option (Tensor Bool s)) :
    Softmax.innermost x mask order = Softmax.innermost x mask :=
  Tensor.ext fun p => by
    rw [Softmax.innermost_apply x mask p order, Softmax.innermost_apply x mask p,
      Softmax.vec_eq_leftFold_real]

/-- Over `ℝ`, one block of the online schedule in every pair of orders is the left fold's. -/
theorem Softmax.onlineStep_eq_leftFold_real (exp roundSum round : ℝ → ℝ) (state : ℝ × ℝ × ℝ)
    (block : List (ℝ × ℝ)) (denominatorOrder valueOrder : ReduceOrder) :
    Softmax.onlineStep exp roundSum round state block denominatorOrder valueOrder =
      Softmax.onlineStep exp roundSum round state block := by
  simp only [Softmax.onlineStep, Tensor.ReduceOrder.sumList_eq_leftFold_real]

/-- Over `ℝ`, the online softmax weight in every order is the left fold's. -/
theorem Softmax.onlineWeight_eq_leftFold_real {n : Nat} (blocks : Softmax.BlockPartition)
    (score : Fin n → ℝ) (allowed : Fin n → Bool) (j : Fin n) :
    Softmax.onlineWeight blocks score allowed j order =
      Softmax.onlineWeight blocks score allowed j := by
  simp only [Softmax.onlineWeight, Softmax.onlineState, Softmax.onlineStep_eq_leftFold_real]

/-- Over `ℝ`, the online attention output in every pair of orders is the left fold's. -/
theorem Softmax.onlineAttend_eq_leftFold_real {n : Nat} (blocks : Softmax.BlockPartition)
    (score value : Fin n → ℝ) (allowed : Fin n → Bool) (denominatorOrder valueOrder : ReduceOrder) :
    Softmax.onlineAttend blocks score value allowed denominatorOrder valueOrder =
      Softmax.onlineAttend blocks score value allowed := by
  simp only [Softmax.onlineAttend, Softmax.onlineState, Softmax.onlineStep_eq_leftFold_real]

/-- Over `ℝ`, the softmax along an axis in every schedule and every order is the left fold's. -/
theorem Tensor.softmax_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (mask : Option (Tensor Bool s)) (schedule : Softmax.Schedule) :
    softmax x dim mask schedule order = softmax x dim mask schedule := by
  cases schedule <;> cases mask <;>
    simp only [softmax, Softmax.innermost_eq_leftFold_real, Softmax.onlineWeight_eq_leftFold_real]

/-- Over `ℝ`, the log-softmax of one fiber in every order is the left fold's. -/
theorem LogSoftmax.vec_eq_leftFold_real {n : Nat} (t : Tensor ℝ [n]) :
    LogSoftmax.vec t order = LogSoftmax.vec t := by
  unfold LogSoftmax.vec
  split <;> simp only [Tensor.sum_eq_leftFold_real]

/-- Over `ℝ`, the log-softmax of one fiber with the two-level normalizer in every order is the left
fold's. -/
theorem LogSoftmax.twoLevelVec_eq_leftFold_real {n : Nat} (t : Tensor ℝ [n]) :
    LogSoftmax.twoLevelVec t order = LogSoftmax.twoLevelVec t := by
  have log1pSum (k : Nat) (inner : Tensor ℝ [k]) :
      LogSoftmax.log1pSum inner order = LogSoftmax.log1pSum inner := by
    simp only [LogSoftmax.log1pSum, Tensor.sum_eq_leftFold_real]
  have candidate (k : Nat) (u : Tensor ℝ [k + 1]) :
      LogSoftmax.isTwoLevelCandidate u order = LogSoftmax.isTwoLevelCandidate u := by
    unfold LogSoftmax.isTwoLevelCandidate
    simp only [Tensor.sum_eq_leftFold_real, log1pSum]
  unfold LogSoftmax.twoLevelVec
  split <;> simp only [candidate, log1pSum, LogSoftmax.vec_eq_leftFold_real]

/-- Over `ℝ`, the kernel of a log-softmax normalizer in every order is the left fold's. -/
theorem LogSoftmax.Normalizer.vec_eq_leftFold_real {n : Nat} (normalizer : LogSoftmax.Normalizer)
    (t : Tensor ℝ [n]) : normalizer.vec t order = normalizer.vec t := by
  cases normalizer
  · exact LogSoftmax.vec_eq_leftFold_real t
  · exact LogSoftmax.twoLevelVec_eq_leftFold_real t

/-- Over `ℝ`, the log-softmax along an axis in every order is the left fold's. -/
theorem Tensor.logSoftmax_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (normalizer : LogSoftmax.Normalizer) :
    logSoftmax x dim normalizer order = logSoftmax x dim normalizer :=
  Tensor.ext fun c => by
    rw [logSoftmax_apply x dim normalizer c order, logSoftmax_apply x dim normalizer c,
      LogSoftmax.Normalizer.vec_eq_leftFold_real]

/-! ## Attention -/

/-- Over `ℝ`, the row weights of score matrices in every order are the left fold's. -/
theorem Attention.weights_eq_leftFold_real {batch : Shape} {rows keys : Nat}
    (scores : Tensor ℝ (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys])) :
    Attention.weights scores mask order = Attention.weights scores mask :=
  Tensor.ext fun c => by
    rw [Attention.weights_apply scores mask c order, Attention.weights_apply scores mask c]
    simp only [Softmax.innermost_eq_leftFold_real]

/-- Over `ℝ`, the weighted value product in every order is the left fold's. -/
theorem Attention.weightedValues_eq_leftFold_real {batch : Shape} {rows keys width : Nat}
    (weights : Tensor ℝ (batch ++ [rows, keys])) (value : Tensor ℝ (batch ++ [keys, width]))
    (multiplier : Option (Tensor ℝ (batch ++ [rows, keys]))) :
    Attention.weightedValues weights value multiplier order =
      Attention.weightedValues weights value multiplier :=
  Tensor.ext fun c => by
    rw [Attention.weightedValues_apply weights value multiplier c order,
      Attention.weightedValues_apply weights value multiplier c]
    simp only [Tensor.matmul_matrix_eq_leftFold_real]

/-- Over `ℝ`, attention under the online schedule in every pair of orders is the left fold's. -/
theorem Attention.online_eq_leftFold_real {batch : Shape} {rows keys width : Nat}
    (blocks : Softmax.BlockPartition) (scores : Tensor ℝ (batch ++ [rows, keys]))
    (value : Tensor ℝ (batch ++ [keys, width]))
    (multiplier : Option (Tensor ℝ (batch ++ [rows, keys])))
    (mask : Option (Tensor Bool [rows, keys])) (denominatorOrder valueOrder : ReduceOrder) :
    Attention.online blocks scores value multiplier mask denominatorOrder valueOrder =
      Attention.online blocks scores value multiplier mask :=
  Tensor.ext fun c => by
    rw [Attention.online_apply blocks scores value multiplier mask c denominatorOrder valueOrder,
      Attention.online_apply blocks scores value multiplier mask c]
    simp only [Softmax.onlineAttend_eq_leftFold_real, Softmax.vec_eq_leftFold_real,
      Tensor.ReduceOrder.sumList_eq_leftFold_real]

/-- Over `ℝ`, scaled dot-product attention in every schedule is the left fold's, at every order of
the denominators and the value products and at every order of the score products that covers the
depth. -/
theorem Tensor.scaledDotProductAttention_eq_leftFold_real {batch : Shape}
    {rows keys depth width : Nat} (query : Tensor ℝ (batch ++ [rows, depth]))
    (key : Tensor ℝ (batch ++ [keys, depth])) (value : Tensor ℝ (batch ++ [keys, width]))
    (scale : ℝ) (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor ℝ (batch ++ [rows, keys]))) (schedule : Softmax.Schedule)
    {scoreOrder : ReduceOrder} (denominatorOrder valueOrder : ReduceOrder)
    (hscores : scoreOrder.Covers depth) :
    scaledDotProductAttention query key value scale mask weights schedule scoreOrder
        denominatorOrder valueOrder =
      scaledDotProductAttention query key value scale mask weights schedule := by
  cases schedule <;>
    simp only [scaledDotProductAttention, Attention.scaledMatmul_eq_leftFold_real (hcov := hscores),
      Attention.weights_eq_leftFold_real, Attention.weightedValues_eq_leftFold_real,
      Attention.online_eq_leftFold_real]

/-- Over `ℝ`, a projection of multi-head attention in every order is the left fold's. -/
theorem MultiheadAttention.project_eq_leftFold_real {n inDim outDim : Nat}
    (weight : Tensor ℝ [outDim, inDim]) (x : Tensor ℝ [n, inDim]) :
    MultiheadAttention.project weight x order = MultiheadAttention.project weight x := by
  simp only [MultiheadAttention.project, Linear.batchForward_eq_leftFold_real]

/-- Over `ℝ`, multi-head attention is the left fold's at every order of its projections, its
denominators and its value products, and at every order of its score products that covers the
head width. -/
theorem MultiheadAttention.forward_eq_leftFold_real {numHeads dModel headDim nQ nK : Nat}
    (mha : MultiheadAttention ℝ numHeads dModel headDim) (query : Tensor ℝ [nQ, dModel])
    (keyValue : Tensor ℝ [nK, dModel]) (mask : Option (Tensor Bool [nQ, nK])) (scale : ℝ)
    (projectionOrder denominatorOrder valueOrder : ReduceOrder) {scoreOrder : ReduceOrder}
    (hscores : scoreOrder.Covers headDim) :
    MultiheadAttention.forward mha query keyValue mask scale projectionOrder scoreOrder
        denominatorOrder valueOrder =
      MultiheadAttention.forward mha query keyValue mask scale := by
  simp only [MultiheadAttention.forward, MultiheadAttention.project_eq_leftFold_real,
    Tensor.scaledDotProductAttention_eq_leftFold_real (hscores := hscores)]

/-! ## Losses -/

/-- Over `ℝ`, the reduction of loss terms in every order is the left fold's. -/
theorem Loss.Reduction.reduce_eq_leftFold_real (reduction : Loss.Reduction) (terms : Tensor ℝ s) :
    reduction.reduce terms order = reduction.reduce terms := by
  cases reduction <;> simp only [Loss.Reduction.reduce, Tensor.sum_eq_leftFold_real]

/-- Over `ℝ`, the weighted log-probabilities of one class vector in every order are the left
fold's. -/
theorem Loss.CrossEntropy.vectorTerms_eq_leftFold_real {n : Nat} (logits target : Tensor ℝ [n])
    (normalizer : LogSoftmax.Normalizer) :
    Loss.CrossEntropy.vectorTerms logits target normalizer order =
      Loss.CrossEntropy.vectorTerms logits target normalizer := by
  unfold Loss.CrossEntropy.vectorTerms
  split <;> simp only [LogSoftmax.Normalizer.vec_eq_leftFold_real]

/-- Over `ℝ`, the weighted log-probabilities of the final-axis vectors in every order are the left
fold's. -/
theorem Loss.CrossEntropy.innermostTerms_eq_leftFold_real (logits target : Tensor ℝ s)
    (normalizer : LogSoftmax.Normalizer) :
    Loss.CrossEntropy.innermostTerms logits target normalizer order =
      Loss.CrossEntropy.innermostTerms logits target normalizer := by
  induction s with
  | scalar => rfl
  | dim n inner ih =>
    cases inner with
    | scalar => exact Loss.CrossEntropy.vectorTerms_eq_leftFold_real logits target normalizer
    | dim m rest =>
      show Tensor.stackLeading (fun i => Loss.CrossEntropy.innermostTerms (Tensor.unstack logits i)
          (Tensor.unstack target i) normalizer order) =
        Tensor.stackLeading fun i => Loss.CrossEntropy.innermostTerms (Tensor.unstack logits i)
          (Tensor.unstack target i) normalizer
      simp only [ih]

/-- Over `ℝ`, the weighted log-probabilities with the classes along an axis in every order are the
left fold's. -/
theorem Loss.CrossEntropy.terms_eq_leftFold_real (dim : Fin s.rank) (logits target : Tensor ℝ s) :
    Loss.CrossEntropy.terms dim logits target order =
      Loss.CrossEntropy.terms dim logits target := by
  simp only [Loss.CrossEntropy.terms, Loss.CrossEntropy.innermostTerms_eq_leftFold_real]

/-- Over `ℝ`, the cross-entropy in every pair of orders is the left fold's. -/
theorem Tensor.crossEntropy_eq_leftFold_real (input : Loss.CrossEntropy.InputKind ℝ)
    (x target : Tensor ℝ s) (dim : Fin s.rank) (reduction : Loss.Reduction)
    (denominatorOrder : ReduceOrder) :
    crossEntropy input x target dim reduction denominatorOrder order =
      crossEntropy input x target dim reduction := by
  cases input <;> simp only [crossEntropy, Tensor.sum_eq_leftFold_real,
    Loss.CrossEntropy.terms_eq_leftFold_real]

/-- Over `ℝ`, the distillation loss in every pair of orders is the left fold's. -/
theorem Tensor.distillLoss_eq_leftFold_real (dim : Fin s.rank) (student teacher : Tensor ℝ s)
    (reduction : Loss.Reduction) (denominatorOrder : ReduceOrder) :
    distillLoss dim student teacher reduction denominatorOrder order =
      distillLoss dim student teacher reduction := by
  simp only [distillLoss, Tensor.softmax_eq_leftFold_real, Tensor.logSoftmax_eq_leftFold_real,
    Loss.CrossEntropy.innermostTerms_eq_leftFold_real, Tensor.sum_eq_leftFold_real]

/-- Over `ℝ`, the cosine loss of a pair of fibers in every order is the left fold's. -/
theorem Loss.Cosine.fiberLoss_eq_leftFold_real (predicted target : Tensor ℝ s) (epsilon : ℝ) :
    Loss.Cosine.fiberLoss predicted target epsilon order =
      Loss.Cosine.fiberLoss predicted target epsilon := by
  simp only [Loss.Cosine.fiberLoss, Loss.Cosine.normFactors, Tensor.sum_eq_leftFold_real]

end TorchLean
