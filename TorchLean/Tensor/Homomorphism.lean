/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Window.Conv

/-!
# Maps of scalars that commute with the layers

A map `f` of scalars with `f 0 = 0`, `f (a + b) = f a + f b` and `f (a * b) = f a * f b` commutes
with every tensor operation built from zero, sums and products in one fixed order: a contraction
(`map_contract`), a batched matrix product (`map_batchMatmul`), a linear layer
(`map_linearBatchForward`) and a convolution (`map_conv`). Any map commutes with the operations
that only move entries: a broadcast, a permutation, a slice, a reversal, a padding and a
concatenation. `map_reduce` states it for a reduction whose step and seed the map carries over. No
algebraic law of either scalar is needed, so the source can be a type of expressions and `f` their
evaluation.
-/

@[expose] public section

namespace TorchLean.Tensor

variable {α β : Type} [Storage α] [Storage β]

/-- A map of scalars commutes with a broadcast. -/
theorem map_broadcast (f : α → β) {s t : Shape} (x : Tensor α s) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) :
    map f (broadcast x t dims h) = broadcast (map f x) t dims h :=
  map_pull f _ x

/-- A map of scalars commutes with a permutation of the axes. -/
theorem map_permute (f : α → β) {s : Shape} (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank))
    (out : Shape) (hout : out = s.permute σ) :
    map f (permute x σ out hout) = permute (map f x) σ out hout :=
  map_pull f _ x

/-- A map of scalars commutes with a slice. -/
theorem map_slice (f : α → β) {s : Shape} (x : Tensor α s) (dims : List (Fin s.rank))
    (starts stops steps : List Nat) (h : Shape.SliceValid s dims starts stops steps) :
    map f (slice x dims starts stops steps h) = slice (map f x) dims starts stops steps h :=
  map_pull f _ x

/-- A map of scalars commutes with a reversal of axes. -/
theorem map_flip (f : α → β) {s : Shape} (x : Tensor α s) (dims : List (Fin s.rank)) :
    map f (flip x dims) = flip (map f x) dims :=
  map_pull f _ x

/-- A map of scalars commutes with a padding, whose value it maps. -/
theorem map_pad (f : α → β) {s : Shape} (x : Tensor α s) (low high interior : Fin s.rank → Nat)
    (value : α) :
    map f (pad x low high interior value) = pad (map f x) low high interior (f value) := by
  refine Tensor.ext fun c => ?_
  rw [map_apply, pad_apply, pad_apply]
  split
  · rw [map_apply]
  · rfl

/-- A map of scalars that carries the step and the seed of a reduction to those at its target
commutes with the reduction. -/
theorem map_reduce {op : ReduceOp} [ReduceOp.Scalar op α] [ReduceOp.Scalar op β] (f : α → β)
    (step : ∀ a b, f (ReduceOp.Scalar.step (op := op) a b) =
      ReduceOp.Scalar.step (op := op) (f a) (f b))
    (seed : ReduceOp.Scalar.seed (op := op) (α := β) = (ReduceOp.Scalar.seed (op := op)).map f)
    {s : Shape} (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (h' : (ReduceOp.Scalar.seed (op := op) (α := β)).isNone → ∀ d ∈ dims, 0 < s.extent d) :
    map f (reduce op x dims keepdim h) = reduce op (map f x) dims keepdim h' := by
  refine Tensor.ext fun o => ?_
  rw [map_apply]
  refine (congrArg f (get_ofCoordFn _ o)).trans (Eq.trans ?_ (get_ofCoordFn _ o).symm)
  dsimp only
  split <;> split
  · next a ha b hb =>
    rw [ha, hb] at seed
    cases seed
    refine (List.foldl_hom f fun c i => ?_).symm
    rw [step, map_apply]
  · next a ha hb =>
    rw [ha, hb] at seed
    cases seed
  · next ha b hb =>
    rw [ha, hb] at seed
    cases seed
  · rw [map_apply]
    refine (List.foldl_hom f fun c i => ?_).symm
    rw [step, map_apply]

/-- A map of scalars commutes with a concatenation. -/
theorem map_cat (f : α → β) {s : Shape} {k : Nat} (dim : Fin s.rank) (sizes : Fin k → Nat)
    (xs : (i : Fin k) → Tensor α (s.set dim (sizes i))) (out : Shape)
    (hout : out = s.set dim (∑ i, sizes i)) :
    map f (cat dim sizes xs out hout) = cat dim sizes (fun i => map f (xs i)) out hout := by
  refine Tensor.ext fun c => ?_
  simp only [map_apply, cat_apply]

/-- A map of scalars that commutes with the block map commutes with its lift to a leading shape. -/
theorem map_mapLeading {γ δ : Type} [Storage γ] [Storage δ] (f : α → β) (g : γ → δ)
    {inShape outShape : Shape} {F : Tensor α inShape → Tensor γ outShape}
    {G : Tensor β inShape → Tensor δ outShape} (h : ∀ x, map g (F x) = G (map f x)) :
    ∀ (leading : Shape) (x : Tensor α (leading ++ inShape)),
      map g (mapLeading leading F x) = mapLeading leading G (map f x)
  | .scalar, x => h x
  | .dim n rest, x => by
      rw [mapLeading_dim, mapLeading_dim, map_stackLeading]
      congr 1
      funext i
      rw [map_mapLeading f g h rest]
      rw [unstack_map]

variable [Add α] [Mul α] [Zero α] [Add β] [Mul β] [Zero β] (f : α → β) (zero : f 0 = 0)
  (add : ∀ a b, f (a + b) = f a + f b) (mul : ∀ a b, f (a * b) = f a * f b)

include zero add mul

omit [Storage α] [Storage β] in
/-- The left fold of a sum of products under a map that keeps zero, sums and products. -/
theorem foldl_add_mul_hom {ι : Type} (a b : ι → α) (l : List ι) :
    f (l.foldl (fun acc i => acc + a i * b i) 0) =
      l.foldl (fun acc i => acc + f (a i) * f (b i)) 0 := by
  rw [← zero]
  refine (List.foldl_hom f fun acc i => ?_).symm
  rw [add, mul]

/-- A map of scalars that keeps zero, sums and products commutes with a contraction. -/
theorem map_contract {s t : Shape} (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims) :
    map f (contract x y dims batchDims out h hout) =
      contract (map f x) (map f y) dims batchDims out h hout := by
  refine Tensor.ext fun o => ?_
  simp only [map_apply, contract_apply]
  exact foldl_add_mul_hom f zero add mul _ _ _

/-- A map of scalars that keeps zero, sums and products commutes with a batched matrix product. -/
theorem map_matmulCommonBatch {batch : Shape} {m n p : Nat} (A : Tensor α (batch ++ [m, n]))
    (B : Tensor α (batch ++ [n, p])) :
    map f (matmulCommonBatch A B) = matmulCommonBatch (map f A) (map f B) := by
  refine Tensor.ext fun o => ?_
  simp only [map_apply, matmulCommonBatch_apply]
  exact foldl_add_mul_hom f zero add mul _ _ _

/-- A map of scalars that keeps zero, sums and products commutes with a batched matrix product whose
batch prefixes broadcast. -/
theorem map_batchMatmul {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (A : Tensor α (batchA ++ [m, n])) (B : Tensor α (batchB ++ [n, p])) :
    map f (batchMatmul broadcastA broadcastB A B) =
      batchMatmul broadcastA broadcastB (map f A) (map f B) := by
  simp only [batchMatmul, map_matmulCommonBatch f zero add mul, map_broadcast]

/-- A map of scalars that keeps zero, sums and products commutes with a linear layer over any
leading shape. -/
theorem map_linearBatchForward (leading : Shape) {n m : Nat} (layer : Linear α n m)
    (x : Tensor α (leading ++ [n])) :
    map f (Linear.batchForward leading layer x) =
      Linear.batchForward leading (layer.map f) (map f x) := by
  refine map_mapLeading f f (fun y => ?_) leading x
  refine Tensor.ext fun o => ?_
  simp only [Linear.forward, Linear.map, map_apply, add_apply, add,
    ← map_contract f zero add mul]

omit [Add α] [Mul α] [Add β] [Mul β] add mul in
/-- A map of scalars that keeps zero commutes with the read of an input under a window. -/
theorem map_convInput {s t : Shape} (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    f (convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o k) =
      convInput (map f x) dims stride padLow padHigh inputDilation dilation groups batchGroups o
        k := by
  unfold convInput
  split
  · exact zero
  · rw [map_apply]

/-- A map of scalars that keeps zero, sums and products commutes with a convolution. -/
theorem map_conv {s t : Shape} (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    map f (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid) =
      conv (map f x) (map f w) dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid := by
  refine Tensor.ext fun o => ?_
  simp only [map_apply, conv_apply]
  rw [foldl_add_mul_hom f zero add mul]
  simp only [map_convInput f zero]

end TorchLean.Tensor
