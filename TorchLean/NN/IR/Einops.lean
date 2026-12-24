/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program.Ops.Pure
public import TorchLean.Tensor.Einops.Ops.Transform
public import TorchLean.Tensor.Einops.Ops.Einsum
public import TorchLean.Tensor.Einops.Ops.Pack

/-!
# Einops in models

`nn.einops` runs a checked einops plan inside a model (`TorchLean.Program`) as the registered
operators of its lowering (`TorchLean.Tensor.Einops.Ops`), each one call of `Ops.apply`. So an
einops pattern in a model is recorded like any other operator: on the eager tape and the CUDA
tape, in the typed graph, and by the verifier recorder (`TorchLean.IR.record`) into a graph of
registered operators (`IR.Graph`), from which the PyTorch and StableHLO exporters, CROWN and the
roundoff rules read it. Nothing here is a new operator. A step that would move nothing is not
recorded (`permuteAxes`, `broadcastAxes`, `broadcastSameRank`).

* `rearrange`: `Op.reshape`, `Op.permute`, `Op.reshape`.
* `expand`: `Op.reshape`, `Op.permute`, `Op.broadcast`, `Op.reshape`.
* `reduce op`: `Op.reshape`, `Op.reduce op` in the order `order`, `Op.permute`, `Op.reshape`;
  `mean` the same with `Op.mean`.
* `einsum`: each operand read at its labels by a same-rank `Op.broadcast` and an `Op.permute`, or
  one `Op.gather` with a constant index tensor at a repeated label; the operands multiplied with
  `Op.mul` into a broadcast constant one in source order; then `Op.permute`, or one
  `Op.contract` of the product of the operands before the last with the last, over the contracted
  labels in the order `order`, and `Op.permute`.
* `pack`: an `Op.reshape` of each component and one `Op.cat`; `unpack k`: `Op.slice` and
  `Op.reshape`.

Under the pure interpreter each is the lowering's `Tensor` program, and so the einops denotation:
`rearrange_pure`, `expand_pure`, `reduce_pure` with `reduce_pure_sum` and `reduce_pure_max`,
`mean_pure`, `einsum_pure` with `einsum_pure_eq_denoteEinsum`, `pack_pure` and `unpack_pure`,
for every scalar with a `Context` and every checked plan.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open TorchLean.Einops
open TorchLean.Einops.OpTable

namespace nn.einops

variable {α : Type} [Storage α] [Context α]

section
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-! ## Moves that skip identity copies -/

/-- `x` at the axes `dst`, a reordering of `src`: one `Op.permute`, and `x` itself when the lists
are equal. -/
def permuteAxes {ι : Type} [BEq ι] [LawfulBEq ι] (len : ι → Nat) {src dst : List ι}
    (hs : src.Nodup) (hp : dst.Perm src) (x : Ops.Ref (m := m) (α := α) (src.map len)) :
    m (Ops.Ref (m := m) (α := α) (dst.map len)) :=
  if h : src == dst then pure (Ops.Ref.cast (congrArg (List.map len) (eq_of_beq h)) x)
  else Ops.apply (m := m) (α := α)
    (Op.permute (axisPerm len hs hp) _ (permute_axisPerm_shape len hs hp)) (x, ())

/-- `x` at the axes `dst`, of which `src` is a sublist: one `Op.broadcast`, and `x` itself when
the lists are equal. -/
def broadcastAxes {ι : Type} [BEq ι] [LawfulBEq ι] (len : ι → Nat) {src dst : List ι}
    (hsub : src.Sublist dst) (hd : dst.Nodup) (x : Ops.Ref (m := m) (α := α) (src.map len)) :
    m (Ops.Ref (m := m) (α := α) (dst.map len)) :=
  if h : src == dst then pure (Ops.Ref.cast (congrArg (List.map len) (eq_of_beq h)) x)
  else Ops.apply (m := m) (α := α)
    (Op.broadcast (placement len fun _ ha => hsub.subset ha) (broadcastDims_placement len hsub hd))
    (x, ())

/-- `x` broadcast to `t` at the same rank: one `Op.broadcast`, and `x` itself when the shapes are
equal. -/
def broadcastSameRank {s t : Shape} (h : List.Forall₂ (fun a b => a = b ∨ a = 1) s t)
    (x : Ops.Ref (m := m) (α := α) s) : m (Ops.Ref (m := m) (α := α) t) :=
  if hst : s == t then pure (Ops.Ref.cast (eq_of_beq hst) x)
  else Ops.apply (m := m) (α := α) (Op.broadcast _ (Shape.BroadcastDims.sameRank h)) (x, ())

/-! ## Rearrange, expand and reduce -/

/-- A checked rearrange as `Op.reshape`, `Op.permute` and `Op.reshape`. -/
def rearrange (checked : Transform .rearrange)
    (x : Ops.Ref (m := m) (α := α) checked.plan.normalized.inputShape) :
    m (Ops.Ref (m := m) (α := α) checked.plan.outputShape) := do
  let y ← Ops.apply (m := m) (α := α) (Op.reshape checked.input_size_eq_elementary) (x, ())
  let z ← permuteAxes (m := m) (α := α) checked.plan.axisLength
    checked.plan.valid_normalized.inputAxes_nodup checked.outputAxes_perm_of_rearrange y
  Ops.apply (m := m) (α := α) (Op.reshape checked.elementary_output_size_eq) (z, ())

/-- A checked expand as `Op.reshape`, `Op.permute`, `Op.broadcast` and `Op.reshape`. -/
def expand (checked : Transform .expand)
    (x : Ops.Ref (m := m) (α := α) checked.plan.normalized.inputShape) :
    m (Ops.Ref (m := m) (α := α) checked.plan.outputShape) := do
  let y ← Ops.apply (m := m) (α := α) (Op.reshape checked.input_size_eq_elementary) (x, ())
  let z ← permuteAxes (m := m) (α := α) checked.plan.axisLength
    checked.plan.valid_normalized.inputAxes_nodup
    (perm_kept checked.plan.valid_normalized.outputAxes_nodup
      checked.plan.valid_normalized.inputAxes_nodup checked.input_subset_of_expand).symm y
  let w ← broadcastAxes (m := m) (α := α) checked.plan.axisLength List.filter_sublist
    checked.plan.valid_normalized.outputAxes_nodup z
  Ops.apply (m := m) (α := α) (Op.reshape checked.elementary_output_size_eq) (w, ())

/-- The premise of `Op.reduce` for a reduction over the removed axes of a checked plan: a maximum or
minimum needs nonempty fibers. -/
theorem reduce_extent_pos (op : ReduceOp) (checked : Transform .reduce)
    (h : op = .max ∨ op = .min → 0 < checked.reductionFiberSize) :
    op = .max ∨ op = .min →
      ∀ d ∈ positions checked.plan.axisLength checked.plan.normalized.inputAxes
          (fun a => !checked.plan.normalized.outputAxes.contains a),
        0 < Shape.extent (checked.plan.normalized.inputAxes.map checked.plan.axisLength) d :=
  fun hop => extent_pos_of_reductionFiberSize_pos checked (h hop)

/-- A checked reduction as `Op.reshape`, `Op.reduce op` over the removed axes in the order `order`,
`Op.permute` of the kept axes and `Op.reshape`. -/
def reduce (op : ReduceOp) (checked : Transform .reduce)
    (h : op = .max ∨ op = .min → 0 < checked.reductionFiberSize)
    (x : Ops.Ref (m := m) (α := α) checked.plan.normalized.inputShape)
    (order : ReduceOrder := .leftFold) :
    m (Ops.Ref (m := m) (α := α) checked.plan.outputShape) := do
  let y ← Ops.apply (m := m) (α := α) (Op.reshape checked.input_size_eq_elementary) (x, ())
  let r ← Ops.apply (m := m) (α := α) (Op.reduce op _ false (reduce_extent_pos op checked h) order)
    (y, ())
  let z ← permuteAxes (m := m) (α := α) checked.plan.axisLength
    (checked.plan.valid_normalized.inputAxes_nodup.filter _)
    (perm_kept checked.plan.valid_normalized.inputAxes_nodup
      checked.plan.valid_normalized.outputAxes_nodup checked.output_subset_of_reduce)
    (Ops.Ref.cast (reduce_positions _ _ fun a => checked.plan.normalized.outputAxes.contains a) r)
  Ops.apply (m := m) (α := α) (Op.reshape checked.elementary_output_size_eq) (z, ())

/-- A checked mean as `Op.reshape`, `Op.mean` over the removed axes in the order `order`,
`Op.permute` of the kept axes and `Op.reshape`. -/
def mean (checked : Transform .reduce)
    (x : Ops.Ref (m := m) (α := α) checked.plan.normalized.inputShape)
    (order : ReduceOrder := .leftFold) :
    m (Ops.Ref (m := m) (α := α) checked.plan.outputShape) := do
  let y ← Ops.apply (m := m) (α := α) (Op.reshape checked.input_size_eq_elementary) (x, ())
  let r ← Ops.apply (m := m) (α := α) (Op.mean _ false order) (y, ())
  let z ← permuteAxes (m := m) (α := α) checked.plan.axisLength
    (checked.plan.valid_normalized.inputAxes_nodup.filter _)
    (perm_kept checked.plan.valid_normalized.inputAxes_nodup
      checked.plan.valid_normalized.outputAxes_nodup checked.output_subset_of_reduce)
    (Ops.Ref.cast (reduce_positions _ _ fun a => checked.plan.normalized.outputAxes.contains a) r)
  Ops.apply (m := m) (α := α) (Op.reshape checked.elementary_output_size_eq) (z, ())

/-! ## Einsum -/

/-- Operand `k` of a checked einsum read at its labels: a same-rank `Op.broadcast`, then
`Op.permute` when its labels are distinct, and one `Op.gather` otherwise. -/
def operand (checked : Einops.Einsum) (k : Fin checked.inputShapes.length)
    (x : Ops.Ref (m := m) (α := α) (checked.inputShapes.get k)) :
    m (Ops.Ref (m := m) (α := α)
      ((Einsum.operandLabels checked k).map checked.axisLength)) := do
  let y ← broadcastSameRank (m := m) (α := α) (checked.operand_shape_broadcastable k) x
  if hnd : (checked.operandAxes k).Nodup then
    permuteAxes (m := m) (α := α) checked.axisLength hnd
      (perm_kept checked.globalAxes_nodup hnd fun _ ha =>
        checked.operandAxes_subset_globalAxes k ha).symm y
  else do
    let g ← Ops.apply (m := m) (α := α)
      (Op.gather _ [] (Einsum.gatherValid checked k))
      (y, Ops.dataConst (m := m) (α := α)
        (Tensor.map (Port.IndexTuple.ofAxisTuple _ _) (Einsum.diagonalIndex checked k)), ())
    pure (Ops.Ref.cast (Einsum.gather_shape checked k).symm g)

/-- The ordered product of the operands before operand `j`, at their labels: a constant one, then
each operand in turn, with `Op.mul` of the product so far and the operand, both broadcast to the
labels so far. -/
def product (checked : Einops.Einsum)
    (xs : (k : Fin checked.inputShapes.length) →
      Ops.Ref (m := m) (α := α) (checked.inputShapes.get k)) :
    (j : Nat) → j ≤ checked.inputShapes.length →
      m (Ops.Ref (m := m) (α := α) ((Einsum.prefixAxes checked j).map checked.axisLength))
  | 0, _ => Ops.const (m := m) (α := α) (Tensor.full _ 1)
  | j + 1, h => do
      let p ← product checked xs j (Nat.le_of_succ_le h)
      let p' ← broadcastAxes (m := m) (α := α) checked.axisLength
        (Einsum.prefixAxes_sublist checked j) (Einsum.prefixAxes_nodup checked _) p
      let y ← operand checked ⟨j, h⟩ (xs ⟨j, h⟩)
      let y' ← broadcastAxes (m := m) (α := α) checked.axisLength
        (Einsum.operandLabels_sublist checked ⟨j, h⟩) (Einsum.prefixAxes_nodup checked _) y
      Ops.apply (m := m) (α := α) Op.mul (p', y', ())

/-- A checked einsum: the ordered product of all operands and `Op.permute` into the output order
when no label is contracted, and otherwise one `Op.contract`, in the order `order`, of the ordered
product of the operands before the last with the last operand over the contracted labels, and
`Op.permute` into the output order. -/
def einsum (checked : Einops.Einsum)
    (xs : (k : Fin checked.inputShapes.length) →
      Ops.Ref (m := m) (α := α) (checked.inputShapes.get k))
    (order : ReduceOrder := .leftFold) :
    m (Ops.Ref (m := m) (α := α) checked.outputShape) :=
  if hc : checked.contractedAxes = [] then do
    let p ← product checked xs _ le_rfl
    permuteAxes (m := m) (α := α) checked.axisLength (Einsum.prefixAxes_nodup checked _)
      (Einsum.outputAxes_perm_prefixAxes checked hc) p
  else do
    let k := Einsum.last checked hc
    let p ← product checked xs _ (Nat.sub_le _ 1)
    let x ← broadcastAxes (m := m) (α := α) checked.axisLength
      (Einsum.prefixAxes_sublist_left checked k) (Einsum.leftLabels_nodup checked k) p
    let y ← operand checked k (xs k)
    let y' ← broadcastAxes (m := m) (α := α) checked.axisLength
      (Einsum.operandLabels_sublist_right checked k) (Einsum.rightLabels_nodup checked k) y
    let z ← Ops.apply (m := m) (α := α)
      (Op.contract _ _ (contractValid checked.axisLength (Einsum.leftLabels_nodup checked k)
        (Einsum.contractedAxes_nodup checked) (Einsum.contracted_subset_left checked
          (Einsum.last_succ checked hc)) (Einsum.contracted_subset_right checked
          (Einsum.last_succ checked hc))) order) (x, y', ())
    permuteAxes (m := m) (α := α) checked.axisLength
      (nodup_contractOut (Einsum.leftLabels_nodup checked k) (Einsum.rightLabels_nodup checked k))
      (Einsum.outputAxes_perm_contractOut checked (Einsum.last_succ checked hc))
      (Ops.Ref.cast (contract_shape checked.axisLength (Einsum.leftLabels_nodup checked k)
        (Einsum.rightLabels_nodup checked k) _ _).symm z)

/-! ## Pack and unpack -/

/-- The components `k` of `l` reshaped to their segments, as the arguments of `Op.cat`. -/
def segments (checked : Einops.Pack)
    (xs : (k : Fin checked.inputShapes.length) →
      Ops.Ref (m := m) (α := α) (checked.inputShapes.get k)) :
    (l : List (Fin checked.inputShapes.length)) →
      m (Port.Args (Ops.Ref (m := m) (α := α))
        (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α))
        ((l.map (Pack.size checked)).map fun n =>
          Op.Element.scalar.port .value (checked.packedShape.set (Pack.axis checked) n))
        (Ops.DataRef (m := m) (α := α)))
  | [] => pure ()
  | k :: l => do
      let y ← Ops.apply (m := m) (α := α) (Op.reshape (checked.input_size_eq_segment k)) (xs k, ())
      let ys ← segments checked xs l
      pure (Ops.Ref.cast (Pack.set_axis checked _).symm y, ys)

/-- A checked pack as one `Op.reshape` of each component to its segment and one `Op.cat` along
the packed axis. -/
def pack (checked : Einops.Pack)
    (xs : (k : Fin checked.inputShapes.length) →
      Ops.Ref (m := m) (α := α) (checked.inputShapes.get k)) :
    m (Ops.Ref (m := m) (α := α) checked.packedShape) := do
  let ys ← segments checked xs (List.finRange _)
  let z ← Ops.apply (m := m) (α := α)
    (Op.cat (s := checked.packedShape) (Pack.axis checked)
      ((List.finRange checked.inputShapes.length).map (Pack.size checked))) ys
  pure (Ops.Ref.cast (Pack.pack_shape_list checked).symm z)

/-- Component `k` of a checked unpack as `Op.slice` of its segment of the packed axis and
`Op.reshape` to the component's shape. -/
def unpack (checked : Einops.Pack) (k : Fin checked.inputShapes.length)
    (x : Ops.Ref (m := m) (α := α) checked.packedShape) :
    m (Ops.Ref (m := m) (α := α) (checked.inputShapes.get k)) := do
  let y ← Ops.apply (m := m) (α := α) (Op.slice _ _ _ _ (Pack.sliceValid checked k)) (x, ())
  Ops.apply (m := m) (α := α) (Op.reshape (Pack.slice_size checked k)) (y, ())

end

/-! ## Under the pure interpreter -/

/-- Under the pure interpreter `permuteAxes` is the lowering's `permuteAxes`. -/
theorem permuteAxes_pure {ι : Type} [BEq ι] [LawfulBEq ι] (len : ι → Nat) {src dst : List ι}
    (hs : src.Nodup) (hp : dst.Perm src) (x : Tensor α (src.map len)) :
    permuteAxes (m := Id) (α := α) len hs hp x = OpTable.permuteAxes len hs hp x := by
  unfold permuteAxes OpTable.permuteAxes
  split <;> rfl

/-- Under the pure interpreter `broadcastAxes` is the lowering's `broadcastAxes`. -/
theorem broadcastAxes_pure {ι : Type} [BEq ι] [LawfulBEq ι] (len : ι → Nat) {src dst : List ι}
    (hsub : src.Sublist dst) (hd : dst.Nodup) (x : Tensor α (src.map len)) :
    broadcastAxes (m := Id) (α := α) len hsub hd x = OpTable.broadcastAxes len hsub hd x := by
  unfold broadcastAxes OpTable.broadcastAxes
  split <;> rfl

/-- Under the pure interpreter `broadcastSameRank` is the lowering's `broadcastSameRank`. -/
theorem broadcastSameRank_pure {s t : Shape} (h : List.Forall₂ (fun a b => a = b ∨ a = 1) s t)
    (x : Tensor α s) :
    broadcastSameRank (m := Id) (α := α) h x = OpTable.broadcastSameRank h x := by
  unfold broadcastSameRank OpTable.broadcastSameRank
  split <;> rfl

/-- Under the pure interpreter a checked rearrange is the lowering's program. -/
theorem rearrange_pure (checked : Transform .rearrange) (x : checked.InputTensor α) :
    rearrange (m := Id) (α := α) checked x = OpTable.rearrange checked x := by
  simp only [rearrange, OpTable.rearrange, bind, permuteAxes_pure]
  rfl

/-- Under the pure interpreter a checked expand is the lowering's program. -/
theorem expand_pure (checked : Transform .expand) (x : checked.InputTensor α) :
    expand (m := Id) (α := α) checked x = OpTable.expand checked x := by
  simp only [expand, OpTable.expand, bind, permuteAxes_pure, broadcastAxes_pure]
  rfl

/-- Under the pure interpreter a checked reduction is the lowering's program with the scalar
operation of `op`. -/
theorem reduce_pure (op : ReduceOp) (checked : Transform .reduce)
    (h : op = .max ∨ op = .min → 0 < checked.reductionFiberSize) (x : checked.InputTensor α)
    (order : ReduceOrder) :
    reduce (m := Id) (α := α) op checked h x order =
      match op, h with
      | .sum, _ => OpTable.reduce .sum checked x (by simp) order
      | .prod, _ => OpTable.reduce .prod checked x (by simp) order
      | .max, h => OpTable.reduce .max checked x (fun _ => h (.inl rfl)) order
      | .min, h => OpTable.reduce .min checked x (fun _ => h (.inr rfl)) order := by
  cases op <;>
  · simp only [reduce, OpTable.reduce, reduceAxes, bind, permuteAxes_pure]
    rfl

/-- Under the pure interpreter a checked sum is its ordered denotation, the fold of `+` from zero
over each fiber in row-major order. -/
theorem reduce_pure_sum (checked : Transform .reduce) (h) (x : checked.InputTensor α) :
    reduce (m := Id) (α := α) .sum checked h x =
      Semantics.denoteOrderedReduce (· + ·) 0 (fun total _ => total) checked x :=
  (reduce_pure .sum checked h x .leftFold).trans
    (OpTable.reduce_eq_denoteOrderedReduce .sum checked x _ rfl)

/-- Under the pure interpreter a checked maximum over nonempty fibers is its ordered denotation,
the fold of `Context.maximum` from the first entry of each fiber in row-major order. -/
theorem reduce_pure_max (checked : Transform .reduce) (h) (x : checked.InputTensor α)
    (hpos : 0 < checked.reductionFiberSize) :
    reduce (m := Id) (α := α) .max checked h x =
      Semantics.denoteOrderedReduceNonempty Context.maximum checked hpos x :=
  (reduce_pure .max checked h x .leftFold).trans
    (OpTable.reduce_eq_denoteOrderedReduceNonempty .max checked x _ rfl hpos)

/-- Under the pure interpreter a checked mean is the lowering's program. -/
theorem mean_pure (checked : Transform .reduce) (x : checked.InputTensor α) (order : ReduceOrder) :
    mean (m := Id) (α := α) checked x order = OpTable.mean checked x order := by
  simp only [mean, OpTable.mean, bind, permuteAxes_pure]
  rfl

/-- Under the pure interpreter an operand read at its labels is the lowering's read. -/
theorem operand_pure (checked : Einops.Einsum) (k : Fin checked.inputShapes.length)
    (x : Tensor α (checked.inputShapes.get k)) :
    operand (m := Id) (α := α) checked k x = OpTable.Einsum.operand checked k x := by
  unfold operand OpTable.Einsum.operand
  simp only [bind, broadcastSameRank_pure]
  by_cases hnd : (checked.operandAxes k).Nodup
  · rw [dite_eq_left hnd, dite_eq_left hnd, permuteAxes_pure]
  · rw [dite_eq_right hnd, dite_eq_right hnd]
    apply Tensor.ext
    intro g
    change Tensor.get (Tensor.castShape (Tensor.gather (OpTable.broadcastSameRank
        (checked.operand_shape_broadcastable k) x) _ []
        (Tensor.map (Port.IndexTuple.toAxisTuple _ _)
          (Tensor.map (Port.IndexTuple.ofAxisTuple _ _) (Einsum.diagonalIndex checked k))) _
        (Einsum.gatherValid checked k)) (Einsum.gather_shape checked k).symm) g = _
    rw [Tensor.castShape_apply_reindex, Tensor.gather_apply, Tensor.gather_apply]
    simp only [Tensor.map_apply, Port.IndexTuple.toAxisTuple_ofAxisTuple,
      OpTable.reindexEq_reindexEq]

/-- Under the pure interpreter the ordered product of the operands before `j` is the lowering's. -/
theorem product_pure (checked : Einops.Einsum)
    (xs : (k : Fin checked.inputShapes.length) → Tensor α (checked.inputShapes.get k)) :
    (j : Nat) → (h : j ≤ checked.inputShapes.length) →
      product (m := Id) (α := α) checked xs j h = OpTable.Einsum.product checked xs j h
  | 0, _ => rfl
  | j + 1, h => by
      simp only [product, OpTable.Einsum.product, bind, broadcastAxes_pure, operand_pure,
        product_pure checked xs j (Nat.le_of_succ_le h)]
      rfl

/-- Under the pure interpreter a checked einsum is the lowering's program. -/
theorem einsum_pure (checked : Einops.Einsum)
    (xs : (k : Fin checked.inputShapes.length) → Tensor α (checked.inputShapes.get k))
    (order : ReduceOrder) :
    einsum (m := Id) (α := α) checked xs order = OpTable.Einsum.einsum checked xs order := by
  unfold einsum OpTable.Einsum.einsum
  by_cases hc : checked.contractedAxes = []
  · erw [dite_eq_left hc, dite_eq_left hc]
    simp only [bind, product_pure, permuteAxes_pure]
    rfl
  · erw [dite_eq_right hc, dite_eq_right hc]
    simp only [bind, product_pure, operand_pure, broadcastAxes_pure, permuteAxes_pure,
      contractAxes_eq_castShape]
    rfl

/-- Under the pure interpreter a checked einsum is its denotation. -/
theorem einsum_pure_eq_denoteEinsum (checked : Einops.Einsum)
    (xs : (k : Fin checked.inputShapes.length) → Tensor α (checked.inputShapes.get k)) :
    einsum (m := Id) (α := α) checked xs = Semantics.denoteEinsum checked xs :=
  (einsum_pure checked xs .leftFold).trans (OpTable.Einsum.einsum_eq_denoteEinsum checked xs)

/-- Under the pure interpreter, the entries of the part of segment `i` of the arguments of
`Op.cat` are those of its component. -/
theorem parts_segments (checked : Einops.Pack) (xs : checked.InputTensors α) :
    (l : List (Fin checked.inputShapes.length)) → (i : Fin (l.map (Pack.size checked)).length) →
      (c : Shape.Coord (checked.packedShape.set (Pack.axis checked)
        ((l.map (Pack.size checked)).get i))) →
      (show Tensor α _ from List.TProd.parts (fun n => Op.Element.scalar.port .value
          (checked.packedShape.set (Pack.axis checked) n)) (l.map (Pack.size checked))
          (Port.Args.values _ (segments (m := Id) (α := α) checked xs l)) i) c =
        Pack.component checked xs (l.get (i.cast (by simp))) (Shape.Coord.reindexEq (by simp) c)
  | [], i, _ => i.elim0
  | _ :: _, ⟨0, _⟩, c => by
      rw [Shape.Coord.reindexEq_self]
      rfl
  | _ :: l, ⟨j + 1, h⟩, c =>
      parts_segments checked xs l ⟨j, by simpa using h⟩ c

omit [Context α] in
/-- A concatenation read at a shape equal to its output is the concatenation at that shape. -/
theorem castShape_cat {s : Shape} {k : Nat} (dim : Fin s.rank) (sizes : Fin k → Nat)
    (xs : (i : Fin k) → Tensor α (s.set dim (sizes i))) {out out' : Shape}
    (h : out = s.set dim (∑ i, sizes i)) (e : out = out') :
    Tensor.castShape (Tensor.cat dim sizes xs out h) e = Tensor.cat dim sizes xs out' (e ▸ h) := by
  subst e
  rfl

/-- Under the pure interpreter a checked pack is the lowering's program. -/
theorem pack_pure (checked : Einops.Pack) (xs : checked.InputTensors α) :
    pack (m := Id) (α := α) checked xs = OpTable.pack checked xs := by
  simp only [pack, bind]
  refine (castShape_cat (h := by rw [← Fin.sum_univ_getElem]; rfl) _ _ _ _).trans ?_
  refine cat_eq_pack checked xs (by simp) _ (fun i => by simp) _ (fun i c => ?_) _
  refine (parts_segments checked xs (List.finRange _) i c).trans ?_
  have hk : (List.finRange checked.inputShapes.length).get (i.cast (by simp)) =
      i.cast (by simp) :=
    Fin.ext (by simp)
  generalize_proofs h₁ h₂ h₃ h₄
  revert h₂ h₄
  rw [hk]
  intro h₂ h₄
  rfl

/-- Under the pure interpreter component `k` of a checked unpack is the lowering's program. -/
theorem unpack_pure (checked : Einops.Pack) (k : Fin checked.inputShapes.length)
    (x : checked.OutputTensor α) :
    unpack (m := Id) (α := α) checked k x = OpTable.unpack checked x k :=
  rfl

end nn.einops

end TorchLean
