/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Ops.Contract
public import TorchLean.Tensor.Einops.Lowering.Einsum.Order
public import TorchLean.Tensor.Arithmetic

/-!
# Einsum on the operator table

A checked einsum is a program of operators of the table, written here with their `Tensor`
functions. Its labels are the global labels `G` of the pattern, each once in first-occurrence
order, and every intermediate tensor is at a sublist of `G`.

1. Operand `k` is read at its own labels in the order of `G` (`operand`): a same-rank
   `Tensor.broadcast` repeats its axes of extent one, then `Tensor.permute` puts its labels in the
   order of `G` when they are distinct, and one `Tensor.gather` reads the diagonal at a repeated
   label. A step that would move nothing is left out (`broadcastSameRank`, `permuteAxes`).
2. The operands before operand `j` are multiplied, in source order, into one tensor at their
   labels (`product`): a one, broadcast, times each operand broadcast to the labels so far
   (`Tensor.broadcast`, the elementwise product of `Op.mul`).
3. Without a contracted label the product of all operands is permuted into the output order.
   Otherwise the product of the operands before the last is contracted with the last operand over
   the contracted labels (`contractAxes`, one `Tensor.contract`), each first broadcast to the
   contracted labels of the other, and the result is permuted into the output order.

So a matrix product, a matrix-vector product and a batched product are one `Tensor.contract` each,
which compiled code runs as `Tensor.contractStrided` (`Tensor.contract_eq_contractStrided`). Every
contracted label is summed in that one contraction, after the products of each term are formed in
source order from one, so the program computes the ordered denotation bit for bit at every scalar
type. `einsum_apply` reads an entry in every reduction order, as `Lowering.einsum.contraction` of
the ordered products, and `einsum_eq_denoteEinsum` is the left fold: the program equals
`Semantics.denoteEinsum` for every scalar with `Add`, `Mul` and the literals zero and one, every
operand count, rank, repeated label and broadcast. With an associative and commutative addition
every order that covers the contracted coordinates gives the left fold (`einsum_eq_leftFold`). A
chain of pairwise contractions, which PyTorch uses for three operands or more, sums inside the
products: over a commutative semiring it is the same sum, at floats it rounds differently, so it is
not this program.

Compiled code runs the program as two flat loops, `einsumFast` (`einsum_eq_einsumFast`, every
checked einsum, scalar and order). `productWith` multiplies the operands before the last, in source
order from one, into one tensor at their labels, each operand read at the weighted index of its
label weights (`labelWeight`, `linearize_operandRead`), so a repeated label reads the diagonal and
an axis of extent one is broadcast with no gather or broadcast tensor. An output entry then sums in
the order, over the contracted coordinates, that product times the last operand, both read at the
base offset of the entry plus the offset of the contracted coordinate (`linearize_prefixRead`,
`linearize_inputOfGlobal`): the value `einsum_apply` gives it. Without a contracted label it is the
product of all operands read at the entry. The loops take their plans, the label weights and
offsets (`productWeights`, `contractionPlan`), from the caller, and these depend on the checked
einsum alone, so the plan of a term sealed as a constant is computed once per program.
-/

@[expose] public section

namespace TorchLean.Einops.OpTable

open Shape (Coord)

namespace Einsum

variable (checked : Einops.Einsum)

/-! ## Labels -/

/-- A label is global exactly when some operand has it. -/
theorem mem_globalAxes {a : EinsumAxis} :
    a ∈ checked.globalAxes ↔ ∃ k, a ∈ checked.operandAxes k := by
  constructor
  · intro ha
    obtain ⟨l, hl, hal⟩ := List.mem_flatten.mp (List.mem_eraseDups.mp ha)
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hl
    exact ⟨⟨i, lt_of_lt_of_eq hi checked.inputAxes_length⟩, hal⟩
  · rintro ⟨k, hk⟩
    exact checked.operandAxes_subset_globalAxes k hk

/-- The labels of operand `k`, each once, in the order of the global labels. -/
abbrev operandLabels (k : Fin checked.inputShapes.length) : List EinsumAxis :=
  kept checked.globalAxes (checked.operandAxes k)

/-- Every axis of operand `k` is one of its labels. -/
theorem operandAxes_subset_operandLabels (k : Fin checked.inputShapes.length) :
    ∀ a, a ∈ checked.operandAxes k → a ∈ operandLabels checked k :=
  fun _ ha => mem_kept.mpr ⟨checked.operandAxes_subset_globalAxes k ha, ha⟩

/-- The labels of the operands before operand `j`, each once, in the order of the global
labels. -/
def prefixAxes (j : Nat) : List EinsumAxis :=
  checked.globalAxes.filter fun a =>
    (List.finRange checked.inputShapes.length).any fun k =>
      decide (k.val < j) && (checked.operandAxes k).contains a

/-- A label is among those before operand `j` exactly when an operand before `j` has it. -/
theorem mem_prefixAxes {j : Nat} {a : EinsumAxis} :
    a ∈ prefixAxes checked j ↔ ∃ k : Fin checked.inputShapes.length, k.val < j ∧
      a ∈ checked.operandAxes k := by
  simp only [prefixAxes, List.mem_filter, List.any_eq_true, List.mem_finRange, true_and,
    Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem]
  exact ⟨fun h => h.2, fun h => ⟨(mem_globalAxes checked).mpr (h.elim fun k hk => ⟨k, hk.2⟩), h⟩⟩

/-- The labels before operand `j` are distinct. -/
theorem prefixAxes_nodup (j : Nat) : (prefixAxes checked j).Nodup :=
  checked.globalAxes_nodup.filter _

/-- The labels before operand `j` are among those before operand `j + 1`. -/
theorem prefixAxes_sublist (j : Nat) :
    (prefixAxes checked j).Sublist (prefixAxes checked (j + 1)) :=
  filter_sublist_filter fun a _ h => by
    simp only [List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h ⊢
    obtain ⟨k, hk, hj, ha⟩ := h
    exact ⟨k, hk, by omega, ha⟩

/-- The labels of operand `j` are among those before operand `j + 1`. -/
theorem operandLabels_sublist (k : Fin checked.inputShapes.length) :
    (operandLabels checked k).Sublist (prefixAxes checked (k.val + 1)) :=
  filter_sublist_filter fun a _ h => by
    simp only [List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨k, List.mem_finRange _, Nat.lt_succ_self _, h⟩

/-- The labels of the operands before operand `k` with the contracted labels of operand `k`: the
axes of the left side of the last contraction. -/
def leftLabels (k : Fin checked.inputShapes.length) : List EinsumAxis :=
  checked.globalAxes.filter fun a =>
    (prefixAxes checked k.val).contains a ||
      (checked.contractedAxes.contains a && (checked.operandAxes k).contains a)

/-- The labels of operand `k` with the contracted labels of the operands before it: the axes of the
right side of the last contraction. -/
def rightLabels (k : Fin checked.inputShapes.length) : List EinsumAxis :=
  checked.globalAxes.filter fun a =>
    (checked.operandAxes k).contains a ||
      (checked.contractedAxes.contains a && (prefixAxes checked k.val).contains a)

/-- The labels of the left side of the last contraction are distinct. -/
theorem leftLabels_nodup (k : Fin checked.inputShapes.length) : (leftLabels checked k).Nodup :=
  checked.globalAxes_nodup.filter _

/-- The labels of the right side of the last contraction are distinct. -/
theorem rightLabels_nodup (k : Fin checked.inputShapes.length) : (rightLabels checked k).Nodup :=
  checked.globalAxes_nodup.filter _

/-- The output shape is the shape of the output labels. -/
theorem outputShape_eq : checked.outputAxes.map checked.axisLength = checked.outputShape :=
  rfl

/-- The output tuple of an output coordinate, read at the shape of the output labels. -/
theorem coordEquiv_reindexEq_output (oc : Coord checked.outputShape) :
    AxisTuple.coordEquiv checked.axisLength checked.outputAxes
      (Coord.reindexEq (outputShape_eq checked).symm oc) = checked.outputCoordEquiv oc := by
  funext i
  apply Fin.ext
  rw [index_coordEquiv, Coord.index_reindexEq]
  exact (index_coordEquiv checked.axisLength checked.outputAxes oc i).symm

/-- The global coordinate of the denotation is `merged`. -/
theorem globalCoord_eq_merged (oc : Coord checked.outputShape)
    (r : Coord (checked.contractedAxes.map checked.axisLength)) :
    checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength checked.contractedAxes r) =
      merged checked.axisLength (Coord.reindexEq (outputShape_eq checked).symm oc) r := by
  unfold merged Einops.Einsum.globalCoord
  rw [coordEquiv_reindexEq_output]
  rfl

/-- Along each global label, the global coordinate of an output coordinate `oc` and a contracted
coordinate `r` has the index of `oc` at an output label and that of `r` at a contracted one. -/
theorem index_globalCoord (oc : Coord checked.outputShape)
    (r : Coord (checked.contractedAxes.map checked.axisLength)) {a : EinsumAxis}
    (ha : a ∈ checked.globalAxes) :
    Coord.index (checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength
        checked.contractedAxes r)) (checked.globalAxes.idxOf a) =
      if a ∈ checked.outputAxes then
        Coord.index (Coord.reindexEq (outputShape_eq checked).symm oc)
          (checked.outputAxes.idxOf a)
      else Coord.index r (checked.contractedAxes.idxOf a) := by
  rw [globalCoord_eq_merged]
  erw [index_merged _ _ _ (List.idxOf_lt_length_iff.mpr ha)]
  simp only [List.getElem_idxOf]
  rfl

/-! ## Operands -/

/-- The index tensor that reads operand `k` with a repeated label at its labels: at each
coordinate of the labels, the index of every axis of the operand is the index of its label. -/
def diagonalIndex (k : Fin checked.inputShapes.length) :
    Tensor (AxisTuple (Shape.extent ((checked.operandAxes k).map checked.axisLength))
        (List.finRange (Shape.rank ((checked.operandAxes k).map checked.axisLength))))
      ((operandLabels checked k).map checked.axisLength) :=
  Tensor.ofCoordFn fun c p =>
    ⟨Coord.index (view checked.axisLength (operandAxes_subset_operandLabels checked k) c)
        ((List.finRange _).get p).val,
      Coord.index_lt (view checked.axisLength (operandAxes_subset_operandLabels checked k) c)
        ((List.finRange _).get p).isLt⟩

/-- A gather of every axis of an operand, with no batch axis, is valid. -/
theorem gatherValid (k : Fin checked.inputShapes.length) :
    Shape.GatherValid ((checked.operandAxes k).map checked.axisLength)
      ((operandLabels checked k).map checked.axisLength)
      (List.finRange (Shape.rank ((checked.operandAxes k).map checked.axisLength))) [] where
  nodup := by simpa using List.nodup_finRange _
  nodup_snd := List.nodup_nil
  extent_eq _ h := absurd h List.not_mem_nil

/-- A gather of every axis has the shape of its index tensor. -/
theorem gather_shape (k : Fin checked.inputShapes.length) :
    (operandLabels checked k).map checked.axisLength =
      (operandLabels checked k).map checked.axisLength ++
        Shape.eraseAxes ((checked.operandAxes k).map checked.axisLength)
          (List.finRange (Shape.rank ((checked.operandAxes k).map checked.axisLength)) ++
            ([] : List (Fin (Shape.rank ((checked.operandAxes k).map checked.axisLength)) ×
              Fin (Shape.rank ((operandLabels checked k).map checked.axisLength)))).map
                Prod.fst) := by
  simp [Shape.eraseAxes_finRange]

variable {R : Type} [Storage R]

/-- Operand `k` read at its labels: its axes of extent one repeated by a same-rank broadcast, then
a permutation into the order of the global labels when its labels are distinct, and one gather of
the diagonal otherwise. -/
def operand (k : Fin checked.inputShapes.length) (x : Tensor R (checked.inputShapes.get k)) :
    Tensor R ((operandLabels checked k).map checked.axisLength) :=
  let y := broadcastSameRank (checked.operand_shape_broadcastable k) x
  if hnd : (checked.operandAxes k).Nodup then
    permuteAxes checked.axisLength hnd
      (perm_kept checked.globalAxes_nodup hnd fun _ ha =>
        checked.operandAxes_subset_globalAxes k ha).symm y
  else
    Tensor.gather y _ [] (diagonalIndex checked k) _ (gatherValid checked k)
      (gather_shape checked k)

/-- Operand `k` read at its labels is the operand at the same-rank broadcast source of the view of
its axes. -/
theorem operand_apply (k : Fin checked.inputShapes.length)
    (x : Tensor R (checked.inputShapes.get k))
    (c : Coord ((operandLabels checked k).map checked.axisLength)) :
    operand checked k x c =
      x (Tensor.broadcastSource _
        (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable k))
        (view checked.axisLength (operandAxes_subset_operandLabels checked k) c)) := by
  have hview : ∀ y : Tensor R ((checked.operandAxes k).map checked.axisLength),
      (if hnd : (checked.operandAxes k).Nodup then
        permuteAxes checked.axisLength hnd
          (perm_kept checked.globalAxes_nodup hnd fun _ ha =>
            checked.operandAxes_subset_globalAxes k ha).symm y
      else
        Tensor.gather y _ [] (diagonalIndex checked k) _ (gatherValid checked k)
          (gather_shape checked k)) c =
        y (view checked.axisLength (operandAxes_subset_operandLabels checked k) c) := by
    intro y
    split_ifs with hnd
    · rw [permuteAxes_eq, Tensor.pull_apply]
    · rw [Tensor.gather_apply]
      dsimp only
      congr 1
      apply Coord.ext_index
      intro j hj
      have hj' : j < (checked.operandAxes k).length := lt_of_lt_of_eq hj (rank_map _ _)
      rw [Shape.GatherValid.source, Coord.index_ofFun, dite_eq_left hj]
      have hmem : (⟨j, hj⟩ : Fin _) ∈ List.finRange _ := List.mem_finRange _
      rw [dite_eq_left hmem]
      simp only [diagonalIndex, Tensor.get_ofCoordFn, List.get_eq_getElem,
        List.idxOf_finRange, List.getElem_finRange, Fin.cast_mk]
      rw [index_view, index_view, dite_eq_left hj', dite_eq_left hj']
      erw [Coord.index_appendEquiv_fst, Coord.index_reindexEq]
      rw [List.length_map]
      exact List.idxOf_lt_length_iff.mpr
        (operandAxes_subset_operandLabels checked k _ (List.get_mem _ _))
  rw [operand]
  dsimp only
  rw [hview, broadcastSameRank_eq, Tensor.broadcast, Tensor.pull_apply]

/-! ## Products -/

variable [Mul R] [OfNat R 1]

/-- The ordered product of the operands before operand `j`, at their labels: a one, then each
operand in turn, the product so far and the operand both broadcast to the labels so far. -/
def product (xs : checked.InputTensors R) :
    (j : Nat) → j ≤ checked.inputShapes.length →
      Tensor R ((prefixAxes checked j).map checked.axisLength)
  | 0, _ => Tensor.full _ 1
  | j + 1, h =>
      broadcastAxes checked.axisLength (prefixAxes_sublist checked j) (prefixAxes_nodup checked _)
          (product xs j (Nat.le_of_succ_le h)) *
        broadcastAxes checked.axisLength (operandLabels_sublist checked ⟨j, h⟩)
          (prefixAxes_nodup checked _) (operand checked ⟨j, h⟩ (xs ⟨j, h⟩))

/-- An operand before operand `j` has its axes among the labels before `j`. -/
theorem operandAxes_subset_prefixAxes {j : Nat} (k : Fin checked.inputShapes.length)
    (hk : k.val < j) : ∀ a, a ∈ checked.operandAxes k → a ∈ prefixAxes checked j :=
  fun _ ha => (mem_prefixAxes checked).mpr ⟨k, hk, ha⟩

/-- The product of the operands before `j`, read through the labels of any list containing them,
is the source-ordered fold from one of the operands, each at the same-rank broadcast source of the
view of its axes. -/
theorem product_apply (xs : checked.InputTensors R) :
    (j : Nat) → (h : j ≤ checked.inputShapes.length) → {M : List EinsumAxis} →
      (hM : ∀ a, a ∈ prefixAxes checked j → a ∈ M) → (w : Coord (M.map checked.axisLength)) →
      product checked xs j h (view checked.axisLength hM w) =
        (List.ofFn fun k : Fin j => xs (Fin.castLE h k)
          (Tensor.broadcastSource _
            (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable (Fin.castLE h k)))
            (view checked.axisLength (fun a ha => hM a
              (operandAxes_subset_prefixAxes checked (Fin.castLE h k) k.isLt a ha)) w))).foldl
          (· * ·) 1
  | 0, _, _, _, _ => by
      rw [product, Tensor.full_apply]
      rfl
  | j + 1, h, M, hM, w => by
      rw [product, Tensor.mul_apply, broadcastAxes_eq, Tensor.pull_apply, view_view,
        broadcastAxes_eq, Tensor.pull_apply, view_view, operand_apply, view_view,
        product_apply xs j (Nat.le_of_succ_le h), List.ofFn_succ_last, List.foldl_append]
      rfl

omit [Storage R] in
/-- A source-ordered product of `n > 0` factors is the product of the first `n - 1` and the
last. -/
theorem foldl_ofFn_last {n : Nat} (hn : 0 < n) (f : Fin n → R) :
    (List.ofFn f).foldl (· * ·) 1 =
      (List.ofFn fun k : Fin (n - 1) => f (Fin.castLE (Nat.sub_le n 1) k)).foldl (· * ·) 1 *
        f ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [List.ofFn_succ_last, List.foldl_append]
  rfl

/-! ## The program -/

/-- Every global label is a label of an operand up to `k`, the last operand. -/
theorem exists_le_last {k : Fin checked.inputShapes.length}
    (hk : k.val + 1 = checked.inputShapes.length) {a : EinsumAxis}
    (ha : a ∈ checked.globalAxes) :
    a ∈ prefixAxes checked k.val ∨ a ∈ checked.operandAxes k := by
  obtain ⟨k', hk'⟩ := (mem_globalAxes checked).mp ha
  by_cases hlt : k'.val < k.val
  · exact .inl ((mem_prefixAxes checked).mpr ⟨k', hlt, hk'⟩)
  · obtain rfl : k' = k := Fin.ext (by have := k'.isLt; omega)
    exact .inr hk'

/-- A label is on the left side of the contraction at operand `k` exactly when it is global and
a label before `k`, or contracted and a label of operand `k`. -/
theorem mem_leftLabels {k : Fin checked.inputShapes.length} {a : EinsumAxis} :
    a ∈ leftLabels checked k ↔ a ∈ checked.globalAxes ∧
      (a ∈ prefixAxes checked k.val ∨
        (a ∈ checked.contractedAxes ∧ a ∈ checked.operandAxes k)) := by
  simp [leftLabels]

/-- A label is on the right side of the contraction at operand `k` exactly when it is global and
a label of operand `k`, or contracted and a label before `k`. -/
theorem mem_rightLabels {k : Fin checked.inputShapes.length} {a : EinsumAxis} :
    a ∈ rightLabels checked k ↔ a ∈ checked.globalAxes ∧
      (a ∈ checked.operandAxes k ∨
        (a ∈ checked.contractedAxes ∧ a ∈ prefixAxes checked k.val)) := by
  simp [rightLabels]

/-- A contracted label is a label of the left side of the last contraction. -/
theorem contracted_subset_left {k : Fin checked.inputShapes.length}
    (hk : k.val + 1 = checked.inputShapes.length) :
    ∀ a, a ∈ checked.contractedAxes → a ∈ leftLabels checked k := by
  intro a ha
  have hg := (List.mem_filter.mp ha).1
  refine (mem_leftLabels checked).mpr ⟨hg, ?_⟩
  rcases exists_le_last checked hk hg with h | h
  · exact .inl h
  · exact .inr ⟨ha, h⟩

/-- A contracted label is a label of the right side of the last contraction. -/
theorem contracted_subset_right {k : Fin checked.inputShapes.length}
    (hk : k.val + 1 = checked.inputShapes.length) :
    ∀ a, a ∈ checked.contractedAxes → a ∈ rightLabels checked k := by
  intro a ha
  have hg := (List.mem_filter.mp ha).1
  refine (mem_rightLabels checked).mpr ⟨hg, ?_⟩
  rcases exists_le_last checked hk hg with h | h
  · exact .inr ⟨ha, h⟩
  · exact .inl h

/-- A label is contracted exactly when it is global and not an output label. -/
theorem mem_contractedAxes {a : EinsumAxis} :
    a ∈ checked.contractedAxes ↔ a ∈ checked.globalAxes ∧ a ∉ checked.outputAxes :=
  mem_dropped

/-- The output labels are the result labels of the last contraction, reordered. -/
theorem outputAxes_perm_contractOut {k : Fin checked.inputShapes.length}
    (hk : k.val + 1 = checked.inputShapes.length) :
    checked.outputAxes.Perm
      (contractOut (leftLabels checked k) (rightLabels checked k) checked.contractedAxes) := by
  refine (List.perm_ext_iff_of_nodup checked.outputAxes_nodup
    (nodup_contractOut (leftLabels_nodup checked k) (rightLabels_nodup checked k))).mpr
    fun a => ?_
  have hlr : a ∈ checked.globalAxes → a ∈ leftLabels checked k ∨ a ∈ rightLabels checked k :=
    fun hg => (exists_le_last checked hk hg).elim
      (fun h => .inl ((mem_leftLabels checked).mpr ⟨hg, .inl h⟩))
      (fun h => .inr ((mem_rightLabels checked).mpr ⟨hg, .inl h⟩))
  constructor
  · intro ho
    have hg := checked.outputAxes_subset_globalAxes ho
    exact (mem_contractOut (contracted_subset_left checked hk) (contracted_subset_right checked hk)
      (hlr hg)).mpr fun hc => ((mem_contractedAxes checked).mp hc).2 ho
  · intro hc
    have hg : a ∈ checked.globalAxes := by
      rcases contractOut_subset hc with h | h
      · exact ((mem_leftLabels checked).mp h).1
      · exact ((mem_rightLabels checked).mp h).1
    have hnc := (mem_contractOut (contracted_subset_left checked hk)
      (contracted_subset_right checked hk) (hlr hg)).mp hc
    by_contra ho
    exact hnc ((mem_contractedAxes checked).mpr ⟨hg, ho⟩)

/-- Without a contracted label the output labels are all the labels, reordered. -/
theorem outputAxes_perm_prefixAxes (hc : checked.contractedAxes = []) :
    checked.outputAxes.Perm (prefixAxes checked checked.inputShapes.length) := by
  refine (List.perm_ext_iff_of_nodup checked.outputAxes_nodup (prefixAxes_nodup checked _)).mpr
    fun a => ?_
  rw [mem_prefixAxes]
  constructor
  · intro ho
    obtain ⟨k, hk⟩ := (mem_globalAxes checked).mp (checked.outputAxes_subset_globalAxes ho)
    exact ⟨k, k.isLt, hk⟩
  · rintro ⟨k, -, hk⟩
    by_contra ho
    have := (mem_contractedAxes checked).mpr ⟨checked.operandAxes_subset_globalAxes k hk, ho⟩
    rw [hc] at this
    exact List.not_mem_nil this

/-- With a contracted label there is an operand. -/
theorem length_pos_of_ne_nil (hc : checked.contractedAxes ≠ []) :
    0 < checked.inputShapes.length := by
  obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil _ hc
  obtain ⟨k, -⟩ := (mem_globalAxes checked).mp ((mem_contractedAxes checked).mp ha).1
  exact Nat.lt_of_le_of_lt (Nat.zero_le _) k.isLt

/-- The last operand of an einsum with a contracted label. -/
abbrev last (hc : checked.contractedAxes ≠ []) : Fin checked.inputShapes.length :=
  ⟨checked.inputShapes.length - 1, Nat.sub_lt (length_pos_of_ne_nil checked hc) Nat.one_pos⟩

/-- The last operand is the last. -/
theorem last_succ (hc : checked.contractedAxes ≠ []) :
    (last checked hc).val + 1 = checked.inputShapes.length :=
  Nat.sub_add_cancel (length_pos_of_ne_nil checked hc)

/-- The labels before operand `k` are on the left side of the last contraction. -/
theorem prefixAxes_sublist_left (k : Fin checked.inputShapes.length) :
    (prefixAxes checked k.val).Sublist (leftLabels checked k) :=
  filter_sublist_filter fun a ha h => by
    simp only [Bool.or_eq_true, List.contains_iff_mem]
    exact .inl (List.mem_filter.mpr ⟨ha, h⟩)

/-- The labels of operand `k` are on the right side of the last contraction. -/
theorem operandLabels_sublist_right (k : Fin checked.inputShapes.length) :
    (operandLabels checked k).Sublist (rightLabels checked k) :=
  filter_sublist_filter fun a _ h => by
    simp only [Bool.or_eq_true]
    exact .inl h

variable [Add R] [OfNat R 0]

/-- A checked einsum on the operator table: the ordered product of all operands permuted into the
output order when no label is contracted, and otherwise the ordered product of the operands before
the last contracted with the last operand over the contracted labels in the order `order`, then
permuted into the output order. -/
def einsum (xs : checked.InputTensors R) (order : Tensor.ReduceOrder := .leftFold) :
    checked.OutputTensor R :=
  Tensor.castShape (h := outputShape_eq checked) <|
  if hc : checked.contractedAxes = [] then
    permuteAxes checked.axisLength (prefixAxes_nodup checked _)
      (outputAxes_perm_prefixAxes checked hc) (product checked xs _ le_rfl)
  else
    permuteAxes checked.axisLength
      (nodup_contractOut (leftLabels_nodup checked (last checked hc))
        (rightLabels_nodup checked (last checked hc)))
      (outputAxes_perm_contractOut checked (last_succ checked hc))
      (contractAxes checked.axisLength (leftLabels_nodup checked (last checked hc))
        (rightLabels_nodup checked (last checked hc)) (Einsum.contractedAxes_nodup checked)
        (contracted_subset_left checked (last_succ checked hc))
        (contracted_subset_right checked (last_succ checked hc))
        (broadcastAxes checked.axisLength (prefixAxes_sublist_left checked (last checked hc))
          (leftLabels_nodup checked _) (product checked xs _ (Nat.sub_le _ 1)))
        (broadcastAxes checked.axisLength (operandLabels_sublist_right checked (last checked hc))
          (rightLabels_nodup checked _)
          (operand checked (last checked hc) (xs (last checked hc))))
        order)

omit [Storage R] [Mul R] [OfNat R 1] in
/-- `Lowering.einsum.contraction` over no axis is its one value. -/
theorem contraction_of_eq_nil {S : Shape} (hS : S = []) (order : Tensor.ReduceOrder)
    (v : Coord S → R) (c : Coord S) : Lowering.einsum.contraction order S v = v c := by
  subst hS
  rfl

omit [Storage R] [Mul R] [OfNat R 1] in
/-- `Lowering.einsum.contraction` over at least one axis is the order's fold from zero. -/
theorem contraction_of_ne_nil {S : Shape} (hS : S ≠ []) (order : Tensor.ReduceOrder)
    (v : Coord S → R) :
    Lowering.einsum.contraction order S v =
      order.fold (Shape.size S) (· + ·) 0 fun i => v (Coord.unlinearize i) := by
  cases S with
  | scalar => exact absurd rfl hS
  | dim n S => rfl

/-- In every order, an entry of the einsum program is `Lowering.einsum.contraction` in that order
of the source-ordered products of the operands at the global coordinates of the entry: for every
scalar with `Add`, `Mul` and the literals zero and one, every operand count, rank, repeated label
and broadcast. -/
theorem einsum_apply (xs : checked.InputTensors R) (order : Tensor.ReduceOrder)
    (oc : Coord checked.outputShape) :
    einsum checked xs order oc =
      Lowering.einsum.contraction order (checked.contractedAxes.map checked.axisLength) fun r =>
        Semantics.einsumProduct checked xs
          (checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength
            checked.contractedAxes r)) := by
  rw [einsum, Tensor.castShape_apply_reindex]
  split
  · rename_i hc
    have hS : checked.contractedAxes.map checked.axisLength = [] := by simp [hc]
    rw [permuteAxes_eq, Tensor.pull_apply, contraction_of_eq_nil hS order _
        (Coord.reindexEq hS.symm PUnit.unit), product_apply, Semantics.einsumProduct_get_ordered]
    congr 1
    refine List.ofFn_inj.mpr (funext fun k => congrArg (xs k) ?_)
    simp only [Fin.castLE_refl]
    congr 1
    apply view_congr
    intro a ha
    have hg := checked.operandAxes_subset_globalAxes k ha
    have ho : a ∈ checked.outputAxes := by
      by_contra ho
      have := (mem_contractedAxes checked).mpr ⟨hg, ho⟩
      rw [hc] at this
      exact List.not_mem_nil this
    rw [index_globalCoord checked oc _ hg, ite_eq_left ho]
  · rename_i hc
    rw [permuteAxes_eq, Tensor.pull_apply, contractAxes_apply,
      contraction_of_ne_nil (by simpa using hc)]
    congr 1
    funext i
    rw [broadcastAxes_eq, Tensor.pull_apply, view_view, broadcastAxes_eq, Tensor.pull_apply,
      view_view, product_apply, operand_apply, view_view, Semantics.einsumProduct_get_ordered,
      foldl_ofFn_last (length_pos_of_ne_nil checked hc)]
    have hw : ∀ a, a ∈ checked.globalAxes →
        Coord.index (appendCoord checked.axisLength
            (view checked.axisLength (fun _ ha =>
              (outputAxes_perm_contractOut checked (last_succ checked hc)).mem_iff.mpr ha)
              (Coord.reindexEq (outputShape_eq checked).symm oc))
            (Coord.unlinearize i))
          ((contractOut (leftLabels checked (last checked hc))
            (rightLabels checked (last checked hc)) checked.contractedAxes ++
              checked.contractedAxes).idxOf a) =
        Coord.index (checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength
          checked.contractedAxes (Coord.unlinearize i))) (checked.globalAxes.idxOf a) := by
      intro a hg
      rw [index_appendCoord_idxOf, index_globalCoord checked oc _ hg]
      by_cases ho : a ∈ checked.outputAxes
      · have hco := (outputAxes_perm_contractOut checked (last_succ checked hc)).mem_iff.mp ho
        rw [ite_eq_left hco, ite_eq_left ho, index_view_idxOf checked.axisLength _ _ hco]
      · have hco : a ∉ contractOut (leftLabels checked (last checked hc))
            (rightLabels checked (last checked hc)) checked.contractedAxes :=
          fun h => ho ((outputAxes_perm_contractOut checked (last_succ checked hc)).mem_iff.mpr h)
        rw [ite_eq_right hco, ite_eq_right ho]
    congr 1
    · refine congrArg (List.foldl (· * ·) 1) (List.ofFn_inj.mpr (funext fun k => ?_))
      refine congrArg (xs _) (congrArg (Tensor.broadcastSource _ _) ?_)
      exact view_congr _ _ _ _ _ fun a ha =>
        hw a (checked.operandAxes_subset_globalAxes _ ha)
    · refine congrArg (xs _) (congrArg (Tensor.broadcastSource _ _) ?_)
      exact view_congr _ _ _ _ _ fun a ha =>
        hw a (checked.operandAxes_subset_globalAxes _ ha)

/-- In every order, the einsum program is `Lowering.einsum.contraction` in that order of the
source-ordered products at each output coordinate. -/
theorem einsum_eq_contraction (xs : checked.InputTensors R) (order : Tensor.ReduceOrder) :
    einsum checked xs order =
      Tensor.ofCoordFn fun oc =>
        Lowering.einsum.contraction order (checked.contractedAxes.map checked.axisLength) fun r =>
          Semantics.einsumProduct checked xs
            (checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength
              checked.contractedAxes r)) :=
  Tensor.ext fun oc => by rw [einsum_apply, Tensor.get_ofCoordFn]

/-- In the left fold the einsum program equals the ordered denotation, for every scalar with `Add`,
`Mul` and the literals zero and one and every checked einsum: operand count, ranks, repeated labels
and singleton broadcasts included. -/
@[grind =, einops =, einops_simps] theorem einsum_eq_denoteEinsum (xs : checked.InputTensors R) :
    einsum checked xs = Semantics.denoteEinsum checked xs := by
  rw [einsum_eq_contraction]
  apply Tensor.ext
  intro oc
  rw [Tensor.get_ofCoordFn, Semantics.denoteEinsum, Tensor.get_ofCoordFn,
    Lowering.einsum.contraction_leftFold]

/-! ## The compiled einsum -/

/-- Operand `k` has one label per axis. -/
theorem length_operandAxes (k : Fin checked.inputShapes.length) :
    (checked.operandAxes k).length = (checked.inputShapes.get k).rank := by
  rw [Shape.rank_eq_length, (checked.operand_shape_broadcastable k).length_eq, List.length_map]

/-- The label of axis `p` of operand `k`. -/
def axisLabel (k : Fin checked.inputShapes.length) (p : Fin (checked.inputShapes.get k).rank) :
    EinsumAxis :=
  (checked.operandAxes k).get (p.cast (length_operandAxes checked k).symm)

/-- **The flat offset of a read of operand `k` in an einsum**: at the global coordinate of the
output coordinate `oc` and the contracted coordinate `r`, the weighted index of `oc` with the label
weights of the output labels plus that of `r` with the label weights of the contracted labels. -/
theorem linearize_inputOfGlobal (k : Fin checked.inputShapes.length)
    (oc : Coord checked.outputShape) (r : Coord (checked.contractedAxes.map checked.axisLength)) :
    (Coord.linearize (checked.inputOfGlobal k (checked.globalCoord oc
        (AxisTuple.coordEquiv checked.axisLength checked.contractedAxes r)))).val =
      ∑ q ∈ Finset.range checked.outputAxes.length, Coord.index oc q *
          (checked.outputAxes.map (labelWeight _ (axisLabel checked k))).getD q 0 +
        ∑ q ∈ Finset.range checked.contractedAxes.length, Coord.index r q *
          (checked.contractedAxes.map (labelWeight _ (axisLabel checked k))).getD q 0 := by
  rw [Coord.linearize_val_eq_sum]
  rw [← sum_labelWeight (axisLabel checked k) (M := checked.outputAxes) checked.outputAxes_nodup
    (checked.contractedAxes_nodup) ?cover ?disj (fun q => Coord.index oc q)
    (fun q => Coord.index r q)]
  case cover =>
    intro p
    by_cases ho : axisLabel checked k p ∈ checked.outputAxes
    · exact .inl ho
    · right
      exact (mem_contractedAxes checked).mpr ⟨checked.operandAxes_subset_globalAxes k
        (List.get_mem _ _), ho⟩
  case disj =>
    intro a ha ho
    exact ((mem_contractedAxes checked).mp ha).2 ho
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Coord.val_get]
  unfold Einops.Einsum.inputOfGlobal
  rw [Tensor.index_broadcastSource _ _ _ p.isLt, Fin.eta]
  congr 1
  refine ite_congr rfl (fun _ => rfl) (fun _ => ?_)
  have hp : p.val < (checked.operandAxes k).length := by
    rw [length_operandAxes]; exact p.isLt
  change Coord.index (view checked.axisLength (checked.operandAxes_subset_globalAxes k) _) p.val = _
  rw [index_view, dite_eq_left hp]
  have hg := checked.operandAxes_subset_globalAxes k (List.get_mem _ ⟨p.val, hp⟩)
  rw [index_globalCoord checked oc r hg, Coord.index_reindexEq]
  rfl


/-- The labels `T` cover the operands before `j`. -/
abbrev Covers (T : List EinsumAxis) (j : Nat) : Prop :=
  ∀ k : Fin checked.inputShapes.length, k.val < j → ∀ a, a ∈ checked.operandAxes k → a ∈ T

/-- The flat offset in operand `k` of its read at a coordinate `c` of the labels `T`, which cover
its labels: the weighted index of `c` with the label weights of `T`. -/
theorem linearize_operandRead {T : List EinsumAxis} (hT : T.Nodup)
    (k : Fin checked.inputShapes.length) (hk : ∀ a, a ∈ checked.operandAxes k → a ∈ T)
    (c : Coord (T.map checked.axisLength)) :
    (Coord.linearize (Tensor.broadcastSource _
        (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable k))
        (view checked.axisLength hk c))).val =
      ∑ q ∈ Finset.range T.length,
        Coord.index c q * (T.map (labelWeight _ (axisLabel checked k))).getD q 0 := by
  have h := linearize_of_labels (axisLabel checked k) (N := []) hT List.nodup_nil
    (fun p => .inl (hk _ (List.get_mem _ _))) (fun _ h => absurd h List.not_mem_nil)
    (fun q => Coord.index c q) (fun _ => 0) (Tensor.broadcastSource _
        (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable k))
        (view checked.axisLength hk c)) ?_
  · simpa using h
  · intro p hp
    rw [Tensor.index_broadcastSource _ _ _ p.isLt, Fin.eta,
      ite_eq_right_iff.mpr (fun h => absurd h hp)]
    have hp' : p.val < (checked.operandAxes k).length := by
      rw [length_operandAxes]; exact p.isLt
    simp only [Fin.val_cast]
    have hm : axisLabel checked k p ∈ T := hk _ (List.get_mem _ _)
    rw [index_view, dite_eq_left hp']
    simp only [hm, ↓reduceIte]
    rfl

/-- The weights with which the product of the operands before `j` reads them at the labels `T`:
for operand `k`, the strides of the shape of `T` with the label weights of `T` in operand `k`. -/
def productWeights (T : List EinsumAxis) (j : Nat) (hj : j ≤ checked.inputShapes.length) :
    Array (List (Nat × Nat)) :=
  Array.ofFn fun k : Fin j => Shape.strideWeights (T.map checked.axisLength)
    (T.map (labelWeight _ (axisLabel checked (Fin.castLE hj k))))

omit [Add R] [OfNat R 0] in
/-- The source-ordered product from one of the operands before `j`, at the labels `T`: entry `q`
multiplies the operands, operand `k` read at the weighted index of `q` with `weights[k]`. With
`productWeights` it is the product read through labels (`productWith_apply`); the weights are its
plan, computed by the caller. -/
def productWith (xs : checked.InputTensors R) (T : List EinsumAxis) (j : Nat)
    (hj : j ≤ checked.inputShapes.length) (weights : Array (List (Nat × Nat))) :
    Tensor R (T.map checked.axisLength) :=
  let sizes : Array Nat := Array.ofFn fun k : Fin j =>
    Shape.size (checked.inputShapes.get (Fin.castLE hj k))
  let entry := fun q : Nat => Fin.foldl j (fun acc k =>
    acc * (xs (Fin.castLE hj k)).getFlatOr (sizes[k]'(by simp [sizes])) (by simp [sizes]) 1
      (Shape.weightedIndex (weights.getD k []) q)) 1
  Tensor.ofFlatNativeFn (fun index _ => entry index.toNat) (fun q => entry q.val) (fun _ _ => rfl)

omit [Add R] [OfNat R 0] in
/-- An entry of the product with `productWeights` is the source-ordered product from one of the
operands before `j` read at the coordinate, for labels `T` that cover them. -/
theorem productWith_apply (xs : checked.InputTensors R) {T : List EinsumAxis} (hT : T.Nodup)
    (j : Nat) (hj : j ≤ checked.inputShapes.length) (hcov : Covers checked T j)
    (c : Coord (T.map checked.axisLength)) :
    productWith checked xs T j hj (productWeights checked T j hj) c =
      (List.ofFn fun k : Fin j => xs (Fin.castLE hj k) (Tensor.broadcastSource _
        (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable (Fin.castLE hj k)))
        (view checked.axisLength (hcov (Fin.castLE hj k) k.isLt) c))).foldl (· * ·) 1 := by
  simp only [productWith, productWeights, Tensor.ofFlatNativeFn_eq_ofFlatFn, Tensor.get_ofFlatFn,
    Fin.foldl_eq_finRange_foldl, List.ofFn_eq_map, List.foldl_map]
  congr 1
  funext acc k
  congr 1
  refine Tensor.getFlatOr_linearize _ _ _ ?_
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left k.isLt,
    Option.getD_some, Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize]
  rw [linearize_operandRead checked hT (Fin.castLE hj k) (hcov (Fin.castLE hj k) k.isLt) c]
  simp only [List.length_map]

/-- The label of axis `p` of the product of the operands before operand `j`, at the labels
`prefixAxes j`. -/
def prefixLabel (j : Nat) (p : Fin (Shape.rank ((prefixAxes checked j).map checked.axisLength))) :
    EinsumAxis :=
  (prefixAxes checked j).get (p.cast (rank_map _ _))

/-- The labels before operand `j` are global. -/
theorem prefixAxes_subset_globalAxes (j : Nat) :
    ∀ a, a ∈ prefixAxes checked j → a ∈ checked.globalAxes :=
  fun _ h => (List.mem_filter.mp h).1

/-- **The flat offset of a read of the product of the operands before `j`** at the global
coordinate of the output coordinate `oc` and the contracted coordinate `r`: the weighted index of
`oc` with the label weights of the output labels plus that of `r` with those of the contracted
labels. -/
theorem linearize_prefixRead (j : Nat) (oc : Coord checked.outputShape)
    (r : Coord (checked.contractedAxes.map checked.axisLength)) :
    (Coord.linearize (view checked.axisLength (prefixAxes_subset_globalAxes checked j)
        (checked.globalCoord oc (AxisTuple.coordEquiv checked.axisLength
          checked.contractedAxes r)))).val =
      ∑ q ∈ Finset.range checked.outputAxes.length, Coord.index oc q *
          (checked.outputAxes.map (labelWeight _ (prefixLabel checked j))).getD q 0 +
        ∑ q ∈ Finset.range checked.contractedAxes.length, Coord.index r q *
          (checked.contractedAxes.map (labelWeight _ (prefixLabel checked j))).getD q 0 := by
  refine linearize_of_labels (prefixLabel checked j) (M := checked.outputAxes)
    checked.outputAxes_nodup checked.contractedAxes_nodup ?_ ?_ _ _ _ ?_
  · intro p
    by_cases ho : prefixLabel checked j p ∈ checked.outputAxes
    · exact .inl ho
    · exact .inr ((mem_contractedAxes checked).mpr
        ⟨prefixAxes_subset_globalAxes checked j _ (List.get_mem _ _), ho⟩)
  · intro a ha ho
    exact ((mem_contractedAxes checked).mp ha).2 ho
  · intro p _
    have hp : p.val < (prefixAxes checked j).length := lt_of_lt_of_eq p.isLt (rank_map _ _)
    rw [index_view, dite_eq_left hp, index_globalCoord checked oc r
      (prefixAxes_subset_globalAxes checked j _ (List.get_mem _ _)), Coord.index_reindexEq]
    rfl

/-- The plan of the einsum's contraction loop: the weights of the product of the operands before
the last, and for that product and the last operand the weights of an output entry's base offset
and the offsets of the contracted coordinates. -/
structure ContractionPlan where
  /-- The weights of the operands in the product of the operands before the last. -/
  productWeights : Array (List (Nat × Nat))
  /-- The weights of an output entry's base offset in the product. -/
  productOuter : List (Nat × Nat)
  /-- The offsets of the contracted coordinates in the product. -/
  productInner : Array Nat
  /-- The weights of an output entry's base offset in the last operand. -/
  lastOuter : List (Nat × Nat)
  /-- The offsets of the contracted coordinates in the last operand. -/
  lastInner : Array Nat

/-- The plan of a checked einsum with a contracted label, from its label weights
(`labelWeight`). -/
def contractionPlan (hc : checked.contractedAxes ≠ []) : ContractionPlan :=
  let j := (last checked hc).val
  let contracted := checked.contractedAxes.map checked.axisLength
  let productAxes := Shape.strideWeights contracted
    (checked.contractedAxes.map (labelWeight _ (prefixLabel checked j)))
  let lastAxes := Shape.strideWeights contracted
    (checked.contractedAxes.map (labelWeight _ (axisLabel checked (last checked hc))))
  { productWeights := productWeights checked (prefixAxes checked j) j
      (Nat.le_of_lt (last checked hc).isLt)
    productOuter := checked.outputShape.strideWeights
      (checked.outputAxes.map (labelWeight _ (prefixLabel checked j)))
    productInner := Array.ofFn fun i : Fin (Shape.size contracted) =>
      Shape.weightedIndex productAxes i.val
    lastOuter := checked.outputShape.strideWeights
      (checked.outputAxes.map (labelWeight _ (axisLabel checked (last checked hc))))
    lastInner := Array.ofFn fun i : Fin (Shape.size contracted) =>
      Shape.weightedIndex lastAxes i.val }

omit [Storage R] [Mul R] [OfNat R 1] in
/-- `order.fold m (· + ·) 0 term`, the left fold run as the loop of `Fin.foldl`. -/
@[inline] def sumOver (order : Tensor.ReduceOrder) (m : Nat) (term : Fin m → R) : R :=
  match order with
  | .leftFold => Fin.foldl m (fun acc i => acc + term i) 0
  | order => order.fold m (· + ·) 0 term

omit [Storage R] [Mul R] [OfNat R 1] in
/-- `sumOver` is the order's fold. -/
theorem sumOver_eq (order : Tensor.ReduceOrder) (m : Nat) (term : Fin m → R) :
    sumOver order m term = order.fold m (· + ·) 0 term := by
  cases order <;> simp [sumOver, Tensor.ReduceOrder.fold_leftFold, Fin.foldl_eq_finRange_foldl]

/-- The contraction loop of the einsum with the plan `plan`: the operands before the last
multiplied once into a tensor at their labels (`productWith`), and entry `o` the sum in `order`,
over the contracted coordinates, of that product times the last operand, both read at the base
offset of `o` plus the offset of the contracted coordinate. -/
def contractWith (hc : checked.contractedAxes ≠ []) (plan : ContractionPlan)
    (xs : checked.InputTensors R) (order : Tensor.ReduceOrder := .leftFold) :
    checked.OutputTensor R :=
  let j := (last checked hc).val
  let product := productWith checked xs (prefixAxes checked j) j
    (Nat.le_of_lt (last checked hc).isLt) plan.productWeights
  let lastOperand := xs (last checked hc)
  let m := Shape.size (checked.contractedAxes.map checked.axisLength)
  let productSize := Shape.size ((prefixAxes checked j).map checked.axisLength)
  let lastSize := Shape.size (checked.inputShapes.get (last checked hc))
  let entry := fun o : Nat =>
    let productBase := Shape.weightedIndex plan.productOuter o
    let lastBase := Shape.weightedIndex plan.lastOuter o
    sumOver order m fun i =>
      product.getFlatOr productSize rfl 0 (productBase + plan.productInner.getD i 0) *
        lastOperand.getFlatOr lastSize rfl 0 (lastBase + plan.lastInner.getD i 0)
  Tensor.ofFlatFnTasks m fun o => entry o.val

/-- The einsum program as two flat loops, their plans from the checked einsum alone, so a plan
sealed as a constant is computed once. Without a contracted label, entry `o` is the
source-ordered product of all operands read at `o` (`productWith` at the output labels).
Otherwise it is `contractWith` with `contractionPlan`: the value `einsum_apply` gives each
entry. -/
@[inline] def einsumFast (xs : checked.InputTensors R) (order : Tensor.ReduceOrder := .leftFold) :
    checked.OutputTensor R :=
  if hc : checked.contractedAxes = [] then
    Tensor.castShape (productWith checked xs checked.outputAxes _ le_rfl
      (productWeights checked checked.outputAxes _ le_rfl)) (outputShape_eq checked)
  else contractWith checked hc (contractionPlan checked hc) xs order

/-- Compiled code runs the einsum program as `einsumFast`, for every checked einsum, scalar and
order. -/
@[csimp] theorem einsum_eq_einsumFast : @einsum = @einsumFast := by
  funext checked R _ _ _ _ _ xs order
  apply Tensor.ext
  intro oc
  rw [einsum_apply]
  unfold einsumFast
  split
  · rename_i hc
    have hS : checked.contractedAxes.map checked.axisLength = [] := by simp [hc]
    have hcov : Covers checked checked.outputAxes checked.inputShapes.length := by
      intro k _ a ha
      have hg := checked.operandAxes_subset_globalAxes k ha
      by_contra ho
      have := (mem_contractedAxes checked).mpr ⟨hg, ho⟩
      rw [hc] at this
      exact List.not_mem_nil this
    rw [contraction_of_eq_nil hS order _ (Coord.reindexEq hS.symm PUnit.unit),
      Semantics.einsumProduct_get_ordered, Tensor.castShape_apply_reindex,
      productWith_apply checked xs (T := checked.outputAxes) checked.outputAxes_nodup _ le_rfl
        hcov]
    congr 1
    refine List.ofFn_inj.mpr (funext fun k => ?_)
    simp only [Fin.castLE_refl]
    congr 1
    unfold Einops.Einsum.inputOfGlobal
    congr 1
    apply view_congr
    intro a ha
    have hg := checked.operandAxes_subset_globalAxes k ha
    have ho : a ∈ checked.outputAxes := hcov k k.isLt a ha
    rw [index_globalCoord checked oc _ hg, ite_eq_left ho]
  · rename_i hc
    simp only [contractWith, contractionPlan, sumOver_eq, Tensor.ofFlatFnTasks_eq_ofFlatFn,
      Tensor.get_ofFlatFn]
    rw [contraction_of_ne_nil (by simpa using hc) order]
    congr 1
    funext i
    have hn := length_pos_of_ne_nil checked hc
    rw [Semantics.einsumProduct_get_ordered, foldl_ofFn_last hn]
    have hcov :
        Covers checked (prefixAxes checked (last checked hc).val) (last checked hc).val :=
      fun k hk => operandAxes_subset_prefixAxes checked k hk
    congr 1
    · symm
      refine (Tensor.getFlatOr_linearize _ _ (view checked.axisLength
        (prefixAxes_subset_globalAxes checked _) (checked.globalCoord oc
          (AxisTuple.coordEquiv checked.axisLength checked.contractedAxes
            (Coord.unlinearize i)))) ?_).trans ?_
      · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left i.isLt,
          Option.getD_some, Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize]
        rw [linearize_prefixRead]
        simp only [Einops.Einsum.outputShape, List.length_map]
      · rw [productWith_apply checked xs (prefixAxes_nodup checked _) _ _ hcov]
        congr 1
        refine List.ofFn_inj.mpr (funext fun k => ?_)
        congr 1
        unfold Einops.Einsum.inputOfGlobal
        rw [view_view]
        rfl
    · symm
      refine Tensor.getFlatOr_linearize _ _ _ ?_
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left i.isLt,
        Option.getD_some, Shape.weightedIndex_strideWeights, Shape.Coord.unlinearize_linearize]
      rw [linearize_inputOfGlobal]
      simp only [Einops.Einsum.outputShape, List.length_map]

end Einsum

/-- With an associative and commutative addition, the einsum program in an order that covers the
contracted coordinates is the program in the left fold, over `ℝ` among others. -/
theorem Einsum.einsum_eq_leftFold {R : Type} [Storage R] [AddCommSemigroup R] [Mul R] [OfNat R 0]
    [OfNat R 1] {order : Tensor.ReduceOrder} (checked : Einops.Einsum)
    (xs : checked.InputTensors R)
    (hcov : order.Covers (Shape.size (checked.contractedAxes.map checked.axisLength))) :
    Einsum.einsum checked xs order = Einsum.einsum checked xs := by
  rw [Einsum.einsum_eq_contraction _ _ order, Einsum.einsum_eq_contraction _ _ .leftFold]
  congr 1
  funext oc
  rw [Lowering.einsum.contraction_eq_contraction _ hcov, Lowering.einsum.contraction_leftFold]

end TorchLean.Einops.OpTable
