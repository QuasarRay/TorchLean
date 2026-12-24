/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed
public import TorchLean.NN.Softmax
public import TorchLean.Tensor.Layers.Order
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Op.Table.Attention
public import TorchLean.Tensor.Op.Table.Reduce
public import TorchLean.Verify.Roundoff.OnlineSoftmax.Real

/-!
# Softmax and attention over the reals

Over `ℝ` a softmax does not depend on the order its denominator adds in
(`Softmax.vec_eq_leftFold_real`). So every entry of a two-pass softmax and of attention's
weights lies in `[0, 1]` in every order, with or without a mask
(`Tensor.softmax_mem_unitInterval_real`, `Attention.weights_mem_unitInterval_real`), the rows sum to
`1` where the mask allows an entry (`Tensor.sum_softmax_fiber_real`,
`Tensor.sum_softmax_fiber_mask_real`, `Attention.sum_weights_real`), and a blocked entry has weight
zero (`Tensor.softmax_blocked_real`).

`attentionWeights` is the weights of scaled dot-product attention under either schedule, two-pass or
online; over `ℝ` they are its two-pass weights (`attentionWeights_real`).

A node of a softmax, a masked softmax or attention over `ℝ` returns its run at every admitted choice
(`softmax_invokeAt_real`, `attention_invokeAt_real`), since no shortcut word reaches it, and a run
of a softmax at any choice returns probabilities (`softmax_run_real`). -/

@[expose] public section

namespace TorchLean

open Tensor (ReduceOrder)

/-- Every entry of a real two-pass softmax along any axis, in every order and with or without a
mask, lies in `[0, 1]`. -/
theorem Tensor.softmax_mem_unitInterval_real {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank)
    (mask : Option (Tensor Bool s)) (order : ReduceOrder) (c : s.Coord) :
    Tensor.softmax x dim mask .twoPass order c ∈ Set.Icc 0 1 := by
  rw [Tensor.softmax_apply (order := order), Softmax.vec_eq_leftFold_real]
  exact Softmax.vec_mem_unitInterval _ _ _

/-- Every entry of attention's real weights, in every order and with or without a mask, lies in
`[0, 1]`. -/
theorem Attention.weights_mem_unitInterval_real {batch : Shape} {rows keys : Nat}
    (scores : Tensor ℝ (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : ReduceOrder) (c : (batch ++ [rows, keys]).Coord) :
    Attention.weights scores mask order c ∈ Set.Icc 0 1 := by
  rw [Attention.weights_apply (order := order)]
  dsimp only
  rw [Softmax.innermost_apply (order := order), ite_eq_right (by simp)]
  rw [Softmax.vec_eq_leftFold_real]
  exact Softmax.vec_mem_unitInterval _ _ _

/-- At `ℝ`, the entries of a softmax along `dim` without a mask, in every order, sum to `1` along
`dim` at every index of the other axes, where that axis has positive length. -/
theorem Tensor.sum_softmax_fiber_real {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank)
    (order : ReduceOrder) (h : 0 < s.axisSize dim) (c : Shape.Coord (s.eraseIdx dim)) :
    ∑ j : Fin (s.axisSize dim), Tensor.softmax x dim none .twoPass order
      ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)) = 1 := by
  have hfib : ∀ j, x.fiber dim ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)) =
      Tensor.ofFn fun i => x ((Shape.Coord.axisEquiv dim (shape := s)).symm (i, c)) := by
    intro j
    simp only [Tensor.fiber, Equiv.apply_symm_apply]
  simp only [Tensor.softmax_apply (order := order), hfib, Equiv.apply_symm_apply, Option.map_none,
    Softmax.vec_eq_leftFold_real]
  exact Softmax.sum_vec_mask _ none ⟨⟨0, h⟩, rfl⟩

/-- At `ℝ`, every entry a mask blocks has weight zero in a two-pass softmax along any axis, in every
order. -/
theorem Tensor.softmax_blocked_real {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank)
    (mask : Tensor Bool s) (order : ReduceOrder) (c : s.Coord) (hc : mask c = false) :
    Tensor.softmax x dim (some mask) .twoPass order c = 0 := by
  rw [Tensor.softmax_apply (order := order), Softmax.vec_eq_leftFold_real, Softmax.getScalar_vec]
  have hb : Softmax.allowed ((some mask).map (·.fiber dim c))
      (Shape.Coord.axisEquiv dim (shape := s) c).1 = false := by
    simp only [Option.map_some, Softmax.allowed, Tensor.getScalar_eq_apply, Option.all_some]
    rw [Tensor.fiber_apply, Prod.mk.eta, Equiv.symm_apply_apply]
    exact hc
  rw [hb]
  simp

/-- At `ℝ`, the entries of a two-pass softmax along `dim` under a mask, in every order, sum to `1`
along `dim` at every index of the other axes where the mask allows an entry. -/
theorem Tensor.sum_softmax_fiber_mask_real {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank)
    (mask : Tensor Bool s) (order : ReduceOrder) (c : Shape.Coord (s.eraseIdx dim))
    (h : ∃ j, mask ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)) = true) :
    ∑ j : Fin (s.axisSize dim), Tensor.softmax x dim (some mask) .twoPass order
      ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)) = 1 := by
  have hfib : ∀ {β : Type} [Storage β] (y : Tensor β s) (j : Fin (s.axisSize dim)),
      y.fiber dim ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)) =
        Tensor.ofFn fun i => y ((Shape.Coord.axisEquiv dim (shape := s)).symm (i, c)) := by
    intro β _ y j
    simp only [Tensor.fiber, Equiv.apply_symm_apply]
  simp only [Tensor.softmax_apply (order := order), hfib, Equiv.apply_symm_apply, Option.map_some,
    Softmax.vec_eq_leftFold_real]
  obtain ⟨j, hj⟩ := h
  refine Softmax.sum_vec_mask _ _ ⟨j, ?_⟩
  simp only [Softmax.allowed, Option.all_some, Tensor.getScalar_eq_apply, Tensor.ofFn_apply]
  exact hj

/-- The coordinates of a pair of coordinates of an appended shape are the two lists appended. -/
theorem Shape.Coord.toList_appendEquiv_symm : ∀ (l t : Shape) (b : Shape.Coord l)
    (q : Shape.Coord t), Shape.Coord.toList (l ++ t) ((Shape.Coord.appendEquiv l t).symm (b, q)) =
      Shape.Coord.toList l b ++ Shape.Coord.toList t q
  | [], _, _, _ => rfl
  | n :: l, t, (i, b), q => by
      change (i.val :: Shape.Coord.toList (l ++ t) ((Shape.Coord.appendEquiv l t).symm (b, q))) = _
      rw [toList_appendEquiv_symm l t b q]
      rfl

/-- Along the last axis of `batch ++ [rows, keys]`, the coordinates through `c` have one batch
coordinate and one row, and their key is the index along the axis. -/
theorem appendEquiv_axisEquiv_last {batch : Shape} {rows keys : Nat}
    (dim : Fin (batch ++ [rows, keys]).rank) (hdim : dim.val = batch.length + 1)
    (c : Shape.Coord ((batch ++ [rows, keys]).eraseIdx dim))
    (j j' : Fin ((batch ++ [rows, keys]).axisSize dim)) :
    let P := fun j => Shape.Coord.appendEquiv batch [rows, keys]
      ((Shape.Coord.axisEquiv dim (shape := batch ++ [rows, keys])).symm (j, c))
    (P j).1 = (P j').1 ∧ (P j).2.1 = (P j').2.1 ∧ (P j).2.2.1.val = j.val := by
  intro P
  set L := Shape.Coord.toList _ c with hL
  have hl : L.length = batch.length + 1 := by
    rw [hL, Shape.Coord.length_toList, List.length_eraseIdx_of_lt dim.isLt]
    simp
  have key : ∀ j, Shape.Coord.toList batch (P j).1 ++ [(P j).2.1.val, (P j).2.2.1.val] =
      L ++ [j.val] := by
    intro j
    have h1 := Shape.Coord.toList_axisEquiv_symm dim.val j c
    have h2 := Shape.Coord.toList_appendEquiv_symm batch [rows, keys] (P j).1 (P j).2
    rw [Prod.mk.eta, Equiv.symm_apply_apply] at h2
    have h3 : ∀ (M : List ℕ) (n x : ℕ), M.length = n → M.insertIdx n x = M ++ [x] :=
      fun M n x h => h ▸ List.insertIdx_length_self
    rw [h3 _ _ _ (hl.trans hdim.symm)] at h1
    rw [← h1, h2]
    rfl
  have hc : L = L.take batch.length ++ [L[batch.length]?.getD 0] := by
    conv_lhs => rw [← List.take_append_drop batch.length L]
    congr 1
    rw [List.drop_eq_getElem_cons (by omega), List.drop_eq_nil_of_le (by omega),
      List.getElem?_eq_getElem (by omega)]
    rfl
  have split : ∀ j, Shape.Coord.toList batch (P j).1 = L.take batch.length ∧
      (P j).2.1.val = L[batch.length]?.getD 0 ∧ (P j).2.2.1.val = j.val := by
    intro j
    have hk := key j
    rw [hc, List.append_assoc] at hk
    obtain ⟨h1, h2⟩ := List.append_inj hk (by
      rw [Shape.Coord.length_toList, List.length_take]; omega)
    simp only [List.singleton_append, List.cons.injEq, and_true] at h2
    exact ⟨h1, h2.1, h2.2⟩
  obtain ⟨a1, a2, a3⟩ := split j
  obtain ⟨b1, b2, -⟩ := split j'
  exact ⟨Shape.Coord.toList_injective _ (a1.trans b1.symm), Fin.ext (a2.trans b2.symm), a3⟩

/-- At `ℝ`, attention's weights without a mask sum to `1` over the keys, along the last axis through
every coordinate of the other axes, where there are keys. -/
theorem Attention.sum_weights_real {batch : Shape} {rows keys : Nat}
    (scores : Tensor ℝ (batch ++ [rows, keys])) (h : 0 < keys)
    (dim : Fin (batch ++ [rows, keys]).rank) (hdim : dim.val = batch.length + 1)
    (c : Shape.Coord ((batch ++ [rows, keys]).eraseIdx dim)) :
    ∑ j : Fin ((batch ++ [rows, keys]).axisSize dim), Attention.weights scores none .leftFold
      ((Shape.Coord.axisEquiv dim (shape := batch ++ [rows, keys])).symm (j, c)) = 1 := by
  have hsz : (batch ++ [rows, keys]).axisSize dim = keys := by
    simp [Shape.axisSize, hdim]
  let j0 : Fin ((batch ++ [rows, keys]).axisSize dim) := ⟨0, by rw [hsz]; exact h⟩
  let P := fun j => Shape.Coord.appendEquiv batch [rows, keys]
    ((Shape.Coord.axisEquiv dim (shape := batch ++ [rows, keys])).symm (j, c))
  have hrow (X : Tensor ℝ [rows, keys]) (q q' : Shape.Coord [rows, keys]) (hq : q.1 = q'.1) :
      X.row q = X.row q' := by
    obtain ⟨a, b, ⟨⟩⟩ := q
    obtain ⟨a', b', ⟨⟩⟩ := q'
    simp only at hq
    subst hq
    rfl
  have hentry (j : Fin ((batch ++ [rows, keys]).axisSize dim)) :
      Attention.weights scores none .leftFold
        ((Shape.Coord.axisEquiv dim (shape := batch ++ [rows, keys])).symm (j, c)) =
      (Softmax.vec ((scores.batchSlice (P j0).1).row (P j0).2) none).getScalar
        (Fin.cast hsz j) := by
    obtain ⟨e1, e2, e3⟩ := appendEquiv_axisEquiv_last dim hdim c j j0
    rw [Attention.weights_apply]
    dsimp only
    rw [Softmax.innermost_apply,
      ite_eq_right (show ¬([rows, keys] : Shape) = Shape.scalar from List.cons_ne_nil _ _)]
    change (Softmax.vec ((scores.batchSlice (P j).1).row (P j).2) none).getScalar (P j).2.2.1 = _
    rw [e1, hrow _ (P j).2 (P j0).2 e2]
    congr 1
    exact Fin.ext e3
  rw [Fintype.sum_congr _ _ hentry,
    Fin.sum_congr'
      (fun k => (Softmax.vec ((scores.batchSlice (P j0).1).row (P j0).2) none).getScalar k) hsz]
  exact Softmax.sum_vec_mask _ none ⟨⟨0, h⟩, rfl⟩

/-! ## Masked softmax over the reals -/

section Masked

variable {α : Type} [Storage α]

/-- A port that is neither frozen nor detached reads only a value at that port. -/
theorem Port.eq_of_read_ok {p : Port} (hp : ∀ s, p ≠ ⟨.frozen, s⟩ ∧ p ≠ ⟨.detached, s⟩)
    {v : ErasedValue α} {x : p.Carrier α} (h : p.read v = .ok x) : v = ⟨p, x⟩ := by
  unfold Port.read at h
  split at h
  · exact absurd rfl (hp _).1
  · exact absurd rfl (hp _).2
  · split at h
    · rename_i q y _ _ hq
      subst hq
      simp only [pure, Except.pure, Except.ok.injEq] at h
      subst h
      rfl
    · cases h

/-- The inputs ports read: the first port reads the first input, and the other ports the rest. -/
theorem ofErased_cons {p : Port} {ps : List Port} {xs : List (ErasedValue α)} {v : p.Carrier α}
    {vs : Port.Values α ps} (h : Port.Values.ofErased (p :: ps) xs = .ok (v, vs)) :
    ∃ x xs', xs = x :: xs' ∧ p.read x = .ok v ∧ Port.Values.ofErased ps xs' = .ok vs := by
  rcases xs with _ | ⟨x, xs'⟩
  · simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at h
  · simp only [Port.Values.ofErased, bind, Except.bind] at h
    cases hx : p.read x with
    | error e => simp [hx] at h
    | ok w =>
      cases hr : Port.Values.ofErased ps xs' with
      | error e => simp [hx, hr] at h
      | ok ws =>
        simp only [hx, hr, pure, Except.pure] at h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
        exact ⟨x, xs', rfl, hx, hr⟩

/-- The inputs a value port and a Boolean port read are exactly a value and a Boolean tensor. -/
theorem ofErased_value_bool {s : Shape} {xs : List (ErasedValue α)}
    {vs : Port.Values α [.value s, .bool s]}
    (h : Port.Values.ofErased [.value s, .bool s] xs = .ok vs) :
    xs = [⟨.value s, vs.1⟩, ⟨.bool s, vs.2.1⟩] := by
  obtain ⟨x, xs', rfl, hx, h'⟩ := ofErased_cons h
  obtain ⟨y, ys, rfl, hy, h''⟩ := ofErased_cons h'
  obtain rfl : ys = [] := by
    cases ys
    · rfl
    · simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at h''
  rw [Port.eq_of_read_ok (fun _ => ⟨by simp [Port.value], by simp [Port.value]⟩) hx,
    Port.eq_of_read_ok (fun _ => ⟨by simp [Port.bool], by simp [Port.bool]⟩) hy]

end Masked

/-- Without batch axes, attention's weights are the two-pass softmax of the scores along the keys,
in every order. -/
theorem Attention.weights_nil_eq_softmax {α : Type} [Storage α] [Context α] {rows keys : Nat}
    (S : Tensor α ([] ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : Tensor.ReduceOrder) :
    Attention.weights (batch := []) S mask order =
      Tensor.softmax (s := [rows, keys]) S ⟨1, by simp [Shape.rank]⟩ mask .twoPass order := by
  refine Tensor.ext fun c => ?_
  have h := Tensor.softmax_last (s := [rows, keys]) S mask (by simp [Shape.rank]) order
  show _ = (Tensor.softmax (s := [rows, keys]) S ⟨Shape.rank [rows, keys] - 1, by simp [Shape.rank]⟩
    mask .twoPass order).get c
  rw [Attention.weights_apply (order := order), h]
  simp only [Tensor.batchSlice_unit]
  rfl

end TorchLean

namespace TorchLean.IR

open Tensor (ReduceOrder)

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

/-! ## Attention's weights by its schedule -/

section Weights

variable {α : Type} [Storage α]

/-- The scores of an attention on its query, key and scale: `scale * query keyᵀ`, its products
added in the order `order`, as `Tensor.scaledDotProductAttention` computes them. -/
def attentionScores {batch : Shape} {rows keys depth : Nat} [Context α]
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (scale : α) (order : Tensor.ReduceOrder) : Tensor α (batch ++ [rows, keys]) :=
  Attention.scaledMatmul (Shape.CanBroadcastTo.refl batch) (Shape.CanBroadcastTo.refl batch) query
    (Tensor.permute key (Shape.adjacentSwap (batch ++ [keys, depth]) batch.rank)
      (batch ++ [depth, keys])) scale order

/-- **Attention's weights under the online schedule `blocks`**: at each row of each batch, the
online softmax of the row's scores over the keys the mask allows (`Softmax.onlineWeight`), each
key's exponential at the row's last running maximum over the running normalizer, each block of the
normalizer added in the order `order`. -/
def onlineWeights [Context α] {batch : Shape} {rows keys : Nat} (blocks : Softmax.BlockPartition)
    (scores : Tensor α (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : Tensor.ReduceOrder) : Tensor α (batch ++ [rows, keys]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [rows, keys] c
    Softmax.onlineWeight blocks (fun j => scores.batchSlice split.1 (split.2.1, j, ()))
      (fun j => mask.elim true fun mask => mask (split.2.1, j, ())) split.2.2.1 order

/-- **Attention's weights by its schedule**: under the two-pass schedule `Attention.weights`, the
softmax of each row of the masked scores over the keys, and under the online schedule
`onlineWeights`, each with its denominator added in the order `order`. -/
def attentionWeights [Context α] {batch : Shape} {rows keys : Nat} (schedule : Softmax.Schedule)
    (scores : Tensor α (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : Tensor.ReduceOrder) : Tensor α (batch ++ [rows, keys]) :=
  match schedule with
  | .twoPass => Attention.weights scores mask order
  | .online blocks => onlineWeights blocks scores mask order

end Weights

/-- Over `ℝ`, attention's online weights are its two-pass weights, for every block partition and
order. -/
theorem onlineWeights_real {batch : Shape} {rows keys : Nat} (blocks : Softmax.BlockPartition)
    (scores : Tensor ℝ (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : ReduceOrder) :
    onlineWeights blocks scores mask order = Attention.weights scores mask := by
  have hrow {γ : Type} [Storage γ] (X : Tensor γ [rows, keys]) (p : Shape.Coord [rows, keys])
      (j : Fin keys) : (X.row p).getScalar j = X (p.1, j, ()) := by
    rw [Tensor.getScalar_eq_apply, Tensor.row_apply]
    rfl
  have hmask (p : Shape.Coord [rows, keys]) (j : Fin keys) :
      Softmax.allowed (mask.map (·.row p)) j = mask.elim true fun m => m (p.1, j, ()) := by
    cases mask <;> simp [Softmax.allowed, hrow]
  refine Tensor.ext fun c => ?_
  rw [Attention.weights_apply]
  simp only [onlineWeights, Tensor.get_ofCoordFn, Softmax.onlineWeight_eq_leftFold_real,
    Softmax.Online.onlineWeight_real]
  rw [Softmax.innermost_apply,
    ite_eq_right (show ¬([rows, keys] : Shape) = Shape.scalar from List.cons_ne_nil _ _),
    Softmax.getScalar_vec]
  simp only [hrow, hmask]
  rfl

/-- Over `ℝ`, attention's weights under either schedule, in every order, are its two-pass weights
in the left fold. -/
theorem attentionWeights_real {batch : Shape} {rows keys : Nat} (schedule : Softmax.Schedule)
    (scores : Tensor ℝ (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (order : ReduceOrder) :
    attentionWeights schedule scores mask order = Attention.weights scores mask := by
  cases schedule with
  | twoPass => exact Attention.weights_eq_leftFold_real scores mask
  | online blocks => exact onlineWeights_real blocks scores mask order

/-! ## Softmax and attention operators -/

/-- Whether an operator is a softmax whose outputs are probabilities: `softmax` or
`masked_softmax`. -/
def isProbSoftmax : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .softmax .. => true
  | _, _, .maskedSoftmax .. => true
  | _, _, _ => false

/-- An operator `isProbSoftmax` accepts is a softmax or a masked softmax. -/
theorem isProbSoftmax_cases {ins outs : List Port} (op : Op ins outs)
    (h : isProbSoftmax op = true) :
    (∃ (s : Shape) (dim : Fin s.rank) (d : Tensor.ReduceOrder), ins = [.value s] ∧
        outs = [.value s] ∧ HEq op (Op.softmax dim d)) ∨
      (∃ (s : Shape) (dim : Fin s.rank) (d : Tensor.ReduceOrder), ins = [.value s, .bool s] ∧
        outs = [.value s] ∧ HEq op (Op.maskedSoftmax dim d)) := by
  cases op <;> simp only [isProbSoftmax, Bool.false_eq_true] at h
  · exact .inl ⟨_, _, _, rfl, rfl, HEq.rfl⟩
  · exact .inr ⟨_, _, _, rfl, rfl, HEq.rfl⟩

/-- **At `ℝ`, a softmax node returns its run**, at every choice: no shortcut word reaches a softmax
over the reals (`invokeAt_of_atChoice_none`). -/
theorem softmax_invokeAt_real {ins outs : List Port} {op : Op ins outs}
    (hop : isProbSoftmax op = true) {c : Op.Choice} {xs ys : List (ErasedValue ℝ)}
    (h : (atChoice Stored.binary? c).allows op xs ys) : op.invokeAt c xs = .ok ys := by
  rcases isProbSoftmax_cases op hop with ⟨s, dim, d, rfl, rfl, heq⟩ | ⟨s, dim, d, rfl, rfl, heq⟩ <;>
  · cases heq
    exact invokeAt_of_atChoice_none rfl rfl (fun _ => rfl) h

/-- **A run of a softmax at `ℝ`, at every choice, returns probabilities**: one output, each entry in
`[0, 1]`, in every order of its denominator, with or without a mask. -/
theorem softmax_run_real {ins outs : List Port} {op : Op ins outs} (hop : isProbSoftmax op = true)
    {c : Op.Choice} {xs ys : List (ErasedValue ℝ)} (h : op.invokeAt c xs = .ok ys) :
    ∃ (s : Shape) (y : Tensor ℝ s), outs = [.value s] ∧ ys = [⟨.value s, y⟩] ∧
      ∀ i, y i ∈ Set.Icc 0 1 := by
  obtain ⟨vs, rule, -, -, hrule, -, rfl⟩ := Op.invokeAt_eq_ok_iff.mp h
  rcases isProbSoftmax_cases op hop with ⟨s, dim, d, rfl, rfl, heq⟩ | ⟨s, dim, d, rfl, rfl, heq⟩
  · cases heq
    obtain ⟨d', hd⟩ : ∃ d', (Op.softmax dim d).withChoice c = Op.softmax dim d' := ⟨_, rfl⟩
    rw [hd, Op.rule?_softmax dim d', Option.some.injEq] at hrule
    subst hrule
    exact ⟨s, _, rfl, rfl, Tensor.softmax_mem_unitInterval_real _ dim none d'⟩
  · cases heq
    obtain ⟨d', hd⟩ : ∃ d', (Op.maskedSoftmax dim d).withChoice c = Op.maskedSoftmax dim d' :=
      ⟨_, rfl⟩
    rw [hd, Op.rule?_maskedSoftmax dim d', Option.some.injEq] at hrule
    subst hrule
    exact ⟨s, _, rfl, rfl, Tensor.softmax_mem_unitInterval_real _ dim _ d'⟩

/-- Whether an operator is a masked softmax. -/
def isMaskedSoftmax : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .maskedSoftmax .. => true
  | _, _, _ => false

/-- An operator `isMaskedSoftmax` accepts is a masked softmax. -/
theorem isMaskedSoftmax_cases {ins outs : List Port} (op : Op ins outs)
    (h : isMaskedSoftmax op = true) :
    ∃ (s : Shape) (dim : Fin s.rank) (d : Tensor.ReduceOrder), ins = [.value s, .bool s] ∧
      outs = [.value s] ∧ HEq op (Op.maskedSoftmax dim d) := by
  cases op <;> simp only [isMaskedSoftmax, Bool.false_eq_true] at h
  exact ⟨_, _, _, rfl, rfl, HEq.rfl⟩

/-- Whether an operator is a softmax without a mask over an axis of positive length. -/
def isRowSoftmax : {ins outs : List Port} → Op ins outs → Bool
  | _, _, @Op.softmax s dim _ => decide (0 < s.axisSize dim)
  | _, _, _ => false

/-- An operator `isRowSoftmax` accepts is a softmax over an axis of positive length. -/
theorem isRowSoftmax_cases {ins outs : List Port} (op : Op ins outs)
    (h : isRowSoftmax op = true) :
    ∃ (s : Shape) (dim : Fin s.rank) (d : Tensor.ReduceOrder), 0 < s.axisSize dim ∧
      ins = [.value s] ∧ outs = [.value s] ∧ HEq op (Op.softmax dim d) := by
  cases op <;> simp only [isRowSoftmax, Bool.false_eq_true] at h
  exact ⟨_, _, _, of_decide_eq_true h, rfl, rfl, HEq.rfl⟩

/-- Whether an operator is scaled dot-product attention, under either schedule of its weights. -/
def isAttention : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .scaledDotProductAttention .. => true
  | _, _, _ => false

/-- An operator `isAttention` accepts is scaled dot-product attention. -/
theorem isAttention_cases {ins outs : List Port} (op : Op ins outs) (h : isAttention op = true) :
    ∃ (batch : Shape) (rows keys depth width : Nat) (masking : Op.Masking)
      (schedule : Softmax.Schedule) (sc d v : Tensor.ReduceOrder),
      ins = .value (batch ++ [rows, depth]) :: .value (batch ++ [keys, depth]) ::
        .value (batch ++ [keys, width]) :: .frozen [] :: Op.maskPorts masking [rows, keys] ∧
      outs = [.value (batch ++ [rows, width])] ∧
      HEq op (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
        (depth := depth) (width := width) masking schedule sc d v) := by
  cases op <;> simp only [isAttention, Bool.false_eq_true] at h
  exact ⟨_, _, _, _, _, _, _, _, _, _, rfl, rfl, HEq.rfl⟩

/-- **At `ℝ`, an attention node returns its run**, at every choice: no shortcut word reaches
attention over the reals (`invokeAt_of_atChoice_none`). -/
theorem attention_invokeAt_real {ins outs : List Port} {op : Op ins outs}
    (hop : isAttention op = true) {c : Op.Choice} {xs ys : List (ErasedValue ℝ)}
    (h : (atChoice Stored.binary? c).allows op xs ys) : op.invokeAt c xs = .ok ys := by
  obtain ⟨batch, rows, keys, depth, width, masking, schedule, sc, d, v, rfl, rfl, heq⟩ :=
    isAttention_cases op hop
  cases heq
  exact invokeAt_of_atChoice_none rfl rfl (fun _ => rfl) h

/-- Whether an operator is scaled dot-product attention with a mask and no batch axes. -/
def isMaskedAttention : {ins outs : List Port} → Op ins outs → Bool
  | _, _, @Op.scaledDotProductAttention batch _ _ _ _ masking _ _ _ _ =>
      batch.isEmpty && match masking with
        | .masked => true
        | .unmasked => false
  | _, _, _ => false

/-- An operator `isMaskedAttention` accepts is masked attention without batch axes. -/
theorem isMaskedAttention_cases {ins outs : List Port} (op : Op ins outs)
    (h : isMaskedAttention op = true) :
    ∃ (rows keys depth width : Nat) (schedule : Softmax.Schedule) (sc d v : Tensor.ReduceOrder),
      ins = .value ([] ++ [rows, depth]) :: .value ([] ++ [keys, depth]) ::
        .value ([] ++ [keys, width]) :: .frozen [] :: Op.maskPorts .masked [rows, keys] ∧
      outs = [.value ([] ++ [rows, width])] ∧
      HEq op (Op.scaledDotProductAttention (batch := []) (rows := rows) (keys := keys)
        (depth := depth) (width := width) .masked schedule sc d v) := by
  cases op <;> simp only [isMaskedAttention, Bool.false_eq_true] at h
  rename_i batch _ _ _ _ masking _ _ _ _
  rcases batch with _ | ⟨_, _⟩
  · cases masking
    · simp at h
    · exact ⟨_, _, _, _, _, _, _, _, rfl, rfl, HEq.rfl⟩
  · simp at h

/-- Whether an operator is scaled dot-product attention without a mask over at least one key. -/
def isRowAttention : {ins outs : List Port} → Op ins outs → Bool
  | _, _, @Op.scaledDotProductAttention _ _ keys _ _ masking _ _ _ _ =>
      match masking with
      | .unmasked => decide (0 < keys)
      | .masked => false
  | _, _, _ => false

/-- An operator `isRowAttention` accepts is attention without a mask over at least one key. -/
theorem isRowAttention_cases {ins outs : List Port} (op : Op ins outs)
    (h : isRowAttention op = true) :
    ∃ (batch : Shape) (rows keys depth width : Nat) (schedule : Softmax.Schedule)
      (sc d v : Tensor.ReduceOrder), 0 < keys ∧
      ins = .value (batch ++ [rows, depth]) :: .value (batch ++ [keys, depth]) ::
        .value (batch ++ [keys, width]) :: .frozen [] :: Op.maskPorts .unmasked [rows, keys] ∧
      outs = [.value (batch ++ [rows, width])] ∧
      HEq op (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
        (depth := depth) (width := width) .unmasked schedule sc d v) := by
  cases op <;> simp only [isRowAttention, Bool.false_eq_true] at h
  rename_i masking _ _ _ _
  cases masking
  · exact ⟨_, _, _, _, _, _, _, _, _, of_decide_eq_true h, rfl, rfl, HEq.rfl⟩
  · simp at h

end TorchLean.IR
