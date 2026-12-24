/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Semantics
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Reduce.FusedDot
public import TorchLean.Tensor.Reduce.Order.Matmul

/-!
# The dot products of an operator, accumulated and contracted

Each output entry of `Op.contract` and `Op.matmul` is a dot product: the fold, in the operator's
order, of the products of pairs of input entries. `Op.dots?` gives those dot products on the
inputs (`Op.Dots`: the output shape, the count of terms, the order and the two factors of each term
of each entry), and `Op.toErased_forward_of_dots?` proves that at every order the operator's
forward computes each entry as that fold from zero (through `Tensor.contract_eq_fold` and
`Tensor.matmulCommonBatch_apply_eq_fold`, the entry of a batched matrix product in every order).
`Op.dotCount?` is the count of terms from the operator alone, and an operator adds its dot
products in its order (`Op.order?_of_dots?`), the one a choice sets at every order site
(`Op.order?_withChoice_const`).

## The reading of accumulation and contraction

A spec may let the partial sums of a dot product be kept in a format other than the result's (the
choice's `accumulate`) and a product be fused into the addition that takes it (`fma`).
`Op.dotSpec acc c` is that reading at the choice `c`, the `fused` argument of `Op.allowedWith`:

- at `Op.contract` and `Op.matmul`, every output entry is a result of its dot product along an
  admissible witness (`FusedDot.Witness`) that follows the operator's order at `c` and fuses no
  product unless `c.fma`, computed by an arithmetic `c` allows (`Op.Choice.dots`): the scalar's
  own (`Op.nativeDot`, its fused multiply-add where it has one) when the partial sums stay in the
  result's format, or the arithmetic `acc G` of a format `G` that `c.accumulate` lists, all the
  partial sums of one dot product in that format;
- at every other operator, the run at the choice (`Op.invokeAt`).

`Op.invokeDot` computes one result along a given witness, checking it in linear time, and
`Op.invokeDot_sound` proves it is a result `Op.dotSpec` allows. Where the partial sums stay in the
result's format, the run at the choice is one too (`Op.invokeAt_dotSpec`), so letting products be
fused only adds results. `Op.Accumulators` gives a scalar's arithmetic per accumulator format; the
reference runtime's, by casts to nearest and the format's own operations, is
`TorchLean.Witness.accumulators`.
-/

@[expose] public section

namespace TorchLean

open Tensor (ReduceOrder)
open Shape (Coord)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)


/-! ## The dot products of an operator -/

/-- **The dot products of an operator's output**: its shape, the count of terms of each entry, the
order each entry adds its products in, and the two factors of each term of each entry. -/
structure Op.Dots (α : Type) where
  /-- The shape of the output. -/
  shape : Shape
  /-- The count of terms of each entry. -/
  count : Nat
  /-- The order each entry adds its products in. -/
  order : ReduceOrder
  /-- The left factor of term `k` of the entry at a coordinate. -/
  left : shape.Coord → Fin count → α
  /-- The right factor of term `k` of the entry at a coordinate. -/
  right : shape.Coord → Fin count → α

namespace Op

variable {α : Type} [Storage α] {ins outs : List Port}

/-- The count of terms of each output entry of an operator whose entries are dot products: the
size of the contracted axes of `Op.contract` and the inner dimension of `Op.matmul`, and `none` at
every other operator. -/
def dotCount? : {ins outs : List Port} → Op ins outs → Option Nat
  | _, _, .contract (s := s) dims _ _ _ => some (Shape.size ((dims.map Prod.fst).map s.extent))
  | _, _, .matmul (n := n) .. => some n
  | _, _, _ => none

/-- **The dot products of an operator on its inputs.** At `Op.contract`, the terms of an output
entry are the entries it pairs, the contracted coordinates in row-major order (`Tensor.contract`);
at `Op.matmul`, those of the entry of the product of the operands read as matrices, their batch
prefixes broadcast (`Tensor.batchMatmul`), with the same row-major index; `none` at every other
operator. -/
def dots? : {ins outs : List Port} → Op ins outs → Port.Values α ins → Option (Dots α)
  | _, _, .contract (s := s) (t := t) dims batchDims h order, xs => some
      { shape := s.contract t dims batchDims
        count := Shape.size ((dims.map Prod.fst).map s.extent)
        order
        left := fun o i => xs.1 (s.contractLeft t dims batchDims (Coord.reindexEq rfl o)
          (Coord.unlinearize i))
        right := fun o i => xs.2.1 (h.contractRight (Coord.reindexEq rfl o) (Coord.unlinearize i)) }
  | _, _, .matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m) (n := n)
      (p := p) lv rv hl hr broadcastA broadcastB order, xs =>
      let A := Tensor.broadcast (Tensor.reshape xs.1 _ (Shape.size_matmulLeft hl _ _)) _
        (Shape.CanBroadcastTo.concat_right [m, n] broadcastA).dims
        (Shape.CanBroadcastTo.concat_right [m, n] broadcastA).broadcastDims
      let B := Tensor.broadcast (Tensor.reshape xs.2.1 _ (Shape.size_matmulRight hr _ _)) _
        (Shape.CanBroadcastTo.concat_right [n, p] broadcastB).dims
        (Shape.CanBroadcastTo.concat_right [n, p] broadcastB).broadcastDims
      let split (c : (Shape.matmulOut lv rv batch m p).Coord) := Coord.appendEquiv batch [m, p]
        (Coord.unlinearize (Fin.cast (Shape.size_matmulOut hl hr batch) (Coord.linearize c)))
      some
      { shape := Shape.matmulOut lv rv batch m p
        count := n
        order
        left := fun c k =>
          A ((Coord.appendEquiv batch [m, n]).symm ((split c).1, (split c).2.1, k, PUnit.unit))
        right := fun c k =>
          B ((Coord.appendEquiv batch [n, p]).symm ((split c).1, k, (split c).2.2.1, PUnit.unit)) }
  | _, _, _, _ => none

/-- An operator with dot products on its inputs has one output, a tensor of their shape. -/
theorem outs_of_dots? {op : Op ins outs} {xs : Port.Values α ins} {d : Dots α}
    (h : op.dots? xs = some d) : outs = [Port.value d.shape] := by
  unfold dots? at h
  split at h <;> first | (cases h; rfl) | cases h

/-- An operator with dot products on its inputs has their count of terms. -/
theorem dotCount?_of_dots? {op : Op ins outs} {xs : Port.Values α ins} {d : Dots α}
    (h : op.dots? xs = some d) : op.dotCount? = some d.count := by
  unfold dots? at h
  split at h <;> first | (cases h; rfl) | cases h

/-- The output of a dot-product operator whose entries are `entry`. -/
def Dots.output (d : Dots α) (entry : d.shape.Coord → α) : List (ErasedValue α) :=
  [⟨.value d.shape, Tensor.ofCoordFn entry⟩]

/-- The output of an operator with dot products is at its output ports. -/
theorem output_ports_of_dots? {op : Op ins outs} {xs : Port.Values α ins} {d : Dots α}
    (h : op.dots? xs = some d) (entry : d.shape.Coord → α) :
    (d.output entry).map Sigma.fst = outs := by
  rw [outs_of_dots? h]
  rfl

/-- **The forward of a dot-product operator adds the products of each entry in its order**: the
output of `Op.contract` and `Op.matmul` is, at every order, the order's fold from zero of the
products of each entry's terms. -/
theorem toErased_forward_of_dots? [Context α] [Capabilities α] {op : Op ins outs}
    {xs : Port.Values α ins} {d : Dots α} (hd : op.dots? xs = some d) {rule : Rule α ins outs}
    (hr : op.rule? = some rule) :
    Port.Values.toErased outs (rule.forward xs) =
      d.output fun c => d.order.fold d.count (· + ·) 0 fun k => d.left c k * d.right c k := by
  unfold dots? at hd
  split at hd
  · cases hd
    rw [rule?_contract _ _ _ _] at hr
    cases hr
    simp only [Port.Values.toErased, Dots.output, List.cons.injEq, and_true]
    exact congrArg _ (Tensor.contract_eq_fold _ _ _ _ _ _ _ _)
  · cases hd
    rw [rule?_matmul _ _ _ _ _ _ _] at hr
    cases hr
    simp only [Port.Values.toErased, Dots.output, List.cons.injEq, and_true]
    refine congrArg _ (Tensor.ext fun c => ?_)
    rw [Tensor.reshape_apply, Tensor.get_ofCoordFn]
    unfold Tensor.batchMatmul
    rw [Tensor.matmulCommonBatch_apply_eq_fold]
  · cases hd

/-- A choice keeps the constructor of an operator, so its count of dot-product terms. -/
@[simp] theorem dotCount?_withChoice (op : Op ins outs) (c : Choice) :
    (op.withChoice c).dotCount? = op.dotCount? := by
  cases op <;> rfl

/-- An operator with dot products adds them in its order. -/
theorem order?_of_dots? {op : Op ins outs} {xs : Port.Values α ins} {d : Dots α}
    (h : op.dots? xs = some d) : op.order? = some d.order := by
  unfold dots? at h
  split at h <;> first | (cases h; rfl) | cases h

/-- A key of a list keeps its value when every value is replaced by `o`. -/
private theorem lookup_map_const {σ : Type} (o : σ) :
    ∀ (l : List (String × σ)) (p : String × σ), p ∈ l →
      (l.map fun q => (q.1, o)).lookup p.1 = some o
  | [], _, h => absurd h (List.not_mem_nil)
  | q :: l, p, h => by
    simp only [List.map_cons, List.lookup_cons]
    by_cases hk : p.1 = q.1
    · simp [hk]
    · rcases List.mem_cons.1 h with rfl | h
      · exact absurd rfl hk
      · have hne : (p.1 == q.1) = false := by simpa using hk
        rw [hne]
        exact lookup_map_const o l p h

/-- **An operator at a choice that sets every order site to `o` adds its reductions in `o`.** -/
theorem order?_withChoice_const (op : Op ins outs) (o : Tensor.ReduceOrder)
    {c : Choice} (hc : c.orders = op.orders.map fun q => (q.1, o)) (hne : op.orders ≠ []) :
    (op.withChoice c).order? = some o := by
  have horders : (op.withChoice c).orders = op.orders.map fun q => (q.1, o) := by
    simp only [withChoice, orders_mapSchedules, orders_mapOrders, hc]
    refine List.map_congr_left fun p hp => ?_
    rw [lookup_map_const o op.orders p hp]
    rfl
  unfold order?
  rw [horders]
  obtain ⟨q, l, hl⟩ := List.exists_cons_of_ne_nil hne
  simp [hl]

/-! ## Accumulation and contraction at the dot-product operators -/

/-- The arithmetic of the partial sums of a dot product in each format a scalar can keep them in:
`acc G` keeps them in `G` (`FusedDot.Dot`), and `none` where the scalar has no such arithmetic. -/
abbrev Accumulators (α : Type) := FloatFormat → Option ((γ : Type) × FusedDot.Dot α γ)

variable [Context α] [Capabilities α]

/-- A scalar's own dot product: partial sums in its own format, products formed and rounded by its
multiplication, and its fused multiply-add where it has one (`Op.Capabilities.fma?`); without one
a pair is its rounded product added. -/
def nativeDot : FusedDot.Dot α α :=
  .native (match Capabilities.fma? (α := α) with
    | some f => f.fma
    | none => fun x y z => x * y + z)

/-- The arithmetic a choice lets each dot product use: the scalar's own (`nativeDot`) where the
choice keeps the partial sums in the result's format, and otherwise that of each format the choice
lists in which the scalar can keep them (`acc`). -/
def Choice.dots (acc : Accumulators α) (c : Choice) : List ((γ : Type) × FusedDot.Dot α γ) :=
  if c.accumulate.isEmpty then [⟨α, nativeDot⟩] else c.accumulate.filterMap acc

/-- The witnesses a choice admits for a dot product that adds its terms in the order `o`: those
that follow `o` (`FusedDot.Witness.Follows`) and fuse no product unless the choice lets products be
fused. -/
def Choice.Witnesses (c : Choice) (o : ReduceOrder) {n : Nat} (w : FusedDot.Witness n) : Prop :=
  w.Follows o ∧ (c.fma = true ∨ w.Rounded)

/-- **The results of an operator at a choice that sets how its sums accumulate and whether its
products are fused**, the reading of a choice's `accumulate` and `fma` coordinates that
`Op.allowedWith` takes. At an operator whose entries are dot products (`Op.dotCount?`: `Op.contract`
and `Op.matmul`), the inputs read at its ports and pass, at the choice, the attribute check in the
left fold and the rule's value check, and every output entry is a result of its dot product by an
arithmetic the choice allows (`Choice.dots`), along an admissible witness the choice admits
(`FusedDot.Dot.family`): each product rounded or, where `c.fma`, fused into the addition that takes
it, and the partial sums in the result's format, or all of them in one format `c.accumulate`
lists. At every other operator, the run at the choice (`Op.invokeAt`). -/
def dotSpec (acc : Accumulators α) (c : Choice) : Semantics α :=
  ⟨fun {ins outs} (op : Op ins outs) xs ys =>
    if op.dotCount?.isSome then
      ∃ vs rule d, (op.withChoice c).withLeftFold.check = .ok () ∧
        Port.Values.ofErased ins xs = .ok vs ∧ (op.withChoice c).rule? (α := α) = some rule ∧
        rule.validate vs = .ok () ∧ (op.withChoice c).dots? vs = some d ∧
        ∃ entry, ys = d.output entry ∧ ∀ o, ∃ D ∈ c.dots acc,
          D.2.family (c.Witnesses d.order) none (d.left o, d.right o) (entry o)
    else op.invokeAt c xs = .ok ys⟩

/-- **One output of a dot-product operator at a choice, along one witness**: the stages of
`Op.invokeAt` at `op.withChoice c`, then each output entry computed by `D` along `w`
(`FusedDot.Dot.eval`), where `w` is admissible, follows the order of the operator at the choice and
fuses no product unless `c.fma`. It fails at an operator without dot products and at a witness of
another count of terms. Each check is linear in the witness. -/
def invokeDot {γ : Type} (op : Op ins outs) (c : Choice) (D : FusedDot.Dot α γ) {n : Nat}
    (w : FusedDot.Witness n) (inputs : List (ErasedValue α)) :
    Except String (List (ErasedValue α)) := do
  (op.withChoice c).withLeftFold.check
  let some rule := (op.withChoice c).rule? (α := α) | throw noRule
  let xs ← Port.Values.ofErased ins inputs
  rule.validate xs
  let some d := (op.withChoice c).dots? xs
    | throw "op: the operator computes no dot products"
  if h : n = d.count then
    let w' : FusedDot.Witness d.count := h ▸ w
    unless w'.admissible? false do
      throw "witness: the dot tree reads a term twice or not at all, or has a node of two pairs"
    unless decide (w'.Follows d.order) do
      throw "witness: the dot tree does not add the terms in the operator's order"
    unless c.fma || w'.rounded? do
      throw "witness: the dot tree fuses a product where fused products are not allowed"
    pure (d.output fun o => D.eval w' none (d.left o) (d.right o))
  else throw s!"witness: a dot tree of {n} terms at an operator of {d.count}"

/-- **The output along a witness is a result the choice allows** when its arithmetic is one the
choice allows. -/
theorem invokeDot_sound {acc : Accumulators α} {c : Choice} {γ : Type} {D : FusedDot.Dot α γ}
    (hD : ⟨γ, D⟩ ∈ c.dots acc) {op : Op ins outs} {n : Nat} {w : FusedDot.Witness n}
    {xs ys : List (ErasedValue α)} (h : op.invokeDot c D w xs = .ok ys) :
    dotSpec acc c op xs ys := by
  unfold invokeDot at h
  cases hck : (op.withChoice c).withLeftFold.check with
  | error e => simp [hck, bind, Except.bind] at h
  | ok u =>
    cases hr : (op.withChoice c).rule? (α := α) with
    | none => simp [hck, hr, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
    | some rule =>
      cases hvs : Port.Values.ofErased ins xs with
      | error e => simp [hck, hr, hvs, bind, Except.bind] at h
      | ok vs =>
        cases hval : rule.validate vs with
        | error e => simp [hck, hr, hvs, hval, bind, Except.bind] at h
        | ok u' =>
          cases hd : (op.withChoice c).dots? vs with
          | none =>
            simp [hck, hr, hvs, hval, hd, bind, Except.bind, throw, throwThe,
              MonadExceptOf.throw] at h
          | some d =>
            simp only [hck, hr, hvs, hval, hd, bind, Except.bind] at h
            split at h
            · rename_i hn
              subst hn
              simp only at h
              by_cases ha : w.admissible? false = true
              · by_cases hf : decide (w.Follows d.order) = true
                · by_cases hp : (c.fma || w.rounded?) = true
                  · simp only [ha, hf, hp, ↓reduceIte, pure,
                      Except.pure, Except.ok.injEq] at h
                    have hsome : op.dotCount?.isSome = true := by
                      rw [← dotCount?_withChoice op c, dotCount?_of_dots? hd]
                      rfl
                    simp only [dotSpec, hsome, ↓reduceIte]
                    refine ⟨vs, rule, d, hck, hvs, hr, hval, hd, _, h.symm, fun o =>
                      ⟨⟨γ, D⟩, hD, w, ⟨of_decide_eq_true hf, ?_⟩,
                        FusedDot.Witness.admissible?_iff.1 ha, rfl⟩⟩
                    rcases Bool.or_eq_true_iff.1 hp with hfma | hround
                    · exact .inl hfma
                    · exact .inr (FusedDot.Witness.rounded?_iff.1 hround)
                  · simp [ha, hf, hp, throw, throwThe, MonadExceptOf.throw] at h
                · simp [ha, hf, throw, throwThe, MonadExceptOf.throw] at h
              · simp [ha, throw, throwThe, MonadExceptOf.throw] at h
            · simp [throw, throwThe, MonadExceptOf.throw] at h

/-- **At a choice that keeps the partial sums in the result's format, the run at the choice is a
result the choice allows**, whatever it says of fused products: at a dot-product operator each
entry is its dot product along the rounded witness of the operator's order. -/
theorem invokeAt_dotSpec (acc : Accumulators α) {c : Choice} (hc : c.accumulate = [])
    {op : Op ins outs} {xs ys : List (ErasedValue α)} (h : op.invokeAt c xs = .ok ys) :
    dotSpec acc c op xs ys := by
  by_cases hsome : op.dotCount?.isSome = true
  · obtain ⟨vs, rule, hck, hvs, hr, hval, rfl⟩ := invokeAt_eq_ok_iff.1 h
    obtain ⟨d, hd⟩ : ∃ d, (op.withChoice c).dots? vs = some d := by
      have hiff : ((op.withChoice c).dots? vs).isSome = (op.withChoice c).dotCount?.isSome := by
        generalize op.withChoice c = op'
        cases op' <;> rfl
      rw [dotCount?_withChoice, hsome] at hiff
      exact Option.isSome_iff_exists.1 hiff
    simp only [dotSpec, hsome, ↓reduceIte]
    refine ⟨vs, rule, d, hck, hvs, hr, hval, hd, _, toErased_forward_of_dots? hd hr, fun o =>
      ⟨⟨α, nativeDot⟩, by simp [Choice.dots, hc], FusedDot.Witness.ofOrder d.order d.count,
        ⟨FusedDot.Witness.follows_ofOrder _ _, .inr (FusedDot.Witness.rounded_ofOrder _ _)⟩,
        FusedDot.Witness.admissible_ofOrder _ _, FusedDot.Dot.eval_ofOrder _ _ _ _ _⟩⟩
  · simp only [dotSpec, hsome, Bool.false_eq_true, ↓reduceIte]
    exact h

end Op

end TorchLean
