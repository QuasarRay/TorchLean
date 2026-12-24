/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Reading
public import TorchLean.Verify.Floats.IEEE754.Family
public import TorchLean.Tensor.Op.Table.Reduce
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Verify.Roundoff.Analysis.Rules.ReduceOrder
public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Tensor.Layers.Order
public import TorchLean.Tensor.Op.Dot

/-!
# Sums within their family bound

A sum whose order is free can return the result of any order, and every one of them is within the
family bound of the exact sum (`IEEE754.family_within_sum_zero`): in an IEEE format, a finite fold
of `n` terms from zero in any order has finite terms and lies within `((1 + u) ^ n - 1)` times the
sum of their magnitudes of their exact sum, `u` the unit roundoff.

* `Sums`: the sums of an operator's output over a configured binary format
  (`IR.Binary.Scalar f`): the output shape, the count of terms, the terms of each entry, and what
  each entry adds to its sum, if anything;
* `sums? op`: the sums of an operator on its inputs: a `reduce` sum (each fiber's entries), every
  operator whose entries are dot products (`Op.dots?`: `contract`, and `matmul` with matrix or
  vector operands and broadcast batches; the products as the scalar computes them) and a `linear`
  (its products, then the bias);
* `FamilyBound op xs ys`: every finite entry of the outputs `ys` is a sum within its family bound
  (`Sums.Within`) on the inputs `xs`;
* `familyBound_of_run`: every run of such an operator (`isSumFamily`), at every choice, so in every
  order, is within it.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Numerics.Refine (Level.within)
open TorchLean.Tensor (ReduceOrder)

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

variable {f : FloatFormat}

/-- The real value of a configured binary value. -/
noncomputable abbrev re (x : Binary.Scalar f) : ℝ := (ExecFloat.Binary.toModel x).toReal

/-- The relative bound of a sum of `n` terms in every order at the format `f`, `(1 + u) ^ n - 1`
with `u` its unit roundoff. -/
noncomputable def sumBudget (f : FloatFormat) (n : ℕ) : ℝ :=
  (1 + Model.unitRoundoffAt f) ^ n - 1

/-- The product of two configured binary values as TorchLean's scalar operations compute it, the
`Context`'s multiplication. -/
abbrev mulCtx (a b : Binary.Scalar f) : Binary.Scalar f :=
  @HMul.hMul _ _ _ (@instHMul _ Algebraic.toMul) a b

/-- The sum of two configured binary values as TorchLean's scalar operations compute it, the
`Context`'s addition. -/
abbrev addCtx (a b : Binary.Scalar f) : Binary.Scalar f :=
  @HAdd.hAdd _ _ _ (@instHAdd _ Algebraic.toAdd) a b

/-- **The sums of an operator's output** over the configured binary format `f`: each entry is the
sum of `count` terms, in some order, plus its `shift` where there is one. -/
structure Sums (f : FloatFormat) where
  /-- The shape of the output. -/
  shape : Shape
  /-- The count of terms of each entry. -/
  count : Nat
  /-- The terms of the entry at a coordinate. -/
  term : shape.Coord → Fin count → Binary.Scalar f
  /-- What the entry at a coordinate adds to its sum. -/
  shift : Option (shape.Coord → Binary.Scalar f) := none

/-- **The value `y` is a sum within its family bound** at the entry `c`: `y` is some `s`, plus the
entry's shift where there is one, the terms are finite, and `s` lies within `sumBudget f count`
times the sum of their magnitudes of their exact sum. -/
def Sums.Within (d : Sums f) (c : d.shape.Coord) (y : Binary.Scalar f) : Prop :=
  ∃ s, y = d.shift.elim s (fun b => addCtx s (b c)) ∧
    (∀ k, ExecFloat.Binary.isFinite (d.term c k) = true) ∧
    |re s - ∑ k, re (d.term c k)| ≤ sumBudget f d.count * ∑ k, |re (d.term c k)|

/-- **The sums of an operator on its inputs**: the entries of each fiber of a `reduce` sum, the
products of a `linear` with its bias as the shift, and the products of an operator whose entries
are dot products (`Op.dots?`), each as the scalar computes it; `none` at every other operator. -/
def sums? : {ins outs : List Port} → Op ins outs → Port.Values (Binary.Scalar f) ins →
    Option (Sums f)
  | _, _, .reduce (s := s) .sum dims keepdim _ _, vs => some
      { shape := s.reduce dims keepdim
        count := Shape.size (s.selectAxes dims)
        term := fun c i => vs.1 (s.reduceSource dims keepdim c (Shape.Coord.unlinearize i)) }
  | _, _, .linear (lead := lead) (inDim := inDim) (outDim := outDim) _, vs => some
      { shape := lead ++ [outDim]
        count := inDim
        term := fun c k => mulCtx (vs.1 ((Shape.Coord.appendEquiv lead [outDim] c).2.1, k, ()))
          (vs.2.2.1 ((Shape.Coord.appendEquiv lead [inDim]).symm
            ((Shape.Coord.appendEquiv lead [outDim] c).1, (k, ()))))
        shift := some fun c => vs.2.1 (Shape.Coord.appendEquiv lead [outDim] c).2 }
  | _, _, op, vs => (op.dots? vs).map fun d =>
      { shape := d.shape, count := d.count, term := fun c k => mulCtx (d.left c k) (d.right c k) }

/-- **The family bound of an operator whose entries are sums** (`sums?`), on its inputs `xs` and
outputs `ys`: `ys` is one tensor of the sums' shape, and each of its finite entries is a sum within
its family bound (`Sums.Within`), so with finite terms. Other operators have no family bound. -/
def FamilyBound {ins outs : List Port} (op : Op ins outs)
    (xs ys : List (ErasedValue (Binary.Scalar f))) : Prop :=
  ∃ vs d, Port.Values.ofErased ins xs = .ok vs ∧ sums? op vs = some d ∧
    ∃ y : Tensor (Binary.Scalar f) d.shape, ys = [⟨.value d.shape, y⟩] ∧
      ∀ c, ExecFloat.Binary.isFinite (y c) = true → d.Within c (y c)

/-- In an IEEE format, a finite fold from zero in any order has finite terms and is within the
family bound of their exact sum (`IEEE754.family_within_sum_zero` at the terms' own readings), for
every addition with the format's specification. -/
theorem fold_within_sumBudget {format : FloatFormat}
    {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]
    {cap : ExecFloat.Add (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
      plan)}
    [ExecFloat.Capability.HasSpec cap
      FloatLib.Floats.Formats.BinaryInterchange.Configured.Spec.add]
    (hformat : format.isIEEE = true) (o : ReduceOrder) {m : Nat}
    (v : Fin m →
      ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan))
    (hfin : ExecFloat.Binary.isFinite
      (o.fold m (fun a b => @HAdd.hAdd _ _ _ (@instHAdd _ (@FloatLib.Floats.execFloatAdd _ _ _ cap))
        a b) 0 v) = true) :
    (∀ k, ExecFloat.Binary.isFinite (v k) = true) ∧
    |(ExecFloat.Binary.toModel (o.fold m (fun a b => @HAdd.hAdd _ _ _
        (@instHAdd _ (@FloatLib.Floats.execFloatAdd _ _ _ cap)) a b) 0 v)).toReal -
        ∑ k, (ExecFloat.Binary.toModel (v k)).toReal| ≤
      sumBudget format m * ∑ k, |(ExecFloat.Binary.toModel (v k)).toReal| := by
  refine ⟨IEEE754.isFinite_of_isFinite_fold_add (cap := cap) o m v hfin hformat, ?_⟩
  obtain ⟨_, rfl, h⟩ := IEEE754.family_within_sum_zero (cap := cap) m (start := 0)
    ExecFloat.Binary.toReal_zero _ hformat (IEEE754.SumBudget.self m v) ⟨⟨o, trivial, rfl⟩, hfin⟩
  rwa [Level.within, Real.dist_eq] at h

/-- In an IEEE format a finite sum has a finite left operand, for every addition with the format's
specification. -/
theorem isFinite_left_of_add {format : FloatFormat}
    {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]
    {cap : ExecFloat.Add (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
      plan)}
    [ExecFloat.Capability.HasSpec cap
      FloatLib.Floats.Formats.BinaryInterchange.Configured.Spec.add]
    (hformat : format.isIEEE = true)
    {s b : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
      plan)}
    (h : ExecFloat.Binary.isFinite (@HAdd.hAdd _ _ _
      (@instHAdd _ (@FloatLib.Floats.execFloatAdd _ _ _ cap)) s b) = true) :
    ExecFloat.Binary.isFinite s = true :=
  (ExecFloat.Binary.isFinite_of_isFinite_add h hformat).1

/-- Whether an operator's entries are sums whose family bound `FamilyBound` states: a `reduce`
sum, a `linear`, and every operator whose entries are dot products (`Op.dotCount?`). -/
def isSumFamily : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .reduce op .. => op == .sum
  | _, _, .linear .. => true
  | _, _, op => op.dotCount?.isSome

/-- **A run of a sum at every choice is within its family bound**, in an IEEE format. -/
theorem familyBound_of_run (hformat : f.isIEEE = true) {ins outs : List Port} {op : Op ins outs}
    (hop : isSumFamily op = true) {c : Op.Choice} {xs ys : List (ErasedValue (Binary.Scalar f))}
    (h : op.invokeAt c xs = .ok ys) : FamilyBound op xs ys := by
  obtain ⟨vs, rule, -, hvs, hrule, -, rfl⟩ := Op.invokeAt_eq_ok_iff.mp h
  have dots (hd : (op.withChoice c).dotCount?.isSome = true)
      (hs : ∀ d, (op.withChoice c).dots? vs = some d → ∃ d', sums? op vs = some d' ∧
        d' = { shape := d.shape, count := d.count
               term := fun c k => mulCtx (d.left c k) (d.right c k) }) :
      FamilyBound op xs (rule.forward vs).toErased := by
    obtain ⟨d, hd⟩ : ∃ d, (op.withChoice c).dots? vs = some d := by
      have hiff : ((op.withChoice c).dots? vs).isSome = (op.withChoice c).dotCount?.isSome := by
        generalize op.withChoice c = op'
        cases op' <;> rfl
      rw [hd] at hiff
      exact Option.isSome_iff_exists.1 hiff
    obtain ⟨_, hs, rfl⟩ := hs d hd
    refine ⟨vs, _, hvs, hs, _, Op.toErased_forward_of_dots? hd hrule, fun o ho => ?_⟩
    rw [Tensor.get_ofCoordFn] at ho ⊢
    exact ⟨_, rfl, fold_within_sumBudget hformat d.order _ ho⟩
  cases op <;> simp only [isSumFamily, Op.dotCount?, Option.isSome_none, Bool.false_eq_true] at hop
  case reduce s rop dims keepdim hdims order =>
    simp only [beq_iff_eq] at hop
    subst hop
    obtain ⟨o, ho⟩ : ∃ o, (Op.reduce (s := s) .sum dims keepdim hdims order).withChoice c =
        Op.reduce .sum dims keepdim hdims o := ⟨_, rfl⟩
    rw [ho, Op.rule?_reduce _ _ _ _ o, Option.some.injEq] at hrule
    subst hrule
    refine ⟨vs, _, hvs, rfl, _, rfl, fun c' hc => ?_⟩
    rw [@Tensor.reduce_sum_apply_eq_fold _ _ s Algebraic.toAdd Algebraic.toZero] at hc ⊢
    exact ⟨_, rfl, fold_within_sumBudget hformat o _ hc⟩
  case linear lead inDim outDim order =>
    obtain ⟨o, ho⟩ : ∃ o, (Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)
        order).withChoice c = Op.linear o := ⟨_, rfl⟩
    rw [ho, Op.rule?_linear o, Option.some.injEq] at hrule
    subst hrule
    obtain ⟨W, b, x, ⟨⟩⟩ := vs
    refine ⟨(W, b, x, ()), _, hvs, rfl, _, rfl, fun c' hc => ?_⟩
    have he := @Linear.batchForward_apply_eq_fold _ _ Algebraic.toAdd Algebraic.toMul
      Algebraic.toZero lead _ _ { weight := W, bias := b } x o c'
    refine ⟨_, he, fold_within_sumBudget hformat o _ ?_⟩
    exact isFinite_left_of_add hformat ((congrArg _ he).symm.trans hc)
  case contract => exact dots rfl fun d hd => by cases hd; exact ⟨_, rfl, rfl⟩
  case matmul => exact dots rfl fun d hd => by cases hd; exact ⟨_, rfl, rfl⟩

end TorchLean.IR
