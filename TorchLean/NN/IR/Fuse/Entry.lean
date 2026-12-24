/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Fuse
public import TorchLean.CUDA.Kernel.Strided
public import TorchLean.NN.IR.Fuse.Native
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Op.Table.Movement
public import TorchLean.Tensor.Op.Table.Reduce

/-!
# The entry of an operator's output as a kernel expression

`Op.entry? op` gives, for an operator with one value output, the entry of that output at an index
as a kernel expression over the operator's inputs, input `k` loaded as operand `k` at a flat index
(`Kernel.Expr.load`). It covers the operators whose entry reads its inputs at positions the
expression language computes:

* entry by entry, on scalars: `add`, `sub`, `mul`, true `div`, `neg`, `maximum`, `minimum`,
  `square`, `reciprocal`, `relu`, `sigmoid`, `silu`, the tanh `gelu`, and the functions the kernel
  language has (`Op.Entry.ofUnary`);
* movements: `reshape`, `broadcast`, `permute` and `slice`, one read at a strided position;
* reductions: sums and means in the left fold, and in the grid order where a fiber is one block.

Every other operator gives `none`, and a region of a graph cuts there
(`TorchLean.NN.IR.Fuse.Region`). An entrywise entry loads each input once and binds it
(`Kernel.Expr.letIn`), so that a producer inlined into it is computed once.

Each entry carries its soundness (`Op.Entry.sound`): for every arithmetic that computes the scalar
type's own operations (`Fuse.Agrees`), every rule the operator has, every input values and every
reader that returns their entries in bounds (`Fuse.Reads`), the expression at index `i` is the
rule's output entry `i`. The proof is one arm per operator, by the arm of `Op.rule?`, and never
one per fusion: a region's expression is the consumers' entries with each operand bound to its
producer's (`Kernel.Expr.eval_bindLoads`).
-/

@[expose] public section

namespace TorchLean.IR.Fuse

open Kernel
open FloatLib.Numerics (MathFunctions)

variable {α : Type} [Storage α]

/-- The function of one scalar that the kernel's `u` names, as the scalar type's context computes
it: the absolute value of `Algebraic`, FloatLib's elementary functions (`MathFunctions`) and the
context's `log1p` and `expm1`. -/
def unaryFn [Context α] : UnaryOp → α → α
  | .abs => Algebraic.abs
  | .sqrt => MathFunctions.sqrt
  | .exp => MathFunctions.exp
  | .log => MathFunctions.log
  | .log1p => Context.log1p
  | .tanh => MathFunctions.tanh
  | .sin => MathFunctions.sin
  | .cos => MathFunctions.cos
  | .sinh => MathFunctions.sinh
  | .cosh => MathFunctions.cosh
  | .expm1 => Context.expm1

/-- An arithmetic that computes the scalar type's own addition, subtraction, multiplication,
division, negation, square, order and functions of one scalar, and in which its ReLU, extrema and
sigmoid are the tests and quotients stated, as `Kernel.Arithmetic.ofFunctions` does at `Float32` and
`Float` (`agrees_float32`, `agrees_float`). -/
structure Agrees [Context α] (A : Arithmetic α) : Prop where
  /-- Addition. -/
  add : ∀ x y, A.binary .add x y = x + y
  /-- Subtraction. -/
  sub : ∀ x y, A.binary .sub x y = x - y
  /-- Multiplication. -/
  mul : ∀ x y, A.binary .mul x y = x * y
  /-- Division. -/
  div : ∀ x y, A.binary .div x y = x / y
  /-- Negation. -/
  neg : ∀ x, A.neg x = -x
  /-- The square, a product of a value with itself. -/
  square : ∀ x, A.binary .mul x x = Algebraic.square x
  /-- Division by a count that every binary format of at least 24 bits of precision holds
  exactly, as a mean divides (`Algebraic.divNat`). -/
  divNat : ∀ x (n : Nat), n ≤ 2 ^ 24 → A.binary .div x (n : α) = Algebraic.divNat x n
  /-- The functions of one scalar. -/
  unary : ∀ u x, A.unary u x = unaryFn u x
  /-- The strict order. -/
  lt : ∀ x y, A.compare .lt x y = decide (x < y)
  /-- The ReLU by tests: a positive value and a NaN are kept, and every other value gives `0`. -/
  relu : ∀ x, Activation.relu x = if 0 < x then x else if A.test .nan x = true then x else 0
  /-- The IEEE maximum by tests. -/
  maximum : ∀ x y, Context.maximum x y = extremum (A.test .nan) (A.test .signBit) x y x y
  /-- The IEEE minimum by tests. -/
  minimum : ∀ x y, Context.minimum x y = extremum (A.test .nan) (A.test .signBit) x y y x
  /-- The sigmoid as its ordinary quotient. -/
  sigmoid : ∀ x : α, Context.sigmoid x =
    (if x > 0 then 1 else MathFunctions.exp (if x > 0 then -x else x)) /
      (1 + MathFunctions.exp (if x > 0 then -x else x))

/-- `Float32`'s arithmetic (`Arithmetic.ofFunctions`) agrees with its context: a count of at most
`2 ^ 24` is one host division (`Numeric.HostFloat.divNat`). -/
theorem agrees_float32 : Agrees (Arithmetic.ofFunctions (α := Float32)) :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl, fun _ => rfl,
    fun _ n hn => by
      have h : n ≤ 2 ^ ((Numeric.HostFloat.format Float32).fracWidth + 1) := hn
      show _ = Numeric.HostFloat.divNat _ n
      simp only [Numeric.HostFloat.divNat, h, ↓reduceIte]
      rfl,
    fun u _ => by cases u <;> rfl, fun _ _ => rfl, relu_float32,
    fun x y => (extrema_float32 x y).1, fun x y => (extrema_float32 x y).2,
    sigmoid_float32⟩

/-- `Float`'s arithmetic (`Arithmetic.ofFunctions`) agrees with its context: a count of at most
`2 ^ 24` is one host division (`Numeric.HostFloat.divNat`). -/
theorem agrees_float : Agrees (Arithmetic.ofFunctions (α := Float)) :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl, fun _ => rfl,
    fun _ n hn => by
      have h : n ≤ 2 ^ ((Numeric.HostFloat.format Float).fracWidth + 1) :=
        Nat.le_trans hn (Nat.pow_le_pow_right (by decide) (by decide))
      show _ = Numeric.HostFloat.divNat _ n
      simp only [Numeric.HostFloat.divNat, h, ↓reduceIte]
      rfl,
    fun u _ => by cases u <;> rfl, fun _ _ => rfl, relu_float,
    fun x y => (extrema_float x y).1, fun x y => (extrema_float x y).2,
    sigmoid_float⟩

/-- `read` returns the entries of the value inputs `xs` in bounds, input `k` from operand `k`:
at every flat index `j` below its size and within the expression language's unsigned addressing,
operand `k` reads entry `j` of the input. Inputs at other ports constrain nothing. -/
def Reads (read : Reader α) : {ins : List Port} → Port.Values α ins → (k : Nat := 0) → Prop
  | [], _, _ => True
  | ⟨.scalar .value, t⟩ :: _, xs, k =>
      (∀ j (hj : j < t.size), j < 2 ^ 64 →
          read k j.toUInt64 = .ok (Tensor.getFlat xs.1 ⟨j, hj⟩)) ∧
        Reads read xs.2 (k + 1)
  | _ :: _, xs, k => Reads read xs.2 (k + 1)

/-- Operand `k` read at the output index. -/
abbrev operand (k : Nat) : Expr α [.index] .scalar := .load k (.var .zero)

/-! ## Strided reads -/

/-- The entry that reads operand `0` at the strided offset of the output index: `base` plus its
weighted index (`Tensor.pullStrided`). -/
def stridedExpr (base : Nat) (pairs : List (Nat × Nat)) : Expr α [.index] .scalar :=
  .load 0 (.indexBinary .add (.index base.toUInt64) (weightedExpr pairs))

/-- Whether a strided read of an input of shape `s` at `base` with the pairs `pairs` stays within
the expression language's indices: the input's size, the base and every size and weight below
`2 ^ 64`. -/
def stridedAddressable (s : Shape) (base : Nat) (pairs : List (Nat × Nat)) : Bool :=
  decide (s.size < 2 ^ 64) && decide (base < 2 ^ 64) && addressable pairs

/-- **A strided read is the strided pull.** At every index of the output, the strided expression
reads the input's entry that `Tensor.pullStrided base w` places there, where the read stays within
the expression language's indices. -/
theorem stridedExpr_sound {s t : Shape} (base : Nat) (w : List Nat)
    (hlt : ∀ o : Fin (Shape.size t),
      base + Shape.weightedIndex (Shape.strideWeights t w) o.val < Shape.size s)
    (hg : stridedAddressable s base (Shape.strideWeights t w) = true) (A : Arithmetic α)
    (xs : Port.Values α [⟨.scalar .value, s⟩]) (read : Reader α) (hread : Reads read xs)
    (i : Nat) (hi : i < t.size) (h64 : i < 2 ^ 64) :
    (stridedExpr base (Shape.strideWeights t w)).evalAt A read i.toUInt64 =
      .ok (Tensor.getFlat (Tensor.pullStrided base w hlt xs.1) ⟨i, hi⟩) := by
  simp only [stridedAddressable, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨hs, hb⟩, hpairs⟩ := hg
  have hj : base + Shape.weightedIndex (Shape.strideWeights t w) i < s.size := hlt ⟨i, hi⟩
  have hw : Shape.weightedIndex (Shape.strideWeights t w) i < 2 ^ 64 := by omega
  have hj64 : base + Shape.weightedIndex (Shape.strideWeights t w) i < 2 ^ 64 := by omega
  have hidx := eval_weightedExpr A read (Shape.strideWeights t w) (Env.output (α := α) i.toUInt64)
    i rfl h64 hpairs hw
  obtain ⟨h0, -⟩ := hread
  have hsum : base.toUInt64 + (Shape.weightedIndex (Shape.strideWeights t w) i).toUInt64 =
      (base + Shape.weightedIndex (Shape.strideWeights t w) i).toUInt64 := by
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_add, Nat.toNat_toUInt64_of_lt hb, Nat.toNat_toUInt64_of_lt hw,
      Nat.toNat_toUInt64_of_lt hj64, Nat.mod_eq_of_lt hj64]
  rw [Tensor.pullStrided_eq_pullFlat, Tensor.getFlat_pullFlat]
  simp only [stridedExpr, Expr.evalAt, Expr.eval, hidx, bind, Except.bind, pure, Except.pure,
    IndexOp.eval, hsum]
  exact h0 _ hj hj64

omit [Storage α] in
/-- A fold whose step at each counter `j` below `n` returns `f acc j` runs `Fin.foldl n f`. -/
theorem iterate_eq_foldl {β : Type} (step : UInt64 → β → Except Error β) :
    ∀ (n : Nat) (f : β → Fin n → β) (a : β),
      (∀ (j : Fin n) (acc : β), step j.val.toUInt64 acc = .ok (f acc j)) →
      iterate step n 0 a = .ok (Fin.foldl n f a)
  | 0, _, _, _ => rfl
  | n + 1, f, a, h => by
    rw [iterate_succ, iterate_eq_foldl step n (fun acc j => f acc j.castSucc) a
      (fun j acc => h j.castSucc acc), Fin.foldl_succ_last]
    simp only [bind, Except.bind, UInt64.zero_add]
    exact h (Fin.last n) _

/-- The left-fold sum of a fiber: output index `o` (the newest variable) reads operand `0` at its
base offset, the weighted index of `o` with `axes`, plus the offset of each fiber position `k < n`,
the weighted index of `k` with `fiber`, and adds the entries to `+0` in the order of `k`. -/
def sumExpr [Zero α] (axes fiber : List (Nat × Nat)) (n : Nat) : Expr α [.index] .scalar :=
  .letIn (weightedExpr axes)
    (.fold (.index n.toUInt64) (.scalar 0)
      (.binary .add (.var .zero)
        (.load 0 (.indexBinary .add (.var (.succ (.succ .zero)))
          (.letIn (.var (.succ .zero)) (weightedExpr fiber))))))

/-- The base pairs, fiber pairs and fiber size of a sum over `dims` (`Tensor.reduceFast`'s plan). -/
def sumPlan (s : Shape) (dims : List (Fin s.rank)) (keepdim : Bool) :
    List (Nat × Nat) × List (Nat × Nat) × Nat :=
  ((s.reduce dims keepdim).strideWeights (s.reduceWeights dims keepdim),
    (s.selectAxes dims).strideWeights ((s.sortedAxes dims).map s.stride),
    Shape.size (s.selectAxes dims))

/-- Whether the reads of a sum over `dims` stay within the expression language's indices: the
input's size, the fiber's size and every size and weight of both plans below `2 ^ 64`. -/
def sumAddressable (s : Shape) (dims : List (Fin s.rank)) (keepdim : Bool) : Bool :=
  decide (s.size < 2 ^ 64) && decide ((sumPlan s dims keepdim).2.2 < 2 ^ 64) &&
    addressable (sumPlan s dims keepdim).1 && addressable (sumPlan s dims keepdim).2.1

/-- An entry of a left-fold sum over `dims` is the fold of its fiber's entries, each at the
entry's base offset plus the fiber offset, from `+0` in the order of the fiber. -/
theorem getFlat_reduce_sum_leftFold [Add α] [Zero α] {s : Shape} (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (h) (o : Nat)
    (ho : o < Shape.size (s.reduce dims keepdim)) :
    Tensor.getFlat (Tensor.reduce .sum x dims keepdim h .leftFold) ⟨o, ho⟩ =
      Fin.foldl (Shape.size (s.selectAxes dims)) (fun acc k => acc + x.getFlat
        ⟨Shape.weightedIndex (sumPlan s dims keepdim).1 o +
            Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val, by
          have := Shape.weightedIndex_add_reduceOffsets dims keepdim ⟨o, ho⟩ k
          rw [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
            dite_eq_left k.isLt, Option.getD_some] at this
          simp only [sumPlan]
          rw [this]
          exact (Shape.Coord.linearize _).isLt⟩) 0 := by
  rw [Tensor.reduce_eq_reduceFast]
  simp only [Tensor.reduceFast, Tensor.reduceStrided]
  rw [Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.getFlat_ofFlatFn]
  simp only [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, Fin.is_lt,
    dite_true, Option.getD_some, sumPlan]
  rfl

/-- **A left-fold sum, computed.** At every index of the output, the sum expression of the plan
gives the entry of the left-fold sum over `dims`, at an agreeing arithmetic, where the reads stay
within the expression language's indices. -/
theorem sumExpr_sound [Context α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool) (h)
    (hg : sumAddressable s dims keepdim = true) (A : Arithmetic α) (hA : Agrees A)
    (xs : Port.Values α [⟨.scalar .value, s⟩]) (read : Reader α) (hread : Reads read xs)
    (i : Nat) (hi : i < Shape.size (s.reduce dims keepdim)) (h64 : i < 2 ^ 64) :
    (sumExpr (sumPlan s dims keepdim).1 (sumPlan s dims keepdim).2.1
        (sumPlan s dims keepdim).2.2).evalAt A read i.toUInt64 =
      .ok (Tensor.getFlat (Tensor.reduce .sum xs.1 dims keepdim h .leftFold) ⟨i, hi⟩) := by
  simp only [sumAddressable, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨⟨hs, hn⟩, haxes⟩, hfiber⟩ := hg
  rw [getFlat_reduce_sum_leftFold]
  obtain ⟨h0, -⟩ := hread
  -- The offsets the fold reads, each in range.
  have hread' : ∀ k : Fin (Shape.size (s.selectAxes dims)),
      Shape.weightedIndex (sumPlan s dims keepdim).1 i +
          Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val < s.size := by
    intro k
    have := Shape.weightedIndex_add_reduceOffsets dims keepdim ⟨i, hi⟩ k
    rw [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
      dite_eq_left k.isLt, Option.getD_some] at this
    simp only [sumPlan]
    rw [this]
    exact (Shape.Coord.linearize _).isLt
  rcases Nat.eq_zero_or_pos (Shape.size (s.selectAxes dims)) with hz | hp
  · obtain ⟨v, hv⟩ := weightedExpr_eval_ok A read (sumPlan s dims keepdim).1
      (Env.output (α := α) i.toUInt64)
    simp only [sumExpr, Expr.evalAt, Expr.eval, hv, bind, Except.bind, pure, Except.pure]
    rw [Nat.toNat_toUInt64_of_lt hn]
    exact iterate_eq_foldl _ _ _ _ (fun k => absurd k.isLt (by simp [sumPlan, hz]))
  · have hb : Shape.weightedIndex (sumPlan s dims keepdim).1 i < 2 ^ 64 := by
      have := hread' ⟨0, hp⟩
      omega
    have hbase := eval_weightedExpr A read _ (Env.output (α := α) i.toUInt64) i rfl h64 haxes hb
    simp only [sumExpr, Expr.evalAt, Expr.eval, hbase, bind, Except.bind, pure, Except.pure]
    rw [Nat.toNat_toUInt64_of_lt hn]
    refine iterate_eq_foldl _ _ _ _ (fun k acc => ?_)
    have hk64 : k.val < 2 ^ 64 := Nat.lt_trans k.isLt hn
    have hoff : Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val < 2 ^ 64 := by
      have := hread' k
      omega
    have hj64 : Shape.weightedIndex (sumPlan s dims keepdim).1 i +
        Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val < 2 ^ 64 := by
      have := hread' k
      omega
    have hfib := eval_weightedExpr A read (sumPlan s dims keepdim).2.1
      (Env.push (t := .index) k.val.toUInt64 (Env.push (t := .scalar) acc
        (Env.push (t := .index) k.val.toUInt64 (Env.push (t := .index)
          (Shape.weightedIndex (sumPlan s dims keepdim).1 i).toUInt64
          (Env.output (α := α) i.toUInt64))))) k.val rfl hk64 hfiber hoff
    have hsum : (Shape.weightedIndex (sumPlan s dims keepdim).1 i).toUInt64 +
        (Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val).toUInt64 =
        (Shape.weightedIndex (sumPlan s dims keepdim).1 i +
          Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val).toUInt64 := by
      apply UInt64.toNat_inj.mp
      rw [UInt64.toNat_add, Nat.toNat_toUInt64_of_lt hb, Nat.toNat_toUInt64_of_lt hoff,
        Nat.toNat_toUInt64_of_lt hj64, Nat.mod_eq_of_lt hj64]
    simp only [Env.get_push_zero, Env.get_push_succ, hfib, IndexOp.eval, hsum,
      h0 _ (hread' k) hj64, hA.add]

/-- The sum of a fiber in the order `ReduceOrder.grid w c`, unrolled: output index `o` (the newest
variable) reads operand `0` at its base offset, the weighted index of `o` with `axes`, plus the
constant offset of each fiber position `k < n`, and the entries are combined as `gridEval` combines
them, each addition one node, the padding lanes `+0` (`ReduceOrder.fold_grid`). -/
def gridSumExpr [Zero α] (w c : Nat) (axes fiber : List (Nat × Nat)) (n : Nat) :
    Expr α [.index] .scalar :=
  .letIn (weightedExpr axes)
    (Tensor.ReduceOrder.gridEval w c (fun a b => .binary .add a b) (.scalar 0) n fun k =>
      if k < n then .load 0 (.indexBinary .add (.var .zero)
        (.index (Shape.weightedIndex fiber k).toUInt64))
      else .scalar 0)

/-- An entry of a sum over `dims` in the order `ReduceOrder.grid w c` is the grid's combination of
its fiber's entries, each at the entry's base offset plus the fiber offset, from `+0`. -/
theorem getFlat_reduce_sum_grid [Add α] [Zero α] {s : Shape} (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (h) (w c : Nat) (o : Nat)
    (ho : o < Shape.size (s.reduce dims keepdim)) :
    Tensor.getFlat (Tensor.reduce .sum x dims keepdim h (.grid w c)) ⟨o, ho⟩ =
      Tensor.ReduceOrder.gridEval w c (· + ·) 0 (Shape.size (s.selectAxes dims)) fun k =>
        (Tensor.ReduceOrder.position (Shape.size (s.selectAxes dims)) k).elim 0 fun k => x.getFlat
          ⟨Shape.weightedIndex (sumPlan s dims keepdim).1 o +
              Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val, by
            have := Shape.weightedIndex_add_reduceOffsets dims keepdim ⟨o, ho⟩ k
            rw [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
              dite_eq_left k.isLt, Option.getD_some] at this
            simp only [sumPlan]
            rw [this]
            exact (Shape.Coord.linearize _).isLt⟩ := by
  rw [Tensor.reduce_eq_reduceFast]
  simp only [Tensor.reduceFast, Tensor.reduceStrided]
  rw [Tensor.ofFlatFnTasks_eq_ofFlatFn, Tensor.getFlat_ofFlatFn]
  simp only [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, Fin.is_lt,
    dite_true, Option.getD_some, sumPlan]
  exact Tensor.ReduceOrder.fold_grid w c _ _ _ _

/-- **A grid sum, computed.** At every index of the output, the unrolled grid expression of the
plan gives the entry of the sum over `dims` in the order `ReduceOrder.grid w c`, at an agreeing
arithmetic, where the reads stay within the expression language's indices. -/
theorem gridSumExpr_sound [Context α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool) (h)
    (w c : Nat) (hg : sumAddressable s dims keepdim = true) (A : Arithmetic α) (hA : Agrees A)
    (xs : Port.Values α [⟨.scalar .value, s⟩]) (read : Reader α) (hread : Reads read xs)
    (i : Nat) (hi : i < Shape.size (s.reduce dims keepdim)) (h64 : i < 2 ^ 64) :
    (gridSumExpr w c (sumPlan s dims keepdim).1 (sumPlan s dims keepdim).2.1
        (sumPlan s dims keepdim).2.2).evalAt A read i.toUInt64 =
      .ok (Tensor.getFlat (Tensor.reduce .sum xs.1 dims keepdim h (.grid w c)) ⟨i, hi⟩) := by
  simp only [sumAddressable, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨⟨hs, hn⟩, haxes⟩, hfiber⟩ := hg
  rw [getFlat_reduce_sum_grid]
  obtain ⟨h0, -⟩ := hread
  have hread' : ∀ k : Fin (Shape.size (s.selectAxes dims)),
      Shape.weightedIndex (sumPlan s dims keepdim).1 i +
          Shape.weightedIndex (sumPlan s dims keepdim).2.1 k.val < s.size := by
    intro k
    have := Shape.weightedIndex_add_reduceOffsets dims keepdim ⟨i, hi⟩ k
    rw [Shape.reduceOffsets, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
      dite_eq_left k.isLt, Option.getD_some] at this
    simp only [sumPlan]
    rw [this]
    exact (Shape.Coord.linearize _).isLt
  -- The combination of an expression is the combination of the values of its parts.
  let addE : Except Error α → Except Error α → Except Error α := fun a b => do
    let x ← a
    let y ← b
    pure (A.binary .add x y)
  have hok := Tensor.ReduceOrder.map_gridEval (s := (· + ·)) (s' := addE) Except.ok
    (fun a b => by simp only [addE, bind, Except.bind, pure, Except.pure, hA.add]) w c 0
    (Shape.size (s.selectAxes dims))
  obtain ⟨v, hv⟩ := weightedExpr_eval_ok A read (sumPlan s dims keepdim).1
    (Env.output (α := α) i.toUInt64)
  simp only [gridSumExpr, Expr.evalAt, Expr.eval, hv, bind, Except.bind]
  rw [Tensor.ReduceOrder.map_gridEval (fun e : Expr α [.index, .index] .scalar => Expr.eval A read
    (Env.push (t := .index) v (Env.output (α := α) i.toUInt64)) e) (s' := addE) (fun _ _ => rfl)]
  rw [hok]
  congr 1
  funext k
  simp only [Function.comp]
  by_cases hk : k < Shape.size (s.selectAxes dims)
  · have hpos : 0 < Shape.size (s.selectAxes dims) := by omega
    have hb : Shape.weightedIndex (sumPlan s dims keepdim).1 i < 2 ^ 64 := by
      have := hread' ⟨0, hpos⟩
      omega
    have hbase := eval_weightedExpr A read _ (Env.output (α := α) i.toUInt64) i rfl h64 haxes hb
    rw [hv] at hbase
    cases hbase
    have hj : Shape.weightedIndex (sumPlan s dims keepdim).1 i +
        Shape.weightedIndex (sumPlan s dims keepdim).2.1 k < s.size := hread' ⟨k, hk⟩
    have hj64 : Shape.weightedIndex (sumPlan s dims keepdim).1 i +
        Shape.weightedIndex (sumPlan s dims keepdim).2.1 k < 2 ^ 64 := by omega
    have hoff : Shape.weightedIndex (sumPlan s dims keepdim).2.1 k < 2 ^ 64 := by omega
    have hsum : (Shape.weightedIndex (sumPlan s dims keepdim).1 i).toUInt64 +
        (Shape.weightedIndex (sumPlan s dims keepdim).2.1 k).toUInt64 =
        (Shape.weightedIndex (sumPlan s dims keepdim).1 i +
          Shape.weightedIndex (sumPlan s dims keepdim).2.1 k).toUInt64 := by
      apply UInt64.toNat_inj.mp
      rw [UInt64.toNat_add, Nat.toNat_toUInt64_of_lt hb, Nat.toNat_toUInt64_of_lt hoff,
        Nat.toNat_toUInt64_of_lt hj64, Nat.mod_eq_of_lt hj64]
    simp only [show k < (sumPlan s dims keepdim).2.2 from hk, ↓reduceIte, Expr.eval,
      Env.get_push_zero, IndexOp.eval, bind, Except.bind, pure, Except.pure, hsum,
      Tensor.ReduceOrder.position_of_lt hk, Option.elim]
    exact h0 _ hj hj64
  · have hk' : ¬k < (sumPlan s dims keepdim).2.2 := hk
    simp only [hk', ↓reduceIte, Expr.eval, Tensor.ReduceOrder.position, hk, dite_false,
      Option.elim]

/-- **A mean, computed.** Where `sum` computes the sum over `dims` in the order `order` at every
index, the sum divided by the fiber's count computes the mean, the count exact in the format. -/
theorem meanExpr_sound [Context α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : Tensor.ReduceOrder) (sum : Expr α [.index] .scalar)
    (hc : Tensor.meanDenominator (s.selectAxes dims) ≤ 2 ^ 24)
    (A : Arithmetic α) (hA : Agrees A) (xs : Port.Values α [⟨.scalar .value, s⟩])
    (read : Reader α) (i : Nat) (hi : i < Shape.size (s.reduce dims keepdim))
    (hsum : sum.evalAt A read i.toUInt64 =
      .ok (Tensor.getFlat (Tensor.reduce .sum xs.1 dims keepdim (by simp) order) ⟨i, hi⟩)) :
    (Expr.binary .div sum (.scalar ((Tensor.meanDenominator (s.selectAxes dims) : Nat) : α))).evalAt
        A read i.toUInt64 =
      .ok (Tensor.getFlat (Tensor.mean xs.1 dims keepdim order) ⟨i, hi⟩) := by
  simp only [Expr.evalAt, Expr.eval] at hsum ⊢
  simp only [hsum, bind, Except.bind, pure, Except.pure, hA.divNat _ _ hc]
  exact congrArg Except.ok (Tensor.getFlat_ofFlatFn (s := s.reduce dims keepdim) (fun index =>
    Algebraic.divNat (Tensor.getFlat (Tensor.reduce .sum xs.1 dims keepdim (by simp) order) index)
      (Tensor.meanDenominator (s.selectAxes dims))) ⟨i, hi⟩).symm

/-! ## Bodies of the activations and the extrema -/

section Bodies

variable [Context α]

/-- The ReLU of the newest variable (`Agrees.relu`). -/
def reluExpr {Γ : List Ty} : Expr α (.scalar :: Γ) .scalar :=
  .cond (.compare .lt (.scalar 0) (.var .zero)) (.var .zero)
    (.cond (.test .nan (.var .zero)) (.var .zero) (.scalar 0))

/-- `Fuse.extremum` of the second newest variable `x` and the newest `y`, its operands `p` and `q`
the expressions given: `x` and `y` for the maximum, `y` and `x` for the minimum. -/
def extremumExpr {Γ : List Ty} (p q : Expr α (.scalar :: .scalar :: Γ) .scalar) :
    Expr α (.scalar :: .scalar :: Γ) .scalar :=
  let x : Expr α (.scalar :: .scalar :: Γ) .scalar := .var (.succ .zero)
  let y : Expr α (.scalar :: .scalar :: Γ) .scalar := .var .zero
  .cond (.test .nan x) x <| .cond (.test .nan y) y <| .cond (.compare .lt p q) y <|
    .cond (.compare .lt q p) x <| .cond (.test .signBit p) (.cond (.test .signBit q) x y) x

/-- The sigmoid of the newest variable (`Agrees.sigmoid`), its exponential computed once. -/
def sigmoidExpr {Γ : List Ty} : Expr α (.scalar :: Γ) .scalar :=
  let positive {Δ : List Ty} (x : Expr α Δ .scalar) : Expr α Δ .predicate :=
    .compare .lt (.scalar 0) x
  .letIn (.unary .exp (.cond (positive (.var .zero)) (.neg (.var .zero)) (.var .zero)))
    (.binary .div (.cond (positive (.var (.succ .zero))) (.scalar 1) (.var .zero))
      (.binary .add (.scalar 1) (.var .zero)))

/-- `Activation.silu` of the newest variable `x`: `x` times the sigmoid of `x` where `x > 0`, and
elsewhere `((x * r) * r) / (1 + r * r)` with `r = exp (x / 2)`. -/
def siluExpr {Γ : List Ty} : Expr α (.scalar :: Γ) .scalar :=
  .cond (.compare .lt (.scalar 0) (.var .zero)) (.binary .mul (.var .zero) sigmoidExpr)
    (.letIn (.unary .exp (.binary .div (.var .zero) (.scalar 2)))
      (.binary .div
        (.binary .mul (.binary .mul (.var (.succ .zero)) (.var .zero)) (.var .zero))
        (.binary .add (.scalar 1) (.binary .mul (.var .zero) (.var .zero)))))

/-- `Activation.geluTanh` of the newest variable, its constants the scalar type's. -/
def geluTanhExpr {Γ : List Ty} : Expr α (.scalar :: Γ) .scalar :=
  let x : Expr α (.scalar :: Γ) .scalar := .var .zero
  .binary .mul (.binary .mul (.scalar (Rat.cast (1 / 2))) x)
    (.binary .add (.scalar 1) (.unary .tanh (.binary .mul (.scalar Activation.geluBeta)
      (.binary .add x (.binary .mul (.scalar Activation.geluKappa)
        (.binary .mul (.binary .mul x x) x))))))

variable {A : Arithmetic α} (hA : Agrees A) (read : Reader α) {Γ : List Ty} (env : Env α Γ)
include hA
omit [Storage α]

/-- The ReLU expression computes `Activation.relu`. -/
theorem eval_reluExpr (x : α) :
    reluExpr.eval A read (env.push (t := .scalar) x) = .ok (Activation.relu x) := by
  rw [hA.relu]
  simp only [reluExpr, Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure, hA.lt]
  by_cases h : 0 < x <;> cases h' : A.test .nan x <;> simp [h]

/-- The extremum expression computes `Fuse.extremum` of its operands' values. -/
theorem eval_extremumExpr (x y a b : α) (p q : Expr α (.scalar :: .scalar :: Γ) .scalar)
    (hp : p.eval A read ((env.push (t := .scalar) x).push (t := .scalar) y) = .ok a)
    (hq : q.eval A read ((env.push (t := .scalar) x).push (t := .scalar) y) = .ok b) :
    (extremumExpr p q).eval A read ((env.push (t := .scalar) x).push (t := .scalar) y) =
      .ok (extremum (A.test .nan) (A.test .signBit) x y a b) := by
  simp only [extremumExpr, extremum, Expr.eval, Env.get_push_zero, Env.get_push_succ, bind,
    Except.bind, pure, Except.pure, hA.lt, hp, hq]
  by_cases h : a < b <;> by_cases h' : b < a <;> cases A.test .nan x <;> cases A.test .nan y <;>
    cases A.test .signBit a <;> cases A.test .signBit b <;> simp [h, h']

/-- The sigmoid expression computes `Context.sigmoid`. -/
theorem eval_sigmoidExpr (x : α) :
    sigmoidExpr.eval A read (env.push (t := .scalar) x) = .ok (Context.sigmoid x) := by
  rw [hA.sigmoid]
  simp only [sigmoidExpr, Expr.eval, Env.get_push_zero, Env.get_push_succ, bind, Except.bind, pure,
    Except.pure, hA.lt, hA.unary, hA.neg, hA.div, hA.add, unaryFn]
  by_cases h : 0 < x <;> simp [h]

/-- The SiLU expression computes `Activation.silu`. -/
theorem eval_siluExpr (x : α) :
    siluExpr.eval A read (env.push (t := .scalar) x) = .ok (Activation.silu x) := by
  simp only [siluExpr, Expr.eval, Env.get_push_zero, Env.get_push_succ, bind, Except.bind, pure,
    Except.pure, hA.lt, hA.unary, hA.mul, hA.div, hA.add, unaryFn, eval_sigmoidExpr hA]
  unfold Activation.silu
  by_cases h : 0 < x <;> simp [h]

/-- The tanh GELU expression computes `Activation.geluTanh`. -/
theorem eval_geluTanhExpr (x : α) :
    geluTanhExpr.eval A read (env.push (t := .scalar) x) = .ok (Activation.geluTanh x) := by
  simp only [geluTanhExpr, Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure,
    hA.unary, hA.mul, hA.add, unaryFn]
  rfl

end Bodies

end TorchLean.IR.Fuse

namespace TorchLean

open Kernel IR.Fuse

variable {α : Type} [Storage α]

/-- The tensor of the one value output of shape `s`, read off the output values. -/
def Op.Entry.first {outs : List Port} {s : Shape} (h : outs = [⟨.scalar .value, s⟩])
    (ys : Port.Values α outs) : Tensor α s := by
  subst h
  exact ys.1

/-- The entry of the one value output of `op`, of shape `shape`, as an expression over the inputs,
with its soundness: at every index below the output's size, for every agreeing arithmetic, rule
of the operator, inputs and reader of them, the expression gives the rule's output entry. -/
structure Op.Entry [Context α] [Op.Capabilities α] {ins outs : List Port} (op : Op ins outs) where
  /-- The output's shape. -/
  shape : Shape
  /-- The operator has one value output, of shape `shape`. -/
  outs_eq : outs = [⟨.scalar .value, shape⟩]
  /-- The expression of one output entry. -/
  expr : Expr α [.index] .scalar
  /-- The expression gives the rule's output entries. -/
  sound : ∀ (A : Arithmetic α), Agrees A → ∀ (r : Op.Rule α ins outs),
    op.rule? = some r → ∀ (xs : Port.Values α ins) (read : Reader α), Reads read xs →
      ∀ (i : Nat) (hi : i < shape.size), i < 2 ^ 64 →
        expr.evalAt A read i.toUInt64 =
          .ok (Tensor.getFlat (Op.Entry.first outs_eq (r.forward xs)) ⟨i, hi⟩)

/-- The entry of an operator whose rule maps `f` over its one input, the expression `body` of the
input's entry computing `f` at every agreeing arithmetic. The entry is read once. -/
def Op.Entry.ofMap [Context α] [Op.Capabilities α] {s : Shape}
    {op : Op [⟨.scalar .value, s⟩] [⟨.scalar .value, s⟩]} (f : α → α)
    (body : Expr α [.scalar, .index] .scalar)
    (hbody : ∀ (A : Arithmetic α), Agrees A → ∀ (read : Reader α) (i : UInt64) (x : α),
      body.eval A read (Env.push (t := .scalar) x (Env.output i)) = .ok (f x))
    (hrule : ∀ r, op.rule? = some r → ∀ xs, (r.forward xs).1 = Tensor.map f xs.1) :
    Op.Entry (α := α) op where
  shape := s
  outs_eq := rfl
  expr := .letIn (operand 0) body
  sound := fun A hA r hr xs read hread i hi h64 => by
    obtain ⟨h0, -⟩ := hread
    simp only [Expr.evalAt, Expr.eval, Env.get_output, bind, Except.bind, h0 i hi h64, hbody A hA]
    show Except.ok _ = Except.ok (Tensor.getFlat (r.forward xs).1 ⟨i, hi⟩)
    rw [hrule r hr xs]
    exact congrArg Except.ok (Tensor.getFlat_ofFlatFn (s := s) (fun index =>
      f (Tensor.getFlat xs.1 index)) ⟨i, hi⟩).symm

/-- The entry of an operator whose rule maps the kernel function `u` over its one input. -/
def Op.Entry.ofUnary [Context α] [Op.Capabilities α] {s : Shape}
    {op : Op [⟨.scalar .value, s⟩] [⟨.scalar .value, s⟩]} (u : UnaryOp)
    (hrule : ∀ r, op.rule? (α := α) = some r → ∀ xs,
      (r.forward xs).1 = Tensor.map (unaryFn u) xs.1) :
    Op.Entry (α := α) op :=
  Op.Entry.ofMap (unaryFn u) (.unary u (.var .zero)) (fun A hA read i x => by
    simp only [Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure, hA.unary]) hrule

/-- The entry of an operator whose rule applies `f` to the entries of its two inputs, the
expression `body` of the two entries, the second one the newest variable, computing `f` at every
agreeing arithmetic. Each entry is read once. -/
def Op.Entry.ofZip [Context α] [Op.Capabilities α] {s : Shape}
    {op : Op [⟨.scalar .value, s⟩, ⟨.scalar .value, s⟩] [⟨.scalar .value, s⟩]} (f : α → α → α)
    (body : Expr α [.scalar, .scalar, .index] .scalar)
    (hbody : ∀ (A : Arithmetic α), Agrees A → ∀ (read : Reader α) (i : UInt64) (x y : α),
      body.eval A read (Env.push (t := .scalar) y (Env.push (t := .scalar) x (Env.output i))) =
        .ok (f x y))
    (hrule : ∀ r, op.rule? = some r → ∀ xs, (r.forward xs).1 = Tensor.zipWith f xs.1 xs.2.1) :
    Op.Entry (α := α) op where
  shape := s
  outs_eq := rfl
  expr := .letIn (operand 0) (.letIn (.load 1 (.var (.succ .zero))) body)
  sound := fun A hA r hr xs read hread i hi h64 => by
    obtain ⟨h0, h1, -⟩ := hread
    have h1' : read 1 i.toUInt64 = .ok (Tensor.getFlat xs.2.1 ⟨i, hi⟩) := h1 i hi h64
    simp only [Expr.evalAt, Expr.eval, Env.get_output, Env.get_push_succ, bind, Except.bind,
      h0 i hi h64, h1', hbody A hA]
    show Except.ok _ = Except.ok (Tensor.getFlat (r.forward xs).1 ⟨i, hi⟩)
    rw [hrule r hr xs]
    exact congrArg Except.ok (Tensor.getFlat_ofFlatFn (s := s) (fun index =>
      f (Tensor.getFlat xs.1 index) (Tensor.getFlat xs.2.1 index)) ⟨i, hi⟩).symm

/-- The entry of an operator whose rule applies `f`, the arithmetic's `sop`, to the entries of its
two inputs. -/
def Op.Entry.ofBinary [Context α] [Op.Capabilities α] {s : Shape}
    {op : Op [⟨.scalar .value, s⟩, ⟨.scalar .value, s⟩] [⟨.scalar .value, s⟩]} (f : α → α → α)
    (sop : ScalarOp) (hop : ∀ A : Arithmetic α, Agrees A → ∀ x y, A.binary sop x y = f x y)
    (hrule : ∀ r, op.rule? = some r → ∀ xs, (r.forward xs).1 = Tensor.zipWith f xs.1 xs.2.1) :
    Op.Entry (α := α) op :=
  Op.Entry.ofZip f (.binary sop (.var (.succ .zero)) (.var .zero)) (fun A hA read i x y => by
    simp only [Expr.eval, Env.get_push_zero, Env.get_push_succ, bind, Except.bind, pure,
      Except.pure, hop A hA]) hrule

/-- The entries of the operators that `Op.entry?` covers. -/
def Op.entry? [Context α] [Op.Capabilities α] {ins outs : List Port} :
    (op : Op ins outs) → Option (Op.Entry (α := α) op)
  | @Op.add s .scalar => some (Op.Entry.ofBinary (· + ·) .add (fun _ hA => hA.add) fun r hr _ => by
      rw [Op.rule?_add] at hr
      cases hr
      rfl)
  | @Op.sub s .scalar => some (Op.Entry.ofBinary (· - ·) .sub (fun _ hA => hA.sub) fun r hr _ => by
      rw [Op.rule?_sub] at hr
      cases hr
      rfl)
  | @Op.mul s .scalar => some (Op.Entry.ofBinary (· * ·) .mul (fun _ hA => hA.mul) fun r hr _ => by
      rw [Op.rule?_mul] at hr
      cases hr
      rfl)
  | @Op.div s .none .scalar => some (Op.Entry.ofBinary (· / ·) .div (fun _ hA => hA.div)
      fun r hr _ => by
        rw [Op.rule?_div] at hr
        cases hr
        rfl)
  | @Op.maximum s .scalar => some (Op.Entry.ofZip Context.maximum
      (extremumExpr (.var (.succ .zero)) (.var .zero))
      (fun _ hA read _ x y => (eval_extremumExpr hA read _ x y _ _ _ _ rfl rfl).trans
        (congrArg Except.ok (hA.maximum x y).symm)) fun r hr _ => by
        rw [Op.rule?_maximum] at hr
        cases hr
        rfl)
  | @Op.minimum s .scalar => some (Op.Entry.ofZip Context.minimum
      (extremumExpr (.var .zero) (.var (.succ .zero)))
      (fun _ hA read _ x y => (eval_extremumExpr hA read _ x y _ _ _ _ rfl rfl).trans
        (congrArg Except.ok (hA.minimum x y).symm)) fun r hr _ => by
        rw [Op.rule?_minimum] at hr
        cases hr
        rfl)
  | @Op.relu s => some (Op.Entry.ofMap Activation.relu reluExpr
      (fun _ hA read _ => eval_reluExpr hA read _) fun r hr _ => by
        rw [Op.rule?_relu] at hr
        cases hr
        rfl)
  | @Op.sigmoid s => some (Op.Entry.ofMap Context.sigmoid sigmoidExpr
      (fun _ hA read _ => eval_sigmoidExpr hA read _) fun r hr _ => by
        rw [Op.rule?_sigmoid] at hr
        cases hr
        rfl)
  | @Op.silu s => some (Op.Entry.ofMap Activation.silu siluExpr
      (fun _ hA read _ => eval_siluExpr hA read _) fun r hr _ => by
        rw [Op.rule?_silu] at hr
        cases hr
        rfl)
  | @Op.gelu s .tanh => some (Op.Entry.ofMap Activation.geluTanh geluTanhExpr
      (fun _ hA read _ => eval_geluTanhExpr hA read _) fun r hr _ => by
        rw [Op.rule?_gelu] at hr
        cases hr
        rfl)
  | @Op.neg s .scalar => some (Op.Entry.ofMap (- ·) (.neg (.var .zero))
      (fun A hA read i x => by
        simp only [Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure, hA.neg])
      fun r hr _ => by
        rw [Op.rule?_neg] at hr
        cases hr
        rfl)
  | @Op.reshape s₀ t h .scalar => some
      { shape := t, outs_eq := rfl, expr := operand 0
        sound := fun A _ r hr xs read hread i hi h64 => by
          rw [Op.rule?_reshape] at hr
          have hr' := (Option.some.inj hr).symm
          subst hr'
          obtain ⟨h0, -⟩ := hread
          have hi₀ : i < s₀.size := h ▸ hi
          simp only [Expr.evalAt, Expr.eval, Env.get_output, bind, Except.bind, h0 i hi₀ h64]
          rfl }
  | @Op.exp s => some (Op.Entry.ofUnary .exp fun r hr _ => by
      rw [Op.rule?_exp] at hr
      cases hr
      rfl)
  | @Op.log s => some (Op.Entry.ofUnary .log fun r hr _ => by
      rw [Op.rule?_log] at hr
      cases hr
      rfl)
  | @Op.tanh s => some (Op.Entry.ofUnary .tanh fun r hr _ => by
      rw [Op.rule?_tanh] at hr
      cases hr
      rfl)
  | @Op.sin s => some (Op.Entry.ofUnary .sin fun r hr _ => by
      rw [Op.rule?_sin] at hr
      cases hr
      rfl)
  | @Op.cos s => some (Op.Entry.ofUnary .cos fun r hr _ => by
      rw [Op.rule?_cos] at hr
      cases hr
      rfl)
  | @Op.sinh s => some (Op.Entry.ofUnary .sinh fun r hr _ => by
      rw [Op.rule?_sinh] at hr
      cases hr
      rfl)
  | @Op.cosh s => some (Op.Entry.ofUnary .cosh fun r hr _ => by
      rw [Op.rule?_cosh] at hr
      cases hr
      rfl)
  | @Op.expm1 s => some (Op.Entry.ofUnary .expm1 fun r hr _ => by
      rw [Op.rule?_expm1] at hr
      cases hr
      rfl)
  | @Op.log1p s => some (Op.Entry.ofUnary .log1p fun r hr _ => by
      rw [Op.rule?_log1p] at hr
      cases hr
      rfl)
  | @Op.abs s => some (Op.Entry.ofUnary .abs fun r hr _ => by
      rw [Op.rule?_abs] at hr
      cases hr
      rfl)
  | @Op.sqrt s .unclamped => some (Op.Entry.ofUnary .sqrt fun r hr _ => by
      rw [Op.rule?_sqrt] at hr
      cases hr
      rfl)
  | @Op.square s => some (Op.Entry.ofMap Algebraic.square (.binary .mul (.var .zero) (.var .zero))
      (fun A hA read i x => by
        simp only [Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure, hA.square])
      fun r hr _ => by
        rw [Op.rule?_square] at hr
        cases hr
        rfl)
  | @Op.reciprocal s => some (Op.Entry.ofMap Context.reciprocal
      (.binary .div (.scalar 1) (.var .zero))
      (fun A hA read i x => by
        simp only [Expr.eval, Env.get_push_zero, bind, Except.bind, pure, Except.pure, hA.div]
        rfl)
      fun r hr _ => by
        rw [Op.rule?_reciprocal] at hr
        cases hr
        rfl)
  | @Op.broadcast s t dims h .scalar =>
      if hg : stridedAddressable s 0 (t.strideWeights (Tensor.broadcastWeights dims)) = true then
        some
          { shape := t, outs_eq := rfl
            expr := stridedExpr 0 (t.strideWeights (Tensor.broadcastWeights dims))
            sound := fun A _ r hr xs read hread i hi h64 => by
              rw [Op.rule?_broadcast] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              show _ = Except.ok (Tensor.getFlat (Tensor.broadcast xs.1 t dims h) ⟨i, hi⟩)
              rw [Tensor.broadcast_eq_broadcastFast]
              exact stridedExpr_sound 0 _ _ hg A xs read hread i hi h64 }
      else none
  | @Op.permute s perm out hout .scalar =>
      let w := List.ofFn fun k : Fin out.rank =>
        s.stride (perm (k.cast ((congrArg Shape.rank hout).trans (s.rank_permute perm))))
      if hg : stridedAddressable s 0 (out.strideWeights w) = true then
        some
          { shape := out, outs_eq := rfl, expr := stridedExpr 0 (out.strideWeights w)
            sound := fun A _ r hr xs read hread i hi h64 => by
              rw [Op.rule?_permute] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              show _ = Except.ok (Tensor.getFlat (Tensor.permute xs.1 perm out hout) ⟨i, hi⟩)
              rw [Tensor.permute_eq_permuteFast]
              exact stridedExpr_sound 0 _ _ hg A xs read hread i hi h64 }
      else none
  | @Op.slice s dims starts stops steps h .scalar =>
      if hg : stridedAddressable s (Tensor.sliceBase s dims starts)
          ((s.slice dims starts stops steps).strideWeights
            (Tensor.sliceWeights s dims steps)) = true then
        some
          { shape := s.slice dims starts stops steps, outs_eq := rfl
            expr := stridedExpr (Tensor.sliceBase s dims starts)
              ((s.slice dims starts stops steps).strideWeights
                (Tensor.sliceWeights s dims steps))
            sound := fun A _ r hr xs read hread i hi h64 => by
              rw [Op.rule?_slice] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              show _ = Except.ok
                (Tensor.getFlat (Tensor.slice xs.1 dims starts stops steps h) ⟨i, hi⟩)
              rw [Tensor.slice_eq_sliceFast]
              exact stridedExpr_sound _ _ _ hg A xs read hread i hi h64 }
      else none
  | @Op.reduce s .sum dims keepdim h .leftFold =>
      if hg : sumAddressable s dims keepdim = true then
        some
          { shape := s.reduce dims keepdim, outs_eq := rfl
            expr := sumExpr (sumPlan s dims keepdim).1 (sumPlan s dims keepdim).2.1
              (sumPlan s dims keepdim).2.2
            sound := fun A hA r hr xs read hread i hi h64 => by
              rw [Op.rule?_reduce] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              exact sumExpr_sound dims keepdim (by simp) hg A hA xs read hread i hi h64 }
      else none
  | @Op.reduce s .sum dims keepdim h (.grid w c) =>
      if hg : sumAddressable s dims keepdim = true then
        if (sumPlan s dims keepdim).2.2 ≤ 256 then
          some
            { shape := s.reduce dims keepdim, outs_eq := rfl
              expr := gridSumExpr w c (sumPlan s dims keepdim).1 (sumPlan s dims keepdim).2.1
                (sumPlan s dims keepdim).2.2
              sound := fun A hA r hr xs read hread i hi h64 => by
                rw [Op.rule?_reduce (order := .grid w c)] at hr
                have hr' := (Option.some.inj hr).symm
                subst hr'
                exact gridSumExpr_sound dims keepdim (by simp) w c hg A hA xs read hread i hi h64 }
        else none
      else none
  | @Op.mean s dims keepdim .leftFold =>
      if hg : sumAddressable s dims keepdim = true ∧
          Tensor.meanDenominator (s.selectAxes dims) ≤ 2 ^ 24 then
        some
          { shape := s.reduce dims keepdim, outs_eq := rfl
            expr := .binary .div (sumExpr (sumPlan s dims keepdim).1 (sumPlan s dims keepdim).2.1
              (sumPlan s dims keepdim).2.2)
              (.scalar ((Tensor.meanDenominator (s.selectAxes dims) : Nat) : α))
            sound := fun A hA r hr xs read hread i hi h64 => by
              rw [Op.rule?_mean] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              exact meanExpr_sound dims keepdim .leftFold _ hg.2 A hA xs read i hi
                (sumExpr_sound dims keepdim (by simp) hg.1 A hA xs read hread i hi h64) }
      else none
  | @Op.mean s dims keepdim (.grid w c) =>
      if hg : sumAddressable s dims keepdim = true ∧
          Tensor.meanDenominator (s.selectAxes dims) ≤ 2 ^ 24 ∧
          (sumPlan s dims keepdim).2.2 ≤ 256 then
        some
          { shape := s.reduce dims keepdim, outs_eq := rfl
            expr := .binary .div (gridSumExpr w c (sumPlan s dims keepdim).1
              (sumPlan s dims keepdim).2.1 (sumPlan s dims keepdim).2.2)
              (.scalar ((Tensor.meanDenominator (s.selectAxes dims) : Nat) : α))
            sound := fun A hA r hr xs read hread i hi h64 => by
              rw [Op.rule?_mean (order := .grid w c)] at hr
              have hr' := (Option.some.inj hr).symm
              subst hr'
              exact meanExpr_sound dims keepdim (.grid w c) _ hg.2.1 A hA xs read i hi
                (gridSumExpr_sound dims keepdim (by simp) w c hg.1 A hA xs read hread i hi h64) }
      else none
  | _ => none

end TorchLean
