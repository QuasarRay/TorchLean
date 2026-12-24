/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Program

/-!
# Fusing kernel expressions and mapping their constants

A region of a graph runs as one kernel when each operand that a consumer's expression loads is
replaced by the expression of the operand's producer at the loaded index. `Expr.bindLoads f e`
does this: every `load k i` of `e` becomes `letIn i (f k)`, the producer's expression `f k` over
one output index evaluated at the index `i` computes, so each producer runs where its entry is
read and in the order the consumer reads it.

`Expr.eval_bindLoads` states the meaning for every arithmetic, reader and environment, failed reads
included: the bound expression evaluates as `e` does with each operand `k` read as `f k` at the
loaded index. The proof is a structural induction and assumes no algebraic law, so binding never
reorders, merges or drops an operation. A producer read at several indices runs at each of them, a
producer whose entry the consumer reads twice runs twice; the planner of a region chooses where
that is acceptable (the region pass of `TorchLean.NN.IR.Fuse`).

A region is written over the graph's scalar type and runs in the device's format. `Expr.map f`
replaces every scalar constant `c` by `f c` and keeps every other node, and `Expr.eval_map` states
its meaning: where `f` carries one arithmetic to another (`Arithmetic.IsHom`), as the decoding of a
`Kernel.Scalar` carries the type's arithmetic to its format's (`Scalar.isHom_arithmetic`), the
mapped expression evaluates on the mapped reads to the image of the value, failures included.
`TorchLean.CUDA.Kernel.Map` reads kernel expressions as real functions through the same map.
-/

@[expose] public section

namespace TorchLean.Kernel

/-- The expression of one output entry, over the output index alone, moved under the scope `Γ` with
that index newest. -/
def Renaming.underIndex (Γ : List Ty) : Renaming [.index] (.index :: Γ)
  | _, .zero => .zero
  | _, .succ v => nomatch v

/-- Pulling an environment whose newest index is `i` back to the one index of an output entry gives
the output environment at `i`. -/
theorem Env.pull_underIndex {α : Type} {Γ : List Ty} (env : Env α Γ) (i : UInt64) :
    Env.pull (Renaming.underIndex Γ) (env.push (t := .index) i) = Env.output i := by
  apply congrArg (@Env.mk α [.index])
  funext t v
  cases v with
  | zero => rfl
  | succ v => nomatch v

/-- Every load of `e`, of operand `k` at index `i`, replaced by `f k` evaluated at `i`: the
expression `letIn i (f k)` with `f k` moved under the scope of the load. -/
def Expr.bindLoads {α : Type} (f : Nat → Expr α [.index] .scalar) {Γ : List Ty} {t : Ty} :
    Expr α Γ t → Expr α Γ t
  | .scalar x => .scalar x
  | .index i => .index i
  | .predicate p => .predicate p
  | .var v => .var v
  | .load k i => .letIn (i.bindLoads f) ((f k).rename (Renaming.underIndex Γ))
  | .binary op x y => .binary op (x.bindLoads f) (y.bindLoads f)
  | .neg x => .neg (x.bindLoads f)
  | .fma x y z => .fma (x.bindLoads f) (y.bindLoads f) (z.bindLoads f)
  | .indexBinary op x y => .indexBinary op (x.bindLoads f) (y.bindLoads f)
  | .compare op x y => .compare op (x.bindLoads f) (y.bindLoads f)
  | .indexCompare op x y => .indexCompare op (x.bindLoads f) (y.bindLoads f)
  | .cond p yes no => .cond (p.bindLoads f) (yes.bindLoads f) (no.bindLoads f)
  | .letIn value body => .letIn (value.bindLoads f) (body.bindLoads f)
  | .fold count initial body => .fold (count.bindLoads f) (initial.bindLoads f) (body.bindLoads f)
  | .unary op x => .unary op (x.bindLoads f)
  | .test kind x => .test kind (x.bindLoads f)

/-- **Binding loads keeps the meaning.** For every arithmetic, reader and environment, the bound
expression evaluates as `e` does when operand `k` at index `i` is read as `f k` evaluated at `i`
with the reader `read`, failed reads included. -/
theorem Expr.eval_bindLoads {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    (f : Nat → Expr α [.index] .scalar) {Γ : List Ty} {t : Ty} (e : Expr α Γ t)
    (env : Env α Γ) :
    (e.bindLoads f).eval arithmetic read env =
      e.eval arithmetic (fun k i => (f k).evalAt arithmetic read i) env := by
  induction e with
  | scalar | index | predicate | var => rfl
  | load k i ih =>
      simp only [bindLoads, eval, ih, Expr.eval_rename, Env.pull_underIndex, Expr.evalAt]
  | binary op x y hx hy => simp only [bindLoads, eval, hx, hy]
  | neg x hx | unary _ x hx | test _ x hx => simp only [bindLoads, eval, hx]
  | fma x y z hx hy hz => simp only [bindLoads, eval, hx, hy, hz]
  | indexBinary op x y hx hy => simp only [bindLoads, eval, hx, hy]
  | compare op x y hx hy => simp only [bindLoads, eval, hx, hy]
  | indexCompare op x y hx hy => simp only [bindLoads, eval, hx, hy]
  | cond p yes no hp hy hn => simp only [bindLoads, eval, hp, hy, hn]
  | letIn value body hv hb => simp only [bindLoads, eval, hv, hb]
  | fold count initial body hc hi hb =>
      simp only [bindLoads, eval, hc, hi]
      congr 1
      funext n
      congr 1
      funext acc
      apply iterate_congr
      intro i value
      rw [hb]

/-- An entry of the bound expression over one output index is the entry of `e` with each operand
read through its producer. -/
theorem Expr.evalAt_bindLoads {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    (f : Nat → Expr α [.index] .scalar) (e : Expr α [.index] .scalar) (index : UInt64) :
    (e.bindLoads f).evalAt arithmetic read index =
      e.evalAt arithmetic (fun k i => (f k).evalAt arithmetic read i) index :=
  Expr.eval_bindLoads arithmetic read f e _

/-- The program of `expr` in the scalar type of `scalar`: its reference is the expression's
evaluation in the scalar's arithmetic. -/
def Program.ofExpression {α : Type} (scalar : Scalar α) (expr : Expr α [.index] .scalar) :
    Program α where
  scalar := scalar
  reference := Expr.evalAt scalar.arithmetic expr
  expression := expr
  evalAt_eq_reference _ _ := rfl

/-! ## Constants in another scalar type -/

/-- A value of type `t` with its scalar mapped by `f`; an index or a predicate is kept. -/
def Ty.mapValue {α β : Type} (f : α → β) : (t : Ty) → t.Value α → t.Value β
  | .scalar, x => f x
  | .index, i => i
  | .predicate, p => p

/-- The environment with each scalar value mapped by `f`. -/
def Env.map {α β : Type} {Γ : List Ty} (f : α → β) (env : Env α Γ) : Env β Γ :=
  ⟨fun {t} v => Ty.mapValue f t (env.get v)⟩

/-- Mapping an environment with a value pushed pushes the mapped value. -/
theorem Env.map_push {α β : Type} {Γ : List Ty} {t : Ty} (f : α → β) (value : t.Value α)
    (env : Env α Γ) : (env.push value).map f = (env.map f).push (Ty.mapValue f t value) := by
  apply congrArg (@Env.mk β (t :: Γ))
  funext s v
  cases v <;> rfl

/-- The output environment maps to the output environment. -/
theorem Env.map_output {α β : Type} (f : α → β) (index : UInt64) :
    (Env.output (α := α) index).map f = Env.output index := by
  apply congrArg (@Env.mk β [.index])
  funext s v
  cases v with
  | zero => rfl
  | succ v => nomatch v

/-- A fold whose step commutes with `f` folds to the image of the fold, failures included. -/
theorem iterate_map {α β : Type} (f : α → β) {step : UInt64 → α → Except Error α}
    {step' : UInt64 → β → Except Error β} (h : ∀ i a, step' i (f a) = (step i a).map f) :
    ∀ (n : Nat) (i : UInt64) (acc : α), iterate step' n i (f acc) = (iterate step n i acc).map f
  | 0, _, _ => rfl
  | n + 1, i, acc => by
    simp only [iterate, h]
    cases step i acc with
    | error => rfl
    | ok a => exact iterate_map f h n (i + 1) a

namespace Expr

variable {α β : Type}

/-- The expression `e` with each scalar constant `c` replaced by `f c` and all other nodes kept. -/
def map (f : α → β) : {Γ : List Ty} → {t : Ty} → Expr α Γ t → Expr β Γ t
  | _, _, .scalar c => .scalar (f c)
  | _, _, .index i => .index i
  | _, _, .predicate p => .predicate p
  | _, _, .var v => .var v
  | _, _, .load o i => .load o (i.map f)
  | _, _, .binary op x y => .binary op (x.map f) (y.map f)
  | _, _, .neg x => .neg (x.map f)
  | _, _, .fma x y z => .fma (x.map f) (y.map f) (z.map f)
  | _, _, .indexBinary op x y => .indexBinary op (x.map f) (y.map f)
  | _, _, .compare op x y => .compare op (x.map f) (y.map f)
  | _, _, .indexCompare op x y => .indexCompare op (x.map f) (y.map f)
  | _, _, .cond p yes no => .cond (p.map f) (yes.map f) (no.map f)
  | _, _, .letIn value body => .letIn (value.map f) (body.map f)
  | _, _, .fold count initial body => .fold (count.map f) (initial.map f) (body.map f)
  | _, _, .unary op x => .unary op (x.map f)
  | _, _, .test kind x => .test kind (x.map f)

variable (f : α → β) {Γ : List Ty}

/-- Mapping a scalar constant applies `f` to it. -/
@[simp] theorem map_scalar (c : α) : (scalar c : Expr α Γ .scalar).map f = scalar (f c) := rfl

/-- Mapping keeps an index constant. -/
@[simp] theorem map_index (i : UInt64) : (index i : Expr α Γ .index).map f = index i := rfl

/-- Mapping keeps a predicate constant. -/
@[simp] theorem map_predicate (p : Bool) :
    (predicate p : Expr α Γ .predicate).map f = predicate p := rfl

/-- Mapping keeps a variable. -/
@[simp] theorem map_var {t : Ty} (v : Var Γ t) : (var v : Expr α Γ t).map f = var v := rfl

/-- Mapping a read maps its index. -/
@[simp] theorem map_load (o : Nat) (i : Expr α Γ .index) :
    (load o i).map f = load o (i.map f) := rfl

/-- Mapping a scalar operation maps its operands. -/
@[simp] theorem map_binary (op : ScalarOp) (x y : Expr α Γ .scalar) :
    (binary op x y).map f = binary op (x.map f) (y.map f) := rfl

/-- Mapping a negation maps its operand. -/
@[simp] theorem map_neg (x : Expr α Γ .scalar) : (neg x).map f = neg (x.map f) := rfl

/-- Mapping a function of one scalar maps its operand. -/
@[simp] theorem map_unary (op : UnaryOp) (x : Expr α Γ .scalar) :
    (unary op x).map f = unary op (x.map f) := rfl

/-- Mapping a test maps its operand. -/
@[simp] theorem map_test (kind : Test) (x : Expr α Γ .scalar) :
    (test kind x).map f = test kind (x.map f) := rfl

/-- Mapping a fused multiply-add maps its operands. -/
@[simp] theorem map_fma (x y z : Expr α Γ .scalar) :
    (fma x y z).map f = fma (x.map f) (y.map f) (z.map f) := rfl

/-- Mapping an index operation maps its operands. -/
@[simp] theorem map_indexBinary (op : IndexOp) (x y : Expr α Γ .index) :
    (indexBinary op x y).map f = indexBinary op (x.map f) (y.map f) := rfl

/-- Mapping a scalar comparison maps its operands. -/
@[simp] theorem map_compare (op : Compare) (x y : Expr α Γ .scalar) :
    (compare op x y).map f = compare op (x.map f) (y.map f) := rfl

/-- Mapping an index comparison maps its operands. -/
@[simp] theorem map_indexCompare (op : Compare) (x y : Expr α Γ .index) :
    (indexCompare op x y).map f = indexCompare op (x.map f) (y.map f) := rfl

/-- Mapping a conditional maps its predicate and both branches. -/
@[simp] theorem map_cond {t : Ty} (p : Expr α Γ .predicate) (yes no : Expr α Γ t) :
    (cond p yes no).map f = cond (p.map f) (yes.map f) (no.map f) := rfl

/-- Mapping a local binding maps its value and its body. -/
@[simp] theorem map_letIn {s t : Ty} (value : Expr α Γ s) (body : Expr α (s :: Γ) t) :
    (letIn value body).map f = letIn (value.map f) (body.map f) := rfl

/-- Mapping a fold maps its count, its initial value and its body. -/
@[simp] theorem map_fold (count : Expr α Γ .index) (initial : Expr α Γ .scalar)
    (body : Expr α (.scalar :: .index :: Γ) .scalar) :
    (fold count initial body).map f = fold (count.map f) (initial.map f) (body.map f) := rfl

/-- Renaming the variables of `e` commutes with mapping its scalar constants. -/
theorem rename_map {Δ : List Ty} {t : Ty} (ρ : Renaming Γ Δ) (e : Expr α Γ t) :
    (e.map f).rename ρ = (e.rename ρ).map f := by
  induction e generalizing Δ with
  | scalar | index | predicate | var => rfl
  | load operand i ih => simp only [map, rename, ih]
  | binary op x y hx hy => simp only [map, rename, hx, hy]
  | neg x hx | unary _ x hx | test _ x hx => simp only [map, rename, hx]
  | fma x y z hx hy hz => simp only [map, rename, hx, hy, hz]
  | indexBinary op x y hx hy => simp only [map, rename, hx, hy]
  | compare op x y hx hy => simp only [map, rename, hx, hy]
  | indexCompare op x y hx hy => simp only [map, rename, hx, hy]
  | cond p yes no hp hy hn => simp only [map, rename, hp, hy, hn]
  | letIn value body hv hb => simp only [map, rename, hv, hb]
  | fold count initial body hc hi hb => simp only [map, rename, hc, hi, hb]

/-- **Mapping constants along a homomorphism maps the values.** Where `f` carries the arithmetic
`A` to `B` (`Arithmetic.IsHom`), the expression with its constants mapped by `f` evaluates in `B`,
on the reads mapped by `f` and the environment mapped by `f`, to the image of the value of `e` in
`A`, failures included. -/
theorem eval_map {A : Arithmetic α} {B : Arithmetic β} {f : α → β} (hf : A.IsHom B f)
    (read : Reader α) {t : Ty} (e : Expr α Γ t) :
    ∀ env : Env α Γ, (e.map f).eval B (fun k i => (read k i).map f) (env.map f) =
      (e.eval A read env).map (Ty.mapValue f t) := by
  induction e with
  | scalar | index | predicate | var => intro env; rfl
  | load operand i ih =>
    intro env
    simp only [map, eval, ih]
    cases i.eval A read env <;> rfl
  | binary op x y hx hy =>
    intro env
    simp only [map, eval, hx, hy]
    cases x.eval A read env <;> cases y.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.map_binary]
  | neg x hx =>
    intro env
    simp only [map, eval, hx]
    cases x.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.map_neg]
  | unary op x hx =>
    intro env
    simp only [map, eval, hx]
    cases x.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.map_unary]
  | test kind x hx =>
    intro env
    simp only [map, eval, hx]
    cases x.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.test_eq]
  | fma x y z hx hy hz =>
    intro env
    simp only [map, eval, hx, hy, hz]
    cases x.eval A read env <;> cases y.eval A read env <;> cases z.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.map_fma]
  | indexBinary op x y hx hy =>
    intro env
    simp only [map, eval, hx, hy]
    cases x.eval A read env <;> cases y.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue]
  | compare op x y hx hy =>
    intro env
    simp only [map, eval, hx, hy]
    cases x.eval A read env <;> cases y.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue, hf.compare_eq]
  | indexCompare op x y hx hy =>
    intro env
    simp only [map, eval, hx, hy]
    cases x.eval A read env <;> cases y.eval A read env <;>
      simp [Except.map, bind, Except.bind, pure, Except.pure, Ty.mapValue]
  | cond p yes no hp hy hn =>
    intro env
    simp only [map, eval, hp, hy, hn]
    cases p.eval A read env with
    | error => rfl
    | ok b => cases b <;> rfl
  | letIn value body hv hb =>
    intro env
    simp only [map, eval, hv]
    cases value.eval A read env with
    | error => rfl
    | ok v =>
      show (body.map f).eval B _ ((env.map f).push (Ty.mapValue f _ v)) = _
      rw [← Env.map_push, hb]
      rfl
  | fold count initial body hc hi hb =>
    intro env
    simp only [map, eval, hc, hi]
    cases count.eval A read env with
    | error => rfl
    | ok n =>
      cases initial.eval A read env with
      | error => rfl
      | ok a =>
        show iterate _ n.toNat 0 (f a) = (iterate _ n.toNat 0 a).map f
        refine iterate_map f (fun i acc => ?_) n.toNat 0 a
        show (body.map f).eval B _ (Env.push (t := .scalar) (f acc)
          (Env.push (t := .index) i (env.map f))) = _
        rw [show Env.push (t := .scalar) (f acc) (Env.push (t := .index) i (env.map f)) =
            (Env.push (t := .scalar) acc (Env.push (t := .index) i env)).map f by
          rw [Env.map_push, Env.map_push]; rfl, hb]
        rfl

/-- An entry of an expression with its constants mapped along a homomorphism `f` is the image of
the entry, on the reads mapped by `f`. -/
theorem evalAt_map {A : Arithmetic α} {B : Arithmetic β} {f : α → β} (hf : A.IsHom B f)
    (read : Reader α) (e : Expr α [.index] .scalar) (index : UInt64) :
    (e.map f).evalAt B (fun k i => (read k i).map f) index = (e.evalAt A read index).map f := by
  have := eval_map hf read e (Env.output index)
  rwa [Env.map_output] at this

end Expr

end TorchLean.Kernel
