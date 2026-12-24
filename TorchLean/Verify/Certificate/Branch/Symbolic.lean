/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Homomorphism
public import TorchLean.Verify.CROWN.Op.BackwardRun
public import TorchLean.Verify.Certificate.Branch.Expr

/-!
# Operators on expressions

`symbolic?` runs an operator on tensors of expressions over codes: the entries of its operands are
codes, and the entries of its result are expressions in them. The operators that copy, move or
select entries, the linear ones, and those built from sums, products, reciprocals, square roots,
ReLU and maxima have a symbolic form; the others give none. The layers run TorchLean's own `conv`,
`batchMatmul`, `Linear.batchForward` and `reduce` with `Expr` as the scalar.

A relation `R` between the values of a scalar type and expressions is kept by the scalar operations
of these layers when it satisfies `Interprets`. `symbolic?_sound` proves that an operator then keeps
it: where the operands of a node are related to their codes, the node's output in a successful run
is related to the expressions, entry by entry. The proof runs the layer a third time, on pairs of a
related value and expression (`Pair`), whose two projections commute with the layer. Over the reals
the relation is equality with the value of the expression (`interprets_real`).
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open TorchLean.Tensor
open TorchLean.CROWN TorchLean.CROWN.Op TorchLean.CROWN.Graph

namespace Expr

instance : Zero Expr := ⟨.zero⟩

/-- A sum, where a zero adds nothing. -/
def plus : Expr → Expr → Expr
  | .zero, f => f
  | e, .zero => e
  | e, f => .add e f

/-- A product, zero where one factor is zero and the other a code. -/
def times : Expr → Expr → Expr
  | .zero, .code _ => .zero
  | .code _, .zero => .zero
  | e, f => .mul e f

instance : Add Expr := ⟨plus⟩

instance : Mul Expr := ⟨times⟩

/-- A minimum. -/
def min (e f : Expr) : Expr := .neg (.max (.neg e) (.neg f))

/-- A quotient by a count. At the count zero it is a quotient by zero. -/
def over (e : Expr) (n : Nat) : Expr :=
  if n = 0 then .mul e (.inv .zero) else .mul e (.const (1 / (n : ℚ)))

/-- A leaky ReLU of the slope `f`. -/
def leaky (e f : Expr) : Expr := .add (.mul e f) (.mul (.relu e) (.add (.const 1) (.neg f)))

instance : ReduceOp.Scalar .max Expr := ⟨.max, none⟩

instance : ReduceOp.Scalar .min Expr := ⟨min, none⟩

variable (V : Nat → ℝ)

@[simp] theorem eval_zero : eval V 0 = 0 := rfl

@[simp] theorem eval_add (e f : Expr) : eval V (e + f) = eval V e + eval V f := by
  change eval V (plus e f) = _
  cases e <;> cases f <;> simp [plus, eval]

@[simp] theorem eval_mul (e f : Expr) : eval V (e * f) = eval V e * eval V f := by
  change eval V (times e f) = _
  cases e <;> cases f <;> simp [times, eval]

theorem eval_min (e f : Expr) : eval V (min e f) = Min.min (eval V e) (eval V f) := by
  simp only [min, eval, max_neg_neg, neg_neg]

theorem eval_over (e : Expr) (n : Nat) : eval V (over e n) = eval V e / n := by
  unfold over
  split
  · next h => simp [h, eval]
  · simp [eval, div_eq_mul_inv]

end Expr

/-! ## Relations that the operations keep -/

section Relations

variable {α : Type}

/-- A value and an expression in the relation `R`. -/
structure Pair (R : α → Expr → Prop) where
  /-- The value. -/
  value : α
  /-- The expression. -/
  expr : Expr
  /-- They are related. -/
  related : R value expr

instance {R : α → Expr → Prop} : Storage (Pair R) := instArrayStorage _

/-- The entries of `x` are related to those of `e`. -/
def Related [Storage α] (R : α → Expr → Prop) {s : Shape} (x : Tensor α s)
    (e : Tensor Expr s) : Prop :=
  ∀ c, R (x c) (e c)

variable [Storage α] {R : α → Expr → Prop}

theorem Related.map {s : Shape} (z : Tensor (Pair R) s) :
    Related R (Tensor.map Pair.value z) (Tensor.map Pair.expr z) := fun c => by
  rw [Tensor.map_apply, Tensor.map_apply]
  exact (z c).related

/-- Related tensors are the two projections of a tensor of pairs. -/
theorem Related.exists_pair {s : Shape} {x : Tensor α s} {e : Tensor Expr s} (h : Related R x e) :
    ∃ z : Tensor (Pair R) s, x = Tensor.map Pair.value z ∧ e = Tensor.map Pair.expr z := by
  refine ⟨Tensor.ofCoordFn fun c => ⟨x c, e c, h c⟩, Tensor.ext fun c => ?_,
    Tensor.ext fun c => ?_⟩ <;> rw [Tensor.map_apply, Tensor.get_ofCoordFn]

theorem Related.map₁ {s : Shape} {x : Tensor α s} {e : Tensor Expr s} (h : Related R x e)
    {f : α → α} {F : Expr → Expr} (hf : ∀ {x e}, R x e → R (f x) (F e)) :
    Related R (Tensor.map f x) (Tensor.map F e) := fun c => by
  rw [Tensor.map_apply, Tensor.map_apply]
  exact hf (h c)

theorem Related.zipWith {s : Shape} {x y : Tensor α s} {e g : Tensor Expr s} (h : Related R x e)
    (h' : Related R y g) {f : α → α → α} {F : Expr → Expr → Expr}
    (hf : ∀ {x y e g}, R x e → R y g → R (f x y) (F e g)) :
    Related R (Tensor.zipWith f x y) (Tensor.zipWith F e g) := fun c => by
  rw [Tensor.zipWith_apply, Tensor.zipWith_apply]
  exact hf (h c) (h' c)

theorem Related.item {x : Tensor α []} {e : Tensor Expr []} (h : Related R x e) :
    R (Tensor.item x) (Tensor.item e) := by
  obtain ⟨z, rfl, rfl⟩ := h.exists_pair
  rw [Tensor.item_map, Tensor.item_map]
  exact (Tensor.item z).related

/-- A function that commutes with maps of scalars keeps a relation. -/
theorem Related.natural {s t : Shape} {x : Tensor α s} {e : Tensor Expr s} (h : Related R x e)
    (F : ∀ {β : Type} [Storage β], Tensor β s → Tensor β t)
    (hF : ∀ {β γ : Type} [Storage β] [Storage γ] (f : β → γ) (x : Tensor β s),
      Tensor.map f (F x) = F (Tensor.map f x)) : Related R (F x) (F e) := by
  obtain ⟨z, rfl, rfl⟩ := h.exists_pair
  rw [← hF, ← hF]
  exact .map _

variable [Context α]

/-- The operations of the layers keep the relation `R` between scalars and expressions. The operands
of a quotient, a square root and a leaky ReLU are entries of tensors, so they are codes. -/
structure Interprets (R : α → Expr → Prop) : Prop where
  /-- Zero. -/
  zero : R 0 0
  /-- Sums. -/
  add : ∀ {x y e f}, R x e → R y f → R (x + y) (e + f)
  /-- Products. -/
  mul : ∀ {x y e f}, R x e → R y f → R (x * y) (e * f)
  /-- Detached values. -/
  detach : ∀ {x e}, R x e → R (Context.detach x) e
  /-- Differences. -/
  sub : ∀ {x y e f}, R x e → R y f → R (x - y) (e + .neg f)
  /-- Negations. -/
  neg : ∀ {x e}, R x e → R (-x) (.neg e)
  /-- Squares. -/
  square : ∀ {x e}, R x e → R (Algebraic.square x) (e * e)
  /-- Absolute values. -/
  abs : ∀ {x e}, R x e → R (Algebraic.abs x) (.max e (.neg e))
  /-- ReLU. -/
  relu : ∀ {x e}, R x e → R (Activation.relu x) (.relu e)
  /-- Maxima. -/
  maximum : ∀ {x y e f}, R x e → R y f → R (Context.maximum x y) (.max e f)
  /-- Minima. -/
  minimum : ∀ {x y e f}, R x e → R y f → R (Context.minimum x y) (.min e f)
  /-- Quotients by a count. -/
  divNat : ∀ {x e} (n : Nat), R x e → R (Algebraic.divNat x n) (.over e n)
  /-- Quotients. -/
  div : ∀ {x y a b}, R x (.code a) → R y (.code b) → R (x / y) (.mul (.code a) (.inv (.code b)))
  /-- Reciprocals. -/
  reciprocal : ∀ {x a}, R x (.code a) → R (1 / x) (.inv (.code a))
  /-- Square roots. -/
  sqrt : ∀ {x a}, R x (.code a) → R (FloatLib.Numerics.MathFunctions.sqrt x) (.sqrt (.code a))
  /-- Leaky ReLUs. -/
  leakyReLU : ∀ {x y a b}, R x (.code a) → R y (.code b) →
    R (letI : DecidableRel ((· > ·) : α → α → Prop) := Algebraic.decidableGT
      Activation.leakyReLU x y) (.leaky (.code a) (.code b))

/-- The operations of pairs. -/
structure Interprets.Operations (R : α → Expr → Prop) where
  /-- Zero. -/
  zero : Zero (Pair R)
  /-- Sums. -/
  add : Add (Pair R)
  /-- Products. -/
  mul : Mul (Pair R)
  /-- Maxima. -/
  max : ReduceOp.Scalar .max (Pair R)
  /-- Minima. -/
  min : ReduceOp.Scalar .min (Pair R)

/-- Pairs have the operations that keep the relation. -/
def Interprets.operations (h : Interprets R) : Interprets.Operations R where
  zero := ⟨⟨0, 0, h.zero⟩⟩
  add := ⟨fun p q => ⟨p.value + q.value, p.expr + q.expr, h.add p.related q.related⟩⟩
  mul := ⟨fun p q => ⟨p.value * q.value, p.expr * q.expr, h.mul p.related q.related⟩⟩
  max := ⟨fun p q => ⟨Context.maximum p.value q.value, .max p.expr q.expr,
    h.maximum p.related q.related⟩, none⟩
  min := ⟨fun p q => ⟨Context.minimum p.value q.value, .min p.expr q.expr,
    h.minimum p.related q.related⟩, none⟩

/-- Over the reals, equality with the value of an expression is kept. -/
theorem interprets_real (V : Nat → ℝ) : Interprets fun (x : ℝ) e => x = Expr.eval V e where
  zero := rfl
  add := by rintro _ _ e f rfl rfl; exact (Expr.eval_add V e f).symm
  mul := by rintro _ _ e f rfl rfl; exact (Expr.eval_mul V e f).symm
  detach := by rintro _ e rfl; rfl
  sub := by rintro _ _ e f rfl rfl; exact (Expr.eval_add V e (.neg f)).symm
  neg := by rintro _ e rfl; rfl
  square := by rintro _ e rfl; exact (Expr.eval_mul V e e).symm
  abs := by rintro _ e rfl; rfl
  relu := by rintro _ e rfl; exact Activation.relu_eq_max _
  maximum := by rintro _ _ e f rfl rfl; exact Context.maximum_real _ _
  minimum := by
    rintro _ _ e f rfl rfl
    exact (Context.minimum_real _ _).trans (Expr.eval_min V e f).symm
  divNat := by rintro _ e n rfl; rw [Expr.eval_over, Context.divNat_real]
  div := by rintro _ _ a b rfl rfl; exact div_eq_mul_inv _ _
  reciprocal := by rintro _ a rfl; exact one_div _
  sqrt := by rintro _ a rfl; rfl
  leakyReLU := by
    rintro _ _ a b rfl rfl
    simp only [Expr.leaky, Expr.eval, Activation.leakyReLU]
    rcases le_or_gt (V a) 0 with h0 | h0
    · simp [h0, not_lt.2 h0, mul_comm]
    · simp [h0, h0.le]; ring

/-! ## Operands and outputs -/

/-- The value `w` carries the scalar, and its entries are related to the codes that `t` holds. -/
def Represents (R : α → Expr → Prop) (t : SomeTensor Nat) (w : ErasedValue α) : Prop :=
  ∃ x : Tensor α t.shape, flatOf w = some (flatOfSome ⟨t.shape, x⟩) ∧
    Related R x (Tensor.map .code t.tensor)

/-- The codes of `t` as expressions, when it has the shape `s`. -/
def read? (t : SomeTensor Nat) (s : Shape) : Option (Tensor Expr s) :=
  if h : t.shape = s then some (Tensor.map Expr.code (Tensor.castShape t.tensor h)) else none

omit [Context α] in
theorem eq_of_flatOfSome_eq {s : Shape} {x y : Tensor α s}
    (h : flatOfSome ⟨s, x⟩ = flatOfSome ⟨s, y⟩) : x = y := by
  have h2 := eq_of_heq (SomeTensorOf.mk.inj h).2
  have h3 := congrArg (Tensor.reshape · s (Shape.size_vector _)) h2
  simpa using h3

/-- Related to an expression that is a code. -/
def RelatedCodes (R : α → Expr → Prop) {s : Shape} (x : Tensor α s) (e : Tensor Expr s) : Prop :=
  ∀ c, ∃ a, e c = .code a ∧ R (x c) (.code a)

omit [Context α] in
theorem RelatedCodes.related {s : Shape} {x : Tensor α s} {e : Tensor Expr s}
    (h : RelatedCodes R x e) : Related R x e := fun c => by
  obtain ⟨a, ha, hR⟩ := h c
  exact ha ▸ hR

omit [Context α] in
theorem RelatedCodes.map₁ {s : Shape} {x : Tensor α s} {e : Tensor Expr s} (h : RelatedCodes R x e)
    {f : α → α} {F : Expr → Expr} (hf : ∀ {x a}, R x (.code a) → R (f x) (F (.code a))) :
    Related R (Tensor.map f x) (Tensor.map F e) := fun c => by
  obtain ⟨a, ha, hR⟩ := h c
  rw [Tensor.map_apply, Tensor.map_apply, ha]
  exact hf hR

omit [Context α] in
theorem RelatedCodes.zipWith {s : Shape} {x y : Tensor α s} {e g : Tensor Expr s}
    (h : RelatedCodes R x e) (h' : RelatedCodes R y g) {f : α → α → α} {F : Expr → Expr → Expr}
    (hf : ∀ {x y a b}, R x (.code a) → R y (.code b) → R (f x y) (F (.code a) (.code b))) :
    Related R (Tensor.zipWith f x y) (Tensor.zipWith F e g) := fun c => by
  obtain ⟨a, ha, hR⟩ := h c
  obtain ⟨b, hb, hR'⟩ := h' c
  rw [Tensor.zipWith_apply, Tensor.zipWith_apply, ha, hb]
  exact hf hR hR'

omit [Context α] in
/-- A value read at a port of shape `s` is related to the expressions `read?` gives. -/
theorem Represents.related {t : SomeTensor Nat} {w : ErasedValue α} (h : Represents R t w)
    {s : Shape} {e : Tensor Expr s} (he : read? t s = some e) {x : Tensor α s}
    (hx : flatOf w = some (flatOfSome ⟨s, x⟩)) : RelatedCodes R x e := by
  unfold read? at he
  split at he
  · next hs =>
    obtain ⟨s', t⟩ := t
    dsimp only at hs
    subst hs
    cases he
    obtain ⟨y, hy, hR⟩ := h
    obtain rfl := eq_of_flatOfSome_eq (Option.some.inj (hx.symm.trans hy))
    intro c
    have h1 := hR c
    rw [Tensor.map_apply] at h1
    exact ⟨t c, by rw [Tensor.map_apply]; rfl, h1⟩
  · cases he

/-! ## One, two and three operands -/

/-- The result `F` of an operand of shape `s`. -/
def unary (s t : Shape) (F : Tensor Expr s → Tensor Expr t) :
    List (SomeTensor Nat) → Option (SomeTensor Expr)
  | [a] => (read? a s).map fun x => ⟨t, F x⟩
  | _ => none

/-- The result `F` of operands of shapes `s₁` and `s₂`. -/
def binary (s₁ s₂ t : Shape) (F : Tensor Expr s₁ → Tensor Expr s₂ → Tensor Expr t) :
    List (SomeTensor Nat) → Option (SomeTensor Expr)
  | [a, b] => do some ⟨t, F (← read? a s₁) (← read? b s₂)⟩
  | _ => none

/-- The result `F` of operands of shapes `s₁`, `s₂` and `s₃`. -/
def ternary (s₁ s₂ s₃ t : Shape)
    (F : Tensor Expr s₁ → Tensor Expr s₂ → Tensor Expr s₃ → Tensor Expr t) :
    List (SomeTensor Nat) → Option (SomeTensor Expr)
  | [a, b, c] => do some ⟨t, F (← read? a s₁) (← read? b s₂) (← read? c s₃)⟩
  | _ => none

/-- The operands of a node are related to the codes `ts`. -/
def Operands (R : α → Expr → Prop) (earlier : Array (List (ErasedValue α))) (refs : List IR.Ref)
    (ts : List (SomeTensor Nat)) : Prop :=
  List.Forall₂ (fun r t => ∀ w, r.read earlier = .ok w → Represents R t w) refs ts

variable [Op.Capabilities α] {refs : Array IR.Ref} {earlier : Array (List (ErasedValue α))}
  {outs : List (ErasedValue α)} {ts : List (SomeTensor Nat)} {e : SomeTensor Expr}

/-- The one output of a node, related to the expressions `e`. -/
def Outputs (R : α → Expr → Prop) (e : SomeTensor Expr) (outs : List (ErasedValue α)) : Prop :=
  ∃ y : Tensor α e.shape, outs = [⟨.value e.shape, y⟩] ∧ Related R y e.tensor

theorem unary_sound {s t : Shape} {op : Op [.value s] [.value t]}
    {rule : Op.Rule α [.value s] [.value t]} (hs : op.rule? (α := α) = some rule)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs)
    (hts : Operands R earlier refs.toList ts) {F : Tensor Expr s → Tensor Expr t}
    (he : unary s t F ts = some e)
    (hF : ∀ x e, RelatedCodes R x e → Related R (rule.forward (x, ())).1 (F e)) :
    Outputs R e outs := by
  obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok hs h
  rw [hr] at hts
  obtain _ | ⟨h1, _ | _⟩ := hts
  obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1 he
  exact ⟨_, rfl, hF _ _ ((h1 w hread).related hy (flatOf_of_read (Or.inl rfl) hx))⟩

omit [Context α] [Op.Capabilities α] in
/-- The flat tensor of a value at a value or frozen port. -/
theorem flatOf_port {p : Port} {s : Shape} (hp : p = .value s ∨ p = .frozen s)
    (y : p.Carrier α) :
    ∃ y' : Tensor α s, HEq y y' ∧ flatOf ⟨p, y⟩ = some (flatOfSome ⟨s, y'⟩) := by
  rcases hp with rfl | rfl <;> exact ⟨y, HEq.rfl, rfl⟩

theorem binary_sound {s₁ s₂ t : Shape} {p₂ : Port} (hp : p₂ = .value s₂ ∨ p₂ = .frozen s₂)
    {op : Op [.value s₁, p₂] [.value t]} {rule : Op.Rule α [.value s₁, p₂] [.value t]}
    (hs : op.rule? (α := α) = some rule)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs)
    (hts : Operands R earlier refs.toList ts)
    {F : Tensor Expr s₁ → Tensor Expr s₂ → Tensor Expr t} (he : binary s₁ s₂ t F ts = some e)
    (hF : ∀ x (y : p₂.Carrier α) (y' : Tensor α s₂) e₁ e₂, HEq y y' → RelatedCodes R x e₁ →
      RelatedCodes R y' e₂ → Related R (rule.forward (x, y, ())).1 (F e₁ e₂)) :
    Outputs R e outs := by
  obtain ⟨⟨x₁, x₂, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, rfl⟩, rfl⟩ :=
    invoke_ok hs h
  rw [hr] at hts
  obtain _ | ⟨h1, _ | ⟨h2, _ | _⟩⟩ := hts
  obtain ⟨y₁, hy₁, he⟩ := Option.bind_eq_some_iff.1 he
  obtain ⟨y₂, hy₂, he⟩ := Option.bind_eq_some_iff.1 he
  cases he
  obtain ⟨x₂', hx, hf⟩ := flatOf_port hp x₂
  exact ⟨_, rfl, hF _ _ _ _ _ hx ((h1 w₁ hread₁).related hy₁ (flatOf_of_read (Or.inl rfl) hx₁))
    ((h2 w₂ hread₂).related hy₂ ((flatOf_of_read (by rcases hp with rfl | rfl <;> simp) hx₂).trans
      hf))⟩

theorem ternary_sound {s₁ s₂ s₃ t : Shape} {p₃ : Port} (hp : p₃ = .value s₃ ∨ p₃ = .frozen s₃)
    {op : Op [.value s₁, .value s₂, p₃] [.value t]}
    {rule : Op.Rule α [.value s₁, .value s₂, p₃] [.value t]} (hs : op.rule? (α := α) = some rule)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs)
    (hts : Operands R earlier refs.toList ts)
    {F : Tensor Expr s₁ → Tensor Expr s₂ → Tensor Expr s₃ → Tensor Expr t}
    (he : ternary s₁ s₂ s₃ t F ts = some e)
    (hF : ∀ x y (z : p₃.Carrier α) (z' : Tensor α s₃) e₁ e₂ e₃, HEq z z' → RelatedCodes R x e₁ →
      RelatedCodes R y e₂ → RelatedCodes R z' e₃ →
        Related R (rule.forward (x, y, z, ())).1 (F e₁ e₂ e₃)) :
    Outputs R e outs := by
  obtain ⟨⟨x₁, x₂, x₃, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂,
    r₃, _, w₃, rfl, hread₃, hx₃, rfl⟩, rfl⟩ := invoke_ok hs h
  rw [hr] at hts
  obtain _ | ⟨h1, _ | ⟨h2, _ | ⟨h3, _ | _⟩⟩⟩ := hts
  obtain ⟨y₁, hy₁, he⟩ := Option.bind_eq_some_iff.1 he
  obtain ⟨y₂, hy₂, he⟩ := Option.bind_eq_some_iff.1 he
  obtain ⟨y₃, hy₃, he⟩ := Option.bind_eq_some_iff.1 he
  cases he
  obtain ⟨x₃', hx, hf⟩ := flatOf_port hp x₃
  exact ⟨_, rfl, hF _ _ _ _ _ _ _ hx
    ((h1 w₁ hread₁).related hy₁ (flatOf_of_read (Or.inl rfl) hx₁))
    ((h2 w₂ hread₂).related hy₂ (flatOf_of_read (Or.inl rfl) hx₂))
    ((h3 w₃ hread₃).related hy₃ ((flatOf_of_read (by rcases hp with rfl | rfl <;> simp) hx₃).trans
      hf))⟩

end Relations

/-! ## The operators -/

/-- The operands of a concatenation of the extents `sizes` along `dim`. -/
def parts? {s : Shape} (dim : Fin s.rank) : (sizes : List Nat) → List (SomeTensor Nat) →
    Option ((i : Fin sizes.length) → Tensor Expr (s.set dim (sizes.get i)))
  | [], [] => some fun i => i.elim0
  | n :: rest, t :: ts => do
      let x ← read? t (s.set dim n)
      let xs ← parts? dim rest ts
      some (Fin.cases x xs)
  | _, _ => none

/-- An operator on tensors of codes as expressions, or none for an operator without such a form or
operands of other shapes. -/
def symbolic? : IR.Operator → List (SomeTensor Nat) → Option (SomeTensor Expr)
  | ⟨_, _, .detach (s := s)⟩ => unary s s id
  | ⟨_, _, .reshape (s := s) (t := t) h .scalar⟩ => unary s t fun x => Tensor.reshape x t h
  | ⟨_, _, .permute (s := s) σ out h .scalar⟩ => unary s out fun x => Tensor.permute x σ out h
  | ⟨_, _, .slice (s := s) dims starts stops steps h .scalar⟩ =>
      unary s _ fun x => Tensor.slice x dims starts stops steps h
  | ⟨_, _, .flip (s := s) dims .scalar⟩ => unary s s fun x => Tensor.flip x dims
  | ⟨_, _, .broadcast (s := s) (t := t) dims h .scalar⟩ =>
      unary s t fun x => Tensor.broadcast x t dims h
  | ⟨_, _, .pad (s := s) low high interior .scalar⟩ =>
      binary s [] _ fun x v => Tensor.pad x low high interior (Tensor.item v)
  | ⟨_, _, .cat (s := s) dim sizes .scalar⟩ => cat s dim sizes
  | ⟨_, _, .neg (s := s) .scalar⟩ => unary s s (Tensor.map .neg)
  | ⟨_, _, .relu (s := s)⟩ => unary s s (Tensor.map .relu)
  | ⟨_, _, .abs (s := s)⟩ => unary s s (Tensor.map fun x => .max x (.neg x))
  | ⟨_, _, .square (s := s)⟩ => unary s s (Tensor.map fun x => x * x)
  | ⟨_, _, .reciprocal (s := s)⟩ => unary s s (Tensor.map .inv)
  | ⟨_, _, .sqrt (s := s) .unclamped⟩ => unary s s (Tensor.map .sqrt)
  | ⟨_, _, .scale (s := s)⟩ => binary s [] s fun x a => Tensor.map (· * Tensor.item a) x
  | ⟨_, _, .leakyReLU (s := s)⟩ => binary s [] s fun x a =>
      Tensor.map (.leaky · (Tensor.item a)) x
  | ⟨_, _, .add (s := s) .scalar⟩ => binary s s s (Tensor.zipWith (· + ·))
  | ⟨_, _, .sub (s := s) .scalar⟩ => binary s s s (Tensor.zipWith fun x y => x + .neg y)
  | ⟨_, _, .mul (s := s) .scalar⟩ => binary s s s (Tensor.zipWith (· * ·))
  | ⟨_, _, .div (s := s) .none .scalar⟩ => binary s s s (Tensor.zipWith fun x y => .mul x (.inv y))
  | ⟨_, _, .maximum (s := s) .scalar⟩ => binary s s s (Tensor.zipWith .max)
  | ⟨_, _, .minimum (s := s) .scalar⟩ => binary s s s (Tensor.zipWith .min)
  | ⟨_, _, .linear (lead := L) (inDim := n) (outDim := m) .leftFold⟩ =>
      ternary [m, n] [m] (L ++ [n]) (L ++ [m]) fun W b x => Linear.batchForward L ⟨W, b⟩ x
  | ⟨_, _, .matmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv rv hl hr
      hA hB .leftFold⟩ => binary _ _ _ (matmul (n := n) lv rv hl hr hA hB)
  | ⟨_, _, .conv (s := s) (k := k) (x := x) (y := y) dims stride padLow padHigh dilation groups
      hlead hx hy valid .leftFold⟩ =>
      ternary k [k.extent (dims.kernel ⟨0, by omega⟩)] x y fun w b z =>
        Tensor.reshape (Tensor.zipWith (· + ·)
          (Tensor.conv (Tensor.reshape z s (Shape.size_eq_of_expandAxis hlead hx)) w dims stride
            padLow padHigh (fun _ => 1) dilation groups 1 valid)
          (Tensor.broadcast b (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1)
            (fun _ => dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
            (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1))) y
          (Shape.size_conv_expandAxis hlead hy)
  | ⟨_, _, .reduce (s := s) .sum dims keepdim _ .leftFold⟩ =>
      unary s _ fun x => Tensor.reduce .sum x dims keepdim
  | ⟨_, _, .reduce (s := s) .max dims keepdim h .leftFold⟩ =>
      unary s _ fun x => Tensor.reduce .max x dims keepdim fun _ => h (Or.inl rfl)
  | ⟨_, _, .reduce (s := s) .min dims keepdim h .leftFold⟩ =>
      unary s _ fun x => Tensor.reduce .min x dims keepdim fun _ => h (Or.inr rfl)
  | ⟨_, _, .mean (s := s) dims keepdim .leftFold⟩ =>
      let count := Shape.size (s.selectAxes dims)
      unary s _ fun x => Tensor.map (.over · (if count = 0 then 1 else count))
        (Tensor.reduce .sum x dims keepdim)
  | ⟨_, _, .pool (s := s) .sum window ceilMode .leftFold⟩ =>
      unary s (s.pool window ceilMode) fun x => Tensor.ofCoordFn (poolSum x)
  | ⟨_, _, .pool (s := s) (.avg countIncludePad) window ceilMode .leftFold⟩ =>
      unary s (s.pool window ceilMode) fun x => Tensor.ofCoordFn fun o =>
        .over (poolSum x o) (Tensor.poolCount countIncludePad o)
  | _ => fun _ => none
where
  /-- The sum of the entries under a window. -/
  poolSum {s : Shape} (x : Tensor Expr s) {window : Shape.Window s.rank} {ceilMode : Bool}
      (o : (s.pool window ceilMode).Coord) : Expr :=
    (List.finRange (Shape.size (s.poolWindow window))).foldl (fun acc i =>
      acc + match poolSource o (Shape.Coord.unlinearize i) with
        | none => 0
        | some c => x c) 0
  /-- A matrix product at the operator's shapes. -/
  matmul {bA bB b : Shape} {m n p : Nat} (lv rv : Bool) (hl : lv = true → m = 1)
      (hr : rv = true → p = 1) (hA : Shape.CanBroadcastTo bA b) (hB : Shape.CanBroadcastTo bB b)
      (x : Tensor Expr (Shape.matmulLeft lv bA m n))
      (y : Tensor Expr (Shape.matmulRight rv bB n p)) : Tensor Expr (Shape.matmulOut lv rv b m p) :=
    Tensor.reshape (Tensor.batchMatmul hA hB
      (Tensor.reshape x (bA ++ [m, n]) (Shape.size_matmulLeft hl _ _))
      (Tensor.reshape y (bB ++ [n, p]) (Shape.size_matmulRight hr _ _)))
      (Shape.matmulOut lv rv b m p) (Shape.size_matmulOut hl hr _).symm
  /-- A concatenation of any number of operands. -/
  cat (s : Shape) (dim : Fin s.rank) (sizes : List Nat) (ts : List (SomeTensor Nat)) :
      Option (SomeTensor Expr) :=
    (parts? dim sizes ts).map fun xs =>
      ⟨s.set dim sizes.sum, Tensor.cat dim sizes.get xs _ (by simp)⟩


section Soundness

variable {α : Type} [Storage α] [Context α] {R : α → Expr → Prop}

/-- The sum of a window keeps the relation. -/
theorem Interprets.poolSum (hR : Interprets R) {s : Shape} {x : Tensor α s} {e : Tensor Expr s}
    (h : Related R x e) {window : Shape.Window s.rank} {ceilMode : Bool}
    (o : (s.pool window ceilMode).Coord) :
    R ((List.finRange (Shape.size (s.poolWindow window))).foldl (fun acc i =>
        acc + poolInput x o (Shape.Coord.unlinearize i)) 0) (symbolic?.poolSum e o) := by
  unfold symbolic?.poolSum
  generalize List.finRange (Shape.size (s.poolWindow window)) = l
  suffices ∀ {a b}, R a b → R (l.foldl (fun acc i =>
      acc + poolInput x o (Shape.Coord.unlinearize i)) a) (l.foldl (fun acc i =>
      acc + match poolSource o (Shape.Coord.unlinearize i) with
        | none => 0
        | some c => e c) b) from this hR.zero
  induction l with
  | nil => exact id
  | cons i l ih =>
    intro a b hab
    refine ih (hR.add hab ?_)
    unfold poolInput
    cases poolSource o (Shape.Coord.unlinearize i)
    · exact hR.zero
    · exact h _

/-- A sum along axes keeps the relation. -/
theorem Interprets.sum (hR : Interprets R) {s : Shape} {x : Tensor α s} {e : Tensor Expr s}
    (h : Related R x e) (dims : List (Fin s.rank)) (keepdim : Bool) :
    Related R (Tensor.reduce .sum x dims keepdim) (Tensor.reduce .sum e dims keepdim) := by
  let := hR.operations.zero
  let := hR.operations.add
  obtain ⟨z, rfl, rfl⟩ := h.exists_pair
  rw [← Tensor.map_reduce_sum Pair.value rfl (fun _ _ => rfl),
    ← Tensor.map_reduce_sum Pair.expr rfl (fun _ _ => rfl)]
  exact .map _

/-- The convolution keeps the relation. -/
theorem Interprets.conv (hR : Interprets R) {s t : Shape} {x : Tensor α s} {w : Tensor α t}
    {e : Tensor Expr s} {f : Tensor Expr t} (hx : Related R x e) (hw : Related R w f) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    Related R
      (Tensor.conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid)
      (Tensor.conv e f dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid) := by
  let := hR.operations.zero
  let := hR.operations.add
  let := hR.operations.mul
  obtain ⟨z, rfl, rfl⟩ := hx.exists_pair
  obtain ⟨v, rfl, rfl⟩ := hw.exists_pair
  have ha : ∀ p q : Pair R, (p + q).value = p.value + q.value := fun _ _ => rfl
  have ha' : ∀ p q : Pair R, (p + q).expr = p.expr + q.expr := fun _ _ => rfl
  have hm : ∀ p q : Pair R, (p * q).value = p.value * q.value := fun _ _ => rfl
  have hm' : ∀ p q : Pair R, (p * q).expr = p.expr * q.expr := fun _ _ => rfl
  rw [← Tensor.map_conv Pair.value rfl ha hm, ← Tensor.map_conv Pair.expr rfl ha' hm']
  exact .map _

/-- The matrix product keeps the relation. -/
theorem Interprets.matmul (hR : Interprets R) {bA bB b : Shape} {m n p : Nat} (lv rv : Bool)
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) (hA : Shape.CanBroadcastTo bA b)
    (hB : Shape.CanBroadcastTo bB b) {x : Tensor α (Shape.matmulLeft lv bA m n)}
    {y : Tensor α (Shape.matmulRight rv bB n p)} {e : Tensor Expr (Shape.matmulLeft lv bA m n)}
    {f : Tensor Expr (Shape.matmulRight rv bB n p)} (hx : Related R x e) (hy : Related R y f) :
    Related R (Tensor.reshape (Tensor.batchMatmul hA hB
        (Tensor.reshape x (bA ++ [m, n]) (Shape.size_matmulLeft hl _ _))
        (Tensor.reshape y (bB ++ [n, p]) (Shape.size_matmulRight hr _ _)))
        (Shape.matmulOut lv rv b m p) (Shape.size_matmulOut hl hr _).symm)
      (symbolic?.matmul lv rv hl hr hA hB e f) := by
  let := hR.operations.zero
  let := hR.operations.add
  let := hR.operations.mul
  obtain ⟨z, rfl, rfl⟩ := hx.exists_pair
  obtain ⟨w, rfl, rfl⟩ := hy.exists_pair
  have ha : ∀ p q : Pair R, (p + q).value = p.value + q.value := fun _ _ => rfl
  have ha' : ∀ p q : Pair R, (p + q).expr = p.expr + q.expr := fun _ _ => rfl
  have hm : ∀ p q : Pair R, (p * q).value = p.value * q.value := fun _ _ => rfl
  have hm' : ∀ p q : Pair R, (p * q).expr = p.expr * q.expr := fun _ _ => rfl
  unfold symbolic?.matmul
  simp only [← Tensor.map_reshape, ← Tensor.map_batchMatmul Pair.value rfl ha hm,
    ← Tensor.map_batchMatmul Pair.expr rfl ha' hm']
  exact .map _

variable [Op.Capabilities α] {refs : Array IR.Ref} {earlier : Array (List (ErasedValue α))}
  {outs : List (ErasedValue α)} {ts : List (SomeTensor Nat)} {e : SomeTensor Expr}

omit [Context α] [Op.Capabilities α] in
/-- The inputs of a concatenation are related to their expressions. -/
theorem parts?_sound {s : Shape} (dim : Fin s.rank) : ∀ (sizes : List Nat) {refs : List IR.Ref}
    {ts : List (SomeTensor Nat)} {xs : Port.Values α (sizes.map fun n => .value (s.set dim n))}
    {es : (i : Fin sizes.length) → Tensor Expr (s.set dim (sizes.get i))},
    ReadsAs earlier refs _ xs → Operands R earlier refs ts → parts? dim sizes ts = some es →
    ∀ i, Related R (List.TProd.parts _ sizes xs i) (es i)
  | [], _, _, _, _, _, _, _ => fun i => i.elim0
  | n :: rest, refs, ts, xs, es, hreads, hts, he => by
      obtain ⟨x, xs⟩ := xs
      obtain ⟨r, rs, v, rfl, hr, hv, hrs⟩ := hreads
      obtain _ | ⟨h1, hts⟩ := hts
      obtain ⟨y, hy, he⟩ := Option.bind_eq_some_iff.1 he
      obtain ⟨ys, hys, he⟩ := Option.bind_eq_some_iff.1 he
      cases he
      have ih := parts?_sound dim rest hrs hts hys
      intro i
      refine Fin.cases ?_ (fun i => ?_) i
      · exact ((h1 v hr).related hy (flatOf_of_read (Or.inl rfl) hv)).related
      · exact ih i

/-- **An operator keeps a relation that the scalar operations keep.** A node on operands related to
their codes outputs a tensor related to its expressions. -/
theorem symbolic?_sound (hR : Interprets R) {o : IR.Operator} {P : IR.Payload α}
    {inputs : List (ErasedValue α)} {id : Nat}
    (h : (IR.Node.op o refs).eval P inputs earlier id = .ok outs)
    (hts : Operands R earlier refs.toList ts) (he : symbolic? o ts = some e) :
    Outputs R e outs := by
  let := hR.operations.zero
  let := hR.operations.add
  let := hR.operations.mul
  let := hR.operations.max
  let := hR.operations.min
  obtain ⟨ins, outs', op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;>
    (try cases ‹Tensor.ReduceOrder›) <;> (try cases ‹DivRounding›) <;>
    (try cases ‹Tensor.ReduceOp›) <;> (try cases ‹PoolOp›) <;> (try cases ‹Tensor.SqrtPolicy›) <;>
    (try exact (Option.some_ne_none e (show some e = none from he.symm)).elim)
  case detach s =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok Op.rule?_detach h
    rw [hr] at hts
    obtain _ | ⟨h1, _ | _⟩ := hts
    obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1
      (show (read? _ s).map (fun x => (⟨s, x⟩ : SomeTensor Expr)) = some e from he)
    have h2 := ((h1 w hread).related hy (flatOf_of_read (Or.inr (Or.inr rfl)) hx)).related
    refine ⟨_, rfl, fun c => ?_⟩
    have h3 := hR.detach (h2 c)
    simp only [Tensor.detach]
    unfold Context.detach at h3
    split
    · next hd => rw [hd] at h3; exact h3
    · next f hd => rw [hd] at h3; rw [Tensor.map_apply]; exact h3
  case reshape hst =>
    exact unary_sound (Op.rule?_reshape hst) h hts he fun x e hx =>
      hx.related.natural (fun x => Tensor.reshape x _ hst) fun f x => Tensor.map_reshape f hst x
  case permute σ out hout =>
    exact unary_sound (Op.rule?_permute σ out hout) h hts he fun x e hx =>
      hx.related.natural (fun x => Tensor.permute x σ out hout) fun f x =>
        Tensor.map_permute f x σ out hout
  case slice dims starts stops steps hv =>
    exact unary_sound (Op.rule?_slice dims starts stops steps hv) h hts he fun x e hx =>
      hx.related.natural (fun x => Tensor.slice x dims starts stops steps hv) fun f x =>
        Tensor.map_slice f x dims starts stops steps hv
  case flip dims =>
    exact unary_sound (Op.rule?_flip dims) h hts he fun x e hx =>
      hx.related.natural (fun x => Tensor.flip x dims) fun f x => Tensor.map_flip f x dims
  case broadcast dims hb =>
    exact unary_sound (Op.rule?_broadcast dims hb) h hts he fun x e hx =>
      hx.related.natural (fun x => Tensor.broadcast x _ dims hb) fun f x =>
        Tensor.map_broadcast f x dims hb
  case neg => exact unary_sound Op.rule?_neg h hts he fun x e hx => hx.related.map₁ hR.neg
  case relu => exact unary_sound Op.rule?_relu h hts he fun x e hx => hx.related.map₁ hR.relu
  case abs => exact unary_sound Op.rule?_abs h hts he fun x e hx => hx.related.map₁ hR.abs
  case square =>
    exact unary_sound Op.rule?_square h hts he fun x e hx => hx.related.map₁ hR.square
  case reciprocal =>
    exact unary_sound Op.rule?_reciprocal h hts he fun x e hx => hx.map₁ hR.reciprocal
  case sqrt.unclamped =>
    exact unary_sound Op.rule?_sqrt h hts he fun x e hx => hx.map₁ hR.sqrt
  case add =>
    refine binary_sound (Or.inl rfl) Op.rule?_add h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.zipWith hy'.related hR.add
  case sub =>
    refine binary_sound (Or.inl rfl) Op.rule?_sub h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.zipWith hy'.related hR.sub
  case mul =>
    refine binary_sound (Or.inl rfl) Op.rule?_mul h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.zipWith hy'.related hR.mul
  case div.scalar.none =>
    refine binary_sound (Or.inl rfl) Op.rule?_div h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.zipWith hy' hR.div
  case maximum =>
    refine binary_sound (Or.inl rfl) Op.rule?_maximum h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.zipWith hy'.related hR.maximum
  case minimum =>
    refine binary_sound (Or.inl rfl) Op.rule?_minimum h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.zipWith hy'.related hR.minimum
  case pad low high interior =>
    refine binary_sound (Or.inl rfl) (Op.rule?_pad low high interior) h hts he
      fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    obtain ⟨z, rfl, rfl⟩ := hx.related.exists_pair
    obtain ⟨w, rfl, rfl⟩ := hy'.related.exists_pair
    simp only [Tensor.item_map, ← Tensor.map_pad]
    exact .map _
  case scale =>
    refine binary_sound (Or.inr rfl) Op.rule?_scale h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hx.related.map₁ fun h => hR.mul h hy'.related.item
  case leakyReLU =>
    refine binary_sound (Or.inr rfl) Op.rule?_leakyReLU h hts he fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    obtain ⟨b, hb, hb'⟩ : ∃ b, Tensor.item f = .code b ∧ R (Tensor.item y) (.code b) :=
      hy' PUnit.unit
    dsimp only
    rw [hb]
    exact hx.map₁ (F := (Expr.leaky · (.code b))) fun h => hR.leakyReLU h hb'
  case linear.leftFold =>
    refine ternary_sound (Or.inl rfl) (Option.some_get Op.rule?_linear_isSome).symm h hts he
      fun W b x x' e f g hx hW hb hx' => ?_
    obtain rfl := eq_of_heq hx
    rw [Op.rule?_linear_forward]
    obtain ⟨W, rfl, rfl⟩ := hW.related.exists_pair
    obtain ⟨b, rfl, rfl⟩ := hb.related.exists_pair
    obtain ⟨x, rfl, rfl⟩ := hx'.related.exists_pair
    have h1 := Tensor.map_linearBatchForward (Pair.value (R := R)) rfl (fun _ _ => rfl)
      (fun _ _ => rfl) _ ⟨W, b⟩ x
    have h2 := Tensor.map_linearBatchForward (Pair.expr (R := R)) rfl (fun _ _ => rfl)
      (fun _ _ => rfl) _ ⟨W, b⟩ x
    exact (congrArg₂ (Related R) h1 h2).mp (.map _)
  case matmul.leftFold lv rv hl hr hA hB =>
    refine binary_sound (Or.inl rfl) (Op.rule?_matmul lv rv hl hr hA hB) h hts he
      fun x y y' e f hy hx hy' => ?_
    obtain rfl := eq_of_heq hy
    exact hR.matmul lv rv hl hr hA hB hx.related hy'.related
  case conv.leftFold dims stride padLow padHigh dilation groups _ _ _ hlead hx hy valid =>
    refine ternary_sound (Or.inl rfl)
      (Op.rule?_conv dims stride padLow padHigh dilation groups hlead hx hy valid) h hts he
      fun w b z z' e f g hz hw hb hz' => ?_
    obtain rfl := eq_of_heq hz
    dsimp only
    exact Related.natural (((hR.conv (hz'.related.natural (fun x => Tensor.reshape x _ _)
        fun f x => Tensor.map_reshape f _ x) hw.related _ _ _ _ _ _ _ _ valid).zipWith
      (hb.related.natural (fun x => Tensor.broadcast x _ _ _) fun f x =>
        Tensor.map_broadcast f x _ _) hR.add)) (fun x => Tensor.reshape x _ _)
      fun f x => Tensor.map_reshape f _ x
  case reduce.leftFold.sum dims keepdim hop =>
    refine unary_sound (Op.rule?_reduce .sum dims keepdim hop) h hts he fun x e hx => ?_
    exact hR.sum hx.related dims keepdim
  case reduce.leftFold.max dims keepdim hop =>
    refine unary_sound (Op.rule?_reduce .max dims keepdim hop) h hts he fun x e hx => ?_
    obtain ⟨z, rfl, rfl⟩ := hx.related.exists_pair
    have h1 := Tensor.map_reduce (op := .max) (Pair.value (R := R)) (fun _ _ => rfl) rfl z dims
      keepdim (fun _ => hop (Or.inl rfl)) fun _ => hop (Or.inl rfl)
    have h2 := Tensor.map_reduce (op := .max) (Pair.expr (R := R)) (fun _ _ => rfl) rfl z dims
      keepdim (fun _ => hop (Or.inl rfl)) fun _ => hop (Or.inl rfl)
    exact (congrArg₂ (Related R) h1 h2).mp (.map _)
  case reduce.leftFold.min dims keepdim hop =>
    refine unary_sound (Op.rule?_reduce .min dims keepdim hop) h hts he fun x e hx => ?_
    obtain ⟨z, rfl, rfl⟩ := hx.related.exists_pair
    have h1 := Tensor.map_reduce (op := .min) (Pair.value (R := R)) (fun _ _ => rfl) rfl z dims
      keepdim (fun _ => hop (Or.inr rfl)) fun _ => hop (Or.inr rfl)
    have h2 := Tensor.map_reduce (op := .min) (Pair.expr (R := R)) (fun _ _ => rfl) rfl z dims
      keepdim (fun _ => hop (Or.inr rfl)) fun _ => hop (Or.inr rfl)
    exact (congrArg₂ (Related R) h1 h2).mp (.map _)
  case mean.leftFold dims keepdim =>
    refine unary_sound (Op.rule?_mean dims keepdim) h hts he fun x e hx => ?_
    exact (hR.sum hx.related dims keepdim).map₁ (hR.divNat _)
  case pool.leftFold.sum window ceilMode =>
    refine unary_sound (Op.rule?_pool .sum window ceilMode) h hts he fun x e hx o => ?_
    dsimp only
    rw [Tensor.pool_sum_apply, Tensor.get_ofCoordFn]
    exact hR.poolSum hx.related o
  case pool.leftFold.avg window ceilMode b =>
    refine unary_sound (Op.rule?_pool (.avg b) window ceilMode) h hts he fun x e hx o => ?_
    dsimp only
    rw [Tensor.pool_avg_apply, Tensor.get_ofCoordFn]
    exact hR.divNat _ (hR.poolSum hx.related o)
  case cat.numeric.scalar dim sizes =>
    obtain ⟨xs, hreads, rfl⟩ := invoke_ok (Op.rule?_cat dim sizes) h
    obtain ⟨es, hes, rfl⟩ := Option.map_eq_some_iff.1
      (show (parts? dim sizes ts).map _ = some e from he)
    have h1 := parts?_sound dim sizes hreads hts hes
    choose z hz hz' using fun i => (h1 i).exists_pair
    refine ⟨_, rfl, ?_⟩
    obtain rfl : es = fun i => Tensor.map Pair.expr (z i) := funext hz'
    dsimp only
    rw [show List.TProd.parts _ sizes xs = fun i => Tensor.map Pair.value (z i) from funext hz,
      ← Tensor.map_cat, ← Tensor.map_cat]
    exact .map _

end Soundness

end TorchLean.Certificate.Branch
