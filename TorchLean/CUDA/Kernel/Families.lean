/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit.Thread

/-!
# Kernels whose reads are bounded by their index arithmetic

A kernel that reads an input at an index other than its output index, the entries of a row that
a fold walks in a fixed order, a vector broadcast along an axis, the cells of a pooling window,
needs either a bounds record that the host reads after the launch, or a certificate that no read
leaves its input (`Kernel.Expr.Fits`), with which it reads directly and the host does not wait.
This file gives that certificate for every expression whose reads a bound analysis covers, once.

`Expr.indexBound` bounds the value of an index expression from bounds of the index variables in
scope: a literal bounds itself, a sum and a product the sum and product of their operands' bounds
while those stay below `2 ^ 64`, a quotient by a constant `n > 0` (`Expr.constant?`, literals and
index operations alone) its dividend's bound divided by `n`, a remainder by it `n - 1`, a
conditional the larger of its branches', a `let` its body's. `Expr.readsWithin need`
checks that every load reads an input at an index whose bound is below that input's length in
`need`; under a fold the iteration index is bounded by one less than the count's bound.
`Expr.eval_ok_of_readsWithin` states what the check gives: over inputs at least as long as `need`,
read through a checked reader, the expression evaluates without a failed read, for every
arithmetic and all input values, and an index expression's value is at most its bound.
`Expr.fits_of_readsWithin` is the certificate of a kernel body at output indices below a count.

`CUDA.Direct` is what the native code needs to launch such a kernel into a fresh output: its text,
its threads, its block width, its output entries and its inputs' extents. `CUDA.direct` renders an
expression whose reads the analysis bounds as the direct-read thread kernel of
`CUDA.Thread.source`, one thread per output entry (`Thread.Program.owns_ofExpr`), so its text
denotes the expression's value at every entry (`CUDA.Thread.denotes_ofExpr`).
-/

@[expose] public section

namespace TorchLean.Kernel

variable {α : Type}

/-- The value of an index expression of literals and index operations alone, which reads no input
and no variable, or `none`. -/
def Expr.constant? {Γ : List Ty} : Expr α Γ .index → Option UInt64
  | .index n => some n
  | .indexBinary op x y => (x.constant?).bind fun a => (y.constant?).map fun b => op.eval a b
  | _ => none

/-- An expression with a `constant?` value evaluates to it, in every environment and for every
arithmetic and reader. -/
theorem Expr.eval_of_constant? (arithmetic : Arithmetic α) (read : Reader α) {Γ : List Ty}
    (env : Env α Γ) : ∀ (e : Expr α Γ .index) {n : UInt64}, e.constant? = some n →
      e.eval arithmetic read env = .ok n
  | .index n, _, h => by simp only [constant?, Option.some.injEq] at h; subst h; rfl
  | .indexBinary op x y, _, h => by
    simp only [constant?, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨a, ha, b, hb, rfl⟩ := h
    simp only [Expr.eval, Expr.eval_of_constant? arithmetic read env x ha,
      Expr.eval_of_constant? arithmetic read env y hb, bind, Except.bind]
    rfl
  | .var _, _, h | .cond _ _ _, _, h | .letIn _ _, _, h => by
    simp [constant?] at h

/-- The bound of `x % y` from the bound `x` of its dividend: `n - 1` when the divisor is the
constant `n > 0` (`constant?`), the smaller of the two when both are known, and the dividend's
otherwise, since a remainder is never larger than its dividend. -/
def Expr.remainderBound {Γ : List Ty} (x : Option Nat) (y : Expr α Γ .index) : Option Nat :=
  match y.constant? with
  | some n => if n.toNat = 0 then x else some (match x with
      | some a => min a (n.toNat - 1)
      | none => n.toNat - 1)
  | none => x

/-- The bound of `x / y` from the bound `x` of its dividend: that bound divided by `n` when the
divisor is the constant `n > 0` (`constant?`), and the dividend's otherwise, since a quotient is
never larger than its dividend. -/
def Expr.quotientBound {Γ : List Ty} (x : Option Nat) (y : Expr α Γ .index) : Option Nat :=
  match y.constant? with
  | some n => if n.toNat = 0 then x else x.map (· / n.toNat)
  | none => x

/-- An upper bound of the value of the index expression `e`, from upper bounds of the index
variables in scope: `bounds[k]` bounds the variable at position `k`, and `none` says nothing is
known (a scalar or a predicate variable, or an index without a bound). A literal bounds itself; a
sum and a product are bounded by the sum and the product of their operands' bounds while that stays
below `2 ^ 64`, so neither wraps; a quotient as `quotientBound` says and a remainder as
`remainderBound` says; a conditional by the larger of its branches' bounds; a `let` by its body's,
with the bound value's bound in scope. A difference, which may wrap, and every other expression
have none. -/
def Expr.indexBound {Γ : List Ty} {t : Ty} (bounds : List (Option Nat)) :
    Expr α Γ t → Option Nat
  | .index i => some i.toNat
  | .var v => (bounds[v.position]?).join
  | .indexBinary op x y =>
      match op with
      | .add => (x.indexBound bounds).bind fun a => (y.indexBound bounds).bind fun b =>
          if a + b < 2 ^ 64 then some (a + b) else none
      | .mul => (x.indexBound bounds).bind fun a => (y.indexBound bounds).bind fun b =>
          if a * b < 2 ^ 64 then some (a * b) else none
      | .div => Expr.quotientBound (x.indexBound bounds) y
      | .mod => Expr.remainderBound (x.indexBound bounds) y
      | .sub => none
  | .cond _ yes no =>
      (yes.indexBound bounds).bind fun a => (no.indexBound bounds).map fun b => max a b
  | .letIn value body => body.indexBound (value.indexBound bounds :: bounds)
  | .scalar _ | .predicate _ | .load _ _ | .binary _ _ _ | .neg _ | .fma _ _ _
  | .compare _ _ _ | .indexCompare _ _ _ | .fold _ _ _ | .unary _ _ | .test _ _ => none

/-- Whether every load of `e` reads an input listed in `need` at an index whose bound
(`indexBound`) is below that input's length there. `bounds` bounds the index variables in scope
by position, as for `indexBound`; under a `let` the bound value's bound is in scope, and in a fold
body the accumulator has none and the iteration index is bounded by one less than the count's
bound. Over inputs at least as long as `need`, such an expression reads nothing out of bounds
(`eval_ok_of_readsWithin`). -/
def Expr.readsWithin {Γ : List Ty} {t : Ty} (need : Array UInt64) (bounds : List (Option Nat)) :
    Expr α Γ t → Bool
  | .scalar _ | .index _ | .predicate _ | .var _ => true
  | .load operand i =>
      (match need[operand]?, i.indexBound bounds with
        | some n, some b => decide (b < n.toNat)
        | _, _ => false) && i.readsWithin need bounds
  | .binary _ x y => x.readsWithin need bounds && y.readsWithin need bounds
  | .neg x => x.readsWithin need bounds
  | .fma x y z =>
      x.readsWithin need bounds && y.readsWithin need bounds && z.readsWithin need bounds
  | .indexBinary _ x y => x.readsWithin need bounds && y.readsWithin need bounds
  | .compare _ x y => x.readsWithin need bounds && y.readsWithin need bounds
  | .indexCompare _ x y => x.readsWithin need bounds && y.readsWithin need bounds
  | .cond p yes no =>
      p.readsWithin need bounds && yes.readsWithin need bounds && no.readsWithin need bounds
  | .letIn value body =>
      value.readsWithin need bounds && body.readsWithin need (value.indexBound bounds :: bounds)
  | .fold count initial body =>
      count.readsWithin need bounds && initial.readsWithin need bounds &&
        body.readsWithin need (none :: (count.indexBound bounds).map (· - 1) :: bounds)
  | .unary _ x | .test _ x => x.readsWithin need bounds

/-- A value of type `t` is within the bound `b`: an index at most `b`; scalars and predicates carry
no bound. -/
def Ty.Within : (t : Ty) → t.Value α → Nat → Prop
  | .index, v, b => v.toNat ≤ b
  | .scalar, _, _ => True
  | .predicate, _, _ => True

/-- A value within a bound is within any larger one. -/
theorem Ty.Within.mono {t : Ty} {v : t.Value α} {a b : Nat} (h : Ty.Within t v a) (hab : a ≤ b) :
    Ty.Within t v b := by
  cases t with
  | index => exact Nat.le_trans h hab
  | scalar => trivial
  | predicate => trivial

/-- The values of an environment are within the bounds that `bounds` gives their positions. -/
def Env.Within {Γ : List Ty} (env : Env α Γ) (bounds : List (Option Nat)) : Prop :=
  ∀ {t : Ty} (v : Var Γ t) (b : Nat), bounds[v.position]? = some (some b) →
    Ty.Within t (env.get v) b

/-- Pushing a value within the bound `bound` keeps an environment within its bounds. -/
theorem Env.Within.push {Γ : List Ty} {s : Ty} {env : Env α Γ} {bounds : List (Option Nat)}
    (h : env.Within bounds) {value : s.Value α} {bound : Option Nat}
    (hv : ∀ b, bound = some b → Ty.Within s value b) :
    (env.push value).Within (bound :: bounds) := by
  intro t v b hb
  cases v with
  | zero => exact hv b (by simpa [Var.position] using hb)
  | succ v => exact h v b (by simpa [Var.position] using hb)

/-- A fold of `n` steps from index `i` succeeds when every step does, at the indices `i + j` for
`j < n`, whatever the accumulator. -/
theorem exists_iterate_eq_ok {step : UInt64 → α → Except Error α} :
    ∀ (n : Nat) (i : UInt64) (acc : α),
      (∀ j < n, ∀ a, ∃ r, step (i + j.toUInt64) a = .ok r) →
        ∃ r, iterate step n i acc = .ok r
  | 0, _, acc, _ => ⟨acc, rfl⟩
  | n + 1, i, acc, h => by
    obtain ⟨r, hr⟩ := h 0 (Nat.succ_pos n) acc
    rw [show i + (0 : Nat).toUInt64 = i from UInt64.add_zero i] at hr
    obtain ⟨r', hr'⟩ := exists_iterate_eq_ok n (i + 1) r fun j hj a => by
      obtain ⟨q, hq⟩ := h (j + 1) (Nat.succ_lt_succ hj) a
      refine ⟨q, ?_⟩
      have hIndex : i + (j + 1).toUInt64 = (i + 1) + j.toUInt64 := by
        simp only [Nat.toUInt64, UInt64.ofNat_add, UInt64.ofNat_one]
        rw [UInt64.add_assoc, UInt64.add_comm _ 1, ← UInt64.add_assoc]
      rwa [hIndex] at hq
    exact ⟨r', by simp only [iterate, hr, bind, Except.bind]; exact hr'⟩

/-- A remainder's value is within `remainderBound` of a bound of its dividend. -/
theorem Expr.within_remainderBound {Γ : List Ty} {x : Option Nat} {xv yv : UInt64}
    (hx : ∀ b, x = some b → xv.toNat ≤ b) {y : Expr α Γ .index}
    (hy : ∀ n, y.constant? = some n → yv = n) :
    ∀ b, Expr.remainderBound x y = some b → (xv % yv).toNat ≤ b := by
  intro b hb
  have hle : (xv % yv).toNat ≤ xv.toNat := by
    rw [UInt64.toNat_mod]
    exact Nat.mod_le _ _
  unfold Expr.remainderBound at hb
  cases hc : y.constant? with
  | some n =>
    rw [hy n hc] at hle ⊢
    simp only [hc] at hb
    by_cases h0 : n.toNat = 0
    · simp only [h0, ↓reduceIte] at hb
      exact Nat.le_trans hle (hx b hb)
    · simp only [h0, ↓reduceIte, Option.some.injEq] at hb
      have hlt : (xv % n).toNat < n.toNat := by
        rw [UInt64.toNat_mod]
        exact Nat.mod_lt _ (Nat.pos_of_ne_zero h0)
      cases hxb : x with
      | none => simp only [hxb] at hb; omega
      | some a =>
        simp only [hxb] at hb
        have := hx a hxb
        omega
  | none =>
    simp only [hc] at hb
    exact Nat.le_trans hle (hx b hb)

/-- A quotient's value is within `quotientBound` of a bound of its dividend. -/
theorem Expr.within_quotientBound {Γ : List Ty} {x : Option Nat} {xv yv : UInt64}
    (hx : ∀ b, x = some b → xv.toNat ≤ b) {y : Expr α Γ .index}
    (hy : ∀ n, y.constant? = some n → yv = n) :
    ∀ b, Expr.quotientBound x y = some b → (xv / yv).toNat ≤ b := by
  intro b hb
  have hle : (xv / yv).toNat ≤ xv.toNat := by
    rw [UInt64.toNat_div]
    exact Nat.div_le_self _ _
  unfold Expr.quotientBound at hb
  cases hc : y.constant? with
  | some n =>
    rw [hy n hc] at hle ⊢
    simp only [hc] at hb
    by_cases h0 : n.toNat = 0
    · simp only [h0, ↓reduceIte] at hb
      exact Nat.le_trans hle (hx b hb)
    · simp only [h0, ↓reduceIte, Option.map_eq_some_iff] at hb
      obtain ⟨a, ha, rfl⟩ := hb
      rw [UInt64.toNat_div]
      exact Nat.div_le_div_right (hx a ha)
  | none =>
    simp only [hc] at hb
    exact Nat.le_trans hle (hx b hb)

/-- **The bound analysis is sound.** Over inputs at least as long as `need`, read through a
checked reader, an expression whose reads `readsWithin` bounds evaluates without a failed read in
every environment within `bounds`, for every arithmetic and all input values, and the value of an
index expression is at most its `indexBound`. -/
theorem Expr.eval_ok_of_readsWithin (arithmetic : Arithmetic α) {read : Reader α}
    {need : Array UInt64} {size : Nat → UInt64} {load : Nat → UInt64 → α}
    (hReads : read.Checked need size load) {Γ : List Ty} {t : Ty} (e : Expr α Γ t) :
    ∀ {bounds : List (Option Nat)} (env : Env α Γ), env.Within bounds →
      e.readsWithin need bounds →
        ∃ value, e.eval arithmetic read env = .ok value ∧
          ∀ b, e.indexBound bounds = some b → Ty.Within t value b := by
  induction e with
  | scalar x => intro _ _ _ _; exact ⟨x, rfl, by simp [indexBound]⟩
  | index i => intro _ _ _ _; exact ⟨i, rfl, by simp [indexBound, Ty.Within]⟩
  | predicate p => intro _ _ _ _; exact ⟨p, rfl, by simp [indexBound]⟩
  | var v =>
    intro bounds env hEnv _
    refine ⟨env.get v, rfl, fun b hb => hEnv v b ?_⟩
    simp only [indexBound, Option.join_eq_some_iff] at hb
    exact hb
  | load operand i ih =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨iv, hi, hib⟩ := ih env hEnv h.2
    cases hn : need[operand]? with
    | none => simp [hn] at h
    | some n =>
      cases hb : i.indexBound bounds with
      | none => simp [hn, hb] at h
      | some b =>
        simp only [hn, hb, decide_eq_true_eq] at h
        obtain ⟨hSize, hRead⟩ := hReads operand n hn
        have hlt : iv < size operand := by
          rw [UInt64.lt_iff_toNat_lt]
          have := hib b hb
          have := UInt64.le_iff_toNat_le.mp hSize
          simp only [Ty.Within] at *
          omega
        refine ⟨load operand iv, ?_, by simp [indexBound]⟩
        simp only [Expr.eval, hi, bind, Except.bind, hRead,
          show ¬iv ≥ size operand from fun h' => absurd hlt (UInt64.not_lt.mpr h'), ↓reduceIte]
  | binary op x y hx hy =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h.1
    obtain ⟨yv, hye, -⟩ := hy env hEnv h.2
    exact ⟨_, by simp only [Expr.eval, hxe, hye, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | neg x hx =>
    intro bounds env hEnv h
    simp only [readsWithin] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h
    exact ⟨_, by simp only [Expr.eval, hxe, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | unary op x hx =>
    intro bounds env hEnv h
    simp only [readsWithin] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h
    exact ⟨_, by simp only [Expr.eval, hxe, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | test kind x hx =>
    intro bounds env hEnv h
    simp only [readsWithin] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h
    exact ⟨_, by simp only [Expr.eval, hxe, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | fma x y z hx hy hz =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h.1.1
    obtain ⟨yv, hye, -⟩ := hy env hEnv h.1.2
    obtain ⟨zv, hze, -⟩ := hz env hEnv h.2
    exact ⟨_, by simp only [Expr.eval, hxe, hye, hze, bind, Except.bind]; rfl,
      by simp [indexBound]⟩
  | compare op x y hx hy =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h.1
    obtain ⟨yv, hye, -⟩ := hy env hEnv h.2
    exact ⟨_, by simp only [Expr.eval, hxe, hye, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | indexCompare op x y hx hy =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨xv, hxe, -⟩ := hx env hEnv h.1
    obtain ⟨yv, hye, -⟩ := hy env hEnv h.2
    exact ⟨_, by simp only [Expr.eval, hxe, hye, bind, Except.bind]; rfl, by simp [indexBound]⟩
  | indexBinary op x y hx hy =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨xv, hxe, hxb⟩ := hx env hEnv h.1
    obtain ⟨yv, hye, hyb⟩ := hy env hEnv h.2
    refine ⟨op.eval xv yv, by simp only [Expr.eval, hxe, hye, bind, Except.bind]; rfl, ?_⟩
    intro b hb
    simp only [Ty.Within] at hxb hyb ⊢
    cases op with
    | add =>
      simp only [indexBound, Option.bind_eq_some_iff] at hb
      obtain ⟨a, ha, c, hc, hs⟩ := hb
      split at hs
      · cases hs
        have h1 := hxb a ha
        have h2 := hyb c hc
        simp only [IndexOp.eval, UInt64.toNat_add]
        exact Nat.le_trans (Nat.mod_le _ _) (by omega)
      · cases hs
    | mul =>
      simp only [indexBound, Option.bind_eq_some_iff] at hb
      obtain ⟨a, ha, c, hc, hs⟩ := hb
      split at hs
      · cases hs
        have h1 := hxb a ha
        have h2 := hyb c hc
        simp only [IndexOp.eval, UInt64.toNat_mul]
        exact Nat.le_trans (Nat.mod_le _ _) (Nat.mul_le_mul h1 h2)
      · cases hs
    | div =>
      simp only [indexBound] at hb
      simp only [IndexOp.eval]
      refine Expr.within_quotientBound (x := x.indexBound bounds) hxb (y := y) ?_ b hb
      intro n hn
      have := Expr.eval_of_constant? arithmetic read env y hn
      rw [hye] at this
      exact Except.ok.inj this
    | mod =>
      simp only [indexBound] at hb
      simp only [IndexOp.eval]
      refine Expr.within_remainderBound (x := x.indexBound bounds) hxb (y := y) ?_ b hb
      intro n hn
      have := Expr.eval_of_constant? arithmetic read env y hn
      rw [hye] at this
      exact Except.ok.inj this
    | sub => simp [indexBound] at hb
  | cond p yes no hp hyes hno =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨pv, hpe, -⟩ := hp env hEnv h.1.1
    obtain ⟨yv, hye, hyb⟩ := hyes env hEnv h.1.2
    obtain ⟨nv, hne, hnb⟩ := hno env hEnv h.2
    refine ⟨bif pv then yv else nv, ?_, ?_⟩
    · cases pv <;> simp [Expr.eval, hpe, hye, hne, bind, Except.bind]
    · intro b hb
      simp only [indexBound, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hb
      obtain ⟨a, ha, c, hc, rfl⟩ := hb
      cases pv
      · exact (hnb c hc).mono (Nat.le_max_right _ _)
      · exact (hyb a ha).mono (Nat.le_max_left _ _)
  | letIn value body hv hb =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨vv, hve, hvb⟩ := hv env hEnv h.1
    obtain ⟨bv, hbe, hbb⟩ := hb (env.push vv) (hEnv.push hvb) h.2
    exact ⟨bv, by simp only [Expr.eval, hve, bind, Except.bind]; exact hbe,
      fun b h' => hbb b (by simpa [indexBound] using h')⟩
  | fold count initial body hc hi hb =>
    intro bounds env hEnv h
    simp only [readsWithin, Bool.and_eq_true] at h
    obtain ⟨cv, hce, hcb⟩ := hc env hEnv h.1.1
    obtain ⟨iv, hie, -⟩ := hi env hEnv h.1.2
    obtain ⟨r, hr⟩ := exists_iterate_eq_ok (step := fun i acc => body.eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i env))) cv.toNat 0 iv
      fun j hj a => by
        have hj64 : j < 2 ^ 64 := Nat.lt_trans hj (UInt64.toNat_lt cv)
        have hCounter : ((0 : UInt64) + j.toUInt64).toNat = j := by
          rw [UInt64.zero_add, Nat.toNat_toUInt64_of_lt hj64]
        have hWithin : (Env.push (t := .scalar) a
            (Env.push (t := .index) ((0 : UInt64) + j.toUInt64) env)).Within
            (none :: (count.indexBound bounds).map (· - 1) :: bounds) := by
          refine Env.Within.push (Env.Within.push hEnv ?_) (by simp)
          intro b hb'
          simp only [Option.map_eq_some_iff] at hb'
          obtain ⟨c, hc', rfl⟩ := hb'
          have := hcb c hc'
          simp only [Ty.Within] at this ⊢
          omega
        obtain ⟨q, hq, -⟩ := hb _ hWithin h.2
        exact ⟨q, hq⟩
    exact ⟨r, by simp only [Expr.eval, hce, hie, bind, Except.bind]; exact hr, by
      simp [indexBound]⟩

/-- **A certificate for direct reads from the bound analysis.** A kernel body whose reads
`readsWithin need` bounds, with the output index at most `bound - 1`, reads nothing outside inputs
at least as long as `need` at the output indices below `bound`. -/
theorem Expr.fits_of_readsWithin {format : CUDA.Format}
    {expr : Expr format.Value [.index] .scalar} {bound : UInt64} {need : Array UInt64}
    (h : expr.readsWithin need [some (bound.toNat - 1)] = true) : expr.Fits bound need := by
  intro arithmetic read size load hReads index hIndex
  have hEnv : (Env.output (α := format.Value) index).Within [some (bound.toNat - 1)] := by
    intro t v b hb
    cases v with
    | zero =>
      simp only [Var.position, List.getElem?_cons_zero, Option.some.injEq] at hb
      subst hb
      have := UInt64.lt_iff_toNat_lt.mp hIndex
      show index.toNat ≤ bound.toNat - 1
      omega
    | succ v => nomatch v
  obtain ⟨value, hValue, -⟩ := Expr.eval_ok_of_readsWithin arithmetic hReads expr
    (Env.output index) hEnv h
  exact ⟨value, hValue⟩

end TorchLean.Kernel

namespace TorchLean.Kernel.CUDA

open TorchLean.Kernel

/-- A generated direct-read kernel and the threads to launch it with, what the native code needs
to run it into a fresh output:

- its source text;
- the number of threads, at most the number of output entries;
- the threads per block, taken from the source (`Kernel.CUDA.Source.lanes`), which a block
  kernel's guard requires;
- the launch contract of a fresh output: the number of output entries, which the threads store
  once each (the sources' certificates `Kernel.Thread.Program.Owns`, `Kernel.Block.Program.Owns`),
  and the input extents the kernel's guard checks (`need`).

The native code allocates the output uninitialized, so it checks both before it launches: a kernel
whose guard rejected the inputs would return without storing. The default, an empty source with no
thread, is the placeholder of a kernel that could not be generated, which the native code
rejects. -/
structure Direct where
  /-- The kernel's CUDA source. -/
  text : String
  /-- The number of threads, which the native code also passes as the kernel's logical count. -/
  threads : UInt64
  /-- The threads of a block, the source's `lanes`: the native code launches blocks of
  `lanes × 1 × 1` threads. -/
  lanes : UInt64
  /-- The output entries, which the threads store once each, so the native code allocates them
  uninitialized. -/
  count : UInt64
  /-- The scalars each input must hold, which the kernel's guard checks before its body and the
  native code before it launches. -/
  need : Array UInt64
  deriving Inhabited

/-- The direct-read kernel of `expr` in `format` at `count` output entries over inputs of at least
`need` scalars, one thread per entry: the thread kernel of `CUDA.Thread.source` with the certificate
of `Expr.fits_of_readsWithin`, its functions of one scalar rendered as `vendor` says
(`Dialect.native`). It fails when the bound analysis does not bound a read of `expr` below its
input's length in `need`, when `count` is `2 ^ 64` or more, or when an operation has no rendering
in the format. -/
def direct (format : Format) (expr : Expr format.Value [.index] .scalar) (count : Nat)
    (need : Array UInt64) (vendor : Bool) : Except String Direct :=
  if hCount : count < 2 ^ 64 then
    if h : expr.readsWithin need [some (count.toUInt64.toNat - 1)] = true then do
      let source ← Thread.source format (.ofExpr expr) count.toUInt64 need
        (Thread.fits_ofExpr (Expr.fits_of_readsWithin h)) count
        (Kernel.Thread.Program.owns_ofExpr expr hCount need) vendor
      return { text := source.text, threads := count.toUInt64, lanes := source.lanes.toUInt64,
               count := count.toUInt64, need }
    else .error "kernel: a read of the expression is not bounded below its input's length"
  else .error s!"kernel: {count} output entries are more than a launch counts"

/-- A kernel of `direct` is the thread kernel of `CUDA.Thread.render` for the program of its
expression, with one thread per output entry, so `CUDA.Thread.denotes_ofExpr` gives its text's
meaning: behind the guard, every thread below the count writes the expression's value at its
index, its reads certified by `Expr.fits_of_readsWithin`. -/
theorem exists_render_of_direct_eq_ok {format : Format} {expr : Expr format.Value [.index] .scalar}
    {count : Nat} {need : Array UInt64} {vendor : Bool} {d : Direct}
    (h : direct format expr count need vendor = .ok d) :
    ∃ (hFits : expr.Fits count.toUInt64 need) (source : Source),
      Thread.render format (.ofExpr expr) count.toUInt64 need (Thread.fits_ofExpr hFits) vendor =
          .ok source ∧ d.text = source.text ∧ d.threads = count.toUInt64 ∧
        d.count = count.toUInt64 ∧ d.need = need := by
  unfold direct at h
  split at h
  · split at h
    · rename_i hReads
      cases hs : Thread.source format (.ofExpr expr) count.toUInt64 need
          (Thread.fits_ofExpr (Expr.fits_of_readsWithin hReads)) count
          (Kernel.Thread.Program.owns_ofExpr expr ‹_› need) vendor with
      | error e => simp [hs, bind, Except.bind] at h
      | ok source =>
        simp only [hs, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        exact ⟨Expr.fits_of_readsWithin hReads, source, hs, by rw [← h], by rw [← h],
          by rw [← h], by rw [← h]⟩
    · cases h
  · cases h

end TorchLean.Kernel.CUDA
