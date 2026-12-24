/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.DecimalJSON
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Rat.Cast.CharZero
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import TorchLean.NN.IR.Eval

/-!
# VNN-LIB files

A VNN-LIB file declares inputs `X_0, X_1, …` and outputs `Y_0, Y_1, …` of a network and asserts
formulas on them. A network violates the property at an input `x` with output `y` where every
assertion holds, so the file describes the unsafe pairs. `Document.parse` reads the text: the
declarations, each of a real, and assertions on the variables declared before them, built with `and`
and `or` from `<=`, `>=` and `=` between affine expressions. Decimal numbers are read exactly.
`Document.Holds` is the meaning of the file over the reals.

A verifier needs a box of inputs. `Document.regions` rewrites the assertions as a disjunction of
conjunctions, reads the bounds on single inputs in each as a box, and collects the conjunctions with
one box into a `Region`. `Document.regions_sound` proves that every unsafe pair lies in a region.
-/

@[expose] public section

namespace TorchLean.VNNLib

/-! ## Formulas -/

/-- A variable of a file. -/
inductive Variable where
  /-- The input `X_i`. -/
  | input (i : Nat)
  /-- The output `Y_i`. -/
  | output (i : Nat)
  deriving Repr, DecidableEq

/-- The value of a variable. -/
def Variable.eval (x y : Nat → ℝ) : Variable → ℝ
  | input i => x i
  | output i => y i

/-- An affine expression. -/
structure Affine where
  /-- The variables with their coefficients. -/
  terms : List (Variable × ℚ) := []
  /-- The constant. -/
  constant : ℚ := 0
  deriving Repr

namespace Affine

/-- The value of an affine expression. -/
def eval (x y : Nat → ℝ) (a : Affine) : ℝ :=
  (a.terms.map fun t => (t.2 : ℝ) * t.1.eval x y).sum + a.constant

/-- The sum. -/
def add (a b : Affine) : Affine := ⟨a.terms ++ b.terms, a.constant + b.constant⟩

/-- The multiple by `c`. -/
def scale (c : ℚ) (a : Affine) : Affine := ⟨a.terms.map fun t => (t.1, c * t.2), c * a.constant⟩

/-- The difference. -/
def sub (a b : Affine) : Affine := a.add (b.scale (-1))

/-- The bound on one input that `a ≤ 0` is, if it is one: the input, whether the bound is above it,
and the bound. -/
def inputBound? (a : Affine) : Option (Nat × Bool × ℚ) :=
  match a.terms with
  | [(.input i, c)] => if c = 0 then none else some (i, 0 < c, -a.constant / c)
  | _ => none

theorem inputBound?_sound {a : Affine} {i : Nat} {upper : Bool} {b : ℚ}
    (h : a.inputBound? = some (i, upper, b)) {x y : Nat → ℝ} (ha : a.eval x y ≤ 0) :
    if upper then x i ≤ b else (b : ℝ) ≤ x i := by
  unfold inputBound? at h
  split at h
  · next j c ht =>
    split at h
    · cases h
    · next hc =>
      cases h
      simp only [eval, ht, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
        Variable.eval] at ha
      push_cast
      by_cases h0 : 0 < c
      · have h0' : (0 : ℝ) < c := by exact_mod_cast h0
        simp only [h0, decide_true, ite_true]
        rw [le_div_iff₀ h0']
        linarith
      · have h0' : (c : ℝ) < 0 := by
          exact_mod_cast lt_of_le_of_ne (not_lt.1 h0) hc
        simp only [h0, decide_false, Bool.false_eq_true, ite_false]
        rw [div_le_iff_of_neg h0']
        linarith
  · cases h

end Affine

/-- A formula. -/
inductive Formula where
  /-- The affine expression is at most zero. -/
  | nonpos (a : Affine)
  /-- Always. -/
  | true
  /-- Never. -/
  | false
  /-- Both. -/
  | and (f g : Formula)
  /-- One or both. -/
  | or (f g : Formula)
  deriving Repr

namespace Formula

/-- The meaning of a formula over the reals. -/
def Holds (x y : Nat → ℝ) : Formula → Prop
  | nonpos a => a.eval x y ≤ 0
  | true => True
  | false => False
  | and f g => f.Holds x y ∧ g.Holds x y
  | or f g => f.Holds x y ∨ g.Holds x y

/-- The conjunctions of affine inequalities whose disjunction the formula is. -/
def clauses : Formula → List (List Affine)
  | nonpos a => [[a]]
  | true => [[]]
  | false => []
  | and f g =>
      let c := g.clauses
      f.clauses.flatMap fun a => c.map (a ++ ·)
  | or f g => f.clauses ++ g.clauses

/-- A formula holds exactly where all the inequalities of some clause do. -/
theorem holds_iff_clauses {x y : Nat → ℝ} : ∀ {f : Formula},
    f.Holds x y ↔ ∃ c ∈ f.clauses, ∀ a ∈ c, a.eval x y ≤ 0
  | nonpos a => by simp [Holds, clauses]
  | true => by simp [Holds, clauses]
  | false => by simp [Holds, clauses]
  | and f g => by
      simp only [Holds, clauses, holds_iff_clauses (f := f), holds_iff_clauses (f := g),
        List.mem_flatMap, List.mem_map]
      constructor
      · rintro ⟨⟨a, ha, h1⟩, b, hb, h2⟩
        exact ⟨a ++ b, ⟨a, ha, b, hb, rfl⟩, fun e he =>
          (List.mem_append.1 he).elim (h1 e) (h2 e)⟩
      · rintro ⟨_, ⟨a, ha, b, hb, rfl⟩, h⟩
        exact ⟨⟨a, ha, fun e he => h e (List.mem_append_left _ he)⟩,
          b, hb, fun e he => h e (List.mem_append_right _ he)⟩
  | or f g => by
      simp only [Holds, clauses, holds_iff_clauses (f := f), holds_iff_clauses (f := g),
        List.mem_append]
      constructor
      · rintro (⟨a, ha, h⟩ | ⟨a, ha, h⟩)
        exacts [⟨a, .inl ha, h⟩, ⟨a, .inr ha, h⟩]
      · rintro ⟨a, ha | ha, h⟩
        exacts [.inl ⟨a, ha, h⟩, .inr ⟨a, ha, h⟩]

end Formula

/-- The content of a file. -/
structure Document where
  /-- The number of inputs. -/
  inputs : Nat
  /-- The number of outputs. -/
  outputs : Nat
  /-- The conjunction of the assertions. -/
  formula : Formula
  deriving Repr

/-- The unsafe pairs of an input and its output. -/
def Document.Holds (d : Document) (x y : Nat → ℝ) : Prop := d.formula.Holds x y

/-! ## Regions -/

/-- A box of inputs with the conjunctions of inequalities that make a point of it unsafe. -/
structure Region where
  /-- The lower and the upper bound of each input. -/
  box : Array (ℚ × ℚ)
  /-- The conjunctions. -/
  terms : List (List Affine)
  deriving Repr

/-- The pair `x`, `y` is unsafe and `x` lies in the box. -/
def Region.Holds (r : Region) (x y : Nat → ℝ) : Prop :=
  (∀ i < r.box.size, ((r.box.getD i (0, 0)).1 : ℝ) ≤ x i ∧ x i ≤ (r.box.getD i (0, 0)).2) ∧
    ∃ t ∈ r.terms, ∀ a ∈ t, a.eval x y ≤ 0

/-- The bounds with that of an inequality on one input, the tighter where there are two. -/
def addBound (bounds : Array (Option ℚ × Option ℚ)) (a : Affine) : Array (Option ℚ × Option ℚ) :=
  match a.inputBound? with
  | some (i, upper, b) => bounds.modify i fun e =>
      if upper then (e.1, some (e.2.elim b (min b))) else (some (e.1.elim b (max b)), e.2)
  | none => bounds

/-- The bounds on the inputs that a clause gives: the greatest lower and the least upper ones. -/
def boundsOf (inputs : Nat) (c : List Affine) : Array (Option ℚ × Option ℚ) :=
  c.foldl addBound (Array.replicate inputs (none, none))

/-- The box and the other inequalities of a clause. -/
def splitClause (inputs : Nat) (c : List Affine) : Except String (Array (ℚ × ℚ) × List Affine) :=
  let bounds := boundsOf inputs c
  match bounds.findIdx? fun e => e.1.isNone || e.2.isNone with
  | some i => .error s!"the property does not bound the input X_{i} on both sides"
  | none => .ok (bounds.map fun e => (e.1.getD 0, e.2.getD 0), c.filter (·.inputBound?.isNone))

/-- The regions of clauses, those with one box together where they follow each other. -/
def groupClauses (inputs : Nat) : List (List Affine) → Except String (List Region)
  | [] => .ok []
  | c :: rest => do
      let (box, t) ← splitClause inputs c
      match ← groupClauses inputs rest with
      | [] => .ok [⟨box, [t]⟩]
      | r :: regions =>
          if r.box = box then .ok (⟨box, t :: r.terms⟩ :: regions)
          else .ok (⟨box, [t]⟩ :: r :: regions)

/-- The regions of a file, or the input it leaves without a bound. -/
def Document.regions (d : Document) : Except String (List Region) :=
  groupClauses d.inputs d.formula.clauses

/-- The bounds hold at `x`. -/
def Bounds (x : Nat → ℝ) (bounds : Array (Option ℚ × Option ℚ)) : Prop :=
  ∀ i (h : i < bounds.size), (∀ b ∈ bounds[i].1, (b : ℝ) ≤ x i) ∧ ∀ b ∈ bounds[i].2, x i ≤ b

theorem Bounds.addBound {x y : Nat → ℝ} {bounds : Array (Option ℚ × Option ℚ)}
    (h : Bounds x bounds) {a : Affine} (ha : a.eval x y ≤ 0) : Bounds x (addBound bounds a) := by
  unfold VNNLib.addBound
  split
  · next i upper b hb =>
    have hs := Affine.inputBound?_sound hb ha
    intro k hk
    rw [Array.size_modify] at hk
    obtain ⟨h1, h2⟩ := h k hk
    rw [Array.getElem_modify]
    split
    · next hik =>
      subst hik
      cases upper
      · refine ⟨fun c hc => ?_, h2⟩
        obtain rfl := Option.some.inj hc
        simp only [Bool.false_eq_true, ite_false] at hs
        cases h3 : bounds[i].1 with
        | none => exact hs
        | some d =>
          simp only [Option.elim]
          rw [Rat.cast_max]
          exact max_le hs (h1 d h3)
      · refine ⟨h1, fun c hc => ?_⟩
        obtain rfl := Option.some.inj hc
        simp only [ite_true] at hs
        cases h3 : bounds[i].2 with
        | none => exact hs
        | some d =>
          simp only [Option.elim]
          rw [Rat.cast_min]
          exact le_min hs (h2 d h3)
    · exact ⟨h1, h2⟩
  · exact h

theorem boundsOf_sound {inputs : Nat} {c : List Affine} {x y : Nat → ℝ}
    (h : ∀ a ∈ c, a.eval x y ≤ 0) : Bounds x (boundsOf inputs c) := by
  unfold boundsOf
  have h0 : Bounds x (Array.replicate inputs (none, none)) := fun i hi => by simp
  revert h0
  generalize Array.replicate inputs ((none, none) : Option ℚ × Option ℚ) = A
  intro h0
  induction c generalizing A with
  | nil => exact h0
  | cons a c ih =>
    exact ih (fun a ha => h a (List.mem_cons_of_mem _ ha)) _
      (h0.addBound (h a List.mem_cons_self))

theorem size_boundsOf (inputs : Nat) (c : List Affine) : (boundsOf inputs c).size = inputs := by
  unfold boundsOf
  have h : ∀ (A : Array (Option ℚ × Option ℚ)), (c.foldl addBound A).size = A.size := by
    induction c with
    | nil => exact fun _ => rfl
    | cons a c ih =>
      intro A
      refine (ih _).trans ?_
      unfold addBound
      split <;> simp
  simp [h]

theorem splitClause_sound {inputs : Nat} {c : List Affine} {r : Array (ℚ × ℚ) × List Affine}
    (hr : splitClause inputs c = .ok r) : r.1.size = inputs ∧ ∀ {x y : Nat → ℝ},
      (∀ a ∈ c, a.eval x y ≤ 0) → Region.Holds ⟨r.1, [r.2]⟩ x y := by
  unfold splitClause at hr
  dsimp only at hr
  split at hr
  · cases hr
  · next hnone =>
    cases hr
    refine ⟨by simp [size_boundsOf], fun h => ⟨fun i hi => ?_, _, List.mem_singleton_self _,
      fun a ha => h a (List.mem_of_mem_filter ha)⟩⟩
    dsimp only at hi ⊢
    rw [Array.size_map] at hi
    have hb := boundsOf_sound h i hi
    have hs := Array.findIdx?_eq_none_iff.1 hnone _ (Array.getElem_mem hi)
    simp only [Bool.or_eq_false_iff, Option.isNone_eq_false_iff, Option.isSome_iff_exists] at hs
    obtain ⟨⟨lo, hlo⟩, hi', hhi⟩ := hs
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by simpa using hi),
      Option.getD_some, Array.getElem_map, hlo, hhi]
    exact ⟨hb.1 lo hlo, hb.2 hi' hhi⟩

theorem groupClauses_sound {inputs : Nat} {x y : Nat → ℝ} :
    ∀ {l : List (List Affine)} {rs : List Region}, groupClauses inputs l = .ok rs →
      (∃ c ∈ l, ∀ a ∈ c, a.eval x y ≤ 0) → ∃ r ∈ rs, r.Holds x y
  | [], _, _, h => by simp at h
  | c :: rest, rs, hr, ⟨d, hd, h⟩ => by
      obtain ⟨p, hp, hr⟩ := Except.bind_eq_ok_iff.1 hr
      obtain ⟨rs', hrs, hr⟩ := Except.bind_eq_ok_iff.1 hr
      have hrest : d ∈ rest → ∃ r ∈ rs', r.Holds x y := fun hd =>
        groupClauses_sound hrs ⟨d, hd, h⟩
      have hfirst : d = c → Region.Holds ⟨p.1, [p.2]⟩ x y := fun hd =>
        (splitClause_sound hp).2 (hd ▸ h)
      split at hr
      · cases hr
        rcases List.mem_cons.1 hd with hd | hd
        · exact ⟨_, List.mem_cons_self, hfirst hd⟩
        · obtain ⟨_, h, _⟩ := hrest hd
          cases h
      · next r regions =>
        split at hr
        · next hbox =>
          cases hr
          rcases List.mem_cons.1 hd with hd | hd
          · obtain ⟨h1, t, ht, h2⟩ := hfirst hd
            rw [List.mem_singleton] at ht
            exact ⟨_, List.mem_cons_self, h1, t, by simp [ht], h2⟩
          · obtain ⟨r', hr', h1, t, ht, h2⟩ := hrest hd
            rcases List.mem_cons.1 hr' with rfl | hr'
            · exact ⟨_, List.mem_cons_self, hbox ▸ h1, t, List.mem_cons_of_mem _ ht, h2⟩
            · exact ⟨r', List.mem_cons_of_mem _ hr', h1, t, ht, h2⟩
        · cases hr
          rcases List.mem_cons.1 hd with hd | hd
          · exact ⟨_, List.mem_cons_self, hfirst hd⟩
          · obtain ⟨r', hr', h1⟩ := hrest hd
            exact ⟨r', List.mem_cons_of_mem _ hr', h1⟩

theorem groupClauses_size {inputs : Nat} : ∀ {l : List (List Affine)} {rs : List Region},
    groupClauses inputs l = .ok rs → ∀ r ∈ rs, r.box.size = inputs
  | [], _, hr, r, h => by cases hr; cases h
  | c :: rest, rs, hr, r', hr' => by
      obtain ⟨p, hp, hr⟩ := Except.bind_eq_ok_iff.1 hr
      obtain ⟨rs', hrs, hr⟩ := Except.bind_eq_ok_iff.1 hr
      have hp := (splitClause_sound hp).1
      have hrest := groupClauses_size hrs
      split at hr
      · cases hr
        rw [List.mem_singleton.1 hr']
        exact hp
      · split at hr <;> cases hr <;> rcases List.mem_cons.1 hr' with rfl | hr'
        · exact hp
        · exact hrest _ (List.mem_cons_of_mem _ hr')
        · exact hp
        · exact hrest _ hr'

/-- **The regions hold every unsafe pair.** -/
theorem Document.regions_sound {d : Document} {rs : List Region} (h : d.regions = .ok rs)
    {x y : Nat → ℝ} (hxy : d.Holds x y) : ∃ r ∈ rs, r.Holds x y :=
  groupClauses_sound h (Formula.holds_iff_clauses.1 hxy)

/-- The box of a region has a bound for each input. -/
theorem Document.size_box {d : Document} {rs : List Region} (h : d.regions = .ok rs) {r : Region}
    (hr : r ∈ rs) : r.box.size = d.inputs :=
  groupClauses_size h r hr

/-! ## Reading -/

/-- A symbolic expression. -/
inductive SExpr where
  /-- A symbol or a number. -/
  | atom (s : String)
  /-- A list. -/
  | list (l : List SExpr)
  deriving Repr, Inhabited

namespace SExpr

/-- The parentheses and the atoms of a text. A semicolon starts a comment up to the line's end. -/
def tokens (s : String) : Array String := Id.run do
  let mut out := #[]
  let mut atom := ""
  let mut comment := false
  for c in s.toList do
    if comment then
      comment := c != '\n'
    else if c == '(' || c == ')' || c == ';' || c.isWhitespace then
      unless atom.isEmpty do
        out := out.push atom
        atom := ""
      if c == ';' then comment := true
      if c == '(' || c == ')' then out := out.push c.toString
    else atom := atom.push c
  unless atom.isEmpty do out := out.push atom
  return out

/-- The expressions of a text, `open_` being those of each list not yet closed, the innermost list
first and each in reverse. -/
def ofTokens : List String → (open_ : List (List SExpr)) → Except String (List SExpr)
  | [], [done] => .ok done.reverse
  | [], _ => .error "VNN-LIB: a list is not closed"
  | "(" :: rest, open_ => ofTokens rest ([] :: open_)
  | ")" :: rest, l :: outer :: open_ => ofTokens rest ((.list l.reverse :: outer) :: open_)
  | ")" :: _, _ => .error "VNN-LIB: a parenthesis closes no list"
  | a :: rest, l :: open_ => ofTokens rest ((.atom a :: l) :: open_)
  | _ :: _, [] => .error "VNN-LIB: no list is open"

/-- The expressions of a text. -/
def parse (s : String) : Except String (List SExpr) := ofTokens (tokens s).toList [[]]

end SExpr

/-- The variable `X_i` or `Y_i`. -/
def Variable.ofString? (s : String) : Option Variable := do
  let i ← (s.drop 2).toNat?
  if s = s!"X_{i}" then some (.input i) else if s = s!"Y_{i}" then some (.output i) else none

/-- Whether the document has declared the variable `v`. -/
def Document.declares (d : Document) : Variable → Bool
  | .input i => i < d.inputs
  | .output i => i < d.outputs

open Certificate.DecimalJson in
/-- The exact rational of a decimal number. -/
def rational? (s : String) : Option ℚ :=
  match parse s with
  | .ok (.num d) => Decimal.toRat? d
  | _ => none

mutual

/-- The affine expression of an arithmetic one: a number, a variable `d` has declared, a sum, a
difference, a negation or a product with a number. -/
def Affine.ofSExpr (d : Document) : SExpr → Except String Affine
  | .atom s => match Variable.ofString? s, rational? s with
      | some v, _ =>
          if d.declares v then .ok ⟨[(v, 1)], 0⟩ else .error s!"VNN-LIB: {s} is not declared"
      | none, some q => .ok ⟨[], q⟩
      | none, none => .error s!"VNN-LIB: {s} is neither a variable nor a number"
  | .list (.atom op :: args) => do
      match op, ← Affine.ofSExprs d args with
      | "+", args => .ok (args.foldr Affine.add {})
      | "-", [a] => .ok (a.scale (-1))
      | "-", a :: args => .ok (a.sub (args.foldr Affine.add {}))
      | "*", [a, b] =>
          if a.terms.isEmpty then .ok (b.scale a.constant)
          else if b.terms.isEmpty then .ok (a.scale b.constant)
          else .error "VNN-LIB: a product of two variables"
      | _, _ => .error s!"VNN-LIB: the arithmetic operator {op} on {args.length} arguments"
  | .list _ => .error "VNN-LIB: an arithmetic expression without an operator"

/-- The affine expressions of a list. -/
def Affine.ofSExprs (d : Document) : List SExpr → Except String (List Affine)
  | [] => .ok []
  | e :: rest => return (← Affine.ofSExpr d e) :: (← Affine.ofSExprs d rest)

end

mutual

/-- The formula of an assertion over the variables `d` has declared. An `and` or an `or` of nothing
is refused: a property without a case would hold of every network. -/
def Formula.ofSExpr (d : Document) : SExpr → Except String Formula
  | .list [.atom "and"] | .list [.atom "or"] => .error "VNN-LIB: an `and` or `or` of no formula"
  | .list (.atom "and" :: args) => return (← Formula.ofSExprs d args).foldr .and .true
  | .list (.atom "or" :: args) => return (← Formula.ofSExprs d args).foldr .or .false
  | .list [.atom op, a, b] => do
      let a ← Affine.ofSExpr d a
      let b ← Affine.ofSExpr d b
      match op with
      | "<=" => .ok (.nonpos (a.sub b))
      | ">=" => .ok (.nonpos (b.sub a))
      | "=" => .ok (.and (.nonpos (a.sub b)) (.nonpos (b.sub a)))
      | _ => .error s!"VNN-LIB: the relation {op}"
  | .atom "true" => .ok .true
  | .atom "false" => .ok .false
  | e => .error s!"VNN-LIB: not a formula: {(repr e).pretty.take 200}"

/-- The formulas of a list. -/
def Formula.ofSExprs (d : Document) : List SExpr → Except String (List Formula)
  | [] => .ok []
  | e :: rest => return (← Formula.ofSExpr d e) :: (← Formula.ofSExprs d rest)

end

/-- The document with a command read, and the formula of an assertion: a declaration of a real `X_i`
or `Y_i`, in order from zero, or an assertion over the variables declared before it. -/
def Document.command (d : Document) : SExpr → Except String (Document × Option Formula)
  | .list [.atom "declare-const", .atom v, .atom "Real"]
  | .list [.atom "declare-fun", .atom v, .list [], .atom "Real"] =>
      match Variable.ofString? v with
      | some (.input i) =>
          if i = d.inputs then .ok ({ d with inputs := i + 1 }, none)
          else .error s!"VNN-LIB: {v} is declared out of order"
      | some (.output i) =>
          if i = d.outputs then .ok ({ d with outputs := i + 1 }, none)
          else .error s!"VNN-LIB: {v} is declared out of order"
      | none => .error s!"VNN-LIB: the variable {v} is neither X_i nor Y_i"
  | .list [.atom "assert", f] => return (d, some (← Formula.ofSExpr d f))
  | e => .error s!"VNN-LIB: unknown command {(repr e).pretty.take 200}"

/-- The content of a VNN-LIB text. -/
def Document.parse (s : String) : Except String Document := do
  let (d, formulas) ← (← SExpr.parse s).foldlM (fun (d, formulas) e => do
    let (d, f) ← d.command e
    return (d, f.elim formulas (· :: formulas))) ((⟨0, 0, .true⟩, []) : Document × List Formula)
  return { d with formula := formulas.foldl (fun g f => .and f g) .true }

end TorchLean.VNNLib
