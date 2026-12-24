/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.BoundOps.Rational
public import TorchLean.Verify.Certificate.Branch.Arithmetic

/-!
# Compiling an operator graph to a bound system

`compileNodes` turns a graph over a region of its first input into a system: every entry of every
node gets a code, an unknown or a constant (`Builder`). The entries of the first input are unknowns
with the region as their box, and the other inputs and the constants of the graph are rational
constants, read exactly. An operator node compiles the expressions of its entries (`symbolic?`),
each with a constant for its rounding error (`roundingError`). In the reals, an operator without a
symbolic form takes the box of the exact interval rule `Op.ibp?` on the boxes of its operands, as an
unknown without an equation, or as a constant where its operands are constants. A node with neither,
and every node that needs it, holds the error that names the operator.

Before a node compiles, two sweeps each tighten the boxes of the unknowns that its ReLUs, maxima,
reciprocals and square roots read (`Expr.hinges`), since those boxes shape its rows.

`compileNodes_sound` proves that every successful run of the graph on an input of the region, in any
arithmetic with a `Semantics`, gives the codes values that solve the system.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open TorchLean.Tensor
open TorchLean.CROWN TorchLean.CROWN.Op TorchLean.CROWN.Graph
open scoped TorchLean.RationalAlgebraic

/-! ## Flat tensors -/

section Flat

variable {α : Type} [Storage α]

/-- Entry `i` of the flat tensor of `x`. -/
theorem getScalar_flatOfSome {s : Shape} (x : Tensor α s) (i : Fin s.size) :
    (flatOfSome ⟨s, x⟩).tensor.getScalar i = x.getFlat i := by
  have h := getScalar_reshape_linearize x (Shape.Coord.unlinearize i)
  rw [Shape.Coord.linearize_unlinearize] at h
  exact h.trans (Tensor.getFlat_eq_get x i).symm

/-- A flat tensor as one of any shape of its size. -/
theorem exists_eq_flatOfSome {s : Shape} (v : FlatTensor α) (h : v.shape = s.size) :
    ∃ x : Tensor α s, v = flatOfSome ⟨s, x⟩ ∧
      ∀ i : Fin s.size, x.getFlat i = v.tensor.getScalar (i.cast h.symm) := by
  obtain ⟨n, v⟩ := v
  dsimp only at h
  subst h
  let x : Tensor α s := Tensor.ofFlatFn fun i => v.getScalar i
  have hx : ∀ i, x.getFlat i = v.getScalar i := fun i => Tensor.getFlat_ofFlatFn _ i
  refine ⟨x, congrArg (SomeTensorOf.mk _) (Tensor.ext_vector fun i => ?_), hx⟩
  exact (hx i).symm.trans (getScalar_flatOfSome x i).symm

/-- Entry `i` of the flat tensor of `x`, zero past its end. -/
theorem getAtOrZero_flatOfSome [Zero α] {s : Shape} (x : Tensor α s) {i : Nat} (hi : i < s.size) :
    getAtOrZero (flatOfSome ⟨s, x⟩).tensor [i] = x.getFlat ⟨i, hi⟩ :=
  (getAtOrZero_eq_getScalar _ (⟨i, hi⟩ : Fin s.size)).trans (getScalar_flatOfSome x ⟨i, hi⟩)

end Flat

section Semantics

variable {α : Type} [Storage α] [Context α] {rounding : Option Rounding} {scale : Nat}

/-- The tensor `t` holds known codes of the entries of the value `w`, all finite. -/
def Holds (S : Semantics α rounding scale) (B : Builder) (V : Nat → ℝ) (t : SomeTensor Nat)
    (w : ErasedValue α) : Prop :=
  ∃ x : Tensor α t.shape, flatOf w = some (flatOfSome ⟨t.shape, x⟩) ∧
    ∀ i, B.Known (t.tensor.getFlat i) ∧ S.Finite (x.getFlat i) ∧
      S.value (x.getFlat i) = V (t.tensor.getFlat i)

variable {S : Semantics α rounding scale}

theorem Holds.extend {B B' : Builder} {V V' : Nat → ℝ} {t : SomeTensor Nat} {w : ErasedValue α}
    (h : Holds S B V t w) (hB : B.Extends V B' V') : Holds S B' V' t w := by
  obtain ⟨x, hx, h⟩ := h
  exact ⟨x, hx, fun i => ⟨hB.known _ (h i).1, (h i).2.1,
    (h i).2.2.trans (hB.value _ (h i).1).symm⟩⟩

theorem Holds.represents {B : Builder} {V : Nat → ℝ} (hV : B.Valid V) (hscale : B.scale = scale)
    {t : SomeTensor Nat} {w : ErasedValue α} (h : Holds S B V t w) :
    Represents (S.Rel B.intBox V) t w := by
  obtain ⟨x, hx, h⟩ := h
  refine ⟨x, hx, fun c => ?_⟩
  have h1 := h (Shape.Coord.linearize c)
  rw [Tensor.map_apply]
  exact S.code (hscale ▸ hV.inBoxes) h1.2.1 h1.2.2

/-! ## The entries of a node -/

/-- The entries of a node's output, each compiled to a code when its turn comes. -/
structure Entries where
  /-- The shape of the output. -/
  shape : Shape
  /-- The code of an entry, by its flat index. -/
  code : Nat → Builder → Except String (Builder × Nat)
  /-- The codes whose boxes shape the rows of the entries. -/
  hinges : List Nat := []

/-- The entries are those of the value `w`, all finite, in every builder that extends `B`. -/
def Entries.Sound (S : Semantics α rounding scale) (E : Entries) (B : Builder) (V : Nat → ℝ)
    (w : ErasedValue α) : Prop :=
  ∃ x : Tensor α E.shape, flatOf w = some (flatOfSome ⟨E.shape, x⟩) ∧
    ∀ i B' V', B.Extends V B' V' → B'.Valid V' → ∀ r, E.code i.val B' = .ok r →
      S.Finite (x.getFlat i) ∧ B'.Compiles V' r (S.value (x.getFlat i))

theorem Entries.Sound.extend {E : Entries} {B B' : Builder} {V V' : Nat → ℝ} {w : ErasedValue α}
    (h : E.Sound S B V w) (hB : B.Extends V B' V') : E.Sound S B' V' w := by
  obtain ⟨x, hx, h⟩ := h
  exact ⟨x, hx, fun i _ _ hB' => h i _ _ (hB.trans hB')⟩

/-- The codes of `n` further entries, appended to `codes`. -/
def codesFrom (code : Nat → Builder → Except String (Builder × Nat)) :
    Nat → Builder → Array Nat → Except String (Builder × Array Nat)
  | 0, B, codes => .ok (B, codes)
  | n + 1, B, codes => do
      let (B, a) ← code codes.size B
      codesFrom code n B (codes.push a)

theorem codesFrom_sound {code : Nat → Builder → Except String (Builder × Nat)} {B₀ : Builder}
    {V₀ : Nat → ℝ} {N : Nat} {P : Fin N → Prop} {v : Fin N → ℝ}
    (hc : ∀ (i : Fin N) B V, B₀.Extends V₀ B V → B.Valid V → ∀ r, code i.val B = .ok r →
      P i ∧ B.Compiles V r (v i)) :
    ∀ {n : Nat} {B : Builder} {V : Nat → ℝ} {codes : Array Nat} {r : Builder × Array Nat},
      codes.size + n = N → B₀.Extends V₀ B V → B.Valid V →
      (∀ (i : Fin N) (h : i.val < codes.size), B.Known codes[i.val] ∧ P i ∧ V codes[i.val] = v i) →
      codesFrom code n B codes = .ok r →
      ∃ V', r.1.Valid V' ∧ B₀.Extends V₀ r.1 V' ∧ r.2.size = N ∧
        ∀ (i : Fin N) (h : i.val < r.2.size), r.1.Known r.2[i.val] ∧ P i ∧ V' r.2[i.val] = v i
  | 0, B, V, codes, r, hn, hB, hV, h, hr => by
      cases hr
      exact ⟨V, hV, hB, by simpa using hn, h⟩
  | n + 1, B, V, codes, r, hn, hB, hV, h, hr => by
      obtain ⟨p, hp, hr⟩ := Except.bind_eq_ok_iff.1 hr
      obtain ⟨h0, V', h1, h2, h3, h4⟩ := hc ⟨codes.size, by omega⟩ B V hB hV p hp
      refine codesFrom_sound hc (by simp; omega) (hB.trans h2) h1 (fun i hi => ?_) hr
      rw [Array.size_push] at hi
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | hi
      · simp only [Array.getElem_push_lt hi]
        obtain ⟨h5, h6, h7⟩ := h i hi
        exact ⟨h2.known _ h5, h6, (h2.value _ h5).trans h7⟩
      · obtain ⟨i, hiN⟩ := i
        dsimp only at hi
        subst hi
        simp only [Array.getElem_push_eq]
        exact ⟨h3, h0, h4⟩

/-- The codes of the entries. -/
def Entries.compile (E : Entries) (B : Builder) : Except String (Builder × SomeTensor Nat) := do
  let (B, codes) ← codesFrom E.code E.shape.size B (.mkEmpty E.shape.size)
  if h : codes.size = E.shape.size then .ok (B, ⟨E.shape, .ofArray codes h⟩)
  else .error "a node without all its entries"

theorem Entries.Sound.compile {E : Entries} {B : Builder} {V : Nat → ℝ} {w : ErasedValue α}
    (h : E.Sound S B V w) (hV : B.Valid V) {r : Builder × SomeTensor Nat}
    (hr : E.compile B = .ok r) :
    ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ Holds S r.1 V' r.2 w := by
  obtain ⟨x, hx, hE⟩ := h
  obtain ⟨p, hp, hr⟩ := Except.bind_eq_ok_iff.1 hr
  obtain ⟨V', h1, h2, h3, h4⟩ := codesFrom_sound hE (by simp) (.refl B V) hV (by simp) hp
  dsimp only at hr
  split at hr
  · cases hr
    refine ⟨V', h1, h2, x, hx, fun i => ?_⟩
    rw [Tensor.getFlat_ofArray]
    obtain ⟨h5, h6, h7⟩ := h4 i (h3.symm ▸ i.isLt)
    exact ⟨h5, h6, h7.symm⟩
  · next hn => exact absurd h3 hn

/-! ## Inputs and constants -/

/-- A graph whose inputs after the first, and whose constants, are rational. -/
structure ExactModel where
  /-- The graph. -/
  graph : IR.Graph
  /-- Its constants. -/
  payload : IR.Payload ℚ
  /-- Its inputs after the first. -/
  parameters : List (ErasedValue ℚ) := []

/-- The first input as unknowns with the boxes `region`. -/
def inputEntries (region : Array (ℚ × ℚ)) (p : Port) : Except String Entries :=
  if p.kind.isScalar ∧ region.size = p.shape.size then
    .ok ⟨p.shape, fun i B =>
      .ok (B.pushBox (region.getD i (0, 0)).1 (region.getD i (0, 0)).2), []⟩
  else .error s!"an input of {region.size} bounds at the port {repr p}"

/-- A rational value read at the port `p`, as constants. -/
def constantEntries (v : ErasedValue ℚ) (p : Port) : Except String Entries :=
  match flatOf v with
  | some c =>
      if p.kind.isScalar ∧ c.shape = p.shape.size then
        .ok ⟨p.shape, fun i B => .ok (B.pushConstant (getAtOrZero c.tensor [i])
          (getAtOrZero c.tensor [i])), []⟩
      else .error s!"a constant of {c.shape} entries at the port {repr p}"
  | none => .error s!"a constant without scalars at the port {repr p}"

/-- The point `x` is finite and lies in the box `region`. -/
def InRegion (S : Semantics α rounding scale) (region : Array (ℚ × ℚ)) {s : Shape}
    (x : Tensor α s) : Prop :=
  region.size = s.size ∧ ∀ i : Fin s.size, S.Finite (x.getFlat i) ∧
    ((region.getD i (0, 0)).1 : ℝ) ≤ S.value (x.getFlat i) ∧
      S.value (x.getFlat i) ≤ (region.getD i (0, 0)).2

/-- The value `w` has the rational entries of `v`, where those are scalars. -/
def Matches (S : Semantics α rounding scale) (w : ErasedValue α) (v : ErasedValue ℚ) : Prop :=
  ∀ c, flatOf v = some c → ∃ y : Tensor α [c.shape], flatOf w = some ⟨c.shape, y⟩ ∧
    ∀ i, S.Finite (y.getScalar i) ∧ S.value (y.getScalar i) = (c.tensor.getScalar i : ℚ)

omit [Context α] in
/-- A value read at a scalar port has the flat tensor of its entries. -/
theorem flatOf_read_isScalar {p : Port} (hp : p.kind.isScalar = true) {w : ErasedValue α}
    {y : p.Carrier α} (hy : p.read w = .ok y) : flatOf ⟨p, y⟩ = flatOf w :=
  (flatOf_of_read (by
    obtain ⟨⟨r⟩ | _ | _ | _, _⟩ := p <;>
      first | (cases r <;> simp) | exact absurd hp Bool.false_ne_true) hy).symm

theorem inputEntries_sound {region : Array (ℚ × ℚ)} {p : Port} {E : Entries}
    (hE : inputEntries region p = .ok E) {s : Shape} {x : Tensor α s} (hx : InRegion S region x)
    {y : p.Carrier α} (hy : p.read (⟨.value s, x⟩ : ErasedValue α) = .ok y) (B : Builder)
    (V : Nat → ℝ) : E.Sound S B V ⟨p, y⟩ := by
  unfold inputEntries at hE
  split at hE
  · next hp =>
    cases hE
    obtain ⟨z, hz, hxz⟩ := exists_eq_flatOfSome (s := p.shape) (flatOfSome ⟨s, x⟩)
      (hx.1.symm.trans hp.2)
    refine ⟨z, ((flatOf_read_isScalar hp.1 hy).trans (flatOf_value x)).trans (congrArg some hz),
      fun i B' V' _ hV r hr => ?_⟩
    cases hr
    have hi : i.val < s.size := by rw [← hx.1, hp.2]; exact i.isLt
    rw [hxz, show (flatOfSome ⟨s, x⟩).tensor.getScalar (i.cast (hx.1.symm.trans hp.2).symm) =
      x.getFlat ⟨i, hi⟩ from getScalar_flatOfSome x ⟨i, hi⟩]
    obtain ⟨h1, h2, h3⟩ := hx.2 ⟨i, hi⟩
    exact ⟨h1, Builder.compiles_pushBox hV h2 h3⟩
  · cases hE

theorem constantEntries_sound {v : ErasedValue ℚ} {p : Port} {E : Entries}
    (hE : constantEntries v p = .ok E) {w : ErasedValue α} (hw : Matches S w v) {y : p.Carrier α}
    (hy : p.read w = .ok y) (B : Builder) (V : Nat → ℝ) : E.Sound S B V ⟨p, y⟩ := by
  unfold constantEntries at hE
  split at hE
  · next c hc =>
    split at hE
    · next hp =>
      cases hE
      obtain ⟨z, hz, h⟩ := hw c hc
      obtain ⟨x, hx, hxz⟩ := exists_eq_flatOfSome (s := p.shape) ⟨c.shape, z⟩ hp.2
      refine ⟨x, ((flatOf_read_isScalar hp.1 hy).trans hz).trans (congrArg some hx),
        fun i B' V' _ hV r hr => ?_⟩
      cases hr
      obtain ⟨h1, h2⟩ := h (i.cast hp.2.symm)
      rw [hxz]
      refine ⟨h1, ?_⟩
      have h3 : getAtOrZero c.tensor [i.val] = c.tensor.getScalar (i.cast hp.2.symm) :=
        getAtOrZero_eq_getScalar c.tensor (i.cast hp.2.symm)
      rw [h3]
      exact Builder.compiles_pushConstant hV h2.ge h2.le
    · cases hE
  · cases hE

/-! ## Operators -/

/-- The codes of the first output of each node, or why it has none. -/
abbrev Table := Array (Except String (SomeTensor Nat))

/-- The codes that a reference reads. -/
def Table.read (T : Table) (r : IR.Ref) : Except String (SomeTensor Nat) :=
  if r.out = 0 then T.getD r.node (.error s!"no node {r.node}")
  else .error s!"output {r.out} of node {r.node} holds no scalars"

/-- The table holds the codes of the first outputs of a run. -/
def Table.Sound (S : Semantics α rounding scale) (T : Table) (B : Builder) (V : Nat → ℝ)
    (values : Array (List (ErasedValue α))) : Prop :=
  ∀ (k : Nat) (h : k < T.size) (t : SomeTensor Nat), T[k] = .ok t →
    ∀ w, values[k]? >>= (·[0]?) = some w → Holds S B V t w

theorem Table.Sound.read {T : Table} {B : Builder} {V : Nat → ℝ}
    {values : Array (List (ErasedValue α))} (h : T.Sound S B V values) {r : IR.Ref}
    {t : SomeTensor Nat} (ht : T.read r = .ok t) {w : ErasedValue α}
    (hw : r.read values = .ok w) : Holds S B V t w := by
  unfold Table.read at ht
  split at ht
  · next h0 =>
    rw [Array.getD_eq_getD_getElem?] at ht
    by_cases hk : r.node < T.size
    · rw [Array.getElem?_eq_getElem hk, Option.getD_some] at ht
      refine h _ hk t ht w ?_
      unfold IR.Ref.read at hw
      rw [h0] at hw
      split at hw
      · next v hv => cases hw; exact hv
      · cases hw
    · rw [Array.getElem?_eq_none (not_lt.1 hk)] at ht
      cases ht
  · cases ht

/-- The box of a tensor of codes. -/
def boxOf (B : Builder) (t : SomeTensor Nat) : FlatBox ℚ :=
  ⟨t.shape.size, { lo := Tensor.ofFn fun i => (B.box (t.tensor.getFlat i)).1
                   hi := Tensor.ofFn fun i => (B.box (t.tensor.getFlat i)).2 }⟩

theorem boxOf_encloses {B : Builder} {V : Nat → ℝ} (hV : B.Valid V) {t : SomeTensor Nat}
    {w : ErasedValue ℝ} (h : Holds (realSemantics rounding scale) B V t w) {v : FlatTensor ℝ}
    (hv : flatOf w = some v) : Directed.Encloses (boxOf B t) v := by
  obtain ⟨x, hx, h⟩ := h
  obtain rfl := Option.some.inj (hv.symm.trans hx)
  refine ⟨rfl, fun (i : Fin t.shape.size) => ?_⟩
  have hget : ∀ f : Fin t.shape.size → ℚ, getAtOrZero (Tensor.ofFn f) [i.val] = f i := fun f => by
    rw [getAtOrZero_eq_getScalar _ i, Tensor.getScalar_eq_apply, Tensor.ofFn_apply]
  have hbox := hV.box_mem (h i).1
  have hentry : getAtOrZero (flatOfSome ⟨t.shape, x⟩).tensor [i.val] = V (t.tensor.getFlat i) :=
    (getAtOrZero_flatOfSome _ i.isLt).trans (h i).2.2
  dsimp only [boxOf]
  rw [hentry, hget, hget]
  exact hbox

/-- The boxes of the codes that references read, at the positions of their nodes. -/
def boxesOf (B : Builder) (T : Table) (refs : List IR.Ref) : Array (Option (FlatBox ℚ)) :=
  refs.foldl (fun boxes r => match T.read r with
    | .ok t => boxes.setIfInBounds r.node (some (boxOf B t))
    | .error _ => boxes) (Array.replicate T.size none)

theorem boxesOf_eq {B : Builder} {T : Table} {refs : List IR.Ref} {k : Nat} {b : FlatBox ℚ}
    (h : ((boxesOf B T refs)[k]?).join = some b) : ∃ t, T.read ⟨k, 0⟩ = .ok t ∧ b = boxOf B t := by
  unfold boxesOf at h
  generalize hA : Array.replicate T.size (none : Option (FlatBox ℚ)) = A at h
  have h0 : ∀ b, (A[k]?).join = some b → ∃ t, T.read ⟨k, 0⟩ = .ok t ∧ b = boxOf B t := by
    subst hA
    intro b hb
    rw [Array.getElem?_replicate] at hb
    split at hb <;> cases hb
  clear hA
  induction refs generalizing A with
  | nil => exact h0 b h
  | cons r refs ih =>
    refine ih _ h fun b hb => ?_
    dsimp only at hb
    split at hb
    · next t ht =>
      rw [Array.getElem?_setIfInBounds] at hb
      split at hb
      · next hk =>
        split at hb
        · cases hb
          have hr : r.out = 0 := by
            by_contra hne
            simp [Table.read, hne] at ht
          exact ⟨t, by rw [← hk, ← hr]; exact ht, rfl⟩
        · cases hb
      · exact h0 b hb
    · exact h0 b hb

/-- The codes inside the ReLUs, maxima, reciprocals and square roots of an expression, up to signs,
before those of `codes`. `inside` says that the expression is inside one. -/
def Expr.hinges (inside : Bool) : Expr → (codes : List Nat) → List Nat
  | .zero, codes | .const _, codes => codes
  | .code a, codes => if inside then a :: codes else codes
  | .neg e, codes => e.hinges inside codes
  | .relu e, codes | .inv e, codes | .sqrt e, codes => e.hinges true codes
  | .max e f, codes => e.hinges true (f.hinges true codes)
  | .add e f, codes | .mul e f, codes => e.hinges false (f.hinges false codes)

/-- The entries that are the expressions `e`, up to the rounding. -/
def symbolicEntries (rounding : Option Rounding) (B : Builder) (e : SomeTensor Expr) :
    Except String Entries :=
  if (List.finRange e.shape.size).all fun i => decide ((e.tensor.getFlat i).Codes B.Known) then
    .ok ⟨e.shape, fun i B =>
      if h : i < e.shape.size then
        let entry := e.tensor.getFlat ⟨i, h⟩
        match roundingError rounding B.intBox entry with
        | some δ => B.compileNear entry δ
        | none => .error s!"entry {i} has no rounding bound: it can overflow, divide by zero or \
            take the square root of a negative number"
      else .error "no entry",
      (List.finRange e.shape.size).foldr (fun i => (e.tensor.getFlat i).hinges false) []⟩
  else .error "an expression of unknown codes"

/-- The entries that lie in the box of the interval rule, constants where the operands are. -/
def intervalEntries (M : ExactModel) (B : Builder) (T : Table) (o : IR.Operator)
    (refs : List IR.Ref) : Option Entries := do
  let b ← ibp? M.graph M.payload (boxesOf B T refs) o refs
  let p ← o.2.1[0]?
  let constant := refs.all fun r => match T.read r with
    | .ok t => t.tensor.toArray.all (· % 2 == 1)
    | .error _ => false
  if p.kind.isScalar ∧ b.dim = p.shape.size then
    some ⟨p.shape, fun i B =>
      let lo := getAtOrZero b.box.lo [i]
      let hi := getAtOrZero b.box.hi [i]
      .ok (if constant then B.pushConstant lo hi else B.pushBox lo hi), []⟩
  else none

/-- The entries of an operator node: its symbolic form, or the box of the interval rule in the
reals. -/
def operatorEntries (rounding : Option Rounding) (M : ExactModel) (B : Builder) (T : Table)
    (id : Nat) (o : IR.Operator) (refs : List IR.Ref) : Except String Entries :=
  match (refs.mapM T.read).toOption.bind (symbolic? o) with
  | some e => symbolicEntries rounding B e
  | none => match rounding with
      | none => match intervalEntries M B T o refs with
          | some E => .ok E
          | none => do
              let _ ← refs.mapM T.read
              .error s!"node {id}: the operator {o.2.2.tag} has no symbolic form and no interval \
                bound on these operands"
      | some _ => do
          let _ ← refs.mapM T.read
          .error s!"node {id}: the operator {o.2.2.tag} has no rounding bound"

variable {M : ExactModel} {Pr : IR.Payload α} {B : Builder} {V : Nat → ℝ} {T : Table}
  {id : Nat} {o : IR.Operator} {refs : Array IR.Ref} {E : Entries}

/-- The entries of a node's symbolic form are sound where its outputs are related to the expressions
at every extension. -/
theorem symbolicEntries_sound {e : SomeTensor Expr} (hE : symbolicEntries rounding B e = .ok E)
    {outs : List (ErasedValue α)} (hV : B.Valid V)
    (h : ∀ B' V', B.Extends V B' V' → B'.Valid V' → Outputs (S.Rel B'.intBox V') e outs) :
    ∃ w, outs[0]? = some w ∧ E.Sound S B V w := by
  unfold symbolicEntries at hE
  split at hE
  · next hk =>
    cases hE
    have hk' : ∀ i, (e.tensor.getFlat i).Codes B.Known := fun i =>
      of_decide_eq_true (List.all_eq_true.1 hk i (List.mem_finRange i))
    obtain ⟨y, rfl, -⟩ := h B V (.refl B V) hV
    refine ⟨_, rfl, y, flatOf_value _, fun i B' V' hB hV' r hr => ?_⟩
    obtain ⟨y', hy', hR⟩ := h B' V' hB hV'
    obtain rfl : y = y' := by
      have h1 := (List.cons.inj hy').1
      exact eq_of_heq (Sigma.mk.inj h1).2
    dsimp only at i hr
    rw [dite_eq_left i.isLt] at hr
    split at hr
    · next δ hδ =>
      have h2 := hR (Shape.Coord.unlinearize i)
      have h3 : y (Shape.Coord.unlinearize i) = y.getFlat i := (Tensor.getFlat_eq_get y i).symm
      have h4 : e.tensor (Shape.Coord.unlinearize i) = e.tensor.getFlat i :=
        (Tensor.getFlat_eq_get e.tensor i).symm
      rw [h3, h4] at h2
      obtain ⟨h5, h6⟩ := S.near h2 hδ
      exact ⟨h5, Builder.compileNear_sound hV' (hB.codes (hk' i)).1 h6 hr⟩
    · cases hr
  · cases hE

section Interval

variable {Pr : IR.Payload ℝ} {earlier : Array (List (ErasedValue ℝ))}
  {inputs outs : List (ErasedValue ℝ)}

theorem intervalEntries_sound (hV : B.Valid V)
    (hT : T.Sound (realSemantics rounding scale) B V earlier)
    (hc : Directed.ReadsRealConsts M.graph M.payload earlier refs.toList)
    (hE : intervalEntries M B T o refs.toList = some E)
    (h : (IR.Node.op o refs).eval Pr inputs earlier id = .ok outs) :
    ∃ w, outs[0]? = some w ∧ E.Sound (realSemantics rounding scale) B V w := by
  obtain ⟨b, hb, hE⟩ := Option.bind_eq_some_iff.1 hE
  obtain ⟨p, hp, hE⟩ := Option.bind_eq_some_iff.1 hE
  dsimp only at hE
  split at hE
  · next hs =>
    cases hE
    obtain ⟨w, hw, hwp⟩ : ∃ w, outs[0]? = some w ∧ w.1 = p := by
      have := congrArg (·[0]?) (IR.Node.eval_ports h)
      simp only [List.getElem?_map, IR.Node.outs] at this
      exact Option.map_eq_some_iff.1 (this.trans hp)
    refine ⟨w, hw, ?_⟩
    obtain ⟨v, hv⟩ : ∃ v, flatOf w = some v := by
      obtain ⟨⟨k, s⟩, x⟩ := w
      subst hwp
      have := hs.1
      cases k with
      | scalar r => cases r <;> exact ⟨_, rfl⟩
      | _ => exact absurd this Bool.false_ne_true
    have henc := CROWN.Op.ibp?_encloses (boxesOf B T refs.toList) inputs earlier id o refs b outs
      hc (fun r _ Br w' v' hbr hr hv' => by
        unfold box? at hbr
        split at hbr
        · next h0 =>
          obtain ⟨t, ht, rfl⟩ := boxesOf_eq hbr
          exact boxOf_encloses hV (hT.read (r := r) (by rw [← ht, ← h0]) hr) hv'
        · cases hbr) hb h v (by rw [hw]; exact hv)
    obtain ⟨x, rfl, -⟩ := exists_eq_flatOfSome (s := p.shape) v (henc.1.symm.trans hs.2)
    refine ⟨x, hv, fun i B' V' _ hV' r hr => ⟨trivial, ?_⟩⟩
    obtain ⟨h1, h2⟩ := henc.2 i
    dsimp only at h1 h2
    rw [show getAtOrZero (flatOfSome ⟨p.shape, x⟩).tensor [i.val] = x.getFlat i from
      getAtOrZero_flatOfSome x i.isLt] at h1 h2
    cases hr
    split
    · exact Builder.compiles_pushConstant hV' h1 h2
    · exact Builder.compiles_pushBox hV' h1 h2
  · cases hE

end Interval

/-- What the interval rule must give for a run: the entries of each node that it covers. Only a run
without rounding needs it. -/
def IntervalSound [Op.Capabilities α] (S : Semantics α rounding scale) (M : ExactModel)
    (Pr : IR.Payload α) (inputs : List (ErasedValue α)) (values : Array (List (ErasedValue α))) :
    Prop :=
  rounding = none → ∀ {B V T id o refs E outs} {earlier : Array (List (ErasedValue α))},
    B.Valid V → T.Sound S B V earlier → earlier.size = id →
    (∀ k < id, earlier[k]? = values[k]?) → intervalEntries M B T o refs.toList = some E →
    (IR.Node.op o refs).eval Pr inputs earlier id = .ok outs →
    ∃ w, outs[0]? = some w ∧ E.Sound S B V w

theorem operatorEntries_sound [Op.Capabilities α] {inputs outs : List (ErasedValue α)}
    {values earlier : Array (List (ErasedValue α))} (hI : IntervalSound S M Pr inputs values)
    (hV : B.Valid V) (hscale : B.scale = scale) (hT : T.Sound S B V earlier)
    (hsize : earlier.size = id) (hagree : ∀ k < id, earlier[k]? = values[k]?)
    (hE : operatorEntries rounding M B T id o refs.toList = .ok E)
    (h : (IR.Node.op o refs).eval Pr inputs earlier id = .ok outs) :
    ∃ w, outs[0]? = some w ∧ E.Sound S B V w := by
  unfold operatorEntries at hE
  split at hE
  · next e he =>
    obtain ⟨ts, hts, he⟩ := Option.bind_eq_some_iff.1 he
    have hts : refs.toList.mapM T.read = .ok ts := by
      cases hm : refs.toList.mapM T.read with
      | error _ => rw [hm] at hts; cases hts
      | ok ts' => rw [hm] at hts; cases hts; rfl
    refine symbolicEntries_sound hE hV fun B' V' hB hV' => ?_
    have hscale' := hB.scale.trans hscale
    exact symbolic?_sound (S.interprets (hscale' ▸ hV'.inBoxes)) h
      ((List.mapM_eq_ok_iff_forall₂.1 hts).imp fun r t ht w hw =>
        ((hT.read ht hw).extend hB).represents hV' hscale') he
  · split at hE
    · split at hE
      · next E' hE' =>
        cases hE
        exact hI rfl hV hT hsize hagree hE' h
      · obtain ⟨_, _, hE⟩ := Except.bind_eq_ok_iff.1 hE
        cases hE
    · obtain ⟨_, _, hE⟩ := Except.bind_eq_ok_iff.1 hE
      cases hE

/-! ## Graphs -/

/-- The entries of node `id`. -/
def nodeEntries (rounding : Option Rounding) (M : ExactModel) (region : Array (ℚ × ℚ)) (B : Builder)
    (T : Table) (id : Nat) : IR.Node → Except String Entries
  | .input 0 p => inputEntries region p
  | .input (k + 1) p => match M.parameters[k]? with
      | some v => constantEntries v p
      | none => .error s!"node {id}: no value for input {k + 1}"
  | .const p => match M.payload.const? id with
      | some v => constantEntries v p
      | none => .error s!"node {id}: no constant"
  | .op o refs => operatorEntries rounding M B T id o refs.toList

/-- The builder with the boxes of the unknowns among `codes` tightened by sweeps, where slopes are
given. With `parallel` every unknown has its own task. -/
def Builder.tighten (B : Builder) (bits : Nat) (slopes : Option Slopes) (codes : List Nat)
    (parallel : Bool) : Builder :=
  match slopes with
  | none => B
  | some slopes =>
      let ks := (codes.foldl (fun ks a => if a % 2 = 0 then ks.insert (a / 2) else ks)
        (∅ : Std.HashSet Nat)).toArray
      { B with system := B.system.tightenAll bits slopes ks parallel }

theorem Builder.Valid.tighten (hV : B.Valid V) (bits : Nat) (slopes : Option Slopes)
    (codes : List Nat) (parallel : Bool) :
    (B.tighten bits slopes codes parallel).Valid V ∧
      B.Extends V (B.tighten bits slopes codes parallel) V := by
  unfold Builder.tighten
  split
  · exact ⟨hV, .refl B V⟩
  · next slopes =>
    generalize Std.HashSet.toArray _ = ks
    have h := System.tightenAll_keeps (S := B.system)
      (P := fun T => T.WellFormed ∧ T.size = B.system.size ∧ T.weightBits = B.system.weightBits)
      (fun T k lo hi ⟨h1, h2, h3⟩ => ⟨h1.meet k lo hi, h2, h3⟩) bits slopes ks parallel
      ⟨hV.wellFormed, rfl, rfl⟩
    refine ⟨⟨h.1, hV.sat.tightenAll bits slopes ks _, fun j hj => ?_⟩, rfl, h.2.2, fun a ha => ?_,
      fun _ _ => rfl⟩
    · dsimp only
      rw [h.2.2]
      exact hV.constant j hj
    · unfold Builder.Known at ha ⊢
      dsimp only
      rw [h.2.1]
      exact ha

/-- How the boxes of a graph are tightened: the scale of the sweeps' coefficients, and their slopes
from the codes of the nodes so far, or none to keep the boxes of the intervals. -/
structure Sweeps where
  /-- The scale of the coefficients. -/
  bits : Nat
  /-- The slopes. -/
  slopes : Table → Option Slopes
  /-- Whether every sweep has its own task. -/
  parallel : Bool

/-- The codes of the nodes `nodes`, which follow those of the table. -/
def compileNodes (rounding : Option Rounding) (M : ExactModel) (region : Array (ℚ × ℚ))
    (sweeps : Sweeps) : List IR.Node → Builder → Table → Except String (Builder × Table)
  | [], B, T => .ok (B, T)
  | n :: nodes, B, T => match nodeEntries rounding M region B T T.size n with
      | .error e => compileNodes rounding M region sweeps nodes B (T.push (.error e))
      | .ok E => match E.compile
          (B.tighten sweeps.bits (sweeps.slopes T) E.hinges sweeps.parallel) with
        | .error e => .error s!"node {T.size}: {e}"
        | .ok (B, t) => compileNodes rounding M region sweeps nodes B (T.push (.ok t))

theorem Table.Sound.push {T : Table} {B B' : Builder} {V V' : Nat → ℝ}
    {values : Array (List (ErasedValue α))} (h : T.Sound S B V values) (hB : B.Extends V B' V')
    {t : Except String (SomeTensor Nat)}
    (ht : ∀ t', t = .ok t' → ∀ w, values[T.size]? >>= (·[0]?) = some w → Holds S B' V' t' w) :
    Table.Sound S (T.push t) B' V' values := by
  intro k hk t' ht' w hw
  rw [Array.size_push] at hk
  rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
  · rw [Array.getElem_push_lt hk] at ht'
    exact (h k hk t' ht' w hw).extend hB
  · rw [Array.getElem_push_eq] at ht'
    exact ht t' ht' w hw

/-- The payload `Pr` and the inputs `inputs` have the rational entries of the model. -/
structure ExactModel.Matches (M : ExactModel) (S : Semantics α rounding scale) (Pr : IR.Payload α)
    (inputs : List (ErasedValue α)) : Prop where
  /-- The constants. -/
  payload : ∀ k v, M.payload.const? k = some v → ∀ w, Pr.const? k = some w →
    Branch.Matches S w v
  /-- The inputs. -/
  parameters : ∀ (k : Nat) v, M.parameters[k]? = some v → ∀ w, inputs[k]? = some w →
    Branch.Matches S w v

/-- **The compiled system holds on every run.** Where the graph runs on a point of the region and on
values of its rational inputs and constants, some values of the codes solve the system, and the
codes of each node are those of its first output. -/
theorem compileNodes_sound [Op.Capabilities α] {M : ExactModel} {Pr : IR.Payload α}
    {inputs : List (ErasedValue α)} (hP : M.Matches S Pr inputs) {region : Array (ℚ × ℚ)}
    {sweeps : Sweeps} {s : Shape} {x : Tensor α s} (hx : InRegion S region x)
    {values : Array (List (ErasedValue α))}
    (hI : IntervalSound S M Pr (⟨.value s, x⟩ :: inputs) values)
    (hrun : M.graph.run Pr (⟨.value s, x⟩ :: inputs) = .ok values) :
    ∀ {nodes : List IR.Node} {B : Builder} {T : Table} {V : Nat → ℝ} {r : Builder × Table},
      (∀ i, nodes[i]? = M.graph.nodes[T.size + i]?) → B.scale = scale → B.Valid V →
      T.Sound S B V values → compileNodes rounding M region sweeps nodes B T = .ok r →
      ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ r.2.Sound S r.1 V' values
  | [], B, T, V, r, _, _, hV, hT, hr => by
      cases hr
      exact ⟨V, hV, .refl B V, hT⟩
  | n :: nodes, B, T, V, r, hn, hscale, hV, hT, hr => by
      have hrest : ∀ (t : Except String (SomeTensor Nat)) i,
          nodes[i]? = M.graph.nodes[(T.push t).size + i]? := fun t i => by
        have := hn (i + 1)
        rw [List.getElem?_cons_succ] at this
        rw [this, Array.size_push]
        congr 1
        omega
      unfold compileNodes at hr
      split at hr
      · exact compileNodes_sound hP hx hI hrun (hrest _) hscale hV
          (hT.push (.refl B V) fun _ h => by cases h) hr
      · next E hE =>
        split at hr
        · cases hr
        next B1 t hp =>
        have hn0 : M.graph.nodes[T.size]? = some n := (hn 0).symm
        obtain ⟨pre, outs, hsize, hagree, heval, hout⟩ := IR.Graph.run_step hrun hn0
        obtain ⟨w, hw, hsound⟩ : ∃ w, outs[0]? = some w ∧ E.Sound S B V w := by
          cases n with
          | input k q =>
            obtain ⟨z, y, hz, hy, rfl⟩ := input_eval heval
            refine ⟨_, rfl, ?_⟩
            cases k with
            | zero =>
              cases hz
              exact inputEntries_sound hE hx hy B V
            | succ k =>
              simp only [nodeEntries] at hE
              split at hE
              · next v hv =>
                rw [List.getElem?_cons_succ] at hz
                exact constantEntries_sound hE (hP.parameters k v hv z hz) hy B V
              · cases hE
          | const q =>
            simp only [nodeEntries] at hE
            split at hE
            · next v hv =>
              simp only [IR.Node.eval] at heval
              cases hw : Pr.const? T.size with
              | none => rw [hw] at heval; cases heval
              | some w =>
                rw [hw] at heval
                obtain ⟨y, hy, heval⟩ := Except.bind_eq_ok_iff.1 heval
                cases heval
                exact ⟨_, rfl, constantEntries_sound hE (hP.payload _ v hv w hw) hy B V⟩
            · cases hE
          | op o refs =>
            refine operatorEntries_sound hI hV hscale (earlier := pre)
              (fun k hk t ht w' hw' => ?_) hsize hagree hE heval
            rw [hagree k hk] at hw'
            exact hT k hk t ht w' hw'
        obtain ⟨h7, h8⟩ := hV.tighten sweeps.bits (sweeps.slopes T) E.hinges sweeps.parallel
        obtain ⟨V1, h1, h2, h3⟩ := (hsound.extend h8).compile h7 hp
        obtain ⟨V2, h4, h5, h6⟩ := compileNodes_sound hP hx hI hrun (hrest _)
          ((h8.trans h2).scale.trans hscale) h1
          (hT.push (h8.trans h2) fun t' ht' w' hw' => by
            cases ht'
            rw [hout] at hw'
            cases hw.symm.trans hw'
            exact h3) hr
        exact ⟨V2, h4, (h8.trans h2).trans h5, h6⟩

end Semantics

/-! ## The reals -/

/-- The entries of a rational value cast to the reals. -/
theorem matches_realValue (rounding : Option Rounding) (scale : Nat) (v : ErasedValue ℚ) :
    Matches (realSemantics rounding scale) (Directed.realValue v) v := by
  intro c hc
  refine ⟨Tensor.map LawfulBoundOps.toReal c.tensor,
    (Directed.flatOf_realValue v).trans (congrArg _ hc), fun i => ⟨trivial, ?_⟩⟩
  exact Tensor.getScalar_map ..

/-- The interval rule holds on every real run. -/
theorem intervalSound_real {M : ExactModel} {Pr : IR.Payload ℝ}
    (hP : Directed.RealPayload Pr M.payload) {inputs : List (ErasedValue ℝ)}
    {values : Array (List (ErasedValue ℝ))} (hrun : M.graph.run Pr inputs = .ok values)
    (rounding : Option Rounding) (scale : Nat) :
    IntervalSound (realSemantics rounding scale) M Pr inputs values :=
  fun _ {_ _ _ _ _ _ _ _ _} hV hT hsize hagree hE h =>
    intervalEntries_sound hV hT
      (Directed.readsRealConsts_of_run hP hrun hagree hsize _) hE h

end TorchLean.Certificate.Branch
