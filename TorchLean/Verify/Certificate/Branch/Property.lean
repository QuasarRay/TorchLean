/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Check
public import TorchLean.Verify.Certificate.Branch.Compile
public import TorchLean.Verify.VNNLib.Text
public import TorchLean.Verify.Roundoff.Analysis

/-!
# Refuting a VNN-LIB property of an operator graph

`verify` checks a property of a graph region by region. `compileRegion` compiles the graph over the
box of a region (`compileNodes`) and the left-hand side of every inequality `a ≤ 0` of its unsafe
conjunctions to an unknown of the system. `System.margins` then finds, for every conjunction, an
inequality whose left-hand side has a positive lower bound on every leaf. The slopes, the leaves and
their multipliers come from an untrusted `Prover`.

The check takes the binary format of the runs, or none for the reals alone. With a format, the
system also contains every run in that format (`Semantics`), so one check gives both conclusions:

* `verify_sound_real`: no input makes the graph's real output unsafe, whatever the format;
* `verify_sound_binary`: no finite input of the format makes the output that the graph computes in
  that format unsafe, and `verify_argmax_binary`: where the property says that a class has the
  largest output, the format's `argmax` returns that class.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open TorchLean.Tensor
open TorchLean.CROWN TorchLean.CROWN.Op TorchLean.CROWN.Graph
open scoped TorchLean.RationalAlgebraic
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.ExecFloat.Binary (toReal toRat?)

/-- The real values of the entries of a tensor, by their flat index, and zero past its end. -/
def entries {α : Type} [Storage α] (value : α → ℝ) {s : Shape} (x : Tensor α s) (i : Nat) : ℝ :=
  if h : i < s.size then value (x.getFlat ⟨i, h⟩) else 0

/-- Tensors with one flat tensor have the same entries. -/
theorem entries_eq_of_flatOfSome_eq {α : Type} [Storage α] (value : α → ℝ) {s t : Shape}
    {x : Tensor α s} {y : Tensor α t} (h : flatOfSome ⟨s, x⟩ = flatOfSome ⟨t, y⟩) :
    s.size = t.size ∧ entries value x = entries value y := by
  have key : ∀ {s : Shape} (x : Tensor α s) (i : Nat), entries value x i =
      if h : i < (flatOfSome ⟨s, x⟩).shape then
        value ((flatOfSome ⟨s, x⟩).tensor.getScalar ⟨i, h⟩) else 0 := fun {s} x i => by
    unfold entries
    refine dite_congr rfl (fun h => ?_) fun _ => rfl
    exact congrArg value (getScalar_flatOfSome x ⟨i, h⟩).symm
  exact ⟨congrArg SomeTensorOf.shape h, funext fun i => by rw [key, key, h]⟩

/-- The binary scales of a check. A sweep cuts a coefficient to a multiple of `2 ^ weight` units
before it multiplies a row, so coefficients keep `coefficient - weight` bits after the point. With
the default scales the product of a weight below 16 and a coefficient below 128 still fits a
word. -/
structure Scales where
  /-- The scale of the boxes. -/
  box : Nat := 24
  /-- The scale of the weights. -/
  weight : Nat := 28
  /-- The scale of the coefficients of a sweep. -/
  coefficient : Nat := 52
  deriving Repr

/-! ## Inequalities as unknowns -/

/-- The code of a variable, among those of the inputs and of the outputs. -/
def codeOf (xs ys : SomeTensor Nat) : VNNLib.Variable → Option Nat
  | .input i => if h : i < xs.shape.size then some (xs.tensor.getFlat ⟨i, h⟩) else none
  | .output i => if h : i < ys.shape.size then some (ys.tensor.getFlat ⟨i, h⟩) else none

/-- An affine expression over the codes of the inputs and the outputs. -/
def affineExpr (xs ys : SomeTensor Nat) (a : VNNLib.Affine) : Option Expr := do
  let terms ← a.terms.mapM fun t => (codeOf xs ys t.1).map fun c => Expr.mul (.const t.2) (.code c)
  some (terms.foldr .add (.const a.constant))

variable {B : Builder} {V : Nat → ℝ} {xs ys : SomeTensor Nat} {x y : Nat → ℝ}

/-- The codes of `t` are known and have the values `x`. -/
def Reads (B : Builder) (V : Nat → ℝ) (t : SomeTensor Nat) (x : Nat → ℝ) : Prop :=
  ∀ i, B.Known (t.tensor.getFlat i) ∧ V (t.tensor.getFlat i) = x i

theorem Holds.reads {α : Type} [Storage α] [Context α] {rounding : Option Rounding} {scale : Nat}
    {S : Semantics α rounding scale} {w : ErasedValue α} {t : SomeTensor Nat}
    (h : Holds S B V t w) {s : Shape} {z : Tensor α s} (hz : flatOf w = some (flatOfSome ⟨s, z⟩)) :
    Reads B V t (entries S.value z) ∧ ∀ i, S.Finite (z.getFlat i) := by
  obtain ⟨x, hx, h⟩ := h
  have hxz := Option.some.inj (hx.symm.trans hz)
  obtain ⟨hs, he⟩ := entries_eq_of_flatOfSome_eq S.value hxz
  refine ⟨fun i => ⟨(h i).1, (h i).2.2.symm.trans ?_⟩, fun i => ?_⟩
  · rw [← he, entries, dite_eq_left i.isLt]
  · have h1 : z.getFlat i = x.getFlat (i.cast hs.symm) := by
      rw [← getScalar_flatOfSome z i, ← getScalar_flatOfSome x (i.cast hs.symm)]
      have key : ∀ (u v : FlatTensor α) (huv : u = v) (j : Fin v.shape),
          v.tensor.getScalar j = u.tensor.getScalar (j.cast (congrArg SomeTensorOf.shape huv).symm)
        := by rintro u _ rfl j; rfl
      exact key _ _ hxz i
    rw [h1]
    exact (h _).2.1

theorem Reads.extend {t : SomeTensor Nat} (h : Reads B V t x) {B' : Builder} {V' : Nat → ℝ}
    (hB : B.Extends V B' V') : Reads B' V' t x :=
  fun i => ⟨hB.known _ (h i).1, (hB.value _ (h i).1).trans (h i).2⟩

theorem codeOf_sound (hx : Reads B V xs x) (hy : Reads B V ys y) {v : VNNLib.Variable} {c : Nat}
    (h : codeOf xs ys v = some c) : B.Known c ∧ V c = v.eval x y := by
  cases v <;> simp only [codeOf] at h <;> split at h <;> cases h
  · exact hx _
  · exact hy _

theorem affineExpr_sound (hx : Reads B V xs x) (hy : Reads B V ys y) {a : VNNLib.Affine}
    {e : Expr} (h : affineExpr xs ys a = some e) : e.Codes B.Known ∧ e.eval V = a.eval x y := by
  obtain ⟨terms, hterms, he⟩ := Option.bind_eq_some_iff.1 h
  cases he
  unfold VNNLib.Affine.eval
  clear h
  generalize a.terms = l at hterms
  induction l generalizing terms with
  | nil =>
    cases hterms
    exact ⟨trivial, by simp [Expr.eval]⟩
  | cons t l ih =>
    rw [List.mapM_cons] at hterms
    obtain ⟨e, he, hterms⟩ := Option.bind_eq_some_iff.1 hterms
    obtain ⟨es, hes, hterms⟩ := Option.bind_eq_some_iff.1 hterms
    cases hterms
    obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.1 he
    obtain ⟨h1, h2⟩ := ih es hes
    obtain ⟨h3, h4⟩ := codeOf_sound hx hy hc
    refine ⟨⟨⟨trivial, h3⟩, h1⟩, ?_⟩
    simp only [List.foldr_cons, Expr.eval, List.map_cons, List.sum_cons] at h2 ⊢
    rw [h2, h4]
    ring

/-- An unknown with the value of a code, itself where the code is an unknown. -/
def Builder.toUnknown (B : Builder) (a : Nat) : Builder × Nat :=
  if a % 2 = 0 then (B, a) else B.pushBox (B.box a).1 (B.box a).2

theorem Builder.compiles_toUnknown (hV : B.Valid V) {a : Nat} (ha : B.Known a) :
    B.Compiles V (B.toUnknown a) (V a) ∧ (B.toUnknown a).2 % 2 = 0 := by
  unfold Builder.toUnknown
  split
  · next h0 => exact ⟨compiles_self hV ha rfl, h0⟩
  · exact ⟨compiles_pushBox hV (hV.box_mem ha).1 (hV.box_mem ha).2, by simp [pushBox, pushUnknown]⟩

/-- The unknown of the left-hand side of an inequality. -/
def compileAffine (xs ys : SomeTensor Nat) (a : VNNLib.Affine) (B : Builder) :
    Except String (Builder × Nat) := do
  let some e := affineExpr xs ys a | .error "the property names a variable the network lacks"
  let (B, c) ← B.compile e
  let (B, c) := B.toUnknown c
  .ok (B, c / 2)

/-- The unknown `k` has the value `v`. -/
def IsUnknown (B : Builder) (V : Nat → ℝ) (k : Nat) (v : ℝ) : Prop :=
  B.Known (2 * k) ∧ V (2 * k) = v

theorem IsUnknown.extend {k : Nat} {v : ℝ} (h : IsUnknown B V k v) {B' : Builder} {V' : Nat → ℝ}
    (hB : B.Extends V B' V') : IsUnknown B' V' k v :=
  ⟨hB.known _ h.1, (hB.value _ h.1).trans h.2⟩

theorem compileAffine_sound (hV : B.Valid V) (hx : Reads B V xs x) (hy : Reads B V ys y)
    {a : VNNLib.Affine} {r : Builder × Nat} (h : compileAffine xs ys a B = .ok r) :
    ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ IsUnknown r.1 V' r.2 (a.eval x y) := by
  unfold compileAffine at h
  split at h
  · next e he =>
    obtain ⟨p, hp, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨h1, h2⟩ := affineExpr_sound hx hy he
    obtain ⟨V1, h3, h4, h5, h6⟩ := Builder.compile_sound hV h1 hp
    obtain ⟨⟨V2, h7, h8, h9, h10⟩, h11⟩ := Builder.compiles_toUnknown h3 h5
    have h12 : 2 * ((p.1.toUnknown p.2).2 / 2) = (p.1.toUnknown p.2).2 := by omega
    obtain rfl : ((p.1.toUnknown p.2).1, (p.1.toUnknown p.2).2 / 2) = r := Except.ok.inj h
    refine ⟨V2, h7, h4.trans h8, ?_, ?_⟩
    · rw [h12]
      exact h9
    · rw [h12, h10, h6, h2]
  · cases h

/-- The results of `f` on a list, each on the builder of the one before. -/
def compileList {α β : Type} (f : α → Builder → Except String (Builder × β)) :
    List α → Builder → Except String (Builder × List β)
  | [], B => .ok (B, [])
  | a :: l, B => do
      let (B, b) ← f a B
      let (B, bs) ← compileList f l B
      .ok (B, b :: bs)

theorem compileList_sound {α β : Type} {f : α → Builder → Except String (Builder × β)}
    {R : α → β → Builder → (Nat → ℝ) → Prop} {I : Builder → (Nat → ℝ) → Prop}
    (hI : ∀ {B V B' V'}, I B V → B.Extends V B' V' → I B' V')
    (hR : ∀ {a b B V B' V'}, R a b B V → B.Extends V B' V' → R a b B' V')
    (hf : ∀ (a : α) (B : Builder) (V : Nat → ℝ) (r : Builder × β),
      I B V → B.Valid V → f a B = .ok r →
      ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ R a r.2 r.1 V') :
    ∀ {l : List α} {B : Builder} {V : Nat → ℝ} {r : Builder × List β}, I B V → B.Valid V →
      compileList f l B = .ok r →
      ∃ V', r.1.Valid V' ∧ B.Extends V r.1 V' ∧ List.Forall₂ (fun a b => R a b r.1 V') l r.2
  | [], B, V, r, _, hV, h => by
      cases h
      exact ⟨V, hV, .refl B V, .nil⟩
  | a :: l, B, V, r, hB, hV, h => by
      obtain ⟨p, hp, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨q, hq, h⟩ := Except.bind_eq_ok_iff.1 h
      cases h
      obtain ⟨V1, h1, h2, h3⟩ := hf _ _ _ _ hB hV hp
      obtain ⟨V2, h4, h5, h6⟩ := compileList_sound (R := R) (I := I) hI hR hf (hI hB h2) h1 hq
      exact ⟨V2, h4, h2.trans h5, .cons (hR h3 h5) h6⟩

theorem forall₂_trans {α β γ : Type} {R : α → β → Prop} {S : β → γ → Prop} {T : α → γ → Prop} :
    ∀ {l₁ : List α} {l₂ : List β} {l₃ : List γ}, List.Forall₂ R l₁ l₂ → List.Forall₂ S l₂ l₃ →
      (∀ a b c, R a b → S b c → T a c) → List.Forall₂ T l₁ l₃
  | [], [], [], .nil, .nil, _ => .nil
  | _ :: _, _ :: _, _ :: _, .cons h1 h2, .cons h3 h4, h =>
      .cons (h _ _ _ h1 h3) (forall₂_trans h2 h4 h)

theorem exists_left {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R l₁ l₂) {b : β} (hb : b ∈ l₂) : ∃ a ∈ l₁, R a b := by
  induction h with
  | nil => cases hb
  | cons h1 _ ih =>
    rcases List.mem_cons.1 hb with rfl | hb
    · exact ⟨_, List.mem_cons_self, h1⟩
    · obtain ⟨a, ha, h2⟩ := ih hb
      exact ⟨a, List.mem_cons_of_mem _ ha, h2⟩

/-! ## Regions -/

/-- A graph and its property over one region as a system. -/
structure Compiled where
  /-- The system and the constants. -/
  builder : Builder
  /-- The codes of the nodes. -/
  table : Table
  /-- For each unsafe conjunction, the unknowns of its inequalities' left-hand sides. -/
  goals : List (Array Nat)

/-- The node that holds the first input. -/
def ExactModel.inputNode? (M : ExactModel) : Option Nat :=
  M.graph.nodes.findIdx? fun n => match n with
    | .input 0 _ => true
    | _ => false

/-- The rounding of runs in a format, at the scale of the boxes. -/
def Scales.rounding (scales : Scales) (format : Option FloatFormat) : Option Rounding :=
  format.map fun f => .ofFormat f scales.box

/-- The system of the graph over the box of a region, with the inequalities of its conjunctions.
`slopes` are those of the sweeps that tighten the boxes, none where no sweep does. With `parallel`
every sweep has its own task. -/
def compileRegion (format : Option FloatFormat) (M : ExactModel) (scales : Scales)
    (slopes : Table → Option Slopes) (r : VNNLib.Region) (parallel : Bool) :
    Except String Compiled := do
  let B : Builder := { system := { weightBits := scales.weight }, scale := scales.box }
  let (B, T) ← compileNodes (scales.rounding format) M r.box ⟨scales.coefficient, slopes, parallel⟩
    M.graph.nodes.toList B (.mkEmpty M.graph.nodes.size)
  let some input := M.inputNode? | .error "the graph reads no input"
  let some output := M.graph.outputs[0]? | .error "the graph has no output"
  let xs ← T.read ⟨input, 0⟩
  let ys ← T.read output
  let (B, goals) ← compileList (compileList (compileAffine xs ys)) r.terms B
  .ok ⟨B, T, goals.map List.toArray⟩

theorem Builder.valid_start (weight box : Nat) :
    ({ system := { weightBits := weight }, scale := box } : Builder).Valid fun _ => 0 := by
  refine ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩, ⟨?_, ?_, ?_⟩, ?_⟩ <;>
    exact fun k h => absurd h (Nat.not_lt_zero k)

/-- The margin `m` of a conjunction, at the scale `2 ^ bits`: some inequality `a ≤ 0` of it is false
by at least `m`. -/
def ConjunctionMargin (bits : Nat) (x y : Nat → ℝ) (c : List VNNLib.Affine) (m : Int) : Prop :=
  0 < m ∧ ∃ a ∈ c, (m : ℝ) ≤ 2 ^ bits * a.eval x y

theorem ConjunctionMargin.not_holds {bits : Nat} {c : List VNNLib.Affine} {m : Int}
    (h : ConjunctionMargin bits x y c m) : ¬∀ a ∈ c, a.eval x y ≤ 0 := by
  obtain ⟨h1, a, ha, h2⟩ := h
  refine fun h => absurd (h a ha) (not_le.2 ?_)
  have h3 : (0 : ℝ) < m := by exact_mod_cast h1
  exact pos_of_mul_pos_right (h3.trans_le h2) (by positivity)

section Runs

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] {rounding : Option Rounding}
  {scale : Nat}

/-- A run of the graph on the point `x` and on values of the model's inputs and constants, whose
first output has the entries of `y`. -/
def Run (S : Semantics α rounding scale) (M : ExactModel) {s t : Shape} (x : Tensor α s)
    (y : Tensor α t) : Prop :=
  ∃ (Pr : IR.Payload α) (inputs : List (ErasedValue α)) (values : Array (List (ErasedValue α)))
    (o : IR.Ref) (w : ErasedValue α), M.Matches S Pr inputs ∧
      IntervalSound S M Pr (⟨.value s, x⟩ :: inputs) values ∧
      M.graph.run Pr (⟨.value s, x⟩ :: inputs) = .ok values ∧
      M.graph.outputs[0]? = some o ∧ o.read values = .ok w ∧ flatOf w = some (flatOfSome ⟨t, y⟩)

/-- An evaluation of the graph is a run. -/
theorem Run.of_eval {S : Semantics α rounding scale} {M : ExactModel} {Pr : IR.Payload α}
    {inputs : List (ErasedValue α)} (hP : M.Matches S Pr inputs) {s t : Shape} {x : Tensor α s}
    (hI : ∀ values, M.graph.run Pr (⟨.value s, x⟩ :: inputs) = .ok values →
      IntervalSound S M Pr (⟨.value s, x⟩ :: inputs) values)
    {y : Tensor α t} {rest : List (ErasedValue α)}
    (h : M.graph.eval Pr (⟨.value s, x⟩ :: inputs) = .ok (⟨.value t, y⟩ :: rest)) :
    Run S M x y := by
  obtain ⟨values, hrun, h⟩ := Except.bind_eq_ok_iff.1 h
  have h1 := List.mapM_eq_ok_iff_forall₂.1 h
  cases ho : M.graph.outputs.toList with
  | nil => rw [ho] at h1; cases h1
  | cons o os =>
    rw [ho] at h1
    obtain _ | ⟨h2, -⟩ := h1
    exact ⟨Pr, inputs, values, o, _, hP, hI values hrun, hrun,
      by rw [← Array.getElem?_toList, ho]; rfl, h2, rfl⟩

/-- The margins of the conjunctions of a region, each from the leaves of its own search. The leaves
`trees g` refute conjunction `g`, and they cover the region. With `parallel` every leaf has its own
task. -/
def Compiled.margins (C : Compiled) (bits : Nat) (trees : Nat → Array Leaf) (parallel : Bool) :
    Except String (Array Int) :=
  List.toArray <$> C.goals.zipIdx.mapM fun (goal, g) =>
    let leaves := trees g
    let blocks := if leaves.any (·.rebox) then C.builder.system.blocks else #[]
    match C.builder.system.margins bits blocks [goal] leaves parallel with
    | .ok ms => match ms[0]? with
      | some m => .ok m
      | none => .error s!"conjunction {g}: no margin"
    | .error e => .error s!"conjunction {g}: {e}"

/-- The margins of a region hold at every solution of its system. -/
theorem Compiled.margins_sound {C : Compiled} {X : Nat → ℝ} (h : C.builder.system.Sat X)
    {bits : Nat} {trees : Nat → Array Leaf} {parallel : Bool} {ms : Array Int}
    (hm : C.margins bits trees parallel = .ok ms) :
    List.Forall₂ (Margin bits X) C.goals ms.toList := by
  obtain ⟨l, hl, rfl⟩ := Except.map_eq_ok.1 hm
  have h1 : List.Forall₂ (fun p m => Margin bits X p.1 m) C.goals.zipIdx l :=
    (List.mapM_eq_ok_iff_forall₂.1 hl).imp fun p m hp => by
      dsimp only at hp
      split at hp
      · next ms hms =>
        obtain ⟨m', l, h2, -, hl⟩ := List.forall₂_cons_left_iff.1 (System.margins_sound h hms)
        rw [← Array.getElem?_toList, hl] at hp
        cases hp
        exact h2
      · cases hp
  have h2 := List.forall₂_map_left_iff (f := Prod.fst) (R := Margin bits X) |>.2 h1
  rwa [List.zipIdx_map_fst] at h2

/-- **The margins of a region hold on every run.** The entries of the output are finite too. -/
theorem compileRegion_margins {format : Option FloatFormat} {M : ExactModel} {scales : Scales}
    {S : Semantics α (scales.rounding format) scales.box} {slopes : Table → Option Slopes}
    {r : VNNLib.Region} {parallel : Bool} {C : Compiled}
    (hC : compileRegion format M scales slopes r parallel = .ok C) {trees : Nat → Array Leaf}
    {ms : Array Int} (hm : C.margins scales.coefficient trees parallel = .ok ms)
    {s t : Shape} {x : Tensor α s} {y : Tensor α t} (hxy : Run S M x y)
    (hin : InRegion S r.box x) :
    (∀ i, S.Finite (y.getFlat i)) ∧
      List.Forall₂ (ConjunctionMargin (scales.coefficient + scales.box) (entries S.value x)
        (entries S.value y)) r.terms ms.toList := by
  obtain ⟨Pr, inputs, values, o, w, hP, hI, hrun, ho, hw, hy⟩ := hxy
  obtain ⟨p, hp, hC⟩ := Except.bind_eq_ok_iff.1 hC
  dsimp only at hC
  split at hC
  · next input hinput =>
    rw [ho] at hC
    dsimp only at hC
    obtain ⟨xs, hxs, hC⟩ := Except.bind_eq_ok_iff.1 hC
    obtain ⟨ys, hys, hC⟩ := Except.bind_eq_ok_iff.1 hC
    obtain ⟨q, hq, hC⟩ := Except.bind_eq_ok_iff.1 hC
    cases hC
    obtain ⟨V1, h1, h2, h3⟩ := compileNodes_sound hP hin hI hrun (fun i => by simp) rfl
      (Builder.valid_start scales.weight scales.box) (fun k h => by simp at h) hp
    have hreadx : Reads p.1 V1 xs (entries S.value x) := by
      obtain ⟨hlt, hnode, -⟩ := Array.findIdx?_eq_some_iff_getElem.1 hinput
      obtain ⟨port, hport⟩ : ∃ port, M.graph.nodes[input] = .input 0 port := by
        split at hnode
        · next port h => exact ⟨port, h⟩
        · cases hnode
      obtain ⟨pre, outs, -, -, heval, hout⟩ :=
        IR.Graph.run_step hrun ((Array.getElem?_eq_getElem hlt).trans (congrArg some hport))
      obtain ⟨_, z', hz, hz', rfl⟩ := input_eval heval
      cases hz
      refine ((h3.read hxs (w := ⟨port, z'⟩) ?_).reads (z := x) ?_).1
      · simp [IR.Ref.read, hout, pure, Except.pure]
      · exact flatOf_read (flatOf_value x) hz'
    obtain ⟨hready, hfinite⟩ := (h3.read hys hw).reads hy
    refine ⟨hfinite, ?_⟩
    let I : Builder → (Nat → ℝ) → Prop := fun B V =>
      Reads B V xs (entries S.value x) ∧ Reads B V ys (entries S.value y)
    have hI : ∀ {B V B' V'}, I B V → B.Extends V B' V' → I B' V' := fun h hB =>
      ⟨h.1.extend hB, h.2.extend hB⟩
    obtain ⟨V2, h4, h5, h6⟩ := compileList_sound (I := I)
      (R := fun c ks B V => List.Forall₂
        (fun a k => IsUnknown B V k (a.eval (entries S.value x) (entries S.value y))) c ks)
      hI (fun h hB => h.imp fun _ _ h => h.extend hB)
      (fun c B V r h hV hr => compileList_sound (I := I) (R := fun (a : VNNLib.Affine) k B V =>
          IsUnknown B V k (a.eval (entries S.value x) (entries S.value y)))
        hI (fun h hB => h.extend hB)
        (fun a B V r h hV hr => compileAffine_sound hV h.1 h.2 hr) h hV hr)
      ⟨hreadx, hready⟩ h1 hq
    have hscale : q.1.scale = scales.box := h5.scale.trans h2.scale
    have hsound := Compiled.margins_sound h4.sat hm
    dsimp only at hsound
    rw [List.forall₂_map_left_iff] at hsound
    refine forall₂_trans h6 hsound fun c ks m hc ⟨hm, k, hk, hle⟩ => ⟨hm, ?_⟩
    obtain ⟨a, ha, hak⟩ := exists_left hc (List.mem_toArray.1 hk)
    refine ⟨a, ha, hle.trans_eq ?_⟩
    rw [Builder.unknowns, hak.2, hscale, pow_add, mul_assoc]
  · cases hC

end Runs

/-! ## Properties -/

/-- An untrusted source of proofs, for each region by its number. -/
structure Prover where
  /-- The slopes of the sweeps that tighten the boxes, from the codes of the nodes so far, or none
  where no sweep does. -/
  slopes : Nat → Table → Option Slopes := fun _ _ => some fun _ _ => none
  /-- The leaves for each unsafe conjunction, from the system of the region. -/
  leaves : Nat → Compiled → Nat → Array Leaf := fun _ _ _ => #[{}]

/-- The number of regions from which each is one task. Fewer regions leave cores idle, and a
property of that many has few leaves in each. -/
def regionTasks : Nat := 16

/-- The margins of every region of a property, at the scale `2 ^ (coefficient + box)`: one per
unsafe conjunction, each positive. They hold for the runs over the reals and, where a format is
given, for those in that format. The error says why a region fails. The tasks are the regions where
there are at least `regionTasks`, and the sweeps and leaves of one region at a time otherwise. -/
def verify (format : Option FloatFormat) (M : ExactModel) (scales : Scales) (d : VNNLib.Document)
    (prover : Prover) : Except String (List (Array Int)) := do
  let regions := (← d.regions).zipIdx.toArray
  let many := regionTasks ≤ regions.size
  (mapTasks many (fun (r, i) => do
    let C ← compileRegion format M scales (prover.slopes i) r !many
    C.margins scales.coefficient (prover.leaves i C) !many) regions).toList.mapM id

section Sound

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] {format : Option FloatFormat}
  {M : ExactModel} {scales : Scales} {d : VNNLib.Document} {prover : Prover} {ms : List (Array Int)}

/-- Where `verify` gives margins, a run on a finite input that could be unsafe with some output has
a finite output, and its own output is not unsafe. -/
theorem verify_sound {S : Semantics α (scales.rounding format) scales.box}
    (h : verify format M scales d prover = .ok ms) {s t : Shape} {x : Tensor α s}
    {y : Tensor α t} (hxy : Run S M x y) (hfinite : ∀ i, S.Finite (x.getFlat i))
    (hsize : s.size = d.inputs) :
    (∀ y', d.Holds (entries S.value x) y' → ∀ i, S.Finite (y.getFlat i)) ∧
      ¬d.Holds (entries S.value x) (entries S.value y) := by
  obtain ⟨rs, hrs, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [mapTasks_eq, Array.toList_map, List.mapM_map, Function.comp_def, id] at h
  have key : ∀ y', d.Holds (entries S.value x) y' → (∀ i, S.Finite (y.getFlat i)) ∧
      ∃ c : List VNNLib.Affine, (∀ a ∈ c, a.eval (entries S.value x) y' ≤ 0) ∧
        ¬∀ a ∈ c, a.eval (entries S.value x) (entries S.value y) ≤ 0 := by
    intro y' hunsafe
    obtain ⟨r, hr, hbox, c, hc, hall⟩ := d.regions_sound hrs hunsafe
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hr
    have h1 := (List.forall₂_iff_get.1 (List.mapM_eq_ok_iff_forall₂.1 h))
    have hlen : ms.length = rs.length := by simpa using h1.1.symm
    have h2 := h1.2 i (by simpa using hi) (hlen ▸ hi)
    simp only [List.get_eq_getElem, List.getElem_zipIdx] at h2
    obtain ⟨C, hC, hm⟩ := Except.bind_eq_ok_iff.1 h2
    have hbs : rs[i].box.size = s.size := (d.size_box hrs hr).trans hsize.symm
    obtain ⟨h3, h4⟩ := compileRegion_margins hC hm hxy ⟨hbs, fun j => ⟨hfinite j, by
      have h5 := hbox j.val (by rw [hbs]; exact j.isLt)
      rwa [entries, dite_eq_left j.isLt] at h5⟩⟩
    refine ⟨h3, c, hall, ?_⟩
    obtain ⟨m, -, hmargin⟩ := exists_left h4.flip hc
    exact ConjunctionMargin.not_holds hmargin
  refine ⟨fun y' hy' => (key y' hy').1, fun hunsafe => ?_⟩
  obtain ⟨-, c, hc, hn⟩ := key _ hunsafe
  exact hn hc

end Sound

/-! ## Runs over the reals -/

/-- **An accepted property holds over the reals.** Where `verify` gives margins, no input makes the
graph's real output unsafe: every evaluation of the graph over the reals, with the model's rational
constants and inputs, on an input with as many entries as the file declares, violates the formula of
the file. -/
theorem verify_sound_real {format : Option FloatFormat} {M : ExactModel} {scales : Scales}
    {d : VNNLib.Document} {prover : Prover} {ms : List (Array Int)}
    (h : verify format M scales d prover = .ok ms) {Pr : IR.Payload ℝ}
    (hP : Directed.RealPayload Pr M.payload) {s t : Shape} {x : Tensor ℝ s} {y : Tensor ℝ t}
    {rest : List (ErasedValue ℝ)}
    (hrun : M.graph.eval Pr (⟨.value s, x⟩ :: M.parameters.map Directed.realValue) =
      .ok (⟨.value t, y⟩ :: rest)) (hsize : s.size = d.inputs) :
    ¬d.Holds (entries id x) (entries id y) := by
  let S := realSemantics (scales.rounding format) scales.box
  have hM : M.Matches S Pr (M.parameters.map Directed.realValue) := by
    refine ⟨fun k v hv w hw => ?_, fun k v hv w hw => ?_⟩
    · rw [hP k, hv] at hw
      cases hw
      exact matches_realValue _ _ _
    · rw [List.getElem?_map, hv] at hw
      cases hw
      exact matches_realValue _ _ _
  exact (verify_sound (S := S) h (.of_eval hM (fun values hv => intervalSound_real hP hv _ _) hrun)
    (fun _ => trivial) hsize).2

/-! ## Runs in a binary format -/

section Format

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The exact rational value of a value in the format: none where an entry is not finite. Index,
Boolean and integer values are kept. -/
def rationalValue? : ErasedValue (ExecFloat (Configured.Family format code plan)) →
    Option (ErasedValue ℚ)
  | ⟨⟨.value, s⟩, x⟩ => (Tensor.mapM toRat? x).map fun y => ⟨⟨.value, s⟩, y⟩
  | ⟨⟨.frozen, s⟩, x⟩ => (Tensor.mapM toRat? x).map fun y => ⟨⟨.frozen, s⟩, y⟩
  | ⟨⟨.detached, s⟩, x⟩ => (Tensor.mapM toRat? x).map fun y => ⟨⟨.detached, s⟩, y⟩
  | ⟨⟨.index b, s⟩, x⟩ => some ⟨⟨.index b, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => some ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer sign width, s⟩, x⟩ => some ⟨⟨.integer sign width, s⟩, x⟩

/-- The model of a graph with constants and inputs in the format, read exactly. There is none where
an input is not finite, and a constant that is not finite is absent. -/
def ExactModel.ofBinary? (G : IR.Graph)
    (P : IR.Payload (ExecFloat (Configured.Family format code plan)))
    (inputs : List (ErasedValue (ExecFloat (Configured.Family format code plan)))) :
    Option ExactModel := do
  let parameters ← inputs.mapM rationalValue?
  some { graph := G, parameters
         payload := { const? := fun k => (P.const? k).bind rationalValue? } }

variable {ρ : Rounding}

theorem matches_rationalValue? (hformat : format.isIEEE = true) (hρ : ρ.Covers format)
    {w : ErasedValue (ExecFloat (Configured.Family format code plan))} {v : ErasedValue ℚ}
    (h : rationalValue? w = some v) : Matches (formatSemantics hformat hρ) w v := by
  have key : ∀ {s : Shape} {x : Tensor (ExecFloat (Configured.Family format code plan)) s}
      {y : Tensor ℚ s}, Tensor.mapM toRat? x = some y → ∀ c, some (flatOfSome ⟨s, y⟩) = some c →
      ∃ z : Tensor (ExecFloat (Configured.Family format code plan)) [c.shape],
        some (flatOfSome ⟨s, x⟩) = some ⟨c.shape, z⟩ ∧
          ∀ i, ExecFloat.Binary.isFinite (z.getScalar i) = true ∧ toReal (z.getScalar i) =
            (c.tensor.getScalar i : ℚ) := by
    intro s x y hxy c hc
    cases hc
    refine ⟨(flatOfSome ⟨s, x⟩).tensor, rfl, fun (i : Fin s.size) => ?_⟩
    have h1 : toRat? (x.getFlat i) = some (y.getFlat i) := by
      rw [Tensor.getFlat_eq_get, Tensor.getFlat_eq_get]
      exact Tensor.forall₂_iff.1 (Tensor.forall₂_of_mapM_eq_some hxy) _
    have h2 := getScalar_flatOfSome x i
    have h3 := getScalar_flatOfSome y i
    exact ⟨(congrArg _ h2).trans (Model.isFinite_of_toRat?_eq_some h1),
      (congrArg _ h2).trans ((ExecFloat.Binary.toReal_of_toRat?_eq_some h1).trans
        (congrArg _ h3.symm))⟩
  obtain ⟨⟨kind, s⟩, x⟩ := w
  cases kind with
  | scalar role =>
    cases role <;> obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1 h <;> exact key hy
  | _ => cases h; intro c hc; cases hc

/-- The values that a model reads exactly match it. -/
theorem ExactModel.matches_ofBinary? (hformat : format.isIEEE = true) (hρ : ρ.Covers format)
    {G : IR.Graph} {P : IR.Payload (ExecFloat (Configured.Family format code plan))}
    {inputs : List (ErasedValue (ExecFloat (Configured.Family format code plan)))} {M : ExactModel}
    (h : ExactModel.ofBinary? G P inputs = some M) :
    M.graph = G ∧ M.Matches (formatSemantics hformat hρ) P inputs := by
  obtain ⟨ps, hps, h⟩ := Option.bind_eq_some_iff.1 h
  cases h
  refine ⟨rfl, fun k v hv w hw => ?_, fun k v hv w hw => ?_⟩
  · dsimp only at hv
    rw [hw, Option.bind_some] at hv
    exact matches_rationalValue? hformat hρ hv
  · dsimp only at hv
    have h1 := List.forall₂_iff_get.1 (List.mapM_eq_some_iff_forall₂.1 hps)
    obtain ⟨hk, rfl⟩ := List.getElem?_eq_some_iff.1 hw
    obtain ⟨hk', rfl⟩ := List.getElem?_eq_some_iff.1 hv
    exact matches_rationalValue? hformat hρ (h1.2 k hk hk')

variable {G : IR.Graph} {P : IR.Payload (ExecFloat (Configured.Family format code plan))}
  {inputs rest : List (ErasedValue (ExecFloat (Configured.Family format code plan)))}
  {M : ExactModel} {scales : Scales} {d : VNNLib.Document} {prover : Prover} {ms : List (Array Int)}
  {s : Shape}
  {x : Tensor (ExecFloat (Configured.Family format code plan)) s}

/-- **An accepted property holds in the format.** Where `verify` gives margins for the format, no
finite input makes the output that the graph computes in the format unsafe: an evaluation of the
graph in the format, on an input with as many entries as the file declares, violates the formula of
the file at the exact values of the input and the output. Where the input could be unsafe with some
output, every entry of the output is finite. -/
theorem verify_sound_binary (hformat : format.isIEEE = true)
    (hM : ExactModel.ofBinary? G P inputs = some M)
    (h : verify (some format) M scales d prover = .ok ms) {t : Shape}
    {y : Tensor (ExecFloat (Configured.Family format code plan)) t}
    (hx : ∀ i, ExecFloat.Binary.isFinite (x.getFlat i) = true)
    (hrun : G.eval P (⟨.value s, x⟩ :: inputs) = .ok (⟨.value t, y⟩ :: rest))
    (hsize : s.size = d.inputs) :
    (∀ y', d.Holds (entries toReal x) y' → ∀ i, ExecFloat.Binary.isFinite (y.getFlat i) = true) ∧
      ¬d.Holds (entries toReal x) (entries toReal y) := by
  have hρ := Rounding.covers_ofFormat format scales.box
  obtain ⟨rfl, hP⟩ := ExactModel.matches_ofBinary? hformat hρ hM
  exact verify_sound (S := formatSemantics (plan := plan) (code := code) hformat hρ) h
    (.of_eval hP (fun _ _ h => by cases h) hrun) hx hsize

/-- **An accepted classification holds in the format.** Where the property at the input `x` calls
unsafe every output at which the class `c` is not strictly the largest, the `argmax` of the output
that the graph computes in the format is `c`. -/
theorem verify_argmax_binary (hformat : format.isIEEE = true)
    (hM : ExactModel.ofBinary? G P inputs = some M)
    (h : verify (some format) M scales d prover = .ok ms) {n : Nat}
    {y : Tensor (ExecFloat (Configured.Family format code plan)) [n]}
    (hx : ∀ i, ExecFloat.Binary.isFinite (x.getFlat i) = true)
    (hrun : G.eval P (⟨.value s, x⟩ :: inputs) = .ok (⟨.value [n], y⟩ :: rest))
    (hsize : s.size = d.inputs) {c : Fin n}
    (hclass : ∀ (y' : Nat → ℝ) (k : Fin n), k ≠ c → y' c ≤ y' k → d.Holds (entries toReal x) y') :
    (Tensor.argmax y ⟨0, Nat.one_pos⟩ false (Nat.zero_lt_of_lt c.isLt)).item = c := by
  obtain ⟨hfin, hsafe⟩ := verify_sound_binary hformat hM h hx hrun hsize
  by_cases hn : ∃ k : Fin n, k ≠ c
  · obtain ⟨k, hk⟩ := hn
    have hs : Shape.size [n] = n := Shape.size_vector n
    have hy : ∀ i : Fin n, y.getFlat (i.cast hs.symm) = y.getScalar i := fun i => by
      rw [Tensor.getFlat_eq_get]
      refine congrArg y (Prod.ext (Fin.ext ?_) rfl)
      simp [Shape.Coord.unlinearize, Shape.Coord.equivFin, finProdFinEquiv, Fin.divNat]
      rfl
    have hfin : ∀ i : Fin n, ExecFloat.Binary.isFinite (y.getScalar i) = true := fun i => by
      rw [← hy]
      exact hfin (fun _ => 0) (hclass _ k hk le_rfl) _
    have hent : ∀ i : Fin n, entries toReal y i = toReal (y.getScalar i) := fun i => by
      rw [← hy, entries, dite_eq_left (by rw [hs]; exact i.isLt)]
      rfl
    exact Classical.byContradiction fun hne => hsafe (hclass _ _ hne
      ((hent c).trans_le ((Roundoff.toReal_le_argmax y _ hfin c).trans_eq (hent _).symm)))
  · exact Classical.byContradiction fun hne => hn ⟨_, hne⟩

end Format

end TorchLean.Certificate.Branch
