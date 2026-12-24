/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Rational
public import TorchLean.Verify.CROWN.Op.Forward

/-!
# The forward passes at `ℚ`, read over `ℝ`

The forward passes on graphs of registered operators reassociate the scalar's own arithmetic, so
their soundness is proved over `ℝ` (`Op.runAlphaCROWN_encloses`, `Op.runForward_encloses`,
`Op.encloses_of_contained`). Over `ℚ` with the scoped exact instances every operation they use is
exact, and the cast to `ℝ` commutes with each of them: the step at a node over `ℚ`, read as reals,
is the step over `ℝ` on the real images of its tables (`alphaStep?_real`). The real image of a
payload is `realPayload`, of a box `realFlatBox`, of a flat tensor `realFlatTensor`, and of a slope
function on the chords `realChord`, its value at each rational and the identity elsewhere.

So the passes run exactly over `ℚ` on every graph, and their bounds, read as reals, enclose a
successful real run on the real payload: `runAlphaCROWN_encloses_rat` and
`runForward_encloses_rat`.
-/

@[expose] public section

namespace TorchLean.Certificate.Rational

open Tensor
open CROWN Graph
open CROWN.Op
open scoped RationalAlgebraic

noncomputable section

/-! ## Real images -/

/-- Both endpoints of a flat rational box, read as reals. -/
def realFlatBox (B : FlatBox ℚ) : FlatBox ℝ :=
  ⟨B.dim, realBox B.box⟩

/-- The entries of a flat rational tensor, read as reals. -/
def realFlatTensor (v : FlatTensor ℚ) : FlatTensor ℝ :=
  ⟨v.shape, realTensor v.tensor⟩

/-- The real payload of a rational payload: each constant read as reals
(`Op.Directed.realValue`). -/
def realPayload (P : IR.Payload ℚ) : IR.Payload ℝ where
  const? k := (P.const? k).map Op.Directed.realValue

/-- `realPayload P` holds the real value of each constant of `P`. -/
theorem realPayload_spec (P : IR.Payload ℚ) : Op.Directed.RealPayload (realPayload P) P :=
  fun _ => rfl

/-- A slope function on rationals read over the reals: its value at each rational, and the identity
at every other real. -/
def realChord (ρ : ℚ → ℚ) : ℝ → ℝ :=
  Function.extend (fun q : ℚ => (q : ℝ)) (fun q => (ρ q : ℝ)) id

/-- `realChord ρ` at a rational is the real of `ρ` there. -/
theorem realChord_cast (ρ : ℚ → ℚ) (q : ℚ) : realChord ρ q = (ρ q : ℝ) :=
  Rat.cast_injective.extend_apply _ _ q

/-- A slope function that keeps nonnegative rationals nonnegative, read over the reals, keeps
nonnegative reals nonnegative. -/
theorem chordNonneg_map {chord : Option (ℚ → ℚ)}
    (h : ∀ ρ ∈ chord, ∀ s : ℚ, 0 ≤ s → 0 ≤ ρ s) : ReLU.ChordNonneg (chord.map realChord) := by
  intro ρR hρR s hs
  obtain ⟨ρ, hρ, rfl⟩ := Option.mem_map.mp hρR
  by_cases hq : ∃ q : ℚ, (q : ℝ) = s
  · obtain ⟨q, rfl⟩ := hq
    rw [realChord_cast]
    exact_mod_cast h ρ hρ q (by exact_mod_cast hs)
  · unfold realChord
    rw [Function.extend_apply' _ _ _ hq]
    exact hs

/-! ## The arithmetic of the forward rules -/

/-- `realAffine` commutes with `Linear.castOutput`. -/
theorem realAffine_castOutput {n m m' : Nat} (h : m = m') (a : Linear ℚ n m) :
    realAffine (Linear.castOutput h a) = Linear.castOutput h (realAffine a) := by
  subst h
  rfl

/-- `realTensor` commutes with `Tensor.castDim`. -/
theorem realTensor_castDim {n n' : Nat} (h : n = n') (x : Tensor ℚ [n]) :
    realTensor (Tensor.castDim h x) = Tensor.castDim h (realTensor x) := by
  subst h
  rfl

/-- A cast slope function at a rational chord slope: `realRelax` commutes with `ReLU.chordUpper`. -/
theorem realRelax_chordUpper (l u s : ℚ) :
    realRelax (ReLU.chordUpper l u s) = ReLU.chordUpper (l : ℝ) u s := by
  simp only [realRelax, ReLU.chordUpper, BoundOps.subUp, BoundOps.mulDown, Rat.cast_max,
    Rat.cast_sub, Rat.cast_mul, Rat.cast_zero]

/-- `realRelax` commutes with the chord relaxation of every phase, the slope function read over the
reals (`realChord`). -/
theorem realRelax_phaseChordUpperScalar (ρ : ℚ → ℚ) (l u : ℚ) (ph : ReLU.Phase) :
    realRelax (ReLU.phaseChordUpperScalar ρ l u ph) =
      ReLU.phaseChordUpperScalar (realChord ρ) (l : ℝ) u ph := by
  cases ph
  · simp [ReLU.phaseChordUpperScalar, realRelax]
  · have hs : ((ReLU.relaxUpperScalar l u).slope : ℝ) = (ReLU.relaxUpperScalar (l : ℝ) u).slope :=
      congrArg ReLU.Relaxation.slope (realRelax_relaxUpperScalar l u)
    simp only [ReLU.phaseChordUpperScalar, realRelax_chordUpper, ← hs, realChord_cast]
  · simp [ReLU.phaseChordUpperScalar, realRelax]

/-- `realRelax` commutes with `ReLU.upperVector`, the slope function read over the reals. -/
theorem map_realRelax_upperVector (chord : Option (ℚ → ℚ)) {n : Nat} (lo hi : Tensor ℚ [n])
    (ph : Tensor ReLU.Phase [n]) :
    Tensor.map realRelax (ReLU.upperVector chord lo hi ph) =
      ReLU.upperVector (chord.map realChord) (realTensor lo) (realTensor hi) ph := by
  cases chord with
  | none => exact map_realRelax_phaseRelaxUpperVector lo hi ph
  | some ρ =>
      apply Tensor.ext_vector
      intro i
      simp [ReLU.upperVector, realRelax_phaseChordUpperScalar]

/-- `realTensor` commutes with `ReLU.defaultAlphaVector`. -/
theorem realTensor_defaultAlphaVector {n : Nat} (lo hi : Tensor ℚ [n]) :
    realTensor (ReLU.defaultAlphaVector lo hi) =
      ReLU.defaultAlphaVector (realTensor lo) (realTensor hi) := by
  apply Tensor.ext_vector
  intro i
  by_cases h : hi.getScalar i > -lo.getScalar i
  · have h' : ((hi.getScalar i : ℚ) : ℝ) > -((lo.getScalar i : ℚ) : ℝ) := by exact_mod_cast h
    simp [ReLU.defaultAlphaVector, h, h']
  · have h' : ¬ ((hi.getScalar i : ℚ) : ℝ) > -((lo.getScalar i : ℚ) : ℝ) := by exact_mod_cast h
    simp [ReLU.defaultAlphaVector, h, h']

/-- The comparison `Context.isAtMost` of two rationals is that of their reals. -/
theorem isAtMost_cast (a b : ℚ) :
    Context.isAtMost (a : ℝ) (b : ℝ) = Context.isAtMost a b := by
  rw [Bool.eq_iff_iff, Context.isAtMost_iff, Context.isAtMost_iff]
  exact Rat.cast_le

/-- `ReLU.slopes?` over the real images of the slopes and the box is the real image of its result
over `ℚ`. -/
theorem slopes?_real (alpha : Array (Option (FlatTensor ℚ))) (id : Nat) (preB : FlatBox ℚ) :
    ReLU.slopes? (alpha.map (·.map realFlatTensor)) id (realFlatBox preB) =
      (ReLU.slopes? alpha id preB).map realTensor := by
  unfold ReLU.slopes?
  simp only [Array.getElem?_map]
  cases h : (alpha[id]?) with
  | none => simp [realFlatBox, realBox, realTensor_defaultAlphaVector]
  | some a =>
    cases a with
    | none => simp [realFlatBox, realBox, realTensor_defaultAlphaVector]
    | some αv =>
      simp only [Option.map_some, Option.join_some]
      by_cases hα : αv.shape = preB.dim
      · have hα' : (realFlatTensor αv).shape = (realFlatBox preB).dim := hα
        rw [dite_eq_left hα', dite_eq_left hα]
        have hall : ((List.finRange (realFlatTensor αv).shape).all fun i =>
            Context.isAtMost 0 ((realFlatTensor αv).tensor.getScalar i) &&
              Context.isAtMost ((realFlatTensor αv).tensor.getScalar i) 1) =
            ((List.finRange αv.shape).all fun i =>
              Context.isAtMost 0 (αv.tensor.getScalar i) &&
                Context.isAtMost (αv.tensor.getScalar i) 1) := by
          simp only [realFlatTensor, realTensor_getScalar]
          congr 1
          funext i
          rw [← Rat.cast_zero, ← Rat.cast_one, isAtMost_cast, isAtMost_cast]
        rw [hall]
        split <;> simp only [Option.map_some, Option.map_none, realFlatTensor,
          realTensor_castDim] <;> rfl
      · have hα' : ¬ (realFlatTensor αv).shape = (realFlatBox preB).dim := hα
        rw [dite_eq_right hα', dite_eq_right hα]
        rfl

/-- `ReLU.phaseConsistentScalar?` of two rationals is that of their reals. -/
theorem phaseConsistentScalar?_cast (l u : ℚ) (ph : ReLU.Phase) :
    ReLU.phaseConsistentScalar? (l : ℝ) u ph = ReLU.phaseConsistentScalar? l u ph := by
  cases ph <;>
    simp only [ReLU.phaseConsistentScalar?, ← Rat.cast_zero (α := ℝ), isAtMost_cast]

/-- `ReLU.phases?` over the real image of the box is its result over `ℚ`. -/
theorem phases?_real (phases : Array (Option (Array ReLU.Phase))) (id : Nat) (preB : FlatBox ℚ) :
    ReLU.phases? phases id (realFlatBox preB) = ReLU.phases? phases id preB := by
  unfold ReLU.phases?
  cases (phases[id]?).join with
  | none => rfl
  | some p =>
    simp only [realFlatBox, realBox, realTensor_getScalar, phaseConsistentScalar?_cast]

/-- `realAffineBounds` of the forward ReLU bounds is the forward ReLU bounds of the real images. -/
theorem reluBounds?_real (chord : Option (ℚ → ℚ)) (alpha : Array (Option (FlatTensor ℚ)))
    (phases : Array (Option (Array ReLU.Phase))) (id : Nat) (xin : FlatAffineBounds ℚ)
    (preB : FlatBox ℚ) :
    (reluBounds? chord alpha phases id xin preB).map realAffineBounds =
      reluBounds? (chord.map realChord) (alpha.map (·.map realFlatTensor)) phases id
        (realAffineBounds xin) (realFlatBox preB) := by
  unfold reluBounds?
  by_cases hout : xin.outDim = preB.dim
  · have hout' : (realAffineBounds xin).outDim = (realFlatBox preB).dim := hout
    rw [dite_eq_left hout, dite_eq_left hout', slopes?_real, phases?_real]
    cases ReLU.slopes? alpha id preB with
    | none => rfl
    | some αt =>
      cases ReLU.phases? phases id preB with
      | none => rfl
      | some ph =>
        simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, Option.map_some]
        congr 1
        simp only [realAffineBounds, realAffine_propagate, realAffine_castOutput,
          map_realRelax_phaseRelaxLowerVector, map_realRelax_upperVector, realFlatBox, realBox]
  · have hout' : ¬ (realAffineBounds xin).outDim = (realFlatBox preB).dim := hout
    rw [dite_eq_right hout, dite_eq_right hout']
    rfl

/-- `realAffine` commutes with `FlatAffineBounds.rowForm`. -/
theorem realAffine_rowForm {inDim rows n : Nat} (aff : Linear ℚ inDim (rows * n)) (r : Fin rows) :
    realAffine (FlatAffineBounds.rowForm aff r) = FlatAffineBounds.rowForm (realAffine aff) r := by
  simp only [FlatAffineBounds.rowForm, realAffine_eq]
  congr 1
  · apply Tensor.ext
    rintro ⟨j, k, ⟨⟩⟩
    simp [realTensor, Tensor.map_apply]
  · apply Tensor.ext_vector
    intro j
    simp

/-- `realAffine` commutes with `FlatAffineBounds.ofRowForms`. -/
theorem realAffine_ofRowForms {inDim rows m : Nat} (form : Fin rows → Linear ℚ inDim m) :
    realAffine (FlatAffineBounds.ofRowForms form) =
      FlatAffineBounds.ofRowForms fun r => realAffine (form r) := by
  simp only [FlatAffineBounds.ofRowForms, realAffine_eq]
  congr 1
  · apply Tensor.ext
    rintro ⟨k, j, ⟨⟩⟩
    simp [realTensor, Tensor.map_apply]
  · apply Tensor.ext_vector
    intro k
    simp

/-- `realAffineBounds` commutes with `FlatAffineBounds.linearRows`. -/
theorem realAffineBounds_linearRows {n m : Nat} (rows : Nat) (W : Tensor ℚ [m, n])
    (b : Tensor ℚ [m]) (xB : FlatAffineBounds ℚ) (hout : xB.outDim = rows * n) :
    realAffineBounds (FlatAffineBounds.linearRows rows W b xB hout) =
      FlatAffineBounds.linearRows rows (realTensor W) (realTensor b) (realAffineBounds xB)
        hout := by
  have hrow (r : Fin rows) :
      realAffineBounds (FlatAffineBounds.row xB hout r) =
        FlatAffineBounds.row (realAffineBounds xB) hout r := by
    simp only [FlatAffineBounds.row, realAffineBounds, realAffine_rowForm, realAffine_castOutput]
  have hlin (r : Fin rows) :
      (⟨realAffine (FlatAffineBounds.linearRow W b xB hout r).lo,
          realAffine (FlatAffineBounds.linearRow W b xB hout r).hi⟩ :
          AffineBounds ℝ xB.inDim m) =
        FlatAffineBounds.linearRow (realTensor W) (realTensor b) (realAffineBounds xB) hout r := by
    have h := realAffineBounds_linear W b (FlatAffineBounds.row xB hout r) rfl
    simp only [hrow] at h
    injection h with _ _ h
  unfold FlatAffineBounds.linearRows
  simp only [Array.getElem_ofFn, realAffineBounds, realAffine_ofRowForms, Fin.eta]
  congr 3 <;> funext r
  · exact congrArg AffineBounds.lo (hlin r)
  · exact congrArg AffineBounds.hi (hlin r)

/-- `realTensor` of the 0/1 fiber matrix `sumMatrix` over `ℚ` is the matrix over `ℝ`. -/
theorem realTensor_sumMatrix {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool) :
    realTensor (sumMatrix (α := ℚ) dims keepdim) = sumMatrix (α := ℝ) dims keepdim := by
  apply Tensor.ext
  rintro ⟨o, j, ⟨⟩⟩
  simp only [realTensor, Tensor.map_apply, sumMatrix, Tensor.stackLeading, Tensor.scalar,
    Tensor.get_ofCoordFn]
  split <;> simp

/-! ## Graph lookups -/

/-- `Op.Directed.realCarrier` at a value port is `realTensor`. -/
theorem realCarrier_value (s : Shape) (x : Tensor ℚ s) :
    Op.Directed.realCarrier (.value s) x = realTensor x :=
  rfl

/-- The flat tensor of a real value is the real image of the flat tensor of the value. -/
theorem flatOf_realValue (w : ErasedValue ℚ) :
    flatOf (Op.Directed.realValue w) = (flatOf w).map realFlatTensor := by
  obtain ⟨⟨kind, s⟩, x⟩ := w
  rcases kind with role | _ | _ | _ <;> (try cases role) <;>
    simp [flatOf, Op.Directed.realValue, Op.Directed.realCarrier, realFlatTensor, realTensor,
      Tensor.map_reshape] <;> rfl

/-- A constant node of the real payload holds the real value of the rational constant. -/
theorem constValue?_realPayload (G : IR.Graph) (P : IR.Payload ℚ) (id : Nat) :
    constValue? G (realPayload P) id = (constValue? G P id).map Op.Directed.realValue :=
  Op.Directed.constValue?_real (realPayload_spec P) id

/-- A constant that a reference names reads, in the real payload, the real carrier of the rational
constant. -/
theorem constAt?_realPayload (G : IR.Graph) (P : IR.Payload ℚ) (r : IR.Ref) (p : Port) :
    constAt? G (realPayload P) r p = (constAt? G P r p).map (Op.Directed.realCarrier p) := by
  unfold constAt?
  split
  · rw [constValue?_realPayload]
    cases constValue? G P r.node with
    | none => rfl
    | some v =>
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some,
        Op.Directed.read_realValue]
      cases p.read v <;> rfl
  · rfl

/-- The real image of a table of optional entries. -/
abbrev realTable {β γ : Type} (f : β → γ) (a : Array (Option β)) : Array (Option γ) :=
  a.map (·.map f)

/-- An entry of a real image is the real image of the entry. -/
theorem join_realTable {β γ : Type} (f : β → γ) (a : Array (Option β)) (i : Nat) :
    ((realTable f a)[i]?).join = ((a[i]?).join).map f := by
  simp only [realTable, Array.getElem?_map]
  cases a[i]? with
  | none => rfl
  | some x => cases x <;> rfl

/-- `box?` of a real image is the real image of `box?`. -/
theorem box?_realTable {β γ : Type} (f : β → γ) (a : Array (Option β)) (r : IR.Ref) :
    box? (realTable f a) r = (box? a r).map f := by
  unfold box?
  split
  · exact join_realTable f a r.node
  · rfl

/-- `boxBounds?` of the real image of a box table is the real image of `boxBounds?`. -/
theorem boxBounds?_real (ibp : Array (Option (FlatBox ℚ))) (ctx : AffineContext) (id : Nat) :
    (boxBounds? ibp ctx id).map realAffineBounds =
      boxBounds? (realTable realFlatBox ibp) ctx id := by
  unfold boxBounds?
  rw [join_realTable]
  cases (ibp[id]?).join with
  | none => rfl
  | some B =>
    simp only [Option.map_some, realAffineBounds_const]
    rfl

/-! ## The forward step -/

/-- The real images of the tables the forward step reads. -/
abbrev realBoxes (ibp : Array (Option (FlatBox ℚ))) : Array (Option (FlatBox ℝ)) :=
  realTable realFlatBox ibp

/-- The rule of the forward pass at an operator node over `ℚ`, read as reals, is the rule over `ℝ`
on the real images of the payload, the boxes, the slopes, the chord slopes and the bounds. -/
theorem alphaRule?_real (G : IR.Graph) (P : IR.Payload ℚ) (ibp : Array (Option (FlatBox ℚ)))
    (alpha : Array (Option (FlatTensor ℚ))) (phases : Array (Option (Array ReLU.Phase)))
    (chord : Option (ℚ → ℚ)) (cert : Array (Option (FlatAffineBounds ℚ))) (ctx : AffineContext)
    (id : Nat) (o : IR.Operator) (refs : List IR.Ref) :
    (alphaRule? G P ibp alpha phases chord cert ctx id o refs).map realAffineBounds =
      alphaRule? G (realPayload P) (realBoxes ibp) (realTable realFlatTensor alpha) phases
        (chord.map realChord) (realTable realAffineBounds cert) ctx id o refs := by
  have hfallback := boxBounds?_real ibp ctx id
  obtain ⟨ins, outs, op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›)
  case matmul => rfl
  case custom => rfl
  case detach s =>
    rcases refs with _ | ⟨r, _ | ⟨_, _⟩⟩
    · exact hfallback
    · exact (join_realTable realAffineBounds cert r.node).symm
    · exact hfallback
  case reshape s t hst =>
    rcases refs with _ | ⟨r, _ | ⟨_, _⟩⟩
    · exact hfallback
    · simp only [alphaRule?, Option.bind_eq_bind, join_realTable]
      cases (cert[r.node]?).join with
      | none => rfl
      | some xin =>
        simp only [Option.map_some, Option.bind_some]
        by_cases hout : xin.outDim = t.size
        · have hout' : (realAffineBounds xin).outDim = t.size := hout
          rw [dite_eq_left hout, dite_eq_left hout']
          simp only [Option.map_some, realAffineBounds, realAffine_castOutput]
        · have hout' : ¬ (realAffineBounds xin).outDim = t.size := hout
          rw [dite_eq_right hout, dite_eq_right hout']
          rfl
    · exact hfallback
  case relu s =>
    rcases refs with _ | ⟨r, _ | ⟨_, _⟩⟩
    · exact hfallback
    · simp only [alphaRule?, Option.bind_eq_bind, join_realTable, box?_realTable]
      cases (cert[r.node]?).join with
      | none => rfl
      | some xin =>
        cases box? ibp r with
        | none => rfl
        | some preB =>
          simp only [Option.map_some, Option.bind_some]
          exact reluBounds?_real chord alpha phases id xin preB
    · exact hfallback
  case linear L n m order =>
    cases order
    case pairwise | blocked | ofTree | split | stride | halving | reverse | grid =>
      rcases refs with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _⟩⟩⟩⟩ <;> exact hfallback
    rcases refs with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _⟩⟩⟩⟩
    · exact hfallback
    · exact hfallback
    · exact hfallback
    · rename_i rW rb rx
      simp only [alphaRule?, Option.bind_eq_bind, constAt?_realPayload, join_realTable]
      cases constAt? G P rW (.value [m, n]) with
      | none => rfl
      | some W =>
        cases constAt? G P rb (.value [m]) with
        | none => rfl
        | some b =>
          cases (cert[rx.node]?).join with
          | none => rfl
          | some xin =>
            simp only [Option.map_some, Option.bind_some, realCarrier_value]
            by_cases hout : xin.outDim = L.size * n
            · have hout' : (realAffineBounds xin).outDim = L.size * n := hout
              rw [dite_eq_left hout, dite_eq_left hout']
              simp only [Option.map_some, realAffineBounds_linearRows]
            · have hout' : ¬ (realAffineBounds xin).outDim = L.size * n := hout
              rw [dite_eq_right hout, dite_eq_right hout']
              rfl
    · exact hfallback
  case reduce s rop dims keepdim hop order =>
    cases order
    case pairwise | blocked | ofTree | split | stride | halving | reverse | grid =>
      cases rop <;> rcases refs with _ | ⟨_, _ | ⟨_, _⟩⟩ <;> exact hfallback
    cases rop <;> rcases refs with _ | ⟨r, _ | ⟨_, _⟩⟩
    all_goals try exact hfallback
    simp only [alphaRule?, Option.bind_eq_bind, join_realTable]
    cases (cert[r.node]?).join with
    | none => rfl
    | some xin =>
      simp only [Option.map_some, Option.bind_some]
      by_cases hn : xin.outDim = s.size
      · have hn' : (realAffineBounds xin).outDim = s.size := hn
        rw [dite_eq_left hn, dite_eq_left hn']
        simp only [Option.map_some, realAffineBounds_linear, realTensor_sumMatrix,
          realTensor_full, Rat.cast_zero]
      · have hn' : ¬ (realAffineBounds xin).outDim = s.size := hn
        rw [dite_eq_right hn, dite_eq_right hn']
        exact hfallback
  all_goals
    rcases refs with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _⟩⟩⟩⟩ <;> exact hfallback

/-- The forward step at a node over `ℚ`, read as reals, is the step over `ℝ` on the real images of
the payload, the boxes, the slopes, the chord slopes and the bounds. -/
theorem alphaStep?_real (G : IR.Graph) (P : IR.Payload ℚ) (ibp : Array (Option (FlatBox ℚ)))
    (alpha : Array (Option (FlatTensor ℚ))) (phases : Array (Option (Array ReLU.Phase)))
    (chord : Option (ℚ → ℚ)) (cert : Array (Option (FlatAffineBounds ℚ))) (ctx : AffineContext)
    (id : Nat) :
    (alphaStep? G P ibp alpha phases chord cert ctx id).map realAffineBounds =
      alphaStep? G (realPayload P) (realBoxes ibp) (realTable realFlatTensor alpha) phases
        (chord.map realChord) (realTable realAffineBounds cert) ctx id := by
  unfold alphaStep?
  cases G.nodes[id]? with
  | none => rfl
  | some node =>
    cases node with
    | input k p =>
        simp only
        split
        · simp only [Option.map_some, realAffineBounds_identity]
        · rfl
    | const p =>
        simp only [constValue?_realPayload]
        cases constValue? G P id with
        | none => rfl
        | some w =>
          simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, flatOf_realValue]
          cases flatOf w with
          | none => rfl
          | some v =>
            simp only [Option.map_some, realAffineBounds_const, realFlatTensor]
    | op o refs =>
        simp only
        split
        · exact alphaRule?_real G P ibp alpha phases chord cert ctx id o refs.toList
        · rfl

/-! ## Boxes from the forms, and the passes -/

/-- The real of an endpoint of an intersection of rational boxes is the endpoint of the
intersection of their reals: rationals and reals have no NaN, and the IEEE extrema are exact. -/
theorem cast_meet_endpoint (lower : Bool) (a b : ℚ) :
    ((FlatBox.Combine.meet.endpoint (if lower then Context.minimum else Context.maximum)
        (if lower then Context.maximum else Context.minimum) a b : ℚ) : ℝ) =
      FlatBox.Combine.meet.endpoint (if lower then Context.minimum else Context.maximum)
        (if lower then Context.maximum else Context.minimum) (a : ℝ) b := by
  cases lower <;>
    simp [FlatBox.Combine.endpoint, Algebraic.isNaN, cast_maximum, cast_minimum]

/-- `Box.isOrdered` of the reals of two rational tensors is that of the tensors. -/
theorem isOrdered_realTensor {d : Nat} (a b : Tensor ℚ [d]) :
    Box.isOrdered (realTensor a) (realTensor b) = Box.isOrdered a b := by
  simp only [Box.isOrdered, Tensor.le, Tensor.all]
  congr 1
  apply Tensor.ext_vector
  intro i
  simp [Tensor.getScalar_zipWith, isAtMost_cast]

/-- `realFlatBox` commutes with the intersection of two boxes (`FlatBox.combine .meet`). -/
theorem combine_meet_real (J B : FlatBox ℚ) :
    (J.combine .meet B).map realFlatBox = (realFlatBox J).combine .meet (realFlatBox B) := by
  obtain ⟨d, lo, hi⟩ := J
  obtain ⟨d', lo', hi'⟩ := B
  unfold FlatBox.combine
  by_cases h : d' = d
  · have h' : (realFlatBox ⟨d', lo', hi'⟩).dim = (realFlatBox ⟨d, lo, hi⟩).dim := h
    rw [dite_eq_left h, dite_eq_left h']
    let L := Tensor.ofFn fun i => FlatBox.Combine.meet.endpoint Context.minimum Context.maximum
      (lo.getScalar i) (lo'.getScalar (Fin.cast h.symm i))
    let H := Tensor.ofFn fun i => FlatBox.Combine.meet.endpoint Context.maximum Context.minimum
      (hi.getScalar i) (hi'.getScalar (Fin.cast h.symm i))
    let L' := Tensor.ofFn fun i => FlatBox.Combine.meet.endpoint Context.minimum Context.maximum
      ((realTensor lo).getScalar i) ((realTensor lo').getScalar (Fin.cast h.symm i))
    let H' := Tensor.ofFn fun i => FlatBox.Combine.meet.endpoint Context.maximum Context.minimum
      ((realTensor hi).getScalar i) ((realTensor hi').getScalar (Fin.cast h.symm i))
    show Except.map realFlatBox
        (if Box.isOrdered L H then .ok ⟨d, ⟨L, H⟩⟩ else .error FlatBox.CombineError.unordered) =
      (if Box.isOrdered L' H' then .ok ⟨d, ⟨L', H'⟩⟩ else .error FlatBox.CombineError.unordered)
    have hL : realTensor L = L' := by
      apply Tensor.ext_vector
      intro i
      simpa [L, L'] using cast_meet_endpoint true (lo.getScalar i)
        (lo'.getScalar (Fin.cast h.symm i))
    have hH : realTensor H = H' := by
      apply Tensor.ext_vector
      intro i
      simpa [H, H'] using cast_meet_endpoint false (hi.getScalar i)
        (hi'.getScalar (Fin.cast h.symm i))
    rw [← hL, ← hH, isOrdered_realTensor]
    split <;> rfl
  · have h' : ¬ (realFlatBox ⟨d', lo', hi'⟩).dim = (realFlatBox ⟨d, lo, hi⟩).dim := h
    rw [dite_eq_right h, dite_eq_right h']
    rfl

/-- `realFlatBox` commutes with `Op.meetOption`. -/
theorem realFlatBox_meetOption (I : Option (FlatBox ℚ)) (B : FlatBox ℚ) :
    realFlatBox (meetOption I B) = meetOption (I.map realFlatBox) (realFlatBox B) := by
  cases I with
  | none => rfl
  | some J =>
    simp only [meetOption, Option.map_some]
    rw [← combine_meet_real]
    cases J.combine .meet B <;> rfl

/-- `realBox` commutes with the evaluation of affine bounds on a box. -/
theorem realBox_evalOnFlatBox (b : FlatAffineBounds ℚ) (xB : FlatBox ℚ) (h : xB.dim = b.inDim) :
    realBox (b.evalOnFlatBox xB h) = (realAffineBounds b).evalOnFlatBox (realFlatBox xB) h := by
  obtain ⟨n, m, lo, hi⟩ := b
  obtain ⟨d, box⟩ := xB
  change d = n at h
  subst h
  simp only [FlatAffineBounds.evalOnFlatBox, AffineBounds.evalOnBox, Linear.evalOnBox,
    FlatBox.cast, realAffineBounds, realFlatBox]
  have hl := realBox_linear lo.weight (box.cast rfl) (Box.point lo.bias)
  have hh := realBox_linear hi.weight (box.cast rfl) (Box.point hi.bias)
  simp only [realBox, Box.point, Box.cast_rfl] at hl hh ⊢
  rw [Box.mk.injEq] at hl hh
  simp only [realAffine_eq]
  exact congrArg₂ Box.mk hl.1 hh.2

/-- `realFlatBox` commutes with `Op.concretize`. -/
theorem concretize_real (ibp : Array (Option (FlatBox ℚ)))
    (prev : Array (Option (FlatAffineBounds ℚ))) (xB : FlatBox ℚ) :
    realBoxes (concretize ibp prev xB) =
      concretize (realBoxes ibp) (realTable realAffineBounds prev) (realFlatBox xB) := by
  apply Array.ext
  · simp [realBoxes, realTable, concretize]
  · intro j h₁ h₂
    have hprev := join_realTable realAffineBounds prev j
    have hibp := join_realTable realFlatBox ibp j
    simp only [realTable] at hprev hibp
    simp only [realBoxes, realTable, concretize, Array.getElem_map, Array.getElem_ofFn, hprev,
      hibp]
    cases (prev[j]?).join with
    | none => rfl
    | some b =>
      simp only [Option.map_some]
      by_cases h : xB.dim = b.inDim
      · have h' : (realFlatBox xB).dim = (realAffineBounds b).inDim := h
        rw [dite_eq_left h, dite_eq_left h']
        simp only [Option.map_some, realFlatBox_meetOption]
        congr 2
        simp only [realFlatBox, realBox_evalOnFlatBox]
        rfl
      · have h' : ¬ (realFlatBox xB).dim = (realAffineBounds b).inDim := h
        rw [dite_eq_right h, dite_eq_right h']

/-- A table computed node by node from its own earlier entries maps to the table of a step that
maps the way the entries do. -/
theorem realTable_tabulate {β γ : Type} (f : β → γ) {step : Array (Option β) → Nat → Option β}
    {step' : Array (Option γ) → Nat → Option γ}
    (h : ∀ prev id, (step prev id).map f = step' (realTable f prev) id) :
    ∀ k, realTable f (tabulate step k) = tabulate step' k
  | 0 => by simp [tabulate, realTable]
  | k + 1 => by
      simp only [tabulate, realTable, Array.map_push]
      rw [← realTable_tabulate f h k]
      exact congrArg _ (h _ _)

/-- The forward pass with intermediate bounds over `ℚ`, read as reals, is the pass over `ℝ` on the
real images of its arguments. -/
theorem runForward_real (G : IR.Graph) (P : IR.Payload ℚ) (ibp : Array (Option (FlatBox ℚ)))
    (alpha : Array (Option (FlatTensor ℚ))) (phases : Array (Option (Array ReLU.Phase)))
    (chord : Option (ℚ → ℚ)) (ctx : AffineContext) (xB : FlatBox ℚ) :
    realTable realAffineBounds (runForward (context := inferInstance) G P ibp alpha phases chord
        ctx xB) =
      runForward (context := inferInstance) G (realPayload P) (realBoxes ibp)
        (realTable realFlatTensor alpha) phases (chord.map realChord) ctx (realFlatBox xB) := by
  unfold runForward
  refine realTable_tabulate realAffineBounds (fun prev id => ?_) _
  rw [alphaStep?_real, concretize_real]

/-- The phases the interval table justifies over `ℚ` are those of its real image. -/
theorem inferredPhases_real (G : IR.Graph) (ibp : Array (Option (FlatBox ℚ))) :
    inferredPhases G (realBoxes ibp) = inferredPhases G ibp := by
  unfold inferredPhases
  congr 1
  funext id
  simp only [box?_realTable, Option.map_map]
  split
  · split
    · congr 1
      funext B
      simp only [Function.comp_apply, realFlatBox, realBox, realTensor_getScalar]
      congr 1
      funext i
      simp only [ReLU.Phase.ofBounds]
      split_ifs <;> first | rfl | (exfalso; simp_all)
    · rfl
  · rfl

/-- The α-CROWN forward pass over `ℚ`, read as reals, is the pass over `ℝ` on the real images of the
payload and the interval table. -/
theorem runAlphaCROWN_real (G : IR.Graph) (P : IR.Payload ℚ) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox ℚ))) :
    realTable realAffineBounds (runAlphaCROWN (context := inferInstance) G P ctx ibp) =
      runAlphaCROWN (context := inferInstance) G (realPayload P) ctx (realBoxes ibp) := by
  unfold runAlphaCROWN
  refine realTable_tabulate realAffineBounds (fun prev id => ?_) _
  rw [alphaStep?_real, inferredPhases_real]
  simp [realTable, Array.map_replicate]

/-! ## Soundness over `ℚ` -/

/-- An entry of `realTable f a` read by `getElem!` is the image of the entry. -/
theorem getElem!_realTable {β γ : Type} (f : β → γ) (a : Array (Option β)) (i : Nat) :
    (realTable f a)[i]! = (a[i]!).map f := by
  by_cases h : i < a.size
  · rw [getElem!_pos (realTable f a) i (by simpa [realTable] using h), getElem!_pos a i h]
    simp [realTable]
  · rw [getElem!_neg (realTable f a) i (by simpa [realTable] using h), getElem!_neg a i h]
    rfl

/-- The real image of a flat rational box encloses `f` exactly when the box, read through the
lawful rational dictionary, does. -/
theorem rowEncloses_realFlatBox (B : FlatBox ℚ) (n : Nat) (f : Nat → ℝ) :
    Directed.RowEncloses (realFlatBox B) n f ↔ Directed.RowEncloses B n f := by
  obtain ⟨d, lo, hi⟩ := B
  simp only [Directed.RowEncloses, realFlatBox, realBox, realTensor]
  have hlo := fun i : Nat => Directed.getAtOrZero_map_toReal (α := ℚ) lo [i]
  have hhi := fun i : Nat => Directed.getAtOrZero_map_toReal (α := ℚ) hi [i]
  constructor <;> rintro ⟨hd, h⟩ <;> refine ⟨hd, fun i => ?_⟩ <;> have := h i <;>
    simp_all [LawfulBoundOps.toReal]

/-- Every bound of the α-CROWN forward pass over `ℚ`, read as reals, encloses at `x` the flat
value of its node in a successful real run on the real payload, when the boxes of the interval
table enclose the run and the designated input has flat value `x`. -/
theorem runAlphaCROWN_encloses_rat (G : IR.Graph) (P : IR.Payload ℚ) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox ℚ))) (x : Tensor ℝ [ctx.inputDim])
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℚ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Op.Directed.Encloses B v)
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run (realPayload P) inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℚ) (v : FlatTensor ℝ),
      (runAlphaCROWN (context := inferInstance) G P ctx ibp)[id]! = some b →
      runValue? values id = some v → EnclosesAtInput ctx x (realAffineBounds b) v := by
  intro id b v hb hv
  refine runAlphaCROWN_encloses G (realPayload P) ctx (realBoxes ibp) x inputs values
    (fun j B w hB hw => ?_) hx hrun id (realAffineBounds b) v ?_ hv
  · rw [join_realTable] at hB
    obtain ⟨B', hB', rfl⟩ := Option.map_eq_some_iff.mp hB
    exact (rowEncloses_realFlatBox B' _ _).mpr (hibp j B' w hB' hw)
  · rw [← runAlphaCROWN_real, getElem!_realTable, hb]
    rfl

/-- Every bound of the forward pass with intermediate bounds over `ℚ` (`Op.runForward`), read as
reals, encloses at `x` the flat value of its node in a successful real run on the real payload,
when the boxes of `ibp` enclose the run, `xB` encloses `x`, the designated input has flat value `x`
and every slope function of `chord` keeps nonnegative slopes nonnegative. -/
theorem runForward_encloses_rat (G : IR.Graph) (P : IR.Payload ℚ)
    (ibp : Array (Option (FlatBox ℚ))) (alpha : Array (Option (FlatTensor ℚ)))
    (phases : Array (Option (Array ReLU.Phase))) {chord : Option (ℚ → ℚ)}
    (hchord : ∀ ρ ∈ chord, ∀ s : ℚ, 0 ≤ s → 0 ≤ ρ s) (ctx : AffineContext)
    (x : Tensor ℝ [ctx.inputDim]) (xB : FlatBox ℚ)
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℚ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Op.Directed.Encloses B v)
    (hxB : Directed.RowEncloses xB ctx.inputDim fun i => getAtOrZero x [i])
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
      runValue? values ctx.inputId = some v →
        ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run (realPayload P) inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℚ) (v : FlatTensor ℝ),
      ((runForward (context := inferInstance) G P ibp alpha phases chord ctx xB)[id]?).join =
        some b →
      runValue? values id = some v → EnclosesAtInput ctx x (realAffineBounds b) v := by
  intro id b v hb hv
  refine runForward_encloses G (realPayload P) (realBoxes ibp) (realTable realFlatTensor alpha)
    phases (chordNonneg_map hchord) ctx x (realFlatBox xB) inputs values
    (fun j B w hB hw => ?_) ((rowEncloses_realFlatBox xB _ _).mpr hxB) hx hrun id
    (realAffineBounds b) v ?_ hv
  · rw [join_realTable] at hB
    obtain ⟨B', hB', rfl⟩ := Option.map_eq_some_iff.mp hB
    exact (rowEncloses_realFlatBox B' _ _).mpr (hibp j B' w hB' hw)
  · rw [← runForward_real, join_realTable, hb]
    rfl

end

end TorchLean.Certificate.Rational
