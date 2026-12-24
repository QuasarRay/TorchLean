/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Rational.Check
public import TorchLean.Verify.Monotonicity.Graph
public import TorchLean.Verify.Tensor
public import TorchLean.NN.Sequential
public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.NN.Sequential.Composition
public import TorchLean.Tensor.Tactic.Verify
public import TorchLean.Verify.CROWN.FlatBox.Affine.Real
public import TorchLean.Verify.CROWN.FlatBox.Real

/-!
# Exact CROWN output-query checks

`CROWNQuery.check` bounds a dense/ReLU network over an input box in exact rational arithmetic and
checks strict or non-strict output inequalities against the bounds of its output. The bounds come
from the forward pass on graphs of registered operators with intermediate bounds from its own forms
(`Op.runForward`), run on the network's graph (`Monotonicity.Certificate.graph`): one propagation
for this query and for every other graph. Its soundness theorem `CROWNQuery.check_sound` states the
inequalities for the network's `nn.Sequential` model evaluated over the reals by the pure
interpreter (`nn.Sequential.forwardState` at `Id`), at every point of the box: the pass's bounds,
read as reals, enclose the graph's real run (`Rational.runForward_encloses_rat`), and the graph
evaluates to the model (`Monotonicity.Certificate.run_graph`). No transfer or coverage premise is
left to the caller.

The pass is the forward mode of auto_LiRPA (Algorithm 1). It starts from the identity forms at the
input, and a linear layer gets the affine row of their Table 6 (`AffineBounds.linear`). Before a
ReLU both forms of its input are bounded over the input box (`AffineBounds.evalOnBox`), and an
unstable neuron gets the lower line `y = α z` of α-CROWN's Eq. (5) with the slopes the network
supplies and a chord above (`ReLU.phaseChordUpperScalar`). Lean never tunes α, and a slope outside
`[0, 1]` gives no bounds. The query's rows (`Inequalities`) act as one more linear layer on the
output forms before `Rational.checkUpper` bounds them over the box (`Inequalities.check`, proved by
`Inequalities.check_sound`); the finite artifact route of `Certificate.FiniteArtifact` ends with the
same stage on its supplied bounds.

Every step is exact in `ℚ` except the slope of each chord, which `check` rounds down to a multiple
of `2⁻ᵇ` for the query's `slopeBits = some b` (`floorDyadic`, `b = 64` by default), and the chord's
bias is then the larger of its two end gaps (`ReLU.chordUpper`), so the line stays above ReLU. The
exact slope `u / (u - l)` puts the denominator of every pre-activation bound into the next layer's
forms, so the bit length of the coefficients grows geometrically with depth; with dyadic slopes it
grows by about `b` plus the bits of the layer's weights per layer. A dyadic slope with at most `b`
fractional bits is kept as it is, and then the chord is the exact one. `slopeBits = none` keeps
every slope exact, as the finite artifact route does for the transfer it compares supplied bounds
with.

References:
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920, Sec. 3.1 (Algorithm 1) and App. A.1 (Table 6).
- α-CROWN: Xu et al., "Fast and Complete: Enabling Complete Neural Network Verification with Rapid
  and Massively Parallel Incomplete Verifiers", ICLR 2021, arXiv:2011.13824, Sec. 2.3, Eq. (5).
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean.Certificate.CROWNQuery

open Tensor Linear
open CROWN Graph
open Rational
open ReLU
open scoped RationalAlgebraic

/-- The bounds `b` enclose `y` at the real input `x`: in every coordinate, the lower form at `x` is
at most `y` and the upper form at least `y`. -/
def Encloses {n m : Nat} (b : AffineBounds ℚ n m) (x : Tensor ℝ [n])
    (y : Tensor ℝ [m]) : Prop :=
  ∀ i, (Linear.forward (realAffine b.lo) x).getScalar i ≤ y.getScalar i ∧
    y.getScalar i ≤ (Linear.forward (realAffine b.hi) x).getScalar i

/-- `q` rounded down to a multiple of `2⁻ᵇⁱᵗˢ`: `⌊q · 2ᵇⁱᵗˢ⌋ / 2ᵇⁱᵗˢ`. -/
def floorDyadic (bits : Nat) (q : ℚ) : ℚ :=
  (⌊q * 2 ^ bits⌋ : ℚ) / 2 ^ bits

/-- A chord slope at the precision `bits`: rounded down to a multiple of `2⁻ᵇ` (`floorDyadic`) at
`some b`, and kept exact at `none`. -/
def roundSlope : Option Nat → ℚ → ℚ
  | some b, q => floorDyadic b q
  | none, q => q

/-- Rounding a slope keeps a nonnegative rational nonnegative. -/
theorem roundSlope_nonneg (bits : Option Nat) {q : ℚ} (h : 0 ≤ q) : 0 ≤ roundSlope bits q := by
  cases bits with
  | none => exact h
  | some b =>
      have hf : (0 : ℤ) ≤ ⌊q * 2 ^ b⌋ := Int.floor_nonneg.2 (mul_nonneg h (by positivity))
      exact div_nonneg (by exact_mod_cast hf) (by positivity)

/-- If `b` encloses `y` at `x`, then `b.linear w bias` encloses the product of `w` with `y`
plus `bias` at `x`, with `w` and `bias` read as reals. -/
theorem linear_encloses {n m k : Nat} (b : AffineBounds ℚ n m)
    (w : Tensor ℚ [k, m]) (bias : Tensor ℚ [k]) (x : Tensor ℝ [n])
    (y : Tensor ℝ [m]) (h : Encloses b x y) :
    Encloses (b.linear w bias) x
      (Tensor.contract (realTensor w) y _ _ [k] .matvec + realTensor bias) := by
  have hbox := encloses_iff_getScalar.mpr h
  have hs := encloses_linear_signSplit (realTensor w) (realTensor bias) _ _ y hbox
  have hs' := encloses_iff_getScalar.mp hs
  rw [← Linear.forward_linear_pair (IBP.matPos (realTensor w)) (IBP.matNeg (realTensor w))
    (realAffine b.lo) (realAffine b.hi) (realTensor bias) x] at hs'
  rw [← Linear.forward_linear_pair (IBP.matPos (realTensor w)) (IBP.matNeg (realTensor w))
    (realAffine b.hi) (realAffine b.lo) (realTensor bias) x] at hs'
  simp only [Encloses, AffineBounds.linear,
    realAffine_eq, realTensor_add, realTensor_matmul,
    realTensor_contract_matvec, realTensor_matPos, realTensor_matNeg]
  exact hs'

/-- Affine bounds on a tensor of shape `s` over inputs of length `n`. CROWN propagates dense and
ReLU layers on vectors, so only a vector shape has bounds. -/
def VecBounds (n : Nat) : Shape → Type
  | [m] => AffineBounds ℚ n m
  | _ => PEmpty

/-- The slopes of a network: a proposed lower-relaxation slope for each coordinate of each ReLU,
and nothing at the other layers. -/
abbrev Slopes {s t : Shape} (layers : Monotonicity.Certificate s t) : Type :=
  layers.Annotated (fun _ => Unit) (fun _ _ => Unit) (Tensor ℚ ·)

/-- A dense/ReLU network: exact layers and a proposed lower-relaxation slope at each ReLU. -/
structure Network (n m : Nat) where
  /-- The layers. -/
  layers : Monotonicity.Certificate [n] [m]
  /-- The slopes of the ReLUs. -/
  slopes : Slopes layers

/-- The slopes of the ReLUs over the nodes the layers add to a graph
(`Monotonicity.Certificate.nodes`): at a ReLU its slopes, flattened, and none at the weight, the
bias and the operator of a dense layer. -/
def Slopes.nodeSlopes : {s t : Shape} → {layers : Monotonicity.Certificate s t} → Slopes layers →
    List (Option (FlatTensor ℚ))
  | _, _, _, .id _ => []
  | _, _, _, .linear _ => [none, none, none]
  | _, _, _, .relu (s := s) a => [some ⟨s.size, Tensor.reshape a [_] (Shape.size_vector _).symm⟩]
  | _, _, _, .comp first rest => Slopes.nodeSlopes first ++ Slopes.nodeSlopes rest

/-- The slopes of the network's ReLUs over the nodes of its graph
(`Monotonicity.Certificate.graph`), none at the input. -/
def Network.slopeTable {n m : Nat} (net : Network n m) : Array (Option (FlatTensor ℚ)) :=
  (none :: Slopes.nodeSlopes net.slopes).toArray

/-- Typed bounds whose real image encloses, at the input `x` of node `0`, the flat value of a vector
`y` enclose `y` at `x`. -/
theorem encloses_of_enclosesAtInput {n m : Nat} (b : AffineBounds ℚ n m) (x : Tensor ℝ [n])
    (y : Tensor ℝ [m])
    (h : EnclosesAtInput ⟨0, n⟩ x (realAffineBounds ⟨n, m, b⟩) (flatOfSome ⟨[m], y⟩)) :
    Encloses b x y := by
  obtain ⟨_, _, hrow⟩ := h
  intro i
  obtain ⟨hlo, hhi⟩ := hrow ⟨i.val, by simp [flatOfSome]⟩
  simp only [FlatAffineBounds.evalAt, realAffineBounds, Tensor.castDim_self,
    Op.getAtOrZero_flatOfSome_vector, getAtOrZero_eq_getScalar _ i] at hlo hhi
  exact ⟨hlo, hhi⟩

/-- Affine output inequalities on vectors of length `m`: each row of `rows.weight * y + rows.bias`
negative when `strict` is set and nonpositive otherwise. Both exact safety routes end with them:
the network query (`CROWNQuery`) recomputes the output bounds, and the finite artifact
(`FiniteArtifact.Decoded`) checks supplied ones. -/
structure Inequalities (m : Nat) where
  /-- The number of inequalities. -/
  numConstraints : Nat
  /-- The rows `weight * y + bias` of the inequalities. -/
  rows : Linear ℚ m numConstraints
  /-- Whether each row must be negative, rather than nonpositive. -/
  strict : Bool

namespace Inequalities

/-- The inequalities hold at the real output `y`. -/
def Holds {m : Nat} (q : Inequalities m) (y : Tensor ℝ [m]) : Prop :=
  ∀ i : Fin q.numConstraints,
    let result := Tensor.contract (realTensor q.rows.weight) y _ _ [q.numConstraints] .matvec +
      realTensor q.rows.bias
    if q.strict then result.getScalar i < 0 else result.getScalar i ≤ 0

/-- Reject a reversed input box and empty input, output, or query dimensions. -/
def isWellFormed {n m : Nat} (q : Inequalities m) (input : Box ℚ [n]) : Bool :=
  decide (0 < n ∧ 0 < m ∧ 0 < q.numConstraints) &&
    Box.isOrdered input.lo input.hi

/-- Whether the rows, applied to the output bounds `out` as one more linear layer, pass
`checkUpper` over the input box. -/
def check {n m : Nat} (q : Inequalities m) (out : AffineBounds ℚ n m) (input : Box ℚ [n]) :
    Bool :=
  checkUpper q.strict (out.linear q.rows.weight q.rows.bias).hi input

/-- If the rows pass `check` on bounds that enclose `y` at an input `x` of the box, the
inequalities hold at `y`. -/
theorem check_sound {n m : Nat} (q : Inequalities m) (out : AffineBounds ℚ n m)
    (input : Box ℚ [n]) (h : q.check out input = true) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (y : Tensor ℝ [m]) (hy : Encloses out x y) : q.Holds y := by
  intro i
  have hi := (linear_encloses out q.rows.weight q.rows.bias x y hy i).2
  have hu := checkUpper_sound q.strict _ input h x hx i
  cases hstrict : q.strict <;> simp only [hstrict, Bool.false_eq_true, ↓reduceIte] at hu ⊢
  · exact hi.trans hu
  · exact hi.trans_lt hu

/-- Well-formed inequalities have nonempty input, output and query dimensions. -/
theorem isWellFormed_nonempty {n m : Nat} (q : Inequalities m) (input : Box ℚ [n])
    (h : q.isWellFormed input = true) : 0 < n ∧ 0 < m ∧ 0 < q.numConstraints := by
  simp only [isWellFormed, Bool.and_eq_true] at h
  exact of_decide_eq_true h.1

end Inequalities

end TorchLean.Certificate.CROWNQuery

namespace TorchLean.Certificate
open TorchLean.Certificate.CROWNQuery
open TorchLean.CROWN
open scoped TorchLean.RationalAlgebraic

/-- A safety query: a network, an input box, a conjunction of affine output inequalities and the
precision of the chord slopes. -/
structure CROWNQuery (n m : Nat) where
  /-- The network. -/
  network : Network n m
  /-- The input box. -/
  input : Box ℚ [n]
  /-- The output inequalities. -/
  output : CROWNQuery.Inequalities m
  /-- The precision of the chord slopes: rounded down to multiples of `2⁻ᵇ` at `some b`, exact at
  `none` (`CROWNQuery.roundSlope`). -/
  slopeBits : Option Nat := some 64

end TorchLean.Certificate

namespace TorchLean.Monotonicity
open Tensor Linear
open TorchLean.Certificate.Rational
open scoped TorchLean.RationalAlgebraic

/-- The real values of the layers' rational constants are their constants over `ℝ`. -/
theorem Certificate.constOf?_real {s t : Shape} (cert : Certificate s t) (k j : Nat) :
    (cert.constOf? (cert.params (α := ℚ)) k j).map CROWN.Op.Directed.realValue =
      cert.constOf? (cert.params (α := ℝ)) k j := by
  induction cert generalizing k with
  | id _ => rfl
  | linear layer =>
      change Option.map CROWN.Op.Directed.realValue
          (if j = k then some ⟨.value [_, _], Tensor.map (fun q : ℚ => (q : ℚ)) layer.weight⟩
            else if j = k + 1 then some ⟨.value [_], Tensor.map (fun q : ℚ => (q : ℚ)) layer.bias⟩
            else none) =
        if j = k then some ⟨.value [_, _], Tensor.map (fun q : ℚ => (q : ℝ)) layer.weight⟩
          else if j = k + 1 then some ⟨.value [_], Tensor.map (fun q : ℚ => (q : ℝ)) layer.bias⟩
          else none
      split_ifs <;>
        simp [CROWN.Op.Directed.realValue, CROWN.Op.Directed.realCarrier, Tensor.map_map,
          Function.comp_def] <;> rfl
  | relu _ => rfl
  | comp first rest hf hr =>
      simp only [Certificate.constOf?, Certificate.splitParams_params]
      split_ifs
      · exact hf k
      · exact hr _

/-- The real image of the rational payload of the layers' graph is their payload over `ℝ`. -/
theorem Certificate.realPayload_payload {n m : Nat} (cert : Certificate [n] [m]) :
    realPayload (cert.payload (α := ℚ)) = cert.payload (α := ℝ) := by
  simp only [realPayload, Certificate.payload, Certificate.payloadOf, IR.Payload.mk.injEq]
  exact ⟨funext fun j => cert.constOf?_real 1 j, trivial⟩

/-- At every real input `x` the run of the layers' graph on the real image of its rational payload
succeeds, its designated input, node `0`, has flat value `x`, and its output has the flat value of
the layers' model at `x` under the pure interpreter over `ℝ`. -/
theorem Certificate.run_graph_real {n m : Nat} (cert : Certificate [n] [m]) (x : Tensor ℝ [n]) :
    ∃ values, cert.graph.run (realPayload (cert.payload (α := ℚ))) [⟨.value [n], x⟩] =
        .ok values ∧
      (∀ k p (v : CROWN.FlatTensor ℝ), cert.graph.nodes[0]? = some (.input k p) →
        CROWN.Op.runValue? values 0 = some v →
          ∃ h : v.shape = n, Tensor.castDim (α := ℝ) h v.tensor = x) ∧
      CROWN.Op.runValue? values cert.graphOutput.node =
        some (CROWN.Graph.flatOfSome
          ⟨[m], cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) x⟩) := by
  obtain ⟨values, hrun, hin, hval⟩ := cert.run_graph (α := ℝ) cert.params x
  refine ⟨values, by rw [Certificate.realPayload_payload]; exact hrun, fun k p v _ hv => ?_,
    CROWN.Op.Alpha.runValue?_of_read (cert.output_out 1 ⟨0, 0⟩ rfl) hval⟩
  rw [CROWN.Op.Alpha.runValue?_of_read rfl hin] at hv
  cases hv
  exact ⟨Shape.size_vector n, CROWN.Op.castDim_flatOfSome_vector x _⟩

end TorchLean.Monotonicity

namespace TorchLean.Certificate.CROWNQuery
open Tensor Linear
open CROWN Graph
open Rational
open ReLU
open scoped RationalAlgebraic

/-- The network's bounds over the box at the slope precision `bits`: the forward pass with
intermediate bounds over `ℚ` (`Op.runForward`) on the network's graph, with its ReLU slopes, the
chords of slope `roundSlope bits` and no interval table, read at the graph's output with the
network's widths. -/
def outputBounds? {n m : Nat} (net : Network n m) (bits : Option Nat) (input : Box ℚ [n]) :
    Option (AffineBounds ℚ n m) := do
  let b ← ((Op.runForward (context := inferInstance) net.layers.graph net.layers.payload #[]
    net.slopeTable #[] (some (roundSlope bits)) ⟨0, n⟩ ⟨n, input⟩)[
      net.layers.graphOutput.node]?).join
  boundsOf? b n m

/-- The bounds `outputBounds?` gives enclose, at every real input of the box, the network's output
under the pure interpreter over `ℝ`. -/
theorem outputBounds?_encloses {n m : Nat} (net : Network n m) (bits : Option Nat)
    (input : Box ℚ [n]) {out : AffineBounds ℚ n m} (h : outputBounds? net bits input = some out)
    (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses ⟨n, realTensor input.lo, realTensor input.hi⟩ n
      fun i => getAtOrZero x [i]) :
    Encloses out x (net.layers.model.forwardState (m := Id) .eval net.layers.params x) := by
  obtain ⟨b, hb, hout⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := boundsOf?_eq hout
  obtain ⟨values, hrun, hin, hval⟩ := net.layers.run_graph_real x
  refine encloses_of_enclosesAtInput out x _ (runForward_encloses_rat net.layers.graph
    net.layers.payload #[] net.slopeTable #[] (chord := some (roundSlope bits))
    (fun ρ hρ s hs => ?_) ⟨0, n⟩ x ⟨n, input⟩ [⟨.value [n], x⟩] values
    (fun _ _ _ hB => by simp at hB) ((rowEncloses_realFlatBox ⟨n, input⟩ n _).mp hx) hin hrun _
    ⟨n, m, out⟩ _ hb hval)
  cases hρ
  exact roundSlope_nonneg bits hs

/-- The executable safety check of a query: the inequalities are well formed over the box
(`Inequalities.isWellFormed`), and the bounds the forward pass computes for the network over the
box, at the query's slope precision (`outputBounds?`), pass `Inequalities.check` over the box. No
externally supplied affine bounds are trusted. -/
def check {n m : Nat} (q : CROWNQuery n m) : Bool :=
  q.output.isWellFormed q.input &&
    match outputBounds? q.network q.slopeBits q.input with
    | none => false
    | some out => q.output.check out q.input

/-- Every real input in the decoded box satisfies every decoded output inequality. -/
def Safe {n m : Nat} (q : CROWNQuery n m) : Prop :=
  ∀ x : Tensor ℝ [n],
    Directed.RowEncloses ⟨n, realTensor q.input.lo, realTensor q.input.hi⟩ n
      (fun i => getAtOrZero x [i]) →
    q.output.Holds (q.network.layers.model.forwardState (m := Id) .eval q.network.layers.params x)

/-- An accepted query is safe, with no unproved transfer or coverage premise. -/
@[verify] theorem check_sound {n m : Nat} (q : CROWNQuery n m) (h : q.check = true) : q.Safe := by
  simp only [check, Bool.and_eq_true] at h
  obtain ⟨_, hc⟩ := h
  cases hp : outputBounds? q.network q.slopeBits q.input with
  | none => simp [hp] at hc
  | some out =>
      intro x hx
      exact q.output.check_sound out q.input (by simpa [hp] using hc) x hx _
        (outputBounds?_encloses q.network q.slopeBits q.input hp x hx)

end TorchLean.Certificate.CROWNQuery

namespace TorchLean.Monotonicity
open Tensor Linear
open TorchLean.Certificate.Rational
open scoped TorchLean.RationalAlgebraic

/-- Exact rational execution of a certificate agrees with its real execution on the interpreted
input. -/
theorem Certificate.realTensor_forwardState {s t : Shape}
    (cert : Certificate s t) (x : Tensor ℚ s) :
    realTensor (cert.model.forwardState (m := Id) .eval (cert.params (α := ℚ)) x) =
      cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) (realTensor x) := by
  have cast_id {s : Shape} (t : Tensor ℚ s) : Tensor.map (fun q : ℚ => (q : ℚ)) t = t := by
    apply Tensor.ext
    intro coordinate
    simp only [Tensor.map_apply]
  induction cert with
  | id s => rfl
  | linear layer =>
      change realTensor (forward ⟨Tensor.map (fun q : ℚ => (q : ℚ)) layer.weight,
          Tensor.map (fun q : ℚ => (q : ℚ)) layer.bias⟩ x) =
        forward ⟨realTensor layer.weight, realTensor layer.bias⟩ (realTensor x)
      simp only [forward, cast_id, realTensor_add, realTensor_contract_matvec]
  | relu s => exact realTensor_relu x
  | comp first rest hf hr =>
      rw [Certificate.forwardState_comp, Certificate.forwardState_comp]
      exact (hr _).trans (congrArg _ (hf x))

end TorchLean.Monotonicity
