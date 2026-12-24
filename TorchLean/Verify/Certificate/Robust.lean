/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.CROWNNode
public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Scalar

/-!
# Robust predictions, by their CROWN certificates

`RobustAt eps cases g`: for each case, an input box with a CROWN certificate and output margins, the
box is at least `eps` on each side of its center in every coordinate, and on every real input in it
the graph `g`, evaluated in real arithmetic on the exact values of its binary32 constants, returns
an output that meets the margins. `robustCheck` decides it from the certificates
(`FiniteArtifact.isAccepted`), and `robustAt_of_check` is its soundness. -/

@[expose] public section

namespace TorchLean.Certificate

open TorchLean.IR
open TorchLean.Certificate.FiniteArtifact (decode isAccepted exactPayload)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- A case of `RobustAt`: an input box with a CROWN certificate and the output margins it certifies,
such as the label's logit above every other. -/
structure RobustCase where
  /-- The input box. -/
  input : CROWN.FlatBox (Binary.Scalar FloatFormat.binary32)
  /-- The certificate. -/
  cert : Certificate.CROWNNode
  /-- The output margins. -/
  query : Certificate.FiniteArtifact.Query

/-- Whether a decoded input box is at least `eps` on each side of its center in every
coordinate. -/
def Wide (eps : ℚ) (d : Certificate.FiniteArtifact.DecodedGraph) : Prop :=
  ∀ i : Fin d.inputDim, 2 * eps ≤ d.input.hi.getAtOrZero [i] - d.input.lo.getAtOrZero [i]

/-- `Wide`, decided. -/
instance (eps : ℚ) (d : Certificate.FiniteArtifact.DecodedGraph) : Decidable (Wide eps d) := by
  unfold Wide; infer_instance

/-- **Every case of `cases` holds of the graph `g`**: its decoded box is at least `eps` on each side
of its center in every coordinate, and on every real input in it `g`, evaluated in real arithmetic
on the exact values of its binary32 constants, returns an output that meets the case's margins. -/
def RobustAt (eps : ℚ) (cases : List RobustCase)
    (g : LoweredGraph (Binary.Scalar FloatFormat.binary32)) : Prop :=
  ∀ c ∈ cases, ∃ decoded,
    decode g.graph g.payload c.input c.cert c.query = some decoded ∧ Wide eps decoded.graph ∧
    ∀ x : Tensor ℝ [decoded.graph.inputDim],
      CROWN.Directed.RowEncloses
        ⟨decoded.graph.inputDim, Certificate.Rational.realTensor decoded.graph.input.lo,
          Certificate.Rational.realTensor decoded.graph.input.hi⟩ decoded.graph.inputDim
        (fun i => x.getAtOrZero [i]) →
      ∃ y : Tensor ℝ [decoded.graph.outputDim],
        g.graph.eval (exactPayload g.payload) [⟨.value [decoded.graph.inputDim], x⟩] =
          .ok [⟨.value [decoded.graph.outputDim], y⟩] ∧ decoded.output.Holds y

/-- The check of `RobustAt`: every case's certificate is accepted (`isAccepted`) and its decoded box
is wide enough. -/
def robustCheck (eps : ℚ) (cases : List RobustCase)
    (g : LoweredGraph (Binary.Scalar FloatFormat.binary32)) : Bool :=
  cases.all fun c => isAccepted g.graph g.payload c.input c.cert c.query &&
    match decode g.graph g.payload c.input c.cert c.query with
    | some d => decide (Wide eps d.graph)
    | none => false

/-- **The CROWN certificate checker proves `RobustAt`**: where `robustCheck` accepts, every case
holds (`FiniteArtifact.isAccepted_graph_sound`). -/
theorem robustAt_of_check {eps : ℚ} {cases : List RobustCase}
    {g : LoweredGraph (Binary.Scalar FloatFormat.binary32)} (h : robustCheck eps cases g = true) :
    RobustAt eps cases g := by
  intro c hc
  have hcase := List.all_eq_true.mp h c hc
  rw [Bool.and_eq_true] at hcase
  obtain ⟨decoded, hd, -, -, -, -, -, hx⟩ :=
    Certificate.FiniteArtifact.isAccepted_graph_sound _ _ _ _ _ hcase.1
  have hw := hcase.2
  rw [hd] at hw
  exact ⟨decoded, hd, of_decide_eq_true hw, hx⟩

end TorchLean.Certificate
