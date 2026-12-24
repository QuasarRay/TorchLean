/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.FiniteArtifact

/-!
# Real soundness of finite binary32 artifacts

Exact decoding and the table check of the graph passes connect the supplied affine entries to
`Program.eval` on real inputs. `Decoded.check_sound` proves the requested margins from acceptance:
every entry of the checked table, read as reals, encloses its node's value in the real run of the
decoded program's graph (`Rational.checkTable_sound`), that graph evaluates to the program
(`Monotonicity.Certificate.run_graph_real`), and the inequalities hold on the output's bounds
(`Inequalities.check_sound`). `isAccepted_sound` proves the margins from acceptance alone, with no
transfer theorem or evaluation trace as a premise. `decode_coverage` shows that the query is at the
decoded program's output node and that the chain's last entry is the certificate's entry there.
`TorchLean.Verify.Certificate.FiniteArtifact.Semantics` relates `Program.eval` to
`TorchLean.IR.Graph.eval` (`decodeGraph_eval`) and lifts acceptance to the original graph
(`isAccepted_graph_sound`).
-/

public section

namespace TorchLean.Certificate.FiniteArtifact

open Tensor
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model)
open CROWN
open Graph
open CROWNQuery
open Rational
open scoped RationalAlgebraic

/-- Tensor decoding is the pointwise exact-real interpretation of finite binary32 words. -/
theorem decodeTensor_sound {s : Shape} (value : Tensor (ExecFloat.Binary 8 23) s)
    (q : Tensor ℚ s) (h : decodeTensor value = some q) :
    Tensor.Forall (fun v => Model.isFinite (ExecFloat.Binary.toModel v) = true) value ∧
      realTensor q = Tensor.map (fun v => Model.toReal (ExecFloat.Binary.toModel v)) value := by
  have hq := Tensor.forall₂_iff.mp (Tensor.forall₂_of_mapM_eq_some h)
  have hc (c : s.Coord) : Model.toRat? (ExecFloat.Binary.toModel (value c)) = some (q c) := hq c
  refine ⟨Tensor.forall_iff.mpr fun c => Model.Algebraic.isFinite_of_toRat?_eq_some (hc c),
    Tensor.ext fun c => ?_⟩
  simpa [realTensor] using (Model.Algebraic.toReal_of_toRat?_eq_some (hc c)).symm

/-- Exact-real semantics of the program decoded independently from the graph and parameters: its
layers' `nn.Sequential` model at the real parameters. -/
@[expose] noncomputable def Program.eval {n m : Nat} (program : Program n m)
    (x : Tensor ℝ [n]) : Tensor ℝ [m] :=
  program.layers.model.forwardState (m := Id) .eval (program.layers.params (α := ℝ)) x

/-- The program of the graph input is the identity. -/
theorem Program.eval_input (n id : Nat) (x : Tensor ℝ [n]) : (Program.input n id).eval x = x :=
  rfl

/-- A dense layer after `program` applies the layer to the program's output. -/
theorem Program.eval_linear {n m k : Nat} (program : Program n m) (layer : Linear ℚ m k)
    (id : Nat) (x : Tensor ℝ [n]) :
    (program.linear layer id).eval x =
      Tensor.contract (realTensor layer.weight) (program.eval x) _ _ [k] .matvec +
        realTensor layer.bias :=
  Monotonicity.Certificate.forwardState_comp program.layers (.linear layer) x

/-- A ReLU after `program` applies `Tensor.relu` to the program's output. -/
theorem Program.eval_relu {n m : Nat} (program : Program n m) (id : Nat) (x : Tensor ℝ [n]) :
    (program.relu id).eval x = Tensor.relu (program.eval x) :=
  Monotonicity.Certificate.forwardState_comp program.layers (.relu [m]) x

/-- Every requested inequality holds at the exact-real output of the decoded program. -/
@[expose] def Decoded.Safe (decoded : Decoded) : Prop :=
  ∀ x : Tensor ℝ [decoded.graph.inputDim],
    Directed.RowEncloses
      ⟨decoded.graph.inputDim, realTensor decoded.graph.input.lo,
        realTensor decoded.graph.input.hi⟩ decoded.graph.inputDim (fun i => getAtOrZero x [i]) →
    decoded.output.Holds (decoded.graph.program.eval x)

/-- The local checks prove every output margin, including strict inequalities: every entry the
table check accepts encloses its node's value in the real run of the decoded program's graph, and
the margins hold on the bounds at its output. -/
theorem Decoded.check_sound (decoded : Decoded) (h : decoded.check = true) :
    decoded.Safe := by
  simp only [Decoded.check, Decoded.entriesCheck, Bool.and_eq_true] at h
  obtain ⟨⟨_, htable⟩, hm⟩ := h
  split at hm
  · rename_i out hout
    intro x hx
    obtain ⟨b, hb, hbo⟩ := Option.bind_eq_some_iff.mp hout
    obtain rfl := Rational.boundsOf?_eq hbo
    obtain ⟨values, hrun, hin, hval⟩ := decoded.graph.program.layers.run_graph_real x
    have henc := Rational.checkTable_sound _ _ #[] _ #[] (chord := some id)
      (fun ρ hρ s hs => by cases hρ; exact hs) _ _ _ htable x _ values
      (fun _ _ _ hB => by simp at hB) ((Rational.rowEncloses_realFlatBox _ _ _).mp hx) hin hrun
      _ _ _ hb hval
    exact decoded.output.check_sound out decoded.graph.input hm x hx _
      (CROWNQuery.encloses_of_enclosesAtInput out x _ henc)
  · cases hm

/-- If `decoded.check` holds, the input, output and margin dimensions are all nonzero. -/
theorem Decoded.check_nonempty (decoded : Decoded) (h : decoded.check = true) :
    0 < decoded.graph.inputDim ∧ 0 < decoded.graph.outputDim ∧
      0 < decoded.output.numConstraints := by
  simp only [Decoded.check, Bool.and_eq_true] at h
  exact decoded.output.isWellFormed_nonempty _ h.1.1

/-- The last attached entry is the certificate's entry at the last layer's node. -/
theorem attachEntries_bounds (cert : CROWNNode) {n : Nat} (input : Box ℚ [n]) {s t : Shape}
    {layers : Monotonicity.Certificate s t} (ids : Ids layers) (incoming : VecBounds n s)
    (entries : Entries n layers) (h : attachEntries cert input ids incoming = some entries) :
    VecBounds.nodeBounds cert (Ids.last ids) n t = some (Entries.bounds entries) := by
  induction ids with
  | id id =>
      obtain ⟨bounds, hb, he⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj he
      exact hb
  | linear id =>
      obtain ⟨bounds, hb, he⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj he
      exact hb
  | relu id =>
      obtain ⟨bounds, hb, ht⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨alpha, _, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      exact hb
  | comp first rest _ hr =>
      obtain ⟨head, _, ht⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨tail, htail, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      exact hr _ _ htail

/-- The last entry of an attached chain is the certificate's entry at the program's output node. -/
theorem attach_bounds (cert : CROWNNode) {n m : Nat}
    (input : Box ℚ [n]) (program : Program n m) (chain : Chain program)
    (h : attach cert input program = some chain) :
    nodeBounds cert program.id n m = some (Entries.bounds chain) :=
  attachEntries_bounds cert input program.ids _ chain h

/-- A decoded artifact is read at the graph's output: the query is at the program's output node,
and the chain's last entry is the certificate's entry there. -/
theorem decode_coverage (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23))
    (cert : CROWNNode) (query : Query) (decoded : Decoded)
    (h : decode G P input cert query = some decoded) :
    decodeGraph G P input = some decoded.graph ∧
      query.outputId = decoded.graph.program.id ∧
      nodeBounds cert query.outputId decoded.graph.inputDim decoded.graph.outputDim =
        some (Entries.bounds decoded.artifact) := by
  obtain ⟨graph, hg, ht⟩ := Option.bind_eq_some_iff.mp h
  split at ht
  next hvalid =>
    obtain ⟨artifact, ha, ht⟩ := Option.bind_eq_some_iff.mp ht
    dsimp only at ht
    split at ht
    next hdim =>
      obtain ⟨layer, _, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      have hl := attach_bounds cert graph.input graph.program artifact ha
      exact ⟨hg, hvalid.2.2.2, by rw [hvalid.2.2.2]; exact hl⟩
    next => contradiction
  next => contradiction

/-- Acceptance proves the decoded program's margins without caller-supplied semantic premises. -/
theorem isAccepted_sound (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23))
    (cert : CROWNNode) (query : Query)
    (h : isAccepted G P input cert query = true) :
    ∃ decoded, decode G P input cert query = some decoded ∧
      decodeGraph G P input = some decoded.graph ∧
      query.outputId = decoded.graph.program.id ∧
      nodeBounds cert query.outputId decoded.graph.inputDim decoded.graph.outputDim =
        some (Entries.bounds decoded.artifact) ∧
      0 < decoded.graph.inputDim ∧ 0 < decoded.graph.outputDim ∧
      0 < decoded.output.numConstraints ∧ decoded.Safe := by
  unfold isAccepted at h
  cases hd : decode G P input cert query with
  | none => simp [hd] at h
  | some decoded =>
      have hc : decoded.check = true := by simpa only [hd] using h
      obtain ⟨hn, hm, hk⟩ := decoded.check_nonempty hc
      obtain ⟨hg, ho, hb⟩ := decode_coverage G P input cert query decoded hd
      exact ⟨decoded, rfl, hg, ho, hb, hn, hm, hk, decoded.check_sound hc⟩

end TorchLean.Certificate.FiniteArtifact
