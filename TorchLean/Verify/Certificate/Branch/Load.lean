/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.NN.IR.Program.Graph
public import TorchLean.Tensor.Bytes
public import TorchLean.Verify.Certificate.Branch.Property

/-!
# Networks from imported documents

`Network.load` reads the document that the ONNX importer writes (`torchlean.onnx`) as a graph at the
one binary format it computes in, with its weights as the inputs after the first. The document lists
the weights under `"state"` (`IR.stateInputs`), each tensor's words in the document or in the
tensors file beside it (`IR.Tensors`). `Network.verify` checks a VNN-LIB property of the network
from an untrusted proof, and `Network.verify_sound` and `Network.verify_argmax` read its verdict on
the evaluation of the network in the format.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open Lean (Json)
open TorchLean.IR
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.ExecFloat.Binary (toReal)

/-- An operator graph in a binary format, with the values of its inputs after the first. -/
structure Network (format : FloatFormat) where
  /-- The graph. -/
  graph : IR.Graph
  /-- Its constants. -/
  payload : IR.Payload (Binary.Scalar format)
  /-- Its inputs after the first: the weights. -/
  weights : List (ErasedValue (Binary.Scalar format))

namespace Network

variable {format : FloatFormat}

/-- The network of a document whose operators all compute in one binary format, with that format
and the weights of its state, read from the document or from `tensors`, the entries of its tensors
file. The input of the network is input 0, and the state lists every other input, each in the
format. -/
def load (document : Json) (tensors : Tensors := ∅) :
    Except String ((format : FloatFormat) × Network format) := do
  let (p, P) ← IR.load document (tensors := tensors)
  let some (graph, some scalar) := p.graph?
    | throw "the network converts between element types, or computes no scalar"
  let .binary format := scalar
    | throw s!"the network computes in {scalar}, not in a binary format"
  let listed := (← stateInputs document p.arity).mergeSort fun a b => a.input ≤ b.input
  unless listed.map (·.input) = List.range' 1 (p.arity - 1) do
    throw s!"the state lists {listed.length} inputs, and the network reads {p.arity}"
  let weights ← listed.mapM fun e => do
    ((← loadValue .reference e.value tensors).toErased (some (.binary format))).mapError
      (s!"the weights {e.name}: " ++ ·)
  pure ⟨format, { graph, payload := P.graph (.binary format), weights }⟩

/-- The graph with its weights and constants as exact rationals. -/
def exact (N : Network format) : Except String ExactModel :=
  match ExactModel.ofBinary? N.graph N.payload N.weights with
  | some M => .ok M
  | none => .error "a weight of the network is not finite"

/-- The margins of a property of the network over the reals and, with `rounded`, in its format
(`Branch.verify`). -/
def verify (N : Network format) (rounded : Bool) (scales : Scales) (d : VNNLib.Document)
    (prover : ExactModel → Prover) : Except String (List (Array Int)) := do
  let M ← N.exact
  Branch.verify (if rounded then some format else none) M scales d (prover M)

variable {N : Network format} {scales : Scales} {d : VNNLib.Document}
  {prover : ExactModel → Prover} {ms : List (Array Int)} {s : Shape}
  {x : Tensor (Binary.Scalar format) s} {rest : List (ErasedValue (Binary.Scalar format))}

/-- **An accepted property holds in the format** (`verify_sound_binary`): no finite input makes the
network's output unsafe, and where the input could be unsafe with some output, every entry of the
network's output is finite. -/
theorem verify_sound (hformat : format.isIEEE = true)
    (h : N.verify true scales d prover = .ok ms) {t : Shape} {y : Tensor (Binary.Scalar format) t}
    (hx : ∀ i, ExecFloat.Binary.isFinite (x.getFlat i) = true)
    (hrun : N.graph.eval N.payload (⟨.value s, x⟩ :: N.weights) = .ok (⟨.value t, y⟩ :: rest))
    (hsize : s.size = d.inputs) :
    (∀ y', d.Holds (entries toReal x) y' → ∀ i, ExecFloat.Binary.isFinite (y.getFlat i) = true) ∧
      ¬d.Holds (entries toReal x) (entries toReal y) := by
  obtain ⟨M, hM, h⟩ := Except.bind_eq_ok_iff.1 h
  unfold exact at hM
  split at hM
  · next M' hM' =>
    cases hM
    exact verify_sound_binary hformat hM' h hx hrun hsize
  · cases hM

/-- **An accepted classification holds in the format** (`verify_argmax_binary`): where the property
at the input calls unsafe every output at which the class `c` is not strictly the largest, the
`argmax` of the network's output is `c`. -/
theorem verify_argmax (hformat : format.isIEEE = true)
    (h : N.verify true scales d prover = .ok ms) {n : Nat}
    {y : Tensor (Binary.Scalar format) [n]}
    (hx : ∀ i, ExecFloat.Binary.isFinite (x.getFlat i) = true)
    (hrun : N.graph.eval N.payload (⟨.value s, x⟩ :: N.weights) = .ok (⟨.value [n], y⟩ :: rest))
    (hsize : s.size = d.inputs) {c : Fin n}
    (hclass : ∀ (y' : Nat → ℝ) (k : Fin n), k ≠ c → y' c ≤ y' k → d.Holds (entries toReal x) y') :
    (Tensor.argmax y ⟨0, Nat.one_pos⟩ false (Nat.zero_lt_of_lt c.isLt)).item = c := by
  obtain ⟨M, hM, h⟩ := Except.bind_eq_ok_iff.1 h
  unfold exact at hM
  split at hM
  · next M' hM' =>
    cases hM
    exact verify_argmax_binary hformat hM' h hx hrun hsize hclass
  · cases hM

end Network

end TorchLean.Certificate.Branch
