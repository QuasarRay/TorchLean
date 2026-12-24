/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Sequential
public import TorchLean.NN.TypedGraph.GraphM.Meaning
public import TorchLean.NN.TypedGraph.WithData.Checked

/-!
# Lowering keeps a program's value

`Program.value f x data` is the value of a program at inputs and data: its run under the pure
interpreter with a random stream (`Ops.Stream Id`) from the start of the stream. `Program.Lowers f
Δ read` says that at every input and datum, the program's recording in the typed graph
(`Program.recording`) lowers that run (`TypedGraph.GraphM.Lowers`), with its result variable
holding the run's tensor; it is proved program by program from the rules of `GraphM.Lowers`.

- `Program.Lowers.op`: the forward program of every one-operator layer `nn.Layer.op o` lowers its
  pure run, in every mode and at every datum.
- `Program.lowerToTypedGraph_forward`: then the graph that `Program.lowerToTypedGraph` lowers
  computes `Program.value` at every input and datum, so its forward is the program's value as a
  function.
- `autograd.Program.vjpChecked_eq_fderiv_value`: over `ℝ`, the input gradients that the checked
  reverse pass of that graph returns, the reverse pass of `autograd.Program.vjp` and of
  `autograd.Program.grad` with the seed `1`, are the adjoint of the derivative of the program's
  value, where the lowering and the checked pass succeed and the graph's derivative certificate
  holds at the inputs.

Both hold for the programs whose `Program.Lowers` is proved, today the one-operator layers: no rule
yet relates a composition (`nn.Sequential.comp`) or a layer with parameters.
-/

@[expose] public section

namespace TorchLean

namespace Program

variable {α : Type} [Storage α] [Context α] {Γ : List Shape} {τ : Shape} {dataSs : List Shape}
  {β : Type} [Storage β]

/-- The value of a program at the inputs `x` and the data `data`: its run under the pure
interpreter with a random stream, from the start of the stream. -/
def value (f : Program α Γ τ dataSs β) (x : TensorPack α Γ) (data : TensorPack β dataSs) :
    Tensor α τ :=
  (CurriedRef.uncurry (ss := dataSs)
    (CurriedRef.uncurry (ss := Γ) (f (m := Ops.Stream Id)) x) data).run'

/-- The recording of `f` lowers its pure run: at every input `x` and datum `d`, the builder that
records `f` on the input variables and the data readers of `read` lowers the run of `f` on `x` and
`read d` from every state, its result variable holding the run's tensor. -/
def Lowers (f : Program α Γ τ dataSs β) (Δ : Type) (read : Δ → TensorPack β dataSs) : Prop :=
  ∀ (x : TensorPack α Γ) (d : Δ),
    TypedGraph.GraphM.Lowers (fun st v t => TypedGraph.GraphM.Denotes x d st v t) (fun _ => True)
      (CurriedRef.uncurry (ss := dataSs) (Ref := fun s => Δ → Tensor β s)
        (CurriedRef.uncurry (ss := Γ) (f (m := TypedGraph.GraphM.WithData α Δ Γ))
          (TypedGraph.GraphM.inputVarsFrom Γ 0))
        (dataReaders read))
      (CurriedRef.uncurry (ss := dataSs)
        (CurriedRef.uncurry (ss := Γ) (f (m := Ops.Stream Id)) x) (read d))

/-- A program whose recording lowers its pure run lowers to a graph that computes its value at
every input and datum. -/
theorem lower_recording_forward {f : Program α Γ τ dataSs β} {Δ : Type}
    {read : Δ → TensorPack β dataSs} (h : f.Lowers Δ read) {graph : TypedGraph α Γ τ Δ}
    (hlower : TypedGraph.lower (recording f Δ read) = .ok graph) (x : TensorPack α Γ) (d : Δ) :
    graph.forward x d = value f x (read d) := by
  have hbuild : recording f Δ read = CurriedRef.uncurry (ss := dataSs)
      (Ref := fun s => Δ → Tensor β s)
      (CurriedRef.uncurry (ss := Γ) (f (m := TypedGraph.GraphM.WithData α Δ Γ))
        (TypedGraph.GraphM.inputVarsFrom Γ 0)) (dataReaders read) := by
    simp only [recording, TypedGraph.GraphM.inputVars, pure_bind]
  rw [hbuild] at hlower
  exact TypedGraph.GraphM.lower_forward
    ((h x d).weaken (fun _ _ => trivial) fun _ _ _ hr => hr) hlower

/-- **Lowering keeps a program's value.** A program whose recording lowers its pure run
(`Program.Lowers`) lowers, where `lowerToTypedGraph` succeeds, to a graph whose forward is the
program's value as a function of the inputs, at every datum. -/
theorem lowerToTypedGraph_forward {paramShapes inputShapes : List Shape}
    {f : Program α (paramShapes ++ inputShapes) τ dataSs β} {Δ : Type}
    {read : Δ → TensorPack β dataSs} (h : f.Lowers Δ read)
    {graph : TypedGraph α (paramShapes ++ inputShapes) τ Δ}
    (hlower : TypedGraph.lower (recording f Δ read) = .ok graph) (d : Δ) :
    (fun x => graph.forward x d) = fun x => value f x (read d) :=
  funext fun x => lower_recording_forward h hlower x d

/-- The forward program of the one-operator layer `nn.Layer.op o`, as a one-layer model, lowers
its pure run in every mode and at every datum: its recording applies `o` to the input variable,
which holds the input. -/
theorem Lowers.op {σ τ : Shape} {Δ : Type} (read : Δ → TensorPack Unit [])
    (o : Op [.value σ] [.value τ]) (h : o.need = .none) (mode : nn.Mode) :
    Program.Lowers (nn.Sequential.forward (nn.Sequential.fromLayer (nn.Layer.op o h)) mode
      (α := α)) Δ read := by
  intro x d
  have hr : read d = Pack.nil := by
    cases read d
    rfl
  unfold nn.Sequential.forward
  rw [hr]
  erw [CurriedRef.uncurry_curry, CurriedRef.uncurry_curry]
  cases x with
  | cons x0 rest =>
  cases rest
  simp only [nn.Sequential.forwardState, nn.Sequential.fromLayer, nn.Layer.forwardRef, nn.Layer.op]
  let _ : Op.Supported α o :=
    { caps := Op.Need.Supplied.empty.caps
      available := by rw [h]; trivial }
  refine TypedGraph.GraphM.Lowers.bind
    (R := fun st v t => TypedGraph.GraphM.Denotes (Pack.cons x0 .nil) d st v t) ?_ fun v t =>
      TypedGraph.GraphM.Lowers.bind
        (R := fun st _ _ => TypedGraph.GraphM.Denotes (Pack.cons x0 .nil) d st v t) ?_ fun _ _ =>
          TypedGraph.GraphM.Lowers.pure v t fun _ h => h
  · apply TypedGraph.GraphM.Lowers.opsApply
    intro st _
    exact ⟨TypedGraph.GraphM.denotes_input (Pack.cons x0 Pack.nil) d st ⟨0, Nat.zero_lt_one⟩,
      trivial⟩
  · cases mode <;> exact TypedGraph.GraphM.Lowers.pure () () fun _ h => h

end Program

namespace autograd.Program

/-- Over `ℝ`, where a program's recording lowers its pure run and the checked reverse pass of the
lowered graph succeeds with a derivative certificate at the inputs, the input gradients it returns
are the adjoint of the derivative of the program's value, applied to the seed: the reverse pass
that `vjp`, and `grad` with the seed `1`, run. -/
theorem vjpChecked_eq_fderiv_value {Γ : List Shape} {τ : Shape} {dataSs : List Shape} {β : Type}
    [Storage β] {f : TorchLean.Program ℝ Γ τ dataSs β} {Δ : Type}
    {read : Δ → TensorPack β dataSs} (h : f.Lowers Δ read) {graph : TypedGraph ℝ Γ τ Δ}
    (hlower : TypedGraph.lower (TorchLean.Program.recording f Δ read) = .ok graph)
    (proofGraph : Tape.Graph (α := ℝ) Δ Γ graph.nodeShapes)
    (same : proofGraph.toData = graph.nodes) (inputs : TensorPack ℝ Γ) (data : Δ)
    (seed : Tensor ℝ τ)
    (correct : Tape.GraphData.FDerivCorrectAt proofGraph.toData data (TensorPack.toVec inputs))
    (result : TensorPack ℝ Γ × Tensor ℝ τ)
    (checked : graph.vjpChecked inputs data seed = .ok result) :
    TensorPack.toVec result.1 =
      (fderiv ℝ (fun x => Tensor.toVec (TorchLean.Program.value f (TensorPack.ofVec x) (read data)))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) := by
  rw [TypedGraph.vjpChecked_eq_fderiv graph proofGraph same inputs data seed correct result checked]
  congr 3
  funext x
  rw [TorchLean.Program.lower_recording_forward h hlower]

end autograd.Program

end TorchLean
