/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed
public import TorchLean.NN.IR.Total

/-!
# TorchLean's evaluator as an implementation

`evaluatorTrace g` is the run of TorchLean's evaluator on a lowered graph: on an input, the outputs
of every node by `IR.Graph.run`, every operator at its own choice, or the error of the run or of
reading the graph's outputs. `evaluator g` reads it as an implementation, an error as a failure. Its
results are traces the graph allows under every predicate that admits the empty choice at every node
(`allowed_of_evaluator`). On a graph that runs (`graphRuns`: a checked graph whose operators all
have rules that check no input value and whose constants are at their ports) it returns a result on
every input and never fails (`evaluator_returns`).
-/

@[expose] public section

namespace TorchLean.IR

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

variable {α : Type} [Storage α] [Context α] [Stored α]

/-- The run of TorchLean's evaluator on an input of a lowered graph: the outputs of every node by
`IR.Graph.run`, or the error of the run or of reading the graph's outputs. -/
def evaluatorTrace (g : LoweredGraph α) (a : Inputs (α := α) g.graph) :
    Except String (Array (List (ErasedValue α))) := do
  let t ← g.graph.run g.payload a.1
  let _ ← g.graph.outputs.toList.mapM fun (r : Ref) => r.read t
  pure t

/-- The evaluator's trace is a table of the graph's run from which its outputs read. -/
theorem evaluatorTrace_eq_ok_iff {g : LoweredGraph α} {a : Inputs (α := α) g.graph}
    {t : Array (List (ErasedValue α))} :
    evaluatorTrace g a = .ok t ↔ g.graph.run g.payload a.1 = .ok t ∧
      (g.graph.outputs.toList.mapM fun (r : Ref) => r.read t).isOk = true := by
  unfold evaluatorTrace
  cases hr : g.graph.run g.payload a.1 with
  | error e => simp [bind, Except.bind]
  | ok u =>
    cases ho : g.graph.outputs.toList.mapM fun (r : Ref) => r.read u with
    | error e =>
      simp only [bind, Except.bind, ho, reduceCtorEq, Except.ok.injEq, false_iff, not_and]
      rintro rfl
      simp [ho, Except.isOk, Except.toBool]
    | ok v =>
      simp only [bind, Except.bind, ho, pure, Except.pure, Except.ok.injEq]
      exact ⟨fun h => ⟨h, by rw [← h, ho]; rfl⟩, fun h => h.1⟩

/-- **TorchLean's evaluator on a lowered graph**, as an implementation: its one outcome on an input
is its trace (`evaluatorTrace`), or a failure where that is an error. -/
def evaluator (g : LoweredGraph α) :
    FloatLib.Numerics.Refine.Spec (Inputs (α := α) g.graph)
      (Option (Array (List (ErasedValue α)))) :=
  fun a o => (evaluatorTrace g a).toOption = o

/-- A result of the evaluator is its trace. -/
theorem evaluator_some_iff {g : LoweredGraph α} {a : Inputs (α := α) g.graph}
    {t : Array (List (ErasedValue α))} :
    evaluator g a (some t) ↔ evaluatorTrace g a = .ok t := by
  unfold evaluator
  cases evaluatorTrace g a <;> simp [Except.toOption]

/-- **The evaluator's results are allowed** under every predicate that admits the empty choice, at
which each operator computes as it is, at every node. -/
theorem allowed_of_evaluator {g : LoweredGraph α}
    {C : Fin g.graph.nodes.size → Op.Choice → Prop} (hC : ∀ n, C n {})
    {a : Inputs (α := α) g.graph}
    {t : Array (List (ErasedValue α))} (h : evaluator g a (some t)) :
    graphAllowed g C a t := by
  have h := evaluatorTrace_eq_ok_iff.1 (evaluator_some_iff.1 h)
  exact allowed_of_run hC a h.1 h.2

/-- **The evaluator returns a result on every input** of a graph that runs (`graphRuns`): a
checked graph whose operators all have rules that check no input value and whose constants are at
their ports. It never fails there. -/
theorem evaluator_returns {g : LoweredGraph α} (hruns : graphRuns g = true)
    (a : Inputs (α := α) g.graph) : (∃ t, evaluator g a (some t)) ∧ ¬ evaluator g a none := by
  obtain ⟨t, h⟩ := run_of_runs hruns a
  have h := evaluatorTrace_eq_ok_iff.2 h
  exact ⟨⟨t, evaluator_some_iff.2 h⟩, by simp [evaluator, h, Except.toOption]⟩

end TorchLean.IR
