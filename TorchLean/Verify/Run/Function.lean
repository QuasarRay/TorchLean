/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed
public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.Autograd.Frontend
public meta import TorchLean.NN.Autograd.Frontend

/-!
# Lean tensor code with the graph it computes

A Lean tensor function or an `nn` model records a lowered graph, with the theorem that the graph
computes the function, so a fact about the graph's runs is a fact about the function's values.

* `TensorFunction α σ τ` is a function `run : Tensor α σ → Tensor α τ` with a lowered graph that
  computes it (`Computes graph run`: on every input `x` the graph evaluates to `run x`).
* `TensorFunction.trace` is the evaluator's run of the graph on an input, whose output is the
  function's value (`TensorFunction.outputs_trace`), a trace the graph allows under all choices
  that admit the empty one at every node (`TensorFunction.allowed_trace`).
* `recordTensorFunction` gives the `TensorFunction` of `f : Tensor α σ → Tensor α τ`, or of
  `f : Tensor α σ → α`, whose value is then `Tensor.scalar (f x)`: `f` is recorded by the recorder
  of `record_named_function%` (`autograd.recordFunction`) and lowered with no parameters
  (`programGraph`). Each node carries the `let` values and the definitions it was computed in, `f`
  itself included. The recorder's theorem says that the pure interpreter runs the recording as `f`,
  the kernel checks that the graph evaluates as the pure interpreter runs it (`computesByKernel`),
  and `Computes.congr` joins the two.
* `modelTensorFunction` gives that of a model `model : nn.Sequential σ τ` at the state it was built
  with (`nn.Sequential.initState`, in `Float`): it is lowered with its layer paths (`modelGraph`),
  and the kernel checks that the graph evaluates as the model's pure forward (`modelRun`).

The kernel reads the graph by evaluating the lowering, at a cost quadratic in the nodes, since it
keeps an array as a list. A larger computation is better stated on a graph given as data, such as a
capture.
-/

@[expose] public section

namespace TorchLean.IR

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

/-! ## The graphs of programs and models -/

section Graphs

variable {α : Type} [Storage α]

/-- The graph of a lowering, and the graph with no node where the lowering fails. -/
def graphOf (r : Except String (LoweredGraph α)) : LoweredGraph α :=
  match r with
  | .ok g => g
  | .error _ => { graph := { nodes := #[], outputs := #[] }, payload := {} }

variable [Context α]

/-- The graph of an `Ops` program of one input, lowered with no parameters (`IR.lowerForward`). -/
def programGraph {σ τ : Shape}
    (program : ∀ {m : Type → Type} [Monad m] [Ops (m := m) (α := α)],
      Ops.Ref (m := m) (α := α) σ → m (Ops.Ref (m := m) (α := α) τ)) : LoweredGraph α :=
  graphOf (IR.lowerForward (paramShapes := []) (fun {_} _ _ x => program x) .nil)

/-- The graph of a model at a state, lowered in evaluation mode with its layer paths
(`IR.lowerSequential`). -/
def modelGraph {σ τ : Shape} (model : nn.Sequential σ τ)
    (state : TensorPack α (nn.Sequential.stateShapes model)) : LoweredGraph α :=
  graphOf (IR.lowerSequential model state)

/-- The pure forward of a model at a state, in evaluation mode: `nn.Sequential.forwardState` under
the pure interpreter. -/
def modelRun {σ τ : Shape} (model : nn.Sequential σ τ)
    (state : TensorPack α (nn.Sequential.stateShapes model)) (x : Tensor α σ) : Tensor α τ :=
  nn.Sequential.forwardState (m := Id) model .eval state x

end Graphs

/-! ## Functions with a graph that computes them -/

section TensorFunction

variable {α : Type} [Storage α] [Context α] [Stored α] {σ τ : Shape}

/-- **`g` computes `run`**: on every input `x`, read at the value port of shape `σ`, the graph
evaluates to `run x`, one value at the value port of shape `τ`. -/
def Computes (g : LoweredGraph α) (run : Tensor α σ → Tensor α τ) : Prop :=
  ∀ x, g.graph.eval g.payload [⟨.value σ, x⟩] = .ok [⟨.value τ, run x⟩]

/-- A graph that computes a function computes every function equal to it at every input. -/
theorem Computes.congr {g : LoweredGraph α} {run run' : Tensor α σ → Tensor α τ}
    (h : Computes g run) (e : ∀ x, run x = run' x) : Computes g run' :=
  fun x => e x ▸ h x

/-- **A Lean tensor function with a graph that computes it**, so that a fact about the graph's runs
is one about the function. -/
structure TensorFunction (α : Type) [Storage α] [Context α] [Stored α] (σ τ : Shape) where
  /-- The function. -/
  run : Tensor α σ → Tensor α τ
  /-- The graph, with the names of its nodes. -/
  graph : LoweredGraph α
  /-- The graph computes the function. -/
  computes : Computes graph run

namespace TensorFunction

variable (F : TensorFunction α σ τ)

/-- The evaluator's trace of the graph on `x`: the outputs of every node. -/
def trace (x : Tensor α σ) : Array (List (ErasedValue α)) :=
  match F.graph.graph.run F.graph.payload [⟨.value σ, x⟩] with
  | .ok t => t
  | .error _ => #[]

/-- The graph runs on every input, to its trace. -/
theorem run_trace (x : Tensor α σ) :
    F.graph.graph.run F.graph.payload [⟨.value σ, x⟩] = .ok (F.trace x) := by
  obtain ⟨t, ht, -⟩ := Except.bind_eq_ok_iff.1 (F.computes x)
  simp [trace, ht]

/-- **The trace's outputs are the function's value.** -/
theorem outputs_trace (x : Tensor α σ) :
    F.graph.graph.outputs.toList.mapM (·.read (F.trace x)) = .ok [⟨.value τ, F.run x⟩] := by
  obtain ⟨t, ht, hout⟩ := Except.bind_eq_ok_iff.1 (F.computes x)
  have : F.trace x = t := by simp [trace, ht]
  rw [this]
  exact hout

/-- The input `x` as an input of the graph, which reads it at its port. -/
def input (x : Tensor α σ) : Inputs (α := α) F.graph.graph :=
  ⟨[⟨.value σ, x⟩], Graph.readsInputs_of_run (F.run_trace x)⟩

/-- **The evaluator's run is allowed** under every predicate on the choices that admits the empty
choice, at which each operator computes as it is, at every node. -/
theorem allowed_trace {C : Fin F.graph.graph.nodes.size → Op.Choice → Prop}
    (hC : ∀ n, C n {}) (x : Tensor α σ) : graphAllowed F.graph C (F.input x) (F.trace x) :=
  allowed_of_run hC (F.input x) (F.run_trace x) (by rw [F.outputs_trace x]; rfl)

end TensorFunction

end TensorFunction

end TorchLean.IR

/-! ## Recording functions and models -/

public meta section

namespace TorchLean.IR

open Lean Meta Elab Term

/-- **The kernel's theorem that `g` computes `run`**, `Computes g run`, whose proof is `rfl`: the
kernel alone evaluates both sides at a symbolic input. It checks the theorem as it checks every
theorem, in the background, so that its work, which grows with the nodes, counts against no
elaboration's heartbeats: a graph that does not compute `run` fails the declaration that states
the claim with the kernel's error. `what` names the function in an error before the check. -/
def computesByKernel (g run : Expr) (what : MessageData) : TermElabM Expr := do
  let statement ← mkAppM ``Computes #[g, run]
  let proof ← forallTelescope (← whnfD statement) fun xs eq => do
    let some (_, lhs, _) := eq.eq? | throwError "`Computes` is not an equation at an input"
    mkLambdaFVars xs (← mkEqRefl lhs)
  tryCatchRuntimeEx (mkAuxTheorem statement proof (kind? := `_computes))
    fun ex => throwError "the graph recorded from {what} could not be shown to compute it: \
      {ex.toMessageData}"

/-- The leading arguments of `TensorFunction` and of `Computes.congr` at the scalar `α` and the
shapes `σ` and `τ`: the scalar, its `Storage`, `Context` and `Stored` instances, and the shapes.
The graph's operators run with the scalar's `Stored` capabilities, the ones a claim reads. -/
def leading (α σ τ : Expr) : TermElabM (Array Expr) := do
  return #[α, ← synthInstance (← mkAppM ``Storage #[α]), ← synthInstance (← mkAppM ``Context #[α]),
    ← synthInstance (← mkAppM ``Stored #[α]), σ, τ]

/-- **The `TensorFunction` of the tensor code `f`**, for `f : Tensor α σ → Tensor α τ` or
`f : Tensor α σ → α`: `f` recorded with its names and lowered, with the recorder's theorem and the
kernel's that the graph computes it. The term is built without unification, since the recorded
terms are large: the kernel checks it with the declaration that uses it. -/
def recordTensorFunction (f : Expr) : TermElabM Expr := do
  let .forallE _ dom cod _ ← whnf (← instantiateMVars (← inferType f))
    | throwError "`{f}` is no function of a tensor"
  let dom ← whnfR dom
  unless dom.isAppOfArity ``Tensor 3 && !cod.hasLooseBVars do
    throwError "`{f}` is no function of a tensor"
  let (α, σ) := (dom.getArg! 0, dom.getArg! 1)
  let cod ← whnfR cod
  let sameScalar ← if cod.isAppOfArity ``Tensor 3 then isDefEq (cod.getArg! 0) α else pure false
  let τ ← if sameScalar then pure (cod.getArg! 1)
    else if ← isDefEq cod α then pure (mkConst ``Shape.scalar)
    else throwError "a recorded function goes from tensors to tensors or scalars of one element \
      type, and `{f}` returns `{cod}`"
  let (a, s, t) := (← exprToSyntax α, ← exprToSyntax σ, ← exprToSyntax τ)
  let programType ← elabType (← `(∀ {m : Type → Type} [Monad m] [TorchLean.Ops (m := m) (α := $a)],
    TorchLean.Ops.Ref (m := m) (α := $a) $s → m (TorchLean.Ops.Ref (m := m) (α := $a) $t)))
  let (program, recorded) ← autograd.recordFunction f true programType
  let g ← mkAppM ``programGraph #[program]
  let (pureRun, run) ← forallTelescope (← inferType recorded) fun ts eq => do
    let some (_, lhs, rhs) := eq.eq? | throwError "the recorder's theorem is not an equation"
    return (← mkLambdaFVars ts lhs, (← mkLambdaFVars ts rhs).eta)
  let toPure ← computesByKernel g pureRun m!"`{f}`"
  let lead ← leading α σ τ
  let computes := mkAppN (mkConst ``Computes.congr) (lead ++ #[g, pureRun, run, toPure, recorded])
  return mkAppN (mkConst ``TensorFunction.mk) (lead ++ #[run, g, computes])

/-- **The `TensorFunction` of a model** at the state it was built with: the graph it lowers to, with
its layer paths, and the kernel's theorem that the graph computes its pure forward. -/
def modelTensorFunction (model : Expr) : TermElabM Expr := do
  let T ← whnfR (← instantiateMVars (← inferType model))
  unless T.isAppOfArity ``nn.Sequential 2 do
    throwError "`{model}` is of type `{T}`, no `nn.Sequential`"
  let state ← mkAppM ``nn.Sequential.initState #[model]
  let g ← mkAppM ``modelGraph #[model, state]
  let run ← mkAppM ``modelRun #[model, state]
  let computes ← computesByKernel g run m!"the model `{model}`"
  return mkAppN (mkConst ``TensorFunction.mk)
    ((← leading (mkConst ``Float) (T.getArg! 0) (T.getArg! 1)) ++ #[run, g, computes])

end TorchLean.IR
