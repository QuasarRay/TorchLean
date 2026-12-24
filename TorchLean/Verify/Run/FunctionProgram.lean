/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Function
public meta import TorchLean.Verify.Run.Function

/-!
# Functions put together from recorded pieces

The recorder of tensor functions reads arithmetic, products, sums, `relu`, `sigmoid` and `tanh` of
tensors. A function that also takes roots, exponentials or logarithms of tensors is put together
here from pieces the recorder reads, with the operators between them.

* `FunctionProgram f` is a program with the theorem that the pure interpreter runs it as `f`.
  `FunctionProgram.piece f` is the recorder's program of `f`.
* `comp`, `sqrt`, `exp`, `log`, `abs`, `add`, `sub`, `mul` and `div` in its namespace put programs
  together, each with its theorem.
* `FunctionProgram.function` is the function with the graph of its program, a `TensorFunction`. The
  kernel checks that the graph evaluates as the pure interpreter runs the program, as it
  does for a recorded function.
-/

@[expose] public section

namespace TorchLean.IR

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

variable {α : Type} [Storage α] [Context α] {σ τ ρ : Shape}

/-- A program of one input for every interpreter of the operators. -/
abbrev FunctionProgram.Code (α : Type) [Storage α] [Context α] (σ τ : Shape) : Type 1 :=
  ∀ {m : Type → Type} [Monad m] [Ops (m := m) (α := α)],
    Ops.Ref (m := m) (α := α) σ → m (Ops.Ref (m := m) (α := α) τ)

/-- The program under the pure interpreter, a function of tensors. -/
abbrev FunctionProgram.Code.pureRun (p : FunctionProgram.Code α σ τ) (x : Tensor α σ) :
    Tensor α τ :=
  letI : Ops (m := Id) (α := α) := TorchLean.instOpsId
  p (m := Id) x

/-- **A program of `f`**, with the theorem that the pure interpreter runs it as `f`. -/
structure FunctionProgram (f : Tensor α σ → Tensor α τ) where
  /-- The program. -/
  program : FunctionProgram.Code α σ τ
  /-- The pure interpreter runs it as `f`. -/
  runs : ∀ x, FunctionProgram.Code.pureRun program x = f x

namespace FunctionProgram

/-- The recorder's program of `f` and its theorem. -/
meta def record : Lean.Elab.Tactic.TacticM Unit := do
  let g ← Lean.Elab.Tactic.getMainGoal
  g.withContext do
    let args := (← Lean.instantiateMVars (← g.getType)).getAppArgs
    let #[α, s, c, σ, τ, f] := args | throwError "a recording has the type `FunctionProgram f`"
    let (program, fact) ← autograd.recordFunction f true
      (Lean.mkAppN (Lean.mkConst ``FunctionProgram.Code) #[α, s, c, σ, τ])
    g.assign (Lean.mkAppN (Lean.mkConst ``FunctionProgram.mk) (args ++ #[program, fact]))

/-- The recording of `f`. -/
def piece (f : Tensor α σ → Tensor α τ)
    (r : FunctionProgram f := by run_tac TorchLean.IR.FunctionProgram.record) :
    FunctionProgram f := r

variable {f g : Tensor α σ → Tensor α τ}

/-- `g` after `f`. -/
def comp {g : Tensor α τ → Tensor α ρ} (b : FunctionProgram g) (a : FunctionProgram f) :
    FunctionProgram fun x => g (f x) where
  program x := do b.program (← a.program x)
  runs x := (b.runs _).trans (congrArg g (a.runs x))

/-- The square root of every entry of `f`. -/
def sqrt (a : FunctionProgram f) : FunctionProgram fun x => Tensor.sqrt (f x) where
  program x := do Ops.apply (Op.sqrt .unclamped) (← a.program x, ())
  runs x := congrArg (fun y => Tensor.sqrt y) (a.runs x)

/-- The exponential of every entry of `f`. -/
def exp (a : FunctionProgram f) : FunctionProgram fun x => (f x).exp where
  program x := do Ops.apply Op.exp (← a.program x, ())
  runs x := congrArg (fun y => Tensor.exp y) (a.runs x)

/-- The logarithm of every entry of `f`. -/
def log (a : FunctionProgram f) : FunctionProgram fun x => (f x).log where
  program x := do Ops.apply Op.log (← a.program x, ())
  runs x := congrArg (fun y => Tensor.log y) (a.runs x)

/-- The absolute value of every entry of `f`. -/
def abs (a : FunctionProgram f) : FunctionProgram fun x => (f x).abs where
  program x := do Ops.apply Op.abs (← a.program x, ())
  runs x := congrArg (fun y => Tensor.abs y) (a.runs x)

/-- The sum of `f` and `g`. -/
def add (a : FunctionProgram f) (b : FunctionProgram g) : FunctionProgram fun x => f x + g x where
  program x := do Ops.apply Op.add (← a.program x, ← b.program x, ())
  runs x := congrArg₂ (· + ·) (a.runs x) (b.runs x)

/-- The difference of `f` and `g`. -/
def sub (a : FunctionProgram f) (b : FunctionProgram g) : FunctionProgram fun x => f x - g x where
  program x := do Ops.apply Op.sub (← a.program x, ← b.program x, ())
  runs x := congrArg₂ (· - ·) (a.runs x) (b.runs x)

/-- The product of `f` and `g`, entry by entry. -/
def mul (a : FunctionProgram f) (b : FunctionProgram g) : FunctionProgram fun x => f x * g x where
  program x := do Ops.apply Op.mul (← a.program x, ← b.program x, ())
  runs x := congrArg₂ (· * ·) (a.runs x) (b.runs x)

/-- The quotient of `f` and `g`, entry by entry. -/
def div (a : FunctionProgram f) (b : FunctionProgram g) : FunctionProgram fun x => f x / g x where
  program x := do Ops.apply (Op.div .none) (← a.program x, ← b.program x, ())
  runs x := congrArg₂ (· / ·) (a.runs x) (b.runs x)

/-- The kernel's theorem that a graph computes a function (`computesByKernel`). -/
meta def compute : Lean.Elab.Tactic.TacticM Unit := do
  let g ← Lean.Elab.Tactic.getMainGoal
  g.withContext do
    let args := (← Lean.instantiateMVars (← g.getType)).getAppArgs
    g.assign (← computesByKernel args[args.size - 2]! args[args.size - 1]! m!"the program")

/-- **The function with the graph of its program.** -/
def function [Stored α] (r : FunctionProgram f)
    (computes : Computes (programGraph r.program)
      (FunctionProgram.Code.pureRun r.program) := by
        run_tac TorchLean.IR.FunctionProgram.compute) :
    TensorFunction α σ τ where
  run := f
  graph := programGraph r.program
  computes := computes.congr r.runs

end FunctionProgram

end TorchLean.IR
