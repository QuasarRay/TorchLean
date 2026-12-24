import VersoManual
import TorchLeanBlueprint.Roles

open Verso.Genre Manual

/-! Guide page: specs of scientific computations: a heat step that keeps its total, a linear solve
through its residual and a Runge-Kutta step equal to its Butcher table. -/

#doc (Manual) "Specs of Scientific Computations" =>
%%%
tag := "specs-science"
file := "Specs-of-Scientific-Computations"
%%%

A spec of a numerical method usually says two things: what the method keeps or computes over the
reals, and how close a floating-point run is to that. Both are one line each.

# The Heat Step
%%%
tag := "specs-science-heat"
%%%

One explicit step of the heat equation on a periodic grid, `u + r * lap` with
`let lap := laplacian u`. Over the reals it keeps the total heat, on a grid of any size and at any
rate, and at a rate of at most `1/2` it keeps nonnegative values nonnegative:

```specSource "TorchLeanSpecExamples/HeatStep.lean"
/-- TorchLean's evaluator over the reals, and the total heat kept. -/
spec Conserves extends strict where
  dtype = real
  accumulate = real
  require conserves total

/-- **The heat step on eight points keeps the total heat** over the reals. -/
theorem conserves : (traced step8) meets Conserves :=
  meets_conserves (1 / 4) _ (fun _ => rfl) (by decide +kernel) (by decide +kernel)
    (by decide +kernel)
```

`traced step8` is the graph recorded from the Lean function `step8`. `conserves` is the eight-point
step at the rate `1/4`, a corollary of `meets_conserves`, which holds for every graph that computes
a heat step, reads one input and runs its operators' own orders. The same code in binary64 is
checked on one run against the exact step on the same input:

```specSource "TorchLeanSpecExamples/HeatStep.lean"
/-- A run's output within `1e-12` of the exact step on its input, entry by entry. -/
spec Accurate where
  require out within 1e-12 of exact

/-- **The binary64 step is within `1e-12` of the exact step** on this run, entry by entry, checked
in exact rationals by the notation's checker (`Formula.check_iff`). -/
theorem run_checked : (Accurate : Description Call).required heatCall args64 result64 := by
  rw [required_iff, ← record_map]
  exact (Formula.check_iff _ _).1 (by decide +kernel)
```

`exact` reads the step over the reals, and the notation's checker compares in exact rationals, so
the kernel checks the run entry by entry.

# A Linear Solve
%%%
tag := "specs-science-solve"
%%%

A spec of a solver says nothing about its algorithm. It is the residual relation, which any solver
that returns a solution meets:

```specSource "TorchLeanSpecExamples/LinearSolve.lean"
/-- **A solve through its residual**: on a lower-triangular system with no zero on its diagonal,
each row of `A out` within `1e-10` of `b`. -/
spec Solved where
  assume LowerTriangular A
  require sum (A[i, j] * out[j]) over j within 1e-10 of b[i]

/-- **Forward substitution meets the residual relation** over the reals, on every size. -/
theorem forward_meets (n : ℕ) : (solver (n := n) forwardSolve) meets Solved :=
  solver_meets forwardSolve fun A b hA i => by
    rw [forwardSolve_solves hA, sub_self, abs_zero]
    norm_num

/-- **The binary64 run meets the residual relation**, checked in exact rational arithmetic by the
notation's checker (`Formula.check_iff`). -/
theorem run_checked :
    (Solved : Description Call).required (solver (n := 3) forwardSolve) args64 (result64 x64) := by
  rw [required_iff, ← record_map]
  exact (Formula.check_iff _ _).1 (by decide +kernel)

/-- **A tampered output is rejected** by the same check. -/
theorem tampered_rejected :
    ¬ (Solved : Description Call).required (solver (n := 3) forwardSolve) args64
      (result64 tampered) := by
  rw [required_iff, ← record_map, ← Formula.check_iff]
  decide +kernel
```

`forward_meets` is forward substitution over the reals, at every size. `run_checked` is one
binary64 run on a 3 by 3 system, and the same check rejects that run with its last entry moved by
one.

# A Runge-Kutta Step
%%%
tag := "specs-science-ode"
%%%

An explicit Runge-Kutta method is its Butcher table, and `Butcher.step` is one step of the method
of any table, over any field. The classical step of the harmonic oscillator, written as tensor
code, is over the reals the step of the classical table:

```specSource "TorchLeanSpecExamples/ODEStep.lean"
/-- TorchLean's evaluator over the reals, and the output the classical table's step. -/
spec RK4 extends strict where
  dtype = real
  accumulate = real
  require IsRK4Step x out

/-- **The tensor code of the classical Runge-Kutta step is, over the reals, the step of its Butcher
table.** -/
theorem rk4_meets : (traced rk4Real) meets RK4 :=
  meets_rk4 _ (fun _ => rfl) (by decide +kernel) (by decide +kernel) (by decide +kernel)
```

`StepOf Butcher.rk4 field dt x out` is an ordinary Lean definition used as a requirement, so the
language needs no word for it. The Fourier layer of {ref "specs-six-words"}[the first page] is the
fourth scientific example, a spectral truncation in float32 and float64.
