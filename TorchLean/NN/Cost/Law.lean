/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Algebra.Order.Ring.Defs
public import Mathlib.Algebra.Order.BigOperators.Group.List
public import TorchLean.NN.Profiler.Event

/-!
# The cost law

One law predicts the time of a node from what it does. A node's work is a count per `Cost.Term`:
its FLOPs at its format, the bytes of its ports, the kernels it launches one by one, the kernels
it runs inside a replayed graph, its ATen calls, the host's nodes, native calls and waits for the
device, the bytes staged between host and device, and the host's heartbeats, the small
allocations of its Lean work. A chip is one constant per term: the
seconds one unit costs (`1 / peak` for FLOPs, `1 / bandwidth` for bytes). The law is

  `time θ x = max (x flops * θ flops) (x bytes * θ bytes) + Σ x t * θ t`

over the other terms `t` (`Term.overheads`): the compute or the memory traffic, whichever is
longer, plus every overhead. A graph's time is the sum over its nodes in the order they run
(`total`). Nothing in the law names an operator or a device: the counts come from the op table and
the run, the constants from a fit of the chip (`TorchLean.Cost.Fit`).

The law is stated once over any type with addition, multiplication and a maximum; the runtime
evaluates it at `Float`. Over an ordered semiring:

- `time_nonneg`: nonnegative constants and counts give a nonnegative time.
- `time_mono`: with nonnegative constants, more of any count never predicts less time.
- `time_add_le`: one node doing the work of two never predicts more time than the two apart, so
  fusing nodes, which keeps their work and drops launches, is predicted no slower.
- `time_sum_le_total`: the same for a whole list of nodes.

These say what the law is. That a chip follows it is measured, not proved: `Cost.Report` prints
the predicted time beside the measured one.
-/

@[expose] public section

namespace TorchLean
namespace Cost

/-- What the law counts for a node. -/
inductive Term
  /-- FLOPs and transcendental evaluations, at the node's format (`Op.work`). -/
  | flops
  /-- Bytes of the node's input and output ports at the format's width (`Port.bytes`). -/
  | bytes
  /-- Kernels launched one by one. -/
  | launches
  /-- Kernels run inside a replayed graph. -/
  | graphKernels
  /-- ATen operator calls. -/
  | atenCalls
  /-- Nodes the host ran: operator and backward spans. -/
  | nodes
  /-- Native calls the host made. -/
  | calls
  /-- Waits of the host for the device. -/
  | syncs
  /-- Bytes staged between host and device. -/
  | staged
  /-- The host's heartbeats: the small allocations of its Lean work (`IO.getNumHeartbeats`). -/
  | heartbeats
  deriving DecidableEq, Repr, Inhabited

enumeration_names Term

namespace Term

/-- Whether the term is a throughput, written per second in a chip's file (FLOPs, bytes and
staged bytes), rather than a latency, written in nanoseconds. -/
def throughput : Term → Bool
  | flops | bytes | staged => true
  | _ => false

/-- The terms added after the maximum: every term but FLOPs and bytes. -/
def overheads : List Term := all.filter fun t => t != flops && t != bytes

end Term

/-- One value per term: a node's counts, or a chip's seconds per unit. -/
abbrev Terms (α : Type) := Term → α

section Law

variable {α : Type} [Add α] [Mul α] [Max α] [Zero α]

/-- **The law**: the compute or the memory traffic, whichever takes longer, plus every overhead,
for constants `θ` (seconds per unit) and counts `x`. -/
def time (θ x : Terms α) : α :=
  max (x .flops * θ .flops) (x .bytes * θ .bytes) + (Term.overheads.map fun t => x t * θ t).sum

/-- The time of nodes run one after another: the sum of their times. -/
def total (θ : Terms α) (xs : List (Terms α)) : α :=
  (xs.map (time θ)).sum

end Law

section Laws

variable {α : Type} [Semiring α] [LinearOrder α] [IsOrderedRing α]

/-- Nonnegative constants and counts give a nonnegative time. -/
theorem time_nonneg {θ x : Terms α} (hθ : ∀ t, 0 ≤ θ t) (hx : ∀ t, 0 ≤ x t) : 0 ≤ time θ x :=
  add_nonneg (le_max_of_le_left (mul_nonneg (hx _) (hθ _)))
    (List.sum_nonneg fun _ h => by
      obtain ⟨t, -, rfl⟩ := List.mem_map.mp h
      exact mul_nonneg (hx t) (hθ t))

/-- With nonnegative constants, more of any count never predicts less time. -/
theorem time_mono {θ x y : Terms α} (hθ : ∀ t, 0 ≤ θ t) (h : ∀ t, x t ≤ y t) :
    time θ x ≤ time θ y :=
  add_le_add
    (max_le_max (mul_le_mul_of_nonneg_right (h _) (hθ _))
      (mul_le_mul_of_nonneg_right (h _) (hθ _)))
    (List.sum_le_sum fun t _ => mul_le_mul_of_nonneg_right (h t) (hθ t))

/-- One node doing the work of two is never predicted slower than the two apart: the maximum of
sums is at most the sum of maxima, and the overheads add. -/
theorem time_add_le (θ x y : Terms α) : time θ (x + y) ≤ time θ x + time θ y := by
  have overheads : (Term.overheads.map fun t => (x + y) t * θ t).sum =
      (Term.overheads.map fun t => x t * θ t).sum +
        (Term.overheads.map fun t => y t * θ t).sum := by
    simp only [Pi.add_apply, add_mul, List.sum_map_add]
  have compute : max ((x + y) .flops * θ .flops) ((x + y) .bytes * θ .bytes) ≤
      max (x .flops * θ .flops) (x .bytes * θ .bytes) +
        max (y .flops * θ .flops) (y .bytes * θ .bytes) := by
    simp only [Pi.add_apply, add_mul]
    exact max_add_add_le_max_add_max
  calc time θ (x + y)
      ≤ max (x .flops * θ .flops) (x .bytes * θ .bytes) +
          max (y .flops * θ .flops) (y .bytes * θ .bytes) +
          ((Term.overheads.map fun t => x t * θ t).sum +
            (Term.overheads.map fun t => y t * θ t).sum) := by
        rw [time, overheads]; exact add_le_add_left compute _
    _ = time θ x + time θ y := by simp only [time]; exact add_add_add_comm _ _ _ _

omit [IsOrderedRing α] in
/-- The empty node takes no time. -/
theorem time_zero (θ : Terms α) : time θ 0 = 0 := by
  simp [time]

/-- Nodes merged into one are never predicted slower than the nodes one after another. -/
theorem time_sum_le_total (θ : Terms α) (xs : List (Terms α)) : time θ xs.sum ≤ total θ xs := by
  induction xs with
  | nil => simp [total, time_zero]
  | cons x xs ih =>
    rw [List.sum_cons, total, List.map_cons, List.sum_cons]
    exact (time_add_le θ x xs.sum).trans (add_le_add le_rfl ih)

end Laws

end Cost
end TorchLean
