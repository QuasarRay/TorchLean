/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce

/-!
# Recomputing a value that is not finite from inputs scaled by a power of two

`Context.orFinite a b` is `a` when it is finite (`Context.isFinite`), else `b ()` when that is
finite, else `a`. `Tensor.orFinite x fallback` is `x` when every entry is finite, and otherwise
takes `Context.orFinite` at each entry with the entry of `fallback ()`, computed once
(`Tensor.orFinite_apply`). `orFinite_eq_self` reads both at finite values, so over `ℝ` they are the
first value. `Tensor.orFiniteWhere key x fallback` takes an entry of `fallback ()` only where the
entry of `key` is not finite either. Layer, batch and group normalization fall back so, at the
fibers whose scale is not finite, to their computation on the input divided by a power of two.

`Context.rescale old x f` keeps `old` when it is finite (`Context.isFinite`). Otherwise it tries `k
= 1, ..., Nat.log2 n + 2` in order and returns the first finite `f (fun i => x i / 2 ^ k) (1 / 2 ^
k)`, each quotient rounded once by `Algebraic.divNat`, or `old` when none is finite.
`Context.rescaleBy keep n old f` is the same search for a value of any type, such as a state of
several scalars, under the test `keep`: `old` when `keep old` holds, else the first `f k` that
`keep` accepts, else `old`. Both run the one search `Context.rescaleSearch`. In the binary formats
of FloatLib an overflow rounds to an infinity in the encoding `ieee` and to a NaN in `finiteMaxNaN`
and `finiteUnsignedZero`, so either starts the search. In `finite` it saturates at the largest
finite value, so `old` is kept. The caller's `f` evaluates its formula at the scaled inputs and
undoes the scale from `c = 1 / 2 ^ k`. Scaling by a power of two avoids rounding a binary
significand unless the result enters the subnormal range. Trying smaller scales first avoids
unnecessary underflow of the inputs. The search is bounded: it does not guarantee that a candidate
is finite or more accurate. Those properties depend on the inputs, the scalar format, and the
formula supplied by the caller.

The variance `Tensor.var` and the inner sum `LogSoftmax.log1pSum` of the two-level log-softmax
normalizer recompute their sums this way, and the online softmax (`Softmax.onlineAttend`,
`Softmax.onlineWeight`) its normalizer and weighted sum, rescaled together, through `rescaleBy`.
`rescaleBy_eq_self` and `rescale_eq_self` read both at a value that is kept.
-/

@[expose] public section

namespace TorchLean.Context

open Algebraic

variable {α : Type} [Algebraic α]

/-- `a` when it is finite (`Context.isFinite`), else `b ()` when that is finite, else `a`. -/
def orFinite (a : α) (b : Unit → α) : α :=
  if isFinite a then a
  else
    let other := b ()
    if isFinite other then other else a

/-- `orFinite a b` is `a` when `a` is finite. -/
@[simp] theorem orFinite_eq_self {a : α} (b : Unit → α) (h : isFinite a = true) :
    orFinite a b = a := by
  simp [orFinite, h]

/-- The first `f k` that `keep` accepts for `k = 1, ..., Nat.log2 n + 2`, in order, or `old`
when `keep` accepts none of them: the search of `rescaleBy` and `rescale`. -/
def rescaleSearch {β : Type} (keep : β → Bool) (n : Nat) (old : β) (f : Nat → β) : β :=
  ((List.range (Nat.log2 n + 2)).findSome? fun k =>
    let scaled := f (k + 1)
    if keep scaled then some scaled else none).getD old

/-- `old` when `keep old` holds. Otherwise the first `f k` that `keep` accepts for
`k = 1, ..., Nat.log2 n + 2`, in order, or `old` when `keep` accepts none of them
(`rescaleSearch`). -/
def rescaleBy {β : Type} (keep : β → Bool) (n : Nat) (old : β) (f : Nat → β) : β :=
  if keep old then old else rescaleSearch keep n old f

/-- `rescaleBy keep n old f` is `old` when `keep old` holds. -/
theorem rescaleBy_eq_self {β : Type} {keep : β → Bool} {old : β} (n : Nat) (f : Nat → β)
    (h : keep old = true) : rescaleBy keep n old f = old := by
  simp [rescaleBy, h]

/-- `old` when it is finite (`Context.isFinite`). Otherwise the first finite value of
`f (fun i => divNat (x i) (2 ^ k)) (divNat 1 (2 ^ k))` for `k = 1, ..., Nat.log2 n + 2`, or `old`
when none is finite (`rescaleSearch` under `isFinite`). -/
def rescale {n : Nat} (old : α) (x : Fin n → α) (f : (Fin n → α) → α → α) : α :=
  orFinite old fun _ =>
    rescaleSearch isFinite n old fun k => f (fun i => divNat (x i) (2 ^ k)) (divNat 1 (2 ^ k))

/-- `rescale old x f` is `old` when `old` is finite. -/
theorem rescale_eq_self {n : Nat} {old : α} (x : Fin n → α) (f : (Fin n → α) → α → α)
    (h : isFinite old = true) : rescale old x f = old :=
  orFinite_eq_self _ h

end TorchLean.Context

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-- Every entry of a tensor that `all p` accepts satisfies `p`. -/
theorem all_apply {p : α → Bool} {t : Tensor α s} (h : all p t = true) (c : s.Coord) :
    p (t c) = true := by
  have step : ∀ (l : List (Fin (Shape.size s))) (b : Bool),
      l.foldl (fun acc i => acc && p (t.getFlat i)) b = (b && l.all fun i => p (t.getFlat i)) := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih => intro b; simp [ih, Bool.and_assoc]
  rw [all, Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_foldl_finRange, step] at h
  simp only [Bool.true_and, List.all_eq_true, List.mem_finRange, forall_const] at h
  simpa [Tensor.getFlat_eq_get] using h (Shape.Coord.linearize c)

variable [Algebraic α]

/-- `x` when every entry is finite. Otherwise `Context.orFinite` of each entry of `x` and the entry
of `fallback ()`, which is computed once. -/
def orFinite (x : Tensor α s) (fallback : Unit → Tensor α s) : Tensor α s :=
  if all Context.isFinite x then x
  else
    let other := fallback ()
    Tensor.ofCoordFn fun c => Context.orFinite (x c) fun _ => other c

/-- An entry of `orFinite x fallback` is `Context.orFinite` of the entries of `x` and
`fallback ()`. -/
theorem orFinite_apply (x : Tensor α s) (fallback : Unit → Tensor α s) (c : s.Coord) :
    orFinite x fallback c = Context.orFinite (x c) fun _ => fallback () c := by
  unfold orFinite
  split
  · next h => exact (Context.orFinite_eq_self _ (all_apply h c)).symm
  · exact Tensor.get_ofCoordFn _ c

/-- `orFinite x fallback` is `x` when every entry of `x` is finite. -/
@[simp] theorem orFinite_eq_self (x : Tensor α s) (fallback : Unit → Tensor α s)
    (h : ∀ c, Context.isFinite (x c) = true) : orFinite x fallback = x := by
  apply Tensor.ext
  intro c
  rw [orFinite_apply, Context.orFinite_eq_self _ (h c)]

/-- `orFinite x fallback` at the entries where `key` is not finite, and `x` at the others: an entry
of `x` that is not finite is the entry of `fallback ()`, computed once, where that entry of `key`
is not finite and that of `fallback ()` is. -/
def orFiniteWhere (key x : Tensor α s) (fallback : Unit → Tensor α s) : Tensor α s :=
  orFinite x fun _ =>
    let other := fallback ()
    Tensor.ofCoordFn fun c => if Context.isFinite (key c) then x c else other c

/-- An entry of `orFiniteWhere key x fallback` is `Context.orFinite` of the entry of `x` and, where
`key` is not finite, that of `fallback ()`. -/
theorem orFiniteWhere_apply (key x : Tensor α s) (fallback : Unit → Tensor α s) (c : s.Coord) :
    orFiniteWhere key x fallback c =
      Context.orFinite (x c) fun _ => if Context.isFinite (key c) then x c else fallback () c := by
  unfold orFiniteWhere
  rw [orFinite_apply]
  simp only [Tensor.get_ofCoordFn]

/-- `orFiniteWhere key x fallback` is `x` when every entry of `x` is finite. -/
@[simp] theorem orFiniteWhere_eq_self (key x : Tensor α s) (fallback : Unit → Tensor α s)
    (h : ∀ c, Context.isFinite (x c) = true) : orFiniteWhere key x fallback = x :=
  orFinite_eq_self x _ h

end TorchLean.Tensor
