/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Blocked
public import FloatLib.Numerics.Reduction.Error
public import FloatLib.Numerics.Refine.Level
public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Tensor.Reduce.TreeError

import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Error bounds for dot products with fused multiply-add

A dot product computed with fused multiply-add forms each product inside the step that adds it,
`fma x y z = x · y + z` with one rounding. This module bounds the rounding error of such a dot
product computed in any order in which no step combines two products still to be formed, and
applies the bound to FloatLib's blocked dot product.

## Example

```lean
import TorchLean.Tensor.Reduce.FusedDot

open TorchLean.FusedDot

-- The dot product of `a = (1, 2, 3, 4, 5)` and `b = (1, 1, 1, 1, 1)` in blocks of 2: a chain of
-- fused multiply-adds from 0 in each block, then the three block sums from left to right.
def a (k : Nat) : Int := k + 1
def b (_ : Nat) : Int := 1

#eval kernelTree 0 a b 2 5 none
#eval (kernelTree 0 a b 2 5 none).eval (step (fun x y z => x * y + z) (· + ·) 0) id
-- The depth `d` and the count of nodes `n` of the bound below: (4, 7).
#eval ((kernelTree 0 a b 2 5 none).depth, (kernelTree 0 a b 2 5 none).nodeCount)
```

## The bound

The order of the computation is a `ReductionTree` whose leaves are its operands (`Operand`): a
value, or a pair whose product is still to be formed. The step `step fma add zero` adds two
values, takes the fused multiply-add of a pair onto a value, and combines two pairs by two fused
multiply-adds from `zero`.

`abs_eval_sub_le` bounds the error of any such tree over any type of values read as reals by `r`.
When the fused multiply-add has the local error `u · (|x · y| + |z|) + η` and the addition the
local error `u · (|x| + |y|) + η` wherever their result satisfies a predicate `ok` (for floating
point, that it is finite), and no node of the tree combines two pairs, the result is within

  `((1 + u)^d - 1) · S + n · (1 + u)^d · η`

of the exact sum, `d` the depth of the tree, `n` its count of nodes and `S` the sum over its
leaves of `|x|` for a value `x` and `|x · y|` for a pair. Only the result needs to satisfy `ok`:
the premises on the operations carry it down to every step. It is the case of one carrier of
`abs_eval_fusedStep_sub_le`, where the operands are in `β` and the partial sums in `γ`
(`fusedStep`), and the fused multiply-add is asked its local error only at the pairs the leaves
hold.

FloatLib's `BlockedDot.kernelEntry`, the dot product over `K` terms in blocks of width `w`, a chain
of fused multiply-adds from `zero` in each block and the block partials added from left to right,
is such a tree (`kernelTree`, `eval_kernelTree`). Its depth is at most `⌈K / w⌉ + w` and it has at
most `K + ⌈K / w⌉` nodes, so `abs_kernelEntry_sub_le` bounds it, for `w > 0`, against the exact
`s + Σ aₖ bₖ`, `s` the optional start value, or `0` without one.

The facts about trees this uses hold for any tree, step and type of values. They are in
`TorchLean.ReductionTree`. In `TorchLean/Tensor/Reduce/TreeError.lean`: a property of results that
a step has only when both operands have it holds at every node of a tree whose result has it
(`allNodes_of_eval`), the nodes of a left chain (`allNodes_leftChain`), and the bound by the depth
of FloatLib's `mixedBudget`, the local errors of a tree carried through its steps
(`mixedBudget_le_depth`). In `TorchLean/Tensor/Reduce/Schedule.lean`: the nodes of a substitution
(`allNodes_bind`, `nodeCount_bind`).

## Verifying a kernel

A kernel that computes a dot product with fused multiply-add in some order of its own is verified
in three steps:

1. Write its order as a tree over `Operand β`, with the pairs `.inr (a k, b k)` at the leaves and
   `.inl zero`, or `.inl start`, where an accumulator starts. Substitution
   (`TorchLean.ReductionTree.bind`) and the schedules of `TorchLean.ReductionSchedule` build it
   from the kernel's loops; `kernelTree` is an example.
2. Prove that the kernel computes the value of the tree under `step fma add zero` by unfolding its
   loops, as `eval_kernelTree` does for `kernelEntry`, and that no node combines two pairs, as
   `allNodes_kernelTree` does.
3. Apply `abs_eval_sub_le`, reading the exact sum with `ReductionTree.eval_add_eq_sum` or as
   `eval_add_kernelTree` does, and bound the depth and the count of nodes.

`TorchLean.IEEE754.abs_kernelEntry_sub_le` is the bound of `kernelEntry` for IEEE 754 fused
multiply-add and addition at every format.

## Witnesses: which products are fused

A spec that allows fused multiply-add lets each product and the sum that adds it round once or
twice. One dot product of `n` terms is then described by a `Witness n`: a tree over the leaves
`Leaf.zero` (the zero of the partial sums, at any number of leaves), `Leaf.start`, `Leaf.value i`
(term `i`, its product formed and rounded) and `Leaf.pair i` (term `i`, its factors fused into the
node above). `Witness.Admissible` asks each term once, the start value once when there is one and
never otherwise, no node with two pairs and no lone pair; `admissible?` decides it in linear time.
A witness follows an order (`Witness.Follows`) when its zeros and start value read as the start
leaf and its terms as entries give the order's tree, and is rounded (`Witness.Rounded`) when it has
no pair (`Witness.rounded?` decides it). `Witness.ofOrder` is the rounded witness of an order of a
sum from zero, and `Witness.order` the order a witness adds its terms in, the order `ofTree` of its
tree, which every admissible witness follows (`Witness.follows_order`).

`Witness.kernel w K start` is the witness of FloatLib's `BlockedDot.kernelEntry`: in each block of
`w` terms a chain of fused multiply-adds from the zero, and the block partials added from left to
right, from the first one or from the start value. For `w > 0` it is admissible
(`Witness.admissible_kernel`), and it is `kernelTree` with symbolic leaves (`Witness.map_kernel`),
so at a scalar's own arithmetic it computes `kernelEntry` (`Dot.native_eval_kernel`).

`Dot β γ` is the arithmetic of one dot product with operands in `β` and partial sums in `γ`: the
conversions `up` and `down`, the rounded product `mul`, the addition, the fused multiply-add and the
zero. `Dot.eval D w start a b` evaluates the witness by `fusedStep` and converts back, and
`Dot.family allowed D start` is every result over the admissible witnesses `allowed` admits, a
FloatLib `Spec`. Along the witness of an order it is the order's fold (`Dot.eval_ofOrder`), so
where no product may be fused the family of an order is its fold alone (`Dot.family_rounded`).

`Dot.abs_eval_sub_le` bounds every admissible witness at once: a result that satisfies `ok` is
within

  `((1 + u)(1 + uMul)(1 + v)^d - 1) · (|s| + Σ |aᵢ bᵢ|) + k (1 + u)(1 + v)^d ηMul`
  `+ m (1 + u)(1 + v)^d ε + η`

of `s + Σ aᵢ bᵢ`, `d` the depth, `m` the nodes and `k` the value leaves of the witness. The
rounded products have the error `uMul · |aᵢ bᵢ| + ηMul`, asked only at the value leaves; the fused
multiply-add and the addition have the local errors of `abs_eval_fusedStep_sub_le` at `v` and `ε`,
the fused multiply-add asked only at the pair leaves; the start value converts exactly and the
result converts back with the error `u · |x| + η`. No sign of `η` or `ηMul` is assumed, so at the
witness of an order with products rounded in the operands' carrier it has the statement of
`TorchLean.WideSum.abs_fold_sub_le` as a case. `TorchLean.IEEE754.abs_eval_native_sub_le` and
`TorchLean.IEEE754.abs_eval_wide_sub_le` are its instances at IEEE formats.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
- P. Blanchard, N. J. Higham, T. Mary, *A class of fast and accurate summation algorithms*,
  SIAM J. Sci. Comput. 42(3), A1541–A1557, 2020, DOI 10.1137/19M1257780: blocked summation.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open FloatLib.Numerics.BlockedDot (blockCount blockDot blockPartial kernelEntry kernelEntry_eq_sum)
open FloatLib.Numerics.Refine (Spec Refines Level.bits)

namespace TorchLean.FusedDot

variable {α β : Type*}

/-! ## Trees of fused multiply-adds -/

/-- An operand of a dot product computed with fused multiply-add: a value of the carrier (`inl`),
or a pair whose product is still to be formed (`inr`). -/
abbrev Operand (β : Type*) := β ⊕ (β × β)

/-- The step of a dot product computed with `fma x y z = x · y + z`, its addition `add` and its
zero: two values are added, a pair and a value give the fused multiply-add of the pair onto the
value, and two pairs give the second pair's fused multiply-add onto the first pair's from `zero`.
The result is a value. -/
def step (fma : β → β → β → β) (add : β → β → β) (zero : β) : Operand β → Operand β → Operand β
  | .inl x, .inl y => .inl (add x y)
  | .inl acc, .inr (x, y) => .inl (fma x y acc)
  | .inr (x, y), .inl acc => .inl (fma x y acc)
  | .inr (x, y), .inr (x', y') => .inl (fma x' y' (fma x y zero))

/-- The result of a step is a value. -/
@[simp] theorem isLeft_step (fma : β → β → β → β) (add : β → β → β) (zero : β)
    (x y : Operand β) : (step fma add zero x y).isLeft = true := by
  rcases x with _ | ⟨_, _⟩ <;> rcases y with _ | ⟨_, _⟩ <;> rfl

/-- The real reading of an operand under the reading `r` of the carrier: a pair reads as the
product of the readings of its entries. -/
noncomputable def toReal (r : β → ℝ) : Operand β → ℝ
  | .inl x => r x
  | .inr (x, y) => r x * r y

/-- Every entry of the operand satisfies `ok`. -/
def AllEntries (ok : β → Prop) : Operand β → Prop
  | .inl x => ok x
  | .inr (x, y) => ok x ∧ ok y

/-! ## Operands and partial sums in two carriers -/

/-- The step of a dot product whose operands are in `β` and whose partial sums are in `γ`, with a
fused multiply-add `fma x y z = x · y + z` that rounds once into `γ`, the addition `add` of `γ` and
its zero: two partial sums are added, a pair and a partial sum give the fused multiply-add of the
pair onto it, and two pairs give the second pair's fused multiply-add onto the first pair's from
`zero`. The result is a partial sum. -/
def fusedStep {γ : Type*} (fma : β → β → γ → γ) (add : γ → γ → γ) (zero : γ) :
    γ ⊕ (β × β) → γ ⊕ (β × β) → γ ⊕ (β × β)
  | .inl x, .inl y => .inl (add x y)
  | .inl acc, .inr (x, y) => .inl (fma x y acc)
  | .inr (x, y), .inl acc => .inl (fma x y acc)
  | .inr (x, y), .inr (x', y') => .inl (fma x' y' (fma x y zero))

/-- `step` is `fusedStep` with operands and partial sums in one carrier. -/
theorem step_eq_fusedStep (fma : β → β → β → β) (add : β → β → β) (zero : β) :
    step fma add zero = fusedStep fma add zero := by
  funext x y
  rcases x with _ | ⟨_, _⟩ <;> rcases y with _ | ⟨_, _⟩ <;> rfl

/-- The reading of an operand in two carriers: a partial sum by `r'`, a pair by the product of the
readings `r` of its factors. -/
noncomputable def reading {γ : Type*} (r : β → ℝ) (r' : γ → ℝ) : γ ⊕ (β × β) → ℝ
  | .inl z => r' z
  | .inr (x, y) => r x * r y

/-- `toReal` is `reading` with operands and partial sums in one carrier. -/
theorem toReal_eq_reading (r : β → ℝ) : toReal r = reading r r := by
  funext x
  rcases x with _ | ⟨_, _⟩ <;> rfl

section TwoCarriers

variable {γ : Type*} {fma : β → β → γ → γ} {add : γ → γ → γ} {zero : γ}

/-- A subtree whose result is a pair is a leaf: every step returns a partial sum. -/
theorem mem_of_eval_eq_inr {value : α → γ ⊕ (β × β)} {t : ReductionTree α} {p : β × β}
    (h : t.eval (fusedStep fma add zero) value = .inr p) : Sum.inr p ∈ t.leaves.map value := by
  cases t with
  | leaf a => exact List.mem_singleton.2 h.symm
  | node a b =>
    revert h
    simp only [ReductionTree.eval]
    generalize a.eval (fusedStep fma add zero) value = x
    generalize b.eval (fusedStep fma add zero) value = y
    rcases x with _ | ⟨_, _⟩ <;> rcases y with _ | ⟨_, _⟩ <;> simp [fusedStep]

/-- At every node of a tree whose pairs are among `L`, with no node taking two pairs and a result
that is a partial sum satisfying `ok` (or a pair), each operand that is a partial sum satisfies
`ok` and the step has the local error `u · (|x| + |y|) + η` in the readings, when the fused
multiply-add of each pair of `L` and the addition have it wherever their result satisfies `ok`. -/
private theorem allNodes_fused (value : α → γ ⊕ (β × β)) (r : β → ℝ) (r' : γ → ℝ)
    (ok : γ → Prop) {u η : ℝ} (L : List (γ ⊕ (β × β)))
    (hfma : ∀ x y, Sum.inr (x, y) ∈ L → ∀ z, ok (fma x y z) → ok z ∧
      |r' (fma x y z) - (r x * r y + r' z)| ≤ u * (|r x * r y| + |r' z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r' (add x y) - (r' x + r' y)| ≤ u * (|r' x| + |r' y|) + η) :
    ∀ t : ReductionTree α, (∀ a ∈ t.leaves, value a ∈ L) →
      t.AllNodes (fusedStep fma add zero) value (fun x y => x.isLeft ∨ y.isLeft) →
      (t.eval (fusedStep fma add zero) value).elim ok (fun _ => True) →
      t.AllNodes (fusedStep fma add zero) value fun x y =>
        x.elim ok (fun _ => True) ∧ y.elim ok (fun _ => True) ∧
          |reading r r' (fusedStep fma add zero x y) - (reading r r' x + reading r r' y)| ≤
            u * (|reading r r' x| + |reading r r' y|) + η := by
  intro t
  induction t with
  | leaf _ => exact fun _ _ _ => trivial
  | node a b ha hb =>
    intro hL hshape hres
    have hLa : ∀ c ∈ a.leaves, value c ∈ L := fun c hc =>
      hL c (by simp [ReductionTree.leaves, hc])
    have hLb : ∀ c ∈ b.leaves, value c ∈ L := fun c hc =>
      hL c (by simp [ReductionTree.leaves, hc])
    have pairs : ∀ (s : ReductionTree α) (p : β × β), (∀ c ∈ s.leaves, value c ∈ L) →
        s.eval (fusedStep fma add zero) value = .inr p → Sum.inr p ∈ L := fun s p hs h => by
      obtain ⟨c, hc, e⟩ := List.mem_map.1 (mem_of_eval_eq_inr h)
      exact e ▸ hs c hc
    obtain ⟨sa, sb, hxy⟩ := hshape
    have pa := pairs a
    have pb := pairs b
    revert hres hxy pa pb
    simp only [ReductionTree.eval, ReductionTree.AllNodes]
    generalize hx : a.eval (fusedStep fma add zero) value = x
    generalize hy : b.eval (fusedStep fma add zero) value = y
    intro hres hxy pa pb
    rcases x with x | ⟨x₁, x₂⟩ <;> rcases y with y | ⟨y₁, y₂⟩
    · obtain ⟨okx, oky, e⟩ := hadd x y hres
      exact ⟨ha hLa sa (by rw [hx]; exact okx), hb hLb sb (by rw [hy]; exact oky), okx, oky, e⟩
    · obtain ⟨okx, e⟩ := hfma y₁ y₂ (pb _ hLb rfl) x hres
      refine ⟨ha hLa sa (by rw [hx]; exact okx), hb hLb sb (by rw [hy]; trivial), okx, trivial,
        ?_⟩
      simp only [fusedStep, reading]
      rw [add_comm (r' x), add_comm |r' x|]
      exact e
    · obtain ⟨oky, e⟩ := hfma x₁ x₂ (pa _ hLa rfl) y hres
      exact ⟨ha hLa sa (by rw [hx]; trivial), hb hLb sb (by rw [hy]; exact oky), trivial, oky, e⟩
    · simp at hxy

/-- A property of the leaves read off a tree at every node: when both operands of every node
have it, and the result does, every leaf has it. -/
private theorem forall_leaves_of_allNodes {value : α → γ ⊕ (β × β)}
    {Q : γ ⊕ (β × β) → Prop} {t : ReductionTree α}
    (h : t.AllNodes (fusedStep fma add zero) value fun x y => Q x ∧ Q y)
    (hres : Q (t.eval (fusedStep fma add zero) value)) : ∀ c ∈ t.leaves, Q (value c) := by
  induction t with
  | leaf c => simpa [ReductionTree.leaves, ReductionTree.eval] using hres
  | node a b ha hb =>
    intro c hc
    simp only [ReductionTree.leaves, List.mem_append] at hc
    exact hc.elim (ha h.1 h.2.2.1 c) (hb h.2.1 h.2.2.2 c)

/-- **The error of a dot product with operands in `β` and partial sums in `γ`**, computed with
fused multiply-add in the order of a tree.

The fused multiply-add of each pair at a leaf and the addition have the local errors
`u · (|x · y| + |z|) + η` and `u · (|x| + |y|) + η` wherever their result satisfies `ok`, which then
holds at the partial sum they take. When no node of the tree combines two pairs and the result is
a partial sum that satisfies `ok` (or a lone pair), the result is within
`((1 + u)^d - 1) · Σ |xᵢ| + n · (1 + u)^d · η` of the exact sum of the leaves, `xᵢ` the readings of
the leaves (a pair reads as the product of its factors), `d` the depth of the tree and `n` its
count of nodes. The pairs need only be those the leaves hold. -/
theorem abs_eval_fusedStep_sub_le (t : ReductionTree α) (fma : β → β → γ → γ) (add : γ → γ → γ)
    (zero : γ) (value : α → γ ⊕ (β × β)) (r : β → ℝ) (r' : γ → ℝ) (ok : γ → Prop) {u η : ℝ}
    (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfma : ∀ x y, Sum.inr (x, y) ∈ t.leaves.map value → ∀ z, ok (fma x y z) → ok z ∧
      |r' (fma x y z) - (r x * r y + r' z)| ≤ u * (|r x * r y| + |r' z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r' (add x y) - (r' x + r' y)| ≤ u * (|r' x| + |r' y|) + η)
    (hshape : t.AllNodes (fusedStep fma add zero) value fun x y => x.isLeft ∨ y.isLeft)
    (hresult : (t.eval (fusedStep fma add zero) value).elim ok fun _ => True) :
    |reading r r' (t.eval (fusedStep fma add zero) value) -
        t.eval (· + ·) (reading r r' ∘ value)| ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs (reading r r' ∘ value) +
        t.nodeCount * (1 + u) ^ t.depth * η := by
  have hlocal := allNodes_fused value r r' ok (t.leaves.map value) hfma hadd t
    (fun c hc => List.mem_map_of_mem hc) hshape hresult
  exact (t.abs_eval_sub_exact_le_mixedBudget _ value (reading r r') u η hu
    (TorchLean.ReductionTree.allNodes_imp₂ (fun _ _ h _ => h.2.2) hlocal hlocal)).trans
    (TorchLean.ReductionTree.mixedBudget_le_depth _ hu hη t)

end TwoCarriers

/-- The error of a dot product computed with fused multiply-add in the order of a tree.

The operations have the local errors `u · (|x · y| + |z|) + η` and `u · (|x| + |y|) + η` wherever
their result satisfies `ok`, which then holds at their operands (for floating point, `ok` is
finiteness, which a finite result forces on its operands). When no node of the tree combines two
pairs and the result satisfies `ok`, the result is within
`((1 + u)^d - 1) · Σ |xᵢ| + n · (1 + u)^d · η` of the exact sum of the leaves, `xᵢ` the readings
of the leaves, `d` the depth of the tree and `n` its count of nodes. It is
`abs_eval_fusedStep_sub_le` with operands and partial sums in one carrier. -/
theorem abs_eval_sub_le (t : ReductionTree α) (fma : β → β → β → β) (add : β → β → β)
    (zero : β) (value : α → Operand β) (r : β → ℝ) (ok : β → Prop) {u η : ℝ} (hu : 0 ≤ u)
    (hη : 0 ≤ η)
    (hfma : ∀ x y z, ok (fma x y z) → ok x ∧ ok y ∧ ok z ∧
      |r (fma x y z) - (r x * r y + r z)| ≤ u * (|r x * r y| + |r z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ u * (|r x| + |r y|) + η)
    (hshape : t.AllNodes (step fma add zero) value fun x y => x.isLeft ∨ y.isLeft)
    (hfinite : AllEntries ok (t.eval (step fma add zero) value)) :
    |toReal r (t.eval (step fma add zero) value) - t.eval (· + ·) (toReal r ∘ value)| ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs (toReal r ∘ value) +
        t.nodeCount * (1 + u) ^ t.depth * η := by
  rw [step_eq_fusedStep] at hshape hfinite ⊢
  rw [toReal_eq_reading]
  refine abs_eval_fusedStep_sub_le t fma add zero value r r ok hu hη
    (fun x y _ z hz => (hfma x y z hz).2.2) hadd hshape ?_
  generalize t.eval (fusedStep fma add zero) value = res at hfinite ⊢
  rcases res with _ | ⟨_, _⟩
  · exact hfinite
  · trivial

/-! ## The blocked dot product -/

/-- The tree of a chain of fused multiply-adds from `zero` over the terms `[lo, hi)`. -/
def dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) : ReductionTree (Operand β) :=
  .leftChain (.inl zero) ((List.range' lo (hi - lo)).map fun k => .inr (a k, b k))

/-- The tree of block `u` of width `w` over `K` terms: the terms `[u w, min ((u + 1) w, K))`. -/
def blockTree (zero : β) (a b : ℕ → β) (w K u : ℕ) : ReductionTree (Operand β) :=
  dotTree zero a b (u * w) (min ((u + 1) * w) K)

/-- The tree of `BlockedDot.kernelEntry`: the block trees substituted into the chain over the
blocks, which starts from the first block, or from `start` when there is one. -/
def kernelTree (zero : β) (a b : ℕ → β) (w K : ℕ) : Option β → ReductionTree (Operand β)
  | none => TorchLean.ReductionTree.bind (ReductionSchedule.chain (blockCount w K))
      fun u => blockTree zero a b w K u
  | some start => TorchLean.ReductionTree.bind
      (.leftChain none ((List.range' 0 (blockCount w K)).map some))
      fun i => i.elim (.leaf (.inl start)) fun u => blockTree zero a b w K u

/-- The chain of fused multiply-adds is `BlockedDot.blockDot`. -/
theorem eval_dotTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (lo hi : ℕ) :
    (dotTree zero a b lo hi).eval (step fma add zero) id = .inl (blockDot fma zero a b lo hi) := by
  rw [dotTree, ReductionTree.eval_leftChain, List.foldl_map, blockDot]
  exact List.foldl_hom Sum.inl fun _ _ => rfl

/-- The tree of `kernelEntry` computes `kernelEntry`. -/
theorem eval_kernelTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).eval (step fma add zero) id =
      .inl (kernelEntry fma add zero a b w K start) := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).eval (step fma add zero) id =
      .inl (blockPartial fma zero a b w K u) := eval_dotTree fma add zero a b _ _
  cases start with
  | none =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionSchedule.chain,
      ReductionTree.eval_leftChain, hblock, kernelEntry]
    exact List.foldl_hom Sum.inl fun _ _ => rfl
  | some start =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionTree.eval_leftChain,
      List.foldl_map, Option.elim_none, Option.elim_some, hblock, ReductionTree.eval, id_eq,
      kernelEntry]
    exact List.foldl_hom Sum.inl fun _ _ => rfl

/-- Under an addition, a chain of fused multiply-adds whose zero reads as `0` and whose pairs read
as products is the chain of exact multiply-adds of the readings. -/
theorem eval_add_dotTree {R : Type*} [AddCommMonoid R] [Mul R] (zero : β) (a b : ℕ → β)
    (lo hi : ℕ) (g : Operand β → R) (p q : ℕ → R) (hzero : g (.inl zero) = 0)
    (hpair : ∀ k, g (.inr (a k, b k)) = p k * q k) :
    (dotTree zero a b lo hi).eval (· + ·) g = blockDot (fun x y z => x * y + z) 0 p q lo hi := by
  rw [dotTree, ReductionTree.eval_leftChain, List.foldl_map, blockDot, hzero]
  exact List.foldl_ext _ _ _ fun acc k _ => by rw [hpair, add_comm]

/-- Under an addition, the tree of `kernelEntry`, its zero reading as `0` and its pairs as
products, is `kernelEntry` of the exact multiply-add over the readings. -/
theorem eval_add_kernelTree {R : Type*} [AddCommMonoid R] [Mul R] (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) (g : Operand β → R) (p q : ℕ → R) (hzero : g (.inl zero) = 0)
    (hpair : ∀ k, g (.inr (a k, b k)) = p k * q k) :
    (kernelTree zero a b w K start).eval (· + ·) g =
      kernelEntry (fun x y z => x * y + z) (· + ·) 0 p q w K (start.map fun s => g (.inl s)) := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).eval (· + ·) g =
      blockPartial (fun x y z => x * y + z) 0 p q w K u :=
    eval_add_dotTree zero a b _ _ g p q hzero hpair
  cases start with
  | none =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionSchedule.chain,
      ReductionTree.eval_leftChain, hblock, Option.map_none, kernelEntry]
  | some start =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionTree.eval_leftChain,
      List.foldl_map, Option.elim_none, Option.elim_some, hblock, ReductionTree.eval,
      Option.map_some, kernelEntry]

/-- A chain over `[lo, hi)` is `hi - lo` steps deep. -/
theorem depth_dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) :
    (dotTree zero a b lo hi).depth = hi - lo := by
  rw [dotTree, ReductionTree.depth_leftChain, List.length_map, List.length_range']

/-- A chain over `[lo, hi)` has `hi - lo` nodes. -/
theorem nodeCount_dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) :
    (dotTree zero a b lo hi).nodeCount = hi - lo := by
  rw [dotTree, ReductionTree.nodeCount_leftChain, List.length_map, List.length_range']

/-- The tree of `kernelEntry` is at most `⌈K / w⌉ + w` steps deep. -/
theorem depth_kernelTree_le (zero : β) (a b : ℕ → β) (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).depth ≤ blockCount w K + w := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).depth ≤ w := by
    rw [blockTree, depth_dotTree, Nat.add_mul, Nat.one_mul]
    have := Nat.min_le_left (u * w + w) K
    omega
  cases start with
  | none =>
    refine (TorchLean.ReductionTree.depth_bind_le _ _ (d := w) fun u _ => hblock u).trans ?_
    rw [ReductionSchedule.depth_chain]
    omega
  | some start =>
    refine (TorchLean.ReductionTree.depth_bind_le _ _ (d := w) ?_).trans ?_
    · rintro (_ | u) _
      · simp [ReductionTree.depth]
      · exact hblock u
    · rw [ReductionTree.depth_leftChain, List.length_map, List.length_range']

private theorem sum_blockLength (w K n : ℕ) :
    ((List.range n).map fun u => min ((u + 1) * w) K - u * w).sum = min (n * w) K := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, Nat.add_mul,
      Nat.one_mul]
    omega

/-- The tree of `kernelEntry` has at most `K + ⌈K / w⌉` nodes: one for each term and one for each
block partial added. -/
theorem nodeCount_kernelTree_le (zero : β) (a b : ℕ → β) (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).nodeCount ≤ K + blockCount w K := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).nodeCount = min ((u + 1) * w) K - u * w :=
    nodeCount_dotTree zero a b _ _
  cases start with
  | none =>
    have hleaves : (ReductionSchedule.chain (blockCount w K)).leaves =
        List.range (blockCount w K - 1 + 1) := by
      simp only [ReductionSchedule.chain, ReductionTree.leaves_leftChain]
      rw [List.range_eq_range', List.range'_succ, Nat.zero_add]
    have hcount : (ReductionSchedule.chain (blockCount w K)).nodeCount = blockCount w K - 1 := by
      simp only [ReductionSchedule.chain, ReductionTree.nodeCount_leftChain, List.length_range']
    rw [kernelTree, TorchLean.ReductionTree.nodeCount_bind, hleaves, hcount]
    simp only [hblock]
    rw [sum_blockLength]
    have := Nat.min_le_right ((blockCount w K - 1 + 1) * w) K
    omega
  | some start =>
    rw [kernelTree, TorchLean.ReductionTree.nodeCount_bind, ReductionTree.nodeCount_leftChain,
      ReductionTree.leaves_leftChain]
    simp only [List.map_cons, List.map_map, List.sum_cons, List.length_map, List.length_range,
      Function.comp_def, Option.elim_none, Option.elim_some, ReductionTree.nodeCount, hblock,
      ← List.range_eq_range', sum_blockLength]
    have := Nat.min_le_right (blockCount w K * w) K
    omega

/-- No node of the tree of `kernelEntry` combines two pairs: the left operand of every node is a
value. -/
theorem allNodes_kernelTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).AllNodes (step fma add zero) id fun x _ => x.isLeft := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).AllNodes (step fma add zero) id
      fun x _ => x.isLeft :=
    TorchLean.ReductionTree.allNodes_leftChain _ _ rfl fun _ _ => isLeft_step _ _ _ _ _
  cases start with
  | none =>
    rw [kernelTree, TorchLean.ReductionTree.allNodes_bind]
    refine ⟨TorchLean.ReductionTree.allNodes_leftChain _ _ ?_ fun _ _ => isLeft_step _ _ _ _ _,
      fun u _ => hblock u⟩
    simp only [blockTree, eval_dotTree, Sum.isLeft_inl]
  | some start =>
    rw [kernelTree, TorchLean.ReductionTree.allNodes_bind]
    refine ⟨TorchLean.ReductionTree.allNodes_leftChain _ _ rfl fun _ _ => isLeft_step _ _ _ _ _,
      ?_⟩
    rintro (_ | u) _
    · trivial
    · exact hblock u

/-- The error of `BlockedDot.kernelEntry` against the exact dot product, for a fused multiply-add
and an addition with the local errors `u · (|x · y| + |z|) + η` and `u · (|x| + |y|) + η` wherever
their result satisfies `ok`, which then holds at their operands, and a zero that reads as `0`.
When the entry satisfies `ok`, it is within
`((1 + u)^(⌈K / w⌉ + w) - 1) · (|s| + Σ |aₖ| |bₖ|) + (K + ⌈K / w⌉) · (1 + u)^(⌈K / w⌉ + w) · η`
of `s + Σ aₖ bₖ`, `s` the reading of the start value, or `0` without one. -/
theorem abs_kernelEntry_sub_le (fma : β → β → β → β) (add : β → β → β) (zero : β)
    (a b : ℕ → β) {w : ℕ} (hw : 0 < w) (K : ℕ) (start : Option β) (r : β → ℝ) (ok : β → Prop)
    {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfma : ∀ x y z, ok (fma x y z) → ok x ∧ ok y ∧ ok z ∧
      |r (fma x y z) - (r x * r y + r z)| ≤ u * (|r x * r y| + |r z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ u * (|r x| + |r y|) + η)
    (hzero : r zero = 0) (hfinite : ok (kernelEntry fma add zero a b w K start)) :
    |r (kernelEntry fma add zero a b w K start) -
        ((start.map r).getD 0 + ∑ k ∈ Finset.range K, r (a k) * r (b k))| ≤
      ((1 + u) ^ (blockCount w K + w) - 1) *
          ((start.map fun s => |r s|).getD 0 + ∑ k ∈ Finset.range K, |r (a k)| * |r (b k)|) +
        (K + blockCount w K) * (1 + u) ^ (blockCount w K + w) * η := by
  have heval := eval_kernelTree fma add zero a b w K start
  have hmain := abs_eval_sub_le (kernelTree zero a b w K start) fma add zero id r ok hu hη hfma
    hadd (TorchLean.ReductionTree.allNodes_imp₂ (fun _ _ h _ => .inl h)
      (allNodes_kernelTree fma add zero a b w K start)
      (allNodes_kernelTree fma add zero a b w K start)) (by rw [heval]; exact hfinite)
  rw [heval] at hmain
  have hexact : (kernelTree zero a b w K start).eval (· + ·) (toReal r ∘ id) =
      (start.map r).getD 0 + ∑ k ∈ Finset.range K, r (a k) * r (b k) :=
    (eval_add_kernelTree zero a b w K start _ (fun k => r (a k)) (fun k => r (b k)) hzero
      fun _ => rfl).trans (kernelEntry_eq_sum _ _ w K hw _)
  have habs : (kernelTree zero a b w K start).sumAbs (toReal r ∘ id) =
      (start.map fun s => |r s|).getD 0 + ∑ k ∈ Finset.range K, |r (a k)| * |r (b k)| :=
    (eval_add_kernelTree zero a b w K start _ (fun k => |r (a k)|) (fun k => |r (b k)|)
      (by simp [toReal, hzero]) fun k => abs_mul (r (a k)) (r (b k))).trans
      (kernelEntry_eq_sum _ _ w K hw _)
  have hS := (kernelTree zero a b w K start).sumAbs_nonneg (toReal r ∘ id)
  have hpow : (1 + u) ^ (kernelTree zero a b w K start).depth ≤
      (1 + u) ^ (blockCount w K + w) :=
    pow_le_pow_right₀ (le_add_of_nonneg_right hu) (depth_kernelTree_le zero a b w K start)
  have hN : ((kernelTree zero a b w K start).nodeCount : ℝ) ≤ K + blockCount w K := by
    exact_mod_cast nodeCount_kernelTree_le zero a b w K start
  rw [← hexact, ← habs]
  exact hmain.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hpow 1) hS)
    (mul_le_mul_of_nonneg_right (mul_le_mul hN hpow (by positivity) (by positivity)) hη))

/-! ## Witnesses: which products a dot product fuses -/

/-- A leaf of the tree of one dot product of `n` terms: the zero of the partial sums, which may sit
at any number of leaves where a lane or a block starts; the start value; term `i` with its product
formed and rounded; or term `i` as the pair of its factors, which the node above takes into a fused
multiply-add. -/
inductive Leaf (n : Nat) where
  /-- The zero of the partial sums. -/
  | zero
  /-- The start value. -/
  | start
  /-- Term `i`, its product formed and rounded. -/
  | value (i : Fin n)
  /-- Term `i`, the pair of its factors. -/
  | pair (i : Fin n)
  deriving DecidableEq, Repr

/-- How one dot product of `n` terms is computed: the tree of its additions over its leaves. Read
with each zero and start leaf as the start leaf `none` and each term as entry `i`
(`Leaf.term?`), it is the tree of an order (`Witness.Follows`). -/
abbrev Witness (n : Nat) := ReductionTree (Leaf n)

namespace Leaf

variable {n : Nat}

/-- The term a leaf reads, and `none` at the zero and at the start value. -/
def term? : Leaf n → Option (Fin n)
  | zero | start => none
  | value i | pair i => some i

/-- Whether the leaf is a term whose product is formed and rounded. -/
def isValue : Leaf n → Bool
  | value _ => true
  | _ => false

/-- Whether the leaf is a term whose factors go into a fused multiply-add. -/
def isPair : Leaf n → Bool
  | pair _ => true
  | _ => false

end Leaf

namespace Witness

variable {n : Nat}

/-- Whether the witness is one pair leaf. -/
def isPair : Witness n → Bool
  | .leaf l => l.isPair
  | .node _ _ => false

/-- Whether no node of the witness takes two pairs. -/
def noPairPair : Witness n → Bool
  | .leaf _ => true
  | .node a b => !(isPair a && isPair b) && noPairPair a && noPairPair b

/-- The count of terms whose product the witness forms and rounds. -/
def valueCount (w : Witness n) : Nat := w.leaves.countP Leaf.isValue

/-- **An admissible witness** of a dot product of `n` terms, from a start value when `start`: it
reads each term once, as a value or as a pair; the start value once when there is one and never
otherwise; no node takes two pairs; and it is not one pair. -/
structure Admissible (w : Witness n) (start : Bool) : Prop where
  /-- Each term is read once. -/
  terms : (w.leaves.filterMap Leaf.term?).Perm (List.finRange n)
  /-- The start value is read once when there is one, and never otherwise. -/
  starts : w.leaves.count .start = if start then 1 else 0
  /-- No node takes two pairs. -/
  pairs : w.noPairPair = true
  /-- The witness is not one pair. -/
  root : w.isPair = false

/-- `Admissible`, decided: one pass over the leaves for the terms (`ReduceOrder.isPermRange`), one
for the start leaves and one over the tree for the pairs. -/
def admissible? (w : Witness n) (start : Bool) : Bool :=
  Tensor.ReduceOrder.isPermRange ((w.leaves.filterMap Leaf.term?).map Fin.val) n &&
    w.leaves.count .start == (if start then 1 else 0) && w.noPairPair && !w.isPair

/-- `admissible?` decides `Admissible`. -/
theorem admissible?_iff {w : Witness n} {start : Bool} :
    w.admissible? start = true ↔ w.Admissible start := by
  simp only [admissible?, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_eq_eq_not, Bool.not_true,
    Tensor.ReduceOrder.isPermRange_map_val_iff]
  exact ⟨fun ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ => ⟨h₁, h₂, h₃, h₄⟩,
    fun ⟨h₁, h₂, h₃, h₄⟩ => ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩⟩

/-- The witness follows the order `o`: read with each zero and start leaf as the start leaf and
each term as its entry, it is the order's tree. -/
def Follows (o : Tensor.ReduceOrder) (w : Witness n) : Prop := w.map Leaf.term? = o.tree n

/-- Whether a witness follows an order is decided by comparing the two trees. -/
instance (o : Tensor.ReduceOrder) (w : Witness n) : Decidable (w.Follows o) :=
  inferInstanceAs (Decidable (w.map Leaf.term? = o.tree n))

/-- The witness fuses no product: it has no pair. -/
def Rounded (w : Witness n) : Prop := ∀ l ∈ w.leaves, l.isPair = false

/-- A witness with no pair has no node that takes two and is not one. -/
theorem noPairPair_of_rounded {w : Witness n} (h : w.Rounded) :
    w.noPairPair = true ∧ w.isPair = false := by
  induction w with
  | leaf l => exact ⟨rfl, h l (List.mem_singleton_self l)⟩
  | node a b ha hb =>
    have ha' := ha fun l hl => h l (List.mem_append_left _ hl)
    have hb' := hb fun l hl => h l (List.mem_append_right _ hl)
    exact ⟨by simp [noPairPair, ha'.1, hb'.1, ha'.2], rfl⟩

/-- Relabelling the leaves of a tree and then undoing it gives the tree back. -/
private theorem map_map_of_leftInverse {γ δ : Type*} {f : γ → δ} {g : δ → γ}
    (h : ∀ x, g (f x) = x) (t : ReductionTree γ) : (t.map f).map g = t := by
  induction t with
  | leaf x => exact congrArg ReductionTree.leaf (h x)
  | node a b ha hb => exact congrArg₂ ReductionTree.node ha hb

/-- The witness of an order of a sum from zero: each start leaf is a zero and each entry a term
whose product is formed and rounded. -/
def ofOrder (o : Tensor.ReduceOrder) (n : Nat) : Witness n :=
  (o.tree n).map (Option.elim · .zero .value)

/-- The witness of an order follows it. -/
theorem follows_ofOrder (o : Tensor.ReduceOrder) (n : Nat) : (ofOrder o n).Follows o :=
  map_map_of_leftInverse (fun x => by cases x <;> rfl) _

/-- The witness of an order fuses no product. -/
theorem rounded_ofOrder (o : Tensor.ReduceOrder) (n : Nat) : (ofOrder o n).Rounded := by
  intro l hl
  rw [ofOrder, ReductionTree.leaves_map] at hl
  obtain ⟨x, -, rfl⟩ := List.mem_map.1 hl
  cases x <;> rfl

/-- The witness of an order of a sum from zero is admissible. -/
theorem admissible_ofOrder (o : Tensor.ReduceOrder) (n : Nat) : (ofOrder o n).Admissible false where
  terms := by
    have h : (Leaf.term? ∘ fun x : Option (Fin n) => x.elim .zero .value) = id := by
      funext x
      cases x <;> rfl
    rw [ofOrder, ReductionTree.leaves_map, List.filterMap_map, h]
    exact o.filterMap_leaves_tree_perm n
  starts := by
    rw [ofOrder, ReductionTree.leaves_map]
    simp only [Bool.false_eq_true, ↓reduceIte, List.count_eq_zero]
    intro hl
    obtain ⟨x, -, hx⟩ := List.mem_map.1 hl
    cases x <;> simp at hx
  pairs := (noPairPair_of_rounded (rounded_ofOrder o n)).1
  root := (noPairPair_of_rounded (rounded_ofOrder o n)).2

/-- The witness of an order has the depth of the order's tree. -/
@[simp] theorem depth_ofOrder (o : Tensor.ReduceOrder) (n : Nat) :
    (ofOrder o n).depth = (o.tree n).depth :=
  ReductionTree.depth_map _ _

/-- The witness of an order has the nodes of the order's tree. -/
@[simp] theorem nodeCount_ofOrder (o : Tensor.ReduceOrder) (n : Nat) :
    (ofOrder o n).nodeCount = (o.tree n).nodeCount := by
  have h := ReductionTree.length_leaves (ofOrder o n)
  rw [ofOrder, ReductionTree.leaves_map, List.length_map, ReductionTree.length_leaves] at h
  rw [ofOrder]
  omega

/-- The witness of an order rounds the product of each of its `n` terms. -/
@[simp] theorem valueCount_ofOrder (o : Tensor.ReduceOrder) (n : Nat) :
    (ofOrder o n).valueCount = n := by
  have h : (Leaf.isValue ∘ fun x : Option (Fin n) => x.elim .zero .value) = fun x => x.isSome := by
    funext x
    cases x <;> rfl
  rw [valueCount, ofOrder, ReductionTree.leaves_map, List.countP_map, h]
  have hlen := (o.filterMap_leaves_tree_perm n).length_eq
  rw [List.length_filterMap_eq_countP, List.length_finRange] at hlen
  exact hlen

/-- A rounded witness from zero that follows an order is the order's witness: the order's fold of
the rounded products is the only dot product that fuses none. -/
theorem eq_ofOrder {o : Tensor.ReduceOrder} {w : Witness n} (hf : w.Follows o)
    (hr : w.Rounded) (hw : w.Admissible false) : w = ofOrder o n := by
  have hstart : ∀ l ∈ w.leaves, l ≠ .start := fun l hl e => by
    have := List.count_pos_iff.2 (e ▸ hl)
    rw [hw.starts] at this
    exact absurd this (by decide)
  have keep : ∀ t : Witness n, (∀ l ∈ t.leaves, l ≠ .start ∧ l.isPair = false) →
      (t.map Leaf.term?).map (Option.elim · .zero .value) = t := by
    intro t ht
    induction t with
    | leaf l =>
      obtain ⟨h₁, h₂⟩ := ht l (List.mem_singleton_self l)
      cases l with
      | zero => rfl
      | start => exact absurd rfl h₁
      | value i => rfl
      | pair i => cases h₂
    | node a b ha hb =>
      simp only [ReductionTree.map]
      rw [ha fun l hl => ht l (List.mem_append_left _ hl),
        hb fun l hl => ht l (List.mem_append_right _ hl)]
  rw [ofOrder, ← hf]
  exact (keep w fun l hl => ⟨hstart l hl, hr l hl⟩).symm


/-- Whether a witness fuses no product, decided in one pass over its leaves. -/
def rounded? (w : Witness n) : Bool := w.leaves.all fun l => !l.isPair

/-- `rounded?` decides `Rounded`. -/
theorem rounded?_iff {w : Witness n} : w.rounded? = true ↔ w.Rounded := by
  simp [rounded?, Rounded]

/-- The order a witness adds its terms in: its tree, each zero and start leaf read as the start
value and each term as its entry (`Tensor.ReduceOrder.ofTree`). -/
def order (w : Witness n) : Tensor.ReduceOrder := .ofTree (w.map fun l => l.term?.map Fin.val)

/-- The terms of a list of leaves, read as entries below `n`, are counted as the terms. -/
private theorem count_map_term (l : List (Leaf n)) (i : Fin n) :
    (l.map fun x => x.term?.map Fin.val).count (some i.val) = (l.filterMap Leaf.term?).count i := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.map_cons, List.filterMap_cons, List.count_cons, ih]
    cases x <;> simp [Leaf.term?, List.count_cons, Fin.val_inj]

/-- **An admissible witness follows its own order.** -/
theorem follows_order {w : Witness n} {start : Bool} (hw : w.Admissible start) :
    w.Follows w.order := by
  have key : ∀ t : Witness n, Tensor.ReduceOrder.prune (Tensor.ReduceOrder.entry n)
      (t.map fun l => l.term?.map Fin.val) = some (t.map Leaf.term?) := by
    intro t
    induction t with
    | leaf l =>
      cases l <;> simp [ReductionTree.map, Tensor.ReduceOrder.prune, Tensor.ReduceOrder.entry,
        Leaf.term?]
    | node a b ha hb => simp [ReductionTree.map, Tensor.ReduceOrder.prune, ha, hb]
  have hcount : ∀ i < n, (w.map fun l => l.term?.map Fin.val).leaves.count (some i) = 1 := by
    intro i hi
    rw [ReductionTree.leaves_map, count_map_term w.leaves ⟨i, hi⟩, hw.terms.count_eq]
    exact List.count_eq_one_of_mem (List.nodup_finRange n) (List.mem_finRange _)
  show w.map Leaf.term? = (Tensor.ReduceOrder.ofTree _).tree n
  rw [Tensor.ReduceOrder.tree_ofTree_of_count hcount, key]
  rfl

/-- Term `k` of `n` as a pair of factors, and the zero at a position past the last term. -/
def pairAt (n k : Nat) : Leaf n := if h : k < n then .pair ⟨k, h⟩ else .zero

/-- The witness of block `u` of width `w` over `K` terms: a chain of fused multiply-adds from the
zero over the terms `[u w, min ((u + 1) w, K))`. -/
def kernelBlock (w K u : Nat) : Witness K :=
  .leftChain .zero ((List.range' (u * w) (min ((u + 1) * w) K - u * w)).map (pairAt K))

/-- **The witness of FloatLib's `BlockedDot.kernelEntry`** over `K` terms in blocks of `w`: in each
block a chain of fused multiply-adds from the zero, and the block partials added from left to
right, from the first one, or from the start value when `start`. It is `kernelTree` with
symbolic leaves (`map_kernel`). -/
def kernel (w K : Nat) : Bool → Witness K
  | false =>
      TorchLean.ReductionTree.bind (ReductionSchedule.chain (blockCount w K)) (kernelBlock w K)
  | true => TorchLean.ReductionTree.bind
      (.leftChain none ((List.range' 0 (blockCount w K)).map some))
      fun i => i.elim (.leaf .start) (kernelBlock w K)

/-- A term of a block lies below the count of terms. -/
private theorem lt_of_mem_block {w K u k : Nat}
    (hk : k ∈ List.range' (u * w) (min ((u + 1) * w) K - u * w)) : k < K := by
  obtain ⟨h₁, h₂⟩ := List.mem_range'_1.mp hk
  omega

/-- **The kernel's witness is the tree of `kernelTree`**: read with the zero at the zero leaves,
term `k` as the pair of `a k` and `b k`, and the start value at the start leaf. -/
theorem map_kernel {w K : Nat} {f : Leaf K → Operand β} {z : β} {a b : ℕ → β}
    (hz : f .zero = .inl z) (hpair : ∀ k (h : k < K), f (.pair ⟨k, h⟩) = .inr (a k, b k))
    (start : Option β) (hstart : ∀ s, start = some s → f .start = .inl s) :
    (kernel w K start.isSome).map f = kernelTree z a b w K start := by
  have hblock (u : Nat) : (kernelBlock w K u).map f = blockTree z a b w K u := by
    rw [kernelBlock, Tensor.ReduceOrder.map_leftChain, hz, blockTree, dotTree, List.map_map]
    congr 1
    refine List.map_congr_left fun k hk => ?_
    have hK := lt_of_mem_block hk
    simp only [Function.comp_apply, pairAt, hK, ↓reduceDIte, hpair k hK]
  cases start with
  | none =>
    simp only [Option.isSome_none, kernel, kernelTree, TorchLean.ReductionTree.map_bind, hblock]
  | some s =>
    simp only [Option.isSome_some, kernel, kernelTree, TorchLean.ReductionTree.map_bind]
    congr 1
    funext i
    cases i with
    | none => simp [ReductionTree.map, hstart s rfl]
    | some u => exact hblock u

/-- A left chain of subtrees, from a tree that is not one pair, over subtrees with no node of two
pairs, has no node of two pairs and is not one pair. -/
private theorem noPairPair_foldl {γ : Type*} {f : γ → Witness n} :
    ∀ (l : List γ) (t : Witness n), t.noPairPair = true → t.isPair = false →
      (∀ x ∈ l, (f x).noPairPair = true) →
        (l.foldl (fun acc x => .node acc (f x)) t).noPairPair = true ∧
          (l.foldl (fun acc x => .node acc (f x)) t).isPair = false
  | [], _, ht, hp, _ => ⟨ht, hp⟩
  | x :: l, t, ht, hp, hl => by
    refine noPairPair_foldl l _ ?_ rfl fun y hy => hl y (List.mem_cons_of_mem x hy)
    simp [noPairPair, ht, hp, hl x List.mem_cons_self]

/-- A block of the kernel's witness has no node of two pairs and is not one pair. -/
private theorem noPairPair_kernelBlock (w K u : Nat) :
    (kernelBlock w K u).noPairPair = true ∧ (kernelBlock w K u).isPair = false :=
  noPairPair_foldl (f := ReductionTree.leaf) _ (.leaf .zero) rfl rfl fun _ _ => rfl

/-- A block of the kernel's witness has no start leaf. -/
private theorem count_start_kernelBlock (w K u : Nat) :
    (kernelBlock w K u).leaves.count .start = 0 := by
  rw [kernelBlock, ReductionTree.leaves_leftChain, List.count_eq_zero]
  intro h
  simp only [List.mem_cons, reduceCtorEq, List.mem_map, false_or] at h
  obtain ⟨k, -, hk⟩ := h
  unfold pairAt at hk
  split at hk <;> cases hk

/-- The terms of positions read as pairs below `n` are the positions below `n`. -/
private theorem filterMap_pairAt (l : List Nat) :
    ((l.map (pairAt n)).filterMap Leaf.term?).map Fin.val = l.filter (· < n) := by
  induction l with
  | nil => rfl
  | cons k l ih =>
    by_cases hk : k < n
    · have hp : pairAt n k = .pair ⟨k, hk⟩ := by simp [pairAt, hk]
      simp only [List.map_cons, hp, List.filterMap_cons, Leaf.term?, ih, List.filter_cons, hk,
        decide_true, ↓reduceIte]
    · have hp : pairAt n k = .zero := by simp [pairAt, hk]
      simp only [List.map_cons, hp, List.filterMap_cons, Leaf.term?, ih, List.filter_cons, hk,
        decide_false, Bool.false_eq_true, ↓reduceIte]

/-- The terms of a block of the kernel's witness, as positions. -/
private theorem terms_kernelBlock (w K u : Nat) :
    ((kernelBlock w K u).leaves.filterMap Leaf.term?).map Fin.val =
      List.range' (u * w) (min ((u + 1) * w) K - u * w) := by
  rw [kernelBlock, ReductionTree.leaves_leftChain, List.filterMap_cons_none rfl, filterMap_pairAt,
    List.filter_eq_self]
  intro k hk
  simpa using lt_of_mem_block hk

/-- The blocks `0, …, m - 1` of width `w` over `K` terms read the positions below
`min (m w) K`, in order. -/
private theorem flatMap_blocks (w K : Nat) : ∀ m,
    ((List.range m).flatMap fun u => List.range' (u * w) (min ((u + 1) * w) K - u * w)) =
      List.range' 0 (min (m * w) K)
  | 0 => by simp
  | m + 1 => by
    rw [List.range_succ, List.flatMap_append, flatMap_blocks w K m, List.flatMap_singleton]
    have hsucc : (m + 1) * w = m * w + w := by rw [Nat.add_mul, Nat.one_mul]
    by_cases h : m * w ≤ K
    · have happ := List.range'_append (s := 0) (m := m * w)
        (n := min ((m + 1) * w) K - m * w) (step := 1)
      rw [show 0 + 1 * (m * w) = m * w by omega] at happ
      rw [Nat.min_eq_left h, happ]
      congr 1
      omega
    · have h₁ : min (m * w) K = K := Nat.min_eq_right (by omega)
      have h₂ : min ((m + 1) * w) K = K := Nat.min_eq_right (by omega)
      rw [h₁, h₂, show K - m * w = 0 by omega, List.range'_zero, List.append_nil]

/-- The blocks of the kernel's witness hold no start leaf. -/
private theorem count_start_blocks (w K : Nat) (l : List Nat) :
    (l.flatMap fun u => (kernelBlock w K u).leaves).count .start = 0 := by
  rw [List.count_eq_zero]
  intro h
  obtain ⟨u, -, hu⟩ := List.mem_flatMap.1 h
  exact absurd (List.count_pos_iff.2 hu) (by rw [count_start_kernelBlock]; omega)

/-- **The kernel's witness is admissible**: for a positive block width it reads each term once,
the start value once when `start` and never otherwise, and no node of it takes two pairs. -/
theorem admissible_kernel {w : Nat} (hw : 0 < w) (K : Nat) (start : Bool) :
    (kernel w K start).Admissible start := by
  have hcover : min (blockCount w K * w) K = K :=
    Nat.min_eq_right (FloatLib.Numerics.BlockedDot.le_blockCount_mul w K hw)
  have hblocks : ((List.range (blockCount w K)).flatMap fun u =>
      ((kernelBlock w K u).leaves.filterMap Leaf.term?).map Fin.val) = List.range K := by
    simp only [terms_kernelBlock]
    rw [flatMap_blocks, hcover, List.range_eq_range']
  have hterms : ((kernel w K start).leaves.filterMap Leaf.term?).map Fin.val = List.range K := by
    cases start with
    | false =>
      rw [kernel, TorchLean.ReductionTree.leaves_bind, List.filterMap_flatMap, List.map_flatMap]
      by_cases hK : blockCount w K = 0
      · have hK0 : K = 0 := by
          have := FloatLib.Numerics.BlockedDot.le_blockCount_mul w K hw
          rw [hK, Nat.zero_mul] at this
          omega
        subst hK0
        simp [ReductionSchedule.chain, ReductionTree.leaves_leftChain, terms_kernelBlock]
      · obtain ⟨m, hm⟩ : ∃ m, blockCount w K = m + 1 := ⟨_, (Nat.succ_pred_eq_of_ne_zero hK).symm⟩
        have hleaves : (ReductionSchedule.chain (blockCount w K)).leaves =
            List.range (blockCount w K) := by
          rw [hm]
          simp [ReductionSchedule.chain, ReductionTree.leaves_leftChain, List.range_eq_range',
            List.range'_succ]
        rw [hleaves, hblocks]
    | true =>
      rw [kernel, TorchLean.ReductionTree.leaves_bind, ReductionTree.leaves_leftChain,
        List.flatMap_cons, List.flatMap_map, List.filterMap_append, List.map_append,
        List.filterMap_flatMap, List.map_flatMap]
      simp only [Option.elim_none, Option.elim_some, ReductionTree.leaves, List.filterMap_cons,
        Leaf.term?, List.filterMap_nil, List.map_nil, List.nil_append]
      rw [← List.range_eq_range', hblocks]
  have hperm : (kernel w K start).leaves.filterMap Leaf.term? = List.finRange K := by
    apply List.map_injective_iff.2 Fin.val_injective
    rw [hterms, List.map_coe_finRange_eq_range]
  have hstruct : (kernel w K start).noPairPair = true ∧ (kernel w K start).isPair = false := by
    cases start with
    | false =>
      rw [kernel, ReductionSchedule.chain, Tensor.ReduceOrder.bind_leftChain]
      exact noPairPair_foldl _ _ (noPairPair_kernelBlock w K 0).1 (noPairPair_kernelBlock w K 0).2
        fun u _ => (noPairPair_kernelBlock w K u).1
    | true =>
      rw [kernel, Tensor.ReduceOrder.bind_leftChain]
      refine noPairPair_foldl _ _ rfl rfl fun i _ => ?_
      cases i with
      | none => rfl
      | some u => exact (noPairPair_kernelBlock w K u).1
  refine ⟨hperm ▸ List.Perm.refl _, ?_, hstruct.1, hstruct.2⟩
  cases start with
  | false =>
    rw [kernel, TorchLean.ReductionTree.leaves_bind, count_start_blocks]
    rfl
  | true =>
    rw [kernel, TorchLean.ReductionTree.leaves_bind, ReductionTree.leaves_leftChain,
      List.flatMap_cons, List.flatMap_map, List.count_append]
    simp only [Option.elim_none, Option.elim_some, ReductionTree.leaves, List.count_singleton_self,
      count_start_blocks]
    rfl

end Witness

/-- A step of `fusedStep` returns a partial sum. -/
theorem fusedStep_eq_inl {γ : Type*} (fma : β → β → γ → γ) (add : γ → γ → γ) (zero : γ)
    (x y : γ ⊕ (β × β)) : ∃ g, fusedStep fma add zero x y = .inl g := by
  rcases x with _ | ⟨_, _⟩ <;> rcases y with _ | ⟨_, _⟩ <;> exact ⟨_, rfl⟩

/-- Over partial sums alone, `fusedStep` is the addition. -/
theorem eval_fusedStep_inl {γ : Type*} (fma : β → β → γ → γ) (add : γ → γ → γ) (zero : γ)
    (t : ReductionTree α) (g : α → γ) :
    t.eval (fusedStep fma add zero) (Sum.inl ∘ g) = .inl (t.eval add g) := by
  induction t with
  | leaf _ => rfl
  | node a b ha hb => simp only [ReductionTree.eval, ha, hb, fusedStep]

/-- **The arithmetic of one dot product** with operands in `β` and partial sums in `γ`: the start
value and a partial sum converted between the two, a product formed and rounded into a partial
sum, the addition of partial sums, a product added to a partial sum with one rounding, and the zero
of the partial sums. -/
structure Dot (β γ : Type*) where
  /-- The start value as a partial sum. -/
  up : β → γ
  /-- A partial sum converted back to an operand. -/
  down : γ → β
  /-- The product of two operands, formed and rounded, as a partial sum. -/
  mul : β → β → γ
  /-- The addition of partial sums. -/
  add : γ → γ → γ
  /-- The product of two operands added to a partial sum with one rounding. -/
  fma : β → β → γ → γ
  /-- The zero of the partial sums, where a lane or a block starts. -/
  zero : γ

namespace Dot

variable {γ : Type*} {n : Nat}

/-- A dot product at a scalar's own arithmetic: no conversions, the product `x * y`, and the
scalar's addition, fused multiply-add and zero. -/
def native {α : Type*} [Add α] [Mul α] [Zero α] (fma : α → α → α → α) : Dot α α :=
  ⟨id, id, (· * ·), (· + ·), fma, 0⟩

/-- The operand a leaf of a witness reads: the zero, the start value converted (the zero without
one), the rounded product of a term, or the pair of a term's factors. -/
def leaf (D : Dot β γ) (start : Option β) (a b : Fin n → β) : Leaf n → γ ⊕ (β × β)
  | .zero => .inl D.zero
  | .start => .inl ((start.map D.up).getD D.zero)
  | .value i => .inl (D.mul (a i) (b i))
  | .pair i => .inr (a i, b i)

/-- **The dot product of `a` and `b` along the witness `w`**, from `start` when there is one: the
tree evaluated by `fusedStep`, then converted back. A witness that is one pair forms its product by
a fused multiply-add onto zero. -/
def eval (D : Dot β γ) (w : Witness n) (start : Option β) (a b : Fin n → β) : β :=
  D.down ((w.eval (fusedStep D.fma D.add D.zero) (D.leaf start a b)).elim id
    fun p => D.fma p.1 p.2 D.zero)

/-- Along the witness of an order, a dot product is the order's fold of the rounded products from
zero, converted back. -/
theorem eval_ofOrder (D : Dot β γ) (o : Tensor.ReduceOrder) (n : Nat) (a b : Fin n → β) :
    D.eval (Witness.ofOrder o n) none a b =
      D.down (o.fold n D.add D.zero fun i => D.mul (a i) (b i)) := by
  have h : (D.leaf none a b ∘ fun x : Option (Fin n) => x.elim .zero .value) =
      Sum.inl ∘ (·.elim D.zero fun i => D.mul (a i) (b i)) := by
    funext x
    cases x <;> rfl
  simp only [eval, Witness.ofOrder, ReductionTree.eval_map, h, eval_fusedStep_inl, Sum.elim_inl,
    id_eq, Tensor.ReduceOrder.fold]

/-- **Along the kernel's witness, a dot product at a scalar's own arithmetic is FloatLib's blocked
kernel entry** (`BlockedDot.kernelEntry`) with that arithmetic's fused multiply-add. -/
theorem native_eval_kernel {α : Type*} [Add α] [Mul α] [Zero α] (fma : α → α → α → α)
    (w K : Nat) (start : Option α) (a b : ℕ → α) :
    (native fma).eval (Witness.kernel w K start.isSome) start (fun i => a i) (fun i => b i) =
      kernelEntry fma (· + ·) 0 a b w K start := by
  have hmap := Witness.map_kernel (w := w)
    (f := (native fma).leaf start (fun i : Fin K => a i) (fun i => b i)) (z := 0) (a := a) (b := b)
    rfl (fun _ _ => rfl) start (fun s hs => by subst hs; rfl)
  have heval : (Witness.kernel w K start.isSome).eval (fusedStep fma (· + ·) 0)
      ((native fma).leaf start (fun i : Fin K => a i) (fun i => b i)) =
        .inl (kernelEntry fma (· + ·) 0 a b w K start) := by
    rw [← eval_kernelTree fma (· + ·) 0 a b w K start, ← hmap, ReductionTree.eval_map,
      step_eq_fusedStep]
    rfl
  show (native fma).down (Sum.elim id _ ((Witness.kernel w K start.isSome).eval
    (fusedStep fma (· + ·) 0) ((native fma).leaf start (fun i : Fin K => a i) (fun i => b i)))) = _
  rw [heval]
  rfl

/-- **The results a dot product may return when it may fuse products into its additions**: every
dot product by `D` along an admissible witness that `allowed` admits, such as the witnesses that
follow an order (`Witness.Follows`), and the rounded ones among them where no product may be fused
(`Witness.Rounded`). -/
def family (allowed : Witness n → Prop) (D : Dot β γ) (start : Option β) :
    Spec ((Fin n → β) × (Fin n → β)) β :=
  fun ab y => ∃ w, allowed w ∧ w.Admissible start.isSome ∧ D.eval w start ab.1 ab.2 = y

/-- More witnesses allow more dot products, to the bits. -/
theorem family_mono {allowed allowed' : Witness n → Prop} (h : ∀ w, allowed w → allowed' w)
    (D : Dot β γ) (start : Option β) :
    Refines Eq Level.bits (family allowed D start) (family allowed' D start) :=
  fun _ _ e y ⟨w, hw, hadm, hy⟩ => ⟨y, ⟨w, h w hw, hadm, e ▸ hy⟩, rfl⟩

/-- Where no product may be fused, the dot products that follow an order are its fold of the
rounded products. -/
theorem family_rounded (D : Dot β γ) (o : Tensor.ReduceOrder) (a b : Fin n → β) (y : β) :
    family (fun w => w.Follows o ∧ w.Rounded) D none (a, b) y ↔
      D.down (o.fold n D.add D.zero fun i => D.mul (a i) (b i)) = y := by
  constructor
  · rintro ⟨w, ⟨hf, hr⟩, hw, rfl⟩
    rw [Witness.eq_ofOrder hf hr hw, eval_ofOrder]
  · rintro rfl
    exact ⟨_, ⟨Witness.follows_ofOrder o n, Witness.rounded_ofOrder o n⟩,
      Witness.admissible_ofOrder o n, eval_ofOrder D o n a b⟩


/-! ### The error of a dot product along any witness -/

/-- A sum over leaves of a reading that is zero at the zero and `c i` at both leaves of term `i`
counts the start leaves and reads each term leaf once. -/
private theorem sum_map_leaves (l : List (Leaf n)) (f : Leaf n → ℝ) (c : Fin n → ℝ)
    (hzero : f .zero = 0) (hterm : ∀ i, f (.value i) = c i ∧ f (.pair i) = c i) :
    (l.map f).sum = l.count .start * f .start + ((l.filterMap Leaf.term?).map c).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    cases x with
    | zero => simp [ih, hzero, List.filterMap_cons, Leaf.term?]
    | start => simp [ih, List.filterMap_cons, Leaf.term?]; ring
    | value i => simp [ih, Leaf.term?, (hterm i).1]; ring
    | pair i => simp [ih, Leaf.term?, (hterm i).2]; ring

/-- Readings `p` of leaves within `δ` of readings `ρ`: their sums are within the sum of `δ`, and the
sum of `|p|` is at most that of `|ρ|` plus it. -/
private theorem sum_map_leaves_le (l : List (Leaf n)) (p ρ δ : Leaf n → ℝ)
    (h : ∀ x ∈ l, |p x - ρ x| ≤ δ x) :
    |(l.map p).sum - (l.map ρ).sum| ≤ (l.map δ).sum ∧
      (l.map fun x => |p x|).sum ≤ (l.map fun x => |ρ x|).sum + (l.map δ).sum ∧
        |(l.map p).sum| ≤ (l.map fun x => |p x|).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    obtain ⟨h₁, h₂, h₃⟩ := ih fun y hy => h y (List.mem_cons_of_mem x hy)
    have hx := h x List.mem_cons_self
    have hpx := abs_sub_abs_le_abs_sub (p x) (ρ x)
    simp only [List.map_cons, List.sum_cons]
    refine ⟨?_, by linarith, (abs_add_le _ _).trans (by linarith)⟩
    calc |p x + (l.map p).sum - (ρ x + (l.map ρ).sum)|
        = |(p x - ρ x) + ((l.map p).sum - (l.map ρ).sum)| := by ring_nf
      _ ≤ |p x - ρ x| + |(l.map p).sum - (l.map ρ).sum| := abs_add_le _ _
      _ ≤ δ x + (l.map δ).sum := add_le_add hx h₁

/-- The sum over leaves of `uMul · |ρ| + ηMul` at the value leaves: `uMul` times at most the sum of
`|ρ|`, plus the count of value leaves times `ηMul`. -/
private theorem sum_map_values (l : List (Leaf n)) (ρ : Leaf n → ℝ) {uMul ηMul : ℝ}
    (huMul : 0 ≤ uMul) :
    (l.map fun x => if x.isValue then uMul * |ρ x| + ηMul else 0).sum ≤
      uMul * (l.map fun x => |ρ x|).sum + l.countP Leaf.isValue * ηMul := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have hρ := mul_nonneg huMul (abs_nonneg (ρ x))
    cases hx : x.isValue <;> simp [hx] <;> nlinarith

/-- **The error of a dot product along any witness, in any carrier of partial sums.** Along an
admissible witness, a dot product of `a` and `b` by `D`, from `start` when there is one, whose
result satisfies `ok` is within
`((1 + u) (1 + uMul) (1 + v)^d - 1) · (|s| + Σ |aᵢ bᵢ|) + k (1 + u) (1 + v)^d · ηMul`
`+ m (1 + u) (1 + v)^d · ε + η` of `s + Σ aᵢ bᵢ`, `s` the start value or `0` without one, `d` the
depth of the witness, `m` its count of nodes and `k` its count of value leaves. The products formed
at the value leaves have the error `uMul · |aᵢ bᵢ| + ηMul`, and the fused multiply-adds of the
pairs at the pair leaves and the additions of partial sums have the local errors
`v · (|aᵢ bᵢ| + |z|) + ε` and `v · (|x| + |y|) + ε`, each asked only where it is used and only where
its result satisfies `ok'`, which then holds at the partial sum it takes. The start value converts
exactly, and the result converts back with the error `u · |x| + η`. No sign of `η` or `ηMul` is
assumed. -/
theorem abs_eval_sub_le (D : Dot β γ) {w : Witness n} {start : Option β}
    (hw : w.Admissible start.isSome) (a b : Fin n → β) (r : β → ℝ) (r' : γ → ℝ)
    (ok : β → Prop) (ok' : γ → Prop) {u η uMul ηMul v ε : ℝ}
    (hu : 0 ≤ u) (huMul : 0 ≤ uMul) (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hmul : ∀ i, Leaf.value i ∈ w.leaves → ok' (D.mul (a i) (b i)) →
      |r' (D.mul (a i) (b i)) - r (a i) * r (b i)| ≤ uMul * |r (a i) * r (b i)| + ηMul)
    (hfma : ∀ i, Leaf.pair i ∈ w.leaves → ∀ z, ok' (D.fma (a i) (b i) z) → ok' z ∧
      |r' (D.fma (a i) (b i) z) - (r (a i) * r (b i) + r' z)| ≤
        v * (|r (a i) * r (b i)| + |r' z|) + ε)
    (hadd : ∀ x y, ok' (D.add x y) → ok' x ∧ ok' y ∧
      |r' (D.add x y) - (r' x + r' y)| ≤ v * (|r' x| + |r' y|) + ε)
    (hup : ∀ s, start = some s → ok' (D.up s) → r' (D.up s) = r s)
    (hdown : ∀ x, ok (D.down x) → ok' x ∧ |r (D.down x) - r' x| ≤ u * |r' x| + η)
    (hzero : r' D.zero = 0) (hresult : ok (D.eval w start a b)) :
    |r (D.eval w start a b) - ((start.map r).getD 0 + ∑ i, r (a i) * r (b i))| ≤
      ((1 + u) * (1 + uMul) * (1 + v) ^ w.depth - 1) *
          ((start.map fun s => |r s|).getD 0 + ∑ i, |r (a i) * r (b i)|) +
        w.valueCount * (1 + u) * (1 + v) ^ w.depth * ηMul +
          w.nodeCount * (1 + u) * (1 + v) ^ w.depth * ε + η := by
  set S := fusedStep D.fma D.add D.zero
  set ℓ := D.leaf start a b
  -- The witness's result is a partial sum `G`, and the dot product is `G` converted back.
  have hleft : ∀ t : Witness n, t.isPair = false → ∃ g, t.eval S ℓ = .inl g := by
    intro t ht
    cases t with
    | leaf l => cases l <;> first | exact ⟨_, rfl⟩ | cases ht
    | node x y => exact fusedStep_eq_inl _ _ _ _ _
  obtain ⟨G, hG⟩ := hleft w hw.root
  have hR : D.eval w start a b = D.down G := by
    show D.down ((w.eval S ℓ).elim id fun p => D.fma p.1 p.2 D.zero) = D.down G
    rw [hG]
    rfl
  rw [hR] at hresult ⊢
  obtain ⟨hokG, hdownG⟩ := hdown G hresult
  -- No node takes two pairs, and the pairs of the leaves are terms.
  have hshape : ∀ t : Witness n, t.noPairPair = true →
      t.AllNodes S ℓ fun x y => x.isLeft ∨ y.isLeft := by
    intro t ht
    induction t with
    | leaf _ => trivial
    | node x y hx hy =>
      simp only [Witness.noPairPair, Bool.and_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff]
        at ht
      obtain ⟨⟨hxy, hx'⟩, hy'⟩ := ht
      refine ⟨hx hx', hy hy', ?_⟩
      rcases hxy with h | h
      · obtain ⟨g, e⟩ := hleft x h
        exact .inl (by rw [e]; rfl)
      · obtain ⟨g, e⟩ := hleft y h
        exact .inr (by rw [e]; rfl)
  have hfma' : ∀ x y, Sum.inr (x, y) ∈ w.leaves.map ℓ → ∀ z, ok' (D.fma x y z) → ok' z ∧
      |r' (D.fma x y z) - (r x * r y + r' z)| ≤ v * (|r x * r y| + |r' z|) + ε := by
    intro x y hxy
    obtain ⟨l, hl, e⟩ := List.mem_map.1 hxy
    cases l with
    | pair i =>
      cases e
      exact hfma i hl
    | _ => cases e
  -- The local errors at the nodes, and `ok'` at the partial sums the leaves read.
  have hnodes := allNodes_fused ℓ r r' ok' (w.leaves.map ℓ) hfma' hadd w
    (fun c hc => List.mem_map_of_mem hc) (hshape w hw.pairs) (by rw [hG]; exact hokG)
  have hleaves := forall_leaves_of_allNodes
    (TorchLean.ReductionTree.allNodes_imp₂ (fun _ _ h _ => ⟨h.1, h.2.1⟩) hnodes hnodes)
    (by rw [hG]; exact hokG)
  have htree := (w.abs_eval_sub_exact_le_mixedBudget S ℓ (reading r r') v ε hv
    (TorchLean.ReductionTree.allNodes_imp₂ (fun _ _ h _ => h.2.2) hnodes hnodes)).trans
    (TorchLean.ReductionTree.mixedBudget_le_depth _ hv hε w)
  rw [hG] at htree
  -- The leaves read the exact terms, but for the rounding of the products at the value leaves.
  let e : Fin n → ℝ := fun i => r (a i) * r (b i)
  let ρ : Leaf n → ℝ
    | .zero => 0
    | .start => (start.map r).getD 0
    | .value i => e i
    | .pair i => e i
  let δ : Leaf n → ℝ := fun x => if x.isValue then uMul * |ρ x| + ηMul else 0
  have hclose : ∀ x ∈ w.leaves, |reading r r' (ℓ x) - ρ x| ≤ δ x := by
    intro x hx
    have hokx := hleaves x hx
    cases x with
    | zero => simp [ℓ, leaf, reading, ρ, δ, hzero, Leaf.isValue]
    | start =>
      cases hs : start with
      | none => simp [ℓ, leaf, reading, ρ, δ, hzero, hs, Leaf.isValue]
      | some s =>
        simp only [ℓ, leaf, hs, Option.map_some, Option.getD_some, Sum.elim_inl] at hokx
        simp [ℓ, leaf, reading, ρ, δ, hs, hup s hs hokx, Leaf.isValue]
    | value i =>
      simpa [ℓ, leaf, reading, ρ, δ, Leaf.isValue, e] using hmul i hx hokx
    | pair i => simp [ℓ, leaf, reading, ρ, δ, Leaf.isValue, e]
  obtain ⟨hP, hSp, hPabs⟩ := sum_map_leaves_le w.leaves _ ρ δ hclose
  have hΔ := sum_map_values w.leaves ρ (ηMul := ηMul) huMul
  -- The exact sum and the sum of absolute values of the leaves, by admissibility.
  have hstart : ((w.leaves.count .start : ℕ) : ℝ) * (start.map r).getD 0 = (start.map r).getD 0 ∧
      ((w.leaves.count .start : ℕ) : ℝ) * |(start.map r).getD 0| =
        (start.map fun s => |r s|).getD 0 := by
    rw [hw.starts]
    cases start <;> simp
  have hterms : ∀ c : Fin n → ℝ, ((w.leaves.filterMap Leaf.term?).map c).sum = ∑ i, c i :=
    fun c => by rw [(hw.terms.map c).sum_eq, Fin.sum_univ_def]
  have hE : (w.leaves.map ρ).sum = (start.map r).getD 0 + ∑ i, e i := by
    rw [sum_map_leaves w.leaves ρ e rfl fun _ => ⟨rfl, rfl⟩, hterms, hstart.1]
  have hA : (w.leaves.map fun x => |ρ x|).sum =
      (start.map fun s => |r s|).getD 0 + ∑ i, |e i| := by
    rw [sum_map_leaves w.leaves (fun x => |ρ x|) (fun i => |e i|) (by simp [ρ])
      (fun _ => ⟨rfl, rfl⟩), hterms, hstart.2]
  rw [ReductionTree.sumAbs, ReductionTree.eval_add_eq_sum, ReductionTree.eval_add_eq_sum] at htree
  simp only [Function.comp_def] at htree
  rw [hE] at hP
  rw [hA] at hSp hΔ
  rw [show reading r r' (Sum.inl G) = r' G from rfl] at htree
  -- The three stages: the products, the sum along the witness, the conversion back.
  set A := (start.map fun s => |r s|).getD 0 + ∑ i, |e i|
  set E := (start.map r).getD 0 + ∑ i, e i
  set P := (w.leaves.map fun x => reading r r' (ℓ x)).sum
  set Sp := (w.leaves.map fun x => |reading r r' (ℓ x)|).sum
  set Δ := (w.leaves.map δ).sum
  set g := (1 + v) ^ w.depth
  set H := (w.nodeCount : ℝ) * g * ε
  have hg : 1 ≤ g := one_le_pow₀ (le_add_of_nonneg_right hv)
  have hA0 : 0 ≤ A :=
    add_nonneg (by cases start <;> simp) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  have hk : Δ ≤ uMul * A + w.valueCount * ηMul := hΔ
  have hGP : |r' G - P| ≤ (g - 1) * Sp + H := htree
  have hGabs : |r' G| ≤ g * Sp + H := by
    have := abs_sub_abs_le_abs_sub (r' G) P
    nlinarith
  have hRE : |r (D.down G) - E| ≤ u * |r' G| + η + ((g - 1) * Sp + H) + Δ := by
    calc |r (D.down G) - E|
        = |(r (D.down G) - r' G) + (r' G - P) + (P - E)| := by ring_nf
      _ ≤ |r (D.down G) - r' G| + |r' G - P| + |P - E| := abs_add_three _ _ _
      _ ≤ u * |r' G| + η + ((g - 1) * Sp + H) + Δ := by gcongr
  have hc : 0 ≤ u * g + (g - 1) := by nlinarith
  have hSpA : (u * g + (g - 1)) * Sp ≤ (u * g + (g - 1)) * (A + Δ) :=
    mul_le_mul_of_nonneg_left hSp hc
  have hΔk : (1 + u) * g * Δ ≤ (1 + u) * g * (uMul * A + w.valueCount * ηMul) :=
    mul_le_mul_of_nonneg_left hk (by nlinarith)
  have hgoal : u * |r' G| + η + ((g - 1) * Sp + H) + Δ ≤
      ((1 + u) * (1 + uMul) * g - 1) * A + w.valueCount * (1 + u) * g * ηMul +
        w.nodeCount * (1 + u) * g * ε + η := by
    have := mul_le_mul_of_nonneg_left hGabs hu
    nlinarith
  exact hRE.trans hgoal

end Dot

end TorchLean.FusedDot
