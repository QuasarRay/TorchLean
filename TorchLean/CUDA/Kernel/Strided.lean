/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Expr
public import TorchLean.Tensor.Stride

/-!
# Strided reads as kernel expressions

A broadcast, a permutation and a slice read their input at a weighted index of the output's flat
index (`Shape.weightedIndex`). `weightedExpr` is that index as an expression of the kernel language,
and `eval_weightedExpr` says it computes it. `mergeStrides` joins the axes that are read as one, so
that shapes that differ only in how they split those axes have one expression.
-/

@[expose] public section

namespace TorchLean.Kernel

variable {α : Type}

/-- The weighted index of the newest index variable (`Shape.weightedIndex`): for each pair
`(size, weight)`, the quotient by `size` times `weight`, and the rest from the remainder by `size`,
bound once. -/
def weightedExpr {Γ : List Ty} : List (Nat × Nat) → Expr α (.index :: Γ) .index
  | [] => .index 0
  | (size, weight) :: rest => .indexBinary .add
      (.indexBinary .mul (.indexBinary .div (.var .zero) (.index size.toUInt64))
        (.index weight.toUInt64))
      (.letIn (.indexBinary .mod (.var .zero) (.index size.toUInt64)) (weightedExpr rest))

/-- Whether every size and weight of `pairs` is an index of the expression language. -/
def addressable (pairs : List (Nat × Nat)) : Bool :=
  pairs.all fun p => decide (p.1 < 2 ^ 64) && decide (p.2 < 2 ^ 64)

/-- **The weighted index, computed.** Where the sizes and weights are indices, the newest variable
holds `n` and the weighted index of `n` is below `2 ^ 64`, the expression computes it: no
intermediate value wraps, since each is at most the weighted index or `n`. -/
theorem eval_weightedExpr (A : Arithmetic α) (read : Reader α) :
    ∀ (pairs : List (Nat × Nat)) {Γ : List Ty} (env : Env α (.index :: Γ)) (n : Nat),
      env.get .zero = n.toUInt64 → n < 2 ^ 64 → addressable pairs = true →
      Shape.weightedIndex pairs n < 2 ^ 64 →
      (weightedExpr pairs).eval A read env = .ok (Shape.weightedIndex pairs n).toUInt64
  | [], _, _, _, _, _, _, _ => rfl
  | (size, weight) :: rest, Γ, env, n, hget, hn, hpairs, htotal => by
    simp only [addressable, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hpairs
    obtain ⟨⟨hsize, hweight⟩, hrest⟩ := hpairs
    simp only [Shape.weightedIndex] at htotal ⊢
    have hq : n / size * weight < 2 ^ 64 := by omega
    have hr : n % size < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.mod_le n size) hn
    have hR : Shape.weightedIndex rest (n % size) < 2 ^ 64 := by omega
    have hdiv : (n.toUInt64 / size.toUInt64).toNat = n / size := by
      rw [UInt64.toNat_div, Nat.toNat_toUInt64_of_lt hn, Nat.toNat_toUInt64_of_lt hsize]
    have hmod : n.toUInt64 % size.toUInt64 = (n % size).toUInt64 := by
      apply UInt64.toNat_inj.mp
      rw [UInt64.toNat_mod, Nat.toNat_toUInt64_of_lt hn, Nat.toNat_toUInt64_of_lt hsize,
        Nat.toNat_toUInt64_of_lt hr]
    have ih := eval_weightedExpr A read rest (env.push (t := .index) (n % size).toUInt64)
      (n % size) rfl hr hrest hR
    simp only [weightedExpr, Expr.eval, hget, bind, Except.bind, pure, Except.pure,
      IndexOp.eval, hmod, ih]
    congr 1
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_add, UInt64.toNat_mul, hdiv, Nat.toNat_toUInt64_of_lt hweight,
      Nat.toNat_toUInt64_of_lt hR, Nat.toNat_toUInt64_of_lt htotal, Nat.mod_eq_of_lt hq,
      Nat.mod_eq_of_lt (by omega)]

/-- The weighted index expression returns an index on every environment: its operations are index
operations, which wrap and never fail. -/
theorem weightedExpr_eval_ok (A : Arithmetic α) (read : Reader α) :
    ∀ (pairs : List (Nat × Nat)) {Γ : List Ty} (env : Env α (.index :: Γ)),
      ∃ v, (weightedExpr pairs).eval A read env = .ok v
  | [], _, _ => ⟨0, rfl⟩
  | (size, weight) :: rest, _, env => by
    obtain ⟨v, hv⟩ := weightedExpr_eval_ok A read rest
      (env.push (t := .index) (env.get .zero % size.toUInt64))
    exact ⟨env.get .zero / size.toUInt64 * weight.toUInt64 + v, by
      simp only [weightedExpr, Expr.eval, IndexOp.eval, bind, Except.bind, pure, Except.pure, hv]⟩

/-- The pairs `p :: rest` of a weighted index with `p` joined to the first pair of `rest` where the
two read as one axis: a pair of extent one, or of an axis whose steps continue `p`'s, is dropped,
and so is a last axis of weight zero. -/
def mergeStride (p : Nat × Nat) : List (Nat × Nat) → List (Nat × Nat)
  | [] => if p.2 = 0 then [] else [p]
  | q :: rest =>
    if p.1 = q.1 then p :: rest
    else if q.1 ∣ p.1 ∧ p.2 = p.1 / q.1 * q.2 then q :: rest
    else p :: q :: rest

/-- The pairs of a weighted index with the axes that read as one joined (`mergeStride`). -/
def mergeStrides (pairs : List (Nat × Nat)) : List (Nat × Nat) := pairs.foldr mergeStride []

/-- Joining a pair to the next leaves the weighted index as it is. -/
theorem weightedIndex_mergeStride (p : Nat × Nat) (rest : List (Nat × Nat)) (i : Nat) :
    Shape.weightedIndex (mergeStride p rest) i = Shape.weightedIndex (p :: rest) i := by
  obtain ⟨m, v⟩ := p
  match rest with
  | [] =>
    simp only [mergeStride]
    split
    · next h => simp [Shape.weightedIndex, h]
    · rfl
  | (n, w) :: rest =>
    simp only [mergeStride]
    split
    · next h =>
      subst h
      have hz : i % m / m = 0 := by
        rcases Nat.eq_zero_or_pos m with h | h
        · simp [h]
        · exact Nat.div_eq_of_lt (Nat.mod_lt _ h)
      simp [Shape.weightedIndex, hz]
    · split
      · next h =>
        obtain ⟨⟨k, rfl⟩, hv⟩ := h
        rcases Nat.eq_zero_or_pos n with hn | hn
        · simp_all
        rw [Nat.mul_div_cancel_left k hn] at hv
        subst hv
        have hq : i / n = i / (n * k) * k + i % (n * k) / n := by
          rw [Nat.mod_mul_right_div_self, ← Nat.div_div_eq_div_mul]
          exact (Nat.div_add_mod' (i / n) k).symm
        simp only [Shape.weightedIndex, Nat.mod_mul_right_mod, hq]
        rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
      · rfl

/-- Joining the axes that read as one leaves the weighted index as it is. -/
theorem weightedIndex_mergeStrides : ∀ (pairs : List (Nat × Nat)) (i : Nat),
    Shape.weightedIndex (mergeStrides pairs) i = Shape.weightedIndex pairs i
  | [], _ => rfl
  | p :: rest, i => by
    rw [mergeStrides, List.foldr_cons, weightedIndex_mergeStride]
    simp only [Shape.weightedIndex]
    rw [← mergeStrides, weightedIndex_mergeStrides rest]

end TorchLean.Kernel
