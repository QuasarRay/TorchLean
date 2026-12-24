/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Algebra
public import TorchLean.Tensor.Layers.Conv

/-!
# Convolution index sums

The executable convolution loops index tensors with unbounded `List Nat` lists and fold over index
boxes with `Conv.foldlIndices`. Here a total lookup `Tensor.getAtOrZero` is a sum of indicators over
the bounded coordinates, and an additive index fold is a finite sum over them, the forms in which
`TorchLean.Verify.CROWN.Op.Backward` pairs the transposed convolution of the backward sweep with the
input and `TorchLean.Verify.CROWN.Conv.Affine` derives the matrix of the convolution.

On each axis, output index `o`, kernel index `k`, stride `s`, dilation `d` and padding `p` of a
convolution meet input index `i` when `o * s + k * d = i + p`. `Conv.dilatedInputIndex?` solves it
for `i`. With every dilation positive, the relation is injective in the kernel index
(`Conv.eq_of_dilatedInputIndex?_eq_some`).
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open scoped BigOperators

/--
A total lookup `Tensor.getAtOrZero x indices` is the sum over all coordinates `i` of `x i` when
`indices` is the index list of `i` and zero otherwise.

One formula covers valid indices, padding and malformed or out-of-range lists: an invalid list
matches no coordinate, and the sum is zero.
-/
theorem Tensor.getAtOrZero_eq_sum_indicator {α : Type} [Storage α] [AddCommMonoid α]
    (dims : List Nat) (x : Tensor α dims) (indices : List Nat) :
    getAtOrZero x indices =
      ∑ i : Shape.Coord dims, if indices = Shape.Coord.toList dims i then x i else 0 := by
  induction dims generalizing indices with
  | nil =>
      rw [← Tensor.scalar_item x]
      cases indices <;> simp [Shape.Coord.toList, Tensor.item]
  | cons n ns ih =>
      rw [← Tensor.stackLeading_unstack x]
      rw [Fintype.sum_prod_type]
      cases indices with
      | nil =>
          simp [Shape.Coord.toList]
      | cons j js =>
          by_cases hj : j < n
          · simp only [getAtOrZero_stackLeading_cons, hj, ↓reduceDIte, Tensor.unstack_stackLeading]
            rw [ih (x.unstack ⟨j, hj⟩) js]
            symm
            rw [Finset.sum_eq_single ⟨j, hj⟩]
            · simp [Shape.Coord.toList]
            · intro head _ hne
              have hjne : j ≠ head.val := by
                intro hval
                apply hne
                apply Fin.ext
                simpa using hval.symm
              simp [Shape.Coord.toList, hjne]
            · simp
          · simp only [getAtOrZero_stackLeading_cons, hj, ↓reduceDIte]
            symm
            apply Finset.sum_eq_zero
            intro head _
            have hjne : j ≠ head.val := by
              intro hval
              apply hj
              simp [hval, head.isLt]
            simp [Shape.Coord.toList, hjne]

/-- The executable nested index fold, accumulating `f` by addition, is `init` plus the finite sum
of `f` over the bounded coordinates. -/
theorem Conv.foldlIndices_add {α : Type} [AddCommMonoid α] (dims : List Nat)
    (init : α) (f : List Nat → α) :
    foldlIndices dims init (fun acc i => acc + f i) =
      init + ∑ i : Shape.Coord dims, f (Shape.Coord.toList dims i) := by
  induction dims generalizing init f with
  | nil =>
      change init + f [] = init + ∑ _i : PUnit, f []
      rw [Fintype.sum_unique]
  | cons n ns ih =>
      simp only [foldlIndices]
      simp_rw [ih]
      rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
      simp [Shape.Coord.toList, Fintype.sum_prod_type]

/-! ## The index relation of the convolution loop -/

/-- Positive dilation makes the spatial input-index relation injective in the kernel index. -/
theorem Conv.eq_of_dilatedInputIndex?_eq_some
    {outIdx left right stride dilation padding inputIdx : List Nat}
    (hdil : ∀ d ∈ dilation, 0 < d)
    (hl : dilatedInputIndex? outIdx left stride dilation padding = some inputIdx)
    (hr : dilatedInputIndex? outIdx right stride dilation padding = some inputIdx) :
    left = right := by
  induction outIdx generalizing left right stride dilation padding inputIdx with
  | nil =>
      cases left <;> cases right <;> cases stride <;> cases dilation <;> cases padding <;>
        simp_all [dilatedInputIndex?]
  | cons o os ih =>
      cases left with
      | nil => simp [dilatedInputIndex?] at hl
      | cons l ls =>
          cases right with
          | nil => simp [dilatedInputIndex?] at hr
          | cons r rs =>
              cases stride with
              | nil => simp [dilatedInputIndex?] at hl
              | cons s ss =>
                  cases dilation with
                  | nil => simp [dilatedInputIndex?] at hl
                  | cons d ds =>
                      cases padding with
                      | nil => simp [dilatedInputIndex?] at hl
                      | cons p ps =>
                          simp only [dilatedInputIndex?] at hl hr
                          split at hl
                          · contradiction
                          · rename_i hleft
                            split at hr
                            · contradiction
                            · rename_i hright
                              cases hlt : dilatedInputIndex? os ls ss ds ps with
                              | none => simp [hlt] at hl
                              | some il =>
                                  cases hrt : dilatedInputIndex? os rs ss ds ps with
                                  | none => simp [hrt] at hr
                                  | some ir =>
                                      simp only [hlt, Option.some.injEq] at hl
                                      simp only [hrt, Option.some.injEq] at hr
                                      have hc := List.cons.inj (hl.trans hr.symm)
                                      have hd : 0 < d := hdil d (by simp)
                                      have hp : l * d = r * d := by omega
                                      have hhead := Nat.eq_of_mul_eq_mul_right hd hp
                                      have htail := ih (fun d hm => hdil d (by simp [hm])) hlt
                                        (hc.2 ▸ hrt)
                                      exact congrArg₂ List.cons hhead htail

end TorchLean
