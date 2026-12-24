/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.Activation
public import TorchLean.Verify.CROWN.BoundOps.Interval
public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sigmoid

/-!
# Lines above and below an S-shaped activation

The sigmoid and the tanh are convex to the left of `0` and concave to its right (`SShaped`). A line
with the slope of such a function at any `d ≥ 0` is above it from any `l ≤ 0` on, when its offset is
the larger of the two that make it meet the function at `l` and at `d` (`SShaped.le_line`), and the
mirror image holds below (`SShaped.line_le`). So a search for a tangent point, as linear bound
propagation runs, may return any point on the right side of `0`: the lines stay bounds.
-/

@[expose] public section

namespace TorchLean.CROWN

/-- A function is S-shaped: differentiable, convex to the left of `0` and concave to its right. -/
structure SShaped (f : ℝ → ℝ) : Prop where
  /-- The function is differentiable. -/
  diff : Differentiable ℝ f
  /-- Its slope grows to the left of `0`. -/
  left : MonotoneOn (deriv f) (Set.Iic 0)
  /-- Its slope falls to the right of `0`. -/
  right : AntitoneOn (deriv f) (Set.Ici 0)

namespace SShaped

variable {f : ℝ → ℝ} (h : SShaped f)
include h

/-- It is convex to the left of `0`. -/
theorem convex : ConvexOn ℝ (Set.Iic 0) f :=
  MonotoneOn.convexOn_of_deriv (convex_Iic 0) h.diff.continuous.continuousOn
    h.diff.differentiableOn (h.left.mono interior_subset)

/-- It is concave to the right of `0`. -/
theorem concave : ConcaveOn ℝ (Set.Ici 0) f :=
  AntitoneOn.concaveOn_of_deriv (convex_Ici 0) h.diff.continuous.continuousOn
    h.diff.differentiableOn (h.right.mono interior_subset)

/-- The function turned by half a turn around the origin is S-shaped. -/
theorem turned : SShaped fun x => -f (-x) := by
  have e : deriv (fun x => -f (-x)) = fun x => deriv f (-x) := funext fun x => by
    rw [deriv.fun_neg, deriv_comp_neg, neg_neg]
  refine ⟨(h.diff.comp differentiable_neg).neg, ?_, ?_⟩ <;> rw [e] <;> intro a ha b hb hab
  · exact h.right (by simpa using hb) (by simpa using ha) (neg_le_neg hab)
  · exact h.left (by simpa using hb) (by simpa using ha) (neg_le_neg hab)

/-- **The upper line at any tangent point `d ≥ 0`**: with the slope of `f` at `d` and the larger of
the offsets at `l` and `d`, it is above `f` from `l ≤ 0` on. -/
theorem le_line {l d y : ℝ} (hl : l ≤ 0) (hd : 0 ≤ d) (hy : l ≤ y) :
    f y ≤ deriv f d * y + max (f l - deriv f d * l) (f d - deriv f d * d) := by
  set s := deriv f d
  have tangent {z : ℝ} (hz : 0 ≤ z) : f z ≤ f d + s * (z - d) := by
    rcases lt_trichotomy z d with h' | rfl | h'
    · have := h.concave.le_slope_of_hasDerivAt hz hd h' (h.diff d).hasDerivAt
      rw [slope_def_field, le_div_iff₀ (by linarith)] at this
      linarith
    · simp
    · have := h.concave.slope_le_of_hasDerivAt hd hz h' (h.diff d).hasDerivAt
      rw [slope_def_field, div_le_iff₀ (by linarith)] at this
      linarith
  rcases le_total 0 y with h' | h'
  · linarith [tangent h', le_max_right (f l - s * l) (f d - s * d)]
  · have hg : ConvexOn ℝ (Set.Icc l 0) fun y => f y - s * y := by
      refine ⟨convex_Icc l 0, fun x hx z hz p q hp hq hpq => ?_⟩
      have := h.convex.2 hx.2 hz.2 hp hq hpq
      simp only [smul_eq_mul] at this ⊢
      linarith
    have := hg.le_max_of_mem_Icc ⟨le_rfl, hl⟩ ⟨hl, le_rfl⟩ ⟨hy, h'⟩
    have := max_le_max (le_refl (f l - s * l))
      (show f 0 - s * 0 ≤ f d - s * d by linarith [tangent le_rfl])
    linarith

/-- **The lower line at any tangent point `d ≤ 0`**, with the smaller of the offsets at `u ≥ 0` and
`d`: the upper line of the turned function. -/
theorem line_le {u d y : ℝ} (hu : 0 ≤ u) (hd : d ≤ 0) (hy : y ≤ u) :
    deriv f d * y + min (f u - deriv f d * u) (f d - deriv f d * d) ≤ f y := by
  have := h.turned.le_line (neg_nonpos.2 hu) (neg_nonneg.2 hd) (neg_le_neg hy)
  rw [deriv.fun_neg, deriv_comp_neg] at this
  simp only [neg_neg] at this
  have e : max (-f u - deriv f d * -u) (-f d - deriv f d * -d) =
      -min (f u - deriv f d * u) (f d - deriv f d * d) := by
    rw [← max_neg_neg]; congr 1 <;> ring
  rw [e] at this
  linarith

end SShaped

/-- The sigmoid is S-shaped. -/
theorem sigmoid_shape : SShaped Real.sigmoid := by
  have half {x : ℝ} : Real.sigmoid 0 = 1 / 2 := by rw [Real.sigmoid_zero]; norm_num
  refine ⟨differentiable_sigmoid, ?_, ?_⟩ <;> intro a ha b hb hab <;>
    simp only [Real.deriv_sigmoid] <;> have := Real.sigmoid_le hab
  · have := half (x := 0) ▸ Real.sigmoid_le (show b ≤ 0 from hb)
    nlinarith
  · have := half (x := 0) ▸ Real.sigmoid_le (show 0 ≤ a from ha)
    nlinarith

/-- The tanh is S-shaped. -/
theorem tanh_shape : SShaped Real.tanh := by
  have slope (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
    have h := Activation.hasDerivAt_tanh x
    rwa [Numeric.tanhDeriv_eq, ← sq] at h
  have e : deriv Real.tanh = fun x => 1 - Real.tanh x ^ 2 := funext fun x => (slope x).deriv
  have mono := CROWN.tanh_monotone
  refine ⟨fun x => (slope x).differentiableAt, ?_, ?_⟩ <;> rw [e] <;>
    intro a ha b hb hab <;> have h₁ := mono hab
  · have h₂ := mono (show b ≤ 0 from hb)
    rw [Real.tanh_zero] at h₂
    show 1 - _ ≤ 1 - _
    nlinarith
  · have h₂ := mono (show 0 ≤ a from ha)
    rw [Real.tanh_zero] at h₂
    show 1 - _ ≤ 1 - _
    nlinarith

end TorchLean.CROWN
