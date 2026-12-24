/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.Pullback
public import TorchLean.NN.FDeriv.Reindex
public import TorchLean.NN.FDeriv.TensorCoordinates
public import Mathlib.Analysis.Calculus.Deriv.Abs

/-!
# Selection by an extremum

Pools, scatters and reductions by a maximum or a minimum, `cummax`, `cummin`, `sort`, `topk`,
`maximum` and `minimum` read their input at coordinates that comparisons of its entries select.
Over the reals they share one analysis, which this module proves once.

* Strict comparisons persist (`eventually_forall_lt_of_lt`): near a point, finitely many keys
  continuous there keep every strict comparison they have at the point. Every operator of the list
  uses it.
* A strict extremum is kept (`eq_of_forall_le_of_forall_lt`): a choice of a largest candidate is the
  candidate that is strictly largest at `x`, at every point that keeps the strict comparisons of
  `x`. The extremum is the parameter of the statement: the keys take values in any linear order,
  the reals for a maximum and their order dual `ℝᵒᵈ` for a minimum, so a statement about a minimum
  is the one about a maximum read through `OrderDual.toDual` (`Tensor.hasPullbackAt_running` for
  `cummax` and `cummin`).
* Reads along a locally constant selection (`Tensor.hasPullbackAt_of_select`): a map that reads
  its input along a selection of coordinates has, where the selection is locally constant, the read
  along the selection at the point as derivative and the sum over its fibers as pullback. This is
  the derivative of `sort`, `topk`, `cummax` and `cummin`; pools, reductions and scatters agree near
  such a point with their own linear maps (`poolDerivCLM`, `reduceMaxDerivCLM`, `scatterCLM`).
* Ties have no derivative (`not_differentiableAt_of_line_abs`, `not_differentiableAt_of_line_max`):
  where two candidates tie for the extremum, moving them apart along a line makes the value
  `a + b t + c |t|` with `c ≠ 0`, which has no derivative at `t = 0`. This makes the conditions of
  the derivative certificates of pools, reductions and scatters exact.
* Negation exchanges the maximum and the minimum (`differentiableAt_neg_comp_neg_iff`,
  `hasFDerivAt_neg_comp_neg`): over the reals a minimum is the negated maximum of the negated
  input, so the derivative and the points of differentiability of a minimum are those of the
  maximum at the negated input.
-/

@[expose] public section

open scoped RealInnerProductSpace
open Filter Topology

namespace TorchLean

/-! ## Strict comparisons -/

/-- Near `x`, finitely many keys continuous at `x` keep every strict comparison they have at
`x`. -/
theorem eventually_forall_lt_of_lt {E ι β : Type*} [TopologicalSpace E] [Finite ι] [LinearOrder β]
    [TopologicalSpace β] [OrderClosedTopology β] {key : ι → E → β} {x : E}
    (hkey : ∀ i, ContinuousAt (key i) x) :
    ∀ᶠ y in 𝓝 x, ∀ i j, key i x < key j x → key i y < key j y := by
  refine Filter.eventually_all.mpr fun i => Filter.eventually_all.mpr fun j => ?_
  by_cases hij : key i x < key j x
  · exact ((hkey i).eventually_lt (hkey j) hij).mono fun _ hy _ => hy
  · exact Filter.Eventually.of_forall fun _ h => absurd h hij

/-- A candidate `a` with the largest key `u` among the candidates is the candidate `b` that has the
strictly largest key `v`, when `u` keeps the strict comparisons of `v`. For a smallest candidate
take the keys in the order dual. -/
theorem eq_of_forall_le_of_forall_lt {ι β : Type*} [LinearOrder β] {cand : ι → Prop}
    {u v : ι → β} {a b : ι} (ha : cand a) (hb : cand b) (hu : ∀ j, cand j → u j ≤ u a)
    (hv : ∀ j, cand j → j ≠ b → v j < v b) (hkeep : ∀ i j, v i < v j → u i < u j) : a = b := by
  by_contra hne
  exact absurd (hu b hb) (not_le.mpr (hkeep a b (hv a ha hne)))

/-! ## Reads along a selection -/

namespace HasPullbackAt

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] {f : E → F} {x : E}

/-- A map that agrees near `x` with a continuous linear map `L` has derivative `L` at `x`, and
every transpose `T` of `L` is its pullback there. -/
theorem of_eventuallyEq_clm (L : E →L[ℝ] F) (T : F → E) (hT : ∀ u δ, ⟪L u, δ⟫ = ⟪u, T δ⟫)
    (hf : f =ᶠ[𝓝 x] L) : HasPullbackAt f L T x :=
  ⟨L.hasFDerivAt.congr_of_eventuallyEq hf, hT⟩

end HasPullbackAt

namespace Tensor

variable {s t : Shape}

/-- A map of real tensors that agrees near `x` with the coordinate pullback `Tensor.pull σ` has
derivative `Tensor.pullCLM σ` at `x` and pullback `Tensor.sumFibers σ`. -/
theorem hasPullbackAt_of_eventuallyEq_pull {f : Tensor ℝ s → Tensor ℝ t}
    {x : Tensor ℝ s} (σ : t.Coord → s.Coord) (hf : f =ᶠ[𝓝 x] Tensor.pull σ) :
    HasPullbackAt f (Tensor.pullCLM σ) (Tensor.sumFibers σ) x :=
  HasPullbackAt.of_eventuallyEq_clm _ _ (Tensor.inner_pull_sumFibers σ) hf

/-- **Reads along a selection.** A map of real tensors that reads its input along a selection of
coordinates, `f y = Tensor.pull (σ y) y`, has at a point `x` where the selection is locally
constant the read along `σ x` as derivative and the sum over the fibers of `σ x` as pullback. -/
theorem hasPullbackAt_of_select {f : Tensor ℝ s → Tensor ℝ t} {x : Tensor ℝ s}
    (σ : Tensor ℝ s → t.Coord → s.Coord) (hf : ∀ y, f y = Tensor.pull (σ y) y)
    (hσ : ∀ᶠ y in 𝓝 x, σ y = σ x) :
    HasPullbackAt f (Tensor.pullCLM (σ x)) (Tensor.sumFibers (σ x)) x :=
  hasPullbackAt_of_eventuallyEq_pull (σ x) (hσ.mono fun y hy => by rw [hf y, hy])

/-- The inputs `y` such that `x a < x b` implies `y a < y b` for all coordinates `a` and `b` form a
neighbourhood of `x`. -/
theorem eventually_forall_lt_of_lt (x : Tensor ℝ s) :
    ∀ᶠ y in 𝓝 x, ∀ a b : s.Coord, x a < x b → y a < y b :=
  TorchLean.eventually_forall_lt_of_lt fun c => (coordinateCLM c).continuous.continuousAt

end Tensor

/-! ## Ties -/

/-- A real function that is `a + b * t + c * |t|` with `c ≠ 0` along the line `t ↦ x + t • e`,
at every `t ≠ 0`, has no derivative at `x`. -/
theorem not_differentiableAt_of_line_abs {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {f : E → ℝ} {x e : E} {a b c : ℝ} (hc : c ≠ 0)
    (h : ∀ t : ℝ, t ≠ 0 → f (x + t • e) = a + b * t + c * |t|) : ¬ DifferentiableAt ℝ f x := by
  intro hd
  have hd0 : DifferentiableAt ℝ f (x + (0 : ℝ) • e) := by
    rwa [zero_smul, add_zero]
  have hl : DifferentiableAt ℝ (fun t : ℝ => x + t • e) 0 := by fun_prop
  have hg : DifferentiableAt ℝ (fun t : ℝ => f (x + t • e)) 0 :=
    DifferentiableAt.fun_comp' (f := fun t : ℝ => x + t • e) (0 : ℝ) hd0 hl
  have hφ : Continuous fun t : ℝ => a + b * t + c * |t| := by fun_prop
  have h0 : f (x + (0 : ℝ) • e) = a + b * 0 + c * |0| := by
    have h₁ : Tendsto (fun t : ℝ => f (x + t • e)) (𝓝[≠] 0) (𝓝 (f (x + (0 : ℝ) • e))) :=
      hg.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    have h₂ : Tendsto (fun t : ℝ => f (x + t • e)) (𝓝[≠] 0) (𝓝 (a + b * 0 + c * |0|)) :=
      ((hφ.tendsto 0).mono_left nhdsWithin_le_nhds).congr'
        (eventually_nhdsWithin_of_forall fun t ht => (h t ht).symm)
    exact tendsto_nhds_unique h₁ h₂
  have hall : ∀ t : ℝ, f (x + t • e) = a + b * t + c * |t| := fun t => by
    rcases eq_or_ne t 0 with rfl | ht
    exacts [h0, h t ht]
  refine not_differentiableAt_abs_zero ?_
  have habs : ((fun t => |t|) : ℝ → ℝ) = fun t => (f (x + t • e) - a - b * t) / c :=
    funext fun t => by
      rw [hall t]
      field_simp
      ring
  show DifferentiableAt ℝ (fun t : ℝ => |t|) 0
  rw [habs]
  exact ((hg.sub_const a).sub (differentiableAt_id.const_mul b)).div_const c

/-- A real function that is `a + max t 0` along the line `t ↦ x + t • e` has no derivative at
`x`. -/
theorem not_differentiableAt_of_line_max {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {f : E → ℝ} {x e : E} {a : ℝ} (h : ∀ t : ℝ, f (x + t • e) = a + max t 0) :
    ¬ DifferentiableAt ℝ f x :=
  not_differentiableAt_of_line_abs (b := 1 / 2) (c := 1 / 2) (by norm_num) fun t _ => by
    rw [h, ← add_halves (max t 0), max_def]
    split_ifs with ht
    · rw [abs_of_nonpos ht]
      ring
    · rw [abs_of_pos (not_le.mp ht)]
      ring

/-! ## Negation exchanges the maximum and the minimum -/

/-- `y ↦ -g (-y)` is differentiable at `x` exactly when `g` is differentiable at `-x`. Over the
reals a minimum is the negated maximum of the negated inputs, so this moves differentiability
between them. -/
theorem differentiableAt_neg_comp_neg_iff {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {g : E → F} {x : E} :
    DifferentiableAt ℝ (fun y => -g (-y)) x ↔ DifferentiableAt ℝ g (-x) := by
  rw [differentiableAt_fun_neg_iff]
  exact (ContinuousLinearEquiv.neg ℝ).comp_right_differentiableAt_iff (f := g)

/-- `y ↦ -g (-y)` has at `x` the derivative that `g` has at `-x`. -/
theorem hasFDerivAt_neg_comp_neg {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {g : E → F} {D : E →L[ℝ] F} {x : E}
    (h : HasFDerivAt g D (-x)) : HasFDerivAt (fun y => -g (-y)) D x :=
  (h.comp x (hasFDerivAt_id x).neg).neg.congr_fderiv (ContinuousLinearMap.ext fun u => by simp)

end TorchLean
