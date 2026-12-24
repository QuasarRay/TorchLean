/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.Pullback
public import TorchLean.Tensor.Euclidean

/-!
# Operators that read through an index relation

A linear operator `F` between real tensors reads its input through an index relation `R` when the
entry of `F x` at an output coordinate `o` is the sum, over the input coordinates `c` and the cells
`j` of a finite type with `R o c j`, of `x c` times a weight `K o c j`. The cell names the rest of
what the entry reads: the other operand's coordinate for a bilinear operator such as a convolution,
`Unit` for a reindexing. A map `B` writes back through a relation `R'` when the entry of `B δ` at an
input coordinate `c` is the sum, over the output coordinates `o` and the cells `j` with `R' c o j`,
of `δ o` times the same weight. A stored backward is the iteration space of its own loop nest, so it
comes with its own relation. When `R'` relates exactly the triples that `R` relates, `B` is the
transpose of `F` (`Tensor.inner_eq_of_reads`). `F` is linear, so it is its own derivative at every
point, and `HasPullbackAt.clm` (with `clmOfTranspose` when `F` has no linear map of its own) makes
`B` its pullback, the adjoint of that derivative. The content of each such certificate is then the
agreement of the two relations, which the operator's module proves.

The other presentations are corollaries:

- `Tensor.inner_eq_of_reads_right`: the cell summed first and the weight on the left, as a
  convolution reads its kernel.
- `Tensor.inner_eq_of_rel`: no cells and no weights, as a sum over axes or a resize reads.
- `Tensor.inner_pull_eq_of_graph`: a pullback along a map of coordinates reads through the graph of
  the map, as reindexing, flips, slices, gathers and embeddings read.
- `Tensor.inner_eq_of_cells`: the forward and the backward read through one bijection between the
  pairs of an output coordinate and a forward cell and the pairs of an input coordinate and a
  backward cell, as contractions, the real Fourier contractions and cumulative sums read.

`sum_mul_sum_ite_eq_sum_ite` turns the loop nest of a forward into its relation: a sum over cells of
the product of two reads, each a sum of indicators, is the sum over the pairs that some cell reads,
when the two reads determine the cell. `clmOfTranspose` and `clm₂OfTranspose` package a map with a
transpose as a continuous linear or bilinear map. `Tensor.clm₂OfReads` packages a map of two tensors
that reads them through any relation, whose two transposes write back through the same relation.
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace TorchLean

section Builders

variable {F G H : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G] [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- A map `L` with a transpose `T` (`⟪L u, δ⟫ = ⟪u, T δ⟫`) on a finite-dimensional space, as a
continuous linear map: `L` is the linear map `linearOfTranspose` of `T`, whose transpose it is. -/
noncomputable def clmOfTranspose [FiniteDimensional ℝ F] (L : F → G) (T : G → F)
    (h : ∀ u δ, ⟪L u, δ⟫ = ⟪u, T δ⟫) : F →L[ℝ] G :=
  let linear := linearOfTranspose T L fun δ u => by rw [real_inner_comm, ← h, real_inner_comm]
  ⟨linear, linear.continuous_of_finiteDimensional⟩

/-- `clmOfTranspose L T h` applied to `u` is `L u`. -/
@[simp] theorem clmOfTranspose_apply [FiniteDimensional ℝ F] (L : F → G) (T : G → F)
    (h : ∀ u δ, ⟪L u, δ⟫ = ⟪u, T δ⟫) (u : F) : clmOfTranspose L T h u = L u :=
  rfl

/-- A map `B` of two arguments with transposes `TL` and `TR` in each of them, on
finite-dimensional spaces, as a continuous bilinear map. -/
noncomputable def clm₂OfTranspose [FiniteDimensional ℝ F] [FiniteDimensional ℝ G]
    (B : F → G → H) (TL : G → H → F) (TR : F → H → G)
    (hL : ∀ u v δ, ⟪B u v, δ⟫ = ⟪u, TL v δ⟫) (hR : ∀ u v δ, ⟪B u v, δ⟫ = ⟪v, TR u δ⟫) :
    F →L[ℝ] G →L[ℝ] H :=
  let linear : F →ₗ[ℝ] G →L[ℝ] H :=
    { toFun := fun u => clmOfTranspose (B u) (TR u) (hR u)
      map_add' := fun u u' => ContinuousLinearMap.ext fun v => ext_inner_right ℝ fun δ => by
        rw [IsAddApply.add_apply, clmOfTranspose_apply, clmOfTranspose_apply, clmOfTranspose_apply,
          inner_add_left, hL, hL, hL, inner_add_left]
      map_smul' := fun c u => ContinuousLinearMap.ext fun v => ext_inner_right ℝ fun δ => by
        rw [RingHom.id_apply, IsSMulApply.smul_apply, clmOfTranspose_apply, clmOfTranspose_apply,
          real_inner_smul_left, hL, hL, real_inner_smul_left] }
  ⟨linear, linear.continuous_of_finiteDimensional⟩

/-- `clm₂OfTranspose B TL TR hL hR` applied to `u` and `v` is `B u v`. -/
@[simp] theorem clm₂OfTranspose_apply [FiniteDimensional ℝ F] [FiniteDimensional ℝ G]
    (B : F → G → H) (TL : G → H → F) (TR : F → H → G)
    (hL : ∀ u v δ, ⟪B u v, δ⟫ = ⟪u, TL v δ⟫) (hR : ∀ u v δ, ⟪B u v, δ⟫ = ⟪v, TR u δ⟫) (u : F)
    (v : G) : clm₂OfTranspose B TL TR hL hR u v = B u v :=
  rfl

end Builders

/-- A sum over the cells `q` of a finite type of the product of two reads, each the sum of the
entries that an indicator selects, is the sum over the pairs in `R`, where `R a b` holds exactly
when some cell reads `a` with its first indicator and `b` with its second, provided the two reads
determine the cell. -/
theorem sum_mul_sum_ite_eq_sum_ite {Q A B : Type*} [Fintype Q] [Fintype A] [Fintype B]
    {P : Q → A → Prop} {P' : Q → B → Prop} {decP : ∀ q a, Decidable (P q a)}
    {decP' : ∀ q b, Decidable (P' q b)} {R : A → B → Prop} {decR : ∀ a b, Decidable (R a b)}
    (hR : ∀ a b, R a b ↔ ∃ q, P q a ∧ P' q b)
    (h : ∀ q q' a b, P q a → P' q b → P q' a → P' q' b → q = q') (x : A → ℝ) (y : B → ℝ) :
    ∑ q, (∑ a, if P q a then x a else 0) * (∑ b, if P' q b then y b else 0) =
      ∑ a, ∑ b, if R a b then x a * y b else 0 := by
  classical
  simp only [Finset.sum_mul_sum, ite_zero_mul_ite_zero]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Fintype.sum_ite_eq_ite_exists (fun q => P q a ∧ P' q b)
    (fun q q' hq hq' => h q q' a b hq.1 hq.2 hq'.1 hq'.2)]
  exact if_congr (hR a b).symm rfl rfl

namespace Tensor

variable {s t u : Shape} {J : Type*} [Fintype J]

/-- **The transpose of an operator that reads through an index relation.** Let `F` read its input
through `R` with the weights `K`: the entry of `F x` at `o` is the sum of `x c * K o c j` over the
input coordinates `c` and the cells `j` with `R o c j`. Let `B` write back through `R'`: the entry
of `B δ` at `c` is the sum of `δ o * K o c j` over the output coordinates `o` and the cells `j` with
`R' c o j`. If `R'` relates exactly the triples that `R` relates, then `B` is the transpose of `F`,
for every relation, weights and finite type of cells. -/
theorem inner_eq_of_reads {R : t.Coord → s.Coord → J → Prop} {R' : s.Coord → t.Coord → J → Prop}
    {decR : ∀ o c j, Decidable (R o c j)} {decR' : ∀ c o j, Decidable (R' c o j)}
    {K : t.Coord → s.Coord → J → ℝ}
    {F : Tensor ℝ s → Tensor ℝ t} {B : Tensor ℝ t → Tensor ℝ s}
    (hF : ∀ x o, F x o = ∑ c, ∑ j, if R o c j then x c * K o c j else 0)
    (hB : ∀ δ c, B δ c = ∑ o, ∑ j, if R' c o j then δ o * K o c j else 0)
    (hR : ∀ o c j, R o c j ↔ R' c o j) (x : Tensor ℝ s) (δ : Tensor ℝ t) :
    ⟪F x, δ⟫ = ⟪x, B δ⟫ := by
  rw [inner_eq_sum, inner_eq_sum]
  simp only [hF, hB, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun o _ =>
    Finset.sum_congr rfl fun j _ => ?_
  by_cases h : R o c j
  · simp only [h, (hR o c j).mp h, ↓reduceIte]
    ring
  · simp only [h, mt (hR o c j).mpr h, ↓reduceIte, zero_mul, mul_zero]

/-- `inner_eq_of_reads` with the cell summed first and the weight on the left: the entry of `F y`
at `o` is the sum of `K o j c * y c` over the cells `j` and the input coordinates `c` with
`R o j c`, and the entry of `B δ` at `c` the sum of `K o j c * δ o` over the cells `j` and the
output coordinates `o` with `R' c j o`. If `R'` relates exactly the triples that `R` relates, then
`B` is the transpose of `F`. -/
theorem inner_eq_of_reads_right {R : t.Coord → J → s.Coord → Prop}
    {R' : s.Coord → J → t.Coord → Prop} {decR : ∀ o j c, Decidable (R o j c)}
    {decR' : ∀ c j o, Decidable (R' c j o)} {K : t.Coord → J → s.Coord → ℝ}
    {F : Tensor ℝ s → Tensor ℝ t} {B : Tensor ℝ t → Tensor ℝ s}
    (hF : ∀ y o, F y o = ∑ j, ∑ c, if R o j c then K o j c * y c else 0)
    (hB : ∀ δ c, B δ c = ∑ j, ∑ o, if R' c j o then K o j c * δ o else 0)
    (hR : ∀ o j c, R o j c ↔ R' c j o) (y : Tensor ℝ s) (δ : Tensor ℝ t) :
    ⟪F y, δ⟫ = ⟪y, B δ⟫ := by
  refine inner_eq_of_reads (R := fun o c j => R o j c) (R' := fun c o j => R' c j o)
    (decR := fun o c j => decR o j c) (decR' := fun c o j => decR' c j o)
    (K := fun o c j => K o j c) (fun y o => ?_) (fun δ c => ?_) (fun o c j => hR o j c) y δ
  · rw [hF, Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by rw [mul_comm]
  · rw [hB, Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by rw [mul_comm]

/-- `inner_eq_of_reads` for a forward and a backward that read through one bijection `e` between
the pairs of an output coordinate and a forward cell in `P` and the pairs of an input coordinate and
a backward cell in `Q`: the entry of `F x` at `o` is the sum over `p` of the input entry that `e`
pairs with `(o, p)` times the weight `K (o, p)`, and the entry of `B δ` at `c` the sum over `q` of
the cotangent entry that `e` pairs with `(c, q)` times the weight of that pair. Then `B` is the
transpose of `F`, for every bijection and weights. -/
theorem inner_eq_of_cells {P Q : Type*} [Fintype P] [Fintype Q] (e : t.Coord × P ≃ s.Coord × Q)
    (K : t.Coord × P → ℝ) {F : Tensor ℝ s → Tensor ℝ t} {B : Tensor ℝ t → Tensor ℝ s}
    (hF : ∀ x o, F x o = ∑ p, x (e (o, p)).1 * K (o, p))
    (hB : ∀ δ c, B δ c = ∑ q, δ (e.symm (c, q)).1 * K (e.symm (c, q)))
    (x : Tensor ℝ s) (δ : Tensor ℝ t) : ⟪F x, δ⟫ = ⟪x, B δ⟫ := by
  classical
  refine inner_eq_of_reads (R := fun o c q => (e.symm (c, q)).1 = o)
    (R' := fun c o q => (e.symm (c, q)).1 = o) (decR := fun _ _ _ => inferInstance)
    (decR' := fun _ _ _ => inferInstance) (K := fun _ c q => K (e.symm (c, q)))
    (fun x o => ?_) (fun δ c => ?_) (fun _ _ _ => Iff.rfl) x δ
  · rw [hF, ← Fintype.sum_prod_type' (f := fun c q =>
      if (e.symm (c, q)).1 = o then x c * K (e.symm (c, q)) else 0), ← e.sum_comp,
      Fintype.sum_prod_type, Finset.sum_eq_single o (fun o' _ ho => Finset.sum_eq_zero fun p _ => by
        simp only [Prod.mk.eta, Equiv.symm_apply_apply, ho, ↓reduceIte]) (by simp)]
    simp only [Prod.mk.eta, Equiv.symm_apply_apply, ↓reduceIte]
  · rw [hB, Finset.sum_comm]
    simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]

/-- `inner_eq_of_reads` without cells or weights: the entry of `F x` at `o` is the sum of the input
entries at the `c` with `R o c`, and the entry of `B δ` at `c` the sum of the cotangent entries at
the `o` with `R' c o`. If `R'` relates exactly the pairs that `R` relates, then `B` is the transpose
of `F`. -/
theorem inner_eq_of_rel {R : t.Coord → s.Coord → Prop} {R' : s.Coord → t.Coord → Prop}
    {decR : ∀ o c, Decidable (R o c)} {decR' : ∀ c o, Decidable (R' c o)}
    {F : Tensor ℝ s → Tensor ℝ t} {B : Tensor ℝ t → Tensor ℝ s}
    (hF : ∀ x o, F x o = ∑ c, if R o c then x c else 0)
    (hB : ∀ δ c, B δ c = ∑ o, if R' c o then δ o else 0) (hR : ∀ o c, R o c ↔ R' c o)
    (x : Tensor ℝ s) (δ : Tensor ℝ t) : ⟪F x, δ⟫ = ⟪x, B δ⟫ :=
  inner_eq_of_reads (J := Unit) (R := fun o c _ => R o c) (R' := fun c o _ => R' c o)
    (decR := fun o c _ => decR o c) (decR' := fun c o _ => decR' c o) (K := fun _ _ _ => 1)
    (fun x o => by simp only [hF, Finset.univ_unique, Finset.sum_singleton, mul_one])
    (fun δ c => by simp only [hB, Finset.univ_unique, Finset.sum_singleton, mul_one])
    (fun o c _ => hR o c) x δ

/-- A pullback along a map `σ` of coordinates reads through the graph of `σ`, so a map `B` that
writes back through a relation `R'` with `R' c o` exactly when `σ o = c` is its transpose
(`inner_eq_of_rel`). -/
theorem inner_pull_eq_of_graph (σ : t.Coord → s.Coord) {R' : s.Coord → t.Coord → Prop}
    {decR' : ∀ c o, Decidable (R' c o)} {B : Tensor ℝ t → Tensor ℝ s}
    (hB : ∀ δ c, B δ c = ∑ o, if R' c o then δ o else 0) (hR : ∀ o c, σ o = c ↔ R' c o)
    (x : Tensor ℝ s) (δ : Tensor ℝ t) : ⟪Tensor.pull σ x, δ⟫ = ⟪x, B δ⟫ :=
  inner_eq_of_rel (decR := fun _ _ => inferInstance) (fun x o => by
    simp only [pull_apply, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]) hB hR x δ

/-- A map `F` of two real tensors that reads them through the relation `R`, the entry of `F x y` at
`o` being the sum of `x a * y b` over the pairs with `R o a b`, as a continuous bilinear map. It is
built from its two transposes, which write back through `R` (`inner_eq_of_reads` and
`inner_eq_of_reads_right`), at every relation. -/
noncomputable def clm₂OfReads (F : Tensor ℝ s → Tensor ℝ t → Tensor ℝ u)
    (R : u.Coord → s.Coord → t.Coord → Prop) [∀ o a b, Decidable (R o a b)]
    (hF : ∀ x y o, F x y o = ∑ a, ∑ b, if R o a b then x a * y b else 0) :
    Tensor ℝ s →L[ℝ] Tensor ℝ t →L[ℝ] Tensor ℝ u :=
  clm₂OfTranspose F
    (fun y δ => Tensor.ofCoordFn fun a => ∑ o, ∑ b, if R o a b then δ o * y b else 0)
    (fun x δ => Tensor.ofCoordFn fun b => ∑ a, ∑ o, if R o a b then x a * δ o else 0)
    (fun x y δ => inner_eq_of_reads (R' := fun a o b => R o a b) (fun x o => hF x y o)
      (fun _ a => get_ofCoordFn _ a) (fun _ _ _ => Iff.rfl) x δ)
    (fun x y δ => inner_eq_of_reads_right (R' := fun b a o => R o a b) (fun y o => hF x y o)
      (fun _ b => get_ofCoordFn _ b) (fun _ _ _ => Iff.rfl) y δ)

/-- `clm₂OfReads F R hF` applied to `x` and `y` is `F x y`. -/
@[simp] theorem clm₂OfReads_apply (F : Tensor ℝ s → Tensor ℝ t → Tensor ℝ u)
    (R : u.Coord → s.Coord → t.Coord → Prop) [∀ o a b, Decidable (R o a b)]
    (hF : ∀ x y o, F x y o = ∑ a, ∑ b, if R o a b then x a * y b else 0) (x : Tensor ℝ s)
    (y : Tensor ℝ t) : clm₂OfReads F R hF x y = F x y :=
  rfl

end Tensor

end TorchLean
