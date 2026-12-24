/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Adjoint
public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Op.Cert

/-!
# Derivatives of the real Fourier transforms

We prove that the stored pullbacks of `Op.rfft` and `Op.irfft` are the adjoints of their
derivatives. Both transforms are linear, so each is its own derivative, and the content is the
inner product identity between a transform and its stored pullback.

Each transform fits its input along `dim` with `Tensor.resizeAlong`, then contracts a fiber of
length `n` with a matrix of shape `[n, (n / 2 + 1) * 2]` or its transpose
(`RealFFT.toSpectrum` and `RealFFT.fromSpectrum`). The pullback is the transposed contraction, then
the fit back. Fitting and fitting back read through the relation of equal indices along the axis
and equal other coordinates, so fitting back is the transpose of fitting for any two splittings of
the coordinates (`Tensor.inner_resizeAlong`, an instance of `Tensor.inner_eq_of_rel`). For the
contractions we pair an entry of the packed spectrum and a time index with the time-domain entry
and the packed frequency index that the contraction multiplies, as an equivalence
`rfftIndexEquiv`, through which both contractions read, for every matrix
(`Tensor.inner_toSpectrum`, an instance of `Tensor.inner_eq_of_cells`). The continuous linear maps
are the transforms with these transposes (`clmOfTranspose`).
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace TorchLean

namespace Tensor

variable {s : Shape}

/-- The pairing of an entry of the packed spectrum and a time index with the time-domain entry
and the packed frequency index `2 k + j` that the real Fourier matrices multiply, for the
frequency `k` and the part `j` of the spectrum entry. -/
def rfftIndexEquiv (dim : Fin s.rank) (n : Nat) :
    Shape.Coord (s.set dim (n / 2 + 1) ++ [2]) × Fin n ≃
      Shape.Coord (s.set dim n) × Fin ((n / 2 + 1) * 2) where
  toFun q :=
    let parts := Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2] q.1
    let split := Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1) parts.1
    ((Shape.Coord.setEquiv dim.val (shape := s) n).symm (q.2, split.2),
      ⟨2 * split.1.val + parts.2.1.val, by omega⟩)
  invFun q :=
    let split := Shape.Coord.setEquiv dim.val (shape := s) n q.1
    ((Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2]).symm
        ((Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1)).symm
          (⟨q.2.val / 2, by have := q.2.isLt; omega⟩, split.2), (⟨q.2.val % 2, by omega⟩, ())),
      split.1)
  left_inv := by
    rintro ⟨c, t⟩
    simp only [Equiv.apply_symm_apply, Prod.mk.injEq, and_true]
    rw [Equiv.symm_apply_eq]
    refine Prod.ext ?_ (Prod.ext (Fin.ext ?_) rfl)
    · rw [Equiv.symm_apply_eq]
      refine Prod.ext (Fin.ext ?_) rfl
      dsimp only
      omega
    · dsimp only
      omega
  right_inv := by
    rintro ⟨c, p⟩
    simp only [Equiv.apply_symm_apply, Prod.mk.eta, Equiv.symm_apply_apply, Prod.mk.injEq,
      true_and, Fin.ext_iff]
    omega

/-! ## Resizing an axis -/

open Classical in
/-- An entry of `resizeAlong source target x` is the sum of the input entries with its index along
the axis and its other coordinates: one entry below `m`, none past it. -/
theorem resizeAlong_eq_sum {t : Shape} {m n : Nat} {R : Type} (source : s.Coord ≃ Fin m × R)
    (target : t.Coord ≃ Fin n × R) (x : Tensor ℝ s) (c : t.Coord) :
    resizeAlong source target x c =
      ∑ a, if (target c).2 = (source a).2 ∧ (target c).1.val = (source a).1.val then x a
        else 0 := by
  rw [resizeAlong_apply]
  split_ifs with h
  · rw [Finset.sum_eq_single (source.symm (⟨(target c).1.val, h⟩, (target c).2))
      (fun a _ ha => ite_eq_right fun hc => ha ((Equiv.eq_symm_apply source).mpr
        (Prod.ext (Fin.ext hc.2.symm) hc.1.symm))) (by simp)]
    simp
  · exact (Finset.sum_eq_zero fun a _ => ite_eq_right fun hc :
      (target c).2 = (source a).2 ∧ (target c).1.val = (source a).1.val =>
        h (hc.2 ▸ (source a).1.isLt)).symm

/-- Fitting back, `resizeAlong target source`, is the transpose of fitting, `resizeAlong source
target`, for the inner product of tensors: both read through the relation of equal indices along
the axis and equal other coordinates (`inner_eq_of_rel`). -/
theorem inner_resizeAlong {t : Shape} {m n : Nat} {R : Type}
    (source : s.Coord ≃ Fin m × R) (target : t.Coord ≃ Fin n × R) (x : Tensor ℝ s)
    (g : Tensor ℝ t) :
    ⟪resizeAlong source target x, g⟫ = ⟪x, resizeAlong target source g⟫ :=
  inner_eq_of_rel (resizeAlong_eq_sum source target) (resizeAlong_eq_sum target source)
    (fun _ _ => and_congr eq_comm eq_comm) x g

/-- `resizeAlong source target`, as a continuous linear map. -/
noncomputable def resizeAlongCLM {t : Shape} {m n : Nat} {R : Type} (source : s.Coord ≃ Fin m × R)
    (target : t.Coord ≃ Fin n × R) : Tensor ℝ s →L[ℝ] Tensor ℝ t :=
  clmOfTranspose (resizeAlong source target) (resizeAlong target source)
    (inner_resizeAlong source target)

/-- `resizeAlongCLM source target` applied to `x` is `resizeAlong source target x`. -/
@[simp] theorem resizeAlongCLM_apply {t : Shape} {m n : Nat} {R : Type}
    (source : s.Coord ≃ Fin m × R) (target : t.Coord ≃ Fin n × R) (x : Tensor ℝ s) :
    resizeAlongCLM source target x = resizeAlong source target x :=
  rfl

/-! ## The spectral contractions -/

variable (dim : Fin s.rank) (n : Nat)

/-- An entry of `RealFFT.toSpectrum dim n entry x` is the sum over the time index `t` of the
paired time-domain entry of `x` times `entry` at `t` and the paired packed frequency. -/
theorem toSpectrum_apply_eq_sum (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ)
    (x : Tensor ℝ (s.set dim n)) (c : Shape.Coord (s.set dim (n / 2 + 1) ++ [2])) :
    RealFFT.toSpectrum dim n entry x c =
      ∑ t : Fin n, x (rfftIndexEquiv dim n (c, t)).1 * entry t (rfftIndexEquiv dim n (c, t)).2 := by
  simp only [RealFFT.toSpectrum, Tensor.get_ofCoordFn]
  rw [Tensor.ReduceOrder.fold_eq_leftFold (step := fun a b : ℝ => a + b)
      (Or.inl (Tensor.ReduceOrder.covers_pairwise n)) (fun _ _ _ => add_assoc _ _ _)
      (fun _ _ => add_comm _ _),
    Tensor.ReduceOrder.fold_leftFold, TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
  rfl

/-- An entry of `RealFFT.fromSpectrum dim n entry g` is the sum over the packed frequency `p` of
the paired spectrum entry of `g` times `entry` at `p` and the paired time index. -/
theorem fromSpectrum_apply_eq_sum (entry : Fin ((n / 2 + 1) * 2) → Fin n → ℝ)
    (g : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) (c : Shape.Coord (s.set dim n)) :
    RealFFT.fromSpectrum dim n entry g c = ∑ p : Fin ((n / 2 + 1) * 2),
      g ((rfftIndexEquiv dim n).symm (c, p)).1 *
        entry p ((rfftIndexEquiv dim n).symm (c, p)).2 := by
  simp only [RealFFT.fromSpectrum, Tensor.get_ofCoordFn]
  rw [Tensor.ReduceOrder.fold_eq_leftFold (step := fun a b : ℝ => a + b)
      (Or.inl (Tensor.ReduceOrder.covers_pairwise _)) (fun _ _ _ => add_assoc _ _ _)
      (fun _ _ => add_comm _ _),
    Tensor.ReduceOrder.fold_leftFold, TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
  rfl

/-- The contraction out of the packed spectrum with the transposed matrix is the transpose of the
contraction into it, for the inner product of tensors: both read through `rfftIndexEquiv`
(`inner_eq_of_cells`). -/
theorem inner_toSpectrum (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ) (u : Tensor ℝ (s.set dim n))
    (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    ⟪RealFFT.toSpectrum dim n entry u, δ⟫ =
      ⟪u, RealFFT.fromSpectrum dim n (fun p t => entry t p) δ⟫ :=
  inner_eq_of_cells (rfftIndexEquiv dim n) (fun q => entry q.2 (rfftIndexEquiv dim n q).2)
    (toSpectrum_apply_eq_sum dim n entry) (fun δ c => (fromSpectrum_apply_eq_sum dim n _ δ c).trans
      (by simp only [Equiv.apply_symm_apply])) u δ

/-- The contraction into the packed spectrum with `entry`, as a continuous linear map. -/
noncomputable def toSpectrumCLM (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ) :
    Tensor ℝ (s.set dim n) →L[ℝ] Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) :=
  clmOfTranspose (RealFFT.toSpectrum dim n entry) (RealFFT.fromSpectrum dim n fun p t => entry t p)
    (inner_toSpectrum dim n entry)

/-- The contraction out of the packed spectrum with `entry`, as a continuous linear map. -/
noncomputable def fromSpectrumCLM (entry : Fin ((n / 2 + 1) * 2) → Fin n → ℝ) :
    Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) →L[ℝ] Tensor ℝ (s.set dim n) :=
  clmOfTranspose (RealFFT.fromSpectrum dim n entry) (RealFFT.toSpectrum dim n fun t p => entry p t)
    fun g x => by rw [real_inner_comm, ← inner_toSpectrum, real_inner_comm]

/-! ## The transforms -/

/-- The real Fourier transform along `dim` of length `n`, as a continuous linear map. -/
noncomputable def rfftCLM : Tensor ℝ s →L[ℝ] Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) :=
  (toSpectrumCLM dim n fun t p => RealFFT.forwardMatrix n (t, p, ())).comp
    (resizeAlongCLM (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n))

/-- `rfftCLM dim n` applied to `x` is `rfft x dim n`. -/
@[simp] theorem rfftCLM_apply (x : Tensor ℝ s) : rfftCLM dim n x = rfft x dim n :=
  rfl

/-- The inverse real Fourier transform along `dim` with output length `n`, as a continuous linear
map. -/
noncomputable def irfftCLM : Tensor ℝ (s ++ [2]) →L[ℝ] Tensor ℝ (s.set dim n) :=
  (fromSpectrumCLM dim n fun p t => RealFFT.inverseMatrix n (p, t, ())).comp
    (resizeAlongCLM (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)))

/-- `irfftCLM dim n` applied to `x` is `irfft x dim n`. -/
@[simp] theorem irfftCLM_apply (x : Tensor ℝ (s ++ [2])) : irfftCLM dim n x = irfft x dim n :=
  rfl

/-- `rfftBackward dim n` is the transpose of `rfft · dim n` for the inner product of tensors. -/
theorem inner_rfft (u : Tensor ℝ s) (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    ⟪rfft u dim n, δ⟫ = ⟪u, rfftBackward dim n δ⟫ :=
  (inner_toSpectrum dim n (fun t p => RealFFT.forwardMatrix n (t, p, ()))
      (resizeAlong (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n)
        u) δ).trans
    (inner_resizeAlong _ _ u _)

/-- `irfftBackward dim n` is the transpose of `irfft · dim n` for the inner product of tensors. -/
theorem inner_irfft (u : Tensor ℝ (s ++ [2])) (δ : Tensor ℝ (s.set dim n)) :
    ⟪irfft u dim n, δ⟫ = ⟪u, irfftBackward dim n δ⟫ := by
  let fit := resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) u
  have h := inner_toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ fit
  calc ⟪irfft u dim n, δ⟫ = ⟪δ, irfft u dim n⟫ := real_inner_comm _ _
    _ = ⟪RealFFT.toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ, fit⟫ :=
      h.symm
    _ = ⟪fit, RealFFT.toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ⟫ :=
      real_inner_comm _ _
    _ = ⟪u, irfftBackward dim n δ⟫ := inner_resizeAlong _ _ u _

end Tensor

namespace HasPullbackAt

open Tensor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {s : Shape} {x : E}

/-- The real Fourier transform along `dim` of length `n` after `f`, pulled back by
`rfftBackward`. -/
@[fun_prop]
theorem rfft (dim : Fin s.rank) (n : Nat) {f : E → Tensor ℝ s} {Df : E →L[ℝ] Tensor ℝ s}
    {bf : Tensor ℝ s → E} (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.rfft (f y) dim n) ((rfftCLM dim n).comp Df)
      (fun δ => bf (Tensor.rfftBackward dim n δ)) x := by
  simpa only [rfftCLM_apply] using
    clm (rfftCLM dim n) (Tensor.rfftBackward dim n) (inner_rfft dim n) hf

/-- The inverse real Fourier transform along `dim` with output length `n` after `f`, pulled back
by `irfftBackward`. -/
@[fun_prop]
theorem irfft (dim : Fin s.rank) (n : Nat) {f : E → Tensor ℝ (s ++ [2])}
    {Df : E →L[ℝ] Tensor ℝ (s ++ [2])} {bf : Tensor ℝ (s ++ [2]) → E}
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.irfft (f y) dim n) ((irfftCLM dim n).comp Df)
      (fun δ => bf (Tensor.irfftBackward dim n δ)) x := by
  simpa only [irfftCLM_apply] using
    clm (irfftCLM dim n) (Tensor.irfftBackward dim n) (inner_irfft dim n) hf

end HasPullbackAt

namespace Op

open Tensor

/-- The forward of `Op.rfft` is differentiable at every input, and its backward is the adjoint of
its derivative. -/
@[op_cert TorchLean.Op.rfft derivative]
theorem rfft_backward_eq_adjoint {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n)
    (x : Tensor ℝ s) (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x ∧
      (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun x' =>
          (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x).adjoint δ := by
  op_deriv

/-- The forward of `Op.irfft` is differentiable at every input, and its backward is the adjoint of
its derivative. -/
@[op_cert TorchLean.Op.irfft derivative]
theorem irfft_backward_eq_adjoint {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n)
    (x : Tensor ℝ (s ++ [2])) (δ : Tensor ℝ (s.set dim n)) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x ∧
      (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun x' =>
          (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x).adjoint δ := by
  op_deriv

end Op

end TorchLean
