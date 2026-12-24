/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Roundoff.Analysis.Coverage
public import TorchLean.Verify.Roundoff.Analysis.Rules.Scan -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the Fourier transforms and the selective scan of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

The summation error of the transforms themselves, in every IEEE format of FloatLib's configured
binary family: every entry of `RealFFT.toSpectrum` and `RealFFT.fromSpectrum`, at every shape, axis
and length, adds its rounded products from zero in the `pairwise` order, so a finite entry is within
`((1 + u) ^ ⌈log₂ m⌉ - 1)` times the sum of their magnitudes of the exact sum of those products, for
`m` the number of products (`IEEE754.abs_toSpectrum_sub_sum_le`,
`IEEE754.abs_fromSpectrum_sub_sum_le`). `Tensor.rfft` and `Tensor.irfftBackward` are `toSpectrum`,
and `Tensor.irfft` and `Tensor.rfftBackward` are `fromSpectrum`, of their fitted inputs, so the
bound covers all four, forward and backward. Its reference is the sum of the rounded products, with
the matrices as computed: the summation error alone, not the error of the products or of the
matrices against the exact DFT. `IEEE754.abs_rfft_sub_sum_le` writes it for `Tensor.rfft` of a
matrix along its last axis at its own length, where the products are
`x i t * RealFFT.forwardMatrix n t (2 k + j)` (`Tensor.rfft_apply`); at the DC bin every entry of
that column of the matrix is the cosine of `0`.

This is the one coverage module that imports the rules of
`TorchLean.Verify.Roundoff.Analysis.Rules.Scan`, which read the states, adjoint states and
tangents of the selective scan as folds over its steps: no other module analyzes a program that
reads them, and each `roundoff` session normalizes every registered rule.
-/

public section

namespace TorchLean

#roundoff_coverage
  indexing := Op.rfft, Op.irfft, Op.selectiveScan

namespace IEEE754

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

/-- Every finite entry of `RealFFT.toSpectrum` in an IEEE format of FloatLib's configured binary
family, at every shape, axis and length: it adds its `n` rounded products from zero in the
`pairwise` order, so it is within `((1 + u) ^ ⌈log₂ n⌉ - 1)` times the sum of their magnitudes of
their exact sum. `Tensor.rfft` and `Tensor.irfftBackward` are `toSpectrum` of their fitted inputs.
-/
theorem abs_toSpectrum_sub_sum_le {s : Shape} (dim : Fin s.rank) (n : Nat)
    (entry : Fin n → Fin ((n / 2 + 1) * 2) → ExecFloat (Configured.Family format code plan))
    (x : Tensor (ExecFloat (Configured.Family format code plan)) (s.set dim n))
    (c : Shape.Coord (s.set dim (n / 2 + 1) ++ [2]))
    (hresult : isFinite (RealFFT.toSpectrum dim n entry x c) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    let parts := Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2] c
    let split := Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1) parts.1
    let term : Fin n → ExecFloat (Configured.Family format code plan) := fun t =>
      x ((Shape.Coord.setEquiv dim.val (shape := s) n).symm (t, split.2)) *
        entry t ⟨2 * split.1.val + parts.2.1.val, by omega⟩
    |(toModel (RealFFT.toSpectrum dim n entry x c)).toReal - ∑ t, (toModel (term t)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 n - 1) *
        ∑ t, |(toModel (term t)).toReal| := by
  intro parts split term
  have h : RealFFT.toSpectrum dim n entry x c =
      Tensor.ReduceOrder.pairwise.fold n (· + ·) 0 term := Tensor.get_ofCoordFn _ c
  rw [h] at hresult ⊢
  exact abs_fold_pairwise_sub_sum_le n term hresult hformat

/-- Every finite entry of `RealFFT.fromSpectrum` in an IEEE format of FloatLib's configured binary
family, at every shape, axis and length: it adds its `(n / 2 + 1) * 2` rounded products from zero
in the `pairwise` order, so it is within `((1 + u) ^ ⌈log₂ ((n / 2 + 1) * 2)⌉ - 1)` times the sum
of their magnitudes of their exact sum. `Tensor.irfft` and `Tensor.rfftBackward` are
`fromSpectrum` of their fitted inputs. -/
theorem abs_fromSpectrum_sub_sum_le {s : Shape} (dim : Fin s.rank) (n : Nat)
    (entry : Fin ((n / 2 + 1) * 2) → Fin n → ExecFloat (Configured.Family format code plan))
    (x : Tensor (ExecFloat (Configured.Family format code plan)) (s.set dim (n / 2 + 1) ++ [2]))
    (c : Shape.Coord (s.set dim n))
    (hresult : isFinite (RealFFT.fromSpectrum dim n entry x c) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    let split := Shape.Coord.setEquiv dim.val (shape := s) n c
    let term : Fin ((n / 2 + 1) * 2) → ExecFloat (Configured.Family format code plan) := fun p =>
      x ((Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2]).symm
        ((Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1)).symm
          (⟨p.val / 2, by have := p.isLt; omega⟩, split.2), (⟨p.val % 2, by omega⟩, ()))) *
        entry p split.1
    |(toModel (RealFFT.fromSpectrum dim n entry x c)).toReal - ∑ p, (toModel (term p)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 ((n / 2 + 1) * 2) - 1) *
        ∑ p, |(toModel (term p)).toReal| := by
  intro split term
  have h : RealFFT.fromSpectrum dim n entry x c =
      Tensor.ReduceOrder.pairwise.fold ((n / 2 + 1) * 2) (· + ·) 0 term := Tensor.get_ofCoordFn _ c
  rw [h] at hresult ⊢
  exact abs_fold_pairwise_sub_sum_le _ term hresult hformat

/-- Every finite entry of `Tensor.rfft` along the last axis of a matrix in an IEEE format of
FloatLib's configured binary family: part `j` of frequency `k` of row `i` is within
`((1 + u) ^ ⌈log₂ n⌉ - 1)` times the sum of the magnitudes of its rounded products
`x i t * RealFFT.forwardMatrix n t (2 k + j)` of the exact sum of those products, since it adds
them from zero in the `pairwise` order (`Tensor.rfft_apply`, `abs_fold_pairwise_sub_sum_le`). -/
theorem abs_rfft_sub_sum_le {b n : Nat}
    (x : Tensor (ExecFloat (Configured.Family format code plan)) [b, n]) (i : Fin b)
    (k : Fin (n / 2 + 1)) (j : Fin 2)
    (hresult : isFinite (Tensor.rfft x ⟨1, Nat.one_lt_two⟩ n (i, k, j, ())) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (Tensor.rfft x ⟨1, Nat.one_lt_two⟩ n (i, k, j, ()))).toReal -
        ∑ t, (toModel (x (i, t, ()) *
          RealFFT.forwardMatrix n (t, ⟨2 * k.val + j.val, by omega⟩, ()))).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 n - 1) *
        ∑ t, |(toModel (x (i, t, ()) *
          RealFFT.forwardMatrix n (t, ⟨2 * k.val + j.val, by omega⟩, ()))).toReal| := by
  rw [Tensor.rfft_apply] at hresult ⊢
  exact abs_fold_pairwise_sub_sum_le n _ hresult hformat

end IEEE754

end TorchLean
