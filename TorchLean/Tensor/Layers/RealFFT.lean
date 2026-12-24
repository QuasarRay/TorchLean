/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Reduce.Order.Matmul
public import TorchLean.Tensor.Rep.Segment
public import TorchLean.Tensor.Native.FFT

/-!
# Packed real Fourier transforms

A real transform keeps frequencies `0` through `n / 2`. The final axis stores the real and
imaginary components, so the scalar type stays real throughout a differentiable program.
The forward transform has no normalization, and the inverse divides by `n`. The interior bins
represent a conjugate pair and therefore contribute twice to the inverse. DC and the even-length
Nyquist bin contribute once (`RealFFT.isEndpoint`, in `TorchLean/Tensor/Native/FFT.lean`, which the
host kernels share), and in the real maps their imaginary coordinates have no effect. In
floating point a NaN or infinity in one of those coordinates makes the result NaN through its zero
coefficient.

The matrices below specify the real linear maps used by the portable runtime. Their ordinary real
transposes are the adjoints for the packed Euclidean pairing, and the inverse transform is not the
adjoint of the forward one.

`Tensor.rfft x dim n` and `Tensor.irfft x dim n` apply these maps along any axis `dim` of the
input `x`, with the (real, imaginary) pair on an appended last axis of length `2`. They first fit
`dim` to `n` samples or `n / 2 + 1` bins as torch does with `n`, trimming the end of the axis or
padding it there with zeros (`Tensor.resizeAlong`). `n` defaults to torch's, the extent of `dim` for
`rfft` and `2 * (m - 1)` for `m` bins for `irfft`, which needs an odd length given since lengths
`2 k` and `2 k + 1` store the same `k + 1` bins. `rfftBackward` and `irfftBackward` apply the
transposes and fit back. The transforms of the fitted axis and their transposes are one of two
contractions with the entries of a matrix: `RealFFT.toSpectrum` from the axis into packed
frequencies (`rfft`, `irfftBackward`) and `RealFFT.fromSpectrum` back (`irfft`, `rfftBackward`).
Every sum of the four contractions runs in the `pairwise` order (`Tensor.ReduceOrder.pairwise`),
the start value zero at the root of the balanced tree over the terms, so the DC bin, the sum of the
input, adds its entries as a balanced tree, as a radix-2 FFT does, rather than left to right: in
binary32 the left fold of `1, d, …, d` with `d` just below `2⁻²⁴` stays at `1` for every length,
which loses the tail. Along the last axis of a matrix, at the length of that axis, both transforms
are matrix products with these matrices in the `pairwise` order at every scalar:
`Tensor.rfft_eq_reshape_matmul` and `Tensor.irfft_eq_matmul_reshape`. In an IEEE format of
FloatLib's configured binary family every finite entry of the four transforms, at every shape, axis
and length, is within `((1 + u) ^ ⌈log₂ m⌉ - 1)` times the sum of the magnitudes of its `m` rounded
products of the exact sum of those products (`TorchLean.IEEE754.abs_toSpectrum_sub_sum_le`,
`TorchLean.IEEE754.abs_fromSpectrum_sub_sum_le`): the summation error, not the error of the products
or of the matrices against the exact DFT.

`norm="backward"`, the default of `torch.fft.rfft` and `torch.fft.irfft` (PyTorch 2.8 docs), is the
scaling above, and the Python importer brings `"ortho"` and `"forward"` in as a factor applied after
the transform. We built both matrices by hand from the DFT. Their sums run in the `pairwise` order,
where torch runs an FFT schedule, so the results can round differently. The `irfft` page says an
imaginary part in the zero-frequency term is always ignored, and the zero coefficient above ignores
it too on finite values. `TorchLean.RealFFT.get2_forwardMatrix` and
`TorchLean.RealFFT.get2_inverseMatrix` (`TorchLean/Tensor/Layers/RealFFT/Complex.lean`) prove the
entries over `ℝ` for `n ≠ 0` from the kernels of Mathlib's `ZMod.dft`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.RealFFT

/-- Number of full-spectrum frequencies represented by a stored real-transform bin. -/
def binMultiplicity (n frequency : Nat) : Nat :=
  if isEndpoint n frequency then 1 else 2

/--
Forward real-transform matrix, with interleaved real/imaginary columns.

Endpoint imaginary columns are zero by definition, since a rounded `sin(pi * integer)` would put a
small, artificial derivative in coordinates that the real transform ignores. The angle is
`2 * pi * (r / n)`, with `r = time * frequency mod n` reduced exactly in `Nat` and the ratio `r / n`
cast once into the scalar. Over the reals it is `2 * pi * time * frequency / n` up to a whole turn,
and a binary backend rounds the ratio once and never forms the product `t * f` in the scalar type.
-/
def forwardMatrix {α : Type} [Storage α] [Context α] (n : Nat) :
    Tensor α [n, (n / 2 + 1) * 2] :=
  Tensor.stackLeading fun time => Tensor.stackLeading fun packed =>
    let frequency := packed.val / 2
    let angle := 2 * MathFunctions.pi * (((time.val * frequency % n : Nat) / n : Rat) : α)
    Tensor.scalar <|
      if packed.val % 2 == 0 then MathFunctions.cos angle
      else if isEndpoint n frequency then 0
      else -MathFunctions.sin angle

/-- Normalized inverse matrix, including the conjugate-pair multiplicity of interior bins. The angle
is formed as in `forwardMatrix`. -/
def inverseMatrix {α : Type} [Storage α] [Context α] (n : Nat) :
    Tensor α [(n / 2 + 1) * 2, n] :=
  Tensor.stackLeading fun packed => Tensor.stackLeading fun time =>
    let frequency := packed.val / 2
    let angle := 2 * MathFunctions.pi * (((time.val * frequency % n : Nat) / n : Rat) : α)
    let weight := Algebraic.divNat (binMultiplicity n frequency : α) n
    Tensor.scalar <|
      if packed.val % 2 == 0 then weight * MathFunctions.cos angle
      else if isEndpoint n frequency then 0
      else -weight * MathFunctions.sin angle

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- Contract axis `dim` of `x`, of length `n`, into packed frequencies with the matrix `entry`:
part `j` of frequency `k` of each fiber is `Σ t, x t * entry t (2 k + j)`, added from zero in the
`pairwise` order over `t`, with the pair on an appended last axis. -/
def toSpectrum (dim : Fin s.rank) (n : Nat) (entry : Fin n → Fin ((n / 2 + 1) * 2) → α)
    (x : Tensor α (s.set dim n)) : Tensor α (s.set dim (n / 2 + 1) ++ [2]) :=
  Tensor.ofCoordFn fun c =>
    let parts := Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2] c
    let split := Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1) parts.1
    Tensor.ReduceOrder.pairwise.fold n (· + ·) 0 fun t =>
      x ((Shape.Coord.setEquiv dim.val (shape := s) n).symm (t, split.2)) *
        entry t ⟨2 * split.1.val + parts.2.1.val, by omega⟩

/-- Contract the packed frequencies of `x`, the pair on its last axis, into axis `dim` of length
`n` with the matrix `entry`: entry `t` of each fiber is `Σ k j, x k j * entry (2 k + j) t`, added
from zero in the `pairwise` order over `2 k + j`. -/
def fromSpectrum (dim : Fin s.rank) (n : Nat) (entry : Fin ((n / 2 + 1) * 2) → Fin n → α)
    (x : Tensor α (s.set dim (n / 2 + 1) ++ [2])) : Tensor α (s.set dim n) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.setEquiv dim.val (shape := s) n c
    Tensor.ReduceOrder.pairwise.fold ((n / 2 + 1) * 2) (· + ·) 0 fun p =>
      x ((Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2]).symm
        ((Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1)).symm
          (⟨p.val / 2, by have := p.isLt; omega⟩, split.2), (⟨p.val % 2, by omega⟩, ()))) *
        entry p split.1

/-- The coordinates of a packed spectrum `s ++ [2]` as its bin along `dim` and the coordinates of
the other axes of `s` and of the pair. -/
def spectrumEquiv (dim : Fin s.rank) :
    Shape.Coord (s ++ [2]) ≃
      Fin (s.axisSize dim) × (Shape.Coord (s.eraseIdx dim) × Shape.Coord [2]) :=
  (Shape.Coord.appendEquiv s [2]).trans
    (((Shape.Coord.axisEquiv dim.val).prodCongr (Equiv.refl _)).trans (Equiv.prodAssoc _ _ _))

/-- `spectrumEquiv` for `count` bins along `dim`. -/
def setSpectrumEquiv (dim : Fin s.rank) (count : Nat) :
    Shape.Coord (s.set dim count ++ [2]) ≃
      Fin count × (Shape.Coord (s.eraseIdx dim) × Shape.Coord [2]) :=
  (Shape.Coord.appendEquiv (s.set dim count) [2]).trans
    (((Shape.Coord.setEquiv dim.val (shape := s) count).prodCongr (Equiv.refl _)).trans
      (Equiv.prodAssoc _ _ _))

end TorchLean.RealFFT

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- The real Fourier transform of `x` along `dim` at length `n`, by default the extent of `dim`.
`x` is first fitted to `n` along `dim` (`Tensor.resizeAlong`: trimmed at the end of the axis or
padded there with zeros), as `torch.fft.rfft` does with `n`. Frequency `k` of each fiber is then
`Σ t, x t * RealFFT.forwardMatrix n t (2 k + j)` for its real (`j = 0`) and imaginary (`j = 1`)
part, added from zero in the `pairwise` order over `t < n`, with the pair on an appended last
axis. -/
def rfft (x : Tensor α s) (dim : Fin s.rank) (n : Nat := s.extent dim) :
    Tensor α (s.set dim (n / 2 + 1) ++ [2]) :=
  let basis := RealFFT.forwardMatrix (α := α) n
  RealFFT.toSpectrum dim n (fun t p => basis (t, p, ()))
    (resizeAlong (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n) x)

/-- The pullback of `rfft x dim n` at `g`: entry `t < n` of each fiber receives
`Σ k j, g k j * RealFFT.forwardMatrix n t (2 k + j)`, added from zero in the `pairwise` order over
`2 k + j`, and the entries that `rfft` trimmed receive zero. -/
def rfftBackward (dim : Fin s.rank) (n : Nat)
    (g : Tensor α (s.set dim (n / 2 + 1) ++ [2])) : Tensor α s :=
  let basis := RealFFT.forwardMatrix (α := α) n
  resizeAlong (Shape.Coord.setEquiv dim.val (shape := s) n) (Shape.Coord.axisEquiv dim.val)
    (RealFFT.fromSpectrum dim n (fun p t => basis (t, p, ())) g)

/-- The normalized inverse real Fourier transform of the packed spectrum `x` along `dim`, its pair
on the last axis, with output length `n`. The default `n` is `2 * (m - 1)` for `m` bins, as in
`torch.fft.irfft`; lengths `2 k` and `2 k + 1` both store `k + 1` bins, so an odd length has to be
given. The bins are first fitted to `n / 2 + 1` along `dim` (`Tensor.resizeAlong`: trimmed at the
end or padded there with zeros), and entry `t` of each fiber is then
`Σ k j, x k j * RealFFT.inverseMatrix n (2 k + j) t`, added from zero in the `pairwise` order over
`2 k + j`. -/
def irfft (x : Tensor α (s ++ [2])) (dim : Fin s.rank) (n : Nat := 2 * (s.extent dim - 1)) :
    Tensor α (s.set dim n) :=
  let basis := RealFFT.inverseMatrix (α := α) n
  RealFFT.fromSpectrum dim n (fun p t => basis (p, t, ()))
    (resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) x)

/-- The pullback of `irfft x dim n` at `g`: frequency `k < n / 2 + 1`, part `j` of each fiber
receives `Σ t, g t * RealFFT.inverseMatrix n (2 k + j) t`, added from zero in the `pairwise` order
over `t`, and the bins that `irfft` trimmed receive zero. -/
def irfftBackward (dim : Fin s.rank) (n : Nat) (g : Tensor α (s.set dim n)) :
    Tensor α (s ++ [2]) :=
  let basis := RealFFT.inverseMatrix (α := α) n
  resizeAlong (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) (RealFFT.spectrumEquiv dim)
    (RealFFT.toSpectrum dim n (fun t p => basis (p, t, ())) g)

open Shape (Coord) in
/-- Along the last axis of a matrix, part `j` of frequency `k` of row `i` of `rfft` is the sum from
zero, in the `pairwise` order, of `x i t * RealFFT.forwardMatrix n t (2 k + j)` over `t < n`. -/
theorem rfft_apply {b n : Nat} (x : Tensor α [b, n]) (i : Fin b) (k : Fin (n / 2 + 1))
    (j : Fin 2) :
    rfft x ⟨1, Nat.one_lt_two⟩ n (i, k, j, ()) =
      ReduceOrder.pairwise.fold n (· + ·) 0 fun t =>
        x (i, t, ()) * RealFFT.forwardMatrix n (t, ⟨2 * k.val + j.val, by omega⟩, ()) := by
  have hx : resizeAlong (Coord.axisEquiv 1) (Coord.setEquiv 1 (shape := [b, n]) n) x = x := by
    refine Tensor.ext fun c => (resizeAlong_apply _ _ x c).trans ?_
    obtain ⟨i, t, ⟨⟩⟩ := c
    exact dite_eq_left t.isLt
  have h : rfft x ⟨1, Nat.one_lt_two⟩ n = RealFFT.toSpectrum (s := [b, n]) ⟨1, Nat.one_lt_two⟩ n
      (fun t p => RealFFT.forwardMatrix n (t, p, ()))
      (resizeAlong (Coord.axisEquiv 1) (Coord.setEquiv 1 (shape := [b, n]) n) x) := rfl
  rw [h, hx]
  exact Tensor.get_ofCoordFn _ _

open Shape (Coord) in
/-- Along the last axis of a matrix, `rfft` is the product with `RealFFT.forwardMatrix n` in the
`pairwise` order, its packed columns split into (frequency, part) pairs. -/
theorem rfft_eq_reshape_matmul {b n : Nat} (x : Tensor α [b, n]) :
    rfft x ⟨1, Nat.one_lt_two⟩ n =
      reshape (matmul x (RealFFT.forwardMatrix n) .pairwise) [b, n / 2 + 1, 2]
        (by simp only [Shape.size_cons, Shape.size_nil, Nat.mul_one]) := by
  refine Tensor.ext fun c => ?_
  obtain ⟨i, k, j, ⟨⟩⟩ := c
  rw [rfft_apply]
  show ReduceOrder.pairwise.fold n (· + ·) 0 (fun t => x (i, t, ()) *
      RealFFT.forwardMatrix n (t, ⟨2 * k.val + j.val, by omega⟩, ())) =
    Tensor.get (s := [b, n / 2 + 1, 2])
      (reshape (matmul x (RealFFT.forwardMatrix n) .pairwise) [b, n / 2 + 1, 2] _) (i, k, j, ())
  have hc : (Coord.unlinearize (Fin.cast (by simp [Shape.size])
      (Coord.linearize (s := [b, n / 2 + 1, 2]) (i, k, j, ()))) : Coord [b, (n / 2 + 1) * 2]) =
      (i, ⟨2 * k.val + j.val, by omega⟩, ()) := by
    apply Coord.linearize_injective
    rw [Coord.linearize_unlinearize]
    apply Fin.ext
    rw [Fin.val_cast, Coord.linearize_cons_val (s := [n / 2 + 1, 2]) i (k, j, ()),
      Coord.linearize_cons_val (s := [2]) k (j, ()), Coord.linearize_cons_val (s := []) j (),
      Coord.linearize_cons_val (s := [(n / 2 + 1) * 2]) i (⟨2 * k.val + j.val, by omega⟩, ()),
      Coord.linearize_cons_val (s := []) _ ()]
    simp only [Shape.size_cons, Shape.size_nil]
    ring
  rw [reshape_apply, hc, matmul_apply_eq_fold]

open Shape (Coord) in
/-- Along the last axis of a matrix, `irfft` is the product of the packed spectrum, its
(frequency, part) pairs flattened, with `RealFFT.inverseMatrix n` in the `pairwise` order. -/
theorem irfft_eq_matmul_reshape {b n : Nat} (x : Tensor α [b, n / 2 + 1, 2]) :
    irfft (s := [b, n / 2 + 1]) x ⟨1, Nat.one_lt_two⟩ n =
      matmul (reshape x [b, (n / 2 + 1) * 2]
        (by simp only [Shape.size_cons, Shape.size_nil, Nat.mul_one]))
        (RealFFT.inverseMatrix n) .pairwise := by
  let dim : Fin (Shape.rank [b, n / 2 + 1]) := ⟨1, Nat.one_lt_two⟩
  have hx : resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) x =
      x := by
    refine Tensor.ext fun c => (resizeAlong_apply _ _ x c).trans ?_
    obtain ⟨i, k, j, ⟨⟩⟩ := c
    exact dite_eq_left k.isLt
  have h : irfft (s := [b, n / 2 + 1]) x dim n = RealFFT.fromSpectrum dim n
      (fun p t => RealFFT.inverseMatrix n (p, t, ()))
      (resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) x) := rfl
  rw [h, hx]
  refine Tensor.ext fun c => ?_
  simp only [RealFFT.fromSpectrum, Tensor.get_ofCoordFn]
  obtain ⟨i, t, ⟨⟩⟩ := c
  show ReduceOrder.pairwise.fold ((n / 2 + 1) * 2) (· + ·) 0 (fun p =>
      x (i, ⟨p.val / 2, by have := p.isLt; omega⟩, ⟨p.val % 2, by omega⟩, ()) *
        RealFFT.inverseMatrix n (p, t, ())) =
    Tensor.get (s := [b, n])
      (matmul (reshape x [b, (n / 2 + 1) * 2] _) (RealFFT.inverseMatrix n) .pairwise) (i, t, ())
  rw [matmul_apply_eq_fold]
  congr 1
  funext p
  rw [reshape_apply]
  congr 2
  refine Coord.linearize_injective (s := [b, n / 2 + 1, 2]) ?_
  rw [Coord.linearize_unlinearize]
  apply Fin.ext
  rw [Fin.val_cast, Coord.linearize_cons_val (s := [n / 2 + 1, 2]) i _,
    Coord.linearize_cons_val (s := [2]) _ (_, ()), Coord.linearize_cons_val (s := []) _ (),
    Coord.linearize_cons_val (s := [(n / 2 + 1) * 2]) i (p, ()),
    Coord.linearize_cons_val (s := []) _ ()]
  simp only [Shape.size_cons, Shape.size_nil, Nat.mul_one, Nat.one_mul]
  omega

end TorchLean.Tensor
