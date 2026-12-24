/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Layers.RealFFT
public import TorchLean.Tensor.Native.FFT

/-!
# The host route of the real Fourier transforms

`Tensor.rfftHost`, `Tensor.rfftBackwardHost`, `Tensor.irfftHost` and `Tensor.irfftBackwardHost`
compute the maps of `Tensor.rfft`, `Tensor.rfftBackward`, `Tensor.irfft` and `Tensor.irfftBackward`
with the host kernels of `TorchLean.Tensor.Native.FFT`, in `O(n log n)` per fiber, along any axis
and at any length, through the scalar's binary64 conversions (`Native.FFT.Scalar`, which
`TensorTransfer.binary64?` holds for the native scalars): the input is fitted to the length as the
dense definition fits it (`Tensor.resizeAlong`, skipped when the extent already matches), its
entries are widened to binary64, the kernel runs along the middle axis of the `[outer, n, inner]`
layout of the fitted tensor, each output is rounded back to the scalar type, and the result is
fitted back.

These are not proved equal to the dense definitions: they compute the same real-linear maps with a
rounding of their own, the implementation-defined contract under which the CPU session's host
capsules run them (`TorchLean.Backend.Host`). `TorchLeanTest.Tensor.FFT` checks them against the
dense definitions.
-/

@[expose] public section

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- The axis fitted to its own extent is the shape itself. -/
theorem set_extent_self (s : Shape) (dim : Fin s.rank) : s.set dim (s.extent dim) = s :=
  List.set_getElem_self _

/-- `x` fitted along `dim` to `n` entries as `rfft` fits it: unchanged when the extent is `n`,
otherwise trimmed or padded at the end with zeros (`resizeAlong`). -/
def fitAxis (x : Tensor α s) (dim : Fin s.rank) (n : Nat) : Tensor α (s.set dim n) :=
  if h : s.extent dim = n then castShape x (by rw [← h, set_extent_self])
  else resizeAlong (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n) x

/-- `x` of shape `s.set dim n` fitted back to the extent of `dim` in `s`, as `rfftBackward` does. -/
def unfitAxis (dim : Fin s.rank) (n : Nat) (x : Tensor α (s.set dim n)) : Tensor α s :=
  if h : s.extent dim = n then castShape x (by rw [← h, set_extent_self])
  else resizeAlong (Shape.Coord.setEquiv dim.val (shape := s) n) (Shape.Coord.axisEquiv dim.val) x

/-- A packed spectrum fitted to `count` bins along `dim`, as `irfft` fits it. -/
def fitBins (x : Tensor α (s ++ [2])) (dim : Fin s.rank) (count : Nat) :
    Tensor α (s.set dim count ++ [2]) :=
  if h : s.extent dim = count then castShape x (by rw [← h, set_extent_self])
  else resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim count) x

/-- A packed spectrum of `count` bins along `dim` fitted back to the extent of `dim` in `s`, as
`irfftBackward` does. -/
def unfitBins (dim : Fin s.rank) (count : Nat) (x : Tensor α (s.set dim count ++ [2])) :
    Tensor α (s ++ [2]) :=
  if h : s.extent dim = count then castShape x (by rw [← h, set_extent_self])
  else resizeAlong (RealFFT.setSpectrumEquiv dim count) (RealFFT.spectrumEquiv dim) x

section Host

variable (conv : Native.FFT.Scalar α)

/-- The entries of `x` in row-major order, widened to binary64 by `conv`. -/
def toBinary64 {t : Shape} (x : Tensor α t) : FloatArray :=
  (List.finRange (Shape.size t)).foldl
    (fun acc i => acc.push (conv.toBinary64 (x.getFlat i)))
    (FloatArray.emptyWithCapacity (Shape.size t))

/-- The tensor of shape `t` whose entry `i` is entry `i` of `y`, rounded to the scalar by `conv`. -/
def ofBinary64 {t : Shape} (y : FloatArray) : Tensor α t :=
  Tensor.ofFlatFn fun i => conv.ofBinary64 y[i.val]!

/-- The map of `rfft` by the host kernels, through the conversions `conv`. -/
def rfftHost (x : Tensor α s) (dim : Fin s.rank) (n : Nat := s.extent dim) :
    Tensor α (s.set dim (n / 2 + 1) ++ [2]) :=
  ofBinary64 conv (Native.FFT.forward (toBinary64 conv (fitAxis x dim n))
    (Shape.size (s.take dim)) n (Shape.size (s.drop (dim.val + 1))))

/-- The map of `rfftBackward` by the host kernels. -/
def rfftBackwardHost (dim : Fin s.rank) (n : Nat) (g : Tensor α (s.set dim (n / 2 + 1) ++ [2])) :
    Tensor α s :=
  unfitAxis dim n <| ofBinary64 conv (Native.FFT.forwardAdjoint (toBinary64 conv g)
    (Shape.size (s.take dim)) n (Shape.size (s.drop (dim.val + 1))))

/-- The map of `irfft` by the host kernels. -/
def irfftHost (x : Tensor α (s ++ [2])) (dim : Fin s.rank) (n : Nat := 2 * (s.extent dim - 1)) :
    Tensor α (s.set dim n) :=
  ofBinary64 conv (Native.FFT.inverse (toBinary64 conv (fitBins x dim (n / 2 + 1)))
    (Shape.size (s.take dim)) n (Shape.size (s.drop (dim.val + 1))))

/-- The map of `irfftBackward` by the host kernels. -/
def irfftBackwardHost (dim : Fin s.rank) (n : Nat) (g : Tensor α (s.set dim n)) :
    Tensor α (s ++ [2]) :=
  unfitBins dim (n / 2 + 1) <| ofBinary64 conv (Native.FFT.inverseAdjoint (toBinary64 conv g)
    (Shape.size (s.take dim)) n (Shape.size (s.drop (dim.val + 1))))

end Host

end TorchLean.Tensor
