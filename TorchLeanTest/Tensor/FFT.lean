/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Profile
public import TorchLean.NN.Backend.Registry
public import TorchLean.NN.TensorTransfer
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Lifecycle
public import TorchLean.NN.Functional.Fourier
public import TorchLeanTest.Tensor.Strided
public meta import TorchLean.NN.Backend.Profile
public meta import TorchLean.NN.Backend.Registry
public meta import TorchLean.NN.TensorTransfer
public meta import TorchLeanTest.Tensor.Strided

/-!
# The host Fourier transforms against the dense rules

The CPU session runs `Op.rfft` and `Op.irfft` through their host capsules (`Backend.Host`), whose
kernels compute the four packed real maps in `O(n log n)` in binary64 (`Native.FFT`), with a
rounding of their own. These checks are the evidence the host contracts name: at `Float` and
`Float32`, every map (`rfftHost`, `rfftBackwardHost`, `irfftHost`, `irfftBackwardHost`) against its
dense definition, at lengths that are powers of two, primes and other composites, along the first,
a middle and the last axis, with the input trimmed and padded, each within `tolerance` times the
largest entry of the dense result. The dense rule sums in the pairwise order, so the two differ by
about the unit roundoff times the logarithm of the length; the bounds are `1e-12` at `Float` and
`2e-5` at `Float32`. The planner selects the host capsule for both transforms on the maintained CPU
profile and the reference capsule for other operators, and a session at `Float32` that does not
name the conversions records the host route.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.FFT

open TorchLean TorchLean.Tensor

/-- The binary64 conversions of the stock binary64 transfer. -/
def binary64 : Native.FFT.Scalar Float := (TensorTransfer.binary64? (α := Float)).getD ⟨id, id⟩

/-- The binary64 conversions of the stock binary32 transfer. -/
def binary32 : Native.FFT.Scalar Float32 :=
  (TensorTransfer.binary64? (α := Float32)).getD ⟨Float32.toFloat, Float.toFloat32⟩

#guard (TensorTransfer.binary64? (α := Float)).isSome &&
  (TensorTransfer.binary64? (α := Float32)).isSome

/-- `Strided.values`, values in `[-0.8, 0.8)` that depend on every flat index, rounded to
binary32. -/
def values32 (s : Shape) (salt : Nat) : Tensor Float32 s :=
  Tensor.ofFlatFn fun i => (Strided.values s salt).getFlat i |>.toFloat32

/-- Whether `a` is within `tolerance` times the largest magnitude of `b` of `b`, entry by entry. -/
def close {s : Shape} (tolerance : Float) (a b : Tensor Float s) : Bool :=
  let scale := (List.finRange (Shape.size s)).foldl (fun m i => max m (b.getFlat i).abs) 0
  (List.finRange (Shape.size s)).all fun i =>
    ((a.getFlat i) - (b.getFlat i)).abs ≤ tolerance * max scale 1e-300

/-- `close` for binary32 tensors, compared in binary64. -/
def close32 {s : Shape} (tolerance : Float) (a b : Tensor Float32 s) : Bool :=
  close tolerance (Tensor.ofFlatFn fun i => (a.getFlat i).toFloat)
    (Tensor.ofFlatFn fun i => (b.getFlat i).toFloat)

/-- The four host maps against their dense definitions at `Float` along `dim` at length `n`. -/
def agrees (s : Shape) (dim : Fin s.rank) (n : Nat) : Bool :=
  let x := Strided.values s 1
  let g := Strided.values (s.set dim (n / 2 + 1) ++ [2]) 2
  let spectrum := Strided.values (s ++ [2]) 3
  let h := Strided.values (s.set dim n) 4
  close 1e-12 (rfftHost binary64 x dim n) (rfft x dim n) &&
    close 1e-12 (rfftBackwardHost binary64 dim n g) (rfftBackward dim n g) &&
    close 1e-12 (irfftHost binary64 spectrum dim n) (irfft spectrum dim n) &&
    close 1e-12 (irfftBackwardHost binary64 dim n h) (irfftBackward dim n h)

/-- `agrees` at `Float32`. -/
def agrees32 (s : Shape) (dim : Fin s.rank) (n : Nat) : Bool :=
  let x := values32 s 1
  let g := values32 (s.set dim (n / 2 + 1) ++ [2]) 2
  let spectrum := values32 (s ++ [2]) 3
  let h := values32 (s.set dim n) 4
  close32 2e-5 (rfftHost binary32 x dim n) (rfft x dim n) &&
    close32 2e-5 (rfftBackwardHost binary32 dim n g) (rfftBackward dim n g) &&
    close32 2e-5 (irfftHost binary32 spectrum dim n) (irfft spectrum dim n) &&
    close32 2e-5 (irfftBackwardHost binary32 dim n h) (irfftBackward dim n h)

-- Powers of two along the last axis (radix 2).
#guard agrees [3, 16] ⟨1, by decide⟩ 16
#guard agrees [2, 64] ⟨1, by decide⟩ 64
#guard agrees32 [3, 32] ⟨1, by decide⟩ 32
-- A prime, an odd composite and an even composite (Bluestein), on the last axis.
#guard agrees [3, 17] ⟨1, by decide⟩ 17
#guard agrees [2, 15] ⟨1, by decide⟩ 15
#guard agrees [2, 12] ⟨1, by decide⟩ 12
#guard agrees32 [2, 13] ⟨1, by decide⟩ 13
-- Along a middle axis and along the first axis.
#guard agrees [2, 6, 3] ⟨1, by decide⟩ 6
#guard agrees [5, 4] ⟨0, by decide⟩ 5
#guard agrees32 [2, 8, 3] ⟨1, by decide⟩ 8
-- The input trimmed (length below the extent) and padded (length above it).
#guard agrees [3, 10] ⟨1, by decide⟩ 7
#guard agrees [3, 10] ⟨1, by decide⟩ 13
-- Lengths one and two.
#guard agrees [3, 1] ⟨1, by decide⟩ 1
#guard agrees [3, 2] ⟨1, by decide⟩ 2

/-- The name of the capsule the maintained CPU profile selects for `op`. -/
def selected {ins outs : List Port} (op : Op ins outs) : Option String :=
  match Backend.Profile.checkedCPU.planOps #[⟨ins, outs, op⟩] with
  | .ok plan => plan.kernels[0]?.map (·.capsule.name)
  | .error _ => none

#guard selected (Op.rfft (s := [2, 8]) ⟨1, by decide⟩ 8 (by decide)) == some "host.rfft"
#guard selected (Op.irfft (s := [2, 5]) ⟨1, by decide⟩ 8 (by decide)) == some "host.irfft"
#guard selected (Op.relu (s := [2, 8])) == some "reference.relu"

/-- `nn.functional.rfft` of `x` on a CPU session, in a program generic in the scalar that names
no conversions, as a user writes it. -/
def sessionRFFT {α : Type} [Storage α] [Context α] [TensorTransfer α] {b n : Nat} (hn : 0 < n)
    (x : Tensor α [b, n]) : IO (Tensor α [b, n / 2 + 1, 2]) := do
  let session ← Session.create (α := α) { backend := .maintained .cpu } (gradEnabled := false)
  let input : SessionM α (TensorRef α [b, n]) := fun session => session.input x (resident := true)
  let program : SessionM α (TensorRef α [b, n / 2 + 1, 2]) := do
    nn.functional.rfft (m := SessionM α) (α := α) (batch := [b]) hn (← input)
  let y ← program.run session
  session.getValue y

/-- The CPU session records the host route of `rfft` at `Float32`: its value is the host
transform's, word for word. -/
def sessionRoute : IO Unit := do
  let x := values32 [3, 64] 7
  let y ← sessionRFFT (by decide) x
  let expected := rfftHost binary32 x ⟨1, by decide⟩ 64
  unless (List.finRange (Shape.size [3, 64 / 2 + 1, 2])).all fun i =>
      (y.getFlat i).toBits == (expected.getFlat i).toBits do
    throw <| IO.userError "Tensor.FFT.sessionRoute: the CPU session did not run the host rfft"
  IO.println "  host rfft on the CPU session: the host route's words"

end TorchLeanTest.Tensor.FFT
