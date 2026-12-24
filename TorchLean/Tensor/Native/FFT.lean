/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Init.Data.FloatArray.Basic

/-!
# A host fast Fourier transform in binary64

The packed real transforms of `TorchLean.Tensor.Layers.RealFFT` are dense products, `O(n²)` per
fiber, and they are the specification: every proof about `Tensor.rfft` and `Tensor.irfft` is about
them. This module is the fast host route the CPU session runs in their place under an
implementation-defined rounding contract (`TorchLean.Backend.Host`), the same kind of contract the
CUDA route's cuFFT has: the same real-linear maps, computed in `O(n log n)` with a rounding of its
own.

* `Native.FFT.dft re im sign` is the complex discrete Fourier transform of length `n = re.size`,
  `X k = Σ t, x t · exp (sign · 2πi k t / n)`, unnormalized, in binary64. A length that is a power
  of two runs the iterative radix-2 transform (`radix2`); every other length runs Bluestein's
  chirp transform (`bluestein`), which writes the transform as a circular convolution of length a
  power of two at least `2 n - 1` and computes that with three radix-2 transforms. So every length
  takes `O(n log n)` operations, primes included.
* `Native.FFT.Plan n` holds the tables a length needs, computed once per call and shared by every
  fiber: the radix-2 twiddles `exp (-2πi k / m)` and, for Bluestein, the chirp
  `exp (-πi k² / n)` with `k²` reduced modulo `2 n` before the angle is formed, and the transform
  of the convolution kernel.
* `Native.FFT.Scalar α` converts the entries of a scalar type to binary64 and back; the native
  scalars hold theirs in `TensorTransfer.binary64?`.
* `Native.FFT.forward`, `forwardAdjoint`, `inverse` and `inverseAdjoint` apply the four packed real
  maps of `RealFFT` (`rfft`, `rfftBackward`, `irfft`, `irfftBackward`) along the middle axis of a
  row-major `[outer, n, inner]` buffer, the packed spectrum laid out `[outer, n / 2 + 1, inner, 2]`.
  The imaginary part of the DC bin and, for an even length, of the Nyquist bin
  (`RealFFT.isEndpoint`, defined here so that the specification and the kernels share it) is zero
  on output and ignored on input, as the zero columns and rows of `RealFFT.forwardMatrix` and
  `RealFFT.inverseMatrix` have it; interior bins of the inverse count twice.

What is proved here: nothing. The values are those of the dense maps over the reals, and in floating
point they differ from the dense products in rounding only; `TorchLeanTest.Tensor.FFT` checks every
map, at lengths that are powers of two, primes and other composites, against the dense rule at
`Float` and `Float32`, within a stated bound. The trust is recorded in `docs/TRUST_BOUNDARIES.md`.
-/

@[expose] public section

namespace TorchLean.RealFFT

/-- Whether a stored frequency is its own conjugate: DC, or Nyquist for an even length. -/
def isEndpoint (n frequency : Nat) : Bool :=
  frequency == 0 || (n % 2 == 0 && frequency == n / 2)

end TorchLean.RealFFT

namespace TorchLean.Native.FFT

/-- Whether `n` is a power of two, `1` included. -/
def isPowerOfTwo (n : Nat) : Bool :=
  n != 0 && (n &&& (n - 1)) == 0

/-- The least power of two at least `n`. -/
def ceilPowerOfTwo (n : Nat) : Nat :=
  if isPowerOfTwo n then n else 2 ^ (Nat.log2 n + 1)

/-- `i` with its lowest `bits` bits reversed. -/
def reverseBits (i bits : Nat) : Nat := Id.run do
  let mut r := 0
  let mut x := i
  for _ in [0:bits] do
    r := 2 * r + x % 2
    x := x / 2
  return r

/-- `k` zeros. -/
def zeros (k : Nat) : FloatArray := Id.run do
  let mut a := FloatArray.emptyWithCapacity k
  for _ in [0:k] do
    a := a.push 0
  return a

/-- The tables of one transform length: the radix-2 twiddles of length `size` (a power of two),
and for a length `n` that is not a power of two Bluestein's chirp and the radix-2 transform of its
convolution kernel. -/
structure Plan where
  /-- The transform length. -/
  n : Nat
  /-- The radix-2 length: `n` for a power of two, otherwise the least power of two at least
  `2 n - 1`. -/
  size : Nat
  /-- `cos (2π k / size)` for `k < size / 2`. -/
  twiddleRe : FloatArray
  /-- `-sin (2π k / size)` for `k < size / 2`. -/
  twiddleIm : FloatArray
  /-- `cos (π k² / n)`, `k < n`, with `k²` reduced modulo `2 n`; empty for a power of two. -/
  chirpRe : FloatArray
  /-- `-sin (π k² / n)`, `k < n`, with `k²` reduced modulo `2 n`; empty for a power of two. -/
  chirpIm : FloatArray
  /-- The forward radix-2 transform of the convolution kernel `conj chirp`, extended
  symmetrically to length `size`; empty for a power of two. -/
  kernelRe : FloatArray
  /-- See `kernelRe`. -/
  kernelIm : FloatArray

/-- The iterative radix-2 transform of `(re, im)`, of the plan's `size` entries, with the plan's
twiddles conjugated where `inverse`: `X k = Σ t, x t · exp (∓2πi k t / size)`, unnormalized. -/
def radix2 (plan : Plan) (re im : FloatArray) (inverse : Bool) : FloatArray × FloatArray :=
  Id.run do
  let m := plan.size
  let bits := Nat.log2 m
  let mut re := re
  let mut im := im
  for i in [0:m] do
    let j := reverseBits i bits
    if i < j then
      let a := re[i]!
      let b := im[i]!
      re := (re.set! i re[j]!).set! j a
      im := (im.set! i im[j]!).set! j b
  let mut len := 2
  for _ in [0:bits] do
    let half := len / 2
    let step := m / len
    for blk in [0:m / len] do
      let start := blk * len
      for k in [0:half] do
        let wr := plan.twiddleRe[k * step]!
        let wi := if inverse then -plan.twiddleIm[k * step]! else plan.twiddleIm[k * step]!
        let a := start + k
        let b := a + half
        let br := re[b]!
        let bi := im[b]!
        let tr := br * wr - bi * wi
        let ti := br * wi + bi * wr
        let ar := re[a]!
        let ai := im[a]!
        re := (re.set! b (ar - tr)).set! a (ar + tr)
        im := (im.set! b (ai - ti)).set! a (ai + ti)
    len := 2 * len
  return (re, im)

/-- The tables of length `n`. -/
def Plan.make (n : Nat) : Plan :=
  let pi : Float := 3.141592653589793
  let size := if isPowerOfTwo n then n else ceilPowerOfTwo (2 * n - 1)
  let twiddle := fun (f : Float → Float) (sign : Float) =>
    (List.range (size / 2)).foldl (fun acc k =>
      acc.push (sign * f (2 * pi * k.toFloat / size.toFloat)))
      (FloatArray.emptyWithCapacity (size / 2))
  let base : Plan :=
    { n, size, twiddleRe := twiddle Float.cos 1, twiddleIm := twiddle Float.sin (-1),
      chirpRe := .empty, chirpIm := .empty, kernelRe := .empty, kernelIm := .empty }
  if isPowerOfTwo n then base
  else
    let angle := fun k : Nat => pi * ((k * k) % (2 * n)).toFloat / n.toFloat
    let chirpRe := (List.range n).foldl (fun acc k => acc.push (Float.cos (angle k)))
      (FloatArray.emptyWithCapacity n)
    let chirpIm := (List.range n).foldl (fun acc k => acc.push (-Float.sin (angle k)))
      (FloatArray.emptyWithCapacity n)
    -- The kernel `b m = conj (chirp m)` for `|m| < n`, at `m` and at `size - m`.
    let kernel := Id.run do
      let mut kr := zeros size
      let mut ki := zeros size
      for k in [0:n] do
        kr := kr.set! k chirpRe[k]!
        ki := ki.set! k (-chirpIm[k]!)
        if k != 0 then
          kr := kr.set! (size - k) chirpRe[k]!
          ki := ki.set! (size - k) (-chirpIm[k]!)
      return radix2 base kr ki false
    { base with chirpRe, chirpIm, kernelRe := kernel.1, kernelIm := kernel.2 }

/-- Bluestein's transform of `(re, im)` of the plan's length `n`, a circular convolution with the
plan's kernel computed by radix-2 transforms of the plan's `size`. -/
def bluestein (plan : Plan) (re im : FloatArray) (inverse : Bool) : FloatArray × FloatArray :=
  Id.run do
  let n := plan.n
  let m := plan.size
  let mut ar := zeros m
  let mut ai := zeros m
  -- `a t = x t · w t`, with `w = chirp` forward and `conj chirp` for the inverse.
  for t in [0:n] do
    let wr := plan.chirpRe[t]!
    let wi := if inverse then -plan.chirpIm[t]! else plan.chirpIm[t]!
    let xr := re[t]!
    let xi := im[t]!
    ar := ar.set! t (xr * wr - xi * wi)
    ai := ai.set! t (xr * wi + xi * wr)
  let (fr, fi) := radix2 plan ar ai false
  -- The kernel of the inverse is the conjugate of the forward one, whose transform is the
  -- forward kernel's transform conjugated and reversed.
  let mut pr := zeros m
  let mut pi := zeros m
  for k in [0:m] do
    let j := if inverse then (m - k) % m else k
    let kr := plan.kernelRe[j]!
    let ki := if inverse then -plan.kernelIm[j]! else plan.kernelIm[j]!
    pr := pr.set! k (fr[k]! * kr - fi[k]! * ki)
    pi := pi.set! k (fr[k]! * ki + fi[k]! * kr)
  let (cr, ci) := radix2 plan pr pi true
  let scale := 1 / m.toFloat
  let mut xr := FloatArray.emptyWithCapacity n
  let mut xi := FloatArray.emptyWithCapacity n
  for k in [0:n] do
    let wr := plan.chirpRe[k]!
    let wi := if inverse then -plan.chirpIm[k]! else plan.chirpIm[k]!
    let vr := cr[k]! * scale
    let vi := ci[k]! * scale
    xr := xr.push (vr * wr - vi * wi)
    xi := xi.push (vr * wi + vi * wr)
  return (xr, xi)

/-- The complex transform of `(re, im)` of the plan's length: `X k = Σ t, x t · exp (∓2πi k t / n)`,
`-` forward and `+` where `inverse`, unnormalized. -/
def dft (plan : Plan) (re im : FloatArray) (inverse : Bool) : FloatArray × FloatArray :=
  if plan.n ≤ 1 then (re, im)
  else if isPowerOfTwo plan.n then radix2 plan re im inverse
  else bluestein plan re im inverse

/-- `rfft` along the middle axis of `[outer, n, inner]`: bins `0 … n / 2` of the forward transform
of each fiber, laid out `[outer, n / 2 + 1, inner, 2]`. -/
def forward (x : FloatArray) (outer n inner : Nat) : FloatArray := Id.run do
  let bins := n / 2 + 1
  let plan := Plan.make n
  let mut out := zeros (outer * bins * inner * 2)
  for o in [0:outer] do
    for i in [0:inner] do
      let mut re := FloatArray.emptyWithCapacity n
      for t in [0:n] do
        re := re.push x[(o * n + t) * inner + i]!
      let (yr, yi) := dft plan re (zeros n) false
      for k in [0:bins] do
        let base := ((o * bins + k) * inner + i) * 2
        out := (out.set! base yr[k]!).set! (base + 1) (if RealFFT.isEndpoint n k then 0 else yi[k]!)
  return out

/-- The real part of the unnormalized inverse transform of the bins `z k`, `k < n / 2 + 1`, of each
fiber of a packed `[outer, n / 2 + 1, inner, 2]` buffer, each bin scaled by `weight k` and its
imaginary part dropped where the bin is its own conjugate, laid out `[outer, n, inner]`. -/
def fromBins (x : FloatArray) (outer n inner : Nat) (weight : Nat → Float) :
    FloatArray := Id.run do
  let bins := n / 2 + 1
  let plan := Plan.make n
  let mut out := zeros (outer * n * inner)
  for o in [0:outer] do
    for i in [0:inner] do
      let mut zr := zeros n
      let mut zi := zeros n
      for k in [0:bins] do
        if k < n then
          let base := ((o * bins + k) * inner + i) * 2
          zr := zr.set! k (weight k * x[base]!)
          zi := zi.set! k (if RealFFT.isEndpoint n k then 0 else weight k * x[base + 1]!)
      let (yr, _) := dft plan zr zi true
      for t in [0:n] do
        out := out.set! ((o * n + t) * inner + i) yr[t]!
  return out

/-- `rfftBackward` along the middle axis: entry `t` of each fiber is
`Σ k, (re k cos (2π k t / n) - im k sin (2π k t / n))` over the stored bins. -/
def forwardAdjoint (g : FloatArray) (outer n inner : Nat) : FloatArray :=
  fromBins g outer n inner fun _ => 1

/-- `irfft` along the middle axis: the normalized inverse, each interior bin counted twice. -/
def inverse (x : FloatArray) (outer n inner : Nat) : FloatArray :=
  fromBins x outer n inner fun k => (if RealFFT.isEndpoint n k then 1 else 2) / n.toFloat

/-- `irfftBackward` along the middle axis: bin `k` of each fiber is `m k / n` times bin `k` of the
forward transform of the fiber, `m k` the bin's multiplicity, laid out
`[outer, n / 2 + 1, inner, 2]`. -/
def inverseAdjoint (g : FloatArray) (outer n inner : Nat) : FloatArray := Id.run do
  let bins := n / 2 + 1
  let y := forward g outer n inner
  let mut out := y
  for o in [0:outer] do
    for k in [0:bins] do
      let w := (if RealFFT.isEndpoint n k then 1 else 2) / n.toFloat
      for i in [0:inner] do
        let base := ((o * bins + k) * inner + i) * 2
        out := (out.set! base (w * y[base]!)).set! (base + 1) (w * y[base + 1]!)
  return out

/-- The conversions through which the host kernels read and write the entries of a scalar type
in binary64: `toBinary64` widens an entry before the transform and `ofBinary64` rounds each output
back. `TensorTransfer.binary64?` holds them for the native scalars. -/
structure Scalar (α : Type) where
  /-- The entry as a binary64 value. -/
  toBinary64 : α → Float
  /-- A binary64 value in the scalar type. -/
  ofBinary64 : Float → α

end TorchLean.Native.FFT
