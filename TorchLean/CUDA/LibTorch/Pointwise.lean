/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Elab
public import TorchLean.CUDA.Kernel.Pointwise
public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.Tensor.Tactic.FloatTwin

/-!
# The pointwise formulas of the LibTorch buffer operations

Each buffer operation that computes its entries one by one from its operands' entries at the same
index, such as `Buffer.meanUpdate`, is written here once as a kernel program: its reference is a
Lean function of a `Kernel.Reader`, generic in the scalar type, and `Program.of` instantiates it at
`Float32` and `Float` with the proof that the program's expression computes it
(`Kernel.Program.evalAt_eq_reference`). Each formula is written as the composition of LibTorch
operations it replaces computes, in its order. The native bridge launches the kernels of these
programs, one launch per call, also for an operation over an array of buffers, which launches one
kernel over a table of their parts.

Lean code of the LibTorch runtime runs the formulas of `fused` the same way, through
`Buffer.pointwise`: a `Fused` formula carries the composition of buffer operations it replaces,
which encoded buffers keep (`Fused.run`), such as the pullbacks of `exp`, `sin` and the reciprocal,
softplus, the binary cross-entropy of logits and the optimizers' weighted square.

Binary16 and bfloat16 buffers run the binary32 kernels with the scalar type of the text replaced
(`sixteen_source` in `csrc/libtorch/exact.cpp`): each operation computes in binary32 and rounds once
to the format, as ATen's operations do there, and a selection copies the selected word. A formula
whose `sixteen` is `false` has no kernel there.

The kernels are the programs' emission (`Kernel.CUDA.emitPointwise`), which `header` writes as the
C++ header `csrc/libtorch/pointwise_kernels.h` the bridge compiles them from with the runtime
compiler. `scripts/generate/pointwise.lean` writes that file, and `TorchLeanTest.CUDA.Pointwise`
checks that it is `header`. On the CPU the same program runs through `Expr.evalAt`, which the
CUDA tests compare with the device's results.

What a device computes for a program is the trusted part: its IEEE 754 operations, and for the
functions of one scalar its math library, as for the buffer operations that call one
(`docs/TRUST_BOUNDARIES.md`).
-/

@[expose] public section

namespace TorchLean.LibTorch.Pointwise

open Kernel

/-- A pointwise formula of the native bridge: its name there, the counts of its tensor and
constant inputs, and its kernel programs in binary32 and binary64. -/
structure Formula where
  /-- The formula's name in `csrc/libtorch/pointwise_kernels.h`. -/
  name : String
  /-- What the formula computes, the comment above it in the header. -/
  doc : String
  /-- The tensor inputs, read at the output index. -/
  tensors : Nat
  /-- The constant inputs, read at index `0`. -/
  constants : Nat
  /-- The program in binary32. -/
  float32 : Program Float32
  /-- The program in binary64. -/
  float64 : Program Float
  /-- Whether an operation over an array of buffers launches it over a table of parts, so that the
  header holds its kernel over parts too. -/
  batched : Bool := false
  /-- Whether the binary32 kernel with each operation rounded to binary16 or bfloat16 is the
  operation there. It is not where the program holds the format's least normal value or divides by
  a count that the format rounds; the native code refuses such a formula in those dtypes. -/
  sixteen : Bool := true

section Formulas

variable {α : Type} [Zero α] [One α] [OfScientific α] [Add α] [Sub α] [Mul α] [Div α] [Neg α]
  [FMA α] [BEq α] [LT α] [DecidableLT α] [LE α] [DecidableLE α] [ScalarFunctions α]

/-- Whether `x` is a NaN. -/
abbrev isNaN (x : α) : Bool := ScalarFunctions.test .nan x

/-- Whether the sign bit of `x` is set. -/
abbrev signBit (x : α) : Bool := ScalarFunctions.test .signBit x

/-- The larger of `a` and `b` as LibTorch's CUDA `maximum` computes it: a NaN operand gives itself,
the first if both are NaNs, and otherwise the larger, with `+0` above `-0` (IEEE 754-2019
`maximum`). It is a value of the kernel programs' `Except` monad, whose selections are then the
programs' own conditionals. -/
def maximum (a b : α) : Except Error α :=
  bif isNaN a then pure a else bif isNaN b then pure b else bif decide (a < b) then pure b
  else bif decide (b < a) then pure a else bif signBit a then pure b else pure a

/-- The smaller of `a` and `b` as LibTorch's CUDA `minimum` computes it: a NaN operand gives itself,
the first if both are NaNs, and otherwise the smaller, with `-0` below `+0` (IEEE 754-2019
`minimum`), as a value of the kernel programs' `Except` monad. -/
def minimum (a b : α) : Except Error α :=
  bif isNaN a then pure a else bif isNaN b then pure b else bif decide (a < b) then pure a
  else bif decide (b < a) then pure b else bif signBit a then pure a else pure b

/-- `x + y` as LibTorch's CUDA addition of two tensors computes it: the fused multiply-add of its
coefficient `1`, `fma 1 y x`, which is `x + y` rounded once and, where both are NaNs, gives the
addend's in binary64. -/
abbrev add (x y : α) : α := FMA.fma 1 y x

/-- `x - y` as LibTorch's CUDA subtraction of two tensors computes it, `fma (-1) y x`. -/
abbrev sub (x y : α) : α := FMA.fma (-1) y x

/-- `x * g` as LibTorch's CUDA product of two tensors gives it: where `g` is a NaN, `g` quieted,
`g + g`, which that product gives in binary64 also where `x` is a NaN, and elsewhere `x * g`. A
product of two NaNs in a kernel would give the NaN of whichever operand the compiler places
first. -/
def product (x g : α) : Except Error α :=
  bif isNaN g then pure (g + g) else pure (x * g)

/-- The running mean of `Buffer.meanUpdate` at index `i`: the mean is input `0` and the sample
input `1`, and the constants `2` and `3` are `1 - w` and the weight `w`, both rounded to the format.
Where the mean and the sample have one sign bit, it is `(sample - mean) * w + mean`, otherwise the
weighted sum `mean * (1 - w) + sample * w`; where both operands are finite it is clamped between
them, and elsewhere it is the weighted sum, whose NaN and infinity propagation it keeps. The sums
and the difference are LibTorch's (`add`, `sub`). `inf` is the format's positive infinity. -/
def meanUpdate (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let mean ← read 0 i
  let sample ← read 1 i
  let previous ← read 2 0
  let weight ← read 3 0
  let weighted := add (mean * previous) (sample * weight)
  let shifted := add (sub sample mean * weight) mean
  let candidate ← bif signBit mean then (bif signBit sample then pure shifted else pure weighted)
    else (bif signBit sample then pure weighted else pure shifted)
  let low ← minimum mean sample
  let raised ← maximum candidate low
  let high ← maximum mean sample
  let clamped ← minimum raised high
  bif decide (-inf < low) then (bif decide (high < inf) then pure clamped else pure weighted)
  else pure weighted

/-- `|x|`. -/
abbrev abs (x : α) : α := ScalarFunctions.unary .abs x

/-- The square root of `x`, rounded once. -/
abbrev sqrt (x : α) : α := ScalarFunctions.unary .sqrt x

/-- The exponential of `x`, as the device's math library computes it. -/
abbrev exp (x : α) : α := ScalarFunctions.unary .exp x

/-- The hyperbolic tangent of `x`, as the device's math library computes it. -/
abbrev tanh (x : α) : α := ScalarFunctions.unary .tanh x

/-- The natural logarithm of `x`, as the device's math library computes it. -/
abbrev log (x : α) : α := ScalarFunctions.unary .log x

/-- `log (1 + x)`, as the device's math library computes it. -/
abbrev log1p (x : α) : α := ScalarFunctions.unary .log1p x

/-- `exp x - 1`, as the device's math library computes it. -/
abbrev expm1 (x : α) : α := ScalarFunctions.unary .expm1 x

/-- The sine of `x`, as the device's math library computes it. -/
abbrev sin (x : α) : α := ScalarFunctions.unary .sin x

/-- The cosine of `x`, as the device's math library computes it. -/
abbrev cos (x : α) : α := ScalarFunctions.unary .cos x

/-- The hyperbolic sine of `x`, as the device's math library computes it. -/
abbrev sinh (x : α) : α := ScalarFunctions.unary .sinh x

/-- The hyperbolic cosine of `x`, as the device's math library computes it. -/
abbrev cosh (x : α) : α := ScalarFunctions.unary .cosh x

/-- IEEE 754-2019 `maximum` as `Buffer.max` computes it: at two equal zeros their LibTorch sum, the
larger zero, and elsewhere LibTorch's `maximum`. -/
def ieeeMaximum (a b : α) : Except Error α :=
  bif a == b then (bif a == 0 then pure (add a b) else maximum a b) else maximum a b

/-- IEEE 754-2019 `minimum` as `Buffer.min` computes it: at two equal zeros the negated LibTorch
sum of their negations, the smaller zero, and elsewhere LibTorch's `minimum`. -/
def ieeeMinimum (a b : α) : Except Error α :=
  bif a == b then (bif a == 0 then pure (-(add (-a) (-b))) else minimum a b) else minimum a b

/-- Whether `x` is finite: below infinity in magnitude, as LibTorch's `isfinite` decides. -/
abbrev finite (inf x : α) : Bool := decide (abs x < inf)

/-- `Buffer.max`: inputs `a` and `b`. -/
def maxOf (read : Reader α) (i : UInt64) : Except Error α := do
  ieeeMaximum (← read 0 i) (← read 1 i)

/-- `Buffer.min`: inputs `a` and `b`. -/
def minOf (read : Reader α) (i : UInt64) : Except Error α := do
  ieeeMinimum (← read 0 i) (← read 1 i)

/-- `Buffer.fmax`, IEEE 754-2019 `maximumNumber`: the number against a NaN, `a` itself at two NaNs,
and `ieeeMaximum` of two numbers. -/
def fmaxOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  bif isNaN b then pure a else bif isNaN a then pure b else ieeeMaximum a b

/-- `Buffer.fmin`, IEEE 754-2019 `minimumNumber`, as `fmaxOf` with `ieeeMinimum`. -/
def fminOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  bif isNaN b then pure a else bif isNaN a then pure b else ieeeMinimum a b

/-- `Buffer.relu`: `x` where `x > 0` and where it is a NaN, which keeps its word, and `+0`
elsewhere, both zeros included. -/
def reluOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  bif decide (0 < x) then pure x else bif isNaN x then pure x else pure 0

/-- The pullback of `Buffer.relu` at `x` (input `0`) of `g` (input `1`): the coefficient `1` where
`x > 0` and `0` elsewhere times `g`, so `-0` at a negative `g` and a NaN at a nonfinite one. -/
def reluBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let slope ← bif decide (0 < x) then pure 1 else pure 0
  pure (slope * g)

/-- The pullback of `Buffer.abs` at `x` of `g`: the sign of `x`, `1`, `-1`, or `x` itself at a zero
or a NaN, times `g` (`product`). -/
def absBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let sign ← bif decide (0 < x) then pure 1 else bif decide (x < 0) then pure (-1) else pure x
  product sign g

/-- `Buffer.sqrt x clampNegative`: the square root of `x`, of `+0` where `x ≤ 0`. -/
def sqrtClampOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let clamped ← bif decide (x ≤ 0) then pure 0 else pure x
  pure (sqrt clamped)

/-- The pullback of `Buffer.sqrt x clampNegative` of `g`: `g / (2 sqrt x)` where `x > 0`, rounded
once, and elsewhere `0 * g`, `-0` at a negative `g` and a NaN at a nonfinite one. -/
def sqrtClampBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  bif decide (0 < x) then pure (g / (sqrt x * 2.0)) else pure (0 * g)

/-- The pullback of `Buffer.sqrt` of `g`: `g / (2 |sqrt x|)` in one division, `+inf` times `g` at
either zero and a NaN below zero and at a NaN. -/
def sqrtBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  pure (g / (abs (sqrt x) * 2.0))

/-- `Buffer.clamp x lo hi` (`Context.clamp`): `ieeeMinimum (ieeeMaximum x lo) hi`, the bounds
constants `1` and `2` rounded to the format. -/
def clampOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let raised ← ieeeMaximum x (← read 1 0)
  ieeeMinimum raised (← read 2 0)

/-- The pullback of `Buffer.clamp x lo hi` of `g` (input `1`): `g` times `1` where `lo < x < hi` and
`0` elsewhere, the bounds constants `2` and `3`. -/
def clampBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let lower ← read 2 0
  let upper ← read 3 0
  let slope ← bif decide (lower < x) then (bif decide (x < upper) then pure 1 else pure 0)
    else pure 0
  pure (slope * g)

/-- `Buffer.nanToNum x nan posinf neginf` (`Context.nanToNum`): a NaN to the constant `1`, `+inf`
to `2`, `-inf` to `3`, each rounded to the format, and every other entry, a zero's sign kept,
itself. `inf` is the format's positive infinity. -/
def nanToNumOf (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  bif isNaN x then read 1 0
  else bif x == inf then read 2 0 else bif x == -inf then read 3 0 else pure x

/-- The pullback of `Buffer.nanToNum` of `g` (input `1`): `g` where `x` is finite, and `+0`
elsewhere. -/
def nanToNumBackwardOf (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  bif isNaN x then pure 0 else bif x == inf then pure 0 else bif x == -inf then pure 0 else pure g

/-- `Buffer.dropout x u p` (`Op.dropout`): `+0` where `p` (constant `2`) is at least `1`. Elsewhere
an entry whose uniform sample `u` (input `1`) is at least `p` is one division of `x` by the constant
`3`, `1 - p` rounded to the format, and another is `x * 0`. -/
def dropoutOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let u ← read 1 i
  let p ← read 2 0
  bif decide (p ≥ 1) then pure 0
  else bif decide (u ≥ p) then pure (x / (← read 3 0)) else pure (x * 0)

/-- The share of the cotangent `g` of an operand of `Buffer.max` or `Buffer.min` that `wins`
strictly or `loses` strictly: all of `g`, `+0`, or at a tie or a NaN operand half of `g`,
`0.5 * g`. -/
def share (wins loses : Bool) (g : α) : Except Error α :=
  bif wins then pure g else bif loses then pure 0 else pure (0.5 * g)

/-- The pullback of `Buffer.max` to its first operand, and of `Buffer.min` to its second: of the
operands `a` and `b` (inputs `0` and `1`) and the cotangent `g` (input `2`), the share of `a`,
which wins where `a > b`. -/
def largerShareOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  share (decide (b < a)) (decide (a < b)) (← read 2 i)

/-- The pullback of `Buffer.min` to its first operand, and of `Buffer.max` to its second: the share
of `a`, which wins where `a < b`. -/
def smallerShareOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  share (decide (a < b)) (decide (b < a)) (← read 2 i)

/-- The slope of `Tensor.huberLossBackward` at the difference `d` before the mean's division, with
the threshold `delta` (constant `1`): `d` where `|d| < delta`, else `delta`, `-delta` or `+0` by the
sign of `d`, and `+0` at a NaN. -/
def huberSlopeOf (read : Reader α) (i : UInt64) : Except Error α := do
  let d ← read 0 i
  let delta ← read 1 0
  let magnitude ← bif decide (0 < d) then pure d else pure (-d)
  bif decide (magnitude < delta) then pure d
  else bif decide (0 < d) then pure delta else bif decide (d < 0) then pure (-delta) else pure 0

/-- `Huber.term` at the prediction `p` and the target `t` (inputs `0` and `1`) with the threshold
`delta` (constant `2`), in the rule's order: `(|d| / 2) |d|` below `delta` for `d = p - t`, else
`delta (|d| - delta / 2)`, or `|delta p - delta t| - (delta / 2) delta` where `d` is not finite,
`delta > 0` and that weighted difference is finite. `inf` is the format's positive infinity. -/
def huberTermOf (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let p ← read 0 i
  let t ← read 1 i
  let delta ← read 2 0
  let half := delta * 0.5
  let difference := sub p t
  let x := abs difference
  let direct := delta * sub x half
  let weighted := abs (sub (delta * p) (delta * t))
  let linear ← bif finite inf difference then pure direct
    else bif decide (0 < delta) then
      (bif finite inf weighted then pure (sub weighted (half * delta)) else pure direct)
    else pure direct
  bif decide (x < delta) then pure (x * 0.5 * x) else pure linear

/-- The comparison `holds` of inputs `0` and `1` as `yes` where it holds and `no` elsewhere, `1`
and `0` in the format, or `0` and `1` for its negation: an ordered comparison does not hold where
an operand is a NaN. -/
def comparisonOf (holds : α → α → Bool) (yes no : α) (read : Reader α) (i : UInt64) :
    Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  bif holds a b then pure yes else pure no

/-- `Buffer.isnan` or `Buffer.isfinite`: the classification `holds` of input `0` as `1` or `0` in
the format. -/
def classificationOf (holds : α → Bool) (read : Reader α) (i : UInt64) : Except Error α := do
  bif holds (← read 0 i) then pure 1 else pure 0

/-- `Buffer.isinf`: `1` at either infinity and `0` elsewhere, `inf` the format's positive one. -/
def infiniteOf (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  bif x == inf then pure 1 else bif x == -inf then pure 1 else pure 0

/-- `Buffer.mask a b`: `a` where `b ≠ 0`, a NaN included, and `+0` elsewhere. -/
def maskOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  bif (← read 1 i) == 0 then pure 0 else pure a

/-- `Buffer.select a b c`: `b` where `a ≠ 0`, a NaN included, and `c` elsewhere. -/
def selectOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  let c ← read 2 i
  bif a == 0 then pure c else pure b

/-- `Buffer.axpy a b c`: `a + b c` in one rounding, `fma b c a`, with the constant `c` rounded to
the format. -/
def axpyOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  pure (FMA.fma b (← read 2 0) a)

/-- `Buffer.scaledProdExp x y c`: `exp ((c x) y)`, left to right, with the constant `c` rounded to
the format and the device's exponential. -/
def scaledProdExpOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let y ← read 1 i
  pure (exp (x * (← read 2 0) * y))

/-- The logistic sigmoid of `x` as `Buffer.sigmoid` computes it: with `z = exp (-|x|)`,
`1 / (z + 1)` where `x > 0` and `z / (z + 1)` elsewhere. -/
def sigmoid (x : α) : Except Error α :=
  let z := exp (-(abs x))
  let denominator := z + 1
  bif decide (0 < x) then pure (1 / denominator) else pure (z / denominator)

/-- `Buffer.sigmoid`: input `x`. -/
def sigmoidOf (read : Reader α) (i : UInt64) : Except Error α := do
  sigmoid (← read 0 i)

/-- `Buffer.silu`: `x * sigmoid x` where `x > 0`, and elsewhere `((x r) r) / (r r + 1)` with
`r = exp (0.5 min x 0)`, LibTorch's `minimum` and sum. -/
def siluOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let negative ← minimum x 0
  let r := exp (negative * 0.5)
  let tail := x * r * r / add (r * r) 1
  let gate ← sigmoid x
  bif decide (0 < x) then pure (x * gate) else pure tail

/-- `Buffer.siluBackward` at `x` (input `0`) of `g` (input `1`): the slope times `g` (`product`),
where the slope is `1 / d + x (z / (d d))` with `z = exp (-|x|)` and `d = z + 1` where `x > 0`, and
elsewhere `(((x + e) r) r) / (e e)` with `r = exp (0.5 min x 0)` and `e = r r + 1`, the sums
LibTorch's. -/
def siluBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let negative ← minimum x 0
  let r := exp (negative * 0.5)
  let denominator := add (r * r) 1
  let tail := add x denominator * r * r / (denominator * denominator)
  let z := exp (-(abs x))
  let positiveDenominator := add z 1
  let positive := add (1 / positiveDenominator)
    (x * (z / (positiveDenominator * positiveDenominator)))
  let slope ← bif decide (0 < x) then pure positive else pure tail
  product slope g

/-- GELU's inner argument `beta (x + kappa x^3)` in the stages of `Activation.geluTanh`:
`((x x) x) kappa`, LibTorch's sum with `x`, times `beta`. -/
abbrev geluInner (kappa beta x : α) : α := add x (x * x * x * kappa) * beta

/-- `Buffer.gelu` (`Activation.geluTanh`): `(0.5 x) (tanh u + 1)` with `u` the inner argument at
the constants `kappa` and `beta` (inputs `1` and `2`), LibTorch's sum. -/
def geluOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let kappa ← read 1 0
  let beta ← read 2 0
  pure (x * 0.5 * add (tanh (geluInner kappa beta x)) 1)

/-- The pullback of `Buffer.gelu` at `x` (input `0`) of `g` (input `1`), with the constants `kappa`,
`beta` and `3 kappa` rounded (inputs `2` to `4`): `((s + s + t) 0.5) g` (`product`), where `s` is
the sigmoid of `u + u` for the inner argument `u`, and `t` is `+0` where the squared reciprocal
cosh `c = ((z + z) / (z z + 1))^2` of `u`, `z = exp (-|u|)`, is zero, and
`(x c) (beta (x (3 kappa) x + 1))` elsewhere, the sums LibTorch's. -/
def geluBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let kappa ← read 2 0
  let beta ← read 3 0
  let coefficient ← read 4 0
  let inner := geluInner kappa beta x
  let gate ← sigmoid (add inner inner)
  let z := exp (-(abs inner))
  let reciprocalCosh := add z z / add (z * z) 1
  let sech := reciprocalCosh * reciprocalCosh
  let derivative ← bif sech == 0 then pure 0
    else pure (x * sech * (add (x * coefficient * x) 1 * beta))
  product (add (add gate gate) derivative * 0.5) g

/-- The pullback of `exp` at `x` (input `0`) of `g` (input `1`): `g * exp x` (`product`). -/
def expBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let e := exp x
  product (← read 1 i) e

/-- The pullback of `sin` at `x` of `g`: `cos x * g`. -/
def sinBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let derivative := cos x
  product derivative (← read 1 i)

/-- The pullback of `cos` at `x` of `g`: `(sin x * -1) * g`. -/
def cosBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let derivative := sin x * (-1)
  product derivative (← read 1 i)

/-- The pullback of `sinh` at `x` of `g`: `cosh x * g`. -/
def sinhBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let derivative := cosh x
  product derivative (← read 1 i)

/-- The pullback of `cosh` at `x` of `g`: `sinh x * g`. -/
def coshBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let derivative := sinh x
  product derivative (← read 1 i)

/-- The pullback of the reciprocal at `x` (input `0`) of `g` (input `1`): `(-g / x) / x`. -/
def reciprocalBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  pure (-g / x / x)

/-- `a` (input `0`) where `b` (input `1`) is zero and `+0` elsewhere, a NaN `b` included: the
complement of `maskOf`, the pullback of `Buffer.select` to its third operand. -/
def maskZeroOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  bif (← read 1 i) == 0 then pure a else pure 0

/-- The pullback of `erf` at `x` (input `0`) of `g` (input `1`) with the constant `c` (input `2`),
`2 / √π` in the format: `(c * exp (-(x * x))) * g`, both products `product`. -/
def erfBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let e := exp (-(x * x))
  let slope ← product (← read 2 0) e
  product slope g

/-- Softplus as the composition of `Fused.softplus` computes it: `Buffer.max`'s maximum of `x` and
`0` plus `log1p (exp (|x| * -1))`, LibTorch's sum. -/
def softplus (x : α) : Except Error α := do
  let positive ← ieeeMaximum x 0
  pure (add positive (log1p (exp (abs x * (-1)))))

/-- Softplus (`Fused.softplus`): input `x`. -/
def softplusOf (read : Reader α) (i : UInt64) : Except Error α := do
  softplus (← read 0 i)

/-- `Op.softplus smooth` at the constant `beta` (input `1`): with `y = x * beta` and
`t = log1p (exp (-|y|)) / beta`, `x + t` where `y > 0` and `t` elsewhere, a NaN `y` included,
LibTorch's sum. -/
def softplusSmoothOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let beta ← read 1 0
  let y := x * beta
  let tail := log1p (exp (-(abs y))) / beta
  bif decide (0 < y) then pure (add x tail) else pure tail

/-- The pullback of `Op.softplus smooth` at `x` (input `0`) of `g` (input `1`) with `beta`
(input `2`): `g * sigmoid (x * beta)`. -/
def softplusSmoothBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let beta ← read 2 0
  product g (← sigmoid (x * beta))

/-- The binary cross-entropy of the logit `x` (input `0`) against the target `y` (input `1`):
`y softplus (-x) + (1 - y) softplus x`, each term `+0` where its weight is zero, LibTorch's sums
and differences. -/
def bceLogitsOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let y ← read 1 i
  let complement := sub 1 y
  let negative ← product y (← softplus (-x))
  let positive ← product complement (← softplus x)
  let keptNegative ← bif y == 0 then pure 0 else pure negative
  let keptPositive ← bif complement == 0 then pure 0 else pure positive
  pure (add keptNegative keptPositive)

/-- The pullback of `bceLogitsOf` to the logit `x` of `g` (input `2`):
`((1 - y) sigmoid x - y sigmoid (-x)) g`. -/
def bceLogitsBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let y ← read 1 i
  let g ← read 2 i
  let towardOne ← product (sub 1 y) (← sigmoid x)
  let towardZero ← product y (← sigmoid (-x))
  product (sub towardOne towardZero) g

/-- `-(x * g)` for the inputs `x` and `g`, the pullback of `bceLogitsOf` to its target. -/
def negatedProductOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  pure (-(← product x (← read 1 i)))

/-- The smooth logarithm `log (softplus x + ε)` at the constant `ε` (input `1`), LibTorch's sum. -/
def safeLogOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let epsilon ← read 1 0
  pure (log (add (← softplus x) epsilon))

/-- The pullback of `safeLogOf` at `x` (input `0`) of `g` (input `1`) with `ε` (input `2`):
`g * (sigmoid x / (softplus x + ε))`. -/
def safeLogBackwardOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let g ← read 1 i
  let epsilon ← read 2 0
  let denominator := add (← softplus x) epsilon
  product g ((← sigmoid x) / denominator)

/-- `Context.orFinite` at the inputs `a` and `b`: `a` where it is finite, else `b` where that is
finite, else `a`, each copied. An entry times zero is zero exactly where the entry is finite. -/
def orFiniteOf (read : Reader α) (i : UInt64) : Except Error α := do
  let a ← read 0 i
  let b ← read 1 i
  bif a * 0 == 0 then pure a else bif b * 0 == 0 then pure b else pure a

/-- `optim.Optimizer.weightedSquare` at `x` (input `0`) with the weight `w` (input `1`):
`(x * x) * w` where `x * x - x * x` is not a NaN, and `(x * w) * x` elsewhere, LibTorch's
difference. -/
def weightedSquareOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  let w ← read 1 0
  let squared := x * x
  let difference := sub squared squared
  bif decide (difference ≤ difference) then pure (squared * w) else product (x * w) x

/-- `Buffer.divCount x n`: `x / n` for the count `n` (input `1`), exact in the format, where it is
`Algebraic.divNat` (`quotientOf_float32`, `quotientOf_float`). -/
def quotientOf (read : Reader α) (i : UInt64) : Except Error α := do
  let x ← read 0 i
  pure (x / (← read 1 0))

/-! ### The Adam step

`Buffer.adamStep` and `Buffer.adamSteps` in three formulas: the two moments from the gradient, and
the parameter from the parameter and the new moments. Over the reals they are
`optim.AdamW.update` (`adam_formulas_eq_update`, `TorchLean.Verify.LibTorch.Adam`). -/

/-- The first moment of the Adam step from the gradient `g` and the moment `m` (inputs `0` and `1`)
at the constants `β₁` and `1 - β₁` (inputs `2` and `3`): `g (1 - β₁) + m β₁`, the second product
rounded first and the sum fused. -/
def adamFirstMomentOf (read : Reader α) (i : UInt64) : Except Error α := do
  let g ← read 0 i
  let m ← read 1 i
  pure (FMA.fma g (← read 3 0) (m * (← read 2 0)))

/-- The second moment of the Adam step from the gradient `g` and the moment `v` (inputs `0` and
`1`) at the constants `β₂` and `1 - β₂` (inputs `2` and `3`): `g² (1 - β₂) + v β₂` as
`adamFirstMomentOf`, with the square rounded first, and `(g (1 - β₂)) g` in place of its product
where the square overflows. -/
def adamSecondMomentOf (inf : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let g ← read 0 i
  let v ← read 1 i
  let kept := v * (← read 2 0)
  let weight ← read 3 0
  let squared := g * g
  bif decide (squared < inf) then pure (FMA.fma squared weight kept)
  else pure (add kept (g * weight * g))

/-- The moment `x` divided by the bias-correction `divisor`: times its reciprocal `inverse` where
that is finite. -/
def corrected (inf inverse divisor x : α) : Except Error α :=
  bif finite inf inverse then pure (x * inverse) else pure (x / divisor)

/-- Whether both hold, as a value of the kernel programs' `Except` monad (`maximum`). -/
def both (p q : Bool) : Except Error Bool := bif p then pure q else pure false

/-- `both` is the conjunction. -/
theorem both_eq (p q : Bool) : both p q = .ok (p && q) := by cases p <;> rfl

/-- `(m s / d) c` for a power of two `c`, where the finite `m / d` is out of the format's normal
range: through the quotient `s / d` where that is normal and the product `m s` is not, and through
the product elsewhere. Where neither is normal, the value is itself past the format's range
(`quotient_out_of_range`), and the product gives it so. -/
def weightedQuotient (inf least m s d c : α) : Except Error α := do
  let product := m * s
  let ratio := s / d
  bif ← both (decide (least ≤ abs product)) (finite inf product) then pure (product * c / d)
  else bif ← both (decide (least ≤ abs ratio)) (finite inf ratio) then pure (m * (ratio * c))
  else pure (product * c / d)

/-- The parameter of the Adam step from the parameter `p` and the new moments `m` and `v` (inputs
`0` to `2`). The constants, inputs `3` to `10`, are the reciprocal and the value of each
bias-correction denominator `d₁` and `d₂`, `ε`, `1` with a decay and `0` without, the decay `w` and
the scale `s` of the update.

With `m̂ = m / d₁`, `v̂ = v / d₂` (`corrected`) and `D = √v̂ + ε`, where `√v / √d₂` stands for `√v̂`
where `v̂` is not finite, the result is `(m̂ / D) s + (p w + p)`, each sum fused, or
`(m̂ / D) s + p` without a decay. Where the finite `m̂ / D` leaves the normal range, the update
`m̂ s / D` can still be in it: it is then computed by `weightedQuotient` and added to the parameter,
both at a quarter of their size where the update alone overflows. `inf` is the format's positive
infinity and `least` its least normal value. -/
def adamParameterOf (inf least : α) (read : Reader α) (i : UInt64) : Except Error α := do
  let p ← read 0 i
  let m ← read 1 i
  let v ← read 2 i
  let divisor ← read 6 0
  let scale ← read 10 0
  let momentum ← corrected inf (← read 3 0) (← read 4 0) m
  let square ← corrected inf (← read 5 0) divisor v
  let root ← bif finite inf square then pure (sqrt square)
    else bif decide (0 < divisor) then pure (sqrt v / sqrt divisor) else pure (sqrt square)
  let denominator := add root (← read 7 0)
  let quotient := momentum / denominator
  let decay ← read 9 0
  let start ← bif (← read 8 0) == 0 then pure p else pure (FMA.fma p decay p)
  let lost ← bif finite inf quotient then
      (bif momentum == 0 then pure false else pure (decide (abs quotient < least)))
    else pure true
  let given ← both (finite inf scale) (finite inf start)
  let divides ← bif denominator == 0 then pure false else both (finite inf momentum)
    (finite inf denominator)
  bif ← both lost (← both given divides) then do
    let update ← weightedQuotient inf least momentum scale denominator 1
    bif finite inf update then pure (add start update) else do
      let quarter ← weightedQuotient inf least momentum scale denominator 0.25
      pure (add (start * 0.25) quarter * 4.0)
  else pure (FMA.fma quotient scale start)

end Formulas

open TorchLean.Roundoff in
with_float_twin
/-- `Buffer.divCount`'s kernel divides as `Algebraic.divNat` in binary32: at a count `n` that the
format's integers reach exactly, the one division is the exact quotient rounded once. -/
theorem quotientOf_float32 {read : Reader Float32} {i : UInt64} {x : Float32} {n : Nat}
    (hx : read 0 i = .ok x) (hn : read 1 0 = .ok (n : Float32))
    (h : n ≤ 2 ^ ((Numeric.HostFloat.format Float32).fracWidth + 1)) :
    quotientOf read i = .ok (Algebraic.divNat x n) := by
  show _ = Except.ok (Numeric.HostFloat.divNat x n)
  simp only [quotientOf, hx, hn, Numeric.HostFloat.divNat, h, ↓reduceIte, bind, Except.bind, pure,
    Except.pure]

/-- The formula `name` of `tensors` tensor inputs and `constants` constant inputs with the programs
`float32` and `float64`, `batched` where an operation over an array of buffers launches it and
`sixteen` where binary16 and bfloat16 buffers run it. -/
abbrev Formula.make (name doc : String) (tensors : Nat) (float32 : Program Float32)
    (float64 : Program Float) (constants : Nat := 0) (batched : Bool := false)
    (sixteen : Bool := true) : Formula :=
  { name, doc, tensors, constants, float32, float64, batched, sixteen }

/-- The formulas of the native bridge's buffer operations, which `csrc/libtorch` launches. -/
def bridge : List Formula :=
  [ .make "mean_update" "Buffer.meanUpdate: mean and sample; 1 - w and w" 2
      (Program.of (meanUpdate (α := Float32) Float32.inf))
      (Program.of (meanUpdate (α := Float) Float.inf)) (constants := 2) (batched := true)
  , .make "adam_first_moment" "the first moment of Buffer.adamStep: g and m; beta1 and 1 - beta1" 2
      (Program.of (adamFirstMomentOf (α := Float32)))
      (Program.of (adamFirstMomentOf (α := Float))) (constants := 2) (batched := true)
      (sixteen := false)
  , .make "adam_second_moment" "the second moment of Buffer.adamStep: g and v; beta2 and \
      1 - beta2" 2
      (Program.of (adamSecondMomentOf (α := Float32) Float32.inf))
      (Program.of (adamSecondMomentOf (α := Float) Float.inf)) (constants := 2) (batched := true)
      (sixteen := false)
  , .make "adam_parameter" "the parameter of Buffer.adamStep: p and the new m and v; 1 / d1, d1, \
      1 / d2, d2, epsilon, whether it decays, the decay and the scale" 3
      (Program.of (adamParameterOf (α := Float32) Float32.inf
        (Numeric.NativeFormat.minNormal (α := Float32))))
      (Program.of (adamParameterOf (α := Float) Float.inf
        (Numeric.NativeFormat.minNormal (α := Float)))) (constants := 8)
      (batched := true) (sixteen := false)
  , .make "max" "Buffer.max: a and b" 2 (Program.of (maxOf (α := Float32)))
      (Program.of (maxOf (α := Float)))
  , .make "min" "Buffer.min: a and b" 2 (Program.of (minOf (α := Float32)))
      (Program.of (minOf (α := Float)))
  , .make "fmax" "Buffer.fmax: a and b" 2 (Program.of (fmaxOf (α := Float32)))
      (Program.of (fmaxOf (α := Float)))
  , .make "fmin" "Buffer.fmin: a and b" 2 (Program.of (fminOf (α := Float32)))
      (Program.of (fminOf (α := Float)))
  , .make "relu" "Buffer.relu: x" 1 (Program.of (reluOf (α := Float32)))
      (Program.of (reluOf (α := Float)))
  , .make "relu_bwd" "the pullback of Buffer.relu: x and g" 2
      (Program.of (reluBackwardOf (α := Float32))) (Program.of (reluBackwardOf (α := Float)))
  , .make "abs_bwd" "the pullback of Buffer.abs: x and g" 2
      (Program.of (absBackwardOf (α := Float32))) (Program.of (absBackwardOf (α := Float)))
  , .make "sqrt_clamp_negative" "Buffer.sqrt x .clampNegative: x" 1
      (Program.of (sqrtClampOf (α := Float32))) (Program.of (sqrtClampOf (α := Float)))
  , .make "sqrt_clamp_negative_bwd" "the pullback of Buffer.sqrt x .clampNegative: x and g" 2
      (Program.of (sqrtClampBackwardOf (α := Float32)))
      (Program.of (sqrtClampBackwardOf (α := Float)))
  , .make "sqrt_bwd" "the pullback of Buffer.sqrt: x and g" 2
      (Program.of (sqrtBackwardOf (α := Float32))) (Program.of (sqrtBackwardOf (α := Float)))
  , .make "clamp" "Buffer.clamp: x; lo and hi" 1 (Program.of (clampOf (α := Float32)))
      (Program.of (clampOf (α := Float))) (constants := 2)
  , .make "clamp_bwd" "the pullback of Buffer.clamp: x and g; lo and hi" 2
      (Program.of (clampBackwardOf (α := Float32))) (Program.of (clampBackwardOf (α := Float)))
      (constants := 2)
  , .make "nan_to_num" "Buffer.nanToNum: x; nan, posinf and neginf" 1
      (Program.of (nanToNumOf (α := Float32) Float32.inf))
      (Program.of (nanToNumOf (α := Float) Float.inf)) (constants := 3)
  , .make "nan_to_num_bwd" "the pullback of Buffer.nanToNum: x and g" 2
      (Program.of (nanToNumBackwardOf (α := Float32) Float32.inf))
      (Program.of (nanToNumBackwardOf (α := Float) Float.inf))
  , .make "quotient" "Buffer.divCount: x; n" 1 (Program.of (quotientOf (α := Float32)))
      (Program.of (quotientOf (α := Float))) (constants := 1) (sixteen := false)
  , .make "dropout" "Buffer.dropout: x and u; p and 1 - p" 2
      (Program.of (dropoutOf (α := Float32))) (Program.of (dropoutOf (α := Float)))
      (constants := 2)
  , .make "larger_share" "the pullbacks of Buffer.max to a and of Buffer.min to b: a, b and g" 3
      (Program.of (largerShareOf (α := Float32))) (Program.of (largerShareOf (α := Float)))
  , .make "smaller_share" "the pullbacks of Buffer.min to a and of Buffer.max to b: a, b and g" 3
      (Program.of (smallerShareOf (α := Float32))) (Program.of (smallerShareOf (α := Float)))
  , .make "huber_slope" "the slope of Tensor.huberLossBackward: d; delta" 1
      (Program.of (huberSlopeOf (α := Float32))) (Program.of (huberSlopeOf (α := Float)))
      (constants := 1)
  , .make "huber_terms" "Huber.term: p and t; delta" 2
      (Program.of (huberTermOf (α := Float32) Float32.inf))
      (Program.of (huberTermOf (α := Float) Float.inf)) (constants := 1)
  , .make "lt" "Buffer.lt: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => decide (a < b)) 1 0))
      (Program.of (comparisonOf (α := Float) (fun a b => decide (a < b)) 1 0))
  , .make "le" "Buffer.le: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => decide (a ≤ b)) 1 0))
      (Program.of (comparisonOf (α := Float) (fun a b => decide (a ≤ b)) 1 0))
  , .make "gt" "Buffer.gt: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => decide (b < a)) 1 0))
      (Program.of (comparisonOf (α := Float) (fun a b => decide (b < a)) 1 0))
  , .make "ge" "Buffer.ge: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => decide (b ≤ a)) 1 0))
      (Program.of (comparisonOf (α := Float) (fun a b => decide (b ≤ a)) 1 0))
  , .make "eq" "Buffer.eq: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => a == b) 1 0))
      (Program.of (comparisonOf (α := Float) (fun a b => a == b) 1 0))
  , .make "ne" "Buffer.ne: a and b" 2
      (Program.of (comparisonOf (α := Float32) (fun a b => a == b) 0 1))
      (Program.of (comparisonOf (α := Float) (fun a b => a == b) 0 1))
  , .make "isnan" "Buffer.isnan: x" 1 (Program.of (classificationOf (α := Float32) isNaN))
      (Program.of (classificationOf (α := Float) isNaN))
  , .make "isinf" "Buffer.isinf: x" 1
      (Program.of (infiniteOf (α := Float32) Float32.inf))
      (Program.of (infiniteOf (α := Float) Float.inf))
  , .make "isfinite" "Buffer.isfinite: x" 1
      (Program.of (classificationOf (α := Float32) fun x => finite Float32.inf x))
      (Program.of (classificationOf (α := Float) fun x => finite Float.inf x))
  , .make "mask" "Buffer.mask: a and b" 2 (Program.of (maskOf (α := Float32)))
      (Program.of (maskOf (α := Float)))
  , .make "select" "Buffer.select: a, b and c" 3 (Program.of (selectOf (α := Float32)))
      (Program.of (selectOf (α := Float)))
  , .make "axpy" "Buffer.axpy: a and b; c" 2 (Program.of (axpyOf (α := Float32)))
      (Program.of (axpyOf (α := Float))) (constants := 1)
  , .make "scaled_prod_exp" "Buffer.scaledProdExp: x and y; c" 2
      (Program.of (scaledProdExpOf (α := Float32))) (Program.of (scaledProdExpOf (α := Float)))
      (constants := 1)
  , .make "sigmoid" "Buffer.sigmoid: x" 1 (Program.of (sigmoidOf (α := Float32)))
      (Program.of (sigmoidOf (α := Float)))
  , .make "silu" "Buffer.silu: x" 1 (Program.of (siluOf (α := Float32)))
      (Program.of (siluOf (α := Float)))
  , .make "silu_bwd" "Buffer.siluBackward: x and g" 2 (Program.of (siluBackwardOf (α := Float32)))
      (Program.of (siluBackwardOf (α := Float)))
  , .make "gelu" "Buffer.gelu: x; kappa and beta" 1 (Program.of (geluOf (α := Float32)))
      (Program.of (geluOf (α := Float))) (constants := 2)
  , .make "gelu_bwd" "Buffer.gelu's pullback: x and g; kappa, beta and 3 kappa" 2
      (Program.of (geluBackwardOf (α := Float32))) (Program.of (geluBackwardOf (α := Float)))
      (constants := 3) ]

/-- A pointwise formula that Lean code of the LibTorch runtime runs (`Fused.run`), with the
composition of buffer operations whose words it gives, which encoded buffers take, where one of
the operations without encoded buffers raises its error: of the formula's inputs and constants in
its order, `none` at other counts. -/
structure Fused where
  /-- The formula. -/
  formula : Formula
  /-- The buffer operations the formula replaces. -/
  composed : Array Buffer → Array Float → Option Buffer

namespace Fused

/-- `fused` on `inputs` and `constants`: its kernel on native buffers, one launch
(`Buffer.pointwise`), and its composition on encoded buffers. At other counts of
inputs or constants than the formula's, the kernel's error. -/
def run (fused : Fused) (inputs : Array Buffer) (constants : Array Float := #[]) : Buffer :=
  let kernel (_ : Unit) : Buffer :=
    Buffer.pointwise fused.formula.name inputs (FloatArray.mk constants)
  match inputs[0]? with
  | none => kernel ()
  | some x =>
    if Buffer.dtype x == .encoded then (fused.composed inputs constants).getD (kernel ())
    else kernel ()

/-- A composition of one input. -/
def one (f : Buffer → Buffer) : Array Buffer → Option Buffer
  | #[x] => some (f x)
  | _ => none

/-- A composition of two inputs. -/
def two (f : Buffer → Buffer → Buffer) : Array Buffer → Option Buffer
  | #[a, b] => some (f a b)
  | _ => none

/-- A composition of three inputs. -/
def three (f : Buffer → Buffer → Buffer → Buffer) : Array Buffer → Option Buffer
  | #[a, b, c] => some (f a b c)
  | _ => none

/-- The pullback of `Buffer.exp` at `x` of `g`. -/
def expBackward : Fused where
  formula := .make "exp_bwd" "the pullback of Buffer.exp: x and g" 2
    (Program.of (expBackwardOf (α := Float32))) (Program.of (expBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.mul g (Buffer.exp x)) xs

/-- The pullback of `Buffer.sin` at `x` of `g`. -/
def sinBackward : Fused where
  formula := .make "sin_bwd" "the pullback of Buffer.sin: x and g" 2
    (Program.of (sinBackwardOf (α := Float32))) (Program.of (sinBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.mul (Buffer.cos x) g) xs

/-- The pullback of `Buffer.cos` at `x` of `g`. -/
def cosBackward : Fused where
  formula := .make "cos_bwd" "the pullback of Buffer.cos: x and g" 2
    (Program.of (cosBackwardOf (α := Float32))) (Program.of (cosBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.mul (Buffer.scale (Buffer.sin x) (-1.0)) g) xs

/-- The pullback of `Buffer.sinh` at `x` of `g`. -/
def sinhBackward : Fused where
  formula := .make "sinh_bwd" "the pullback of Buffer.sinh: x and g" 2
    (Program.of (sinhBackwardOf (α := Float32))) (Program.of (sinhBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.mul (Buffer.cosh x) g) xs

/-- The pullback of `Buffer.cosh` at `x` of `g`. -/
def coshBackward : Fused where
  formula := .make "cosh_bwd" "the pullback of Buffer.cosh: x and g" 2
    (Program.of (coshBackwardOf (α := Float32))) (Program.of (coshBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.mul (Buffer.sinh x) g) xs

/-- The pullback of `Buffer.reciprocal` at `x` of `g`. -/
def reciprocalBackward : Fused where
  formula := .make "reciprocal_bwd" "the pullback of Buffer.reciprocal: x and g" 2
    (Program.of (reciprocalBackwardOf (α := Float32)))
    (Program.of (reciprocalBackwardOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.div (Buffer.div (Buffer.neg g) x) x) xs

/-- `a` where `b` is zero and `+0` elsewhere, a NaN `b` included: `Buffer.select b 0 a`. -/
def maskZero : Fused where
  formula := .make "mask_zero" "a where b is zero, +0 elsewhere: a and b" 2
    (Program.of (maskZeroOf (α := Float32))) (Program.of (maskZeroOf (α := Float)))
  composed xs _ := two (fun a b => Buffer.select b (Buffer.zerosLike a) a) xs

/-- The pullback of `Buffer.erf` at `x` of `g`, with the constant `2 / √π` of the dtype. -/
def erfBackward : Fused where
  formula := .make "erf_bwd" "the pullback of Buffer.erf: x and g; 2 / sqrt(pi)" 2
    (Program.of (erfBackwardOf (α := Float32))) (Program.of (erfBackwardOf (α := Float)))
    (constants := 1)
  composed xs cs := two (fun x g => Buffer.mul (Buffer.mul (Buffer.fullLike x cs[0]!)
    (Buffer.exp (Buffer.neg (Buffer.mul x x)))) g) xs

/-- Softplus, `max x 0 + log1p (exp (-|x|))`. -/
def softplus : Fused where
  formula := .make "softplus" "softplus: x" 1 (Program.of (softplusOf (α := Float32)))
    (Program.of (softplusOf (α := Float)))
  composed xs _ := one (fun x => Buffer.add (Buffer.maximum x (Buffer.zerosLike x))
    (Buffer.log1p (Buffer.exp (Buffer.scale (Buffer.abs x) (-1.0))))) xs

/-- `Op.softplus smooth` at the frozen `beta`. -/
def softplusSmooth : Fused where
  formula := .make "softplus_smooth" "Op.softplus .smooth: x; beta" 1
    (Program.of (softplusSmoothOf (α := Float32))) (Program.of (softplusSmoothOf (α := Float)))
    (constants := 1)
  composed xs cs := one (fun x =>
    let y := Buffer.scale x cs[0]!
    let tail := Buffer.div (Buffer.log1p (Buffer.exp (Buffer.neg (Buffer.abs y))))
      (Buffer.fullLike x cs[0]!)
    Buffer.select (Buffer.gt y (Buffer.fullLike x 0.0)) (Buffer.add x tail) tail) xs

/-- The pullback of `Op.softplus smooth` at `x` of `g`, where `beta` does not round to zero. -/
def softplusSmoothBackward : Fused where
  formula := .make "softplus_smooth_bwd" "the pullback of Op.softplus .smooth: x and g; beta" 2
    (Program.of (softplusSmoothBackwardOf (α := Float32)))
    (Program.of (softplusSmoothBackwardOf (α := Float))) (constants := 1)
  composed xs cs := two (fun x g => Buffer.mul g (Buffer.sigmoid (Buffer.scale x cs[0]!))) xs

/-- The binary cross-entropy of the logits `x` against the targets `y`, unreduced. -/
def bceLogits : Fused where
  formula := .make "bce_logits" "the binary cross-entropy of logits: x and y" 2
    (Program.of (bceLogitsOf (α := Float32))) (Program.of (bceLogitsOf (α := Float)))
  composed xs _ := two (fun x y =>
    let complement := Buffer.sub (Buffer.fullLike x 1.0) y
    let negative := Buffer.mul y (softplus.run #[Buffer.neg x])
    let positive := Buffer.mul complement (softplus.run #[x])
    Buffer.add (Buffer.mask negative y) (Buffer.mask positive complement)) xs

/-- The pullback of `bceLogits` to the logits, at `x` and `y` of `g`. -/
def bceLogitsBackward : Fused where
  formula := .make "bce_logits_bwd" "the pullback of the binary cross-entropy of logits to x: x, y \
      and g" 3
    (Program.of (bceLogitsBackwardOf (α := Float32)))
    (Program.of (bceLogitsBackwardOf (α := Float)))
  composed xs _ := three (fun x y g =>
    let towardOne := Buffer.mul (Buffer.sub (Buffer.fullLike x 1.0) y) (Buffer.sigmoid x)
    let towardZero := Buffer.mul y (Buffer.sigmoid (Buffer.neg x))
    Buffer.mul (Buffer.sub towardOne towardZero) g) xs

/-- `-(x * g)`, the pullback of `bceLogits` to the targets. -/
def negatedProduct : Fused where
  formula := .make "neg_product" "-(x * g): x and g" 2
    (Program.of (negatedProductOf (α := Float32))) (Program.of (negatedProductOf (α := Float)))
  composed xs _ := two (fun x g => Buffer.neg (Buffer.mul x g)) xs

/-- The smooth logarithm `log (softplus x + ε)`. -/
def safeLog : Fused where
  formula := .make "safe_log" "log (softplus x + epsilon): x; epsilon" 1
    (Program.of (safeLogOf (α := Float32))) (Program.of (safeLogOf (α := Float)))
    (constants := 1)
  composed xs cs := one (fun x =>
    Buffer.log (Buffer.add (softplus.run #[x]) (Buffer.fullLike x cs[0]!))) xs

/-- The pullback of `safeLog` at `x` of `g`. -/
def safeLogBackward : Fused where
  formula := .make "safe_log_bwd" "the pullback of log (softplus x + epsilon): x and g; epsilon" 2
    (Program.of (safeLogBackwardOf (α := Float32))) (Program.of (safeLogBackwardOf (α := Float)))
    (constants := 1)
  composed xs cs := two (fun x g =>
    let denominator := Buffer.add (softplus.run #[x]) (Buffer.fullLike x cs[0]!)
    Buffer.mul g (Buffer.div (Buffer.sigmoid x) denominator)) xs

/-- `Context.orFinite` at each entry of `a` and `b`. -/
def orFinite : Fused where
  formula := .make "or_finite" "Context.orFinite: a and b" 2
    (Program.of (orFiniteOf (α := Float32))) (Program.of (orFiniteOf (α := Float)))
  composed xs _ := two (fun a b =>
    Buffer.select (Buffer.scale a 0.0) (Buffer.select (Buffer.scale b 0.0) a b) a) xs

/-- `optim.Optimizer.weightedSquare` at the weight `w`. -/
def weightedSquare : Fused where
  formula := .make "weighted_square" "optim.Optimizer.weightedSquare: x; w" 1
    (Program.of (weightedSquareOf (α := Float32))) (Program.of (weightedSquareOf (α := Float)))
    (constants := 1)
  composed xs cs := one (fun x =>
    let squared := Buffer.mul x x
    let difference := Buffer.sub squared squared
    Buffer.select (Buffer.le difference difference) (Buffer.scale squared cs[0]!)
      (Buffer.mul (Buffer.scale x cs[0]!) x)) xs

end Fused

/-- The formulas that Lean code of the LibTorch runtime runs. -/
def fused : List Fused :=
  [Fused.expBackward, Fused.sinBackward, Fused.cosBackward, Fused.sinhBackward,
    Fused.coshBackward, Fused.reciprocalBackward, Fused.maskZero, Fused.erfBackward,
    Fused.softplus, Fused.softplusSmooth, Fused.softplusSmoothBackward, Fused.bceLogits,
    Fused.bceLogitsBackward, Fused.negatedProduct, Fused.safeLog, Fused.safeLogBackward,
    Fused.orFinite, Fused.weightedSquare]

/-- Every formula, in the order of `csrc/libtorch/pointwise_kernels.h`: the bridge's, then those
of `fused`. -/
def formulas : List Formula :=
  bridge ++ fused.map (·.formula)

/-- The two pointwise kernels of a formula, in binary32 and binary64. They render in the vendor
dialect: a formula's exponential is the device's, as in the LibTorch operations it replaces. -/
def Formula.sources (formula : Formula) :
    Except String (CUDA.PointwiseSource × CUDA.PointwiseSource) := do
  let single ← CUDA.emitPointwise .binary32 (fun x : Float32 => x.toBits.toUInt64)
    formula.tensors formula.constants formula.float32.expression (vendor := true)
  let double ← CUDA.emitPointwise .binary64 (fun x : Float => x.toBits)
    formula.tensors formula.constants formula.float64.expression (vendor := true)
  return (single, double)

/-- The C++ header of the formulas' kernels, `csrc/libtorch/pointwise_kernels.h`. -/
def header : Except String String := do
  let raw (text : String) : String := "R\"CUDA(" ++ text ++ ")CUDA\""
  let entries ← formulas.mapM fun formula => do
    let (single, double) ← formula.sources
    let parts := if formula.batched then s!"\{{raw single.parts},\n     {raw double.parts}}"
      else "{nullptr, nullptr}"
    return s!"// {formula.doc}.\ninline constexpr Formula {formula.name} = \{\n" ++
      s!"    \"{formula.name}\", {formula.tensors}, {formula.constants}, {formula.sixteen},\n" ++
      s!"    \{{raw single.single},\n     {raw double.single}},\n    {parts}};\n"
  let table := String.intercalate ",\n    " (formulas.map fun formula => s!"&{formula.name}")
  return "// The pointwise kernels of the LibTorch buffer operations, written by\n" ++
    "// scripts/generate/pointwise.lean from TorchLean.LibTorch.Pointwise.header; do not edit.\n" ++
    "#pragma once\n\nnamespace torchlean::pointwise {\n\n" ++
    "// A formula: its name, its tensor and constant inputs, and its kernels over one\n" ++
    "// output and, for one that an operation over an array of buffers launches, over a\n" ++
    "// table of parts, each in binary32 (index 0) and binary64 (index 1). `sixteen` is\n" ++
    "// whether binary16 and bfloat16 buffers run the binary32 kernels, each operation\n" ++
    "// rounded to the format.\n" ++
    "struct Formula {\n  const char* name;\n  unsigned tensors;\n  unsigned constants;\n" ++
    "  bool sixteen;\n  const char* single[2];\n  const char* parts[2];\n};\n\n" ++
    String.intercalate "\n" entries ++
    s!"\n// Every formula, which `Buffer.pointwise` finds by its name.\n" ++
    s!"inline constexpr const Formula* formulas[] = \{\n    {table}};\n" ++
    "\n}  // namespace torchlean::pointwise\n"

end TorchLean.LibTorch.Pointwise
