/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the elementwise operators

Each lemma here states one arm of `Op.rule?` for an operator that acts entry by entry: the
activations, the arithmetic, transcendental and rounding operators, `clamp`, `select`, `detach`,
`straightThrough` and `nanToNum`. An arithmetic operator at integer words has a lemma of its own
(`Op.rule?_add_integer`), and a lemma whose rule uses a capability of the scalar (`Rounding`,
`Erf`, `InverseTrig`, `Cbrt`, `NextAfter`, `SpecialFunctions`, `Frexp`, `FMA`, `ComplexFunctions`)
assumes it. `complexUnary` and `complexPow` act pair by pair, on the parts of each complex entry.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
`Op.rule?_div_integer`, which takes a premise on the rounding mode, is proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {s : Shape} for relu sigmoid tanh exp abs sin cos neg add mul
    maximum log detach straightThrough silu square reciprocal sub minimum safeLogSoftplus scale elu
    leakyReLU sign rsqrt exp2 expm1 log2 log10 log1p tan asinh acosh atanh hypot copysign fmax fmin
    nanToNum select lerp addcmul addcdiv mulDivTangent sinh cosh safeInv smoothAbs safeDiv

rule_lemmas [Rounding α] {s : Shape} for floor ceil round trunc frac fmod remainder

rule_lemmas [InverseTrig α] {s : Shape} for atan asin acos atan2

rule_lemmas [Erf α] {s : Shape} for erf

rule_lemmas [Cbrt α] {s : Shape} for cbrt

rule_lemmas [NextAfter α] {s : Shape} for nextafter

rule_lemmas [Frexp α] {s : Shape} for frexp

rule_lemmas [FMA α] {s : Shape} for fma

rule_lemmas [ComplexFunctions α] {s : Shape} for complexPow

rule_lemmas
  /-- The rule of `Op.sqrt unclamped`: IEEE's root, with pullback `g / (2 |y|)` at the root `y`. -/
  | sqrt [Op.Capabilities α] {s : Shape} : Op.sqrt (s := s) .unclamped
  /-- The rule of `Op.sqrt clampNegative`: the root `y` of `max x 0`, with pullback and tangent `g
  / (2 y)` where `x > 0` and `0 * g` elsewhere. At a NaN `x` the root is a NaN and `0 * g` is a zero
  with the sign of a finite `g` and a NaN at an infinite or NaN `g`. -/
  | sqrt_clampNegative [Op.Capabilities α] {s : Shape} : Op.sqrt (s := s) .clampNegative
  /-- The rule of `Op.neg` at integer words: two's-complement negation. -/
  | neg_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.neg (s := s) (.integer signed width)
  /-- The rule of `Op.add` at integer words, wrapping. -/
  | add_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.add (s := s) (.integer signed width)
  /-- The rule of `Op.mul` at integer words, wrapping. -/
  | mul_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.mul (s := s) (.integer signed width)
  /-- The rule of `Op.maximum` at integer words: the larger word in the type's order. -/
  | maximum_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.maximum (s := s) (.integer signed width)
  /-- The rule of `Op.softplus` at the smooth tail. -/
  | softplus [Op.Capabilities α] {s : Shape} : Op.softplus (s := s)
  /-- The rule of `Op.softplus` at the linear tail. -/
  | softplus_linear [Op.Capabilities α] {s : Shape} : Op.softplus (s := s) .linear
  /-- The rule of `Op.sub` at integer words, wrapping. -/
  | sub_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.sub (s := s) (.integer signed width)
  /-- The rule of `Op.div .none`, true division, with the pullback `-(Context.mulDivSquare g x 1 y)`
  to the divisor. -/
  | div [Op.Capabilities α] {s : Shape} : Op.div (s := s) .none
  /-- The rule of `Op.div .trunc`, where the scalar has `Rounding`: the flooring division of `|a|`
  by `|b|` with the sign of `a / b` (`trunc (a / b)` over the reals,
  `Tensor.copysign_floorDivide_abs_real`), with zero pullbacks and a zero tangent, as PyTorch
  differentiates a rounded division. -/
  | div_trunc [Rounding α] {s : Shape} : Op.div (s := s) .trunc
  /-- The rule of `Op.div .floor`, where the scalar has `Rounding`: the flooring division
  `Tensor.floorDivide`, with zero pullbacks and a zero tangent. -/
  | div_floor [Rounding α] {s : Shape} : Op.div (s := s) .floor
  /-- `Op.div` has no rule at integer words for true division. -/
  | div_integer_eq_none [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.div (s := s) .none (.integer signed width)
  /-- The rule of `Op.minimum` at integer words: the smaller word in the type's order. -/
  | minimum_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.minimum (s := s) (.integer signed width)
  /-- The rule of `Op.clamp` at frozen scalar bounds on both sides. -/
  | clamp [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .both .frozen ties
  /-- The rule of `Op.clamp` at a frozen scalar lower bound. -/
  | clamp_below [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .below .frozen ties
  /-- The rule of `Op.clamp` at a frozen scalar upper bound. -/
  | clamp_above [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .above .frozen ties
  /-- The rule of `Op.clamp` at tensor bounds on both sides. -/
  | clamp_tensor [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .both .tensor ties
  /-- The rule of `Op.clamp` at a tensor lower bound. -/
  | clamp_below_tensor [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .below .tensor ties
  /-- The rule of `Op.clamp` at a tensor upper bound. -/
  | clamp_above_tensor [Op.Capabilities α] {s : Shape} {ties : Tensor.ClampTies} :
      Op.clamp (s := s) .above .tensor ties
  /-- The rule of `Op.remainder` at integer words: PyTorch's remainder, with the divisor's sign,
  after the check that no divisor is zero. -/
  | remainder_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} :
      Op.remainder (s := s) (.integer signed width)
  /-- The rule of `Op.select` at Booleans. -/
  | select_bool [Op.Capabilities α] {s : Shape} : Op.select (s := s) .bool
  /-- The rule of `Op.select` at integer words. -/
  | select_integer [Op.Capabilities α] {s : Shape} {signed : Bool} {width : Nat} :
      Op.select (s := s) (.integer signed width)
  /-- The rule of `Op.mulDiv`, with the pullback `-(Context.mulDivSquare g a b c)` to the divisor
  `c`. -/
  | mulDiv [Op.Capabilities α] {s : Shape} : Op.mulDiv (s := s)
  /-- The rule of `Op.mulDivJet`: the pullback to input `i` and the JVP are jets of the next order.
  -/
  | mulDivJet [Op.Capabilities α] {s : Shape} (k : Nat) (hk : 2 ≤ k) : Op.mulDivJet (s := s) k hk
  /-- The rule of `Op.gelu` at the tanh formula: `Tensor.gelu` and its pullback at `.tanh`. -/
  | gelu [Op.Capabilities α] {s : Shape} : Op.gelu (s := s) .tanh
  /-- The rule of `Op.gelu .none`, where the scalar has `Erf`: the exact GELU and its pullback. -/
  | gelu_none [Erf α] {s : Shape} : Op.gelu (s := s) .none
  /-- The rule of `Op.pow` with a frozen exponent. -/
  | pow [Op.Capabilities α] {s : Shape} : Op.pow (s := s)
  /-- The rule of `Op.pow` with a live exponent: the pullback to the exponent multiplies the seed by
  `x ^ y log x` (`Numeric.powerExponentBackward`), and the tangent adds that term at a nonzero
  direction of the exponent. -/
  | pow_live [Op.Capabilities α] {s : Shape} : Op.pow (s := s) .scalar .live
  /-- The rule of `Op.pow` at integer words, with either exponent role: PyTorch's integer power. -/
  | pow_integer [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape}
      {exponent : Op.PowExponent} : Op.pow (s := s) (.integer signed width) exponent
  /-- The rule of `Op.special orders f`, where the scalar has `Special`. -/
  | special [SpecialFunctions α] (orders : List ℕ) (f : SpecialFn orders.length) {s : Shape} :
      Op.special orders f (s := s)
  /-- The rule of `Op.complexUnary f`, where the scalar has `ComplexFunctions`. -/
  | complexUnary [ComplexFunctions α] (f : ComplexFn) {s : Shape} : Op.complexUnary f (s := s)

/-- The rule of `Op.div` at integer words in the modes `.trunc` and `.floor`: the quotient
`Word.div` in that mode, after the check that no divisor is zero. -/
theorem rule?_div_integer [Op.Capabilities α] {roundingMode : DivRounding} {signed : Bool}
    {width : Nat} {s : Shape} (h : roundingMode ≠ .none) :
    (Op.div (s := s) roundingMode (.integer signed width)).rule? (α := α) = some
      { forward := fun xs => (Tensor.zipWith (Word.div roundingMode signed) xs.1 xs.2.1, ())
        backward := fun _ _ => ((), (), ())
        validate := fun xs => Op.checkDivisors "div" xs.2.1 } := by
  cases roundingMode
  · exact absurd rfl h
  all_goals rfl

end Op

end TorchLean
