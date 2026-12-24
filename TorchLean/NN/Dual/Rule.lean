/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.NN.Op.Generate

/-!
# Dual numbers against the forward-mode rules

Running the forward of an operator's rule at the dual scalar `Dual α` on dual inputs gives, in the
tangents of its outputs, the operator's registered forward-mode rule `jvp?` at the scalar `α`.
`Port.dualize` pairs one input with its tangent: a value port becomes the dual tensor
`DualTensor.withTangents`, a frozen or detached port takes zero tangents (`Dual.ofPrimal`) and an
index, Boolean or integer port is passed unchanged. `Port.tangentOf` reads the tangent of one
output: `DualTensor.tangent` at a value port and `()` elsewhere. `Port.Values.dualize` and
`Port.Values.tangents` lift them to the inputs and outputs of a rule, and `Op.Rule.DualTangent`
states the agreement.

It holds for every scalar, as an equality of floating-point programs and not only over the reals,
at `sigmoid`, `tanh`, `exp`, `abs`, `sin`, `cos`, `log`, `detach`, `straightThrough`, `neg`, `add`,
`sub`, `mul` and `square` (`Op.dualTangent_sigmoid`, `Op.dualTangent_tanh`, `Op.dualTangent_exp`,
`Op.dualTangent_abs`, `Op.dualTangent_sin`, `Op.dualTangent_cos`, `Op.dualTangent_log`,
`Op.dualTangent_detach`, `Op.dualTangent_straightThrough`, `Op.dualTangent_neg`,
`Op.dualTangent_add`, `Op.dualTangent_sub`, `Op.dualTangent_mul` and `Op.dualTangent_square`,
declared by `dual_tangents` (`TorchLean.NN.Op.Generate`) from the list of operators, each by
comparing one entry of the two sides). The other arms are not covered here. At `relu`, `softplus`,
`silu`, `reciprocal` and `maximum` the dual instances compute the same derivative by a different
program (the dual quotient `1 / x` against `-x' / x / x`, the dual `max` against `reluDeriv`), so
the two agree only up to rounding or away from a kink; the remaining arms (reductions, movement,
linear algebra, convolution, normalization, attention, losses) carry tensor-level rules that this
file does not reduce.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace Port

variable {α : Type} [Storage α] [Context α]

/-- One input of a rule with its tangent, at the dual scalar: a value port pairs the two
(`DualTensor.withTangents`), a frozen or detached port takes zero tangents and an index, Boolean or
integer port is unchanged. -/
def dualize : (p : Port) → p.Carrier α → p.Tangent α → p.Carrier (Dual α)
  | ⟨.value, _⟩, x, dx => DualTensor.withTangents x dx
  | ⟨.frozen, _⟩, x, _ => Tensor.map Dual.ofPrimal x
  | ⟨.detached, _⟩, x, _ => Tensor.map Dual.ofPrimal x
  | ⟨.index _, _⟩, x, _ => x
  | ⟨.bool, _⟩, x, _ => x
  | ⟨.integer _ _, _⟩, x, _ => x

/-- The tangent of one output of a rule at the dual scalar: `DualTensor.tangent` at a value port,
`()` at the others. -/
def tangentOf : (p : Port) → p.Carrier (Dual α) → p.Tangent α
  | ⟨.value, _⟩, x => DualTensor.tangent x
  | ⟨.frozen, _⟩, _ => ()
  | ⟨.detached, _⟩, _ => ()
  | ⟨.index _, _⟩, _ => ()
  | ⟨.bool, _⟩, _ => ()
  | ⟨.integer _ _, _⟩, _ => ()

/-- The inputs of a rule with their tangents, at the dual scalar, port by port (`Port.dualize`). -/
def Values.dualize :
    (ports : List Port) → Port.Values α ports → Port.Tangents α ports → Port.Values (Dual α) ports
  | [], _, _ => ()
  | p :: ports, (x, xs), (dx, dxs) => (p.dualize x dx, Values.dualize ports xs dxs)

/-- The tangents of the outputs of a rule at the dual scalar, port by port (`Port.tangentOf`). -/
def Values.tangents : (ports : List Port) → Port.Values (Dual α) ports → Port.Tangents α ports
  | [], _ => ()
  | p :: ports, (x, xs) => (p.tangentOf x, Values.tangents ports xs)

end Port

/-- The rule `dual` at the dual scalar computes the forward-mode rule of `rule`: `rule` has a
`jvp?`, and the output tangents of `dual.forward` on the dualized inputs are that `jvp?`. -/
def Op.Rule.DualTangent {α : Type} [Storage α] [Context α] {ins outs : List Port}
    (dual : Op.Rule (Dual α) ins outs) (rule : Op.Rule α ins outs) : Prop :=
  ∃ jvp, rule.jvp? = some jvp ∧ ∀ xs dxs,
    Port.Values.tangents outs (dual.forward (Port.Values.dualize ins xs dxs)) = jvp xs dxs

namespace Op

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] [Op.Capabilities (Dual α)]

dual_tangents {s : Shape} for sigmoid tanh exp abs sin cos log detach straightThrough neg add sub
    mul square using DualTensor.tangent, DualTensor.withTangents, Tensor.sigmoidBackward,
    Tensor.tanhBackward, Tensor.squareBackward, Tensor.exp, Tensor.sin, Tensor.cos, Tensor.abs,
    Tensor.log, Tensor.neg, Tensor.sign, Tensor.detach, Algebraic.detach?, Tensor.straightThrough,
    Algebraic.straightThrough?, Algebraic.square, Dual.ofPrimal

end Op

end TorchLean
