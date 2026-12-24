/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Roundoff.Analysis.Coverage
public import TorchLean.Verify.Roundoff.Analysis.Rules.NativeSlope -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.NativeErf -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the activations of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the rules of the native recovered slope (`Analysis/Rules/NativeSlope.lean`), which read
the slope that the native backward of `Op.silu` and of the tanh `Op.gelu` recovers with
`enclosedSlope?`, and those of the native error function (`Analysis/Rules/NativeErf.lean`), which
read the native forward and backward of the exact `Op.gelu .none`.
-/

public section

namespace TorchLean

#roundoff_coverage
  elementwise := Op.relu, Op.softplus, Op.silu, Op.elu, Op.leakyReLU, Op.gelu

end TorchLean
