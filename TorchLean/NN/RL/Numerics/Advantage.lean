/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Numerics.Returns
public import TorchLean.Tensor.LinearAlgebra.Algorithms

/-!
# Checked TD Residuals

This module holds the TD residual on top of the checked discounted backup, in any configured
FloatLib binary format. It is the `RL.LabelledArithmetic` program that also defines
`RL.tdResidual`, run in the checked arithmetic `arithmeticWithSub`, so it performs the same
operations in the same order and checks every result.

The residual is the TD error (6.5) of Sutton and Barto. In an IEEE format,
`RL.Checked.toReal_of_tdResidual` gives the real value of a successful residual with each operation
rounded once.

## Main declarations

* `arithmeticWithSub`: the checked arithmetic with the difference.
* `tdResidual` and `tdResidual_eq_ok`: the checked TD residual, and the finiteness and
  `TorchLean.RL.tdResidual` equation of a successful run.

Reference: Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
Section 6.1, eq. (6.5): http://incompleteideas.net/book/the-book-2nd.html
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)

namespace TorchLean
namespace RL
namespace Checked

open TorchLean.Tensor
open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The checked `arithmetic` with the difference `sub`. -/
def arithmeticWithSub
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    [ExecFloat.Sub (Configured.Family format code plan)] :
    RL.LabelledArithmetic.WithSub (Except String) Value Value :=
  { arithmetic with sub := fun routine operation => sub s!"{routine}/{operation}" }

/--
Checked TD residual / Bellman error: `RL.tdResidual` in the checked arithmetic, the checked backup
of `nextValue` minus a checked `value`.
-/
def tdResidual
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    [ExecFloat.Sub (Configured.Family format code plan)]
    (value reward gamma nextValue : Value) (done : Bool) :
    Except String Value :=
  arithmeticWithSub.tdResidual "tdResidual" value reward gamma nextValue done

/--
If the checked TD residual of any routine returns `.ok out`, then:

- the values computed by the checked discounted backup are finite,
- the value and the final subtraction are finite, and
- `out` agrees with the spec-layer `tdResidual` formula.

The theorem extends `discountedBackup_eq_ok` from the backup to the residual. `tdResidual` is the
routine `"tdResidual"`, and each step of the checked `gae` runs the routine `"gae"`.
-/
theorem tdResidual_eq_ok
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    [ExecFloat.Sub (Configured.Family format code plan)]
    {routine : String} (value reward gamma nextValue : Value) (done : Bool) (out : Value)
    (h : arithmeticWithSub.tdResidual routine value reward gamma nextValue done = .ok out) :
    (if done then Binary.isFinite reward = true
      else Binary.isFinite (ExecFloat.mul gamma nextValue) = true ∧
        Binary.isFinite (ExecFloat.add reward (ExecFloat.mul gamma nextValue)) = true) ∧
      Binary.isFinite value = true ∧
      Binary.isFinite
          (ExecFloat.sub (RL.discountedBackup (α := Value) reward gamma nextValue done) value) =
        true ∧
      out = RL.tdResidual (α := Value) value reward gamma nextValue done := by
  have hdef : arithmeticWithSub.tdResidual routine value reward gamma nextValue done =
      arithmetic.discountedBackup routine reward gamma nextValue done >>= fun target =>
        arithmetic.check routine "value" value >>= fun value =>
          arithmeticWithSub.sub routine "sub(target,value)" target value := rfl
  rw [hdef] at h
  cases htarget : arithmetic.discountedBackup routine reward gamma nextValue done with
  | error e =>
      simp [htarget, Bind.bind, Except.bind] at h
  | ok target =>
      rw [htarget] at h
      have hval : Binary.isFinite value = true := by
        cases hf : Binary.isFinite value with
        | true => rfl
        | false =>
            simp [arithmetic, requireFinite, Except.map, Bind.bind, Except.bind, hf] at h
      have hsub : arithmeticWithSub.sub routine "sub(target,value)" target value = .ok out := by
        simpa [arithmetic, requireFinite, Except.map, Bind.bind, Except.bind, hval] using h
      obtain ⟨hbackup, htargetEq⟩ :=
        discountedBackup_eq_ok
          (reward := reward) (gamma := gamma) (bootstrap := nextValue) (done := done)
          (out := target) htarget
      set out0 : Value := ExecFloat.sub target value
      have hout0 : Binary.isFinite out0 = true := by
        cases hf : Binary.isFinite out0 with
        | true => rfl
        | false => simp [arithmeticWithSub, sub, requireFinite, Except.map, out0, hf] at hsub
      have hout : out = out0 := by
        have : arithmeticWithSub.sub routine "sub(target,value)" target value = .ok out0 := by
          simp [arithmeticWithSub, sub, requireFinite, Except.map, out0, hout0]
        exact Except.ok.inj (hsub.symm.trans this)
      refine ⟨hbackup, hval, ?_, ?_⟩
      · simpa [out0, htargetEq] using hout0
      · rw [hout, RL.tdResidual, ← htargetEq]
        rfl


end Checked
end RL
end TorchLean
