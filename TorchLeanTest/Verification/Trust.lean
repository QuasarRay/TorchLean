/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.Tensor.Arithmetic
import TorchLean.Tensor.Trust

/-!
# `@[trusted]` takes a reason of its list and resolves its function

`@[trusted]` refuses a reason that is not a constructor of `TorchLean.Trust.Reason`. A function
that the declaring module cannot see is recorded with that module's namespace and open
declarations, and `Entry.resolve` finds it later in the namespace it was written in: the entry of
`LibTorch.Buffer.abs` names `Tensor.abs`, which resolves to `TorchLean.Tensor.abs`. A name that
resolves to no declaration is an error.
-/

namespace TorchLeanTest.Verification.Trust

/--
error: trusted: the reason nonsense is not one of [host,
 device,
 generated,
 transfer,
 runtime,
 replay,
 system,
 evaluator] (TorchLean.Trust.Reason)
-/
#guard_msgs in
/-- A declaration with a reason that is not one. -/
@[trusted nonsense] def refused : Nat := 0

open Lean TorchLean.Trust in
run_meta do
  let env ← getEnv
  let resolvesTo (entry : Entry) (name : Name) : Bool :=
    match entry.resolve env with
    | .ok (some found) => found == name
    | _ => false
  let some entry := trustedAttr.getParam? env ``TorchLean.LibTorch.Buffer.abs |
    throwError "Buffer.abs has no @[trusted]"
  unless entry.reason == .device && resolvesTo entry ``TorchLean.Tensor.abs do
    throwError "Buffer.abs: not the reason device and the function TorchLean.Tensor.abs"
  let deferred : Entry :=
    { reason := .device, function? := some `Tensor.abs, resolved := false,
      scope := `TorchLean.LibTorch.Buffer }
  unless resolvesTo deferred ``TorchLean.Tensor.abs do
    throwError "a deferred name does not resolve in its namespace"
  if (({ deferred with function? := some `Tensor.noSuchFunction } : Entry).resolve env).toBool then
    throwError "a name of no declaration resolves"

end TorchLeanTest.Verification.Trust
