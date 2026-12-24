/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.ParamList
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.ScalarTrainer

/-!
# Recording Trainer Inputs

Keep parameter leaves in pack order so backward gradients and native optimizer state use
the same keys on every forward pass.
-/

public section

namespace TorchLean

open TorchLean.Tensor

/-- Read one tensor per recorded reference, in reference order. -/
def RefList.read {α : Type} [Storage α]
    (read : {s : Shape} → TensorRef α s → IO (Tensor α s)) :
    {ss : List Shape} → Pack (TensorRef α) ss → IO (TensorPack α ss)
  | .nil, .nil => pure .nil
  | _ :: _, .cons ref refs => do
      let value ← read ref
      pure (.cons value (← RefList.read read refs))

/-- Read parameter gradients in the same order as the recorded references. -/
def RefList.grads {α : Type} [Storage α] {ss : List Shape}
    (gradients : Array (SomeTensor α)) (refs : Pack (TensorRef α) ss) :
    IO (TensorPack α ss) :=
  read (fun {s} ref => Session.grad (α := α) (sh := s) gradients ref) refs

/-- Record parameter leaves in pack order, preserving each parameter's gradient setting.
`compute := false` keeps the master values in a mixed-precision session (`Session.use`). -/
def ParamList.use {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    {ss : List Shape} → ParamList α ss → (compute : Bool := true) →
      SessionM α (Pack (TensorRef α) ss)
  | .nil, .nil, _ => pure .nil
  | s :: ss, .cons parameter parameters, compute => fun session => do
      let ref ← Session.use (α := α) (sh := s) session parameter compute
      let refs ← use (α := α) (ss := ss) parameters compute session
      pure (.cons ref refs)

/-- Record inputs as tape leaves in pack order, each with `record`. -/
def Session.recordPack {α : Type} [Storage α] {F : Shape → Type}
    (record : {s : Shape} → Session α → F s → IO (TensorRef α s)) :
    {ss : List Shape} → Pack F ss → SessionM α (Pack (TensorRef α) ss)
  | .nil, .nil => pure .nil
  | _ :: ss, .cons input inputs => fun session => do
      let ref ← record session input
      let refs ← recordPack record (ss := ss) inputs session
      pure (.cons ref refs)

/-- Record input tensors as tape leaves in pack order (`Session.input`, with `resident`). -/
def Session.inputPack {α : Type} [Storage α] [Context α] [TensorTransfer α] {ss : List Shape}
    (inputs : TensorPack α ss) (resident : Bool := false) : SessionM α (Pack (TensorRef α) ss) :=
  Session.recordPack (fun session input => Session.input session input (resident := resident))
    inputs

/-- Record the value inputs of a trainer's sample as tape leaves in pack order: tensors in `α` with
`Session.input`, binary64 tensors with `Session.inputBinary64`, both looked up by their host arrays
in the device cache on CUDA (`resident := true`), so a sample given again as the same tensors is not
uploaded again, and kept values with `Session.record`, which uploads nothing. -/
def Session.inputsPack {α : Type} [Storage α] [Context α] [TensorTransfer α] {ss : List Shape} :
    ScalarTrainer.Inputs α ss → SessionM α (Pack (TensorRef α) ss)
  | .values inputs => Session.inputPack inputs (resident := true)
  | .binary64 inputs =>
      Session.recordPack
        (fun session input => Session.inputBinary64 session input (resident := true)) inputs
  | .stored inputs => Session.recordPack (fun session input => Session.record session input) inputs

end TorchLean
