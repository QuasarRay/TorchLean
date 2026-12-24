/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Tape
public import TorchLean.NN.Backend.Profile
public import TorchLean.Tensor.Options.Words
public import TorchLean.Tensor.SomeTensor

/-!
# Torch Runtime Types

Public handles and options shared by the Torch runtime: the run's `Session.Config` (backend and
its device, seed, and the mixed precision formats `Precision`), tensor references and parameters.
A precision is written as FloatLib's name of its format, as `mixed := some bfloat16`, with the
format opened by name (`plain_options`).
This module is a front end that selects a backend: `Session.Config.planOp` selects an operator's
backend capsule through the profile, so this module imports the backend registry, LibTorch CUDA
table included, and a session on the GPU holds the CUDA tape's buffers (`LibTorch.SomeBuffer`).
-/


@[expose] public section

namespace TorchLean

open TorchLean.Tensor

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat) in
/-- A precision is written as FloatLib's name of its format, `binary32`, `binary64`, `binary16`
or `bfloat16` (`Precision.format`), which the configuration file opens by name, as
`open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary32)`. -/
plain_options Precision where
  | FloatFormat.binary32 => .binary32
  | FloatFormat.binary64 => .binary64
  | FloatFormat.binary16 => .binary16
  | FloatFormat.bfloat16 => .bfloat16

/--
Configuration of the Torch-style front-end for one run.

PyTorch comparison: these are approximately session/global settings, such as the requested
execution device and the run's seed.
-/
structure Session.Config where
  /--
  The backend the run executes on, and so its device (`Session.Config.device`). Ordinary callers
  name a device, `backend := cuda` for example, and run its maintained profile. Advanced callers
  name a complete profile, `backend := profile`, that chooses provider preference, assurance
  policy, VJP ownership, target availability and implementation tables together, and the device
  of its policy.
  -/
  backend : Backend.Selection := .maintained .cpu
  /--
  Global deterministic seed for runtime randomness.

  TorchLean keeps the semantic core pure and seed-threaded (JAX-style), so user code threads this
  seed into model initialization (per-layer init keys), dataset shuffles and sampling, and
  session-level RNG state such as dropout.

  PyTorch analogue: `torch.manual_seed(seed)`.
  -/
  seed : Nat := 0
  /--
  Capsules this run rejects in addition to those its profile rejects
  (`Backend.Availability.refused`), each with its reason. When a CUDA session opens it appends the
  capsules rejected by its backend's admission record (`Backend.Admission.current`), so an operator
  whose native capsule failed its checks on that backend runs on another capsule, such as its
  generated one, or fails to select and reports the reason.
  -/
  refused : Array Backend.Refusal := #[]
  /-- Print the first accepted selection of each backend capsule name in an eager session. -/
  showBackend : Bool := false
  /--
  Use deterministic CUDA kernels for the whole process, rejecting operations that have none: cuDNN's
  fastest convolution gradients, for example, add with atomics, so their bits change from run to
  run. The setting is process-wide and stays on once a trainer turns it on.
  PyTorch analogue: `torch.use_deterministic_algorithms(True)`.
  -/
  deterministic : Bool := false
  /-- Compute matrix products on CUDA with the reproducible kernel
  (`FloatLib.Numerics.BlockedDot.kernelEntry`) instead of cuBLAS. A finite or infinite
  entry then has the same bits whatever the shape of the call, on devices whose fused multiply-add
  and addition are IEEE 754's; a NaN entry is a NaN in every shape, but its sign and payload may
  differ (`LibTorch.setReproducibleMatmul`). It supports binary32 and binary64. The kernel choice
  is process-wide: a session selects its own before each of its recordings
  (`Session.Config.selectKernel`), and a recorded node's value and pullback keep the choice of its
  recording, so sessions with different choices can take turns, but must not record at once. -/
  reproducibleMatmul : Bool := false
  /-- Compute convolutions on CUDA as matrix products of their windows and kernels
  (`LibTorch.ConvWindows`) instead of cuDNN's convolution, with `reproducibleMatmul`, which it
  needs: every sum of a convolution and of its cotangents over input features, kernel cells and
  output features is then a sum of the reproducible kernel, and an input entry adds the cotangents
  of its windows in the order of the kernel offsets. The windows hold the input once per kernel
  cell. The choice is process-wide and selected like `reproducibleMatmul`'s. -/
  reproducibleConv : Bool := false
  /--
  Run the native calls of each CUDA training step's samples and their mean as CUDA graphs after
  the first step of a batch size (`LibTorch.Replay`): the same kernels on inputs with the same
  bits, launched together rather than one by one. On by default: a step whose shapes repeat is
  recorded once and replayed, and `replay := false` runs every step eagerly. A step whose calls
  differ from the recorded ones, or that reaches anything the replay does not know, runs as usual
  from there, and a replay that fails twice in a row stops, so whatever cannot be recorded stays
  eager. Replayed results are the eager ones, bit for bit, provided each captured kernel computes
  in its graph what it computes launched alone: the replay is trusted native code, not proved
  (`docs/TRUST_BOUNDARIES.md`). The first replay of every capture runs its calls again one by one
  and compares every value it keeps, on by default (`LibTorch.Replay.setCheck`,
  `TORCHLEAN_REPLAY_CHECK=0` turns it off), so a capture that differs is dropped and the step runs
  eagerly; `TorchLeanTest.CUDA.Steps` and `TorchLeanTest.CUDA.Replay` check on each build that
  training with replays gives the parameter and loss bits of training with `replay := false`.

  Effects and resources (`ScalarTrainer.step`): a replayed step whose guards did not come out as
  recorded records its samples again, so the Lean code of the forward and the loss can run twice
  in a step. A model whose forward updates buffers, such as BatchNorm's running statistics, runs
  its updates inside the replayed region, which notes each write and undoes them before a step
  records again, so each update runs once a step (`Session.endRegionWrites`); an update handed to a
  buffer sink (`Session.State.bufferSink`) stops the replay, and that step and the later ones run
  without one (`Session.noteBufferUpdate`). A trainer keeps the graphs and device values of at
  most `ScalarTrainer.Replays.capacity` replays, one for each batch size, for whether the loss is
  read and for the form of the value inputs (`ScalarTrainer.Inputs`), and of fewer when
  `replayBytes?` bounds their memory. On the CPU the option has no effect.
  -/
  replay : Bool := true
  /--
  A bound on the device memory that a trainer's replays hold together, in bytes
  (`LibTorch.Replay.Stats.deviceBytes`), 1 GiB by default: after each step the trainer drops the
  replays used longest ago while those it keeps hold more, but never the replay of the step just
  run. With `none` only their number is bounded (`ScalarTrainer.Replays.capacity`).
  -/
  replayBytes? : Option Nat := some (2 ^ 30)
  /--
  Mixed precision on CUDA: the format every operation of the forward and backward passes computes
  in, for example `mixed := some bfloat16` over a binary32 run. The run's own format stays the
  master format of the parameters, the optimizer state, the sum of the samples' gradients, and the
  update.

  Each sample of a step is recorded with every parameter rounded once from the master format to
  the compute format; its inputs, constants, random tensors and backward seed are uploaded in the
  compute format, and every tape operation runs in it. The sample's parameter gradients are then
  converted to the master format, exactly, before they are added, and the native optimizer updates
  in the master format. Losses, predictions and BatchNorm statistics read back convert to the
  master format.

  The compute format must be narrower than the master format: `binary16` or `bfloat16` under a
  `binary32` or `binary64` master, or `binary32` under a `binary64` master. Mixed precision needs
  CUDA, `native`
  arithmetic and eager execution, and a 16-bit compute format excludes the reproducible matrix
  product. SOAP runs, since every optimizer updates in the master format.
  -/
  mixed : Option Precision := none
  /--
  Static loss scaling on CUDA, typically with `mixed := some binary16`: each sample's backward
  seed is multiplied by `lossScale`, and its gradients are divided by it after the conversion to
  the master format. With a power of two such as `1024`, the multiplication and the division are
  exact unless a result overflows or loses bits in the subnormal range. A static scale detects
  neither case: a scaled gradient can overflow, or an unscaled one underflow, silently.
  -/
  lossScale : Float := 1
deriving Repr

namespace Session.Config

/-- The device the run executes on: that of its backend's profile (`Backend.Selection.device`). -/
def device (config : Config) : Backend.Device :=
  config.backend.device

/-- The tape dtype of mixed precision's compute format, if `mixed` selects one. -/
def computeDType? (config : Config) : Option LibTorch.DType :=
  config.mixed.map Precision.dtype

end Session.Config

namespace Backend.Profile

/-- Explain why a profile has no implementation table for its selected device. -/
def unsupportedMessage (profile : Backend.Profile) : String :=
  s!"backend profile `{profile.name}` has no implementation for device " ++
    s!"`{profile.policy.device.cliName}`"

end Backend.Profile

namespace Session.Config

/-- Whether the run's tensors are LibTorch's, on CUDA or, under `libTorch`, on the CPU. What the
options and the session's functions say of CUDA holds for `libTorch` too, except where they name
its replays or its device memory. -/
def usesLibTorch (config : Config) : Bool :=
  config.device != .cpu

/-- Reject a backend profile with no implementation table for its device. -/
def validateDevice (config : Config) : Except String Unit := do
  let profile := config.backend.profile
  if profile.isDeviceImplemented then
    pure ()
  else
    throw <| Backend.Profile.unsupportedMessage profile

/-- Reject the reproducible matrix product on CUDA with a 16-bit format: the tape dtype `storage`
of the session's scalar (`TensorTransfer.dtype?`) or mixed precision's compute format. The product
supports binary32 and binary64, and its native entry ends the process on the others
(`LibTorch.Buffer.withMatmulSource`), so session creation rejects them. -/
def validateReproducibleMatmul (config : Config) (storage : Option LibTorch.DType) :
    Except String Unit := do
  let sixteenBit := fun (dtype : LibTorch.DType) => dtype == .float16 || dtype == .bfloat16
  if config.usesLibTorch && config.reproducibleMatmul &&
      (storage.any sixteenBit || config.computeDType?.any sixteenBit) then
    throw "the reproducible matrix product supports binary32 and binary64, not binary16 or \
      bfloat16: compute in binary32 or binary64, or set reproducibleMatmul := false"

/-- Run `action`, work of a run with these options, with a device of its backend selected for the
calling thread, where LibTorch makes buffers from host data (`LibTorch.withRuntime`): the CPU under
`libTorch`, a CUDA device under `cuda`. On the CPU tape it is `action`. The functions of a session,
of a trainer and of a module run their LibTorch work in it, so sessions of different backends can
take turns in one process. -/
def withRuntime {β : Type} (config : Config) (action : IO β) : IO β :=
  if config.usesLibTorch then
    LibTorch.withRuntime (host := config.device == .libTorch) action
  else action

/-- Validate both the named device and the linked native runtime before executing user code
(`LibTorch.requireNativeRuntime`). -/
def validateForExecution (config : Config) : IO Unit := do
  match config.validateDevice with
  | .ok () => pure ()
  | .error msg => throw <| IO.userError msg
  if config.computeDType?.isSome && !config.usesLibTorch then
    throw <| IO.userError "mixed precision needs CUDA: set backend := cuda, or mixed := none"
  unless config.lossScale.isFinite && 0 < config.lossScale do
    throw <| IO.userError "the loss scale must be finite and positive"
  if config.lossScale != 1 && !config.usesLibTorch then
    throw <| IO.userError "loss scaling applies to CUDA training only: set backend := cuda, or \
      lossScale := 1"
  if config.reproducibleConv && !config.reproducibleMatmul then
    throw <| IO.userError "reproducibleConv computes convolutions with the reproducible matrix \
      product: set reproducibleMatmul := true too, or reproducibleConv := false"
  match config.device with
  | .cpu => pure ()
  | device => LibTorch.requireNativeRuntime (host := device == .libTorch)

/-- Validate `config` for a session whose scalar has the tape dtype `storage`
(`TensorTransfer.dtype?`): `validateReproducibleMatmul`, then `validateForExecution`, each failure
reported as the session's (`torch eager session: …`). `Session.create` runs it, and
`Init.Source.toParam` before it fills a parameter on the device. -/
def validateForSession (config : Config) (storage : Option LibTorch.DType) : IO Unit := do
  try
    IO.ofExcept <| config.validateReproducibleMatmul storage
    config.validateForExecution
  catch e =>
    throw <| IO.userError s!"torch eager session: {e.toString}"

/-- Effective backend-contract profile: the backend's profile with the run's rejected capsules
(`refused`) added.
With gradients off (`gradEnabled := false`, as in inference) the policy's VJP mode is `.none`,
because no operation needs a VJP. -/
def effectiveBackendProfile (config : Config) (gradEnabled : Bool := true) : Backend.Profile :=
  let profile := config.backend.profile
  let profile := { profile with availability :=
    { profile.availability with refused := profile.availability.refused ++ config.refused } }
  if gradEnabled then
    profile
  else
    { profile with policy := { profile.policy with vjpMode := .none } }

/-- Why `op` may have no selectable capsule: the recorded reason for each rejected capsule that
the profile's tables offer for it, and on CUDA a note when no CUDA table offers one. The note
names the order site of an operator that adds in an order other than the left fold when a CUDA
table offers the operator at the left fold (`Op.withLeftFold`), and otherwise says that no CUDA
table has an entry for it. Empty when neither applies. -/
def refusalNote (config : Config) {ins outs : List Port} (op : Op ins outs)
    (gradEnabled : Bool := true) : String :=
  let profile := config.effectiveBackendProfile gradEnabled
  let candidates := Backend.Implementation.candidates profile.implementations op
  let refused := candidates.filterMap fun c => profile.availability.refusal? c.name
  let notes := refused.toList.map fun r => s!"; `{r.capsule}` is refused: {r.reason}"
  let missing :=
    let device := profile.policy.device
    if device != .cpu && !candidates.any (·.device == device) then
      let onCudaAtLeftFold :=
        (Backend.Implementation.candidates profile.implementations op.withLeftFold).any
          (·.device == device)
      match (op.orders.find? (·.2 != .leftFold)).filter fun _ => onCudaAtLeftFold with
      | some (site, _) =>
        s!"; no CUDA table implements it: `{op.tag}` adds its {site} in an order other than " ++
          "the left fold, and the LibTorch entries, which add in ATen's order, are offered at " ++
          "the left fold only"
      | none =>
        "; no CUDA table implements it: `LibTorch.OpKernel.ofOp` has no entry for it and " ++
          "`LibTorch.OpKernel.generated` none either, since its rule needs more than the " ++
          "kernel language's arithmetic, comparisons and selections"
    else ""
  String.join notes ++ missing

/-- Select the backend capsule for one registered operator, attributes included, and check that the
profile's policy accepts it. -/
def planOp (config : Config) {ins outs : List Port} (op : Op ins outs)
    (gradEnabled : Bool := true) : Except String Backend.AcceptedKernel := do
  let profile := config.effectiveBackendProfile gradEnabled
  let plan ← profile.planOps #[⟨ins, outs, op⟩]
  let tag := op.tag
  match plan.kernels[0]? with
  | some k =>
      match k.accept profile.policy with
      | .error failures =>
          .error s!"backend profile {profile.name} rejected `{tag}`: {repr failures}"
      | .ok accepted => .ok accepted
  | none =>
      .error s!"backend profile {profile.name} returned no capsule for {tag}"

end Session.Config

end TorchLean

namespace TorchLean

open TorchLean.Tensor

/-- Runtime identity attached to a session-owned handle.

`owner` is a process-unique session id. The stored `generation` distinguishes recording phases
within one session.
-/
structure RefIdentity where
  /-- Process-unique owner id allocated when the session is created. -/
  owner : Nat
  /-- Generation observed when the handle was created. -/
  generation : Nat

instance : Repr RefIdentity where
  reprPrec identity _ := s!"RefIdentity(generation={identity.generation})"

namespace RefIdentity

/-- The next owner id that `freshOwner` hands out, behind a mutex. -/
initialize ownerCounter : Std.Mutex Nat ← Std.Mutex.new 0

/-- Allocate a process-unique owner id, serializing concurrent session creation. -/
def freshOwner : IO Nat :=
  ownerCounter.atomically do
    let owner ← get
    set (owner + 1)
    pure owner

/-- Reject an unowned handle, a foreign session, or an earlier recording phase, in that order. -/
def validate (expectedOwner : Nat) (expectedGeneration : IO.Ref Nat)
    (identity? : Option RefIdentity)
    (kind : String := "reference") : IO Unit := do
  let some identity := identity?
    | throw <| IO.userError s!"torch: {kind} has no session owner"
  unless expectedOwner == identity.owner do
    throw <| IO.userError s!"torch: {kind} belongs to a different session"
  let currentGeneration ← expectedGeneration.get
  if identity.generation != currentGeneration then
    throw <| IO.userError <|
      s!"torch: stale {kind} from generation {identity.generation}; current generation is " ++
        s!"{currentGeneration} (resetTape invalidates recorded references)"

end RefIdentity

/--
Opaque handle to a tensor value in the current execution context.

The identifier refers to a leaf or node in the owning eager tape or typed graph recorder. Runtime
validation checks both owner identity and recording generation before the id is used. The phantom
shape index `s` turns shape mismatches into type errors.
-/
structure TensorRef (α : Type) (s : Shape) where
  /-- Node/leaf identifier in the owning session tape. -/
  id : Nat
  /-- Owning session and recording generation. Only uncommitted internal handles leave it `none`. -/
  identity? : Option RefIdentity := none

/-- A handle prints as its fields, `{ id := 3, identity? := none }`: its element type and shape are
only indices, so printing needs no `Repr` of them. -/
instance {α : Type} {s : Shape} : Repr (TensorRef α s) where
  reprPrec ref _ := "{ id := " ++ repr ref.id ++ ", identity? := " ++ repr ref.identity? ++ " }"

/-- A handle with the shape that indexes its type, for a collection of handles of several shapes,
such as a program's outputs or the leaves whose gradients a caller reads. -/
abbrev SomeTensorRef (α : Type) := (s : Shape) × TensorRef α s

/-- Where the current value of a parameter of shape `s` is (`Param.residency`). Every write of a
parameter replaces its residency as a whole, so a value, its device copy and their currency cannot
disagree. -/
inductive Param.Residency (α : Type) [Storage α] (s : Shape) where
  /-- No value yet: a deferred parameter without initial values, until a caller installs a device
  value (`Param.setCUDAValue`) or a provider (`Param.setProvider`). -/
  | empty
  /-- Initial values not yet converted to `α` or uploaded: the initializer's binary64 entries, which
  the first upload sends to the device as `α`'s native dtype and the first host read converts
  (`TensorTransfer.ofFloatTensor`). -/
  | source (values : Tensor Float s)
  /-- The host tensor is current. `mirror?` is a device copy of it: the eager CUDA trainer keeps
  one between steps, so repeated forward passes reuse the buffer and skip the upload. -/
  | host (value : Tensor α s) (mirror? : Option LibTorch.Buffer)
  /-- The device buffer is current and the host holds no current copy: a CUDA optimizer step, an
  installed device value or the first upload of `source` wrote it. A readback (`Param.syncToHost`)
  copies it to the host. -/
  | device (buffer : LibTorch.Buffer)
  /-- The value is the device buffer that `fetch` produces, of shape `s` on the selected device, for
  a parameter whose value its owner holds elsewhere (`Param.setProvider`). The parameter keeps no
  copy of the buffer. `host?` is the host copy a readback cached; the owner drops it by installing
  the provider again after it changes the value. -/
  | provider (fetch : IO LibTorch.SomeBuffer) (host? : Option (Tensor α s))

namespace Param.Residency

variable {α : Type} [Storage α] {s : Shape}

/-- The current host value, when the host holds one. -/
def host? : Residency α s → Option (Tensor α s)
  | .host value _ => some value
  | .provider _ host? => host?
  | _ => none

/-- The device buffer of a parameter: its current device value, or the device copy of its current
host value. A provider's buffer is not held. -/
def buffer? : Residency α s → Option LibTorch.Buffer
  | .host _ mirror? => mirror?
  | .device buffer => some buffer
  | _ => none

/-- The residency after writing the host value `v`: the device copy and the provider are dropped. -/
def setHost (v : Tensor α s) (_ : Residency α s) : Residency α s := .host v none

/-- The residency after installing the device value `buffer`, whatever held the value before. -/
def setDevice (buffer : LibTorch.Buffer) (_ : Residency α s) : Residency α s := .device buffer

/-- The residency after making `fetch` the provider: a cached host copy is dropped. -/
def setProvider (fetch : IO LibTorch.SomeBuffer) (_ : Residency α s) : Residency α s :=
  .provider fetch none

/-- The residency after an upload of a current host value, or of the source, made `buffer` its
device copy. A provider's buffer is not kept, and a device value is unchanged. -/
def uploaded (buffer : LibTorch.Buffer) : Residency α s → Residency α s
  | .host value _ => .host value (some buffer)
  | .source _ => .device buffer
  | r => r

/-- The residency after a readback put the current value `v` on the host. -/
def synced (v : Tensor α s) : Residency α s → Residency α s
  | .device buffer => .host v (some buffer)
  | .provider fetch _ => .provider fetch (some v)
  | _ => .host v none

end Param.Residency

/--
Trainable parameter: a mutable tensor value plus metadata.

PyTorch comparison: analogous to `torch.nn.Parameter`, except the parameter becomes part of the
autograd graph only when a session records it with `use`.

The parameter's identity is its one cell `residency`: two parameters that share the cell are the
same storage (`Param.Cells`), and equal values or names do not make separately created parameters
aliases.
-/
structure Param (α : Type) [Storage α] (s : Shape) where
  /-- Optional user-facing name for logging/debugging. -/
  name : Option String := none
  /-- Where the current value is: on the host, on the device, as unconverted initial values or as
  an owner's provider. -/
  residency : IO.Ref (Param.Residency α s)
  /-- Whether this parameter receives accumulated gradients and optimizer updates. -/
  requiresGrad : Bool := true

/-- A parameter whose current value is `initial` on the host, with no device copy. -/
def Param.create {α : Type} [Storage α] {shape : Shape}
    (initial : Tensor α shape) (name : Option String := none) (requiresGrad : Bool := true) :
    IO (Param α shape) := do
  pure { name, residency := ← IO.mkRef (.host initial none), requiresGrad }

/-- A parameter without a host or device value yet: its value is `source`, converted when first
read and uploaded when first used on a device, or, without a source, the device value a caller
installs before using it (`Param.setCUDAValue`) or the one a provider produces
(`Param.setProvider`). -/
def Param.createDeferred {α : Type} [Storage α] {shape : Shape}
    (source : Option (Tensor Float shape)) (name : Option String := none)
    (requiresGrad : Bool := true) : IO (Param α shape) := do
  let residency := match source with
    | some values => .source values
    | none => .empty
  pure { name, residency := ← IO.mkRef residency, requiresGrad }

/-- Whether the host holds the current value of a parameter. -/
def Param.hostCurrent {α : Type} [Storage α] {shape : Shape} (p : Param α shape) : IO Bool :=
  return (← p.residency.get).host?.isSome

/-- The current host value of a parameter. A parameter whose current value is on its device, or
not converted yet, is an error here: callers that may follow a device update synchronize first
(`Param.syncToHost`). -/
def Param.getHostValue {α : Type} [Storage α] {shape : Shape} (p : Param α shape) :
    IO (Tensor α shape) := do
  match (← p.residency.get).host? with
  | some value => pure value
  | none =>
    throw (IO.userError
      "torch: this parameter has no current host value; synchronize it from its device first")

/--
A parameter whose shape is a runtime value.

Session code stores parameters of different shapes in one `HashMap` keyed by leaf id, which the
optimizer steps read. Every access goes through the parameter's own operations.
-/
structure SomeParam (α : Type) [Storage α] where
  /-- Runtime shape of the parameter. -/
  shape : Shape
  /-- The parameter. -/
  param : Param α shape

namespace SomeParam

variable {α : Type} [Storage α]

/-- Erase the shape of a parameter. -/
def ofParam {s : Shape} (p : Param α s) : SomeParam α := ⟨s, p⟩

/-- Whether the parameter receives optimizer updates. -/
def requiresGrad (p : SomeParam α) : Bool := p.param.requiresGrad

end SomeParam
end TorchLean
