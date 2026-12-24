/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Capture
import TorchLean.Tensor.Trust

/-!
# Tracers

The tracers a `Device` can have (`Device.tracer`), for captures under `Settings.kernels`:

- `Tracer.library path` is the tracer of a shared library with the exports of
  `csrc/cupti/tracer.c` (`torchlean_trace_start`, `_take`, `_free`, `_stop`, `_error`, `_name`),
  loaded by `csrc/cupti/loader.c` the first time a capture starts it, and read with `parseTrace`.
  TorchLean's LibTorch layer gives its device the CUDA tracer, `csrc/cupti/tracer.c` built on
  CUPTI (`Profiler.cudaTracer`); a library for another device plugs in with the same exports.
  One process loads one tracer library.
- `Tracer.host` times host work: a host backend runs each of its kernels through `hostKernel`,
  which records the kernel's host interval, on the calling thread, as work the calling thread
  queued when the kernel started. It is the tracer of a device whose kernels run on the host, and
  the test of `TorchLeanTest.Profiler` runs a capture with it.

Nothing here runs unless a capture asks for kernels: `hostKernel` reads one native word when no
capture is in progress (`anyActive`), and the loader opens no library until `Tracer.library`
starts. The records are measurements of the tracer (`docs/TRUST_BOUNDARIES.md`).
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- Load the tracer library at `path`, once per process, and return its name; a second path is
refused. -/
@[never_extract, extern "torchlean_tracer_load", trusted system]
opaque Tracer.load (path : @& String) : IO String

/-- Start the loaded tracer, failing with its reason when it cannot record. -/
@[never_extract, extern "torchlean_tracer_start", trusted system]
opaque Tracer.startLoaded : IO Unit

/-- The loaded tracer's records since its start or its last take, as its text (`parseTrace`). -/
@[never_extract, extern "torchlean_tracer_take", trusted system]
opaque Tracer.takeLoaded : IO String

/-- Stop the loaded tracer. -/
@[never_extract, extern "torchlean_tracer_stop", trusted system]
opaque Tracer.stopLoaded : IO Unit

/-- The tracer of the shared library at the path `path` gives: loaded and started by `start`, which
returns its name or why it cannot record, its text read by `take`, and stopped by `stop`. -/
def Tracer.library (path : IO System.FilePath) : Tracer where
  start := do
    try
      let name ← Tracer.load (← path).toString
      Tracer.startLoaded
      return .ok name
    catch e => return .error (toString e)
  take := do
    match parseTrace (← Tracer.takeLoaded) with
    | .ok (_, dropped, acts) => return (acts, dropped)
    | .error e => throw <| IO.userError s!"profiler: the tracer's records: {e}"
  stop := Tracer.stopLoaded

/-- The records of `hostKernel`, while `Tracer.host` records. -/
initialize hostRecords : IO.Ref (Option (Array Activity)) ← IO.mkRef none

/-- The tracer of host work: it records from its start to its stop the kernels that run through
`hostKernel`. -/
def Tracer.host : Tracer where
  start := do
    hostRecords.set (some #[])
    return .ok "host clock"
  take := do
    let acts ← hostRecords.modifyGet fun r => (r.getD #[], r.map fun _ => #[])
    return (acts, 0)
  stop := hostRecords.set none

/-- Run `action`, a kernel `name` of the family `family` of a backend that runs its kernels on the
host, and record it for `Tracer.host` while that records: the host interval of `action` on device
`0`, its stream the calling thread, queued by the calling thread when it started. When no capture
is in progress this reads one native word and runs `action`. -/
@[inline] def hostKernel {α : Type} (name family : String) (action : IO α) : IO α := do
  if !(← anyActive) then return ← action
  if (← hostRecords.get).isNone then return ← action
  let thread ← threadId
  let start ← IO.monoNanosNow
  let result ← action
  let stop ← IO.monoNanosNow
  hostRecords.modify fun r => r.map (·.push
    { kind := .kernel, stream := thread.toNat, interval := ⟨start, stop⟩, thread, issued := start
      family, name })
  return result

end Profiler
end TorchLean
