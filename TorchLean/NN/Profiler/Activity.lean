/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Event
public import Std.Data.HashMap

/-!
# Device Activity

What a device did during a capture, as a tracer reports it, and how the profiler gives it to the
spans that asked for it.

- An `Activity` is one record of a device's work: a kernel, a copy with its bytes and
  `Direction`, a memset, a synchronization the host waited in, or a graph launch. It carries its
  interval on the host clock (device work as the tracer converts the device's own times), the
  graph it ran in (0 for none), and the host thread and clock reading of the call that queued it.
- A `Tracer` is the device's source of records, one per backend: `start`, `take` and `stop`.
  TorchLean's LibTorch layer uses the CUDA tracer in `csrc/cupti`, on CUPTI; `Tracer.host`
  (`TorchLean.Profiler.Tracer`) times host work with the host clock. A tracer of another device
  (roctracer, XLA's profiler) plugs in the same way, and everything below is the same for all of
  them. `parseTrace` reads the text the tracer libraries write.
- `owners events acts main` gives each activity the innermost stored span of the thread that
  queued it whose host interval holds the moment it was queued, or, when no span of that thread
  holds it (a worker thread of a library, such as an autograd engine), the innermost such span of
  the thread `main` that ran the capture: a span is charged with the device work it launched,
  whenever the device ran it. `owners_holds` proves that every activity given to a span was
  queued inside it.
- `ownCounters` turns the owners into counters (`Activity.counters`: kernels, their device time,
  copies by direction with their bytes, memsets, synchronizations and the time waited, graph
  launches and the kernels that ran inside graphs), and `subtreeCounters` gives each span those
  of its own activities plus those of its stored children, like every counter of a span, so a
  row's self reading (`selfCounters`) is the work its own spans queued.
- `kernelRows` is the kernel table: per row and kernel name, the calls and their device time.
  `replayRows` splits the work of the training steps by their `replay` tag (eager, recording,
  replayed, diverged) into what ran inside graph launches and what ran outside them.

The records are measurements of the tracer and are trusted as `docs/TRUST_BOUNDARIES.md` says; no
proof uses them. `owners_holds` is about the attribution alone.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- What a record of a device's activity is. -/
inductive Activity.Kind
  /-- A kernel ran. -/
  | kernel
  /-- A copy ran. -/
  | copy
  /-- A memset ran. -/
  | memset
  /-- A synchronization: the host waited for an event, a stream or the whole context, or a stream
  waited for another on the device (`Activity.detail` says which). -/
  | sync
  /-- The host launched a graph: one replay of captured work. -/
  | graphLaunch
  deriving DecidableEq, Hashable, Inhabited, Repr

/-- The direction of a copy. -/
inductive Direction
  | hostToDevice | deviceToHost | deviceToDevice | hostToHost
  deriving DecidableEq, Hashable, Inhabited, Repr

enumeration_names Activity.Kind
enumeration_names Direction

/-- One record of a device's work. -/
structure Activity where
  /-- What it is. -/
  kind : Activity.Kind
  /-- The device it ran on. -/
  device : Nat := 0
  /-- The stream it ran on, `0` when the tracer names none. -/
  stream : Nat := 0
  /-- When it ran, on the host clock of `IO.monoNanosNow`: device work as the tracer converts the
  device's own times, a synchronization or a launch as the host saw it. -/
  interval : Interval
  /-- The bytes a copy moved or a memset wrote. -/
  bytes : Nat := 0
  /-- A copy's direction. -/
  direction : Option Direction := none
  /-- What a synchronization waited for: `event`, `stream`, `context`, or `wait` for a stream
  that waits for another on the device, which the host does not wait for. -/
  detail : String := ""
  /-- The graph whose launch ran it, `0` for none. -/
  graph : Nat := 0
  /-- The host thread of the call that queued it, `0` when the tracer gave none. -/
  thread : UInt64 := 0
  /-- When that call started, on the host clock. -/
  issued : Nat := 0
  /-- A kernel's family (`matmul`, `elementwise`, `reduce`, ...), as its tracer names it. -/
  family : String := ""
  /-- A kernel's name, or a graph launch's call. -/
  name : String := ""
  deriving DecidableEq, Inhabited, Repr

namespace Activity

/-- Whether a synchronization made the host wait: all but a stream waiting for another. -/
def waits (a : Activity) : Bool := a.kind == .sync && a.detail != "wait"

/-- The counters of one activity, with only the nonzero readings: a kernel counts one kernel, its
device time and, inside a graph, one graph kernel; a copy one copy of its direction, its bytes
and its device time; a memset one memset and its bytes; a synchronization the host waited in
one synchronization and the time waited; a graph launch one launch. -/
def counters (a : Activity) : Counters :=
  let n := a.interval.length
  let nonzero (cs : Counters) : Counters := cs.filter (·.2 != 0)
  nonzero <| match a.kind with
  | .kernel => [(.kernels, 1), (.kernelNs, n), (.graphKernels, if a.graph != 0 then 1 else 0)]
  | .copy =>
    let (count, bytes) : Counter × Counter := match a.direction with
      | some .hostToDevice => (.h2dCopies, .h2dBytes)
      | some .deviceToHost => (.d2hCopies, .d2hBytes)
      | some .hostToHost => (.h2hCopies, .h2hBytes)
      | _ => (.d2dCopies, .d2dBytes)
    [(count, 1), (bytes, a.bytes), (.copyNs, n)]
  | .memset => [(.memsets, 1), (.memsetBytes, a.bytes)]
  | .sync => if a.waits then [(.syncs, 1), (.syncNs, n)] else []
  | .graphLaunch => [(.graphLaunches, 1)]

end Activity

/-- The readings of `a` and `b` together, counter by counter (`Counter.combine`), in the order of
`Counter.all`. -/
def addCounters (a b : Counters) : Counters :=
  Counter.all.filterMap fun c =>
    match a.lookup c, b.lookup c with
    | some x, some y => some (c, c.combine x y)
    | some x, none => some (c, x)
    | none, some y => some (c, y)
    | none, none => none

/-- A source of activity records for a device, one per backend. Each field's default does
nothing, so `{}` is the tracer of a device without one. -/
structure Tracer where
  /-- Start recording: the tracer's name, or why it cannot record. -/
  start : IO (Except String String) := pure (.error "this device has no tracer")
  /-- The records since the start or the last take, and the number of records the tracer had to
  drop. -/
  take : IO (Array Activity × Nat) := pure (#[], 0)
  /-- Stop recording and drop what was not taken. -/
  stop : IO Unit := pure ()

instance : Inhabited Tracer := ⟨{}⟩

/-! ## Reading a tracer's text -/

/-- The activity of one line of a trace (`csrc/cupti/tracer.c` describes the format): twelve
fields separated by tabs, `kind device stream start end bytes detail graph thread issued family
name`, with `-` for an empty word. -/
def parseActivity (line : String) : Except String Activity := do
  match line.splitOn "\t" with
  | [kind, device, stream, start, stop, bytes, detail, graph, thread, issued, family, name] =>
    let nat (what s : String) : Except String Nat :=
      match s.toNat? with
      | some n => pure n
      | none => throw s!"{what}: expected a natural number, found `{s}`"
    let word (s : String) : String := if s == "-" then "" else s
    let kind ← match kind with
      | "K" => pure Activity.Kind.kernel | "C" => pure .copy | "S" => pure .memset
      | "Y" => pure .sync | "G" => pure .graphLaunch
      | k => throw s!"unknown kind `{k}`"
    let direction ← match kind, detail with
      | .copy, "h2d" => pure (some Direction.hostToDevice)
      | .copy, "d2h" => pure (some .deviceToHost)
      | .copy, "d2d" => pure (some .deviceToDevice)
      | .copy, "h2h" => pure (some .hostToHost)
      | .copy, d => throw s!"unknown copy direction `{d}`"
      | _, _ => pure none
    return { kind, device := ← nat "device" device, stream := ← nat "stream" stream
             interval := ⟨← nat "start" start, ← nat "end" stop⟩, bytes := ← nat "bytes" bytes
             direction, detail := if direction.isSome then "" else word detail
             graph := ← nat "graph" graph, thread := (← nat "thread" thread).toUInt64
             issued := ← nat "issued" issued, family := word family, name := word name }
  | fields => throw s!"expected 12 fields, found {fields.length}"

/-- The trace `text`: the tracer's name and the records it dropped, from its first line
`#torchlean-trace-1 NAME dropped=N`, and its activities, one per following line. -/
def parseTrace (text : String) : Except String (String × Nat × Array Activity) := do
  let lines := (text.splitOn "\n").filter (!·.isEmpty)
  let some header := lines.head? | throw "an empty trace"
  let (name, dropped) ← match header.splitOn "\t" with
    | ["#torchlean-trace-1", name, dropped] =>
      match (dropped.dropPrefix? "dropped=").bind (·.toString.toNat?) with
      | some n => pure (name, n)
      | none => throw s!"line 1: expected `dropped=N`, found `{dropped}`"
    | _ => throw "line 1: not a TorchLean trace (`#torchlean-trace-1`)"
  let mut acts : Array Activity := #[]
  for (line, i) in lines.tail.zipIdx do
    match parseActivity line with
    | .ok a => acts := acts.push a
    | .error e => throw s!"line {i + 2}: {e}"
  return (name, dropped, acts)

/-! ## Attribution -/

variable {κ : Type} [Inhabited κ]

/-- Whether event `e` holds the moment `t`: `e.host.start ≤ t < e.host.stop`. -/
def holds (e : Event κ) (t : Nat) : Bool := e.host.start ≤ t && t < e.host.stop

/-- The innermost event among `es` open at each moment, by sweeping: for the activities at the
positions `pending`, the events at the positions `events`, in order of start, an outer one before
the inner ones that start with it, and the activities in order of issue, with a stack of the
events open at each moment; each activity takes the innermost open event, written into `out`.
Linear in the events and activities after sorting. -/
def sweepThread (es : Array (Event κ)) (acts : Array Activity) (events pending : Array Nat)
    (out : Array (Option Nat)) : Array (Option Nat) := Id.run do
  let mut out := out
  let order := events.qsort fun i j =>
    let a := es[i]!.host
    let b := es[j]!.host
    a.start < b.start || (a.start == b.start && (b.stop < a.stop ||
      (a.stop == b.stop && es[i]!.index < es[j]!.index)))
  let pending := pending.qsort fun i j => acts[i]!.issued < acts[j]!.issued
  let mut stack : Array Nat := #[]
  let mut next := 0
  for a in pending do
    let t := acts[a]!.issued
    while next < order.size && es[order[next]!]!.host.start ≤ t do
      let e := order[next]!
      while stack.size > 0 && es[stack.back!]!.host.stop ≤ es[e]!.host.start do
        stack := stack.pop
      stack := stack.push e
      next := next + 1
    while stack.size > 0 && es[stack.back!]!.host.stop ≤ t do
      stack := stack.pop
    out := out.set! a stack.back?
  return out

/-- The candidates the sweep finds for the activities `acts` among the events `es`: the innermost
event of each activity's own thread open when it was queued (`sweepThread`), and for an activity
that finds none, of another thread than `main`, the innermost event of `main` open then. -/
def sweep (es : Array (Event κ)) (acts : Array Activity) (main : UInt64) :
    Array (Option Nat) := Id.run do
  let group (keys : Array (Nat × UInt64)) : Std.HashMap UInt64 (Array Nat) :=
    keys.foldl (fun m (i, t) => m.alter t fun | some l => some (l.push i) | none => some #[i]) {}
  let byThread := group ((Array.range es.size).map fun i => (i, es[i]!.thread))
  let mut out : Array (Option Nat) := Array.replicate acts.size none
  for (thread, pending) in (group ((Array.range acts.size).map fun i =>
      (i, acts[i]!.thread))).toList do
    out := sweepThread es acts (byThread.getD thread #[]) pending out
  let left := (Array.range acts.size).filter fun i => out[i]!.isNone && acts[i]!.thread != main
  sweepThread es acts (byThread.getD main #[]) left out

/-- For each activity of `acts`, the position in `es` of the span it goes to: the innermost stored
span of the thread that queued it whose host interval holds the moment it was queued, or, when no
span of that thread holds it, the innermost one of `main` (the thread that ran the capture), as
the sweep finds it; `none` when there is none. Every answer is checked (`owners_holds`). -/
def owners (es : Array (Event κ)) (acts : Array Activity) (main : UInt64) :
    Array (Option Nat) :=
  (sweep es acts main).mapIdx fun i found => found.filter fun p =>
    match es[p]?, acts[i]? with
    | some e, some a => holds e a.issued && (e.thread == a.thread || e.thread == main)
    | _, _ => false

/-- Every activity given to a span was queued inside it, on its own thread or on the thread that
ran the capture. -/
theorem owners_holds {es : Array (Event κ)} {acts : Array Activity} {main : UInt64} {i p : Nat}
    (h : (owners es acts main)[i]? = some (some p)) :
    ∃ e a, es[p]? = some e ∧ acts[i]? = some a ∧ e.host.start ≤ a.issued ∧
      a.issued < e.host.stop ∧ (e.thread = a.thread ∨ e.thread = main) := by
  simp only [owners, Array.getElem?_mapIdx] at h
  obtain ⟨found, -, hf⟩ := Option.map_eq_some_iff.1 h
  obtain ⟨-, hp⟩ := Option.filter_eq_some_iff.1 hf
  revert hp
  cases he : es[p]? <;> cases ha : acts[i]? <;> simp_all [holds]

/-- The counters of the activities each span of `es` queued itself, by position, from their
owners `own` (`owners`), and those of the activities given to no span. -/
def ownCounters (es : Array (Event κ)) (acts : Array Activity) (own : Array (Option Nat)) :
    Array Counters × Counters := Id.run do
  let mut spans : Array Counters := Array.replicate es.size []
  let mut outside : Counters := []
  for (a, o) in acts.zip own do
    match o with
    | some p => spans := spans.modify p (addCounters · a.counters)
    | none => outside := addCounters outside a.counters
  return (spans, outside)

/-- For each span of `es`, by position, the counters of its own activities (`ownCounters`) plus
those of its stored children, the children's first: the readings of the whole span, as a meter
around it gives them. Children are found by their parent index on the same thread, as
`childCounters` finds them, so each span's self reading is its own activities'. -/
def subtreeCounters (es : Array (Event κ)) (own : Array Counters) : Array Counters := Id.run do
  let position : Std.HashMap (UInt64 × Nat) Nat :=
    (Array.range es.size).foldl (fun m i => m.insert (es[i]!.thread, es[i]!.index) i) {}
  let order := (Array.range es.size).qsort fun i j =>
    es[j]!.thread < es[i]!.thread || (es[j]!.thread == es[i]!.thread && es[j]!.index < es[i]!.index)
  let mut total := own
  for i in order do
    if let some p := es[i]!.parent.bind fun q => position[(es[i]!.thread, q)]? then
      total := total.modify p (addCounters total[i]! ·)
  return total

/-- One row of the kernel table: per row of spans (their key, grouped) and kernel name, the
kernel's family, its calls, their device time and the calls inside graph launches; kernels given
to no span have no key. -/
structure KernelRow where
  /-- The row of the spans that queued it, `none` for kernels outside every span. -/
  key : Option Key
  /-- The kernel's name. -/
  name : String
  /-- Its family. -/
  family : String
  /-- Its calls. -/
  calls : Nat
  /-- Their device time, in nanoseconds. -/
  deviceNs : Nat
  /-- The calls that ran inside graph launches. -/
  graphCalls : Nat
  deriving DecidableEq, Repr

/-- The kernel table of the kernels of `acts` given to the spans `es` by `own`, rows keyed by
`group`, largest device time first. -/
def kernelRows (group : Key → Key) (es : Array (Event Key)) (acts : Array Activity)
    (own : Array (Option Nat)) : List KernelRow :=
  let rows : Std.HashMap (Option Key × String) KernelRow := (acts.zip own).foldl (fun m (a, o) =>
    if a.kind != .kernel then m else
    let key := o.bind fun p => es[p]?.map (group ·.key)
    m.alter (key, a.name) fun
      | some r => some { r with calls := r.calls + 1, deviceNs := r.deviceNs + a.interval.length
                                graphCalls := r.graphCalls + (if a.graph != 0 then 1 else 0) }
      | none => some { key, name := a.name, family := a.family, calls := 1
                       deviceNs := a.interval.length
                       graphCalls := if a.graph != 0 then 1 else 0 }) {}
  rows.values.mergeSort fun a b => b.deviceNs < a.deviceNs ||
    (a.deviceNs == b.deviceNs && (a.name < b.name || (a.name == b.name && a.calls ≤ b.calls)))

/-- The work of the training steps of one replay state: the steps tagged `replay=state` (eager,
recording, replayed or diverged), and the counters of their activities that ran inside graph
launches and of those that ran outside them. -/
structure ReplayRow where
  /-- The steps' `replay` tag. -/
  state : String
  /-- The number of such steps. -/
  steps : Nat
  /-- The counters of the activities inside graph launches. -/
  inside : Counters
  /-- The counters of the other activities of those steps, launches included. -/
  outside : Counters
  deriving DecidableEq, Repr

/-- The replay table of the activities `acts` given to the spans `es` by `own`: for each `replay`
tag of the step spans, in the order of first appearance, the steps and the work inside and
outside graph launches of the activities given to spans inside those steps. Empty when no step
has the tag. -/
def replayRows (es : Array (Event Key)) (acts : Array Activity) (own : Array (Option Nat)) :
    List ReplayRow := Id.run do
  let position : Std.HashMap (UInt64 × Nat) Nat :=
    (Array.range es.size).foldl (fun m i => m.insert (es[i]!.thread, es[i]!.index) i) {}
  -- The step around each span, from the outermost spans in: parents have smaller indices.
  let order := (Array.range es.size).qsort fun i j =>
    es[i]!.thread < es[j]!.thread || (es[i]!.thread == es[j]!.thread && es[i]!.index < es[j]!.index)
  let mut step : Array (Option Nat) := Array.replicate es.size none
  for i in order do
    let up := es[i]!.parent.bind fun q => position[(es[i]!.thread, q)]?
    step := step.set! i (if es[i]!.key.kind == .step then some i else up.bind (step[·]!))
  let state (s : Nat) : Option String := es[s]!.key.tags.lookup .replay
  let mut states : Array String := #[]
  let mut steps : Std.HashMap String Nat := {}
  for i in order do
    if es[i]!.key.kind == .step then
      if let some v := state i then
        unless states.contains v do states := states.push v
        steps := steps.alter v fun n => some (n.getD 0 + 1)
  if states.isEmpty then return []
  let mut work : Std.HashMap String (Counters × Counters) := {}
  for (a, o) in acts.zip own do
    if let some v := (o.bind (step[·]!)).bind state then
      work := work.alter v fun w =>
        let (inside, outside) := w.getD ([], [])
        some (if a.graph != 0 then (addCounters inside a.counters, outside)
          else (inside, addCounters outside a.counters))
  return states.toList.map fun v =>
    let (inside, outside) := work.getD v ([], [])
    { state := v, steps := steps.getD v 0, inside, outside }

end Profiler
end TorchLean
