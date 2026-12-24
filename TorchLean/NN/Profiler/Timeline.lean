/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Export

/-!
# Profiler Timeline

`Report.timeline` draws one step of a report as a static SVG picture, with no script: the host
spans of each thread, nested by depth and colored by kind, and below them the records of the
device's tracer, one lane per device and stream and one per thread for its waits and graph
launches, colored by kernel family. Each mark has a `<title>` with its name and duration, which
an SVG viewer shows on hover. The step is the last `step` span of the thread that ran the
capture, widened to the end of the device work its spans queued; without a step span, the whole
capture. At most `limit` marks are drawn, and the picture says how many it left out.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

namespace Timeline

/-- The eight categorical colors, in their fixed order. -/
def palette : List String :=
  ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

/-- The color of slot `i`. -/
def slot (i : Nat) : String := palette.getD i "#999999"

/-- The color of a span's kind: one slot per kind, in the order of `Kind.all`. -/
def kindColor (k : Kind) : String := slot (Kind.all.idxOf k)

/-- The groups of kernel families that share a color, in slot order. -/
def familyGroups : List (String × List String) :=
  [ ("matmul, conv, fft", ["matmul", "conv", "fft"]), ("elementwise", ["elementwise"]),
    ("reduce, softmax, norm, pool", ["reduce", "softmax", "norm", "pool"]),
    ("index, sort", ["index", "sort"]), ("copy, fill, copies, memsets", ["copy", "fill"]),
    ("TorchLean's generated kernels", ["generated"]), ("random", ["random"]),
    ("other", []) ]

/-- The color of an activity: its kernel family's group, copies and memsets with the copy kernels,
waits and graph launches gray. -/
def activityColor (a : Activity) : String :=
  match a.kind with
  | .kernel =>
    slot <| (familyGroups.findIdx? fun (_, fs) => fs.contains a.family).getD 7
  | .copy | .memset => slot 4
  | .sync | .graphLaunch => "#666666"

/-- `s` with the five characters XML reserves escaped. -/
def escape (s : String) : String :=
  s.foldl (fun out c => out ++ match c with
    | '&' => "&amp;" | '<' => "&lt;" | '>' => "&gt;" | '"' => "&quot;" | '\'' => "&apos;"
    | c => c.toString) ""

/-- Tenths as a decimal: `123` is `12.3`. -/
def tenths (n : Nat) : String := s!"{n / 10}.{n % 10}"

/-- A tick step of 1, 2 or 5 times a power of ten nanoseconds, about a tenth of `span`. -/
def tickStep (span : Nat) : Nat := Id.run do
  let target := max (span / 10) 1
  let mut step := 1
  for _ in [0:20] do
    for m in [1, 2, 5] do
      if step * m ≥ target then return step * m
    step := step * 10
  return step

end Timeline

open Timeline in
/-- The report's timeline as an SVG document (see the module docstring), with at most `limit`
marks. -/
def Report.timeline (r : Report) (limit : Nat := 20000) : String := Id.run do
  let main := (r.threads[0]?).getD 0
  let lastStep := r.events.foldl (fun (best : Option (Event Key)) e =>
    if e.thread == main && e.key.kind == .step then
      match best with
      | some b => if b.host.start ≤ e.host.start then some e else best
      | none => some e
    else best) none
  let starts := r.events.toList.map (·.host.start)
  let stops := r.events.toList.map (·.host.stop)
  let (t0, hostEnd) := match lastStep with
    | some s => (s.host.start, s.host.stop)
    | none => (starts.min?.getD 0, stops.max?.getD 0)
  let inWindow (i : Interval) := i.start < hostEnd && t0 < i.stop
  let spans := r.events.filter fun e => inWindow e.host
  let acts := r.activities.filter fun (a, owner) =>
    inWindow ⟨a.issued, a.issued + 1⟩ && owner.isSome || inWindow a.interval
  let t1 := acts.foldl (fun t (a, _) => max t a.interval.stop) hostEnd
  let span := max (t1 - t0) 1
  -- Depth of each span on its thread, from its parent.
  let byIndex := spans.qsort fun a b =>
    a.thread < b.thread || (a.thread == b.thread && a.index < b.index)
  let depth : Std.HashMap (UInt64 × Nat) Nat := byIndex.foldl (fun m e =>
    let d := match e.parent with
      | some p => (m[(e.thread, p)]?.map (· + 1)).getD 0
      | none => 0
    m.insert (e.thread, e.index) d) {}
  let threads := (main :: (spans.toList.map (·.thread)).eraseDups.mergeSort).eraseDups.filter
    fun t => spans.any (·.thread == t)
  let tracks := (acts.toList.map (·.1.track)).eraseDups.mergeSort
  let left := 240
  let width := 1400
  let row := 14
  let x (t : Nat) : Nat := left * 10 + (t - t0) * width * 10 / span
  let w (i : Interval) : Nat := max ((min i.stop t1 - max i.start t0) * width * 10 / span) 10
  let mut body : Array String := #[]
  let mut drawn := 0
  let mut skipped := 0
  let mut y := 64
  -- Host lanes.
  for t in threads do
    let mine := spans.filter (·.thread == t)
    let rows := (mine.foldl (fun d e => max d ((depth[(e.thread, e.index)]?).getD 0)) 0) + 1
    let name := if t == main then "run" else s!"thread {t}"
    body := body.push s!"<text x=\"8\" y=\"{y + 11}\" class=\"lane\">{name}</text>"
    for e in mine do
      if drawn ≥ limit then skipped := skipped + 1 else
        let d := (depth[(e.thread, e.index)]?).getD 0
        let i : Interval := ⟨max e.host.start t0, min e.host.stop t1⟩
        body := body.push s!"<rect x=\"{tenths (x i.start)}\" y=\"{y + d * row}\" \
          width=\"{tenths (w i)}\" height=\"{row - 2}\" fill=\"{kindColor e.key.kind}\">\
          <title>{escape e.key.label}: {formatNs e.host.length}</title></rect>"
        drawn := drawn + 1
    y := y + rows * row + 10
  -- Device lanes.
  for track in tracks do
    body := body.push s!"<text x=\"8\" y=\"{y + 11}\" class=\"lane\">{escape track}</text>"
    for (a, owner) in acts do
      if a.track == track then
        if drawn ≥ limit then skipped := skipped + 1 else
          let spanLabel := (owner.bind (r.events[·]?)).map (·.key.label)
          body := body.push s!"<rect x=\"{tenths (x (max a.interval.start t0))}\" y=\"{y}\" \
            width=\"{tenths (w a.interval)}\" height=\"{row - 2}\" fill=\"{activityColor a}\">\
            <title>{escape a.label}: {formatNs a.interval.length}{if a.bytes = 0 then "" else
              s!", {formatBytes a.bytes}"}, from {escape (spanLabel.getD "outside every span")}\
            </title></rect>"
          drawn := drawn + 1
    y := y + row + 6
  -- Axis.
  let step := tickStep span
  let mut axis : Array String := #[]
  for k in [0:span / step + 1] do
    let tx := x (t0 + k * step)
    axis := axis.push s!"<line x1=\"{tenths tx}\" y1=\"44\" x2=\"{tenths tx}\" y2=\"{y}\" \
      class=\"grid\"/><text x=\"{tenths tx}\" y=\"40\" class=\"tick\">{formatNs (k * step)}</text>"
  -- Legends.
  let mut legend : Array String := #[]
  let mut ly := y + 16
  legend := legend.push s!"<text x=\"8\" y=\"{ly + 10}\" class=\"lane\">host spans</text>"
  for (k, i) in Kind.all.zipIdx do
    legend := legend.push s!"<rect x=\"{left + i * 130}\" y=\"{ly}\" width=\"12\" height=\"12\" \
      fill=\"{kindColor k}\"/><text x=\"{left + i * 130 + 18}\" y=\"{ly + 10}\" class=\"key\">\
      {k.name}</text>"
  ly := ly + 22
  unless acts.isEmpty do
    legend := legend.push s!"<text x=\"8\" y=\"{ly + 10}\" class=\"lane\">device work</text>"
    for ((name, _), i) in familyGroups.zipIdx do
      let lx := left + (i % 4) * 330
      let lyy := ly + (i / 4) * 20
      legend := legend.push s!"<rect x=\"{lx}\" y=\"{lyy}\" width=\"12\" height=\"12\" \
        fill=\"{slot i}\"/><text x=\"{lx + 18}\" y=\"{lyy + 10}\" class=\"key\">{escape name}\
        </text>"
    legend := legend.push s!"<rect x=\"{left}\" y=\"{ly + 40}\" width=\"12\" height=\"12\" \
      fill=\"#666666\"/><text x=\"{left + 18}\" y=\"{ly + 50}\" class=\"key\">host waits and \
      graph launches</text>"
    ly := ly + 60
  let height := ly + 24
  let title := match lastStep with
    | some s => s!"profile {r.cycle}: {(s.step.map (s!"step {·}")).getD "its last step"} on the \
        host and the device, {formatNs span}"
    | none => s!"profile {r.cycle}: the capture on the host and the device, {formatNs span}"
  let note := if skipped = 0 then "" else
    s!"<text x=\"8\" y=\"{height - 6}\" class=\"tick\">{skipped} marks past the first {limit} \
      are not drawn</text>"
  return "\n".intercalate <|
    [ s!"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{left + width + 20}\" \
        height=\"{height}\" viewBox=\"0 0 {left + width + 20} {height}\" \
        font-family=\"sans-serif\">",
      "<style>text { fill: #191919; } .lane { font-size: 12px; } .key { font-size: 12px; } \
        .tick { font-size: 10px; fill: #666666; } .grid { stroke: #e6e6e6; stroke-width: 1; } \
        rect { stroke: #ffffff; stroke-width: 0.5; }</style>",
      s!"<rect x=\"0\" y=\"0\" width=\"{left + width + 20}\" height=\"{height}\" \
        fill=\"#ffffff\" stroke=\"none\"/>",
      s!"<text x=\"8\" y=\"20\" font-size=\"14\">{escape title}</text>" ] ++
    axis.toList ++ body.toList ++ legend.toList ++ [note, "</svg>", ""]

end Profiler
end TorchLean
