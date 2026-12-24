/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Numeric.Quotient
public import TorchLean.Verify.Run.Stored
public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Through
public import FloatLib.Numerics.Refine.Arithmetic

/-!
# Settings of a run, as tests of the choices at a node

A run, a check and an export are given settings: which orders a reduction may run in, how far an
output may lie from the computed one, which element types store the values. A `Code` is what one
setting admits of the implementation choice (`Op.Choice`) at a node, as data. It is read at a node
of a graph (`Code.graphHolds`) and at a step of a typed program (`Code.holdsAt`, in
`TorchLean.Verify.Run.Allowed`), each with a sound test, and `Code.le` is a sound comparison of two
codes at every node.

Element types are compared by the reals they hold (`DType.Includes`): the exact reals hold every
real, and an IEEE binary format every value of a binary format it extends
(`DType.binary_includes`).
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Numerics (NumericalValue)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

/-! ## Element types a setting names -/

/-- Whether the reals are what the values of the element type are read in: the exact reals and the
binary formats. -/
def DType.readsReals : DType → Bool
  | .real | .binary _ => true
  | _ => false

/-- The reals an element type holds: every real for the exact reals, the finite values of its words
for a binary format, and none for a type whose values are not read in the reals. -/
def DType.Holds : DType → ℝ → Prop
  | .real, _ => True
  | .binary f, x => ∃ w q, (Model.arithmetic f).value w = NumericalValue.finite q ∧ (q : ℝ) = x
  | _, _ => False

/-- **`d` holds every real `e` holds**: `d` is at least as precise as `e`. It says nothing of an
element type `d` whose values are not read in the reals. -/
def DType.Includes (d e : DType) : Prop :=
  d.readsReals = true → ∀ x, e.Holds x → d.Holds x

/-- Every element type includes itself. -/
theorem DType.Includes.refl (d : DType) : d.Includes d := fun _ _ h => h

/-- Exact reals include every element type. -/
theorem DType.real_includes (e : DType) : DType.real.Includes e := fun _ _ _ => trivial

/-- **An IEEE binary format includes every binary format it extends** (FloatLib's
`FloatFormat.Extends`): each word of `g` converted to `f` keeps its value. -/
theorem DType.binary_includes {f g : FloatFormat} (hext : g.Extends f) (hf : f.isIEEE = true) :
    (DType.binary f).Includes (.binary g) := by
  rintro - x ⟨w, q, hw, hq⟩
  simp only [Model.arithmetic, Model.exactNumericalSystem] at hw
  cases hd : Model.toDyadic? w with
  | none =>
    simp only [hd] at hw
    split at hw <;> simp at hw
  | some d =>
    simp only [hd, NumericalValue.map_finite, NumericalValue.finite.injEq] at hw
    have hcf := Model.isFinite_cast_of_extends hext hf .nearest
      (Model.isFinite_eq_true_of_toDyadic?_some hd)
    obtain ⟨d', hd'⟩ := Option.isSome_iff_exists.mp
      ((Model.toDyadic?_isSome_eq_isFinite _).trans hcf)
    refine ⟨Model.cast g f w, d'.toRat, ?_, ?_⟩
    · simp [Model.arithmetic, Model.exactNumericalSystem, hd']
    · rw [← hq, ← hw, FloatLib.Numerics.Dyadic.cast_toRat, FloatLib.Numerics.Dyadic.cast_toRat]
      exact (Model.toDyadic?_cast_of_extends hext hf hd hd').1

/-- **The element types a setting names**, each an alternative, `none` for "any". -/
abbrev DTypes := List (Option DType)

namespace DTypes

/-- What the element types admit, given what "any" admits and what one element type admits. -/
def Admits (any : Prop) (one : DType → Prop) (w : DTypes) : Prop := ∃ t ∈ w, t.elim any one

/-- `Admits` is monotone in what "any" and one element type admit. -/
theorem Admits.mono {any any' : Prop} {one one' : DType → Prop} (hany : any → any')
    (hone : ∀ e, one e → one' e) {w : DTypes} (h : w.Admits any one) : w.Admits any' one' :=
  let ⟨t, ht, h⟩ := h
  ⟨t, ht, match t, h with
    | none, h => hany h
    | some e, h => hone e h⟩

/-- Whether every alternative of `v` is one of `w`. -/
def le (v w : DTypes) : Bool := v.all w.contains

/-- What `v` admits, everything above it admits. -/
theorem Admits.of_le {any : Prop} {one : DType → Prop} {v w : DTypes} (h : v.le w = true)
    (hv : v.Admits any one) : w.Admits any one :=
  let ⟨t, ht, hv⟩ := hv
  ⟨t, by simpa using List.all_eq_true.1 h t ht, hv⟩

end DTypes

/-! ## The sites, ports and directions a setting reads -/

namespace Code

/-- Equality of names, by their components: `==` on names (`sameName_iff`), written out since
Lean's kernel does not evaluate `Name.beq` outside its module. -/
def sameName : Lean.Name → Lean.Name → Bool
  | .anonymous, .anonymous => true
  | .str a s, .str b t => s == t && sameName a b
  | .num a i, .num b j => i == j && sameName a b
  | _, _ => false

/-- `sameName` is equality of names. -/
theorem sameName_iff : ∀ {a b : Lean.Name}, sameName a b = true ↔ a = b
  | .anonymous, .anonymous => by simp [sameName]
  | .str a s, .str b t => by simp [sameName, sameName_iff, and_comm]
  | .num a i, .num b j => by simp [sameName, sameName_iff, and_comm]
  | .anonymous, .str .. | .anonymous, .num .. | .str .., .anonymous | .str .., .num ..
  | .num .., .anonymous | .num .., .str .. => by simp [sameName]

end Code

section Sites

variable {ins outs : List Port}

/-- The order sites a setting at a site of a node reads: every order site of the operator at the
node itself, and the site of the part's name at a part. -/
def orderSites (op : Op ins outs) (c : Op.Choice) (site : Option Lean.Name) :
    List (String × Tensor.ReduceOrder) :=
  match site with
  | none => (op.withChoice c).orders
  | some part => (op.withChoice c).orders.filter fun q => Code.sameName (.mkSimple q.1) part

/-- The schedule sites a setting at a site of a node reads, as `orderSites`. -/
def scheduleSites (op : Op ins outs) (c : Op.Choice) (site : Option Lean.Name) :
    List (String × Softmax.Schedule) :=
  match site with
  | none => (op.withChoice c).schedules
  | some part => (op.withChoice c).schedules.filter fun q => Code.sameName (.mkSimple q.1) part

end Sites

/-- The direction a typed conversion step rounds in, as FloatLib names it. -/
def roundingOf : Model.IEEERoundingMode → FloatLib.Numerics.RoundingMode
  | .nearest => .nearest
  | .nearestAway => .nearestAway
  | .towardZero => .towardZero
  | .up => .up
  | .down => .down
  | .away => .away

/-- The ports a setting at a site of a node of operator `op` reads: every output port at the node
itself, the port of that name at a part (`Op.inputNames`, `Op.outputNames`). -/
def portsAt {ins outs : List Port} (op : Op ins outs) : Option Lean.Name → List Port
  | none => outs
  | some part =>
      ((op.inputNames.zip ins) ++ (op.outputNames.zip outs)).filterMap fun (n, q) =>
        if Code.sameName (.mkSimple n) part then some q else none

/-- The ports a setting at a site of a node reads: an operator's as `portsAt`, and the port of an
input or a constant. -/
def nodePorts (site : Option Lean.Name) : Node → List Port
  | .op ⟨_, _, op⟩ _ => portsAt op site
  | n => n.outs

/-! ## Element types of values -/

/-- Whether the element type `d` is an IEEE binary format that holds every finite value of the
binary format `e` (FloatLib's `FloatFormat.Extends`, decided from the two descriptors). -/
def widerBinary : DType → DType → Bool
  | .binary f, .binary g => f.isIEEE && decide (g.Extends f)
  | _, _ => false

/-- `widerBinary d e`: `d` and `e` are binary formats, `d` an IEEE one that extends `e`. -/
theorem widerBinary_iff {d e : DType} :
    widerBinary d e = true ↔
      ∃ f g, d = .binary f ∧ e = .binary g ∧ f.isIEEE = true ∧ g.Extends f := by
  constructor
  · intro h
    unfold widerBinary at h
    split at h
    · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨_, _, rfl, rfl, h⟩
    · cases h
  · rintro ⟨f, g, rfl, rfl, hf, hg⟩
    simp [widerBinary, hf, hg]

/-- **What a `dtype` setting admits** where the scalar of the ports in scope is stored in the
element type `scalar`: each value of a port in scope that carries a scalar is stored in an element
type at least as precise as the one named. -/
def dtypeIn (w : DTypes) (ports : List Port) (scalar : Option DType) : Prop :=
  w.Admits True fun e => ∀ q ∈ ports, q.kind.isScalar = true → ∀ d ∈ scalar, d.Includes e

/-- **A test of `dtypeIn`**: at each port in scope that carries a scalar, the stored element type is
the one named, the reals, or an IEEE binary format that holds every finite value of it
(`widerBinary`), which is excess precision. Another format stored more precisely, which the setting
also admits, is not decided. -/
def dtypeTest (w : DTypes) (ports : List Port) (scalar : Option DType) : Bool :=
  w.any fun t => t.elim true fun e => ports.all fun q => !q.kind.isScalar ||
    match (Program.PortType.ofPort scalar q).dtype? with
    | some d => d == e || d == DType.real || widerBinary d e
    | none => false

/-- **The test of `dtype` is sound**: where it passes, the setting admits the element type. -/
theorem dtypeTest_sound {w : DTypes} {ports : List Port} {scalar : Option DType}
    (h : dtypeTest w ports scalar = true) : dtypeIn w ports scalar := by
  obtain ⟨t, ht, h⟩ := List.any_eq_true.1 h
  refine ⟨t, ht, ?_⟩
  cases t with
  | none => trivial
  | some e =>
    simp only [Option.elim, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at h ⊢
    intro q hq hs d hd
    rcases h q hq with hs' | h
    · simp [hs] at hs'
    have hdt : (Program.PortType.ofPort scalar q).dtype? = scalar := by
      rcases hk : q.kind with ((_ | _ | _) | _ | _ | _) <;>
        simp_all [Program.PortType.ofPort, Program.PortType.dtype?, Port.Kind.isScalar]
    rw [hdt, Option.mem_def.1 hd] at h
    simp only [Bool.or_eq_true, beq_iff_eq] at h
    rcases h with (rfl | rfl) | h
    · exact DType.Includes.refl _
    · exact DType.real_includes _
    · obtain ⟨f, g, rfl, rfl, hf, hg⟩ := widerBinary_iff.1 h
      exact DType.binary_includes hg hf

/-! ## The formats of partial sums -/

/-- Two element types that hold the same reals. -/
def DType.Same (d e : DType) : Prop := d.Includes e ∧ e.Includes d

/-- **What an `accumulate` setting admits** at a node whose values are stored in `out`, of binary
format `outBinary`: where the choice lists no format, the node's own element type is one the setting
names; each format the choice lists is one the setting names other than the node's own, and "any"
names every format that holds every value of the node's. An element type whose values are not read
in the reals names nothing here, so the setting says nothing of it. -/
def accumulateIn (out : Option DType) (outBinary : Option FloatFormat) (w : DTypes)
    (c : Op.Choice) : Prop :=
  (c.accumulate = [] → w.Admits True fun e => e.readsReals = true →
      ∀ d ∈ out, d.readsReals = true → d.Same e) ∧
    ∀ G ∈ c.accumulate, w.Admits (∀ f ∈ outBinary, f.Extends G) fun e =>
      e.readsReals = true → (DType.binary G).Same e ∧
        ∀ d ∈ out, d.readsReals = true → ¬ (DType.binary G).Same d

/-- **A test that an `accumulate` setting names the element type `own`**: "any", the element type
`own` itself, and any element type where `own` is not read in the reals. Another element type whose
format holds the same values is not decided. -/
def accumulateOwnTest (w : DTypes) (own : Option DType) : Bool :=
  w.any (·.elim true fun e => !own.any DType.readsReals || some e == own)

/-- **The test of `accumulate` is sound**: where it passes, the setting admits each choice that
keeps the partial sums in the node's own format, at a node of the element type `own`. -/
theorem accumulateIn_of_test {w : DTypes} {own : Option DType} {outBinary : Option FloatFormat}
    {c : Op.Choice} (hc : c.accumulate = []) (h : accumulateOwnTest w own = true) :
    accumulateIn own outBinary w c := by
  refine ⟨fun _ => ?_, by simp [hc]⟩
  obtain ⟨t, ht, h⟩ := List.any_eq_true.1 h
  refine ⟨t, ht, ?_⟩
  cases t with
  | none => trivial
  | some e =>
    rintro - d hd hr
    simp only [Option.elim, Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq] at h
    rcases h with h | h
    · rw [Option.mem_def.1 hd] at h
      simp [hr] at h
    · rw [Option.mem_def, ← h, Option.some.injEq] at hd
      subst hd
      exact ⟨DType.Includes.refl _, DType.Includes.refl _⟩

/-! ## Codes -/

/-- **What one setting of a run admits of the choice at a node** of a graph or a step of a typed
program (`Code.graphHolds`, `Code.holdsAt`), as data that a run, a check and an export read:

* `free key`: every choice, as a setting of `key` that leaves it free, such as `ulps = any`;
* `orders admits listed`: every order site the setting reads at the node's operator (`orderSites`)
  runs in an order `admits` accepts, and `listed`, where there are finitely many, lists every order
  `admits` accepts (`complete`);
* `schedules admits listed`: the same for the schedule sites (`scheduleSites`);
* `steps k`: each output entry lies at most `k` words from the one computed at the choice;
* `rounding admits`: the node rounds in a direction `admits` accepts;
* `dtype w`: the values in scope are stored in element types at least as precise as one of `w`
  (`dtypeIn`), which is tested by `dtypeTest`; it does not depend on the choice;
* `fma admits`: `admits` accepts whether the choice may fuse products (`Op.Choice.fma`), so
  `fun _ => true` allows fusing, `(!·)` forbids it and `id` requires it;
* `shortcut w admits`: `admits` accepts whether the choice takes the shortcut `w`
  (`Op.Choice.shortcuts`), read the same way;
* `accumulate w`: the element types the partial sums are kept in (`accumulateIn`). -/
inductive Code where
  /-- Every choice, as a setting of `key`. -/
  | free (key : Lean.Name)
  /-- The orders of the order sites the setting reads. -/
  | orders (admits : Tensor.ReduceOrder → Bool) (listed : Option (List Tensor.ReduceOrder))
      (complete : ∀ l ∈ listed, ∀ r, admits r = true → r ∈ l)
  /-- The schedules of the schedule sites the setting reads. -/
  | schedules (admits : Softmax.Schedule → Bool) (listed : Option (List Softmax.Schedule))
      (complete : ∀ l ∈ listed, ∀ σ, admits σ = true → σ ∈ l)
  /-- At most `bound` words from the computed outputs. -/
  | steps (bound : Nat)
  /-- The direction the node rounds in. -/
  | rounding (admits : FloatLib.Numerics.RoundingMode → Bool)
  /-- The element types the values in scope are stored in. -/
  | dtype (types : DTypes)
  /-- Whether the choice may fuse products into the additions that take them. -/
  | fma (admits : Bool → Bool)
  /-- Whether the choice takes the shortcut `word`. -/
  | shortcut (word : Lean.Name) (admits : Bool → Bool)
  /-- The element types the partial sums are kept in. -/
  | accumulate (types : DTypes)
  deriving Inhabited

namespace Code

/-- **The key a code sets**, by which a site knows that it is set: `sum_order` for orders,
`algorithm` for schedules, `ulps` for steps, `rounding`, `dtype`, `fma` and `accumulate`, the word
itself for a shortcut, and the key named by a code that leaves it free. -/
def key : Code → Lean.Name
  | .free key => key
  | .orders .. => `sum_order
  | .schedules .. => `algorithm
  | .steps _ => `ulps
  | .rounding _ => `rounding
  | .dtype _ => `dtype
  | .fma _ => `fma
  | .shortcut word _ => word
  | .accumulate _ => `accumulate

/-- **What a code admits** of the choice `c` at a site of a node whose operator is `op?` (`none`
at a node without one) and which rounds in the direction `direction`: an order or schedule setting
reads the sites of the operator, and leaves a node without one free. -/
def admitsAt (code : Code) (op? : Option Operator) (direction : FloatLib.Numerics.RoundingMode)
    (site : Option Lean.Name) (c : Op.Choice) : Bool :=
  match code, op? with
  | .free _, _ => true
  | .orders admits _ _, some ⟨_, _, op⟩ => (orderSites op c site).all fun s => admits s.2
  | .schedules admits _ _, some ⟨_, _, op⟩ => (scheduleSites op c site).all fun s => admits s.2
  | .orders .., none | .schedules .., none => true
  | .steps k, _ => decide (c.steps ≤ k)
  | .rounding admits, _ => admits direction
  | .dtype _, _ => true
  | .fma admits, _ => admits c.fma
  | .shortcut w admits, _ => admits (decide (w ∈ c.shortcuts))
  | .accumulate _, _ => true

/-- The element types of a `dtype` code, and none for every other code. -/
def dtypes? : Code → Option DTypes
  | .dtype v => some v
  | _ => none

/-- Whether what the code admits is what `admitsAt` decides from the choice, the operator and the
rounding direction: every code but `dtype` and `accumulate`, which read the node's formats. -/
def readsChoice : Code → Bool
  | .dtype _ | .accumulate _ => false
  | _ => true

/-- What an `accumulate` setting admits, every one above it by `DTypes.le` admits. -/
theorem accumulateIn_of_le {v w : DTypes} (h : v.le w = true)
    {out : Option DType} {outBinary : Option FloatFormat} {c : Op.Choice}
    (hv : accumulateIn out outBinary v c) : accumulateIn out outBinary w c :=
  ⟨fun hc => (hv.1 hc).of_le h, fun G hG => (hv.2 G hG).of_le h⟩

/-- Every rounding direction. -/
def directions : List FloatLib.Numerics.RoundingMode :=
  [.nearest, .nearestAway, .towardZero, .up, .down, .away, .stochastic]

theorem mem_directions (r : FloatLib.Numerics.RoundingMode) : r ∈ directions := by
  cases r <;> simp [directions]

/-- `a.le b`: every choice `a` admits, `b` admits: `b` is a `free` one; both bound the steps and `a`
by fewer; both test orders, or schedules, and `b` admits every one `a` lists; both test directions,
fused products or one shortcut, and `b` admits every answer `a` admits; or both are `dtype`, or
`accumulate`, codes and `b` names every element type `a` names. Every other pair is not compared. -/
def le : Code → Code → Bool
  | _, .free _ => true
  | .steps a, .steps b => decide (a ≤ b)
  | .orders _ (some l) _, .orders b _ _ => l.all b
  | .schedules _ (some l) _, .schedules b _ _ => l.all b
  | .rounding a, .rounding b => directions.all fun r => !a r || b r
  | .fma a, .fma b => [true, false].all fun taken => !a taken || b taken
  | .shortcut w a, .shortcut w' b =>
      sameName w w' && [true, false].all fun taken => !a taken || b taken
  | .dtype v, .dtype w => v.le w
  | .accumulate v, .accumulate w => v.le w
  | _, _ => false

/-- What a test of taking a word admits, a test above it by `le` admits. -/
theorem admits_of_le {a b : Bool → Bool}
    (h : ([true, false].all fun taken => !a taken || b taken) = true) {taken : Bool}
    (ha : a taken = true) : b taken = true := by
  cases taken <;> simp_all

/-- `le` is sound at every node, site and choice. -/
theorem le_sound {a b : Code} (h : a.le b = true) {op? : Option Operator}
    {direction : FloatLib.Numerics.RoundingMode} {site : Option Lean.Name} {c : Op.Choice}
    (ha : a.admitsAt op? direction site c = true) : b.admitsAt op? direction site c = true := by
  cases b with
  | free _ => rfl
  | steps kb =>
    cases a <;> simp_all [le, admitsAt]
    omega
  | orders b lb cb =>
    cases a with
    | orders a la ca =>
      cases la with
      | none => simp [le] at h
      | some l =>
        rcases op? with _ | ⟨_, _, op⟩
        · rfl
        · simp only [le, List.all_eq_true] at h
          simp only [admitsAt, List.all_eq_true] at ha ⊢
          exact fun s hs => h s.2 (ca l rfl s.2 (ha s hs))
    | _ => simp [le] at h
  | schedules b lb cb =>
    cases a with
    | schedules a la ca =>
      cases la with
      | none => simp [le] at h
      | some l =>
        rcases op? with _ | ⟨_, _, op⟩
        · rfl
        · simp only [le, List.all_eq_true] at h
          simp only [admitsAt, List.all_eq_true] at ha ⊢
          exact fun s hs => h s.2 (ca l rfl s.2 (ha s hs))
    | _ => simp [le] at h
  | rounding b =>
    cases a with
    | rounding a =>
      simp only [le, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at h
      simp only [admitsAt] at ha ⊢
      rcases h direction (mem_directions direction) with h | h
      · simp [h] at ha
      · exact h
    | _ => simp [le] at h
  | fma tb =>
    cases a with
    | fma ta => exact admits_of_le h ha
    | _ => simp [le] at h
  | shortcut w' tb =>
    cases a with
    | shortcut w ta =>
      simp only [le, Bool.and_eq_true, sameName_iff] at h
      obtain ⟨rfl, h⟩ := h
      exact admits_of_le h ha
    | _ => simp [le] at h
  | dtype _ => rfl
  | accumulate _ => rfl

end Code

/-- **What a code admits at a node of a lowered graph** whose values are stored in `out`, of binary
format `outBinary`, at the ports `ports` in scope: a value of `dtype` what it admits of the ports'
element types (`dtypeIn`), a value of `accumulate` what it admits of the node's partial sums
(`accumulateIn`), and every other code what `Code.admitsAt` decides at the node's operator, which
rounds to nearest. -/
def Code.graphHolds (code : Code) (out : Option DType) (outBinary : Option FloatFormat)
    (ports : List Port) (op? : Option Operator) (site : Option Lean.Name) (c : Op.Choice) : Prop :=
  match code with
  | .dtype w => dtypeIn w ports out
  | .accumulate w => accumulateIn out outBinary w c
  | code => code.admitsAt op? .nearest site c = true

/-- The test of a code at a node of a lowered graph whose values are stored in `out`: `dtypeTest`
for a value of `dtype`, partial sums in the result's format, which the value names
(`accumulateOwnTest`), for a value of `accumulate`, and `Code.admitsAt` for every other code; at a
scalar of no element type the first two fail. -/
def Code.graphTest (code : Code) (out : Option DType) (ports : List Port)
    (op? : Option Operator) (site : Option Lean.Name) (c : Op.Choice) : Bool :=
  match code with
  | .dtype w => out.isSome && dtypeTest w ports out
  | .accumulate w => c.accumulate.isEmpty && out.isSome && accumulateOwnTest w out
  | code => code.admitsAt op? .nearest site c

/-- What a code that reads only the choice (`Code.readsChoice`) admits at a node of a lowered
graph is what `Code.admitsAt` decides there. -/
theorem Code.graphHolds_iff {code : Code} (h : code.readsChoice = true) {out : Option DType}
    {outBinary : Option FloatFormat} {ports : List Port} {op? : Option Operator}
    {site : Option Lean.Name} {c : Op.Choice} :
    code.graphHolds out outBinary ports op? site c ↔ code.admitsAt op? .nearest site c = true := by
  cases code <;> simp_all [Code.readsChoice, Code.graphHolds]

/-- The test of a code at a node of a lowered graph is sound. -/
theorem Code.graphTest_sound {code : Code} {out : Option DType} {outBinary : Option FloatFormat}
    {ports : List Port} {op? : Option Operator} {site : Option Lean.Name} {c : Op.Choice}
    (h : code.graphTest out ports op? site c = true) :
    code.graphHolds out outBinary ports op? site c := by
  cases code with
  | dtype w =>
    simp only [Code.graphTest, Bool.and_eq_true] at h
    exact dtypeTest_sound h.2
  | accumulate w =>
    simp only [Code.graphTest, Bool.and_eq_true, List.isEmpty_iff] at h
    exact accumulateIn_of_test h.1.1 h.2
  | _ => exact h

/-- `le` is sound for what codes admit at the nodes of a lowered graph. -/
theorem Code.graphHolds_of_le {a b : Code} (h : a.le b = true) {out : Option DType}
    {outBinary : Option FloatFormat} {ports : List Port} {op? : Option Operator}
    {site : Option Lean.Name} {c : Op.Choice} (ha : a.graphHolds out outBinary ports op? site c) :
    b.graphHolds out outBinary ports op? site c := by
  cases b with
  | free _ => simp [Code.graphHolds, Code.admitsAt]
  | dtype w =>
    cases a <;> simp only [Code.le, Bool.false_eq_true] at h
    exact DTypes.Admits.of_le h ha
  | accumulate w =>
    cases a <;> simp only [Code.le, Bool.false_eq_true] at h
    exact Code.accumulateIn_of_le h ha
  | _ =>
    cases a with
    | dtype _ | accumulate _ => simp [Code.le] at h
    | _ =>
      simp only [Code.graphHolds] at ha ⊢
      exact Code.le_sound h ha

end TorchLean.IR
