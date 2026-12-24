/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Invoke
public import TorchLean.Verify.Run.OpProgram
public import TorchLean.Verify.Run.Settings

/-!
# Faster kernels of an operator

A faster algorithm for an operator is a function from its inputs to its outputs with the choice of
implementation it claims to run the operator at.

* `OpKernel f op` is a kernel of the operator `op` at the binary format `f`: its run, written for
  every scalar (`run`), and the choice it claims (`choice`: the order of each order site, how many
  words its outputs may lie from the computed ones, fused products, the formats of partial sums).
  Its program is the typed program of the one operator at `f` (`opProgram`), and its one outcome on
  an input is the trace of that program with the kernel at the operator step (`OpKernel.trace`,
  through `stepWith`), or a failure where that run is an error (`OpKernel.outcomes`).
* `OpKernel.Honors k`: on every input of its program, which has one, the kernel's run gives a trace
  the program allows at the kernel's choice. `OpKernel.honors_of_allows` reduces it to the operator
  (the kernel returns outputs the operator allows at its choice), and `OpKernel.honors_of_invokeAt`
  to the operator's run at a plain choice, where the program passes its checks (`opProgram_check`).
* `OpKernel.allowed_of_admits`: a kernel that honors its choice runs as every settings that admit
  the choice allow, so one proof serves every run whose settings admit it. `Won.admits` tests that
  the settings of a step admit a choice.
* `OpKernel.dots` is the family of kernels of the dot-product operators (`Op.dotCount?`: `matmul`
  and `contract`), each output entry a function `dot` of its terms, claimed at an order of every
  order site. `OpKernel.dots_runErased`, proved once for every such operator, scalar and order:
  where `dot` is the order's fold of the products, the kernel computes what the operator computes
  there.

The proof that a kernel honors its choice registers it with `@[kernel op]`
(`TorchLean.Verify.Run.Registry`), and the reference runtime then runs it where a run's settings
admit the choice. Kernels run on the reference runtime, at the binary formats, whose element types
have arithmetic. Kernels of integer and Boolean element types, such as Rust code read through
Aeneas, are not covered here.
-/

@[expose] public section

namespace TorchLean.IR

open IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

variable {ins outs : List Port}

/-- There is a binary format, so a kernel of every format is a proved kernel of one
(`checkKernel`). -/
instance : Nonempty FloatFormat := ⟨.binary32⟩

/-! ## Kernels -/

/-- **A kernel of the operator `op` at the binary format `f`**: a function from the operator's
inputs to its outputs, written for every scalar, and the choice it claims to run the operator at,
the settings it honors. -/
structure OpKernel (f : FloatFormat) (op : Op ins outs) where
  /-- The run, at every scalar. -/
  run : ∀ {α : Type} [Storage α] [Context α] [Op.Capabilities α], Port.Values α ins →
    Except String (Port.Values α outs)
  /-- The choice it claims to run the operator at. -/
  choice : Op.Choice := {}

namespace OpKernel

variable {f : FloatFormat} {op : Op ins outs}

/-- The operator of a kernel. -/
def operator (_ : OpKernel f op) : Operator := ⟨ins, outs, op⟩

/-- The run on erased values: the inputs read at the operator's ports, the run, its outputs. -/
def runErased {α : Type} [Storage α] [Context α] [Op.Capabilities α] (k : OpKernel f op)
    (xs : List (ErasedValue α)) : Except String (List (ErasedValue α)) := do
  let vs ← Port.Values.ofErased ins xs
  let ys ← k.run vs
  pure (Port.Values.toErased outs ys)

end OpKernel

/-- The erased values of the element type `d` on the reference runtime. -/
abbrev Values (d : DType) : Type :=
  List (@ErasedValue (Machine.reference.CarrierAt (some d)) (Machine.reference.storageAt (some d)))

/-- How a kernel runs at a step of the reference runtime: from the step's element type and its
erased inputs, its outputs. -/
abbrev Runner : Type := (d : DType) → Values d → Except String (Values d)

/-- The runner of a kernel: its run at the step's element type, with the runtime's arithmetic
there, and an error at an element type without one. -/
def OpKernel.runner {f : FloatFormat} {op : Op ins outs} (k : OpKernel f op) : Runner := fun d xs =>
  match Machine.reference.arithmetic d with
  | some ctx =>
    letI := Machine.reference.storage d
    letI := ctx
    letI := Machine.reference.capabilities d
    k.runErased xs
  | none => .error "kernel: an element type without arithmetic"

/-- **Step `i` of a typed program with the kernels `kernel?`**: an operator step at a scalar where
`kernel? i` gives a runner runs it on the step's inputs; every other step runs at the choice
`config i` as `Program.stepAt` runs it. -/
def stepWith (p : Program) (P : Program.Payload Machine.reference)
    (args : Array (Value Machine.reference)) (config : Nat → Op.Choice)
    (kernel? : Nat → Option Runner) (earlier : Array (List (Value Machine.reference)))
    (i : Nat) : Program.Step →
      Except String (List (Value Machine.reference) × FloatLib.Floats.ExecFloat.ConversionStatus)
  | .node (.op o refs) =>
      match kernel? i, p.scalar i with
      | some run, some e => do
          let inputs ← refs.toList.mapM fun r => do (← r.read earlier).toErased (some e)
          let results ← run e inputs
          pure (results.map (Value.ofErased (some e)), {})
      | _, _ => p.stepAt Machine.reference P args config earlier i (.node (.op o refs))
  | n => p.stepAt Machine.reference P args config earlier i n

namespace OpKernel

variable {f : FloatFormat} {op : Op ins outs}

/-- The trace of the kernel's program on `a`, with the kernel at its operator step. -/
def trace (k : OpKernel f op) (a : (opProgram (.binary f) op).Inputs) :
    Except String (Array (List (Value Machine.reference))) := do
  let p := opProgram (.binary f) op
  let (t, _) ← p.program.run Machine.reference p.payload a.1
    (stepWith p.program p.payload a.1 (fun _ => k.choice)
      (fun i => if i = ins.length then some k.runner else none))
  pure t

/-- **The outcomes of a kernel**: on each input one, the trace of its program with the kernel at
its operator step, or a failure where that run is an error. -/
def outcomes (k : OpKernel f op) (a : (opProgram (.binary f) op).Inputs)
    (o : Option (Array (List (Value Machine.reference)))) : Prop :=
  (k.trace a).toOption = o

end OpKernel

/-- **A kernel honors its choice**: its program has an input, and on every input the kernel's run
gives a trace the program allows at the kernel's choice. -/
class OpKernel.Honors {f : FloatFormat} {op : Op ins outs} (k : OpKernel f op) : Prop where
  /-- The program has an input. -/
  inputs : Nonempty (opProgram (.binary f) op).Inputs
  /-- The kernel's run, on every input. -/
  honors : ∀ a, ∃ t, k.trace a = .ok t ∧
    programAllowed (opProgram (.binary f) op) (fun _ c => c = k.choice) a t

/-! ## Honoring a choice -/

section Lemmas

variable {S β : Type}

/-- A relational run of two lists of steps passes through the table after the first. -/
theorem runSpec_append {step : Nat → S → FloatLib.Numerics.Refine.Spec (Array (List β)) (List β)} :
    ∀ {l₁ l₂ : List S} {e v : Array (List β)},
      IR.runSpec step (l₁ ++ l₂) e v ↔ ∃ m, IR.runSpec step l₁ e m ∧ IR.runSpec step l₂ m v
  | [], l₂, e, v => by simp [IR.runSpec]
  | n :: l₁, l₂, e, v => by
      simp only [List.cons_append, IR.runSpec]
      constructor
      · rintro ⟨vs, hs, hr⟩
        obtain ⟨m, h1, h2⟩ := runSpec_append.1 hr
        exact ⟨m, ⟨vs, hs, h1⟩, h2⟩
      · rintro ⟨m, ⟨vs, hs, h1⟩, h2⟩
        exact ⟨vs, hs, runSpec_append.2 ⟨m, h1, h2⟩⟩

/-- A run allows more where each of its steps does, at the steps it has. -/
theorem runSpec_mono_mem
    {impl spec : Nat → S → FloatLib.Numerics.Refine.Spec (Array (List β)) (List β)}
    {steps : List S} (h : ∀ n ∈ steps, ∀ i e vs, impl i n e vs → spec i n e vs)
    {e v : Array (List β)} (hr : IR.runSpec impl steps e v) : IR.runSpec spec steps e v :=
  IR.runSpec_mono_at steps (fun _ hj pre vs hv => h _ (List.getElem_mem hj) _ pre vs hv) hr

/-- Steps that each return outputs after every table of the earlier ones have a relational run. -/
theorem exists_runSpec {step : Nat → S → FloatLib.Numerics.Refine.Spec (Array (List β)) (List β)} :
    ∀ {l : List S} {e : Array (List β)},
      (∀ i (hi : i < l.length) earlier, ∃ vs, step (e.size + i) l[i] earlier vs) →
        ∃ v, IR.runSpec step l e v
  | [], e, _ => ⟨e, rfl⟩
  | n :: l, e, h => by
    obtain ⟨vs, hvs⟩ := h 0 (by simp) e
    obtain ⟨v, hv⟩ := exists_runSpec (l := l) (e := e.push vs) fun i hi earlier => by
      have := h (i + 1) (by simpa using hi) earlier
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
    exact ⟨v, vs, by simpa using hvs, hv⟩

end Lemmas

/-- The erased values of values of `ps` are one per port. -/
theorem length_toErased {α : Type} [Storage α] :
    ∀ (ps : List Port) (xs : Port.Values α ps), (Port.Values.toErased ps xs).length = ps.length
  | [], _ => rfl
  | _ :: ps, (_, xs) => congrArg (· + 1) (length_toErased ps xs)

/-- A `mapM` into `Except` succeeds where each element does. -/
theorem mapM_isOk {α β ε : Type} {f : α → Except ε β} :
    ∀ {l : List α}, (∀ a ∈ l, (f a).isOk = true) → (l.mapM f).isOk = true
  | [], _ => rfl
  | a :: l, h => by
    obtain ⟨b, hb⟩ : ∃ b, f a = .ok b := by
      have := h a (List.mem_cons_self ..)
      cases hfa : f a with
      | error e => simp [hfa, Except.isOk, Except.toBool] at this
      | ok b => exact ⟨b, rfl⟩
    have ih := mapM_isOk (l := l) fun x hx => h x (List.mem_cons_of_mem _ hx)
    cases hl : l.mapM f with
    | error e => simp [hl, Except.isOk, Except.toBool] at ih
    | ok bs => simp [List.mapM_cons, hb, hl, bind, Except.bind, pure, Except.pure, Except.isOk,
        Except.toBool]

namespace OpKernel

variable {f : FloatFormat} {op : Op ins outs}

/-- **A kernel that returns outputs its operator allows at its choice honors it**: on every inputs
at the operator's ports the kernel returns outputs that lie within the choice's steps of outputs the
operator allows at the kernel's choice. The operator has a value port and is no custom operation,
its program passes its checks, and each of its input ports has a value. -/
theorem honors_of_allows (k : OpKernel f op)
    (hscalar : (ins ++ outs).any (·.kind.isScalar) = true)
    (hcustom : (Program.Step.node (.op ⟨ins, outs, op⟩ (opRefs ins))).custom? = none)
    (hcheck : (opProgram (.binary f) op).program.check Machine.reference = .ok ())
    (hinputs : ∀ q ∈ ins, Nonempty (@Port.Carrier (Machine.reference.CarrierAt (some (.binary f)))
      (Machine.reference.storageAt (some (.binary f))) q))
    (h : ∀ ctx, Machine.reference.arithmetic (.binary f) = some ctx →
      letI := Machine.reference.storage (.binary f)
      letI := ctx
      letI := Machine.reference.capabilities (.binary f)
      ∀ (xs : Values (.binary f)) (vs : Port.Values (Machine.reference.Carrier (.binary f)) ins),
        Port.Values.ofErased ins xs = .ok vs →
        ∃ ys, k.runErased xs = .ok ys ∧ ∃ ws, (atChoice (readingAt (.binary f)) k.choice).allows op
          xs ws ∧ Witness.Near k.choice.steps (ys.map (Value.ofErased (some (.binary f))))
            (ws.map (Value.ofErased (some (.binary f))))) :
    k.Honors := by
  cases harith : Machine.reference.arithmetic (.binary f) with
  | none => exact absurd harith (by simp [Machine.reference, Reference.arithmetic])
  | some ctx =>
  let _ : Storage (Machine.reference.CarrierAt (some (.binary f))) :=
    Machine.reference.storageAt (some (.binary f))
  let _ : Context (Machine.reference.CarrierAt (some (.binary f))) := ctx
  let _ : Op.Capabilities (Machine.reference.CarrierAt (some (.binary f))) :=
    Machine.reference.capabilities (.binary f)
  refine ⟨opProgram_inputs_nonempty hinputs, fun a => ?_⟩
  have hP := opProgram_payload_check (d := .binary f) hcustom
  have hsz : a.1.size = (opProgram (.binary f) op).program.arity := by
    have := (opProgram_checkArguments_iff.1 a.2).1
    simpa [IR.Program.arity, opProgram_inputIndices] using this
  obtain ⟨m, hin⟩ := exists_runSpec (e := #[]) (l := ins.mapIdx fun k q => .node (.input k q))
    (step := fun i => (opProgram (.binary f) op).program.stepSpec
      (programSemantics k.choice) (opProgram (.binary f) op).payload a.1 i)
    fun i hi earlier => by
      have hi : i < ins.length := by simpa using hi
      obtain ⟨vs, fl, hs⟩ := opProgram_step_input a hi earlier
      refine ⟨vs, ?_⟩
      rw [List.getElem_mapIdx]
      exact ⟨fl, by simpa using hs⟩
  obtain ⟨hmsize, hmk⟩ := opProgram_inputs hin
  obtain ⟨xs, vs, hxs, hvs⟩ := opProgram_opInputs (d := .binary f) hmk
  have hsc := opProgram_scalar_op (d := .binary f) (op := op) hscalar
  obtain ⟨ys, hys, ws, hws, hnear⟩ := h ctx harith xs vs hvs
  -- the input steps are the evaluator's, under every semantics and with every kernel
  have hin_eq : ∀ (D : Nat → Program.Step → FloatLib.Numerics.Refine.Spec
      (Array (List (Value Machine.reference))) (List (Value Machine.reference))),
      (∀ (k' : Nat) (q : Port) i e vs, (∃ fl, (opProgram (.binary f) op).program.step
          Machine.reference (opProgram (.binary f) op).payload a.1 e i (.node (.input k' q)) =
            .ok (vs, fl)) → D i (.node (.input k' q)) e vs) →
      IR.runSpec D (ins.mapIdx fun k q => .node (.input k q)) #[] m := by
    intro D hD
    refine runSpec_mono_mem (fun n hn i e vs hs => ?_) hin
    obtain ⟨k', hk', rfl⟩ := List.mem_mapIdx.1 hn
    exact hD k' _ i e vs hs
  obtain ⟨yv, -, rfl⟩ : ∃ yv, k.run vs = .ok yv ∧ ys = Port.Values.toErased outs yv := by
    simp only [OpKernel.runErased, hvs, bind, Except.bind] at hys
    cases hr : k.run vs with
    | error e => simp [hr] at hys
    | ok yv =>
      simp only [hr, pure, Except.pure, Except.ok.injEq] at hys
      exact ⟨yv, rfl, hys.symm⟩
  have hker : k.runner (.binary f) xs = .ok (Port.Values.toErased outs yv) := by
    simp only [OpKernel.runner, harith]
    exact hys
  refine ⟨m.push ((Port.Values.toErased outs yv).map (Value.ofErased (some (.binary f)))), ?_, ?_⟩
  · obtain ⟨fl, hfl⟩ : ∃ fl, (opProgram (.binary f) op).program.run Machine.reference
        (opProgram (.binary f) op).payload a.1
        (stepWith (opProgram (.binary f) op).program (opProgram (.binary f) op).payload a.1
          (fun _ => k.choice) (fun i => if i = ins.length then some k.runner else none)) =
        .ok (m.push ((Port.Values.toErased outs yv).map (Value.ofErased (some (.binary f)))),
          fl) := by
      rw [Program.run_eq_ok_iff]
      refine ⟨hcheck, hP, hsz, ?_⟩
      rw [opProgram_steps]
      refine runSpec_append.2 ⟨m, hin_eq _ (fun k' q i e vs hs => hs), ?_⟩
      refine ⟨_, ⟨{}, ?_⟩, rfl⟩
      rw [hmsize]
      simp only [stepWith, ↓reduceIte, hsc]
      rw [hxs]
      simp only [hker, bind, Except.bind, pure, Except.pure]
    simp only [OpKernel.trace, hfl, bind, Except.bind, pure, Except.pure]
  · refine ⟨⟨fun _ => k.choice, fun _ => atProgramOp_iff.2 fun _ _ => rfl, hcheck, hP, hsz, ?_⟩, ?_⟩
    · rw [opProgram_steps]
      refine runSpec_append.2 ⟨m, hin_eq _ (fun k' q i e vs hs => hs), ?_⟩
      refine ⟨_, ?_, rfl⟩
      rw [hmsize]
      refine ⟨ws.map (Value.ofErased (some (.binary f))), hnear, ?_⟩
      simp only [Program.opSpec, hcustom, hsc, harith]
      exact ⟨xs, ws, hxs, hws, rfl⟩
    · apply mapM_isOk
      intro r hr
      simp only [opProgram, List.toList_toArray, List.mem_map, List.mem_range] at hr
      obtain ⟨j, hj, rfl⟩ := hr
      have hlen := length_toErased outs yv
      simp [Ref.read, ← hmsize, hj, hlen, pure, Except.pure, Except.isOk, Except.toBool]

/-- **A kernel that computes its operator at a plain choice honors it**: at a choice that takes no
shortcut and keeps partial sums in the result's format with no fused product
(`Shortcut.Runs`), where the operator's run at the choice returns outputs on inputs at its ports,
and the kernel returns the same outputs wherever the run does, at every scalar. -/
theorem honors_of_invokeAt (k : OpKernel f op)
    (hscalar : (ins ++ outs).any (·.kind.isScalar) = true)
    (hcustom : (Program.Step.node (.op ⟨ins, outs, op⟩ (opRefs ins))).custom? = none)
    (hcheck : (opProgram (.binary f) op).program.check Machine.reference = .ok ())
    (hinputs : ∀ q ∈ ins, Nonempty (@Port.Carrier (Machine.reference.CarrierAt (some (.binary f)))
      (Machine.reference.storageAt (some (.binary f))) q))
    (hruns : Shortcut.Runs k.choice)
    (heq : ∀ {α : Type} [Storage α] [Context α] [Op.Capabilities α]
      (xs ys : List (ErasedValue α)), op.invokeAt k.choice xs = .ok ys → k.runErased xs = .ok ys)
    (hrun : ∀ {α : Type} [Storage α] [Context α] [Op.Capabilities α] (xs : List (ErasedValue α))
      (vs : Port.Values α ins), Port.Values.ofErased ins xs = .ok vs →
      ∃ ys, op.invokeAt k.choice xs = .ok ys) :
    k.Honors :=
  k.honors_of_allows hscalar hcustom hcheck hinputs fun ctx _ => by
    let _ := Machine.reference.storage (.binary f)
    let _ := ctx
    let _ := Machine.reference.capabilities (.binary f)
    intro xs vs hvs
    obtain ⟨ys, hys⟩ := hrun xs vs hvs
    exact ⟨ys, heq xs ys hys, ys, (atChoice_iff_invokeAt hruns).2 hys, .inl rfl⟩

end OpKernel

/-! ## Kernels of dot products -/

/-- The choice that runs every order site of `op` in the order `order`. -/
def orderChoice (op : Op ins outs) (order : Tensor.ReduceOrder) : Op.Choice :=
  { orders := op.orders.map fun q => (q.1, order) }

namespace OpKernel

/-- The run of a dot kernel at a scalar: each output entry `dot` of its terms, the dot products of
the operator at the order `order` (`Op.dots?`). -/
def dotsRun {α : Type} [Storage α] [Context α] (op : Op ins outs)
    (dot : ∀ {α : Type} [Context α], (n : Nat) → (Fin n → α) → (Fin n → α) → α)
    (order : Tensor.ReduceOrder) (vs : Port.Values α ins) : Except String (Port.Values α outs) :=
  match (op.withChoice (orderChoice op order)).dots? vs with
  | some d => Port.Values.ofErased outs (d.output fun o => dot d.count (d.left o) (d.right o))
  | none => .error "kernel: the operator computes no dot products"

/-- **A kernel of a dot-product operator** at the format `f`: each output entry `dot` of its terms,
claimed at the order `order` at every order site. -/
def dots (f : FloatFormat) (op : Op ins outs)
    (dot : ∀ {α : Type} [Context α], (n : Nat) → (Fin n → α) → (Fin n → α) → α)
    (order : Tensor.ReduceOrder) : OpKernel f op where
  run := dotsRun op dot order
  choice := orderChoice op order

/-- **A dot kernel computes what its operator computes at its order**: for a dot-product operator
with an order site and a `dot` that is the order's fold of the products, wherever the operator's run
at the kernel's choice returns outputs, the kernel returns the same ones, at every scalar. -/
theorem dots_runErased {f : FloatFormat} {op : Op ins outs}
    {dot : ∀ {α : Type} [Context α], (n : Nat) → (Fin n → α) → (Fin n → α) → α}
    {order : Tensor.ReduceOrder}
    (hdot : ∀ {α : Type} [Context α] (n : Nat) (a b : Fin n → α),
      dot n a b = order.fold n (· + ·) 0 fun k => a k * b k)
    (hdots : op.dotCount?.isSome = true) (hne : op.orders ≠ [])
    {α : Type} [Storage α] [Context α] [Op.Capabilities α] {xs ys : List (ErasedValue α)}
    (h : op.invokeAt (dots f op dot order).choice xs = .ok ys) :
    (dots f op dot order).runErased xs = .ok ys := by
  obtain ⟨vs, rule, -, hvs, hr, -, rfl⟩ := Op.invokeAt_eq_ok_iff.1 h
  obtain ⟨d, hd⟩ : ∃ d, (op.withChoice (orderChoice op order)).dots? vs = some d := by
    have hiff : ((op.withChoice (orderChoice op order)).dots? vs).isSome =
        (op.withChoice (orderChoice op order)).dotCount?.isSome := by
      generalize op.withChoice _ = op'
      cases op' <;> rfl
    rw [Op.dotCount?_withChoice, hdots] at hiff
    exact Option.isSome_iff_exists.1 hiff
  have hord : d.order = order := by
    have h1 := Op.order?_of_dots? hd
    rw [Op.order?_withChoice_const op order rfl hne] at h1
    exact (Option.some.inj h1).symm
  have hfw := Op.toErased_forward_of_dots? hd hr
  have hrun : (dots f op dot order).run vs = .ok (rule.forward vs) := by
    show dotsRun op dot order vs = _
    simp only [dotsRun, hd]
    rw [show (d.output fun o => dot d.count (d.left o) (d.right o)) =
        Port.Values.toErased outs (rule.forward vs) by
      rw [hfw, hord]
      simp only [hdot]]
    exact Port.Values.ofErased_toErased outs _
  simp only [runErased, hvs, hrun, bind, Except.bind, pure, Except.pure]

end OpKernel

/-! ## Admitting a kernel's choice -/

/-- Every default of a typed program as a test of a choice at a step (`programDefaults`): the op
table's `ulps` entry, partial sums in formats that hold the step's values, and each shortcut word
forbidden by default untaken. -/
def programDefaultTests : List (Lean.Name × ((p : TypedProgram) → Fin p.program.nodes.size →
    Op.Choice → Bool)) :=
  (`ulps, fun p i c => match programOp? p i with
    | some ⟨_, _, op⟩ => decide (c.steps ≤ ulpsDefault op (stepPrecision p i))
    | none => true) ::
  (`accumulate, fun p i c => c.accumulate.all fun G =>
    (stepBinary p i).all fun f => decide (f.Extends G)) ::
  Shortcut.forbiddenByDefault.map fun w =>
    (w, fun _ _ c => !c.shortcuts.any (Code.sameName · w))

/-- Each default of a typed program has a test of its key that admits only choices it admits. -/
theorem programDefaultTests_sound {p : TypedProgram} {i : Fin p.program.nodes.size}
    {c : Op.Choice} {d} (hd : d ∈ programDefaults) :
    ∃ t ∈ programDefaultTests, t.1 = d.1 ∧ (t.2 p i c = true → d.2 p i c) := by
  simp only [programDefaults, List.mem_cons, List.mem_map] at hd
  rcases hd with rfl | rfl | ⟨w, hw, rfl⟩
  · refine ⟨_, List.mem_cons_self .., rfl, fun h => ?_⟩
    show atProgramOp p i fun op => c.steps ≤ ulpsDefault op (stepPrecision p i)
    rw [atProgramOp_iff]
    rintro ⟨_, _, op⟩ ho
    simp only [Option.mem_def] at ho
    simp only [ho] at h
    exact of_decide_eq_true h
  · refine ⟨_, List.mem_cons_of_mem _ (List.mem_cons_self ..), rfl, fun h => ?_⟩
    show accumulateAny (stepBinary p i) c
    intro G hG f hf
    simp only [List.all_eq_true] at h
    have h' := h G hG
    rw [Option.all_eq_true] at h'
    exact of_decide_eq_true (h' f hf)
  · refine ⟨_, List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_map_of_mem (f := fun w => (w, fun (_ : TypedProgram) (_ : Fin _)
        (c : Op.Choice) => !c.shortcuts.any (Code.sameName · w))) hw)), rfl, fun h hw' => ?_⟩
    have hany : c.shortcuts.any (Code.sameName · w) = true :=
      List.any_eq_true.mpr ⟨w, hw', Code.sameName_iff.mpr rfl⟩
    simp [hany] at h

/-- **Whether the settings `won` admit the choice `c` at step `i`**: every setting passes its test
(`Code.testAt`), and each default of a key a site leaves unset passes its own
(`programDefaultTests`). -/
def Won.admits (won : Won) (p : TypedProgram) (i : Fin p.program.nodes.size) (c : Op.Choice) :
    Bool :=
  won.all fun x => (x.2.all fun d => d.code.testAt p i x.1 c) &&
    programDefaultTests.all fun t => x.2.any (Code.sameName ·.key t.1) || t.2 p i c

/-- The test is sound: the settings admit every choice it accepts. -/
theorem Won.admits_sound {won : Won} {p : TypedProgram} {i : Fin p.program.nodes.size}
    {c : Op.Choice} (h : won.admits p i c = true) : won.Admits p i c := by
  intro x hx
  simp only [Won.admits, List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨hs, hd⟩ := h x hx
  refine ⟨fun d hd => Code.testAt_sound (hs d hd), fun d hmem hkey => ?_⟩
  obtain ⟨t, ht, hk, himp⟩ := programDefaultTests_sound (i := i) (c := c) hmem
  rcases hd t ht with hc | hc
  · obtain ⟨e, he, hn⟩ := List.any_eq_true.mp hc
    rw [Code.sameName_iff] at hn
    exact absurd (List.mem_map.2 ⟨e, he, hn.trans hk⟩) hkey
  · exact himp hc

namespace OpKernel

variable {f : FloatFormat} {op : Op ins outs}

/-- **A kernel that honors its choice runs as every settings that admit it allow**: where the
settings admit the kernel's choice at every step of its program, its run on every input gives a
trace they allow. -/
theorem allowed_of_admits (k : OpKernel f op) [honors : k.Honors] {S : Settings}
    (h : ∀ i, S.Admits (opProgram (.binary f) op) i k.choice)
    (a : (opProgram (.binary f) op).Inputs) :
    ∃ t, k.trace a = .ok t ∧
      programAllowed (opProgram (.binary f) op) (S.Admits (opProgram (.binary f) op)) a t := by
  obtain ⟨t, ht, hallowed⟩ := honors.honors a
  exact ⟨t, ht, programAllowed_mono (fun i _ hc => hc ▸ h i) hallowed⟩

end OpKernel

end TorchLean.IR
