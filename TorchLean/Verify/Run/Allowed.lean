/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Program.Spec
public import TorchLean.NN.IR.Total
public import TorchLean.Verify.Run.Code
public import TorchLean.Verify.Witness

/-!
# What a graph and a typed program may return

A graph of registered operators with its payload and names (`IR.LoweredGraph α`) and a typed program
on the reference runtime (`IR.TypedProgram`, such as an imported capture) are run at a choice of
implementation for each node (`Op.Choice`): the order of each order site, the schedule of each
schedule site, how many words each output may lie from the computed one, the formats of its partial
sums, whether it fuses products, and the shortcuts it takes. Given which choices each node admits:

* `graphAllowed g C` and `programAllowed p C` relate the inputs to the traces, the outputs of every
  node, that some run at choices `C` admits returns: at every node one choice admitted there gives
  both what its operator returns (`atChoice`) and how many words its outputs may lie from it;
* `graphRunAt` and `programRunAt` run every node at one choice, where the run computes it
  (`Computed`), and `graphRunAt_allowed` and `programRunAt_allowed` say that the trace is allowed
  under every `C` that admits those choices;
* `graphDefaults` and `programDefaults` are the choices admitted where the settings of a run leave a
  key unset: the op table's `ulps` entry, partial sums in formats that hold every value of the
  node's, and none of the words of `Shortcut.forbiddenByDefault`;
* `Code.holdsAt` is what a setting (`Code`) admits at a step of a typed program, with its sound test
  `Code.testAt`.

How far an output may lie from the computed one is counted in the words of the values' format: at a
typed program each step's element type (`Witness.Near`), at a graph its scalar's `Stored` instance.
`graphAllowed_total`: a checked graph whose operators check no input value has a trace on every
input.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

attribute [local instance high] Stored.toCapabilities

/-! ## Defaults -/

/-- The default of `ulps` at an operator at the precision `p`: the op table's entry
(`Op.Ulps.default?`), and `0` where it has none. -/
def ulpsDefault {ins outs : List Port} (op : Op ins outs) (p : Option Op.Ulps.Precision) : Nat :=
  match op.ulpsEntry, p with
  | some u, some p => (u.default? p).getD 0
  | _, _ => 0

/-! ## Graphs -/

section Graphs

variable {α : Type} [Storage α] [Context α] [Stored α]

/-- The choices a predicate on the choices of `n` nodes admits at position `i`: those it admits at
node `i`, and every choice past the last node. -/
def choiceAt {n : Nat} (C : Fin n → Op.Choice → Prop) (i : Nat) (c : Op.Choice) : Prop :=
  if h : i < n then C ⟨i, h⟩ c else True

/-- More choices at every node admit more choices at every position. -/
theorem choiceAt_mono {n : Nat} {C C' : Fin n → Op.Choice → Prop} (h : ∀ i c, C i c → C' i c)
    {i : Nat} {c : Op.Choice} (hc : choiceAt C i c) : choiceAt C' i c := by
  unfold choiceAt at hc ⊢
  split
  · rename_i hi
    simp only [hi, ↓reduceDIte] at hc
    exact h _ c hc
  · trivial

/-- **What node `i` of a graph allows under `C`**: outputs within the `steps` words
(`Stored.near`) of a choice `C` admits there of what the node's operator returns at that choice,
with its accumulators, fused products and shortcuts read at the scalar (`atChoice` at
`Stored.binary?`). One choice gives both the result and how far the outputs may lie from it. -/
def graphSemantics {n : Nat} (C : Fin n → Op.Choice → Prop) (i : Nat) : Op.Semantics α :=
  ⟨fun op xs ys => ∃ c, choiceAt C i c ∧
    ((atChoice (Stored.binary? (α := α)) c).relax (Stored.near c.steps)).allows op xs ys⟩

/-- A node allows more under more choices. -/
theorem graphSemantics_mono {n : Nat} {C C' : Fin n → Op.Choice → Prop}
    (h : ∀ i c, C i c → C' i c) (i : Nat) :
    graphSemantics (α := α) C i ≤ graphSemantics C' i :=
  fun _ _ _ => FloatLib.Numerics.Refine.Refines.of_le fun _ _ ⟨c, hc, hrun⟩ =>
    ⟨c, choiceAt_mono h hc, hrun⟩

/-- The inputs of a graph: values its input nodes read at their ports. -/
abbrev Inputs (g : Graph) : Type := {xs : List (ErasedValue α) // g.readsInputs xs = true}

/-- **The traces a lowered graph allows under `C`**: the tables of every node's outputs that its
relational run allows, node `i` under `graphSemantics C i`, from which its outputs read. -/
def graphAllowed (g : LoweredGraph α) (C : Fin g.graph.nodes.size → Op.Choice → Prop)
    (a : Inputs (α := α) g.graph) (t : Array (List (ErasedValue α))) : Prop :=
  g.graph.traces (graphSemantics C) g.payload a.1 t ∧
    (g.graph.outputs.toList.mapM fun (r : Ref) => r.read t).isOk = true

/-- A property of the operator at a node of a lowered graph: `admits` at its operator, and `True`
at a node without one. -/
def atGraphOp (g : LoweredGraph α) (n : Fin g.graph.nodes.size)
    (admits : ∀ {ins outs : List Port}, Op ins outs → Prop) : Prop :=
  match g.graph.nodes[n] with
  | .op ⟨_, _, op⟩ _ => admits op
  | _ => True

/-- The operator at a node of a lowered graph, `none` at a node without one. -/
def graphOp? (g : LoweredGraph α) (n : Fin g.graph.nodes.size) : Option Operator :=
  match g.graph.nodes[n] with
  | .op o _ => some o
  | _ => none

omit [Context α] [Stored α] in
/-- A property of the operator at a node holds of the operator `graphOp?` gives, if any. -/
theorem atGraphOp_iff {g : LoweredGraph α} {n : Fin g.graph.nodes.size}
    {admits : ∀ {ins outs : List Port}, Op ins outs → Prop} :
    atGraphOp g n admits ↔ ∀ o ∈ graphOp? g n, admits o.2.2 := by
  unfold atGraphOp graphOp?
  rcases g.graph.nodes[n] with _ | _ | ⟨⟨_, _, _⟩, _⟩ <;> simp


/-- What a lowered graph admits where the settings leave a key unset: for `ulps`, at each
operator, the op table's entry at the scalar's precision (`ulpsDefault`); for `accumulate`, partial
sums in formats that hold every value of the scalar's (`accumulateAny`); and for each shortcut word
forbidden by default, the choices that do not take it. -/
def graphDefaults : List (Lean.Name × ((g : LoweredGraph α) → Fin g.graph.nodes.size →
    Op.Choice → Prop)) :=
  (`ulps, fun g n c =>
    atGraphOp g n fun op => c.steps ≤ ulpsDefault op (Stored.precision α)) ::
  (`accumulate, fun _ _ c => accumulateAny ((Stored.binary? (α := α)).map (·.format)) c) ::
  Shortcut.forbiddenByDefault.map fun w => (w, fun _ _ c => w ∉ c.shortcuts)


/-- A graph allows more traces under more choices. -/
theorem graphAllowed_mono {g : LoweredGraph α} {C C' : Fin g.graph.nodes.size → Op.Choice → Prop}
    (h : ∀ i c, C i c → C' i c) {a : Inputs (α := α) g.graph} {t : Array (List (ErasedValue α))}
    (ht : graphAllowed g C a t) : graphAllowed g C' a t :=
  ⟨g.graph.traces_mono (graphSemantics_mono h) g.payload ht.1, ht.2⟩

/-- Every output a node allows under `C` is at the operator's output ports. -/
theorem graphSemantics_ports {n : Nat} (C : Fin n → Op.Choice → Prop) (i : Nat)
    {ins outs : List Port} (op : Op ins outs) (xs ys : List (ErasedValue α))
    (h : graphSemantics C i op xs ys) : ys.map Sigma.fst = outs := by
  obtain ⟨c, -, ys', hrun, hnear⟩ := h
  rw [Stored.near_ports hnear]
  exact atChoice_ports op xs ys' hrun

/-- **Every entry of a trace a lowered graph allows is at its node's ports**, whatever the
choices. -/
theorem graphAllowed_entry {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    {a : Inputs (α := α) g.graph} {t : Array (List (ErasedValue α))} (h : graphAllowed g C a t)
    (n : Fin g.graph.nodes.size) :
    ∃ vs, t[n.val]? = some vs ∧ vs.map Sigma.fst = g.graph.nodes[n].outs :=
  Graph.traces_entry (fun i => graphSemantics_ports C i) h.1 n n.isLt

/-- The outputs of node `n` in the trace `t` are at the node's ports. -/
def outputsAtPorts (g : LoweredGraph α) (n : Fin g.graph.nodes.size)
    (t : Array (List (ErasedValue α))) : Prop :=
  ∃ vs, t[n.val]? = some vs ∧ vs.map Sigma.fst = g.graph.nodes[n].outs

/-- The run of a lowered graph with node `n` at the choice `config n`, every node's outputs, where
every choice is one the run computes (`Computed`), the run succeeds and its outputs read; the
evaluator at each node's own choice. -/
def graphRunAt (g : LoweredGraph α) (config : Fin g.graph.nodes.size → Op.Choice)
    (a : Inputs (α := α) g.graph) : Option (Array (List (ErasedValue α))) :=
  if (List.finRange g.graph.nodes.size).all fun i => Computed (config i) then
    match g.graph.runAt (fun i => if h : i < g.graph.nodes.size then
        config ⟨i, h⟩ else {}) g.payload a.1 with
    | .ok t => if (g.graph.outputs.toList.mapM fun (r : Ref) => r.read t).isOk then some t
        else none
    | .error _ => none
  else none

/-- **A run of a graph at its choices is allowed**: where every choice of the configuration is one
`C` admits, the trace `graphRunAt` returns is one the graph allows under `C`. -/
theorem graphRunAt_allowed {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    {config : Fin g.graph.nodes.size → Op.Choice} (hC : ∀ n, C n (config n))
    {a : Inputs (α := α) g.graph} {t : Array (List (ErasedValue α))}
    (h : graphRunAt g config a = some t) : graphAllowed g C a t := by
  simp only [graphRunAt] at h
  split at h
  · rename_i hcomputed
    split at h
    · rename_i t' ht'
      split at h
      · rename_i hout
        cases h
        refine ⟨g.graph.traces_mono (S := fun i => Op.allowed ⟨fun _ c =>
            c = if h : i < g.graph.nodes.size then config ⟨i, h⟩ else {}⟩) ?_
          g.payload (Graph.traces_of_runAt (fun _ _ _ _ => rfl) ht'), hout⟩
        intro i
        have hcfg : choiceAt C i
            (if h : i < g.graph.nodes.size then config ⟨i, h⟩ else {}) := by
          unfold choiceAt
          by_cases hi : i < g.graph.nodes.size
          · simp only [hi, ↓reduceDIte]
            exact hC _
          · simp only [hi, ↓reduceDIte]
        have hcomp : Computed
            (if h : i < g.graph.nodes.size then config ⟨i, h⟩ else {}) := by
          by_cases hi : i < g.graph.nodes.size
          · simp only [hi, ↓reduceDIte]
            exact List.all_eq_true.1 hcomputed ⟨i, hi⟩ (List.mem_finRange _)
          · simp only [hi, ↓reduceDIte]
            rfl
        refine fun _ _ op => FloatLib.Numerics.Refine.Refines.of_le fun _ ys ⟨c, hc, hrun⟩ => ?_
        cases hc
        exact ⟨_, hcfg, ys, atChoice_of_invokeAt hcomp hrun, Stored.near_refl _ ys⟩
      · cases h
    · cases h
  · cases h

/-- **A run of the evaluator is allowed** under every predicate on the choices that admits the
empty choice, at which each operator computes as it is, at every node: a trace of `IR.Graph.run`
on the input whose outputs read. -/
theorem allowed_of_run {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    (hC : ∀ n, C n {}) (a : Inputs (α := α) g.graph) {t : Array (List (ErasedValue α))}
    (hrun : g.graph.run g.payload a.1 = .ok t)
    (hout : (g.graph.outputs.toList.mapM fun (r : Ref) => r.read t).isOk = true) :
    graphAllowed g C a t := by
  have hat (i : Nat) : choiceAt C i {} := by
    unfold choiceAt
    split
    · exact hC _
    · trivial
  exact ⟨g.graph.traces_mono (fun i => le_trans
      (Op.invokeSpec_le_allowed_of_keeps (C := ⟨fun _ c => c = {}⟩)
        fun op _ => ⟨{}, rfl, Op.withChoice_empty op⟩)
      (fun _ _ op => FloatLib.Numerics.Refine.Refines.of_le fun _ ys ⟨c, hc, hrun⟩ => by
        cases hc
        exact ⟨{}, hat i, ys, atChoice_of_invokeAt rfl hrun, Stored.near_refl _ ys⟩)) g.payload
    ((g.graph.traces_invokeSpec _ _ _).2 hrun), hout⟩

/-- A value at the port `p` with default entries, the zero tuple at a port of indices. A port of
indices with a bound of zero has no entry, and there it is a scalar value, which the port does not
read. -/
def defaultValue : Port → ErasedValue α
  | ⟨.value, s⟩ => ⟨⟨.value, s⟩, (default : Tensor α s)⟩
  | ⟨.frozen, s⟩ => ⟨⟨.frozen, s⟩, (default : Tensor α s)⟩
  | ⟨.detached, s⟩ => ⟨⟨.detached, s⟩, (default : Tensor α s)⟩
  | ⟨.bool, s⟩ => ⟨⟨.bool, s⟩, (default : Tensor Bool s)⟩
  | ⟨.integer signed width, s⟩ => ⟨⟨.integer signed width, s⟩, (default : Tensor (BitVec width) s)⟩
  | ⟨.index bounds, s⟩ =>
    if h : ∀ b ∈ bounds, 0 < b then
      ⟨⟨.index bounds, s⟩, Tensor.full s (Port.IndexTuple.zero bounds h)⟩
    else ⟨⟨.value, .scalar⟩, (default : Tensor α .scalar)⟩

/-- The port the first input node of `g` that reads the graph input `k` reads it at. -/
def inputPort (g : Graph) (k : Nat) : Option Port :=
  g.nodes.toList.findSome? fun
    | .input j p => if j == k then some p else none
    | _ => none

/-- The inputs a graph is read at by default: at each index its input nodes read, a value with
default entries at the first such node's port. -/
def defaultInputs (g : Graph) : List (ErasedValue α) :=
  let count := g.nodes.toList.foldl
    (fun m n => match n with | .input k _ => max m (k + 1) | _ => m) 0
  (List.range count).map fun k => defaultValue ((inputPort g k).getD ⟨.value, .scalar⟩)

omit [Stored α] in
/-- **The default inputs of a graph are at its input nodes' ports**, where nodes that read one graph
input read it at one port and each such port reads its default value. -/
theorem readsInputs_defaultInputs {g : Graph}
    (hport : ∀ k p q, Node.input k p ∈ g.nodes → Node.input k q ∈ g.nodes → p = q)
    (hread : ∀ k p, Node.input k p ∈ g.nodes → (p.read (defaultValue (α := α) p)).isOk = true) :
    g.readsInputs (defaultInputs (α := α) g) = true := by
  refine List.all_eq_true.2 fun n hn => ?_
  rcases n with ⟨k, p⟩ | _ | _ <;> try rfl
  have hn' : Node.input k p ∈ g.nodes := Array.mem_toList_iff.1 hn
  have hfind : inputPort g k = some p := by
    cases h : inputPort g k with
    | none => simpa using List.findSome?_eq_none_iff.1 h _ hn
    | some q =>
      obtain ⟨n, hm, hq⟩ := List.exists_of_findSome?_eq_some h
      rcases n with ⟨j, q'⟩ | _ | _ <;> simp at hq
      obtain ⟨rfl, rfl⟩ := hq
      exact congrArg some (hport _ _ _ (Array.mem_toList_iff.1 hm) hn')
  have hcount : ∀ (l : List Node) (m : Nat), (Node.input k p ∈ l ∨ k < m) →
      k < l.foldl (fun m n => match n with | .input k _ => max m (k + 1) | _ => m) m := by
    intro l
    induction l with
    | nil => exact fun m h => h.resolve_left (List.not_mem_nil)
    | cons n l ih =>
      intro m h
      refine ih _ ?_
      rcases h with h | h
      · rcases List.mem_cons.1 h with rfl | h
        · exact .inr (by simp)
        · exact .inl h
      · refine .inr ?_
        rcases n with _ | _ | _ <;> simp only [] <;> omega
  have hk : (defaultInputs (α := α) g)[k]? = some (defaultValue p) :=
    List.getElem?_map.trans <| (congrArg (Option.map _)
      (List.getElem?_range (hcount g.nodes.toList 0 (.inl hn)))).trans (by simp [hfind])
  simp only [hk]
  exact hread k p hn'

omit [Context α] in
/-- **Every default of a lowered graph admits the empty choice**: no word of a step's format, the
node's own partial sums and no shortcut. -/
theorem graphDefaults_empty {g : LoweredGraph α} {n : Fin g.graph.nodes.size} :
    ∀ d ∈ graphDefaults (α := α), d.2 g n {} := by
  intro d hd
  simp only [graphDefaults, List.mem_cons, List.mem_map] at hd
  rcases hd with rfl | rfl | ⟨w, -, rfl⟩
  · show atGraphOp g n fun op => (0 : Nat) ≤ ulpsDefault op (Stored.precision α)
    unfold atGraphOp
    split <;> simp
  · intro G hG; cases hG
  · intro hw; cases hw

/-- **A graph runs** where it passes `IR.Graph.check`, its operators check no input value
(`IR.Graph.isTotal`), and its constants and the default inputs (`defaultInputs`) are at their
ports. -/
def graphRuns (g : LoweredGraph α) : Bool :=
  g.graph.check.isOk && g.graph.isTotal (α := α) &&
    g.graph.readsConstants g.payload && g.graph.readsInputs (defaultInputs (α := α) g.graph)

/-- A well-formed graph runs (`graphRuns`) where its operators check no input value and its
constants and default inputs are at their ports, at sizes the check does not compute at. -/
theorem graphRuns_of_wellFormed {g : LoweredGraph α} (hg : g.graph.WellFormed)
    (htotal : g.graph.isTotal (α := α) = true) (hconst : g.graph.readsConstants g.payload = true)
    (hinputs : g.graph.readsInputs (defaultInputs (α := α) g.graph) = true) :
    graphRuns g = true := by
  simp only [graphRuns, Graph.check_ok_iff.2 hg, htotal, hconst, hinputs, Bool.and_true]
  rfl

/-- The evaluator runs a graph that runs (`graphRuns`) on every input, to a trace its outputs read
from (`IR.Graph.eval_ok_of_isTotal`). -/
theorem run_of_runs {g : LoweredGraph α} (h : graphRuns g = true) (a : Inputs (α := α) g.graph) :
    ∃ t, g.graph.run g.payload a.1 = .ok t ∧
      (g.graph.outputs.toList.mapM fun (r : Ref) => r.read t).isOk = true := by
  simp only [graphRuns, Bool.and_eq_true] at h
  obtain ⟨⟨⟨hchk, htot⟩, hconst⟩, -⟩ := h
  have hg : g.graph.check = .ok () := by
    cases hc : g.graph.check with
    | ok u => rfl
    | error e => rw [hc] at hchk; exact absurd hchk (by simp [Except.isOk, Except.toBool])
  obtain ⟨_, hev⟩ := Graph.eval_ok_of_isTotal (g := g.graph) hg htot a.2 hconst
  obtain ⟨t, hrun, hout⟩ := Except.bind_eq_ok_iff.1 hev
  exact ⟨t, hrun, by rw [hout]; rfl⟩

/-- **A checked graph of operators that check no input value has a trace on every input** under
every predicate that admits the empty choice at every node: the evaluator's run (`run_of_runs`,
`allowed_of_run`). The test is a computation (`graphRuns`). -/
theorem graphAllowed_total {g : LoweredGraph α} (h : graphRuns g = true)
    {C : Fin g.graph.nodes.size → Op.Choice → Prop} (hC : ∀ n, C n {})
    (a : Inputs (α := α) g.graph) : ∃ t, graphAllowed g C a t :=
  let ⟨t, hrun, hout⟩ := run_of_runs h a
  ⟨t, allowed_of_run hC a hrun hout⟩

end Graphs

/-! ## Typed programs -/

/-- **A typed program on the reference runtime**, with its payload and the names of its steps: an
imported capture. -/
structure TypedProgram where
  /-- The program. -/
  program : IR.Program
  /-- Its constants, custom programs, calls and device. -/
  payload : Program.Payload Program.Machine.reference
  /-- The names of its steps (`IR.Names`), none by default. -/
  names : Names := {}

open IR.Program (Machine Value)

/-- The inputs of a typed program: arguments of the types its input steps read
(`IR.Program.checkArguments`). -/
abbrev TypedProgram.Inputs (p : TypedProgram) : Type :=
  {args : Array (Value Machine.reference) //
    p.program.checkArguments 0 (args.toList.map (·.type)) = .ok ()}

/-- The values of the element type `d` on the reference runtime read as the words of a binary
format: the configured binary values of a binary format, and none at any other element type. -/
def readingAt : (d : DType) → Option (BinaryReading (Machine.reference.Carrier d))
  | .binary F => some (BinaryReading.binary F)
  | _ => none

/-- **What a step of a typed program allows at the choice `c`**: at an operator, outputs within
`c.steps` words (`Witness.Near`) of what it returns at `c`, with the accumulators, fused products
and shortcuts of `c` read at each element type (`atChoice` at `readingAt`); at a pullback, outputs
within `c.steps` words of the step's own. -/
def programSemantics (c : Op.Choice) : Program.Semantics Machine.reference where
  invoke d ctx := @atChoice _ (Machine.reference.storage d) ctx
    (Machine.reference.capabilities d) (readingAt d) c
  near _ := Witness.Near c.steps

/-- A property of the operator at a step of a typed program: `admits` at the operator of a graph
node or of a pullback, and `True` at any other step. -/
def atProgramOp (p : TypedProgram) (n : Fin p.program.nodes.size)
    (admits : ∀ {ins outs : List Port}, Op ins outs → Prop) : Prop :=
  match p.program.nodes[n].step with
  | .node (.op ⟨_, _, op⟩ _) | .pullback ⟨_, _, op⟩ _ _ => admits op
  | _ => True

/-- **The traces a typed program allows under `C`**: the tables of every step's outputs that its
checks and its relational run allow with step `i` at one choice `c i` (`programSemantics`), which
`C` admits at each step with an operator, from which its outputs read. One choice gives both a
step's results and how far its outputs may lie from them. -/
def programAllowed (p : TypedProgram) (C : Fin p.program.nodes.size → Op.Choice → Prop)
    (a : p.Inputs) (t : Array (List (Value Machine.reference))) : Prop :=
  (∃ c : Nat → Op.Choice, (∀ i, atProgramOp p i fun _ => C i (c i)) ∧
    p.program.traces (fun i => programSemantics (c i)) p.payload a.1 t) ∧
    (p.program.outputs.toList.mapM fun (r : Ref) => r.read t).isOk = true

/-- The operator at a step of a typed program: that of a graph node or of a pullback, and `none`
at any other step. -/
def programOp? (p : TypedProgram) (n : Fin p.program.nodes.size) : Option Operator :=
  match p.program.nodes[n].step with
  | .node (.op o _) | .pullback o _ _ => some o
  | _ => none

/-- A property of the operator at a step holds of the operator `programOp?` gives, if any. -/
theorem atProgramOp_iff {p : TypedProgram} {n : Fin p.program.nodes.size}
    {admits : ∀ {ins outs : List Port}, Op ins outs → Prop} :
    atProgramOp p n admits ↔ ∀ o ∈ programOp? p n, admits o.2.2 := by
  unfold atProgramOp programOp?
  rcases p.program.nodes[n].step with
    (_ | _ | ⟨⟨_, _, _⟩, _⟩) | _ | _ | _ | ⟨⟨_, _, _⟩, _, _⟩ | _ <;> simp

/-- The direction step `n` of a typed program rounds in: a conversion step's declared direction,
and nearest, ties to even, at every other step, as TorchLean computes. -/
def stepRounding (p : TypedProgram) (n : Fin p.program.nodes.size) :
    FloatLib.Numerics.RoundingMode :=
  match p.program.nodes[n].step with
  | .cast mode .. => roundingOf mode
  | _ => .nearest

/-- The binary format of the values of step `n`, where its element type is one. -/
def stepBinary (p : TypedProgram) (n : Nat) : Option FloatFormat :=
  match p.program.scalar n with
  | some (.binary f) => some f
  | _ => none

/-- The precision of the op table's bounds at step `n`: its binary format's. -/
def stepPrecision (p : TypedProgram) (n : Nat) : Option Op.Ulps.Precision :=
  (stepBinary p n).bind precisionOf

/-- The ports of step `n` a setting at a site reads: a graph node's (`nodePorts`), and the result
port of any other step. -/
def stepPorts (p : TypedProgram) (n : Fin p.program.nodes.size) (site : Option Lean.Name) :
    List Port :=
  match p.program.nodes[n].step with
  | .node node => nodePorts site node
  | step => step.outs

/-- **What a code admits at step `n` of a typed program**: a value of `dtype` what it admits of the
step's element types (`dtypeIn`), a value of `accumulate` what it admits of the choice's partial
sums against the step's element type (`accumulateIn`), and every other code what `Code.admitsAt`
decides at the step's operator and rounding direction. -/
def Code.holdsAt (code : Code) (p : TypedProgram) (n : Fin p.program.nodes.size)
    (site : Option Lean.Name) (c : Op.Choice) : Prop :=
  match code with
  | .dtype v => dtypeIn v (stepPorts p n site) (p.program.scalar n.val)
  | .accumulate v => accumulateIn (p.program.scalar n.val) (stepBinary p n.val) v c
  | code => code.admitsAt (programOp? p n) (stepRounding p n) site c = true

/-- The test of a code at step `n` of a typed program: `dtypeTest` on the step's element types for
a value of `dtype`, partial sums in the step's own format named by the value for a value of
`accumulate` (`accumulateOwnTest`), and `Code.admitsAt` for every other code. -/
def Code.testAt (code : Code) (p : TypedProgram) (n : Fin p.program.nodes.size)
    (site : Option Lean.Name) (c : Op.Choice) : Bool :=
  match code with
  | .dtype v => dtypeTest v (stepPorts p n site) (p.program.scalar n.val)
  | .accumulate v => c.accumulate.isEmpty && accumulateOwnTest v (p.program.scalar n.val)
  | code => code.admitsAt (programOp? p n) (stepRounding p n) site c

/-- What a code that reads only the choice (`Code.readsChoice`) admits at a step of a typed
program is what `Code.admitsAt` decides there. -/
theorem Code.holdsAt_iff {code : Code} (h : code.readsChoice = true) {p : TypedProgram}
    {n : Fin p.program.nodes.size} {site : Option Lean.Name} {c : Op.Choice} :
    code.holdsAt p n site c ↔ code.admitsAt (programOp? p n) (stepRounding p n) site c = true := by
  cases code <;> simp_all [Code.readsChoice, Code.holdsAt]

/-- The test of a code at a step of a typed program is sound. -/
theorem Code.testAt_sound {code : Code} {p : TypedProgram} {n : Fin p.program.nodes.size}
    {site : Option Lean.Name} {c : Op.Choice} (h : code.testAt p n site c = true) :
    code.holdsAt p n site c := by
  cases code with
  | dtype v => exact dtypeTest_sound h
  | accumulate v =>
    simp only [Code.testAt, Bool.and_eq_true, List.isEmpty_iff] at h
    exact accumulateIn_of_test h.1 h.2
  | _ => exact h

/-- `le` is sound for what codes admit at the steps of a typed program. -/
theorem Code.holdsAt_of_le {a b : Code} (h : a.le b = true) {p : TypedProgram}
    {n : Fin p.program.nodes.size} {site : Option Lean.Name} {c : Op.Choice}
    (ha : a.holdsAt p n site c) : b.holdsAt p n site c := by
  cases b with
  | free => simp [Code.holdsAt, Code.admitsAt]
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
      simp only [Code.holdsAt] at ha ⊢
      exact Code.le_sound h ha

/-- What a typed program admits where the settings leave a key unset: for `ulps`, at each
operator, the op table's entry at the step's precision (`ulpsDefault`); for `accumulate`, partial
sums in formats that hold every value of the step's (`accumulateAny`); and for each shortcut word
forbidden by default, the choices that do not take it. -/
def programDefaults : List (Lean.Name × ((p : TypedProgram) →
    Fin p.program.nodes.size → Op.Choice → Prop)) :=
  (`ulps, fun p n c =>
    atProgramOp p n fun op => c.steps ≤ ulpsDefault op (stepPrecision p n)) ::
  (`accumulate, fun p n c => accumulateAny (stepBinary p n) c) ::
  Shortcut.forbiddenByDefault.map fun w => (w, fun _ _ c => w ∉ c.shortcuts)

/-- A typed program allows more traces under more choices. -/
theorem programAllowed_mono {p : TypedProgram} {C C' : Fin p.program.nodes.size → Op.Choice → Prop}
    (h : ∀ i c, C i c → C' i c) {a : p.Inputs} {t : Array (List (Value Machine.reference))}
    (ht : programAllowed p C a t) : programAllowed p C' a t :=
  let ⟨⟨c, hc, ht⟩, hout⟩ := ht
  ⟨⟨c, fun i => atProgramOp_iff.2 fun o ho => h i _ (atProgramOp_iff.1 (hc i) o ho), ht⟩, hout⟩

/-- The run of a typed program with step `n` at the choice `config n` on the reference runtime,
every step's outputs, where every choice is one the run computes (`Computed`), the run succeeds and
its outputs read. -/
def programRunAt (p : TypedProgram) (config : Fin p.program.nodes.size → Op.Choice)
    (a : p.Inputs) : Option (Array (List (Value Machine.reference))) :=
  let cfg := fun i => if h : i < p.program.nodes.size then config ⟨i, h⟩ else {}
  if (List.finRange p.program.nodes.size).all fun i => Computed (config i) then
    match p.program.run Machine.reference p.payload a.1
        (p.program.stepAt Machine.reference p.payload a.1 cfg) with
    | .ok (t, _) => if (p.program.outputs.toList.mapM fun (r : Ref) => r.read t).isOk then some t
        else none
    | .error _ => none
  else none

/-- **A run of a typed program at its choices is allowed**: where every choice of the configuration
is one `C` admits, the trace `programRunAt` returns on the reference runtime is one the program
allows under `C`. -/
theorem programRunAt_allowed {p : TypedProgram} {C : Fin p.program.nodes.size → Op.Choice → Prop}
    {config : Fin p.program.nodes.size → Op.Choice} (hC : ∀ n, C n (config n)) {a : p.Inputs}
    {t : Array (List (Value Machine.reference))} (h : programRunAt p config a = some t) :
    programAllowed p C a t := by
  simp only [programRunAt] at h
  split at h
  · rename_i hcomputed
    split at h
    · rename_i t' flags ht'
      split at h
      · rename_i hout
        cases h
        let cfg := fun i => if h : i < p.program.nodes.size then
          config ⟨i, h⟩ else {}
        have hcfg (i : Fin p.program.nodes.size) : C i (cfg i) := by
          simp only [cfg, i.isLt, ↓reduceDIte]
          exact hC i
        have hcomp (i : Nat) : Computed (cfg i) := by
          by_cases hi : i < p.program.nodes.size
          · simp only [cfg, hi, ↓reduceDIte]
            exact List.all_eq_true.1 hcomputed ⟨i, hi⟩ (List.mem_finRange _)
          · simp only [cfg, hi, ↓reduceDIte]
            rfl
        let S : Nat → Program.Semantics Machine.reference := fun i =>
          ⟨fun d ctx => @Op.allowed _ (Machine.reference.storage d) ctx
            (Machine.reference.capabilities d) ⟨fun _ c => c = cfg i⟩, fun _ => Eq⟩
        have hS (i : Nat) : S i ≤ programSemantics (cfg i) :=
          ⟨fun d ctx _ _ op => FloatLib.Numerics.Refine.Refines.of_le fun _ _ ⟨c, hc, hrun⟩ => by
              cases hc
              exact @atChoice_of_invokeAt _ (Machine.reference.storage d) ctx
                (Machine.reference.capabilities d) (readingAt d) _ (hcomp i) _ _ op _ _ hrun,
            fun _ vs ws h => .inl h⟩
        exact ⟨⟨cfg, fun i => atProgramOp_iff.2 fun _ _ => hcfg i,
          IR.Program.traces_mono hS (IR.Program.traces_of_run_stepAt
            (S := S) (C := fun i => ⟨fun _ c => c = cfg i⟩) (fun _ _ _ => rfl)
            (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) ht')⟩, hout⟩
      · cases h
    · cases h
  · cases h

end TorchLean.IR
