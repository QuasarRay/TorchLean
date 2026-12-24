/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.Tensor.Op.Semantics

/-!
# Graph specs composed from operator relations

`IR.runSpec step steps` is the relational form of `IR.runFrom`: each step, at its id (the number of
entries before it), may return any outputs `step` allows from the outputs so far, which are
appended. It serves graphs and typed programs alike, and `runFrom_eq_ok_iff` says that a run of
functions is the relational run of their specs. `runSpec_refines` composes refinement along a run:
steps that refine steps, under outputs related row by row by any relation (`IR.Rows`), give runs
that refine runs, so a claim about a whole run is proved from one claim per step.
`runSpec_mono` and `runSpec_map` are the case of one relation and the run of mapped steps.

`IR.Node.spec S` is what a node may return under an operator semantics `S`
(`TorchLean.Op.Semantics`): at a registered operator other than a custom one, any outputs `S`
allows on the values its references read; at a custom node, an input or a constant, the node's own
outputs (`IR.Node.eval`). `IR.Graph.traces S` runs the nodes relationally, node `i` under `S i`,
and relates the graph's inputs to the tables of every node's outputs; `IR.Graph.specAt S` reads
the graph's outputs off them, and `IR.Graph.spec S` is the case of one semantics at every node.
One definition serves every semantics:

- `Graph.traces_invokeSpec` and `Graph.spec_invokeSpec`: under the operator table's semantics
  `Op.invokeSpec` the traces are the run and the spec is the evaluator, for every graph;
- `Graph.specAt_mono`, `Graph.spec_mono`: graph refinement composes from operator refinement,
  node by node, `S i ≤ S' i` giving `g.specAt S` refining `g.specAt S'` to the bits, for every
  graph;
- `Graph.refines_specAt`, `Graph.refines_spec`: the evaluator refines the spec for every semantics
  above the table's at each node, such as `Op.allowed C` for choices `C` that admit each operator's
  own choice.

`IR.Graph.runAt config` runs node `i` at the choice `config i` (`IR.Node.evalAt`: `Op.invokeAt`
at an operator other than a custom one), and `Graph.traces_of_runAt` proves that its trace is one
the graph allows under every predicate on choices that admits `config i` at each node `i`.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Numerics.Refine (Spec Refines Level.bits)

/-- **The relational run** of `steps` after the outputs `earlier`: each step, at its id (the number
of entries before it), may return any outputs `step` allows from the outputs so far, which are
appended. `runFrom` for relations, for graphs and typed programs alike. -/
def runSpec {S β : Type} (step : Nat → S → Spec (Array (List β)) (List β)) :
    List S → Spec (Array (List β)) (Array (List β))
  | [] => fun earlier values => values = earlier
  | n :: rest => fun earlier values =>
      ∃ vs, step earlier.size n earlier vs ∧ runSpec step rest (earlier.push vs) values

/-- Tables of outputs related row by row and entry by entry by `R`. -/
def Rows {β β' : Type} (R : β → β' → Prop) (a : Array (List β)) (a' : Array (List β')) : Prop :=
  List.Forall₂ (List.Forall₂ R) a.toList a'.toList

/-- Tables related row by row have one size. -/
theorem Rows.size_eq {β β' : Type} {R : β → β' → Prop} {a : Array (List β)}
    {a' : Array (List β')} (h : Rows R a a') : a.size = a'.size := by
  simpa using h.length_eq

/-- Tables related row by row stay related with one related row appended to each. -/
theorem Rows.push {β β' : Type} {R : β → β' → Prop} {a : Array (List β)} {a' : Array (List β')}
    (h : Rows R a a') {vs : List β} {vs' : List β'} (hv : List.Forall₂ R vs vs') :
    Rows R (a.push vs) (a'.push vs') := by
  simpa only [Rows, Array.toList_push] using List.rel_append h (.cons hv .nil)

section Run

variable {S β : Type}

/-- A run of functions into `Except` succeeds with `values` exactly when the relational run of
their specs allows `values`. -/
theorem runFrom_eq_ok_iff {ε : Type} {step : Array (List β) → Nat → S → Except ε (List β)} :
    ∀ {steps : List S} {earlier values : Array (List β)},
      runFrom step earlier steps = .ok values ↔
        runSpec (fun i n => Except.spec fun e => step e i n) steps earlier values
  | [], earlier, values => by
      simp only [runFrom_nil, pure, Except.pure, Except.ok.injEq, runSpec]
      exact eq_comm
  | n :: rest, earlier, values => by
      rw [runFrom_cons, Except.bind_eq_ok_iff]
      exact exists_congr fun vs => and_congr Iff.rfl runFrom_eq_ok_iff

/-- **Refinement composes along runs.** Steps that refine steps, under tables related row by row
by any relation `R` (the same values, or an implementation's values that stand for the spec's),
give runs that refine runs. `Refines.seq` along the steps. -/
theorem runSpec_refines {S' β' : Type} {R : β → β' → Prop}
    {impl : Nat → S → Spec (Array (List β)) (List β)}
    {spec : Nat → S' → Spec (Array (List β')) (List β')} {steps : List S} {steps' : List S'}
    (h : List.Forall₂ (fun n n' => ∀ i, Refines (Rows R) (List.Forall₂ R) (impl i n) (spec i n'))
      steps steps') :
    Refines (Rows R) (Rows R) (runSpec impl steps) (runSpec spec steps') := by
  induction h with
  | nil => exact fun e e' he v hv => ⟨e', rfl, hv ▸ he⟩
  | cons hn _ ih =>
      rintro e e' he v ⟨vs, hvs, hrest⟩
      obtain ⟨vs', hvs', hr⟩ := hn e.size he hvs
      obtain ⟨v', hv', hvv⟩ := ih (he.push hr) hrest
      exact ⟨v', ⟨vs', he.size_eq ▸ hvs', hv'⟩, hvv⟩

/-- A relational run appends one entry per step. -/
theorem runSpec_size {step : Nat → S → Spec (Array (List β)) (List β)} :
    ∀ {steps : List S} {e v : Array (List β)}, runSpec step steps e v →
      v.size = e.size + steps.length
  | [], _, _, h => by simp [runSpec] at h; simp [h]
  | _ :: rest, e, _, ⟨vs, _, hrest⟩ => by
      rw [runSpec_size hrest, Array.size_push, List.length_cons]
      omega

/-- A relational run keeps the entries before it. -/
theorem runSpec_prefix {step : Nat → S → Spec (Array (List β)) (List β)} :
    ∀ {steps : List S} {e v : Array (List β)}, runSpec step steps e v →
      ∀ k, k < e.size → v[k]? = e[k]?
  | [], _, _, h, _, _ => by simp [runSpec] at h; simp [h]
  | _ :: rest, e, _, ⟨vs, _, hrest⟩, k, hk => by
      rw [runSpec_prefix hrest k (by simp; omega), Array.getElem?_push_lt hk,
        Array.getElem?_eq_getElem hk]

/-- **The entry of step `j` of a relational run** is what the step allows at its id from the
entries before it. -/
theorem runSpec_entry {step : Nat → S → Spec (Array (List β)) (List β)} :
    ∀ {steps : List S} {e v : Array (List β)}, runSpec step steps e v →
      ∀ j (hj : j < steps.length), ∃ pre vs, pre.size = e.size + j ∧
        step (e.size + j) steps[j] pre vs ∧ v[e.size + j]? = some vs
  | [], _, _, _, j, hj => absurd hj (by simp)
  | n :: rest, e, v, ⟨vs, hvs, hrest⟩, 0, _ =>
      ⟨e, vs, rfl, hvs, by
        rw [Nat.add_zero, runSpec_prefix hrest e.size (by simp), Array.getElem?_push_size]⟩
  | n :: rest, e, v, ⟨vs, _, hrest⟩, j + 1, hj => by
      obtain ⟨pre, ws, hp, hw, hv⟩ := runSpec_entry hrest j (by simpa using hj)
      refine ⟨pre, ws, by rw [hp, Array.size_push]; omega, ?_, ?_⟩
      · simpa [Array.size_push, Nat.add_assoc, Nat.add_comm 1 j] using hw
      · simpa [Array.size_push, Nat.add_assoc, Nat.add_comm 1 j] using hv

/-- **A run allows more where each of its steps does**: a step that allows more at the id it runs
at, after the entries before it, gives a run that allows more. -/
theorem runSpec_mono_at {impl spec : Nat → S → Spec (Array (List β)) (List β)} :
    ∀ (steps : List S) {e v : Array (List β)},
      (∀ j (hj : j < steps.length) (pre : Array (List β)) (vs : List β),
        impl (e.size + j) steps[j] pre vs → spec (e.size + j) steps[j] pre vs) →
      runSpec impl steps e v → runSpec spec steps e v
  | [], _, _, _, hv => hv
  | n :: rest, e, _, h, ⟨vs, hvs, hrest⟩ =>
      ⟨vs, h 0 (Nat.zero_lt_succ _) e vs hvs, runSpec_mono_at rest (fun j hj pre ws hw => by
        have hj' : j + 1 < (n :: rest).length := by simpa using hj
        have hsz : (e.push vs).size + j = e.size + (j + 1) := by
          rw [Array.size_push]; omega
        rw [hsz] at hw ⊢
        exact h (j + 1) hj' pre ws hw) hrest⟩

/-- A run of steps that allow more allows more. -/
theorem runSpec_mono {impl spec : Nat → S → Spec (Array (List β)) (List β)}
    (h : ∀ i n e vs, impl i n e vs → spec i n e vs) (steps : List S) {e v : Array (List β)} :
    runSpec impl steps e v → runSpec spec steps e v :=
  runSpec_mono_at steps fun _ _ pre vs => h _ _ pre vs

/-- A run of steps that allow the same outputs allows the same tables. -/
theorem runSpec_congr {impl spec : Nat → S → Spec (Array (List β)) (List β)}
    (h : ∀ i n e vs, impl i n e vs ↔ spec i n e vs) (steps : List S) {e v : Array (List β)} :
    runSpec impl steps e v ↔ runSpec spec steps e v :=
  ⟨runSpec_mono (fun i n e vs => (h i n e vs).1) steps,
    runSpec_mono (fun i n e vs => (h i n e vs).2) steps⟩

/-- **A run each of whose steps is one of a family of steps is a run of members of the family**:
where what `impl` allows at each step, some member `x` of the family `spec` allows, one with
`Q i x` at the step of id `i`, a run of `impl` is a run of `spec` at one member per step. -/
theorem runSpec_exists {X : Type*} [Nonempty X] {impl : Nat → S → Spec (Array (List β)) (List β)}
    {spec : Nat → X → S → Spec (Array (List β)) (List β)} {Q : Nat → X → Prop} :
    ∀ (steps : List S) {e v : Array (List β)},
      (∀ j (hj : j < steps.length) (pre : Array (List β)) (vs : List β),
        impl (e.size + j) steps[j] pre vs →
          ∃ x, Q (e.size + j) x ∧ spec (e.size + j) x steps[j] pre vs) →
      runSpec impl steps e v → ∃ x : Nat → X,
        (∀ j < steps.length, Q (e.size + j) (x (e.size + j))) ∧
        runSpec (fun i => spec i (x i)) steps e v
  | [], _, _, _, hv => ⟨fun _ => Classical.arbitrary X, by simp, hv⟩
  | n :: rest, e, _, h, ⟨vs, hvs, hrest⟩ => by
      have hsz (j : Nat) : (e.push vs).size + j = e.size + (j + 1) := by
        rw [Array.size_push]; omega
      obtain ⟨x₀, hQ₀, hx₀⟩ := h 0 (Nat.zero_lt_succ _) e vs hvs
      obtain ⟨x, hQ, hx⟩ := runSpec_exists rest (fun j hj pre ws hw => by
        have hj' : j + 1 < (n :: rest).length := by simpa using hj
        rw [hsz] at hw ⊢
        exact h (j + 1) hj' pre ws hw) hrest
      have hne (j : Nat) : (e.push vs).size + j ≠ e.size := by rw [hsz]; omega
      refine ⟨Function.update x e.size x₀, fun j hj => ?_, vs, ?_, ?_⟩
      · cases j with
        | zero => simpa using hQ₀
        | succ j =>
          have := hQ j (by simpa using hj)
          rw [← hsz, Function.update_of_ne (hne j)]
          exact this
      · simpa using hx₀
      · refine runSpec_mono_at rest (fun j _ pre ws hw => ?_) hx
        rw [Function.update_of_ne (hne j)]
        exact hw

/-- The run of mapped steps is the run of the steps read through the map. -/
theorem runSpec_map {S' : Type} (f : S → S') (step : Nat → S' → Spec (Array (List β)) (List β)) :
    ∀ steps : List S, runSpec step (steps.map f) = runSpec (fun i n => step i (f n)) steps
  | [] => rfl
  | n :: rest => by
      funext e v
      simp only [List.map_cons, runSpec, runSpec_map f step rest]

end Run

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- **What node `n` with id `id` may return under `S`**: at a registered operator other than a
custom one, any outputs `S` allows on the values its references read; at a custom node, an input
or a constant, its own outputs (`Node.eval`, split as `evalOp` splits it). -/
def Node.spec (S : Op.Semantics α) (payload : Payload α) (inputs : List (ErasedValue α))
    (id : Nat) : Node → Spec (Array (List (ErasedValue α))) (List (ErasedValue α))
  | .op ⟨_, _, .custom name shapes output⟩ refs => fun earlier vs =>
      evalOp payload earlier id refs ⟨_, _, .custom name shapes output⟩ = .ok vs
  | .op ⟨_, _, f⟩ refs => fun earlier vs =>
      ∃ xs, refs.toList.mapM (·.read earlier) = .ok xs ∧ S f xs vs
  | n => fun earlier vs => n.eval payload inputs earlier id = .ok vs

/-- A node allows more under a semantics that allows more. -/
theorem Node.spec_mono {S S' : Op.Semantics α} (h : S ≤ S') (payload : Payload α)
    (inputs : List (ErasedValue α)) (id : Nat) (n : Node) (earlier : Array (List (ErasedValue α)))
    (vs : List (ErasedValue α)) :
    n.spec S payload inputs id earlier vs → n.spec S' payload inputs id earlier vs := by
  unfold Node.spec
  split
  · exact fun hv => hv
  · rintro ⟨xs, hr, hs⟩
    obtain ⟨_, hs', rfl⟩ := h _ _ _ rfl hs
    exact ⟨xs, hr, hs'⟩
  · exact fun hv => hv

/-- Under the table's semantics a node allows exactly its own outputs. -/
theorem Node.spec_invokeSpec (payload : Payload α) (inputs : List (ErasedValue α)) (id : Nat)
    (n : Node) (earlier : Array (List (ErasedValue α))) (vs : List (ErasedValue α)) :
    n.spec Op.invokeSpec payload inputs id earlier vs ↔
      n.eval payload inputs earlier id = .ok vs := by
  unfold Node.spec
  split
  · exact Iff.rfl
  · rename_i hne
    rw [Node.eval, evalOp.eq_2 _ _ _ _ _ _ _ hne]
    constructor
    · rintro ⟨xs, hr, h⟩
      rw [hr]
      exact h
    · intro h
      obtain ⟨xs, -, -, -, hr, -⟩ := Op.invoke_eq_ok h
      refine ⟨xs, hr, ?_⟩
      show _ = _
      rwa [hr] at h
  · exact Iff.rfl

/-- **The traces of a graph** whose node `i` runs under the operator semantics `S i`: the tables of
the outputs of every node that a relational run of its nodes allows on the graph's inputs. -/
def Graph.traces (S : Nat → Op.Semantics α) (g : Graph) (payload : Payload α) :
    Spec (List (ErasedValue α)) (Array (List (ErasedValue α))) :=
  fun inputs => runSpec (fun i n => n.spec (S i) payload inputs i) g.nodes.toList #[]

/-- **The spec of a graph whose node `i` runs under `S i`**: the tables of its traces, read at the
graph's outputs. -/
def Graph.specAt (S : Nat → Op.Semantics α) (g : Graph) (payload : Payload α) :
    Spec (List (ErasedValue α)) (List (ErasedValue α)) :=
  fun inputs outputs => ∃ values, g.traces S payload inputs values ∧
    g.outputs.toList.mapM (·.read values) = .ok outputs

/-- **The spec of a graph** under the operator semantics `S`: `specAt` with `S` at every node. -/
def Graph.spec (S : Op.Semantics α) (g : Graph) (payload : Payload α) :
    Spec (List (ErasedValue α)) (List (ErasedValue α)) :=
  g.specAt (fun _ => S) payload

/-- A graph has more traces under semantics that allow more at every node. -/
theorem Graph.traces_mono {S S' : Nat → Op.Semantics α} (h : ∀ i, S i ≤ S' i) (g : Graph)
    (payload : Payload α) {inputs : List (ErasedValue α)} {values : Array (List (ErasedValue α))}
    (hv : g.traces S payload inputs values) : g.traces S' payload inputs values :=
  runSpec_mono (fun i n e vs => Node.spec_mono (h i) payload inputs i n e vs) _ hv

/-- **Every output a node allows is at its port**, under a semantics whose operators allow only
outputs at their output ports. -/
theorem Node.spec_ports {S : Op.Semantics α}
    (hS : ∀ {ins outs : List Port} (op : Op ins outs) xs ys, S op xs ys → ys.map Sigma.fst = outs)
    {payload : Payload α} {inputs : List (ErasedValue α)} {id : Nat} :
    ∀ {n : Node} {earlier : Array (List (ErasedValue α))} {vs : List (ErasedValue α)},
      n.spec S payload inputs id earlier vs → vs.map Sigma.fst = n.outs
  | .input _ _, _, _, h | .const _, _, _, h => Node.eval_ports h
  | .op ⟨ins, outs, f⟩ refs, earlier, vs, h => by
      by_cases hcus : ∃ (name : String) (shapes : List Shape) (output : Shape),
          ins = shapes.map Port.value ∧ HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
            (⟨[Port.value output], Op.custom name shapes output⟩ :
              Σ outs, Op (shapes.map Port.value) outs)
      · obtain ⟨name, shapes, output, rfl, heq⟩ := hcus
        obtain ⟨rfl, hf⟩ := Sigma.mk.inj_iff.1 (eq_of_heq heq)
        cases eq_of_heq hf
        exact Node.eval_ports (inputs := inputs) (n := .op _ refs) h
      · have hne (name : String) (shapes : List Shape) (output : Shape)
            (hins : ins = shapes.map Port.value)
            (heq : HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
              (⟨[Port.value output], Op.custom name shapes output⟩ :
                Σ outs, Op (shapes.map Port.value) outs)) : False :=
          hcus ⟨name, shapes, output, hins, heq⟩
        rw [Node.spec.eq_2 _ _ _ _ _ _ _ _ hne] at h
        obtain ⟨_, -, hs⟩ := h
        exact hS _ _ _ hs

/-- **Every entry of a trace of a graph is at its node's ports**, under semantics whose operators
allow only outputs at their output ports. -/
theorem Graph.traces_entry {S : Nat → Op.Semantics α}
    (hS : ∀ i {ins outs : List Port} (op : Op ins outs) xs ys, S i op xs ys →
      ys.map Sigma.fst = outs) {g : Graph} {payload : Payload α}
    {inputs : List (ErasedValue α)} {values : Array (List (ErasedValue α))}
    (h : g.traces S payload inputs values) (j : Nat) (hj : j < g.nodes.size) :
    ∃ vs, values[j]? = some vs ∧ vs.map Sigma.fst = g.nodes[j].outs := by
  obtain ⟨pre, vs, -, hs, hv⟩ := runSpec_entry h j (by simpa using hj)
  simp only [Array.size_empty, Nat.zero_add, Array.getElem_toList] at hs hv
  exact ⟨vs, hv, Node.spec_ports (hS j) hs⟩

/-- A trace of a graph has one entry per node. -/
theorem Graph.traces_size {S : Nat → Op.Semantics α} {g : Graph} {payload : Payload α}
    {inputs : List (ErasedValue α)} {values : Array (List (ErasedValue α))}
    (h : g.traces S payload inputs values) : values.size = g.nodes.size := by
  simpa using runSpec_size h

/-- **Graph refinement composes from operator refinement**, node by node, for every graph. -/
theorem Graph.specAt_mono {S S' : Nat → Op.Semantics α} (h : ∀ i, S i ≤ S' i) (g : Graph)
    (payload : Payload α) : Refines Eq Level.bits (g.specAt S payload) (g.specAt S' payload) :=
  Refines.of_le fun _ _ ⟨values, hrun, hout⟩ => ⟨values, g.traces_mono h payload hrun, hout⟩

/-- **Graph refinement composes from operator refinement**, for every graph. -/
theorem Graph.spec_mono {S S' : Op.Semantics α} (h : S ≤ S') (g : Graph) (payload : Payload α) :
    Refines Eq Level.bits (g.spec S payload) (g.spec S' payload) :=
  g.specAt_mono (fun _ => h) payload

/-- **Under the table's semantics the traces of a graph are its run**, for every graph. -/
theorem Graph.traces_invokeSpec (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α))
    (values : Array (List (ErasedValue α))) :
    g.traces (fun _ => Op.invokeSpec) payload inputs values ↔
      g.run payload inputs = .ok values := by
  rw [Graph.run, runFrom_eq_ok_iff]
  exact runSpec_congr (fun i n e vs => Node.spec_invokeSpec payload inputs i n e vs) _

/-- **Under the table's semantics the spec of a graph is its evaluator**, for every graph. -/
theorem Graph.spec_invokeSpec (g : Graph) (payload : Payload α)
    (inputs outputs : List (ErasedValue α)) :
    g.spec Op.invokeSpec payload inputs outputs ↔ g.eval payload inputs = .ok outputs := by
  rw [Graph.eval, Except.bind_eq_ok_iff]
  exact exists_congr fun values => and_congr (g.traces_invokeSpec payload inputs values) Iff.rfl

/-- The evaluator of a graph refines its spec under every semantics above the table's at each
node. -/
theorem Graph.refines_specAt {S : Nat → Op.Semantics α} (hS : ∀ i, Op.invokeSpec ≤ S i)
    (g : Graph) (payload : Payload α) :
    Refines Eq Level.bits (Except.spec (g.eval payload)) (g.specAt S payload) :=
  Refines.of_le (fun inputs outputs h => (g.spec_invokeSpec payload inputs outputs).2 h) |>.trans
    (g.specAt_mono hS payload) |>.mono (fun _ _ h => ⟨_, h, rfl⟩) fun _ _ ⟨_, h, h'⟩ => h.trans h'

/-- The evaluator of a graph refines its spec under every semantics above the table's. -/
theorem Graph.refines_spec {S : Op.Semantics α} (hS : Op.invokeSpec ≤ S) (g : Graph)
    (payload : Payload α) :
    Refines Eq Level.bits (Except.spec (g.eval payload)) (g.spec S payload) :=
  g.refines_specAt (fun _ => hS) payload

/-! ## Runs at chosen choices -/

/-- **The outputs of node `n` with id `id` at the choice `c`**: an operator other than a custom one
runs at `c` (`Op.invokeAt`) on the values its references read; a custom node, an input or a constant
evaluates as `Node.eval` evaluates it. -/
def Node.evalAt (c : Op.Choice) (payload : Payload α) (inputs : List (ErasedValue α))
    (earlier : Array (List (ErasedValue α))) (id : Nat) :
    Node → Except String (List (ErasedValue α))
  | .op ⟨_, _, .custom name shapes output⟩ refs =>
      evalOp payload earlier id refs ⟨_, _, .custom name shapes output⟩
  | .op ⟨_, _, f⟩ refs => do f.invokeAt c (← refs.toList.mapM (·.read earlier))
  | n => n.eval payload inputs earlier id

/-- **A node at a choice returns what it allows** under `Op.allowed C`, for every set of choices `C`
that admits the choice at every operator. -/
theorem Node.spec_of_evalAt {C : Op.Choices} {payload : Payload α} {inputs : List (ErasedValue α)}
    {id : Nat} {c : Op.Choice} (hC : ∀ {ins outs : List Port} (f : Op ins outs), C f c) :
    ∀ {n : Node} {earlier : Array (List (ErasedValue α))} {vs : List (ErasedValue α)},
      n.evalAt c payload inputs earlier id = .ok vs →
        n.spec (Op.allowed C) payload inputs id earlier vs
  | .input _ _, _, _, h | .const _, _, _, h => h
  | .op ⟨ins, outs, f⟩ refs, earlier, vs, h => by
      by_cases hcus : ∃ (name : String) (shapes : List Shape) (output : Shape),
          ins = shapes.map Port.value ∧ HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
            (⟨[Port.value output], Op.custom name shapes output⟩ :
              Σ outs, Op (shapes.map Port.value) outs)
      · obtain ⟨name, shapes, output, rfl, heq⟩ := hcus
        obtain ⟨rfl, hf⟩ := Sigma.mk.inj_iff.1 (eq_of_heq heq)
        cases eq_of_heq hf
        exact h
      · have hne (name : String) (shapes : List Shape) (output : Shape)
            (hins : ins = shapes.map Port.value)
            (heq : HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
              (⟨[Port.value output], Op.custom name shapes output⟩ :
                Σ outs, Op (shapes.map Port.value) outs)) : False :=
          hcus ⟨name, shapes, output, hins, heq⟩
        rw [Node.evalAt.eq_2 _ _ _ _ _ _ _ _ _ hne] at h
        rw [Node.spec.eq_2 _ _ _ _ _ _ _ _ hne]
        obtain ⟨xs, hr, hinv⟩ := Except.bind_eq_ok_iff.1 h
        exact ⟨xs, hr, c, hC f, hinv⟩

/-- The outputs of every node of the graph, node `i` at the choice `config i` (`Node.evalAt`), or
the first error. -/
def Graph.runAt (config : Nat → Op.Choice) (g : Graph) (payload : Payload α)
    (inputs : List (ErasedValue α)) : Except String (Array (List (ErasedValue α))) :=
  runFrom (fun earlier i n => n.evalAt (config i) payload inputs earlier i) #[] g.nodes.toList

/-- **A graph run at chosen choices returns a trace it allows** under the choices `C i` at node `i`,
wherever `C i` admits the choice of node `i` at every operator. -/
theorem Graph.traces_of_runAt {config : Nat → Op.Choice} {C : Nat → Op.Choices}
    (hC : ∀ i {ins outs : List Port} (f : Op ins outs), C i f (config i)) {g : Graph}
    {payload : Payload α} {inputs : List (ErasedValue α)} {values : Array (List (ErasedValue α))}
    (h : g.runAt config payload inputs = .ok values) :
    g.traces (fun i => Op.allowed (C i)) payload inputs values :=
  runSpec_mono (fun i _ _ _ hv => Node.spec_of_evalAt (hC i) hv) _ (runFrom_eq_ok_iff.1 h)

end TorchLean.IR
