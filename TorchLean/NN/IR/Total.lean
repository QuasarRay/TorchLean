/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval

/-!
# When a graph evaluates

`Graph.eval` fails only where a node cannot run: a graph input or a constant that is missing or at
another port, a reference to no earlier output, an operator whose attributes fail `Op.check`, a
scalar without the operator's rule, input values the rule's value check rejects (`Op.Rule.validate`:
an integer division by zero, an index outside its bound), or a custom node whose program fails.
`Graph.check` rules out the references and the attributes, so on a checked graph evaluation is total
once the inputs and constants are at their ports and every operator runs where the run reaches it.

* `Graph.readsInputs` and `Graph.readsConstants` decide that the input nodes and the constant nodes
  read their values at their ports;
* `Graph.Validates`: at every operator node, on the outputs the run computes before it
  (`Graph.Reaches`), the rule's value check accepts the values its references read, and an operator
  without a rule, such as a custom node, runs;
* `Graph.eval_ok`: **totality.** A graph that passes `Graph.check` evaluates on inputs and constants
  at their ports wherever it validates, for every scalar, payload and graph;
* `Graph.isTotal` decides that every operator node has a rule at the scalar whose value check
  accepts every input (`Op.isValueChecked`), and then the graph validates on every input
  (`Graph.validates_of_isTotal`), so `Graph.eval_ok_of_isTotal` has only decidable premises.

`Op.validate_eq_ok` accepts every input at every operator that is not value checked. The
value-checked ones are integer division and remainder, which refuse a zero divisor, the smooth max
pool, whose `beta` is finite and not zero, and `encodeIndex` and `decodeIndex`, which refuse a
component outside the integer type and a word outside the bounds.
`runFrom_ok_of_steps` is the step from nodes to the run, for any steps.
-/

@[expose] public section

namespace TorchLean

variable {α : Type} [Storage α]

/-- An output at a port that the port `p` accepts reads at `p`. -/
theorem Port.read_ok_of_isCompatibleWithSource {p q : Port} (h : p.isCompatibleWithSource q = true)
    (x : q.Carrier α) : ∃ y, p.read ⟨q, x⟩ = .ok y := by
  unfold Port.isCompatibleWithSource at h
  rcases Bool.or_eq_true_iff.1 h with h | h
  · obtain rfl := beq_iff_eq.1 h
    exact ⟨x, Port.read_self q x⟩
  · rcases q with ⟨qk, qs⟩
    rcases p with ⟨pk, ps⟩
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true] at h
    obtain ⟨⟨rfl, rfl | rfl⟩, rfl⟩ := h <;>
      exact ⟨x, by simp [Port.read, pure, Except.pure]⟩

/-- Values at ports that the ports `ins` accept, one each, read at `ins`. -/
theorem Port.Values.ofErased_ok_of_forall₂ :
    ∀ {ins : List Port} {values : List (ErasedValue α)},
      List.Forall₂ (fun v p => p.isCompatibleWithSource v.1 = true) values ins →
      ∃ xs, Port.Values.ofErased ins values = .ok xs
  | _, _, .nil => ⟨(), rfl⟩
  | _, ⟨q, x⟩ :: _, .cons hv hrest => by
      obtain ⟨y, hy⟩ := Port.read_ok_of_isCompatibleWithSource hv x
      obtain ⟨xs, hxs⟩ := ofErased_ok_of_forall₂ hrest
      exact ⟨(y, xs), by simp [Port.Values.ofErased, hy, hxs, bind, Except.bind, pure,
        Except.pure]⟩

variable [Context α] [Op.Capabilities α]

/-- An invocation whose attributes pass, whose scalar has a rule and whose inputs read at its ports
as values the rule's check accepts returns the rule's forward values. -/
theorem Op.invoke_ok {ins outs : List Port} {op : Op ins outs} (hc : op.check = .ok ())
    {rule : Op.Rule α ins outs} (hs : op.rule? = some rule) {values : List (ErasedValue α)}
    {xs : Port.Values α ins} (hx : Port.Values.ofErased ins values = .ok xs)
    (hv : rule.validate xs = .ok ()) :
    op.invoke (.ok values) = .ok (Port.Values.toErased outs (rule.forward xs)) := by
  simp only [Op.invoke, Op.checkedRule_of_rule?_eq_some hc hs, hx, Op.Rule.check_eq, hv, bind,
    Except.bind, pure, Except.pure, rule.prepare_value]

end TorchLean

namespace TorchLean.IR

/-! ## From steps to runs -/

/-- **A run succeeds where each step succeeds on what the run computed before it.** For any steps
and any error type. -/
theorem runFrom_ok_of_steps {S ε β : Type} {step : Array (List β) → Nat → S → Except ε (List β)} :
    ∀ (l : List S) (earlier : Array (List β)),
      (∀ j (hj : j < l.length) (e : Array (List β)), runFrom step earlier (l.take j) = .ok e →
        ∃ x, step e e.size l[j] = .ok x) →
      ∃ values, runFrom step earlier l = .ok values
  | [], earlier, _ => ⟨earlier, rfl⟩
  | n :: l, earlier, h => by
      obtain ⟨x, hx⟩ := h 0 (by simp) earlier rfl
      simp only [List.getElem_cons_zero] at hx
      obtain ⟨values, hv⟩ := runFrom_ok_of_steps l (earlier.push x) fun j hj e he => by
        have := h (j + 1) (by simp; omega) e
          (by rw [List.take_succ_cons, runFrom_cons, hx]; exact he)
        simpa using this
      exact ⟨values, by rw [runFrom_cons, hx]; exact hv⟩

/-- **Each step of a successful run succeeds** on what the run computed before it. For any steps
and any error type. -/
theorem runFrom_steps_ok {S ε β : Type} {step : Array (List β) → Nat → S → Except ε (List β)} :
    ∀ {l : List S} {earlier values : Array (List β)}, runFrom step earlier l = .ok values →
      ∀ n ∈ l, ∃ e x, step e e.size n = .ok x
  | [], _, _, _, _, hn => absurd hn List.not_mem_nil
  | _ :: _, earlier, _, h, n, hn => by
      rw [runFrom_cons, Except.bind_eq_ok_iff] at h
      obtain ⟨x, hx, hrest⟩ := h
      rcases List.mem_cons.1 hn with rfl | hn
      · exact ⟨earlier, x, hx⟩
      · exact runFrom_steps_ok hrest n hn

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- The outputs the run of graph `g` computes before node `j`: the run of its first `j` nodes. -/
def Graph.Reaches (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) (j : Nat)
    (e : Array (List (ErasedValue α))) : Prop :=
  runFrom (Node.eval payload inputs) #[] (g.nodes.toList.take j) = .ok e

/-- The outputs the run computes before node `j` are one entry per node before it, each at that
node's ports. -/
theorem Graph.Reaches.ports {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {j : Nat} {e : Array (List (ErasedValue α))} (h : g.Reaches payload inputs j e) :
    e.size = min j g.nodes.size ∧ ∀ k n, k < j → g.nodes[k]? = some n →
      ∃ vs, e[k]? = some vs ∧ vs.map Sigma.fst = n.outs := by
  obtain ⟨hsize, -⟩ := runFrom_prefix _ #[] e h
  simp only [Array.size_empty, List.length_take, Array.length_toList, Nat.zero_add] at hsize
  refine ⟨hsize, fun k n hk hn => ?_⟩
  have hkn : k < g.nodes.size := (Array.getElem?_eq_some_iff.1 hn).1
  have ht : (g.nodes.toList.take j)[k]? = some n := by
    rw [List.getElem?_take_of_lt hk, Array.getElem?_toList]
    exact hn
  have he : e[k]? = some e[k] := Array.getElem?_eq_getElem (by omega)
  exact ⟨e[k], he, runFrom_ports Sigma.fst (fun _ _ _ _ => Node.eval_ports) h ht (by simp)⟩

/-- An output of a node before node `j`, at port `q`, reads at `q` from the outputs the run computes
before node `j`. -/
theorem Graph.Reaches.read_ok {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {j : Nat} {e : Array (List (ErasedValue α))} (h : g.Reaches payload inputs j e) {r : Ref}
    {q : Port} (hr : g.OutputBefore j r q) : ∃ v, r.read e = .ok v ∧ v.1 = q := by
  obtain ⟨hlt, n, hn, hq⟩ := hr
  obtain ⟨vs, hvs, hp⟩ := (h.ports).2 r.node n hlt hn
  have hq' : (vs.map Sigma.fst)[r.out]? = some q := by rw [hp]; exact hq
  rw [List.getElem?_map] at hq'
  obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.1 hq'
  exact ⟨v, by simp [Ref.read, hvs, hv, pure, Except.pure], rfl⟩

/-- References naming earlier outputs at ports that the ports `ins` accept read, from the outputs
the run computes before node `j`, values that read at `ins`. -/
theorem Graph.Reaches.mapM_read_ok {g : Graph} {payload : Payload α}
    {inputs : List (ErasedValue α)} {j : Nat} {e : Array (List (ErasedValue α))}
    (h : g.Reaches payload inputs j e) :
    ∀ {refs : List Ref} {ins : List Port},
      List.Forall₂ (fun r p => ∃ q, g.OutputBefore j r q ∧ p.isCompatibleWithSource q = true)
        refs ins →
      ∃ values, refs.mapM (·.read e) = .ok values ∧
        List.Forall₂ (fun v p => p.isCompatibleWithSource v.1 = true) values ins
  | _, _, .nil => ⟨[], rfl, .nil⟩
  | _, _, .cons ⟨q, hr, hc⟩ hrest => by
      obtain ⟨v, hv, rfl⟩ := h.read_ok hr
      obtain ⟨values, hvs, hall⟩ := h.mapM_read_ok hrest
      exact ⟨v :: values, by simp [List.mapM_cons, hv, hvs, bind, Except.bind, pure, Except.pure],
        .cons hc hall⟩

/-! ## Totality -/

/-- Whether every input node of the graph reads a graph input at its port: the input at its index
exists and `Port.read` accepts it. -/
def Graph.readsInputs (g : Graph) (inputs : List (ErasedValue α)) : Bool :=
  g.nodes.toList.all fun
    | .input k p => match inputs[k]? with
      | some v => (p.read v).isOk
      | none => false
    | _ => true

/-- Whether every constant node of the graph has a constant in the payload at its port. -/
def Graph.readsConstants (g : Graph) (payload : Payload α) : Bool :=
  (List.range g.nodes.size).all fun j => match g.nodes[j]? with
    | some (.const p) => match payload.const? j with
      | some v => (p.read v).isOk
      | none => false
    | _ => true

/-- **The operators of a run run**: at every operator node, on the outputs the run computes before
it, the rule of the scalar, where there is one, accepts the values its references read at its input
ports (`Op.Rule.validate`), and an operator without a rule, such as a custom node with its program,
runs. -/
def Graph.Validates (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) : Prop :=
  ∀ j ins outs (op : Op ins outs) refs e, g.nodes[j]? = some (.op ⟨ins, outs, op⟩ refs) →
    g.Reaches payload inputs j e →
      (∀ rule, op.rule? = some rule → ∀ values xs, refs.toList.mapM (·.read e) = .ok values →
        Port.Values.ofErased ins values = .ok xs → rule.validate xs = .ok ()) ∧
      (op.rule? (α := α) = none → ∃ vs, evalOp payload e j refs ⟨ins, outs, op⟩ = .ok vs)

/-- **A graph that runs reads its inputs at their ports**: in a successful run every input node
finds its input and reads it at its port, so `Graph.readsInputs` holds of the inputs. -/
theorem Graph.readsInputs_of_run {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {values : Array (List (ErasedValue α))} (h : g.run payload inputs = .ok values) :
    g.readsInputs inputs = true := by
  refine List.all_eq_true.2 fun n hn => ?_
  obtain ⟨e, x, hx⟩ := runFrom_steps_ok h n hn
  cases n with
  | input k p =>
      simp only [Node.eval] at hx
      cases hk : inputs[k]? with
      | none => simp [hk, throw, throwThe, MonadExceptOf.throw] at hx
      | some v =>
          rw [hk] at hx
          cases hr : p.read v with
          | error => simp [hr, bind, Except.bind] at hx
          | ok => simp [hk, hr, Except.isOk, Except.toBool]
  | const _ | op _ _ => rfl

/-- An input node that `Graph.readsInputs` accepts runs. -/
private theorem Graph.input_ok {g : Graph} {inputs : List (ErasedValue α)}
    (h : g.readsInputs inputs = true) {j k : Nat} {p : Port} (hj : g.nodes[j]? = some (.input k p))
    (payload : Payload α) (e : Array (List (ErasedValue α))) :
    ∃ vs, (Node.input k p).eval payload inputs e j = .ok vs := by
  have hall := List.all_eq_true.1 h _ (Array.mem_toList_iff.2 (Array.mem_of_getElem? hj))
  simp only at hall
  cases hv : inputs[k]? with
  | none => simp [hv] at hall
  | some v =>
      rw [hv] at hall
      cases hr : p.read v with
      | error => simp [hr, Except.isOk, Except.toBool] at hall
      | ok x => exact ⟨[⟨p, x⟩], by simp [Node.eval, hv, hr, bind, Except.bind, pure, Except.pure]⟩

/-- A constant node that `Graph.readsConstants` accepts runs. -/
private theorem Graph.const_ok {g : Graph} {payload : Payload α}
    (h : g.readsConstants payload = true) {j : Nat} {p : Port} (hj : g.nodes[j]? = some (.const p))
    (inputs : List (ErasedValue α))
    (e : Array (List (ErasedValue α))) : ∃ vs, (Node.const p).eval payload inputs e j = .ok vs := by
  have hall := List.all_eq_true.1 h j
    (List.mem_range.2 (Array.getElem?_eq_some_iff.1 hj).1)
  rw [hj] at hall
  simp only at hall
  cases hv : payload.const? j with
  | none => simp [hv] at hall
  | some v =>
      rw [hv] at hall
      cases hr : p.read v with
      | error => simp [hr, Except.isOk, Except.toBool] at hall
      | ok x => exact ⟨[⟨p, x⟩], by simp [Node.eval, hv, hr, bind, Except.bind, pure, Except.pure]⟩

/-- A well-formed operator node runs on the outputs the run computes before it, where it
validates. -/
private theorem Graph.op_ok {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    (hv : g.Validates payload inputs) {j : Nat} {ins outs : List Port} {op : Op ins outs}
    {refs : Array Ref} (hj : g.nodes[j]? = some (.op ⟨ins, outs, op⟩ refs))
    (hw : (Node.op ⟨ins, outs, op⟩ refs).WellFormed (g.OutputBefore j))
    {e : Array (List (ErasedValue α))} (he : g.Reaches payload inputs j e) :
    ∃ vs, (Node.op ⟨ins, outs, op⟩ refs).eval payload inputs e j = .ok vs := by
  simp only [Node.WellFormed] at hw
  obtain ⟨hall, hc⟩ := hw
  obtain ⟨values, hr, hcomp⟩ := he.mapM_read_ok hall
  obtain ⟨xs, hx⟩ := Port.Values.ofErased_ok_of_forall₂ hcomp
  obtain ⟨hvalid, hnone⟩ := hv j ins outs op refs e hj he
  cases hs : op.rule? (α := α) with
  | none => exact hnone hs
  | some rule =>
      refine ⟨Port.Values.toErased outs (rule.forward xs), ?_⟩
      show evalOp payload e j refs ⟨ins, outs, op⟩ = _
      unfold evalOp
      split
      · rename_i heq
        cases heq
        cases hs
      · rename_i heq
        cases heq
        rw [hr]
        exact Op.invoke_ok hc hs hx (hvalid rule hs values xs hr hx)

/-- **A checked graph runs** on inputs and constants at their ports wherever it validates: every
node succeeds, for every scalar, payload and graph. -/
theorem Graph.run_ok {g : Graph} (hg : g.check = .ok ()) {payload : Payload α}
    {inputs : List (ErasedValue α)} (hin : g.readsInputs inputs = true)
    (hconst : g.readsConstants payload = true) (hv : g.Validates payload inputs) :
    ∃ values, g.run payload inputs = .ok values := by
  have hwf := Graph.check_ok_iff.1 hg
  refine runFrom_ok_of_steps _ #[] fun j hj e he => ?_
  have hj' : j < g.nodes.size := by simpa using hj
  have hes : e.size = j := by
    rw [(Graph.Reaches.ports (g := g) he).1]
    omega
  rw [hes, Array.getElem_toList]
  have hw := hwf.1 j hj'
  have hn : g.nodes[j]? = some g.nodes[j] := Array.getElem?_eq_getElem hj'
  cases hnode : g.nodes[j] with
  | input k p => exact Graph.input_ok hin (hnode ▸ hn) payload e
  | const p => exact Graph.const_ok hconst (hnode ▸ hn) inputs e
  | op o refs =>
      obtain ⟨ins, outs, op⟩ := o
      exact Graph.op_ok hv (hnode ▸ hn) (hnode ▸ hw) he

/-- **Totality: a checked graph evaluates** on inputs and constants at their ports wherever it
validates (`Graph.Validates`), for every scalar, payload and graph. -/
theorem Graph.eval_ok {g : Graph} (hg : g.check = .ok ()) {payload : Payload α}
    {inputs : List (ErasedValue α)} (hin : g.readsInputs inputs = true)
    (hconst : g.readsConstants payload = true) (hv : g.Validates payload inputs) :
    ∃ outs, g.eval payload inputs = .ok outs := by
  obtain ⟨values, hrun⟩ := g.run_ok hg hin hconst hv
  have hsize := Graph.run_size hrun
  have hread : ∀ r ∈ g.outputs.toList, ∃ v, r.read values = .ok v := fun r hr => by
    obtain ⟨q, hlt, n, hn, hq⟩ := (Graph.check_ok_iff.1 hg).2 r (Array.mem_toList_iff.1 hr)
    have hvs : values[r.node]? = some values[r.node] := Array.getElem?_eq_getElem (by omega)
    have hp := Graph.run_ports hrun hn hvs
    have hq' : (values[r.node].map Sigma.fst)[r.out]? = some q := by rw [hp]; exact hq
    rw [List.getElem?_map] at hq'
    obtain ⟨v, hv, -⟩ := Option.map_eq_some_iff.1 hq'
    exact ⟨v, by simp [Ref.read, hvs, hv, pure, Except.pure]⟩
  obtain ⟨outs, houts⟩ := List.exists_mapM_eq_ok_iff.2 hread
  exact ⟨outs, by simp [Graph.eval, hrun, houts, bind, Except.bind]⟩

/-- Whether every operator node of the graph has a rule at the scalar `α` whose value check accepts
every input (`Op.isValueChecked` is false). Custom nodes have no rule. -/
def Graph.isTotal (g : Graph) : Bool :=
  g.nodes.toList.all fun
    | .op ⟨_, _, op⟩ _ => (op.rule? (α := α)).isSome && !op.isValueChecked
    | _ => true

/-- A graph whose operator nodes all have rules that check no input value validates on every input
and payload. -/
theorem Graph.validates_of_isTotal {g : Graph} (h : g.isTotal (α := α) = true)
    (payload : Payload α) (inputs : List (ErasedValue α)) : g.Validates payload inputs := by
  intro j ins outs op refs e hj _
  have hall := List.all_eq_true.1 h _ (Array.mem_toList_iff.2 (Array.mem_of_getElem? hj))
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hall
  obtain ⟨hsome, hvc⟩ := hall
  refine ⟨fun rule hs _ xs _ _ => Op.validate_eq_ok op hvc hs xs, fun hs => ?_⟩
  rw [hs] at hsome
  cases hsome

/-- **Totality with decidable premises**: a checked graph whose operator nodes all have rules that
check no input value evaluates on inputs and constants at their ports. -/
theorem Graph.eval_ok_of_isTotal {g : Graph} (hg : g.check = .ok ())
    (ht : g.isTotal (α := α) = true) {payload : Payload α} {inputs : List (ErasedValue α)}
    (hin : g.readsInputs inputs = true)
    (hconst : g.readsConstants payload = true) : ∃ outs, g.eval payload inputs = .ok outs :=
  g.eval_ok hg hin hconst (g.validates_of_isTotal ht payload inputs)

end TorchLean.IR
