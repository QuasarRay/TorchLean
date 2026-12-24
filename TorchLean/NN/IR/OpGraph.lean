/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.ShapeErasure
public import TorchLean.Tensor.SnocGraph
public import TorchLean.NN.IR.Builder
public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Attr
public import TorchLean.Tensor.Op.Invoke

/-!
# Typed graphs of registered operators

`OpGraph K σ gs` is a straight-line graph of registered operators with one input of shape `σ`: the
`TorchLean.SnocGraph` of `IR.OpGraph.Node`s over the input, so it has the snoc graph's map,
traversals and node predicates. Each node outputs a list of ports, and `gs` lists them, one list
per node. A step (`IR.OpGraph.Node.op o args h`) applies a registered operator `o : Op ins outs`
and outputs every output of `o`; a constant `c : K p` outputs one value at any port `p`, interpreted
by a valuation `val p c`. The values of a graph are at the ports `OpGraph.ports σ gs`: the input,
then the outputs of each node, in order. A step's arguments (`OpGraph.Args ps ins`) name, for each
input port, an earlier value at a port the input accepts (`Port.isCompatibleWithSource`: the same
port, or a value where a frozen or detached input is expected). The proof `h` shows that `o` is
admissible (`Op.Admissible`): its attribute check passes, and its rule checks no input value, reads
no optional capability and exists at every scalar. `IR.OpGraph.eval`, the forward traversal, cannot
fail. It returns the input, then the values of each later node, the outputs of a step being its
rule's `forward` values on its arguments, read at its input ports.

The index `gs` is a `TorchLean.SnocList`: a node appends one cell that shares the index before it,
so a graph of `k` nodes holds `k` cells of index.

`OpGraph.toLoweredGraph val g outs` is the typed graph as an `IR.LoweredGraph`: a graph of
registered operators (`IR.Graph`) built node for node by the same traversal through
`IR.Graph.Builder` (`OpGraph.builder`), with graph input `0` at the input's port, an operator node
per step on the references of its arguments, a constant node per constant with `val p c` in the
payload, and the reference of every value. Its outputs are the references of `outs`.
`OpGraph.eval_toLoweredGraph` proves that the graph returns the typed values at `outs` for every
input, and `OpGraph.run_toLoweredGraph_ok` that every node runs. Neither theorem has a hypothesis.
-/

@[expose] public section

namespace TorchLean

/-- The operator has a rule at every scalar. -/
abbrev Op.HasRuleEverywhere {ins outs : List Port} (o : Op ins outs) : Prop :=
  ∀ (β : Type) [Storage β] [Context β] [Op.Capabilities β], (o.rule? (α := β)).isSome

/-- An operator with a rule in the table (`Op.isRuleAdmissible`) that reads no optional capability
has a rule at every scalar (`Op.isSome_rule?_iff`). -/
theorem Op.hasRuleEverywhere_of_isRuleAdmissible {ins outs : List Port} {o : Op ins outs}
    (hr : o.isRuleAdmissible = true) (hn : o.need = .none) : o.HasRuleEverywhere := by
  intro β _ _ caps
  exact (Op.isSome_rule?_iff caps o).2 ⟨hr, by rw [hn]; trivial⟩

/-- An operator a typed graph holds: it passes its attribute check, its rule checks no input value
and reads no optional capability, and it has a rule at every scalar. -/
structure Op.Admissible {ins outs : List Port} (o : Op ins outs) : Prop where
  /-- The attribute check passes. -/
  check_eq_ok : o.check = .ok ()
  /-- The rule does not check its input values. -/
  isValueChecked_eq_false : o.isValueChecked = false
  /-- The rule reads no optional capability. -/
  need_eq_none : o.need = .none
  /-- The operator has a rule at every scalar. -/
  hasRuleEverywhere : o.HasRuleEverywhere

/-- The values of `ps ++ qs` from the values of `ps` and of `qs`. -/
def Port.Values.append {α : Type} [Storage α] :
    {ps qs : List Port} → Port.Values α ps → Port.Values α qs → Port.Values α (ps ++ qs)
  | [], _, (), ys => ys
  | _ :: _, _, (x, xs), ys => (x, Port.Values.append xs ys)

namespace IR.OpGraph

/-- The positions of the values that the input ports `ins` read among values of the ports `ps`,
each a value its input port accepts. -/
abbrev Args (ps : List Port) : List Port → Type :=
  List.TProd fun p => {j : Fin ps.length // p.isCompatibleWithSource (ps.get j) = true}

/-- A node after the nodes whose outputs are at the ports `Δ`, one list per node, the input first:
a registered operator on the values its arguments name, with every output of the operator, or a
constant at one port, with data in the family `K`. -/
inductive Node (K : Port → Type) (Δ : List (List Port)) : List Port → Type where
  /-- Operator `o` on the values at `args`. -/
  | op {ins outs : List Port} (o : Op ins outs) (args : Args Δ.flatten ins) (h : o.Admissible) :
      Node K Δ outs
  /-- A constant at port `p` with data `c`. -/
  | const (p : Port) (c : K p) : Node K Δ [p]

end IR.OpGraph

/-- A typed straight-line graph of registered operators with one input of shape `σ`: the snoc graph
of `OpGraph.Node`s over the input, indexed by the output ports of each node. -/
abbrev IR.OpGraph (K : Port → Type) (σ : Shape) : SnocList (List Port) → Type :=
  SnocGraph (OpGraph.Node K) [[.value σ]]

/-- The ports of the values of a typed graph whose nodes output the ports `gs`: the input, then the
outputs of each node, in order. -/
def IR.OpGraph.ports (σ : Shape) (gs : SnocList (List Port)) : List Port :=
  (([[.value σ]] : List (List Port)) ++ gs.toList).flatten

/-- A node appends its outputs to the ports of the values. -/
theorem IR.OpGraph.ports_snoc (σ : Shape) (gs : SnocList (List Port)) (outs : List Port) :
    ports σ (gs.snoc outs) = ports σ gs ++ outs := by
  rw [ports, ports, SnocList.toList_snoc, ← List.append_assoc, List.flatten_concat]

namespace Port
open TorchLean.IR
open TorchLean.IR (Ref)
variable {α : Type} [Storage α]

/-- Values that an input port accepts carry the input port's tensors. -/
theorem carrier_eq_of_isCompatibleWithSource {p q : Port} (h : p.isCompatibleWithSource q = true) :
    q.Carrier α = p.Carrier α := by
  rcases p with ⟨pd, ps⟩
  rcases q with ⟨qd, qs⟩
  by_cases hq : (⟨qd, qs⟩ : Port) = ⟨pd, ps⟩
  · rw [hq]
  · simp only [Port.isCompatibleWithSource, beq_iff_eq, hq, false_or, Bool.and_eq_true,
      Bool.or_eq_true] at h
    obtain ⟨⟨rfl, hpd⟩, rfl⟩ := h
    rcases hpd with rfl | rfl <;> rfl

/-- Reading a value at a port that accepts it returns its tensor. -/
theorem read_of_isCompatibleWithSource {p q : Port} (h : p.isCompatibleWithSource q = true)
    (x : q.Carrier α) :
    p.read ⟨q, x⟩ = .ok (cast (Port.carrier_eq_of_isCompatibleWithSource h) x) := by
  rcases p with ⟨pd, ps⟩
  rcases q with ⟨qd, qs⟩
  by_cases hq : (⟨qd, qs⟩ : Port) = ⟨pd, ps⟩
  · cases hq
    cases pd <;> simp [Port.read, pure, Except.pure]
  · have h' := h
    simp only [Port.isCompatibleWithSource, beq_iff_eq, hq, false_or, Bool.and_eq_true,
        Bool.or_eq_true] at h'
    obtain ⟨⟨rfl, hpd⟩, rfl⟩ := h'
    rcases hpd with rfl | rfl <;> simp [Port.read, pure, Except.pure]

end Port

namespace IR.OpGraph
open IR (Ref)
variable {α : Type} [Storage α]

/-- The values the arguments name, read at their input ports. -/
def Args.read {ps : List Port} (vs : Port.Values α ps) :
    {ins : List Port} → Args ps ins → Port.Values α ins
  | [], () => ()
  | _ :: _, (j, js) =>
      (cast (Port.carrier_eq_of_isCompatibleWithSource j.2)
          (Port.Values.get vs j.1), Args.read vs js)

/-- The references of the arguments among the references `refs` of the values. -/
def Args.refs {ps : List Port} (refs : Array Ref) : {ins : List Port} → Args ps ins → List Ref
  | [], () => []
  | _ :: _, (j, js) => refs[j.1.val]?.getD ⟨0, 0⟩ :: Args.refs refs js

end IR.OpGraph

namespace Port.Values
open TorchLean.IR
open TorchLean.IR (Ref)
variable {α : Type} [Storage α]

/-- Value `j` of `ps ++ qs` is value `j` of `ps` when `j` is below the length of `ps`. -/
theorem get_append_left :
    ∀ {ps qs : List Port} (xs : Port.Values α ps) (ys : Port.Values α qs)
    (j : Nat) (hj : j < ps.length) (hj' : j < (ps ++ qs).length),
    (⟨(ps ++ qs).get ⟨j, hj'⟩, Port.Values.get (Port.Values.append xs ys) ⟨j, hj'⟩⟩ : ErasedValue α)
    =
      ⟨ps.get ⟨j, hj⟩, Port.Values.get xs ⟨j, hj⟩⟩
  | _ :: _, _, (_, _), _, 0, _, _ => rfl
  | _ :: _, _, (_, xs), ys, j + 1, hj, hj' =>
      get_append_left xs ys j (Nat.lt_of_succ_lt_succ hj) (Nat.lt_of_succ_lt_succ hj')

/-- Value `ps.length + k` of `ps ++ qs` is value `k` of `qs`. -/
theorem get_append_right :
    ∀ {ps qs : List Port} (xs : Port.Values α ps) (ys : Port.Values α qs)
    (j k : Nat) (hk : k < qs.length) (hj : j < (ps ++ qs).length), j = ps.length + k →
    (⟨(ps ++ qs).get ⟨j, hj⟩, Port.Values.get (Port.Values.append xs ys) ⟨j, hj⟩⟩ : ErasedValue α) =
      ⟨qs.get ⟨k, hk⟩, Port.Values.get ys ⟨k, hk⟩⟩
  | [], _, (), _, j, k, _, _, h => by
      obtain rfl : j = k := by simpa using h
      rfl
  | _ :: ps, _, (_, xs), ys, j, k, hk, hj, h => by
      obtain ⟨j, rfl⟩ : ∃ i, j = i + 1 := ⟨ps.length + k, by simp at h; omega⟩
      exact get_append_right xs ys j k hk (Nat.lt_of_succ_lt_succ hj) (by simp at h; omega)

/-- Output `k` of erased values is value `k` at its port. -/
theorem getElem?_toErased :
    ∀ {ps : List Port} (ys : Port.Values α ps) (k : Nat) (hk : k < ps.length),
    (Port.Values.toErased ps ys)[k]? = some ⟨ps.get ⟨k, hk⟩, Port.Values.get ys ⟨k, hk⟩⟩
  | _ :: _, (_, _), 0, _ => rfl
  | _ :: _, (_, ys), k + 1, hk => getElem?_toErased ys k (Nat.lt_of_succ_lt_succ hk)

/-- Value `j` of values cast along an equality of port lists is value `j` of the values. -/
theorem get_cast {ps qs : List Port} (h : ps = qs) (xs : Port.Values α ps) (j : Nat)
    (hj : j < ps.length) (hj' : j < qs.length) :
    (⟨qs.get ⟨j, hj'⟩, Port.Values.get (cast (congrArg (Port.Values α) h) xs) ⟨j, hj'⟩⟩ :
      ErasedValue α) = ⟨ps.get ⟨j, hj⟩, Port.Values.get xs ⟨j, hj⟩⟩ := by
  subst h
  rfl

end Port.Values

namespace IR.OpGraph
open IR (Ref)
variable {α : Type} [Storage α]

/-- The references of the arguments read the values they name, which decode at the input ports as
the values `Args.read` reads. -/
theorem args_read {ps : List Port} (vs : Port.Values α ps) (refs : Array Ref)
    (earlier : Array (List (ErasedValue α)))
    (hrefs : ∀ (j : Nat) (hj : j < ps.length), ∃ r, refs[j]? = some r ∧
      r.read earlier = .ok ⟨ps.get ⟨j, hj⟩, Port.Values.get vs ⟨j, hj⟩⟩) :
    ∀ {ins : List Port} (args : Args ps ins), ∃ values,
      (args.refs refs).mapM (·.read earlier) = .ok values ∧
        Port.Values.ofErased ins values = .ok (args.read vs)
  | [], () => ⟨[], rfl, rfl⟩
  | _ :: _, (j, js) => by
      obtain ⟨r, hr, hread⟩ := hrefs j.1.val j.1.isLt
      obtain ⟨values, hm, ho⟩ := args_read vs refs earlier hrefs js
      refine ⟨⟨_, Port.Values.get vs j.1⟩ :: values, ?_, ?_⟩
      · simp only [Args.refs, hr, Option.getD_some, List.mapM_cons, hread, hm, bind,
          Except.bind, pure, Except.pure]
      · simp only [Port.Values.ofErased, Port.read_of_isCompatibleWithSource j.2,
          ho, Args.read, bind,
        Except.bind, pure,
          Except.pure]

variable {K : Port → Type} {σ : Shape}

/-- The step of a node in the graph of registered operators: from the builder, the constants by
node id and the references of the values before it, an operator node on the references of its
arguments, whose outputs' references are appended, or a constant node with its value among the
constants (`Graph.Builder.constValue`). -/
def Node.build (val : (p : Port) → K p → p.Carrier α) {Δ : List (List Port)} :
    {outs : List Port} → Node K Δ outs →
      IR.Graph.Builder × Array (Option (ErasedValue α)) × Array Ref →
      IR.Graph.Builder × Array (Option (ErasedValue α)) × Array Ref
  | _, .op o args _, (b, C, refs) =>
      let (b, outs) := b.op o (args.refs refs)
      (b, C, refs ++ outs.toArray)
  | _, .const p c, (b, C, refs) =>
      let (b, C, r) := b.constValue C ⟨p, val p c⟩
      (b, C, refs.push r)

/-- The nodes, constants by node id and value references of the graph of registered operators,
built node for node by the forward traversal: the input, then the step of each node
(`Node.build`). -/
def builder (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)}
    (g : OpGraph K σ gs) : IR.Graph.Builder × Array (Option (ErasedValue α)) × Array Ref :=
  SnocGraph.eval (S := fun _ => IR.Graph.Builder × Array (Option (ErasedValue α)) × Array Ref)
    (fun _ x => x) (fun _ node => node.build val) g
    (let (b, r) := ({} : IR.Graph.Builder).input 0 (.value σ); (b, #[], #[r]))

/-- The graph of registered operators of the typed graph with the outputs `outs`: its nodes, its
payload and the reference of every value. -/
def toLoweredGraph (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)}
    (g : OpGraph K σ gs) (outs : Array (Fin (ports σ gs).length)) : IR.LoweredGraph α :=
  let (b, C, refs) := g.builder val
  { graph := ⟨b.nodes, outs.map fun j => refs[j.val]?.getD ⟨0, 0⟩⟩,
    payload := ({} : IR.Payload α).withConsts C, refs }

variable [Context α] [Op.Capabilities α]

/-- The values of a node on the values `vs` of the nodes before it, under the constant valuation
`val`: its rule's `forward` values on its arguments for an operator, `val p c` for a constant. -/
def Node.eval (val : (p : Port) → K p → p.Carrier α) {Δ : List (List Port)}
    (vs : Port.Values α Δ.flatten) : {outs : List Port} → Node K Δ outs → Port.Values α outs
  | _, .op o args h => ((o.rule? (α := α)).get (h.hasRuleEverywhere α)).forward (args.read vs)
  | _, .const p c => (val p c, ())

/-- The values of the graph on the input `x` under the constant valuation `val`: the forward
traversal from `x`, each node's values (`Node.eval`) appended to those before it. -/
def eval (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)} (g : OpGraph K σ gs)
    (x : Tensor α σ) : Port.Values α (ports σ gs) :=
  SnocGraph.eval (S := fun Δ => Port.Values α Δ.flatten)
    (fun h => cast (congrArg (Port.Values α) (congrArg List.flatten h)))
    (fun _ node vs => cast (congrArg (Port.Values α) List.flatten_concat.symm)
      (Port.Values.append vs (node.eval val vs)))
    g (x, ())

/-- The values of a graph with one more node: the values before it, then the node's values. -/
theorem eval_snoc (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)}
    {outs : List Port} (g : OpGraph K σ gs) (node : Node K ([[.value σ]] ++ gs.toList) outs)
    (x : Tensor α σ) :
    eval val (SnocGraph.snoc g node : OpGraph K σ (gs.snoc outs)) x =
      cast (congrArg (Port.Values α) (ports_snoc σ gs outs).symm)
        (Port.Values.append (eval val g x) (node.eval val (eval val g x))) := by
  simp only [eval, SnocGraph.eval, cast_cast]
  rfl

/-- The step of `run_builder` at one node: when the nodes built so far run to `earlier`, where
every reference reads its value, and the node's own node `n` runs there to the node's values, the
nodes with `n` appended run, the references before it read the same values, and the reference
`⟨nodes.size, k⟩` reads its output `k`. -/
private theorem run_builder_snoc (val : (p : Port) → K p → p.Carrier α) (x : Tensor α σ)
    {gs : SnocList (List Port)} {outs : List Port} (g : OpGraph K σ gs)
    (node : Node K ([[.value σ]] ++ gs.toList) outs) (Q : IR.Payload α) (nodes : Array IR.Node)
    (refs : Array Ref) (n : IR.Node) (earlier : Array (List (ErasedValue α)))
    (hrun : IR.runFrom (IR.Node.eval Q [⟨.value σ, x⟩]) #[] nodes.toList = .ok earlier)
    (hsize : earlier.size = nodes.size) (hrefsSize : refs.size = (ports σ gs).length)
    (hrefs : ∀ (j : Nat) (hj : j < (ports σ gs).length), ∃ r, refs[j]? = some r ∧
      r.read earlier = .ok ⟨(ports σ gs).get ⟨j, hj⟩, Port.Values.get (eval val g x) ⟨j, hj⟩⟩)
    (hnode : n.eval Q [⟨.value σ, x⟩] earlier earlier.size =
      .ok (Port.Values.toErased outs (node.eval val (eval val g x)))) :
    ∃ earlier', IR.runFrom (IR.Node.eval Q [⟨.value σ, x⟩]) #[] (nodes.push n).toList =
        .ok earlier' ∧ earlier'.size = (nodes.push n).size ∧
      (refs ++ ((List.range outs.length).map fun k => (⟨nodes.size, k⟩ : Ref)).toArray).size =
        (ports σ (gs.snoc outs)).length ∧
      ∀ (j : Nat) (hj : j < (ports σ (gs.snoc outs)).length), ∃ r,
        (refs ++ ((List.range outs.length).map fun k => (⟨nodes.size, k⟩ : Ref)).toArray)[j]? =
          some r ∧
        r.read earlier' = .ok ⟨(ports σ (gs.snoc outs)).get ⟨j, hj⟩,
          Port.Values.get (eval val (SnocGraph.snoc g node : OpGraph K σ (gs.snoc outs)) x)
            ⟨j, hj⟩⟩ := by
  refine ⟨earlier ++ #[Port.Values.toErased outs (node.eval val (eval val g x))], ?_, ?_, ?_, ?_⟩
  · rw [Array.toList_push, IR.runFrom_append, hrun]
    exact IR.runFrom_singleton hnode
  · simp [hsize]
  · simp [hrefsSize, ports_snoc]
  -- Earlier references read the same values; the new ones read the node's outputs.
  · intro j hj
    have hj₀ : j < (ports σ gs ++ outs).length := by rw [← ports_snoc]; exact hj
    have hval : (⟨(ports σ (gs.snoc outs)).get ⟨j, hj⟩,
        Port.Values.get (eval val (SnocGraph.snoc g node : OpGraph K σ (gs.snoc outs)) x)
          ⟨j, hj⟩⟩ : ErasedValue α) =
        ⟨(ports σ gs ++ outs).get ⟨j, hj₀⟩, Port.Values.get
          (Port.Values.append (eval val g x) (node.eval val (eval val g x))) ⟨j, hj₀⟩⟩ := by
      rw [eval_snoc]
      exact Port.Values.get_cast (ports_snoc σ gs outs).symm _ j hj₀ hj
    by_cases hlt : j < (ports σ gs).length
    · obtain ⟨r, hr, hread⟩ := hrefs j hlt
      refine ⟨r, ?_, ?_⟩
      · rw [Array.getElem?_append_left (by omega)]
        exact hr
      · rw [IR.Ref.read_append hread]
        exact congrArg Except.ok (hval.trans (Port.Values.get_append_left _ _ j hlt hj₀)).symm
    · have hk : j - (ports σ gs).length < outs.length := by
        rw [List.length_append] at hj₀; omega
      refine ⟨⟨nodes.size, j - (ports σ gs).length⟩, ?_, ?_⟩
      · rw [Array.getElem?_append_right (by omega)]
        simp [hrefsSize, hk]
      · rw [← hsize, ← Array.push_eq_append,
          IR.Ref.read_push_getElem? (Port.Values.getElem?_toErased _ _ hk)]
        exact congrArg Except.ok (hval.trans
          (Port.Values.get_append_right _ _ j (j - (ports σ gs).length) hk hj₀ (by omega))).symm

/-- Running the built nodes of a typed graph succeeds under any payload that agrees with the built
one on the constants, and the reference of every value reads it. -/
theorem run_builder (val : (p : Port) → K p → p.Carrier α) (x : Tensor α σ) :
    ∀ {gs : SnocList (List Port)} (g : OpGraph K σ gs) (Q : IR.Payload α),
      (∀ m < (g.builder val).1.nodes.size, Q.const? m = ((g.builder val).2.1[m]?).join) →
      ∃ earlier, IR.runFrom (IR.Node.eval Q [⟨.value σ, x⟩]) #[] (g.builder val).1.nodes.toList =
          .ok earlier ∧
        earlier.size = (g.builder val).1.nodes.size ∧
        (g.builder val).2.2.size = (ports σ gs).length ∧
        ∀ (j : Nat) (hj : j < (ports σ gs).length), ∃ r, (g.builder val).2.2[j]? = some r ∧
          r.read earlier = .ok ⟨(ports σ gs).get ⟨j, hj⟩, Port.Values.get (g.eval val x) ⟨j, hj⟩⟩
  -- The graph with no node is one input node, whose reference `⟨0, 0⟩` reads `x`.
  | _, .nil, Q, _ => by
      refine ⟨#[[⟨.value σ, x⟩]], ?_, rfl, rfl, ?_⟩
      · simp [builder, SnocGraph.eval, IR.Graph.Builder.input, IR.runFrom, IR.Node.eval,
          Port.read_self, bind, Except.bind, pure, Except.pure]
      · intro j hj
        obtain rfl : j = 0 := by simpa [ports] using hj
        exact ⟨⟨0, 0⟩, rfl, rfl⟩
  | _, .snoc (ss := gs) (τ := outs) g node, Q, hQ => by
      rcases hbg : builder val g with ⟨b, P, refs⟩
      have hstep : builder val (SnocGraph.snoc g node : OpGraph K σ (gs.snoc outs)) =
          node.build val (b, P, refs) := by
        rw [← hbg]; rfl
      rw [hstep] at hQ ⊢
      cases node with
      | op o args h =>
          -- An operator step appends one node and a reference to each of its outputs.
          have hb : Node.build val (.op o args h) (b, P, refs) =
              (⟨b.nodes.push (.op ⟨_, _, o⟩ (args.refs refs).toArray)⟩, P,
                refs ++ ((List.range outs.length).map fun k =>
                  (⟨b.nodes.size, k⟩ : Ref)).toArray) :=
            rfl
          rw [hb] at hQ ⊢
          -- The earlier nodes run, since `Q` agrees with the built payload on them.
          obtain ⟨earlier, hrun, hsize, hrefsSize, hrefs⟩ := run_builder val x g Q (by
            rw [hbg]
            dsimp only
            intro m hm
            exact hQ m (by simp; omega))
          rw [hbg] at hrun hsize hrefsSize hrefs
          simp only at hrun hsize hrefsSize hrefs
          let rule := (o.rule? (α := α)).get (h.hasRuleEverywhere α)
          have hs : o.rule? (α := α) = some rule := (Option.some_get _).symm
          obtain ⟨values, hm, ho⟩ :=
            args_read (ps := (([[.value σ]] : List (List Port)) ++ gs.toList).flatten)
              (eval val g x) refs earlier hrefs args
          -- The new node reads its arguments and runs the operator's rule.
          have hnode : (IR.Node.op ⟨_, _, o⟩ (args.refs refs).toArray).eval Q
              [⟨.value σ, x⟩] earlier earlier.size =
                .ok (Port.Values.toErased outs (rule.forward (args.read (eval val g x)))) :=
            IR.evalOp_eq o h.check_eq_ok h.isValueChecked_eq_false hs (by simpa using hm) ho
          exact run_builder_snoc val x g (.op o args h) Q b.nodes refs _ earlier hrun hsize
            hrefsSize hrefs hnode
      | const p c =>
          -- A constant step appends one node, its payload entry and one reference.
          have hb : Node.build val (Δ := [[.value σ]] ++ gs.toList) (.const p c) (b, P, refs) =
              (⟨b.nodes.push (.const p)⟩, IR.Payload.setConst P b.nodes.size ⟨p, val p c⟩,
                refs.push ⟨b.nodes.size, 0⟩) :=
            rfl
          rw [hb, Array.push_eq_append] at hQ ⊢
          obtain ⟨earlier, hrun, hsize, hrefsSize, hrefs⟩ := run_builder val x g Q (by
            rw [hbg]
            dsimp only
            intro m hm
            have := hQ m (by simp; omega)
            simpa [Nat.ne_of_lt hm] using this)
          rw [hbg] at hrun hsize hrefsSize hrefs
          simp only at hrun hsize hrefsSize hrefs
          -- `Q` agrees with the built payload at the new node, so the node loads the constant.
          have hc : Q.const? earlier.size = some ⟨p, val p c⟩ := by
            have := hQ b.nodes.size (by simp)
            simpa [hsize] using this
          have hnode : (IR.Node.const p).eval Q [⟨.value σ, x⟩] earlier earlier.size =
              .ok [⟨p, val p c⟩] := by
            simp [IR.Node.eval, hc, Port.read_self, bind, Except.bind, pure, Except.pure]
          exact run_builder_snoc val x g (.const p c) Q b.nodes refs _ earlier hrun hsize
            hrefsSize hrefs hnode

/-- Every node of the graph of registered operators of a typed graph runs, for every input. -/
theorem run_toLoweredGraph_ok (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)}
    (g : OpGraph K σ gs) (outs : Array (Fin (ports σ gs).length)) (x : Tensor α σ) :
    ∃ values, (g.toLoweredGraph val outs).graph.run
    (g.toLoweredGraph val outs).payload [⟨.value σ, x⟩] =
      .ok values ∧ values.size = (g.toLoweredGraph val outs).graph.nodes.size := by
  rcases hbg : g.builder val with ⟨b, P, refs⟩
  obtain ⟨earlier, hrun, hsize, -, -⟩ :=
    run_builder val x g (({} : IR.Payload α).withConsts P) (fun _ _ => by rw [hbg]; simp)
  rw [hbg] at hrun hsize
  exact ⟨earlier, by simpa [toLoweredGraph, hbg, IR.Graph.run] using hrun, by
      simpa [toLoweredGraph, hbg]⟩

/-- The graph of registered operators of a typed graph returns the typed values at its outputs,
for every input. -/
theorem eval_toLoweredGraph (val : (p : Port) → K p → p.Carrier α) {gs : SnocList (List Port)}
    (g : OpGraph K σ gs)
    (outs : Array (Fin (ports σ gs).length)) (x : Tensor α σ) :
    (g.toLoweredGraph val outs).graph.eval (g.toLoweredGraph val outs).payload [⟨.value σ, x⟩] =
      .ok (outs.toList.map fun j => ⟨(ports σ gs).get j, Port.Values.get (g.eval val x) j⟩) := by
  rcases hbg : g.builder val with ⟨b, P, refs⟩
  obtain ⟨earlier, hrun, -, -, hrefs⟩ :=
    run_builder val x g (({} : IR.Payload α).withConsts P) (fun _ _ => by rw [hbg]; simp)
  rw [hbg] at hrun hrefs
  simp only at hrun hrefs
  simp only [toLoweredGraph, hbg, IR.Graph.eval, IR.Graph.run, hrun, bind, Except.bind]
  rw [Array.toList_map, List.mapM_map]
  induction outs.toList with
  | nil => rfl
  | cons j js ih =>
      obtain ⟨r, hr, hread⟩ := hrefs j.val j.isLt
      simp only [List.mapM_cons, hr, Option.getD_some, Function.comp, hread, ih, bind,
        Except.bind, pure, Except.pure, List.map_cons]

end IR.OpGraph

end TorchLean
