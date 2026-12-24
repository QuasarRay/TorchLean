/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.NN.Program.Ops.Pure

/-!
# Running graph nodes through an interpreter

`IR.Replay.run nodes payload values inputs` runs nodes of a graph of registered operators
(`TorchLean.IR.Graph`) through an interpreter of the `Ops` interface, from the first node that
`values` holds no outputs for to the last node, and returns `values` extended by the outputs of
every node it ran. A value (`Replay.Value`) is the interpreter's reference at a value or detached
port, its frozen argument at a frozen port and its data at an index, Boolean or integer port, so the
values given for the first nodes and the graph's inputs are the interpreter's own.

A graph input node reads entry `k` of `inputs` at its port, as an operator reads its operands
(`read`): a value where a frozen or detached port of its shape is expected, the same port
otherwise.

A constant node places the payload's constant at its port: `Ops.const` at a value or detached port,
fixed data (`Ops.dataConst`) otherwise. An operator node reads each of its references at its input
port as `Port.read` reads an erased value (the same port, or a value where a frozen or detached port
of its shape is expected) and runs `Ops.applyAll` of its operator on them. A graph input missing
from `inputs` or given at another port, a constant missing from the payload, a reference to no
earlier output, an input at another port, a custom operator and an operator that needs a capability
of the scalar (`Op.need`) that the record `caps` does not hold are errors, returned without running
later nodes. `caps` is the scalar's record where the caller knows its scalar (`IR.Imported.eval`),
and the record without capabilities by default, so a caller generic in the scalar, such as a
layer's forward pass, runs the operators that need none.

On an eager session every node is recorded on the session's tape, so the session's reverse sweep
differentiates the replayed nodes like any other.

`runLive` is the replay that releases, after each node, the outputs whose last use it is (a plan
such as `IR.Graph.releases`), each node keeping its id. `run_bind_eq_runLive` proves, for every
interpreter that obeys the monad laws and every plan under which no node reads a released output,
that the two replays continue alike into continuations that read only outputs not released, so an
interpreter whose references are values (the checked pure one) keeps only the values still to be
read. `TorchLean.Dual.M` runs the nodes of the forward
rules of `TorchLean.IR.Tangent.rule` this way.

## The replay theorem

Under the checked pure interpreter (`Ops (Except String) α`), whose references and data are
tensors, a value erases to the tensor it holds at its port (`Value.erase`: a frozen argument's
tensor, fixed data or a reference). `run_rel` proves that the replay of a graph from no outputs,
with the scalar's capability record, succeeds exactly where `IR.Graph.run` succeeds on the erased
inputs, and that each replayed output erases to the evaluated one, node by node. It holds at a
scalar without differentiation metadata (`Algebraic.detach?` is `none`; the checked interpreter
reads frozen and detached arguments detached, `Port.Args.values`, and `Graph.run` reads them as
they are) and for a payload without the program of any custom node of the graph: a replay refuses a
custom node, and `Graph.run` runs its program from the payload, so both fail there. `run_bind`
states a replay, its two layers of errors merged, as the hub's in-order traversal `IR.runFrom`, and
`node_rel` is the statement for one node, from outputs that agree node by node.
-/

@[expose] public section

namespace TorchLean.IR.Replay

/-- The argument of the interpreter `m` at port `p`, as `Ops.applyAll` takes it: a reference at a
value or detached port, a frozen argument (fixed data or a reference) at a frozen port, data at an
index, Boolean or integer port. -/
abbrev Slot (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] : Port → Type :=
  Port.Slot (Ops.Ref (m := m) (α := α))
    (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α))
    (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α))

/-- A value of the interpreter `m` with its port. -/
abbrev Value (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] : Type :=
  Σ p : Port, Slot m α p

section Interpreter

variable {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops m α]

/-- The value `v` at port `p`: the same port, or a value where a frozen or detached port of its
shape is expected, as `Port.read` reads an erased value; `none` at any other port. -/
def read : (p : Port) → Value m α → Option (Slot m α p)
  | ⟨.frozen, s⟩, ⟨⟨.value, t⟩, x⟩ => if h : t = s then some (.ref (h ▸ x)) else none
  | ⟨.detached, s⟩, ⟨⟨.value, t⟩, x⟩ => if h : t = s then some (h ▸ x) else none
  | p, ⟨q, x⟩ => if h : q = p then some (h ▸ x) else none

/-- The arguments of the ports `ps`, one value each, read at their ports (`read`). -/
def args : (ps : List Port) → List (Value m α) →
    Option (Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ps
      (Ops.DataRef (m := m) (α := α)))
  | [], [] => some ()
  | p :: ps, v :: vs => do
      let x ← read p v
      let rest ← args ps vs
      pure (x, rest)
  | _, _ => none

/-- The arguments of the ports `ps` as values, one per port. -/
def ofArgs (ps : List Port)
    (xs : Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ps
      (Ops.DataRef (m := m) (α := α))) : List (Value m α) :=
  List.TProd.toList (fun p x => (⟨p, x⟩ : Value m α)) ps xs

/-- The outputs of an operator as values, one entry per output port, `none` at a frozen or
detached port, where no operator of the table has an output. -/
def ofOuts : (ps : List Port) → Port.Outs (Ops.Ref (m := m) (α := α)) ps
    (Ops.DataRef (m := m) (α := α)) → List (Option (Value m α))
  | [], () => []
  | ⟨.value, s⟩ :: ps, (x, xs) => some ⟨⟨.value, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.frozen, _⟩ :: ps, (_, xs) => none :: ofOuts ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => none :: ofOuts ps xs
  | ⟨.index bounds, s⟩ :: ps, (x, xs) => some ⟨⟨.index bounds, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.bool, s⟩ :: ps, (x, xs) => some ⟨⟨.bool, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.integer signed width, s⟩ :: ps, (x, xs) =>
      some ⟨⟨.integer signed width, s⟩, x⟩ :: ofOuts ps xs

/-- A tensor carried at port `p` as a value of the interpreter: a constant reference at a value
or detached port, fixed data at the other ports. -/
def place : (p : Port) → p.Carrier α → m (Value m α)
  | ⟨.value, s⟩, t => do pure ⟨⟨.value, s⟩, ← Ops.const t⟩
  | ⟨.frozen, s⟩, t => pure ⟨⟨.frozen, s⟩, .data (Ops.dataConst t)⟩
  | ⟨.detached, s⟩, t => do pure ⟨⟨.detached, s⟩, ← Ops.const t⟩
  | ⟨.index bounds, s⟩, t => pure ⟨⟨.index bounds, s⟩, Ops.dataConst t⟩
  | ⟨.bool, s⟩, t => pure ⟨⟨.bool, s⟩, Ops.dataConst t⟩
  | ⟨.integer signed width, s⟩, t => pure ⟨⟨.integer signed width, s⟩, Ops.dataConst t⟩

/-- The capability record `caps` for `op` where it holds what `op` needs (`Op.need`), and `none`
where it does not. -/
def supported? (caps : Op.Capabilities α) {ins outs : List Port} (op : Op ins outs) :
    Option (Op.Supported α op) :=
  if h : op.need.Available caps then some ⟨caps, h⟩ else none

/-- The value of output `r` among `values`, `none` when no output is there. -/
def lookup (values : Array (List (Option (Value m α)))) (r : Ref) : Option (Value m α) :=
  (values[r.node]?.bind (·[r.out]?)).join

/-- The outputs of node `n`, the node with id `j`, after the nodes whose outputs are `values`,
with the graph inputs `inputs`. -/
def node (payload : Payload α) (values : Array (List (Option (Value m α)))) (j : Nat)
    (inputs : Array (Value m α) := #[]) (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    Node → m (Except String (List (Option (Value m α))))
  | .input k p => match inputs[k]? with
      | none => pure (.error s!"replay: graph input {k} at node {j} has no value")
      | some v => match read p v with
        | none => pure (.error s!"replay: graph input {k} at node {j} is given at another port")
        | some x => pure (.ok [some ⟨p, x⟩])
  | .const p => match payload.const? j with
      | none => pure (.error s!"replay: node {j} has no constant in the payload")
      | some v => match p.read v with
        | .error e => pure (.error s!"replay: node {j}: {e}")
        | .ok t => do pure (.ok [some (← place p t)])
  | .op ⟨ins, outs, o⟩ refs =>
      let tag (_ : Unit) := o.tag
      match refs.toList.mapM (lookup values) with
      | none => pure (.error s!"replay: node {j} ({tag ()}) reads an output that has no value")
      | some vs => match args ins vs with
        | none => pure (.error s!"replay: node {j} ({tag ()}) reads an input at another port")
        | some xs =>
          if !o.isRuleAdmissible then
            pure (.error s!"replay: node {j} ({tag ()}) has no rule to run")
          else match supported? caps o with
          | none => pure (.error s!"replay: node {j} ({tag ()}) needs a capability of the scalar")
          | some supported => do
              let ys ← Ops.applyAll (m := m) (supported := supported) o xs
              pure (.ok (ofOuts outs ys))

/-- Run `nodes` with `payload`, the graph inputs `inputs` and the capability record `caps` from node
`values.size` on, `values` holding the outputs of the nodes before it, and return the outputs of
every node, or the first error. -/
def run (nodes : Array Node) (payload : Payload α) (values : Array (List (Option (Value m α))))
    (inputs : Array (Value m α) := #[]) (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    m (Except String (Array (List (Option (Value m α))))) := do
  let mut values := values
  for j in [values.size:nodes.size] do
    let some n := nodes[j]? | return .error s!"replay: no node {j}"
    match ← node payload values j inputs caps n with
    | .error e => return .error e
    | .ok outs => values := values.push outs
  return .ok values

/-- A replay from the outputs of every node returns them. -/
theorem run_of_le [LawfulMonad m] (nodes : Array Node) (payload : Payload α)
    (values : Array (List (Option (Value m α)))) (inputs : Array (Value m α))
    (caps : Op.Capabilities α) (h : nodes.size ≤ values.size) :
    run nodes payload values inputs caps = pure (.ok values) := by
  have h0 : (nodes.size - values.size + 1 - 1) / 1 = 0 := by omega
  simp only [run, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, h0,
    List.range'_zero, List.forIn_nil, pure_bind]

/-- A replay from the outputs of the nodes before node `values.size` runs that node, then, where it
succeeds, the replay from the outputs with its own appended. -/
theorem run_of_lt [LawfulMonad m] (nodes : Array Node) (payload : Payload α)
    (values : Array (List (Option (Value m α)))) (inputs : Array (Value m α))
    (caps : Op.Capabilities α) (h : values.size < nodes.size) :
    run nodes payload values inputs caps =
      node payload values values.size inputs caps nodes[values.size] >>= fun
        | .error e => pure (.error e)
        | .ok outs => run nodes payload (values.push outs) inputs caps := by
  have hs : (nodes.size - values.size + 1 - 1) / 1 =
      (nodes.size - (values.size + 1) + 1 - 1) / 1 + 1 := by
    omega
  have hn : nodes[values.size]? = some nodes[values.size] := Array.getElem?_eq_getElem h
  simp only [run, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, hs,
    List.range'_succ, List.forIn_cons, hn, bind_assoc, Array.size_push]
  congr 1
  funext r
  cases r <;> simp

omit [Monad m] in
/-- From outputs related row by row through `f` (an output `o` and an erased value `w` are related
where `o.bind f = some w`), an output is replayed and related exactly where it is read. -/
theorem lookup_bind_rel {f : Value m α → Option (ErasedValue α)}
    {V : Array (List (Option (Value m α)))} {W : Array (List (ErasedValue α))}
    (h : List.Forall₂ (List.Forall₂ fun o w => o.bind f = some w) V.toList W.toList) (r : Ref) :
    (lookup V r).bind f = (r.read W).toOption := by
  have h₁ := List.forall₂_getElem? h r.node
  simp only [Array.getElem?_toList] at h₁
  unfold lookup Ref.read
  generalize V[r.node]? = ov at h₁ ⊢
  generalize W[r.node]? = ow at h₁ ⊢
  cases h₁ with
  | none => simp [Except.toOption, throw, throwThe, MonadExceptOf.throw]
  | some hl =>
      rename_i l l'
      have h₂ := List.forall₂_getElem? hl r.out
      simp only [bind, Option.bind]
      generalize l[r.out]? = ox at h₂ ⊢
      generalize l'[r.out]? = oy at h₂ ⊢
      cases h₂ with
      | none => simp [Except.toOption, throw, throwThe, MonadExceptOf.throw]
      | some hx =>
          rename_i x y
          cases x with
          | none => simp at hx
          | some x => simpa [Except.toOption, pure, Except.pure] using hx

omit [Monad m] in
/-- From outputs related row by row through `f`, the outputs that a list of references replays and
reads are related one by one. -/
theorem mapM_lookup_forall₂ {f : Value m α → Option (ErasedValue α)}
    {V : Array (List (Option (Value m α)))} {W : Array (List (ErasedValue α))}
    (h : List.Forall₂ (List.Forall₂ fun o w => o.bind f = some w) V.toList W.toList) :
    ∀ (refs : List Ref) {vs : List (Value m α)} {ws : List (ErasedValue α)},
      refs.mapM (lookup V) = some vs → refs.mapM (fun r : Ref => r.read W) = .ok ws →
        List.Forall₂ (fun v w => f v = some w) vs ws
  | [], vs, ws, hv, hw => by
      simp only [List.mapM_nil, pure, Option.some.injEq] at hv
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hw
      subst hv hw
      exact .nil
  | r :: refs, vs, ws, hv, hw => by
      rw [List.mapM_cons] at hv hw
      obtain ⟨v, hv₁, hv⟩ := Option.bind_eq_some_iff.1 hv
      obtain ⟨vs', hv₂, hv⟩ := Option.bind_eq_some_iff.1 hv
      obtain ⟨w, hw₁, hw⟩ := Except.bind_eq_ok_iff.1 hw
      obtain ⟨ws', hw₂, hw⟩ := Except.bind_eq_ok_iff.1 hw
      cases hv
      cases hw
      have hr := lookup_bind_rel h r
      rw [hv₁, hw₁] at hr
      exact .cons (by simpa [Except.toOption] using hr) (mapM_lookup_forall₂ h refs hv₂ hw₂)

/-- A node's replay depends on the outputs before it only through the values its references
look up. -/
theorem node_congr (payload : Payload α) {V V' : Array (List (Option (Value m α)))} (j : Nat)
    (inputs : Array (Value m α)) (caps : Op.Capabilities α) {n : Node}
    (h : ∀ r ∈ n.reads, lookup V r = lookup V' r) :
    node payload V j inputs caps n = node payload V' j inputs caps n := by
  cases n with
  | input => rfl
  | const => rfl
  | op o refs =>
      obtain ⟨ins, outs, o⟩ := o
      have : refs.toList.mapM (lookup V) = refs.toList.mapM (lookup V') :=
        mapM_congr fun r hr => h r (Array.mem_toList_iff.1 hr)
      simp only [node, this]

/-- `run` from the outputs `values`, at most `fuel` nodes, releasing after node `j` the outputs
that `plan` lists at `j` (`IR.release`), so each node's id is still the number of entries before
it. -/
def runLive (nodes : Array Node) (payload : Payload α) (plan : Array (Array Nat))
    (inputs : Array (Value m α)) (caps : Op.Capabilities α) :
    Nat → Array (List (Option (Value m α))) → m (Except String (Array (List (Option (Value m α)))))
  | 0, values => pure (.ok values)
  | fuel + 1, values =>
      match nodes[values.size]? with
      | none => pure (.error s!"replay: no node {values.size}")
      | some n => do
          match ← node payload values values.size inputs caps n with
          | .error e => pure (.error e)
          | .ok outs =>
              runLive nodes payload plan inputs caps fuel
                (release (values.push outs) (plan[values.size]?.getD #[]))

/-- **Releasing keeps a replay.** Where no node reads an output released before it, the replay of
the nodes from `V` and the one that releases outputs from `V'`, which agree on every output not
released, continue alike into continuations that agree on errors and on tables that agree on every
output not released after the last node. -/
theorem run_bind_eq_runLive [LawfulMonad m] {nodes : Array Node} {payload : Payload α}
    {plan : Array (Array Nat)} {inputs : Array (Value m α)} {caps : Op.Capabilities α}
    (hsafe : ∀ (t : Nat) (n : Node), nodes[t]? = some n → ∀ r ∈ n.reads,
      ¬ Released plan t r.node) {γ : Type} :
    ∀ (fuel : Nat) (V V' : Array (List (Option (Value m α)))), fuel = nodes.size - V.size →
      V.size = V'.size → (∀ k, ¬ Released plan V.size k → V[k]? = V'[k]?) →
      ∀ (K K' : Except String (Array (List (Option (Value m α)))) → m γ),
        (∀ e, K (.error e) = K' (.error e)) →
        (∀ v v', v.size = v'.size → (∀ k, ¬ Released plan v.size k → v[k]? = v'[k]?) →
          K (.ok v) = K' (.ok v')) →
        (run nodes payload V inputs caps >>= K) =
          (runLive nodes payload plan inputs caps fuel V' >>= K')
  | 0, V, V', hfuel, hsize, hagree, K, K', _, hK => by
      rw [run_of_le nodes payload V inputs caps (by omega)]
      simp only [runLive, pure_bind]
      exact hK V V' hsize hagree
  | fuel + 1, V, V', hfuel, hsize, hagree, K, K', hE, hK => by
      have hlt : V.size < nodes.size := by omega
      rw [run_of_lt nodes payload V inputs caps hlt]
      have hn : nodes[V'.size]? = some nodes[V.size] := by
        rw [← hsize]; exact Array.getElem?_eq_getElem hlt
      simp only [runLive, hn, bind_assoc]
      rw [← hsize, node_congr payload V.size inputs caps (n := nodes[V.size]) (V' := V')
        (fun r hr => by
          have := hagree r.node (hsafe V.size _ (Array.getElem?_eq_getElem hlt) r hr)
          simp only [lookup, this])]
      refine congrArg _ (funext fun res => ?_)
      cases res with
      | error e => simp only [pure_bind]; exact hE e
      | ok outs =>
          simp only
          refine run_bind_eq_runLive hsafe fuel (V.push outs)
            (release (V'.push outs) (plan[V.size]?.getD #[])) (by simp; omega)
            (by simp [size_release, hsize]) (fun k hk => ?_) K K' hE hK
          have hk₁ : ¬ Released plan V.size k := fun ⟨i, hi, hm⟩ => hk ⟨i, by simp; omega, hm⟩
          have hk₂ : k ∉ plan[V.size]?.getD #[] := fun hm => hk ⟨V.size, by simp, hm⟩
          rw [getElem?_release hk₂, Array.getElem?_push, Array.getElem?_push, ← hsize,
            hagree k hk₁]

end Interpreter

section Pure

variable {α : Type} [Storage α] [Context α]

/-- A frozen argument of the checked pure interpreter as its tensor, fixed data or a reference. -/
def frozenTensor {s : Shape} : Port.FrozenArg (Tensor α ·) (Tensor α ·) s → Tensor α s
  | .data x => x
  | .ref x => x

/-- The tensor that a slot of the checked pure interpreter holds at port `p`. -/
def eraseSlot : (p : Port) → Slot (Except String) α p → p.Carrier α
  | ⟨.value, _⟩, x => x
  | ⟨.frozen, _⟩, x => frozenTensor x
  | ⟨.detached, _⟩, x => x
  | ⟨.index _, _⟩, x => x
  | ⟨.bool, _⟩, x => x
  | ⟨.integer _ _, _⟩, x => x

/-- A value of the checked pure interpreter as an erased value: the tensor it holds at its port. -/
def Value.erase (v : Value (Except String) α) : ErasedValue α := ⟨v.1, eraseSlot v.1 v.2⟩

/-- A value reads at port `p` exactly as its erasure does, as the same tensor. -/
theorem read_erase (p : Port) (v : Value (Except String) α) :
    (read p v).map (eraseSlot p) = (Port.read p v.erase).toOption := by
  rcases p with ⟨k, s⟩
  rcases v with ⟨⟨k', t⟩, x⟩
  cases k <;> (try cases ‹Port.Role›) <;> cases k' <;> (try cases ‹Port.Role›) <;>
    simp only [read, Port.read, Value.erase, eraseSlot] <;>
    first
    | (simp [Except.toOption, throw, throwThe, MonadExceptOf.throw]; done)
    | (by_cases h : t = s
       · subst h
         simp [Except.toOption, pure, Except.pure, eraseSlot, frozenTensor]
       · simp [h, Except.toOption, throw, throwThe, MonadExceptOf.throw])
    | (split_ifs with h
       · cases h
         simp [Except.toOption, pure, Except.pure, eraseSlot]
       · simp only [h, ↓reduceDIte]
         rfl)

/-- A replayed output and an evaluated one that agree: the replayed one is present and erases to
the evaluated one. -/
def Rel (o : Option (Value (Except String) α)) (w : ErasedValue α) : Prop :=
  o.map Value.erase = some w

/-- From outputs that agree row by row, an output is replayed exactly where it is read, as the
same erased value. -/
theorem lookup_rel {V : Array (List (Option (Value (Except String) α)))}
    {W : Array (List (ErasedValue α))} (h : List.Forall₂ (List.Forall₂ Rel) V.toList W.toList)
    (r : Ref) : (lookup V r).map Value.erase = (r.read W).toOption := by
  simpa [Option.map_eq_bind] using lookup_bind_rel (f := fun v => some v.erase)
    (h.imp fun _ _ => List.Forall₂.imp fun _ _ hw => by simpa [Rel, Option.map_eq_bind] using hw) r

/-- From outputs that agree row by row, a list of outputs is replayed exactly where it is read, as
the same erased values. -/
theorem mapM_lookup_rel {V : Array (List (Option (Value (Except String) α)))}
    {W : Array (List (ErasedValue α))} (h : List.Forall₂ (List.Forall₂ Rel) V.toList W.toList) :
    ∀ refs : List Ref,
      (refs.mapM (lookup V)).map (·.map Value.erase) =
        (refs.mapM (fun r : Ref => r.read W)).toOption
  | [] => rfl
  | r :: refs => by
      have ih := mapM_lookup_rel h refs
      have hr := lookup_rel h r
      rw [List.mapM_cons, List.mapM_cons]
      cases hl : lookup V r with
      | none =>
          rw [hl] at hr
          cases hw : r.read W with
          | error e => simp [Except.toOption, bind, Except.bind]
          | ok w => simp [hw, Except.toOption] at hr
      | some v =>
          rw [hl] at hr
          cases hw : r.read W with
          | error e => simp [hw, Except.toOption] at hr
          | ok w =>
              simp only [hw, Except.toOption, Option.map_some, Option.some.injEq] at hr
              cases hm : refs.mapM (lookup V) with
              | none =>
                  rw [hm] at ih
                  cases hm' : refs.mapM (fun r : Ref => r.read W) with
                  | error e => simp [Except.toOption, bind, Except.bind]
                  | ok ws => simp [hm', Except.toOption] at ih
              | some vs =>
                  rw [hm] at ih
                  cases hm' : refs.mapM (fun r : Ref => r.read W) with
                  | error e => simp [hm', Except.toOption] at ih
                  | ok ws =>
                      simp only [hm', Except.toOption, Option.map_some, Option.some.injEq] at ih
                      simp [Except.toOption, bind, Except.bind, pure, Except.pure, hr, ih]

/-- Without differentiation metadata, the value of an argument at port `p` is its tensor. -/
private theorem values_fst (hdetach : Algebraic.detach? (α := α) = none) (p : Port) (ps : List Port)
    (xs : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) (p :: ps)) :
    (Port.Args.values (p :: ps) xs).1 = eraseSlot p xs.1 := by
  have hd : ∀ {s : Shape} (y : Tensor α s), Tensor.detach y = y := fun y => by
    simp only [Tensor.detach, hdetach]
  rcases p with ⟨k, s⟩
  rcases xs with ⟨x, rest⟩
  cases k <;> (try cases ‹Port.Role›)
  all_goals first
    | rfl
    | exact hd x
    | (cases x <;> exact hd _)

/-- Without differentiation metadata, values read as the arguments of ports exactly where their
erasures read as the values of those ports, with the same values. -/
private theorem args_rel (hdetach : Algebraic.detach? (α := α) = none) :
    ∀ (ps : List Port) (vs : List (Value (Except String) α)),
      (args ps vs).map (Port.Args.values ps) =
        (Port.Values.ofErased ps (vs.map Value.erase)).toOption
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | p :: ps, v :: vs => by
      have ih := args_rel hdetach ps vs
      have hr := read_erase p v
      simp only [args, List.map_cons, Port.Values.ofErased]
      cases hx : read p v with
      | none =>
          rw [hx] at hr
          cases hy : Port.read p v.erase with
          | error e => rfl
          | ok y => simp [hy, Except.toOption] at hr
      | some x =>
          rw [hx] at hr
          cases hy : Port.read p v.erase with
          | error e => simp [hy, Except.toOption] at hr
          | ok y =>
              simp only [hy, Except.toOption, Option.map_some, Option.some.injEq] at hr
              cases ha : args ps vs with
              | none =>
                  rw [ha] at ih
                  cases hb : Port.Values.ofErased ps (vs.map Value.erase) with
                  | error e => simp only [bind, Option.bind, Except.bind, Except.toOption]; rfl
                  | ok ys => simp [hb, Except.toOption] at ih
              | some rest =>
                  rw [ha] at ih
                  cases hb : Port.Values.ofErased ps (vs.map Value.erase) with
                  | error e => simp [hb, Except.toOption] at ih
                  | ok ys =>
                      simp only [hb, Except.toOption, Option.map_some, Option.some.injEq] at ih
                      simp only [bind, Option.bind, Except.bind, pure, Except.pure,
                        Except.toOption]
                      refine congrArg some (Prod.ext ?_ ih)
                      exact (values_fst hdetach p ps (x, rest)).trans hr

/-- Outputs at no frozen or detached port replay as their erasures. -/
private theorem ofOuts_rel :
    ∀ (ps : List Port), (∀ p ∈ ps, p.kind ≠ .frozen ∧ p.kind ≠ .detached) →
      ∀ ys : Port.Values α ps,
        List.Forall₂ Rel (ofOuts (m := Except String) ps (Port.Values.outs ps ys))
          (Port.Values.toErased ps ys)
  | [], _, _ => .nil
  | ⟨k, s⟩ :: ps, h, (y, ys) => by
      have ih := ofOuts_rel ps (fun q hq => h q (.tail _ hq)) ys
      have hk := h _ (.head _)
      cases k <;> (try cases ‹Port.Role›)
      all_goals first
        | (simp at hk; done)
        | exact .cons rfl ih

/-- A tensor placed at a port erases to itself at that port. -/
private theorem place_rel (p : Port) (t : p.Carrier α) :
    (place (m := Except String) p t).map Value.erase = .ok ⟨p, t⟩ := by
  rcases p with ⟨k, s⟩
  cases k <;> (try cases ‹Port.Role›) <;> rfl

/-- No operator of the table has an output at a frozen or detached port. -/
private theorem outs_kind {ins outs : List Port} (op : Op ins outs) :
    ∀ p ∈ outs, p.kind ≠ .frozen ∧ p.kind ≠ .detached := by
  intro p hp
  have hv : p.kind.isScalar = true → p.kind = .value := Op.kind_eq_value_of_mem_outs op hp
  constructor <;> intro hk <;> simp [hk, Port.Kind.isScalar] at hv

/-- The checked pure call of `op` with the record `caps` succeeds exactly where `op` has a rule at
`caps`, passes its attribute check and accepts the argument values, with the rule's forward
values. -/
private theorem checkedApplyAll_eq_ok_iff [caps : Op.Capabilities α] {ins outs : List Port}
    {op : Op ins outs}
    {h : op.need.Available caps}
    {xs : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins}
    {ys : Port.Values α outs} :
    @Ops.checkedApplyAll α _ _ ins outs op ⟨caps, h⟩ xs = .ok ys ↔
      ∃ rule, op.check = .ok () ∧ op.rule? = some rule ∧ rule.validate (xs.values ins) = .ok () ∧
        ys = rule.forward (xs.values ins) := by
  unfold Ops.checkedApplyAll
  cases hc : op.check with
  | error e =>
      rw [@Op.checkedRule_of_check_eq_error α _ _ caps _ _ _ _ _ hc]
      simp [bind, Except.bind]
  | ok u =>
      cases u
      cases hr : op.rule? (α := α) with
      | none =>
          rw [@Op.checkedRule_of_rule?_eq_none α _ _ caps _ _ _ _ hc hr]
          simp [bind, Except.bind]
      | some rule =>
          rw [@Op.checkedRule_of_rule?_eq_some α _ _ caps _ _ _ _ _ hc hr]
          cases hv : rule.validate (xs.values ins) with
          | error e => simp [hv, bind, Except.bind]
          | ok v =>
              cases v
              simp [hv, bind, Except.bind, pure, Except.pure, eq_comm]

/-- The replay theorem for one node `n` with id `j`: from outputs that agree row by row, at a
scalar without differentiation metadata and with the scalar's capability record, the replay of `n`,
its two layers of errors merged, succeeds exactly where `Node.eval` does on the erased inputs, with
outputs that agree, where `n` is no custom node with a program in the payload. -/
theorem node_rel (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {payload : Payload α} {V : Array (List (Option (Value (Except String) α)))}
    {W : Array (List (ErasedValue α))} (hVW : List.Forall₂ (List.Forall₂ Rel) V.toList W.toList)
    (j : Nat) (inputs : Array (Value (Except String) α)) (n : Node)
    (hcustom : ∀ name shapes output (refs : Array Ref),
      n = .op ⟨_, _, .custom name shapes output⟩ refs → payload.custom? j = none) :
    (∀ outs, (node payload V j inputs caps n >>= id) = .ok outs →
      ∃ ws, n.eval payload (inputs.toList.map Value.erase) W j = .ok ws ∧
        List.Forall₂ Rel outs ws) ∧
    (∀ ws, n.eval payload (inputs.toList.map Value.erase) W j = .ok ws →
      ∃ outs, (node payload V j inputs caps n >>= id) = .ok outs ∧ List.Forall₂ Rel outs ws) := by
  cases n with
  | input k p =>
      have hk : (inputs.toList.map Value.erase)[k]? = (inputs[k]?).map Value.erase := by
        simp
      simp only [node, Node.eval, hk]
      cases hv : inputs[k]? with
      | none =>
          refine ⟨fun _ h => ?_, fun _ h => ?_⟩ <;>
            simp [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
      | some v =>
          have hr := read_erase p v
          dsimp only [Option.map_some]
          cases hx : read p v with
          | none =>
              rw [hx] at hr
              cases hy : Port.read p v.erase with
              | error e =>
                  refine ⟨fun _ h => ?_, fun _ h => ?_⟩ <;>
                    simp [bind, Except.bind, pure, Except.pure] at h
              | ok y => simp [hy, Except.toOption] at hr
          | some x =>
              rw [hx] at hr
              cases hy : Port.read p v.erase with
              | error e => simp [hy, Except.toOption] at hr
              | ok y =>
                  simp only [hy, Except.toOption, Option.map_some, Option.some.injEq] at hr
                  refine ⟨fun outs h => ⟨[⟨p, y⟩],
                    by simp [bind, Except.bind, pure, Except.pure], ?_⟩,
                    fun ws h => ⟨[some ⟨p, x⟩], rfl, ?_⟩⟩
                  · simp only [bind, Except.bind, pure, Except.pure, id, Except.ok.injEq] at h
                    subst h
                    exact .cons (by simp [Rel, Value.erase, hr]) .nil
                  · simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
                    subst h
                    exact .cons (by simp [Rel, Value.erase, hr]) .nil
  | const p =>
      simp only [node, Node.eval]
      cases hv : payload.const? j with
      | none =>
          refine ⟨fun _ h => ?_, fun _ h => ?_⟩ <;>
            simp [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
      | some v =>
          dsimp only
          cases ht : Port.read p v with
          | error e =>
              refine ⟨fun _ h => ?_, fun _ h => ?_⟩ <;>
                simp [bind, Except.bind, pure, Except.pure] at h
          | ok t =>
              have hpl := place_rel p t
              cases hp : place (m := Except String) p t with
              | error e => simp [hp, Except.map] at hpl
              | ok w =>
                  simp only [hp, Except.map, Except.ok.injEq] at hpl
                  refine ⟨fun outs h => ⟨[⟨p, t⟩], by simp [bind, Except.bind, pure, Except.pure],
                    ?_⟩, fun ws h => ⟨[some w], by simp [hp, bind, Except.bind, pure, Except.pure],
                    ?_⟩⟩
                  · simp only [hp, bind, Except.bind, pure, Except.pure, id, Except.ok.injEq] at h
                    subst h
                    exact .cons (by simp [Rel, hpl]) .nil
                  · simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
                    subst h
                    exact .cons (by simp [Rel, hpl]) .nil
  | op o refs =>
      rcases o with ⟨ins, outs, op⟩
      by_cases hc : ∃ (name : String) (shapes : List Shape) (output : Shape),
          ins = shapes.map Port.value ∧
          HEq (⟨outs, op⟩ : Σ outs, Op ins outs)
            (⟨[Port.value output], Op.custom name shapes output⟩ :
              Σ outs, Op (shapes.map Port.value) outs)
      · obtain ⟨name, shapes, output, rfl, hh⟩ := hc
        obtain ⟨rfl, hop⟩ := Sigma.mk.inj_iff.1 (eq_of_heq hh)
        cases hop
        have hP := hcustom name shapes output refs rfl
        refine ⟨fun outs h => ?_, fun ws h => ?_⟩
        · exfalso
          simp only [node] at h
          revert h
          cases refs.toList.mapM (lookup V) with
          | none => simp [bind, Except.bind, pure, Except.pure]
          | some vs =>
              dsimp only
              cases args (shapes.map Port.value) vs with
              | none => simp [bind, Except.bind, pure, Except.pure]
              | some xs => simp [Op.isRuleAdmissible, bind, Except.bind, pure, Except.pure]
        · exfalso
          simp only [Node.eval, evalOp, runCustom, hP] at h
          revert h
          split <;> simp [bind, Except.bind, throw, throwThe,
            MonadExceptOf.throw]
      · have hc' : ∀ (name : String) (shapes : List Shape) (output : Shape),
            ins = shapes.map Port.value →
            HEq (⟨outs, op⟩ : Σ outs, Op ins outs)
              (⟨[Port.value output], Op.custom name shapes output⟩ :
                Σ outs, Op (shapes.map Port.value) outs) → False :=
          fun name shapes output h₁ h₂ => hc ⟨name, shapes, output, h₁, h₂⟩
        simp only [Node.eval]
        rw [evalOp.eq_2 _ _ _ _ _ _ _ hc']
        have hl := mapM_lookup_rel hVW refs.toList
        refine ⟨fun rs h => ?_, fun ws h => ?_⟩
        · simp only [node] at h
          cases hm : refs.toList.mapM (lookup V) with
          | none => simp [hm, bind, Except.bind, pure, Except.pure] at h
          | some vs =>
            simp only [hm] at h
            rw [hm] at hl
            cases ha : args ins vs with
            | none => simp [ha, bind, Except.bind, pure, Except.pure] at h
            | some xs =>
              simp only [ha] at h
              cases hra : op.isRuleAdmissible with
              | false => simp [hra, bind, Except.bind, pure, Except.pure] at h
              | true =>
                simp only [hra, Bool.not_true, Bool.false_eq_true, ite_false] at h
                by_cases havail : op.need.Available caps
                · simp only [supported?, havail, ↓reduceDIte] at h
                  change ((Port.Values.outs outs <$> @Ops.checkedApplyAll α _ _ ins outs op
                    ⟨caps, havail⟩ xs) >>= fun ys => pure (Except.ok (ofOuts outs ys))) >>= id =
                      Except.ok rs at h
                  cases hca : @Ops.checkedApplyAll α _ _ ins outs op ⟨caps, havail⟩ xs with
                  | error e => simp [hca, bind, Except.bind, Functor.map,
                      Except.map] at h
                  | ok ys =>
                    simp only [hca, bind, Except.bind, pure, Except.pure, Functor.map, Except.map,
                      id, Except.ok.injEq] at h
                    subst h
                    obtain ⟨rule, hck, hr, hv, rfl⟩ := checkedApplyAll_eq_ok_iff.1 hca
                    have hread : refs.toList.mapM (fun r => Ref.read W r) =
                        .ok (vs.map Value.erase) := by
                      revert hl
                      cases refs.toList.mapM (fun r => Ref.read W r) <;>
                        simp [Except.toOption]
                      intro h; rw [h]
                    have hx := args_rel hdetach ins vs
                    rw [ha] at hx
                    have hof : Port.Values.ofErased ins (vs.map Value.erase) =
                        .ok (xs.values ins) := by
                      revert hx
                      cases Port.Values.ofErased ins (vs.map Value.erase) <;>
                        simp [Except.toOption]
                      intro h; rw [h]
                    refine ⟨Port.Values.toErased outs (rule.forward (xs.values ins)), ?_,
                      ofOuts_rel outs (outs_kind op) _⟩
                    simp only [Op.invoke, Op.checkedRule_of_rule?_eq_some hck hr, hread, hof,
                      rule.check_ok _ _ hv, bind, Except.bind, pure, Except.pure,
                      rule.prepare_value]
                · simp [supported?, havail, bind, Except.bind, pure, Except.pure] at h
        · obtain ⟨values, xs', rule, hck, hin, hx', hr, hv, rfl⟩ := Op.invoke_eq_ok h
          rw [hin] at hl
          obtain ⟨vs, hm, hvs⟩ : ∃ vs, refs.toList.mapM (lookup V) = some vs ∧
              vs.map Value.erase = values := by
            revert hl
            cases refs.toList.mapM (lookup V) <;> simp [Except.toOption]
          have hx := args_rel hdetach ins vs
          rw [hvs, hx'] at hx
          obtain ⟨xs, ha, hxs⟩ : ∃ xs, args ins vs = some xs ∧ xs.values ins = xs' := by
            revert hx
            cases args ins vs <;> simp [Except.toOption]
          subst hxs
          have hsome : (op.rule? (α := α)).isSome = true := by rw [hr]; rfl
          obtain ⟨hra, havail⟩ := (Op.isSome_rule?_iff caps op).1 hsome
          have hca : @Ops.checkedApplyAll α _ _ ins outs op ⟨caps, havail⟩ xs =
              .ok (rule.forward (xs.values ins)) :=
            checkedApplyAll_eq_ok_iff.2 ⟨rule, hck, hr, hv, rfl⟩
          refine ⟨ofOuts outs (Port.Values.outs outs (rule.forward (xs.values ins))), ?_,
            ofOuts_rel outs (outs_kind op) _⟩
          simp only [node, hm, ha, hra, Bool.not_true, Bool.false_eq_true, ite_false, supported?,
            havail, ↓reduceDIte]
          change ((Port.Values.outs outs <$> @Ops.checkedApplyAll α _ _ ins outs op
            ⟨caps, havail⟩ xs) >>= fun ys =>
              pure (Except.ok (ofOuts (m := Except String) (α := α) outs ys))) >>= id = _
          simp [hca, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]

/-- In the checked pure interpreter, a replay with its two layers of errors merged is the hub's
in-order traversal `IR.runFrom` of the nodes from the first one `values` holds no outputs for. -/
theorem run_bind (nodes : Array Node) (payload : Payload α)
    (inputs : Array (Value (Except String) α)) (caps : Op.Capabilities α) :
    ∀ values : Array (List (Option (Value (Except String) α))),
      (run nodes payload values inputs caps >>= id) =
        runFrom (fun e j n => node payload e j inputs caps n >>= id) values
          (nodes.toList.drop values.size) := by
  intro values
  generalize hk : nodes.size - values.size = k
  induction k generalizing values with
  | zero =>
      have hdrop : nodes.toList.drop values.size = [] :=
        List.drop_eq_nil_of_le (by simp; omega)
      rw [hdrop]
      simp only [run, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size]
      have h0 : (nodes.size - values.size + 1 - 1) / 1 = 0 := by omega
      rw [h0]
      rfl
  | succ k ih =>
      have hlt : values.size < nodes.size := by omega
      have hdrop := List.drop_eq_getElem_cons (l := nodes.toList) (i := values.size)
        (by simpa using hlt)
      rw [hdrop, runFrom_cons]
      have hn : nodes[values.size]? = some nodes.toList[values.size] := by
        simp [Array.getElem?_eq_getElem hlt]
      have hs : (nodes.size - values.size + 1 - 1) / 1 = k + 1 := by omega
      simp only [run, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, hs,
        List.range'_succ, List.forIn_cons, hn]
      cases hnode : node payload values values.size inputs caps nodes.toList[values.size] with
      | error e => rfl
      | ok r =>
          cases r with
          | error e => rfl
          | ok outs =>
              have ih' := ih (values.push outs) (by simp; omega)
              have hs' : (nodes.size - (values.size + 1) + 1 - 1) / 1 = k := by omega
              simp only [run, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size,
                Array.size_push, hs'] at ih'
              simp only [bind, Except.bind, pure, Except.pure, id] at ih' ⊢
              exact ih'

/-- Outputs agree row by row exactly where the replayed ones, erased, are the evaluated ones, all
present. -/
theorem rel_iff {V : Array (List (Option (Value (Except String) α)))}
    {W : Array (List (ErasedValue α))} :
    List.Forall₂ (List.Forall₂ Rel) V.toList W.toList ↔
      V.map (·.map (·.map Value.erase)) = W.map (·.map some) := by
  have row : ∀ (l : List (Option (Value (Except String) α))) (l' : List (ErasedValue α)),
      List.Forall₂ Rel l l' ↔ l.map (·.map Value.erase) = l'.map some := by
    intro l l'
    rw [← List.forall₂_eq_eq_eq, List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    rfl
  rw [← Array.toList_inj, Array.toList_map, Array.toList_map, ← List.forall₂_eq_eq_eq,
    List.forall₂_map_left_iff, List.forall₂_map_right_iff]
  exact ⟨fun h => h.imp fun l l' => (row l l').1, fun h => h.imp fun l l' => (row l l').2⟩

/-- A replay succeeds in both layers exactly where it succeeds with its errors merged. -/
private theorem bind_id_eq_ok {X : Type} {x : Except String (Except String X)} {v : X} :
    (x >>= id) = .ok v ↔ x = .ok (.ok v) := by
  rcases x with e | (e | v') <;> simp [bind, Except.bind]

/-- **The replay theorem.** At a scalar without differentiation metadata (`Algebraic.detach?` is
`none`), with the scalar's capability record, and for a payload without the program of any custom
node of the graph (in particular on a graph without custom nodes), the replay of a graph `g` from no
outputs on the inputs `inputs` under the checked pure interpreter succeeds exactly where
`Graph.run` succeeds on their erasures, and every replayed output, erased, is the evaluated one,
node by node. -/
theorem run_rel (hdetach : Algebraic.detach? (α := α) = none) [caps : Op.Capabilities α]
    {g : Graph} {payload : Payload α}
    (hcustom : ∀ j name shapes output (refs : Array Ref),
      g.nodes[j]? = some (.op ⟨_, _, .custom name shapes output⟩ refs) → payload.custom? j = none)
    (inputs : Array (Value (Except String) α)) :
    (∀ V, run g.nodes payload #[] inputs caps = .ok (.ok V) →
      ∃ W, g.run payload (inputs.toList.map Value.erase) = .ok W ∧
        V.map (·.map (·.map Value.erase)) = W.map (·.map some)) ∧
    (∀ W, g.run payload (inputs.toList.map Value.erase) = .ok W →
      ∃ V, run g.nodes payload #[] inputs caps = .ok (.ok V) ∧
        V.map (·.map (·.map Value.erase)) = W.map (·.map some)) := by
  have hrun := run_bind g.nodes payload inputs caps #[]
  simp only [Array.size_empty, List.drop_zero] at hrun
  obtain ⟨h₁, h₂⟩ := runFrom_rel Rel (step₁ := fun e j n => node payload e j inputs caps n >>= id)
    (step₂ := Node.eval payload (inputs.toList.map Value.erase)) g.nodes.toList #[] #[] .nil
    (fun j n hn f₁ f₂ hf hr => by
      have hsize : f₂.size = f₁.size := by simpa using hr.length_eq.symm
      rw [hsize]
      exact node_rel hdetach hr f₁.size inputs n fun name shapes output refs h => by
        apply hcustom f₁.size name shapes output refs
        rw [← Array.getElem?_toList, hf, Array.size_empty, Nat.zero_add, hn, h])
  refine ⟨fun V hV => ?_, fun W hW => ?_⟩
  · rw [← bind_id_eq_ok, hrun] at hV
    obtain ⟨W, hW, hr⟩ := h₁ V hV
    exact ⟨W, hW, rel_iff.1 hr⟩
  · obtain ⟨V, hV, hr⟩ := h₂ W hW
    refine ⟨V, ?_, rel_iff.1 hr⟩
    rw [← bind_id_eq_ok, hrun]
    exact hV

end Pure

end TorchLean.IR.Replay
