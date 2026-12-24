/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Tangent
public import TorchLean.NN.IR.Eval
public import TorchLean.Tensor.Op.Table.Movement

/-!
# Evaluating the tangent rules

The theorems here evaluate the nodes that one arm of `Tangent.rule` appends. Take a state whose
builder has as many nodes as the outputs `earlier` computed so far, and suppose the input and
tangent references read value tensors `u`, `v`, `du`, `dv`. Then running the appended nodes
(`State.appended`) from `earlier` succeeds, and the returned tangent reference reads the
forward-mode rule `jvp?` of `Op.rule?` at the same operator, as the same expression and at every
scalar:

* `add` and `sub`: `du + dv` and `du - dv`;
* `neg`: `-du`;
* `mul`: `du * v + u * dv`;
* `log`: `du / u`;
* `sin` and `cos`: `cos u * du` and `-sin u * du`;
* `reciprocal`: `(-du / u) / u`;
* `mulDivJet k`: `mulDivJet (k + 1)` on the inputs followed by their tangents
  (`Context.mulDivJetInputs`);
* `mulDivTangent` with `State.jets`, at a scalar with checked arithmetic
  (`Numeric.QuotientArithmetic.supported`): one `mulDivJet 2` node, whose value is
  `Tensor.mulDivTangentJVP` of the six inputs and their tangents;
* `straightThrough`: `du`, the encoder's tangent, with no node appended.

These are the theorems `rule_add`, ... `rule_reciprocal`, `rule_mulDivJet`, `rule_mulDivTangent` and
`rule_straightThrough`, stated where every input tangent is present. `rule_mulDivJet` and
`rule_mulDivTangent` read their one node, of `3 * 2 ^ (k + 1)` and of twelve inputs, by
`Node.eval_replicate`. They do not cover the remaining arms of the table. `div` appends up to five
nodes, `mulDiv` one `mulDivTangent` node and `mulDivTangent` without `State.jets` or checked
arithmetic up to nine nodes, and none has a theorem. Some build constants: `div`, `square`,
`tanh`, `sigmoid`, `silu`, `relu`, `select`, and `mulDiv`, `mulDivTangent` and `mulDivJet` for a
zero tangent, as a scalar of the extended payload broadcast to the operand's shape (`State.fill`),
and `linear` and `conv` their zero parameters as constants of the extended payload
(`State.constant`). Others carry erased operators (`matmul`, the movement and reduction arms,
`scale`, `cat`). At `exp`, `tanh`,
`sigmoid` and `silu` the program differs from `jvp?`, as it reads the node's rounded value
(`y * du` against `Context.expMul u du` at `exp`), and at `mulDivTangent` without the `mulDivJet 2`
node four rounded terms against one `Context.mulDivTangentJVP`. At `div` with an infinite dividend
or a zero divisor the term of the divisor's tangent is a NaN where `jvp?` can be infinite, as its
`mulDivTangent` node forms products of zero tangents with them.

`Tangent.RuleAgrees op` states, for every state and every input with or without a tangent, that the
rule of `op` keeps its state (`State.Extends`: the earlier nodes and constants stay) and that its
appended nodes evaluate to the value output of the forward-mode rule `jvp?`, a missing tangent read
as zero (`TangentAt`, `TangentsRead`). Over `ℝ` the theorems above, with the cases of a missing
tangent, prove it for `add`, `sub`, `neg`, `mul`, `log`, `sin`, `cos`, `reciprocal` and
`straightThrough` (`ruleAgrees_add`, ...). The remaining arms have no agreement theorem. The lemmas
on `step`, `output` and `fill` (`step_ok`, `foldlM_step_extends`, `foldlM_output`, `fill_read`)
describe what each step of `Graph.tangent` appends, and `Graph.tangent_jvp`
(`TorchLean.NN.IR.Typed.Tangent`) composes them over a whole tangent graph.
-/

@[expose] public section

namespace TorchLean
variable {α : Type} [Storage α]

/-- The erased values of the tensors `x` decode at as many value ports of their shape to values
whose tensors by position (`List.TProd.replicateParts`) are `x`. -/
theorem Port.Values.ofErased_replicate {s : Shape} : (n : Nat) → (x : Fin n → Tensor α s) →
    ∃ v, Port.Values.ofErased (List.replicate n (.value s))
        (List.ofFn fun i => (⟨.value s, x i⟩ : ErasedValue α)) = .ok v ∧
      List.TProd.replicateParts (β := Port.Carrier α) (.value s) n v = x
  | 0, x => ⟨(), rfl, funext fun i => i.elim0⟩
  | n + 1, x => by
      obtain ⟨v, hv, hp⟩ := ofErased_replicate n fun i => x i.succ
      refine ⟨(x 0, v), ?_, ?_⟩
      · simp [List.ofFn_succ, List.replicate_succ, Port.Values.ofErased, Port.read_self, hv, bind,
          Except.bind, pure, Except.pure]
      · funext ⟨i, hi⟩
        cases i with
        | zero => rfl
        | succ j => exact congrFun hp ⟨j, Nat.lt_of_succ_lt_succ hi⟩

namespace IR
variable [Context α] [Op.Capabilities α]

/-- An operator node with `n` value inputs of shape `s` whose references read the tensors `x`
returns the rule's output at values whose tensors by position are `x`, as `Node.eval_binary` does
at two. -/
theorem Node.eval_replicate {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id n : Nat} {s b : Shape}
    (op : Op (List.replicate n (.value s)) [.value b]) (hc : op.check = .ok ())
    (hv : op.isValueChecked = false) {rule : Op.Rule α (List.replicate n (.value s)) [.value b]}
    (hs : op.rule? = some rule) {refs : List Ref} {x : Fin n → Tensor α s}
    (hr : refs.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, x i⟩)) :
    ∃ v, List.TProd.replicateParts (β := Port.Carrier α) (.value s) n v = x ∧
      (Node.op ⟨_, _, op⟩ refs.toArray).eval payload inputs earlier id =
        .ok [⟨.value b, (rule.forward v).1⟩] := by
  obtain ⟨v, hx, hp⟩ := Port.Values.ofErased_replicate n x
  exact ⟨v, hp, evalOp_eq op hc hv hs (by simpa using hr) hx⟩

end IR

end TorchLean

namespace TorchLean.IR.Tangent
variable {α : Type} [Storage α]

/-- The nodes appended from `st` to `st'`: those of `st'` after the first
`st.builder.nodes.size`. -/
def State.appended (st st' : State α) : List Node :=
  st'.builder.nodes.toList.drop st.builder.nodes.size

variable {payload : Payload α} {inputs : List (ErasedValue α)}

variable [Context α] [Op.Capabilities α] in
/-- A run whose first node returns `[v]` continues from the outputs with `[v]` appended. -/
theorem runFrom_cons_ok {earlier e : Array (List (ErasedValue α))} {n : Node}
    {v : ErasedValue α} {rest : List Node}
    (h : n.eval payload inputs earlier earlier.size = .ok [v])
    (h' : runFrom (Node.eval payload inputs) (earlier.push [v]) rest = .ok e) :
    runFrom (Node.eval payload inputs) earlier (n :: rest) = .ok e := by
  rw [runFrom_cons, h]; exact h'

/-- Reading the first output of the node just appended. -/
theorem read_push_new {earlier : Array (List (ErasedValue α))} {v : ErasedValue α} :
    (⟨earlier.size, 0⟩ : Ref).read (earlier.push [v]) = .ok v := by
  simp [Ref.read, pure, Except.pure]

/-- A read that succeeds before an append succeeds after it. -/
theorem read_push_old {earlier : Array (List (ErasedValue α))} {r : Ref} {v : ErasedValue α}
    (h : r.read earlier = .ok v) (x : List (ErasedValue α)) : r.read (earlier.push x) = .ok v :=
  (Ref.read_push (Ref.read_lt h) x).trans h

variable [Context α] [Op.Capabilities α]

/-- Reduces a successful `rule`, simplified to the equations of the state and the tangent it
returns, to the nodes it appends, their references at `earlier.size`. -/
local macro "appended_nodes " h:ident hsize:ident : tactic => `(tactic| (
  obtain ⟨hst, ht⟩ := $h:ident
  subst hst ht
  simp only [State.appended, Array.toList_push, List.append_assoc, List.cons_append,
    List.nil_append, Node.outs, List.length_cons, List.length_nil, List.range_one, Nat.zero_add,
    List.head?_cons, Option.map_some, Option.getD_some]
  rw [List.drop_left' (Array.length_toList ..), ← $hsize:ident]))

/-- Reduces a successful `rule` to the nodes it appends, their references at `earlier.size`. -/
local macro "unfold_rule " h:ident hsize:ident : tactic => `(tactic| (
  simp [rule, State.add, State.scaleBy, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at $h:ident
  appended_nodes $h:ident $hsize:ident))

omit [Op.Capabilities α] in
/-- At `straightThrough` with the encoder's tangent `a`, `rule` appends nothing and returns `a`. -/
theorem rule_straightThrough {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape}
    {a t : Ref} {d : Option Ref}
    (h : rule st y ⟨_, _, Op.straightThrough (s := s)⟩ xs [some a, d] = .ok (st', some t)) :
    st' = st ∧ t = a := by
  simp [rule, pure, Except.pure] at h
  obtain ⟨rfl, rfl⟩ := h
  exact ⟨rfl, rfl⟩

/-- At `add` with both tangents, `rule` appends `da + db`. -/
theorem rule_add {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a b t : Ref}
    (h : rule st y ⟨_, _, Op.add (s := s)⟩ xs [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {da db : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, da⟩)
    (hb : b.read earlier = .ok ⟨.value s, db⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, da + db⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.add (s := s)) rfl rfl rfl ha hb
  have := read_push_new (earlier := earlier) (v := ⟨.value s, da + db⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `sub` with both tangents, `rule` appends `da - db`. -/
theorem rule_sub {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a b t : Ref}
    (h : rule st y ⟨_, _, Op.sub (s := s)⟩ xs [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {da db : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, da⟩)
    (hb : b.read earlier = .ok ⟨.value s, db⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, da - db⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.sub (s := s)) rfl rfl rfl ha hb
  have := read_push_new (earlier := earlier) (v := ⟨.value s, da - db⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `neg`, `rule` appends `-du`. -/
theorem rule_neg {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a t : Ref}
    (h : rule st y ⟨_, _, Op.neg (s := s)⟩ xs [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {du : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.neg (s := s)) rfl rfl rfl ha
  have := read_push_new (earlier := earlier) (v := ⟨.value s, Tensor.neg du⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `log`, `rule` appends `du / u`. -/
theorem rule_log {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.log (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, du / u⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.div (s := s) .none) rfl rfl rfl ha hx
  have := read_push_new (earlier := earlier) (v := ⟨.value s, du / u⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `sin`, `rule` appends `cos u * du`. -/
theorem rule_sin {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.sin (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.cos u * du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.cos (s := s)) rfl rfl rfl hx
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.cos u⟩]).size) (Op.mul (s := s)) rfl rfl rfl
    (read_push_new (earlier := earlier)) (read_push_old ha [⟨.value s, Tensor.cos u⟩])
  simp only [Array.size_push] at n₁
  have := read_push_new (earlier := (earlier.push [⟨.value s, Tensor.cos u⟩]))
    (v := ⟨.value s, Tensor.cos u * du⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_nil ..)), this⟩

/-- At `cos`, `rule` appends `-sin u * du`. -/
theorem rule_cos {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.cos (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg (Tensor.sin u) * du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.sin (s := s)) rfl rfl rfl hx
  have n₁ := Node.eval_unary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.sin u⟩]).size) (Op.neg (s := s)) rfl rfl rfl
    (read_push_new (earlier := earlier) (v := ⟨.value s, Tensor.sin u⟩))
  simp only [Array.size_push] at n₁
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, Tensor.sin u⟩]).push
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩]).size) (Op.mul (s := s)) rfl rfl rfl
    (read_push_new (earlier := (earlier.push [⟨.value s, Tensor.sin u⟩]))
      (v := ⟨.value s, Tensor.neg (Tensor.sin u)⟩))
    (read_push_old (read_push_old ha [⟨.value s, Tensor.sin u⟩])
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩])
  simp only [Array.size_push] at n₂
  have := read_push_new (earlier := ((earlier.push [⟨.value s, Tensor.sin u⟩]).push
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩])) (v := ⟨.value s, Tensor.neg (Tensor.sin u) * du⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_cons_ok n₂ (runFrom_nil ..))), this⟩

/-- At `reciprocal`, `rule` appends `(-du / u) / u`. -/
theorem rule_reciprocal {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.reciprocal (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg du / u / u⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.neg (s := s)) rfl rfl rfl ha
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.neg du⟩]).size) (Op.div (s := s) .none) rfl rfl rfl
    (read_push_new (earlier := earlier)) (read_push_old hx [⟨.value s, Tensor.neg du⟩])
  simp only [Array.size_push] at n₁
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, Tensor.neg du⟩]).push [⟨.value s, Tensor.neg du / u⟩]).size)
    (Op.div (s := s) .none) rfl rfl rfl
    (read_push_new (earlier := (earlier.push [⟨.value s, Tensor.neg du⟩])))
    (read_push_old (read_push_old hx [⟨.value s, Tensor.neg du⟩]) [⟨.value s, Tensor.neg du / u⟩])
  simp only [Array.size_push] at n₂
  have := read_push_new (earlier := ((earlier.push [⟨.value s, Tensor.neg du⟩]).push
      [⟨.value s, Tensor.neg du / u⟩])) (v := ⟨.value s, Tensor.neg du / u / u⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_cons_ok n₂ (runFrom_nil ..))), this⟩

/-- At `mul` with both tangents, `rule` appends `du * v + u * dv`. -/
theorem rule_mul {st st' : State α} {y : Ref} {s : Shape} {x₁ x₂ a b t : Ref}
    (h : rule st y ⟨_, _, Op.mul (s := s)⟩ [x₁, x₂] [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u v du dv : Tensor α s}
    (hx₁ : x₁.read earlier = .ok ⟨.value s, u⟩) (hx₂ : x₂.read earlier = .ok ⟨.value s, v⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) (hb : b.read earlier = .ok ⟨.value s, dv⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s,
        du * v + u * dv⟩ := by
  unfold_rule h hsize
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.mul (s := s)) rfl rfl rfl ha hx₂
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, du * v⟩]).size)
    (Op.mul (s := s)) rfl rfl rfl (read_push_old hx₁ [⟨.value s, du * v⟩])
    (read_push_old hb [⟨.value s, du * v⟩])
  have n₃ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, du * v⟩]).push [⟨.value s, u * dv⟩]).size)
    (Op.add (s := s)) rfl rfl rfl
    (read_push_old (read_push_new (earlier := earlier)) [⟨.value s, u * dv⟩])
    (read_push_new (earlier := earlier.push [⟨.value s, du * v⟩]))
  refine ⟨((earlier.push [⟨.value s, du * v⟩]).push [⟨.value s, u * dv⟩]).push
    [⟨.value s, du * v + u * dv⟩], runFrom_cons_ok n₁ (runFrom_cons_ok n₂ ?_), ?_⟩
  · simp only [Array.size_push] at n₃
    exact runFrom_cons_ok n₃ (runFrom_nil ..)
  · have := read_push_new (earlier := (earlier.push [⟨.value s, du * v⟩]).push
      [⟨.value s, u * dv⟩]) (v := ⟨.value s, du * v + u * dv⟩)
    simp only [Array.size_push] at this
    exact this

/-- At `mulDivJet k` with every tangent present, `rule` appends `mulDivJet (k + 1)` on the inputs
`x` followed by their tangents `dx`. -/
theorem rule_mulDivJet {st st' : State α} {y : Ref} {s : Shape} {k : Nat} {hk : 2 ≤ k}
    {xs ts : List Ref} {t : Ref}
    (h : rule st y ⟨_, _, Op.mulDivJet (s := s) k hk⟩ xs (ts.map some) = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {x dx : Fin (3 * 2 ^ k) → Tensor α s}
    (hx : xs.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, x i⟩))
    (hd : ts.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, dx i⟩)) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.mulDivJet (k + 1) (Context.mulDivJetInputs x dx)⟩ := by
  simp [rule, State.orZeros, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at h
  split at h
  · simp at h
  simp only [Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at h
  appended_nodes h hsize
  have hr : (xs ++ ts).mapM (·.read earlier) =
      .ok (List.ofFn fun i => ⟨.value s, Context.mulDivJetInputs x dx i⟩) := by
    rw [List.mapM_append, hx, hd, List.ofFn_congr (by rw [Nat.pow_succ]; omega :
      3 * 2 ^ (k + 1) = 3 * 2 ^ k + 3 * 2 ^ k), List.ofFn_add]
    simp only [Context.mulDivJetInputs, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left',
      Fin.append_right]
    rfl
  obtain ⟨v, hp, n₀⟩ := Node.eval_replicate (payload := payload) (inputs := inputs)
    (id := earlier.size) (Op.mulDivJet (s := s) (k + 1) (Nat.le_succ_of_le hk)) rfl rfl
    rfl hr
  refine ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), ?_⟩
  rw [← hp]
  exact read_push_new

/-- At `mulDivTangent` with `State.jets`, at a scalar with checked arithmetic and with every tangent
present, `rule` appends one `mulDivJet 2` node, whose value is `Tensor.mulDivTangentJVP`. -/
theorem rule_mulDivTangent {st st' : State α} {y : Ref} {s : Shape}
    {a b c da db dc ta tb tc tda tdb tdc t : Ref} (hj : st.jets = true)
    (hq : Numeric.QuotientArithmetic.supported (α := α) = true)
    (h : rule st y ⟨_, _, Op.mulDivTangent (s := s)⟩ [a, b, c, da, db, dc]
      [some ta, some tb, some tc, some tda, some tdb, some tdc] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆ : Tensor α s}
    (h₁ : a.read earlier = .ok ⟨.value s, u₁⟩) (h₂ : b.read earlier = .ok ⟨.value s, u₂⟩)
    (h₃ : c.read earlier = .ok ⟨.value s, u₃⟩) (h₄ : da.read earlier = .ok ⟨.value s, u₄⟩)
    (h₅ : db.read earlier = .ok ⟨.value s, u₅⟩) (h₆ : dc.read earlier = .ok ⟨.value s, u₆⟩)
    (h₇ : ta.read earlier = .ok ⟨.value s, du₁⟩) (h₈ : tb.read earlier = .ok ⟨.value s, du₂⟩)
    (h₉ : tc.read earlier = .ok ⟨.value s, du₃⟩) (h₁₀ : tda.read earlier = .ok ⟨.value s, du₄⟩)
    (h₁₁ : tdb.read earlier = .ok ⟨.value s, du₅⟩)
    (h₁₂ : tdc.read earlier = .ok ⟨.value s, du₆⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s,
        Tensor.mulDivTangentJVP u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆⟩ := by
  simp [rule, hj, hq, State.orZeros, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at h
  appended_nodes h hsize
  obtain ⟨v, hp, n₀⟩ := Node.eval_replicate (payload := payload) (inputs := inputs)
    (earlier := earlier) (id := earlier.size) (Op.mulDivJet (s := s) 2 (by decide)) rfl rfl rfl
    (refs := [a, b, c, da, db, dc, ta, tb, tc, tda, tdb, tdc])
    (x := ![u₁, u₂, u₃, u₄, u₅, u₆, du₁, du₂, du₃, du₄, du₅, du₆])
    (by simp [h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, bind, Except.bind, pure,
      Except.pure])
  have hjet : Tensor.mulDivJet 2 ![u₁, u₂, u₃, u₄, u₅, u₆, du₁, du₂, du₃, du₄, du₅, du₆] =
      Tensor.mulDivTangentJVP u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆ := by
    unfold Tensor.mulDivJet Tensor.mulDivTangentJVP Context.mulDivJet
    rfl
  refine ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), ?_⟩
  rw [← hjet, ← hp]
  exact read_push_new

end TorchLean.IR.Tangent

/-! ## The tangent graph, node by node

What a step of the tangent graph keeps of its state (`State.Extends`), what its tangent references
read (`TangentAt`, `TangentsRead`), and when the rule of an operator agrees with its forward-mode
rule (`RuleAgrees`), with that agreement over `ℝ` for `add`, `sub`, `neg`, `mul`, `log`, `sin`,
`cos`, `reciprocal` and `straightThrough`. -/

namespace TorchLean.Port

variable {α : Type} [Storage α]

/-- A value read at a value port is a value at that port. -/
theorem read_value {s : Shape} {v : ErasedValue α} {y : Tensor α s}
    (h : Port.read ⟨.value, s⟩ v = .ok y) : v = ⟨.value s, y⟩ := by
  rcases v with ⟨q, x⟩
  simp only [Port.read] at h
  split at h
  · rename_i hq
    cases hq
    cases h
    rfl
  · cases h

end TorchLean.Port

namespace TorchLean.IR.Tangent

variable {α : Type} [Storage α]

/-- What the state `st'` keeps of `st`: its nodes, followed by more, the payload's constants at
them and the payload's custom programs. -/
structure State.Extends (st st' : State α) : Prop where
  /-- The nodes of `st` come first. -/
  nodes : ∃ more, st'.builder.nodes = st.builder.nodes ++ more
  /-- The constants at the nodes of `st` stay. -/
  payload : ∀ i, i < st.builder.nodes.size → st'.payload.const? i = st.payload.const? i
  /-- The custom programs stay. -/
  custom : st'.payload.custom? = st.payload.custom?

namespace State.Extends

/-- A state keeps itself. -/
theorem refl (st : State α) : st.Extends st := ⟨⟨#[], by simp⟩, fun _ _ => rfl, rfl⟩

/-- What a state keeps of what it keeps, it keeps. -/
theorem trans {st₁ st₂ st₃ : State α} (h₁ : st₁.Extends st₂) (h₂ : st₂.Extends st₃) :
    st₁.Extends st₃ := by
  obtain ⟨⟨m₁, e₁⟩, p₁, c₁⟩ := h₁
  obtain ⟨⟨m₂, e₂⟩, p₂, c₂⟩ := h₂
  refine ⟨⟨m₁ ++ m₂, by rw [e₂, e₁, Array.append_assoc]⟩, fun i hi => ?_, c₂.trans c₁⟩
  rw [p₂ i (by rw [e₁, Array.size_append]; omega), p₁ i hi]

/-- A state has at least the nodes of one it keeps. -/
theorem size_le {st st' : State α} (h : st.Extends st') :
    st.builder.nodes.size ≤ st'.builder.nodes.size := by
  obtain ⟨⟨m, e⟩, -, -⟩ := h
  rw [e, Array.size_append]
  omega

/-- A state that keeps `st` has the nodes of `st` at their positions. -/
theorem getElem? {st st' : State α} (h : st.Extends st') {i : Nat}
    (hi : i < st.builder.nodes.size) : st'.builder.nodes[i]? = st.builder.nodes[i]? := by
  obtain ⟨⟨m, e⟩, -, -⟩ := h
  rw [e, Array.getElem?_append_left hi]

end State.Extends

/-- The appended nodes of a state that keeps `st`, read from a later one that keeps it: the nodes
of `st₁` after those of `st` are those of `st₂` from position `st.builder.nodes.size` on, as many
as `st₁` adds. -/
theorem appended_eq {st st₁ st₂ : State α} (h₁ : st.Extends st₁) (h₂ : st₁.Extends st₂) :
    st.appended st₁ = (st₂.builder.nodes.toList.drop st.builder.nodes.size).take
      (st₁.builder.nodes.size - st.builder.nodes.size) := by
  obtain ⟨⟨m₁, e₁⟩, -, -⟩ := h₁
  obtain ⟨⟨m₂, e₂⟩, -, -⟩ := h₂
  have hl : st.builder.nodes.toList.length = st.builder.nodes.size := Array.length_toList ..
  simp only [State.appended, e₂, e₁, Array.toList_append, Array.size_append,
    Nat.add_sub_cancel_left, List.append_assoc]
  rw [List.drop_left' hl, List.drop_left' hl, List.take_left' (Array.length_toList ..)]

/-- Appending an operator keeps the state and its tangents. -/
theorem op_extends {ins outs : List Port} (st : State α) (o : Op ins outs) (refs : List Ref) :
    st.Extends (st.op o refs).1 ∧ (st.op o refs).1.tangents = st.tangents :=
  ⟨⟨⟨_, Array.push_eq_append⟩, fun _ _ => rfl, rfl⟩, rfl⟩

/-- Appending an operator to a state that keeps `st` and its tangents keeps them. -/
theorem op_extends' {st st₁ : State α} (h : st.Extends st₁ ∧ st₁.tangents = st.tangents)
    {ins outs : List Port} (o : Op ins outs) (refs : List Ref) :
    st.Extends (st₁.op o refs).1 ∧ (st₁.op o refs).1.tangents = st.tangents :=
  ⟨h.1.trans (op_extends st₁ o refs).1, (op_extends st₁ o refs).2.trans h.2⟩

/-- A state appends no nodes to itself. -/
theorem appended_self (st : State α) : st.appended st = [] := by
  simp [State.appended]

/-- One reference read and decoded at a value port reads that value. -/
theorem reads_one {earlier : Array (List (ErasedValue α))} {x : Ref} {ws : List (ErasedValue α)}
    {s : Shape} {u : Port.Values α [.value s]} (hxs : [x].mapM (·.read earlier) = .ok ws)
    (hu : Port.Values.ofErased [.value s] ws = .ok u) : x.read earlier = .ok ⟨.value s, u.1⟩ := by
  simp only [List.mapM_cons, List.mapM_nil] at hxs
  obtain ⟨v, hv, hxs⟩ := Except.bind_eq_ok_iff.1 hxs
  simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hxs
  subst hxs
  simp only [Port.Values.ofErased] at hu
  obtain ⟨y, hy, hu⟩ := Except.bind_eq_ok_iff.1 hu
  obtain rfl := Except.ok.inj hu
  rw [hv, Port.read_value hy]

/-- Two references read and decoded at value ports of one shape read those values. -/
theorem reads_two {earlier : Array (List (ErasedValue α))} {x₁ x₂ : Ref}
    {ws : List (ErasedValue α)} {s : Shape} {u : Port.Values α [.value s, .value s]}
    (hxs : [x₁, x₂].mapM (·.read earlier) = .ok ws)
    (hu : Port.Values.ofErased [.value s, .value s] ws = .ok u) :
    x₁.read earlier = .ok ⟨.value s, u.1⟩ ∧ x₂.read earlier = .ok ⟨.value s, u.2.1⟩ := by
  simp only [List.mapM_cons, List.mapM_nil] at hxs
  obtain ⟨v₁, hv₁, hxs⟩ := Except.bind_eq_ok_iff.1 hxs
  obtain ⟨vs, hvs, hxs⟩ := Except.bind_eq_ok_iff.1 hxs
  obtain ⟨v₂, hv₂, hvs⟩ := Except.bind_eq_ok_iff.1 hvs
  simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hxs hvs
  subst hvs hxs
  simp only [Port.Values.ofErased] at hu
  obtain ⟨y₁, hy₁, hu⟩ := Except.bind_eq_ok_iff.1 hu
  obtain ⟨r, hr, hu⟩ := Except.bind_eq_ok_iff.1 hu
  obtain ⟨y₂, hy₂, hr⟩ := Except.bind_eq_ok_iff.1 hr
  obtain rfl := Except.ok.inj hr
  obtain rfl := Except.ok.inj hu
  exact ⟨by rw [hv₁, Port.read_value hy₁], by rw [hv₂, Port.read_value hy₂]⟩

/-- Zeros at a value port keep the state and its tangents. -/
theorem fill_extends (st : State α) (s : Shape) (x : α) :
    st.Extends (st.fill s x).1 ∧ (st.fill s x).1.tangents = st.tangents := by
  simp only [State.fill, State.op, Graph.Builder.constValue, Graph.Builder.op, Graph.Builder.add]
  refine ⟨⟨⟨_, by rw [Array.push_eq_append, Array.push_eq_append, Array.append_assoc]⟩,
    fun i hi => ?_, rfl⟩, trivial⟩
  simp [State.payload, show i ≠ st.builder.nodes.size by omega]

variable [Context α]

/-- The tangent `t` of the tangent graph reads, among the outputs `e`, the tensor `v` at the value
port of shape `s`, or there is none (a zero tangent) and `v` is zero. -/
def TangentAt (e : Array (List (ErasedValue α))) (s : Shape) (v : Tensor α s) : Option Ref → Prop
  | some r => r.read e = .ok ⟨.value s, v⟩
  | none => v = Tensor.full s 0

/-- The tangent reference `d` of an input at port `p` reads its tangent `v` among the outputs `e`:
at a value port as `TangentAt`, at another port, which carries no tangent, there is none. -/
def TangentRead (e : Array (List (ErasedValue α))) : (p : Port) → Option Ref → p.Tangent α → Prop
  | ⟨.value, s⟩, d, v => TangentAt e s v d
  | ⟨.frozen, _⟩, d, _ | ⟨.detached, _⟩, d, _ | ⟨.index _, _⟩, d, _ | ⟨.bool, _⟩, d, _
  | ⟨.integer _ _, _⟩, d, _ => d = none

/-- The tangent references `ds` of the inputs at the ports `ps` read their tangents `du`, one per
port (`TangentRead`). -/
def TangentsRead (e : Array (List (ErasedValue α))) :
    (ps : List Port) → List (Option Ref) → Port.Tangents α ps → Prop
  | [], [], _ => True
  | p :: ps, d :: ds, du => TangentRead e p d du.1 ∧ TangentsRead e ps ds du.2
  | _, _, _ => False

/-- A tangent that reads among the first `n` outputs reads among the first `n'`, for `n ≤ n'`. -/
theorem TangentAt.extract_mono {E : Array (List (ErasedValue α))} {n n' : Nat} {s : Shape}
    {u : Tensor α s} {t : Option Ref} (h : TangentAt (E.extract 0 n) s u t)
    (hn : n ≤ n') : TangentAt (E.extract 0 n') s u t := by
  cases t with
  | none => exact h
  | some r =>
      have hlt := Ref.read_lt h
      simp only [Array.size_extract] at hlt
      simp only [TangentAt] at h ⊢
      rw [Ref.read_extract_of_lt (by omega)] at h ⊢
      exact h

/-- A tangent that reads among the first `n` outputs reads among all of them. -/
theorem TangentAt.of_extract {E : Array (List (ErasedValue α))} {n : Nat} {s : Shape}
    {u : Tensor α s} {t : Option Ref} (h : TangentAt (E.extract 0 n) s u t) :
    TangentAt E s u t := by
  cases t with
  | none => exact h
  | some r => exact Ref.read_of_extract h

/-- A list map that succeeds where each entry is mapped to its value `g`, or fails, is the list of
those values. -/
private theorem mapM_eq_map {ε β γ : Type} {f : β → Except ε γ} {g : β → γ}
    (hf : ∀ b c, f b = .ok c → c = g b) :
    ∀ (l : List β) {cs : List γ}, l.mapM f = .ok cs → cs = l.map g
  | [], cs, h => by simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; simp [h]
  | b :: l, cs, h => by
      rw [List.mapM_cons] at h
      obtain ⟨c, hc, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨cs', hcs, h⟩ := Except.bind_eq_ok_iff.1 h
      cases h
      rw [hf b c hc, mapM_eq_map hf l hcs, List.map_cons]

/-- A successful `step` at node `j`: at a seeded node it records the seed, at an unseeded operator
node the tangent that `rule` returns on the tangents of the node's inputs (the tangent of the node
each reference names at a value port, none at another port), and at any other unseeded node
none. -/
theorem step_ok {G : Graph} {seed : Nat → Option Ref} {st st' : State α} {j : Nat}
    (h : step G seed st j = .ok st') :
    (∃ r, seed j = some r ∧ r.node < st.builder.nodes.size ∧
      st' = { st with tangents := st.tangents.push (some r) }) ∨
    (seed j = none ∧ ∃ o refs st₁ t, G.nodes[j]? = some (.op o refs) ∧
      rule st ⟨j, 0⟩ o refs.toList ((o.1.zip refs.toList).map fun pr =>
        if pr.1.kind = .value then (st.tangents[pr.2.node]?).join else none) = .ok (st₁, t) ∧
      st' = { st₁ with tangents := st₁.tangents.push t }) ∨
    (seed j = none ∧ (∀ o refs, G.nodes[j]? ≠ some (.op o refs)) ∧
      st' = { st with tangents := st.tangents.push none }) := by
  unfold step at h
  cases hs : seed j with
  | some r =>
      left
      cases hn : G.nodes[j]? with
      | none => simp [hs, hn, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
      | some n =>
          simp only [hs, hn, bind, Except.bind, pure, Except.pure] at h
          revert h
          split
          · split
            · split
              · rename_i q hq
                split
                · simp only [Except.ok.injEq]
                  intro h
                  have hlt : r.node < st.builder.nodes.size := by
                    cases hr : st.builder.nodes[r.node]? with
                    | none => simp [hr] at hq
                    | some _ => exact (Array.getElem?_eq_some_iff.1 hr).1
                  exact ⟨r, rfl, hlt, h.symm⟩
                · simp [throw, throwThe, MonadExceptOf.throw]
              · simp [throw, throwThe, MonadExceptOf.throw]
            · simp [throw, throwThe, MonadExceptOf.throw]
          · simp [throw, throwThe, MonadExceptOf.throw]
  | none =>
      right
      cases hn : G.nodes[j]? with
      | none =>
          right
          simp only [hs, hn, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          exact ⟨rfl, (fun _ _ hc => by cases hc), h.symm⟩
      | some n =>
          cases n with
          | op o refs =>
              left
              simp only [hs, hn, bind, Except.bind] at h
              revert h
              split
              · simp
              · rename_i dxs hd
                split
                · simp
                · rename_i p hp
                  rcases p with ⟨st₁, t⟩
                  simp only [pure, Except.pure, Except.ok.injEq]
                  intro h
                  refine ⟨by trivial, o, refs, st₁, t, rfl, ?_, h.symm⟩
                  rw [← mapM_eq_map (fun pr c hc => ?_) _ hd]
                  · exact hp
                  · revert hc
                    generalize (if pr.1.kind = Port.Kind.value then (st.tangents[pr.2.node]?).join
                      else none) = d
                    intro hc
                    simp only [throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at hc
                    split_ifs at hc
                    exact (Except.ok.inj hc).symm
          | input k p =>
              right
              simp only [hs, hn, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
              exact ⟨rfl, (fun _ _ hc => by cases hc), h.symm⟩
          | const p =>
              right
              simp only [hs, hn, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
              exact ⟨rfl, (fun _ _ hc => by cases hc), h.symm⟩


/-- A step keeps the state and adds one tangent, where the rule of every operator node keeps its
state and tangents: `RuleAgrees` of the node's operator, or any such fact. -/
theorem step_extends {G : Graph} {seed : Nat → Option Ref} {st st' : State α} {j : Nat}
    (hrules : ∀ o refs, G.nodes[j]? = some (.op o refs) → ∀ (st₀ st₁ : State α) y xs dxs t,
      rule st₀ y o xs dxs = .ok (st₁, t) → st₀.Extends st₁ ∧ st₁.tangents = st₀.tangents)
    (h : step G seed st j = .ok st') : st.Extends st' ∧ ∃ t, st'.tangents = st.tangents.push t := by
  rcases step_ok h with ⟨r, -, -, rfl⟩ | ⟨-, o, refs, st₁, t, hn, hr, rfl⟩ | ⟨-, -, rfl⟩
  · exact ⟨⟨⟨#[], by simp⟩, fun _ _ => rfl, rfl⟩, _, rfl⟩
  · obtain ⟨he, ht⟩ := hrules o refs hn _ _ _ _ _ _ hr
    exact ⟨⟨he.1, he.2, he.3⟩, t, by rw [← ht]⟩
  · exact ⟨⟨⟨#[], by simp⟩, fun _ _ => rfl, rfl⟩, _, rfl⟩

/-- The steps at the nodes `k, ..., k + n - 1` keep the state and add one tangent each, where the
rule of every operator node keeps its state and tangents. -/
theorem foldlM_step_extends {G : Graph} {seed : Nat → Option Ref}
    (hrules : ∀ (j : Nat) o refs, G.nodes[j]? = some (.op o refs) →
      ∀ (st₀ st₁ : State α) y xs dxs t,
        rule st₀ y o xs dxs = .ok (st₁, t) → st₀.Extends st₁ ∧ st₁.tangents = st₀.tangents) :
    ∀ (n k : Nat) (st st' : State α), (List.range' k n).foldlM (step G seed) st = .ok st' →
      st.Extends st' ∧ st'.tangents.size = st.tangents.size + n ∧
        ∀ i, i < st.tangents.size → st'.tangents[i]? = st.tangents[i]?
  | 0, k, st, st', h => by
      simp only [List.range'_zero, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h
      exact ⟨State.Extends.refl _, by simp, fun _ _ => rfl⟩
  | n + 1, k, st, st', h => by
      rw [List.range'_succ, List.foldlM_cons] at h
      obtain ⟨st₁, h₁, h₂⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨he₁, t, ht₁⟩ := step_extends (hrules k) h₁
      obtain ⟨he₂, hs₂, hg₂⟩ := foldlM_step_extends hrules n (k + 1) st₁ st' h₂
      refine ⟨he₁.trans he₂, by rw [hs₂, ht₁, Array.size_push]; omega, fun i hi => ?_⟩
      rw [hg₂ i (by rw [ht₁, Array.size_push]; omega), ht₁, Array.getElem?_push_lt hi,
        Array.getElem?_eq_getElem hi]

/-- A tangent or zeros at a value port keep the state and its tangents. -/
theorem orZero_extends (st : State α) (s : Shape) (d : Option Ref) :
    st.Extends (st.orZero s d).1 ∧ (st.orZero s d).1.tangents = st.tangents := by
  cases d with
  | some r => exact ⟨State.Extends.refl st, rfl⟩
  | none => exact fill_extends st s 0

/-- A successful `output` at the graph output `r`: `r` is the first output of its node, at a value
port `q`, and the tangent that `orZero` returns at `q` is added. -/
theorem output_ok {G : Graph} {st st' : State α} {acc acc' : Array Ref} {r : Ref}
    (h : output G (st, acc) r = .ok (st', acc')) :
    ∃ q, (G.nodes[r.node]?).bind (·.outs[r.out]?) = some q ∧ r.out = 0 ∧ q.kind = .value ∧
      ∃ t, st.orZero q.shape (st.tangents[r.node]?).join = (st', t) ∧ acc' = acc.push t := by
  unfold output at h
  simp only at h
  split at h
  · rename_i q hq
    split_ifs at h with hc
    · revert h
      cases hres : st.orZero q.shape (st.tangents[r.node]?).join with
      | mk st₁ t =>
          simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]
          rintro ⟨rfl, rfl⟩
          exact ⟨q, hq, hc.1, hc.2, t, hres, rfl⟩
    · simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
  · simp [throw, throwThe, MonadExceptOf.throw] at h

variable [Op.Capabilities α]

/-- **The tangent rule of an operator agrees with its forward-mode rule.** For the operator `op`
with one value output of shape `s`: wherever `Tangent.rule` returns the tangent `t` of an `op`
node, the new state keeps the old one (`State.Extends`) and its tangents; and where the rule `R`
of `op` has the forward-mode rule `jvp`, wherever the appended nodes evaluate to `e` from outputs
`earlier` at which the node's inputs read the values `u`, its value reference `y` reads its value
and the inputs' tangent references read the tangents `du` (`TangentsRead`), with a payload that
holds the new constants, `t` reads the value output of `jvp u du`, or there is none and that
output is zero (`TangentAt`). -/
def RuleAgrees {ins : List Port} {s : Shape} (op : Op ins [.value s]) : Prop :=
  (∀ (st st' : State α) (y : Ref) (xs : List Ref) (dxs : List (Option Ref)) (t : Option Ref),
    rule st y ⟨ins, [.value s], op⟩ xs dxs = .ok (st', t) →
    st.Extends st' ∧ st'.tangents = st.tangents) ∧
  ∀ (R : Op.Rule α ins [.value s]) jvp, op.rule? = some R → R.jvp? = some jvp →
  ∀ (st st' : State α) (y : Ref) (xs : List Ref) (dxs : List (Option Ref)) (t : Option Ref),
    rule st y ⟨ins, [.value s], op⟩ xs dxs = .ok (st', t) →
    ∀ (payload : Payload α) (inputs : List (ErasedValue α))
      (earlier e : Array (List (ErasedValue α))) (ws : List (ErasedValue α))
      (u : Port.Values α ins) (du : Port.Tangents α ins),
      earlier.size = st.builder.nodes.size →
      (∀ i, st.builder.nodes.size ≤ i → i < st'.builder.nodes.size →
        payload.const? i = st'.payload.const? i) →
      xs.mapM (·.read earlier) = .ok ws → Port.Values.ofErased ins ws = .ok u →
      y.read earlier = .ok ⟨.value s, (R.forward u).1⟩ →
      TangentsRead earlier ins dxs du →
      runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e →
      TangentAt e s (jvp u du).1 t

/-- The zeros that `fill` appends read `Tensor.full s x` where its two nodes evaluate, from
outputs with one entry per node of the state and a payload that holds the new constant. -/
theorem fill_read {st : State α} {s : Shape} {x : α} {payload : Payload α}
    {inputs : List (ErasedValue α)} {earlier e : Array (List (ErasedValue α))}
    (hsize : earlier.size = st.builder.nodes.size)
    (hpay : payload.const? st.builder.nodes.size =
      (st.fill s x).1.payload.const? st.builder.nodes.size)
    (h : runFrom (Node.eval payload inputs) earlier (st.appended (st.fill s x).1) = .ok e) :
    (st.fill s x).2.read e = .ok ⟨.value s, Tensor.full s x⟩ := by
  simp only [State.appended, State.fill, State.op, Graph.Builder.constValue, Graph.Builder.op,
    Graph.Builder.add, Array.toList_push, List.append_assoc, List.cons_append,
    List.nil_append] at h hpay ⊢
  rw [List.drop_left' (Array.length_toList ..)] at h
  simp only [State.payload, Payload.const?_withConsts, Payload.getElem?_setConst, ↓reduceIte,
    Option.some_or] at hpay
  rw [runFrom_cons] at h
  obtain ⟨c, hc, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [Node.eval, hsize, hpay, Port.read_self, bind, Except.bind, pure, Except.pure,
    Except.ok.injEq] at hc
  subst hc
  rw [runFrom_cons] at h
  obtain ⟨b, hb, h⟩ := Except.bind_eq_ok_iff.1 h
  simp only [runFrom_nil, pure, Except.pure, Except.ok.injEq] at h
  subst h
  simp only [Node.eval, Array.size_push, hsize] at hb
  rw [evalOp.eq_2 _ _ _ _ _ _ _ (not_custom_of_isRuleAdmissible rfl)] at hb
  obtain ⟨values, xs, R, -, hin, hx, hR, -, rfl⟩ := Op.invoke_eq_ok hb
  rw [Op.rule?_broadcast] at hR
  obtain rfl := Option.some.inj hR
  simp only [List.mapM_cons, List.mapM_nil, Ref.read, ← hsize, Array.getElem?_push_size,
    Option.bind_some, List.getElem?_cons_zero, bind, Except.bind, pure, Except.pure,
    Except.ok.injEq] at hin
  subst hin
  simp only [Port.Values.ofErased, Port.read_self, bind, Except.bind, pure, Except.pure] at hx
  obtain rfl := Except.ok.inj hx
  simp only [Ref.read, Array.size_push, ← hsize, Port.Values.toErased, pure, Except.pure]
  simp only [Node.outs, List.length_singleton, List.range_one, List.map_singleton,
    List.headD_cons, hsize]
  rw [← hsize, show earlier.size + 1 =
    (earlier.push [⟨Port.value Shape.scalar, Tensor.full Shape.scalar x⟩]).size by simp,
    Array.getElem?_push_size]
  simp only [bind, Option.bind_some, List.getElem?_cons_zero, Except.ok.injEq]
  congr 2
  exact Tensor.ext fun c => by simp [Tensor.broadcast_apply, Tensor.full_apply]

/-- The one operator node that `State.op` appends reads, where it evaluates to `[v]` from outputs
with one entry per node of the state, the value `v`. -/
theorem op_read {st : State α} {ins : List Port} {p : Port} {o : Op ins [p]} {refs : List Ref}
    {payload : Payload α} {inputs : List (ErasedValue α)} {earlier e : Array (List (ErasedValue α))}
    {v : ErasedValue α} (hsize : earlier.size = st.builder.nodes.size)
    (hv : (Node.op ⟨ins, [p], o⟩ refs.toArray).eval payload inputs earlier earlier.size = .ok [v])
    (he : runFrom (Node.eval payload inputs) earlier (st.appended (st.op o refs).1) = .ok e) :
    (st.op o refs).2.read e = .ok v := by
  simp only [State.appended, State.op, Graph.Builder.op, Graph.Builder.add,
    Array.toList_push] at he ⊢
  rw [List.drop_left' (Array.length_toList ..), runFrom_cons, hv] at he
  simp only [bind, Except.bind, runFrom_nil, pure, Except.pure, Except.ok.injEq] at he
  subst he
  simp [Node.outs, Ref.read, ← hsize, pure, Except.pure]

/-- **The tangents of the graph outputs.** Where `output` appends the outputs `rs` of `G` from
`(st, acc)` to `(stO, outs)`, a state that `stF` keeps, and `E` is the run of the nodes of `stF`
with its payload: the state and its tangents are kept, one reference is added per output, and at
every output `r` that is a value of shape `s` whose node's tangent reads `u` among `E` (or is zero
and `u` zero, `TangentAt`), the added reference reads `u`. -/
theorem foldlM_output {G : Graph} {stF : State α} {inputs : List (ErasedValue α)}
    {E : Array (List (ErasedValue α))}
    (hE : runFrom (Node.eval stF.payload inputs) #[] stF.builder.nodes.toList = .ok E) :
    ∀ (rs : List Ref) (st stO : State α) (acc outs : Array Ref),
      rs.foldlM (output G) (st, acc) = .ok (stO, outs) → stO.Extends stF →
      st.Extends stO ∧ stO.tangents = st.tangents ∧ outs.size = acc.size + rs.length ∧
      (∀ i, i < acc.size → outs[i]? = acc[i]?) ∧
      ∀ (i : Nat) (r : Ref) (s : Shape) (u : Tensor α s), rs[i]? = some r →
        (G.nodes[r.node]?).bind (·.outs[r.out]?) = some (.value s) →
        TangentAt E s u (st.tangents[r.node]?).join →
        ∃ o, outs[acc.size + i]? = some o ∧ o.read E = .ok ⟨.value s, u⟩
  | [], st, stO, acc, outs, h, _ => by
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨State.Extends.refl _, rfl, by simp, fun _ _ => rfl, fun i r s u h => by simp at h⟩
  | r :: rs, st, stO, acc, outs, h, hF => by
      rw [List.foldlM_cons] at h
      obtain ⟨⟨st₁, acc₁⟩, h₁, h₂⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨q, hq, -, -, t, ht, rfl⟩ := output_ok h₁
      obtain ⟨he₁, htan₁⟩ : st.Extends st₁ ∧ st₁.tangents = st.tangents := by
        have := orZero_extends st q.shape (st.tangents[r.node]?).join
        rw [ht] at this
        exact this
      obtain ⟨he₂, htan₂, hsz₂, hpre₂, hread₂⟩ := foldlM_output hE rs st₁ stO _ outs h₂ hF
      refine ⟨he₁.trans he₂, by rw [htan₂, htan₁], by rw [hsz₂]; simp; omega,
        fun i hi => by
          rw [hpre₂ i (by simp; omega), Array.getElem?_push_lt hi, Array.getElem?_eq_getElem hi],
        ?_⟩
      intro i r' s u hr' hq' hu
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hr'
          subst hr'
          rw [hq, Option.some.injEq] at hq'
          subst hq'
          refine ⟨t, by rw [Nat.add_zero, hpre₂ _ (by simp), Array.getElem?_push_size], ?_⟩
          cases hd : (st.tangents[r.node]?).join with
          | some tr =>
              rw [hd] at ht hu
              simp only [State.orZero, Prod.mk.injEq] at ht
              obtain ⟨-, rfl⟩ := ht
              exact hu
          | none =>
              rw [hd] at ht hu
              simp only [TangentAt] at hu
              subst hu
              simp only [State.orZero] at ht
              have hfill := fill_extends st s 0
              rw [ht] at hfill
              simp only at hfill
              have h₁F := he₂.trans hF
              have hrun := runFrom_extract hE (n := st.builder.nodes.size)
                (m := st₁.builder.nodes.size - st.builder.nodes.size)
                (by have := h₁F.size_le; have := hfill.1.size_le; simp; omega)
              rw [← appended_eq hfill.1 h₁F, Nat.add_sub_cancel' hfill.1.size_le] at hrun
              have hsz : (E.extract 0 st.builder.nodes.size).size = st.builder.nodes.size := by
                have := (runFrom_prefix _ #[] E hE).1
                have := (hfill.1.trans h₁F).size_le
                simp only [Array.size_empty, Nat.zero_add, Array.length_toList] at *
                simp; omega
              have hst₁ : st₁ = (st.fill s 0).1 := by rw [ht]
              have hsize₁ : st.builder.nodes.size < st₁.builder.nodes.size := by
                rw [hst₁]
                simp [State.fill, State.op, Graph.Builder.constValue, Graph.Builder.op,
                  Graph.Builder.add]
              have hpay : stF.payload.const? st.builder.nodes.size =
                  (st.fill s 0).1.payload.const? st.builder.nodes.size := by
                rw [← hst₁]
                exact h₁F.payload _ hsize₁
              have := fill_read hsz hpay (by rw [ht]; exact hrun)
              rw [ht] at this
              exact Ref.read_of_extract this
      | succ j =>
          simp only [List.getElem?_cons_succ] at hr'
          obtain ⟨o, ho, hro⟩ := hread₂ j r' s u hr' hq' (by rw [htan₁]; exact hu)
          refine ⟨o, ?_, hro⟩
          rw [← ho, Array.size_push]
          congr 1
          omega

end TorchLean.IR.Tangent

namespace TorchLean.IR.Tangent

section Reals

/-- Over `ℝ`, the tangent rule of `add` agrees with its forward-mode rule. -/
theorem ruleAgrees_add {s : Shape} : RuleAgrees (α := ℝ) (Op.add (s := s)) := by
  constructor
  · intro st st' y xs dxs t h
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      (try rcases d₁ with _ | a) <;> (try rcases d₂ with _ | b) <;>
      simp [rule, State.add, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
      (try split_ifs at h) <;>
      (obtain ⟨rfl, rfl⟩ := h
       first | exact ⟨State.Extends.refl _, rfl⟩ | exact op_extends _ _ _)
  · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
      hdu he
    obtain rfl := Option.some.inj hR
    obtain rfl := Option.some.inj hjvp
    rcases du with ⟨du₁, du₂, ⟨⟩⟩
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      simp only [TangentsRead, TangentRead, and_false] at hdu
    rcases d₁ with _ | a <;> rcases d₂ with _ | b <;> obtain ⟨hd₁, hd₂, -⟩ := hdu
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁ hd₂
      exact Tensor.ext fun c => by simp
    · simp [rule, State.add, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [appended_self, runFrom_nil] at he
      obtain rfl := Except.ok.inj he
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁
      rw [hd₂]
      congr
      exact Tensor.ext fun c => by simp
    · simp [rule, State.add, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [appended_self, runFrom_nil] at he
      obtain rfl := Except.ok.inj he
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₂
      rw [hd₁]
      congr
      exact Tensor.ext fun c => by simp
    · obtain ⟨r, rfl⟩ : ∃ r, t = some r := by
        simp [rule, State.add, pure, Except.pure] at h
        exact ⟨_, h.2.symm⟩
      obtain ⟨e', he', ht'⟩ := rule_add (payload := payload) (inputs := inputs) h hsize hd₁ hd₂
      rw [he] at he'
      obtain rfl := Except.ok.inj he'
      exact ht'


/-- Over `ℝ`, the tangent rule of `sub` agrees with its forward-mode rule. -/
theorem ruleAgrees_sub {s : Shape} : RuleAgrees (α := ℝ) (Op.sub (s := s)) := by
  constructor
  · intro st st' y xs dxs t h
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      (try rcases d₁ with _ | a) <;> (try rcases d₂ with _ | b) <;>
      simp [rule, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
      (try split_ifs at h) <;>
      (obtain ⟨rfl, rfl⟩ := h
       repeat (first | exact ⟨State.Extends.refl _, rfl⟩ | refine op_extends' ?_ _ _))
  · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
      hdu he
    obtain rfl := Option.some.inj hR
    obtain rfl := Option.some.inj hjvp
    rcases du with ⟨du₁, du₂, ⟨⟩⟩
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      simp only [TangentsRead, TangentRead, and_false] at hdu
    rcases d₁ with _ | a <;> rcases d₂ with _ | b <;> obtain ⟨hd₁, hd₂, -⟩ := hdu
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁ hd₂
      exact Tensor.ext fun c => by simp
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁
      rw [op_read hsize (Node.eval_unary (Op.neg (s := s)) rfl rfl rfl hd₂) he]
      congr 2
      exact Tensor.ext fun c => by simp [Tensor.neg]
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [appended_self, runFrom_nil] at he
      obtain rfl := Except.ok.inj he
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₂
      rw [hd₁]
      congr
      exact Tensor.ext fun c => by simp
    · obtain ⟨r, rfl⟩ : ∃ r, t = some r := by
        simp [rule, pure, Except.pure] at h
        exact ⟨_, h.2.symm⟩
      obtain ⟨e', he', ht'⟩ := rule_sub (payload := payload) (inputs := inputs) h hsize hd₁ hd₂
      rw [he] at he'
      obtain rfl := Except.ok.inj he'
      exact ht'

/-- Over `ℝ`, the tangent rule of `neg` agrees with its forward-mode rule. -/
theorem ruleAgrees_neg {s : Shape} : RuleAgrees (α := ℝ) (Op.neg (s := s)) := by
  constructor
  · intro st st' y xs dxs t h
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, ds⟩⟩ <;> (try rcases d₁ with _ | a) <;>
      simp [rule, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
      (try split_ifs at h) <;> (try simp only [Except.ok.injEq, Prod.mk.injEq] at h) <;>
      (obtain ⟨rfl, rfl⟩ := h
       repeat (first | exact ⟨State.Extends.refl _, rfl⟩ | refine op_extends' ?_ _ _))
  · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
      hdu he
    obtain rfl := Option.some.inj hR
    obtain rfl := Option.some.inj hjvp
    rcases du with ⟨du₁, ⟨⟩⟩
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, ds⟩⟩ <;>
      simp only [TangentsRead, TangentRead, and_false] at hdu
    obtain ⟨hd₁, -⟩ := hdu
    rcases d₁ with _ | a
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ ⊢
      subst hd₁
      exact Tensor.ext fun c => by simp [Tensor.neg]
    · obtain ⟨r, rfl⟩ : ∃ r, t = some r := by
        simp [rule, pure, Except.pure] at h
        exact ⟨_, h.2.symm⟩
      obtain ⟨e', he', ht'⟩ := rule_neg (payload := payload) (inputs := inputs) h hsize hd₁
      rw [he] at he'
      obtain rfl := Except.ok.inj he'
      exact ht'

/-- Over `ℝ`, the tangent rule of `straightThrough` agrees with its forward-mode rule: both pass the
encoder's tangent on. -/
theorem ruleAgrees_straightThrough {s : Shape} :
    RuleAgrees (α := ℝ) (Op.straightThrough (s := s)) := by
  constructor
  · intro st st' y xs dxs t h
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      simp [rule, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
      (try split_ifs at h) <;> (try simp only [Except.ok.injEq, Prod.mk.injEq] at h) <;>
      (obtain ⟨rfl, rfl⟩ := h
       exact ⟨State.Extends.refl _, rfl⟩)
  · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
      hdu he
    obtain rfl := Option.some.inj hR
    obtain rfl := Option.some.inj hjvp
    rcases du with ⟨du₁, du₂, ⟨⟩⟩
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      simp only [TangentsRead, TangentRead, and_false] at hdu
    obtain ⟨hd₁, rfl, -⟩ := hdu
    rcases d₁ with _ | a
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      exact hd₁
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [appended_self, runFrom_nil] at he
      obtain rfl := Except.ok.inj he
      exact hd₁

/-- Over `ℝ`, the tangent rule of `mul` agrees with its forward-mode rule. -/
theorem ruleAgrees_mul {s : Shape} : RuleAgrees (α := ℝ) (Op.mul (s := s)) := by
  constructor
  · intro st st' y xs dxs t h
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      (try rcases d₁ with _ | a) <;> (try rcases d₂ with _ | b) <;>
      rcases xs with _ | ⟨x₁, _ | ⟨x₂, _ | ⟨x₃, xs⟩⟩⟩ <;>
      simp [rule, State.add, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
      (try split_ifs at h) <;>
      (obtain ⟨rfl, rfl⟩ := h
       repeat (first | exact ⟨State.Extends.refl _, rfl⟩ | refine op_extends' ?_ _ _))
  · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
      hdu he
    obtain rfl := Option.some.inj hR
    obtain rfl := Option.some.inj hjvp
    rcases du with ⟨du₁, du₂, ⟨⟩⟩
    rcases dxs with _ | ⟨d₁, _ | ⟨d₂, _ | ⟨d₃, ds⟩⟩⟩ <;>
      simp only [TangentsRead, TangentRead, and_false] at hdu
    rcases d₁ with _ | a <;> rcases d₂ with _ | b <;> obtain ⟨hd₁, hd₂, -⟩ := hdu
    · simp [rule, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁ hd₂
      exact Tensor.ext fun c => by simp
    all_goals rcases xs with _ | ⟨x₁, _ | ⟨x₂, _ | ⟨x₃, xs⟩⟩⟩
    all_goals try (simp [rule, throw, throwThe, MonadExceptOf.throw] at h; done)
    all_goals obtain ⟨hx₁, hx₂⟩ := reads_two hxs hu
    · simp [rule, State.add, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₁
      rw [op_read hsize (Node.eval_binary (Op.mul (s := s)) rfl rfl rfl hx₁ hd₂) he]
      congr 2
      exact Tensor.ext fun c => by simp
    · simp [rule, State.add, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [TangentAt] at hd₁ hd₂ ⊢
      subst hd₂
      rw [op_read hsize (Node.eval_binary (Op.mul (s := s)) rfl rfl rfl hd₁ hx₂) he]
      congr 2
      exact Tensor.ext fun c => by simp
    · obtain ⟨r, rfl⟩ : ∃ r, t = some r := by
        simp [rule, State.add, pure, Except.pure] at h
        exact ⟨_, h.2.symm⟩
      obtain ⟨e', he', ht'⟩ := rule_mul (payload := payload) (inputs := inputs) h hsize hx₁ hx₂
        hd₁ hd₂
      rw [he] at he'
      obtain rfl := Except.ok.inj he'
      exact ht'

/-- Over `ℝ`, the tangent rules of `sin`, `cos`, `log` and `reciprocal` agree with their
forward-mode rules. Where the tangent is present, the rule theorem of the operator evaluates the
appended nodes; where it is absent the rule appends nothing, and the forward-mode rule of a zero
tangent is zero. -/
private theorem ruleAgrees_unary {s : Shape} {op : Op [.value s] [.value s]}
    (hop : op = .sin ∨ op = .cos ∨ op = .log ∨ op = .reciprocal) : RuleAgrees (α := ℝ) op := by
  rcases hop with rfl | rfl | rfl | rfl
  all_goals
    constructor
    · intro st st' y xs dxs t h
      rcases dxs with _ | ⟨d₁, _ | ⟨d₂, ds⟩⟩ <;> (try rcases d₁ with _ | a) <;>
        rcases xs with _ | ⟨x₁, _ | ⟨x₂, xs⟩⟩ <;>
        simp [rule, State.scaleBy, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
        (try split_ifs at h) <;> (try simp only [Except.ok.injEq, Prod.mk.injEq] at h) <;>
        (obtain ⟨h₁, h₂⟩ := h
         subst h₁ h₂
         repeat (first | exact ⟨State.Extends.refl _, rfl⟩ | refine op_extends' ?_ _ _))
    · intro R jvp hR hjvp st st' y xs dxs t h payload inputs earlier e ws u du hsize hpay hxs hu hy
        hdu he
      have hR' := Option.some.inj hR
      subst hR'
      have hjvp' := Option.some.inj hjvp
      subst hjvp'
      rcases du with ⟨du₁, ⟨⟩⟩
      rcases dxs with _ | ⟨d₁, _ | ⟨d₂, ds⟩⟩ <;>
        simp only [TangentsRead, TangentRead, and_false] at hdu
      obtain ⟨hd₁, -⟩ := hdu
      rcases d₁ with _ | a
      · simp [rule, pure, Except.pure] at h
        obtain ⟨h₁, h₂⟩ := h
        subst h₁ h₂
        simp only [TangentAt] at hd₁ ⊢
        subst hd₁
        exact Tensor.ext fun c => by simp [Tensor.neg]
      · rcases xs with _ | ⟨x₁, _ | ⟨x₂, xs⟩⟩
        · simp [rule, throw, throwThe, MonadExceptOf.throw] at h
        · obtain ⟨r, hr⟩ : ∃ r, t = some r := by
            simp [rule, State.scaleBy, pure, Except.pure] at h
            exact ⟨_, h.2.symm⟩
          subst hr
          have hx := reads_one hxs hu
          first
            | obtain ⟨e', he', ht'⟩ :=
                rule_sin (payload := payload) (inputs := inputs) h hsize hx hd₁
            | obtain ⟨e', he', ht'⟩ :=
                rule_cos (payload := payload) (inputs := inputs) h hsize hx hd₁
            | obtain ⟨e', he', ht'⟩ :=
                rule_log (payload := payload) (inputs := inputs) h hsize hx hd₁
            | obtain ⟨e', he', ht'⟩ :=
                rule_reciprocal (payload := payload) (inputs := inputs) h hsize hx hd₁
          obtain rfl := Except.ok.inj (he.symm.trans he')
          exact ht'
        · simp [rule, throw, throwThe, MonadExceptOf.throw] at h

/-- Over `ℝ`, the tangent rule of `sin` agrees with its forward-mode rule. -/
theorem ruleAgrees_sin {s : Shape} : RuleAgrees (α := ℝ) (Op.sin (s := s)) :=
  ruleAgrees_unary (.inl rfl)

/-- Over `ℝ`, the tangent rule of `cos` agrees with its forward-mode rule. -/
theorem ruleAgrees_cos {s : Shape} : RuleAgrees (α := ℝ) (Op.cos (s := s)) :=
  ruleAgrees_unary (.inr (.inl rfl))

/-- Over `ℝ`, the tangent rule of `log` agrees with its forward-mode rule. -/
theorem ruleAgrees_log {s : Shape} : RuleAgrees (α := ℝ) (Op.log (s := s)) :=
  ruleAgrees_unary (.inr (.inr (.inl rfl)))

/-- Over `ℝ`, the tangent rule of `reciprocal` agrees with its forward-mode rule. -/
theorem ruleAgrees_reciprocal {s : Shape} : RuleAgrees (α := ℝ) (Op.reciprocal (s := s)) :=
  ruleAgrees_unary (.inr (.inr (.inr rfl)))

end Reals

end TorchLean.IR.Tangent
