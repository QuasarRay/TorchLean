/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Monotonicity
public import TorchLean.Verify.Certificate.FiniteArtifact.Nodes

/-!
# The graph of a dense/ReLU chain

`Certificate.graph` is the graph of registered operators (`IR.Graph`) of the layers of a
certificate from vectors of length `n` to vectors of length `m`: graph input `0` at node `0`, then
per dense layer its weight and its bias as constants and `Op.linear` on them, and per ReLU
`Op.relu`, in the order of the layers. `Certificate.payload α` holds its constants at any scalar,
each rational entry cast to `α`.

At every scalar the graph evaluates to the layers' model under the pure interpreter
(`Certificate.eval_graph`): its run (`Certificate.run_graph`) holds at the output the value of
`nn.Sequential.forwardState` at the certificate's parameters. So a bound that the passes on graphs
(`TorchLean.CROWN.Op`) prove for this graph is a bound on the model itself, the source theorem of
this family of graphs.
-/

@[expose] public section

namespace TorchLean.Monotonicity

open Tensor

/-- The number of nodes the layers add to a graph: none for the identity, three for a dense layer
(its weight, its bias and `Op.linear`) and one for a ReLU. -/
def Certificate.nodeCount {s t : Shape} : Certificate s t → Nat
  | .id _ => 0
  | .linear _ => 3
  | .relu _ => 1
  | .comp first rest => first.nodeCount + rest.nodeCount

/-- The reference of the layers' output when their nodes start at node `k` and they read their
input at `x`. -/
def Certificate.output {s t : Shape} : Certificate s t → Nat → IR.Ref → IR.Ref
  | .id _, _, x => x
  | .linear _, k, _ => ⟨k + 2, 0⟩
  | .relu _, k, _ => ⟨k, 0⟩
  | .comp first rest, k, x => rest.output (k + first.nodeCount) (first.output k x)

/-- The nodes of the layers starting at node `k`, reading their input at `x`: per dense layer its
weight and its bias as constants and `Op.linear` on them, per ReLU `Op.relu`. -/
def Certificate.nodes {s t : Shape} : Certificate s t → Nat → IR.Ref → List IR.Node
  | .id _, _, _ => []
  | .linear (n := n) (m := m) _, k, x =>
      [.const (.value [m, n]), .const (.value [m]),
        .op ⟨_, _, Op.linear (lead := []) (inDim := n) (outDim := m)⟩ #[⟨k, 0⟩, ⟨k + 1, 0⟩, x]]
  | .relu s, _, x => [.op ⟨_, _, Op.relu (s := s)⟩ #[x]]
  | .comp first rest, k, x =>
      first.nodes k x ++ rest.nodes (k + first.nodeCount) (first.output k x)

/-- Parameters of a composition split into those of its two parts (`TensorPack.split` along
`nn.Sequential.stateShapes_comp`). -/
def Certificate.splitParams {α : Type} [Storage α] {s t u : Shape} (first : Certificate s t)
    (rest : Certificate t u)
    (params : TensorPack α (nn.Sequential.stateShapes (Certificate.comp first rest).model)) :
    TensorPack α (nn.Sequential.stateShapes first.model) ×
      TensorPack α (nn.Sequential.stateShapes rest.model) :=
  Pack.split ((nn.Sequential.stateShapes_comp first.model rest.model) ▸ params)

/-- The constants of the layers whose nodes start at node `k`, read from parameters `params` at the
scalar `α`: each dense layer's weight at its first node and its bias at its second. -/
def Certificate.constOf? {α : Type} [Storage α] : {s t : Shape} → (cert : Certificate s t) →
    TensorPack α (nn.Sequential.stateShapes cert.model) → Nat → Nat → Option (ErasedValue α)
  | _, _, .id _, _, _, _ => none
  | _, _, .linear (n := n) (m := m) _, params, k, j =>
      match (params : TensorPack α [[m, n], [m]]) with
      | .cons W (.cons b .nil) =>
          if j = k then some ⟨.value [m, n], W⟩
          else if j = k + 1 then some ⟨.value [m], b⟩
          else none
  | _, _, .relu _, _, _, _ => none
  | _, _, .comp first rest, params, k, j =>
      if j < k + first.nodeCount then first.constOf? (splitParams first rest params).1 k j
      else rest.constOf? (splitParams first rest params).2 (k + first.nodeCount) j

/-- The graph of the layers: graph input `0`, a vector of length `n`, at node `0`, the layers'
nodes from node `1`, and the layers' output as the graph's one output. -/
def Certificate.graph {n m : Nat} (cert : Certificate [n] [m]) : IR.Graph :=
  ⟨(IR.Node.input 0 (.value [n]) :: cert.nodes 1 ⟨0, 0⟩).toArray, #[cert.output 1 ⟨0, 0⟩]⟩

/-- The constants of `graph` at the scalar `α`, read from parameters `params` of the layers'
model. -/
def Certificate.payloadOf {α : Type} [Storage α] {n m : Nat} (cert : Certificate [n] [m])
    (params : TensorPack α (nn.Sequential.stateShapes cert.model)) : IR.Payload α where
  const? j := cert.constOf? params 1 j

/-- The constants of `graph` at the scalar `α`: the certificate's own weights, cast from `ℚ`. -/
abbrev Certificate.payload {α : Type} [Storage α] [RatCast α] {n m : Nat}
    (cert : Certificate [n] [m]) : IR.Payload α :=
  cert.payloadOf (cert.params (α := α))

/-- The reference of the graph's output. -/
abbrev Certificate.graphOutput {n m : Nat} (cert : Certificate [n] [m]) : IR.Ref :=
  cert.output 1 ⟨0, 0⟩

/-- The layers' output is output `0` of a node: the last of their nodes, or the input `x` when
they add none. -/
theorem Certificate.output_out {s t : Shape} (cert : Certificate s t) (k : Nat) (x : IR.Ref)
    (hx : x.out = 0) : (cert.output k x).out = 0 := by
  induction cert generalizing k x with
  | id _ => exact hx
  | linear _ => rfl
  | relu _ => rfl
  | comp first rest hf hr => exact hr _ _ (hf k x hx)

/-- A pack cast along an equation of shape lists and back is the pack. -/
private theorem cast_symm_cast {α : Type} [Storage α] {a b : List Shape} (h : a = b)
    (x : TensorPack α a) : h.symm ▸ (h ▸ x : TensorPack α b) = x := by
  subst h
  rfl

/-- A pack cast back along an equation of shape lists and then along it is the pack. -/
private theorem cast_cast_symm {α : Type} [Storage α] {a b : List Shape} (h : a = b)
    (x : TensorPack α b) : h ▸ (h.symm ▸ x : TensorPack α a) = x := by
  subst h
  rfl

/-- Splitting the parameters of a composition assembled from those of its parts gives them back. -/
theorem Certificate.splitParams_append {α : Type} [Storage α] {s t u : Shape}
    (first : Certificate s t) (rest : Certificate t u)
    (p₁ : TensorPack α (nn.Sequential.stateShapes first.model))
    (p₂ : TensorPack α (nn.Sequential.stateShapes rest.model)) :
    splitParams first rest
      ((nn.Sequential.stateShapes_comp first.model rest.model).symm ▸ p₁.append p₂) = (p₁, p₂) := by
  simp only [splitParams, cast_cast_symm, Pack.split_append]

/-- The certificate's own parameters of a composition split into those of its parts. -/
theorem Certificate.splitParams_params {α : Type} [Storage α] [RatCast α] {s t u : Shape}
    (first : Certificate s t) (rest : Certificate t u) :
    splitParams first rest (Certificate.comp first rest).params =
      (first.params (α := α), rest.params) :=
  splitParams_append first rest _ _

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

omit [Op.Capabilities α] in
/-- A composition runs its second part on the first part's output, each at its share of the
parameters (`splitParams`). -/
theorem Certificate.forwardState_splitParams {s t u : Shape} (first : Certificate s t)
    (rest : Certificate t u)
    (params : TensorPack α (nn.Sequential.stateShapes (Certificate.comp first rest).model))
    (x : Tensor α s) :
    (Certificate.comp first rest).model.forwardState (m := Id) .eval params x =
      rest.model.forwardState (m := Id) .eval (splitParams first rest params).2
        (first.model.forwardState (m := Id) .eval (splitParams first rest params).1 x) := by
  have h := nn.Sequential.forwardState_comp (m := Id) first.model rest.model .eval
    (splitParams first rest params).1 (splitParams first rest params).2 x
  have hp : (nn.Sequential.stateShapes_comp first.model rest.model).symm ▸
      ((splitParams first rest params).1.append (splitParams first rest params).2) = params := by
    simp only [splitParams, Pack.append_split]
    exact cast_symm_cast _ params
  rw [hp] at h
  exact h

/-- Reading output `0` of the node just pushed returns its one output. -/
private theorem read_push_last {β : Type} (values : Array (List β)) (w : β) :
    (⟨values.size, 0⟩ : IR.Ref).read (values.push [w]) = .ok w := by
  simp [IR.Ref.read, pure, Except.pure]

/-- A reference that reads `w` before a push reads it after. -/
private theorem read_push_of_read {β : Type} {values : Array (List β)} {r : IR.Ref} {w : β}
    (h : r.read values = .ok w) (vs : List β) : r.read (values.push vs) = .ok w := by
  rw [IR.Ref.read_push (IR.Ref.read_lt h)]
  exact h

/-- Running the nodes of the layers from node `k`, after `k` values of which `x` reads `v`, on a
payload that holds the layers' constants: the run succeeds with `k + nodeCount` values, the
layers' output reads the model's value at `v`, and every earlier reference reads what it read. -/
theorem Certificate.runFrom_nodes {s t : Shape} (cert : Certificate s t)
    (params : TensorPack α (nn.Sequential.stateShapes cert.model)) (P : IR.Payload α)
    (inputs : List (ErasedValue α)) (k : Nat) (x : IR.Ref)
    (values : Array (List (ErasedValue α))) (hk : values.size = k)
    (hP : ∀ j, k ≤ j → j < k + cert.nodeCount → P.const? j = cert.constOf? params k j)
    (v : Tensor α s) (hx : x.read values = .ok ⟨.value s, v⟩) :
    ∃ values', IR.runFrom (IR.Node.eval P inputs) values (cert.nodes k x) = .ok values' ∧
      values'.size = k + cert.nodeCount ∧
      (cert.output k x).read values' =
        .ok ⟨.value t, cert.model.forwardState (m := Id) .eval params v⟩ ∧
      ∀ (r : IR.Ref) (w : ErasedValue α), r.read values = .ok w → r.read values' = .ok w := by
  induction cert generalizing k x values with
  | id _ =>
      exact ⟨values, IR.runFrom_nil _ _, hk.trans (Nat.add_zero k).symm, hx, fun _ _ h => h⟩
  | @linear n m layer =>
      subst hk
      obtain ⟨W, b, rfl⟩ : ∃ W b, params = .cons W (.cons b .nil) := by
        cases params with
        | cons W rest => cases rest with
          | cons b rest => cases rest; exact ⟨W, b, rfl⟩
      have hW := hP values.size le_rfl (by simp [nodeCount])
      have hb := hP (values.size + 1) (by omega) (by simp [nodeCount])
      simp only [constOf?, ↓reduceIte, Nat.succ_ne_self] at hW hb
      let values₂ := (values.push [⟨.value [m, n], W⟩]).push [⟨.value [m], b⟩]
      have hx₂ : x.read values₂ = .ok ⟨.value [n], v⟩ :=
        read_push_of_read (read_push_of_read hx _) _
      refine ⟨values₂.push [⟨.value [m], Tensor.contract W v _ _ [m] .matvec + b⟩], ?_, ?_, ?_,
        fun r w h => read_push_of_read (read_push_of_read (read_push_of_read h _) _) _⟩
      · simp only [nodes, IR.runFrom_cons, IR.Node.eval_const hW, Array.size_push,
          IR.Node.eval_const hb]
        simp only [bind, Except.bind]
        rw [IR.Node.eval_linear (n := n) (m := m) P inputs _ _ ⟨values.size, 0⟩
          ⟨values.size + 1, 0⟩ x W b v (read_push_of_read (read_push_last _ _) _)
          (by simpa using read_push_last (values.push _) _) hx₂]
        rfl
      · simp [values₂, nodeCount]
      · have h := read_push_last values₂ ⟨.value [m], Tensor.contract W v _ _ [m] .matvec + b⟩
        simp only [values₂, Array.size_push] at h
        exact h
  | relu s =>
      subst hk
      refine ⟨values.push [⟨.value s, Tensor.relu v⟩], ?_, by simp [nodeCount], ?_,
        fun r w h => read_push_of_read h _⟩
      · simp only [nodes, IR.runFrom_cons, IR.Node.eval_relu P inputs _ _ x v hx, bind,
          Except.bind]
        rfl
      · exact read_push_last values ⟨.value s, Tensor.relu v⟩
  | comp first rest hf hr =>
      obtain ⟨values₁, hrun₁, hsize₁, hout₁, hkeep₁⟩ := hf (splitParams first rest params).1 k x
        values hk
        (fun j hj hj' => by
          rw [hP j hj (by simp only [nodeCount] at *; omega)]
          simp only [constOf?, hj', ↓reduceIte])
        v hx
      obtain ⟨values₂, hrun₂, hsize₂, hout₂, hkeep₂⟩ := hr (splitParams first rest params).2
        (k + first.nodeCount) (first.output k x) values₁ hsize₁
        (fun j hj hj' => by
          rw [hP j (by omega) (by simp only [nodeCount] at *; omega)]
          simp only [constOf?, show ¬ j < k + first.nodeCount by omega, ↓reduceIte])
        _ hout₁
      refine ⟨values₂, ?_, ?_, ?_, fun r w h => hkeep₂ r w (hkeep₁ r w h)⟩
      · simp only [nodes, IR.runFrom_append, hrun₁, bind, Except.bind]
        exact hrun₂
      · simp only [nodeCount]
        omega
      · simp only [output]
        rw [Certificate.forwardState_splitParams]
        exact hout₂

/-- The run of `graph` on the payload `payloadOf params` and the input `x` succeeds: output `0` of
node `0` is `x`, and the graph's output is the model's value at `x` under the parameters
`params`. -/
theorem Certificate.run_graph {n m : Nat} (cert : Certificate [n] [m])
    (params : TensorPack α (nn.Sequential.stateShapes cert.model)) (x : Tensor α [n]) :
    ∃ values, cert.graph.run (cert.payloadOf params) [⟨.value [n], x⟩] = .ok values ∧
      (⟨0, 0⟩ : IR.Ref).read values = .ok ⟨.value [n], x⟩ ∧
      cert.graphOutput.read values =
        .ok ⟨.value [m], cert.model.forwardState (m := Id) .eval params x⟩ := by
  obtain ⟨values, hrun, -, hout, hkeep⟩ := cert.runFrom_nodes params (cert.payloadOf params)
    [⟨.value [n], x⟩] 1 ⟨0, 0⟩ #[[⟨.value [n], x⟩]] rfl (fun _ _ _ => rfl) x
    (by simp [IR.Ref.read, pure, Except.pure])
  refine ⟨values, ?_, hkeep _ _ (by simp [IR.Ref.read, pure, Except.pure]), hout⟩
  simp only [IR.Graph.run, graph, List.toList_toArray, IR.runFrom_cons,
    IR.Node.eval_input (inputs := [⟨.value [n], x⟩]) (index := 0) rfl, bind, Except.bind]
  exact hrun

/-- At every scalar the graph of the layers evaluates, on the payload of parameters `params`, to
the layers' model under the pure interpreter at `params`. -/
theorem Certificate.eval_graph {n m : Nat} (cert : Certificate [n] [m])
    (params : TensorPack α (nn.Sequential.stateShapes cert.model)) (x : Tensor α [n]) :
    cert.graph.eval (cert.payloadOf params) [⟨.value [n], x⟩] =
      .ok [⟨.value [m], cert.model.forwardState (m := Id) .eval params x⟩] := by
  obtain ⟨values, hrun, -, hout⟩ := cert.run_graph params x
  rw [IR.Graph.eval, hrun]
  simp only [bind, Except.bind]
  have hout' : (cert.output 1 ⟨0, 0⟩).read values =
      .ok ⟨.value [m], cert.model.forwardState (m := Id) .eval params x⟩ := hout
  simp only [graph, List.mapM_cons, List.mapM_nil, hout']
  rfl

end TorchLean.Monotonicity
