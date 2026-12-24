/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Graph
public import TorchLean.Tensor.Op.Invoke
public import TorchLean.NN.Kernel.Tensor
public import TorchLean.Tensor.ShapeErasure
public import TorchLean.Tensor.TensorPack

/-!
# Evaluating graphs of registered operators

`Node.eval` computes the outputs of one node of `TorchLean.IR.Graph` from the graph inputs and the
outputs of the earlier nodes, every output kept. An input node reads its graph input at its port and
a constant node its payload constant at its port (`Port.read`, so a value is accepted where a frozen
or detached port is expected). A custom node runs its checked program from the payload on its value
inputs (`runCustom`), and any other operator is invoked on the values of its references
(`Op.invoke`: the attribute check `Op.check`, the input ports, the rule's value-domain check, then
the rule's forward values). `Graph.run` evaluates the nodes in order, a node's id being the number
of nodes before it, and `Graph.eval` reads the graph's outputs. `Graph.check` is the structural
check of each node's references, ports and attributes (`Node.check`) and of the graph's outputs.

`Node.eval_ports` proves that every output of a successful node is at the port the node declares,
and `Graph.run_size` and `Graph.run_ports` that a successful run has one entry per node, at the
node's ports. `Graph.run_step` reads node `j` of a successful run: it succeeds on a table that
agrees with the run below `j`, and its outputs are entry `j`. `evalOp_eq` gives the outputs of an
operator node whose attributes pass `Op.check`, whose rule exists and does not check its input
values (`Op.isValueChecked`), and whose references read values that decode at its input ports: the
rule's forward values. Per-operator equations follow from it and the operator's `Op.rule?_<op>`
lemma. `Node.eval_unary` and `Node.eval_binary` state it for one and two value inputs. The run is
`runFrom`, the in-order traversal of any graph of steps, which typed programs share:
`runFrom_append` splits a run at any step, `runFrom_cons_of_eval` steps a run past a step with one
output, and `runFrom_prefix`, `runFrom_step` and `runFrom_ports` read a successful run.
`Ref.read_map` and `Ref.read_rel` read mapped outputs and outputs related row by row.

A claim about a whole run is composed from claims about its steps. `runFrom_rel` relates two runs
of one list of steps whose steps, from outputs related row by row, succeed together with related
outputs, and `runFrom_congr` and `Graph.run_congr` two runs whose steps succeed alike position by
position. `Graph.liftConsts` reads constant nodes as graph inputs, and `Graph.run_liftConsts` proves
that this keeps every successful run where each such input reads as the constant does. `Graph.arity`
is the number of data inputs of a graph, one more than the largest index an input node reads.
`Graph.TopologicallySorted` says that every reference of an operator node names an earlier node, and
every well-formed graph is (`Graph.WellFormed.topologicallySorted`), so every graph that passes
`Graph.check` is (`Graph.topologicallySorted_of_check`).

## Releasing values after their last use

`lastUse` is the one last-use pass of a run of steps: one pass over the steps' references gives the
last step that reads each step's outputs, after every step where an output of the graph reads them
(`le_lastUse`, `lastUse_of_output`), and `releases` lists at each step the entries whose last use it
is (`lastUse_of_mem_releases`). `runLive` is `runFrom` that empties those entries after each step
(`release`), each step keeping its id. `runFrom_bind_eq_runLive` proves, for every monad that obeys
the monad laws and every step that reads the outputs so far only through its references
(`Node.eval_congr` for graph nodes), that the two runs continue alike into continuations that read
only entries not released. `Graph.not_released` checks a graph's plan (`Graph.releases`): no node
reads an entry released before it and no output reads a released entry. So `Graph.evalLive`, the
evaluation that releases each value after its last use, returns what `Graph.eval` returns for every
graph, payload and inputs (`Graph.eval_eq_evalLive`), and is installed as `Graph.eval`'s compiled
form by `@[csimp]`: evaluation keeps the values still to be read, not one per node.
-/

@[expose] public section

namespace TorchLean.Except

/-- A bind in `Except` succeeds exactly when its first computation does and the continuation
succeeds on its result. -/
theorem bind_eq_ok_iff {ε β γ : Type} {x : Except ε β} {f : β → Except ε γ} {c : γ} :
    (x >>= f) = .ok c ↔ ∃ b, x = .ok b ∧ f b = .ok c := by
  cases x with
  | error e => exact ⟨fun h => (by cases h), fun ⟨_, h, _⟩ => (by cases h)⟩
  | ok b => exact ⟨fun h => ⟨b, rfl, h⟩, fun ⟨_, h, hf⟩ => (by cases h; exact hf)⟩

end TorchLean.Except

namespace TorchLean.IR

/-- A traversal by `f` then `g` succeeds exactly where the traversal by `f` does and `g` succeeds on
each of its results. -/
theorem mapM_bind_eq_ok {ε β γ δ : Type} {f : β → Except ε γ}
    {g : γ → Except ε δ} {l : List β} {zs : List δ} :
    l.mapM (fun b => f b >>= g) = .ok zs ↔
      ∃ ws, l.mapM f = .ok ws ∧ List.Forall₂ (fun w z => g w = .ok z) ws zs := by
  rw [List.mapM_eq_ok_iff_forall₂]
  induction l generalizing zs with
  | nil =>
      constructor
      · intro h
        cases h
        exact ⟨[], rfl, .nil⟩
      · rintro ⟨ws, hw, hz⟩
        cases hw
        cases hz
        exact .nil
  | cons b l ih =>
      constructor
      · intro h
        cases h with
        | cons hz hzs =>
            obtain ⟨w, hw, hwz⟩ := Except.bind_eq_ok_iff.1 hz
            obtain ⟨ws, hws, hr⟩ := ih.1 hzs
            refine ⟨w :: ws, ?_, .cons hwz hr⟩
            rw [List.mapM_cons]
            exact Except.bind_eq_ok_iff.2 ⟨w, hw, Except.bind_eq_ok_iff.2 ⟨ws, hws, rfl⟩⟩
      · rintro ⟨ws, hws, hr⟩
        rw [List.mapM_cons] at hws
        obtain ⟨w, hw, hws⟩ := Except.bind_eq_ok_iff.1 hws
        obtain ⟨ws', hws', hws⟩ := Except.bind_eq_ok_iff.1 hws
        cases hws
        cases hr with
        | cons hwz hr => exact .cons (Except.bind_eq_ok_iff.2 ⟨w, hw, hwz⟩) (ih.2 ⟨ws', hws', hr⟩)

/-- Every iteration of a successful loop that never stops early yields. -/
theorem forIn_eq_ok {ε β : Type} {f : β → PUnit → Except ε (ForInStep PUnit)}
    (hf : ∀ b, f b PUnit.unit ≠ .ok (.done PUnit.unit)) :
    ∀ {l : List β}, forIn l PUnit.unit f = .ok PUnit.unit →
      ∀ b ∈ l, f b PUnit.unit = .ok (.yield PUnit.unit)
  | [], _, b, hb => by simp at hb
  | a :: l, h, b, hb => by
      rw [List.forIn_cons] at h
      cases ha : f a PUnit.unit with
      | error e => rw [ha] at h; cases h
      | ok step =>
          cases step with
          | done u => cases u; exact absurd ha (hf a)
          | yield u =>
              cases u
              rw [ha] at h
              rcases List.mem_cons.1 hb with rfl | hb'
              · exact ha
              · exact forIn_eq_ok hf h b hb'

/-- A loop over a list succeeds where every iteration continues. -/
theorem forIn_eq_ok_of {ε β : Type} {f : β → PUnit → Except ε (ForInStep PUnit)} :
    ∀ {l : List β}, (∀ b ∈ l, f b PUnit.unit = .ok (.yield PUnit.unit)) →
      forIn l PUnit.unit f = .ok PUnit.unit
  | [], _ => rfl
  | a :: l, h => by
      simp only [List.forIn_cons, h a List.mem_cons_self, bind, Except.bind]
      exact forIn_eq_ok_of fun b hb => h b (List.mem_cons_of_mem _ hb)

/-- An array traversal fails nowhere its function succeeds on every entry. -/
theorem mapM_ne_error {ε β γ : Type} {f : β → Except ε γ} {xs : Array β} {e : ε}
    (h : ∀ x ∈ xs, ∃ y, f x = .ok y) : xs.mapM f ≠ .error e := by
  rw [Array.mapM_eq_mapM_toList]
  obtain ⟨ys, hys⟩ := List.exists_mapM_eq_ok_iff.2 fun x hx => h x (Array.mem_toList_iff.1 hx)
  rw [hys]
  simp [Functor.map, Except.map]

/-- A bind after an array traversal succeeds where the traversal's function succeeds on every
entry and the continuation succeeds on its result. -/
theorem exists_bind_mapM {ε β γ δ : Type} {f : β → Except ε γ} {xs : Array β}
    {k : Array γ → Except ε δ} (hf : ∀ x ∈ xs, ∃ y, f x = .ok y)
    (hk : ∀ ys, xs.mapM f = .ok ys → ∃ z, k ys = .ok z) : ∃ z, (xs.mapM f >>= k) = .ok z := by
  cases h : xs.mapM f with
  | error e => exact absurd h (IR.mapM_ne_error hf)
  | ok ys => exact hk ys h

end TorchLean.IR

namespace TorchLean.List

/-- Entry `k` of list `i` of a list of lists is entry `k` past the lengths of the first `i` lists
of their concatenation. -/
theorem getElem?_flatten_of_getElem? {α : Type} :
    ∀ {L : List (List α)} {i k : Nat} {l : List α} {x : α}, L[i]? = some l → l[k]? = some x →
      L.flatten[((L.take i).map List.length).sum + k]? = some x
  | [], _, _, _, _, h, _ => by simp at h
  | l' :: L, 0, k, l, x, h, hx => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      simp [List.getElem?_append_left (List.getElem?_eq_some_iff.1 hx).1, hx]
  | l' :: L, i + 1, k, l, x, h, hx => by
      simp only [List.getElem?_cons_succ] at h
      have := TorchLean.List.getElem?_flatten_of_getElem? h hx
      simp only [List.take_succ_cons, List.map_cons, List.sum_cons, List.flatten_cons]
      rw [Nat.add_assoc, List.getElem?_append_right (by omega)]
      simpa using this

/-- A list of lists holds entry `j` of its concatenation as entry `k` of some list `i`, `j` being
`k` past the lengths of the first `i` lists. -/
theorem exists_of_getElem?_flatten {α : Type} :
    ∀ {L : List (List α)} {j : Nat} {x : α}, L.flatten[j]? = some x →
      ∃ i l k, L[i]? = some l ∧ l[k]? = some x ∧ j = ((L.take i).map List.length).sum + k
  | [], _, _, h => by simp at h
  | l :: L, j, x, h => by
      rw [List.flatten_cons, List.getElem?_append] at h
      split at h
      · exact ⟨0, l, j, rfl, h, by simp⟩
      · obtain ⟨i, l', k, hi, hk, hj⟩ := TorchLean.List.exists_of_getElem?_flatten h
        refine ⟨i + 1, l', k, by simpa using hi, hk, ?_⟩
        simp only [List.take_succ_cons, List.map_cons, List.sum_cons]
        omega

end TorchLean.List

namespace TorchLean.ErasedValue
variable {α : Type} [Storage α]

/-- A value at a value port as a shape-erased tensor. -/
def toSomeTensor : ErasedValue α → Except String (SomeTensor α)
  | ⟨⟨.value, s⟩, x⟩ => pure ⟨s, x⟩
  | ⟨p, _⟩ => throw s!"IR: not a value: {repr p}"

end TorchLean.ErasedValue

namespace TorchLean.IR

section
variable {ε σ τ α β : Type} {f : σ → α → Except ε σ} {g : τ → β → Except ε τ}

/-- A fold over the first components preserved by each second-component fold, relative to an
invariant indexed by position, gives a successful fold over their concatenation. -/
theorem foldlM_flatten_of_foldlM (I : Nat → σ → τ → Prop) :
    ∀ (l : List (α × List β)) {s : σ} {u : τ} {s' : σ},
      (∀ (i : Nat) (hi : i < l.length) (s : σ) (u : τ) (s' : σ), I i s u →
        f s l[i].1 = .ok s' → ∃ u', l[i].2.foldlM g u = .ok u' ∧ I (i + 1) s' u') →
      I 0 s u → (l.map (·.1)).foldlM f s = .ok s' →
        ∃ u', (l.map (·.2)).flatten.foldlM g u = .ok u' ∧ I l.length s' u'
  | [], s, u, s', _, h0, h => by
      simp only [List.map_nil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h
      exact ⟨u, rfl, h0⟩
  | x :: l, s, u, s', H, h0, h => by
      simp only [List.map_cons, List.foldlM_cons, List.flatten_cons, List.foldlM_append] at h ⊢
      obtain ⟨s₁, h₁, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨u₁, hu₁, hI⟩ := H 0 (by simp) s u s₁ h0 h₁
      obtain ⟨u', hu', hI'⟩ := foldlM_flatten_of_foldlM (fun i => I (i + 1)) l
        (fun i hi => H (i + 1) (by simp; omega)) hI h
      exact ⟨u', Except.bind_eq_ok_iff.2 ⟨u₁, hu₁, hu'⟩, hI'⟩

/-- A fold over the concatenation of second components, each reflected by a step on the first
component relative to an invariant indexed by position, gives a successful first fold. -/
theorem foldlM_of_foldlM_flatten (I : Nat → σ → τ → Prop) :
    ∀ (l : List (α × List β)) {s : σ} {u : τ} {u' : τ},
      (∀ (i : Nat) (hi : i < l.length) (s : σ) (u : τ) (u' : τ), I i s u →
        l[i].2.foldlM g u = .ok u' → ∃ s', f s l[i].1 = .ok s' ∧ I (i + 1) s' u') →
      I 0 s u → (l.map (·.2)).flatten.foldlM g u = .ok u' →
        ∃ s', (l.map (·.1)).foldlM f s = .ok s' ∧ I l.length s' u'
  | [], s, u, u', _, h0, h => by
      simp only [List.map_nil, List.flatten_nil, List.foldlM_nil, pure, Except.pure,
        Except.ok.injEq] at h
      subst h
      exact ⟨s, rfl, h0⟩
  | x :: l, s, u, u', H, h0, h => by
      simp only [List.map_cons, List.foldlM_cons, List.flatten_cons, List.foldlM_append] at h ⊢
      obtain ⟨u₁, h₁, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨s₁, hs₁, hI⟩ := H 0 (by simp) s u u₁ h0 h₁
      obtain ⟨s', hs', hI'⟩ := foldlM_of_foldlM_flatten (fun i => I (i + 1)) l
        (fun i hi => H (i + 1) (by simp; omega)) hI h
      exact ⟨s', Except.bind_eq_ok_iff.2 ⟨s₁, hs₁, hs'⟩, hI'⟩

end

/-- A loop over `l` from a flag array of size `N`, each step of which checks its id `id` (`P id`,
below `N`, flag unset) and sets its flag, succeeds only on distinct ids that pass the check with
their flags unset at the start. -/
theorem forIn_mark {ε : Type} {N : Nat} {P : Nat → Prop}
    {body : Nat → Array Bool → Except ε (ForInStep (Array Bool))}
    (hbody : ∀ id s s', body id s = .ok s' →
      P id ∧ id < N ∧ s[id]?.getD false = false ∧ s' = .yield (s.set! id true)) :
    ∀ (l : List Nat) (s r : Array Bool), s.size = N → forIn l s body = .ok r →
      l.Nodup ∧ ∀ id ∈ l, P id ∧ s[id]?.getD false = false
  | [], _, _, _, _ => by simp
  | a :: l, s, r, hs, h => by
      rw [List.forIn_cons] at h
      obtain ⟨s', ha, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨hP, hlt, hfree, rfl⟩ := hbody a s s' ha
      obtain ⟨hnd, hl⟩ := forIn_mark hbody l (s.set! a true) r (by simp [hs]) h
      have hne : ∀ id ∈ l, id ≠ a := by
        intro id hid hia
        subst hia
        have := (hl id hid).2
        simp [Array.set!, hs, hlt] at this
      refine ⟨List.nodup_cons.2 ⟨fun ha' => hne a ha' rfl, hnd⟩, ?_⟩
      intro id hid
      rcases List.mem_cons.1 hid with rfl | hid
      · exact ⟨hP, hfree⟩
      · obtain ⟨hPid, hfid⟩ := hl id hid
        refine ⟨hPid, ?_⟩
        simpa [Array.set!, Array.getElem?_setIfInBounds, Ne.symm (hne id hid)] using hfid

variable {α : Type} [Storage α]

/-- The value at reference `r` among the outputs of earlier nodes. -/
def Ref.read {β : Type} (earlier : Array (List β)) (r : Ref) : Except String β :=
  match earlier[r.node]? >>= (·[r.out]?) with
  | some v => pure v
  | none => throw s!"IR: no output {r.out} of node {r.node}"

/-- Reading output `r` of mapped outputs maps the value read. -/
theorem Ref.read_map {β γ : Type} (F : β → γ) (earlier : Array (List β)) (r : Ref) :
    r.read (earlier.map (·.map F)) = (r.read earlier).map F := by
  unfold Ref.read
  cases h : earlier[r.node]? with
  | none => simp [h, Except.map, throw, throwThe, MonadExceptOf.throw]
  | some l =>
      cases h' : l[r.out]? with
      | none => simp [h, h', Except.map, throw, throwThe, MonadExceptOf.throw]
      | some v => simp [h, h', Except.map, pure, Except.pure]

/-- Reading output `r` of outputs related row by row reads related values, or fails on both. -/
theorem Ref.read_rel {β γ : Type} {rel : β → γ → Prop} {xs : Array (List β)}
    {ys : Array (List γ)} (h : List.Forall₂ (List.Forall₂ rel) xs.toList ys.toList) (r : Ref) :
    (∀ x, r.read xs = .ok x → ∃ y, r.read ys = .ok y ∧ rel x y) ∧
    (∀ y, r.read ys = .ok y → ∃ x, r.read xs = .ok x ∧ rel x y) := by
  have h₁ := List.forall₂_getElem? h r.node
  simp only [Array.getElem?_toList] at h₁
  unfold Ref.read
  generalize xs[r.node]? = ox at h₁ ⊢
  generalize ys[r.node]? = oy at h₁ ⊢
  cases h₁ with
  | none => simp [throw, throwThe, MonadExceptOf.throw]
  | some hl =>
      rename_i l l'
      have h₂ := List.forall₂_getElem? hl r.out
      simp only [bind, Option.bind]
      generalize l[r.out]? = ox at h₂ ⊢
      generalize l'[r.out]? = oy at h₂ ⊢
      cases h₂ with
      | none => simp [throw, throwThe, MonadExceptOf.throw]
      | some hx =>
          rename_i x y
          simp only [pure, Except.pure, Except.ok.injEq]
          exact ⟨fun _ e => ⟨y, rfl, e ▸ hx⟩, fun _ e => ⟨x, rfl, e ▸ hx⟩⟩

/-- Reading references of outputs related row by row reads related values, or fails on both. -/
theorem Ref.mapM_read_rel {β γ : Type} {rel : β → γ → Prop} {xs : Array (List β)}
    {ys : Array (List γ)} (h : List.Forall₂ (List.Forall₂ rel) xs.toList ys.toList) :
    ∀ (l : List Ref),
      (∀ vs, l.mapM (·.read xs) = .ok vs → ∃ ws, l.mapM (·.read ys) = .ok ws ∧
        List.Forall₂ rel vs ws) ∧
      (∀ ws, l.mapM (·.read ys) = .ok ws → ∃ vs, l.mapM (·.read xs) = .ok vs ∧
        List.Forall₂ rel vs ws)
  | [] => ⟨fun vs hv => ⟨[], rfl, by cases hv; exact .nil⟩,
      fun ws hw => ⟨[], rfl, by cases hw; exact .nil⟩⟩
  | r :: l => by
      obtain ⟨ih₁, ih₂⟩ := Ref.mapM_read_rel h l
      obtain ⟨hr₁, hr₂⟩ := Ref.read_rel h r
      refine ⟨fun vs hv => ?_, fun ws hw => ?_⟩
      · rw [List.mapM_cons] at hv
        obtain ⟨v, hv₁, hv⟩ := Except.bind_eq_ok_iff.1 hv
        obtain ⟨vs', hv₂, hv⟩ := Except.bind_eq_ok_iff.1 hv
        cases hv
        obtain ⟨w, hw₁, hvw⟩ := hr₁ v hv₁
        obtain ⟨ws', hw₂, hvws⟩ := ih₁ vs' hv₂
        refine ⟨w :: ws', ?_, .cons hvw hvws⟩
        rw [List.mapM_cons]
        exact Except.bind_eq_ok_iff.2 ⟨w, hw₁, Except.bind_eq_ok_iff.2 ⟨ws', hw₂, rfl⟩⟩
      · rw [List.mapM_cons] at hw
        obtain ⟨w, hw₁, hw⟩ := Except.bind_eq_ok_iff.1 hw
        obtain ⟨ws', hw₂, hw⟩ := Except.bind_eq_ok_iff.1 hw
        cases hw
        obtain ⟨v, hv₁, hvw⟩ := hr₂ w hw₁
        obtain ⟨vs', hv₂, hvws⟩ := ih₂ ws' hw₂
        refine ⟨v :: vs', ?_, .cons hvw hvws⟩
        rw [List.mapM_cons]
        exact Except.bind_eq_ok_iff.2 ⟨v, hv₁, Except.bind_eq_ok_iff.2 ⟨vs', hv₂, rfl⟩⟩

/-- The output of the checked program of custom operation `name` on its value inputs `values`, one
per input shape. It is neither inlined nor specialized, so its caller passes the scalar's instances
as values. -/
@[noinline, nospecialize]
def customOutput (program : Kernel.Program α) (name : String) (shapes : List Shape)
    (output : Shape) (values : Array (SomeTensor α)) : Except String (Tensor α output) := do
  let inputs ← TensorPack.ofErased values (shapes := shapes)
  (program.eval inputs output).mapError
    fun error => s!"IR: custom {name}: {repr error}"

/-- The output of custom operation `name` at node `id` reading `refs`: the payload's program at
`id` on the values of its inputs, one per input shape. -/
def runCustom (payload : Payload α) (earlier : Array (List (ErasedValue α))) (id : Nat)
    (refs : Array Ref) (name : String) (shapes : List Shape) (output : Shape) :
    Except String (Tensor α output) := do
  unless refs.size = shapes.length do
    throw s!"IR: custom {name}: expected {shapes.length} inputs"
  let some program := payload.custom? id |
    throw s!"IR: custom {name}: no checked program for node {id}"
  customOutput program name shapes output
      (← refs.mapM fun r => do ErasedValue.toSomeTensor (← r.read earlier))

variable [Context α] [Op.Capabilities α]

/-- The outputs of operator node `id` reading `refs`: a custom operation runs its program, any
other operator is invoked on the values the references name. -/
def evalOp (payload : Payload α) (earlier : Array (List (ErasedValue α))) (id : Nat)
    (refs : Array Ref) : Operator → Except String (List (ErasedValue α))
  | ⟨_, _, .custom name shapes output⟩ => do
      pure [⟨.value output, ← runCustom payload earlier id refs name shapes output⟩]
  | ⟨_, _, op⟩ => op.invoke (refs.toList.mapM (·.read earlier))

/-- The outputs of node `n` with id `id` from the graph inputs and the outputs of earlier nodes. -/
def Node.eval (payload : Payload α) (inputs : List (ErasedValue α))
    (earlier : Array (List (ErasedValue α))) (id : Nat) (n : Node) :
    Except String (List (ErasedValue α)) :=
  match n with
  | .input index p => match inputs[index]? with
      | some v => do pure [⟨p, ← p.read v⟩]
      | none => throw s!"IR: no input {index}"
  | .const p => match payload.const? id with
      | some v => do pure [⟨p, ← p.read v⟩]
      | none => throw s!"IR: no constant for node {id}"
  | .op o refs => evalOp payload earlier id refs o

/-- The outputs of `steps` after the outputs `earlier`, in the monad `m`: each step runs by `step`
on the outputs so far at its id, the number of entries before it, and its outputs are appended. A
graph runs its nodes by `Node.eval` in `Except String`, a typed program its steps by
`Program.step`, with the conversion flags merged in a state. -/
def runFrom {S : Type} {m : Type → Type} [Monad m] {β : Type}
    (step : Array (List β) → Nat → S → m (List β)) (earlier : Array (List β))
    (steps : List S) : m (Array (List β)) :=
  steps.foldlM (fun earlier n => do pure (earlier.push (← step earlier earlier.size n))) earlier

/-- The outputs of every node of the graph, in order, or the first error. -/
def Graph.run (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) :
    Except String (Array (List (ErasedValue α))) :=
  runFrom (Node.eval payload inputs) #[] g.nodes.toList

/-- The values of the graph's outputs. -/
def Graph.eval (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) :
    Except String (List (ErasedValue α)) := do
  let values ← g.run payload inputs
  g.outputs.toList.mapM (·.read values)

/-- Every output of a successful node is at the port the node declares. -/
theorem Node.eval_ports {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id : Nat} {n : Node}
    {vs : List (ErasedValue α)} (h : n.eval payload inputs earlier id = .ok vs) :
    vs.map Sigma.fst = n.outs := by
  have key : ∀ {q : Port} {e : Except String (q.Carrier α)},
      (do pure [(⟨q, ← e⟩ : ErasedValue α)] : Except String _) = .ok vs →
        vs.map Sigma.fst = [q] := by
    intro q e he
    cases e with
    | error => cases he
    | ok x => cases he; rfl
  cases n with
  | input index p =>
      simp only [Node.eval] at h
      split at h
      · exact key h
      · cases h
  | const p =>
      simp only [Node.eval] at h
      split at h
      · exact key h
      · cases h
  | op op refs =>
      obtain ⟨ins, outs, o⟩ := op
      simp only [Node.eval, Node.outs] at h ⊢
      cases o with
      | custom name shapes output => exact key h
      | _ => exact Op.invoke_ports h

/-- Reading reference `r` is unchanged by outputs appended after its node. -/
theorem Ref.read_push {β : Type} {earlier : Array (List β)} {r : Ref} (h : r.node < earlier.size)
    (x : List β) : r.read (earlier.push x) = r.read earlier := by
  simp only [Ref.read, Array.getElem?_push_lt h, Array.getElem?_eq_getElem h]

/-- Reading output `k` of a node just appended. -/
theorem Ref.read_push_getElem? {β : Type} {earlier : Array (List β)} {vs : List β} {k : Nat}
    {v : β} (h : vs[k]? = some v) : (⟨earlier.size, k⟩ : Ref).read (earlier.push vs) = .ok v := by
  simp [Ref.read, h, pure, Except.pure]

/-- A reference that reads a value names an earlier node. -/
theorem Ref.read_lt {β : Type} {earlier : Array (List β)} {r : Ref} {v : β}
    (h : r.read earlier = .ok v) : r.node < earlier.size := by
  unfold Ref.read at h
  by_contra hn
  simp [Array.getElem?_eq_none (Nat.le_of_not_lt hn), throw, throwThe, MonadExceptOf.throw] at h

/-- A reference that reads a value reads it after any outputs are appended. -/
theorem Ref.read_append {β : Type} {earlier : Array (List β)} {r : Ref} {v : β}
    (h : r.read earlier = .ok v) (more : Array (List β)) : r.read (earlier ++ more) = .ok v := by
  have hlt := Ref.read_lt h
  unfold Ref.read at h ⊢
  rw [Array.getElem?_append_left hlt]
  exact h

section Run

variable {S : Type} {m : Type → Type} [Monad m] {β : Type}
  (step : Array (List β) → Nat → S → m (List β))

/-- Running no steps returns the outputs so far. -/
theorem runFrom_nil (earlier : Array (List β)) : runFrom step earlier [] = pure earlier :=
  rfl

variable [LawfulMonad m]

/-- A run splits after any step. -/
theorem runFrom_append (earlier : Array (List β)) (l₁ l₂ : List S) :
    runFrom step earlier (l₁ ++ l₂) =
      (runFrom step earlier l₁ >>= fun e => runFrom step e l₂) := by
  simp [runFrom, List.foldlM_append]

/-- A run runs its first step at the number of earlier entries, then the rest. -/
theorem runFrom_cons (earlier : Array (List β)) (n : S) (l : List S) :
    runFrom step earlier (n :: l) = (do
      let x ← step earlier earlier.size n
      runFrom step (earlier.push x) l) := by
  simp only [runFrom, List.foldlM_cons, bind_assoc, pure_bind]

end Run

section Except

variable {S ε β : Type} {step : Array (List β) → Nat → S → Except ε (List β)}

/-- One step that succeeds appends its outputs. -/
theorem runFrom_singleton {earlier : Array (List β)} {n : S} {x : List β}
    (h : step earlier earlier.size n = .ok x) :
    runFrom step earlier [n] = .ok (earlier ++ #[x]) := by
  simp [runFrom_cons, h, bind, Except.bind, runFrom_nil, pure, Except.pure]

/-- A run whose first step returns the one output `v` continues from outputs with one more entry,
`v` at the first step's position, that keep every earlier read. -/
theorem runFrom_cons_of_eval {earlier : Array (List β)} {n : S} {v : β}
    (h : step earlier earlier.size n = .ok [v]) (rest : List S) :
    ∃ earlier', runFrom step earlier (n :: rest) = runFrom step earlier' rest ∧
      earlier'.size = earlier.size + 1 ∧ (⟨earlier.size, 0⟩ : Ref).read earlier' = .ok v ∧
      ∀ (r : Ref) (w : β), r.read earlier = .ok w → r.read earlier' = .ok w :=
  ⟨earlier.push [v], by rw [runFrom_cons, h]; rfl, by simp,
    by simp [Ref.read, pure, Except.pure],
    fun _ _ hw => (Ref.read_push (Ref.read_lt hw) _).trans hw⟩

/-- A successful run appends one entry per step and keeps the entries before it. -/
theorem runFrom_prefix :
    ∀ (l : List S) (earlier values : Array (List β)), runFrom step earlier l = .ok values →
      values.size = earlier.size + l.length ∧ ∀ j, j < earlier.size → values[j]? = earlier[j]?
  | [], earlier, values, h => by
      simp only [runFrom_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h
      exact ⟨by simp, fun _ _ => rfl⟩
  | n :: l, earlier, values, h => by
      rw [runFrom_cons] at h
      cases hx : step earlier earlier.size n with
      | error e => simp [hx, bind, Except.bind] at h
      | ok x =>
        simp only [hx, bind, Except.bind] at h
        obtain ⟨h1, h2⟩ := runFrom_prefix l (earlier.push x) values h
        refine ⟨by simp [h1]; omega, fun j hj => ?_⟩
        rw [h2 j (by simp; omega), Array.getElem?_push_lt hj, Array.getElem?_eq_getElem hj]

/-- In a successful run of `l` from `earlier`, step `j` of the list succeeds on a table that
agrees with the run's outputs below its id `earlier.size + j`, and its outputs are the run's entry
at that id. -/
theorem runFrom_step :
    ∀ (l : List S) (earlier values : Array (List β)), runFrom step earlier l = .ok values →
      ∀ (j : Nat) (n : S), l[j]? = some n →
        ∃ (pre : Array (List β)) (outs : List β),
          pre.size = earlier.size + j ∧ (∀ k, k < pre.size → pre[k]? = values[k]?) ∧
          step pre (earlier.size + j) n = .ok outs ∧ values[earlier.size + j]? = some outs
  | [], _, _, _, j, n, hn => by simp at hn
  | m :: rest, earlier, values, h, j, n, hn => by
      rw [runFrom_cons] at h
      cases hx : step earlier earlier.size m with
      | error e => simp [hx, bind, Except.bind] at h
      | ok x =>
        simp only [hx, bind, Except.bind] at h
        obtain ⟨hsize, hpre⟩ := runFrom_prefix rest (earlier.push x) values h
        cases j with
        | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hn
            subst hn
            refine ⟨earlier, x, by simp, fun k hk => ?_, by simpa using hx, ?_⟩
            · rw [hpre k (by simp; omega), Array.getElem?_push_lt hk, Array.getElem?_eq_getElem hk]
            · rw [Nat.add_zero, hpre earlier.size (by simp), Array.getElem?_push_size]
        | succ k =>
            simp only [List.getElem?_cons_succ] at hn
            obtain ⟨pre, outs, h1, h2, h3, h4⟩ := runFrom_step rest (earlier.push x) values h k n hn
            refine ⟨pre, outs, by simp [h1]; omega, h2, ?_, ?_⟩
            · simpa [Nat.add_assoc, Nat.add_comm 1 k] using h3
            · simpa [Nat.add_assoc, Nat.add_comm 1 k] using h4

/-- Entry `j` of a successful run is at the ports of step `j`, as `port` reads its values, where
each successful step returns values at its ports. -/
theorem runFrom_ports [Ports S] (port : β → Port)
    (hstep : ∀ e i n vs, step e i n = .ok vs → vs.map port = Ports.outs n)
    {l : List S} {earlier values : Array (List β)} (h : runFrom step earlier l = .ok values)
    {j : Nat} {n : S} {vs : List β} (hn : l[j]? = some n)
    (hv : values[earlier.size + j]? = some vs) : vs.map port = Ports.outs n := by
  obtain ⟨pre, outs, -, -, h3, h4⟩ := runFrom_step l earlier values h j n hn
  rw [hv, Option.some.injEq] at h4
  subst h4
  exact hstep _ _ _ _ h3

/-- An array of `k` entries that agree with the first `k` of `E` is the first `k` of `E`. -/
theorem extract_eq_of_prefix {E pre : Array (List β)} {k : Nat} (hs : pre.size = k)
    (hk : k ≤ E.size) (h : ∀ i, i < k → pre[i]? = E[i]?) : pre = E.extract 0 k := by
  apply Array.ext_getElem?
  intro i
  rw [Array.getElem?_extract]
  by_cases hi : i < k
  · simp only [show i < min k E.size - 0 by omega, ↓reduceIte, Nat.zero_add, h i hi]
  · simp only [show ¬i < min k E.size - 0 by omega, ↓reduceIte]
    exact Array.getElem?_eq_none (by omega)

/-- The first `n` outputs of a successful run of `l` from no outputs are the run of its first `n`
steps. -/
theorem runFrom_take {l : List S} {E : Array (List β)} (h : runFrom step #[] l = .ok E) {n : Nat}
    (hn : n ≤ l.length) : runFrom step #[] (l.take n) = .ok (E.extract 0 n) := by
  rw [← List.take_append_drop n l, runFrom_append] at h
  obtain ⟨e, he, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨hsz, hpre⟩ := runFrom_prefix _ e E h
  obtain ⟨hsz', -⟩ := runFrom_prefix _ #[] e he
  simp only [Array.size_empty, List.length_take, Nat.zero_add] at hsz'
  have hk : e.size = n := by rw [hsz']; omega
  rw [he, extract_eq_of_prefix hk (by rw [hsz, hk]; omega)
    (fun i hi => (hpre i (by rw [hk]; exact hi)).symm)]

/-- In a successful run of `l` from no outputs, the `m` steps after the first `n` run from the
first `n` outputs to the first `n + m`. -/
theorem runFrom_extract {l : List S} {E : Array (List β)} (h : runFrom step #[] l = .ok E)
    {n m : Nat} (hnm : n + m ≤ l.length) :
    runFrom step (E.extract 0 n) ((l.drop n).take m) = .ok (E.extract 0 (n + m)) := by
  have h₁ := runFrom_take h (n := n + m) hnm
  rw [List.take_add, runFrom_append, runFrom_take h (by omega)] at h₁
  exact h₁

/-- In a successful run of `l` from no outputs, step `k` runs on the first `k` outputs and returns
output `k`. -/
theorem runFrom_eval_extract {l : List S} {E : Array (List β)} (h : runFrom step #[] l = .ok E)
    {k : Nat} (hk : k < l.length) :
    ∃ ys, step (E.extract 0 k) k l[k] = .ok ys ∧ E[k]? = some ys := by
  obtain ⟨pre, outs, h₁, h₂, h₃, h₄⟩ := runFrom_step l #[] E h k l[k] (List.getElem?_eq_getElem hk)
  have hsz := (runFrom_prefix l #[] E h).1
  simp only [Array.size_empty, Nat.zero_add] at h₁ h₂ h₃ h₄ hsz
  rw [extract_eq_of_prefix h₁ (by omega) (fun i hi => h₂ i (by omega))] at h₃
  exact ⟨outs, h₃, h₄⟩

end Except

/-- A reference below `n` reads the first `n` outputs as it reads all of them. -/
theorem Ref.read_extract_of_lt {β : Type} {E : Array (List β)} {n : Nat} {r : Ref}
    (hr : r.node < n) : r.read (E.extract 0 n) = r.read E := by
  unfold Ref.read
  rw [Array.getElem?_extract]
  by_cases h : r.node < E.size
  · simp only [show r.node < min n E.size - 0 by omega, ↓reduceIte, Nat.zero_add]
  · simp only [show ¬r.node < min n E.size - 0 by omega, ↓reduceIte,
      Array.getElem?_eq_none (show E.size ≤ r.node by omega)]

/-- What a reference reads in the first `n` outputs, it reads in all of them. -/
theorem Ref.read_of_extract {β : Type} {E : Array (List β)} {n : Nat} {r : Ref} {w : β}
    (h : r.read (E.extract 0 n) = .ok w) : r.read E = .ok w := by
  have hlt := Ref.read_lt h
  rw [Ref.read_extract_of_lt (by simp at hlt; omega)] at h
  exact h

/-- References that read among the first `k` outputs read the same among the first `n`, for
`k ≤ n`. -/
theorem mapM_read_extract_mono {β : Type} {E : Array (List β)} {k n : Nat} (hkn : k ≤ n) :
    ∀ (refs : List Ref) {vs : List β},
      refs.mapM (·.read (E.extract 0 k)) = .ok vs → refs.mapM (·.read (E.extract 0 n)) = .ok vs
  | [], vs, h => h
  | r :: refs, vs, h => by
      rw [List.mapM_cons] at h ⊢
      obtain ⟨v, hv, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨vs', hvs, h⟩ := Except.bind_eq_ok_iff.1 h
      have hlt := Ref.read_lt hv
      simp only [Array.size_extract] at hlt
      rw [Ref.read_extract_of_lt (by omega), ← Ref.read_extract_of_lt (n := k) (by omega), hv]
      simp only [bind, Except.bind, mapM_read_extract_mono hkn refs hvs]
      exact h

section Relate

variable {S S' β γ ε ε' : Type}

/-- Two runs of `l` from outputs related row by row by `R` succeed together, with outputs related
row by row, where at each step, from any outputs related row by row that hold one entry per step
before it, the two steps succeed together with related outputs. -/
theorem runFrom_rel (R : β → γ → Prop) {step₁ : Array (List β) → Nat → S → Except ε (List β)}
    {step₂ : Array (List γ) → Nat → S → Except ε' (List γ)} :
    ∀ (l : List S) (e₁ : Array (List β)) (e₂ : Array (List γ)),
      List.Forall₂ (List.Forall₂ R) e₁.toList e₂.toList →
      (∀ j n, l[j]? = some n → ∀ (f₁ : Array (List β)) (f₂ : Array (List γ)),
        f₁.size = e₁.size + j → List.Forall₂ (List.Forall₂ R) f₁.toList f₂.toList →
        (∀ x, step₁ f₁ f₁.size n = .ok x →
          ∃ y, step₂ f₂ f₂.size n = .ok y ∧ List.Forall₂ R x y) ∧
        (∀ y, step₂ f₂ f₂.size n = .ok y →
          ∃ x, step₁ f₁ f₁.size n = .ok x ∧ List.Forall₂ R x y)) →
      (∀ v₁, runFrom step₁ e₁ l = .ok v₁ → ∃ v₂, runFrom step₂ e₂ l = .ok v₂ ∧
        List.Forall₂ (List.Forall₂ R) v₁.toList v₂.toList) ∧
      (∀ v₂, runFrom step₂ e₂ l = .ok v₂ → ∃ v₁, runFrom step₁ e₁ l = .ok v₁ ∧
        List.Forall₂ (List.Forall₂ R) v₁.toList v₂.toList)
  | [], e₁, e₂, h, _ =>
      ⟨fun v₁ hv => ⟨e₂, rfl, by cases hv; exact h⟩, fun v₂ hv => ⟨e₁, rfl, by cases hv; exact h⟩⟩
  | n :: l, e₁, e₂, h, hs => by
      have hsize : e₂.size = e₁.size := by simpa using h.length_eq.symm
      obtain ⟨h₁, h₂⟩ := hs 0 n rfl e₁ e₂ rfl h
      have ih (x : List β) (y : List γ) (hxy : List.Forall₂ R x y) :=
        runFrom_rel R l (e₁.push x) (e₂.push y)
          (by simpa only [Array.toList_push] using List.rel_append h (.cons hxy .nil))
          (fun j m hm f₁ f₂ hf hr => hs (j + 1) m (by simpa using hm) f₁ f₂
            (by simp at hf; omega) hr)
      refine ⟨fun v₁ hv => ?_, fun v₂ hv => ?_⟩
      · rw [runFrom_cons] at hv
        obtain ⟨x, hx, hv⟩ := Except.bind_eq_ok_iff.1 hv
        obtain ⟨y, hy, hxy⟩ := h₁ x hx
        obtain ⟨v₂, hv₂, hr⟩ := (ih x y hxy).1 v₁ hv
        exact ⟨v₂, by rw [runFrom_cons]; exact Except.bind_eq_ok_iff.2 ⟨y, hy, hv₂⟩, hr⟩
      · rw [runFrom_cons] at hv
        obtain ⟨y, hy, hv⟩ := Except.bind_eq_ok_iff.1 hv
        obtain ⟨x, hx, hxy⟩ := h₂ y hy
        obtain ⟨v₁, hv₁, hr⟩ := (ih x y hxy).2 v₂ hv
        exact ⟨v₁, by rw [runFrom_cons]; exact Except.bind_eq_ok_iff.2 ⟨x, hx, hv₁⟩, hr⟩

/-- Two runs of step lists of one length succeed alike, with the same outputs, where at every
position the two steps succeed alike on every table of outputs with one entry per step before
it. -/
theorem runFrom_congr {step : Array (List β) → Nat → S → Except ε (List β)}
    {step' : Array (List β) → Nat → S' → Except ε' (List β)} :
    ∀ (l : List S) (l' : List S') (earlier : Array (List β)) (hlen : l.length = l'.length),
      (∀ j (hj : j < l.length) (e : Array (List β)), e.size = earlier.size + j →
        ∀ x, step e e.size l[j] = .ok x ↔ step' e e.size (l'[j]'(by omega)) = .ok x) →
      ∀ W, runFrom step earlier l = .ok W ↔ runFrom step' earlier l' = .ok W
  | [], [], _, _, _, _ => by simp [runFrom_nil, pure, Except.pure]
  | n :: l, n' :: l', earlier, hlen, h, W => by
      have h0 := h 0 (by simp) earlier (by simp)
      simp only [List.getElem_cons_zero] at h0
      have ih (x : List β) := runFrom_congr l l' (earlier.push x) (by simpa using hlen)
        (fun j hj e he => by
          have := h (j + 1) (by simp; omega) e (by simp at he; omega)
          simpa [List.getElem_cons_succ] using this)
      rw [runFrom_cons, runFrom_cons]
      constructor
      · intro hr
        obtain ⟨x, hx, hr⟩ := Except.bind_eq_ok_iff.1 hr
        exact Except.bind_eq_ok_iff.2 ⟨x, (h0 x).1 hx, (ih x W).1 hr⟩
      · intro hr
        obtain ⟨x, hx, hr⟩ := Except.bind_eq_ok_iff.1 hr
        exact Except.bind_eq_ok_iff.2 ⟨x, (h0 x).2 hx, (ih x W).2 hr⟩

end Relate

/-- A rule-admissible operator is not a custom operation. -/
theorem not_custom_of_isRuleAdmissible {ins outs : List Port} {op : Op ins outs}
    (h : op.isRuleAdmissible = true) :
    ∀ (name : String) (shapes : List Shape) (output : Shape), ins = shapes.map Port.value →
      HEq (⟨outs, op⟩ : Σ outs, Op ins outs)
        (⟨[Port.value output], Op.custom name shapes output⟩ :
          Σ outs, Op (shapes.map Port.value) outs) → False := by
  intro name shapes output hins hh
  subst hins
  obtain ⟨rfl, hop⟩ := Sigma.mk.inj_iff.1 (eq_of_heq hh)
  cases hop
  simp [Op.isRuleAdmissible] at h

/-- An operator node that passes its attribute check, has a rule that does not check its input
values, and whose references read values that decode at its input ports as `xs`, returns the
rule's forward values on `xs`. -/
theorem evalOp_eq {ins outs : List Port} (op : Op ins outs)
    (hc : op.check = .ok ()) (hv : op.isValueChecked = false) {rule : Op.Rule α ins outs}
    (hs : op.rule? = some rule) {payload : Payload α}
    {earlier : Array (List (ErasedValue α))} {id : Nat} {refs : Array Ref}
    {values : List (ErasedValue α)} {xs : Port.Values α ins}
    (hr : refs.toList.mapM (·.read earlier) = .ok values)
    (hx : Port.Values.ofErased ins values = .ok xs) :
    evalOp payload earlier id refs ⟨ins, outs, op⟩ =
      .ok (Port.Values.toErased outs (rule.forward xs)) := by
  unfold evalOp
  split
  · rename_i heq
    cases heq
    cases hs
  · rename_i heq
    cases heq
    simp only [Op.invoke, Op.checkedRule_of_rule?_eq_some hc hs, hr, hx, Op.Rule.check_eq,
      Op.validate_eq_ok op hv hs xs, bind, Except.bind, pure, Except.pure,
      rule.prepare_value]

/-- A node evaluates alike with two payloads that hold one constant at its id and the same custom
programs. -/
theorem Node.eval_payload {P Q : Payload α} {j : Nat} (hc : P.const? j = Q.const? j)
    (hcu : P.custom? = Q.custom?) (inputs : List (ErasedValue α))
    (earlier : Array (List (ErasedValue α))) (n : Node) :
    n.eval P inputs earlier j = n.eval Q inputs earlier j := by
  cases n with
  | input k p => rfl
  | const p => simp only [Node.eval, hc]
  | op o refs =>
      simp only [Node.eval]
      unfold evalOp
      split <;> simp [runCustom, hcu]

/-- An input node whose graph input at its index is `x`, at the node's port, returns `x`. -/
theorem Node.eval_input {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id index : Nat} {p : Port} {x : p.Carrier α}
    (h : inputs[index]? = some ⟨p, x⟩) :
    (Node.input index p).eval payload inputs earlier id = .ok [⟨p, x⟩] := by
  simp [Node.eval, h, Port.read_self, pure, Except.pure, bind, Except.bind]

/-- An operator node with one value input whose reference reads `t` returns the rule's output on
`t`. -/
theorem Node.eval_unary {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id : Nat} {a b : Shape}
    (op : Op [.value a] [.value b]) (hc : op.check = .ok ())
    (hv : op.isValueChecked = false) {rule : Op.Rule α [.value a] [.value b]}
    (hs : op.rule? = some rule) {r : Ref} {t : Tensor α a}
    (hr : r.read earlier = .ok ⟨.value a, t⟩) :
    (Node.op ⟨_, _, op⟩ #[r]).eval payload inputs earlier id =
      .ok [⟨.value b, (rule.forward (t, ())).1⟩] :=
  evalOp_eq op hc hv hs (xs := (t, ())) (values := [⟨.value a, t⟩])
    (by simp [hr, pure, Except.pure, bind, Except.bind])
    (by simp [Port.Values.ofErased, Port.read_self, bind, Except.bind, pure, Except.pure])

/-- An operator node with two value inputs of one shape whose references read `t` and `u` returns
the rule's output on them. -/
theorem Node.eval_binary {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id : Nat} {a b : Shape}
    (op : Op [.value a, .value a] [.value b]) (hc : op.check = .ok ())
    (hv : op.isValueChecked = false) {rule : Op.Rule α [.value a, .value a] [.value b]}
    (hs : op.rule? = some rule) {r q : Ref} {t u : Tensor α a}
    (hr : r.read earlier = .ok ⟨.value a, t⟩) (hq : q.read earlier = .ok ⟨.value a, u⟩) :
    (Node.op ⟨_, _, op⟩ #[r, q]).eval payload inputs earlier id =
      .ok [⟨.value b, (rule.forward (t, u, ())).1⟩] :=
  evalOp_eq op hc hv hs (xs := (t, u, ())) (values := [⟨.value a, t⟩, ⟨.value a, u⟩])
    (by simp [hr, hq, pure, Except.pure, bind, Except.bind])
    (by simp [Port.Values.ofErased, Port.read_self, bind, Except.bind, pure, Except.pure])

/-- A successful run has one entry per node. -/
theorem Graph.run_size {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {values : Array (List (ErasedValue α))} (h : g.run payload inputs = .ok values) :
    values.size = g.nodes.size := by
  simpa using (runFrom_prefix g.nodes.toList #[] values h).1

/-- Entry `j` of a successful run is at the ports of node `j`. -/
theorem Graph.run_ports {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {values : Array (List (ErasedValue α))} (h : g.run payload inputs = .ok values)
    {j : Nat} {n : Node} {vs : List (ErasedValue α)} (hn : g.nodes[j]? = some n)
    (hv : values[j]? = some vs) : vs.map Sigma.fst = n.outs :=
  runFrom_ports Sigma.fst (fun _ _ _ _ => Node.eval_ports) h (by simpa using hn) (by simpa using hv)

/-- In a successful run, node `j` succeeds on a table of the first `j` outputs of the run, and its
outputs are entry `j` of the run. -/
theorem Graph.run_step {g : Graph} {payload : Payload α} {inputs : List (ErasedValue α)}
    {values : Array (List (ErasedValue α))} (h : g.run payload inputs = .ok values)
    {j : Nat} {n : Node} (hn : g.nodes[j]? = some n) :
    ∃ (pre : Array (List (ErasedValue α))) (outs : List (ErasedValue α)),
      pre.size = j ∧ (∀ k, k < j → pre[k]? = values[k]?) ∧
      n.eval payload inputs pre j = .ok outs ∧ values[j]? = some outs := by
  obtain ⟨pre, outs, h1, h2, h3, h4⟩ :=
    runFrom_step g.nodes.toList #[] values h j n (by simpa using hn)
  simp only [Array.size_empty, Nat.zero_add] at h1 h3 h4
  exact ⟨pre, outs, h1, fun k hk => h2 k (by omega), h3, h4⟩

/-- Two graphs with nodes that succeed alike position by position, on every table of outputs of the
nodes before, run alike. -/
theorem Graph.run_congr {g g' : Graph} {P P' : Payload α} {inputs inputs' : List (ErasedValue α)}
    (hsize : g.nodes.size = g'.nodes.size)
    (h : ∀ j (hj : j < g.nodes.size) (e : Array (List (ErasedValue α))), e.size = j →
      ∀ x, g.nodes[j].eval P inputs e j = .ok x ↔
        (g'.nodes[j]'(hsize ▸ hj)).eval P' inputs' e j = .ok x) (W : Array (List (ErasedValue α))) :
    g.run P inputs = .ok W ↔ g'.run P' inputs' = .ok W := by
  unfold Graph.run
  exact runFrom_congr _ _ #[] (by simpa using hsize) (fun j hj e he => by
    have := h j (by simpa using hj) e (by simpa using he)
    simpa [he] using this) W

/-- The graph whose constant node `j` is graph input `k` wherever `index j = some k`. -/
def Graph.liftConsts (g : Graph) (index : Nat → Option Nat) : Graph :=
  { g with nodes := g.nodes.mapIdx fun j (n : Node) =>
      (match n, index j with
        | .const p, some k => .input k p
        | n, _ => n : Node) }

omit [Context α] [Op.Capabilities α] in
/-- A node that reads an optional value at its port succeeds alike on two values that read
alike. -/
private theorem read_congr {p : Port} {o o' : Option (ErasedValue α)} {e e' : String}
    (h : ∀ x, o.map p.read = some (.ok x) ↔ o'.map p.read = some (.ok x))
    (xs : List (ErasedValue α)) :
    (match o with
      | some v => (do pure [(⟨p, ← p.read v⟩ : ErasedValue α)] : Except String _)
      | none => throw e) = .ok xs ↔
    (match o' with
      | some v => (do pure [(⟨p, ← p.read v⟩ : ErasedValue α)] : Except String _)
      | none => throw e') = .ok xs := by
  have key : ∀ (o : Option (ErasedValue α)) (e : String),
      (match o with
        | some v => (do pure [(⟨p, ← p.read v⟩ : ErasedValue α)] : Except String _)
        | none => throw e) = .ok xs ↔ ∃ x, o.map p.read = some (.ok x) ∧ xs = [⟨p, x⟩] := by
    intro o e
    cases o with
    | none => simp [throw, throwThe, MonadExceptOf.throw]
    | some v =>
        cases hv : p.read v with
        | error e => simp [hv, bind, Except.bind]
        | ok x => simp [hv, bind, Except.bind, pure, Except.pure, eq_comm]
  rw [key, key]
  exact exists_congr fun x => and_congr_left fun _ => h x

/-- Reading constants of the payload `P` as graph inputs (`liftConsts`), and the other constants
from the payload `Q`, keeps every successful run, with the same outputs: where every input node
reads below `inputs.length`, each lifted constant's input reads at the node's port as `P`'s
constant does, each other constant of `Q` reads there as `P`'s does, and the custom programs
agree. -/
theorem Graph.run_liftConsts {g : Graph} {P Q : Payload α} {inputs extra : List (ErasedValue α)}
    {index : Nat → Option Nat}
    (hin : ∀ (j k : Nat) (p : Port), g.nodes[j]? = some (.input k p) → k < inputs.length)
    (hlift : ∀ (j : Nat) (p : Port) (k : Nat), g.nodes[j]? = some (.const p) → index j = some k →
      ∀ x, (inputs ++ extra)[k]?.map p.read = some (.ok x) ↔ (P.const? j).map p.read = some (.ok x))
    (hconst : ∀ (j : Nat) (p : Port), g.nodes[j]? = some (.const p) → index j = none →
      ∀ x, (Q.const? j).map p.read = some (.ok x) ↔ (P.const? j).map p.read = some (.ok x))
    (hcustom : ∀ j, Q.custom? j = P.custom? j) (W : Array (List (ErasedValue α))) :
    (g.liftConsts index).run Q (inputs ++ extra) = .ok W ↔ g.run P inputs = .ok W := by
  refine Graph.run_congr (by simp [Graph.liftConsts]) (fun j hj e he => ?_) W
  have hj' : j < g.nodes.size := by simpa [Graph.liftConsts] using hj
  simp only [Graph.liftConsts, Array.getElem_mapIdx]
  have hn : g.nodes[j]? = some g.nodes[j] := Array.getElem?_eq_getElem hj'
  generalize g.nodes[j] = n at hn ⊢
  intro x
  cases n with
  | input k p =>
      have hk := hin j k p hn
      simp only [Node.eval, List.getElem?_append_left hk]
  | const p =>
      cases hf : index j with
      | none => exact read_congr (hconst j p hn hf) x
      | some k => exact read_congr (hlift j p k hn hf) x
  | op o refs =>
      simp only [Node.eval]
      rcases o with ⟨ins, outs, op⟩
      have : ∀ Pa Pb : Payload α, (∀ j, Pa.custom? j = Pb.custom? j) →
          evalOp Pa e j refs ⟨ins, outs, op⟩ = evalOp Pb e j refs ⟨ins, outs, op⟩ := by
        intro Pa Pb hab
        unfold evalOp
        split
        · simp only [runCustom, hab]
        · rfl
      rw [this Q P hcustom]

/-- The number of data inputs of a graph: one more than the largest index an input node reads, and
`0` without input nodes. -/
def Graph.arity (g : Graph) : Nat :=
  g.nodes.foldl (fun n node => match node with | .input k _ => max n (k + 1) | _ => n) 0

/-- The port of the first input node that reads graph input `k`. -/
def Graph.inputPort? (g : Graph) (k : Nat) : Option Port :=
  g.nodes.findSome? fun | .input j p => if j = k then some p else none | _ => none

/-- Every input node of a graph reads below its arity. -/
theorem Graph.lt_arity {g : Graph} {j k : Nat} {p : Port} (h : g.nodes[j]? = some (.input k p)) :
    k < g.arity := by
  unfold Graph.arity
  rw [← Array.foldl_toList]
  have hmem : Node.input k p ∈ g.nodes.toList := Array.mem_toList_iff.2 (Array.mem_of_getElem? h)
  have key : ∀ (l : List Node) (n : Nat), (Node.input k p ∈ l → k < l.foldl (fun n node =>
      match node with | .input k _ => max n (k + 1) | _ => n) n) ∧ n ≤ l.foldl (fun n node =>
      match node with | .input k _ => max n (k + 1) | _ => n) n := by
    intro l
    induction l with
    | nil => simp
    | cons a l ih =>
        intro n
        obtain ⟨ih₁, ih₂⟩ := ih (match a with | .input k _ => max n (k + 1) | _ => n)
        refine ⟨fun hm => ?_, ?_⟩
        · rcases List.mem_cons.1 hm with rfl | hm
          · simp only [List.foldl_cons]
            dsimp only at ih₂ ⊢
            exact Nat.lt_of_lt_of_le (by omega) ih₂
          · simpa using ih₁ hm
        · simp only [List.foldl_cons]
          refine Nat.le_trans ?_ ih₂
          cases a <;> simp
  exact (key _ 0).1 hmem

/-! ## Releasing values after their last use -/

section Live

/-- Traversals by two functions that agree on every member are equal. -/
theorem mapM_congr {m : Type → Type} [Monad m] [LawfulMonad m] {β γ : Type} {f g : β → m γ} :
    ∀ {l : List β}, (∀ x ∈ l, f x = g x) → l.mapM f = l.mapM g
  | [], _ => rfl
  | x :: l, h => by
      rw [List.mapM_cons, List.mapM_cons, h x List.mem_cons_self,
        mapM_congr fun y hy => h y (List.mem_cons_of_mem _ hy)]

/-- `last` with the entry of each reference of `refs` raised to at least `i`. -/
def raiseReads (i : Nat) (last : Array Nat) (refs : Array Ref) : Array Nat :=
  refs.foldl (fun last r => last.modify r.node (max i)) last

/-- Raising entries keeps the size. -/
theorem size_raiseReads (i : Nat) (last : Array Nat) (refs : Array Ref) :
    (raiseReads i last refs).size = last.size := by
  unfold raiseReads
  rw [← Array.foldl_toList]
  generalize refs.toList = l
  induction l generalizing last with
  | nil => rfl
  | cons r l ih => simp [ih]

/-- Raising entries lowers none. -/
theorem le_raiseReads (i : Nat) (refs : Array Ref) :
    ∀ (last : Array Nat) (k : Nat), last[k]?.getD 0 ≤ (raiseReads i last refs)[k]?.getD 0 := by
  intro last k
  unfold raiseReads
  rw [← Array.foldl_toList]
  generalize refs.toList = l
  revert last k
  induction l with
  | nil => intro last k; exact Nat.le_refl _
  | cons r l ih =>
      intro last k
      refine Nat.le_trans ?_ (ih _ k)
      rw [Array.getElem?_modify]
      split
      · cases last[k]? <;> simp
      · exact Nat.le_refl _

/-- Raising the entries of `refs` to `i` makes the entry of each reference of `refs` at least
`i`. -/
theorem le_raiseReads_of_mem {i : Nat} {refs : Array Ref} {r : Ref} (hr : r ∈ refs) :
    ∀ (last : Array Nat), r.node < last.size → i ≤ (raiseReads i last refs)[r.node]?.getD 0 := by
  intro last hlt
  unfold raiseReads
  rw [← Array.foldl_toList]
  have hr := Array.mem_toList_iff.2 hr
  generalize refs.toList = l at hr
  revert last
  induction l with
  | nil => simp at hr
  | cons r' l ih =>
      intro last hlt
      rw [List.foldl_cons]
      rcases List.mem_cons.1 hr with rfl | hr
      · have key : ∀ (l : List Ref) (a : Array Nat),
            a[r.node]?.getD 0 ≤
              (l.foldl (fun last r => last.modify r.node (max i)) a)[r.node]?.getD 0 := by
          intro l
          induction l with
          | nil => intro a; exact Nat.le_refl _
          | cons r'' l ih' =>
              intro a
              refine Nat.le_trans ?_ (ih' _)
              rw [Array.getElem?_modify]
              split
              · cases a[r.node]? <;> simp
              · exact Nat.le_refl _
        refine Nat.le_trans ?_ (key l _)
        simp [Array.getElem?_modify, Array.getElem?_eq_getElem hlt]
      · exact ih hr _ (by simpa using hlt)

variable {S : Type}

/-- The last use of each step's outputs in a run of `steps` that reads through `reads` and returns
the outputs `outputs`: for the entry of step `k`, the last step that reads it, `k` where no later
step does, and `steps.size` where an output reads it. -/
def lastUse (reads : S → Array Ref) (steps : Array S) (outputs : Array Ref) : Array Nat :=
  let last := (List.range steps.size).foldl (fun last i => match steps[i]? with
    | some s => raiseReads i last (reads s)
    | none => last) (Array.range steps.size)
  outputs.foldl (fun last r => last.modify r.node fun _ => steps.size) last

/-- The size of `lastUse` is the number of steps. -/
theorem size_lastUse (reads : S → Array Ref) (steps : Array S) (outputs : Array Ref) :
    (lastUse reads steps outputs).size = steps.size := by
  unfold lastUse
  dsimp only
  rw [← Array.foldl_toList]
  have h₁ : ∀ (l : List Nat) (a : Array Nat), (l.foldl (fun last i => match steps[i]? with
      | some s => raiseReads i last (reads s)
      | none => last) a).size = a.size := by
    intro l
    induction l with
    | nil => intro a; rfl
    | cons i l ih =>
        intro a
        rw [List.foldl_cons, ih]
        split <;> simp [size_raiseReads]
  have h₂ : ∀ (l : List Ref) (a : Array Nat),
      (l.foldl (fun last r => last.modify r.node fun _ => steps.size) a).size = a.size := by
    intro l
    induction l with
    | nil => intro a; rfl
    | cons r l ih => intro a; rw [List.foldl_cons, ih]; simp
  rw [h₂, h₁]
  simp

/-- Setting entries to `n` keeps every entry at least `x` where `x ≤ n`. -/
private theorem le_foldl_modify_const {n x k : Nat} (hx : x ≤ n) :
    ∀ (l : List Ref) (a : Array Nat), x ≤ a[k]?.getD 0 →
      x ≤ (l.foldl (fun last r => last.modify r.node fun _ => n) a)[k]?.getD 0
  | [], _, h => h
  | r :: l, a, h => by
      rw [List.foldl_cons]
      refine le_foldl_modify_const hx l _ ?_
      rw [Array.getElem?_modify]
      split
      · cases ha : a[k]? <;> simp_all
      · exact h

/-- **Every read is no later than the last use.** A step `i` that reads entry `r.node` of the
run reads it no later than its last use. -/
theorem le_lastUse {reads : S → Array Ref} {steps : Array S} {outputs : Array Ref} {i : Nat}
    {s : S} (hs : steps[i]? = some s) {r : Ref} (hr : r ∈ reads s) (hn : r.node < steps.size) :
    i ≤ (lastUse reads steps outputs)[r.node]?.getD 0 := by
  have hi : i < steps.size := (Array.getElem?_eq_some_iff.1 hs).1
  unfold lastUse
  dsimp only
  rw [← Array.foldl_toList]
  refine le_foldl_modify_const (Nat.le_of_lt hi) _ _ ?_
  -- The steps' fold: monotone, and step `i` raises the entry to `i`.
  have hsize : ∀ (l : List Nat) (a : Array Nat), (l.foldl (fun last i => match steps[i]? with
      | some s => raiseReads i last (reads s)
      | none => last) a).size = a.size := by
    intro l
    induction l with
    | nil => intro a; rfl
    | cons i l ih =>
        intro a
        rw [List.foldl_cons, ih]
        split <;> simp [size_raiseReads]
  have hmono : ∀ (l : List Nat) (a : Array Nat), a[r.node]?.getD 0 ≤
      (l.foldl (fun last i => match steps[i]? with
        | some s => raiseReads i last (reads s)
        | none => last) a)[r.node]?.getD 0 := by
    intro l
    induction l with
    | nil => intro a; exact Nat.le_refl _
    | cons j l ih =>
        intro a
        rw [List.foldl_cons]
        refine Nat.le_trans ?_ (ih _)
        split
        · exact le_raiseReads _ _ _ _
        · exact Nat.le_refl _
  have hmem : ∀ (l : List Nat) (a : Array Nat), i ∈ l → a.size = steps.size →
      i ≤ (l.foldl (fun last i => match steps[i]? with
        | some s => raiseReads i last (reads s)
        | none => last) a)[r.node]?.getD 0 := by
    intro l
    induction l with
    | nil => intro a h; simp at h
    | cons j l ih =>
        intro a h ha
        rw [List.foldl_cons]
        rcases List.mem_cons.1 h with rfl | h
        · refine Nat.le_trans ?_ (hmono l _)
          rw [hs]
          exact le_raiseReads_of_mem hr _ (by omega)
        · refine ih _ h ?_
          split <;> simp [size_raiseReads, ha]
  exact hmem _ _ (List.mem_range.2 hi) (by simp)

/-- **An output's entry is never released.** The last use of an entry that an output reads is
`steps.size`, after every step. -/
theorem lastUse_of_output {reads : S → Array Ref} {steps : Array S} {outputs : Array Ref} {r : Ref}
    (hr : r ∈ outputs) (hn : r.node < steps.size) :
    (lastUse reads steps outputs)[r.node]? = some steps.size := by
  unfold lastUse
  dsimp only
  rw [← Array.foldl_toList]
  have hr := Array.mem_toList_iff.2 hr
  generalize ha : (List.range steps.size).foldl _ (Array.range steps.size) = a
  have hsa : r.node < a.size := by
    subst ha
    have : ∀ (l : List Nat) (b : Array Nat), (l.foldl (fun last i => match steps[i]? with
        | some s => raiseReads i last (reads s)
        | none => last) b).size = b.size := by
      intro l
      induction l with
      | nil => intro b; rfl
      | cons i l ih =>
          intro b
          rw [List.foldl_cons, ih]
          split <;> simp [size_raiseReads]
    rw [this]; simpa using hn
  clear ha
  generalize outputs.toList = l at hr
  -- Once the entry is `steps.size`, it stays so; the output's own step sets it.
  have keep : ∀ (l : List Ref) (b : Array Nat), b[r.node]? = some steps.size →
      (l.foldl (fun last r => last.modify r.node fun _ => steps.size) b)[r.node]? =
        some steps.size := by
    intro l
    induction l with
    | nil => intro b h; exact h
    | cons r' l ih =>
        intro b h
        rw [List.foldl_cons]
        refine ih _ ?_
        rw [Array.getElem?_modify]
        split <;> simp_all
  induction l generalizing a with
  | nil => simp at hr
  | cons r' l ih =>
      rw [List.foldl_cons]
      rcases List.mem_cons.1 hr with rfl | hr
      · exact keep l _ (by simp [Array.getElem?_modify, Array.getElem?_eq_getElem hsa])
      · exact ih _ (by simpa using hsa) hr

/-- The entries each step releases: entry `k` at the step of its last use (`last`), when that is
a step, so an entry that an output reads is released by none. -/
def releases (last : Array Nat) : Array (Array Nat) :=
  (List.range last.size).foldl (fun plan k => match last[k]? with
    | some j => if j < last.size then plan.modify j (·.push k) else plan
    | none => plan) (Array.replicate last.size #[])

/-- Step `j` releases entry `k` only where `j`, a step, is the last use of `k`. -/
theorem lastUse_of_mem_releases {last : Array Nat} {j k : Nat}
    (h : k ∈ (releases last)[j]?.getD #[]) : last[k]? = some j ∧ j < last.size := by
  unfold releases at h
  have key : ∀ (l : List Nat) (plan : Array (Array Nat)),
      (∀ j k, k ∈ plan[j]?.getD #[] → last[k]? = some j ∧ j < last.size) →
      ∀ j k, k ∈ (l.foldl (fun plan k => match last[k]? with
        | some j => if j < last.size then plan.modify j (·.push k) else plan
        | none => plan) plan)[j]?.getD #[] → last[k]? = some j ∧ j < last.size := by
    intro l
    induction l with
    | nil => intro plan h; exact h
    | cons k' l ih =>
        intro plan hp
        rw [List.foldl_cons]
        refine ih _ ?_
        intro j k hk
        split at hk
        · rename_i j' hj'
          split at hk
          · rw [Array.getElem?_modify] at hk
            split at hk
            · rename_i hjj
              subst hjj
              cases hpj : plan[j']? with
              | none => simp [hpj] at hk
              | some a =>
                  simp only [hpj, Option.map_some, Option.getD_some, Array.mem_push] at hk
                  rcases hk with hk | rfl
                  · exact hp j' k (by simpa [hpj] using hk)
                  · exact ⟨hj', by assumption⟩
            · exact hp j k hk
          · exact hp j k hk
        · exact hp j k hk
  refine key _ _ ?_ j k h
  intro j k hk
  rw [Array.getElem?_replicate] at hk
  split at hk <;> simp at hk

/-- `values` with the entries at `ids` emptied. -/
def release {β : Type} (values : Array (List β)) (ids : Array Nat) : Array (List β) :=
  ids.foldl (fun values k => values.set! k []) values

/-- Releasing entries keeps the size. -/
theorem size_release {β : Type} (values : Array (List β)) (ids : Array Nat) :
    (release values ids).size = values.size := by
  unfold release
  rw [← Array.foldl_toList]
  generalize ids.toList = l
  induction l generalizing values with
  | nil => rfl
  | cons k l ih => rw [List.foldl_cons, ih]; simp [Array.set!]

/-- Releasing keeps every entry it does not list. -/
theorem getElem?_release {β : Type} {values : Array (List β)} {ids : Array Nat} {k : Nat}
    (hk : k ∉ ids) : (release values ids)[k]? = values[k]? := by
  unfold release
  rw [← Array.foldl_toList]
  have hk : k ∉ ids.toList := fun h => hk (Array.mem_toList_iff.1 h)
  generalize ids.toList = l at hk
  induction l generalizing values with
  | nil => rfl
  | cons k' l ih =>
      rw [List.foldl_cons, ih (fun h => hk (List.mem_cons_of_mem _ h))]
      have : k' ≠ k := fun h => hk (h ▸ List.mem_cons_self)
      simp [Array.set!, this]

/-- The run of `steps` after `earlier` that releases, after step `j`, the entries `plan` lists at
`j`: each step runs by `step` on the outputs so far at its id, its outputs are appended, and the
released entries are emptied, so the id of a step is still the number of entries before it. -/
def runLive {S : Type} {m : Type → Type} [Monad m] {β : Type}
    (step : Array (List β) → Nat → S → m (List β)) (plan : Array (Array Nat))
    (earlier : Array (List β)) (steps : List S) : m (Array (List β)) :=
  steps.foldlM (fun earlier n => do
    let outs ← step earlier earlier.size n
    pure (release (earlier.push outs) (plan[earlier.size]?.getD #[]))) earlier

/-- Entry `k` has been released by a step before `j`. -/
def Released (plan : Array (Array Nat)) (j k : Nat) : Prop :=
  ∃ i, i < j ∧ k ∈ plan[i]?.getD #[]

/-- **Releasing keeps a run.** Where each step reads the outputs so far only through the
references `reads` gives it, and no step reads an entry released before it, the run that releases
entries and the run that keeps them, from tables that agree on every entry not released, continue
alike into continuations that agree on tables that agree on every entry not released after the
last step. -/
theorem runFrom_bind_eq_runLive {S : Type} {m : Type → Type} [Monad m] [LawfulMonad m] {β γ : Type}
    {step : Array (List β) → Nat → S → m (List β)} {plan : Array (Array Nat)}
    {reads : S → Array Ref}
    (hstep : ∀ (e e' : Array (List β)) (id : Nat) (s : S), e.size = e'.size →
      (∀ r ∈ reads s, r.read e = r.read e') → step e id s = step e' id s) :
    ∀ (steps : List S) (e e' : Array (List β)), e.size = e'.size →
      (∀ k, ¬ Released plan e.size k → e[k]? = e'[k]?) →
      (∀ t s, steps[t]? = some s → ∀ r ∈ reads s, ¬ Released plan (e.size + t) r.node) →
      ∀ (F F' : Array (List β) → m γ), (∀ v v', v.size = v'.size →
        (∀ k, ¬ Released plan (e.size + steps.length) k → v[k]? = v'[k]?) → F v = F' v') →
      (runFrom step e steps >>= F) = (runLive step plan e' steps >>= F')
  | [], e, e', hsize, hagree, _, F, F', hF => by
      simp only [runFrom_nil, runLive, List.foldlM_nil, pure_bind]
      exact hF e e' hsize (by simpa using hagree)
  | s :: rest, e, e', hsize, hagree, hsafe, F, F', hF => by
      rw [runFrom_cons]
      simp only [runLive, List.foldlM_cons, bind_assoc]
      have hread : ∀ r ∈ reads s, r.read e = r.read e' := by
        intro r hr
        have := hagree r.node (by simpa using hsafe 0 s rfl r hr)
        simp only [Ref.read, this]
      rw [← hsize, ← hstep e e' e.size s hsize hread]
      refine congrArg _ (funext fun x => ?_)
      simp only [pure_bind]
      have h := runFrom_bind_eq_runLive hstep rest (e.push x)
        (release (e'.push x) (plan[e.size]?.getD #[])) (by simp [size_release, hsize])
        (fun k hk => by
          have hk₁ : ¬ Released plan e.size k := fun ⟨i, hi, hm⟩ => hk ⟨i, by simp; omega, hm⟩
          have hk₂ : k ∉ plan[e.size]?.getD #[] := fun hm => hk ⟨e.size, by simp, hm⟩
          rw [getElem?_release hk₂, Array.getElem?_push, Array.getElem?_push, ← hsize,
            hagree k hk₁])
        (fun t s' hs' r hr => by
          have := hsafe (t + 1) s' (by simpa using hs') r hr
          simpa [Nat.add_assoc, Nat.add_comm 1 t] using this)
        F F' (fun v v' hv hvv => hF v v' hv fun k hk => hvv k (by
          simpa [Nat.add_assoc, Nat.add_comm 1 rest.length] using hk))
      simpa [runLive] using h

end Live

/-- The references a node reads: an operator node's, and none for an input or a constant. -/
def Node.reads : Node → Array Ref
  | .op _ refs => refs
  | _ => #[]

/-- The entries each step of a graph's run releases: after its last use (`lastUse`), and none
that an output reads. -/
def Graph.releases (g : Graph) : Array (Array Nat) :=
  IR.releases (lastUse Node.reads g.nodes g.outputs)

/-- No step of a graph's run reads an entry released before it, and no output reads a released
entry. -/
theorem Graph.not_released (g : Graph) :
    (∀ (t : Nat) (n : Node), g.nodes[t]? = some n → ∀ r ∈ n.reads,
      ¬ Released g.releases t r.node) ∧
    ∀ r ∈ g.outputs, ∀ j, ¬ Released g.releases j r.node := by
  have hsize := size_lastUse Node.reads g.nodes g.outputs
  constructor
  · rintro t n hn r hr ⟨i, hi, hm⟩
    obtain ⟨hl, -⟩ := lastUse_of_mem_releases hm
    have hk : r.node < g.nodes.size := by
      have := (Array.getElem?_eq_some_iff.1 hl).1
      omega
    have := le_lastUse (outputs := g.outputs) hn hr hk
    rw [hl] at this
    simp at this
    omega
  · rintro r hr j ⟨i, -, hm⟩
    obtain ⟨hl, hi⟩ := lastUse_of_mem_releases hm
    have hk : r.node < g.nodes.size := by
      have := (Array.getElem?_eq_some_iff.1 hl).1
      omega
    rw [lastUse_of_output (reads := Node.reads) hr hk] at hl
    cases hl
    omega

/-- A node's outputs depend on the outputs of earlier nodes only through the values its references
read. -/
theorem Node.eval_congr {payload : Payload α} {inputs : List (ErasedValue α)}
    {e e' : Array (List (ErasedValue α))} {id : Nat} {n : Node}
    (h : ∀ r ∈ n.reads, r.read e = r.read e') :
    n.eval payload inputs e id = n.eval payload inputs e' id := by
  cases n with
  | input => rfl
  | const => rfl
  | op o refs =>
      have hl : ∀ r ∈ refs.toList, r.read e = r.read e' := fun r hr =>
        h r (Array.mem_toList_iff.1 hr)
      simp only [Node.eval, evalOp, runCustom]
      split
      · rw [Array.mapM_eq_mapM_toList, Array.mapM_eq_mapM_toList,
          mapM_congr (l := refs.toList)
            (g := fun r => do ErasedValue.toSomeTensor (← r.read e'))
            (fun r hr => by rw [hl r hr])]
      · rw [mapM_congr (g := fun r => r.read e') hl]

/-- `Graph.eval` by a run that releases each node's outputs after their last use
(`Graph.releases`), the compiled form of `Graph.eval` (`Graph.eval_eq_evalLive`). -/
def Graph.evalLive (g : Graph) (payload : Payload α) (inputs : List (ErasedValue α)) :
    Except String (List (ErasedValue α)) := do
  let values ← runLive (Node.eval payload inputs) g.releases #[] g.nodes.toList
  g.outputs.toList.mapM (·.read values)

/-- **Evaluating with releases is evaluating.** For every graph, payload and inputs,
`Graph.evalLive` returns what `Graph.eval` returns, so it is `Graph.eval`'s compiled form: memory
follows the values still to be read, not the depth of the graph. -/
@[csimp] theorem Graph.eval_eq_evalLive :
    @Graph.eval = @Graph.evalLive := by
  funext α _ _ _ g payload inputs
  obtain ⟨hsteps, houts⟩ := g.not_released
  refine runFrom_bind_eq_runLive (step := Node.eval payload inputs) (reads := Node.reads)
    (fun e e' id s _ h => Node.eval_congr (payload := payload) (inputs := inputs) (n := s) h)
    g.nodes.toList #[] #[] rfl (fun _ _ => rfl)
    (fun t s hs r hr => by simpa using hsteps t s (by simpa using hs) r hr) _ _ ?_
  intro v v' _ hv
  exact mapM_congr fun r hr => by
    simp only [Ref.read, hv r.node (houts r (Array.mem_toList_iff.1 hr) _)]

end TorchLean.IR

namespace TorchLean

/-- Whether an output at port `q` can feed the input port `p`: the same port, or a value where a
frozen or detached port of its shape is expected, as `Port.read` accepts. -/
def Port.isCompatibleWithSource (p q : Port) : Bool :=
  q == p || (q.kind == .value && (p.kind == .frozen || p.kind == .detached) &&
    q.shape == p.shape)

/-- Every port accepts an output at itself. -/
theorem Port.isCompatibleWithSource_self (p : Port) : p.isCompatibleWithSource p = true := by
  simp [Port.isCompatibleWithSource]

end TorchLean

namespace TorchLean.IR

section Ports

variable {S : Type} [Ports S]

/-- The port of output `r` of a step before step `i`. -/
def Graph.portBefore (g : Graph S) (i : Nat) (r : Ref) : Option Port :=
  if r.node < i then (g.nodes[r.node]?).bind fun n => (Ports.outs n)[r.out]? else none

/-- Output `r` of a step before step `i` exists at port `q`: its step comes before step `i` and
has an output at position `r.out`, at port `q`. -/
def Graph.OutputBefore (g : Graph S) (i : Nat) (r : Ref) (q : Port) : Prop :=
  r.node < i ∧ ∃ n, g.nodes[r.node]? = some n ∧ (Ports.outs n)[r.out]? = some q

/-- `portBefore` returns the port of an existing output of an earlier step. -/
theorem Graph.portBefore_eq_some_iff {g : Graph S} {i : Nat} {r : Ref} {q : Port} :
    g.portBefore i r = some q ↔ g.OutputBefore i r q := by
  unfold portBefore OutputBefore
  by_cases h : r.node < i
  · simp [h, Option.bind_eq_some_iff]
  · simp [h]

/-- The structural check of a graph of steps, in messages that call them `noun`: each step by
`checkStep` at its id, in order, then each output names an existing output. -/
def Graph.checkWith (g : Graph S) (noun : String) (checkStep : Nat → S → Except String Unit) :
    Except String Unit := do
  for i in List.range g.nodes.size do
    match g.nodes[i]? with
    | some n => checkStep i n
    | none => pure ()
  for r in g.outputs do
    unless (g.portBefore g.nodes.size r).isSome do
      throw s!"IR check: no output {r.out} of {noun} {r.node}"

/-- A graph passes `checkWith` exactly when each step passes `checkStep` and each output names an
existing output. -/
theorem Graph.checkWith_ok_iff {g : Graph S} {noun : String}
    {checkStep : Nat → S → Except String Unit} :
    g.checkWith noun checkStep = .ok () ↔
      (∀ i (h : i < g.nodes.size), checkStep i g.nodes[i] = .ok ()) ∧
        ∀ r ∈ g.outputs, ∃ q, g.OutputBefore g.nodes.size r q := by
  unfold checkWith
  simp only [← Array.forIn_toList]
  constructor
  · intro h
    obtain ⟨u, hnodes, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨v, houts, -⟩ := Except.bind_eq_ok_iff.1 h
    refine ⟨fun i hi => ?_, fun r hr => ?_⟩
    · have hstep := forIn_eq_ok ?_ hnodes i (List.mem_range.2 hi)
      · simp only [Array.getElem?_eq_getElem hi] at hstep
        obtain ⟨w, hcheck, -⟩ := Except.bind_eq_ok_iff.1 hstep
        exact hcheck
      · intro j
        cases g.nodes[j]? with
        | none => simp [pure, Except.pure]
        | some n =>
            cases hc : checkStep j n <;> simp [hc, bind, Except.bind, pure, Except.pure]
    · have hstep := forIn_eq_ok ?_ houts r (Array.mem_toList_iff.2 hr)
      · by_cases hs : (g.portBefore g.nodes.size r).isSome = true
        · obtain ⟨q, hq⟩ := Option.isSome_iff_exists.1 hs
          exact ⟨q, portBefore_eq_some_iff.1 hq⟩
        · simp [hs, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at hstep
      · intro x
        by_cases hs : (g.portBefore g.nodes.size x).isSome = true
        · simp [hs, pure, Except.pure]
        · simp [hs, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
  · rintro ⟨hnodes, houts⟩
    refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun i hi => ?_, ?_⟩
    · have hi := List.mem_range.1 hi
      simp [Array.getElem?_eq_getElem hi, hnodes i hi, bind, Except.bind, pure, Except.pure]
    · refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun r hr => ?_, rfl⟩
      obtain ⟨q, hq⟩ := houts r (Array.mem_toList_iff.1 hr)
      simp [portBefore_eq_some_iff.2 hq, pure, Except.pure]

end Ports

/-- The check of node `i`, where `portBefore r` is the port of an earlier output `r`, in messages
that call the nodes `noun`: `node` in a graph and `step` in a program. An operator is accepted
when it has one reference per input port, each naming an earlier output at a port its input
accepts, and passes `Op.check`. An input or a constant is always accepted. -/
def Node.check (portBefore : Ref → Option Port) (noun : String) (i : Nat) :
    Node → Except String Unit
  | .op ⟨ins, _, o⟩ refs => do
      unless refs.size = ins.length do
        throw s!"IR check: {noun} {i}: {refs.size} references for {ins.length} inputs"
      for (r, p) in refs.toList.zip ins do
        match portBefore r with
        | some q =>
            unless p.isCompatibleWithSource q do
              throw s!"IR check: {noun} {i}: output {r.out} of {noun} {r.node} has port \
                {repr q}, which input port {repr p} does not accept"
        | none => throw s!"IR check: {noun} {i}: no earlier output {r.out} of {noun} {r.node}"
      o.check
  | _ => pure ()

/-- The structural check of a graph: each node passes `Node.check` (an operator has one reference
per input port, each naming an existing output of an earlier node at a port its input accepts, and
passes `Op.check`), and each graph output names an existing output. -/
def Graph.check (g : Graph) : Except String Unit :=
  g.checkWith "node" fun i n => n.check (g.portBefore i) "node" i

/-- A node is well formed where `out r q` says that output `r` exists at port `q`. An operator is
well formed when it has one reference per input port, in port order, each naming an existing
output at a port its input accepts, and passes `Op.check`. A graph input and a constant are always
well formed. -/
def Node.WellFormed (out : Ref → Port → Prop) : Node → Prop
  | .op ⟨ins, _, o⟩ refs =>
      List.Forall₂ (fun r p => ∃ q, out r q ∧ p.isCompatibleWithSource q = true) refs.toList ins ∧
        o.check = .ok ()
  | _ => True

/-- A well-formed graph: every node is well formed with the outputs of the nodes before it, and
every graph output names an existing output. -/
def Graph.WellFormed (g : Graph) : Prop :=
  (∀ i (h : i < g.nodes.size), g.nodes[i].WellFormed (g.OutputBefore i)) ∧
    ∀ r ∈ g.outputs, ∃ q, g.OutputBefore g.nodes.size r q

/-- Every reference of an operator node names an earlier node. -/
def Graph.TopologicallySorted (G : Graph) : Prop :=
  ∀ id, id < G.nodes.size → ∀ (o : Operator) (refs : Array Ref),
    G.nodes[id]? = some (.op o refs) → ∀ r ∈ refs, r.node < id

/-- A node passes `Node.check` exactly when it is well formed with respect to the outputs that
`portBefore` assigns a port. -/
theorem Node.check_ok_iff {portBefore : Ref → Option Port} {noun : String} {i : Nat} {n : Node} :
    n.check portBefore noun i = .ok () ↔ n.WellFormed fun r q => portBefore r = some q := by
  rcases n with _ | _ | ⟨⟨ins, outs, o⟩, refs⟩
  · simp [check, WellFormed, pure, Except.pure]
  · simp [check, WellFormed, pure, Except.pure]
  · simp only [check, WellFormed, List.forall₂_iff_zip, Array.length_toList]
    by_cases hlen : refs.size = ins.length
    · simp only [hlen, ite_true, true_and]
      constructor
      · intro h
        obtain ⟨u, hloop, hcheck⟩ := Except.bind_eq_ok_iff.1 h
        refine ⟨fun {r p} hrp => ?_, hcheck⟩
        have hstep := forIn_eq_ok ?_ hloop (r, p) hrp
        · revert hstep
          cases hq : portBefore r with
          | none => simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
          | some q =>
              by_cases hacc : p.isCompatibleWithSource q = true
              · simp [hacc]
              · simp [hacc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
        · intro x
          cases portBefore x.1 with
          | none => simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
          | some q =>
              by_cases hacc : x.2.isCompatibleWithSource q = true
              · simp [hacc, pure, Except.pure]
              · simp [hacc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
      · rintro ⟨hall, hcheck⟩
        refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun x hx => ?_, hcheck⟩
        obtain ⟨q, hq, hacc⟩ := hall (a := x.1) (b := x.2) hx
        simp [hq, hacc, pure, Except.pure]
    · simp [hlen, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]

/-- A graph passes `Graph.check` exactly when it is well formed: each operator node has one
reference per input port, each naming an existing output of an earlier node at a port its input
accepts, and passes `Op.check`, and each graph output names an existing output. -/
theorem Graph.check_ok_iff {g : Graph} : g.check = .ok () ↔ g.WellFormed := by
  have hrel : ∀ i, (fun r q => g.portBefore i r = some q) = g.OutputBefore i := fun i => by
    funext r q
    exact propext portBefore_eq_some_iff
  unfold check WellFormed
  simp only [checkWith_ok_iff, Node.check_ok_iff, hrel]

/-- A well-formed graph is topologically sorted: every reference of an operator node names an
earlier node. -/
theorem Graph.WellFormed.topologicallySorted {g : Graph} (h : g.WellFormed) :
    g.TopologicallySorted := by
  intro id hid o refs hn r hr
  have hw := h.1 id hid
  rw [Array.getElem?_eq_getElem hid, Option.some.injEq] at hn
  rw [hn] at hw
  rcases o with ⟨ins, outs, o⟩
  obtain ⟨hall, -⟩ := hw
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem (Array.mem_toList_iff.2 hr)
  obtain ⟨q, ⟨hlt, -⟩, -⟩ := hall.get (by simpa using hi) (by simpa [hall.length_eq.symm] using hi)
  simpa using hlt

/-- A graph that passes `Graph.check` is topologically sorted. -/
theorem Graph.topologicallySorted_of_check {g : Graph} (h : g.check = .ok ()) :
    g.TopologicallySorted :=
  (check_ok_iff.1 h).topologicallySorted

end TorchLean.IR
