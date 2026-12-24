/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval

/-!
# Rematerialization: computing a value again instead of keeping it

`Graph.recompute g k j` inserts at position `j` a copy of node `k`, which every node from `j` on
and every output reads instead of node `k`, the nodes from `j` on one position later
(`Ref.recompute`); `Payload.recompute` gives the copy node `k`'s constant and program. Node `k`'s
value is then last used before `j` (`IR.lastUse`), so the evaluation that releases values after
their last use (`Graph.evalLive`, `Graph.eval`'s compiled form) drops it there and computes it again
at `j`, instead of keeping it from `k` on: a transform that trades the time of one node for the
memory of its value over the nodes between.

`Graph.eval_recompute` proves, for every graph, payload, inputs and `k < j` at most the number of
nodes, that the transformed graph evaluates to `ys` exactly where the graph does. Its steps hold for
every graph: `Node.eval_ok_iff_mapRefs` (a node succeeds alike at two ids with the same payload
entries, on tables where its references, renamed, read alike), `Node.reads_ok_of_eval` (every
reference of a node that succeeds reads a value), and `runFrom_sim` (two runs of step lists of one
length from related tables, under a relation that appending one entry to both keeps, succeed
together with related tables).
-/

@[expose] public section

namespace TorchLean.Except

/-- A map of two computations that succeed alike succeeds alike. -/
theorem map_ok_iff {ε β γ : Type} {x y : Except ε β} (h : ∀ b, x = .ok b ↔ y = .ok b)
    (g : β → γ) (c : γ) : g <$> x = .ok c ↔ g <$> y = .ok c := by
  cases x with
  | error e =>
      cases y with
      | error e' => simp [Functor.map, Except.map]
      | ok b => exact absurd ((h b).2 rfl) (by simp)
  | ok a =>
      cases y with
      | error e' => exact absurd ((h a).1 rfl) (by simp)
      | ok b =>
          obtain rfl : a = b := by simpa using ((h a).1 rfl).symm
          exact Iff.rfl

end TorchLean.Except

namespace TorchLean

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- An operator invocation succeeds alike on two input computations that succeed alike. -/
theorem Op.invoke_ok_iff {ins outs : List Port} (op : Op ins outs)
    {a b : Except String (List (ErasedValue α))} (h : ∀ vs, a = .ok vs ↔ b = .ok vs) (v) :
    op.invoke a = .ok v ↔ op.invoke b = .ok v := by
  unfold Op.invoke
  constructor <;> intro hv <;>
  · obtain ⟨rule, hr, hv⟩ := Except.bind_eq_ok_iff.1 hv
    obtain ⟨vs, hvs, hv⟩ := Except.bind_eq_ok_iff.1 hv
    refine Except.bind_eq_ok_iff.2 ⟨rule, hr, Except.bind_eq_ok_iff.2 ⟨vs, ?_, hv⟩⟩
    first
    | exact (h vs).1 hvs
    | exact (h vs).2 hvs

end TorchLean

namespace TorchLean.IR

section Recompute

/-- Two traversals in `Except` whose functions succeed alike on every member succeed alike. -/
theorem mapM_ok_iff_of_forall {ε β γ : Type} {f g : β → Except ε γ} :
    ∀ {l : List β}, (∀ x ∈ l, ∀ y, f x = .ok y ↔ g x = .ok y) →
      ∀ ys, l.mapM f = .ok ys ↔ l.mapM g = .ok ys
  | [], _, ys => Iff.rfl
  | x :: l, h, ys => by
      rw [List.mapM_cons, List.mapM_cons]
      constructor
      · intro hx
        obtain ⟨y, hy, hx⟩ := Except.bind_eq_ok_iff.1 hx
        obtain ⟨ys', hys, hx⟩ := Except.bind_eq_ok_iff.1 hx
        exact Except.bind_eq_ok_iff.2 ⟨y, (h x List.mem_cons_self y).1 hy, Except.bind_eq_ok_iff.2
          ⟨ys', (mapM_ok_iff_of_forall (fun z hz => h z (List.mem_cons_of_mem _ hz)) ys').1 hys,
            hx⟩⟩
      · intro hx
        obtain ⟨y, hy, hx⟩ := Except.bind_eq_ok_iff.1 hx
        obtain ⟨ys', hys, hx⟩ := Except.bind_eq_ok_iff.1 hx
        exact Except.bind_eq_ok_iff.2 ⟨y, (h x List.mem_cons_self y).2 hy, Except.bind_eq_ok_iff.2
          ⟨ys', (mapM_ok_iff_of_forall (fun z hz => h z (List.mem_cons_of_mem _ hz)) ys').2 hys,
            hx⟩⟩

/-- Two runs of step lists of one length from tables related by `R`, a relation that appending
one entry to both keeps, succeed together with related tables, where at each position the two
steps succeed alike from every pair of related tables. -/
theorem runFrom_sim {S S' β ε ε' : Type} (R : Array (List β) → Array (List β) → Prop)
    {step : Array (List β) → Nat → S → Except ε (List β)}
    {step' : Array (List β) → Nat → S' → Except ε' (List β)}
    (hpush : ∀ f f' x, R f f' → R (f.push x) (f'.push x)) :
    ∀ (l : List S) (l' : List S') (hlen : l.length = l'.length) (e e' : Array (List β)), R e e' →
      (∀ t (ht : t < l.length) (f f' : Array (List β)), R f f' → f.size = e.size + t →
        ∀ x, step f f.size l[t] = .ok x ↔ step' f' f'.size (l'[t]'(by omega)) = .ok x) →
      (∀ W, runFrom step e l = .ok W → ∃ W', runFrom step' e' l' = .ok W' ∧ R W W') ∧
      (∀ W', runFrom step' e' l' = .ok W' → ∃ W, runFrom step e l = .ok W ∧ R W W')
  | [], [], _, e, e', h, _ => ⟨fun W hW => ⟨e', rfl, by cases hW; exact h⟩,
      fun W' hW => ⟨e, rfl, by cases hW; exact h⟩⟩
  | n :: l, n' :: l', hlen, e, e', h, hs => by
      have h0 := hs 0 (by simp) e e' h (by simp)
      simp only [List.getElem_cons_zero] at h0
      have ih (x : List β) := runFrom_sim R hpush l l' (by simpa using hlen) (e.push x) (e'.push x)
        (hpush e e' x h) (fun t ht f f' hf hsz x => by
          have := hs (t + 1) (by simp; omega) f f' hf (by simp at hsz; omega) x
          simpa [List.getElem_cons_succ] using this)
      rw [runFrom_cons, runFrom_cons]
      constructor
      · intro W hW
        obtain ⟨x, hx, hW⟩ := Except.bind_eq_ok_iff.1 hW
        obtain ⟨W', hW', hR⟩ := (ih x).1 W hW
        exact ⟨W', Except.bind_eq_ok_iff.2 ⟨x, (h0 x).1 hx, hW'⟩, hR⟩
      · intro W' hW
        obtain ⟨x, hx, hW⟩ := Except.bind_eq_ok_iff.1 hW
        obtain ⟨W, hW₁, hR⟩ := (ih x).2 W' hW
        exact ⟨W, Except.bind_eq_ok_iff.2 ⟨x, (h0 x).2 hx, hW₁⟩, hR⟩

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- `Node.op` with each reference mapped by `f`; an input and a constant are unchanged. -/
def Node.mapRefs (f : Ref → Ref) : Node → Node
  | .op o refs => .op o (refs.map f)
  | n => n

/-- A node succeeds alike, with the same outputs, at two ids where the payloads hold the same
constant and program, on two tables where its references, mapped by `f` in the second, read
alike. -/
theorem Node.eval_ok_iff_mapRefs {P Q : Payload α} {inputs : List (ErasedValue α)}
    {e e' : Array (List (ErasedValue α))} {i i' : Nat} {f : Ref → Ref} {n : Node}
    (hc : P.const? i = Q.const? i') (hcu : P.custom? i = Q.custom? i')
    (h : ∀ r ∈ n.reads, ∀ v, r.read e = .ok v ↔ (f r).read e' = .ok v) (v) :
    n.eval P inputs e i = .ok v ↔ (n.mapRefs f).eval Q inputs e' i' = .ok v := by
  cases n with
  | input k p => rfl
  | const p =>
      simp only [Node.eval, Node.mapRefs, hc]
      split <;> simp [throw, throwThe, MonadExceptOf.throw]
  | op o refs =>
      have hl : ∀ r ∈ refs.toList, ∀ v, r.read e = .ok v ↔ (f r).read e' = .ok v :=
        fun r hr => h r (Array.mem_toList_iff.1 hr)
      have hm : ∀ vs, refs.toList.mapM (·.read e) = .ok vs ↔
          (refs.map f).toList.mapM (·.read e') = .ok vs := by
        intro vs
        rw [Array.toList_map, List.mapM_map]
        exact mapM_ok_iff_of_forall hl vs
      simp only [Node.eval, Node.mapRefs, evalOp]
      obtain ⟨ins, outs, o⟩ := o
      cases o with
      | custom name shapes output =>
          have hr : ∀ r ∈ refs.toList, ∀ t : SomeTensor α,
              (do ErasedValue.toSomeTensor (← r.read e) : Except String _) = .ok t ↔
                (do ErasedValue.toSomeTensor (← (f r).read e') : Except String _) = .ok t := by
            intro r hr t
            constructor <;> intro ht <;> obtain ⟨w, hw, ht⟩ := Except.bind_eq_ok_iff.1 ht
            · exact Except.bind_eq_ok_iff.2 ⟨w, (hl r hr w).1 hw, ht⟩
            · exact Except.bind_eq_ok_iff.2 ⟨w, (hl r hr w).2 hw, ht⟩
          have hm2 : ∀ ts, refs.mapM (fun r => do ErasedValue.toSomeTensor (← r.read e)) = .ok ts ↔
              (refs.map f).mapM (fun r => do ErasedValue.toSomeTensor (← r.read e')) = .ok ts := by
            intro ts
            rw [Array.mapM_eq_mapM_toList, Array.mapM_eq_mapM_toList, Array.toList_map,
              List.mapM_map]
            exact Except.map_ok_iff (mapM_ok_iff_of_forall hr) _ ts
          simp only [runCustom, Array.size_map, hcu]
          by_cases hsz : refs.size = shapes.length
          · cases hq : Q.custom? i' with
            | none => simp [hsz, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
            | some program =>
                simp only [hsz, ↓reduceIte]
                constructor <;> intro hv <;>
                · obtain ⟨t, ht, hv⟩ := Except.bind_eq_ok_iff.1 hv
                  refine Except.bind_eq_ok_iff.2 ⟨t, ?_, hv⟩
                  obtain ⟨ts, hts, ht⟩ := Except.bind_eq_ok_iff.1 ht
                  first
                  | exact Except.bind_eq_ok_iff.2 ⟨ts, (hm2 ts).1 hts, ht⟩
                  | exact Except.bind_eq_ok_iff.2 ⟨ts, (hm2 ts).2 hts, ht⟩
          · simp [hsz, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
      | _ => exact Op.invoke_ok_iff _ hm v

/-- Every reference of a node that succeeds reads a value. -/
theorem Node.reads_ok_of_eval {P : Payload α} {inputs : List (ErasedValue α)}
    {e : Array (List (ErasedValue α))} {i : Nat} {n : Node} {v : List (ErasedValue α)}
    (h : n.eval P inputs e i = .ok v) : ∀ r ∈ n.reads, ∃ w, r.read e = .ok w := by
  have key : ∀ {γ : Type} (g : ErasedValue α → Except String γ) (l : List Ref) (ws : List γ),
      l.mapM (fun r => r.read e >>= g) = .ok ws → ∀ r ∈ l, ∃ w, r.read e = .ok w := by
    intro γ g l
    induction l with
    | nil => intro _ _ r hr; simp at hr
    | cons r l ih =>
        intro ws hws r' hr'
        rw [List.mapM_cons] at hws
        obtain ⟨y, hy, hws⟩ := Except.bind_eq_ok_iff.1 hws
        obtain ⟨ys, hys, -⟩ := Except.bind_eq_ok_iff.1 hws
        rcases List.mem_cons.1 hr' with rfl | hr'
        · obtain ⟨w, hw, -⟩ := Except.bind_eq_ok_iff.1 hy
          exact ⟨w, hw⟩
        · exact ih ys hys r' hr'
  cases n with
  | input => intro r hr; simp [Node.reads] at hr
  | const => intro r hr; simp [Node.reads] at hr
  | op o refs =>
      intro r hr
      have hmem : r ∈ refs.toList := Array.mem_toList_iff.2 hr
      obtain ⟨ins, outs, o⟩ := o
      simp only [Node.eval, evalOp] at h
      cases o with
      | custom name shapes output =>
          obtain ⟨t, ht, -⟩ := Except.bind_eq_ok_iff.1 h
          simp only [runCustom] at ht
          split at ht
          · split at ht
            · obtain ⟨ts, hts, -⟩ := Except.bind_eq_ok_iff.1 ht
              rw [Array.mapM_eq_mapM_toList] at hts
              cases hl : refs.toList.mapM (fun r => do ErasedValue.toSomeTensor (← r.read e)) with
              | error => simp [hl, Functor.map, Except.map] at hts
              | ok ws => exact key ErasedValue.toSomeTensor refs.toList ws hl r hmem
            · cases ht
          · simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at ht
      | _ =>
          obtain ⟨vs, -, -, -, hvs, -⟩ := Op.invoke_eq_ok h
          exact key pure refs.toList vs (by simpa using hvs) r hmem

/-- A reference reads `v` exactly where its node's entry holds `v` at its output. -/
theorem Ref.read_eq_ok_iff {β : Type} {e : Array (List β)} {r : Ref} {v : β} :
    r.read e = .ok v ↔ (e[r.node]? >>= (·[r.out]?)) = some v := by
  unfold Ref.read
  cases h : e[r.node]? >>= (·[r.out]?) with
  | none => simp [throw, throwThe, MonadExceptOf.throw]
  | some w => simp [pure, Except.pure]

/-- Reference `r` after inserting at position `j` a copy of node `k`: node `k` is read from the
copy, and the nodes from `j` on are one position later. -/
def Ref.recompute (k j : Nat) (r : Ref) : Ref :=
  if r.node = k then ⟨j, r.out⟩ else if j ≤ r.node then ⟨r.node + 1, r.out⟩ else r

/-- **Rematerialization.** The graph with a copy of node `k` inserted at position `j`, which every
node from `j` on and every output reads instead of node `k`: node `k`'s value is then last used
before `j` and computed again at `j`, instead of kept from `k` to its last use. The nodes from `j`
on move one position later (`Ref.recompute`). A graph without node `k` is unchanged. -/
def Graph.recompute (g : Graph) (k j : Nat) : Graph :=
  match g.nodes[k]? with
  | some c =>
      { nodes := (g.nodes.extract 0 j).push c ++
          (g.nodes.extract j g.nodes.size).map (Node.mapRefs (Ref.recompute k j))
        outputs := g.outputs.map (Ref.recompute k j) }
  | none => g

/-- The payload of `Graph.recompute g k j`: the copy at `j` holds node `k`'s constant and program,
and each later node its own, one position later. -/
def Payload.recompute (P : Payload α) (k j : Nat) : Payload α where
  const? i := if i < j then P.const? i else if i = j then P.const? k else P.const? (i - 1)
  custom? i := if i < j then P.custom? i else if i = j then P.custom? k else P.custom? (i - 1)

/-- Mapping no reference keeps a node. -/
theorem Node.mapRefs_id (n : Node) : n.mapRefs id = n := by
  cases n <;> simp [Node.mapRefs]

/-- **Rematerialization keeps evaluation.** For node `k` before position `j`, at most the number of
nodes, the graph that computes node `k` again at `j` (`Graph.recompute`), with its payload
(`Payload.recompute`), evaluates to `ys` on the inputs exactly where the graph does. -/
theorem Graph.eval_recompute {g : Graph} {P : Payload α} {k j : Nat} (hkj : k < j)
    (hj : j ≤ g.nodes.size) (inputs ys : List (ErasedValue α)) :
    (g.recompute k j).eval (P.recompute k j) inputs = .ok ys ↔ g.eval P inputs = .ok ys := by
  have hk : k < g.nodes.size := by omega
  obtain ⟨c, hc⟩ : ∃ c, g.nodes[k]? = some c := ⟨_, Array.getElem?_eq_getElem hk⟩
  let f := Ref.recompute k j
  let A := g.nodes.toList.take j
  let B := g.nodes.toList.drop j
  have hg : g.nodes.toList = A ++ B := (List.take_append_drop _ _).symm
  have hg' : (g.recompute k j).nodes.toList = A ++ [c] ++ B.map (Node.mapRefs f) := by
    simp [Graph.recompute, hc, Array.toList_extract, List.extract_eq_take_drop, A, B, f]
  have hlenA : A.length = j := by simp [A]; omega
  -- The nodes before `j` run alike.
  have hA : ∀ W, runFrom (Node.eval (P.recompute k j) inputs) #[] A = .ok W ↔
      runFrom (Node.eval P inputs) #[] A = .ok W := by
    refine runFrom_congr A A #[] rfl fun t ht e he x => ?_
    have htj : t < j := by omega
    have := Node.eval_ok_iff_mapRefs (P := P.recompute k j) (Q := P) (inputs := inputs)
      (e := e) (e' := e) (i := e.size) (i' := e.size) (f := id) (n := A[t])
      (by simp [Payload.recompute, he, htj]) (by simp [Payload.recompute, he, htj])
      (fun r _ v => Iff.rfl) x
    rwa [Node.mapRefs_id] at this
  -- The table of the nodes before `j` holds node `k`'s outputs, which the copy computes again.
  have hcopy : ∀ eA, runFrom (Node.eval P inputs) #[] A = .ok eA →
      eA.size = j ∧ ∃ outs, eA[k]? = some outs ∧
        Node.eval (P.recompute k j) inputs eA eA.size c = .ok outs := by
    intro eA heA
    have hsz : eA.size = j := by simpa [hlenA] using (runFrom_prefix _ #[] eA heA).1
    have hAk : A[k]? = some c := by
      simp only [A, List.getElem?_take, hkj, ↓reduceIte, Array.getElem?_toList, hc]
    obtain ⟨pre, outs, hpre, hagree, hstep, hout⟩ := runFrom_step A #[] eA heA k c hAk
    simp only [Array.size_empty, Nat.zero_add] at hpre hstep hout
    refine ⟨hsz, outs, hout, ?_⟩
    have hreads : ∀ r ∈ c.reads, ∀ v, r.read pre = .ok v ↔ (id r).read eA = .ok v := by
      intro r hr v
      obtain ⟨w, hw⟩ := Node.reads_ok_of_eval hstep r hr
      have hlt : r.node < pre.size := Ref.read_lt hw
      simp only [id, Ref.read, hagree r.node hlt]
    have := (Node.eval_ok_iff_mapRefs (P := P) (Q := P.recompute k j) (inputs := inputs)
      (e := pre) (e' := eA) (i := k) (i' := eA.size) (f := id) (n := c)
      (by simp [Payload.recompute, hsz]) (by simp [Payload.recompute, hsz]) hreads outs).1 hstep
    rwa [Node.mapRefs_id] at this
  -- From `j` on, the two tables agree through `f`.
  let R : Array (List (ErasedValue α)) → Array (List (ErasedValue α)) → Prop := fun e e' =>
    j ≤ e.size ∧ e'.size = e.size + 1 ∧ ∀ r v, r.read e = .ok v ↔ (f r).read e' = .ok v
  have hfail : ∀ (e : Array (List (ErasedValue α))) (r : Ref), e.size ≤ r.node →
      ∀ v, r.read e ≠ .ok v := fun e r h v hv => by have := Ref.read_lt hv; omega
  have hpush : ∀ e e' x, R e e' → R (e.push x) (e'.push x) := by
    rintro e e' x ⟨hje, hs, hr⟩
    refine ⟨by simp; omega, by simp [hs], fun r v => ?_⟩
    by_cases hlt : r.node < e.size
    · have hflt : (f r).node < e'.size := by
        simp only [f, Ref.recompute]; split_ifs <;> (try simp) <;> omega
      rw [Ref.read_push hlt, Ref.read_push hflt]
      exact hr r v
    · by_cases heq : r.node = e.size
      · have hf : f r = ⟨e'.size, r.out⟩ := by
          have h₁ : r.node ≠ k := by omega
          have h₂ : j ≤ r.node := by omega
          simp only [f, Ref.recompute, h₁, h₂, ↓reduceIte]
          simp [heq, hs]
        rw [hf, Ref.read_eq_ok_iff, Ref.read_eq_ok_iff]
        simp [heq]
      · have h₁ := hfail (e.push x) r (by simp; omega) v
        have h₂ := hfail (e'.push x) (f r) (by
          simp only [f, Ref.recompute, show r.node ≠ k by omega, show j ≤ r.node by omega,
            ↓reduceIte, Array.size_push]
          omega) v
        simp only [h₁, h₂]
  have hR0 : ∀ eA outs, eA.size = j → eA[k]? = some outs → R eA (eA.push outs) := by
    intro eA outs hsz hko
    refine ⟨by omega, by simp, fun r v => ?_⟩
    by_cases hrk : r.node = k
    · have hf : f r = ⟨eA.size, r.out⟩ := by simp [f, Ref.recompute, hrk, hsz]
      rw [hf, Ref.read_eq_ok_iff, Ref.read_eq_ok_iff]
      simp [hrk, hko]
    · by_cases hrj : j ≤ r.node
      · have h₁ := hfail eA r (by omega) v
        have h₂ := hfail (eA.push outs) (f r) (by
          simp only [f, Ref.recompute, hrk, hrj, ↓reduceIte, Array.size_push]; omega) v
        simp only [h₁, h₂]
      · have hf : f r = r := by simp [f, Ref.recompute, hrk, hrj]
        rw [hf, Ref.read_push (by omega)]
  have hstepB : ∀ eA : Array (List (ErasedValue α)), eA.size = j →
      ∀ t (ht : t < B.length) (e e' : Array (List (ErasedValue α))), R e e' →
        e.size = eA.size + t → ∀ x,
          Node.eval P inputs e e.size B[t] = .ok x ↔
            Node.eval (P.recompute k j) inputs e' e'.size
              ((B.map (Node.mapRefs f))[t]'(by simpa using ht)) = .ok x := by
    intro eA hsz t ht e e' hR he x
    obtain ⟨hje, hs, hr⟩ := hR
    simp only [List.getElem_map]
    have h₁ : ¬ e.size + 1 < j := by omega
    have h₂ : e.size + 1 ≠ j := by omega
    exact Node.eval_ok_iff_mapRefs
      (by simp only [Payload.recompute, h₁, h₂, ↓reduceIte, hs, Nat.add_sub_cancel])
      (by simp only [Payload.recompute, h₁, h₂, ↓reduceIte, hs, Nat.add_sub_cancel])
      (fun r _ v => hr r v) x
  have houts : ∀ W W', R W W' → ∀ ys,
      g.outputs.toList.mapM (·.read W) = .ok ys ↔
        (g.outputs.map f).toList.mapM (·.read W') = .ok ys := by
    intro W W' hR ys
    rw [Array.toList_map, List.mapM_map]
    exact mapM_ok_iff_of_forall (fun r _ v => hR.2.2 r v) ys
  have hout' : (g.recompute k j).outputs = g.outputs.map f := by
    simp [Graph.recompute, hc, f]
  simp only [Graph.eval, Graph.run, hg, hg', hout', runFrom_append]
  constructor
  · intro h
    obtain ⟨W', hW', hys⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨e₁, he₁, hW'⟩ := Except.bind_eq_ok_iff.1 hW'
    obtain ⟨eA, heA, he₁⟩ := Except.bind_eq_ok_iff.1 he₁
    have heA' := (hA eA).1 heA
    obtain ⟨hsz, outs, hko, hc'⟩ := hcopy eA heA'
    rw [runFrom_singleton hc'] at he₁
    obtain rfl := (Except.ok.inj he₁)
    rw [← Array.push_eq_append] at hW'
    obtain ⟨W, hW, hRW⟩ := (runFrom_sim R hpush B (B.map (Node.mapRefs f)) (by simp) eA
      (eA.push outs) (hR0 eA outs hsz hko) (hstepB eA hsz)).2 W' hW'
    exact Except.bind_eq_ok_iff.2 ⟨W, Except.bind_eq_ok_iff.2 ⟨eA, heA', hW⟩,
      (houts W W' hRW ys).2 hys⟩
  · intro h
    obtain ⟨W, hW, hys⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨eA, heA, hW⟩ := Except.bind_eq_ok_iff.1 hW
    obtain ⟨hsz, outs, hko, hc'⟩ := hcopy eA heA
    obtain ⟨W', hW', hRW⟩ := (runFrom_sim R hpush B (B.map (Node.mapRefs f)) (by simp) eA
      (eA.push outs) (hR0 eA outs hsz hko) (hstepB eA hsz)).1 W hW
    refine Except.bind_eq_ok_iff.2 ⟨W', Except.bind_eq_ok_iff.2 ⟨eA.push outs,
      Except.bind_eq_ok_iff.2 ⟨eA, (hA eA).2 heA, ?_⟩, hW'⟩, (houts W W' hRW ys).1 hys⟩
    rw [runFrom_singleton hc', Array.push_eq_append]

end Recompute

end TorchLean.IR
