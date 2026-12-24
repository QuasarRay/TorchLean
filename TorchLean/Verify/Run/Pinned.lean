/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Function
public import TorchLean.Verify.Run.Nodes
public import TorchLean.Verify.Run.Settings

/-!
# Runs under pinned choices

When the choices admitted at every node of a lowered graph pin the node to its run (`Pins`: no
shortcut, partial sums in the result's format, no fused product, no entry moved, the operator as it
is), the only trace the graph allows on an input is the evaluator's run (`graphAllowed_run`). So a
fact about every allowed run of a Lean function's graph is one about the function's values:

* `TensorFunction.trace_of_allowed`: on a graph that reads one input (`readsOne`), an allowed
  trace is the evaluator's trace on the input the run reads, whatever else the input list holds;
* `runsOwn`: whether a node runs its operator's own orders and passes its check, as every node of a
  recorded function does; every choice that sets no other order there pins it
  (`pins_of_runsOwn`), the empty one among them (`pins_empty`).
-/

@[expose] public section

namespace TorchLean.IR

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

variable {α : Type} [Storage α] [Context α] [Stored α]

/-! ## Pinned choices allow only the run -/

/-- **A choice that pins node `i` of a lowered graph to its run**: it takes no shortcut, keeps
partial sums in the result's format and fuses no product (`Shortcut.Runs`), lets no output entry
move (`steps = 0`), and keeps the node's operator as it is, an operator that passes `Op.check`. -/
def Pins (g : LoweredGraph α) (i : Fin g.graph.nodes.size) (c : Op.Choice) : Prop :=
  Shortcut.Runs c ∧ c.steps = 0 ∧ atGraphOp g i fun op => op.withChoice c = op ∧ op.check = .ok ()

/-- **Under choices that pin every node to its run, a trace a lowered graph allows is its run**,
at a scalar whose outputs within zero words of others are those outputs. -/
theorem graphAllowed_run (hnear : ∀ vs ws : List (ErasedValue α), Stored.near 0 vs ws → vs = ws)
    {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    (hC : ∀ i c, C i c → Pins g i c) {a : Inputs (α := α) g.graph}
    {t : Array (List (ErasedValue α))} (h : graphAllowed g C a t) :
    g.graph.run g.payload a.1 = .ok t := by
  rw [← Graph.traces_invokeSpec]
  refine runSpec_mono_at _ (fun j hj pre vs hv => ?_) h.1
  simp only [Array.size_empty, Nat.zero_add, Array.length_toList] at hj hv ⊢
  have hnode : g.graph.nodes.toList[j] = g.graph.nodes[(⟨j, hj⟩ : Fin _)] :=
    Array.getElem_toList (h := hj)
  rw [hnode] at hv ⊢
  have hpin : ∀ c, choiceAt C j c → Shortcut.Runs c ∧ c.steps = 0 ∧
      atGraphOp g ⟨j, hj⟩ fun op => op.withChoice c = op ∧ op.check = .ok () :=
    fun c hc => hC ⟨j, hj⟩ c (by simpa [choiceAt, hj] using hc)
  unfold atGraphOp at hpin
  revert hv hpin
  generalize g.graph.nodes[(⟨j, hj⟩ : Fin _)] = n
  intro hv hpin
  rcases n with ⟨k, p⟩ | p | ⟨⟨ins, outs, f⟩, refs⟩
  · exact hv
  · exact hv
  · simp only at hpin
    by_cases hcus : ∃ (name : String) (shapes : List Shape) (output : Shape),
        ins = shapes.map Port.value ∧ HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
          (⟨[Port.value output], Op.custom name shapes output⟩ :
            Σ outs, Op (shapes.map Port.value) outs)
    · obtain ⟨name, shapes, output, rfl, heq⟩ := hcus
      obtain ⟨rfl, hf⟩ := Sigma.mk.inj_iff.1 (eq_of_heq heq)
      cases eq_of_heq hf
      exact hv
    · have hne (name : String) (shapes : List Shape) (output : Shape)
          (hins : ins = shapes.map Port.value)
          (heq : HEq (⟨outs, f⟩ : Σ outs, Op ins outs)
            (⟨[Port.value output], Op.custom name shapes output⟩ :
              Σ outs, Op (shapes.map Port.value) outs)) : False :=
        hcus ⟨name, shapes, output, hins, heq⟩
      rw [Node.spec.eq_2 _ _ _ _ _ _ _ _ hne] at hv ⊢
      obtain ⟨xs, hr, c, hc, ys', hrun, hnr⟩ := hv
      refine ⟨xs, hr, ?_⟩
      obtain ⟨hruns, hsteps, hkeep, hcheck⟩ := hpin c hc
      have hys : vs = ys' := hnear _ _ (hsteps ▸ hnr)
      subst hys
      have hat := (atChoice_iff_invokeAt hruns).1 hrun
      rw [Op.invokeAt_eq_invoke (by rw [hkeep]; exact hcheck), hkeep] at hat
      exact hat

/-- Steps that agree on the steps of a run give the same run, errors included. -/
theorem runFrom_ext {S β : Type}
    {step step' : Array (List β) → Nat → S → Except String (List β)} :
    ∀ (l : List S) (earlier : Array (List β)),
      (∀ n ∈ l, ∀ e i, step e i n = step' e i n) → runFrom step earlier l = runFrom step' earlier l
  | [], _, _ => rfl
  | n :: l, earlier, h => by
      rw [runFrom_cons, runFrom_cons, h n List.mem_cons_self]
      cases step' earlier earlier.size n with
      | error => rfl
      | ok x => exact runFrom_ext l _ fun n' hn' => h n' (List.mem_cons_of_mem _ hn')

/-- **A graph reads its inputs only at its input nodes**: two lists of inputs that agree at every
index an input node reads give the same run. -/
theorem run_congr_inputs {g : Graph} (payload : Payload α) {xs ys : List (ErasedValue α)}
    (h : ∀ k p, Node.input k p ∈ g.nodes.toList → xs[k]? = ys[k]?) :
    g.run payload xs = g.run payload ys := by
  unfold Graph.run
  refine runFrom_ext _ _ fun n hn e i => ?_
  cases n with
  | input k p => simp only [Node.eval, h k p hn]
  | const _ | op _ _ => rfl

/-! ## Functions of one input -/

/-- **How many inputs a graph reads**: one more than the largest index an input node reads, `0`
for a graph without an input node. -/
def inputCount (g : Graph) : ℕ :=
  ((g.nodes.toList.filterMap fun | .input k _ => some (k + 1) | _ => none).max?).getD 0

/-- **Whether a graph reads one input, at the value port of shape `σ`**: every input node reads
input `0` there, and some input node does. -/
def readsOne (g : Graph) (σ : Shape) : Bool :=
  g.nodes.toList.all (fun | .input k p => k == 0 && p == .value σ | _ => true) &&
    g.nodes.toList.any (fun | .input k p => k == 0 && p == .value σ | _ => false)

/-- The largest entry of a list of ones, with one at least, is `1`. -/
private theorem max?_getD_of_ones {l : List ℕ} (hones : ∀ m ∈ l, m = 1) (hmem : 1 ∈ l) :
    l.max?.getD 0 = 1 := by
  rcases hm : l.max? with _ | m
  · rw [List.max?_eq_none_iff] at hm
    subst hm
    simp at hmem
  · exact hones m (List.max?_mem hm)

/-- A graph that reads one input reads one: its `inputCount` is `1`. -/
theorem inputCount_of_readsOne {g : Graph} {σ : Shape} (h : readsOne g σ = true) :
    inputCount g = 1 := by
  simp only [readsOne, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at h
  obtain ⟨hall, n0, hn0, hfirst⟩ := h
  have hones : ∀ m ∈ g.nodes.toList.filterMap (fun | .input k _ => some (k + 1) | _ => none),
      m = 1 := by
    intro m hm
    obtain ⟨n, hn, hnm⟩ := List.mem_filterMap.1 hm
    have := hall n hn
    rcases n with ⟨k, p⟩ | _ | _ <;> simp_all
  have hmem : 1 ∈ g.nodes.toList.filterMap (fun | .input k _ => some (k + 1) | _ => none) := by
    refine List.mem_filterMap.2 ⟨n0, hn0, ?_⟩
    rcases n0 with ⟨k, p⟩ | _ | _ <;> simp_all
  exact max?_getD_of_ones hones hmem

namespace TensorFunction

variable {σ τ : Shape} (F : TensorFunction α σ τ)

/-- **An input of a graph that reads one input holds a tensor of its shape** (`readsOne`), and the
graph runs on it to the evaluator's trace on that tensor. The input list may hold more than that
input. -/
theorem exists_run_input (hone : readsOne F.graph.graph σ = true)
    (a : Inputs (α := α) F.graph.graph) :
    ∃ x, a.1.take (inputCount F.graph.graph) = [⟨.value σ, x⟩] ∧
      F.graph.graph.run F.graph.payload a.1 = .ok (F.trace x) := by
  have hcount := inputCount_of_readsOne hone
  simp only [readsOne, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at hone
  obtain ⟨hall, n0, hn0, hfirst⟩ := hone
  have hreads := List.all_eq_true.1 a.2 n0 hn0
  rcases n0 with ⟨k, p⟩ | _ | _ <;>
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.false_eq_true] at hfirst
  obtain ⟨rfl, rfl⟩ := hfirst
  simp only at hreads
  rcases hv : a.1[0]? with _ | ⟨⟨q, x⟩⟩
  · simp [hv] at hreads
  · rw [hv] at hreads
    by_cases hq : q = .value σ
    · subst hq
      refine ⟨x, ?_, (run_congr_inputs _ fun k p hk => ?_).trans (F.run_trace x)⟩
      · rw [hcount]
        rcases hl : a.1 with _ | ⟨v, rest⟩
        · simp [hl] at hv
        · simp only [hl, List.getElem?_cons_zero, Option.some.injEq] at hv
          simp [hv]
      · have := hall _ hk
        simp only [Bool.and_eq_true, beq_iff_eq] at this
        obtain ⟨rfl, -⟩ := this
        simpa using hv
    · simp [Port.read, hq, throw, throwThe, MonadExceptOf.throw, Except.isOk, Except.toBool]
        at hreads

/-- **Under choices that pin every node to its run, a trace the graph of a function allows is the
evaluator's trace on the input it reads**, where the graph reads one input (`readsOne`), at a
scalar whose outputs within zero words of others are those outputs. -/
theorem trace_of_allowed (hnear : ∀ vs ws : List (ErasedValue α), Stored.near 0 vs ws → vs = ws)
    (hone : readsOne F.graph.graph σ = true) {C : Fin F.graph.graph.nodes.size → Op.Choice → Prop}
    (hC : ∀ n c, C n c → Pins F.graph n c) {a : Inputs (α := α) F.graph.graph}
    {t : Array (List (ErasedValue α))} (h : graphAllowed F.graph C a t) :
    ∃ x, a.1.take (inputCount F.graph.graph) = [⟨.value σ, x⟩] ∧ t = F.trace x := by
  obtain ⟨x, hx, hrun⟩ := F.exists_run_input hone a
  exact ⟨x, hx, Except.ok.inj
    ((graphAllowed_run hnear hC h).symm.trans hrun)⟩

/-- The outputs of the evaluator's trace are the function's value. -/
theorem outputsOf_trace (x : Tensor α σ) :
    outputsOf F.graph (F.trace x) = some [⟨.value τ, F.run x⟩] := by
  simp only [outputsOf, F.outputs_trace x]
  rfl

end TensorFunction

/-! ## Nodes that run their own orders -/

/-- **Whether node `i` of a lowered graph runs its operator's own orders**: every order a left
fold, every schedule two passes, and an operator that passes `Op.check`. -/
def runsOwn (g : LoweredGraph α) (i : Fin g.graph.nodes.size) : Bool :=
  match g.graph.nodes[i] with
  | .op ⟨_, _, op⟩ _ => op.orders.all (·.2 == .leftFold) &&
      op.schedules.all (·.2 == .twoPass) && op.check.isOk
  | _ => true

/-- A map of the values at an operator's sites that sends each to the value every site has keeps
them. -/
private theorem map_sites_eq {β : Type} {sites : List (String × β)} {v : β}
    {f : String → β → β} (hown : ∀ q ∈ sites, q.2 = v)
    (hnew : ∀ q ∈ sites.map (fun q => (q.1, f q.1 q.2)), q.2 = v) :
    sites.map (fun q => (q.1, f q.1 q.2)) = sites := by
  conv_rhs => rw [← List.map_id sites]
  refine List.map_congr_left fun q hq => ?_
  have h2 := hnew (q.1, f q.1 q.2) (List.mem_map_of_mem hq)
  exact Prod.ext rfl (h2.trans (hown q hq).symm)

omit [Context α] [Stored α] in
/-- **A node that runs its operator's own orders is pinned by every choice that sets none other**:
at a node where `runsOwn` holds, a choice that takes no shortcut, keeps partial sums in the
result's format, fuses no product and lets no entry move, and that runs every order site in the
left fold and every schedule site in two passes. -/
theorem pins_of_runsOwn {g : LoweredGraph α} {i : Fin g.graph.nodes.size} {c : Op.Choice}
    (hown : runsOwn g i = true) (hruns : Shortcut.Runs c) (hsteps : c.steps = 0)
    (hsites : atGraphOp g i fun op => (∀ q ∈ (op.withChoice c).orders, q.2 = .leftFold) ∧
      ∀ q ∈ (op.withChoice c).schedules, q.2 = .twoPass) : Pins g i c := by
  refine ⟨hruns, hsteps, ?_⟩
  unfold runsOwn at hown
  unfold atGraphOp at hsites ⊢
  rcases hn : g.graph.nodes[i] with _ | _ | ⟨⟨ins, outs, op⟩, refs⟩
  · trivial
  · trivial
  · simp only [hn] at hsites hown ⊢
    simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hown
    obtain ⟨⟨hord, hsch⟩, hcheck⟩ := hown
    obtain ⟨ho, ha⟩ := hsites
    refine ⟨Op.withChoice_eq_self_iff.2 ⟨?_, ?_⟩, ?_⟩
    · rw [orders_withChoice] at ho ⊢
      exact map_sites_eq (f := fun s o => (c.orders.lookup s).getD o) hord ho
    · rw [schedules_withChoice] at ha ⊢
      exact map_sites_eq (f := fun s σ => (c.schedules.lookup s).getD σ) hsch ha
    · revert hcheck
      cases op.check with
      | ok u => intro; rfl
      | error e => intro h; cases h

omit [Context α] [Stored α] in
/-- The empty choice pins a node that runs its operator's own orders. -/
theorem pins_empty {g : LoweredGraph α} {i : Fin g.graph.nodes.size} (hown : runsOwn g i = true) :
    Pins g i {} := by
  refine pins_of_runsOwn hown ⟨rfl, fun _ _ => List.not_mem_nil⟩ rfl ?_
  unfold runsOwn at hown
  unfold atGraphOp
  split <;> simp_all [Op.withChoice_empty] ; exact hown.1

end TorchLean.IR
