/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Allowed

/-!
# What the nodes of an allowed trace hold

A trace a lowered graph allows (`graphAllowed`) holds every node's outputs. This module reads them
one node at a time:

* `allowed_op_run`: an operator node's references read in the trace, and its outputs lie within the
  words of a choice admitted at the node of a result its operator returns at that choice on those
  values;
* `allowed_const_entry`: a constant node's entry is the payload's constant read at its port;
* `runSpec_entry_prefix`: the entry of a step of any relational run, with the entries before it.

`inputsOf`, `outputsAt` and `outputsOf` are the values a node reads, those it returns and those the
graph returns. `near_real` and `near_zero_binary` say when outputs near others are those outputs.
-/

@[expose] public section

namespace TorchLean.IR

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

/-! ## Entries of a relational run -/

section Run

variable {S β : Type}

/-- **The entry of step `j` of a relational run**, with the entries before it: what the step allows
at its id from a prefix of the run that agrees with it below its size. -/
theorem runSpec_entry_prefix {step : Nat → S → FloatLib.Numerics.Refine.Spec (Array (List β))
      (List β)} :
    ∀ {steps : List S} {e v : Array (List β)}, runSpec step steps e v →
      ∀ j (hj : j < steps.length), ∃ pre vs, pre.size = e.size + j ∧
        (∀ k, k < pre.size → v[k]? = pre[k]?) ∧ step (e.size + j) steps[j] pre vs ∧
          v[e.size + j]? = some vs
  | [], _, _, _, j, hj => absurd hj (by simp)
  | n :: rest, e, v, ⟨vs, hvs, hrest⟩, 0, _ =>
      ⟨e, vs, rfl, fun k hk => by
          rw [runSpec_prefix hrest k (by simp; omega), Array.getElem?_push_lt hk,
            Array.getElem?_eq_getElem hk],
        hvs, by rw [Nat.add_zero, runSpec_prefix hrest e.size (by simp), Array.getElem?_push_size]⟩
  | n :: rest, e, v, ⟨vs, _, hrest⟩, j + 1, hj => by
      obtain ⟨pre, ws, hp, hagree, hw, hv⟩ := runSpec_entry_prefix hrest j (by simpa using hj)
      refine ⟨pre, ws, by rw [hp, Array.size_push]; omega, hagree, ?_, ?_⟩
      · simpa [Array.size_push, Nat.add_assoc, Nat.add_comm 1 j] using hw
      · simpa [Array.size_push, Nat.add_assoc, Nat.add_comm 1 j] using hv

end Run

/-- Reading references from a prefix of the outputs that agrees with them below its size reads the
same values, where the reads from the prefix succeed. -/
theorem mapM_read_of_prefix {β : Type} {refs : List Ref} {pre t : Array (List β)}
    (hagree : ∀ k, k < pre.size → t[k]? = pre[k]?) {xs : List β}
    (h : refs.mapM (·.read pre) = .ok xs) : refs.mapM (·.read t) = .ok xs := by
  induction refs generalizing xs with
  | nil => simpa using h
  | cons r rest ih =>
      simp only [List.mapM_cons, bind, Except.bind] at h ⊢
      have hr : r.read t = r.read pre := by
        unfold Ref.read
        cases hp : pre[r.node]? with
        | none =>
            unfold Ref.read at h
            simp only [hp, Option.bind_eq_bind, Option.bind_none] at h
            exact absurd h (by simp [throw, throwThe, MonadExceptOf.throw])
        | some vs =>
            have hk : r.node < pre.size := by
              rcases Array.getElem?_eq_some_iff.mp hp with ⟨hk, -⟩
              exact hk
            rw [hagree _ hk, hp]
      rw [hr]
      cases hread : r.read pre with
      | error e => rw [hread] at h; cases h
      | ok x =>
          rw [hread] at h
          cases hrest : rest.mapM (·.read pre) with
          | error e => rw [hrest] at h; cases h
          | ok ys =>
              rw [hrest] at h
              rw [ih hrest]
              exact h

/-- The value at position `k` of references read in an allowed order is the read of the `k`-th
reference. -/
theorem mapM_read_getElem {β : Type} {t : Array (List β)} :
    ∀ {refs : List Ref} {xs : List β}, refs.mapM (fun r : Ref => r.read t) = .ok xs →
      ∀ k (hk : k < refs.length), ∃ x, xs[k]? = some x ∧ refs[k].read t = .ok x
  | [], _, _, k, hk => absurd hk (by simp)
  | r :: rest, xs, h, k, hk => by
      simp only [List.mapM_cons, bind, Except.bind] at h
      cases hr : r.read t with
      | error e => simp [hr] at h
      | ok x =>
          cases hrest : rest.mapM (fun r : Ref => r.read t) with
          | error e => simp [hr, hrest] at h
          | ok ys =>
              simp only [hr, hrest, pure, Except.pure, Except.ok.injEq] at h
              subst h
              cases k with
              | zero => exact ⟨x, rfl, hr⟩
              | succ k =>
                  obtain ⟨y, hy, hry⟩ := mapM_read_getElem hrest k (by simpa using hk)
                  exact ⟨y, by simpa using hy, by simpa using hry⟩

/-- A value a reference reads in a trace is a value of the trace. -/
theorem mem_of_read {β : Type} {t : Array (List β)} {r : Ref} {v : β} (h : r.read t = .ok v) :
    ∃ l ∈ t, v ∈ l := by
  unfold Ref.read at h
  cases hl : t[r.node]? with
  | none => simp [hl, throw, throwThe, MonadExceptOf.throw] at h
  | some l =>
    cases hv : l[r.out]? with
    | none => simp [hl, hv, throw, throwThe, MonadExceptOf.throw] at h
    | some w =>
      simp only [hl, Option.bind_eq_bind, Option.bind_some, hv, pure, Except.pure,
        Except.ok.injEq] at h
      exact ⟨l, Array.mem_of_getElem? hl, h ▸ List.mem_of_getElem? hv⟩

/-- The values a list of references reads in a trace are values of the trace. -/
theorem mem_of_mapM_read {β : Type} {t : Array (List β)} : ∀ {rs : List Ref} {vs : List β},
    rs.mapM (fun r : Ref => r.read t) = .ok vs → ∀ v ∈ vs, ∃ l ∈ t, v ∈ l
  | [], vs, h, v, hv => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      simp [← h] at hv
  | r :: rs, vs, h, v, hv => by
      rw [List.mapM_cons] at h
      obtain ⟨w, hw, h⟩ := Except.bind_eq_ok_iff.1 h
      obtain ⟨ws, hws, h⟩ := Except.bind_eq_ok_iff.1 h
      simp only [pure, Except.pure, Except.ok.injEq] at h
      rcases List.mem_cons.1 (h ▸ hv) with rfl | hv
      · exact mem_of_read hw
      · exact mem_of_mapM_read hws v hv

/-! ## The values a node reads and returns -/

section Values

variable {α : Type} [Storage α]

/-- The values a node's references read in a trace, none where a read fails. -/
def inputsOf (refs : Array Ref) (t : Array (List (ErasedValue α))) : List (ErasedValue α) :=
  ((refs.toList.mapM (fun r : Ref => r.read t)).toOption).getD []

/-- The outputs of node `i` in a trace, none past its end. -/
def outputsAt (t : Array (List (ErasedValue α))) (i : Nat) : List (ErasedValue α) :=
  (t[i]?).getD []

/-- The values a graph's outputs read in a trace. -/
def outputsOf (g : LoweredGraph α) (t : Array (List (ErasedValue α))) :
    Option (List (ErasedValue α)) :=
  (g.graph.outputs.toList.mapM (fun r : Ref => r.read t)).toOption

end Values

/-- At `ℝ`, outputs within some number of words of others are those outputs. -/
theorem near_real {k : Nat} {vs ws : List (ErasedValue ℝ)} (h : Stored.near k vs ws) :
    vs = ws :=
  Entries.forall₂_eq_iff.1 h

/-- At a configured binary format, outputs within zero words of others are those outputs. -/
theorem near_zero_binary {f : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat}
    {vs ws : List (ErasedValue (Binary.Scalar f))} (h : Stored.near 0 vs ws) : vs = ws :=
  have hinj {a b : Binary.Scalar f} (hab : Stored.Within 0 a b) : a = b :=
    FloatLib.Floats.ExecFloat.Binary.toModel_inj.1
      ((FloatLib.Numerics.Refine.Arithmetic.within_zero_steps
        (A := FloatLib.Floats.Formats.BinaryInterchange.Model.arithmetic f)).1 hab)
  Entries.forall₂_eq_iff.1 (List.Forall₂.imp (fun _ _ => Entries.mono fun _ _ => hinj) h)

/-! ## Operator and constant nodes of allowed traces -/

section Ops

variable {α : Type} [Storage α]

/-- Whether an operator is a custom one, whose outputs a graph's payload gives. -/
def isCustom : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .custom .. => true
  | _, _, _ => false

end Ops

section Runs

variable {α : Type} [Storage α] [Context α] [Stored α]

/-- **An operator node of an allowed trace returns what its operator allows**, where it is no custom
operation: its references read
in the trace, and its outputs lie within the words of a choice admitted at the node of a result its
operator returns at that choice (`atChoice`, the run at a choice where it returns its run,
`atChoice_iff_invokeAt`), on the values they read. -/
theorem allowed_op_run {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    {a : Inputs (α := α) g.graph} {t : Array (List (ErasedValue α))} (h : graphAllowed g C a t)
    (n : Fin g.graph.nodes.size) {ins outs : List Port} {op : Op ins outs} {refs : Array Ref}
    (hn : g.graph.nodes[n] = .op ⟨ins, outs, op⟩ refs) (hc : isCustom op = false) :
    refs.toList.mapM (fun r : Ref => r.read t) = .ok (inputsOf refs t) ∧
      ∃ c ys', C n c ∧ (atChoice Stored.binary? c).allows op (inputsOf refs t) ys' ∧
        Stored.near c.steps ((t[n.val]?).getD []) ys' := by
  obtain ⟨ht, -⟩ := h
  obtain ⟨pre, vs, hsize, hagree, hstep, hv⟩ :=
    runSpec_entry_prefix ht n.val (by simp)
  simp only [Array.size_empty, Nat.zero_add, Array.getElem_toList] at hsize hstep hv
  rw [Fin.getElem_fin] at hn
  rw [hn] at hstep
  have hne (name : String) (shapes : List Shape) (output : Shape)
      (hins : ins = shapes.map Port.value)
      (heq : HEq (⟨outs, op⟩ : Σ outs, Op ins outs)
        (⟨[Port.value output], Op.custom name shapes output⟩ :
          Σ outs, Op (shapes.map Port.value) outs)) : False := by
    subst hins
    have h2 := congrArg (fun x : Σ outs, Op (shapes.map Port.value) outs => isCustom x.2)
      (eq_of_heq heq)
    dsimp only at h2
    rw [h2] at hc
    exact absurd hc (by simp [isCustom])
  rw [Node.spec.eq_2 _ _ _ _ _ _ _ _ hne] at hstep
  have hspec : ∃ xs, refs.toList.mapM (fun r : Ref => r.read pre) = .ok xs ∧
      graphSemantics C n.val op xs vs := hstep
  obtain ⟨xs, hxs, c, hcC, ys', hrun, hnear⟩ := hspec
  have hin : inputsOf refs t = xs := by
    simp only [inputsOf, mapM_read_of_prefix hagree hxs, Except.toOption, Option.getD_some]
  have hidx : choiceAt C n.val = C n := by
    funext c
    simp only [choiceAt, n.isLt, ↓reduceDIte]
  refine ⟨by rw [hin]; exact mapM_read_of_prefix hagree hxs, c, ys', ?_, ?_, ?_⟩
  · rw [← hidx]; exact hcC
  · rw [hin]
    exact hrun
  · simp only [hv, Option.getD_some]
    exact hnear

/-- **A constant node's entry in an allowed trace** is the payload's constant read at the node's
port. -/
theorem allowed_const_entry {g : LoweredGraph α} {C : Fin g.graph.nodes.size → Op.Choice → Prop}
    {a : Inputs (α := α) g.graph} {t : Array (List (ErasedValue α))} (h : graphAllowed g C a t)
    (j : Fin g.graph.nodes.size) {p : Port} (hj : g.graph.nodes[j] = .const p)
    {v : ErasedValue α} (hv : g.payload.const? j.val = some v) :
    ∃ x, p.read v = .ok x ∧ t[j.val]? = some [⟨p, x⟩] := by
  obtain ⟨ht, -⟩ := h
  obtain ⟨pre, vs, -, -, hstep, hvs⟩ :=
    runSpec_entry_prefix ht j.val (by simp)
  simp only [Array.size_empty, Nat.zero_add, Array.getElem_toList] at hstep hvs
  rw [Fin.getElem_fin] at hj
  rw [hj, Node.spec.eq_3 _ _ _ _ _ (fun _ _ _ _ e => by cases e) (fun _ _ _ _ e => by cases e)]
    at hstep
  simp only [Node.eval, hv] at hstep
  cases hread : p.read v with
  | error e => simp [hread, bind, Except.bind] at hstep
  | ok x =>
      simp only [hread, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hstep
      exact ⟨x, rfl, hstep ▸ hvs⟩

end Runs

end TorchLean.IR
