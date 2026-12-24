/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.GraphOps
public import TorchLean.NN.Program.Ops.Pure
public import TorchLean.NN.TypedGraph.WithData

/-!
# A recorded graph computes the value of the pure run

A builder of the typed graph (`TypedGraph.GraphM.WithData`) records a program once, without its
inputs; the pure interpreter with a random stream (`Ops.Stream Id`) runs it on given inputs. This
module relates the two runs of one program, so that the value of a graph the builder records is the
value the pure run returns.

- `Pack.sigmas`: the entries of a pack as a list of indices and entries, in order.
- `Denotes x d st v t`: in the graph of the builder state `st`, evaluated at the inputs `x` and the
  data `d`, the variable `v` holds the tensor `t`.
- `Keeps st st'`: at every input and datum, the evaluation of the graph of `st` is a prefix of that
  of `st'`, so every variable keeps its tensor (`Keeps.denotes`).
- `Lowers R P b a`: from every state that satisfies `P`, wherever the builder `b` records, the pure
  run `a` started at the builder's random counter returns a result related by `R` to the builder's
  result in the state it ends in, the graph only grows (`Keeps`), and the two counters end equal.
  Its rules are those of the programs: `pure`, `bind`, `map`, `frame` (a fact of the start state
  that the graph's growth keeps), `const`, `apply` and `opsApply` (an operator whose value inputs
  hold the pure run's tensors, applied directly or through `Ops.apply`), `applyRandom` (the two runs
  draw the same key at the same counter) and `weaken`. There is no rule yet for a composite such as
  `nn.Sequential.comp` or a layer with state, so `Program.Lowers` is proved for one-operator layers
  (`Program.Lowers.op`).
- `lower_forward`: a builder that `Lowers` a pure run, started from the state whose input variables
  hold the inputs, lowers to a graph whose forward is the pure run's value.

The relation is proved program by program from the rules, by unfolding the program at both
interpreters: a program is a function of an interpreter, and Lean states no theorem about every
such function at once. `Program.Lowers` and `Program.lowerToTypedGraph_forward` state it for a
whole `Program`.
-/

@[expose] public section

namespace TorchLean

namespace Pack

variable {ι : Type} {F : ι → Type}

/-- The entries of a pack with their indices, in order. -/
def sigmas : {ss : List ι} → Pack F ss → List (Σ i, F i)
  | [], .nil => []
  | _ :: _, .cons x xs => ⟨_, x⟩ :: sigmas xs

/-- A pack has one entry per index. -/
@[simp] theorem length_sigmas : {ss : List ι} → (xs : Pack F ss) → (sigmas xs).length = ss.length
  | [], .nil => rfl
  | _ :: _, .cons _ xs => by simp [sigmas, length_sigmas xs]

/-- A cast along an equality of the index lists keeps the entries. -/
theorem sigmas_cast {ss₁ ss₂ : List ι} (h : ss₁ = ss₂) (xs : Pack F ss₁) :
    sigmas (cast h xs) = sigmas xs := by
  subst h
  rfl

/-- Appending an entry appends it to the entries. -/
theorem sigmas_snoc {τ : ι} : {ss : List ι} → (xs : Pack F ss) → (x : F τ) →
    sigmas (snoc xs x) = sigmas xs ++ [⟨τ, x⟩]
  | [], .nil, _ => rfl
  | _ :: _, .cons y ys, x => by
    simp only [snoc, sigmas, sigmas_snoc ys x, List.cons_append]

/-- Entry `i` of the entries is the index and the entry of the pack at `i`. -/
theorem getElem?_sigmas : {ss : List ι} → (xs : Pack F ss) → (i : Fin ss.length) →
    (sigmas xs)[i.val]? = some ⟨ss.get i, xs.get i⟩
  | [], .nil, i => nomatch i
  | _ :: _, .cons _ _, ⟨0, _⟩ => rfl
  | _ :: _, .cons _ xs, ⟨i + 1, hi⟩ => by
    simp only [sigmas, List.getElem?_cons_succ]
    exact getElem?_sigmas xs ⟨i, Nat.lt_of_succ_lt_succ hi⟩

end Pack

namespace TypedGraph.GraphM

open Tape

variable {α Δ : Type} [Storage α] {Γ : List Shape}

/-- In the graph of `st`, evaluated at the inputs `x` and the data `d`, the variable `v` holds the
tensor `t`: entry `v.id` of the evaluated context is `t`, at the shape `s`. -/
def Denotes (x : TensorPack α Γ) (d : Δ) (st : StateWith α Δ Γ) {s : Shape} (v : Var s)
    (t : Tensor α s) : Prop :=
  (Pack.sigmas (st.data.eval x d))[v.id]? = some ⟨s, t⟩

/-- At every input and datum, the evaluation of the graph of `st` is a prefix of that of `st'`. -/
def Keeps (st st' : StateWith α Δ Γ) : Prop :=
  ∀ (x : TensorPack α Γ) (d : Δ),
    Pack.sigmas (st.data.eval x d) <+: Pack.sigmas (st'.data.eval x d)

/-- Every graph keeps itself. -/
theorem Keeps.refl (st : StateWith α Δ Γ) : Keeps st st := fun _ _ => List.prefix_refl _

/-- Keeping is transitive. -/
theorem Keeps.trans {st st' st'' : StateWith α Δ Γ} (h : Keeps st st') (h' : Keeps st' st'') :
    Keeps st st'' := fun x d => (h x d).trans (h' x d)

/-- A variable keeps its tensor in a graph that keeps the evaluation of the first. -/
theorem Keeps.denotes {st st' : StateWith α Δ Γ} (h : Keeps st st') {x : TensorPack α Γ} {d : Δ}
    {s : Shape} {v : Var s} {t : Tensor α s} (hv : Denotes x d st v t) : Denotes x d st' v t := by
  unfold Denotes at hv ⊢
  have hlt : v.id < (Pack.sigmas (st.data.eval x d)).length := by
    by_contra hge
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hv
    cases hv
  obtain ⟨rest, hrest⟩ := h x d
  rw [← hrest, List.getElem?_append_left hlt]
  exact hv

/-- The evaluation of a graph with one more node is that of the graph with the node's value
after it. -/
theorem sigmas_eval_snoc {ss : SnocList Shape} {τ : Shape} (g : GraphData α Δ Γ ss)
    (node : NodeData α Δ (Γ ++ ss) τ) (x : TensorPack α Γ) (d : Δ) :
    Pack.sigmas ((GraphData.snoc g node).eval x d) =
      Pack.sigmas (g.eval x d) ++ [⟨τ, node.forward (g.eval x d) d⟩] := by
  show Pack.sigmas (Pack.cast (SnocList.append_toList_snoc Γ ss τ)
    (Pack.snoc (g.eval x d) (node.forward (g.eval x d) d))) = _
  rw [Pack.sigmas_cast, Pack.sigmas_snoc]

/-- The evaluation of the graph of a state lists the context `Γ ++ nodeShapes`, one entry each. -/
theorem length_sigmas_eval (st : StateWith α Δ Γ) (x : TensorPack α Γ) (d : Δ) :
    (Pack.sigmas (st.data.eval x d)).length = Γ.length + st.nodeShapes.length := by
  rw [Pack.length_sigmas, List.length_append, SnocList.length_toList]

/-- The inputs hold their tensors in every graph: the evaluation starts with them. -/
theorem prefix_sigmas_eval {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) : Pack.sigmas x <+: Pack.sigmas (g.eval x d) := by
  induction g with
  | nil =>
    show Pack.sigmas x <+: Pack.sigmas (Pack.cast _ x)
    rw [Pack.sigmas_cast]
  | snoc g node ih =>
    rw [sigmas_eval_snoc]
    exact ih.trans (List.prefix_append _ _)

/-- Input `i` holds entry `i` of the inputs, in every graph. -/
theorem denotes_input (x : TensorPack α Γ) (d : Δ) (st : StateWith α Δ Γ) (i : Fin Γ.length) :
    Denotes x d st (⟨i.val⟩ : Var (Γ.get i)) (x.get i) := by
  unfold Denotes
  obtain ⟨rest, hrest⟩ := prefix_sigmas_eval st.data x d
  rw [← hrest, List.getElem?_append_left (by rw [Pack.length_sigmas]; exact i.isLt),
    Pack.getElem?_sigmas]

/-- A variable that resolves to the index `i` holds the entry of the evaluation there. -/
theorem Denotes.getIdx {x : TensorPack α Γ} {d : Δ} {st : StateWith α Δ Γ} {s : Shape}
    {v : Var s} {t : Tensor α s} (hv : Denotes x d st v t)
    {i : Idx (Γ ++ st.nodeShapes) s} (hi : Var.toIdx st.shapes v = .ok i) :
    TensorPack.getIdx (st.data.eval x d) i = t := by
  have hpos : i.pos.val = v.id := by
    unfold Var.toIdx at hi
    dsimp only at hi
    split at hi
    · split at hi
      · cases hi
        rfl
      · cases hi
    · cases hi
  unfold Denotes at hv
  rw [← hpos, Pack.getElem?_sigmas] at hv
  obtain ⟨hs, ht⟩ := Sigma.mk.inj (Option.some.inj hv)
  unfold TensorPack.getIdx
  rcases i with ⟨pos, hget⟩
  dsimp only at hs ht ⊢
  subst hget
  exact eq_of_heq ht

/-- `b` lowers `a` with the result relation `R` from the states that satisfy `P`: run from such a
state, wherever `b` records, the pure run `a` started at the builder's random counter returns a
result related by `R` to the builder's result in the state it ends in, the graph only grows
(`Keeps`), and the two counters end equal. -/
def Lowers {β γ : Type} (R : StateWith α Δ Γ → β → γ → Prop)
    (P : StateWith α Δ Γ → Prop) (b : WithData α Δ Γ β) (a : Ops.Stream Id γ) : Prop :=
  ∀ st v st', P st → b.run st = .ok (v, st') →
    Keeps st st' ∧ st'.randomCounter = (StateT.run (m := Id) a st.randomCounter).2 ∧
      R st' v (StateT.run (m := Id) a st.randomCounter).1

namespace Lowers

/-- A weaker precondition and a weaker result relation. -/
theorem weaken {β γ : Type} {R R' : StateWith α Δ Γ → β → γ → Prop}
    {P P' : StateWith α Δ Γ → Prop} {b : WithData α Δ Γ β} {a : Ops.Stream Id γ}
    (h : Lowers R P b a) (hP : ∀ st, P' st → P st) (hR : ∀ st v t, R st v t → R' st v t) :
    Lowers R' P' b a := fun st v st' hst hb =>
  let ⟨hk, hc, hr⟩ := h st v st' (hP st hst) hb
  ⟨hk, hc, hR _ _ _ hr⟩

/-- `pure` records nothing and returns its value. -/
theorem pure {β γ : Type} {R : StateWith α Δ Γ → β → γ → Prop} {P : StateWith α Δ Γ → Prop}
    (v : β) (t : γ) (h : ∀ st, P st → R st v t) :
    Lowers R P (Pure.pure v) (Pure.pure t) := by
  intro st w st' hst hb
  cases hb
  exact ⟨Keeps.refl _, rfl, h _ hst⟩

/-- A sequence of programs that lower: the second from the states the first ends in. -/
theorem bind {β β' γ γ' : Type} {R : StateWith α Δ Γ → β → γ → Prop}
    {S : StateWith α Δ Γ → β' → γ' → Prop} {P : StateWith α Δ Γ → Prop}
    {b : WithData α Δ Γ β} {a : Ops.Stream Id γ} {f : β → WithData α Δ Γ β'}
    {g : γ → Ops.Stream Id γ'} (hb : Lowers R P b a)
    (hf : ∀ v t, Lowers S (fun st => R st v t) (f v) (g t)) :
    Lowers S P (b >>= f) (a >>= g) := by
  intro st w st'' hst hrun
  rw [StateT.run_bind] at hrun
  cases hm : b.run st with
  | error e =>
    rw [hm] at hrun
    cases hrun
  | ok p =>
    rw [hm] at hrun
    obtain ⟨hk, hc, hr⟩ := hb st p.1 p.2 hst hm
    obtain ⟨hk', hc', hr'⟩ := hf p.1 _ p.2 w st'' hr hrun
    rw [hc] at hc' hr'
    exact ⟨hk.trans hk', hc', hr'⟩

/-- Mapping the results of programs that lower. -/
theorem map {β β' γ γ' : Type} {R : StateWith α Δ Γ → β → γ → Prop}
    {S : StateWith α Δ Γ → β' → γ' → Prop} {P : StateWith α Δ Γ → Prop}
    {b : WithData α Δ Γ β} {a : Ops.Stream Id γ} (f : β → β') (g : γ → γ')
    (hb : Lowers R P b a) (h : ∀ st v t, R st v t → S st (f v) (g t)) :
    Lowers S P (f <$> b) (g <$> a) := by
  rw [← bind_pure_comp, ← bind_pure_comp]
  exact hb.bind fun v t => pure (f v) (g t) fun st hr => h st v t hr

/-- A fact that every growth of the graph keeps holds after a program that lowers. -/
theorem frame {β γ : Type} {R : StateWith α Δ Γ → β → γ → Prop} {P F : StateWith α Δ Γ → Prop}
    {b : WithData α Δ Γ β} {a : Ops.Stream Id γ} (h : Lowers R P b a)
    (hF : ∀ st st', F st → Keeps st st' → F st') :
    Lowers (fun st v t => R st v t ∧ F st) (fun st => P st ∧ F st) b a := by
  intro st v st' hst hb
  obtain ⟨hk, hc, hr⟩ := h st v st' hst.1 hb
  exact ⟨hk, hc, hr, hF st st' hst.2 hk⟩

end Lowers

/-- The state with the node `n` after the graph of `st`, the state that `push` and `apply` end in.
-/
def snocState {s : Shape} (st : StateWith α Δ Γ) (n : NodeData α Δ (Γ ++ st.nodeShapes) s) :
    StateWith α Δ Γ where
  nodeShapes := st.nodeShapes.snoc s
  data := .snoc st.data n
  randomCounter := st.randomCounter
  shapes := st.shapes.push s

/-- `snocState` keeps the graph and holds the node's value at the variable of its position, at
every input and datum. -/
theorem snocState_denotes {s : Shape} (st : StateWith α Δ Γ)
    (n : NodeData α Δ (Γ ++ st.nodeShapes) s) :
    Keeps st (snocState st n) ∧ ∀ x d, Denotes x d (snocState st n)
      (⟨Γ.length + st.nodeShapes.length⟩ : Var s) (n.forward (st.data.eval x d) d) := by
  refine ⟨?_, ?_⟩
  · intro x d
    show Pack.sigmas (st.data.eval x d) <+: Pack.sigmas ((GraphData.snoc st.data n).eval x d)
    rw [sigmas_eval_snoc]
    exact List.prefix_append _ _
  · intro x d
    unfold Denotes
    show (Pack.sigmas ((GraphData.snoc st.data n).eval x d))[Γ.length + st.nodeShapes.length]? = _
    rw [sigmas_eval_snoc, ← length_sigmas_eval st x d, List.getElem?_concat_length]

/-- One argument of an operator in the graph and its counterpart in the pure run, at the inputs
`x`, the data `d` and the state `st`: the variable holds the tensor at a value, detached or
frozen-reference port, and the environment's data at `d` is the pure run's data at a frozen-data,
index, Boolean or integer port. -/
def SlotDenotes (x : TensorPack α Γ) (d : Δ) (st : StateWith α Δ Γ) :
    (p : Port) → Port.Slot Var (Port.FrozenArg Var (Δ → Tensor α ·)) Var
        (fun β _ s => Δ → Tensor β s) p →
      Port.Slot (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) (Tensor α ·)
        (fun β _ s => Tensor β s) p → Prop
  | ⟨.value, _⟩, v, t => Denotes x d st v t
  | ⟨.frozen, _⟩, .data f, .data t => f d = t
  | ⟨.frozen, _⟩, .ref v, .ref t => Denotes x d st v t
  | ⟨.frozen, _⟩, .data _, .ref _ => False
  | ⟨.frozen, _⟩, .ref _, .data _ => False
  | ⟨.detached, _⟩, v, t => Denotes x d st v t
  | ⟨.index _, _⟩, f, t => f d = t
  | ⟨.bool, _⟩, f, t => f d = t
  | ⟨.integer _ _, _⟩, f, t => f d = t

/-- The arguments of an operator in the graph and in the pure run correspond port by port
(`SlotDenotes`). -/
def ArgsDenote (x : TensorPack α Γ) (d : Δ) (st : StateWith α Δ Γ) :
    (ps : List Port) → Args α Δ ps →
      Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ps → Prop
  | [], _, _ => True
  | p :: ps, args, args' =>
      SlotDenotes x d st p args.1 args'.1 ∧ ArgsDenote x d st ps args.2 args'.2

/-- A growth of the graph keeps the correspondence of the arguments. -/
theorem ArgsDenote.keeps {x : TensorPack α Γ} {d : Δ} {st st' : StateWith α Δ Γ}
    (hk : Keeps st st') : (ps : List Port) → (args : Args α Δ ps) →
      (args' : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ps) →
      ArgsDenote x d st ps args args' → ArgsDenote x d st' ps args args'
  | [], _, _, _ => trivial
  | ⟨.value, _⟩ :: ps, _, _, ⟨h, hs⟩ => ⟨hk.denotes h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.frozen, _⟩ :: ps, (.data _, _), (.data _, _), ⟨h, hs⟩ => ⟨h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.frozen, _⟩ :: ps, (.ref _, _), (.ref _, _), ⟨h, hs⟩ =>
    ⟨hk.denotes h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.frozen, _⟩ :: _, (.data _, _), (.ref _, _), ⟨h, _⟩ => h.elim
  | ⟨.frozen, _⟩ :: _, (.ref _, _), (.data _, _), ⟨h, _⟩ => h.elim
  | ⟨.detached, _⟩ :: ps, _, _, ⟨h, hs⟩ => ⟨hk.denotes h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.index _, _⟩ :: ps, _, _, ⟨h, hs⟩ => ⟨h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.bool, _⟩ :: ps, _, _, ⟨h, hs⟩ => ⟨h, ArgsDenote.keeps hk ps _ _ hs⟩
  | ⟨.integer _ _, _⟩ :: ps, _, _, ⟨h, hs⟩ => ⟨h, ArgsDenote.keeps hk ps _ _ hs⟩

/-- A variable that holds a tensor and resolves to an index reads that tensor there. -/
private theorem read_ofPack_of_denotes {x : TensorPack α Γ} {d : Δ} {st : StateWith α Δ Γ}
    {s : Shape} {v : Var s} {t : Tensor α s} (hv : Denotes x d st v t)
    {i : Idx (Γ ++ st.nodeShapes) s} (hi : Var.toIdx st.shapes v = .ok i) :
    (TensorLookup.ofPack (st.data.eval x d)).read i = t :=
  hv.getIdx hi

private theorem read_cons [Context α] {shapes : List Shape} (lookup : TensorLookup α shapes)
    (d : Δ) (p : Port) (ps : List Port) (y : Port.Slot (Idx shapes)
      (Port.FrozenArg (Idx shapes) (Δ → Tensor α ·)) (Idx shapes) (fun β _ s => Δ → Tensor β s) p)
    (ys : ResolvedArgs α Δ shapes ps) :
    ResolvedArgs.read lookup d (p :: ps) (y, ys) =
      (Port.Slot.map lookup.read
        (fun | .data x => Tensor.detach (x d) | .ref i => Tensor.detach (lookup.read i))
        (fun i => Tensor.detach (lookup.read i)) (fun x => x d) p y,
        ResolvedArgs.read lookup d ps ys) :=
  rfl

private theorem values_cons [Context α] (p : Port) (ps : List Port)
    (t : Port.Slot (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) (Tensor α ·)
      (fun β _ s => Tensor β s) p)
    (ts : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ps) :
    Port.Args.values (p :: ps) (t, ts) =
      (Port.Slot.map (fun x => x) (fun | .data x => Tensor.detach x | .ref x => Tensor.detach x)
        (fun x => Tensor.detach x) (fun x => x) p t, Port.Args.values ps ts) :=
  rfl

/-- A pair built from two results of `Except` is built from their values. -/
private theorem except_pair_ok {ε β γ : Type} {A : Except ε β} {B : Except ε γ} {y : β} {ys : γ}
    (h : (do let a ← A; pure (a, ← B)) = Except.ok (y, ys)) : A = .ok y ∧ B = .ok ys := by
  cases A <;> cases B <;> simp_all [bind, Except.bind, pure, Except.pure]

/-- Where the arguments correspond, the resolved arguments read, in the evaluation of the graph,
the values of the pure run's arguments. -/
theorem ArgsDenote.read [Context α] {x : TensorPack α Γ} {d : Δ} {st : StateWith α Δ Γ} :
    (ps : List Port) → (args : Args α Δ ps) →
      (args' : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ps) →
      (xs : ResolvedArgs α Δ (Γ ++ st.nodeShapes) ps) → ArgsDenote x d st ps args args' →
      resolve st.shapes ps args = .ok xs →
      ResolvedArgs.read (TensorLookup.ofPack (st.data.eval x d)) d ps xs = Port.Args.values ps args'
  | [], _, _, _, _, _ => rfl
  | ⟨.value, _⟩ :: ps, (v, args), (t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    exact congrArg (·, _) (read_ofPack_of_denotes h hi)
  | ⟨.frozen, _⟩ :: ps, (.data f, args), (.data t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    cases hi
    exact congrArg (·, _) (congrArg Tensor.detach h)
  | ⟨.frozen, _⟩ :: ps, (.ref v, args), (.ref t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    cases hv : Var.toIdx st.shapes v with
    | error e => simp [Port.Slot.mapM, hv, bind, Except.bind] at hi
    | ok j =>
      simp only [Port.Slot.mapM, hv, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hi
      subst hi
      exact congrArg (·, _) (congrArg Tensor.detach (read_ofPack_of_denotes h hv))
  | ⟨.frozen, _⟩ :: _, (.data _, _), (.ref _, _), _, ⟨h, _⟩, _ => h.elim
  | ⟨.frozen, _⟩ :: _, (.ref _, _), (.data _, _), _, ⟨h, _⟩, _ => h.elim
  | ⟨.detached, _⟩ :: ps, (v, args), (t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    exact congrArg (·, _) (congrArg Tensor.detach (read_ofPack_of_denotes h hi))
  | ⟨.index _, _⟩ :: ps, (f, args), (t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    cases hi
    exact congrArg (·, _) h
  | ⟨.bool, _⟩ :: ps, (f, args), (t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    cases hi
    exact congrArg (·, _) h
  | ⟨.integer _ _, _⟩ :: ps, (f, args), (t, args'), (i, xs), ⟨h, hs⟩, hr => by
    rw [resolve_cons] at hr
    obtain ⟨hi, hrest⟩ := except_pair_ok hr
    rw [read_cons, values_cons, ArgsDenote.read ps args args' xs hs hrest]
    cases hi
    exact congrArg (·, _) h

variable [Context α]

namespace Lowers

variable {x : TensorPack α Γ} {d : Δ}

/-- Recording a registered operator whose only output is a value lowers its pure run, where the
arguments correspond (`ArgsDenote`): the node's value is the rule's forward map on the arguments'
values, the value the pure run returns. -/
theorem apply {ins : List Port} {s : Shape} (op : Op ins [.value s]) [Op.Supported α op]
    (args : Args α Δ ins)
    (args' : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    {P : StateWith α Δ Γ → Prop} (hargs : ∀ st, P st → ArgsDenote x d st ins args args') :
    Lowers (fun st v t => Denotes x d st v t) P (GraphM.apply (Γ := Γ) op args)
      (Ops.apply (m := Ops.Stream Id) (α := α) op args') := by
  intro st v st' hst hrun
  obtain ⟨rule, jvp, units, xs, -, hspec, -, hres, rfl, rfl⟩ := apply_run_ok op args hrun
  obtain ⟨hk, hd⟩ := snocState_denotes st (opNode rule jvp units xs)
  refine ⟨hk, rfl, ?_⟩
  have h := hd x d
  rw [opNode_forward, ArgsDenote.read ins args args' xs (hargs st hst) hres,
    ← Ops.pureApplyAll_of_rule?_eq_some op args' hspec] at h
  exact h

/-- `apply` through the `Ops` instance of the typed graph builder, whose `Ops.apply` is
`GraphM.apply` at an operator whose only output is a value (`Ops.apply_withData`). -/
theorem opsApply {ins : List Port} {s : Shape} (op : Op ins [.value s]) [Op.Supported α op]
    (args : Args α Δ ins)
    (args' : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    {P : StateWith α Δ Γ → Prop} (hargs : ∀ st, P st → ArgsDenote x d st ins args args') :
    Lowers (fun st v t => Denotes x d st v t) P
      (Ops.apply (m := WithData α Δ Γ) (α := α) op args)
      (Ops.apply (m := Ops.Stream Id) (α := α) op args') := by
  rw [Ops.apply_withData]
  exact apply op args args' hargs

/-- Recording a constant lowers its pure run, which returns it. -/
theorem const {s : Shape} (t : Tensor α s) {P : StateWith α Δ Γ → Prop} :
    Lowers (fun st v t' => Denotes x d st v t') P (GraphM.const (Δ := Δ) (Γ := Γ) t)
      (Ops.const (m := Ops.Stream Id) (α := α) t) := by
  intro st v st' _ hrun
  rw [GraphM.const, push_run] at hrun
  cases hrun
  obtain ⟨hk, hd⟩ := snocState_denotes st (constNode (Δ := Δ) t)
  exact ⟨hk, rfl, hd x d⟩

/-- Recording a random operator lowers its pure run with a random stream, where the arguments
correspond: both draw the key `Random.keyOf seed c` at the builder's counter `c` and advance it. -/
theorem applyRandom {ins : List Port} {s : Shape} (op : Op.Random ins [.value s]) (seed : Nat)
    (args : Args α Δ ins)
    (args' : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    {P : StateWith α Δ Γ → Prop} (hargs : ∀ st, P st → ArgsDenote x d st ins args args') :
    Lowers (fun st v t => Denotes x d st v t) P (GraphM.applyRandom (Γ := Γ) op seed args)
      (Ops.applyRandom (m := Ops.Stream Id) (α := α) op seed args') := by
  intro st v st' hst hrun
  let st₁ : StateWith α Δ Γ := { st with randomCounter := st.randomCounter + 1 }
  have hk₁ : Keeps st st₁ := Keeps.refl st
  have hrun₁ : (GraphM.apply (Γ := Γ) (op.at (Random.keyOf seed st.randomCounter)) args).run st₁ =
      .ok (v, st') := hrun
  obtain ⟨hk, hc, hr⟩ := apply (x := x) (d := d) (op.at (Random.keyOf seed st.randomCounter)) args
    args' (P := fun st' => st' = st₁) (fun _ h => h ▸ ArgsDenote.keeps hk₁ ins args args'
      (hargs st hst)) st₁ v st' rfl hrun₁
  exact ⟨hk₁.trans hk, hc, hr⟩

end Lowers

omit [Context α] in
/-- A builder that lowers a pure run from the empty state, its result variable holding the pure
run's tensor, records a graph whose forward at the inputs and the data is that tensor. -/
theorem lower_forward {τ : Shape} {x : TensorPack α Γ} {d : Δ}
    {build : WithData α Δ Γ (Var τ)} {a : Ops.Stream Id (Tensor α τ)}
    (h : Lowers (fun st v t => Denotes x d st v t) (· = GraphM.empty) build a)
    {graph : TypedGraph α Γ τ Δ} (hlower : TypedGraph.lower build = .ok graph) :
    graph.forward x d = (StateT.run (m := Id) a 0).1 := by
  unfold TypedGraph.lower at hlower
  cases hrun : GraphM.run build with
  | error e =>
    rw [hrun] at hlower
    cases hlower
  | ok p =>
    obtain ⟨outVar, st⟩ := p
    rw [hrun] at hlower
    cases hidx : Var.toIdx st.shapes outVar with
    | error e =>
      simp only [hidx, Bind.bind, Except.bind, reduceCtorEq] at hlower
    | ok output =>
      simp only [hidx, Bind.bind, Except.bind, Pure.pure, Except.pure, Except.ok.injEq]
        at hlower
      subst hlower
      obtain ⟨-, -, hdenotes⟩ := h GraphM.empty outVar st rfl hrun
      exact hdenotes.getIdx hidx

end TypedGraph.GraphM

end TorchLean
