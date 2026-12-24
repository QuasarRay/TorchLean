/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Fuse.Entry
public import TorchLean.NN.IR.Recompute

/-!
# Regions of a graph as one kernel

The region of node `j` (`Graph.region`) is node `j`'s entry (`Op.entry?`) with each operand that
`inline` picks, produced by an earlier operator with an entry, computed in place by that
producer's own region, up to `depth` levels of producers deep, and the other operands read
directly (`Kernel.Expr.bindLoads`, `Fuse.OperandGroup`). `Graph.fuseAt g P scalar j inline depth`
replaces node `j` at its own id by an `Op.custom` node whose program is its region's expression,
reading the region's references in operand order. The producers stay in place, so every id and
every reference is unchanged, and `Graph.eval_fuseAt` proves that the fused graph evaluates to `ys`
wherever `g` does, for every payload and inputs, at a scalar whose kernel arithmetic computes its
own operations (`Fuse.Agrees`) and within the expression language's unsigned addressing. The proof
assumes no algebraic law, so a region computes each entry with the operations of the nodes it
covers, in their order. A producer that nothing reads any more is dropped by `Graph.prune`
(`Graph.eval_prune`), and `Graph.fuse` picks the regions, from the last node: each operator with
an entry inlines the producers that it alone reads, a sum ending its region, so no entry of a
broadcast runs a fold again, and a sum of more than 256 entries a fiber stays its operator
(`Graph.eval_fuse`).
-/

@[expose] public section

namespace TorchLean.IR.Fuse

open Kernel

variable {α : Type} [Storage α]

/-- The shape of a scalar value port, `none` at another port. -/
def valueShape? : Port → Option Shape
  | ⟨.value, s⟩ => some s
  | _ => none

/-- How a region reads one operand of its consumer: as `expr` over operands of its own, which are
the outputs `refs` at the value shapes `shapes`, in order. -/
structure OperandGroup (α : Type) where
  /-- The operand's entry over the group's operands. -/
  expr : Expr α [.index] .scalar
  /-- The outputs the group reads. -/
  refs : List Ref
  /-- Their value shapes. -/
  shapes : List Shape

/-- The operand groups placed one after the other: each group's expression with its operands
shifted past the earlier groups' (`Kernel.Expr.bindLoads`), and all the groups' references and
shapes. -/
def OperandGroup.place :
    List (OperandGroup α) → Nat → List (Expr α [.index] .scalar) × List Ref × List Shape
  | [], _ => ([], [], [])
  | g :: rest, base =>
    let r := OperandGroup.place rest (base + g.refs.length)
    (g.expr.bindLoads (fun k => Fuse.operand (base + k)) :: r.1, g.refs ++ r.2.1, g.shapes ++ r.2.2)

/-- Operand `0` of a pack is its first tensor, read in bounds. -/
theorem reader_cons_zero {s : Shape} {ss : List Shape} (x : Tensor α s) (rest : TensorPack α ss)
    (i : Nat) (hi : i < s.size) (h64 : i < 2 ^ 64) :
    Reader.ofTensorPack (Pack.cons x rest : TensorPack α (s :: ss)) 0 i.toUInt64 =
      .ok (Tensor.getFlat x ⟨i, hi⟩) := by
  have hn : (i.toUInt64).toNat = i := by simp [Nat.toUInt64]; omega
  unfold Reader.ofTensorPack
  split
  · split
    · rename_i h
      show Except.ok (Tensor.getFlat x ⟨i.toUInt64.toNat, h⟩) = _
      exact congrArg (fun j => Except.ok (Tensor.getFlat x j)) (Fin.ext hn)
    · rename_i h
      exact absurd (by rw [hn]; exact hi) h
  · rename_i h
    exact absurd (Nat.zero_lt_succ _) h

/-- A read of a later operand of a pack that succeeds is a read of its rest. -/
theorem reader_cons_succ {s : Shape} {ss : List Shape} (x : Tensor α s) (rest : TensorPack α ss)
    (k : Nat) (index : UInt64) {v : α} (h : Reader.ofTensorPack rest k index = .ok v) :
    Reader.ofTensorPack (Pack.cons x rest : TensorPack α (s :: ss)) (k + 1) index = .ok v := by
  unfold Reader.ofTensorPack at h ⊢
  split at h
  · rename_i hk
    split
    · split at h
      · rename_i hi
        split
        · exact h
        · rename_i hi'
          exact absurd hi hi'
      · cases h
    · rename_i hk'
      exact absurd (by simpa using hk) hk'
  · cases h

/-- Reading the pack that an erased array gives (`TensorPack.ofErased`) at operand `k` reads the
array's entry `start + k`, within the expression language's addressing. -/
theorem reader_ofErased {vals : Array (SomeTensor α)} :
    ∀ {shapes : List Shape} {start : Nat} {pack : TensorPack α shapes},
      TensorPack.ofErased vals start (shapes := shapes) = .ok pack →
      ∀ (k : Nat) (hk : k < shapes.length) {t : SomeTensor α}, vals[start + k]? = some t →
        ∃ h : t.shape = shapes[k], ∀ (i : Nat) (hi : i < shapes[k].size), i < 2 ^ 64 →
          Reader.ofTensorPack pack k i.toUInt64 = .ok (Tensor.getFlat (t.cast h) ⟨i, hi⟩)
  | [], _, _, _, k, hk, _, _ => absurd hk (by simp)
  | shape :: shapes, start, pack, hpack, k, hk, t, ht => by
    unfold TensorPack.ofErased at hpack
    cases hv : vals[start]? with
    | none => simp [hv, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at hpack
    | some v =>
      simp only [hv, pure, Except.pure, bind, Except.bind] at hpack
      split at hpack
      · rename_i hshape
        cases hrest : TensorPack.ofErased vals (start + 1) (shapes := shapes) with
        | error e => simp [hrest] at hpack
        | ok rest =>
          simp only [hrest, Except.ok.injEq] at hpack
          subst hpack
          cases k with
          | zero =>
            simp only [Nat.add_zero, hv, Option.some.injEq] at ht
            subst ht
            exact ⟨hshape, fun i hi h64 => reader_cons_zero _ rest i hi h64⟩
          | succ k =>
            have ht' : vals[start + 1 + k]? = some t := by rw [← ht]; congr 1; omega
            obtain ⟨h, hr⟩ := reader_ofErased hrest k (by simpa using hk) ht'
            exact ⟨h, fun i hi h64 => reader_cons_succ _ rest k _ (hr i hi h64)⟩
      · simp [throw, throwThe, MonadExceptOf.throw] at hpack

end TorchLean.IR.Fuse

namespace TorchLean.IR

open Kernel IR.Fuse

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-! ## The fused node computes the consumer's output -/

/-- An operator with an entry is no custom operation, so a node of it invokes its rule. -/
theorem evalOp_of_entry {ins outs : List Port} {op : Op ins outs} {e : Op.Entry (α := α) op}
    (he : op.entry? = some e) (P : Payload α) (earlier : Array (List (ErasedValue α)))
    (id : Nat) (refs : Array Ref) :
    evalOp P earlier id refs ⟨ins, outs, op⟩ = op.invoke (refs.toList.mapM (·.read earlier)) := by
  cases op <;> first | rfl | simp [Op.entry?] at he

omit [Context α] [Op.Capabilities α] in
/-- A value port reads exactly a value at that port. -/
theorem Fuse.read_value_eq_ok {s : Shape} {v : ErasedValue α} {x : Tensor α s}
    (h : Port.read ⟨.value, s⟩ v = .ok x) : v = ⟨⟨.value, s⟩, x⟩ := by
  rcases v with ⟨q, y⟩
  unfold Port.read at h
  split at h
  · rename_i hq
    subst hq
    cases h
    rfl
  · cases h

/-- The value the reference `r` reads in `e`, as a tensor at its value shape. -/
def readsTensor (e : Array (List (ErasedValue α))) (r : Ref) (s : Shape) (t : Tensor α s) :
    Prop :=
  r.read e = .ok ⟨⟨.value, s⟩, t⟩

/-- `read` gives operands `base, base + 1, ...` the tensors that the group's references read in
`e`, in bounds and within the expression language's addressing. -/
def Fuse.OperandGroup.Fed (e : Array (List (ErasedValue α))) (g : OperandGroup α) (read : Reader α)
    (base : Nat) : Prop :=
  ∀ k (hk : k < g.refs.length) (s : Shape) (t : Tensor α s), readsTensor e g.refs[k] s t →
    ∀ i (hi : i < s.size), i < 2 ^ 64 → read (base + k) i.toUInt64 = .ok (Tensor.getFlat t ⟨i, hi⟩)

/-- The group computes the value `x` at the arithmetic `A` from the table `e`: for every reader that
feeds it (`OperandGroup.Fed`), its placed expression gives `x`'s entries. -/
def Fuse.OperandGroup.Computes (A : Arithmetic α) (e : Array (List (ErasedValue α)))
    (g : OperandGroup α)
    {s : Shape} (x : Tensor α s) : Prop :=
  ∀ (read : Reader α) (base : Nat), g.Fed e read base →
    ∀ i (hi : i < s.size), i < 2 ^ 64 →
      (g.expr.bindLoads fun k => operand (base + k)).evalAt A read i.toUInt64 =
        .ok (Tensor.getFlat x ⟨i, hi⟩)

omit [Context α] [Op.Capabilities α] in
/-- A group that reads its operand directly computes the tensor that the operand reads. -/
theorem Fuse.OperandGroup.computes_direct (A : Arithmetic α) {e : Array (List (ErasedValue α))}
    {r : Ref} {s : Shape} {x : Tensor α s} (hx : readsTensor e r s x) :
    (⟨operand 0, [r], [s]⟩ : OperandGroup α).Computes A e x := by
  intro read base hfed i hi h64
  rw [Expr.evalAt_bindLoads]
  simp only [Expr.evalAt, Expr.eval, Env.get_output, bind, Except.bind]
  simpa using hfed 0 (by simp) s x hx i hi h64

omit [Context α] [Op.Capabilities α] in
/-- A reader that returns the tensors of erased values at value ports, operand `k0 + k` for value
`k`, reads the values that `Port.Values.ofErased` makes of them (`Fuse.Reads`). -/
theorem Fuse.reads_of_values (R : Reader α) :
    ∀ (ins : List Port) (shapes : List Shape), ins.mapM valueShape? = some shapes →
      ∀ (values : List (ErasedValue α)) (xs : Port.Values α ins),
        Port.Values.ofErased ins values = .ok xs → ∀ (k0 : Nat),
        (∀ k (hk : k < values.length) (s : Shape) (t : Tensor α s), values[k] = ⟨⟨.value, s⟩, t⟩ →
          ∀ i (hi : i < s.size), i < 2 ^ 64 →
            R (k0 + k) i.toUInt64 = .ok (Tensor.getFlat t ⟨i, hi⟩)) →
        Reads R xs k0
  | [], _, _, _, _, _, _, _ => trivial
  | p :: ins, shapes, hshapes, values, xs, hxs, k0, hR => by
    rcases p with ⟨kind, s⟩
    cases kind with
    | scalar role =>
      cases role with
      | value =>
        rw [List.mapM_cons] at hshapes
        simp only [valueShape?, Option.pure_def, Option.bind_eq_bind, Option.bind_some] at hshapes
        cases hrest : ins.mapM valueShape? with
        | none => simp [hrest] at hshapes
        | some shapes' =>
          cases values with
          | nil => simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at hxs
          | cons v vs =>
            simp only [Port.Values.ofErased, bind, Except.bind] at hxs
            cases hx : Port.read ⟨.value, s⟩ v with
            | error => simp [hx] at hxs
            | ok x =>
              cases hxs' : Port.Values.ofErased ins vs with
              | error => simp [hx, hxs'] at hxs
              | ok rest =>
                simp only [hx, hxs', pure, Except.pure] at hxs
                cases hxs
                have hv := Fuse.read_value_eq_ok hx
                refine ⟨fun j hj h64 => ?_, ?_⟩
                · simpa using hR 0 (by simp) s x (by simp [hv]) j hj h64
                · refine Fuse.reads_of_values R ins shapes' hrest vs rest hxs' (k0 + 1) ?_
                  intro k hk s' t ht i hi h64
                  have := hR (k + 1) (by simp; omega) s' t (by simpa using ht) i hi h64
                  rwa [show k0 + (k + 1) = k0 + 1 + k by omega] at this
      | frozen | detached => simp [List.mapM_cons, valueShape?] at hshapes
    | _ => simp [List.mapM_cons, valueShape?] at hshapes

/-- A traversal in `Except` that succeeds has one value per member, the member's. -/
theorem Fuse.mapM_ok_get {ε β γ : Type} {f : β → Except ε γ} :
    ∀ {l : List β} {vs : List γ}, l.mapM f = .ok vs →
      vs.length = l.length ∧ ∀ k (hk : k < l.length) (hv : k < vs.length), f l[k] = .ok vs[k]
  | [], vs, h => by
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, fun k hk => absurd hk (by simp)⟩
  | x :: l, vs, h => by
    rw [List.mapM_cons] at h
    cases hx : f x with
    | error => simp [hx, bind, Except.bind] at h
    | ok y =>
      cases hl : l.mapM f with
      | error => simp [hx, hl, bind, Except.bind] at h
      | ok ys =>
        simp only [hx, hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        obtain ⟨hlen, hget⟩ := Fuse.mapM_ok_get hl
        refine ⟨by simp [hlen], fun k hk hv => ?_⟩
        cases k with
        | zero => simpa using hx
        | succ k => simpa using hget k (by simpa using hk) (by simpa using hv)

omit [Context α] [Op.Capabilities α] in
/-- Two erased values at value ports are equal exactly where their shapes and tensors are. -/
theorem Fuse.eq_of_value_eq {s t : Shape} {x : Tensor α s} {y : Tensor α t}
    (h : (⟨⟨.value, s⟩, x⟩ : ErasedValue α) = ⟨⟨.value, t⟩, y⟩) : ∃ hs : s = t, hs ▸ x = y := by
  cases h
  exact ⟨rfl, rfl⟩

omit [Context α] [Op.Capabilities α] in
/-- Placing groups one after the other puts each group's expression at the offset of its operands,
and a reader that feeds every placed reference feeds each group at its offset. -/
theorem Fuse.OperandGroup.place_fed (e : Array (List (ErasedValue α))) (R : Reader α) :
    ∀ (groups : List (OperandGroup α)) (base : Nat),
      (∀ p (hp : p < (OperandGroup.place groups base).2.1.length) (s : Shape) (t : Tensor α s),
        readsTensor e (OperandGroup.place groups base).2.1[p] s t →
        ∀ i (hi : i < s.size), i < 2 ^ 64 →
          R (base + p) i.toUInt64 = .ok (Tensor.getFlat t ⟨i, hi⟩)) →
      ∀ k (hk : k < groups.length), ∃ off,
        (OperandGroup.place groups base).1[k]? =
          some (groups[k].expr.bindLoads fun k'' => operand (off + k'')) ∧
        groups[k].Fed e R off
  | [], _, _, k, hk => absurd hk (by simp)
  | g :: rest, base, hR, k, hk => by
    cases k with
    | zero =>
      refine ⟨base, by simp [OperandGroup.place], fun k'' hk'' s t ht i hi h64 => ?_⟩
      simp only [List.getElem_cons_zero] at hk'' ht
      have hp : k'' < (OperandGroup.place (g :: rest) base).2.1.length := by
        simp only [OperandGroup.place, List.length_append]; omega
      have ht' : readsTensor e (OperandGroup.place (g :: rest) base).2.1[k''] s t := by
        simp only [OperandGroup.place]
        rw [List.getElem_append_left hk'']
        exact ht
      exact hR k'' hp s t ht' i hi h64
    | succ k =>
      obtain ⟨off, hoff, hfed⟩ := Fuse.OperandGroup.place_fed e R rest (base + g.refs.length)
        (fun p hp s t ht i hi h64 => by
          have hp' : g.refs.length + p < (OperandGroup.place (g :: rest) base).2.1.length := by
            simp [OperandGroup.place]; omega
          have := hR (g.refs.length + p) hp' s t (by
            simpa [OperandGroup.place, List.getElem_append_right] using ht) i hi h64
          simpa [Nat.add_assoc] using this)
        k (by simpa using hk)
      exact ⟨off, by simpa [OperandGroup.place] using hoff, by simpa using hfed⟩

omit [Context α] [Op.Capabilities α] in
/-- Erased values that `Port.Values.ofErased` reads at value ports of the shapes `shapes` are values
of those shapes, one each. -/
theorem Fuse.values_at_shapes :
    ∀ (ins : List Port) (shapes : List Shape), ins.mapM valueShape? = some shapes →
      ∀ (values : List (ErasedValue α)) (xs : Port.Values α ins),
        Port.Values.ofErased ins values = .ok xs →
        values.length = shapes.length ∧
          ∀ q (hq : q < values.length) (hs : q < shapes.length),
            ∃ t : Tensor α shapes[q], values[q] = ⟨⟨.value, shapes[q]⟩, t⟩
  | [], shapes, hshapes, values, _, hxs => by
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at hshapes
    subst hshapes
    cases values with
    | nil => exact ⟨rfl, fun q hq => absurd hq (by simp)⟩
    | cons => simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at hxs
  | p :: ins, shapes, hshapes, values, xs, hxs => by
    rcases p with ⟨kind, s⟩
    cases kind with
    | scalar role =>
      cases role with
      | value =>
        rw [List.mapM_cons] at hshapes
        simp only [valueShape?, Option.pure_def, Option.bind_eq_bind, Option.bind_some] at hshapes
        cases hrest : ins.mapM valueShape? with
        | none => simp [hrest] at hshapes
        | some shapes' =>
          simp only [hrest, Option.bind_some, Option.some.injEq] at hshapes
          subst hshapes
          cases values with
          | nil => simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at hxs
          | cons v vs =>
            simp only [Port.Values.ofErased, bind, Except.bind] at hxs
            cases hx : Port.read ⟨.value, s⟩ v with
            | error => simp [hx] at hxs
            | ok x =>
              cases hxs' : Port.Values.ofErased ins vs with
              | error => simp [hx, hxs'] at hxs
              | ok rest =>
                obtain ⟨hlen, hget⟩ := Fuse.values_at_shapes ins shapes' hrest vs rest hxs'
                refine ⟨by simp [hlen], fun q hq hs => ?_⟩
                cases q with
                | zero => exact ⟨x, by simpa using Fuse.read_value_eq_ok hx⟩
                | succ q => simpa using hget q (by simpa using hq) (by simpa using hs)
      | frozen | detached => simp [List.mapM_cons, valueShape?] at hshapes
    | _ => simp [List.mapM_cons, valueShape?] at hshapes

/-- The table `e` holds, at every position below its size, the evaluation of the graph's node
there from the table before it. -/
def Fuse.Evaluated (g : Graph) (P : Payload α) (inputs : List (ErasedValue α))
    (e : Array (List (ErasedValue α))) : Prop :=
  ∀ m (hm : m < e.size) n, g.nodes[m]? = some n →
    ∃ pre : Array (List (ErasedValue α)), pre.size = m ∧ (∀ k, k < m → pre[k]? = e[k]?) ∧
      Node.eval P inputs pre m n = .ok e[m]

/-- A run of nodes that begin the graph's holds their evaluations (`Fuse.Evaluated`). -/
theorem Fuse.evaluated_of_run {g : Graph} {P : Payload α} {inputs : List (ErasedValue α)}
    {l : List Node} {e : Array (List (ErasedValue α))}
    (h : runFrom (Node.eval P inputs) #[] l = .ok e)
    (hl : ∀ m n, m < e.size → g.nodes[m]? = some n → l[m]? = some n) :
    Fuse.Evaluated g P inputs e := by
  intro m hm n hn
  obtain ⟨pre, outs, hpre, hagree, hstep, hout⟩ := runFrom_step l #[] e h m n (hl m n hm hn)
  simp only [Array.size_empty, Nat.zero_add] at hpre hstep hout
  refine ⟨pre, hpre, fun k hk => hagree k (by omega), ?_⟩
  rw [Array.getElem?_eq_getElem hm, Option.some.injEq] at hout
  rw [hout]
  exact hstep

omit [Context α] [Op.Capabilities α] in
/-- The erased values of the one value output of shape `s`. -/
theorem Fuse.toErased_first {outs : List Port} {s : Shape} (h : outs = [⟨.value, s⟩])
    (ys : Port.Values α outs) :
    Port.Values.toErased outs ys = [⟨⟨.value, s⟩, Op.Entry.first h ys⟩] := by
  subst h
  rfl

/-- A group reads tensors at its shapes in `e`: it has one shape per reference, and each reference
reads a tensor of its shape. -/
def Fuse.OperandGroup.Readable (e : Array (List (ErasedValue α))) (grp : OperandGroup α) : Prop :=
  grp.refs.length = grp.shapes.length ∧
    ∀ q (hq : q < grp.refs.length) (hs : q < grp.shapes.length),
      ∃ (s : Shape) (t : Tensor α s), s = grp.shapes[q] ∧ readsTensor e grp.refs[q] s t

/-- The group of the operand `r` at port `p` of a consumer at id `j`: the region `sub r.node` of
`r`'s node where `inline` picks that node, `r` is its output `0`, the node is earlier and `sub`
gives a region; else the operand read directly. `none` at a port that is not a value port. -/
def Fuse.operandGroup (sub : Nat → Option (OperandGroup α)) (inline : Nat → Bool) (j : Nat)
    (r : Ref) (p : Port) : Option (OperandGroup α) := do
  let s ← valueShape? p
  let direct : OperandGroup α := ⟨operand 0, [r], [s]⟩
  if inline r.node && r.out == 0 && r.node < j then pure ((sub r.node).getD direct)
  else pure direct

/-- The region of node `m` over the regions `sub` of its producers: where node `m` is an operator
with an entry (`Op.entry?`), its output shape and its entry with each operand read through its group
(`Fuse.operandGroup`), the groups placed one after the other (`OperandGroup.place`). `none` where
node `m` has no entry or an operand is not at a value port. -/
def Graph.regionWith (g : Graph) (sub : Nat → Option (OperandGroup α)) (inline : Nat → Bool)
    (m : Nat) : Option (Shape × OperandGroup α) :=
  match g.nodes[m]? with
  | some (.op ⟨ins, _, op⟩ refs) =>
    match op.entry? (α := α) with
    | some E =>
      match (refs.toList.zip ins).mapM (fun rp => Fuse.operandGroup sub inline m rp.1 rp.2) with
      | some groups =>
        let pl := OperandGroup.place groups 0
        some (E.shape, ⟨E.expr.bindLoads fun k => pl.1.getD k (.scalar 0), pl.2.1, pl.2.2⟩)
      | none => none
    | none => none
  | _ => none

/-- The regions a consumer may inline, `depth` levels of producers deep: none at depth `0`, and at
depth `d + 1` each node's region over the regions of depth `d`. -/
def Graph.inlined (g : Graph) (inline : Nat → Bool) : Nat → Nat → Option (OperandGroup α)
  | 0, _ => none
  | d + 1, m => (g.regionWith (g.inlined inline d) inline m).map (·.2)

/-- The region of node `m`, `depth` levels of producers deep (`Graph.regionWith` over
`Graph.inlined`): each operand that `inline` picks, produced by an earlier operator with an entry,
is computed in place by that operator's own region one level less deep. -/
def Graph.region (g : Graph) (inline : Nat → Bool) (depth m : Nat) :
    Option (Shape × OperandGroup α) :=
  g.regionWith (g.inlined inline depth) inline m

/-- A traversal in `Option` that succeeds has one value per member, the member's. -/
theorem Fuse.mapM_some_get {β γ : Type} {f : β → Option γ} :
    ∀ {l : List β} {vs : List γ}, l.mapM f = some vs →
      vs.length = l.length ∧ ∀ k (hk : k < l.length) (hv : k < vs.length), f l[k] = some vs[k]
  | [], vs, h => by
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at h
    subst h
    exact ⟨rfl, fun k hk => absurd hk (by simp)⟩
  | x :: l, vs, h => by
    rw [List.mapM_cons] at h
    cases hx : f x with
    | none => simp [hx] at h
    | some y =>
      cases hl : l.mapM f with
      | none => simp [hx, hl] at h
      | some ys =>
        simp only [hx, hl, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
          Option.some.injEq] at h
        subst h
        obtain ⟨hlen, hget⟩ := Fuse.mapM_some_get hl
        refine ⟨by simp [hlen], fun k hk hv => ?_⟩
        cases k with
        | zero => simpa using hx
        | succ k => simpa using hget k (by simpa using hk) (by simpa using hv)

omit [Context α] [Op.Capabilities α] in
/-- The placed references read tensors at the placed shapes where each group's do. -/
theorem Fuse.OperandGroup.place_reads (e : Array (List (ErasedValue α))) :
    ∀ (groups : List (OperandGroup α)) (base : Nat),
      (∀ grp ∈ groups, grp.refs.length = grp.shapes.length ∧
        ∀ q (hq : q < grp.refs.length) (hs : q < grp.shapes.length),
          ∃ (s : Shape) (t : Tensor α s), s = grp.shapes[q] ∧ readsTensor e grp.refs[q] s t) →
      (OperandGroup.place groups base).2.1.length = (OperandGroup.place groups base).2.2.length ∧
      ∀ p (hp : p < (OperandGroup.place groups base).2.1.length)
        (hs : p < (OperandGroup.place groups base).2.2.length),
        ∃ (s : Shape) (t : Tensor α s), s = (OperandGroup.place groups base).2.2[p] ∧
          readsTensor e (OperandGroup.place groups base).2.1[p] s t
  | [], _, _ => ⟨rfl, fun p hp => absurd hp (by simp [OperandGroup.place])⟩
  | g :: rest, base, h => by
    obtain ⟨hlen, hg⟩ := h g (by simp)
    obtain ⟨hlen', hrest⟩ := Fuse.OperandGroup.place_reads e rest (base + g.refs.length)
      (fun grp hgrp => h grp (by simp [hgrp]))
    simp only [OperandGroup.place, List.length_append] at hlen' hrest ⊢
    refine ⟨by omega, fun p hp hs => ?_⟩
    by_cases hpg : p < g.refs.length
    · have hps : p < g.shapes.length := by omega
      obtain ⟨s, t, hs', ht⟩ := hg p hpg hps
      refine ⟨s, t, ?_, ?_⟩
      · rw [List.getElem_append_left hps]; exact hs'
      · rw [List.getElem_append_left hpg]; exact ht
    · have hp' :
          p - g.refs.length < (OperandGroup.place rest (base + g.refs.length)).2.1.length := by
        omega
      obtain ⟨s, t, hs', ht⟩ := hrest (p - g.refs.length) hp' (by omega)
      refine ⟨s, t, ?_, ?_⟩
      · rw [List.getElem_append_right (by omega)]
        have : p - g.shapes.length = p - g.refs.length := by omega
        simp only [this]
        exact hs'
      · rw [List.getElem_append_right (by omega)]; exact ht

omit [Context α] [Op.Capabilities α] in
/-- References that each read a tensor give, as erased tensors (`ErasedValue.toSomeTensor`), one
entry per reference, the tensor it reads. -/
theorem Fuse.readTensors_ok (e : Array (List (ErasedValue α))) :
    ∀ (L : List Ref), (∀ p (hp : p < L.length), ∃ (s : Shape) (t : Tensor α s),
        readsTensor e L[p] s t) →
      ∃ vals : List (SomeTensor α),
        L.mapM (fun r => do ErasedValue.toSomeTensor (← r.read e)) = .ok vals ∧
        vals.length = L.length ∧
        ∀ p (hp : p < L.length) (s : Shape) (t : Tensor α s), readsTensor e L[p] s t →
          vals[p]? = some ⟨s, t⟩
  | [], _ => ⟨[], rfl, rfl, fun p hp => absurd hp (by simp)⟩
  | r :: L, h => by
    obtain ⟨s, t, ht⟩ := h 0 (by simp)
    simp only [List.getElem_cons_zero] at ht
    obtain ⟨vals, hvals, hlen, hget⟩ := Fuse.readTensors_ok e L (fun p hp => by
      obtain ⟨s', t', ht'⟩ := h (p + 1) (by simpa using hp)
      exact ⟨s', t', by simpa using ht'⟩)
    refine ⟨⟨s, t⟩ :: vals, ?_, by simp [hlen], fun p hp s' t' ht' => ?_⟩
    · unfold readsTensor at ht
      rw [List.mapM_cons, hvals]
      simp only [ht, bind, Except.bind, ErasedValue.toSomeTensor, pure, Except.pure]
    · cases p with
      | zero =>
        unfold readsTensor at ht ht'
        simp only [List.getElem_cons_zero] at ht'
        rw [ht] at ht'
        obtain ⟨hs, htt⟩ := Fuse.eq_of_value_eq (Except.ok.inj ht')
        subst hs
        subst htt
        rfl
      | succ p =>
        have := hget p (by simpa using hp) s' t' (by simpa using ht')
        simpa using this

omit [Context α] [Op.Capabilities α] in
/-- An erased array whose entries from `start` have the shapes `shapes` gives a pack of them. -/
theorem Fuse.ofErased_ok {vals : Array (SomeTensor α)} :
    ∀ (shapes : List Shape) (start : Nat),
      (∀ p (hp : p < shapes.length), ∃ v : SomeTensor α, vals[start + p]? = some v ∧
        v.shape = shapes[p]) →
      ∃ pack, TensorPack.ofErased vals start (shapes := shapes) = .ok pack
  | [], _, _ => ⟨.nil, rfl⟩
  | shape :: shapes, start, h => by
    obtain ⟨v, hv, hshape⟩ := h 0 (by simp)
    simp only [List.getElem_cons_zero] at hshape
    obtain ⟨rest, hrest⟩ := Fuse.ofErased_ok shapes (start + 1) (fun p hp => by
      obtain ⟨w, hw, hws⟩ := h (p + 1) (by simpa using hp)
      exact ⟨w, by rw [← hw]; congr 1; omega, by simpa using hws⟩)
    simp only [Nat.add_zero] at hv
    refine ⟨.cons (v.cast hshape) rest, ?_⟩
    unfold TensorPack.ofErased
    simp only [hv, pure, Except.pure, bind, Except.bind, hshape, ↓reduceDIte, hrest]

omit [Context α] [Op.Capabilities α] in
/-- `generateFlatM` over `Except` builds `tensor` from actions that return its entries. -/
theorem Fuse.generateFlatM_ok {ε : Type} {shape : Shape} (tensor : Tensor α shape)
    (f : Fin shape.size → Except ε α) (hf : ∀ index, f index = .ok (Tensor.getFlat tensor index)) :
    Tensor.generateFlatM shape f = .ok tensor :=
  calc Tensor.generateFlatM shape f
      = Tensor.generateFlatM shape (pure ∘ Tensor.getFlat tensor) :=
        congrArg (Tensor.generateFlatM shape) (funext hf)
    _ = .ok tensor := by
        unfold Tensor.generateFlatM
        rw [Tensor.sequenceFinM_pure]
        exact congrArg Except.ok (Tensor.ofFlatFn_getFlat tensor)

omit [Context α] [Op.Capabilities α] in
/-- Erased values that `Port.Values.ofErased` reads are one per port. -/
theorem Fuse.ofErased_length : ∀ (ins : List Port) (values : List (ErasedValue α))
    (xs : Port.Values α ins), Port.Values.ofErased ins values = .ok xs → values.length = ins.length
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at h
  | _ :: _, [], _, h => by simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at h
  | p :: ins, v :: vs, xs, h => by
    simp only [Port.Values.ofErased, bind, Except.bind] at h
    cases hx : p.read v with
    | error => simp [hx] at h
    | ok x =>
      cases hrest : Port.Values.ofErased ins vs with
      | error => simp [hx, hrest] at h
      | ok rest => simpa using Fuse.ofErased_length ins vs rest hrest

omit [Context α] [Op.Capabilities α] in
/-- A tensor cast along an equality of shapes has the same flat entries. -/
theorem Fuse.getFlat_castShape {s s' : Shape} (h : s = s') (t : Tensor α s) (i : Nat)
    (hi : i < s.size) (hi' : i < s'.size) :
    Tensor.getFlat (Tensor.castShape t h) ⟨i, hi'⟩ = Tensor.getFlat t ⟨i, hi⟩ := by
  subst h
  rfl

omit [Context α] [Op.Capabilities α] in
/-- Value ports, all of them, have their shapes as value shapes. -/
theorem Fuse.mapM_valueShape : ∀ (ins : List Port), (∀ p ∈ ins, ∃ s, p = ⟨.value, s⟩) →
    ins.mapM valueShape? = some (ins.map (·.shape))
  | [], _ => rfl
  | p :: ins, h => by
    obtain ⟨s, rfl⟩ := h p (by simp)
    rw [List.mapM_cons, Fuse.mapM_valueShape ins (fun q hq => h q (by simp [hq]))]
    rfl

omit [Storage α] [Context α] [Op.Capabilities α] in
/-- An operand's group exists only at a value port. -/
theorem Fuse.operandGroup_port {sub : Nat → Option (OperandGroup α)} {inline : Nat → Bool}
    {j : Nat} {r : Ref} {p : Port} {grp : OperandGroup α}
    (h : Fuse.operandGroup sub inline j r p = some grp) : ∃ s, p = ⟨.value, s⟩ := by
  unfold Fuse.operandGroup at h
  rcases p with ⟨kind, s⟩
  cases kind with
  | scalar role => cases role <;> first | exact ⟨s, rfl⟩ | simp [valueShape?, bind] at h
  | _ => simp [valueShape?, bind] at h

omit [Storage α] [Context α] [Op.Capabilities α] in
/-- An expression with each operand `k` bound to operand `base + k` reads operand `base + k`. -/
theorem Fuse.evalAt_bindLoads_operand (A : Arithmetic α) (read : Reader α) (base : Nat)
    (e : Expr α [.index] .scalar) (i : UInt64) :
    (e.bindLoads fun k => operand (base + k)).evalAt A read i =
      e.evalAt A (fun k i => read (base + k) i) i := by
  rw [Expr.evalAt_bindLoads]
  rfl

/-- Every region `sub` gives, of a node evaluated in `e`, computes the node's one value output
there and reads tensors in `e`. -/
def Fuse.RegionsCompute (A : Arithmetic α) (e : Array (List (ErasedValue α)))
    (sub : Nat → Option (OperandGroup α)) : Prop :=
  ∀ m grp, sub m = some grp → (hm : m < e.size) →
    ∃ (s : Shape) (t : Tensor α s), e[m] = [⟨⟨.value, s⟩, t⟩] ∧ grp.Computes A e t ∧
      grp.Readable e

omit [Context α] [Op.Capabilities α] in
/-- **The group of an operand computes it.** Where the regions `sub` compute their nodes and the
operand `r`, at the value port of shape `s`, reads the tensor `t` in `e`, its group
(`Fuse.operandGroup`) computes `t` and reads tensors in `e`. -/
theorem Fuse.operandGroup_computes (A : Arithmetic α) {e : Array (List (ErasedValue α))}
    {sub : Nat → Option (OperandGroup α)} (hsub : Fuse.RegionsCompute A e sub)
    {inline : Nat → Bool} {j : Nat} {r : Ref} {s : Shape} {grp : OperandGroup α}
    (h : Fuse.operandGroup sub inline j r ⟨.value, s⟩ = some grp) {t : Tensor α s}
    (ht : readsTensor e r s t) : grp.Computes A e t ∧ grp.Readable e := by
  have hdirect : (⟨operand 0, [r], [s]⟩ : OperandGroup α).Computes A e t ∧
      (⟨operand 0, [r], [s]⟩ : OperandGroup α).Readable e := by
    refine ⟨Fuse.OperandGroup.computes_direct A ht, rfl, fun q hq _ => ?_⟩
    obtain rfl : q = 0 := by simp at hq; omega
    exact ⟨s, t, rfl, ht⟩
  unfold Fuse.operandGroup at h
  simp only [valueShape?, bind, Option.bind, Option.pure_def] at h
  split at h
  · rename_i hcond
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
    obtain ⟨⟨-, hout⟩, -⟩ := hcond
    simp only [Option.some.injEq] at h
    subst h
    cases hs : sub r.node with
    | none => simpa using hdirect
    | some grp' =>
      simp only [Option.getD_some]
      have hm : r.node < e.size := Ref.read_lt ht
      obtain ⟨s', t', he, hc, hr⟩ := hsub r.node grp' hs hm
      have hread : r.read e = .ok ⟨⟨.value, s'⟩, t'⟩ := by
        unfold Ref.read
        simp [Array.getElem?_eq_getElem hm, he, hout, pure, Except.pure]
      unfold readsTensor at ht
      rw [hread] at ht
      obtain ⟨hs', htt⟩ := Fuse.eq_of_value_eq (Except.ok.inj ht)
      subst hs'
      subst htt
      exact ⟨hc, hr⟩
  · simp only [Option.some.injEq] at h
    subst h
    exact hdirect

/-- A node with a region is an operator node with one value output, of the region's shape. -/
theorem Fuse.regionWith_node {g : Graph} {sub : Nat → Option (OperandGroup α)}
    {inline : Nat → Bool} {m : Nat} {shape : Shape} {grp : OperandGroup α}
    (h : g.regionWith sub inline m = some (shape, grp)) :
    ∃ n, g.nodes[m]? = some n ∧ n.outs = [⟨.value, shape⟩] := by
  unfold Graph.regionWith at h
  split at h
  · rename_i ins outs op refs hnode
    split at h
    · rename_i E hE
      split at h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, -⟩ := h
        exact ⟨_, hnode, E.outs_eq⟩
      · cases h
    · cases h
  · cases h

/-- **A region computes its node.** Where the regions `sub` compute their nodes, node `m` has the
region `(shape, grp)` over them (`Graph.regionWith`) and evaluates to `x` on a table `pre` that
agrees with `e`, `x` is one value of shape `shape`, which the region's group computes from `e`,
and the group reads tensors in `e`. -/
theorem Fuse.regionWith_computes (A : Arithmetic α) (hA : Agrees A) {g : Graph}
    {e : Array (List (ErasedValue α))} {sub : Nat → Option (OperandGroup α)}
    (hsub : Fuse.RegionsCompute A e sub) {inline : Nat → Bool} {m : Nat} {shape : Shape}
    {grp : OperandGroup α} (hreg : g.regionWith sub inline m = some (shape, grp))
    {P : Payload α} {inputs : List (ErasedValue α)} {pre : Array (List (ErasedValue α))}
    (hpre : ∀ k, k < pre.size → pre[k]? = e[k]?) {n : Node} {x : List (ErasedValue α)}
    (hn : g.nodes[m]? = some n) (heval : Node.eval P inputs pre m n = .ok x) :
    ∃ t : Tensor α shape, x = [⟨⟨.value, shape⟩, t⟩] ∧ grp.Computes A e t ∧ grp.Readable e := by
  unfold Graph.regionWith at hreg
  split at hreg
  · rename_i ins outs op refs hnode
    rw [hnode, Option.some.injEq] at hn
    subst hn
    split at hreg
    · rename_i E hE
      split at hreg
      · rename_i groups hgroups
        simp only [Option.some.injEq, Prod.mk.injEq] at hreg
        obtain ⟨rfl, rfl⟩ := hreg
        simp only [Node.eval] at heval
        rw [evalOp_of_entry hE] at heval
        obtain ⟨values, xs, rule, -, hvals, hxs, hr, -, hx⟩ := Op.invoke_eq_ok heval
        -- The references read the same values in `e`.
        have hmem : ∀ ref ∈ refs.toList, ref.read e = ref.read pre := by
          intro ref href
          obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem href
          obtain ⟨hlen', hget'⟩ := Fuse.mapM_ok_get hvals
          have hlt' := Ref.read_lt (hget' k hk (by omega))
          unfold Ref.read
          rw [← hpre _ hlt']
        have hvalsE : refs.toList.mapM (·.read e) = .ok values := by
          rw [mapM_congr hmem]
          exact hvals
        obtain ⟨hglen, hgget⟩ := Fuse.mapM_some_get hgroups
        obtain ⟨hvlen, hvget⟩ := Fuse.mapM_ok_get hvalsE
        have hrefs_ins : refs.toList.length = ins.length := by
          rw [← Fuse.ofErased_length ins values xs hxs, hvlen]
        have hzip : (refs.toList.zip ins).length = ins.length := by
          rw [List.length_zip, hrefs_ins, Nat.min_self]
        have hshapesIns : ins.mapM valueShape? = some (ins.map (·.shape)) := by
          refine Fuse.mapM_valueShape ins fun p hp => ?_
          obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hp
          obtain ⟨s, hs⟩ := Fuse.operandGroup_port (hgget k (by omega) (by omega))
          simp only [List.getElem_zip] at hs
          exact ⟨s, hs⟩
        have hgl : groups.length = ins.length := by rw [hglen, hzip]
        obtain ⟨-, hvals_at⟩ := Fuse.values_at_shapes ins _ hshapesIns values xs hxs
        -- Each operand: the tensor it reads and its group.
        have hop : ∀ k (hk : k < groups.length), ∃ (s : Shape) (t : Tensor α s),
            readsTensor e refs.toList[k] s t ∧ values[k] = ⟨⟨.value, s⟩, t⟩ ∧
              Fuse.operandGroup sub inline m refs.toList[k] ⟨.value, s⟩ = some groups[k] := by
          intro k hk
          have hkv : k < values.length := by omega
          have hki : k < (ins.map (·.shape)).length := by simp; omega
          obtain ⟨t, ht⟩ := hvals_at k hkv hki
          have hgk := hgget k (by omega) hk
          simp only [List.getElem_zip] at hgk
          obtain ⟨s, hs⟩ := Fuse.operandGroup_port hgk
          have hshape : (ins.map (·.shape))[k] = s := by simp [hs]
          refine ⟨(ins.map (·.shape))[k], t, ?_, ht, ?_⟩
          · unfold readsTensor
            rw [hvget k (by omega) hkv, ht]
          · rw [hshape, ← hs]
            exact hgk
        have hcomp : ∀ k (hk : k < groups.length), ∀ (s : Shape) (t : Tensor α s),
            readsTensor e refs.toList[k] s t →
            groups[k].Computes A e t ∧ groups[k].Readable e := by
          intro k hk s t ht
          obtain ⟨s₀, t₀, ht₀, -, hgk⟩ := hop k hk
          have hst : (⟨⟨.value, s₀⟩, t₀⟩ : ErasedValue α) = ⟨⟨.value, s⟩, t⟩ := by
            unfold readsTensor at ht ht₀
            rw [ht₀] at ht
            exact Except.ok.inj ht
          obtain ⟨hs, htt⟩ := Fuse.eq_of_value_eq hst
          subst hs
          subst htt
          exact Fuse.operandGroup_computes A hsub hgk ht
        have hall : ∀ grp ∈ groups, grp.Readable e := by
          intro grp hgrp
          obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hgrp
          obtain ⟨s, t, ht, -, -⟩ := hop k hk
          exact (hcomp k hk s t ht).2
        refine ⟨Op.Entry.first E.outs_eq (rule.forward xs), ?_, ?_,
          Fuse.OperandGroup.place_reads e groups 0 hall⟩
        · rw [hx, Fuse.toErased_first E.outs_eq]
        · intro read base hfed i hi h64
          rw [Fuse.evalAt_bindLoads_operand, Expr.evalAt_bindLoads]
          set R : Reader α := fun k i => read (base + k) i with hR
          have hplaced := Fuse.OperandGroup.place_fed e R groups 0 (fun p hp s t ht i hi h64 => by
            simpa [hR] using hfed p hp s t ht i hi h64)
          refine E.sound A hA rule hr xs _ ?_ i hi h64
          refine Fuse.reads_of_values _ ins _ hshapesIns values xs hxs 0 ?_
          intro k hk s t hvk i hi h64
          have hkg : k < groups.length := by omega
          obtain ⟨s₀, t₀, ht₀, hv₀, -⟩ := hop k hkg
          rw [hv₀] at hvk
          obtain ⟨hs, htt⟩ := Fuse.eq_of_value_eq hvk
          subst hs
          subst htt
          obtain ⟨off, hoff, hfed'⟩ := hplaced k hkg
          have hget : (OperandGroup.place groups 0).1.getD k (.scalar 0) =
              groups[k].expr.bindLoads fun k'' => operand (off + k'') := by
            rw [List.getD_eq_getElem?_getD, hoff]
            rfl
          simp only [Nat.zero_add, hget]
          exact (hcomp k hkg s₀ t₀ ht₀).1 R off hfed' i hi h64
      · cases hreg
    · cases hreg
  · cases hreg

/-- **The inlined regions compute their nodes.** Where the table `e` holds the evaluations of the
graph's nodes, every region of `Graph.inlined`, at every depth, computes its node's output in `e`
and reads tensors in `e`. -/
theorem Fuse.inlined_compute (A : Arithmetic α) (hA : Agrees A) {g : Graph} {P : Payload α}
    {inputs : List (ErasedValue α)} {e : Array (List (ErasedValue α))}
    (hev : Fuse.Evaluated g P inputs e) {inline : Nat → Bool} :
    ∀ depth, Fuse.RegionsCompute A e (g.inlined inline depth)
  | 0 => fun _ _ h => by simp [Graph.inlined] at h
  | d + 1 => fun m grp h hm => by
    simp only [Graph.inlined, Option.map_eq_some_iff] at h
    obtain ⟨⟨shape, grp'⟩, hreg, rfl⟩ := h
    obtain ⟨n, hn, -⟩ := Fuse.regionWith_node hreg
    obtain ⟨pre, hpre, hagree, heval⟩ := hev m hm n hn
    obtain ⟨t, hx, hc, hr⟩ := Fuse.regionWith_computes A hA (Fuse.inlined_compute A hA hev d)
      hreg (fun k hk => hagree k (by omega)) hn heval
    exact ⟨shape, t, hx, hc, hr⟩

/-- **The fused node computes the consumer's output.** Where the table `e` holds the evaluations of
the graph's nodes and node `j`, with the region `(shape, grp)` (`Graph.region`), gives `x` on it,
the custom node of its region, with the region's program in the payload at `j`, gives `x` too, at a
scalar whose arithmetic computes its own operations and an output within the expression language's
addressing. -/
theorem Fuse.fused_eval {scalar : Scalar α} (hA : Agrees scalar.arithmetic) {g : Graph}
    {P P' : Payload α} {inputs : List (ErasedValue α)} {e : Array (List (ErasedValue α))}
    (hev : Fuse.Evaluated g P inputs e) {j : Nat} {inline : Nat → Bool} {depth : Nat}
    {shape : Shape} {grp : OperandGroup α} (hreg : g.region inline depth j = some (shape, grp))
    (hsize : shape.size < 2 ^ 64)
    (hP' : P'.custom? j = some (Program.ofExpression scalar grp.expr))
    {n : Node} {x : List (ErasedValue α)} (hn : g.nodes[j]? = some n)
    (horig : Node.eval P inputs e j n = .ok x) :
    Node.eval P' inputs e j (.op ⟨_, _, .custom "fused" grp.shapes shape⟩ grp.refs.toArray) =
      .ok x := by
  obtain ⟨t, hx, hcomp, hrl, hrreads⟩ := Fuse.regionWith_computes scalar.arithmetic hA
    (Fuse.inlined_compute scalar.arithmetic hA hev depth) hreg (fun _ _ => rfl) hn horig
  -- The fused node's inputs: one erased tensor per reference, and their pack.
  obtain ⟨vals, hmapvals, hvallen, hvalget⟩ := Fuse.readTensors_ok e grp.refs (fun p hp => by
    obtain ⟨s, t, -, ht⟩ := hrreads p hp (by omega)
    exact ⟨s, t, ht⟩)
  obtain ⟨pack, hpack⟩ := Fuse.ofErased_ok (vals := vals.toArray) grp.shapes 0 (fun p hp => by
    obtain ⟨s, t, hs, ht⟩ := hrreads p (by omega) hp
    refine ⟨⟨s, t⟩, ?_, hs⟩
    simpa using hvalget p (by omega) s t ht)
  set R := Reader.ofTensorPack pack with hR
  have hfed : grp.Fed e R 0 := by
    intro p hp s t ht i hi h64
    have hv : vals.toArray[0 + p]? = some ⟨s, t⟩ := by simpa using hvalget p hp s t ht
    obtain ⟨h, hr⟩ := reader_ofErased hpack p (by omega) hv
    simp only at h
    rw [Nat.zero_add, hR, hr i (h ▸ hi) h64]
    exact congrArg Except.ok (Fuse.getFlat_castShape h t i hi _)
  -- The fused program builds the output.
  have heval : (Program.ofExpression scalar grp.expr).eval pack shape = .ok t := by
    have hle : shape.size ≤ UInt64.size := Nat.le_of_lt (by simpa [UInt64.size] using hsize)
    rw [Program.eval_eq_reference]
    simp only [hle, ↓reduceIte]
    refine Fuse.generateFlatM_ok _ _ (fun idx => ?_)
    show grp.expr.evalAt scalar.arithmetic R idx.val.toUInt64 = _
    have := hcomp R 0 hfed idx.val idx.isLt (by have := idx.isLt; omega)
    rw [Fuse.evalAt_bindLoads_operand] at this
    simpa using this
  have hsizes : grp.refs.toArray.size = grp.shapes.length := by simpa using hrl
  rw [hx]
  simp only [Node.eval, evalOp, runCustom, hsizes, hP', customOutput, Array.mapM_eq_mapM_toList,
    ↓reduceIte]
  rw [hmapvals]
  simp only [Functor.map, Except.map, bind, Except.bind]
  rw [hpack]
  simp only [heval, Except.mapError, pure, Except.pure]

/-- **One region.** Node `j`, with a region `depth` levels of producers deep (`Graph.region`),
replaced at its own id by an `Op.custom` node whose program (`Kernel.Program.ofExpression`) is the
region's expression, reading the region's references, together with the payload that holds that
program at `j`; `none` where node `j` has no region. Every other node and the outputs are
unchanged. -/
def Graph.fuseAt (g : Graph) (P : Payload α) (scalar : Scalar α) (j : Nat)
    (inline : Nat → Bool) (depth : Nat) : Option (Graph × Payload α) :=
  match g.region inline depth j with
  | some (shape, grp) =>
    some ({ g with
        nodes := g.nodes.set! j (.op ⟨_, _, .custom "fused" grp.shapes shape⟩ grp.refs.toArray) },
      { P with custom? := fun i =>
          if i = j then some (Program.ofExpression scalar grp.expr) else P.custom? i })
  | none => none

/-- A node evaluates alike under two payloads that agree at its id. -/
theorem Fuse.node_eval_payload {P Q : Payload α} {inputs : List (ErasedValue α)}
    {e : Array (List (ErasedValue α))} {i : Nat} (hc : P.const? i = Q.const? i)
    (hcu : P.custom? i = Q.custom? i) (n : Node) (v : List (ErasedValue α)) :
    n.eval P inputs e i = .ok v ↔ n.eval Q inputs e i = .ok v := by
  have := Node.eval_ok_iff_mapRefs (P := P) (Q := Q) (inputs := inputs) (e := e) (e' := e)
    (i := i) (i' := i) (f := id) (n := n) hc hcu (fun _ _ _ => Iff.rfl) v
  rwa [Node.mapRefs_id] at this


/-- **Fusing a region keeps evaluation.** At a scalar whose kernel arithmetic computes its own
operations (`Fuse.Agrees`), where node `j`'s outputs are within the expression language's unsigned
addressing, the graph with node `j` fused (`Graph.fuseAt`), with its payload, evaluates to `ys` on
every inputs where the graph does. -/
theorem Graph.eval_fuseAt {scalar : Scalar α} (hA : Agrees scalar.arithmetic) {g g' : Graph}
    {P P' : Payload α} {j : Nat} {inline : Nat → Bool} {depth : Nat}
    (hfuse : g.fuseAt P scalar j inline depth = some (g', P'))
    (hsize : ∀ n, g.nodes[j]? = some n → ∀ p ∈ n.outs, p.shape.size < 2 ^ 64)
    {inputs ys : List (ErasedValue α)} (h : g.eval P inputs = .ok ys) :
    g'.eval P' inputs = .ok ys := by
  unfold Graph.fuseAt at hfuse
  split at hfuse
  · rename_i shape grp hreg
    simp only [Option.some.injEq, Prod.mk.injEq] at hfuse
    obtain ⟨rfl, rfl⟩ := hfuse
    obtain ⟨n, hj, houts⟩ := Fuse.regionWith_node hreg
    set node' : Node := .op ⟨_, _, .custom "fused" grp.shapes shape⟩ grp.refs.toArray
      with hnode'
    have hjlt : j < g.nodes.size := (Array.getElem?_eq_some_iff.1 hj).1
    have hjn : g.nodes[j] = n := (Array.getElem?_eq_some_iff.1 hj).2
    set prog := Program.ofExpression scalar grp.expr with hprog
    set P' : Payload α := { P with custom? := fun i => if i = j then some prog else P.custom? i }
      with hP'def
    -- The payloads agree at every other id.
    have hpay : ∀ i, i ≠ j → ∀ (e : Array (List (ErasedValue α))) (n : Node) v,
        n.eval P inputs e i = .ok v ↔ n.eval P' inputs e i = .ok v := by
      intro i hi e n v
      have hcu : P.custom? i = P'.custom? i := by
        simp [hP'def, hi]
      exact Fuse.node_eval_payload (P := P) (Q := P') rfl hcu n v
    -- The node list, split at `j`.
    set A := g.nodes.toList.take j with hAdef
    set B := g.nodes.toList.drop (j + 1) with hBdef
    have hlenA : A.length = j := by simp [hAdef]; omega
    have hsplit : g.nodes.toList = A ++ [n] ++ B := by
      have hj' : j < g.nodes.toList.length := by simpa using hjlt
      conv_lhs => rw [← List.take_append_drop j g.nodes.toList, List.drop_eq_getElem_cons hj']
      simp [hAdef, hBdef, hjn]
    have hsplit' : (g.nodes.set! j node').toList = A ++ [node'] ++ B := by
      have hj' : j < (g.nodes.set! j node').toList.length := by simpa using hjlt
      conv_lhs =>
        rw [← List.take_append_drop j (g.nodes.set! j node').toList,
          List.drop_eq_getElem_cons hj']
      simp [hAdef, hBdef, Array.set!, List.take_set_of_le, List.drop_set_of_lt]
    unfold Graph.eval Graph.run at h ⊢
    obtain ⟨W, hW, hys⟩ := Except.bind_eq_ok_iff.1 h
    refine Except.bind_eq_ok_iff.2 ⟨W, ?_, hys⟩
    rw [hsplit] at hW
    rw [hsplit']
    rw [runFrom_append, runFrom_append] at hW ⊢
    obtain ⟨e₁, he₁, hW⟩ := Except.bind_eq_ok_iff.1 hW
    obtain ⟨eA, heA, he₁⟩ := Except.bind_eq_ok_iff.1 he₁
    obtain ⟨hszA, -⟩ := runFrom_prefix A #[] eA heA
    simp only [Array.size_empty, Nat.zero_add] at hszA
    rw [runFrom_cons] at he₁
    obtain ⟨x, hx, he₁⟩ := Except.bind_eq_ok_iff.1 he₁
    simp only [runFrom_nil, pure, Except.pure, Except.ok.injEq] at he₁
    subst he₁
    -- The nodes before `j` run alike.
    have heA' := (runFrom_congr A A #[] rfl (fun t ht e he v => by
      simp only [Array.size_empty, Nat.zero_add] at he
      exact hpay e.size (by omega) e A[t] v) eA).1 heA
    -- Node `j`: the fused node gives the consumer's outputs.
    have hev : Fuse.Evaluated g P inputs eA := Fuse.evaluated_of_run heA fun m n hm hn => by
      have hmj : m < j := by omega
      simp only [hAdef, List.getElem?_take, hmj, ↓reduceIte, Array.getElem?_toList]
      exact hn
    have hsizeE : shape.size < 2 ^ 64 := hsize n hj ⟨.value, shape⟩ (by simp [houts])
    have hx' : Node.eval P' inputs eA eA.size node' = .ok x := by
      rw [hszA, hlenA] at hx ⊢
      have hcj : P'.custom? j = some prog := by simp [hP'def]
      exact Fuse.fused_eval hA hev hreg hsizeE hcj hj hx
    -- The nodes after `j` run alike.
    have hB := (runFrom_congr B B (eA.push x) rfl (fun t ht e he v => by
      simp only [Array.size_push] at he
      exact hpay e.size (by omega) e B[t] v) W).1 hW
    rw [heA']
    simp only [bind, Except.bind, runFrom_cons, hx', runFrom_nil, pure, Except.pure]
    exact hB
  · cases hfuse

/-! ## Dropping the nodes nothing reads -/

/-- The number of positions below `i` that `keep` keeps: a kept position's new id. -/
def Fuse.newId (keep : Nat → Bool) (i : Nat) : Nat := (List.range i).countP keep

theorem Fuse.newId_succ (keep : Nat → Bool) (i : Nat) :
    Fuse.newId keep (i + 1) = Fuse.newId keep i + if keep i then 1 else 0 := by
  simp only [Fuse.newId, List.range_succ, List.countP_append, List.countP_singleton]

theorem Fuse.newId_mono (keep : Nat → Bool) {i n : Nat} (h : i ≤ n) :
    Fuse.newId keep i ≤ Fuse.newId keep n := by
  induction n with
  | zero => obtain rfl : i = 0 := by omega
            exact Nat.le_refl _
  | succ n ih =>
    rcases Nat.lt_or_ge i (n + 1) with hlt | hge
    · have := ih (by omega)
      rw [Fuse.newId_succ]
      omega
    · obtain rfl : i = n + 1 := by omega
      exact Nat.le_refl _

theorem Fuse.newId_lt (keep : Nat → Bool) {i n : Nat} (hk : keep i = true) (h : i < n) :
    Fuse.newId keep i < Fuse.newId keep n := by
  have := Fuse.newId_mono keep (show i + 1 ≤ n by omega)
  rw [Fuse.newId_succ, hk] at this
  simp at this
  omega

/-- A reference renumbered to the kept positions. -/
def Fuse.renumber (keep : Nat → Bool) (r : Ref) : Ref := ⟨Fuse.newId keep r.node, r.out⟩

/-- The steps that `keep` keeps, from position `base` on, each renumbered. -/
def Fuse.keptNodes (keep : Nat → Bool) : List Node → Nat → List Node
  | [], _ => []
  | n :: l, base =>
    if keep base then n.mapRefs (Fuse.renumber keep) :: Fuse.keptNodes keep l (base + 1)
    else Fuse.keptNodes keep l (base + 1)

/-- The table `e'` holds the kept entries of `e`, each at its new id. -/
def Fuse.KeptTable (keep : Nat → Bool) (e e' : Array (List (ErasedValue α))) : Prop :=
  e'.size = Fuse.newId keep e.size ∧ ∀ i, i < e.size → keep i = true →
    e'[Fuse.newId keep i]? = e[i]?

/-- **Skipping steps nothing kept reads.** A run of `l` from `e` that succeeds gives, for the
kept steps renumbered (`Fuse.keptNodes`), a run from a table holding `e`'s kept entries that
succeeds with a table holding the result's kept entries, where every kept step reads only kept
entries before it and the payloads agree at each kept id and its new id. -/
theorem Fuse.run_kept {P Q : Payload α} {inputs : List (ErasedValue α)} (keep : Nat → Bool)
    (hP : ∀ i, keep i = true → P.const? i = Q.const? (Fuse.newId keep i) ∧
      P.custom? i = Q.custom? (Fuse.newId keep i)) :
    ∀ (l : List Node) (e e' : Array (List (ErasedValue α))), Fuse.KeptTable keep e e' →
      (∀ t (ht : t < l.length), keep (e.size + t) = true →
        ∀ r ∈ l[t].reads, r.node < e.size + t ∧ keep r.node = true) →
      ∀ W, runFrom (Node.eval P inputs) e l = .ok W →
        ∃ W', runFrom (Node.eval Q inputs) e' (Fuse.keptNodes keep l e.size) = .ok W' ∧
          Fuse.KeptTable keep W W'
  | [], e, e', hk, _, W, hW => by
    simp only [runFrom_nil, pure, Except.pure, Except.ok.injEq] at hW
    subst hW
    exact ⟨e', by simp [Fuse.keptNodes, runFrom_nil, pure, Except.pure], hk⟩
  | n :: l, e, e', hk, hreads, W, hW => by
    rw [runFrom_cons] at hW
    obtain ⟨x, hx, hW⟩ := Except.bind_eq_ok_iff.1 hW
    have hrest : ∀ t (ht : t < l.length), keep ((e.push x).size + t) = true →
        ∀ r ∈ l[t].reads, r.node < (e.push x).size + t ∧ keep r.node = true := by
      intro t ht hkt r hr
      have := hreads (t + 1) (by simp; omega) (by simpa [Nat.add_assoc, Nat.add_comm 1 t] using hkt)
        r (by simpa using hr)
      simpa [Nat.add_assoc, Nat.add_comm 1 t] using this
    obtain ⟨hsz, hent⟩ := hk
    by_cases hkeep : keep e.size = true
    · -- A kept step runs on both sides, reading alike.
      have hreads0 := hreads 0 (by simp) (by simpa using hkeep)
      have hx' : (n.mapRefs (Fuse.renumber keep)).eval Q inputs e' e'.size = .ok x := by
        have hpq := hP e.size hkeep
        rw [hsz]
        refine (Node.eval_ok_iff_mapRefs hpq.1 hpq.2 (fun r hr v => ?_) x).1 hx
        obtain ⟨hlt, hkr⟩ := hreads0 r (by simpa using hr)
        simp only [Nat.add_zero] at hlt
        unfold Ref.read Fuse.renumber
        simp only
        rw [hent r.node hlt hkr]
        cases (e[r.node]? >>= fun x => x[r.out]?) <;>
          simp [pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
      have hk' : Fuse.KeptTable keep (e.push x) (e'.push x) := by
        refine ⟨by simp [hsz, Fuse.newId_succ, hkeep], fun i hi hki => ?_⟩
        simp only [Array.size_push] at hi
        by_cases hie : i < e.size
        · have hlt' : Fuse.newId keep i < e'.size := by
            rw [hsz]
            exact Fuse.newId_lt keep hki hie
          have h₁ : ¬ Fuse.newId keep i = e'.size := by omega
          have h₂ : ¬ i = e.size := by omega
          simp only [Array.getElem?_push, h₁, h₂, ↓reduceIte]
          exact hent i hie hki
        · have hieq : i = e.size := by omega
          subst hieq
          rw [Array.getElem?_push_size, ← hsz, Array.getElem?_push_size]
      obtain ⟨W', hW', hkW⟩ := Fuse.run_kept keep hP l (e.push x) (e'.push x) hk' hrest W hW
      refine ⟨W', ?_, hkW⟩
      simp only [Fuse.keptNodes, hkeep, ↓reduceIte, runFrom_cons, hx', bind, Except.bind]
      simpa using hW'
    · -- A step nothing keeps runs on the left only.
      have hk' : Fuse.KeptTable keep (e.push x) e' := by
        refine ⟨by simp [hsz, Fuse.newId_succ, hkeep], fun i hi hki => ?_⟩
        simp only [Array.size_push] at hi
        have hie : i < e.size := by
          by_contra hge
          have : i = e.size := by omega
          subst this
          exact hkeep hki
        have h₂ : ¬ i = e.size := by omega
        simp only [Array.getElem?_push, h₂, ↓reduceIte]
        exact hent i hie hki
      obtain ⟨W', hW', hkW⟩ := Fuse.run_kept keep hP l (e.push x) e' hk' hrest W hW
      refine ⟨W', ?_, hkW⟩
      simp only [Fuse.keptNodes, hkeep, Bool.false_eq_true, ↓reduceIte]
      simpa using hW'

/-- The kept positions below `n`, in order: the old id of each new id. -/
def Fuse.keptIds (keep : Nat → Bool) (n : Nat) : List Nat := (List.range n).filter keep

theorem Fuse.keptIds_getElem? (keep : Nat → Bool) :
    ∀ {n i : Nat}, i < n → keep i = true → (Fuse.keptIds keep n)[Fuse.newId keep i]? = some i
  | 0, _, h, _ => absurd h (by omega)
  | n + 1, i, h, hk => by
    have hlen : (Fuse.keptIds keep n).length = Fuse.newId keep n := by
      simp [Fuse.keptIds, Fuse.newId, List.countP_eq_length_filter]
    simp only [Fuse.keptIds, List.range_succ, List.filter_append] at hlen ⊢
    rcases Nat.lt_or_ge i n with hlt | hge
    · rw [List.getElem?_append_left (by rw [hlen]; exact Fuse.newId_lt keep hk hlt)]
      exact Fuse.keptIds_getElem? keep hlt hk
    · obtain rfl : i = n := by omega
      rw [List.getElem?_append_right (by omega), hlen, Nat.sub_self]
      simp [hk]

/-- The live marks of a graph's nodes: the node of each output is live, and so is every node that
a live node reads, marked from the last node down. -/
def Graph.liveMarks (g : Graph) : Array Bool :=
  let init := g.outputs.foldl (fun m r => m.setIfInBounds r.node true)
    (Array.replicate g.nodes.size false)
  (List.range g.nodes.size).reverse.foldl (fun m i =>
    if m.getD i false then
      ((g.nodes[i]?.map Node.reads).getD #[]).foldl (fun m r => m.setIfInBounds r.node true) m
    else m) init

/-- Live marks are one per node. -/
theorem Graph.size_liveMarks (g : Graph) : g.liveMarks.size = g.nodes.size := by
  have hset : ∀ (rs : List Ref) (m : Array Bool),
      (rs.foldl (fun m r => m.setIfInBounds r.node true) m).size = m.size := by
    intro rs
    induction rs with
    | nil => intro m; rfl
    | cons r rs ih => intro m; rw [List.foldl_cons, ih]; simp
  unfold Graph.liveMarks
  simp only
  generalize (List.range g.nodes.size).reverse = L
  have hinit : (g.outputs.foldl (fun m r => m.setIfInBounds r.node true)
      (Array.replicate g.nodes.size false)).size = g.nodes.size := by
    rw [← Array.foldl_toList, hset]
    simp
  revert hinit
  generalize g.outputs.foldl (fun m r => m.setIfInBounds r.node true)
    (Array.replicate g.nodes.size false) = m0
  intro hinit
  induction L generalizing m0 with
  | nil => exact hinit
  | cons i L ih =>
    rw [List.foldl_cons]
    apply ih
    split
    · rw [← Array.foldl_toList, hset]; exact hinit
    · exact hinit

/-- Whether marks are closed: every output's node is live and a node, and every live node reads
only live nodes before it. `Graph.prune` checks its marks so. -/
def Graph.liveClosed (g : Graph) (live : Array Bool) : Bool :=
  g.outputs.all (fun r => live.getD r.node false && decide (r.node < g.nodes.size)) &&
    (List.range g.nodes.size).all fun i => !live.getD i false ||
      ((g.nodes[i]?.map Node.reads).getD #[]).all fun r =>
        decide (r.node < i) && live.getD r.node false

/-- **Dropping unread nodes.** The graph without the nodes that no output depends on, the others
renumbered in order (`Fuse.keptNodes`), with the payload read at their old ids; the graph itself
where the live marks are not closed (`Graph.liveClosed`). -/
def Graph.prune (g : Graph) (P : Payload α) : Graph × Payload α :=
  let live := g.liveMarks
  if g.liveClosed live then
    let keep := fun i => live.getD i false
    let ids := Fuse.keptIds keep g.nodes.size
    ({ nodes := (Fuse.keptNodes keep g.nodes.toList 0).toArray
       outputs := g.outputs.map (Fuse.renumber keep) },
     { const? := fun k => ids[k]?.bind P.const?, custom? := fun k => ids[k]?.bind P.custom? })
  else (g, P)

/-- **Dropping unread nodes keeps evaluation.** Where the graph evaluates to `ys`, the pruned
graph (`Graph.prune`) evaluates to `ys` too. -/
theorem Graph.eval_prune (g : Graph) (P : Payload α) {inputs ys : List (ErasedValue α)}
    (h : g.eval P inputs = .ok ys) : (g.prune P).1.eval (g.prune P).2 inputs = .ok ys := by
  unfold Graph.prune
  by_cases hclosed : g.liveClosed g.liveMarks = true
  · simp only [hclosed, ↓reduceIte]
    set keep := fun i => g.liveMarks.getD i false with hkeep
    simp only [Graph.liveClosed, Bool.and_eq_true, Array.all_eq_true, List.all_eq_true,
      List.mem_range, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hclosed
    obtain ⟨houts, hnodes⟩ := hclosed
    unfold Graph.eval Graph.run at h ⊢
    obtain ⟨W, hW, hys⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨hWsz, -⟩ := runFrom_prefix _ #[] W hW
    simp only [Array.size_empty, Array.length_toList, Nat.zero_add] at hWsz
    set Q : Payload α := { const? := fun k => (Fuse.keptIds keep g.nodes.size)[k]?.bind P.const?
                           custom? := fun k => (Fuse.keptIds keep g.nodes.size)[k]?.bind P.custom? }
      with hQ
    have hP : ∀ i, keep i = true →
        P.const? i = Q.const? (Fuse.newId keep i) ∧
          P.custom? i = Q.custom? (Fuse.newId keep i) := by
      intro i hi
      have hlt : i < g.nodes.size := by
        rw [← Graph.size_liveMarks]
        simp only [hkeep, Array.getD] at hi
        split at hi
        · assumption
        · cases hi
      simp only [hQ]
      rw [Fuse.keptIds_getElem? keep hlt hi]
      simp
    obtain ⟨W', hW', hkW⟩ := Fuse.run_kept (Q := Q) keep hP g.nodes.toList #[] #[]
      ⟨by simp [Fuse.newId], fun i hi => absurd hi (by simp)⟩
      (fun t ht hkt r hr => by
        simp only [Array.size_empty, Nat.zero_add] at hkt ⊢
        have ht' : t < g.nodes.size := by simpa using ht
        have hn := hnodes t ht'
        rcases hn with hdead | hlive
        · simp only [hkeep] at hkt
          rw [hdead] at hkt
          cases hkt
        · have hget : g.nodes[t]? = some g.nodes[t] := Array.getElem?_eq_getElem ht'
          simp only [hget, Option.map_some, Option.getD_some] at hlive
          have hr' : r ∈ g.nodes[t].reads := by simpa using hr
          obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hr'
          exact hlive i hi) W hW
    refine Except.bind_eq_ok_iff.2 ⟨W', by simpa using hW', ?_⟩
    rw [Array.toList_map, List.mapM_map]
    refine (mapM_ok_iff_of_forall (fun r hr v => ?_) ys).1 hys
    obtain ⟨k, hk, hkeq⟩ := List.getElem_of_mem hr
    obtain ⟨hkr, hrn⟩ := houts k (by simpa using hk)
    have hkeq' : g.outputs[k] = r := by simpa using hkeq
    rw [hkeq'] at hkr hrn
    obtain ⟨-, hent⟩ := hkW
    unfold Ref.read Fuse.renumber
    simp only [Function.comp]
    rw [hent r.node (by omega) hkr]
    cases (W[r.node]? >>= fun x => x[r.out]?) <;>
      simp [pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
  · simp only [hclosed, Bool.false_eq_true, ↓reduceIte]
    exact h

/-! ## The planner -/

/-- The number of references to each node: by later nodes and by the outputs. -/
def Graph.readers (g : Graph) : Array Nat :=
  let count := fun (m : Array Nat) (r : Ref) => m.modify r.node (· + 1)
  g.outputs.foldl count (g.nodes.foldl (fun m n => n.reads.foldl count m)
    (Array.replicate g.nodes.size 0))

/-- Whether node `j`'s outputs are within the expression language's unsigned addressing. -/
def Graph.addressable (g : Graph) (j : Nat) : Bool :=
  match g.nodes[j]? with
  | some n => n.outs.all fun p => decide (p.shape.size < 2 ^ 64)
  | none => false

/-- The passes through the bodies of an expression's folds (`Kernel.Expr.fold`), the loops each
entry runs, `0` without a fold; a count that is no literal counts as `2 ^ 64`. -/
def Fuse.foldSteps : {Γ : List Ty} → {t : Ty} → Expr α Γ t → Nat
  | _, _, .fold count x body =>
    (match count with
      | .index n => n.toNat
      | _ => 2 ^ 64) * (Fuse.foldSteps body + 1) + Fuse.foldSteps x
  | _, _, .scalar _ | _, _, .index _ | _, _, .predicate _ | _, _, .var _ => 0
  | _, _, .load _ i => Fuse.foldSteps i
  | _, _, .binary _ x y | _, _, .indexBinary _ x y | _, _, .compare _ x y
  | _, _, .indexCompare _ x y => Fuse.foldSteps x + Fuse.foldSteps y
  | _, _, .neg x | _, _, .unary _ x | _, _, .test _ x => Fuse.foldSteps x
  | _, _, .fma x y z => Fuse.foldSteps x + Fuse.foldSteps y + Fuse.foldSteps z
  | _, _, .cond p x y => Fuse.foldSteps p + Fuse.foldSteps x + Fuse.foldSteps y
  | _, _, .letIn v b => Fuse.foldSteps v + Fuse.foldSteps b

/-- The number of loads of an expression. -/
def Fuse.loads : {Γ : List Ty} → {t : Ty} → Expr α Γ t → Nat
  | _, _, .scalar _ | _, _, .index _ | _, _, .predicate _ | _, _, .var _ => 0
  | _, _, .load _ i => Fuse.loads i + 1
  | _, _, .binary _ x y | _, _, .indexBinary _ x y | _, _, .compare _ x y
  | _, _, .indexCompare _ x y => Fuse.loads x + Fuse.loads y
  | _, _, .neg x | _, _, .unary _ x | _, _, .test _ x => Fuse.loads x
  | _, _, .fma x y z => Fuse.loads x + Fuse.loads y + Fuse.loads z
  | _, _, .cond p x y | _, _, .fold p x y => Fuse.loads p + Fuse.loads x + Fuse.loads y
  | _, _, .letIn v b => Fuse.loads v + Fuse.loads b

/-- Whether the planner inlines node `m` into its reader: one node reads it, and its entry reads
each input once at most, without a fold, so a reader that reads it at several indices (a broadcast
of a sum) runs no sum more than once an entry. -/
def Graph.inlinable (g : Graph) (readers : Array Nat) (m : Nat) : Bool :=
  readers.getD m 0 == 1 &&
    match g.nodes[m]? with
    | some (.op ⟨ins, _, op⟩ _) => ((op.entry? (α := α)).map fun e =>
        Fuse.foldSteps e.expr == 0 && decide (Fuse.loads e.expr ≤ ins.length)).getD false
    | _ => true

/-- Whether the planner makes node `j` a region: its outputs are addressable, and its entry folds at
most `256` steps, since a region runs one thread an entry and a longer sum is faster in its
operator's own kernel, which runs a block of threads a fiber. -/
def Graph.fusible (g : Graph) (j : Nat) : Bool :=
  g.addressable j &&
    match g.nodes[j]? with
    | some (.op ⟨_, _, op⟩ _) =>
      ((op.entry? (α := α)).map fun e => decide (Fuse.foldSteps e.expr ≤ 256)).getD false
    | _ => false

/-- One step of the planner at node `j`: its region `depth` levels deep (`Graph.fuseAt`),
inlining the producers that `Graph.inlinable` picks, where `Graph.fusible` holds; the graph
unchanged otherwise. -/
def Graph.fuseStep (scalar : Scalar α) (readers : Array Nat) (depth : Nat) (gp : Graph × Payload α)
    (j : Nat) : Graph × Payload α :=
  if gp.1.fusible (α := α) j then
    match gp.1.fuseAt gp.2 scalar j (gp.1.inlinable (α := α) readers) depth with
    | some gp' => gp'
    | none => gp
  else gp

/-- **The regions of a graph.** Every node with an entry of at most `256` fold steps
(`Graph.fusible`), from the last, becomes its region (`Graph.fuseStep`): the producers with an entry
that only one node reads and whose entry neither folds nor reads an input twice
(`Graph.inlinable`), up to `depth` levels deep, computed in place. A consumer is planned before its
producers, so it inlines them as the graph has them, and the nodes nothing reads any more are
dropped (`Graph.prune`). The plan is not trusted: each region is correct by `Graph.eval_fuseAt` and
the dropping by `Graph.eval_prune`, so the planned graph evaluates as the graph does
(`Graph.eval_fuse`). That needs a scalar whose kernel arithmetic computes its own operations, so the
planner asks for the proof (`Fuse.agrees_float32`, `Fuse.agrees_float`): the kernels of a configured
format have no functions of one scalar, and an exponential fused there would be another function.
Each producer is inlined where its one reader reads it, so a region's expression is no larger than
the entries it covers. -/
def Graph.fuse (g : Graph) (P : Payload α) [scalar : Scalar α] (_agrees : Agrees scalar.arithmetic)
    (depth : Nat := 16) : Graph × Payload α :=
  let gp := (List.range g.nodes.size).reverse.foldl (Graph.fuseStep scalar g.readers depth) (g, P)
  gp.1.prune gp.2

/-- A step of the planner keeps evaluation. -/
theorem Graph.eval_fuseStep {scalar : Scalar α} (hA : Agrees scalar.arithmetic)
    (readers : Array Nat) (depth : Nat) {gp : Graph × Payload α} (j : Nat)
    {inputs ys : List (ErasedValue α)}
    (h : gp.1.eval gp.2 inputs = .ok ys) :
    (Graph.fuseStep scalar readers depth gp j).1.eval (Graph.fuseStep scalar readers depth gp j).2
      inputs = .ok ys := by
  unfold Graph.fuseStep
  split
  · rename_i haddr
    split
    · rename_i gp' hfuse
      refine Graph.eval_fuseAt hA hfuse (fun n hn p hp => ?_) h
      simp only [Graph.fusible, Bool.and_eq_true] at haddr
      have haddr := haddr.1
      simp only [Graph.addressable, hn, List.all_eq_true, decide_eq_true_eq] at haddr
      exact haddr p hp
    · exact h
  · exact h

/-- **Planning keeps evaluation.** At a scalar whose kernel arithmetic computes its own operations,
where the graph evaluates to `ys`, the planned graph (`Graph.fuse`) with its payload evaluates to
`ys` too. -/
theorem Graph.eval_fuse {scalar : Scalar α} (hA : Agrees scalar.arithmetic) (g : Graph)
    (P : Payload α) (depth : Nat) {inputs ys : List (ErasedValue α)}
    (h : g.eval P inputs = .ok ys) :
    (g.fuse P hA depth).1.eval (g.fuse P hA depth).2 inputs = .ok ys := by
  unfold Graph.fuse
  apply Graph.eval_prune
  have key : ∀ (L : List Nat) (gp : Graph × Payload α), gp.1.eval gp.2 inputs = .ok ys →
      (L.foldl (Graph.fuseStep scalar g.readers depth) gp).1.eval
        (L.foldl (Graph.fuseStep scalar g.readers depth) gp).2 inputs = .ok ys := by
    intro L
    induction L with
    | nil => intro gp h; exact h
    | cons j L ih =>
      intro gp h
      rw [List.foldl_cons]
      exact ih _ (Graph.eval_fuseStep hA g.readers depth j h)
  exact key _ (g, P) h

end TorchLean.IR
