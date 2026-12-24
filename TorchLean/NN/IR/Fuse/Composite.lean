/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Fuse.Region
public import TorchLean.Tensor.Layers.Normalization.LayerNorm

/-!
# Composites as one entry

A part of a composite operation that the eager tape runs on whole buffers is written once, as a
graph of primitives, and `Graph.entry?` gives its one output's entry as one expression over the
graph's inputs: the region of the output's node with every producer computed in place
(`Graph.region`). `Graph.entry?_sound` proves that the expression computes the graph's output, for
every graph and inputs, at a scalar whose kernel arithmetic computes its own operations
(`Fuse.Agrees`). `TorchLean.NN.LibTorch.Region` makes the expression one kernel.

* `rowDifferentialGraph`: `Normalization.rowDifferential` at the two row means it takes
  (`eval_rowDifferentialGraph`, `rowDifferentialGraph_sound`), the entries of layer normalization's
  input pullback.
-/

@[expose] public section

namespace TorchLean.IR

open Kernel Fuse

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- The graph input whose value `r` reads, where `r` is the output of an input node at a value
port. -/
def Graph.inputIndex? (g : Graph) (r : Ref) : Option Nat :=
  match g.nodes[r.node]? with
  | some (.input k ⟨.value, _⟩) => if r.out = 0 then some k else none
  | _ => none

/-- The entry of the one output of `g`, with its shape, as one expression whose operand `k` is
graph input `k`: the region of the output's node with every producer computed in place, up to
`depth` levels deep. `none` where the graph has several outputs, a node without an entry
(`Op.entry?`), or more levels. -/
def Graph.entry? (g : Graph) (depth : Nat := 16) : Option (Shape × Expr α [.index] .scalar) :=
  match g.outputs.toList with
  | [r] =>
    match g.region (fun _ => true) depth r.node with
    | some (shape, grp) =>
      match grp.refs.mapM g.inputIndex? with
      | some inputs =>
        if r.out = 0 then
          some (shape, grp.expr.bindLoads fun k => operand (inputs.getD k 0))
        else none
      | none => none
    | none => none
  | _ => none

/-- An input node at a value port whose graph input is read at the reference `r`: where `r` reads
the tensor `t` in a table of the graph's evaluations, graph input `g.inputIndex? r` is `t`. -/
theorem Graph.inputs_of_inputIndex? {g : Graph} {P : Payload α} {inputs : List (ErasedValue α)}
    {e : Array (List (ErasedValue α))} (hev : Fuse.Evaluated g P inputs e) {r : Ref} {k : Nat}
    (hk : g.inputIndex? r = some k) {s : Shape} {t : Tensor α s} (ht : readsTensor e r s t) :
    inputs[k]? = some ⟨⟨.value, s⟩, t⟩ := by
  unfold Graph.inputIndex? at hk
  split at hk
  · rename_i k' s' hnode
    split at hk
    · rename_i hout
      obtain rfl := Option.some.inj hk
      have hlt : r.node < e.size := Ref.read_lt ht
      obtain ⟨pre, -, -, heval⟩ := hev r.node hlt _ hnode
      simp only [Node.eval] at heval
      split at heval
      · rename_i v hv
        cases hx : (⟨.value, s'⟩ : Port).read v with
        | error => simp [hx, bind, Except.bind] at heval
        | ok x =>
          have hr : r.read e = .ok ⟨⟨.value, s'⟩, x⟩ := by
            simp only [hx, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at heval
            unfold Ref.read
            simp [Array.getElem?_eq_getElem hlt, ← heval, hout, pure, Except.pure]
          unfold readsTensor at ht
          rw [ht] at hr
          rw [hv, Fuse.read_value_eq_ok hx, Except.ok.inj hr]
      · cases heval
    · cases hk
  · cases hk

/-- **The entry of a composite computes it.** Where `g.entry?` is `e` at the shape `shape` and the
graph evaluates to `ys` on `inputs`, `ys` is one value of that shape, and `e` gives its entry `i`
at index `i` for every reader that gives the entries of the inputs, at every kernel arithmetic that
computes the scalar's own operations (`Fuse.Agrees`), within the expression language's unsigned
addressing. The proof assumes no algebraic law. -/
theorem Graph.entry?_sound {A : Arithmetic α} (hA : Agrees A) {g : Graph} {depth : Nat}
    {shape : Shape} {e : Expr α [.index] .scalar} (h : g.entry? depth = some (shape, e))
    {P : Payload α} {inputs ys : List (ErasedValue α)} (heval : g.eval P inputs = .ok ys)
    {read : Reader α} (hread : ∀ k (s : Shape) (t : Tensor α s),
      inputs[k]? = some ⟨⟨.value, s⟩, t⟩ → ∀ i (hi : i < s.size), i < 2 ^ 64 →
        read k i.toUInt64 = .ok (Tensor.getFlat t ⟨i, hi⟩)) :
    ∃ y : Tensor α shape, ys = [⟨⟨.value, shape⟩, y⟩] ∧
      ∀ i (hi : i < shape.size), i < 2 ^ 64 →
        e.evalAt A read i.toUInt64 = .ok (Tensor.getFlat y ⟨i, hi⟩) := by
  unfold Graph.entry? at h
  split at h
  · rename_i r houts
    split at h
    · rename_i shape' grp hreg
      split at h
      · rename_i ks hks
        split at h
        · rename_i hout
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          unfold Graph.eval Graph.run at heval
          obtain ⟨W, hW, hys⟩ := Except.bind_eq_ok_iff.1 heval
          have hev : Fuse.Evaluated g P inputs W := Fuse.evaluated_of_run hW fun m n _ hn => by
            simpa using hn
          rw [houts] at hys
          obtain ⟨hlen, hget⟩ := Fuse.mapM_ok_get hys
          obtain ⟨v, rfl⟩ := List.length_eq_one_iff.1 (by simpa using hlen)
          have hr : r.read W = .ok v := by simpa using hget 0 (by simp) (by simp)
          have hlt := Ref.read_lt hr
          obtain ⟨n, hn, -⟩ := Fuse.regionWith_node hreg
          obtain ⟨pre, hpre, hagree, hstep⟩ := hev r.node hlt n hn
          obtain ⟨t, hx, hcomp, -, -⟩ := Fuse.regionWith_computes A hA
            (Fuse.inlined_compute A hA hev depth) hreg
            (fun k hk => hagree k (by omega)) hn hstep
          have hv : v = ⟨⟨.value, shape'⟩, t⟩ := by
            unfold Ref.read at hr
            simpa [Array.getElem?_eq_getElem hlt, hx, hout, pure, Except.pure] using hr.symm
          refine ⟨t, by rw [hv], fun i hi h64 => ?_⟩
          obtain ⟨hklen, hkget⟩ := Fuse.mapM_some_get hks
          have := hcomp (fun k i => read (ks.getD k 0) i) 0 (fun k hk s x hx i hi h64 => ?_)
            i hi h64
          · rw [Fuse.evalAt_bindLoads_operand] at this
            rw [Expr.evalAt_bindLoads]
            simp only [Nat.zero_add] at this
            exact this
          · have hk' : k < ks.length := by omega
            have := Graph.inputs_of_inputIndex? hev (hkget k hk hk') hx
            simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk'] using
              hread _ s x this i hi h64
        · cases h
      · cases h
    · cases h
  · cases h

/-! ## The row differential -/

section RowDifferential

variable (rows cols : Nat)

/-- `Normalization.rowDifferential` from the two row means it takes, as a graph of primitives:
`invStd ⊙ ((d - m) - xHat ⊙ q)` for the inputs `d` and `xHat` of shape `[rows, cols]` and `invStd`,
`m` and `q` of shape `[rows]`, each row vector broadcast along the rows. -/
def rowDifferentialGraph : Graph :=
  let s : Shape := [rows, cols]
  let spread : Operator := ⟨_, _, .broadcast (s := s.eraseIdx 1) (t := s) _
    (s.eraseIdx_broadcastDims 1)⟩
  { nodes := #[.input 0 (.value s), .input 1 (.value s), .input 2 (.value [rows]),
      .input 3 (.value [rows]), .input 4 (.value [rows]),
      .op spread #[⟨2, 0⟩], .op spread #[⟨3, 0⟩],
      .op spread #[⟨4, 0⟩],
      .op ⟨_, _, .sub (s := s)⟩ #[⟨0, 0⟩, ⟨6, 0⟩], .op ⟨_, _, .mul (s := s)⟩ #[⟨1, 0⟩, ⟨7, 0⟩],
      .op ⟨_, _, .sub (s := s)⟩ #[⟨8, 0⟩, ⟨9, 0⟩], .op ⟨_, _, .mul (s := s)⟩ #[⟨5, 0⟩, ⟨10, 0⟩]]
    outputs := #[⟨11, 0⟩] }

variable {rows cols}

/-- **The graph of the row differential computes it.** At the row means `m` and `q` of `d` and of
`d ⊙ xHat`, each a left fold divided once by `cols`, `rowDifferentialGraph` evaluates to
`Normalization.rowDifferential d xHat invStd`. -/
theorem eval_rowDifferentialGraph
    (d xHat : Tensor α [rows, cols]) (invStd : Tensor α [rows]) :
    let mean := fun t : Tensor α [rows, cols] => Tensor.map (Algebraic.divNat · cols)
      (Tensor.castShape (Tensor.reduce .sum t [⟨1, Nat.one_lt_two⟩] false)
        (Shape.reduce_singleton _ _) : Tensor α [rows])
    (rowDifferentialGraph rows cols).eval ({} : Payload α)
        [⟨.value [rows, cols], d⟩, ⟨.value [rows, cols], xHat⟩, ⟨.value [rows], invStd⟩,
          ⟨.value [rows], mean d⟩, ⟨.value [rows], mean (d * xHat)⟩] =
      .ok [⟨.value [rows, cols], Normalization.rowDifferential d xHat invStd⟩] := by
  intro mean
  have spread := fun (v : Tensor α [rows]) {e : Array (List (ErasedValue α))} {r : Ref}
      (h : r.read e = .ok ⟨.value [rows], v⟩) (P : Payload α) inputs id =>
    Node.eval_unary (payload := P) (inputs := inputs) (id := id)
      (.broadcast (s := ([rows, cols] : Shape).eraseIdx 1) _
        (Shape.eraseIdx_broadcastDims [rows, cols] 1)) rfl rfl (Op.rule?_broadcast _ _) h
  have push := fun {e : Array (List (ErasedValue α))} {n : Node} {v : ErasedValue α}
      {P : Payload α} {inputs : List (ErasedValue α)}
      (h : n.eval P inputs e e.size = .ok [v]) (rest : List Node) =>
    show runFrom (Node.eval P inputs) e (n :: rest) =
        runFrom (Node.eval P inputs) (e.push [v]) rest by rw [runFrom_cons, h]; rfl
  unfold Graph.eval Graph.run rowDifferentialGraph
  simp only [List.mapM_cons, List.mapM_nil]
  rw [push (Node.eval_input rfl), push (Node.eval_input rfl),
    push (Node.eval_input rfl), push (Node.eval_input rfl),
    push (Node.eval_input rfl), push (spread _ rfl _ _ _),
    push (spread _ rfl _ _ _), push (spread _ rfl _ _ _),
    push (Node.eval_binary _ rfl rfl Op.rule?_sub rfl rfl),
    push (Node.eval_binary _ rfl rfl Op.rule?_mul rfl rfl),
    push (Node.eval_binary _ rfl rfl Op.rule?_sub rfl rfl),
    push (Node.eval_binary _ rfl rfl Op.rule?_mul rfl rfl)]
  rfl

/-- **The kernel of the row differential computes it.** Where the entry of `rowDifferentialGraph`
exists, it has shape `[rows, cols]`, and at every kernel arithmetic that computes the scalar's own
operations it gives entry `i` of `Normalization.rowDifferential d xHat invStd` for a reader that
gives the entries of `d`, `xHat`, `invStd` and the row means of `d` and of `d ⊙ xHat`, each a left
fold divided once by `cols`. -/
theorem rowDifferentialGraph_sound {A : Arithmetic α}
    (hA : Agrees A) {depth : Nat} {shape : Shape} {e : Expr α [.index] .scalar}
    (h : (rowDifferentialGraph rows cols).entry? depth = some (shape, e))
    (d xHat : Tensor α [rows, cols]) (invStd : Tensor α [rows]) {read : Reader α}
    (hread :
      let mean := fun t : Tensor α [rows, cols] => Tensor.map (Algebraic.divNat · cols)
        (Tensor.castShape (Tensor.reduce .sum t [⟨1, Nat.one_lt_two⟩] false)
          (Shape.reduce_singleton _ _) : Tensor α [rows])
      ∀ k (s : Shape) (t : Tensor α s),
        ([⟨.value [rows, cols], d⟩, ⟨.value [rows, cols], xHat⟩, ⟨.value [rows], invStd⟩,
          ⟨.value [rows], mean d⟩, ⟨.value [rows], mean (d * xHat)⟩] :
            List (ErasedValue α))[k]? = some ⟨⟨.value, s⟩, t⟩ →
        ∀ i (hi : i < s.size), i < 2 ^ 64 → read k i.toUInt64 = .ok (Tensor.getFlat t ⟨i, hi⟩)) :
    ∃ hs : shape = [rows, cols], ∀ i (hi : i < shape.size), i < 2 ^ 64 →
      e.evalAt A read i.toUInt64 =
        .ok (Tensor.getFlat (Normalization.rowDifferential d xHat invStd) ⟨i, hs ▸ hi⟩) := by
  obtain ⟨y, hy, hval⟩ :=
    Graph.entry?_sound hA h (eval_rowDifferentialGraph d xHat invStd) hread
  obtain ⟨rfl, rfl⟩ := Fuse.eq_of_value_eq (List.cons.inj hy).1
  exact ⟨rfl, hval⟩

end RowDifferential

end TorchLean.IR
