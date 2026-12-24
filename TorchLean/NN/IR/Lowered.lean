/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Eval
public import TorchLean.NN.StateRole
public import TorchLean.NN.IR.Names

/-!
# Graphs with model state

`LoweredGraph` is the one bundle of a model on the hub: a graph of registered operators with its
payload, the reference of each value of the source computation (`refs`), the constant nodes that
read the model's state (`state`), each with its slot, role and name, and the names of its nodes
(`names`, `TorchLean.IR.Names`). A lowered Lean model is one
(`TorchLean.IR.lowerForward`, from `TorchLean.IR.OpGraph.toLoweredGraph`), and so is a capture
document read as a model at `Float` (`TorchLean.IR.Imported.bundle`). The graph's evaluation reads
only the graph and the payload, so CROWN, the exporter (`TorchLean.PyTorch.emit`) and every theorem
about `Graph.eval` read a bundle as its graph.

`Imported` is a bundle's lifted form, in which it runs at every scalar: the graph with each constant
at a port of the scalar read as a graph input after the data inputs, one input per slot of the
state, in slot order, then one buffer per other such constant, in node order, the state's initial
values as `Float` tensors, and only Boolean, integer and index constants left (`Native`), with the
bundle's names. `LoweredGraph.lift` computes it from a bundle at `Float`, reading each node's graph
input from `LoweredGraph.liftTable`, which builds the first read of each node (`readAt`), the
position of each slot (`slotIndex`) and of each buffer (`positions`) once, so lifting takes one pass
over the nodes; `getElem?_liftTable` proves that the table is `liftIndex` at every node. The slots
and their first reads compile to a hash set and a hash map built in one pass (`slots_eq_slotsFast`
and `slotReads_eq_slotReadsFast`, by `@[csimp]`). `LoweredGraph.run_lift` proves that the lifted
graph, on the data inputs followed by the lifted values, runs as the bundle's graph, where every
read of one slot gives one tensor and the payload holds no custom program. Its step is
`IR.Graph.run_liftConsts`: a constant read as a graph input that holds the same tensor keeps every
run.
-/

@[expose] public section

namespace TorchLean.Port

variable {α : Type} [Storage α]

/-- The tensor that a port of the scalar carries, with its shape, and none at a Boolean, integer or
index port. -/
def scalarTensor? : (p : Port) → p.Carrier α → Option (Σ s : Shape, Tensor α s)
  | ⟨.value, s⟩, x => some ⟨s, x⟩
  | ⟨.frozen, s⟩, x => some ⟨s, x⟩
  | ⟨.detached, s⟩, x => some ⟨s, x⟩
  | _, _ => none

/-- A tensor that a port of the scalar carries reads at that port from the value port of its
shape. -/
theorem read_of_scalarTensor? {p : Port} {y : p.Carrier α} {s : Shape} {x : Tensor α s}
    (h : p.scalarTensor? y = some ⟨s, x⟩) : p.read ⟨⟨.value, s⟩, x⟩ = .ok y := by
  rcases p with ⟨(_ | _ | _) | _ | _ | _, t⟩ <;> simp [scalarTensor?] at h
  all_goals
    obtain ⟨rfl, h⟩ := h
    obtain rfl := eq_of_heq h
    simp [Port.read, pure, Except.pure]

/-- A Boolean, integer or index port reads no value at a port of the scalar. -/
theorem read_ne_ok_of_isScalar {p : Port} {v : ErasedValue α} (hp : p.kind.isScalar = false)
    (hv : v.1.kind.isScalar = true) (x : p.Carrier α) : p.read v ≠ .ok x := by
  rcases v with ⟨⟨(_ | _ | _) | _ | _ | _, sq⟩, y⟩ <;> simp [Kind.isScalar] at hv <;>
    rcases p with ⟨(_ | _ | _) | _ | _ | _, sp⟩ <;> simp [Kind.isScalar] at hp <;>
    simp [Port.read, throw, throwThe, MonadExceptOf.throw]

end TorchLean.Port

namespace TorchLean.IR

/-- A constant node that reads slot `slot` of the model's state, with the slot's role (a trainable
or frozen parameter, or a buffer) and its name. -/
structure StateRead where
  /-- The constant node. -/
  node : Nat
  /-- The slot of the model's state. -/
  slot : Nat
  /-- The slot's role. -/
  role : StateRole
  /-- The slot's name, empty where the model names none. -/
  name : String := ""
  deriving DecidableEq, Repr

/-- Whether the slot is a trainable parameter, which takes gradients (`StateRole.requiresGrad`). -/
def StateRead.trainable (r : StateRead) : Bool := r.role.requiresGrad

/-- A graph of registered operators with its payload, the reference of each source value and its
reads of the model's state. -/
structure LoweredGraph (α : Type) [Storage α] where
  /-- The operator graph. -/
  graph : Graph
  /-- Its constants and custom programs. -/
  payload : Payload α
  /-- The reference of source value `j`. -/
  refs : Array Ref := #[]
  /-- The constant nodes that read the model's state. A slot read several times has one entry per
  read, all of one slot being one tensor of the model. A constant listed nowhere is not model
  state. -/
  state : Array StateRead := #[]
  /-- The names of the graph's nodes (`IR.Names`), none by default. Nothing that runs, lifts or
  bounds the graph reads them. -/
  names : Names := {}

/-- A Boolean, integer or index tensor with its port, whose value is the same at every scalar. -/
abbrev Native : Type := @ErasedValue Empty (instArrayStorage Empty)

/-- The native constant `v` as an erased value over `α`, the same tensor at the same port, and
`none` for a value at a port of the scalar. -/
def Native.at (α : Type) [Storage α] : Native → Option (ErasedValue α)
  | ⟨⟨.index bounds, s⟩, x⟩ => some ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => some ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => some ⟨⟨.integer signed width, s⟩, x⟩
  | _ => none

/-- An erased value at a Boolean, integer or index port as a native constant, the same tensor at
the same port, and `none` at a port of the scalar. -/
def ErasedValue.native? {α : Type} [Storage α] : ErasedValue α → Option Native
  | ⟨⟨.index bounds, s⟩, x⟩ => some ⟨⟨.index bounds, s⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => some ⟨⟨.bool, s⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => some ⟨⟨.integer signed width, s⟩, x⟩
  | _ => none

/-- A native constant read back at the scalar it came from is the erased value it came from. -/
theorem Native.at_native? {β : Type} [Storage β] {v : ErasedValue β} {n : Native}
    (h : ErasedValue.native? v = some n) : n.at β = some v := by
  rcases v with ⟨⟨(_ | _ | _) | _ | _ | _, s⟩, x⟩ <;> simp [ErasedValue.native?] at h <;>
    (subst h; rfl)

/-- One state tensor of a model in its lifted form: its name, shape, role and initial value. -/
structure Imported.State where
  /-- The name: an initializer's, a slot's, or `constant j` for the constant of node `j`. -/
  name : String
  /-- The shape. -/
  shape : Shape
  /-- The role: trainable, frozen or a buffer. -/
  role : StateRole
  /-- The initial value. -/
  value : Tensor Float shape

/-- A model in its lifted form: a graph whose inputs are its data inputs (`inputs`, in order, at
indices `0, ..., inputs.length - 1`) and then its state (at the next indices, in order), and whose
only constants are native ones, so that it runs at every scalar. A capture document reads into one
(`Imported.ofDocument`), and so does every bundle at `Float` (`LoweredGraph.lift`). -/
structure Imported where
  /-- The graph. -/
  graph : Graph
  /-- The ports of the data inputs. -/
  inputs : List Port
  /-- The state, read at value ports of their shapes. -/
  state : List Imported.State
  /-- The native constant of each constant node, by node id. -/
  natives : Nat → Option Native
  /-- The names of the graph's nodes (`IR.Names`), none by default. Nothing that runs or trains
  the model reads them. -/
  names : Names := {}

/-- The payload of the graph at the scalar `α`: the native constants, and no custom program. -/
def Imported.payload (m : Imported) (α : Type) [Storage α] : Payload α where
  const? j := (m.natives j).bind (Native.at α)

namespace LoweredGraph

variable {α : Type} [Storage α]

/-- The slots that the state reads, ascending, each once. -/
def slots (b : LoweredGraph α) : List Nat := (b.state.toList.map (·.slot)).dedup.mergeSort

/-- The first read of each slot, in slot order. -/
def slotReads (b : LoweredGraph α) : List StateRead :=
  b.slots.filterMap fun s => b.state.find? (·.slot == s)

/-- `slots` by a hash set of the slots, sorted: the compiled form of `slots` (`slots_eq_slotsFast`),
in time `n log n` in the number of reads where the deduplication of `slots` is quadratic. -/
def slotsFast (b : LoweredGraph α) : List Nat :=
  (Std.HashSet.ofList (b.state.toList.map (·.slot))).toList.mergeSort

/-- `slotsFast` is `slots`: both are the slots the state reads, each once, in increasing order. -/
@[csimp] theorem slots_eq_slotsFast : @slots = @slotsFast := by
  funext α _ b
  let l := b.state.toList.map (·.slot)
  have hnd : (Std.HashSet.ofList l).toList.Nodup :=
    (Std.HashSet.distinct_toList).imp fun h => by simpa using h
  have hperm : (Std.HashSet.ofList l).toList.Perm l.dedup :=
    (List.perm_ext_iff_of_nodup hnd (List.nodup_dedup l)).2 fun x => by
      simp [Std.HashSet.mem_toList, Std.HashSet.mem_ofList, List.mem_dedup]
  have hsorted : ∀ l' : List Nat, (l'.mergeSort).Pairwise (· ≤ ·) := fun l' =>
    (List.pairwise_mergeSort (le := fun a b => decide (a ≤ b))
      (fun _ _ _ h₁ h₂ => by simp at *; omega) (fun a b => by simp; omega) l').imp
      fun h => by simpa using h
  refine (List.Perm.eq_of_pairwise' (hsorted _) (hsorted _) ?_).symm
  exact (List.mergeSort_perm _ _).trans (hperm.trans (List.mergeSort_perm _ _).symm)

/-- The first read of each slot in one pass, by slot. -/
def firstReads (b : LoweredGraph α) : Std.HashMap Nat StateRead :=
  b.state.foldl (fun m r => m.insertIfNew r.slot r) ∅

/-- The read `firstReads` gives slot `s` is its first read. -/
theorem getElem?_firstReads (b : LoweredGraph α) (s : Nat) :
    b.firstReads[s]? = b.state.find? (·.slot == s) := by
  have key : ∀ (l : List StateRead) (m : Std.HashMap Nat StateRead),
      (l.foldl (fun m r => m.insertIfNew r.slot r) m)[s]? = (m[s]?).or (l.find? (·.slot == s)) := by
    intro l
    induction l with
    | nil => intro m; simp
    | cons r l ih =>
        intro m
        rw [List.foldl_cons, ih, Std.HashMap.getElem?_insertIfNew, List.find?_cons]
        by_cases hrs : r.slot = s
        · subst hrs
          cases hm : m[r.slot]? with
          | none =>
              have : r.slot ∉ m := by simp [Std.HashMap.mem_iff_isSome_getElem?, hm]
              simp [this]
          | some v =>
              have : r.slot ∈ m := by simp [Std.HashMap.mem_iff_isSome_getElem?, hm]
              simp [this]
        · have hb : (r.slot == s) = false := by simpa using hrs
          simp [hb]
  unfold firstReads
  rw [← Array.foldl_toList, ← Array.find?_toList, key]
  simp

/-- `slotReads` by `firstReads`: its compiled form (`slotReads_eq_slotReadsFast`), one lookup per
slot where `slotReads` scans the state for each. -/
def slotReadsFast (b : LoweredGraph α) : List StateRead :=
  let first := b.firstReads
  b.slots.filterMap fun s => first[s]?

/-- `slotReadsFast` is `slotReads`. -/
@[csimp] theorem slotReads_eq_slotReadsFast : @slotReads = @slotReadsFast := by
  funext α _ b
  simp only [slotReads, slotReadsFast, getElem?_firstReads]

/-- The first read of the state at each node, by node id. -/
def readAt (b : LoweredGraph α) : Array (Option StateRead) :=
  b.state.foldl (fun a r => match a[r.node]? with
    | some none => a.set! r.node (some r)
    | _ => a) (Array.replicate b.graph.nodes.size none)

/-- Entry `j` of `readAt` is the first read of the state at node `j`. -/
theorem getElem?_readAt (b : LoweredGraph α) {j : Nat} (hj : j < b.graph.nodes.size) :
    b.readAt[j]? = some (b.state.find? (·.node == j)) := by
  unfold readAt
  rw [← Array.foldl_toList, ← Array.find?_toList]
  have key : ∀ (l pre : List StateRead) (a : Array (Option StateRead)),
      a.size = b.graph.nodes.size →
      (∀ j < b.graph.nodes.size, a[j]? = some (pre.find? (·.node == j))) →
      ∀ j < b.graph.nodes.size, (l.foldl (fun a r => match a[r.node]? with
        | some none => a.set! r.node (some r)
        | _ => a) a)[j]? = some ((pre ++ l).find? (·.node == j)) := by
    intro l
    induction l with
    | nil => intro pre a _ h; simpa using h
    | cons r l ih =>
        intro pre a hsize h
        rw [List.foldl_cons, show pre ++ r :: l = (pre ++ [r]) ++ l by simp]
        refine ih (pre ++ [r]) _ ?_ ?_
        · split <;> simp [Array.set!, hsize]
        · intro j hj
          rw [List.find?_append]
          have hj' := h j hj
          split
          · rename_i hr
            have hlt : r.node < a.size := (Array.getElem?_eq_some_iff.1 hr).1
            have hpre : pre.find? (·.node == r.node) = none := by
              have := h r.node (by omega); rw [hr] at this; exact (Option.some.inj this).symm
            simp only [Array.set!, Array.getElem?_setIfInBounds, hlt, ↓reduceIte]
            by_cases hjr : r.node = j
            · subst hjr; simp [hpre]
            · have hb : (r.node == j) = false := by simpa using hjr
              simp only [hjr, ↓reduceIte, hj']
              cases pre.find? (·.node == j) <;> simp [List.find?, hb]
          · rename_i hr
            rw [hj']
            cases hf : pre.find? (·.node == j) with
            | some r' => rfl
            | none =>
                simp only [Option.none_or]
                by_cases hjr : r.node = j
                · subst hjr
                  rw [h r.node hj, hf] at hr
                  exact absurd rfl hr
                · have hb : (r.node == j) = false := by simpa using hjr
                  simp [List.find?, hb]
  exact key _ [] _ (by simp) (fun j hj => by simp [hj]) j hj

/-- Each entry of `l`, a list of naturals, at its position in `l`, in an array of `n` entries,
`none` at every other index: after `idxOf?` of each distinct entry, built in one pass. -/
def positions (n : Nat) (l : List Nat) : Array (Option Nat) :=
  l.zipIdx.foldl (fun t (a, i) => t.set! a (some i)) (Array.replicate n none)

/-- Entry `j` of `positions n l`, for `j < n` and `l` without repeats, is the position of `j` in
`l`. -/
theorem getElem?_positions {n : Nat} {l : List Nat} (hnd : l.Nodup) {j : Nat} (hj : j < n) :
    (positions n l)[j]? = some (l.idxOf? j) := by
  have key : ∀ (l : List Nat) (k : Nat) (t : Array (Option Nat)), l.Nodup → t.size = n →
      ((l.zipIdx k).foldl (fun t (a, i) => t.set! a (some i)) t)[j]? =
        if j ∈ l then some ((l.idxOf? j).map (k + ·)) else t[j]? := by
    intro l
    induction l with
    | nil => intro k t _ _; simp
    | cons x l ih =>
        intro k t hnd ht
        rw [List.zipIdx_cons, List.foldl_cons]
        have hx : x ∉ l := (List.nodup_cons.1 hnd).1
        rw [ih (k + 1) _ (List.nodup_cons.1 hnd).2 (by simp [Array.set!, ht])]
        by_cases hjx : j = x
        · subst hjx
          simp [hx, Array.set!, ht, hj, List.idxOf?_cons]
        · have hxj : (x == j) = false := by simpa using Ne.symm hjx
          by_cases hjl : j ∈ l
          · simp only [hjl, ↓reduceIte, List.mem_cons, hjx, or_true, List.idxOf?_cons, hxj,
              Bool.false_eq_true, Option.map_map]
            congr 1
            cases l.idxOf? j <;> simp [Function.comp_def]; omega
          · simp [hjl, hjx, Array.set!, Ne.symm hjx]
  rw [positions, key l 0 _ hnd (by simp)]
  split
  · simp
  · rename_i h
    simp [hj, (List.idxOf?_eq_none_iff).2 h]

/-- The position of the first read of each slot among `reads`, by slot, built in one pass. -/
def slotIndex (reads : List StateRead) : Std.HashMap Nat Nat :=
  reads.zipIdx.foldl (fun m (r, i) => m.insertIfNew r.slot i) ∅

/-- The position `slotIndex reads` gives slot `s` is that of the first read of `s` in `reads`. -/
theorem getElem?_slotIndex (reads : List StateRead) (s : Nat) :
    (slotIndex reads)[s]? = reads.findIdx? (·.slot == s) := by
  have key : ∀ (l : List StateRead) (k : Nat) (m : Std.HashMap Nat Nat),
      ((l.zipIdx k).foldl (fun m (r, i) => m.insertIfNew r.slot i) m)[s]? =
        (m[s]?).or ((l.findIdx? (·.slot == s)).map (k + ·)) := by
    intro l
    induction l with
    | nil => intro k m; simp
    | cons r l ih =>
        intro k m
        rw [List.zipIdx_cons, List.foldl_cons, ih, Std.HashMap.getElem?_insertIfNew,
          List.findIdx?_cons]
        by_cases hrs : r.slot = s
        · subst hrs
          cases hm : m[r.slot]? with
          | none =>
              have : r.slot ∉ m := by simp [Std.HashMap.mem_iff_isSome_getElem?, hm]
              simp [this]
          | some v =>
              have : r.slot ∈ m := by simp [Std.HashMap.mem_iff_isSome_getElem?, hm]
              simp [this]
        · have hb : (r.slot == s) = false := by simpa using hrs
          simp only [hb, Bool.false_eq_true, false_and, ↓reduceIte, Option.map_map]
          congr 1
          cases l.findIdx? (·.slot == s) <;> simp [Function.comp_def]; omega
  simpa [slotIndex] using key reads 0 ∅

/-- The constant nodes at a port of the scalar that read no slot (`readAt`), in node order. -/
def buffers (b : LoweredGraph α) : List Nat :=
  let reads := b.readAt
  (List.range b.graph.nodes.size).filter fun j =>
    match b.graph.nodes[j]? with
    | some (.const p) => p.kind.isScalar && (reads[j]?.join).isNone
    | _ => false

/-- The graph input that the lifted graph reads at constant node `j`, after the data inputs: the
position of its slot among the slots, or, for a buffer, the slots and then its position among the
buffers; none for a node that is neither. -/
def liftIndex (b : LoweredGraph α) (j : Nat) : Option Nat :=
  match b.state.find? (·.node == j) with
  | some r => (b.slotReads.findIdx? (·.slot == r.slot)).map (b.graph.arity + ·)
  | none => (b.buffers.idxOf? j).map (b.graph.arity + b.slotReads.length + ·)

/-- `liftIndex` at every node, computed in one pass: the first read of each node (`readAt`), the
position of each slot (`slotIndex`) and of each buffer (`positions`) are tables built once, so
lifting reads each node's index in constant time (`getElem?_liftTable`). -/
def liftTable (b : LoweredGraph α) : Array (Option Nat) :=
  let reads := b.readAt
  let slotReads := b.slotReads
  let slots := slotIndex slotReads
  let buffers := positions b.graph.nodes.size b.buffers
  let arity := b.graph.arity
  let after := arity + slotReads.length
  Array.ofFn (n := b.graph.nodes.size) fun j =>
    match reads[j.val]?.join with
    | some r => slots[r.slot]?.map (arity + ·)
    | none => (buffers[j.val]?.join).map (after + ·)

/-- Entry `j` of `liftTable`, at a node, is `liftIndex j`. -/
theorem getElem?_liftTable (b : LoweredGraph α) {j : Nat} (hj : j < b.graph.nodes.size) :
    b.liftTable[j]? = some (b.liftIndex j) := by
  have hnd : b.buffers.Nodup := List.Nodup.filter _ List.nodup_range
  simp only [liftTable, liftIndex, Array.getElem?_ofFn, hj, ↓reduceDIte, getElem?_readAt b hj,
    Option.join_some, getElem?_positions hnd hj, getElem?_slotIndex]

/-- The tensor that constant node `j` gives at a port of the scalar: the payload's constant read at
the node's port. -/
def value? (b : LoweredGraph α) (j : Nat) : Option (Σ s : Shape, Tensor α s) :=
  match b.graph.nodes[j]?, b.payload.const? j with
  | some (.const p), some v => (p.read v).toOption.bind p.scalarTensor?
  | _, _ => none

/-- The reads that the lifted graph's state inputs come from, in order: the first read of each
slot, then a buffer read for each other constant at a port of the scalar. -/
def liftedReads (b : LoweredGraph α) : List StateRead :=
  b.slotReads ++
    b.buffers.map fun j =>
      ({ node := j, slot := b.slotReads.length, role := .buffer, name := s!"constant {j}" } :
        StateRead)

/-- Where constant node `j` gives the tensor `x` at a port of the scalar, `x` at a value port reads
at the node's port as the payload's constant does. -/
theorem read_of_value? {b : LoweredGraph α} {j : Nat} {p : Port} {s : Shape} {x : Tensor α s}
    (hn : b.graph.nodes[j]? = some (.const p)) (hv : b.value? j = some ⟨s, x⟩) (y : p.Carrier α) :
    (some (Port.read p ⟨⟨.value, s⟩, x⟩) = some (.ok y)) ↔
      (b.payload.const? j).map p.read = some (.ok y) := by
  unfold value? at hv
  rw [hn] at hv
  cases hc : b.payload.const? j with
  | none => rw [hc] at hv; cases hv
  | some v =>
    rw [hc] at hv
    simp only at hv
    cases hr : p.read v with
    | error e => simp [hr, Except.toOption] at hv
    | ok z =>
        simp only [hr, Except.toOption, Option.bind_some] at hv
        simp [Port.read_of_scalarTensor? hv, hr]

/-- The lifted form of a bundle at `Float` (`Imported`): its graph with each constant at a port of
the scalar read as a graph input after the data inputs (`liftIndex`), the state's slots first and
the other such constants after them as buffers named `constant j`, each with the tensor its node
gives (`value?`) as its initial value, the ports of the data inputs, the Boolean, integer and
index constants of the payload, and the bundle's names, since `Graph.liftConsts` keeps every node
at its position. It fails where a slot's first read or a buffer gives no tensor at its node's port,
and where no input node reads a data input. -/
def lift (b : LoweredGraph Float) : Except String Imported := do
  let state ← b.liftedReads.mapM fun r => do
    let some ⟨shape, value⟩ := b.value? r.node
      | throw s!"lifted graph: node {r.node} gives no tensor at a port of the scalar"
    pure ({ name := r.name, shape, role := r.role, value } : Imported.State)
  let inputs ← (List.range b.graph.arity).mapM fun k => match b.graph.inputPort? k with
    | some p => pure p
    | none => throw s!"lifted graph: no input node reads data input {k}"
  let index := b.liftTable
  pure { graph := b.graph.liftConsts (fun j => index[j]?.join), inputs, state,
         natives := fun j => (b.payload.const? j).bind ErasedValue.native?, names := b.names }

/-- **Lifting keeps the run.** Where `b.lift` succeeds with `m`, every read of one slot gives one
tensor, and the payload holds no custom program, the lifted graph at `Float`, with the native
constants, on data inputs `xs`, one per data input, followed by the lifted state as values, succeeds
exactly where the bundle's graph succeeds on `xs` with its payload, with the same outputs. -/
theorem run_lift {b : LoweredGraph Float} {m : Imported} (h : b.lift = .ok m)
    (hcustom : ∀ j, b.payload.custom? j = none)
    (hslot : ∀ r ∈ b.state, ∀ r' ∈ b.state, r.slot = r'.slot → b.value? r.node = b.value? r'.node)
    {xs : List (ErasedValue Float)} (hxs : xs.length = b.graph.arity)
    (W : Array (List (ErasedValue Float))) :
    m.graph.run (m.payload Float) (xs ++ m.state.map fun e => ⟨.value e.shape, e.value⟩) = .ok W ↔
      b.graph.run b.payload xs = .ok W := by
  -- What `lift` returns.
  unfold lift at h
  obtain ⟨state, hstate, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨inputs, -, h⟩ := Except.bind_eq_ok_iff.1 h
  cases h
  -- The table reads `liftIndex` at every node.
  have hindex : b.graph.liftConsts (fun j => b.liftTable[j]?.join) =
      b.graph.liftConsts b.liftIndex := by
    simp only [Graph.liftConsts, Graph.mk.injEq, and_true]
    exact Array.mapIdx_eq_mapIdx_iff.2 fun j hj => by rw [getElem?_liftTable b hj]; rfl
  simp only [hindex]
  -- The lifted value at each position of the lifted reads.
  have hvals : ∀ (i : Nat) (r : StateRead), b.liftedReads[i]? = some r →
      ∃ e : Imported.State, state[i]? = some e ∧ b.value? r.node = some ⟨e.shape, e.value⟩ := by
    intro i r hr
    have hf := List.forall₂_getElem? (List.mapM_eq_ok_iff_forall₂.1 hstate) i
    rw [hr] at hf
    generalize state[i]? = o at hf ⊢
    cases hf with
    | some he =>
        rename_i e
        refine ⟨e, rfl, ?_⟩
        revert he
        cases hv : b.value? r.node with
        | none => simp [throw, throwThe, MonadExceptOf.throw]
        | some v =>
            rcases v with ⟨sh, x⟩
            simp only [pure, Except.pure, Except.ok.injEq]
            rintro rfl
            rfl
  -- Every read of the state has a first read of its slot among the lifted reads.
  have hfirst : ∀ r ∈ b.state, ∃ i r₀, b.slotReads.findIdx? (·.slot == r.slot) = some i ∧
      b.slotReads[i]? = some r₀ ∧ r₀ ∈ b.state ∧ r₀.slot = r.slot := by
    intro r hr
    have hs : r.slot ∈ b.slots := by
      simp only [slots, List.mem_mergeSort, List.mem_dedup, List.mem_map]
      exact ⟨r, Array.mem_toList_iff.2 hr, rfl⟩
    obtain ⟨r₁, hr₁⟩ : ∃ r₁, b.state.find? (·.slot == r.slot) = some r₁ := by
      cases hf : b.state.find? (·.slot == r.slot) with
      | some r₁ => exact ⟨r₁, rfl⟩
      | none =>
          rw [← Array.find?_toList, List.find?_eq_none] at hf
          exact absurd (by simp) (hf r (Array.mem_toList_iff.2 hr))
    have hmem : r₁ ∈ b.slotReads := List.mem_filterMap.2 ⟨r.slot, hs, hr₁⟩
    cases hi : b.slotReads.findIdx? (·.slot == r.slot) with
    | none =>
        rw [List.findIdx?_eq_none_iff] at hi
        have := hi r₁ hmem
        have h₁ := List.find?_some (by rwa [Array.find?_toList] : List.find? _ b.state.toList = _)
        simp_all
    | some i =>
        obtain ⟨hlt, hp, -⟩ := List.findIdx?_eq_some_iff_getElem.1 hi
        refine ⟨i, b.slotReads[i], rfl, by simp [hlt], ?_, by simpa using hp⟩
        obtain ⟨s', -, hs'⟩ := List.mem_filterMap.1 (List.getElem_mem hlt)
        rw [← Array.find?_toList] at hs'
        exact Array.mem_toList_iff.1 (List.mem_of_find?_eq_some hs')
  have hmemNode : ∀ {j : Nat} {r : StateRead}, b.state.find? (·.node == j) = some r →
      r ∈ b.state ∧ r.node = j := fun {j r} hf => by
    rw [← Array.find?_toList] at hf
    exact ⟨Array.mem_toList_iff.1 (List.mem_of_find?_eq_some hf), by simpa using List.find?_some hf⟩
  refine Graph.run_liftConsts (fun j k p hn => hxs ▸ Graph.lt_arity hn) ?_ ?_
    (fun j => (hcustom j).symm) W
  · -- A lifted constant reads, as its input, the tensor its node gives.
    intro j p k hn hk x
    unfold liftIndex at hk
    cases hfind : b.state.find? (·.node == j) with
    | some r =>
        rw [hfind] at hk
        dsimp only at hk
        obtain ⟨hr, hrj⟩ := hmemNode hfind
        obtain ⟨i, r₀, hi, hr₀, hm₀, hs₀⟩ := hfirst r hr
        rw [hi] at hk
        simp only [Option.map_some, Option.some.injEq] at hk
        subst hk
        have hilt : i < b.slotReads.length := (List.getElem?_eq_some_iff.1 hr₀).1
        have hlr : b.liftedReads[i]? = some r₀ := by
          simp only [liftedReads]
          rw [List.getElem?_append_left hilt]
          exact hr₀
        obtain ⟨e, he, hv⟩ := hvals i r₀ hlr
        have hvj : b.value? j = some ⟨e.shape, e.value⟩ := by
          rw [← hrj, ← hslot r₀ hm₀ r hr hs₀]
          exact hv
        have hk' : (xs ++ state.map fun e => (⟨.value e.shape, e.value⟩ : ErasedValue Float))[
            b.graph.arity + i]? = some ⟨.value e.shape, e.value⟩ := by
          rw [List.getElem?_append_right (by omega), hxs, Nat.add_sub_cancel_left,
            List.getElem?_map, he]
          rfl
        rw [hk', Option.map_some]
        exact read_of_value? hn hvj x
    | none =>
        rw [hfind] at hk
        dsimp only at hk
        obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.1 hk
        obtain ⟨hlt, hbi, -⟩ := List.idxOf?_eq_some_iff.1 hi
        have hlr : b.liftedReads[b.slotReads.length + i]? = some
            ({ node := j, slot := b.slotReads.length, role := .buffer, name := s!"constant {j}" } :
              StateRead) := by
          simp only [liftedReads]
          rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, List.getElem?_map,
            List.getElem?_eq_getElem hlt, hbi]
          rfl
        obtain ⟨e, he, hv⟩ := hvals _ _ hlr
        have hk' : (xs ++ state.map fun e => (⟨.value e.shape, e.value⟩ : ErasedValue Float))[
            b.graph.arity + b.slotReads.length + i]? = some ⟨.value e.shape, e.value⟩ := by
          rw [Nat.add_assoc, List.getElem?_append_right (by omega), hxs, Nat.add_sub_cancel_left,
            List.getElem?_map, he]
          rfl
        rw [hk', Option.map_some]
        exact read_of_value? hn hv x
  · -- A constant that stays one is native, and the native payload holds it.
    intro j p hn hk x
    unfold liftIndex at hk
    cases hfind : b.state.find? (·.node == j) with
    | some r =>
        rw [hfind] at hk
        dsimp only at hk
        obtain ⟨i, r₀, hi, -⟩ := hfirst r (hmemNode hfind).1
        rw [hi] at hk
        cases hk
    | none =>
        rw [hfind] at hk
        dsimp only at hk
        have hnb : j ∉ b.buffers := List.idxOf?_eq_none_iff.1 (Option.map_eq_none_iff.1 hk)
        have hjlt : j < b.graph.nodes.size := by
          by_contra hc
          rw [Array.getElem?_eq_none (by omega)] at hn
          cases hn
        have hany : (b.readAt[j]?.join).isNone = true := by
          rw [getElem?_readAt b hjlt, Option.join_some, hfind]
          rfl
        have hns : p.kind.isScalar = false := by
          cases hsc : p.kind.isScalar with
          | false => rfl
          | true =>
              exfalso
              apply hnb
              simp only [buffers, List.mem_filter, List.mem_range]
              refine ⟨hjlt, ?_⟩
              rw [hn]
              simp [hsc, hany]
        simp only [Imported.payload]
        cases hc : b.payload.const? j with
        | none => simp
        | some v =>
            cases hv : ErasedValue.native? v with
            | some nv => simp [hv, Native.at_native? hv]
            | none =>
                simp only [Option.bind_some, hv, Option.bind_none, Option.map_none, Option.map_some,
                  reduceCtorEq, false_iff, Option.some.injEq]
                have hvs : v.1.kind.isScalar = true := by
                  rcases v with ⟨⟨(_ | _ | _) | _ | _ | _, sq⟩, y⟩ <;>
                    simp_all [ErasedValue.native?, Port.Kind.isScalar]
                exact Port.read_ne_ok_of_isScalar hns hvs x

end LoweredGraph

end TorchLean.IR
