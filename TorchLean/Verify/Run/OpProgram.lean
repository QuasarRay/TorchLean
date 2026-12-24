/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Program.Retype
public import TorchLean.Tensor.Op.Invoke
public import TorchLean.Verify.Run.Allowed

/-!
# The typed program of one operator

`opProgram d op` is the typed program of the operator `op` at the element type `d`: an input step
per input port, then `op` on them. A claim about an implementation of one operator is a claim about
this program (`TorchLean.Verify.Run.Kernel`), so what holds of it for every operator is proved here
once:

* a relational run of its input steps reads each argument at its port, and the operator step reads
  its inputs at its ports (`opProgram_inputs`, `opProgram_opInputs`);
* its inputs are one value per input port (`opProgram_checkArguments_iff`), and on every one of
  them its input steps run (`opProgram_step_input`); it has an input where each port has a value
  (`opProgram_inputs_nonempty`);
* it passes the checks of a typed program and of its payload where the operator passes its own
  (`opProgram_check`, `opProgram_payload_check`).

`Op.matrixProduct m n p` is `matmul` on an `m × n` and an `n × p` matrix, whose program passes its
checks at every size and binary format (`opProgram_matrixProduct_check`).

`opGraph α op` is the graph of one operator at a scalar `α`, such as the reals, and it runs on every
input where the operator passes its check (`opGraph_runs`), at every size of a family.
-/

@[expose] public section

namespace TorchLean

/-- **The product of an `m × n` and an `n × p` matrix**: `Op.matmul` without batch axes or vector
operands. -/
abbrev Op.matrixProduct (m n p : Nat) : Op [.value (Shape.matmulLeft false [] m n),
    .value (Shape.matmulRight false [] n p)] [.value (Shape.matmulOut false false [] m p)] :=
  Op.matmul (batchA := []) (batchB := []) (batch := []) false false (fun h => nomatch h)
    (fun h => nomatch h) (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)

end TorchLean

namespace TorchLean.IR

open IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

variable {ins outs : List Port}

/-- The scalar of a step that holds a value at the port `q` at the element type `d`: `d` at a
value, frozen or detached port, and none at an index, Boolean or integer port. -/
def portScalar (d : DType) (q : Port) : Option DType := if q.kind.isScalar then some d else none

/-- The references the operator step of `opProgram` reads: output `0` of each input step. -/
def opRefs (ins : List Port) : Array Ref :=
  ((List.range ins.length).map fun k => (⟨k, 0⟩ : Ref)).toArray

/-- **The typed program of one operator** at the element type `d`: an input step per input port of
`op`, then `op` on them; its outputs are the operator's. -/
def opProgram (d : DType) (op : Op ins outs) : TypedProgram :=
  let inputs := ins.mapIdx fun k q =>
    ({ step := .node (.input k q), scalar := portScalar d q } : Program.Typed)
  let node : Program.Typed :=
    { step := .node (.op ⟨ins, outs, op⟩ (opRefs ins)),
      scalar := if (ins ++ outs).any (·.kind.isScalar) then some d else none }
  ⟨{ nodes := (inputs ++ [node]).toArray,
     outputs := ((List.range outs.length).map fun j => (⟨ins.length, j⟩ : Ref)).toArray },
   { contents := Array.replicate (ins.length + 1) .none }, {}⟩

theorem opProgram_steps (d : DType) (op : Op ins outs) :
    (opProgram d op).program.nodes.toList.map (·.step) =
      ins.mapIdx (fun k q => .node (.input k q)) ++ [.node (.op ⟨ins, outs, op⟩ (opRefs ins))] := by
  simp only [opProgram, opRefs, List.toList_toArray, List.map_append, List.map_cons, List.map_nil]
  congr 1
  apply List.ext_getElem <;> simp

theorem opProgram_scalar_input {d : DType} {op : Op ins outs} {k : Nat} (hk : k < ins.length) :
    (opProgram d op).program.scalar k = portScalar d ins[k] := by
  simp only [opProgram, IR.Program.scalar, List.getElem?_toArray]
  rw [List.getElem?_append_left (by simpa using hk)]
  simp [hk]

theorem opProgram_scalar_op {d : DType} {op : Op ins outs}
    (h : (ins ++ outs).any (·.kind.isScalar) = true) :
    (opProgram d op).program.scalar ins.length = some d := by
  simp only [opProgram, IR.Program.scalar, List.getElem?_toArray]
  rw [List.getElem?_append_right (by simp)]
  simp [h]

/-- **A relational run of the input steps reads each argument at its port**: in every relational
run, under any semantics, of the input steps of `opProgram d op` from no entries, entry `k` is one
value at the port `ins[k]`. -/
theorem opProgram_inputs {d : DType} {op : Op ins outs}
    {S : Nat → Program.Semantics Machine.reference} {args : Array (Value Machine.reference)}
    {m : Array (List (Value Machine.reference))}
    (h : IR.runSpec (fun i n => (opProgram d op).program.stepSpec (S i) (opProgram d op).payload
      args i n) (ins.mapIdx fun k q => .node (.input k q)) #[] m) :
    m.size = ins.length ∧ ∀ k (hk : k < ins.length),
      ∃ v : @ErasedValue (Machine.reference.CarrierAt (portScalar d ins[k]))
        (Machine.reference.storageAt _), v.1 = ins[k] ∧ m[k]? = some [Value.ofErased _ v] := by
  refine ⟨by simpa using IR.runSpec_size h, fun k hk => ?_⟩
  obtain ⟨pre, vs, -, hs, hv⟩ := IR.runSpec_entry h k (by simpa using hk)
  simp only [Array.size_empty, Nat.zero_add, List.getElem_mapIdx] at hs hv
  obtain ⟨fl, hst⟩ := hs
  simp only [IR.Program.step] at hst
  cases ha : args[k]? with
  | none => simp [ha, throw, throwThe, MonadExceptOf.throw] at hst
  | some a =>
    simp only [ha] at hst
    generalize hsc : (opProgram d op).program.scalar k = sc at hst
    rw [opProgram_scalar_input hk] at hsc
    subst hsc
    obtain ⟨_, -, hst⟩ := Except.bind_eq_ok_iff.1 hst
    obtain ⟨x, -, hst⟩ := Except.bind_eq_ok_iff.1 hst
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hst
    obtain ⟨rfl, -⟩ := hst
    exact ⟨⟨ins[k], x⟩, rfl, hv⟩

/-- A value an input step writes at the port `q` reads back, at the element type `d`, as an
erased value that reads at `q`. -/
theorem toErased_ofErased_portScalar {d : DType} (q : Port)
    (v : @ErasedValue (Machine.reference.CarrierAt (portScalar d q))
      (Machine.reference.storageAt _)) (hv : v.1 = q) :
    ∃ w, (Value.ofErased (portScalar d q) v).toErased (some d) = .ok w ∧
      ∃ x, @Port.read _ (Machine.reference.storageAt (some d)) q w = .ok x := by
  obtain ⟨q', x⟩ := v
  simp only at hv
  subst hv
  obtain ⟨kind, s⟩ := q'
  cases kind with
  | scalar role =>
    generalize hsc : portScalar d ⟨.scalar role, s⟩ = sc at x ⊢
    have hsd : sc = some d := by rw [← hsc]; rfl
    subst hsd
    refine ⟨⟨⟨.scalar role, s⟩, x⟩, ?_, ?_⟩
    · simp [Value.ofErased, Value.toErased, pure, Except.pure]
    · cases role <;> exact ⟨x, by simp [Port.read, pure, Except.pure]⟩
  | index bounds => exact ⟨_, rfl, x, by simp [Port.read, pure, Except.pure]⟩
  | bool => exact ⟨_, rfl, x, by simp [Port.read, pure, Except.pure]⟩
  | integer signed width => exact ⟨_, rfl, x, by simp [Port.read, pure, Except.pure]⟩

/-- References that read values written at the ports `qs` read, at the element type `d`, erased
values that read as values of those ports. -/
theorem mapM_read_toErased {d : DType} {m : Array (List (Value Machine.reference))} :
    ∀ {rs : List Ref} {qs : List Port},
    List.Forall₂ (fun r q => ∃ v : @ErasedValue (Machine.reference.CarrierAt (portScalar d q))
      (Machine.reference.storageAt _), v.1 = q ∧ r.read m = .ok (Value.ofErased _ v)) rs qs →
    ∃ xs vs, rs.mapM (fun r => do (← r.read m).toErased (some d)) = .ok xs ∧
      @Port.Values.ofErased _ (Machine.reference.storageAt (some d)) qs xs = .ok vs
  | [], [], .nil => ⟨[], (), rfl, rfl⟩
  | r :: rs, q :: qs, .cons ⟨v, hv, hr⟩ rest => by
    obtain ⟨xs, vs, hxs, hvs⟩ := mapM_read_toErased rest
    obtain ⟨w, hw, x, hx⟩ := toErased_ofErased_portScalar q v hv
    refine ⟨w :: xs, (x, vs), ?_, ?_⟩
    · rw [List.mapM_cons, hxs]
      simp only [hr, hw, bind, Except.bind, pure, Except.pure]
    · simp only [Port.Values.ofErased, hx, hvs, bind, Except.bind, pure, Except.pure]

/-- **The operator step of `opProgram` reads its inputs at its ports**: after a relational run of
the input steps, its references read erased values that read as values of its input ports. -/
theorem opProgram_opInputs {d : DType} {m : Array (List (Value Machine.reference))}
    (hm : ∀ k (hk : k < ins.length),
      ∃ v : @ErasedValue (Machine.reference.CarrierAt (portScalar d ins[k]))
        (Machine.reference.storageAt _), v.1 = ins[k] ∧ m[k]? = some [Value.ofErased _ v]) :
    ∃ xs vs, (opRefs ins).toList.mapM (fun r => do (← r.read m).toErased (some d)) = .ok xs ∧
      @Port.Values.ofErased _ (Machine.reference.storageAt (some d)) ins xs = .ok vs := by
  apply mapM_read_toErased
  rw [List.forall₂_iff_get]
  refine ⟨by simp [opRefs], fun k h₁ h₂ => ?_⟩
  obtain ⟨v, hv, hmk⟩ := hm k h₂
  exact ⟨v, hv, by simp [opRefs, Ref.read, hmk, pure, Except.pure]⟩


theorem opProgram_nodes_size (d : DType) (op : Op ins outs) :
    (opProgram d op).program.nodes.size = ins.length + 1 := by
  simp [opProgram]

theorem opProgram_node_input {d : DType} {op : Op ins outs} {k : Nat} (hk : k < ins.length) :
    (opProgram d op).program.nodes[k]? =
      some { step := .node (.input k ins[k]), scalar := portScalar d ins[k] } := by
  simp only [opProgram, List.getElem?_toArray]
  rw [List.getElem?_append_left (by simpa using hk)]
  simp [hk]

theorem opProgram_node_op {d : DType} {op : Op ins outs} :
    (opProgram d op).program.nodes[ins.length]? =
      some { step := .node (.op ⟨ins, outs, op⟩ (opRefs ins)),
             scalar := if (ins ++ outs).any (·.kind.isScalar) then some d else none } := by
  simp only [opProgram, List.getElem?_toArray]
  rw [List.getElem?_append_right (by simp)]
  simp

/-- A `mapM` into `Except` of steps that each return `h` returns the map. -/
theorem mapM_eq_ok_map {β γ ε : Type} {f : β → Except ε γ} {h : β → γ} :
    ∀ {l : List β}, (∀ b ∈ l, f b = .ok (h b)) → l.mapM f = .ok (l.map h)
  | [], _ => rfl
  | b :: l, hl => by
    rw [List.mapM_cons, hl b (List.mem_cons_self ..),
      mapM_eq_ok_map fun x hx => hl x (List.mem_cons_of_mem _ hx)]
    rfl

theorem opProgram_inputIndices (d : DType) (op : Op ins outs) :
    (opProgram d op).program.inputIndices = List.range ins.length := by
  simp only [IR.Program.inputIndices, opProgram, List.toList_toArray, List.filterMap_append,
    List.filterMap_cons, List.filterMap_nil, List.append_nil, List.mapIdx_eq_zipIdx_map,
    List.filterMap_map]
  refine (List.filterMap_eq_map (f := Prod.snd) ▸ rfl : _ = ins.zipIdx.map Prod.snd).trans ?_
  apply List.ext_getElem <;> simp

theorem opProgram_input? {d : DType} {op : Op ins outs} {k : Nat} (hk : k < ins.length) :
    (opProgram d op).program.input? k = some k := by
  have hs := opProgram_nodes_size d op
  simp only [IR.Program.input?, Array.findIdx?_eq_some_iff_getElem]
  refine ⟨by omega, ?_, fun j hj => ?_⟩
  · obtain ⟨_, h⟩ := Array.getElem?_eq_some_iff.1 (opProgram_node_input (d := d) (op := op) hk)
    rw [h]; simp
  · obtain ⟨_, h⟩ := Array.getElem?_eq_some_iff.1
      (opProgram_node_input (d := d) (op := op) (k := j) (by omega))
    rw [h]; simp; omega

/-- The arguments of the program of an operator are typed as its input ports. -/
theorem opProgram_argumentTypes (d : DType) (op : Op ins outs) :
    (opProgram d op).program.argumentTypes 0 =
      .ok (ins.map fun q => Program.PortType.ofPort (portScalar d q) q) := by
  unfold IR.Program.argumentTypes IR.Program.arity
  rw [opProgram_inputIndices, List.length_range,
    mapM_eq_ok_map (h := fun j => match ins[j]? with
      | some q => Program.PortType.ofPort (portScalar d q) q
      | none => Program.PortType.ofPort none ⟨.bool, .scalar⟩)]
  · congr 1
    apply List.ext_getElem <;> simp
    intro i h; simp [h]
  · intro j hj
    have hj := List.mem_range.1 hj
    simp [opProgram_input? hj, opProgram_node_input hj, opProgram_scalar_input hj, pure,
      Except.pure, List.getElem?_eq_getElem hj]

/-- **The inputs of the program of an operator are values at its input ports**: one per port, each
of a type the port accepts and at its scalar. -/
theorem opProgram_checkArguments_iff {d : DType} {op : Op ins outs}
    {ts : List Program.PortType} :
    (opProgram d op).program.checkArguments 0 ts = .ok () ↔ ts.length = ins.length ∧
      ∀ k (hk : k < ins.length) (ht : k < ts.length),
        ins[k].isCompatibleWithSource ts[k].port = true ∧ portScalar d ins[k] = ts[k].scalar := by
  have hs : ∀ q : Port, (Program.PortType.ofPort (portScalar d q) q).scalar = portScalar d q := by
    intro q; simp only [Program.PortType.ofPort, portScalar]; split <;> simp_all
  have ha : (opProgram d op).program.arity = ins.length := by
    simp [IR.Program.arity, opProgram_inputIndices]
  unfold IR.Program.checkArguments
  rw [ha, opProgram_argumentTypes]
  by_cases hl : ts.length = ins.length
  swap
  · simp [hl, throw, throwThe, MonadExceptOf.throw, bind, Except.bind]
  simp only [hl, ↓reduceIte, true_and]
  constructor
  · intro h k hk ht
    obtain ⟨_, ⟨⟩, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨⟨⟩, h, -⟩ := Except.bind_eq_ok_iff.1 h
    have h := Program.forIn_unless_eq_ok.1 h
      (k, Program.PortType.ofPort (portScalar d ins[k]) ins[k], ts[k])
      (List.mem_iff_getElem.2 ⟨k, by simp [hl, hk], by simp⟩)
    simp only [Bool.and_eq_true, beq_iff_eq, hs] at h
    exact h
  · intro h
    refine Except.bind_eq_ok_iff.2 ⟨_, rfl, Except.bind_eq_ok_iff.2 ⟨PUnit.unit,
      Program.forIn_unless_eq_ok.2 fun x hx => ?_, rfl⟩⟩
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hx
    simp only [List.length_zip, List.length_range, List.length_map] at hk
    have h := h k (by omega) (by omega)
    simp only [List.getElem_zip, List.getElem_map, hs, Bool.and_eq_true, beq_iff_eq]
    exact h

/-- A value of a type the port `q` accepts, at the port's scalar, reads at `q`. -/
theorem toErased_of_compatible {d : DType} {q : Port} {v : Value Machine.reference}
    (hc : q.isCompatibleWithSource v.type.port = true) (hs : portScalar d q = v.type.scalar) :
    ∃ w, v.toErased v.type.scalar = .ok w ∧
      ∃ x, @Port.read _ (Machine.reference.storageAt v.type.scalar) q w = .ok x := by
  obtain ⟨⟨⟨kind, s⟩, sc⟩, x⟩ := v
  obtain ⟨kind', s'⟩ := q
  simp only [Port.isCompatibleWithSource, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true,
    Port.mk.injEq] at hc
  rcases hc with ⟨rfl, rfl⟩ | ⟨⟨rfl, rfl | rfl⟩, rfl⟩
  · rcases kind with (_ | _ | _) | _ | _ | _ <;>
      exact ⟨⟨⟨_, s⟩, x⟩, by simp [Value.toErased, pure, Except.pure], x, by
        simp [Port.read, pure, Except.pure]⟩
  all_goals exact ⟨⟨⟨_, s⟩, x⟩, by simp [Value.toErased, pure, Except.pure], x, by
    simp [Port.read, pure, Except.pure]⟩

/-- **An input step of the program of an operator runs**: on inputs of the program, step `k` reads
argument `k` at its port. -/
theorem opProgram_step_input {d : DType} {op : Op ins outs} (a : (opProgram d op).Inputs)
    {k : Nat} (hk : k < ins.length) (earlier : Array (List (Value Machine.reference))) :
    ∃ vs fl, (opProgram d op).program.step Machine.reference (opProgram d op).payload a.1 earlier k
      (.node (.input k ins[k])) = .ok (vs, fl) := by
  obtain ⟨hl, h⟩ := opProgram_checkArguments_iff.1 a.2
  rw [List.length_map, Array.length_toList] at hl
  obtain ⟨hc, hsc⟩ := h k hk (by simp [hl, hk])
  simp only [List.getElem_map, Array.getElem_toList] at hc hsc
  generalize hv : a.1[k] = v at hc hsc
  have ha : a.1[k]? = some v := by rw [Array.getElem?_eq_getElem (by omega), hv]
  simp only [IR.Program.step, ha]
  generalize hsp : (opProgram d op).program.scalar k = sc
  rw [opProgram_scalar_input hk, hsc] at hsp
  subst hsp
  obtain ⟨w, hw, x, hx⟩ := toErased_of_compatible hc hsc
  exact ⟨[Value.ofErased v.type.scalar ⟨ins[k], x⟩], {}, by
    simp only [hw, hx, bind, Except.bind, pure, Except.pure]⟩

/-- **The program of an operator that takes no custom operation passes the payload check.** -/
theorem opProgram_payload_check {d : DType} {op : Op ins outs}
    (hcustom : (Program.Step.node (.op ⟨ins, outs, op⟩ (opRefs ins))).custom? = none) :
    (opProgram d op).payload.check (opProgram d op).program = .ok () := by
  have hs := opProgram_nodes_size d op
  have hp : ∀ i, (opProgram d op).payload.content i = .none := by
    intro i
    simp only [opProgram, Program.Payload.content, Array.getElem?_replicate]
    split <;> rfl
  unfold Program.Payload.check
  rw [ite_eq_left (by simp [opProgram])]
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size]
  refine Except.bind_eq_ok_iff.2 ⟨PUnit.unit, forIn_eq_ok_of fun i hi => ?_, rfl⟩
  have hi : i < ins.length + 1 := by simpa [hs] using hi
  rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
  · simp [opProgram_node_input hi, hp, Program.Step.custom?, pure, Except.pure]
  · simp only [opProgram_node_op, hcustom, hp]
    rfl

/-- **The program of an operator passes its checks** at an element type with arithmetic, where the
operator passes its own, has a value, frozen or detached port and an output, and its integer ports
have positive widths. -/
theorem opProgram_check {d : DType} {op : Op ins outs}
    (hd : ∀ i, Machine.reference.checkScalar i d = .ok ())
    (hscalar : (ins ++ outs).any (·.kind.isScalar) = true) (hout : outs ≠ [])
    (hwidth : (ins ++ outs).all (·.isWidthPositive) = true) (hop : op.check = .ok ()) :
    (opProgram d op).program.check Machine.reference = .ok () := by
  have hs := opProgram_nodes_size d op
  have hat : ∀ i (h : i < (opProgram d op).program.nodes.size),
      (∃ hi : i < ins.length, (opProgram d op).program.nodes[i] =
        { step := .node (.input i ins[i]), scalar := portScalar d ins[i] }) ∨
      i = ins.length ∧ (opProgram d op).program.nodes[i] =
        { step := .node (.op ⟨ins, outs, op⟩ (opRefs ins)), scalar := some d } := by
    intro i h
    rcases Nat.lt_succ_iff_lt_or_eq.1 (hs ▸ h) with hi | rfl
    · exact .inl ⟨hi, (Array.getElem?_eq_some_iff.1 (opProgram_node_input hi)).2⟩
    · refine .inr ⟨rfl, ?_⟩
      rw [(Array.getElem?_eq_some_iff.1 (opProgram_node_op (d := d) (op := op))).2, hscalar]
      rfl
  have hports : ∀ k (hk : k < ins.length) i, k < i →
      (opProgram d op).program.portBefore i ⟨k, 0⟩ = some ins[k] := by
    intro k hk i hi
    exact IR.Graph.portBefore_eq_some_iff.2 ⟨hi, _, opProgram_node_input hk, rfl⟩
  rw [Program.check_eq_ok_iff]
  refine ⟨fun i h => ?_, fun i h => ?_, fun r hr => ?_, ?_, ?_⟩
  · rcases hat i h with ⟨hi, hn⟩ | ⟨rfl, hn⟩
    · simp only [hn, Program.checkScalar, opProgram_scalar_input hi]
      have hw : ins[i].isWidthPositive = true := List.all_eq_true.1 hwidth _
        (List.mem_append_left _ (List.getElem_mem hi))
      by_cases hk : ins[i].kind.isScalar = true <;>
        simp [portScalar, Program.Step.ports, Program.Step.widthPorts, hk, hw, hd, pure,
          Except.pure]
    · simp only [hn, Program.checkScalar, opProgram_scalar_op hscalar]
      exact ⟨by simp only [Program.Step.ports, hscalar, hd], hwidth⟩
  · rw [Program.checkStep_eq_ok_iff]
    rcases hat i h with ⟨hi, hn⟩ | ⟨rfl, hn⟩
    · simp [hn, Program.StepOk]
    · rw [hn]
      refine ⟨⟨List.forall₂_iff_get.2 ⟨by simp [opRefs], fun k h₁ h₂ => ?_⟩, hop⟩,
        fun x hx hsc => ?_⟩
      · exact ⟨ins[k], by simpa [opRefs] using hports k h₂ _ h₂,
          Port.isCompatibleWithSource_self _⟩
      · obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hx
        simp only [List.length_zip, opRefs, List.length_map, List.length_range, Nat.min_self] at hk
        simp only [List.getElem_zip] at hsc ⊢
        simp only [opRefs, List.getElem_map, List.getElem_range]
        rw [opProgram_scalar_input hk, opProgram_scalar_op hscalar, portScalar, hsc]
        rfl
  · simp only [opProgram, List.mem_toArray, List.mem_map, List.mem_range] at hr
    obtain ⟨j, hj, rfl⟩ := hr
    exact ⟨outs[j], by rw [hs]; exact Nat.lt_succ_self _, _, opProgram_node_op,
      List.getElem?_eq_getElem hj⟩
  · simpa [opProgram] using hout
  · simp [opProgram_inputIndices, List.count_range]

/-- **The program of an operator whose ports carry values has an input.** -/
theorem opProgram_inputs_nonempty {d : DType} {op : Op ins outs}
    (h : ∀ q ∈ ins, Nonempty (@Port.Carrier (Machine.reference.CarrierAt (some d))
      (Machine.reference.storageAt (some d)) q)) : Nonempty (opProgram d op).Inputs := by
  let _ := Machine.reference.storageAt (some d)
  have hv : ∀ q ∈ ins, ∃ v : Value Machine.reference,
      v.type = Program.PortType.ofPort (portScalar d q) q := by
    intro q hq
    obtain ⟨x⟩ := h q hq
    refine ⟨Value.ofErased (some d) ⟨q, x⟩, ?_⟩
    rw [Value.type_ofErased]
    simp only [Program.PortType.ofPort, portScalar]
    split <;> simp_all
  choose f hf using hv
  refine ⟨(ins.attach.map fun q => f q.1 q.2).toArray, opProgram_checkArguments_iff.2
    ⟨by simp, fun k hk _ => ?_⟩⟩
  simp only [List.map_map, List.getElem_map, List.getElem_attach, Function.comp_apply, hf]
  refine ⟨Port.isCompatibleWithSource_self _, ?_⟩
  simp only [Program.PortType.ofPort, portScalar]
  split <;> simp_all

/-- **The program of a matrix product passes its checks** at every binary format and size. -/
theorem opProgram_matrixProduct_check (f : FloatFormat) (m n p : Nat) :
    (opProgram (.binary f) (Op.matrixProduct m n p)).program.check Machine.reference = .ok () :=
  opProgram_check (fun _ => Machine.checkScalar_eq_ok.2 ⟨rfl, rfl, rfl⟩) rfl
    (List.cons_ne_nil _ _) rfl (Op.check_of_checkCovers
      ((Op.checkOrder_eq_ok "matmul" .leftFold n).2 (Tensor.ReduceOrder.covers_leftFold n)))

/-! ## The graph of one operator -/

section OpGraph

variable {α : Type} [Storage α] [Context α] [Stored α]

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

/-- **The graph of one operator** at the scalar `α`: an input node per input port of `op`, then `op`
on them; its outputs are the operator's. -/
def opGraph (α : Type) [Storage α] (op : Op ins outs) : LoweredGraph α where
  graph :=
    { nodes := (ins.mapIdx Node.input ++ [Node.op ⟨ins, outs, op⟩ (opRefs ins)]).toArray
      outputs := ((List.range outs.length).map fun j => (⟨ins.length, j⟩ : Ref)).toArray }
  payload := {}

/-- **The graph of an operator runs** (`graphRuns`), at sizes that need not be numerals, where the
operator passes its check, has a rule at the scalar that checks no input value, and each of its
input ports reads its default value. -/
theorem opGraph_runs {op : Op ins outs} (hop : op.check = .ok ())
    (htotal : ((op.rule? (α := α)).isSome && !op.isValueChecked) = true)
    (hread : ∀ p ∈ ins, (p.read (defaultValue (α := α) p)).isOk = true) :
    graphRuns (opGraph α op) = true := by
  have hmem : ∀ {k p}, Node.input k p ∈ (opGraph α op).graph.nodes → ins[k]? = some p := by
    intro k p h
    simp only [opGraph, List.mem_toArray, List.mem_append, List.mem_mapIdx, List.mem_singleton,
      reduceCtorEq, or_false] at h
    obtain ⟨i, hi, h⟩ := h
    cases h
    exact List.getElem?_eq_getElem hi
  have hinput : ∀ {k} (hk : k < ins.length),
      (opGraph α op).graph.nodes[k]? = some (.input k ins[k]) := by
    intro k hk
    simp only [opGraph, List.getElem?_toArray]
    rw [List.getElem?_append_left (by simpa using hk)]
    simp [hk]
  have hnode : (opGraph α op).graph.nodes[ins.length]? =
      some (.op ⟨ins, outs, op⟩ (opRefs ins)) := by
    simp only [opGraph, List.getElem?_toArray]
    rw [List.getElem?_append_right (by simp)]
    simp
  have hsize : (opGraph α op).graph.nodes.size = ins.length + 1 := by simp [opGraph]
  refine graphRuns_of_wellFormed ⟨fun i h => ?_, fun r hr => ?_⟩ ?_ ?_
    (readsInputs_defaultInputs (fun k p q hp hq => Option.some.inj ((hmem hp).symm.trans (hmem hq)))
      fun k p h => hread p (List.mem_of_getElem? (hmem h)))
  · rcases Nat.lt_succ_iff_lt_or_eq.1 (hsize ▸ h) with hi | rfl
    · rw [(Array.getElem?_eq_some_iff.1 (hinput hi)).2]
      trivial
    · rw [(Array.getElem?_eq_some_iff.1 hnode).2]
      refine ⟨List.forall₂_iff_get.2 ⟨by simp [opRefs], fun k h₁ h₂ => ?_⟩, hop⟩
      exact ⟨ins[k], by simpa [opRefs] using ⟨h₂, _, hinput h₂, rfl⟩,
        Port.isCompatibleWithSource_self _⟩
  · simp only [opGraph, List.mem_toArray, List.mem_map, List.mem_range] at hr
    obtain ⟨j, hj, rfl⟩ := hr
    exact ⟨outs[j], by rw [hsize]; exact Nat.lt_succ_self _, _, hnode, List.getElem?_eq_getElem hj⟩
  · simpa [Graph.isTotal, opGraph, List.all_eq_true] using htotal
  · refine List.all_eq_true.2 fun j hj => ?_
    rw [List.mem_range, hsize] at hj
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hi | rfl
    · rw [hinput hi]
    · rw [hnode]

end OpGraph

end TorchLean.IR
