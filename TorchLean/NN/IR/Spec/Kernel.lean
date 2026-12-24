/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Spec

/-!
# Elementwise kernels refine the operators they compute

A custom node runs the checked program its payload stores at its id (`IR.runCustom`). When that
program is an `Kernel.Elementwise n f`, a program whose reference reads inputs `0` to `n - 1` at
each output index and applies the scalar function `f` (`Kernel.Fn`), the node computes `f` at every
coordinate of its inputs. `Kernel.Elementwise.refines` says that such a node returns only what the
node of any operator that computes `f` coordinatewise returns, under every operator semantics,
payload inputs and earlier outputs, where the shape fits the expression language's addressing.
Through `IR.runSpec_refines` a graph with such custom nodes refines the graph with the operators.

The pieces: `TensorPack.read_ofErased_replicate` reads a pack of `n` tensors of one shape decoded
from erased values (`TensorPack.ofErased`) back at each operand, and
`Kernel.Program.eval_elementwise` evaluates an elementwise program on such a pack to the tensor of
`f` at each coordinate (`Kernel.Program.eval_eq_reference`, `Kernel.Reader.apply_eq_ok`).
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics.Refine (Refines Level.bits)

variable {α : Type} [Storage α]

/-- A pack of `n` tensors of shape `s` decoded from erased values from `start` on holds, at each
operand `i`, the tensor of entry `start + i`, which its reader reads at every in-bounds index. -/
theorem TensorPack.read_ofErased_replicate {s : Shape} :
    ∀ {n start : Nat} {values : Array (SomeTensor α)} {pack : TensorPack α (List.replicate n s)},
      TensorPack.ofErased values start = .ok pack → ∀ i : Fin n, ∃ t : Tensor α s,
        values[start + i]? = some ⟨s, t⟩ ∧ ∀ (index : UInt64) (h : index.toNat < s.size),
          Kernel.Reader.ofTensorPack pack i index = .ok (Tensor.getFlat t ⟨index.toNat, h⟩)
  | 0, _, _, _, _, i => i.elim0
  | n + 1, start, values, pack, h, i => by
      simp only [List.replicate_succ, TensorPack.ofErased] at h
      cases hv : values[start]? with
      | none => simp [hv, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
      | some value =>
        by_cases hs : value.shape = s
        · cases hrest : TensorPack.ofErased values (start + 1) (shapes := List.replicate n s) with
          | error e => simp [hv, hs, hrest, bind, Except.bind, pure, Except.pure] at h
          | ok rest =>
            simp only [hv, hs, hrest, bind, Except.bind, pure, Except.pure, dite_true,
              Except.ok.injEq] at h
            subst h
            refine Fin.cases ?_ (fun k => ?_) i
            · refine ⟨value.cast hs, ?_, fun index hi => ?_⟩
              · obtain ⟨sh, t⟩ := value
                cases hs
                simpa using hv
              · simp [Kernel.Reader.ofTensorPack, hi]
            · obtain ⟨t, ht, hr⟩ := TensorPack.read_ofErased_replicate hrest k
              refine ⟨t, by simpa [Nat.add_assoc, Nat.add_comm 1] using ht, fun index hi => ?_⟩
              have := hr index hi
              simp only [Kernel.Reader.ofTensorPack, List.length_replicate] at this ⊢
              simpa [Fin.val_succ, Nat.succ_lt_succ_iff, hi] using this
        · simp [hv, hs, bind, Except.bind, pure, Except.pure, throw, throwThe,
            MonadExceptOf.throw] at h

namespace Kernel

/-- **An elementwise program evaluates to `f` at each coordinate**: on a pack of `n` tensors of
shape `s` decoded from erased values `⟨s, ts i⟩`, where `s` fits the expression language's
addressing. -/
theorem Program.eval_elementwise {n : Nat} {f : Fn α n} (e : Elementwise n f) {s : Shape}
    (hs : s.size ≤ UInt64.size) {values : Array (SomeTensor α)}
    {pack : TensorPack α (List.replicate n s)} (hpack : TensorPack.ofErased values = .ok pack)
    {ts : Fin n → Tensor α s} (hts : ∀ i : Fin n, values[i.val]? = some ⟨s, ts i⟩) :
    e.program.eval pack s = .ok (Tensor.ofCoordFn fun c => Fn.applyAt n f fun i => ts i c) := by
  have hread : ∀ (i : Fin n) (index : UInt64) (h : index.toNat < s.size),
      Reader.ofTensorPack pack i index = .ok (Tensor.getFlat (ts i) ⟨index.toNat, h⟩) := by
    intro i index h
    obtain ⟨t, ht, hr⟩ := TensorPack.read_ofErased_replicate hpack i
    rw [Nat.zero_add, hts i, Option.some.injEq] at ht
    obtain rfl : ts i = t := eq_of_heq (SomeTensorOf.mk.inj ht).2
    exact hr index h
  rw [Program.eval_eq_reference, ite_eq_left hs]
  have hentry : ∀ index : Fin s.size, e.program.reference (Reader.ofTensorPack pack)
      index.val.toUInt64 = .ok (Fn.applyAt n f fun i => Tensor.getFlat (ts i) index) := by
    intro index
    have hlt : index.val.toUInt64.toNat = index.val :=
      UInt64.toNat_ofNat_of_lt' (Nat.lt_of_lt_of_le index.isLt hs)
    rw [e.reference_eq]
    refine Reader.apply_eq_ok fun i => ?_
    rw [Nat.zero_add, hread i _ (by rw [hlt]; exact index.isLt)]
    congr 2
    exact Fin.ext hlt
  simp only [hentry]
  show Tensor.generateFlatM s (pure ∘ fun index => _) = _
  rw [Tensor.generateFlatM, Tensor.sequenceFinM_pure, pure_bind]
  congr 1
  apply Tensor.ext
  intro c
  rw [Tensor.get_ofFlatFn, Tensor.get_ofCoordFn]
  congr 1

variable [Context α] [Op.Capabilities α]

/-- **An elementwise kernel refines the operator it computes.** Let `op` take `n` value inputs of
shape `s` to one of shape `s`, and return on every `n` tensors the tensor of `f` at each
coordinate (`hop`). A custom node whose payload program is that of an `Elementwise n f` returns
only what the node of `op` with the same references returns, under every semantics `S`, payload
inputs and earlier outputs, where `s` fits the expression language's addressing. -/
theorem Elementwise.refines {n : Nat} {f : Fn α n} (e : Elementwise n f) {s : Shape}
    {op : Op (List.replicate n (.value s)) [.value s]} (S : Op.Semantics α) (name : String)
    (payload : IR.Payload α) (inputs : List (ErasedValue α)) (id : Nat) (refs : Array IR.Ref)
    (hprogram : payload.custom? id = some e.program) (hs : s.size ≤ UInt64.size)
    (hop : ∀ ts : Fin n → Tensor α s, op.invoke (.ok (List.ofFn fun i => ⟨.value s, ts i⟩)) =
      .ok [⟨.value s, Tensor.ofCoordFn fun c => Fn.applyAt n f fun i => ts i c⟩]) :
    Refines Eq Level.bits
      (IR.Node.spec S payload inputs id (.op ⟨_, _, .custom name (List.replicate n s) s⟩ refs))
      (IR.Node.spec Op.invokeSpec payload inputs id (.op ⟨_, _, op⟩ refs)) := by
  rintro earlier _ rfl vs hL
  refine ⟨vs, ?_, rfl⟩
  -- The custom node read its references as values `⟨s, ts i⟩` and ran the program on them.
  simp only [IR.Node.spec, IR.evalOp] at hL
  obtain ⟨out, hout, hvs⟩ := Except.bind_eq_ok_iff.1 hL
  cases hvs
  have hsize : refs.size = n := by
    by_contra hne
    simp [IR.runCustom, hne, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at hout
  simp only [IR.runCustom, List.length_replicate, hsize, hprogram, IR.customOutput] at hout
  simp only [ite_true, Except.bind_eq_ok_iff] at hout
  obtain ⟨values, hvalues, pack, hpack, hrun⟩ := hout
  rw [Array.mapM_eq_mapM_toList] at hvalues
  obtain ⟨zs, hzs, rfl⟩ : ∃ zs,
      refs.toList.mapM (fun r => r.read earlier >>= ErasedValue.toSomeTensor) = .ok zs ∧
        zs.toArray = values := by
    cases h : refs.toList.mapM (fun r => r.read earlier >>= ErasedValue.toSomeTensor) with
    | error e => simp [h, Functor.map, Except.map] at hvalues
    | ok zs => exact ⟨zs, rfl, by simpa [h, Functor.map, Except.map] using hvalues⟩
  obtain ⟨ws, hws, hrel⟩ := IR.mapM_bind_eq_ok.1 hzs
  choose ts hts _ using TensorPack.read_ofErased_replicate hpack
  have hts' : ∀ i : Fin n, zs.toArray[i.val]? = some ⟨s, ts i⟩ := fun i => by
    simpa using hts i
  -- Each reference reads the value `⟨.value s, ts i⟩`.
  have hlen : ws.length = n := by
    rw [← hsize, ← Array.length_toList]
    exact (List.mapM_eq_ok_iff_forall₂.1 hws).length_eq.symm
  have hwsof : ws = List.ofFn fun i => ⟨.value s, ts i⟩ := by
    refine List.ext_getElem (by simp [hlen]) fun i h₁ h₂ => ?_
    have hzlen : i < zs.length := (List.mapM_eq_ok_iff_forall₂.1 hzs).length_eq ▸
      (List.mapM_eq_ok_iff_forall₂.1 hws).length_eq ▸ h₁
    have hw := (List.forall₂_iff_get.1 hrel).2 i h₁ hzlen
    have hi : i < n := by simpa using h₂
    have hzi := hts' ⟨i, hi⟩
    simp only [List.getElem?_toArray, List.getElem?_eq_getElem hzlen, Option.some.injEq] at hzi
    simp only [List.get_eq_getElem, hzi] at hw
    simp only [List.getElem_ofFn]
    unfold ErasedValue.toSomeTensor at hw
    split at hw
    · rename_i sh x hx
      simp only [pure, Except.pure, Except.ok.injEq, SomeTensorOf.mk.injEq] at hw
      obtain ⟨rfl, hx'⟩ := hw
      rw [hx, eq_of_heq hx']
    · simp [throw, throwThe, MonadExceptOf.throw] at hw
  have hout : out = Tensor.ofCoordFn fun c => Fn.applyAt n f fun i => ts i c := by
    rw [Program.eval_elementwise e hs hpack fun i => hts' i] at hrun
    simpa [Except.mapError] using hrun.symm
  subst hout
  have hinv := hop ts
  rw [← hwsof] at hinv
  obtain ⟨_, _, rule, -, -, -, hrule, -⟩ := Op.invoke_eq_ok hinv
  have hne : ∀ (name' : String) (shapes : List Shape) (output : Shape),
      List.replicate n (Port.value s) = shapes.map Port.value →
      HEq (⟨[.value s], op⟩ : Σ outs, Op (List.replicate n (Port.value s)) outs)
        (⟨[Port.value output], Op.custom name' shapes output⟩ :
          Σ outs, Op (shapes.map Port.value) outs) → False := by
    intro name' shapes output h₁ h₂
    have heq : (⟨_, _, op⟩ : IR.Operator) = ⟨_, _, Op.custom name' shapes output⟩ := Sigma.ext h₁ h₂
    have := congrArg (fun o : IR.Operator => (o.2.2.rule? (α := α)).isSome) heq
    simp only [hrule, Option.isSome_some] at this
    rw [show (Op.custom name' shapes output).rule? (α := α) = none from rfl] at this
    exact Bool.noConfusion this
  rw [IR.Node.spec_invokeSpec, IR.Node.eval, IR.evalOp.eq_2 _ _ _ _ _ _ _ hne, hws]
  exact hinv

end Kernel

end TorchLean
