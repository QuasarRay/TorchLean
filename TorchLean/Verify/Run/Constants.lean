/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Nodes
public import TorchLean.Tensor.Op.Table.Movement

/-!
# Constant masks and zero padding

What a graph's constants say of the nodes that read them:

* `constMask? g j` is the Boolean tensor of constant node `j`, such as the mask of an attention,
  whose input port `maskIndex` finds;
* `zeroConst g j` is whether constant node `j` is a scalar of a configured binary format that reads
  `0`, such as the value of a `pad`;
* `Tensor.pad_apply_of_le`: past the end of the input along the first axis, a padded tensor holds
  the padding value. -/

@[expose] public section

namespace TorchLean

/-- **Past the end of the input along the first axis, a padded tensor holds the padding value.** -/
theorem Tensor.pad_apply_of_le {α : Type} [Storage α] {e₀ : ℕ} {ts : Shape}
    (x : Tensor α (e₀ :: ts)) (low high interior : Fin (Shape.rank (e₀ :: ts)) → ℕ) (value : α)
    (c : (Shape.pad (e₀ :: ts) low high interior).Coord)
    (h : low ⟨0, by simp⟩ + (interior ⟨0, by simp⟩ + 1) * e₀ ≤ Shape.Coord.index c 0) :
    Tensor.pad x low high interior value c = value := by
  rw [Tensor.pad_apply, dite_eq_right]
  intro hall
  have h0 := (hall ⟨0, by simp⟩).2.2
  rw [Shape.Coord.val_get] at h0
  simp only [Fin.val_cast, Shape.extent] at h0
  have h1 : e₀ ≤ (Shape.Coord.index c 0 - low ⟨0, by simp⟩) / (interior ⟨0, by simp⟩ + 1) :=
    (Nat.le_div_iff_mul_le (by omega : 0 < interior ⟨0, by simp⟩ + 1)).2 (by
      rw [Nat.mul_comm] at h
      omega)
  exact absurd h0 (by simpa using h1)

end TorchLean

namespace TorchLean.IR

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

section Masks

variable {α : Type} [Storage α]

/-- The position of an operator's input port named `mask`. -/
def maskIndex {ins outs : List Port} (op : Op ins outs) : Option ℕ :=
  op.inputNames.idxOf? "mask"

/-- The Boolean tensor of constant node `j`: its port is a Boolean port and its payload a Boolean
tensor at that port. -/
def constMask? (g : LoweredGraph α) (j : Nat) : Option (Σ s : Shape, Tensor Bool s) :=
  match g.graph.nodes[j]?, g.payload.const? j with
  | some (.const ⟨.bool, s⟩), some ⟨⟨.bool, s'⟩, x⟩ => if h : s' = s then some ⟨s, h ▸ x⟩ else none
  | _, _ => none

/-- Where `constMask?` finds a tensor, node `j` is a constant of a Boolean port and its payload that
tensor at that port. -/
theorem constMask?_spec {g : LoweredGraph α} {j : Nat} {s : Shape} {x : Tensor Bool s}
    (h : constMask? g j = some ⟨s, x⟩) :
    g.graph.nodes[j]? = some (.const ⟨.bool, s⟩) ∧ g.payload.const? j = some ⟨⟨.bool, s⟩, x⟩ := by
  unfold constMask? at h
  split at h
  · rename_i s₁ s₂ x₂ hn hc
    split at h
    · rename_i hs
      subst hs
      cases h
      exact ⟨hn, hc⟩
    · cases h
  · cases h

end Masks

variable {f : FloatFormat}

/-- The padding an operator adds, where it is a scalar `pad`: its shape and its low, high and
interior padding. -/
def padOf? : {ins outs : List Port} → Op ins outs →
    Option ((s : Shape) × (Fin s.rank → ℕ) × (Fin s.rank → ℕ) × (Fin s.rank → ℕ))
  | _, _, @Op.pad s low high interior .scalar => some ⟨s, low, high, interior⟩
  | _, _, _ => none

/-- Whether a configured binary value reads `0`. -/
def readsZero (v : Binary.Scalar f) : Bool :=
  ((Model.arithmetic f).value (ExecFloat.Binary.toModel v)).finite? == some 0

/-- Whether the constant at node `j` of a graph is a scalar that reads `0`. -/
def zeroConst (g : LoweredGraph (Binary.Scalar f)) (j : ℕ) : Bool :=
  match g.graph.nodes[j]?, g.payload.const? j with
  | some (.const ⟨.value, []⟩), some ⟨⟨.value, []⟩, x⟩ => readsZero (x ())
  | _, _ => false

/-- What `zeroConst` finds: node `j` is a scalar constant whose payload reads `0`. -/
theorem zeroConst_spec {g : LoweredGraph (Binary.Scalar f)} {j : ℕ} (h : zeroConst g j = true) :
    ∃ (hj : j < g.graph.nodes.size) (x : Tensor (Binary.Scalar f) []),
      g.graph.nodes[j] = .const ⟨.value, []⟩ ∧ g.payload.const? j = some ⟨⟨.value, []⟩, x⟩ ∧
        readsZero (x ()) = true := by
  unfold zeroConst at h
  split at h
  · rename_i x hn hp
    obtain ⟨hj, hn'⟩ := Array.getElem?_eq_some_iff.1 hn
    exact ⟨hj, x, hn', hp, h⟩
  · cases h

end TorchLean.IR
