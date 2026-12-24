/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Stored
public import TorchLean.NN.IR.Typed

/-!
# How the values of a run read in the reals

`Readable.read` reads a value of a scalar in the extended reals: a real as itself, a word of a
binary format as FloatLib reads it (its rational, an infinity of its sign, or no reading for a NaN),
and a host float as its word of its interchange format. `ratOf` is the rational of a finite binary
value, which a record of a run in exact rationals holds of it (`read_ratOf`).

`realTensor?`, `realValue?` and `realPayload` read tensors, values and the constants of a graph in
the reals where every entry reads finite, so the graph a run computes in rounded arithmetic can be
evaluated in exact arithmetic on the same inputs and constants.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Numerics (NumericalValue)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

/-! ## Reading scalars -/

/-- **How a value of a scalar reads in the extended reals**: a finite value as its real number, an
infinity as an infinity of its sign, and a NaN with no reading. One instance for a scalar: a second
would change what a statement about its values says. -/
class Readable (α : Type) where
  /-- The reading of a value. -/
  read : α → NumericalValue ℝ

/-- A real reads as itself. -/
instance : Readable ℝ := ⟨.finite⟩

/-- A configured binary value of the reference runtime reads as its word in FloatLib. -/
instance (f : FloatFormat) : Readable (Binary.Scalar f) :=
  ⟨fun x => ((Model.arithmetic f).value (FloatLib.Floats.ExecFloat.Binary.toModel x)).map (↑)⟩

/-- **The rational a configured binary value holds**, `0` for an infinity or a NaN: what a record
of a run in exact rationals holds of a finite value (`read_ratOf`), and the value `re` reads
(`ratOf_cast`). -/
def ratOf {f : FloatFormat} (x : Binary.Scalar f) : ℚ :=
  (Model.toRat? (FloatLib.Floats.ExecFloat.Binary.toModel x)).getD 0

/-- **A finite binary value reads as its rational.** -/
theorem read_ratOf {f : FloatFormat} {x : Binary.Scalar f}
    (h : (Model.toRat? (FloatLib.Floats.ExecFloat.Binary.toModel x)).isSome) :
    Readable.read x = .finite ((ratOf x : ℚ) : ℝ) := by
  simp only [Readable.read, ratOf, Model.arithmetic, Model.exactNumericalSystem,
    Model.toRat?] at h ⊢
  revert h
  cases Model.toDyadic? (FloatLib.Floats.ExecFloat.Binary.toModel x) <;>
    simp [NumericalValue.map]

/-- A host float's value, `Float` or `Float32`, read as its word of its interchange format. -/
def hostReading (α : Type) [Numeric.HostFloat α] (x : α) : NumericalValue ℝ :=
  ((Model.arithmetic (Numeric.HostFloat.format α)).value (Numeric.HostFloat.toModel x)).map (↑)

/-- `Float` reads as its word of binary64. -/
instance : Readable Float := ⟨hostReading Float⟩

/-- `Float32` reads as its word of binary32. -/
instance : Readable Float32 := ⟨hostReading Float32⟩

/-! ## Reading tensors, values and constants -/

section Real

variable {α : Type} [Storage α] [Readable α]

/-- The real tensor of a tensor of the scalar, where every entry reads finite. -/
noncomputable def realTensor? {s : Shape} (x : Tensor α s) : Option (Tensor ℝ s) :=
  open Classical in
  if h : ∀ i, (Readable.read (x.getFlat i)).finite?.isSome then
    some (Tensor.ofFlatFn fun i => (Readable.read (x.getFlat i)).finite?.get (h i))
  else none

/-- The real value of an erased value, where every entry of a tensor of the scalar reads finite:
the same port, the tensor of the readings; a Boolean, integer or index value as it is. -/
noncomputable def realValue? : ErasedValue α → Option (ErasedValue ℝ)
  | ⟨⟨.value, s⟩, x⟩ => (realTensor? x).map fun y => ⟨⟨.value, s⟩, y⟩
  | ⟨⟨.frozen, s⟩, x⟩ => (realTensor? x).map fun y => ⟨⟨.frozen, s⟩, y⟩
  | ⟨⟨.detached, s⟩, x⟩ => (realTensor? x).map fun y => ⟨⟨.detached, s⟩, y⟩
  | v => (IR.ErasedValue.native? v).bind (IR.Native.at ℝ)

/-- **The real version of a payload**: each constant read in the reals (`realValue?`), none where
an entry has no finite reading; custom programs have none. -/
noncomputable def realPayload (P : Payload α) : Payload ℝ where
  const? i := (P.const? i).bind realValue?

end Real

end TorchLean.IR
