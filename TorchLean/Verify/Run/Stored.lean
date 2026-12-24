/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.FormatName
public import TorchLean.Tensor.Numeric.InverseTrig.Real
public import TorchLean.Tensor.Special.Fn
public import TorchLean.Tensor.ComplexFn
public import TorchLean.Tensor.Op.Columns
public import TorchLean.Verify.Run.Shortcut

/-!
# How the values of a graph's scalar are stored

A claim about what a graph over a scalar `α` may return reads how the scalar's values are stored:
how far one value lies from another in the words of their format, their element type, the precision
at which the op table's `ulps` column states its bounds, the values read as the words of a binary
format (`Stored.binary?`), and the optional capabilities of the graph's operators
(`Stored.capabilities`). A `Stored` instance gives them, with an explicit choice of the
capabilities, so a claim reads the same operators under any imports.

The exact reals, the configured binary scalars of the reference runtime, `Float` and `Float32` have
instances. At the exact reals a value lies within any number of words only of itself.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Numerics.Refine (Arithmetic)

/-- **How the values of a scalar are stored**: their element type; whether one value lies within `k`
words of another; the precision at which the op table states its accuracy bounds; and the
capabilities the scalar's operators have, chosen with the scalar's instance. -/
class Stored (α : Type) where
  /-- The element type the values are of, `none` where TorchLean has none for them. -/
  dtype : Option DType
  /-- Whether the value `y` lies within `k` words of `x`. -/
  Within : Nat → α → α → Prop
  /-- Every value lies within every number of words of itself. -/
  within_refl : ∀ k x, Within k x x
  /-- Within `k` words is within every larger number of words. -/
  within_mono : ∀ {k k' : Nat} {x y : α}, k ≤ k' → Within k x y → Within k' x y
  /-- The precision of the op table's bounds at this format, `none` where it states none. -/
  precision : Option Op.Ulps.Precision := none
  /-- The values read as the words of a binary format, which the shortcut words about a format's
  words and the accumulators read (`TorchLean.Verify.Run.Shortcut`); `none` where no format's words
  are the values. -/
  binary? : Option (BinaryReading α) := none
  /-- **The optional capabilities the operators read** at this scalar, an explicit choice of the
  scalar's instance: a claim about a graph reads these, so an import that adds a capability to the
  scalar, which instance search would read in place of the low-priority fallback
  `Op.Capability.absent`, changes no claim. -/
  capabilities : Op.Capabilities α

/-- A scalar's capabilities as an instance, its `Stored` choice: the modules that state what a
graph allows make it a local instance, so that every operator they state reads these. -/
@[instance_reducible] def Stored.toCapabilities {α : Type} [s : Stored α] : Op.Capabilities α :=
  s.capabilities

-- Here a scalar's capabilities are its `Stored` choice wherever an operator asks for
-- `Op.Capabilities`.
attribute [local instance high] Stored.toCapabilities

/-- The precision of the op table's bounds at a binary format: `binary32`, `binary64`, every other
IEEE format, or none. -/
def precisionOf (f : FloatFormat) : Option Op.Ulps.Precision :=
  if f = FloatFormat.binary32 then some .binary32
  else if f = FloatFormat.binary64 then some .binary64
  else if f.encoding = .ieee then some .ieee
  else none

/-- The element type `d` as messages about a program's settings write it: a binary format of
FloatLib's catalog under FloatLib's name (`formatName?`), and every other type as
`DType.describe`. -/
def dtypeText : DType → String
  | .binary f => ((formatName? f).map toString).getD (DType.binary f).describe
  | .complex component => s!"complex({dtypeText component})"
  | d => d.describe

/-- **`y` lies within `k` words of `x`**, both read as the words of a binary format, as FloatLib's
arithmetic of the format counts them (`Arithmetic.Within`): within none only the same word; from
one on, at most `k` steps apart, with the two zeros one word. -/
def BinaryReading.Within {α : Type} (r : BinaryReading α) (k : Nat) (y x : α) : Prop :=
  (Model.arithmetic r.format).Within k (r.toModel y) (r.toModel x)

/-- A value lies within every number of words of itself. -/
theorem BinaryReading.within_refl {α : Type} (r : BinaryReading α) (k : Nat) (x : α) :
    r.Within k x x :=
  Arithmetic.Within.refl (A := Model.arithmetic r.format) k (r.toModel x)

/-- Within `k` words is within every larger number of words. -/
theorem BinaryReading.within_mono {α : Type} (r : BinaryReading α) {k k' : Nat} {y x : α}
    (hk : k ≤ k') (h : r.Within k y x) : r.Within k' y x :=
  Arithmetic.Within.mono (A := Model.arithmetic r.format) h hk

/-- The exact reals: values are exact, so a value lies within any number of words only of itself.
Their operators have every capability but C's `nextafter` and the interchange word: the integral
roundings, the error function, the inverse trigonometric functions, the cube root, the special
functions, `frexp`, the fused multiply-add and the complex functions. -/
noncomputable instance : Stored ℝ where
  dtype := some .real
  Within _ := Eq
  within_refl _ _ := rfl
  within_mono _ h := h
  capabilities :=
    { rounding? := some inferInstance, erf? := some inferInstance,
      inverseTrig? := some inferInstance, cbrt? := some inferInstance, nextafter? := none,
      bits? := none, special? := some inferInstance, frexp? := some inferInstance,
      fma? := some inferInstance, complex? := some inferInstance }

/-- The configured binary values of the reference runtime are words of their format, with the
reference runtime's capabilities of the format (`Reference.capabilities`), the ones its typed
programs run with. -/
instance (f : FloatFormat) : Stored (Binary.Scalar f) where
  dtype := some (.binary f)
  Within := BinaryReading.Within (.binary f)
  within_refl := BinaryReading.within_refl _
  within_mono := BinaryReading.within_mono _
  precision := precisionOf f
  binary? := some (.binary f)
  capabilities := Reference.capabilities (.binary f)

/-- The capabilities of a host float, `Float` or `Float32`: the integral roundings, the error
function (FloatLib's `Model.erf` of the format), the inverse trigonometric functions and the fused
multiply-add, and none of the others. -/
@[instance_reducible] def hostCapabilities (α : Type) [Rounding α] [Erf α] [InverseTrig α] [FMA α] :
    Op.Capabilities α :=
  { rounding? := some inferInstance, erf? := some inferInstance, inverseTrig? := some inferInstance,
    cbrt? := none, nextafter? := none, bits? := none, special? := none, frexp? := none,
    fma? := some inferInstance, complex? := none }

/-- `Float` is a word of binary64, with the capabilities of a host float. -/
instance : Stored Float where
  dtype := some (.binary (Numeric.HostFloat.format Float))
  Within := BinaryReading.Within (.host Float)
  within_refl := BinaryReading.within_refl _
  within_mono := BinaryReading.within_mono _
  precision := precisionOf (Numeric.HostFloat.format Float)
  binary? := some (.host Float)
  capabilities := hostCapabilities Float

/-- `Float32` is a word of binary32, with the capabilities of a host float. -/
instance : Stored Float32 where
  dtype := some (.binary (Numeric.HostFloat.format Float32))
  Within := BinaryReading.Within (.host Float32)
  within_refl := BinaryReading.within_refl _
  within_mono := BinaryReading.within_mono _
  precision := precisionOf (Numeric.HostFloat.format Float32)
  binary? := some (.host Float32)
  capabilities := hostCapabilities Float32

section Values

variable {α : Type} [Storage α] [Stored α]

/-- **`v` within `k` words of `w`**: the same port, every entry of a tensor of the scalar within `k`
words of the entry of `w` at its position, and the same value at every other port (`Entries`). -/
def Stored.nearValue (k : Nat) (v w : ErasedValue α) : Prop :=
  Entries (Stored.Within k) v w

/-- Outputs within `k` words of outputs, one by one. -/
def Stored.near (k : Nat) (vs ws : List (ErasedValue α)) : Prop :=
  List.Forall₂ (Stored.nearValue k) vs ws

/-- Outputs lie within every number of words of themselves. -/
theorem Stored.near_refl (k : Nat) (vs : List (ErasedValue α)) : Stored.near k vs vs :=
  List.forall₂_same.2 fun v _ => Entries.refl (Stored.within_refl k) v

/-- Outputs within some number of words of others are at their ports. -/
theorem Stored.near_ports {k : Nat} {vs ws : List (ErasedValue α)} (h : Stored.near k vs ws) :
    vs.map Sigma.fst = ws.map Sigma.fst :=
  Entries.ports h

end Values

end TorchLean.IR
