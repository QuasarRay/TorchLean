/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Init.Data.BitVec.Lemmas
public import TorchLean.NN.IR.DType
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Word
public import TorchLean.Tensor.Op.Capability
public import TorchLean.Tensor.Op.Port
public import FloatLib.Numerics.Executable.Conversion.Core
public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Proof
public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Value.CoreProof

/-!
# Element types of the reference runtime

The carriers, words and conversions of the IR's element types, below the reference runtime of
typed programs. The binary carriers are FloatLib's configured formats (`Binary.Scalar`).
`Binary.cast` is FloatLib's exact-source binary conversion: it rounds the source's interchange word
once in the destination format and keeps its IEEE exception flags, and `Binary.cast_value` proves
that it returns FloatLib's specified directed rounding, exceptional encodings included. Neither
constants nor conversions pass through binary64.

The reference carriers (`Reference.Carrier`) add Booleans as `Bool` and integers of any positive
width as Lean's `BitVec`. Their signedness is part of the `DType`, not of a second carrier.
Integers and Booleans convert to binary formats by rounding their exact value once. A binary value
converts to an integer type by rounding its finite value to an integer in the cast's direction
(toward zero is C++'s `static_cast`, which PyTorch's conversions use), and fails at a NaN, an
infinity or an integer the type cannot hold. PyTorch's conversion is undefined at those values,
except to uint8, which `c10::convert` reaches through int64 (the PyTorch capture writes that route
as two casts). Integer types convert among themselves modulo `2 ^ width`, as `static_cast` does,
Booleans to integers as zero and one, and integers and binary values to Booleans as `x != 0`.

Element words are unsigned, including signed integer encodings, and Boolean words are zero or
one. Loading rejects excessive words, invalid descriptors and incompatible tensor sizes, and
`Reference.read_write` proves that encoding a decoded word gives the word back. A word of `w` bits
is told apart by a shift (`word >>> w = 0`, `Numeric.shiftRight_eq_zero_iff`) and becomes its value
without a reduction modulo `2 ^ w`. The reference runtime
`TorchLean.IR.Program.Machine.reference` takes the storage, arithmetic and capabilities
of each element type from `Reference.storage`, `Reference.arithmetic` and
`Reference.capabilities`. Compiled code takes the arithmetic of binary32 and binary64
with the addition, subtraction, multiplication and division that instance search finds at
FloatLib's `Binary32` and `Binary64`, its fixed-format kernels, and the configured arithmetic
at every other format (`Reference.arithmetic_eq_arithmeticFast`, from FloatLib's statements that
both decode to its model operations).
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange
open TorchLean.Numeric (shiftRight_eq_zero_iff)

namespace Binary

/-- FloatLib's configured representation for the complete validated format descriptor. -/
abbrev Scalar (format : FloatFormat) :=
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite

/-- FloatLib's exact-source binary conversion, retaining its IEEE exception flags. -/
def cast (source target : FloatFormat) (rounding : Model.IEEERoundingMode)
    (value : Scalar source) : Scalar target × ExecFloat.ConversionStatus :=
  let outcome := Model.cast source target (ExecFloat.Binary.toModel value)
    (mode := rounding) (status := true)
  (ExecFloat.Binary.ofModel outcome.value,
    { inexact := outcome.status.inexact
      overflow := outcome.status.overflow
      underflow := outcome.status.underflow
      invalid := outcome.status.invalid })

/-- The value of the binary cast is FloatLib's directed conversion `Model.cast` of the value of its
argument. -/
theorem cast_value (source target : FloatFormat) (rounding : Model.IEEERoundingMode)
    (value : Scalar source) :
    ExecFloat.Binary.toModel (cast source target rounding value).1 =
      Model.cast source target (ExecFloat.Binary.toModel value) (mode := rounding) := by
  simp only [cast, ExecFloat.Binary.toModel_ofModel, Model.value_cast]

end Binary

namespace Reference

/-- Configured binary values, Boolean values, and arbitrary-width integer bit vectors. -/
abbrev Carrier : DType → Type
  | .binary format => Binary.Scalar format
  | .bool => Bool
  | .integer _ (some width) => BitVec width
  | _ => Empty

/-- Whether `dtype` is valid and the reference runtime represents it: a binary format, the
Booleans or an integer type of fixed width. -/
def isSupported (dtype : DType) : Bool :=
  dtype.isValid && match dtype with
    | .binary _ | .bool | .integer _ (some _) => true
    | _ => false

/-- Decode one element word. A word with more bits than the element type has is rejected, as the
shift by the width tells (`Numeric.shiftRight_eq_zero_iff`), and an accepted word is the bit vector
of its value. -/
def read : (dtype : DType) → Nat → Except String (Carrier dtype)
  | .binary format, word =>
      if h : word >>> format.bitWidth = 0 then
        pure (ExecFloat.Binary.ofModel ⟨BitVec.ofNatLT word (shiftRight_eq_zero_iff.1 h)⟩)
      else throw "reference IR: word exceeds its binary format"
  | .bool, word =>
      if word < 2 then pure (word != 0)
      else throw "reference IR: Boolean word must be zero or one"
  | .integer signed (some width), word => do
      (DType.integer signed (some width)).check
      if h : word >>> width = 0 then pure (BitVec.ofNatLT word (shiftRight_eq_zero_iff.1 h))
      else throw "reference IR: word exceeds its integer width"
  | dtype, _ => throw s!"reference IR: no word representation for {dtype}"

/-- The bound below which `read dtype` reads a word: `2 ^ bitWidth` at a binary format, 2 at the
Booleans and `2 ^ width` at a valid integer type of fixed width, and the error `read` gives every
word at any other element type. A check of many words of one element type computes it once. -/
def wordBound : DType → Except String Nat
  | .binary format => pure (2 ^ format.bitWidth)
  | .bool => pure 2
  | .integer signed (some width) => do
      (DType.integer signed (some width)).check
      pure (2 ^ width)
  | dtype => throw s!"reference IR: no word representation for {dtype}"

/-- `read` reads a word exactly below the bound of its element type (`wordBound`). -/
theorem read_isOk {dtype : DType} {word : Nat} :
    (read dtype word).isOk = true ↔ ∃ bound, wordBound dtype = .ok bound ∧ word < bound := by
  unfold read wordBound
  split
  · rename_i format
    by_cases h : word >>> format.bitWidth = 0
    · simp [h, shiftRight_eq_zero_iff.1 h, pure, Except.pure, Except.isOk, Except.toBool]
    · have : ¬ word < 2 ^ format.bitWidth := fun h' => h (shiftRight_eq_zero_iff.2 h')
      simp [h, this, throw, throwThe, MonadExceptOf.throw, Except.isOk, Except.toBool, pure,
        Except.pure]
  · by_cases h : word < 2 <;>
      simp [h, throw, throwThe, MonadExceptOf.throw, Except.isOk, Except.toBool, pure, Except.pure]
  · rename_i signed width
    cases hc : (DType.integer signed (some width)).check with
    | error e => simp [hc, bind, Except.bind, Except.isOk, Except.toBool]
    | ok u =>
        by_cases h : word >>> width = 0
        · simp [hc, bind, Except.bind, h, shiftRight_eq_zero_iff.1 h, pure, Except.pure,
            Except.isOk, Except.toBool]
        · have : ¬ word < 2 ^ width := fun h' => h (shiftRight_eq_zero_iff.2 h')
          simp [hc, bind, Except.bind, h, this, throw, throwThe, MonadExceptOf.throw, Except.isOk,
            Except.toBool, pure, Except.pure]
  · simp [throw, throwThe, MonadExceptOf.throw, Except.isOk, Except.toBool]

/-- Encode one element as its unsigned word: the bits of a binary value, zero or one for a
Boolean, and the bit pattern of an integer. -/
def write : (dtype : DType) → Carrier dtype → Except String Nat
  | .binary _, value => .ok (ExecFloat.Binary.toNatBits value)
  | .bool, value => .ok (if value then 1 else 0)
  | .integer signed (some width), value => do
      (DType.integer signed (some width)).check
      pure value.toNat
  | dtype, _ => .error s!"reference IR: no word representation for {dtype}"

/-- Round an exact integer once to a binary format, reporting inexactness and overflow. -/
def integerToBinary (target : FloatFormat) (rounding : Model.IEEERoundingMode) (value : Int) :
    Binary.Scalar target × ExecFloat.ConversionStatus :=
  let rounded := Model.ofRat target (value : Rat) (mode := rounding)
  let status := Model.dyadicRoundingStatus target rounding
    (FloatLib.Numerics.Dyadic.ofScaledInt value 0) rounded
  (ExecFloat.Binary.ofModel rounded,
    { inexact := status.inexact
      overflow := status.overflow
      underflow := status.underflow
      invalid := status.invalid })

/-- The element of the integer type of `width` bits whose value is `n`, or `none` when `n` does not
fit. Nothing is reduced modulo `2 ^ width`: the element's value is `n` (`toInteger_ofInteger`). -/
def ofInteger (signed : Bool) (width : Nat) (n : Int) : Option (BitVec width) :=
  if Word.isRepresentable signed width n then some (BitVec.ofInt width n) else none

/-- `ofInteger` fails exactly where `n` does not fit. -/
theorem ofInteger_eq_none_iff {signed : Bool} {width : Nat} {n : Int} :
    ofInteger signed width n = none ↔ Word.isRepresentable signed width n = false := by
  unfold ofInteger
  split <;> simp_all

/-- The element `ofInteger` returns has the value `n`, at every width. -/
theorem toInteger_ofInteger {signed : Bool} {width : Nat} {n : Int} {value : BitVec width}
    (h : ofInteger signed width n = some value) : Word.toInteger signed value = n := by
  unfold ofInteger at h
  split at h
  · cases h
    exact Word.toInteger_ofInt_of_isRepresentable ‹_›
  · cases h

/-- Every element is the element of its value, at every width. -/
theorem ofInteger_toInteger {signed : Bool} {width : Nat} (value : BitVec width) :
    ofInteger signed width (Word.toInteger signed value) = some value := by
  simp [ofInteger, Word.isRepresentable_toInteger]

/-- A binary value as an element of an integer type: its exact value rounded to an integer in the
direction `rounding` (`Model.roundDyadicToInt`), with the inexact flag where the value is no
integer. It is an error at a NaN, an infinity or an integer the type cannot hold. -/
def binaryToInteger {format : FloatFormat} (signed : Bool) (width : Nat)
    (rounding : Model.IEEERoundingMode) (value : Binary.Scalar format) :
    Except String (BitVec width × ExecFloat.ConversionStatus) :=
  match Model.toDyadic? (ExecFloat.Binary.toModel value) with
  | none => .error "reference IR: a NaN or an infinity has no integer value"
  | some d =>
      let n := Model.roundDyadicToInt rounding d
      match ofInteger signed width n with
      | some word => .ok (word, { inexact := !Model.dyadicIsIntegral d })
      | none => .error s!"reference IR: the integer {n} does not fit the target type"

/-- Conversion between element types of the reference runtime, with its status flags. Binary
formats convert by FloatLib's directed binary conversion, integers and Booleans to binary formats
by rounding their exact value once, binary values to integers in the cast's direction
(`binaryToInteger`), integer types among themselves modulo `2 ^ width` (the `wrapped` flag),
Booleans to integers as zero and one, and integers and binary values to Booleans as `x != 0`.

Any other conversion needs identical source and target types. A binary conversion goes through
FloatLib even when the formats are equal, because exceptional-value handling and flags are part of
the conversion semantics.
-/
def cast (source target : DType) (rounding : Model.IEEERoundingMode)
    (value : Carrier source) : Except String (Carrier target × ExecFloat.ConversionStatus) :=
  match source, target with
  | .binary src, .binary dst => pure (Binary.cast src dst rounding value)
  | .integer signed (some width), .binary dst => do
      (DType.integer signed (some width)).check
      pure (integerToBinary dst rounding (if signed then value.toInt else value.toNat))
  | .bool, .binary dst => pure (integerToBinary dst rounding (if value then 1 else 0))
  | .binary _, .integer signed (some width) => do
      (DType.integer signed (some width)).check
      binaryToInteger signed width rounding value
  | .bool, .integer signed (some width) => do
      (DType.integer signed (some width)).check
      match ofInteger signed width (if value then 1 else 0) with
      | some word => pure (word, {})
      | none => throw "reference IR: one does not fit the target type"
  | .integer signed (some width), .integer signed' (some width') => do
      (DType.integer signed (some width)).check
      (DType.integer signed' (some width')).check
      let n := Word.toInteger signed value
      pure (BitVec.ofInt width' n, { wrapped := !Word.isRepresentable signed' width' n })
  | .integer signed (some width), .bool => do
      (DType.integer signed (some width)).check
      pure (value != 0, {})
  | .binary _, .bool => pure (Model.toRat? (ExecFloat.Binary.toModel value) != some 0, {})
  | source, target =>
      if isSupported source && isSupported target then
        if h : source = target then by
          cases h
          exact .ok (value, {})
        else .error s!"reference IR: conversion {source} → {target} is not implemented"
      else .error s!"reference IR: no representation for {source} or {target}"

/-- Encoding the element decoded from a word gives back that word. -/
theorem read_write (dtype : DType) (word : Nat) (value : Carrier dtype)
    (h : read dtype word = .ok value) : write dtype value = .ok word := by
  cases dtype with
  | binary format =>
      simp only [read] at h
      split at h
      · cases h
        simp only [write, ExecFloat.Binary.toNatBits, ExecFloat.Binary.toModel_ofModel,
          Model.toNatBits, BitVec.toNat_ofNatLT]
      · cases h
  | bool =>
      simp only [read] at h
      split at h
      · have hw : word = 0 ∨ word = 1 := by omega
        rcases hw with rfl | rfl <;> simp_all [write, Pure.pure, Except.pure]
      · cases h
  | integer signed width =>
      cases width with
      | none => cases value
      | some width =>
          simp only [read, Bind.bind, Except.bind] at h
          cases hc : DType.check (.integer signed (some width)) with
          | error error => simp [hc] at h
          | ok checked =>
              cases checked
              simp only [hc] at h
              split at h
              · cases h
                simp only [write, hc, Bind.bind, Except.bind, Pure.pure, Except.pure,
                  BitVec.toNat_ofNatLT]
              · cases h
  | context | rational | real | decimal _ | posit _ | complex _ | named _ _ => cases value

/-- A successful conversion of a binary value to an integer type returns the element whose value
is the binary value's exact dyadic value rounded to an integer in the cast's direction
(`Model.roundDyadicToInt`). -/
theorem toInteger_cast_binary {format : FloatFormat} {signed : Bool} {width : Nat}
    {rounding : Model.IEEERoundingMode} {value : Binary.Scalar format} {word : BitVec width}
    {flags : ExecFloat.ConversionStatus}
    (h : cast (.binary format) (.integer signed (some width)) rounding value = .ok (word, flags)) :
    ∃ d, Model.toDyadic? (ExecFloat.Binary.toModel value) = some d ∧
      Word.toInteger signed word = Model.roundDyadicToInt rounding d := by
  have hcast : cast (.binary format) (.integer signed (some width)) rounding value =
      ((DType.integer signed (some width)).check >>= fun _ =>
        binaryToInteger signed width rounding value) := rfl
  rw [hcast] at h
  simp only [Bind.bind, Except.bind] at h
  cases hc : DType.check (.integer signed (some width)) with
  | error e => simp [hc] at h
  | ok u =>
      simp only [hc, binaryToInteger] at h
      cases hq : Model.toDyadic? (ExecFloat.Binary.toModel value) with
      | none => simp [hq] at h
      | some d =>
          simp only [hq] at h
          cases ho : ofInteger signed width (Model.roundDyadicToInt rounding d) with
          | none => simp [ho] at h
          | some w =>
              simp only [ho, Except.ok.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, -⟩ := h
              exact ⟨d, rfl, toInteger_ofInteger ho⟩

/-- The binary part of reference conversion satisfies the same FloatLib specification. -/
theorem cast_binary_value (source target : FloatFormat) (rounding : Model.IEEERoundingMode)
    (value : Binary.Scalar source) (converted : Binary.Scalar target)
    (flags : ExecFloat.ConversionStatus)
    (h : cast (.binary source) (.binary target) rounding value = .ok (converted, flags)) :
    ExecFloat.Binary.toModel converted =
      Model.cast source target (ExecFloat.Binary.toModel value) (mode := rounding) := by
  have hcast : cast (.binary source) (.binary target) rounding value =
      pure (Binary.cast source target rounding value) := rfl
  rw [hcast] at h
  have hpair : Binary.cast source target rounding value = (converted, flags) := Except.ok.inj h
  have hv := Binary.cast_value source target rounding value
  rw [hpair] at hv
  exact hv

/-- The storage of each element type: the configured formats' storage, arrays elsewhere. -/
@[instance_reducible]
def storage : (d : DType) → Storage (Carrier d)
  | .binary format => inferInstanceAs (Storage (Binary.Scalar format))
  | other => instArrayStorage (Carrier other)

/-- The arithmetic of the configured binary formats, and `none` at every other element type. -/
def arithmetic : (d : DType) → Option (Context (Carrier d))
  | .binary format => some (inferInstanceAs (Context (Binary.Scalar format)))
  | _ => none

/-- `arithmetic` with the addition, subtraction, multiplication and division that instance search
finds at FloatLib's `Binary32` and `Binary64`, its fixed-format kernels, at those two formats, and
the configured arithmetic at every other format. -/
def arithmeticFast : (d : DType) → Option (Context (Carrier d))
  | .binary format =>
      if h : format = .binary32 then
        some (h ▸ configuredBinaryContextWith (· + · : Binary32 → _) (· - ·) (· * ·) (· / ·))
      else if h : format = .binary64 then
        some (h ▸ configuredBinaryContextWith (· + · : Binary64 → _) (· - ·) (· * ·) (· / ·))
      else some (inferInstanceAs (Context (Binary.Scalar format)))
  | _ => none

/-- Compiled code takes the reference arithmetic by `arithmeticFast`: FloatLib's fixed-format
kernels decode to its model operations, as the configured ones do (`toModel_add` and its
siblings), so the two dictionaries are equal. -/
@[csimp] theorem arithmetic_eq_arithmeticFast : @arithmetic = @arithmeticFast := by
  funext d
  cases d with
  | binary format =>
      dsimp only [arithmeticFast]
      split
      · next h =>
        subst h
        exact congrArg some (configuredBinaryContextWith_eq
          (fun x y => ExecFloat.Binary.toModel_add x y .nearest)
          (fun x y => ExecFloat.Binary.toModel_sub x y .nearest)
          (fun x y => ExecFloat.Binary.toModel_mul x y .nearest)
          (fun x y => ExecFloat.Binary.toModel_div x y .nearest)).symm
      · split
        · next h =>
          subst h
          exact congrArg some (configuredBinaryContextWith_eq
            (fun x y => ExecFloat.Binary.toModel_add x y .nearest)
            (fun x y => ExecFloat.Binary.toModel_sub x y .nearest)
            (fun x y => ExecFloat.Binary.toModel_mul x y .nearest)
            (fun x y => ExecFloat.Binary.toModel_div x y .nearest)).symm
        · rfl
  | _ => rfl

/-- The optional capabilities of the configured binary formats, all absent at every other type. -/
@[instance_reducible]
def capabilities : (d : DType) → Op.Capabilities (Carrier d)
  | .binary format => inferInstanceAs (Op.Capabilities (Binary.Scalar format))
  | _ => ⟨none, none, none, none, none, none, none, none, none, none⟩

end Reference

end TorchLean.IR
