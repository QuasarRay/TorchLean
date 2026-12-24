/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Complex
public import TorchLean.Tensor.HalfPrecision
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import TorchLean.CUDA.Kernel.Scalar

/-!
# Scalar encodings for model checkpoints

`Checkpoint.Encoding` maps each scalar to one word of a fixed bit width and checks every word it
decodes, while the state container checks shapes, lengths and word widths. Native `Float` and
`Float32` values store the bits they export. Lean canonicalizes native NaNs, so their decoders
reject any NaN word that would not read back bit for bit. Configured binary formats preserve every
encoding, NaN payloads included. A Boolean is stored as `0` or `1`, and an integer of `width` bits
as its own word, under a tag that names its signedness. A complex value packs both coordinate words
into one word of twice the component width, and no value passes through a narrower native format.

A stored word is little-endian. `Encoding.push` and `Encoding.read` move one scalar to and from its
bytes, for a native value through one machine word and for a complex value through its two
components, and every instance proves that they write and read the word of `encode` and `decode`
(`Encoding.push_eq`, `Encoding.read_eq`).
-/

@[expose] public section

namespace TorchLean.Checkpoint

open FloatLib.Floats.Native (BFloat16 Half)

/--
Checkpoint encoding of a scalar type: a versioned format tag, a word width, an encoder into words of
that width, and a decoder that rejects malformed words. A stored word takes `(width + 7) / 8`
little-endian bytes. `push` and `read` move one scalar to and from its bytes. They default to the
encoder and decoder around `Bytes.pushWordLE` and `Bytes.wordFromLE`, and an instance that computes
them otherwise proves its version equal.
-/
class Encoding (α : Type) where
  /-- Identifies the scalar format and schema. Different interpretations need different tags. -/
  format : String
  /-- Number of bits in one stored word. -/
  width : Nat
  /-- Encode one scalar as a word below `2 ^ width`, without changing its precision. -/
  encode : α → Nat
  /-- Decode one word, rejecting out-of-range or noncanonical payloads. -/
  decode : Nat → Except String α
  /-- An encoded word fits the width. -/
  encode_lt : ∀ x, encode x < 2 ^ width
  /-- Append the bytes of the word of `x` to `out`. -/
  push (out : ByteArray) (x : α) : ByteArray :=
    Bytes.pushWordLE out ((width + 7) / 8) (encode x)
  /-- `push` appends the encoded word with `Bytes.pushWordLE`. -/
  push_eq : ∀ out x, push out x = Bytes.pushWordLE out ((width + 7) / 8) (encode x) := by
    intros; rfl
  /-- Decode the word whose bytes begin at byte `offset`. -/
  read (bytes : ByteArray) (offset : Nat) : Except String α :=
    decode (Bytes.wordFromLE bytes offset ((width + 7) / 8))
  /-- `read` decodes the word `Bytes.wordFromLE` reads. -/
  read_eq : ∀ bytes offset, read bytes offset =
    decode (Bytes.wordFromLE bytes offset ((width + 7) / 8)) := by intros; rfl

namespace Encoding

/--
Accept `bits` as a `width`-bit storage word when `bits < 2 ^ width` and fail otherwise, so that no
out-of-range word wraps modulo the width.
-/
def checkedWord (width bits : Nat) : Except String Nat :=
  if bits < 2 ^ width then pure bits
  else throw s!"Checkpoint: scalar bits out of range for {width}-bit storage"

/-- `checkedWord` by the shift of the word by the width (`Numeric.shiftRight_eq_zero_iff`), which
forms no power of two. -/
def checkedWordFast (width bits : Nat) : Except String Nat :=
  if bits >>> width = 0 then pure bits
  else throw s!"Checkpoint: scalar bits out of range for {width}-bit storage"

/-- Compiled code checks a word by its shift. -/
@[csimp] theorem checkedWord_eq_checkedWordFast : @checkedWord = @checkedWordFast := by
  funext width bits
  simp only [checkedWord, checkedWordFast, Numeric.shiftRight_eq_zero_iff]

/-- The tag of a scalar representation. A configured binary format's tag names its exponent width,
fraction width, bias and exceptional-value encoding but not its storage plan, so two equal-width
formats with different interpretations cannot be confused on loading. -/
def tag : Kernel.ScalarFormat → String
  | .native .binary64 => "torchlean_state_bits_v1"
  | .native .binary32 => "torchlean_state_float32_bits_v1"
  | .binary format =>
    let encoding := match format.encoding with
      | .ieee => "ieee"
      | .finiteMaxNaN => "finite-max-nan"
      | .finiteUnsignedZero => "finite-unsigned-zero"
      | .finite => "finite"
    s!"torchlean_state_binary_{format.expWidth}_{format.fracWidth}_" ++
      s!"{format.exponentBias}_{encoding}_v1"

/-- The name of a scalar representation in decoding errors. -/
def valueName : Kernel.ScalarFormat → String
  | .native .binary64 => "native Float"
  | .native .binary32 => "native Float32"
  | .binary _ => "configured binary"

/-- Decode the interchange word of a value of the type that errors call `name`. A stored word must
be the word of its value, so a native NaN word that Lean would change is rejected. -/
def decodeScalar {α : Type} [scalar : Numeric.Word α] (name : String) (word : Nat) :
    Except String α := do
  let value := scalar.ofNatBits (← checkedWord scalar.width word)
  if (scalar.toBits value).toNat == word then pure value
  else throw s!"Checkpoint: noncanonical {name} NaN encoding"

/-- A word that is the word of its value decodes to that value. -/
theorem decodeScalar_eq_ok {α : Type} [Numeric.Word α] {name : String} {word : Nat} {value : α}
    (hvalue : Numeric.Word.ofNatBits word = value)
    (hword : (Numeric.Word.toBits value).toNat = word) :
    decodeScalar name word = .ok value := by
  have hlt : word < 2 ^ Numeric.Word.width α := hword ▸ (Numeric.Word.toBits value).isLt
  simp [decodeScalar, checkedWord, hlt, hvalue, hword, bind, Except.bind, pure, Except.pure]

/-- The encoding of a scalar as its interchange word (`decodeScalar`), with format tag `tag` and
name `name` in errors. Its bytes are written and read by the byte forms of `Numeric.Word`, and only
a word that `Word.readLE?` refuses is decoded as a number, for its error. -/
@[inline, instance_reducible] def ofWord {α : Type} [scalar : Numeric.Word α]
    (tag name : String) : Encoding α where
  format := tag
  width := scalar.width
  encode value := (scalar.toBits value).toNat
  decode := decodeScalar name
  encode_lt value := (scalar.toBits value).isLt
  push := scalar.pushLE
  push_eq := scalar.pushLE_eq
  read bytes offset :=
    match scalar.readLE? bytes offset with
    | some value => .ok value
    | none => decodeScalar name (Bytes.wordFromLE bytes offset ((scalar.width + 7) / 8))
  read_eq bytes offset := by
    split
    · next value h =>
      rw [scalar.readLE?_eq] at h
      dsimp only at h
      split at h
      · next hword =>
        cases h
        exact (decodeScalar_eq_ok rfl hword).symm
      · cases h
    · rfl

/-- A scalar of custom computations is stored as its word. -/
instance {α : Type} [scalar : Kernel.Scalar α] : Encoding α :=
  ofWord (tag scalar.precision) (valueName scalar.precision)

/-- The checkpoint word of a scalar of custom computations decodes to that scalar, NaN payloads
included. -/
theorem decode_encode_scalar {β : Type} [Kernel.Scalar β] (x : β) :
    (Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) :
      Except String β) = .ok x :=
  decodeScalar_eq_ok (by simp [Numeric.Word.ofNatBits_eq, Encoding.encode,
    Numeric.Word.ofBits_toBits]) rfl

/-- Exact binary16 words; the canonical NaN word is `0x7E00`. -/
instance : Encoding Half := ofWord "torchlean_state_float16_bits_v1" "native binary16"

/-- Exact bfloat16 words; the canonical NaN word is `0x7FC0`. -/
instance : Encoding BFloat16 := ofWord "torchlean_state_bfloat16_bits_v1" "native bfloat16"

/-- The words of `width`-bit integers, `int8` to `int64` when `signed` and `uint8` to `uint64`
otherwise. An integer is stored as its `BitVec width`, which is its own word, the two's complement
word when it is signed, so the signedness is in the format tag alone. Every word below
`2 ^ width` decodes. -/
@[instance_reducible] def integer (signed : Bool) (width : Nat) : Encoding (BitVec width) where
  format := s!"torchlean_state_{if signed then "int" else "uint"}{width}_v1"
  width := width
  encode value := value.toNat
  decode word := do pure (Numeric.wordOfNat width (← checkedWord width word))
  encode_lt value := value.isLt

/-- The word of an integer decodes to that integer. -/
theorem decode_encode_integer (signed : Bool) {width : Nat} (x : BitVec width) :
    @decode _ (integer signed width) (@encode _ (integer signed width) x) = .ok x := by
  simp [decode, encode, checkedWord, Numeric.wordOfNat_eq, x.isLt, bind, Except.bind, pure,
    Except.pure]

/-- Booleans as the words `0` and `1`, the byte values of PyTorch's `bool` tensors. -/
instance : Encoding Bool where
  format := "torchlean_state_bool_v1"
  width := 1
  encode value := value.toNat
  decode word := do pure ((← checkedWord 1 word) == 1)
  encode_lt value := value.toNat_lt

/-- The word of a Boolean decodes to that Boolean. -/
theorem decode_encode_bool (x : Bool) :
    (decode (encode x) : Except String Bool) = .ok x := by
  cases x <;> rfl

/-- The word of a complex scalar: its real word in the low half and its imaginary word in the high
half, each in the component encoding. The shift is the product with `2 ^ width`. -/
def encodeComplex {α : Type} [Encoding α] (value : ComplexScalar α) : Nat :=
  encode value.re + encode value.im <<< width α

/-- Decode the two halves of the word of a complex scalar, the shift dividing by `2 ^ width`. -/
def decodeComplex {α : Type} [Encoding α] (word : Nat) : Except String (ComplexScalar α) := do
  pure ⟨← decode (word % 1 <<< width α), ← decode (word >>> width α)⟩

/--
A complex scalar stores its real word in the low half and its imaginary word in the high half,
each in the component encoding (`encodeComplex`). Where the component's word is whole bytes, the
bytes of the two components follow one another, and each is written and read by its own encoding.
-/
instance {α : Type} [Encoding α] : Encoding (ComplexScalar α) where
  format := s!"torchlean_state_complex_v1({Encoding.format (α := α)})"
  width := 2 * width α
  encode := encodeComplex
  decode := decodeComplex
  encode_lt value := by
    have hre := encode_lt value.re
    have him := Nat.mul_le_mul_right (2 ^ width α) (Nat.succ_le_of_lt (encode_lt value.im))
    rw [encodeComplex, Nat.shiftLeft_eq, Nat.two_mul, Nat.pow_add]
    rw [Nat.succ_mul] at him
    omega
  push out value :=
    if width α % 8 = 0 then push (push out value.re) value.im
    else Bytes.pushWordLE out ((2 * width α + 7) / 8) (encodeComplex value)
  push_eq out value := by
    split
    · next h =>
      obtain ⟨hbytes, hpow⟩ := wholeBytes h
      have hre := encode_lt value.re
      rw [← hpow] at hre
      rw [push_eq, push_eq, hbytes, Bytes.pushWordLE_add, encodeComplex, Nat.shiftLeft_eq, ← hpow,
        Nat.add_mul_div_right _ _ (Nat.pow_pos (by decide)), Nat.div_eq_of_lt hre, Nat.zero_add,
        Bytes.pushWordLE_congr out (b := encode value.re) (Nat.add_mul_mod_self_right ..)]
    · rfl
  read bytes offset :=
    if width α % 8 = 0 then do
      pure ⟨← read bytes offset, ← read bytes (offset + (width α + 7) / 8)⟩
    else decodeComplex (Bytes.wordFromLE bytes offset ((2 * width α + 7) / 8))
  read_eq bytes offset := by
    split
    · next h =>
      obtain ⟨hbytes, hpow⟩ := wholeBytes h
      have hlt := Bytes.wordFromLE_lt bytes offset ((width α + 7) / 8)
      rw [read_eq, read_eq, hbytes, Bytes.wordFromLE_add, decodeComplex, Nat.one_shiftLeft,
        Nat.shiftRight_eq_div_pow, ← hpow, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt,
        Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide)), Nat.div_eq_of_lt hlt, Nat.zero_add]
    · rfl
where
  /-- A component of whole bytes takes half the bytes of the pair, which hold `width` bits. -/
  wholeBytes (h : width α % 8 = 0) :
      (2 * width α + 7) / 8 = (width α + 7) / 8 + (width α + 7) / 8 ∧
        256 ^ ((width α + 7) / 8) = 2 ^ width α :=
    ⟨by omega, by
      rw [show (256 : Nat) = 2 ^ 8 from rfl, ← Nat.pow_mul]
      congr 1
      omega⟩

end Encoding
end TorchLean.Checkpoint
