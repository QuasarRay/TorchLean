/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Tape
public import TorchLean.NN.TensorTransfer
public import TorchLean.Tensor.SomeTensor

/-!
# CUDA Tensor Storage Bridge

Adapt the public `TensorTransfer` capability to the dtype-carrying row-major buffers owned by the
eager CUDA tape. Both directions follow `TensorTransfer.bufferPlan`: a scalar with a binary
configured encoding travels as its packed words, and every other scalar travels as `Float` values
converted to its native dtype or to a native dtype the upload requests. A frozen input of a CUDA
entry is a host `Float` tensor, read with `TensorTransfer.readFloatTensor`.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean

namespace TensorTransfer

/-- Upload a tensor with its shape into the buffer `bufferPlan α dtype?` selects, packed
configured words or `Float` values in a native dtype. `dtype?` requests another native dtype, such
as the compute dtype of a mixed-precision session, and each value then rounds once to it. A request
the scalar cannot honor fails before any data moves. With `constant := true` the native values go
through the device cache of constants (`Buffer.ofConstantIO`), so a constant that a program makes
again and again is uploaded once while its entry stays cached; the buffer's values are the same
either way in the default floating-point environment. Any other upload of a scalar stored as packed
binary32 values (`binary32Array?`) copies those values directly (`Buffer.ofBinary32ArrayIO`),
without an intermediate `FloatArray`. With `resident := true` that upload, and the upload of the
flat values of `toFloatArray?`, look the host array up in the device cache by identity: the same
tensor uploaded again is found with nothing staged or uploaded (`Buffer.ofFloatArrayIO`). That pays
off for a scalar whose upload reads its own storage, a `Float32Array` or a `Float` tensor's
`FloatArray`; the flat array of another scalar is new at every call, so it is never found again. The
values both host paths hand to the device are those of `toFloatTensor`
(`TensorTransfer.foldl_push_eq_buffer_map` and the `flatten*_eq` theorems for `toFloatArray?`,
`TensorTransfer.map_toFloat_binary32Array` for the packed binary32 values); that the device stores
the same words for them, resident or not, is the trusted part (`docs/TRUST_BOUNDARIES.md`). -/
def toSomeBuffer {α : Type} [Storage α] [Context α] [TensorTransfer α] {s : Shape}
    (tensor : Tensor α s) (dtype? : Option LibTorch.DType := none) (constant : Bool := false)
    (resident : Bool := false) : IO LibTorch.SomeBuffer := do
  let buffer ← match ← IO.ofExcept (bufferPlan α dtype?) with
    | .encoded scalar format =>
        LibTorch.Buffer.ofEncodedIO (scalar.pack tensor) format scalar.precision.bytes.toUInt64
    | .native dtype =>
        match TensorTransfer.binary32Array? (α := α), constant with
        | some packed, false => LibTorch.Buffer.ofBinary32ArrayIO (packed tensor) dtype resident
        | _, _ =>
          -- The flat values, and whether a lookup by identity may find them again.
          let (values, flat) ← match TensorTransfer.toFloatArray? (α := α) with
            | some flatten => pure (flatten tensor, true)
            | none => pure ((← TensorTransfer.toFloatTensor tensor).to FloatArray, false)
          if constant then LibTorch.Buffer.ofConstantIO values dtype
          else LibTorch.Buffer.ofFloatArrayIO values dtype (resident && flat)
  pure { shape := s, buffer := buffer }

/-- The device bytes of one entry of the buffer `toSomeBuffer` makes for a tensor of `α` at the
requested dtype `dtype?`: those of its native dtype, or of its configured words. -/
def entryBytes (α : Type) [Storage α] [Context α] [TensorTransfer α]
    (dtype? : Option LibTorch.DType := none) :
    Except String ℕ := do
  match ← bufferPlan α dtype? with
  | .native dtype => pure dtype.bytes
  | .encoded scalar _ => pure scalar.precision.bytes

/-- Upload binary64 values as a tensor of `α`: the buffer of `toSomeBuffer` of their conversion
(`ofFloatTensor`). For a scalar with `deferredInitial` and no dtype requested other than its own,
the values go to the device as they are (`Buffer.ofFloatArrayIO`), each rounded once to the
scalar's dtype, which `deferredInitial` states gives the same words in the default floating-point
environment (the upload rounds under `HostFloatMode`, the conversion in the caller's environment),
so no host tensor of `α` is made; with `resident := true` that upload looks `values`' own
`FloatArray` up in the device cache by identity, as `toSomeBuffer` does. Any other request, such as
a mixed-precision compute dtype, converts first, into a tensor that is new at every call. -/
def toSomeBufferOfBinary64 {α : Type} [Storage α] [Context α] [TensorTransfer α] {s : Shape}
    (values : Tensor Float s) (dtype? : Option LibTorch.DType := none)
    (resident : Bool := false) : IO LibTorch.SomeBuffer := do
  match TensorTransfer.deferredInitial (α := α), ← IO.ofExcept (bufferPlan α dtype?) with
  | true, .native dtype =>
      if TensorTransfer.dtype? (α := α) == some dtype then
        return { shape := s
                 buffer := ← LibTorch.Buffer.ofFloatArrayIO values.buffer dtype resident }
      toSomeBuffer (← TensorTransfer.ofFloatTensor (α := α) values) dtype?
  | _, _ => toSomeBuffer (← TensorTransfer.ofFloatTensor (α := α) values) dtype?

/-- Download a buffer as a tensor of shape `s`, checking its format or dtype and its length. A
native buffer may hold a narrower dtype that embeds in the scalar's, as a mixed-precision tape
does; its values then convert exactly. -/
def ofBuffer {α : Type} [Storage α] [Context α] [TensorTransfer α] {s : Shape}
    (buffer : LibTorch.Buffer) : IO (Tensor α s) := do
  match ← IO.ofExcept (bufferPlan α) with
  | .encoded scalar format =>
      unless LibTorch.Buffer.format? buffer == some format do
        throw <| IO.userError "torch: buffer format does not match the requested scalar"
      IO.ofExcept <| scalar.unpack s (← LibTorch.Buffer.toEncodedIO buffer)
  | .native dtype =>
      unless (LibTorch.Buffer.dtype buffer).isExactlyRepresentableIn dtype do
        throw <| IO.userError "torch: native buffer dtype does not match the requested scalar"
      let values := LibTorch.Buffer.toFloatArray buffer
      match (Tensor.from values).reshape? s with
      | some tensor =>
          TensorTransfer.ofFloatTensor tensor
      | none =>
          throw <| IO.userError <|
            s!"torch: cuda: bad buffer length (expected {Shape.size s}, " ++
              s!"got {values.size})"

/-- Download a shape-erased buffer through the scalar type's runtime transfer representation. -/
def ofSomeBuffer {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (stored : LibTorch.SomeBuffer) : IO (SomeTensor α) := do
  pure <| SomeTensor.ofTensor (← ofBuffer (α := α) (s := stored.shape) stored.buffer)

/-- Download a CUDA tape value at port `p`, checking its shape: a scalar port's tensor
(`ofBuffer`), and at a Boolean port the buffer of `1` and `0` the comparisons and predicates write,
read as Booleans (every nonzero entry `true`). A value node at a Boolean port and a Boolean node at
a scalar port are errors (`SomeBuffer.contents`), as on the CPU tape. An index port reads an index
node (`SomeBuffer.readIndices`). Integer data has no device form on the CUDA tape (its buffers hold
the floating-point formats only), so an integer port is an error. -/
def ofPortBuffer {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    (p : Port) → LibTorch.SomeBuffer → IO (p.Carrier α)
  | ⟨.value, s⟩, stored | ⟨.frozen, s⟩, stored | ⟨.detached, s⟩, stored => do
      atShape s stored
      unless stored.contents = .value do
        throw <| IO.userError "torch: cuda: a Boolean or index node where a value is expected"
      ofBuffer (α := α) (s := s) stored.buffer
  | ⟨.bool, s⟩, stored => do
      atShape s stored
      unless stored.contents = .bool do
        throw <| IO.userError "torch: cuda: a node of other data where Boolean data is expected"
      let values ← LibTorch.Buffer.toFloatArrayIO stored.buffer
      match (Tensor.from values).reshape? s with
      | some tensor => pure (Tensor.map (· != 0.0) tensor)
      | none => throw <| IO.userError <|
          s!"torch: cuda: bad mask length (expected {Shape.size s}, got {values.size})"
  | ⟨.index bounds, s⟩, stored => do
      IO.ofExcept (← (stored.readIndices bounds s).run)
  | ⟨.integer _ _, _⟩, _ =>
      throw <| IO.userError "torch: cuda: integer data has no device form"
where
  /-- The value's shape is `s`. -/
  atShape (s : Shape) (stored : LibTorch.SomeBuffer) : IO Unit :=
    unless stored.shape = s do
      throw <| IO.userError <|
        s!"torch: cuda: a value of shape {stored.shape} where {s} is expected"

end TensorTransfer
end TorchLean
