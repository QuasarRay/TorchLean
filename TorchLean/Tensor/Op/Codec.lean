/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Schema

/-!
# The round trip of the wire codec

`Op.decode_encode` shows that `Op.decode` inverts `Op.encode` at every erased operator. Both are
generated from the declaration of `Op` (`TorchLean.Tensor.Op.Schema`), and the proof is the same at
every constructor (`wire_unfold`, then one `simp`): the decoder's reading of the encoder's fields,
then the codecs' laws, `Op.Wire.Codec.read_write` for each written binder and
`Op.Wire.readOptional_writeOptional` for each optional one, and `Op.Wire.prop?_of` at the
operator's own proofs. No constructor has a lemma of its own, so a constructor added to `Op`, or a
binder added to one, needs no change here.

Equality of erased operators is decided through the round trip, by comparing wire records
(`Op.instDecidableEqErased`).
-/

@[expose] public section

namespace TorchLean

/-- Decoding inverts encoding, for every operator. -/
theorem Op.decode_encode (op : Σ ins outs, Op ins outs) : Op.decode (Op.encode op) = some op := by
  obtain ⟨ins, outs, op⟩ := op
  cases op <;> wire_unfold <;>
    simp (disch := assumption) only [Op.Wire.Codec.read_write, Op.Wire.readOptional_writeOptional,
      Op.Wire.prop?_of, Option.bind_some, List.isEmpty_nil, Bool.cond_true]

/-- Equality of erased operators, decided by their wire records. -/
instance Op.instDecidableEqErased : DecidableEq (Σ ins outs, Op ins outs) := fun a b =>
  if h : Op.encode a = Op.encode b then
    isTrue (Option.some.inj ((Op.decode_encode a).symm.trans (h ▸ Op.decode_encode b)))
  else isFalse fun e => h (e ▸ rfl)

end TorchLean
