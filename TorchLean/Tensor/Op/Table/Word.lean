/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the word operators and conversions

Each lemma here states one arm of `Op.rule?` for an operator on integer words (the bitwise
operators, the shifts, `populationCount`, `countLeadingZeros` and `mulhi`) or a conversion
(`bitcast`, `cast`, `encodeIndex`, `decodeIndex`). `Op.rule?_bitcast_eq_none` states where a
conversion has no rule.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
The `bitcast` lemmas with a scalar side take a premise on the width of the scalar's words and are
proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} for bitwiseAnd bitwiseOr
    bitwiseXor bitwiseLeftShift bitwiseNot populationCount countLeadingZeros mulhi

rule_lemmas [Op.Capabilities α] {signed : Bool} {width : Nat} {s : Shape} {arithmetic : Bool} for
    shiftRight

rule_lemmas
  /-- The rule of `Op.bitcast` between integer words: every word unchanged. -/
  | bitcast_integer [Op.Capabilities α] {s : Shape} {width : Nat} {source target : Bool} :
      Op.bitcast (s := s) width (.integer source) (.integer target)
  /-- The rule of `Op.cast` from Booleans. -/
  | cast_bool [Op.Capabilities α] {s : Shape} : Op.cast (s := s) .bool
  /-- The rule of `Op.cast` from indices. -/
  | cast_index [Op.Capabilities α] {s : Shape} (bound : Nat) : Op.cast (s := s) (.index bound)
  /-- The rule of `Op.encodeIndex`: the words of the components, after the check that each fits the
  integer type; its checked entry lists the components once. -/
  | encodeIndex [Op.Capabilities α] {s : Shape} {bounds : List Nat} {signed : Bool} {width : Nat} :
      Op.encodeIndex (s := s) bounds signed width
  /-- The rule of `Op.decodeIndex`: the tuples of the words, after the check that each component
  lies in `[0, bound)`; its checked entry decodes the words once. -/
  | decodeIndex [Op.Capabilities α] {s : Shape} {bounds : List Nat} {signed : Bool} {width : Nat}
      (h : (∀ b ∈ bounds, 0 < b) ∨ s.size = 0) : Op.decodeIndex (s := s) bounds signed width h

/-- The rule of `Op.bitcast` from the scalar to integer words, where the scalar's words have
`width` bits. -/
theorem rule?_bitcast_scalar_integer [Bits α] {s : Shape} {width : Nat} {signed : Bool}
    (h : Numeric.Word.width α = width) :
    (Op.bitcast (s := s) width .scalar (.integer signed)).rule? (α := α) = some
      { forward := fun xs => (Tensor.map (fun (x : α) => (Numeric.Word.toBits x).cast h) xs.1, ())
        backward := fun _ _ => ((), ())
        numerical := false } := by
  subst h; exact dite_eq_left rfl

/-- The rule of `Op.bitcast` from integer words to the scalar, where the scalar's words have
`width` bits. -/
theorem rule?_bitcast_integer_scalar [Bits α] {s : Shape} {width : Nat} {signed : Bool}
    (h : Numeric.Word.width α = width) :
    (Op.bitcast (s := s) width (.integer signed) .scalar).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.map (fun (b : BitVec width) => Numeric.Word.ofBits (α := α) (b.cast h.symm))
            xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ())
        numerical := false } := by
  subst h; exact dite_eq_left rfl

/-- The rule of `Op.bitcast` from the scalar to itself, where its bit representation has `width`
bits: every value unchanged. -/
theorem rule?_bitcast_scalar [Bits α] {s : Shape} {width : Nat}
    (h : Numeric.Word.width α = width) :
    (Op.bitcast (s := s) width .scalar .scalar).rule? (α := α) = some
      { forward := fun xs => (xs.1, ())
        backward := fun _ _ => ((), ())
        jvp? := some fun _ _ => (Tensor.full _ 0, ())
        numerical := false } :=
  ite_eq_left h

/-- `Op.bitcast` with a scalar side has no rule where the scalar's words do not have `width`
bits. -/
theorem rule?_bitcast_eq_none [Bits α] {s : Shape} {width : Nat}
    (h : Numeric.Word.width α ≠ width)
    {source target : Op.BitcastSide} (hside : source = .scalar ∨ target = .scalar) :
    (Op.bitcast (s := s) width source target).rule? (α := α) = none := by
  rcases hside with rfl | rfl
  · cases target
    · exact ite_eq_right h
    · exact dite_eq_right h
  · cases source
    · exact ite_eq_right h
    · exact dite_eq_right h

end Op

end TorchLean
