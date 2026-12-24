/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Scalar

/-!
# Rust's machine integers refine TorchLean's integer words

TorchLean computes on integers of `w` bits as words, `BitVec w` (`TorchLean.Word`), and its `+`,
`-` and `*` there are `BitVec`'s, which wrap. Aeneas translates Rust's arithmetic on machine
integers as checked operations, which fail where the result does not fit the type, and states
what each returns as a word (`UScalar.add_bv_spec`, `IScalar.mul_bv_spec` and the others of
`Aeneas.Std.Scalar.Ops`). Such a statement is a refinement of FloatLib's core: `refines_of_bv_spec`
proves, once for every operation and every type of `w`-bit words, that an operation which returns
the word `op' (bv x, bv y)` wherever a premise holds refines `op'` under that premise, at the level
"returns a value with that word". `UScalar.add_refines` is the instance for `+` at every unsigned
width. Every other operation with such a specification, signed or unsigned, is the same one line
with its own specification.

The premise is part of the claim: where an operation overflows, Rust panics in a debug build and
the translation fails, while the word operation wraps.
-/

@[expose] public section

namespace TorchLean.Rust

open Aeneas Aeneas.Std FloatLib.Numerics.Refine

/-- **A checked operation that returns a known word refines the word operation.** If `op (x, y)`
returns a value whose word is `op' (bv x, bv y)` wherever `pre (x, y)` holds, then `op` refines
`op'` under the premise that the words of the arguments are those of the spec's arguments and `pre`
holds, at the level "returns a value whose word is the spec's result". -/
theorem refines_of_bv_spec {σ : Type} {w : ℕ} (bv : σ → BitVec w) {pre : σ × σ → Prop}
    {op : σ × σ → Result σ} {op' : BitVec w × BitVec w → BitVec w}
    (h : ∀ x y, pre (x, y) → WP.spec (op (x, y)) fun z => bv z = op' (bv x, bv y)) :
    Refines
      (fun (xy : σ × σ) (ab : BitVec w × BitVec w) => bv xy.1 = ab.1 ∧ bv xy.2 = ab.2 ∧ pre xy)
      (fun (r : Result σ) (c : BitVec w) => ∃ z, r = .ok z ∧ bv z = c)
      (Spec.fn op) (Spec.fn op') := by
  refine Refines.fn_iff.mpr ?_
  rintro ⟨x, y⟩ ⟨a, b⟩ ⟨rfl, rfl, hpre⟩
  exact spec_iff.mp (h x y hpre)

/-- **Rust's checked addition refines TorchLean's word addition where it does not overflow**, at
every unsigned width (`UScalar.add_bv_spec`). -/
theorem UScalar.add_refines (ty : UScalarTy) :
    Refines (fun (xy : UScalar ty × UScalar ty) (ab : BitVec ty.numBits × BitVec ty.numBits) =>
        xy.1.bv = ab.1 ∧ xy.2.bv = ab.2 ∧ xy.1.val + xy.2.val ≤ UScalar.max ty)
      (fun (r : Result (UScalar ty)) (c : BitVec ty.numBits) => ∃ z, r = .ok z ∧ z.bv = c)
      (Spec.fn fun xy => xy.1 + xy.2) (Spec.fn fun ab => ab.1 + ab.2) :=
  refines_of_bv_spec UScalar.bv fun _ _ h => WP.spec_mono (UScalar.add_bv_spec h) fun _ hz => hz.2

end TorchLean.Rust
