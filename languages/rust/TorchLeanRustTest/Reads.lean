/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Library
public import TorchLeanRustTest.Smoke

/-!
# Tests of `rust_reads`

`rust_reads_all smoke` reads the translation of the fixture crate (`TorchLeanRustTest.Smoke`): its
structs and enums, then its functions. The checks below fix the readings it states for an
addition, a branch on a signed integer, a slice read behind a bounds test, a loop and an array, a
struct and an enum and a `match` on it, `Result` as data, casts, bit operations, the checked,
wrapping, saturating and overflowing operations and signed `/` and `%`, the last ones also at
values where Rust's results are known. One reading gives the Aeneas specification of its function,
and a recursive function, which the reader does not read yet, is rejected and gets no declaration.
They then check the refinements: a reading is one
(`Reading.rel_fn_iff`), a reading that is `some` on assumed inputs promises a run there
(`refines_of_isSome`), the fixture's `u32` addition refines TorchLean's 32-bit word addition
(`UScalar.add_refines`), and `i32` multiplication, which the fixture's dot product uses, refines
32-bit word multiplication (`refines_of_bv_spec`). The length lemmas of slices and vectors are the
general ones of `ListModel` at each, the relation generated for the exits of a loop body is the
componentwise one, and the last check fails to compile when Aeneas gives Rust's `Result` an effect
other than failure, which the reading reads as `none`.
-/

public section

open Aeneas Aeneas.Std TorchLean TorchLean.Reading TorchLean.Rust FloatLib.Numerics.Refine

rust_reads_all smoke

/-- `x + y` on `u32` reads as the sum, when it fits. -/
example : smoke.add_u32.spec =
    fun x' y' => if x' + y' ≤ UScalar.max .U32 then some (x' + y') else none :=
  rfl

/-- The absolute value of an `i64` reads as `-x` for a negative `x` when `-x` fits, and as `x`
otherwise. -/
example : smoke.abs_i64.spec = fun x' =>
    if x' < 0 then
      if IScalar.min .I64 ≤ -x' ∧ -x' ≤ IScalar.max .I64 then some (-x') else none
    else some x' :=
  rfl

/-- A slice read behind a bounds test reads as the list entry, and as `0` out of bounds. -/
example : smoke.get_or_zero.spec = fun (v' : List ℕ) (i' : ℕ) =>
    let i1' := v'.length
    if i' < i1' then v'[i']? else some 0 :=
  rfl

/-- A `while` loop reads as the loop of the reading of its body. -/
example : smoke.sum_loop.spec = fun (v' : List ℕ) (s' i' : ℕ) =>
    Rust.loop (fun x' => smoke.sum_loop.body.spec v' x'.1 x'.2) (s', i') :=
  rfl

/-- The first entry of an array of four `u16` reads as the checked read of a tensor of shape
`[4]`. -/
example : smoke.first.spec = fun (a' : Tensor ℕ [4]) => a'.get? [0] :=
  rfl

/-- Every reading comes with its theorem. -/
example : Rel smoke.sum smoke.sum.spec ∧ Rel smoke.push_twice smoke.push_twice.spec ∧
    Rel smoke.dot smoke.dot.spec :=
  ⟨smoke.sum.reads, smoke.push_twice.reads, smoke.dot.reads⟩

/-- A reading gives the Aeneas specification of the function: `add_u32` returns the sum when the
sum fits. -/
example (x y : U32) (h : x.val + y.val ≤ UScalar.max .U32) :
    WP.spec (smoke.add_u32 x y) fun z => z.val = x.val + y.val := by
  have reading := smoke.add_u32.reads (UScalar.rel_val x) (UScalar.rel_val y)
  rw [show smoke.add_u32.spec x.val y.val = some (x.val + y.val) from ite_eq_left h] at reading
  exact rel_some_iff_spec.mp reading

/-! ## Structs and enums -/

/-- A struct reads as the struct of the readings of its fields (`smoke.Point.spec`), its
constructor and its fields as theirs. -/
example : (smoke.make_point.spec = fun x' y' => some ⟨x', y'⟩) ∧
    (smoke.point_sum.spec = fun p' =>
      if p'.x + p'.y ≤ UScalar.max .U32 then some (p'.x + p'.y) else none) :=
  ⟨rfl, rfl⟩

/-- A generic struct whose fields read as their own types reads as itself at the readings. -/
example {T' : Type} : smoke.swap_pair.spec (T' := T') = fun p' => some ⟨p'.second, p'.first⟩ :=
  rfl

/-- A `match` on an enum reads as the `match` on its reading. -/
example : smoke.area.spec .Empty = some 0 ∧ smoke.area.spec (.Rect 3 4) = some 12 := by
  simp [smoke.area.spec, UScalar.max_def]

/-- Rust's `Result` as data reads in Aeneas's own type, with the reading of the error enum. -/
example : smoke.safe_div.spec 7 0 = some (.Err .ByZero) ∧ smoke.safe_div.spec 7 2 = some (.Ok 3) :=
  by simp [smoke.safe_div.spec]

/-! ## Casts, bit operations and the overflow modes -/

/-- `a as u8`, `a as i32`, `b as u64` and `b as i64` read as truncation, the signed value of the
word and sign extension: `300 as u8 = 44` and `-1i16 as u64 = 2 ^ 64 - 1`. -/
example : smoke.casts.spec 300 (-1) = some (44, 300, 2 ^ 64 - 1, -1) := by
  simp [smoke.casts.spec, UScalarTy.numBits, IScalarTy.numBits]

/-- The bit operations of `bits` read as those of `ℕ`, the complement as `max - x`. -/
example : smoke.bits.spec = fun x' y' s' =>
    if s' < UScalarTy.U32.numBits then
      some (((x' &&& y') ||| (x' ^^^ (UScalar.max .U32 - y'))) >>> s')
    else none :=
  rfl

/-- `checked_add` reads as `+`: `none` on overflow, as Rust's `None`. -/
example : smoke.checked.spec 200 100 = some none ∧ smoke.checked.spec 1 2 = some (some 3) := by
  simp [smoke.checked.spec, Aeneas.Std.U8.checked_add.spec, UScalar.max_def, UScalarTy.numBits]

/-- `wrapping_` operations wrap, `saturating_` ones stop at the bounds, and `overflowing_add`
returns the wrapped sum with the flag. -/
example : smoke.wrapping.spec 65535 2 = some 4 ∧ smoke.saturating.spec 200 0 = some (254, -200) ∧
    smoke.overflowing.spec (2 ^ 32 - 1) 1 = some (0, true) := by
  simp [smoke.wrapping.spec, smoke.saturating.spec, smoke.overflowing.spec,
    core.num.U16.wrapping_add.spec, UScalar.max_def, IScalar.min_def, IScalar.max_def,
    UScalarTy.numBits, IScalarTy.numBits]

/-- Signed `/` and `%` round toward zero, as Rust's: `-7 / 2 = -3` and `-7 % 2 = -1`, and
`min / -1` overflows. -/
example : smoke.div_rem.spec (-7) 2 = some (-3, -1) ∧
    smoke.div_rem.spec (IScalar.min .I64) (-1) = none := by
  simp [smoke.div_rem.spec, IScalar.min_def, IScalarTy.numBits]

/-- `x != y` reads as `bne` of the readings. -/
example : smoke.differ.spec = fun x' y' => some (x' != y') :=
  rfl

/-- Recursive functions are not read yet, so `rust_reads_all` skipped `smoke.factorial`, and
`rust_reads` fails on it and adds nothing. -/
example : True := trivial

/-- error: rust_reads: no reading for the constant `Lean.Order.fix` -/
#guard_msgs in
rust_reads smoke.factorial

/-! ## Refinements -/

/-- A reading is a refinement of the reading by the translated function, at the readings of the
arguments and the results. -/
example : Refines Rel Rel (Spec.fn smoke.midpoint) (Spec.fn smoke.midpoint.spec) :=
  Reading.rel_fn_iff.mp smoke.midpoint.reads

/-- The "returns `some`" theorem of `must_be_small`: its reading is `some` at every `x ≤ 100`. -/
theorem smoke.must_be_small_isSome (x : ℕ) (hx : x ≤ 100) :
    (smoke.must_be_small.spec x).isSome := by
  simp [smoke.must_be_small.spec, hx]

/-- With it, `must_be_small` returns its argument on every input of at most `100`: the reading and
the theorem make a refinement that promises a run. -/
example : Refines (fun x x' => Rel x x' ∧ x' ≤ 100) (fun r y' => Rel r (some y'))
    (Spec.fn smoke.must_be_small) (fun x' y' => smoke.must_be_small.spec x' = some y') :=
  refines_of_isSome smoke.must_be_small.reads smoke.must_be_small_isSome

/-- The fixture's addition refines TorchLean's 32-bit word addition where the sum fits. -/
theorem smoke.add_u32_refines :
    Refines (fun (xy : U32 × U32) (ab : BitVec 32 × BitVec 32) =>
        xy.1.bv = ab.1 ∧ xy.2.bv = ab.2 ∧ xy.1.val + xy.2.val ≤ UScalar.max .U32)
      (fun (r : Result U32) (c : BitVec 32) => ∃ z, r = .ok z ∧ z.bv = c)
      (Spec.fn fun xy => smoke.add_u32 xy.1 xy.2) (Spec.fn fun ab => ab.1 + ab.2) :=
  UScalar.add_refines .U32

/-- The general refinement serves every operation with a bit-vector specification: `i32`
multiplication refines 32-bit word multiplication where the product fits. -/
example : Refines (fun (xy : I32 × I32) (ab : BitVec 32 × BitVec 32) =>
      xy.1.bv = ab.1 ∧ xy.2.bv = ab.2 ∧
        IScalar.min .I32 ≤ xy.1.val * xy.2.val ∧ xy.1.val * xy.2.val ≤ IScalar.max .I32)
    (fun (r : Result I32) (c : BitVec 32) => ∃ z, r = .ok z ∧ z.bv = c)
    (Spec.fn fun xy => xy.1 * xy.2) (Spec.fn fun ab => ab.1 * ab.2) :=
  refines_of_bv_spec IScalar.bv fun _ _ h =>
    WP.spec_mono (IScalar.mul_bv_spec h.1 h.2) fun _ hz => hz.2

/-! ## The length lemmas of slices and vectors -/

/-- The reading of a slice and of a vector has the container's length and at most `Usize.max`
entries. -/
example {α α' : Type} [Reads α α'] {s : Slice α} {v : alloc.vec.Vec α} {l m : List α'}
    (hs : Rel s l) (hv : Rel v m) :
    l.length = s.val.length ∧ l.length ≤ Usize.max ∧ m.length = v.val.length ∧
      m.length ≤ Usize.max :=
  ⟨ListModel.length_eq_of_rel (toList := id) (fun _ _ => Iff.rfl) hs,
    ListModel.length_le_of_rel (toList := id) (fun _ _ => Iff.rfl) hs,
    ListModel.length_eq_of_rel (toList := id) (fun _ _ => Iff.rfl) hv,
    ListModel.length_le_of_rel (toList := id) (fun _ _ => Iff.rfl) hv⟩

/-! ## The exits of a loop body -/

/-- The relation `rust_reads ControlFlow` generates is the componentwise one written by hand
before: `cont` relates to `cont` and `done` to `done`, with related values. -/
example {α α' β β' : Type} [Reads α α'] [Reads β β'] (c : ControlFlow α β)
    (d : ControlFlow α' β') :
    Rel c d ↔ match c, d with
      | .cont x, .cont x' => Rel x x'
      | .done y, .done y' => Rel y y'
      | _, _ => False := by
  constructor
  · rintro (h | h) <;> exact h
  · cases c <;> cases d <;> intro h
    · exact ControlFlow.Rel.cont h
    · exact h.elim
    · exact h.elim
    · exact ControlFlow.Rel.done h

/-! ## Aeneas's effects -/

/-- Every effect of a Rust `Result` is a failure, which the reading reads as `none` (`Rel.fail`).
This stops compiling when Aeneas adds another effect, whose reading would then be wrong. -/
example (e : RustEffect.Input) : ∃ err, e = .fail err := by
  cases e with
  | fail err => exact ⟨err, rfl⟩
