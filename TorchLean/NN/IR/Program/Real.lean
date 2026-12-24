/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Program.Graph
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Numeric.InverseTrig.Real
public import TorchLean.Tensor.Special.Fn
public import TorchLean.Tensor.ComplexFn

/-!
# Typed programs read over the reals

`Machine.real` is the runtime of typed programs that reads every real-valued element type as the
real numbers: a binary, decimal or posit format, the rationals, the reals and the scalar of a Lean
graph (`readsReal`). Each of them computes with the real field (`Context ℝ`, with every capability
`ℝ` has), so an operator step computes its exact result, whatever format the program stores it
in. Booleans and integers keep their native carriers. A conversion between two real-valued types
is the identity, and raises no flag (`cast_real`); a real value converts to an integer type by
rounding in the conversion's direction (`roundReal`), and fails where the integer does not fit, a
real value to a Boolean as `x ≠ 0`, and Booleans and integers to real-valued types by their exact
value. Booleans and integers convert among themselves as the reference runtime converts them. A
word of a binary format reads as its exact value, and a NaN or an infinity has none.

This is the reading of `dtype = real` (exact real arithmetic, the mathematical model) for every
typed program: `IR.Program.retype` at `.real` puts every step that computes at a scalar of its own
at the reals, and this runtime runs the result. A program whose steps form one graph at the scalar
`real` reads as that graph over `ℝ` (`run_real_graph?`), so the theorems about graphs over `ℝ`
apply to it. The runtime is noncomputable: it is a semantics for proofs, and no backend runs it.
-/

@[expose] public section

namespace TorchLean.IR.Program

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Model (IEEERoundingMode)
open FloatLib.Floats.ExecFloat (ConversionStatus)

/-- Whether the real reading reads an element type as real numbers: a binary, decimal or posit
format, the rationals, the reals and the scalar of a Lean graph. It covers more types than
`IR.DType.readsReals`, the ones a `dtype` setting compares by the reals they hold. -/
def readsReal : DType → Bool
  | .binary _ | .decimal _ | .posit _ | .rational | .real | .context => true
  | _ => false

/-- The carriers of the real reading: `ℝ` at every real-valued element type, `Bool` and the
integer words at Booleans and integers of fixed width, and no value elsewhere. -/
abbrev realCarrier : DType → Type
  | .binary _ => ℝ
  | .decimal _ => ℝ
  | .posit _ => ℝ
  | .rational => ℝ
  | .real => ℝ
  | .context => ℝ
  | .bool => Bool
  | .integer _ (some width) => BitVec width
  | _ => Empty

/-- An exact real rounded to an integer in the direction `mode`: toward zero, up, down, away from
zero, or to the nearest integer with ties to even or away from zero. -/
noncomputable def roundReal (mode : IEEERoundingMode) (x : ℝ) : ℤ :=
  match mode with
  | .towardZero => if 0 ≤ x then ⌊x⌋ else ⌈x⌉
  | .up => ⌈x⌉
  | .down => ⌊x⌋
  | .away => if 0 ≤ x then ⌈x⌉ else ⌊x⌋
  | .nearestAway => if 0 ≤ x then ⌊x + 1 / 2⌋ else ⌈x - 1 / 2⌉
  | .nearest =>
      if x - ⌊x⌋ < 1 / 2 then ⌊x⌋
      else if 1 / 2 < x - ⌊x⌋ then ⌊x⌋ + 1
      else if ⌊x⌋ % 2 = 0 then ⌊x⌋ else ⌊x⌋ + 1

namespace Real

/-- The exact value of an entry: the real itself at a real-valued type, `0` or `1` for a Boolean,
the integer of an integer word, and none elsewhere. -/
noncomputable def value? : (d : DType) → Entry realCarrier d → Option ℝ
  | .binary _, x => some x
  | .decimal _, x => some x
  | .posit _, x => some x
  | .rational, x => some x
  | .real, x => some x
  | .context, x => some x
  | .bool, x => some (if x then 1 else 0)
  | .integer signed (some _), x => some ((if signed then x.toInt else (x.toNat : ℤ) : ℤ) : ℝ)
  | _, _ => none

/-- An exact real as an entry of the element type `d`, converted in the direction `mode`: the real
itself at a real-valued type, `x ≠ 0` at a Boolean, and at an integer type the integer `roundReal`
gives, with the inexact flag where it is not `x`, or an error where it does not fit. -/
noncomputable def ofValue : (d : DType) → IEEERoundingMode → ℝ →
    Except String (Entry realCarrier d × ConversionStatus)
  | .binary _, _, x => pure (x, {})
  | .decimal _, _, x => pure (x, {})
  | .posit _, _, x => pure (x, {})
  | .rational, _, x => pure (x, {})
  | .real, _, x => pure (x, {})
  | .context, _, x => pure (x, {})
  | .bool, _, x => pure (decide (x ≠ 0), {})
  | .integer signed (some width), mode, x => do
      (DType.integer signed (some width)).check
      match Reference.ofInteger signed width (roundReal mode x) with
      | some word => pure (word, { inexact := decide (x ≠ (roundReal mode x : ℝ)) })
      | none => throw "real reading: the integer does not fit the target type"
  | d, _, _ => throw s!"real reading: no representation of {d}"

/-- Conversion between element types of the real reading: Booleans and integers among themselves
as the reference runtime converts them (`Reference.cast`), and every other pair through the exact
value (`value?`, `ofValue`), so that a conversion between two real-valued types is the identity. -/
noncomputable def cast : (source target : DType) → IEEERoundingMode → Entry realCarrier source →
    Except String (Entry realCarrier target × ConversionStatus)
  | .bool, .bool, mode, x => Reference.cast .bool .bool mode x
  | .bool, .integer s (some w), mode, x => Reference.cast .bool (.integer s (some w)) mode x
  | .integer s (some w), .bool, mode, x => Reference.cast (.integer s (some w)) .bool mode x
  | .integer s (some w), .integer s' (some w'), mode, x =>
      Reference.cast (.integer s (some w)) (.integer s' (some w')) mode x
  | source, target, mode, x => match value? source x with
      | some v => ofValue target mode v
      | none => throw s!"real reading: no exact value of {source}"

/-- Decode one element word: a binary word as its exact finite value, a NaN or an infinity being
none, and Booleans and integers as the reference runtime decodes them. -/
noncomputable def read : (d : DType) → Nat → Except String (realCarrier d)
  | .binary format, word =>
      if word < 2 ^ format.bitWidth then
        match Model.toRat? (ExecFloat.Binary.toModel
            (ExecFloat.Binary.ofNatBits word : Binary.Scalar format)) with
        | some q => pure (q : ℝ)
        | none => throw "real reading: a NaN or an infinity has no real value"
      else throw "real reading: word exceeds its binary format"
  | .bool, word => Reference.read .bool word
  | .integer signed (some width), word => Reference.read (.integer signed (some width)) word
  | d, _ => throw s!"real reading: no word representation for {d}"

/-- The real field's arithmetic at every real-valued element type, and none elsewhere. -/
noncomputable def arithmetic : (d : DType) → Option (Context (realCarrier d))
  | .binary _ => some (inferInstanceAs (Context ℝ))
  | .decimal _ => some (inferInstanceAs (Context ℝ))
  | .posit _ => some (inferInstanceAs (Context ℝ))
  | .rational => some (inferInstanceAs (Context ℝ))
  | .real => some (inferInstanceAs (Context ℝ))
  | .context => some (inferInstanceAs (Context ℝ))
  | _ => none

/-- The real field's capabilities at every real-valued element type, and none elsewhere. -/
@[instance_reducible]
noncomputable def capabilities : (d : DType) → Op.Capabilities (realCarrier d)
  | .binary _ => inferInstanceAs (Op.Capabilities ℝ)
  | .decimal _ => inferInstanceAs (Op.Capabilities ℝ)
  | .posit _ => inferInstanceAs (Op.Capabilities ℝ)
  | .rational => inferInstanceAs (Op.Capabilities ℝ)
  | .real => inferInstanceAs (Op.Capabilities ℝ)
  | .context => inferInstanceAs (Op.Capabilities ℝ)
  | _ => ⟨none, none, none, none, none, none, none, none, none, none⟩

end Real

/-- **The real reading of typed programs**: every real-valued element type read as `ℝ` with the
real field's arithmetic and capabilities, Booleans and integers natively, conversions through
exact values (`Real.cast`), and binary words read as their exact values. -/
noncomputable def Machine.real : Machine where
  Carrier := realCarrier
  storage d := instArrayStorage (realCarrier d)
  isSupported d := d.isValid && (readsReal d || d matches .bool || d matches .integer _ (some _))
  arithmetic := Real.arithmetic
  capabilities := Real.capabilities
  cast := Real.cast
  read := Real.read

/-- **A conversion between two real-valued types is the identity**: it returns the entry with the
same exact value and raises no flag. -/
theorem cast_real {source target : DType} (hs : readsReal source = true)
    (ht : readsReal target = true) (mode : IEEERoundingMode) (x : Entry realCarrier source) :
    ∃ y, Machine.real.cast source target mode x = .ok (y, {}) ∧
      Real.value? target y = Real.value? source x := by
  rcases source with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;> simp [readsReal] at hs <;>
  rcases target with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;> simp [readsReal] at ht <;>
  exact ⟨x, rfl, rfl⟩

/-- **The real reading of a program whose steps form one graph at the scalar `real` is that graph
over `ℝ`**: once the program and its payload pass their checks, every step's outputs are the
graph's over `ℝ` with the payload's constants, and no flag is raised (`run_graph?_ok` at the real
reading). -/
theorem run_real_graph? {p : Program} {g : Graph} (hg : p.graph? = some (g, some .real))
    (hcheck : p.check Machine.real = .ok ()) {P : Payload Machine.real} (hP : P.check p = .ok ())
    {args : Array (Value Machine.real)} (hsize : args.size = p.arity)
    {args' : List (ErasedValue ℝ)} (hargs : args.toList.mapM (·.toErased (some .real)) = .ok args')
    (vs : Array (List (Value Machine.real))) (flags : ConversionStatus) :
    p.run Machine.real P args = .ok (vs, flags) ↔
      ∃ ws : Array (List (ErasedValue ℝ)),
        @Graph.run ℝ _ (inferInstance : Context ℝ) (inferInstance : Op.Capabilities ℝ) g
          (P.graph .real) args' = .ok ws ∧
        vs = ws.map (·.map (Value.ofErased (some .real))) ∧ flags = {} :=
  run_graph?_ok hg rfl hcheck hP hsize hargs vs flags

end TorchLean.IR.Program
