/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Exact
public import TorchLean.Tensor.Reduce.FusedDot
public import TorchLean.Tensor.Reduce.Relational
public import TorchLean.Verify.Floats.IEEE754

/-!
# Mixed accumulation in IEEE formats: any accumulator format, fused and rounded products

Frameworks leave two freedoms to the sums of a reduction or a matrix product: the format of each
partial sum (JAX's `preferred_element_type`, the cuBLAS compute type, PyTorch's
`allow_bf16_reduced_precision_reduction`), and whether a product and the sum that adds it are
rounded once (a fused multiply-add: LLVM's `contract`, nvcc's `-fmad`). This module bounds every
result those freedoms allow, in the IEEE formats of FloatLib's binary families.

## Accumulator formats, chosen per partial sum

A format `G` that holds every value of the dtype `F` (`F.Extends G`) has a unit roundoff and an
underflow error no larger than `F`'s (`unitRoundoffAt_le_of_extends`,
`underflowErrorAt_le_of_extends`), so rounding to `G` has the local error of `F`
(`abs_roundAt_sub_le_of_extends`). A partial sum rounded in any such format, chosen per partial sum
(`Tensor.ReduceOrder.accumulate`, the reading of the key `accumulate`), therefore has the local
error `u · (|x| + |y|) + η` at the dtype's `u = Model.unitRoundoffAt F` and
`η = Model.underflowErrorAt F` (`roundedSums_local`). `abs_foldRel_roundAt_sub_le_count` is the
count bound of `Tensor.ReduceOrder.abs_foldRel_sub_le_count` there: at an order that covers its `n`
entries, every result of the relational fold over the reals, its partial sums rounded in admitted
formats, is within `((1 + u)^n - 1) · (|s| + Σ |xᵢ|) + n (1 + u)^n η` of `s + Σ xᵢ`. The partial
sums are read as reals on the formats' grids, the reading of finite runs.

## Fused and rounded products

`FusedDot.Dot.abs_eval_sub_le` bounds a dot product along any admissible witness: a tree whose
leaves are zeros, the start value, terms whose product is formed and rounded and terms whose
factors go into a fused multiply-add. Two instances at the configured formats:

- `abs_eval_native_sub_le`: operands and partial sums in one IEEE format, the format's product,
  addition and fused multiply-add (`FusedDot.Dot.native`). A finite result is within
  `((1 + u)^(d + 1) - 1) · (|s| + Σ |aᵢ bᵢ|) + (k + m) (1 + u)^d η` of `s + Σ aᵢ bᵢ`, `d` the depth
  of the witness, `m` its count of nodes and `k` its count of rounded products.
- `abs_eval_wide_sub_le`: operands in an IEEE format `narrow`, partial sums in an IEEE format
  `wide` that extends it, products formed and rounded in `wide` on the converted operands, fused
  multiply-adds in `wide`, and the result converted back once. A finite result is within
  `((1 + u)(1 + v)^(d + 1) - 1) · (|s| + Σ |aᵢ bᵢ|) + (k + m)(1 + u)(1 + v)^d ε + η` of
  `s + Σ aᵢ bᵢ`, with `u`, `η` the unit roundoff and underflow error of `narrow` and `v`, `ε` those
  of `wide`. The conversions are any functions whose models are FloatLib's `Model.cast` to nearest.

`IEEE754.abs_kernelEntry_sub_le` (`IEEE754/BlockedDot.lean`) is the bound of FloatLib's blocked
kernel at its own depth and node counts, and `IEEE754.abs_fold_wide_sub_le` (`IEEE754/WideSum.lean`)
the bound of a wide sum of narrow products.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics (ReductionTree)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange
open Tensor (ReduceOrder)

/-! ## Accumulator formats -/

/-- A format that extends `F` has a unit roundoff no larger than `F`'s. -/
theorem unitRoundoffAt_le_of_extends {F G : FloatFormat} (h : F.Extends G) :
    Model.unitRoundoffAt G ≤ Model.unitRoundoffAt F := by
  rw [Model.unitRoundoffAt_eq, Model.unitRoundoffAt_eq]
  exact zpow_le_zpow_right₀ one_le_two (by have := h.1; omega)

/-- A format that extends `F` has an underflow error no larger than `F`'s. -/
theorem underflowErrorAt_le_of_extends {F G : FloatFormat} (h : F.Extends G) :
    Model.underflowErrorAt G ≤ Model.underflowErrorAt F := by
  rw [Model.underflowErrorAt_eq, Model.underflowErrorAt_eq]
  exact zpow_le_zpow_right₀ one_le_two (by have := h.2.1; omega)

/-- **Rounding in a format that extends `F` has the local error of `F`.** -/
theorem abs_roundAt_sub_le_of_extends {F G : FloatFormat} (h : F.Extends G) (x : ℝ) :
    |Model.roundAt G x - x| ≤ Model.unitRoundoffAt F * |x| + Model.underflowErrorAt F :=
  (Model.abs_roundAt_sub_le_unitRoundoffAt G x).trans (add_le_add
    (mul_le_mul_of_nonneg_right (unitRoundoffAt_le_of_extends h) (abs_nonneg x))
    (underflowErrorAt_le_of_extends h))

/-- The partial sums over the reals rounded in a format `admits` admits, chosen per partial sum:
`x` and `y` may give `Model.roundAt G (x + y)` for an admitted `G`. The key `accumulate` gives
`admits`: `any` admits every format that extends the dtype, one format admits that format, and
`a or b` either. -/
abbrev roundedSums (admits : FloatFormat → Prop) : ℝ → ℝ → ℝ → Prop :=
  ReduceOrder.accumulate admits fun G x y => Model.roundAt G (x + y)

/-- **Every admitted accumulator format has the dtype's local error.** A partial sum rounded in
any format that extends `F` is within `u · (|x| + |y|) + η` of `x + y`, at the unit roundoff `u` and
the underflow error `η` of `F`. -/
theorem roundedSums_local {F : FloatFormat} {admits : FloatFormat → Prop}
    (hadmits : ∀ G, admits G → F.Extends G) {x y z : ℝ} (h : roundedSums admits x y z) :
    |z - (x + y)| ≤ Model.unitRoundoffAt F * (|x| + |y|) + Model.underflowErrorAt F := by
  obtain ⟨G, hG, rfl⟩ := h
  exact (abs_roundAt_sub_le_of_extends (hadmits G hG) (x + y)).trans (add_le_add
    (mul_le_mul_of_nonneg_left (abs_add_le x y) (Model.unitRoundoffAt_pos F).le) le_rfl)

/-- **The count bound with partial sums in any accumulator formats.** At an order that covers its
`n` entries, every result of the relational fold over the reals from `start`, each partial sum
rounded in a format that extends the dtype `F` and is chosen per partial sum, is within
`((1 + u)^n - 1) · (|s| + Σ |xᵢ|) + n (1 + u)^n η` of `s + Σ xᵢ`, at the unit roundoff `u` and the
underflow error `η` of `F`. -/
theorem abs_foldRel_roundAt_sub_le_count {F : FloatFormat} {admits : FloatFormat → Prop}
    (hadmits : ∀ G, admits G → F.Extends G) {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (start : ℝ) (value : Fin n → ℝ) {z : ℝ}
    (hz : order.foldRel n (roundedSums admits) start value z) :
    |z - (start + ∑ i, value i)| ≤
      ((1 + Model.unitRoundoffAt F) ^ n - 1) * (|start| + ∑ i, |value i|) +
        n * (1 + Model.unitRoundoffAt F) ^ n * Model.underflowErrorAt F :=
  ReduceOrder.abs_foldRel_sub_le_count hcov start value id (fun _ => True)
    (Model.unitRoundoffAt_pos F).le (Model.underflowErrorAt_pos F).le
    (fun _ _ _ h _ => ⟨trivial, trivial, roundedSums_local hadmits h⟩) hz trivial

/-! ## Fused and rounded products in one format -/

section Native

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- **The sums of the evaluator are members.** A finite sum of configured values along any tree,
read as reals, is a result of the relational evaluation of the readings with each partial sum
rounded in the format. -/
theorem evalRel_toReal_eval [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] {α : Type*} (t : ReductionTree α)
    (leaf : α → Value) (hresult : isFinite (t.eval (· + ·) leaf) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    TorchLean.ReductionTree.evalRel (roundedSums (· = format)) (fun x => (toModel (leaf x)).toReal)
      t (toModel (t.eval (· + ·) leaf)).toReal := by
  induction t with
  | leaf _ => rfl
  | node a b ha hb =>
    obtain ⟨hx, hy⟩ := ExecFloat.Binary.isFinite_of_isFinite_add hresult hformat
    exact ⟨_, _, ha hx, hb hy, format, rfl,
      (ExecFloat.Binary.toReal_add_eq_roundAt hresult hformat).symm⟩

/-- **The evaluator's reduction is a member of the relational family with partial sums in the
dtype.** A finite fold of configured values in any order, from any start, read as reals, is a result
of the relational fold of the readings with each partial sum rounded in the format: the setting
`accumulate = dtype`, which every other admitted set of formats contains
(`Tensor.ReduceOrder.foldRel_mono`, `Tensor.ReduceOrder.accumulate_mono`). -/
theorem foldRel_toReal_fold [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (order : ReduceOrder) (n : Nat)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    order.foldRel n (roundedSums (· = format)) (toModel start).toReal
      (fun i => (toModel (value i)).toReal)
      (toModel (order.fold n (· + ·) start value)).toReal := by
  have h := evalRel_toReal_eval (order.tree n) (·.elim start value) hresult hformat
  have e : (fun x : Option (Fin n) => (toModel (x.elim start value)).toReal) =
      (·.elim (toModel start).toReal fun i => (toModel (value i)).toReal) := by
    funext x
    cases x <;> rfl
  rw [e] at h
  exact h

/-- **A dot product with fused and rounded products in one IEEE format.** Along an admissible
witness, a finite dot product of `a` and `b` with the configured product, addition and fused
multiply-add, from `start` when there is one, is within
`((1 + u)^(d + 1) - 1) · (|s| + Σ |aᵢ bᵢ|) + (k + m) (1 + u)^d η` of `s + Σ aᵢ bᵢ`,
`u = Model.unitRoundoffAt format`, `η = Model.underflowErrorAt format`, `d` the depth of the
witness, `m` its count of nodes and `k` its count of rounded products. -/
theorem abs_eval_native_sub_le [mulCap : ExecFloat.Mul (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec mulCap Configured.Spec.mul]
    [addCap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec addCap Configured.Spec.add]
    [fmaCap : ExecFloat.Fma (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec fmaCap Configured.Spec.fma]
    {n : Nat} {w : FusedDot.Witness n} {start : Option Value} (hw : w.Admissible start.isSome)
    (a b : Fin n → Value)
    (hresult : isFinite ((FusedDot.Dot.native ExecFloat.fma).eval w start a b) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel ((FusedDot.Dot.native ExecFloat.fma).eval w start a b)).toReal -
        ((start.map fun s => (toModel s).toReal).getD 0 +
          ∑ i, (toModel (a i)).toReal * (toModel (b i)).toReal)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (w.depth + 1) - 1) *
          ((start.map fun s => |(toModel s).toReal|).getD 0 +
            ∑ i, |(toModel (a i)).toReal * (toModel (b i)).toReal|) +
        (w.valueCount + w.nodeCount) * (1 + Model.unitRoundoffAt format) ^ w.depth *
          Model.underflowErrorAt format := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have hη := (Model.underflowErrorAt_pos format).le
  have h := FusedDot.Dot.abs_eval_sub_le (FusedDot.Dot.native ExecFloat.fma) hw a b
    (fun x => (toModel x).toReal) (fun x => (toModel x).toReal) (isFinite · = true)
    (isFinite · = true) (u := 0) (η := 0) (ηMul := Model.underflowErrorAt format) le_rfl hu hu hη
    (fun i _ hfin => by
      have hround : (toModel (a i * b i)).toReal =
          Model.roundAt format ((toModel (a i)).toReal * (toModel (b i)).toReal) :=
        ExecFloat.Binary.toReal_mul_eq_roundAt hfin hformat
      change |(toModel (a i * b i)).toReal - _| ≤ _
      rw [hround]
      exact Model.abs_roundAt_sub_le_unitRoundoffAt format _)
    (fun i _ z hfin => by
      refine ⟨(isFinite_of_isFinite_fma hfin hformat).2.2, ?_⟩
      have hround : (toModel (ExecFloat.fma (a i) (b i) z)).toReal = Model.roundAt format
          ((toModel (a i)).toReal * (toModel (b i)).toReal + (toModel z).toReal) :=
        ExecFloat.Binary.toReal_fma_eq_roundAt hfin hformat
      change |(toModel (ExecFloat.fma (a i) (b i) z)).toReal - _| ≤ _
      rw [hround]
      exact (Model.abs_roundAt_sub_le_unitRoundoffAt format _).trans
        (add_le_add (mul_le_mul_of_nonneg_left (abs_add_le _ _) hu) le_rfl))
    (fun _ _ h => (add_local h hformat).imp_right (.imp_right (le_add_of_le_of_nonneg · hη)))
    (fun _ _ _ => rfl)
    (fun x hx => ⟨hx, by simp [FusedDot.Dot.native]⟩)
    ExecFloat.Binary.toReal_zero hresult
  refine h.trans (le_of_eq ?_)
  ring

end Native

/-! ## Operands in one format, partial sums in a wider one -/

section Accumulator

variable {narrow wide : FloatFormat} {narrowPlan : Configured.StoragePlan narrow}
    {widePlan : Configured.StoragePlan wide} {narrowCode wideCode : Type}
    [ExecFloat.ModelCodec narrowPlan (Model narrow) narrowCode]
    [ExecFloat.ModelCodec widePlan (Model wide) wideCode]
    [ExecFloat.Backend.PolicyFor (Configured.Family wide wideCode widePlan)]

local notation "Narrow" => ExecFloat (Configured.Family narrow narrowCode narrowPlan)
local notation "Wide" => ExecFloat (Configured.Family wide wideCode widePlan)

/-- The arithmetic of a dot product of operands in `β`, such as the words of `narrow`,
accumulated in `wide`: the conversions `up` and `down`, products formed and rounded in `wide` on
the converted operands, and the addition, fused multiply-add and zero of `wide`. -/
def wideDot [ExecFloat.Mul (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Add (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Fma (Configured.Family wide wideCode widePlan)] {β : Type*}
    (up : β → Wide) (down : Wide → β) : FusedDot.Dot β Wide :=
  ⟨up, down, fun x y => up x * up y, (· + ·), fun x y z => ExecFloat.fma (up x) (up y) z, 0⟩

/-- **A dot product of narrow operands accumulated in a wider format, with fused and rounded
products.** Along an admissible witness, a finite dot product of `a` and `b` in `narrow`, its
operands converted by `up` to the IEEE format `wide` that extends `narrow`, its products formed and
rounded or fused in `wide`, its partial sums added in `wide` and the result converted back by
`down`, is within
`((1 + u) (1 + v)^(d + 1) - 1) · (|s| + Σ |aᵢ bᵢ|) + (k + m) (1 + u) (1 + v)^d ε + η`
of `s + Σ aᵢ bᵢ`, `u` and `η` the unit roundoff and underflow error of `narrow`, `v` and `ε` those
of `wide`, `d` the depth of the witness, `m` its count of nodes and `k` its count of rounded
products. -/
theorem abs_eval_wide_sub_le [mulCap : ExecFloat.Mul (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Capability.HasSpec mulCap Configured.Spec.mul]
    [addCap : ExecFloat.Add (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Capability.HasSpec addCap Configured.Spec.add]
    [fmaCap : ExecFloat.Fma (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Capability.HasSpec fmaCap Configured.Spec.fma]
    (up : Narrow → Wide) (down : Wide → Narrow)
    (hup : ∀ x, toModel (up x) = Model.cast narrow wide (toModel x))
    (hdown : ∀ x, toModel (down x) = Model.cast wide narrow (toModel x))
    (hext : narrow.Extends wide) {n : Nat} {w : FusedDot.Witness n} {start : Option Narrow}
    (hw : w.Admissible start.isSome) (a b : Fin n → Narrow)
    (hresult : isFinite ((wideDot up down).eval w start a b) = true)
    (hnarrow : narrow.isIEEE = true := by ieee_format)
    (hwide : wide.isIEEE = true := by ieee_format) :
    |(toModel ((wideDot up down).eval w start a b)).toReal -
        ((start.map fun s => (toModel s).toReal).getD 0 +
          ∑ i, (toModel (a i)).toReal * (toModel (b i)).toReal)| ≤
      ((1 + Model.unitRoundoffAt narrow) * (1 + Model.unitRoundoffAt wide) ^ (w.depth + 1) - 1) *
          ((start.map fun s => |(toModel s).toReal|).getD 0 +
            ∑ i, |(toModel (a i)).toReal * (toModel (b i)).toReal|) +
        (w.valueCount + w.nodeCount) * (1 + Model.unitRoundoffAt narrow) *
            (1 + Model.unitRoundoffAt wide) ^ w.depth * Model.underflowErrorAt wide +
          Model.underflowErrorAt narrow := by
  have hu := (Model.unitRoundoffAt_pos narrow).le
  have hv := (Model.unitRoundoffAt_pos wide).le
  have hε := (Model.underflowErrorAt_pos wide).le
  -- A finite converted operand converts exactly.
  have hconv : ∀ x : Narrow, isFinite (up x) = true →
      (toModel (up x)).toReal = (toModel x).toReal :=
    fun x hx => by
      have hcast : Model.isFinite (Model.cast narrow wide (toModel x)) = true := by
        unfold ExecFloat.Binary.isFinite at hx
        rwa [hup] at hx
      rw [hup]
      exact Model.cast_exact_of_extends hext hwide .nearest
        (Model.isFinite_of_isFinite_cast hwide hcast)
  have h := FusedDot.Dot.abs_eval_sub_le (wideDot up down) hw a b
    (fun x => (toModel x).toReal) (fun x => (toModel x).toReal) (isFinite · = true)
    (isFinite · = true) (η := Model.underflowErrorAt narrow)
    (ηMul := Model.underflowErrorAt wide) hu hv hv hε
    (fun i _ hfin => by
      obtain ⟨ha, hb⟩ := ExecFloat.Binary.isFinite_of_isFinite_mul hfin hwide
      have hround : (toModel (up (a i) * up (b i))).toReal =
          Model.roundAt wide ((toModel (up (a i))).toReal * (toModel (up (b i))).toReal) :=
        ExecFloat.Binary.toReal_mul_eq_roundAt hfin hwide
      change |(toModel (up (a i) * up (b i))).toReal - _| ≤ _
      rw [hround, hconv _ ha, hconv _ hb]
      exact Model.abs_roundAt_sub_le_unitRoundoffAt wide _)
    (fun i _ z hfin => by
      obtain ⟨ha, hb, hz⟩ := isFinite_of_isFinite_fma hfin hwide
      refine ⟨hz, ?_⟩
      have hround : (toModel (ExecFloat.fma (up (a i)) (up (b i)) z)).toReal = Model.roundAt wide
          ((toModel (up (a i))).toReal * (toModel (up (b i))).toReal + (toModel z).toReal) :=
        ExecFloat.Binary.toReal_fma_eq_roundAt hfin hwide
      change |(toModel (ExecFloat.fma (up (a i)) (up (b i)) z)).toReal - _| ≤ _
      rw [hround, hconv _ ha, hconv _ hb]
      exact (Model.abs_roundAt_sub_le_unitRoundoffAt wide _).trans
        (add_le_add (mul_le_mul_of_nonneg_left (abs_add_le _ _) hv) le_rfl))
    (fun _ _ h => (add_local h hwide).imp_right (.imp_right (le_add_of_le_of_nonneg · hε)))
    (fun s _ hs => hconv s hs)
    (fun x hx => by
      change isFinite (down x) = true at hx
      have hcast : Model.isFinite (Model.cast wide narrow (toModel x)) = true := by
        unfold ExecFloat.Binary.isFinite at hx
        rwa [hdown] at hx
      refine ⟨Model.isFinite_of_isFinite_cast hnarrow hcast, ?_⟩
      change |(toModel (down x)).toReal - _| ≤ _
      rw [hdown, Model.cast_eq_roundAt hnarrow _ hcast]
      exact Model.abs_roundAt_sub_le_unitRoundoffAt narrow _)
    ExecFloat.Binary.toReal_zero hresult
  refine h.trans (le_of_eq ?_)
  ring

end Accumulator

end TorchLean.IEEE754
