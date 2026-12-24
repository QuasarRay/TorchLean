/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the convolutions and poolings

Each lemma here states one arm of `Op.rule?` for `conv`, `convTranspose`, `pool` or `smoothMaxPool`,
and `Op.rule?_conv_batch` gives the rule of `conv` over one batch axis.

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
`Op.rule?_conv_batch`, a closed form, is proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas
  | conv [Op.Capabilities α] {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
      (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) {lead x y : Shape}
      (hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size)
      (hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead) (hy : y = (s.conv k dims stride padLow
      padHigh (fun _ => 1) dilation 1).expandAxis (dims.output stride padLow padHigh (fun _ => 1)
      dilation 1 ⟨0, by omega⟩) lead) (valid : dims.Valid stride (fun _ => 1) dilation groups 1)
      (order : ReduceOrder := .leftFold) :
      Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid order
  /-- The rule of `Op.pool` in the order `order`. -/
  | pool [Op.Capabilities α] {s : Shape} (op : PoolOp) (window : Shape.Window s.rank)
      (ceilMode : Bool) (order : ReduceOrder := .leftFold) : Op.pool op window ceilMode order
  | smoothMaxPool [Op.Capabilities α] {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
      Op.smoothMaxPool window ceilMode
  | convTranspose [Op.Capabilities α] {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
      (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
      (order : ReduceOrder := .leftFold) :
      Op.convTranspose dims stride padLow padHigh outputPadding dilation groups order

/-- The rule of `Op.conv` over one batch axis, in every order: the input at `s` and the result at
the output shape, the batch axis standing for itself. -/
theorem rule?_conv_batch [Op.Capabilities α] {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat)
    (hlead : s.extent (dims.input ⟨0, by omega⟩) =
      Shape.size [s.extent (dims.input ⟨0, by omega⟩)])
    (hx : s = s.expandAxis (dims.input ⟨0, by omega⟩) [s.extent (dims.input ⟨0, by omega⟩)])
    (hy : s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1 =
      (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
        (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩)
        [s.extent (dims.input ⟨0, by omega⟩)])
    (valid : dims.Valid stride (fun _ => 1) dilation groups 1) (order : ReduceOrder := .leftFold) :
    (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid order).rule? (α := α) =
      some
      { forward := fun xs =>
          ((Tensor.conv xs.2.2.1 xs.1 dims stride padLow padHigh (fun _ =>
              1) dilation groups 1 valid (order := order)) +
            (Tensor.broadcast xs.2.1 (s.conv k dims stride padLow padHigh (fun _ =>
                1) dilation 1) (fun _ =>
                dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
              (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1)), ())
        backward := fun xs g =>
          (Tensor.convBackwardWeight xs.2.2.1 dims stride padLow padHigh (fun _ => 1) dilation
              groups 1 valid g.1,
            Tensor.castShape
                (Tensor.reduce .sum g.1
                (Shape.otherAxes (s.conv k dims stride padLow padHigh (fun _ =>
                1) dilation 1) [dims.output stride padLow padHigh (fun _ =>
                1) dilation 1 ⟨1, by omega⟩]) false)
              (Shape.reduce_conv_otherAxes dims stride padLow padHigh (fun _ => 1) dilation 1),
            Tensor.convBackwardInput xs.1 dims stride padLow padHigh (fun _ => 1) dilation groups 1
              valid g.1, ())
        prepare := fun xs flags =>
          ⟨((Tensor.conv xs.2.2.1 xs.1 dims stride padLow padHigh (fun _ =>
              1) dilation groups 1 valid (order := order)) +
            (Tensor.broadcast xs.2.1 (s.conv k dims stride padLow padHigh (fun _ =>
                1) dilation 1) (fun _ =>
                dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
              (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1)), ()),
            fun g =>
          (if flags.1 then some (
              Tensor.convBackwardWeight xs.2.2.1 dims stride padLow padHigh (fun _ => 1) dilation
                groups 1 valid g.1)
              else none,
            if flags.2.1 then some (
              Tensor.castShape
                  (Tensor.reduce .sum g.1
                  (Shape.otherAxes (s.conv k dims stride padLow padHigh (fun _ =>
                  1) dilation 1) [dims.output stride padLow padHigh (fun _ =>
                  1) dilation 1 ⟨1, by omega⟩]) false)
                (Shape.reduce_conv_otherAxes dims stride padLow padHigh (fun _ => 1) dilation 1))
              else none,
            if flags.2.2.1 then some (
              Tensor.convBackwardInput xs.1 dims stride padLow padHigh (fun _ => 1) dilation
                groups 1
                valid g.1)
              else none,
            ())⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          let bias (b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]) :=
            Tensor.broadcast b (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1)
              (fun _ => dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
              (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1)
          ((Tensor.conv dxs.2.2.1 xs.1 dims stride padLow padHigh (fun _ => 1) dilation groups 1
                valid (order := order) +
              bias (Tensor.full _ (0 : α))) +
            (Tensor.conv xs.2.2.1 dxs.1 dims stride padLow padHigh (fun _ => 1) dilation groups 1
                valid (order := order) +
              bias dxs.2.1), ()) } :=
  rfl

end Op

end TorchLean
