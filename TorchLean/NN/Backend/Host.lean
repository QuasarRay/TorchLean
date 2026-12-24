/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Capsule
public import TorchLean.Tensor.Layers.RealFFT.Host
public import TorchLean.Tensor.Op.Rule
public import TorchLean.NN.TensorTransfer

/-!
# Host CPU contracts

The host CPU table `Host.implementation` offers capsules of provider `torchLean` on the CPU for the
operators whose fast host route computes the operator's map with a rounding of its own: the real
Fourier transforms `Op.rfft` and `Op.irfft`, which run the `O(n log n)` host kernels of
`TorchLean.Tensor.Native.FFT` where the dense rules are `O(n²)` per fiber, at the scalar types with
binary64 conversions (`TensorTransfer.binary64?`: binary64, binary32 and the 16-bit formats). It is
the CPU counterpart of the CUDA route's cuFFT capsules, under the same kind of contract: the
reduction order is implementation-defined (`ReductionPolicy.implementationDefined`), the value and
the VJP are those of the operator's rule up to rounding, and the evidence is the test module
`TorchLeanTest.Tensor.FFT`, which compares them with the rule. The rule, `Tensor.rfft` and
`Tensor.irfft` with their dense matrices, stays the specification every proof reads.

`Host.route op rule` is the rule the CPU tape records for a host capsule of `op`: for `rfft` and
`irfft` the host transforms (`Tensor.rfftHost` and its siblings) in place of the forward, the
pullback and the tangent of `rule`, and `rule` itself for every other operator and at a scalar
type without the conversions.
-/

@[expose] public section

namespace TorchLean
namespace Backend
namespace Host

/-- The host contract `host.{tag}` of a Fourier transform: checked by `TorchLeanTest.Tensor.FFT`,
its VJP composed on the TorchLean tape, its reduction order implementation-defined. -/
def contract (tag : String) : KernelContract :=
  { name := s!"host.{tag}"
    trustLevel := .checked
    vjpMode := .torchLeanTape
    layout := .canonical
    shapeNote :=
      { summary := "Shapes are checked in Lean before the host kernels run."
        evidence := .runtimeGuard "typed tensor shapes and the kernels' output sizes" }
    layoutNote :=
      { summary := "The host kernels read and write TorchLean's row-major tensor buffers."
        evidence := .runtimeGuard "typed tensor layout" }
    valueNote :=
      { summary := "The host FFT computes the operator's real-linear map in O(n log n) " ++
          "operations, in binary64, each output rounded once to the scalar's format."
        evidence := .testSuite "TorchLeanTest.Tensor.FFT"
        qualification := "not bit-equal to the dense rule, which stays the specification" }
    vjpNote :=
      { summary := "The pullback is the transposed map, computed by the same host kernels."
        evidence := .testSuite "TorchLeanTest.Tensor.FFT"
        qualification := "not bit-equal to the dense rule's pullback" }
    numericalPolicy := { reduction := .implementationDefined } }

/-- The host contract of `op`, for `rfft` and `irfft`. -/
def contract? : {ins outs : List Port} → Op ins outs → Option KernelContract
  | _, _, .rfft .. => some (contract "rfft")
  | _, _, .irfft .. => some (contract "irfft")
  | _, _, _ => none

/-- The host CPU implementation table: the capsule of `contract? op`, of provider `torchLean` on
the CPU. -/
def implementation : Implementation :=
  Implementation.ofContracts "host" .torchLean .cpu contract?

variable {α : Type} [Storage α] [Context α] [transfer : TensorTransfer α]

/-- The rule the CPU tape records for a host capsule of `op`: for `rfft` and `irfft`, at a scalar
type with binary64 conversions (`TensorTransfer.binary64?`), the host transforms in place of the
forward map, the pullback and the tangent; `rule` for every other operator and scalar type. -/
def route : {ins outs : List Port} → Op ins outs → Op.Rule α ins outs → Op.Rule α ins outs
  | _, _, .rfft dim n _ => fun rule =>
      match transfer.binary64? with
      | none => rule
      | some conversions =>
        { forward := fun xs => (Tensor.rfftHost conversions xs.1 dim n, ())
          backward := fun _ g => (Tensor.rfftBackwardHost conversions dim n g.1, ())
          jvp? := some fun _ dxs => (Tensor.rfftHost conversions dxs.1 dim n, ()) }
  | _, _, .irfft dim n _ => fun rule =>
      match transfer.binary64? with
      | none => rule
      | some conversions =>
        { forward := fun xs => (Tensor.irfftHost conversions xs.1 dim n, ())
          backward := fun _ g => (Tensor.irfftBackwardHost conversions dim n g.1, ())
          jvp? := some fun _ dxs => (Tensor.irfftHost conversions dxs.1 dim n, ()) }
  | _, _, _ => id

/-- The rule the CPU tape records for `op` under the selected `capsule`: `route op` of the rule for
a host capsule (provider `torchLean`), and the rule itself for every other capsule. -/
def routeOf (capsule : KernelCapsule) {ins outs : List Port} (op : Op ins outs) :
    Op.Rule α ins outs → Op.Rule α ins outs :=
  if capsule.provider = .torchLean then route op else id

/-- The rule the CPU tape records for `op` under the selected `capsule`, or `none` where the scalar
has none: `routeOf capsule op` of the rule in the scalar's compiled table
(`TensorTransfer.rules`). -/
def rule? [caps : Op.Capabilities α] (capsule : KernelCapsule) {ins outs : List Port}
    (op : Op ins outs) : Option (Op.Rule α ins outs) :=
  (transfer.rules caps op).val.map (routeOf capsule op)

/-- The compiled table holds the operator's rule, so `rule? capsule op` is the route of `capsule`
applied to `Op.rule? op`. -/
theorem rule?_eq [Op.Capabilities α] (capsule : KernelCapsule) {ins outs : List Port}
    (op : Op ins outs) :
    rule? (α := α) capsule op = (op.rule? (α := α)).map (routeOf capsule op) := by
  rw [rule?, (transfer.rules _ op).property]

/-- Under a capsule of any provider but `torchLean`, the CPU tape records the operator's rule. -/
theorem rule?_of_ne [Op.Capabilities α] {capsule : KernelCapsule} {ins outs : List Port}
    {op : Op ins outs} (h : capsule.provider ≠ .torchLean) :
    rule? (α := α) capsule op = op.rule? := by
  rw [rule?_eq, routeOf, ite_eq_right h, Option.map_id, id]

end Host
end Backend
end TorchLean
