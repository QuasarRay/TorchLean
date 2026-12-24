/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Reference
public import TorchLean.NN.IR.Artifact
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Normalization
public meta import TorchLean.NN.Backend.Reference
public meta import TorchLean.NN.IR.Artifact
public meta import TorchLean.Tensor.Layers.Linear

/-!
# The order binders of the layers, attention and losses

The layers, the attention operators and the losses take an order at each of their reduction sites,
the left fold where it is left out. By `rfl` at every order: the sites of `linear`, `layerNorm` and
`multiheadAttention` (`Op.orders`), the operators in the left fold (`Op.withLeftFold`), and the
reduction orders of their reference contracts (`Backend.Reference.reduction`), the left fold's at
the default orders and the list of the sites where two of them differ; a softmax, whose rule
replays its sum exactly, does not pad its start (`Op.padsStart`). In binary64 a row of `linear`
whose products are `1`, `10^16` and `-10^16` gives `0` in the left fold and `1` in the pairwise
order. `Op.checkCovers` refuses an order whose given tree misses entries of its site, and `Op.check`
takes it, since the products are added from zero. A record leaves an order at
the left fold out, as the records of version 21 do, writes any other as a trailing field, and
decodes back to the operator.

The examples at the end are the statements of the normalization lemmas in one order that covers
the fiber, proved from the lemmas in a mean order and a variance order that fold it.
-/

@[expose] public section

namespace TorchLeanTest.OpTable.Binders

open TorchLean
open TorchLean.Tensor (ReduceOrder)

variable {s lead normalized x batch : Shape} {k m n numHeads dModel headDim : Nat}

section Sites

variable (o p q r : ReduceOrder)

example : (Op.linear (lead := s) (inDim := m) (outDim := n) o).orders = [("order", o)] ∧
    (Op.linear (lead := s) (inDim := m) (outDim := n) o).withLeftFold = Op.linear ∧
    Backend.Reference.reduction (Op.linear (lead := s) (inDim := m) (outDim := n) o) =
      .fixed o :=
  ⟨rfl, rfl, rfl⟩

example (hlead : k = lead.size) (hnormalized : n = normalized.size)
    (hx : x = lead ++ normalized) :
    (Op.layerNorm hlead hnormalized hx o p).orders = [("mean", o), ("variance", p)] ∧
      (Op.layerNorm hlead hnormalized hx o p).withLeftFold = Op.layerNorm hlead hnormalized hx ∧
      Backend.Reference.reduction (Op.layerNorm hlead hnormalized hx) = .fixed .leftFold ∧
      Backend.Reference.reduction (Op.layerNorm hlead hnormalized hx .leftFold .pairwise) =
        .sites [("mean", .leftFold), ("variance", .pairwise)] false :=
  ⟨rfl, rfl, rfl, rfl⟩

example (h1 : n ≠ 0) (masking : Op.Masking) :
    (Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking o p q r).orders =
      [("projections", o), ("scores", p), ("denominator", q), ("values", r)] ∧
    (Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking o p q r).withLeftFold = Op.multiheadAttention h1 masking :=
  ⟨rfl, rfl⟩

example (dim : Fin s.rank) :
    (Op.softmax dim o).padsStart = false ∧
      (Op.linear (lead := s) (inDim := m) (outDim := n) o).padsStart = true :=
  ⟨rfl, rfl⟩

end Sites

/-! ## Binary64 -/

/-- The row `1, 10^16, -10^16` of a weight, as a `[1, 3]` matrix in binary64. -/
def weight : Tensor Float [1, 3] :=
  Tensor.ofCoordFn fun c => if c.2.1.val = 0 then 1 else if c.2.1.val = 1 then 1e16 else -1e16

/-- The output of `linear` at the input `1, 1, 1`, the weight `weight` and no bias, in `o`. -/
def row (o : ReduceOrder) : Float :=
  Tensor.getScalar (n := 1) (Tensor.linear (Tensor.ofFn fun _ : Fin 3 => (1 : Float)) weight none o)
    0

-- `(0 + 1) + 10^16` rounds to `10^16`, and `0 + (1 + (10^16 - 10^16))` is `1`.
#guard row .leftFold == 0
#guard row .pairwise == 1

/-! ## Coverage -/

/-- The tree over the first two of the entries. -/
def firstTwo : ReduceOrder := .ofTree (.node (.leaf (some 0)) (.leaf (some 1)))

-- A row of four products covers its site in the pairwise order, and not in a given tree over two
-- of them, which reads the four by its fallback with the start value twice. Its sums start from
-- zero, so `Op.check` takes both.
#guard (Op.linear (lead := []) (inDim := 4) (outDim := 1) .pairwise).checkCovers.isOk
#guard !(Op.linear (lead := []) (inDim := 4) (outDim := 1) firstTwo).checkCovers.isOk
#guard (Op.linear (lead := []) (inDim := 4) (outDim := 1) firstTwo).check.isOk

/-! ## Records -/

#guard Op.encode ⟨_, _, Op.linear (lead := [6]) (inDim := 8) (outDim := 4)⟩ ==
  ⟨21, "linear", [.shape [6], .nat 8, .nat 4]⟩
#guard Op.encode ⟨_, _, Op.linear (lead := [6]) (inDim := 8) (outDim := 4) .pairwise⟩ ==
  ⟨21, "linear", [.shape [6], .nat 8, .nat 4, .order .pairwise]⟩
-- A variance in another order writes the mean's order before it.
#guard Op.encode ⟨_, _, Op.layerNorm (lead := [2]) (normalized := [4]) (x := [2, 4]) rfl rfl rfl
    .leftFold .pairwise⟩ ==
  ⟨21, "layerNorm", [.nat 2, .nat 4, .shape [2], .shape [4], .order .leftFold, .order .pairwise]⟩
#guard (Op.decode ⟨21, "linear", [.shape [6], .nat 8, .nat 4, .order .pairwise]⟩).map Op.encode ==
  some ⟨21, "linear", [.shape [6], .nat 8, .nat 4, .order .pairwise]⟩
-- A record that writes the left fold reads back to the default.
#guard (Op.decode ⟨21, "linear", [.shape [6], .nat 8, .nat 4, .order .leftFold]⟩).map Op.encode ==
  some ⟨21, "linear", [.shape [6], .nat 8, .nat 4]⟩

/-! ## Statements in one order -/

section Normalization

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {order : ReduceOrder}
  (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)

include hassoc hcomm

example {sGamma sBeta : Shape} (x : Tensor α s) (dims : List (Fin s.rank)) (recenter : Bool)
    (gamma : Tensor α sGamma) (beta : Tensor α sBeta) {gammaDims : Fin sGamma.rank → Fin s.rank}
    (hGamma : sGamma.BroadcastDims s gammaDims) {betaDims : Fin sBeta.rank → Fin s.rank}
    (hBeta : sBeta.BroadcastDims s betaDims) (epsilon : α)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    Normalization.normalizedFibers x dims recenter gamma beta hGamma hBeta epsilon order =
      Normalization.normalizedFibers x dims recenter gamma beta hGamma hBeta epsilon .leftFold :=
  Normalization.normalizedFibers_eq_leftFold hassoc hcomm x dims recenter gamma beta hGamma hBeta
    epsilon (.inl hcov) (.inl hcov)

example (x : Tensor α s) (dims : List (Fin s.rank)) (gamma beta : Tensor α (s.selectAxes dims))
    (epsilon : α) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    layerNorm x dims gamma beta epsilon order = layerNorm x dims gamma beta epsilon .leftFold :=
  layerNorm_eq_leftFold hassoc hcomm x dims gamma beta epsilon (.inl hcov) (.inl hcov)

example (x : Tensor α s) (dim : Fin s.rank) (gamma beta : Tensor α [s.extent dim])
    (stats : BatchNorm.Stats α (s.extent dim)) (epsilon : α)
    (hcov : order.Covers (Shape.size (s.selectAxes (s.otherAxes [dim])))) :
    batchNorm x dim gamma beta stats epsilon order =
      batchNorm x dim gamma beta stats epsilon .leftFold :=
  batchNorm_eq_leftFold hassoc hcomm x dim gamma beta stats epsilon (.inl hcov) (.inl hcov)

example (x : Tensor α s) (dim : Fin s.rank) (groups : Nat) (gamma beta : Tensor α [s.extent dim])
    (hGroups : groups ∣ s.extent dim) (epsilon : α)
    (hcov : order.Covers (s.extent dim / groups * Shape.size (s.drop (dim.val + 1)))) :
    groupNorm x dim groups gamma beta hGroups epsilon order =
      groupNorm x dim groups gamma beta hGroups epsilon .leftFold :=
  groupNorm_eq_leftFold hassoc hcomm x dim groups gamma beta hGroups epsilon (.inl hcov)
    (.inl hcov)

example (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat)
    (rescale : Bool) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    var x dims keepdim correction order rescale =
      var x dims keepdim correction .leftFold rescale :=
  var_eq_leftFold hassoc hcomm x dims keepdim correction rescale (.inl hcov)

end Normalization

end TorchLeanTest.OpTable.Binders
