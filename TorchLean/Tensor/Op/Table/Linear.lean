/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.RuleLemmas

/-!
# Equation lemmas of the linear algebra operators

Each lemma here states one arm of `Op.rule?` for `linear`, `matmul`, `scaledMatmul`, `contract` or a
real Fourier transform (`rfft`, `irfft`).

The lemmas that restate an arm as it is are declared by `rule_lemmas`
(`TorchLean.Tensor.Op.RuleLemmas`), which reads each statement from the arm and proves it by `rfl`.
The closed form `Op.rule?_matmul_matrix`, and `Op.rule?_linear_isSome` and
`Op.rule?_linear_forward`, are proved here.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

rule_lemmas
  /-- The rule of `Op.linear` at every leading shape: the affine map at every leading index and its
  gradients `Linear.batchBackwardWeight`, `Linear.batchBackwardBias` and
  `Linear.batchBackwardInput`. At `lead = []` the forward value is `Linear.forward` and the bias
  gradient is the cotangent. -/
  | linear [Op.Capabilities α] {lead : Shape} {inDim outDim : Nat}
      (order : ReduceOrder := .leftFold) :
      Op.linear (lead := lead) (inDim := inDim) (outDim := outDim) order
  /-- The rule of `Op.matmul` in the order `order`. -/
  | matmul [Op.Capabilities α] {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
      (hl : lv = true → m = 1) (hr : rv = true → p = 1)
      (broadcastA : Shape.CanBroadcastTo batchA batch)
      (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder := .leftFold) :
      Op.matmul (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order
  /-- The rule of `Op.scaledMatmul` in the order `order`: the forward is `Attention.scaledMatmul` in
  that order, the pullback and the tangent are those of the left fold. -/
  | scaledMatmul [Op.Capabilities α] {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
      (hl : lv = true → m = 1) (hr : rv = true → p = 1)
      (broadcastA : Shape.CanBroadcastTo batchA batch)
      (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder := .leftFold) :
      Op.scaledMatmul (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order
  /-- The rule of `Op.contract` in the order `order`. -/
  | contract [Op.Capabilities α] {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank))
      (h : Shape.ContractValid s t dims batchDims) (order : ReduceOrder := .leftFold) :
      Op.contract dims batchDims h order
  | rfft [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n) :
      Op.rfft dim n hn
  | irfft [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n) :
      Op.irfft dim n hn

/-- `Op.linear` has a rule at every leading shape and every order. -/
theorem rule?_linear_isSome [Op.Capabilities α] {lead : Shape} {inDim outDim : Nat}
    (order : ReduceOrder := .leftFold) :
    ((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim) order).rule? (α := α)).isSome :=
  rfl

/-- At every leading shape and every order the forward value of `Op.linear` is
`Linear.batchForward` in that order. -/
theorem rule?_linear_forward [Op.Capabilities α] {lead : Shape} {inDim outDim : Nat}
    {order : ReduceOrder}
    (h : ((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim) order).rule?
      (α := α)).isSome)
    (W : Tensor α [outDim, inDim]) (b : Tensor α [outDim]) (x : Tensor α (lead ++ [inDim])) :
    (((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim) order).rule? (α := α)).get
        h).forward (W, b, x, ()) =
      (Linear.batchForward lead { weight := W, bias := b } x order, ()) :=
  rfl

/-- The rule of `Op.matmul` with matrix operands, in the order `order`. -/
theorem rule?_matmul_matrix [Op.Capabilities α] {batchA batchB batch : Shape} {m n p : Nat}
    (hl : false = true → m = 1) (hr : false = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder := .leftFold) :
    (Op.matmul (m := m) (n := n) (p := p) false false hl hr broadcastA broadcastB order).rule?
      (α := α) = some
      { forward := fun xs => (Tensor.batchMatmul broadcastA broadcastB xs.1 xs.2.1 order, ())
        backward := fun xs g =>
          let gradients := Tensor.batchMatmulBackward broadcastA broadcastB xs.1 xs.2.1 g.1
          (gradients.1, gradients.2, ())
        jvp? := some fun xs dxs =>
          (Tensor.batchMatmul broadcastA broadcastB dxs.1 xs.2.1 order +
            Tensor.batchMatmul broadcastA broadcastB xs.1 dxs.2.1 order, ()) } :=
  rule?_matmul false false hl hr broadcastA broadcastB order

end Op

end TorchLean
