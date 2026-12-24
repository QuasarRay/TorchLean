/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.OpKernel
public import TorchLean.CUDA.LibTorch.Broadcast
public import TorchLean.CUDA.LibTorch.Families

/-!
# CUDA entries of matrix products and contractions

The entries of `Op.matmul`, `Op.scaledMatmul` and `Op.contract`, each recorded as several nodes of
the CUDA tape around one batched product (`bmm`, the reproducible product or ATen's, with the scale
kept inside each contraction for `scaledMatmul`): `matmul` and `scaledMatmul` broadcast their batch
prefixes and view vectors as matrices (`matmulViews`), and `contraction` moves the batch, free and
contracted axes of each operand into place and views the operands as `[batch, rows, inner]` and
`[batch, inner, columns]`. Every product adds its terms in the order of the kernel it runs, not in
the left fold of the CPU rule, as the contracts say, except a `matmul` in any other order
(`fiberSums?`), whose entries add their products, each rounded once, in that order
(`orderedProduct`). `broadcastNode` is the broadcast
node that the products and the entry of `Op.broadcast` share.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch
namespace OpKernel

open Backend.LibTorch Coverage
open FloatLib.Numerics (ReductionTree)
open TorchLean.Tape (Node)

/-- Broadcast to `t` with the axes of `s` placed at `dims`, with a pullback that sums the cotangent
over the other axes natively. -/
@[inline] def broadcastNode {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (tape : Tape SomeBuffer) (name : String) (x : Nat) : Result (Node SomeBuffer) :=
  let inDims := s.toArray
  let outDims := t.toArray
  let axisMap := Broadcast.axisMap dims
  Tape.unary tape name x s t (fun x => Buffer.broadcastTo x inDims outDims axisMap)
    fun _x dLdy => Buffer.broadcastToBackward dLdy inDims outDims axisMap

/-- The sums of the fibers along one axis of a buffer, given its shape and the axis, one entry a
fiber, or `none` for a buffer they do not take. -/
abbrev FiberSums := Buffer → Array Nat → Nat → Option Buffer

/-- An item of the work list of `treeCode.go`: a subtree still to emit, or the combination of the
last two values. -/
inductive TreeWork (n : Nat) where
  /-- A subtree. -/
  | tree (t : ReductionTree (Option (Fin n)))
  /-- The combination of the last two values. -/
  | combine

/-- The weight of a work list, which each step of `treeCode.go` lowers: twice the size of each
subtree and one for each combination. -/
noncomputable def TreeWork.weight {n : Nat} : List (TreeWork n) → Nat
  | [] => 0
  | .tree t :: rest => 2 * sizeOf t + weight rest
  | .combine :: rest => 1 + weight rest

/-- `treeCode` from the program `code` so far, holding `height` values, at most `depth` so far,
with the work list still to emit. -/
def treeCode.go {n : Nat} (code : Array Nat) (height depth : Nat) :
    List (TreeWork n) → Array Nat × Nat
  | [] => (code, depth)
  | .combine :: rest => go (code.push 0) (height - 1) depth rest
  | .tree (.leaf none) :: rest => go (code.push 1) (height + 1) (max depth (height + 1)) rest
  | .tree (.leaf (some i)) :: rest =>
    go (code.push (i.val + 2)) (height + 1) (max depth (height + 1)) rest
  | .tree (.node l r) :: rest => go code height depth (.tree l :: .tree r :: .combine :: rest)
termination_by work => TreeWork.weight work
decreasing_by all_goals simp only [TreeWork.weight, ReductionTree.leaf.sizeOf_spec,
  ReductionTree.node.sizeOf_spec]; omega

/-- The post-order program of a reduction tree over `n` entries, for `Buffer.reduceTree`, and the
most values it holds at once: `1` pushes the start value, `i + 2` entry `i`, and `0` replaces the
last two values by their combination, the first on the left, as `ReductionTree.eval` combines a
node's subtrees. A work list in place of recursion keeps a deep tree, a long chain, off the
stack. -/
def treeCode {n : Nat} (tree : ReductionTree (Option (Fin n))) : Array Nat × Nat :=
  treeCode.go #[] 0 0 [.tree tree]

/-- The sums of the fibers in any order but the left fold as its tree's post-order program
(`treeCode`, `Buffer.reduceTree`), on native buffers. -/
private def treeSums (order : Tensor.ReduceOrder) : FiberSums := fun x shape axis => do
  let r := Families.RowShape.along shape axis
  let (code, depth) := treeCode (order.tree r.cols.toNat)
  let length ← Bytes.toUInt32? code.size
  let depth ← Bytes.toUInt32? depth
  guard (Buffer.format? x).isNone
  pure (Buffer.reduceTree x r.outer.toUInt32 r.cols.toUInt32 r.inner.toUInt32 code length depth)

/-- The sums of the fibers in the order `order`, on native buffers: in `pairwise` the native
balanced tree (`Buffer.reducePairwise`), in `blocked w` two generated kernels (`Families.reduce?`),
in `grid w c` the native grid passes (`Buffer.reduceGrid`), for blocks of up to `2 ^ 63` lanes, and
in every other order the order's tree over the fiber (`ReduceOrder.tree`) run as its post-order
program (`treeCode`, `Buffer.reduceTree`), one thread a fiber. Every combination is one of the
order's tree (`Tensor.ReduceOrder.fold`), so each sum has the rule's bits, whether or not torch is
told to be deterministic. The left fold has none: its sums and products are ATen's and the
reproducible product's (the left-fold arms of `OpKernel.table?`). -/
def fiberSums? : Tensor.ReduceOrder → Option FiberSums
  | .leftFold => none
  | .pairwise => some fun x shape axis =>
      let r := Families.RowShape.along shape axis
      if (Buffer.format? x).isNone then
        some (Buffer.reducePairwise x r.outer.toUInt32 r.cols.toUInt32 r.inner.toUInt32)
      else none
  | .blocked w => some fun x shape axis =>
      Families.reduce? x (Families.ScanShape.along shape axis 0 w false)
  | .grid w c =>
      let levels := Tensor.ReduceOrder.gridLevels w
      -- A pass over fewer than `2 ^ 32` values runs fewer than `2 ^ 32` blocks.
      if levels ≤ 63 then
        some fun x shape axis =>
          let r := Families.RowShape.along shape axis
          if (Buffer.format? x).isNone then
            some (Buffer.reduceGrid x r.outer.toUInt32 r.cols.toUInt32 r.inner.toUInt32
              levels.toUInt32 (min c (2 ^ 32)).toUInt64)
          else none
      else none
  | order => some (treeSums order)

/-- The batched product of `x`, `[batch, m, n]` or one matrix `[1, m, n]` (`sharedA`), and `y`,
`[batch, n, p]` or `[1, n, p]` (`sharedB`), each entry's `n` products, each rounded once, added by
`sums` along `n`: the products as one `[batch, m, n, p]` buffer, then its fibers along the third
axis. With no products every entry is `+0`. -/
private def orderedProduct (sums : FiberSums) (x y : Buffer) (batch m n p : Nat)
    (sharedA sharedB : Bool) : Result Buffer := do
  let some out := Bytes.toUInt32? (batch * m * p) | throw SomeBuffer.tooLarge
  if batch * m * n * p == 0 then return Buffer.zerosLike x out
  let some _ := Bytes.toUInt32? (batch * m * n * p) | throw SomeBuffer.tooLarge
  let shape := #[batch, m, n, p]
  let products := Buffer.broadcastBinary .mul x y #[if sharedB then 1 else batch, n, p] shape
    #[1, 0, 2, 3] (left := some (#[if sharedA then 1 else batch, m, n], #[1, 2, 3, 0]))
  match sums products shape 2 with
  | some z => pure z
  | none => throw "autograd: cuda: matmul: a product in this order runs on native buffers"

/-- The batched product of `[batch, m, n]` and `[batch, n, p]` buffers, with the scale kept inside
each contraction when there is one, by the reproducible product when `reproducible`, or without a
scale and with `sums?` the products added by its fiber sums (`orderedProduct`). A shared
operand (`sharedA`, `sharedB`) is one matrix, `[1, m, n]` or `[1, n, p]`, that every product reads
with no copy of it (`Buffer.bmmShared`); a scaled product has none. The pullbacks are the products
with the other operand transposed, scaled the same way, and the left (right) operand's cotangent is
then passed through `foldA` (`foldB`), which for a shared operand sums its `batch` matrices. -/
@[inline] private def bmm (reproducible : Bool) (batch m n p : Nat) (scale : Option Float)
    (sums? : Option FiberSums) (sharedA sharedB : Bool) (foldA foldB : Buffer → Buffer)
    (t : Tape SomeBuffer) (a b : Nat) : Result (Node SomeBuffer) := do
  let some b32 := Bytes.toUInt32? batch | throw SomeBuffer.tooLarge
  let some m32 := Bytes.toUInt32? m | throw SomeBuffer.tooLarge
  let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
  let some p32 := Bytes.toUInt32? p | throw SomeBuffer.tooLarge
  let σ₁ : Shape := .dim (if sharedA then 1 else batch) (.dim m (.dim n .scalar))
  let σ₂ : Shape := .dim (if sharedB then 1 else batch) (.dim n (.dim p .scalar))
  let τ : Shape := .dim batch (.dim m (.dim p .scalar))
  let product (x y : Buffer) (m n p : UInt32) (sharedX sharedY : Bool) (tX tY : UInt32) :=
    if sharedX || sharedY then Buffer.bmmShared reproducible x y b32 m n p sharedX sharedY tX tY
    else Buffer.bmm reproducible x y b32 m n p tX tY
  let pullA (_a b dLdy : Buffer) : Buffer := foldA <| match scale with
    | none => product dLdy b m32 p32 n32 false sharedB 0 1
    | some scale =>
      Buffer.scaledProductEach reproducible dLdy b b32 m32 p32 n32 scale (transposeB := true)
  let pullB (a _b dLdy : Buffer) : Buffer := foldB <| match scale with
    | none => product a dLdy n32 m32 p32 sharedA false 1 0
    | some scale =>
      Buffer.scaledProductEach reproducible a dLdy b32 n32 m32 p32 scale (transposeA := true)
  match scale, sums? with
  | none, some sums =>
    let y ← orderedProduct sums (← Tape.requireValue t a σ₁) (← Tape.requireValue t b σ₂)
      batch m n p sharedA sharedB
    Tape.binary t "bmm" a b σ₁ σ₂ τ (fun _ _ => y) pullA pullB
  | _, _ =>
    Tape.binary t "bmm" a b σ₁ σ₂ τ
      (fun a b => match scale with
        | none => product a b m32 n32 p32 sharedA sharedB 0 0
        | some scale => Buffer.scaledProductEach reproducible a b b32 m32 n32 p32 scale)
      pullA pullB

/-- Operand `x`, of shape `lead ++ inner`, as the product reads it broadcast to `batch ++ inner`:
the node, its shape, whether it is one matrix that every product reads, and the map of its cotangent
from the product. When `lead` has as many entries as `batch`, the broadcast copies each word once
and in order (its axis map is monotone), so `x` already holds its words and is returned with its own
shape, without a node, and its cotangent is the product's. When `lead` has one entry and
`shareable`, `x` is one matrix that every product reads, with no node and no copy, and its
cotangent, a matrix for each product, is summed by the broadcast's pullback. Otherwise the broadcast
is recorded, a copy. -/
private def matmulProgram.broadcastOperand {lead batch : Shape} (inner : Shape) (shareable : Bool)
    (cb : Shape.CanBroadcastTo lead batch) (x : Nat) :
    Recording (Nat × Shape × Bool × (Buffer → Buffer)) :=
  let dims := (Shape.CanBroadcastTo.concat_right inner cb).dims
  if lead.size == batch.size then pure (x, lead ++ inner, false, id)
  else if shareable && lead.size == 1 then
    pure (x, lead ++ inner, true, fun g =>
      Buffer.broadcastToBackward g (lead ++ inner).toArray (batch ++ inner).toArray
        (Broadcast.axisMap dims))
  else do
    let y ← Recording.append (broadcastNode dims · "broadcastTo" x)
    pure (y, batch ++ inner, false, id)

/-- The broadcast matrix product as at most six recorded nodes: each operand broadcast to the
common batch prefix when that expands it and it is not one matrix that every product reads
(`matmulProgram.broadcastOperand`; a scaled product reads none so), both viewed as
`[batch.size, rows, cols]`, or `[1, rows, cols]` for one matrix, the batched product, and the view
back to `batch ++ [m, p]`. -/
private def matmulProgram {batchA batchB batch : Shape} {m n p : Nat} (reproducible : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float)
    (sums? : Option FiberSums) (a b : Nat) : Recording Nat := do
  let (commonA, shapeA, sharedA, foldA) ←
    matmulProgram.broadcastOperand [m, n] scale.isNone broadcastA a
  let (commonB, shapeB, sharedB, foldB) ←
    matmulProgram.broadcastOperand [n, p] scale.isNone broadcastB b
  let flatA ← Recording.append
    (reshapeNode shapeA [if sharedA then 1 else batch.size, m, n] · "reshape" commonA)
  let flatB ← Recording.append
    (reshapeNode shapeB [if sharedB then 1 else batch.size, n, p] · "reshape" commonB)
  let flatOut ← Recording.append
    (bmm reproducible batch.size m n p scale sums? sharedA sharedB foldA foldB · flatA flatB)
  Recording.append (reshapeNode [batch.size, m, p] (batch ++ [m, p]) · "reshape" flatOut)

/-- `matmulProgram` with vector operands, as `Op.matmul`'s rule reads them: a left vector (`lv`)
viewed as a one-row matrix and a right vector (`rv`) as a one-column matrix, the program, and the
result viewed without the axis of each vector. Two matrices get the program alone. -/
private def matmulViews {batchA batchB batch : Shape} {m n p : Nat} (reproducible lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float)
    (sums? : Option FiberSums) (a b : Nat) : Recording Nat := do
  let a ← if lv then
      Recording.append (reshapeNode (Shape.matmulLeft lv batchA m n) (batchA ++ [m, n]) ·
        "reshape" a)
    else pure a
  let b ← if rv then
      Recording.append (reshapeNode (Shape.matmulRight rv batchB n p) (batchB ++ [n, p]) ·
        "reshape" b)
    else pure b
  let c ← matmulProgram (m := m) (n := n) (p := p) reproducible broadcastA broadcastB scale sums?
    a b
  if lv || rv then
    Recording.append (reshapeNode (batch ++ [m, p]) (Shape.matmulOut lv rv batch m p) ·
      "reshape" c)
  else pure c

/-- The entry of `Op.matmul` in the order `order`: `matmulViews` without a scale, the batched
product of the reproducible product or ATen's, or in an order the fiber sums take (`fiberSums?`)
each entry's products added in that order (`orderedProduct`), which its contract then names. The
pullbacks are the batched products either way. -/
def matmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : Tensor.ReduceOrder := .leftFold) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p)]
      [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "matmul" (full "TorchLeanTest.CUDA.Parity")
      ("Matrix products agree with the row-major runtime contract; outside the left fold each " ++
        "entry adds its products in the operator's order.")
      "Backward products are checked through autograd/runtime parity."
      .torchLeanTape
      (match order with
        | .leftFold => .implementationDefined
        | order => .fixed order)) fun reproducible _ (a, b, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB none
      (fiberSums? order) a b

/-- `matmul` with the frozen scale kept inside each contraction (`Buffer.scaledProductEach`) and
conservative range recovery from the original operands, decided for each matrix of the batch: a
flagged matrix is recomputed exactly and rounded once on the device, with no device
synchronization. Neither this execution path nor its VJP promises a fixed-left accumulation
schedule. -/
def scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p),
        .frozen []] [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "scaled_matmul" (full "TorchLeanTest.CUDA.Parity")
      "ATen evaluates scaled matrix products; flagged range loss is recovered exactly on device."
      "TorchLean records scaled matrix cotangents with the same range-recovery boundary."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, scale, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB
      (some scale.item) none a b


/-- The node of `x`, of shape `s`, with its axes moved: output axis `j` of shape `out` is the axis
`axisMap[j] - 1` of `x` (`Buffer.broadcastTo` with nothing to expand, a copy), and the cotangent
moved back. -/
private def moveNode (s out : Shape) (axisMap : Array Nat) (t : Tape SomeBuffer) (name : String)
    (x : Nat) : Result (Node SomeBuffer) :=
  Tape.unary t name x s out (fun x => Buffer.broadcastTo x s.toArray out.toArray axisMap)
    fun _x dLdy => Buffer.broadcastToBackward dLdy s.toArray out.toArray axisMap

/-- The entry of `Op.contract dims batchDims` at the left fold, its order when none is asked for
(the table offers no entry at another), as five nodes: the left operand's axes moved to the
batch axes, its free axes and its contracted axes, in that order, the right operand's to the batch
axes, its contracted axes and its free axes, both viewed as `[batch, rows, inner]` and
`[batch, inner, columns]`, the batched product, and its view as the output, whose axes are the batch
axes, then the free axes of each operand (`Shape.contract`). The pullbacks are those of the nodes:
the products of the cotangent with the other operand, moved back. -/
def contraction {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank)) :
    OpKernel [.value s, .value t] [.value (s.contract t dims batchDims)] :=
  ofProducts (primitiveContract "contract" (full "TorchLeanTest.CUDA.Parity")
      "Contractions run as one batched product of the operands with their axes moved."
      "Both pullbacks are batched products of the cotangent with the other operand."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, ()) => do
    let batchX := batchDims.map (·.1.val)
    let batchY := batchDims.map (·.2.val)
    let innerX := dims.map (·.1.val)
    let innerY := dims.map (·.2.val)
    let freeX := (List.range s.rank).filter (· ∉ batchX ++ innerX)
    let freeY := (List.range t.rank).filter (· ∉ batchY ++ innerY)
    let extents (u : Shape) (axes : List Nat) : Shape := axes.map (u.getD · 0)
    -- Output axis `j` of a moved operand is its axis `order[j]` (`Broadcast.axisMap`'s encoding).
    let place (order : List Nat) : Array Nat := (order.map (· + 1)).toArray
    let orderX := batchX ++ freeX ++ innerX
    let orderY := batchY ++ innerY ++ freeY
    let movedX : Shape := extents s orderX
    let movedY : Shape := extents t orderY
    let batch := size (extents s batchX)
    let rows := size (extents s freeX)
    let inner := size (extents s innerX)
    let columns := size (extents t freeY)
    let x ← Recording.append (moveNode s movedX (place orderX) · "permute" a)
    let y ← Recording.append (moveNode t movedY (place orderY) · "permute" b)
    let x ← Recording.append (reshapeNode movedX [batch, rows, inner] · "reshape" x)
    let y ← Recording.append (reshapeNode movedY [batch, inner, columns] · "reshape" y)
    let product ← Recording.append
      (bmm reproducible batch rows inner columns none none false false id id · x y)
    Recording.append
      (reshapeNode [batch, rows, columns] (s.contract t dims batchDims) · "reshape" product)

end OpKernel
end LibTorch
end TorchLean
