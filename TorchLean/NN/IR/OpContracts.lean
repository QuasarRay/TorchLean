/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Attr
public import TorchLean.NN.IR.MatmulLayout
public import TorchLean.Tensor.Conversion
public import TorchLean.Tensor.Layers.Pooling
public import TorchLean.Tensor.Shape.Broadcast

/-!
# Operation Contracts

Shape helpers used by the model recorder and the bound passes: slice dimensions and matrix-product
layout. The registered operators carry their other shape conditions in their types, and
`Op.decode` checks the corresponding wire attributes.
`TorchLean.NN.IR.Record` uses these helpers. `inferMatmulDims` is the matrix-product shape rule
of PyTorch and NumPy as an `IR.MatmulDims` decomposition, the layout the CROWN matrix-product rules
read off an `Op.matmul`; the Python captures read the record off the operand and result shapes,
and the private test suite checks their results against `inferMatmulOutShape`.
-/

@[expose] public section

open TorchLean.Shape (rank)

namespace TorchLean.IR

/-!
## Generic contract helpers

The helpers in this section live outside any one user, so they can be reused without an import
cycle.
-/

/-- Infer vector promotion and trailing-axis batch broadcasting for non-scalar operands. -/
@[simp] def inferMatmulDims (a b : Shape) : Except String MatmulDims :=
  match a.reverse, b.reverse with
  | n :: m :: leadingRev, p :: n' :: leadingRev' =>
      if _hLeading : leadingRev = leadingRev' then
        if _hInner : n = n' then
          pure
            { leading := leadingRev.reverse
              rows := m, inner := n, cols := p
              leftShape := a, rightShape := b }
        else
          throw s!"matmul: inner dims mismatch: {n} vs {n'}"
      else if n = n' then
        match Shape.broadcastRev? leadingRev leadingRev' with
        | some batch =>
            pure
              { leading := batch.reverse
                rows := m, inner := n, cols := p
                leftShape := a, rightShape := b
                leftLeading := leadingRev.reverse
                rightLeading := leadingRev'.reverse }
        | none =>
            throw s!"matmul: incompatible batch dimensions {leadingRev.reverse} and \
              {leadingRev'.reverse}"
      else
        throw s!"matmul: inner dims mismatch: {n} vs {n'}"
  | [n], p :: n' :: leadingRev =>
      if n = n' then
        pure
          { leading := leadingRev.reverse
            rows := 1, inner := n, cols := p
            leftShape := a, rightShape := b, leftLeading := .scalar, leftVector := true }
      else throw s!"matmul: inner dims mismatch: {n} vs {n'}"
  | n :: m :: leadingRev, [n'] =>
      if n = n' then
        pure
          { leading := leadingRev.reverse
            rows := m, inner := n, cols := 1
            leftShape := a, rightShape := b, rightLeading := .scalar, rightVector := true }
      else throw s!"matmul: inner dims mismatch: {n} vs {n'}"
  | [n], [n'] =>
      if n = n' then
        pure
          { leading := .scalar, rows := 1, inner := n, cols := 1
            leftShape := a, rightShape := b, leftVector := true, rightVector := true }
      else throw s!"matmul: inner dims mismatch: {n} vs {n'}"
  | _, _ =>
      throw s!"matmul: expected non-scalar inputs, got {repr a} and {repr b}"

/-- Infer the output shape for `matmul` from the two parent shapes (see `inferMatmulDims`). -/
def inferMatmulOutShape (a b : Shape) : Except String Shape :=
  (inferMatmulDims a b).map MatmulDims.outShape

/-- The distinct dimensions of `s` named by `dims`, in their order. -/
def dimsOf (tag : String) (s : Shape) (dims : Array Nat) : Except String (List (Fin s.rank)) :=
  match s.axes? (dims.map Int.ofNat) with
  | some ds => .ok ds
  | none => .error s!"{tag}: {dims} are not distinct dimensions of {repr s}"

/-- The dimensions `dimsOf` accepts are distinct. -/
theorem nodup_of_dimsOf {tag : String} {s : Shape} {dims : Array Nat}
    {ds : List (Fin s.rank)} (h : dimsOf tag s dims = .ok ds) : ds.Nodup := by
  unfold dimsOf at h
  split at h
  · cases h
    exact Shape.nodup_of_axes?_eq_some ‹_›
  · cases h

/-!
## General data movement
-/

/-- The dimensions of a slice, checked by `Shape.SliceValid`: distinct, one start, stop and
step each, every stop at most its extent and every step positive. -/
def sliceDims (s : Shape) (dims starts stops steps : Array Nat) :
    Except String {ds : List (Fin s.rank) //
      Shape.SliceValid s ds starts.toList stops.toList steps.toList} := do
  let ds ← dimsOf "slice" s dims
  if h : Shape.SliceValid s ds starts.toList stops.toList steps.toList then pure ⟨ds, h⟩
  else throw s!"slice: invalid starts {starts}, stops {stops}, steps {steps} at dimensions \
    {dims} of {repr s}"

end TorchLean.IR
