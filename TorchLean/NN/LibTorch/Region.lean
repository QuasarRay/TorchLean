/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.CUDA.LibTorch.Families
public import TorchLean.NN.IR.Fuse.Composite

/-!
# Composites of the tape as one kernel

`Region.family` makes a graph of primitives with one output (`IR.Graph.entry?`) a kernel family
(`Families.Family`): at each value of its parameters one direct-read kernel, one thread per output
entry, whose expression computes the graph's output (`IR.Graph.entry?_sound`). The native code keeps
the kernel of each parameter, so the graph is built and planned once per shape.

* `Buffer.layerNormBackward`: the pullback of layer normalization from the values its forward
  keeps, with the entries of its input gradient one kernel (`rowDifferential`,
  `IR.rowDifferentialGraph_sound`).
-/

public section

namespace TorchLean.LibTorch

open Kernel

/-- The kernel family `name` of the graph `graph p` of value inputs and one output, at each `p`:
the program of the output's entry over the graph's inputs in order (`IR.Graph.entry?`), one thread
per entry. Two parameters with one `key` have one graph. Where the graph has no such entry the
family holds no kernel and its launch is refused: its inputs then need no scalar, and the bound
analysis admits no read. -/
def Region.family {π : Type} (name : String) (key : π → String) (graph : π → IR.Graph) :
    Families.Family π where
  name := name
  key := key
  float32 p := program (graph p)
  float64 p := program (graph p)
  count p := ((graph p).entry? (α := Float32)).elim 1 (·.1.size)
  need p := if ((graph p).entry? (α := Float32)).isSome then
      (graph p).nodes.filterMap fun
        | .input _ port => some port.shape.size.toUInt64
        | _ => none
    else #[]
where
  /-- The program of the output's entry, a read of input `0` where there is none. -/
  program {α : Type} [Storage α] [Context α] [Op.Capabilities α] [Scalar α] (g : IR.Graph) :
      Program α :=
    .ofExpression inferInstance ((g.entry?).elim (IR.Fuse.operand 0) (·.2))

/-- The entries of `Normalization.rowDifferential` on `[rows, cols]` rows, from its operand, the
normalized rows, the inverse standard deviations and the row means it takes, one kernel
(`IR.rowDifferentialGraph`). -/
def rowDifferential : Families.Family (Nat × Nat) :=
  Region.family "row_differential" (fun p => s!"{p.1} {p.2}") fun p =>
    IR.rowDifferentialGraph p.1 p.2

/-- The pullback `LayerNorm.backward` of layer normalization over the columns of a row-major `(rows,
cols)` buffer, from the normalized rows and inverse standard deviations its forward keeps: `(dX,
dGamma, dBeta)` for the output gradient `dOut` and the scale `gamma`. Each sum is
`Buffer.reduceSumAxis`'s, the left fold with deterministic algorithms on, and each row mean divides
its sum once by `cols` (`Buffer.divCount`). The entries of `dX` are one kernel on native buffers
(`rowDifferential`); encoded ones raise the buffer operations' error. Both dimensions must be
positive. Only the gradients whose bit is set in `need` are computed (bit 0 for `dX`, 1 for
`dGamma`, 2 for `dBeta`, `LibTorch.Tape.mask`); another is an empty buffer. -/
def Buffer.layerNormBackward (dOut normalized invStd gamma : Buffer)
    (rows cols : UInt32) (need : UInt32 := 7) : Buffer × Buffer × Buffer :=
  let matrix := #[rows.toNat, cols.toNat]
  let when := fun (bit : UInt32) (gradient : Unit → Buffer) =>
    if need &&& bit == 0 then Buffer.zerosLike dOut 0 else gradient ()
  let dX := fun (_ : Unit) =>
    let d := Buffer.broadcastBinary .mul dOut gamma #[cols.toNat] matrix #[0, 1]
    let mean := fun x => Buffer.divCount (Buffer.reduceSumAxis x matrix 1) cols.toUInt64
    let m := mean d
    let q := mean (Buffer.mul d normalized)
    match rowDifferential.run (rows.toNat, cols.toNat) #[d, normalized, invStd, m, q] with
    | some #[y] => y
    | _ =>
      let onRows := fun op x v => Buffer.broadcastBinary op x v #[rows.toNat] matrix #[1, 0]
      onRows .mul (Buffer.sub (onRows .sub d m) (onRows .mul normalized q)) invStd
  (when 1 dX, when 2 fun _ => Buffer.reduceSumAxis (Buffer.mul dOut normalized) matrix 0,
    when 4 fun _ => Buffer.reduceSumAxis dOut matrix 0)

end TorchLean.LibTorch
