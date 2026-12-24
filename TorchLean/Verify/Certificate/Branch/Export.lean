/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Proof

/-!
# The bound system as arrays

`Compiled.toArrays` writes the system of a region for a program that searches for a proof: one that
bounds the same system finds slopes and multipliers for the very rows that the checker sums. The
program is not trusted, and neither are the arrays.

The arrays are little-endian 64-bit integers, one after another in the order of the header's
`"arrays"`, each with its length:

* `lo`, `hi`: the box of each unknown, in units of `2 ^ -box`;
* `kind`: the equation of each unknown (`System.kind`): 0 none, 1 affine, `j + 2` the ReLU of `j`;
* `start`, `key`, `mag`: the rows, entry `e` of unknown `k` from `start[k]` to `start[k + 1]` with
  the unknown `key[e] / 2`, the sign of `key[e] % 2` and the weight `mag[e]` over `2 ^ weight`;
* `constLo`, `constHi`: the constant of each row;
* `offsets`, `codes`: the codes of the entries of node `n`, from `offsets[n]` to `offsets[n + 1]`,
  `2 k` for unknown `k` and an odd number for a constant;
* `readOffsets`, `reads`: the nodes that node `n` reads, in order, from `readOffsets[n]` to
  `readOffsets[n + 1]`;
* `goalOffsets`, `goals`: the unknowns of the inequalities of each unsafe conjunction.

The header also gives the two scales, the node of the graph's output and, under `"errors"`, the
nodes that have no unknowns with the reason.
-/

@[expose] public section

namespace TorchLean.Certificate.Branch

open Lean (Json)

/-- The positions at which consecutive lists start, and the end of the last. -/
def offsetsOf {α : Type} (lists : Array (Array α)) : Array Nat :=
  lists.foldl (init := #[0]) fun offsets l => offsets.push (offsets.back! + l.size)

/-- The header and the arrays of the system of a graph over a region. -/
def Compiled.toArrays (C : Compiled) (graph : IR.Graph) : Json × ByteArray :=
  let S := C.builder.system
  let nodes := C.table.map fun
    | .ok t => t.tensor.toArray
    | .error _ => #[]
  let reads := graph.nodes.map fun
    | .op _ refs => refs.map (·.node)
    | _ => #[]
  let goals := C.goals.toArray
  let ofNat : Array Nat → Array Int := fun xs => xs.map Int.ofNat
  let arrays : List (String × Array Int) := [("lo", S.lo), ("hi", S.hi), ("kind", ofNat S.kind),
    ("start", ofNat S.start), ("key", ofNat S.key), ("mag", ofNat S.mag), ("constLo", S.constLo),
    ("constHi", S.constHi), ("offsets", ofNat (offsetsOf nodes)),
    ("codes", ofNat nodes.flatten), ("readOffsets", ofNat (offsetsOf reads)),
    ("reads", ofNat reads.flatten), ("goalOffsets", ofNat (offsetsOf goals)),
    ("goals", ofNat goals.flatten)]
  let errors := C.table.toList.zipIdx.filterMap fun
    | (.error e, i) => some (Json.arr #[Lean.toJson i, Json.str e])
    | _ => none
  (Json.mkObj [("box", C.builder.scale), ("weight", S.weightBits),
      ("output", (graph.outputs[0]?.map (·.node)).getD 0),
      ("errors", Json.arr errors.toArray),
      ("arrays", Json.arr (arrays.map fun (name, xs) =>
        Json.arr #[Json.str name, Lean.toJson xs.size]).toArray)],
    -- The word of an integer is its residue modulo `2 ^ 64`.
    arrays.foldl (fun out (_, xs) =>
      xs.foldl (fun out n => Bytes.pushUInt64LE out (Int64.ofInt n).toUInt64) out) .empty)

end TorchLean.Certificate.Branch
