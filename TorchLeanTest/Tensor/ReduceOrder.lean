/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Tensor.Reduce.Relational
public import TorchLean.Tensor.Layers.RealFFT
public meta import TorchLean.Tensor.Layers.RealFFT
public meta import TorchLean.Tensor.Reduce.ReduceOrder
public meta import TorchLean.Tensor.Reduce.Relational
public meta import TorchLean.Tensor.Tactic.ReduceOrder

/-!
# Reduction orders

Compiled code runs `Tensor.ReduceOrder.fold` through `foldImpl`, which prepares the schedules of
an inner order once for each length of the blocks or lanes. With a step that writes its operands
in brackets, the folds of `ofTree` orders inside `split`, `stride` and `reverse`, over counts
whose blocks and lanes have two lengths, are the bracketings of their trees written out by hand,
and at every count up to 40 the fold of each of six composed orders and four grids is the
evaluation of its tree. The grids' trees are written out by hand at one, three and five entries,
the CUDA sum's (`cudaTree`) has depth `18` over 4099 entries and `13` without its start leaves (the
exponent of its rounding bound from zero, `pruneDepth`, the pairwise tree's, against `4098` for the
left fold), and on the binary32 entries `2^26, 1, -2^26` it sums to `1` where the left fold gives
`0`.
`#reduce_order` and `reduce_order` give the depth of `split 1000000 leftFold leftFold` over 65537
entries, a left chain of depth 65537, and the start leaves of a tree with the start value at two
leaves, by folds of the orders.

`pairwise` adds the start value at the root to the balanced tree over the entries. On the binary32
input of the summation card over 1,024 entries whose tree the old pairwise order missed by a level,
its sum from zero is within the bound of depth `⌈log₂ 1024⌉ = 10`, and the DC bin of `Tensor.rfft`,
which sums its row in that order, is the correctly rounded `1 + 63 d` over the row `1, d, …, d` of
64 entries, where a left fold stays at `1`.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.ReduceOrder
open TorchLean.Tensor.ReduceOrder
open FloatLib.Numerics (ReductionTree)

/-- The tree that adds entry `1` and then entry `0`. -/
def swap : ReductionTree (Option Nat) := .node (.leaf (some 1)) (.leaf (some 0))

/-- A tree over entries `0` and `1` with the start value at two leaves. -/
def twoStarts : ReductionTree (Option Nat) :=
  .node (.node (.leaf none) (.leaf (some 1))) (.node (.leaf (some 0)) (.leaf none))

/-- The fold of `order` over `n` entries with a step that brackets its operands, `s` the start
value and `xᵢ` entry `i`. -/
def bracket (order : TorchLean.Tensor.ReduceOrder) (n : Nat) : String :=
  order.fold n (fun a b => s!"({a} ∘ {b})") "s" fun i => s!"x{i.val}"

/-- The tree of `order` over `n` entries evaluated with the step and the leaves of `bracket`. -/
def bracketTree (order : TorchLean.Tensor.ReduceOrder) (n : Nat) : String :=
  (order.tree n).eval (fun a b => s!"({a} ∘ {b})") (·.elim "s" fun i => s!"x{i.val}")

-- Blocks `x0, x1`, `x2, x3` and `x4`, each read by `swap`.
#guard bracket (split 2 (ofTree swap) leftFold) 5 == "(((s ∘ (x1 ∘ x0)) ∘ (x3 ∘ x2)) ∘ x4)"
-- Lanes `x0, x2, x4` and `x1, x3`: over 3 positions `swap` misses one, so the first lane is a
-- left chain.
#guard bracket (stride 2 (ofTree swap) leftFold) 5 == "((s ∘ ((x0 ∘ x2) ∘ x4)) ∘ (x3 ∘ x1))"
#guard bracket (reverse (split 2 (ofTree swap) leftFold)) 5 ==
  "(((s ∘ (x3 ∘ x4)) ∘ (x1 ∘ x2)) ∘ x0)"
#guard bracket (ofTree twoStarts) 2 == "((s ∘ x1) ∘ (x0 ∘ s))"
-- Blocks of 4, 4 and 3 entries, lanes of 2, 2 and 1, and `halving` over the start value and the
-- three blocks.
#guard bracket (split 4 (stride 2 (ofTree swap) pairwise) halving) 11 ==
  "((s ∘ ((x6 ∘ x4) ∘ (x7 ∘ x5))) ∘ (((x2 ∘ x0) ∘ (x3 ∘ x1)) ∘ ((x10 ∘ x8) ∘ x9)))"

-- The grid of two lanes a block: over one entry a lane past it keeps the start value; over three, a
-- pass of two blocks, then a pass over the two block results, each lane from the start value.
#guard bracket (grid 2 65535) 1 == "((s ∘ x0) ∘ s)"
#guard bracket (grid 2 65535) 3 == "((s ∘ ((s ∘ x0) ∘ (s ∘ x1))) ∘ (s ∘ ((s ∘ x2) ∘ s)))"
-- One block a pass: the lanes `x0, x2, x4` and `x1, x3`, one stride apart.
#guard bracket (grid 2 1) 5 == "((((s ∘ x0) ∘ x2) ∘ x4) ∘ ((s ∘ x1) ∘ x3))"
-- The CUDA sum over `4099` entries: two passes of a lane step and eight halvings.
#guard (cudaTree.tree 4099).depth == 18 && cudaTree.depthBound 4099 == 18
#guard cudaTree.isCover 0 && !cudaTree.isCover 1
#guard [0, 1, 255, 256, 257, 600].all fun n => bracket cudaTree n == bracketTree cudaTree n

-- Without its start leaves the CUDA sum's tree over 4099 entries is as deep as the balanced tree,
-- 13 against 4098 for the left fold, so its rounding bound from zero is the pairwise one.
#guard cudaTree.pruneDepth 4099 == 13 && gridPruneDepth 256 65535 4099 == 13
#guard leftFold.pruneDepth 4099 == 4098 && pairwise.pruneDepth 4099 == 13
#guard (List.range 70).all fun n =>
  (grid 2 3).pruneDepth n ≤ gridPruneDepth 2 3 n && (grid 2 3).pruneDepth n ≤ n - 1

example (n : Nat) : leftFold.pruneDepth n ≤ n - 1 := pruneDepth_le leftFold n
example (n : Nat) : pairwise.pruneDepth n = Nat.clog 2 n := pruneDepth_pairwise n

/-- The binary32 entries `2^26, 1, -2^26`. -/
def cancelling (i : Fin 3) : Float32 := #[67108864, 1, -67108864][i.val]!

-- The CUDA tree adds `2^26` and `-2^26` first, the left fold loses the `1` on `2^26`.
#guard (cudaTree.fold 3 (· + ·) (0 : Float32) cancelling).toBits == (1 : Float32).toBits
#guard (leftFold.fold 3 (· + ·) (0 : Float32) cancelling).toBits == (0 : Float32).toBits

#guard (List.range 41).all fun n =>
  [grid 2 65535, grid 4 3, grid 3 2, grid 0 0, split 3 (ofTree swap) leftFold,
    stride 4 (ofTree swap) pairwise,
    split 5 (stride 2 leftFold (ofTree swap)) halving, reverse (split 3 (ofTree swap) leftFold),
    ofTree twoStarts, split 4 (reverse (ofTree swap)) (stride 3 halving (ofTree twoStarts))].all
    fun order => bracket order n == bracketTree order n

/--
info: (split 1000000 leftFold leftFold) over 65537 entries
tree: 65538 leaves, shown up to 33
depth: 65537, depthBound: 1000000
covers: yes
(1 + u)^65537 - 1, rounded up:
  binary16 (u = 2^-11): 7.84e13
  bfloat16 (u = 2^-8): 9.22e110
  binary32 (u = 2^-24): 3.92e-3
  binary64 (u = 2^-53): 7.28e-12
-/
#guard_msgs in
#reduce_order (split 1000000 leftFold leftFold) 65537

/--
info: (ofTree twoStarts) over 2 entries
tree: ((s ∘ x₁) ∘ (x₀ ∘ s))
depth: 2, depthBound: 2
covers: no, the start value is a leaf 2 times
(1 + u)^2 - 1, rounded up:
  binary16 (u = 2^-11): 9.77e-4
  bfloat16 (u = 2^-8): 7.83e-3
  binary32 (u = 2^-24): 1.20e-7
  binary64 (u = 2^-53): 2.23e-16
-/
#guard_msgs in
#reduce_order (ofTree twoStarts) 2

/--
error: reduce_order: the tree of split 1000000 leftFold leftFold over 65537 entries has depth
65537, above 65536
-/
#guard_msgs (whitespace := lax) in
example : ((split 1000000 leftFold leftFold).tree 65537).depth ≤ 65536 := by
  reduce_order

/--
error: reduce_order: ofTree twoStarts does not cover 2 entries: its tree has the start value as a
leaf 2 times
-/
#guard_msgs (whitespace := lax) in
example : (ofTree twoStarts).Covers 2 := by
  reduce_order

/-! ## The pairwise order -/

#guard bracket pairwise 3 == "(s ∘ (x0 ∘ (x1 ∘ x2)))"
#guard bracket pairwise 4 == "(s ∘ ((x0 ∘ x1) ∘ (x2 ∘ x3)))"

/-- The binary32 entries of the summation card's attainment case over 1,024 entries: `1` at entry
`1022`, `2⁻²⁴` at the entries `0, 511, 767, 895, 959, 991, 1007, 1015, 1019, 1021, 1023` and `0`
elsewhere. -/
def deepest (i : Fin 1024) : Float32 :=
  if i.val = 1022 then 1
  else if [0, 511, 767, 895, 959, 991, 1007, 1015, 1019, 1021, 1023].contains i.val then
    1 / 16777216
  else 0

-- `1 + 2⁻²³`: an error of `9u` against `1 + 11u`, within the `10u` of depth `⌈log₂ 1024⌉`
-- (`TorchLean.IEEE754.abs_fold_pairwise_sub_sum_le`); the old tree's `1` was `11u` off.
#guard (pairwise.fold 1024 (· + ·) (0 : Float32) deepest).toBits == 0x3F800001

/-- The row `1, d, …, d` of `n` binary32 entries, `d = 2⁻²⁴ - 2⁻⁴⁸` the largest value below
`2⁻²⁴`. -/
def swamped (n : Nat) : TorchLean.Tensor Float32 [1, n] :=
  TorchLean.Tensor.ofCoordFn fun c => if c.2.1.val = 0 then 1 else Float32.ofBits 0x337FFFFF

-- The DC bin over 64 entries: `1 + 31 · 2⁻²³`, the exact `1 + 63 d` rounded.
#guard (TorchLean.Tensor.rfft (swamped 64) ⟨1, Nat.one_lt_two⟩ 64
  (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ())).toBits == 0x3F80001F

end TorchLeanTest.Tensor.ReduceOrder
