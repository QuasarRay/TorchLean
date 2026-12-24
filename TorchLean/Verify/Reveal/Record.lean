/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Basic

/-!
# Records of revealed orders

A revealed tree is a fact about one kernel on one build and device, so it is kept with what was
run. A `Record` holds the implementation, the library and its version, the device, the dtype, the
settings, the count of entries, the revealed tree over `0, …, count - 1` and the nodes of more than
two children. It is one line of text with tab-separated fields (`Record.render`), in the column
order of `Record.header`, with no framework or file format assumed.

## Example

```lean
import TorchLean.Verify.Reveal.Record

open TorchLean.Reveal

/-- The record of a kernel whose tree over four entries adds `0` and `1`, then `2` and `3`. -/
def r : Record :=
  { implementation := "pairs", library := "lean", version := "1", device := "cpu",
    dtype := "binary64", count := 4,
    tree := some (.node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3))) }

#eval IO.println Record.header
-- The line names the order `pairwise`, the first order of `Record.named` whose tree this is.
#eval IO.println r.render
```

## Contents

- `Record.order`: the revealed tree as a `ReduceOrder`, with the start value beside a shallowest
  leaf. A start value of zero leaves the sum of a fold unchanged, and a probe cannot see where it
  enters, so this is where the record puts it.
- `Record.covers`: whether that order reads the start value and each entry once
  (`ReduceOrder.isCover`) and the record has no node of more than two children: the premise of the
  error bounds of an ordered sum of binary additions, such as
  `TorchLean.IEEE754.abs_fold_add_sub_le`, and false when the bound does not apply.
- `Record.depth`: the depth of `order` over the count, the `d` of the bound
  `((1 + u) ^ d - 1) (|start| + Σ |xᵢ|)` of a fold in that order. It is the depth of the tree, or
  one more when every leaf is at one depth (`depth_withStart`). When `covers` is false no bound
  applies, and for a node of more than two children it is the depth of the binary chain written
  for that node, not a count of the kernel's steps.
- `Record.treeDepth`: the depth of the revealed tree, without the start value.
- `Record.leastDepth`: `⌈log₂ (count + 1)⌉`, the least depth of a tree over the start value and
  `count` entries (`ReductionTree.clog_le_depth`), the column `least`. The pairwise order, which
  adds the start value at the root, has depth `⌈log₂ count⌉ + 1` (`ReduceOrder.depth_pairwise`).
- `Record.isTreeOf o`: whether the tree is that of the order `o` at the record's count and the
  record has no node of more than two children, as `reveal_fold` gives it for a fold in the order
  `o` (`isTreeOf_of_reveal`).

The tree is written by `Record.renderTree`: pairs `(a b)` and chains `[a b c …]`, which stand for
`((a b) c) …`, with runs of leaves such as `0-31` for `0, 1, …, 31` and `0-120:8` for
`0, 8, …, 120`. The left fold over `n` entries is `[0-(n-1)]`. The column `order` names an order
of `Record.named` whose tree it is, such as `pairwise`, or is `-`. A node of more than two children
is in the tree as the chain of binary nodes that `reveal` writes for it, which is only a way to
print it: the record lists the node in `wide` as its first entry, its number of entries and its
number of children.

## Trust

A record is evidence, not proof. The bound of `Record.order` holds for a fold in that order, and a
native kernel was observed to act as one only on the probe inputs. Using a record's order in a
theorem about a kernel assumes that the kernel adds in that order on every input. The depth of a
record is that of the order it writes. A kernel may add zeros that no probe detects, such as the
padding of a block, so a kernel may run a deeper tree than its record shows; a fold in the record's
order has the same sum when those terms are zeros.

## References

- N. J. Higham, The accuracy of floating point summation, SIAM J. Sci. Comput. 14(4), 783-799,
  1993. https://doi.org/10.1137/0914050
- E. Hallman and I. C. F. Ipsen, Deterministic and probabilistic error bounds for floating point
  summation algorithms, arXiv:2107.01604. https://arxiv.org/abs/2107.01604
- P. Blanchard, N. J. Higham and T. Mary, A class of fast and accurate summation algorithms, SIAM
  J. Sci. Comput. 42(3), A1541-A1557, 2020. https://doi.org/10.1137/19M1257780
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal

/-- What was run: every field of a record but the count and what was revealed. Fields hold no tab
or newline, a setting holds no `,` and its name no `=`; `Record.render` turns those into spaces. -/
structure Info where
  /-- The function or kernel run, such as `sum` or `matmul`. -/
  implementation : String
  /-- The library or program that provides it. -/
  library : String
  /-- The version of the library. -/
  version : String
  /-- The device it ran on. -/
  device : String
  /-- The format of its inputs and results. -/
  dtype : String
  /-- Every other choice that may change the order: names with values. -/
  settings : List (String × String) := []
  deriving Repr, DecidableEq, Inhabited

/-- One revealed order: what was run, the count of entries, the tree over `0, …, count - 1` (`none`
for no entries), and the nodes of more than two children. -/
structure Record extends Info where
  /-- The number of entries. -/
  count : Nat
  /-- The revealed tree, in canonical form (`canon`). -/
  tree : Option (ReductionTree Nat)
  /-- The nodes of more than two children. -/
  wide : List (WideNode Nat) := []
  deriving Repr, DecidableEq

/-- The depth of a shallowest leaf. -/
def minDepth {ι : Type*} : ReductionTree ι → Nat
  | .leaf _ => 0
  | .node a b => min (minDepth a) (minDepth b) + 1

/-- The tree with a start leaf `none` added beside a shallowest leaf, so that its depth grows only
when every leaf is at one depth. -/
def withStart {ι : Type*} : ReductionTree ι → ReductionTree (Option ι)
  | .leaf i => .node (.leaf none) (.leaf (some i))
  | .node a b =>
    if minDepth a ≤ minDepth b then .node (withStart a) (b.map some)
    else .node (a.map some) (withStart b)

/-- `withStart t` has the leaves of `t` and the start leaf. -/
theorem leaves_withStart {ι : Type*} (t : ReductionTree ι) :
    (withStart t).leaves.Perm (none :: t.leaves.map some) := by
  induction t with
  | leaf i => simp [withStart, ReductionTree.leaves]
  | node a b ha hb =>
    rw [withStart]
    split
    · simp only [ReductionTree.leaves, ReductionTree.leaves_map, List.map_append]
      exact ha.append_right _
    · simp only [ReductionTree.leaves, ReductionTree.leaves_map, List.map_append]
      exact (hb.append_left _).trans List.perm_middle

/-- The canonical tree of `o` over `n` entries, without its start leaves. -/
def treeOf (o : ReduceOrder) (n : Nat) : Option (ReductionTree Nat) :=
  (ReduceOrder.prune id (o.tree n)).map fun t => canon (t.map Fin.val)

/-- The orders whose name a rendered record may give for its tree over `count` entries: the left
fold, the pairwise order, and blocks of each power of two from 2 to 4096 below `count`. -/
def Record.named (count : Nat) : List (String × ReduceOrder) :=
  [("leftFold", .leftFold), ("pairwise", .pairwise)] ++
    (((List.range 12).map fun k => 2 ^ (k + 1)).filter (· < count)).map fun w =>
      (s!"blocked {w}", .blocked w)

namespace Record

/-- The depth of `withStart t`: the depth of `t`, or one more when every leaf is at one depth. -/
theorem depth_withStart {ι : Type*} (t : ReductionTree ι) :
    (withStart t).depth = max t.depth (minDepth t + 1) := by
  induction t with
  | leaf i => rfl
  | node a b ha hb =>
    rw [withStart]
    split <;> simp only [ReductionTree.depth, ReductionTree.depth_map, minDepth, ha, hb] <;> omega

/-- The record of the result of `reveal` over `Fin n`. -/
def ofReveal (info : Info) (n : Nat)
    (result : Option (ReductionTree (Fin n) × List (WideNode (Fin n)))) : Record where
  toInfo := info
  count := n
  tree := result.map fun r => r.1.map Fin.val
  wide := (result.map (·.2)).getD [] |>.map fun w => ⟨w.first.val, w.size, w.arity⟩

/-- The revealed tree as an order: a start leaf beside a shallowest leaf (`withStart`). A node of
more than two children is in it as the chain of binary nodes that `reveal` writes for it. -/
def order (r : Record) : ReduceOrder :=
  .ofTree (r.tree.elim (.leaf none) withStart)

/-- Whether `order` reads the start value and each of the `count` entries once, and the record has
no node of more than two children: whether the error bounds of a fold of binary additions in
`order` apply. -/
def covers (r : Record) : Bool :=
  r.wide.isEmpty && r.order.isCover r.count

/-- The depth of `order` over `count` entries: the `d` of the error bounds of a fold in it, when
the record `covers` its count. -/
def depth (r : Record) : Nat :=
  (r.order.tree r.count).depth

/-- The depth of the revealed tree, without the start value; `0` without entries. -/
def treeDepth (r : Record) : Nat :=
  r.tree.elim 0 (·.depth)

/-- `⌈log₂ (count + 1)⌉`, the least depth of a tree over the start value and `count` entries
(`ReductionTree.clog_le_depth`). -/
def leastDepth (r : Record) : Nat :=
  Nat.clog 2 (r.count + 1)

/-- Whether the record has no node of more than two children and its tree is the canonical tree of
`o` over `count` entries. -/
def isTreeOf (r : Record) (o : ReduceOrder) : Bool :=
  r.wide.isEmpty && r.tree == treeOf o r.count

/-- The name in `named` of an order whose tree the record has. -/
def name? (r : Record) : Option String :=
  ((named r.count).find? fun (_, o) => r.isTreeOf o).map (·.1)

/-- The column names, tab-separated. -/
def header : String :=
  "implementation\tlibrary\tversion\tdevice\tdtype\tsettings\tcount\tdepth\ttreeDepth\tleast\t\
    covers\torder\ttree\twide"

/-- The left spine of a tree: `t₁, …, tₖ` with `t = (…((t₁ t₂) t₃) … tₖ)` and `t₁` a leaf. -/
def spine {ι : Type*} : ReductionTree ι → List (ReductionTree ι)
  | .leaf i => [.leaf i]
  | .node a b => spine a ++ [b]

end Record

end TorchLean.Reveal

end

/-! ## Text

The functions that write and read a record are public and their bodies are not exposed, so that
their helpers stay private. -/

public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Reveal.Record

private def clean (s : String) : String :=
  s.map fun c => if c = '\t' ∨ c = '\n' ∨ c = '\r' then ' ' else c

/-- The end of a run of leaves `last, last + step, …` at the start of `ts`, and what follows it. -/
private def renderTree.chainItems.runEnd (step last : Nat) :
    List (ReductionTree Nat) → Nat × List (ReductionTree Nat)
  | .leaf x :: ts => if x = last + step then runEnd step x ts else (last, .leaf x :: ts)
  | ts => (last, ts)

/-- The items of a chain, with each run of three or more leaves `i, i + s, …, j` written `i-j`
when `s = 1` and `i-j:s` otherwise. -/
private partial def renderTree.chainItems (tree : ReductionTree Nat → String) :
    List (ReductionTree Nat) → List String
  | .leaf a :: .leaf b :: .leaf c :: ts =>
    if a < b ∧ b - a = c - b then
      let (last, ts) := chainItems.runEnd (b - a) c ts
      (if b - a = 1 then s!"{a}-{last}" else s!"{a}-{last}:{b - a}") :: chainItems tree ts
    else toString a :: chainItems tree (.leaf b :: .leaf c :: ts)
  | t :: ts => tree t :: chainItems tree ts
  | [] => []

/-- A tree as text: a leaf as its number, a node whose left child is a leaf as the pair `(a b)`,
and any other node as the chain `[t₁ t₂ … tₖ]` of its left spine (`spine`), which is
`(…((t₁ t₂) t₃) … tₖ)`. In a chain, `i-j` stands for the leaves `i, i + 1, …, j` and `i-j:s` for
`i, i + s, …, j`, so the left fold over `n` entries is `[0-(n-1)]`. -/
partial def renderTree (t : ReductionTree Nat) : String :=
  match t, spine t with
  | .leaf i, _ => toString i
  | _, [a, b] => "(" ++ renderTree a ++ " " ++ renderTree b ++ ")"
  | _, ts => "[" ++ " ".intercalate (renderTree.chainItems renderTree ts) ++ "]"

private def render.settings.clean (s : String) : String :=
  (Record.clean s).map fun c => if c = ',' then ' ' else c

private def render.settings : List (String × String) → String
  | [] => "-"
  | s => ",".intercalate <| s.map fun (k, v) =>
    s!"{(settings.clean k).map fun c => if c = '=' then ' ' else c}={settings.clean v}"

/-- The record as one line of text, without a newline. -/
def render (r : Record) : String :=
  let wide := if r.wide.isEmpty then "-" else
    ",".intercalate <| r.wide.map fun w => s!"{w.first}:{w.size}:{w.arity}"
  "\t".intercalate [clean r.implementation, clean r.library, clean r.version, clean r.device,
    clean r.dtype, render.settings r.settings, toString r.count, toString r.depth,
    toString r.treeDepth, toString r.leastDepth, toString r.covers, r.name?.getD "-",
    (r.tree.map renderTree).getD "-", wide]

end TorchLean.Reveal.Record

end

/-! ## Records of folds -/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal

/-- The smallest leaf of a tree over `Fin n`, read as a natural number, is that of its values. -/
theorem minLeaf_map_val {n : Nat} (t : ReductionTree (Fin n)) :
    minLeaf (t.map Fin.val) = (minLeaf t).val := by
  induction t with
  | leaf i => rfl
  | node a b ha hb =>
    simp only [ReductionTree.map, minLeaf, ha, hb]
    exact (Fin.val_min _ _).symm

/-- Reading the leaves of a tree over `Fin n` as natural numbers commutes with `canon`. -/
theorem canon_map_val {n : Nat} (t : ReductionTree (Fin n)) :
    canon (t.map Fin.val) = (canon t).map Fin.val := by
  induction t with
  | leaf i => rfl
  | node a b ha hb =>
    by_cases h : minLeaf a ≤ minLeaf b <;>
      simp [ReductionTree.map, canon, minLeaf_map_val, Fin.val_fin_le, ha, hb, h]

/-- The record of the reveal of a fold in the order `o`, as `reveal_fold` gives it, has the tree of
`o`. -/
theorem isTreeOf_of_reveal (info : Info) (o : ReduceOrder) (n : Nat) :
    (Record.ofReveal info n ((ReduceOrder.prune id (o.tree n)).map fun t => (canon t, []))).isTreeOf
      o = true := by
  simp only [Record.isTreeOf, Record.ofReveal, treeOf, Option.map_map]
  cases ReduceOrder.prune id (o.tree n) with
  | none => rfl
  | some t => simp [canon_map_val]

end TorchLean.Reveal

end
