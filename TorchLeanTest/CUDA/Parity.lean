/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.List.Coords
public import TorchLean.NN.LibTorch.Generated
public import TorchLean.Verify.Run.Kernels
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Parity
public import TorchLeanTest.IR.Schema
public import TorchLeanTest.Harness.Runtime

/-!
# Every operator on CUDA against the CPU session

One sweep over the registered operators. Its cases are the sample records of the op schema
(`TorchLeanTest.IR.Schema.records`, one or two per constructor of `Op`) and `extra`, each as it is
and with each attribute form of its constructor set in it (`Harness.Parity.forms`, the choices of
`TorchLean.Roundoff.attributeChoices`); a record that `Op.decode` rejects names no operator at that
sample and is counted as such. Every case runs at binary64 and at binary32, and at binary16 and
bfloat16 where the capsule claims the same bits, on the edge values and on ordinary ones
(`Harness.Parity.edges`, `ordinary`), and where the same bits are claimed on values whose sums round
(`inexact`), recorded on a CPU session (the rule) and on a CUDA session for each CUDA capsule the
operator has: LibTorch's entry (`LibTorch.OpKernel.ofOp`) and the generated one
(`LibTorch.OpKernel.generated`), the other one refused. The outputs and, for each value output, the
gradient of every value input at a seed must agree (`Harness.Parity.Observed.difference`) within the
case's tolerance (`tolerance`). The gradients of a product in a declared order
(`reordersGradients`) are those of a sum in another order: they are compared within `budget` on the
finite fixtures and `inexactSums`, and not at all in the 16-bit formats, whose words `budget` does
not count:

* the same bits, any two NaNs equal, where the capsule's contract says it computes as the rule
  does: no function of the vendor math library in its notes, no reduction in an order of its own
  (`NumericalPolicy.reduction` is `notApplicable` or the left fold), and no accuracy entry of its
  operator (`Op.ulpsEntry`);
* within the words of the accuracy column (`Op.Ulps.window?`) where the operator has an entry:
  the native bound and the CUDA bound added, as each lies that far from the correctly rounded value;
* within `budget` words otherwise: a composition of vendor functions, or a reduction in another
  order, whose entries may also lie that many units in the last place of the output's largest
  magnitude apart (`Tolerance.scaled`), on finite inputs and positive frozen attributes
  (`finiteFixtures`).

The regressions of the hand-written operator checks the sweep replaces (`indexing`, `softmaxes`,
`clamps`, `poolClaims`, `dataOnly`, `elementwise`, `layers`) run on their own inputs and claim what
those checks claimed: the same bits, or, for the layers on small integers, the same values with a
zero of either sign for a zero.

A recording that fails on one session must fail on the other. Without a CUDA capsule an operator
is listed as such. CUDA reductions are deterministic while the sweep runs
(`LibTorch.setDeterministic`). With `TORCHLEAN_PARITY_LIST` set to a path, the sweep writes there
one line per case and capsule: the label, the result and the largest distance in words of the
values and of the gradients; with `TORCHLEAN_PARITY_SHOW` set, it prints both observations of each
disagreement whose label contains that text.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Parity

open TorchLean
open TorchLeanTest.Harness.Parity
open TorchLeanTest.Harness (expect)
open TorchLean.List (allCoords)
open FloatLib.Floats.Native (Half BFloat16)

/-- Values whose sums round, so that a sum in another order than the declared one differs. -/
def inexactSums : Fixture := { name := "inexact sums", values := inexact }

/-- The fixtures a generated case runs on: the edge values from two starts at every value and
frozen port, so that each value reaches every port of a small shape, and the ordinary values with
the positive constants at the frozen ports, the epsilons, slopes, bounds and probabilities, and
values whose sums round, so that a sum in another order than the declared one differs. -/
def fixtures : List Fixture :=
  [{ name := "edges", values := edges, frozen := edges },
    { name := "edges from 7", values := edges, frozen := edges, offset := 7 },
    { name := "ordinary", values := ordinary }, inexactSums]

/-- The finite edge values: `edges` without its infinities, its NaN and the value near binary64's
overflow. -/
def finiteEdges : Array Float := #[0, -0, 5e-324, -1e-40, 1.5, -0.75, 3, -2, 1e-46]

/-- The fixtures a generated case runs on when its capsule adds in an order of its own
(`reordersSums`): the finite edge values at the value ports, and the positive constants at the
frozen ones, an epsilon among them. Its order, and which of the terms the rule computes as zeros it
computes at all, decide whether an infinity or a NaN among its terms reaches a result and whether
a sum near the overflow threshold overflows, and a normalization by a vanishing variance with a
vanishing epsilon has no words left to compare. -/
def finiteFixtures : List Fixture :=
  [{ name := "finite edges", values := finiteEdges },
    { name := "finite edges from 5", values := finiteEdges, offset := 5 },
    { name := "ordinary", values := ordinary }]

/-- A record of the current version. -/
def record (tag : String) (fields : List Op.Wire.Field) : Op.Wire :=
  ⟨Op.Wire.formatVersion, tag, fields⟩

/-- The pooling windows of the old window-form checks, over two spatial axes: the spatial extents,
the kernel, the stride, the padding before and after, the dilation and ceil mode; and a dilated
window that holds padding only, whose maximum is `0`. -/
def poolWindows : List (List Nat × List Nat × List Nat × List Nat × List Nat × List Nat × Bool) :=
  [([5, 6], [3, 2], [2, 2], [1, 1], [1, 1], [1, 1], false),
    ([5, 6], [2, 3], [2, 2], [1, 1], [1, 1], [1, 1], true),
    ([6, 7], [2, 3], [1, 2], [1, 1], [1, 1], [2, 2], false),
    ([5, 6], [3, 3], [2, 1], [1, 0], [0, 1], [1, 1], false),
    ([6, 5], [3, 2], [2, 2], [0, 1], [1, 0], [2, 1], true),
    ([2, 5], [2, 2], [1, 1], [1, 1], [1, 1], [3, 1], false)]

/-- A pooling (a maximum, which the forms turn into the other reductions) and a smooth maximum
pooling of each window of `poolWindows`, over two channels behind no axis and behind one of two. -/
def pools : List Op.Wire := poolWindows.flatMap fun (spatial, k, st, lo, hi, d, ceil) =>
  [([] : List Nat), [2]].flatMap fun lead =>
    let unit := lead.map (fun _ => 1) ++ [1]
    let zero := lead.map (fun _ => 0) ++ [0]
    let window := [.nats (unit ++ k), .nats (unit ++ st), .nats (zero ++ lo), .nats (zero ++ hi),
      .nats (unit ++ d), .bool ceil]
    [record "pool" ([.shape (lead ++ 2 :: spatial), .nat 1] ++ window ++ [.order .leftFold]),
      record "smoothMaxPool" (.shape (lead ++ 2 :: spatial) :: window)]

/-- Records beyond the schema's samples, at the shapes and attributes of the hand-written CUDA
checks they replace: strided slices (steps of `2 ^ 32` and `2 ^ 63 - 1` too), padding (interior `2 ^
40` too), a concatenation of three inputs, cumulative sums and products along each axis in the left
fold and the orders `blocked 2` and `blocked 3` and along a fiber of 37 entries, which the scan
kernels cut into chunks, `rsqrt`, sums and means along each axis, each two axes, listed in either
order, no axis and every axis in the orders `pairwise`, `blocked 2`, `blocked 3`, `grid 2 3`, `grid
300 2` (blocks of 512 lanes, two a thread) and `cudaTree`, and along fibers of 600 and 4099 entries,
inner and outer, in `grid 2 3`, `grid 8 5`, `grid 1024 3` and `cudaTree` (several passes), matrix
products of matrices, of a batch broadcast from one matrix and of a vector in the orders `pairwise`,
`blocked 2`, `grid 2 3` and `cudaTree`, a contraction with a batch pair, a power, `erf` and GELU, a
cast of indices below 9, the extrema along one, two and every axis kept or not, top-k masks of short
and long rows at every `k`, softmax and log-softmax along the last and an interior axis and of empty
inputs, the hard-masked softmax, the distillation loss, the selective scan in its four layouts and
on empty sequences and states, batch normalization along each axis of a `[4, 6, 5]` input, layer
normalization of a `[6, 20]` one, multi-head attention without a batch axis and over two sequences,
the real Fourier transforms of even and odd length along the last axis of a `[3, n]` input (the
layout of their CUDA entries), and the pools. -/
def extra : List Op.Wire :=
  [record "slice" [.shape [5, 3, 7], .nats [0, 2], .nats [1, 0], .nats [5, 7], .nats [2, 3],
      .element .scalar],
    record "slice" [.shape [3, 5, 4], .nats [0, 1, 2], .nats [1, 2, 0], .nats [2, 5, 4],
      .nats [2 ^ 32, 2 ^ 63 - 1, 3], .element .scalar],
    record "pad" [.shape [2, 3, 2], .nats [1, 0, 2], .nats [0, 2, 1], .nats [1, 0, 2],
      .element .scalar],
    record "pad" [.shape [1, 3], .nats [0, 1], .nats [2, 0], .nats [2 ^ 40, 1], .element .scalar],
    record "cat" [.shape [2, 0, 3], .nat 1, .nats [1, 4, 2], .element .scalar],
    record "contract" [.shape [2, 3, 4, 5], .shape [5, 2, 4, 6], .pairs [(2, 2), (3, 0)],
      .pairs [(0, 1)], .order .leftFold],
    record "pow" [.shape [3, 4], .element .scalar, .bool false],
    record "erf" [.shape [7]], record "gelu" [.shape [7], .nat 0],
    record "cast" [.shape [4], .nat 10],
    record "softmax" [.shape [2, 3], .nat 1], record "logSoftmax" [.shape [2, 3], .nat 1],
    record "softmax" [.shape [2, 2, 2], .nat 1], record "softmax" [.shape [0, 3], .nat 1],
    record "logSoftmax" [.shape [3, 0], .nat 1],
    record "maskedSoftmax" [.shape [2, 2, 3], .nat 2],
    record "maskedSoftmax" [.shape [2, 2, 3], .nat 1],
    record "distillLoss" [.shape [3, 2], .nat 1, .bool false],
    record "selectiveScan" [.shape [0, 2], .nat 0, .bool false, .bool false],
    record "selectiveScan" [.shape [3, 0], .nat 0, .bool true, .bool false]] ++
  ([0, 1, 2].flatMap fun a => ["cumsum", "cumprod"].flatMap fun tag =>
    ([.leftFold, .blocked 2, .blocked 3] : List Tensor.ReduceOrder).map fun order =>
      record tag [.shape [2, 4, 3], .nat a, .order order]) ++
  (["cumsum", "cumprod"].flatMap fun tag =>
    ([.leftFold, .blocked 4] : List Tensor.ReduceOrder).map fun order =>
    record tag [.shape [3, 37], .nat 1, .order order]) ++
  [record "rsqrt" [.shape [9]]] ++
  ([[], [0], [1], [2], [0, 1], [1, 2], [0, 2], [2, 0], [0, 1, 2]].flatMap fun axes =>
    [false, true].flatMap fun keep =>
    ([.leftFold, .pairwise, .blocked 2, .blocked 3, .grid 2 3, .grid 300 2, .cudaTree, .halving,
        .reverse .leftFold, .reverse .pairwise, .split 2 .pairwise .leftFold,
        .stride 3 .leftFold .halving] :
        List Tensor.ReduceOrder).flatMap fun order =>
      [record "reduce" [.shape [3, 7, 5], .nat 0, .nats axes, .bool keep, .order order],
        record "mean" [.shape [3, 7, 5], .nats axes, .bool keep, .order order]]) ++
  (([.grid 2 3, .grid 8 5, .grid 1024 3, .cudaTree] : List Tensor.ReduceOrder).flatMap fun order =>
    [record "reduce" [.shape [3, 600], .nat 0, .nats [1], .bool false, .order order],
      record "mean" [.shape [600, 2], .nats [0], .bool false, .order order],
      record "reduce" [.shape [4099], .nat 0, .nats [0], .bool false, .order order]]) ++
  (([.pairwise, .blocked 2, .grid 2 3, .cudaTree, .halving, .reverse .leftFold] :
      List Tensor.ReduceOrder).flatMap fun order =>
    [record "matmul" [.shape [], .shape [], .shape [], .nat 3, .nat 5, .nat 4, .bool false,
        .bool false, .order order],
      record "matmul" [.shape [1], .shape [2], .shape [2], .nat 2, .nat 7, .nat 3, .bool false,
        .bool false, .order order],
      record "matmul" [.shape [], .shape [], .shape [], .nat 1, .nat 6, .nat 2, .bool true,
        .bool false, .order order]]) ++
  ([0, 1, 2].map fun a => record "batchNorm" [.shape [4, 6, 5], .nat a]) ++
  [record "layerNorm" [.nat 6, .nat 20, .shape [6], .shape [20]],
    record "multiheadAttention" [.shape [], .nat 2, .nat 2, .nat 4, .nat 2, .bool true],
    record "multiheadAttention" [.shape [2], .nat 2, .nat 2, .nat 4, .nat 2, .bool true]] ++
  ([[0], [1], [2], [0, 1], [2, 0], [0, 1, 2]].flatMap fun axes => [false, true].map fun keep =>
    record "reduce" [.shape [3, 4, 5], .nat 2, .nats axes, .bool keep, .order .leftFold]) ++
  ([(7, [0, 1, 2, 6, 7, 8, 10]), (1500, [0, 1, 2, 6, 7, 8, 1503])].flatMap fun (n, ks) =>
    ks.map fun k => record "topkMask" [.shape [if n == 7 then 4 else 3, n], .nat 1, .nat k]) ++
  ([false, true].flatMap fun a => [false, true].map fun b =>
    record "selectiveScan" [.shape [3, 2], .nat 0, .bool a, .bool b]) ++
  ([8, 7].flatMap fun n => [record "rfft" [.shape [3, n], .nat 1, .nat n],
    record "irfft" [.shape [3, n / 2 + 1], .nat 1, .nat n]]) ++
  pools

/-- The sample records of the sweep. -/
def samples : List Op.Wire := TorchLeanTest.IR.Schema.records ++ extra

/-- One case: its label, its record, the inputs it runs on, the agreement it claims where it claims
more than its tolerance (`tolerance`), and whether CUDA's reductions are deterministic while it
runs. -/
structure Case where
  /-- The label: the tag, the attribute labels and the shapes of the record. -/
  label : String
  /-- The record. -/
  record : Op.Wire
  /-- The inputs, or `none` for those of a generated case (`fixtures`, `finiteFixtures`). -/
  fixtures? : Option (List Fixture) := none
  /-- The words the case allows, where it claims fewer than its tolerance. -/
  claim? : Option Nat := none
  /-- Whether the claim also holds in binary16 and bfloat16, whose sums the entry may take in
  binary32. -/
  sixteen : Bool := true
  /-- Whether the claim takes the two zeros as equal, as the old checks that compared by value
  did. -/
  zeros : Bool := false
  /-- Whether CUDA's reductions are deterministic. -/
  deterministic : Bool := true

/-- The shapes of a record, for its label. -/
def shapesOf (w : Op.Wire) : String :=
  " ".intercalate <| w.fields.filterMap fun
    | .shape s => some s!"{s}"
    | _ => none

/-- The generated cases: each sample, and each attribute form of its tag set in it, every record
once, on the fixtures. -/
def generated : Array Case := Id.run do
  let mut seen : Std.HashSet Op.Wire := {}
  let mut out := #[]
  for sample in samples do
    let own : List (String × Op.Wire) :=
      (sample.tag, sample) ::
        ((forms.filter (·.tag == sample.tag)).filterMap fun f =>
          (f.apply sample).map (f.label, ·))
    for (label, record) in own do
      unless seen.contains record do
        seen := seen.insert record
        out := out.push { label := s!"{label} {shapesOf record}", record }
  return out

/-! ## Regressions

Cases on given inputs, each the input of a hand-written check it replaces, with the agreement that
check claimed. -/

/-- The index entries of a selection along `dim` at the shape `t`: `indices` at each coordinate
along `dim`. -/
def alongAxis (t : List Nat) (dim : Nat) (indices : List Nat) : Given :=
  .integers ((allCoords t).map fun c => (indices.getD (c.getD dim 0) 0 : Int)).toArray

/-- The index tuples over every axis of a selection along `dim` at the shape `t`: each coordinate
of `t` with its component along `dim` replaced by the index there (`Tensor.selectSources`). -/
def sourcesAlong (t : List Nat) (dim : Nat) (indices : List Nat) : Given :=
  .integers ((allCoords t).flatMap fun c =>
    c.mapIdx fun j x => ((if j == dim then indices.getD x 0 else x : Nat) : Int)).toArray

/-- Negative zeros at the even positions and `0.37 i` at the odd positions `i`. -/
def signedZeros (n : Nat) : Array Float :=
  Array.ofFn fun (i : Fin n) => if i.val % 2 == 0 then -0.0 else Float.ofNat i.val * 0.37

/-- One run on the given `entries`, aliases `aliases` and cotangent `seed`, the values of the
other ports the ordinary ones. -/
def inputs (name : String) (entries : List (Nat × Given) := [])
    (seed : Option (Array Float) := none) (aliases : List (Nat × Nat) := []) : List Fixture :=
  [{ name, entries, seed, aliases }]

/-- The regressions of the old gather, embedding, flip and scatter checks: selections along each
axis with repeated indices and an empty one, single indices with negative-zero cotangents, on a
one-entry input and an empty one, gathers along one axis, two axes with a batch pair and unsorted
axes, reversals along one, two, a repeated and no axis and of an empty input, table rows at
repeated and no token ids, sum scatters through tuples over both axes and along one axis onto a
nonzero base, a cancellation that only the ordered fold keeps, negative zeros, an aliased base and
updates, maximum and minimum scatters with ties, `+0` against `-0`, a NaN update and an untouched
row with deterministic reductions and without, and replacing scatters. Each is bit for bit. -/
def indexing : List Case :=
  let gather (s t : List Nat) (dims : List Nat) (batch : List (Nat × Nat)) :=
    record "gather" [.shape s, .shape t, .nats dims, .pairs batch, .element .scalar]
  let scatter (s t : List Nat) (code : Nat) (dims : List Nat) :=
    record "scatter" [.shape s, .shape t, .nat code, .nats dims, .element .scalar]
  let selects : List (Nat × List Nat) := [(0, [2, 0, 2, 1, 2]), (1, [3, 3, 0, 3, 1]),
    (2, [1, 1, 0, 1, 1])]
  let tuples (xs : List (List Nat)) : Given := .integers (xs.flatten.map (· : Nat → Int)).toArray
  (selects.map fun (dim, indices) =>
    let t := [3, 4, 2].set dim 5
    { label := s!"index select along {dim}"
      record := gather [3, 4, 2] t [dim] ([0, 1, 2].filter (· != dim) |>.map fun a => (a, a))
      fixtures? := inputs "given indices" [(1, alongAxis t dim indices)], claim? := some 0 }) ++
  [{ label := "empty index select", record := gather [3, 4, 2] [3, 0, 2] [1] [(0, 0), (2, 2)]
     fixtures? := inputs "no indices" [(1, .integers #[])], claim? := some 0 }] ++
  ([(1, 2), (2, 0)].map fun (dim, index) =>
    { label := s!"indexAt {dim} {index}", record := record "indexAt" [.shape [3, 4, 2], .nat dim,
        .nat index], claim? := some 0 }) ++
  ([0, 2, 3].map fun index =>
    { label := s!"indexAt 1 {index}, negative zeros"
      record := record "indexAt" [.shape [3, 4, 2], .nat 1, .nat index]
      fixtures? := inputs "negative-zero cotangent" (seed := signedZeros 6), claim? := some 0 }) ++
  [{ label := "indexAt of one entry", record := record "indexAt" [.shape [1], .nat 0, .nat 0]
     fixtures? := inputs "negative-zero cotangent" (seed := signedZeros 1), claim? := some 0 },
    { label := "indexAt of no entries", record := record "indexAt" [.shape [0, 3, 2], .nat 1,
        .nat 1], claim? := some 0 }] ++
  ([[0], [1, 2], [1, 1], []].map fun dims =>
    { label := s!"flip {dims}", record := record "flip" [.shape [3, 4, 2], .nats dims,
        .element .scalar], claim? := some 0 }) ++
  [{ label := "flip [2, 0], negative zeros", record := record "flip" [.shape [3, 4, 2],
        .nats [2, 0], .element .scalar]
     fixtures? := inputs "negative-zero cotangent" (seed := signedZeros 24), claim? := some 0 },
    { label := "flip of no entries", record := record "flip" [.shape [0, 3, 2], .nats [1],
        .element .scalar], claim? := some 0 },
    { label := "gather along 1", record := gather [3, 4, 2] [5] [1] []
      fixtures? := inputs "given indices" [(1, .integers #[3, 3, 0, 3, 1])] ++
        inputs "negative-zero cotangent" [(1, .integers #[3, 3, 0, 3, 1])]
          (seed := Array.replicate 30 (-0.0))
      claim? := some 0 },
    { label := "gather along 0 and 2, batch pair (1, 0)", record := gather [3, 2, 4] [2, 3] [0, 2]
        [(1, 0)]
      fixtures? := inputs "given tuples"
        [(1, tuples [[0, 0], [1, 0], [2, 1], [0, 1], [1, 2], [2, 2]])], claim? := some 0 },
    { label := "gather along 2 and 0", record := gather [3, 2, 4] [5] [2, 0] []
      fixtures? := inputs "given tuples" [(1, tuples [[1, 0], [3, 1], [1, 2], [3, 0], [1, 1]])]
      claim? := some 0 },
    { label := "embedding", record := record "embedding" [.nat 3, .nat 4, .shape [2, 3]]
      fixtures? := inputs "repeated ids" [(1, .integers #[2, 0, 2, 2, 0, 0])] ++
        inputs "negative-zero cotangent" [(1, .integers #[2, 0, 2, 2, 0, 0])]
          (seed := Array.replicate 24 (-0.0))
      claim? := some 0 },
    { label := "embedding of no ids", record := record "embedding" [.nat 3, .nat 4, .shape [0]]
      fixtures? := inputs "no ids" [(1, .integers #[])], claim? := some 0 },
    { label := "scatter sum through tuples over both axes", record := scatter [3, 4] [3, 5] 1 [0, 1]
      fixtures? := inputs "given tuples" [(1, sourcesAlong [3, 5] 1 [3, 3, 0, 3, 1])]
      claim? := some 0 },
    { label := "scatter sum along 0", record := scatter [3, 2] [4] 1 [0]
      fixtures? := inputs "given indices" [(1, .integers #[2, 0, 2, 2])], claim? := some 0 },
    { label := "scatter sum, cancellation", record := scatter [1] [2] 1 [0]
      fixtures? := inputs "2^24 - 2^24 + 1"
        [(0, .numbers #[16777216]), (1, .integers #[0, 0]), (2, .numbers #[-16777216, 1])]
      claim? := some 0 },
    { label := "scatter sum, negative zeros", record := scatter [3] [2] 1 [0]
      fixtures? := inputs "negative zeros"
        [(0, .numbers #[-0.0, -0.0, 1]), (1, .integers #[0, 0]), (2, .numbers #[-0.0, -0.0])]
      claim? := some 0 },
    { label := "scatter sum, aliased", record := scatter [2, 2] [2] 1 [0]
      fixtures? := inputs "base and updates one node" [(1, .integers #[1, 1])] (aliases := [(0, 2)])
      claim? := some 0 }] ++
  ([true, false].flatMap fun deterministic => [3, 4].map fun code =>
    { label := s!"scatter {if code == 3 then "max" else "min"} with ties, deterministic \
        {deterministic}"
      record := scatter [4, 2] [5] code [0]
      fixtures? := inputs "ties, signed zeros and a NaN"
        [(0, .numbers #[1, -0.0, 3, 2, 5, 0, -1, 7]), (1, .integers #[0, 1, 1, 0, 2]),
          (2, .numbers #[1, 0, 3, 2.5, 2, 2.5, 0 / 0, -1, 4, 0])]
      claim? := some 0, deterministic }) ++
  [{ label := "scatter replace along 0", record := scatter [4, 3] [5] 0 [0]
     fixtures? := inputs "a row written three times" [(1, .integers #[2, 0, 2, 3, 2])]
     claim? := some 0 },
    { label := "scatter replace through tuples", record := scatter [3, 4] [3, 5] 0 [0, 1]
      fixtures? := inputs "a repeated tuple" [(1, sourcesAlong [3, 5] 1 [3, 3, 0, 3, 1])]
      claim? := some 0 }]

/-- The regressions of the old softmax checks: softmax along the interior axis of a `[2, 2, 2]`
input, and the hard-masked softmax along the last and the interior axis of a `[2, 2, 3]` input whose
blocked entry `50` must not set its row's maximum, with a row that allows no entry along each. -/
def softmaxes : List Case :=
  let x : Array Float := #[0.5, 50, -1, 2, 1, 3, 0.25, -0.5, 4, 1.5, 1.5, -2]
  let mask : Array Int := #[1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0]
  let seed : Array Float := #[1, -2, 3, 4, -1, 2, 5, -3, 0.5, 2, -4, 1]
  { label := "softmax along the interior axis"
    record := record "softmax" [.shape [2, 2, 2], .nat 1]
    fixtures? := inputs "given" [(0, .numbers #[0, 2, 1, 4, 3, 8, 7, 9])]
      (seed := some #[1.0, -2, 3, 4, -1, 2, 5, -3]) } ::
  ([2, 1].map fun dim =>
    { label := s!"masked softmax along {dim}, a row without entries"
      record := record "maskedSoftmax" [.shape [2, 2, 3], .nat dim]
      fixtures? := inputs "given" [(0, .numbers x), (1, .integers mask)] (seed := seed) })

/-- `edges` turned by `k`, as the entries of a port of thirteen. -/
def edgesFrom (k : Nat) : Given :=
  .numbers (Array.ofFn fun (i : Fin edges.size) => edges[(i.val + k) % edges.size]!)

/-- The regressions of the old generated-kernel checks: every form of `clamp` on the thirteen edge
values, with frozen bounds that the input meets (`-0.75` and `1.5`, `+0` alone below, `1.5` alone
above) and tensor bounds tied with the input (the input's values and a rotation of them), so that
the input lies at a bound in some entries and the lower bound above the upper one in others. -/
def clamps : List Case :=
  let sample := record "clamp" [.shape [13], .nat 2, .bool false, .bool false]
  (forms.filter (·.tag == "clamp")).filterMap fun f => do
    let w ← f.apply sample
    let ⟨ins, _, _⟩ ← Op.decode w
    let frozen := ins.any (·.kind == .frozen)
    let both := f.labels.contains "both"
    let below := f.labels.contains "below"
    let runs : List (List (Nat × Given)) :=
      if frozen then
        if both then [[(1, .numbers #[-0.75]), (2, .numbers #[1.5])]]
        else [[(1, .numbers #[if below then 0 else 1.5])]]
      else if both then [[(1, edgesFrom 0), (2, edgesFrom 7)], [(1, edgesFrom 3), (2, edgesFrom 0)]]
      else [[(1, edgesFrom (if below then 0 else 5))]]
    pure { label := s!"{f.label} at its bounds", record := w
           fixtures? := some <| runs.map fun given =>
             ({ name := "tied bounds", entries := (0, edgesFrom 0) :: given } : Fixture) }

/-- The regressions of the old pooling-window checks: every reduction of each pooling of `pools`
on the ordinary values, small multiples of `1 / 4`, whose window sums are exact in any order, so
that the value and the pullback have the CPU's bits whatever order the device adds in. In binary16
and bfloat16 an average pool adds its quotients in binary32 and rounds each result once, where the
rule rounds every step, so it claims nothing there. -/
def poolClaims : List Case :=
  (pools.filter (·.tag == "pool")).flatMap fun sample =>
    (forms.filter (·.tag == "pool")).filterMap fun f => (f.apply sample).map fun w =>
      { label := s!"{f.label} {shapesOf w} on exact sums", record := w
        fixtures? := some [{ name := "ordinary" }], claim? := some 0
        sixteen := !f.label.startsWith "pool avg" }

/-- The regressions of the old checks of operators with only data ports: the comparisons and
predicates at the scalar element on operands with NaNs, infinities, signed zeros and equal entries,
the Boolean operators, a bitwise operator on 8-bit words and `argmax` with a tie. -/
def dataOnly : List Case :=
  let lhs : Array Float := #[0 / 0, 1 / 0, -1 / 0, 0, -0.0, 2.5, -1, 3]
  let rhs : Array Float := #[1, 1 / 0, 2, -0.0, 0, 2.5, 4, 0 / 0]
  let a : Array Int := #[1, 1, 0, 0, 1, 0, 1, 0]
  let b : Array Int := #[1, 0, 1, 0, 0, 0, 1, 1]
  (["eq", "ne", "lt", "le", "gt", "ge"].map fun tag =>
    { label := s!"{tag} at the scalar on edge operands"
      record := record tag [.shape [8], .element .scalar]
      fixtures? := inputs "edge operands" [(0, .numbers lhs), (1, .numbers rhs)] }) ++
  (["isNaN", "isInf", "isFinite"].map fun tag =>
    { label := s!"{tag} on edge operands", record := record tag [.shape [8]]
      fixtures? := inputs "edge operands" [(0, .numbers lhs)] }) ++
  (["logicalAnd", "logicalOr", "logicalXor"].map fun tag =>
    { label := s!"{tag}", record := record tag [.shape [8]]
      fixtures? := inputs "both values" [(0, .integers a), (1, .integers b)] }) ++
  [{ label := "logicalNot", record := record "logicalNot" [.shape [8]]
     fixtures? := inputs "both values" [(0, .integers a)] },
    { label := "bitwiseAnd of 8-bit words", record := record "bitwiseAnd" [.bool false, .nat 8,
        .shape [8]]
      fixtures? := inputs "words" [(0, .integers #[0xF0, 0x0F, 0xFF, 0x00, 0xAA, 0x55, 0x3C, 0x81]),
        (1, .integers #[0xFF, 0xFF, 0x0F, 0xFF, 0x0F, 0xF0, 0x18, 0x01])] },
    { label := "argmax with a tie", record := record "argmax" [.shape [8], .nat 0, .bool true]
      fixtures? := inputs "a tie" [(0, .numbers #[0.5, -2, 7.25, 3, 7.25, -9, 1, 0])] }]

/-- The regressions of the old elementwise checks, each bit for bit: the maximum's and the
minimum's pullbacks at ties, signed zeros, infinities, NaNs and extreme cotangents; dropout at
samples tied with `p`, a NaN sample, signed zeros, infinities, a NaN, a subnormal and the
one-division case `1 + 2^-22`, at `p` from `0` to past `1` and a NaN; a selection whose unselected
operand is a NaN, and one node at both value positions; `nanToNum` at NaNs, infinities, signed
zeros, the least subnormal and values binary32 rounds to infinities, with replacements binary32
rounds; and GELU's tanh form over its center and saturated tails. -/
def elementwise : List Case :=
  let inf : Float := 1 / 0
  let nan : Float := 0 / 0
  let below := (Float32.ofBits 0x3F7FFFFF).toFloat
  let dropoutX : Array Float :=
    #[-1, -0.0, 0, inf, -inf, nan, (Float32.ofBits 0x3F800002).toFloat, 3, 1e-45]
  let samples : Array Float := #[0, 0.25, 0.5, 0.75, below, nan, 0.25, 0.5, 0.1]
  let selection (tag : String) :=
    { label := s!"{tag} pullback at ties", record := record tag [.shape [16], .element .scalar]
      fixtures? := inputs "ties and edges"
        [(0, .numbers #[2, 2, 2, 2, 2, 2, inf, 1, -0.0, 1, 1, 1, 1, 1, nan, 1]),
          (1, .numbers #[1, 1, 1, 1, 1, 1, -inf, 1, 0, 1, 1, 1, 1, 1, 1, nan])]
        (seed := some #[inf, -inf, nan, -1, -0.0, (Float32.ofBits 0x7F7FFFFF).toFloat, -1, 3, -6,
          (Float32.ofBits 1).toFloat, (Float32.ofBits 3).toFloat,
          (Float32.ofBits 0x7F7FFFFF).toFloat, -0.0, inf, 6, 6])
      claim? := some 0 : Case }
  [selection "maximum", selection "minimum",
    { label := "dropout against its sample", record := record "dropout" [.shape [9]]
      fixtures? := some <| [0, 0.25, 0.5, below, 1, 1.5, nan].map fun p =>
        ({ name := s!"p = {p}"
           entries := [(0, .numbers dropoutX), (1, .numbers samples), (2, .numbers #[p])]
           seed := some #[1, 2, inf, nan, 1, 2, 1, 1, 1] } : Fixture)
      claim? := some 0 },
    { label := "select of edges", record := record "select" [.shape [6], .element .scalar]
      fixtures? := some <| [("two nodes", []), ("one node at both values", [(1, 2)])].map
        fun (name, aliases) =>
          ({ name, aliases
             seed := some #[-0.0, 1, inf, -2, nan, 5]
             entries := [(0, .integers #[1, 0, 1, 0, 1, 0]),
               (1, .numbers #[-0.0, inf, nan, 3, -inf, 0]),
               (2, .numbers #[nan, -0.0, 2, nan, 1, -0.0])] } : Fixture)
      claim? := some 0 },
    { label := "nanToNum at edges", record := record "nanToNum" [.shape [10]]
      fixtures? := inputs "edges"
        [(0, .numbers #[nan, inf, -inf, 0, -0.0, 1.5, -2.25, Float.ofBits 1, 1e300, -1e300]),
          (1, .numbers #[0.1]), (2, .numbers #[1e300]), (3, .numbers #[-0.0])]
        (seed := some #[3, -5, 7, -0.0, 2, -1, inf, 4, nan, 6])
      claim? := some 0 },
    { label := "gelu tanh over its tails", record := record "gelu" [.shape [7], .nat 1]
      fixtures? := inputs "center and tails" [(0, .numbers #[-10, -3, -1, 0, 1, 3, 10])]
        (seed := some #[1, 1, 1, 1, 1, 1, 1]) }]

/-- A regression of `operator` on small integers (`mix`): the value port `k` reads
`mixed (salt + k)` at its shape, the ports `frozen` their given entries, and the cotangent small
integers, so that every sum of the value and of the pullbacks is exact in any order and both have
the CPU's values, a zero of either sign for a zero: a product of one term keeps the sign of a `-0`
that the CPU tape's sum from `+0` drops (`csrc/libtorch/README.md`). -/
def exact (label : String) (operator : IR.Operator) (salt : Nat)
    (frozen : List (Nat × Given) := []) : Case :=
  let ports := operator.1.zipIdx.filterMap fun
    | (⟨.value, s⟩, k) => some (k, Given.numbers (mixed (salt + k) s))
    | _ => none
  { label := s!"{label} on small integers", record := Op.encode operator, claim? := some 0
    zeros := true
    fixtures? := inputs "small integers" (ports ++ frozen) (seed := some #[1, -2, 3, 2, -1, -3]) }

/-- The regressions of the old layer comparisons with the CPU rule on small integers: convolutions
of rank 2 (two groups, a stride, padding and dilation of its own per axis), of rank 3 and of one
sample with symmetric padding, and behind `[1, 2]`, `[2, 3]` and `[2, 0]` and without a batch axis;
matrix products with a vector on the left (also behind a broadcast batch prefix), on the right and
on both sides, three scaled ones at the scale `1 / 2`, and one of two batches; concatenations of
two parts along the first, a middle and the last axis; broadcasts placed along the first axis of
`[3, 4]`, the middle axis of `[2, 4, 3]` and the first and last axes of `[2, 3, 4]`, besides the
right-aligned one and that of a scalar; and linear maps of a vector, behind `[1]`, `[4]`,
`[2, 3]`, `[0]` and `[2, 0]`, of no input features and to no output features. -/
def layers : List Case :=
  let half : List (Nat × Given) := [(2, .numbers #[0.5])]
  let convolution := fun (label : String) {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
      (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat)
      (valid : dims.Valid stride (fun _ => 1) dilation groups 1) (salt : Nat) =>
    exact label ⟨_, _, Op.conv dims stride padLow padHigh dilation groups
      (Shape.size_vector _).symm (Shape.expandAxis_extent _ _).symm
      (Shape.conv_eq_expandAxis_batch _ _ _ _ _ _) valid⟩ salt
  let rank2 : Shape.ConvDims [2, 4, 5, 4] [4, 2, 2, 3] 2 := Shape.ConvDims.channelsFirst rfl
  let rank3 : Shape.ConvDims [2, 2, 3, 4, 3] [2, 2, 2, 1, 2] 3 := Shape.ConvDims.channelsFirst rfl
  let sample : Shape.ConvDims [1, 2, 4, 4] [3, 2, 3, 3] 2 := Shape.ConvDims.channelsFirst rfl
  let rows2 : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let rows6 : Shape.ConvDims [6, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let rows0 : Shape.ConvDims [0, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let rows1 : Shape.ConvDims [1, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let aligned : Shape.CanBroadcastTo [1, 4] [2, 3, 4] := by decide
  [convolution "conv rank 2" rank2 (fun j => [2, 1].getD j.val 1) (fun j => [1, 0].getD j.val 0)
      (fun j => [0, 2].getD j.val 0) (fun j => [1, 2].getD j.val 1) 2 (by decide) 1,
    convolution "conv rank 3" rank3 (fun j => [1, 2, 1].getD j.val 1)
      (fun j => [0, 1, 1].getD j.val 0) (fun j => [1, 0, 0].getD j.val 0)
      (fun j => [2, 1, 1].getD j.val 1) 1 (by decide) 4,
    convolution "conv one sample, symmetric" sample (fun _ => 1) (fun _ => 1) (fun _ => 1)
      (fun _ => 1) 1 (by decide) 7,
    exact "conv behind [1, 2]" ⟨_, _, Op.conv rows2 (fun _ => 2) (fun _ => 1) (fun _ => 0)
      (fun _ => 2) 2 (lead := [1, 2]) (by decide) rfl rfl (by decide)⟩ 19,
    exact "conv behind [2, 3]" ⟨_, _, Op.conv rows6 (fun _ => 2) (fun _ => 1) (fun _ => 0)
      (fun _ => 2) 2 (lead := [2, 3]) (by decide) rfl rfl (by decide)⟩ 31,
    exact "conv behind [2, 0]" ⟨_, _, Op.conv rows0 (fun _ => 2) (fun _ => 1) (fun _ => 0)
      (fun _ => 2) 2 (lead := [2, 0]) (by decide) rfl rfl (by decide)⟩ 57,
    exact "conv without a batch axis" ⟨_, _, Op.conv rows1 (fun _ => 1) (fun _ => 1)
      (fun _ => 1) (fun _ => 1) 2 (lead := []) (by decide) rfl rfl (by decide)⟩ 22,
    exact "matmul vector-batch" ⟨_, _, Op.matmul (batchA := []) (batchB := [2]) (batch := [2])
      (m := 1) (n := 3) (p := 4) true false (fun _ => rfl) (fun h => nomatch h) (by decide)
      (Shape.CanBroadcastTo.refl [2])⟩ 13,
    exact "matmul batch-vector" ⟨_, _, Op.matmul (batchA := [2]) (batchB := []) (batch := [2])
      (m := 2) (n := 3) (p := 1) false true (fun h => nomatch h) (fun _ => rfl)
      (Shape.CanBroadcastTo.refl [2]) (by decide)⟩ 15,
    exact "matmul vector-vector" ⟨_, _, Op.matmul (batchA := []) (batchB := []) (batch := [])
      (m := 1) (n := 3) (p := 1) true true (fun _ => rfl) (fun _ => rfl)
      (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])⟩ 17,
    exact "matmul broadcast vectors-batch" ⟨_, _, Op.matmul (batchA := [1]) (batchB := [3])
      (batch := [3]) (m := 1) (n := 2) (p := 4) true false (fun _ => rfl) (fun h => nomatch h)
      (by decide) (Shape.CanBroadcastTo.refl [3])⟩ 25,
    exact "scaled matmul vector-batch" ⟨_, _, Op.scaledMatmul (batchA := []) (batchB := [2])
      (batch := [2]) (m := 1) (n := 3) (p := 4) true false (fun _ => rfl) (fun h => nomatch h)
      (by decide) (Shape.CanBroadcastTo.refl [2])⟩ 27 half,
    exact "scaled matmul batch-broadcast vectors" ⟨_, _, Op.scaledMatmul (batchA := [2])
      (batchB := [1]) (batch := [2]) (m := 2) (n := 3) (p := 1) false true (fun h => nomatch h)
      (fun _ => rfl) (Shape.CanBroadcastTo.refl [2]) (by decide)⟩ 29 half,
    exact "scaled matmul vector-vector" ⟨_, _, Op.scaledMatmul (batchA := []) (batchB := [])
      (batch := []) (m := 1) (n := 3) (p := 1) true true (fun _ => rfl) (fun _ => rfl)
      (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])⟩ 34 half,
    exact "matmul batch-batch" ⟨_, _, Op.matmul (batchA := [2]) (batchB := [2]) (batch := [2])
      (m := 3) (n := 4) (p := 2) false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl [2]) (Shape.CanBroadcastTo.refl [2])⟩ 36,
    exact "cat axis 0" ⟨_, _, Op.cat (s := [0, 3]) ⟨0, by decide⟩ [2, 1]⟩ 36,
    exact "cat axis 1" ⟨_, _, Op.cat (s := [2, 0, 3]) ⟨1, by decide⟩ [2, 1]⟩ 38,
    exact "cat last axis" ⟨_, _, Op.cat (s := [2, 3, 0]) ⟨2, by decide⟩ [1, 2]⟩ 40,
    exact "broadcast along the first axis"
      ⟨_, _, (Op.broadcast (fun _ => ⟨0, by decide⟩) (by decide) : Op [.value [3]] [.value [3, 4]])⟩
      50,
    exact "broadcast along the middle axis" ⟨_, _,
      (Op.broadcast (fun _ => ⟨1, by decide⟩) (by decide) : Op [.value [4]] [.value [2, 4, 3]])⟩ 51,
    exact "broadcast at the first and last axes" ⟨_, _,
      (Op.broadcast (fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨2, by decide⟩) (by decide) :
        Op [.value [2, 1]] [.value [2, 3, 4]])⟩ 52,
    exact "right-aligned broadcast" ⟨_, _, (Op.broadcast aligned.dims aligned.broadcastDims :
      Op [.value [1, 4]] [.value [2, 3, 4]])⟩ 53,
    exact "broadcast of a scalar" ⟨_, _, (Op.broadcast (s := []) (t := [2, 3]) (fun i => i.elim0)
      (Shape.BroadcastDims.scalar [2, 3]))⟩ 54] ++
  ([("of a vector", [], 3, 2, 36), ("behind [1]", [1], 4, 3, 54), ("behind [4]", [4], 3, 2, 39),
    ("behind [2, 3]", [2, 3], 5, 3, 42), ("behind [0]", [0], 4, 3, 60),
    ("behind [2, 0]", [2, 0], 3, 2, 45), ("of no features", [3], 0, 2, 48),
    ("to no features", [3], 2, 0, 51)].map fun (what, lead, inDim, outDim, salt) =>
    exact s!"linear {what}" ⟨_, _, Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)⟩
      salt)

/-- Every case of the sweep: the generated ones, then the regressions. -/
def cases : Array Case :=
  generated ++
    (indexing ++ softmaxes ++ clamps ++ poolClaims ++ dataOnly ++ elementwise ++ layers).toArray

/-- The budget in words of a case without a bound of the accuracy column whose capsule computes
otherwise than the rule (`tolerance`). -/
def budget : Op.Ulps.Precision → Nat
  | .binary32 => 64
  | _ => 1024

/-- Whether a capsule's notes say that it takes a function from the vendor's math library: the
qualification of its value or VJP names the vendor (`Backend.LibTorch.vendorMathQualification`,
the generated contracts' notes, GELU's). -/
def usesVendorMath (capsule : Backend.KernelCapsule) : Bool :=
  [capsule.valueContract.qualification, capsule.vjpContract.qualification].any fun q =>
    (q.splitOn "vendor").length > 1

/-- Whether a capsule adds in an order of its own: one other than the left fold and than the order
its operator's record declares. -/
def reordersSums (capsule : Backend.KernelCapsule) : Bool :=
  match capsule.numericalPolicy.reduction with
  | .notApplicable | .fixed .leftFold => false
  | .fixed order => !capsule.op.fields.contains (.order order)
  | _ => true

/-- Whether a capsule keeps its operator's declared order in the outputs and adds in an order of its
own in the gradients: `ReductionPolicy.fixed` speaks of the forward folds, and the pullback of an
operator that adds products (`Op.Kind.fusesProducts`) adds products too, which the LibTorch entries
leave to ATen outside the left fold. -/
def reordersGradients (capsule : Backend.KernelCapsule) {ins outs : List Port}
    (op : Op ins outs) : Bool :=
  match capsule.numericalPolicy.reduction with
  | .fixed .leftFold => false
  | .fixed _ => op.kind.fusesProducts
  | _ => false

/-- The tolerance of the operator tagged `tag` on `capsule` at `precision`, run on `device`: the
same bits where the capsule computes as the rule does, the bounds of the native backend and of
`device` in the accuracy column added where the operator has an entry, and `budget` otherwise. -/
def tolerance (device : Backend.Device) (tag : String) (capsule : Backend.KernelCapsule)
    (precision : Op.Ulps.Precision) : Tolerance :=
  let libm := if device == .libTorch then .libTorch else .cuda
  match Op.Ulps.find? tag with
  | some u =>
      match u.window? .native precision, u.window? libm precision with
      | some native, some device => { words := native + device }
      | _, _ => { words := budget precision }
  | none =>
      if reordersSums capsule then { words := budget precision, scaled := true }
      else if usesVendorMath capsule then { words := budget precision } else { words := 0 }

/-- A scalar of the sweep: its conversions from and to binary64 and its precision. -/
structure Scalar (α : Type) where
  /-- The name, for messages. -/
  name : String
  /-- Rounding from binary64. -/
  ofFloat : Float → α
  /-- Reading as binary64. -/
  toFloat : α → Float
  /-- The precision of the accuracy column. -/
  precision : Op.Ulps.Precision

/-- Binary16, `Half`. -/
def binary16 : Scalar Half :=
  { name := "binary16", ofFloat := Half.ofFloat, toFloat := Half.toFloat, precision := .ieee }

/-- Bfloat16, `BFloat16`. -/
def bfloat16 : Scalar BFloat16 :=
  { name := "bfloat16", ofFloat := BFloat16.ofFloat, toFloat := BFloat16.toFloat
    precision := .ieee }

/-- What the sweep found at one scalar: the lines of the list, the failures, and the counts of the
comparisons and of the operators without a CUDA capsule. -/
structure Found where
  /-- One line per case and capsule. -/
  lines : Array String := #[]
  /-- The disagreements. -/
  failures : Array String := #[]
  /-- The comparisons made: a case on a capsule on one fixture. -/
  compared : Nat := 0
  /-- The cases without a CUDA capsule. -/
  uncovered : Array String := #[]
  /-- The cases whose record names no operator. -/
  undecoded : Array String := #[]

/-- `found` with the disagreement `failure`. -/
def Found.fail (found : Found) (failure : String) : Found :=
  { found with failures := found.failures.push failure }

/-- `found` with the line `line` of the list. -/
def Found.list (found : Found) (line : String) : Found :=
  { found with lines := found.lines.push line }

/-- A rejection of `capsule` by the sweep. -/
def refusal (capsule : String) : Backend.Refusal :=
  { capsule, reason := "refused by TorchLeanTest.CUDA.Parity" }

/-- Binary64, Lean's `Float`. -/
def binary64 : Scalar Float :=
  { name := "binary64", ofFloat := id, toFloat := id, precision := .binary64 }

/-- Binary32, Lean's `Float32`. -/
def binary32 : Scalar Float32 :=
  { name := "binary32", ofFloat := Float.toFloat32, toFloat := Float32.toFloat
    precision := .binary32 }

section Sweep

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]

/-- Every case at the scalar `α`: on the CPU session `cpu` and on a CUDA session for each CUDA
capsule of its operator, on every fixture, compared within the case's tolerance. Compiled once over
the scalar, as `Harness.Parity.observe` is. -/
@[noinline, nospecialize]
def sweepAt (scalar : Scalar α) : IO Found := do
  let single := scalar.precision == .binary32
  let cpu ← Session.create (α := α) { backend := .maintained .cpu }
  let mut found : Found := {}
  for c in cases do
    let some ⟨_, _, op⟩ := Op.decode c.record |
      found := { found with undecoded := found.undecoded.push c.label }
    let native := ((LibTorch.OpKernel.ofOp op).bind (·.contract?)).map (·.name)
    let generated := ((LibTorch.OpKernel.generated op).bind (·.contract?)).map (·.name)
    if native.isNone && generated.isNone then
      found := { found with uncovered := found.uncovered.push c.label }
      continue
    let capsules := native.toList ++ generated.toList
    -- With every capsule refused, the selection fails and names each refusal.
    let refusing ← Session.create (α := α)
      { backend := .maintained (← Harness.Runtime.device), refused := capsules.toArray.map refusal }
    match ← (refusing.selectedCapsule op).toBaseIO with
    | .ok capsule => found := found.fail s!"{scalar.name} {c.label}: {capsule.name} selected with \
        every capsule refused"
    | .error e =>
      unless capsules.all fun name => (e.toString.splitOn s!"`{name}` is refused").length > 1 do
        found := found.fail s!"{scalar.name} {c.label}: the refused selection says {e}"
    for name in capsules do
      let refused := (capsules.filter (· != name)).toArray.map refusal
      let cuda ← Session.create (α := α)
        { backend := .maintained (← Harness.Runtime.device), refused }
      let capsule ← match ← (cuda.selectedCapsule op).toBaseIO with
        | .ok capsule => pure capsule
        | .error e =>
          found := found.fail s!"{scalar.name} {c.label}: no capsule selected ({e})"
          continue
      unless capsule.name == name do
        found := found.fail s!"{scalar.name} {c.label}: selected {capsule.name}, not {name}"
        continue
      let device ← Harness.Runtime.device
      let tol : Tolerance := match c.claim? with
        | some words => { words, zeros := c.zeros }
        | none => tolerance device c.record.tag capsule scalar.precision
      -- In the 16-bit formats only the capsules that claim the same bits are compared.
      if scalar.precision == .ieee && (tol.words != 0 || !c.sixteen) then continue
      let apart := reordersGradients capsule op
      let gradients := if !apart then some tol else if scalar.precision == .ieee then none
        else some { words := budget scalar.precision, scaled := true }
      let mut far := (0, 0)
      let mut result := "agree"
      let runs := match c.fixtures? with
        | some given => given.map (·, gradients)
        | none =>
          if reordersSums capsule then finiteFixtures.map (·, gradients)
          else if apart then
            fixtures.map (·, none) ++ (finiteFixtures ++ [inexactSums]).map (·, gradients)
          else fixtures.map (·, gradients)
      for (fixture, gradients) in runs do
        let want ← observe scalar.ofFloat scalar.toFloat cpu fixture c.label op
        LibTorch.setDeterministic c.deterministic
        let got ← try observe scalar.ofFloat scalar.toFloat cuda fixture c.label op
          finally LibTorch.setDeterministic true
        found := { found with compared := found.compared + 1 }
        let (v, g) := want.farthest single got
        far := (max far.1 v, max far.2 g)
        if let some d := want.difference tol gradients single got then
          if let some shown ← IO.getEnv "TORCHLEAN_PARITY_SHOW" then
            if (c.label.splitOn shown).length > 1 then
              IO.println s!"{scalar.name} {c.label}, {fixture.name}: CPU {want.show}"
              IO.println s!"{scalar.name} {c.label}, {fixture.name}: CUDA {got.show}"
          result := "differ"
          found := found.fail s!"{scalar.name} {c.label} on {capsule.name}, {fixture.name}: {d} \
            (tolerance {tol.words} words)"
      found := found.list
        s!"{scalar.name}\t{c.label}\t{capsule.name}\t{result}\t{tol.words}\t{far.1}\t{far.2}"
  pure found

end Sweep

/-- Every case on the CPU session at `scalar` and every fixture: the number of recordings that ran
and that failed, a value-domain check rejecting the fixture. Compiled once over the scalar. -/
@[noinline, nospecialize]
def recordAt {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]
    (scalar : Scalar α) : IO (Nat × Nat) := do
  let cpu ← Session.create (α := α) { backend := .maintained .cpu }
  let mut ran := 0
  let mut failed := 0
  for c in cases do
    let some ⟨_, _, op⟩ := Op.decode c.record | continue
    for fixture in c.fixtures?.getD fixtures do
      match ← observe scalar.ofFloat scalar.toFloat cpu fixture c.label op with
      | .ran .. => ran := ran + 1
      | .failed _ => failed := failed + 1
  pure (ran, failed)

/-- The host part of the sweep: every attribute form decodes at a sample of its constructor and
every case at its sample, and the CPU session records every case on every fixture at binary64 and
binary32 (a recording a value-domain check rejects is counted). -/
def runHost : IO Unit := do
  let dead := forms.filter fun f =>
    !samples.any fun w => w.tag == f.tag && ((f.apply w).bind Op.decode).isSome
  expect s!"operator parity: forms that decode at no sample: {dead.map (·.label)}" dead.isEmpty
  let undecoded := cases.filter fun c => (Op.decode c.record).isNone
  expect s!"operator parity: cases that name no operator: {undecoded.map (·.label)}"
    undecoded.isEmpty
  let (ran64, failed64) ← recordAt binary64
  let (ran32, failed32) ← recordAt binary32
  IO.println s!"operator parity (host): {forms.length} attribute forms, {cases.size} cases; the \
    CPU session ran {ran64 + ran32} recordings, {failed64 + failed32} rejected by a value-domain \
    check"

/-- The sweep at the four native formats, with deterministic CUDA reductions. It prints the counts,
writes the list when `TORCHLEAN_PARITY_LIST` names a file, and fails naming every disagreement. -/
def run : IO Unit := do
  LibTorch.setDeterministic true
  let results ← try
      pure [← sweepAt binary64, ← sweepAt binary32, ← sweepAt binary16, ← sweepAt bfloat16]
    finally LibTorch.setDeterministic false
  let all := results.foldl (fun acc f => acc ++ f.failures) #[]
  if let some path ← IO.getEnv "TORCHLEAN_PARITY_LIST" then
    IO.FS.writeFile path <| "\n".intercalate
      (results.foldl (fun acc f => acc ++ f.lines) #[]).toList ++ "\n"
  for f in results.take 1 do
    IO.println s!"operator parity: {cases.size} cases, {f.undecoded.size} name no operator at \
      their sample, {f.uncovered.size} have no CUDA capsule"
  IO.println s!"operator parity: {results.foldl (fun n f => n + f.compared) 0} comparisons of a \
    case on a CUDA capsule and a fixture, {all.size} disagreements"
  unless all.isEmpty do
    throw <| IO.userError <| s!"operator parity: {all.size} disagreements:\n" ++
      "\n".intercalate (all.toList.take 60)

end TorchLeanTest.CUDA.Parity
