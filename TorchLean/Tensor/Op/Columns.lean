/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Schedule
public import TorchLean.Tensor.Op.Columns.Ulps
public meta import Lean.Elab.Command

/-!
# The columns of the op table: kind, spec name, parts, axes and accuracy

Settings of a run name operators the way frameworks do: by an op kind (`matmul`), by a single op
(`exp`), by a part of an op (`scores`) and by an axis (`keys`), and a registered kernel names its
op (`@[kernel matmul]`, `TorchLean.Verify.Run.Registry`). These are columns of the op table, read
off the declaration of `Op`:

* `Op.kind`: the op kind, one of `Op.Kind`. A constructor without an override is `function` when
  it has an accuracy entry (`Op.ulpsEntry`) and `elementwise` otherwise, and the build fails if
  such a constructor is not elementwise: every port at one shape binder or a scalar.
* `Op.specName`: the single op's name, the snake_case form of the constructor's name, a run of
  capitals counting as one word (`poissonNLLLoss` is `poisson_nll_loss`). An override gives the
  framework's name where it differs (`leakyReLU` is `leaky_relu`, `isNaN` is `isnan`, `select` is
  PyTorch's `where`) or depends on an attribute: `reduce` is `sum`, `prod`, `amax` or `amin`,
  `conv` at rank two `conv2d`.
* `Op.parts`: the ports, the stages and the attributes, each by name.
  - A port list written out in the declaration takes the override's names, or `x` (`x`, `y` for
    two, `x0`, `x1`, ... for more) and `out` (`out0`, ... for more). A port helper such as
    `Op.maskPorts` names its own ports (`Op.Masking.portNames`), and a port list built otherwise,
    such as `List.replicate`, is named by position.
  - A stage is an intermediate value of the operator with its meaning (`Op.stages`): attention's
    `products`, `scores`, `exp` and `weights`, a norm's `statistics`, `normalize` and `scale`, a
    softmax's `max`, `exp` and `denominator`, a scan's `state`. A stage of one algorithm exists
    only under it: the flash stages `row_max`, `probs`, `row_sum`, `out_acc` and `lse` of attention
    under the online schedule.
  - An attribute is an explicit binder that is data: not a proof, not a shape or a list of shapes,
    and not a choice a spec sets (an order site, set by `sum_order`, or a schedule, set by
    `algorithm`). It is read only, named by the snake_case form of its binder (`ceilMode` is
    `ceil_mode`), with `attributeWords` for TorchLean's own short names (`e` is `element`).
* `Op.axes`: the implicit binders of type `Nat` or `Shape` that a port's shape mentions outside
  its proofs, by the snake_case form of their names (attention's `rows`, `keys`, `depth` and
  `width`), a `Shape` binder as a group of axes, and the axes an attribute picks: the `reduced`
  axis of `reduce`, `mean`, the pools, the scans and the softmaxes, and batch normalization's
  `normalized` axes and `num_features`. A one-letter binder (`s`, `r`) names no axis. An override
  renames a binder or names one the ports do not mention (`layerNorm`'s `lead`).
* `Op.ulpsEntry`: the accuracy entry of a function operator (`Op.Ulps.table`).

`Op.Columns.rows` is the same analysis as data, one row per constructor in declaration order with
every name a column may take (a name with `{r}` stands for every rank, one with `{i}` for every
position), which the op table JSON writes. Building `rows` checks the override list: each override
names a constructor and binders it has, the given port names match the written ports, every name is
a word a spec can write, no two constructors share a name, no two parts or axes of one constructor
share one, and an operator named like a kind is of that kind (`matmul`, `softmax`, `embedding`,
`cast`, `custom`). A new constructor needs no edit here unless one of these checks asks for an
override.

`Op.inputNames_length` and `Op.outputNames_length`: every operator has one name per port.
`Op.Kind.all` lists the kinds in declaration order (`Op.Kind.mem_all`).
-/

@[expose] public section

namespace TorchLean

/-- The op kinds, each a word that settings and registered kernels name operators by. -/
inductive Op.Kind where
  /-- Matrix products: `matmul`, `scaled_matmul`, `linear` and `contract`. -/
  | matmul
  /-- Convolutions: `conv{r}d` and `conv_transpose{r}d`. -/
  | conv
  /-- Attention: `scaled_dot_product_attention`, `multihead_attention` and
  `attention_from_scores`. -/
  | attention
  /-- Normalizations: `layer_norm`, `batch_norm` and `batch_norm_running`. -/
  | norm
  /-- Softmaxes: `softmax`, `log_softmax` and `masked_softmax`. -/
  | softmax
  /-- Reductions: `sum`, `prod`, `amax`, `amin`, `mean`, the pools and the adding scatters. -/
  | reduce
  /-- Scans: `cumsum`, `cumprod`, `cummax`, `cummin` and `selective_scan`. -/
  | scan
  /-- Fourier transforms: `rfft` and `irfft`. -/
  | fft
  /-- Random draws: `rand`, `randn`, `bernoulli` and `dropout`. -/
  | random
  /-- Data movement: `reshape`, `permute`, `slice`, `cat`, `gather`, `scatter` and the rest. -/
  | movement
  /-- Selections with indices: `sort`, `topk`, `argmax`, `argmin` and `topk_mask`. -/
  | select
  /-- Activations: `relu`, `sigmoid`, `silu`, `softplus`, `elu`, `leaky_relu` and `gelu`. -/
  | activation
  /-- The operators with an accuracy entry (`Op.ulpsEntry`), such as `exp` and `tanh`. -/
  | function
  /-- The other elementwise operators, such as `add` and `where`. -/
  | elementwise
  /-- Losses, such as `mse_loss` and `cross_entropy`. -/
  | loss
  /-- Conversions: `cast`, `bitcast`, `encode_index` and `decode_index`. -/
  | cast
  /-- Embedding lookups: `embedding`. -/
  | embedding
  /-- Checked scalar programs: `custom`. -/
  | custom
  deriving DecidableEq, Repr, Inhabited

/-- The kind's word in specs, the name of its constructor. -/
def Op.Kind.word (k : Op.Kind) : String := (ctor_name% Op.Kind) k

/-- The kind of an elementwise constructor without an override: `function` when it has an accuracy
entry, `elementwise` otherwise. -/
def Op.Kind.default (hasUlps : Bool) : Op.Kind := if hasUlps then .function else .elementwise

/-- Where a part of an operator is. -/
inductive Op.Part.Place where
  /-- The input port at this position. -/
  | input (index : Nat)
  /-- The output port at this position. -/
  | output (index : Nat)
  /-- The stage at this position of `Op.stages`. -/
  | stage (index : Nat)
  /-- The attribute held by the constructor's binder of this name. -/
  | attribute (binder : Lean.Name)
  deriving DecidableEq, Repr, Inhabited

/-- A named part of an operator. -/
structure Op.Part where
  /-- The part's word in specs. -/
  name : String
  /-- Where it is. -/
  place : Op.Part.Place
  deriving DecidableEq, Repr, Inhabited

/-- A stage of an operator: an intermediate value, with what it is. -/
structure Op.Stage where
  /-- The stage's word in specs. -/
  name : String
  /-- What the value is. -/
  doc : String
  deriving DecidableEq, Repr, Inhabited

/-- A named axis of an operator, or a named group of axes. -/
structure Op.Axis where
  /-- The axis's word in specs. -/
  name : String
  /-- Its extent, or the extents of the group. -/
  extents : List Nat
  /-- Whether it is a group of axes rather than one axis. -/
  group : Bool
  deriving DecidableEq, Repr, Inhabited

/-- One constructor's columns as data, with every name each column may take. -/
structure Op.Columns.Row where
  /-- The constructor's name, the tag of its records. -/
  tag : String
  /-- The kinds an override gives, empty where the kind is the default (`Op.kind`). -/
  kinds : List String
  /-- The spec names. -/
  names : List String
  /-- The names of the input ports. -/
  inputs : List String
  /-- The names of the output ports. -/
  outputs : List String
  /-- The stages, those of every algorithm. -/
  stages : List Op.Stage
  /-- The names of the attributes. -/
  attributes : List String
  /-- The names of the axes. -/
  axes : List String
  deriving DecidableEq, Repr, Inhabited

/-- The kind words of a row: the override's, or the default kind's (`Op.Kind.default`). -/
def Op.Columns.Row.kindWords (r : Op.Columns.Row) : List String :=
  if r.kinds.isEmpty then [(Op.Kind.default (Op.Ulps.find? r.tag).isSome).word] else r.kinds

/-! ## Columns that depend on attributes -/

namespace Op.Columns

/-- The names of the ports of a list built otherwise than written out: `base` and the position. -/
def indexed (base : String) (ports : List Port) : List String :=
  (List.range ports.length).map fun i => base ++ toString i

theorem indexed_length (base : String) (ports : List Port) :
    (indexed base ports).length = ports.length := by
  simp [indexed]

/-- PyTorch's name of a reduction: `sum`, `prod`, `amax` or `amin`. -/
def reduceName : Tensor.ReduceOp → String
  | .sum => "sum"
  | .prod => "prod"
  | .max => "amax"
  | .min => "amin"

/-- PyTorch's name of a convolution of rank `r`, such as `conv2d`. -/
def convName (r : Nat) : String := s!"conv{r}d"

/-- PyTorch's name of a transposed convolution of rank `r`, such as `conv_transpose2d`. -/
def convTransposeName (r : Nat) : String := s!"conv_transpose{r}d"

/-- The name of a pooling over the axes of `s`, such as `max_pool2d`. -/
def poolName (op : Tensor.PoolOp) (s : Shape) : String :=
  let word := match op with
    | .sum => "sum"
    | .max => "max"
    | .min => "min"
    | .avg _ => "avg"
  s!"{word}_pool{s.length}d"

/-- PyTorch's name of a scatter: `scatter` for a replacement, `scatter_add` for a sum from the base
entry, `scatter_reduce` otherwise. -/
def scatterName : Tensor.ScatterOp → String
  | .replace => "scatter"
  | .reduce .sum true => "scatter_add"
  | .reduce _ _ => "scatter_reduce"

/-- The kind of a scatter: a replacement moves data, a reduction reduces. -/
def scatterKind : Tensor.ScatterOp → Op.Kind
  | .replace => .movement
  | .reduce _ _ => .reduce

/-- Whether a schedule is the online one, under which attention has the flash stages. -/
def online : Softmax.Schedule → Bool
  | .online _ => true
  | .twoPass => false

/-- The extent of the axis `dim` of `s`, as one axis. -/
def extentAt (s : Shape) (dim : Fin s.rank) : List Nat := [s.extent dim]

/-- The extents of the axes `dims` of `s`. -/
def extentsAt (s : Shape) (dims : List (Fin s.rank)) : List Nat := dims.map s.extent

/-- The extents of the axes of `s` other than `dim`. -/
def otherExtents (s : Shape) (dim : Fin s.rank) : List Nat := extentsAt s (s.otherAxes [dim])

/-- The cells of a window along each of its axes. -/
def windowCells {r : Nat} (window : Shape.Window r) : List Nat := List.ofFn window.kernel

end Op.Columns

/-! ## The names of the ports of port helpers -/

/-- The names of `Op.maskPorts`: `mask` when there is one. -/
def Op.Masking.portNames : Op.Masking → List String
  | .masked => ["mask"]
  | .unmasked => []

/-- The names of `Op.weightPorts`: `multiplier` when there is one, then `rest`. -/
def Op.Weighting.portNames : Op.Weighting → List String → List String
  | .weighted, rest => "multiplier" :: rest
  | .unweighted, rest => rest

/-- The names of `Op.SoftplusTail.ports`: `threshold` at the linear tail. -/
def Op.SoftplusTail.portNames : Op.SoftplusTail → List String
  | .smooth => []
  | .linear => ["threshold"]

/-- The names of `Op.ClampBounds.ports`: `min`, `max` or both, as `torch.clamp` names them. -/
def Op.ClampBounds.portNames : Op.ClampBounds → List String
  | .below => ["min"]
  | .above => ["max"]
  | .both => ["min", "max"]

/-- The names of `Op.CrossEntropyInput.ports`: the input and the target, and the epsilon of
probabilities. -/
def Op.CrossEntropyInput.portNames : Op.CrossEntropyInput → List String
  | .logits => ["x", "target"]
  | .probabilities => ["x", "target", "eps"]

end TorchLean

end

public meta section

open Lean Meta Elab Term

namespace TorchLean.Op.Columns

/-- A column that depends on attributes: the function `fn` applied to the binders `binders`, and
every value it may take, as the op table lists them. -/
structure ByBinders where
  /-- The binders, in the order `fn` takes them. -/
  binders : List Name
  /-- The function. -/
  fn : Name
  /-- The words it may return. -/
  values : List String := []

/-- A stage in the override list: its name and meaning, and the Boolean function of binders under
which it exists, where it exists only under some attributes. -/
structure StageEntry where
  /-- The stage's word. -/
  name : String
  /-- What the value is. -/
  doc : String
  /-- When it exists, `none` for always. -/
  when? : Option ByBinders := none

/-- An axis an attribute picks: its word, whether it is a group, and its extents. -/
structure AxisEntry where
  /-- The axis's word. -/
  name : String
  /-- Whether it is a group of axes. -/
  group : Bool
  /-- Its extents, a function of binders returning `List Nat`. -/
  extents : ByBinders

/-- How one constructor's columns depart from the defaults. -/
structure Override where
  /-- The constructor, by its name in `Op`. -/
  ctor : String
  /-- Its kind, a constructor of `Op.Kind` by name. -/
  kind : Option Name := none
  /-- Its kind as a function of binders, returning an `Op.Kind`. -/
  kindBy : Option ByBinders := none
  /-- Its spec name. -/
  name : Option String := none
  /-- Its spec name as a function of binders, returning a `String`. -/
  nameBy : Option ByBinders := none
  /-- The names of the input ports written out in the declaration, in order. -/
  inputs : List String := []
  /-- The names of the output ports written out in the declaration, in order. -/
  outputs : List String := []
  /-- The stages. -/
  stages : List StageEntry := []
  /-- Attribute words of binders, in place of `attributeWords` and the snake_case form. -/
  attributes : List (Name × String) := []
  /-- Axis words of binders, in place of the snake_case form of the binder's name. -/
  axes : List (Name × List String) := []
  /-- The axes attributes pick. -/
  axesBy : List AxisEntry := []

/-- An override that only sets the kind. -/
def kindOf (k : Name) (ctors : List String) : List Override :=
  ctors.map fun c => { ctor := c, kind := some k }

/-- An override that sets the kind and the stages of each of `ctors`. -/
def staged (k : Name) (stages : List StageEntry) (ctors : List String) : List Override :=
  ctors.map fun c => { ctor := c, kind := some k, stages }

/-- The `reduced` axis an attribute picks. -/
def reducedAt (binders : List Name) (fn : Name) (group : Bool) : AxisEntry :=
  ⟨"reduced", group, ⟨binders, fn, []⟩⟩

/-- The stages of a softmax along `dim`. -/
def softmaxStages : List StageEntry := [
  ⟨"max", "the largest allowed entry of each fiber along `dim`", none⟩,
  ⟨"exp", "the exponentials of the entries less the maximum", none⟩,
  ⟨"denominator", "the sum of the exponentials", none⟩]

/-- The stages of attention: the scores and their softmax, and under the online schedule the
values that `Softmax.onlineStep` carries. -/
def attentionStages (online : Option ByBinders) : List StageEntry :=
  [⟨"products", "the products of the queries and the keys, before the scale", none⟩,
    ⟨"scores", "the scaled scores `scale * query keyᵀ`, before the mask", none⟩,
    ⟨"exp", "the exponentials of the masked scores less their row's maximum", none⟩,
    ⟨"weights", "the softmax of the masked scores over the keys", none⟩] ++
  online.toList.flatMap fun when => [
    ⟨"row_max", "the running maximum of each row's scores", some when⟩,
    ⟨"probs", "the exponentials of a block's scores less the running maximum", some when⟩,
    ⟨"row_sum", "the running sum of the exponentials", some when⟩,
    ⟨"out_acc", "the running sum of the values weighted by the exponentials", some when⟩,
    ⟨"lse", "the log of the sum of the exponentials plus the maximum", some when⟩]

/-- The stages of a normalization, whose statistics are `statistics`. -/
def normStages (statistics : String) : List StageEntry := [
  ⟨"statistics", statistics, none⟩,
  ⟨"normalize", "the centered input divided by the root", none⟩,
  ⟨"scale", "the product with the gain and the sum with the bias", none⟩]

/-- The stage of a scan, the value it carries from one step to the next. -/
def scanStage (carried : String) : StageEntry :=
  ⟨"state", s!"the value carried from one step to the next, {carried}", none⟩

/-- The attribute words of TorchLean's short binder names, wherever they occur. -/
def attributeWords : List (Name × String) :=
  [(`e, "element"), (`f, "fn"), (`lv, "left_vector"), (`rv, "right_vector")]

/-- The overrides of the constructors whose columns are not the defaults. -/
def overrides : List Override :=
  kindOf `activation ["relu", "sigmoid", "silu"] ++
  kindOf `select ["topkMask"] ++
  kindOf `movement ["reshape", "permute", "broadcast", "flip", "broadcastedIota", "slice",
    "indexAt", "cat"] ++
  kindOf `random ["rand", "randn"] ++
  kindOf `cast ["cast", "bitcast", "encodeIndex", "decodeIndex"] ++
  kindOf `matmul ["contract"] ++
  kindOf `elementwise ["mulDivJet", "special", "complexUnary"] ++
  kindOf `custom ["custom"] ++
  staged `fft [⟨"twiddles", "the entries `cos (2π j k / n)` and `sin (2π j k / n)` of the \
    transform's matrix", none⟩] ["rfft", "irfft"] ++
  [{ ctor := "softmax", kind := some `softmax, stages := softmaxStages,
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "logSoftmax", kind := some `softmax, stages := softmaxStages,
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "maskedSoftmax", kind := some `softmax, inputs := ["x", "mask"],
      stages := softmaxStages, axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "cumsum", kind := some `scan, stages := [scanStage "the running sum"],
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "cumprod", kind := some `scan, stages := [scanStage "the running product"],
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "cummax", kind := some `scan, outputs := ["values", "indices"],
      stages := [scanStage "the running maximum and its index"],
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "cummin", kind := some `scan, outputs := ["values", "indices"],
      stages := [scanStage "the running minimum and its index"],
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "selectiveScan", kind := some `scan, inputs := ["a", "b", "x", "h0"],
      stages := [scanStage "the hidden state `h t`"],
      axesBy := [reducedAt [`s, `dim] ``extentAt false] },
    { ctor := "mean", kind := some `reduce, axesBy := [reducedAt [`s, `dims] ``extentsAt true] },
    { ctor := "reduce", kind := some `reduce,
      nameBy := some ⟨[`op], ``reduceName, ["sum", "prod", "amax", "amin"]⟩,
      axesBy := [reducedAt [`s, `dims] ``extentsAt true] },
    { ctor := "pool", kind := some `reduce,
      nameBy := some ⟨[`op, `s], ``poolName,
        ["sum_pool{r}d", "max_pool{r}d", "min_pool{r}d", "avg_pool{r}d"]⟩,
      axesBy := [reducedAt [`window] ``windowCells true] },
    { ctor := "smoothMaxPool", kind := some `reduce, inputs := ["x", "beta"],
      axesBy := [reducedAt [`window] ``windowCells true] },
    { ctor := "gelu", kind := some `activation, stages := [
        ⟨"arg", "the argument of the gate: `x * √½`, or `√(2 / π) (x + 0.044715 x³)` in the \
          tanh form", none⟩,
        ⟨"gate", "`erf` or `tanh` of the argument", none⟩,
        ⟨"half", "`x * ½`", none⟩] },
    { ctor := "softplus", kind := some `activation, inputs := ["x", "beta"] },
    { ctor := "elu", kind := some `activation, inputs := ["x", "alpha", "scale", "input_scale"] },
    { ctor := "leakyReLU", kind := some `activation, name := some "leaky_relu",
      inputs := ["x", "negative_slope"] },
    { ctor := "clamp", kind := some `elementwise, inputs := ["x"] },
    { ctor := "scale", inputs := ["x", "factor"] },
    { ctor := "safeLogSoftplus", inputs := ["x", "eps"] },
    { ctor := "smoothAbs", inputs := ["x", "eps"] },
    { ctor := "safeDiv", inputs := ["x", "divisor"] },
    { ctor := "fullLike", inputs := ["x", "fill_value"] },
    { ctor := "nanToNum", inputs := ["x", "nan", "posinf", "neginf"] },
    { ctor := "select", name := some "where", inputs := ["condition", "x", "y"] },
    { ctor := "lerp", inputs := ["x", "end", "weight"] },
    { ctor := "addcmul", inputs := ["x", "tensor1", "tensor2", "value"] },
    { ctor := "addcdiv", inputs := ["x", "tensor1", "tensor2", "value"] },
    { ctor := "mulDiv", inputs := ["a", "b", "c"] },
    { ctor := "mulDivTangent", inputs := ["a", "b", "c", "da", "db", "dc"] },
    { ctor := "fma", inputs := ["x", "y", "z"] },
    { ctor := "atan2", inputs := ["y", "x"] },
    { ctor := "pow", inputs := ["x", "exponent"], attributes := [(`exponent, "exponent_role")] },
    { ctor := "complexPow", kind := some `elementwise, inputs := ["x", "exponent"] },
    { ctor := "straightThrough", inputs := ["encoded", "selected"] },
    { ctor := "isNaN", name := some "isnan" },
    { ctor := "isInf", name := some "isinf" },
    { ctor := "isFinite", name := some "isfinite" },
    { ctor := "shiftRight", name := some "bitwise_right_shift" },
    { ctor := "frexp", outputs := ["mantissa", "exponent"] },
    { ctor := "linear", kind := some `matmul, inputs := ["weight", "bias", "x"],
      axes := [(`inDim, ["in_features"]), (`outDim, ["out_features"])] },
    { ctor := "matmul", kind := some `matmul,
      axes := [(`m, ["rows"]), (`n, ["inner"]), (`p, ["cols"])] },
    { ctor := "scaledMatmul", kind := some `matmul, inputs := ["x", "y", "scale"],
      axes := [(`m, ["rows"]), (`n, ["inner"]), (`p, ["cols"])] },
    { ctor := "conv", kind := some `conv, inputs := ["weight", "bias", "x"],
      nameBy := some ⟨[`r], ``convName, ["conv{r}d"]⟩ },
    { ctor := "convTranspose", kind := some `conv, inputs := ["weight", "bias", "x"],
      nameBy := some ⟨[`r], ``convTransposeName, ["conv_transpose{r}d"]⟩ },
    { ctor := "scatter", inputs := ["x", "index", "src"],
      kindBy := some ⟨[`reduce], ``scatterKind, ["movement", "reduce"]⟩,
      nameBy := some ⟨[`reduce], ``scatterName, ["scatter", "scatter_add", "scatter_reduce"]⟩ },
    { ctor := "gather", kind := some `movement, inputs := ["x", "index"] },
    { ctor := "pad", kind := some `movement, inputs := ["x", "value"] },
    { ctor := "sort", kind := some `select, outputs := ["values", "indices"] },
    { ctor := "topk", kind := some `select, outputs := ["values", "indices"] },
    { ctor := "argmax", kind := some `select, outputs := ["indices"] },
    { ctor := "argmin", kind := some `select, outputs := ["indices"] },
    { ctor := "bernoulli", kind := some `random, inputs := ["p"] },
    { ctor := "dropout", kind := some `random, inputs := ["x", "sample", "p"],
      stages := [⟨"mask", "the entries kept, where the sample is at least `p`", none⟩] },
    { ctor := "embedding", kind := some `embedding, inputs := ["weight", "indices"],
      axes := [(`num, ["num_embeddings"]), (`dim, ["embedding_dim"])] },
    { ctor := "layerNorm", kind := some `norm, inputs := ["x", "weight", "bias", "eps"],
      axes := [(`lead, ["lead"])],
      stages := normStages "the mean of each fiber and the root of its variance" },
    { ctor := "batchNorm", kind := some `norm, inputs := ["x", "weight", "bias", "eps"],
      stages := normStages "the mean of each channel and the root of its variance",
      axesBy := [⟨"normalized", true, ⟨[`s, `dim], ``otherExtents, []⟩⟩,
        ⟨"num_features", false, ⟨[`s, `dim], ``extentAt, []⟩⟩] },
    { ctor := "batchNormRunning", kind := some `norm,
      inputs := ["x", "weight", "bias", "running_mean", "running_var", "eps"],
      stages := normStages "the root of the running variance plus `eps`",
      axesBy := [⟨"normalized", true, ⟨[`s, `dim], ``otherExtents, []⟩⟩,
        ⟨"num_features", false, ⟨[`s, `dim], ``extentAt, []⟩⟩] },
    { ctor := "scaledDotProductAttention", kind := some `attention,
      inputs := ["query", "key", "value", "scale"],
      stages := attentionStages (some ⟨[`schedule], ``online, []⟩) },
    { ctor := "attentionFromScores", kind := some `attention, inputs := ["scores", "value"],
      stages := (attentionStages none).filter (·.name ∈ ["exp", "weights"]) },
    { ctor := "multiheadAttention", kind := some `attention,
      inputs := ["q_proj", "k_proj", "v_proj", "out_proj", "x"], stages := attentionStages none,
      axes := [(`n, ["rows", "keys"]), (`numHeads, ["heads"]), (`headDim, ["depth"])] },
    { ctor := "mseLoss", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "l1Loss", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "huberLoss", kind := some `loss, inputs := ["x", "target", "delta"] },
    { ctor := "hingeLoss", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "poissonNLLLoss", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "logCoshLoss", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "binaryCrossEntropy", kind := some `loss, inputs := ["x", "target", "eps"] },
    { ctor := "binaryCrossEntropyWithLogits", kind := some `loss, inputs := ["x", "target"] },
    { ctor := "cosineLoss", kind := some `loss, name := some "cosine_embedding_loss",
      inputs := ["x", "target", "eps"] },
    { ctor := "crossEntropy", kind := some `loss },
    { ctor := "distillLoss", kind := some `loss, inputs := ["x", "teacher"] }]

/-- The port helpers, each with the function that names its ports and every name it gives. The
naming function takes the helper's arguments without those of type `Shape` and `Port`, an argument
of type `List Port` replaced by the names of its ports. -/
def portHelpers : List (Name × Name × List String) := [
  (``Op.maskPorts, ``Op.Masking.portNames, ["mask"]),
  (``Op.weightPorts, ``Op.Weighting.portNames, ["multiplier"]),
  (``Op.SoftplusTail.ports, ``Op.SoftplusTail.portNames, ["threshold"]),
  (``Op.ClampBounds.ports, ``Op.ClampBounds.portNames, ["min", "max"]),
  (``Op.CrossEntropyInput.ports, ``Op.CrossEntropyInput.portNames, ["x", "target", "eps"])]

/-- The snake_case form of a constructor's name: a capital starts a word after a lowercase letter or
a digit, and the last capital of a run starts one before a lowercase letter, so a run of capitals is
one word (`poissonNLLLoss` is `poisson_nll_loss`, `l1Loss` is `l1_loss`). -/
def snake (s : String) : String := Id.run do
  let cs := s.toList.toArray
  let mut out := ""
  for h : i in [0:cs.size] do
    let c := cs[i]
    if c.isUpper && i > 0 then
      let p := cs[i - 1]!
      let next := cs[i + 1]?
      if p.isLower || p.isDigit || (p.isUpper && next.any Char.isLower) then out := out.push '_'
    out := out.push c.toLower
  return out

/-- Whether `s` is a word a spec can write (lowercase ASCII letters, digits and `_`, starting with a
letter), with the holes `{r}` and `{i}` of a name family allowed. -/
def isWord (s : String) : Bool :=
  let t := (s.replace "{r}" "1").replace "{i}" "1"
  match t.toList with
  | c :: cs => c.isLower && cs.all fun c => c.isLower || c.isDigit || c == '_'
  | [] => false

/-- One entry of a port list: a written port, the ports of a helper (its naming term and every name
it gives), or ports built otherwise. -/
inductive Item where
  /-- A port written out, `p :: rest`. -/
  | port (p : Expr)
  /-- The ports of a port helper, named by the function `twin` at `args`, each with whether it is
  a port list still to be named, which may take any of `possible`. -/
  | helper (twin : Name) (args : Array (Expr × Bool)) (possible : List String)
      (shapes : Array Expr)
  /-- A list of ports built otherwise. -/
  | rest (ports : Expr)

/-- The entries of the port list `e`. A helper's arguments are read by the types of its
parameters: those of type `Shape` and `Port` are its shapes, one of type `List Port` is a port list
still to be named, and the others go to its naming function. -/
partial def items (e : Expr) : MetaM (Array Item) := do
  let e := e.cleanupAnnotations
  if e.isAppOfArity ``List.cons 3 then
    return #[.port e.appFn!.appArg!] ++ (← items e.appArg!)
  if e.isAppOfArity ``List.nil 1 then return #[]
  if let .const f _ := e.getAppFn then
    if let some (_, twin, possible) := portHelpers.find? (·.1 == f) then
      return ← forallTelescope (← inferType (e.getAppFn)) fun params _ => do
        let mut args := #[]
        let mut shapes := #[]
        for (a, x) in e.getAppArgs.zip params do
          let t := (← inferType x).cleanupAnnotations
          if t.isConstOf ``TorchLean.Shape || t.isConstOf ``TorchLean.Port then
            shapes := shapes.push a
          else
            let isPorts := t.isAppOfArity ``List 1 && t.appArg!.isConstOf ``TorchLean.Port
            args := args.push (a, isPorts)
        pure #[Item.helper twin args possible shapes]
  return #[.rest e]

/-- The written ports of a port list, its helpers' port lists included. -/
partial def writtenCount (e : Expr) : MetaM Nat := do
  let mut n := 0
  for i in ← items e do
    match i with
    | .port _ => n := n + 1
    | .helper _ args _ _ =>
      for (a, isPorts) in args do
        if isPorts then n := n + (← writtenCount a)
    | .rest _ => pure ()
  return n

/-- The default names of `n` written ports: `one` for one, `two` for two, `base` and the position
for more. -/
def defaults (n : Nat) (one : String) (two : List String) (base : String) : List String :=
  if n == 1 then [one] else if n == 2 ∧ two.length == 2 then two
  else (List.range n).map fun i => base ++ toString i

/-- The names of the ports of the list `e`, as a term of type `List String`, taking the names of
the written ports in order from the state, and every name it may take. -/
partial def namesOf (e : Expr) (base : String) :
    StateT (List String) MetaM (Expr × List String) := do
  let string := Lean.mkConst ``String
  let mut parts : Array Expr := #[]
  let mut possible : List String := []
  for i in ← items e do
    match i with
    | .port _ =>
      let names ← get
      let some n := names.head? | throwError "op columns: fewer port names than ports"
      set names.tail
      parts := parts.push (← mkListLit string [mkStrLit n])
      possible := possible ++ [n]
    | .helper twin helperArgs ps _ =>
      possible := possible ++ ps
      let mut args := #[]
      for (a, isPorts) in helperArgs do
        if isPorts then
          let (names, more) ← namesOf a base
          args := args.push names
          possible := possible ++ more
        else args := args.push a
      parts := parts.push (mkAppN (Lean.mkConst twin) args)
    | .rest ports =>
      parts := parts.push (mkApp2 (Lean.mkConst ``Op.Columns.indexed) (mkStrLit base) ports)
      possible := possible ++ [base ++ "{i}"]
  let nil ← mkListLit string []
  let expr ← parts.foldrM (fun p acc => mkAppM ``List.append #[p, acc]) nil
  return (expr, possible)

/-- The override of the constructor `c`, or the empty one. -/
def overrideOf (c : Name) : Override :=
  let short := c.lastComponentAsString
  (overrides.find? (·.ctor == short)).getD { ctor := short }

/-- The ports of the constructor whose fields are `fields`, applied by `mk`: its inputs and
outputs. -/
def ports (mk : Array Expr → Expr) (fields : Array Expr) : MetaM (Expr × Expr) := do
  let type ← whnfR (← inferType (mk fields))
  return (type.appFn!.appArg!, type.appArg!)

/-- The names of the input and output ports of a constructor, as terms, with every name each may
take. It fails where an override gives another number of names than the written ports. -/
def portNames (c : Name) (mk : Array Expr → Expr) (fields : Array Expr) :
    MetaM ((Expr × List String) × (Expr × List String)) := do
  let o := overrideOf c
  let (ins, outs) ← ports mk fields
  let side (e : Expr) (given : List String) (one : String) (two : List String) (base : String) :
      MetaM (Expr × List String) := do
    let n ← writtenCount e
    let names := if given.isEmpty then defaults n one two base else given
    unless names.length == n do
      throwError "op columns: {c} has {n} written ports and {names.length} names {names}"
    (namesOf e base).run' names
  return (← side ins o.inputs "x" ["x", "y"] "x", ← side outs o.outputs "out" [] "out")

/-- The binder of the constructor `c` named `n` among `fields`. -/
def binder (c : Name) (fields : Array Expr) (n : Name) : MetaM Expr := do
  for f in fields do
    if (← f.fvarId!.getDecl).userName.eraseMacroScopes == n then return f
  throwError "op columns: {c} has no binder {n}"

/-- The value of an attribute-dependent column: its function at the binders. -/
def applyBy (c : Name) (fields : Array Expr) (b : ByBinders) : MetaM Expr := do
  unless (← getEnv).contains b.fn do throwError "op columns: no function {b.fn} for {c}"
  mkAppM b.fn (← b.binders.toArray.mapM (binder c fields))

/-- The constructor of `Op.Kind` named `k`. -/
def kindConst (k : Name) : MetaM Expr := do
  let n := ``Op.Kind ++ k
  unless (← getEnv).contains n do throwError "op columns: no op kind {k}"
  return Lean.mkConst n

/-- The shape arguments of the ports of a port list, for the axes and the elementwise test, and
whether the list is written out to the end. -/
def shapesOf (e : Expr) : MetaM (Array Expr × Bool) := do
  let mut shapes := #[]
  let mut written := true
  for i in ← items e do
    match i with
    | .port p => shapes := shapes.push p.appArg!
    | .helper _ _ _ ss => shapes := shapes ++ ss; written := false
    | .rest r => shapes := shapes.push r; written := false
  return (shapes, written)

/-- Whether `e` mentions the local `x` outside its proofs. -/
def mentions (e : Expr) (x : FVarId) : MetaM Bool := do
  let e ← Meta.transform e (pre := fun t => do
    if ← isProof t then return .done (Lean.mkConst ``True) else return .continue)
  return e.containsFVar x

/-- The axes of a constructor as a term of type `List Op.Axis`, with their names. -/
def axesOf (c : Name) (mk : Array Expr → Expr) (fields : Array Expr) :
    MetaM (Expr × List String) := do
  let o := overrideOf c
  let (ins, outs) ← ports mk fields
  let shapes := (← shapesOf ins).1 ++ (← shapesOf outs).1
  let mut axes := #[]
  let mut names := []
  for f in fields do
    let decl ← f.fvarId!.getDecl
    unless decl.binderInfo.isImplicit do continue
    let type := decl.type.cleanupAnnotations
    let single := type.isConstOf ``Nat
    unless single || type.isConstOf ``TorchLean.Shape do continue
    let n := decl.userName.eraseMacroScopes
    let given := o.axes.find? (·.1 == n)
    unless given.isSome || (← shapes.anyM (mentions · f.fvarId!)) do continue
    let words := match given with
      | some (_, ws) => ws
      | none => let w := snake n.toString; if w.length < 2 then [] else [w]
    for w in words do
      let extents ← if single then mkListLit (Lean.mkConst ``Nat) [f] else pure f
      axes := axes.push (← mkAppM ``Op.Axis.mk #[mkStrLit w, extents, toExpr (!single)])
      names := names ++ [w]
  for (n, _) in o.axes do
    discard <| binder c fields n
  for a in o.axesBy do
    axes := axes.push (← mkAppM ``Op.Axis.mk
      #[mkStrLit a.name, ← applyBy c fields a.extents, toExpr a.group])
    names := names ++ [a.name]
  return (← mkListLit (Lean.mkConst ``Op.Axis) axes.toList, names)

/-- The types of the choices a spec sets at a constructor: an order site and a schedule. -/
def choiceTypes : List Name := [``TorchLean.Tensor.ReduceOrder, ``TorchLean.Softmax.Schedule]

/-- The attributes of a constructor: each explicit binder that is not a proof, a `Shape`, a list of
shapes or a choice (`choiceTypes`), with its word and binder name. -/
def attributesOf (c : Name) (fields : Array Expr) : MetaM (Array (String × Name)) := do
  let o := overrideOf c
  let mut out := #[]
  for f in fields do
    let decl ← f.fvarId!.getDecl
    unless decl.binderInfo.isExplicit do continue
    if ← isProp decl.type then continue
    let t := decl.type.cleanupAnnotations
    if t.isConstOf ``TorchLean.Shape then continue
    if t.isAppOfArity ``List 1 && t.appArg!.isConstOf ``TorchLean.Shape then continue
    if choiceTypes.any t.isConstOf then continue
    let n := decl.userName.eraseMacroScopes
    let word := match o.attributes.find? (·.1 == n), attributeWords.find? (·.1 == n) with
      | some (_, w), _ => w
      | none, some (_, w) => w
      | none, none => snake n.toString
    out := out.push (word, n)
  for (n, _) in o.attributes do
    discard <| binder c fields n
  return out

/-- Whether every port of a constructor is at one shape binder or is a scalar: the default kinds'
test. -/
def isElementwise (mk : Array Expr → Expr) (fields : Array Expr) : MetaM Bool := do
  let (ins, outs) ← ports mk fields
  let (si, wi) ← shapesOf ins
  let (so, wo) ← shapesOf outs
  unless wi && wo do return false
  let shapes := (si ++ so).filter fun s => !s.isAppOfArity ``List.nil 1
  match shapes[0]? with
  | some s => return s.isFVar && shapes.all (· == s)
  | none => return false

/-- The stages of the constructor `c` as a term of type `List Op.Stage`: each stage of the override,
those with a condition only where it holds. -/
def stagesOf (c : Name) (fields : Array Expr) : MetaM Expr := do
  let stage := Lean.mkConst ``Op.Stage
  let nil ← mkListLit stage []
  (overrideOf c).stages.foldrM (init := nil) fun s acc => do
    let one ← mkListLit stage [← mkAppM ``Op.Stage.mk #[mkStrLit s.name, mkStrLit s.doc]]
    let part ← match s.when? with
      | none => pure one
      | some b => mkAppM ``cond #[← applyBy c fields b, one, nil]
    mkAppM ``List.append #[part, acc]

/-- The term `fun ins outs (op : Op ins outs) => Op.casesOn op cases` of type `result`, whose case
of the constructor `c` is `case c mk fields` (`Op.siteCases`). -/
def columnCases (result : Expr) (case : Name → (Array Expr → Expr) → Array Expr → MetaM Expr) :
    TermElabM Expr :=
  siteCases (mkIdent ``TorchLean.Op) (Lean.mkConst ``TorchLean.Tensor.ReduceOrder) #[]
    (fun _ => pure result) fun mk fields _ _ => case (mk fields).getAppFn.constName! mk fields

/-- `op_column% k` is the function from an operator to its column `k`: `kind` (the override's kind
or `none`), `name`, `inputs` and `outputs` (the port names), `stages`, `attributes` or `axes`. -/
elab "op_column% " column:ident : term => do
  let string := Lean.mkConst ``String
  let strings ← mkAppM ``List #[string]
  match column.getId with
  | `kind =>
    let kind := Lean.mkConst ``Op.Kind
    columnCases (← mkAppM ``Option #[kind]) fun c _ fields => do
      let o := overrideOf c
      match o.kindBy, o.kind with
      | some b, _ => mkAppM ``Option.some #[← applyBy c fields b]
      | none, some k => mkAppM ``Option.some #[← kindConst k]
      | none, none => mkAppOptM ``Option.none #[kind]
  | `name =>
    columnCases string fun c _ fields => do
      let o := overrideOf c
      match o.nameBy, o.name with
      | some b, _ => applyBy c fields b
      | none, some n => pure (mkStrLit n)
      | none, none => pure (mkStrLit (snake c.lastComponentAsString))
  | `inputs => columnCases strings fun c mk fields => return (← portNames c mk fields).1.1
  | `outputs => columnCases strings fun c mk fields => return (← portNames c mk fields).2.1
  | `stages =>
    columnCases (← mkAppM ``List #[Lean.mkConst ``Op.Stage]) fun c _ fields => stagesOf c fields
  | `attributes =>
    let part := Lean.mkConst ``Op.Part
    columnCases (← mkAppM ``List #[part]) fun c _ fields => do
      mkListLit part (← (← attributesOf c fields).toList.mapM fun (w, n) => do
        mkAppM ``Op.Part.mk #[mkStrLit w, ← mkAppM ``Op.Part.Place.attribute #[toExpr n]])
  | `axes =>
    columnCases (← mkAppM ``List #[Lean.mkConst ``Op.Axis]) fun c mk fields =>
      return (← axesOf c mk fields).1
  | other => throwError "op columns: no column {other}"

/-- `op_kinds%`: every op kind, in declaration order. -/
elab "op_kinds%" : term => do
  mkListLit (Lean.mkConst ``Op.Kind)
    ((← getConstInfoInduct ``Op.Kind).ctors.map (Lean.mkConst ·))

/-- The checks of the override list `os` against the constructors `ctors` of `Op`: each override
names a constructor, and no constructor has two. -/
def checkOverrides (ctors : List Name) (os : List Override) : MetaM Unit := do
  for o in os do
    unless ctors.any (·.lastComponentAsString == o.ctor) do
      throwError "op columns: an override names {o.ctor}, which is no constructor of Op"
  unless (os.map (·.ctor)).Nodup do
    throwError "op columns: a constructor has two overrides"

/-- `op_column_rows%`: every constructor's row (`Op.Columns.Row`), in declaration order, after the
checks of the override list. -/
elab "op_column_rows%" : term => do
  let ctors := (← getConstInfoInduct ``TorchLean.Op).ctors
  checkOverrides ctors overrides
  let kinds := (← getConstInfoInduct ``Op.Kind).ctors.map (·.lastComponentAsString)
  let string := Lean.mkConst ``String
  let strings (xs : List String) : MetaM Expr := mkListLit string (xs.map mkStrLit)
  let mut rows := #[]
  let mut seen : Std.HashMap String String := {}
  for c in ctors do
    let o := overrideOf c
    let row ← forallTelescope (← getConstInfoCtor c).type fun fields _ => do
      let mk := mkAppN (Lean.mkConst c)
      let ((_, ins), (_, outs)) ← portNames c mk fields
      let (_, axes) ← axesOf c mk fields
      let attributes := (← attributesOf c fields).toList.map (·.1)
      discard <| stagesOf c fields
      let rowKinds ← match o.kindBy, o.kind with
        | some b, _ => do
          for v in b.values do discard <| kindConst (.mkSimple v)
          discard <| applyBy c fields b; pure b.values
        | none, some k => do discard <| kindConst k; pure [k.toString]
        | none, none => do
          unless ← isElementwise mk fields do
            throwError "op columns: {c} is not elementwise, so it needs a kind in the overrides"
          pure []
      let names ← match o.nameBy, o.name with
        | some b, _ => do discard <| applyBy c fields b; pure b.values
        | none, some n => pure [n]
        | none, none => pure [snake c.lastComponentAsString]
      pure (rowKinds, names, ins, outs, attributes, axes)
    let (rowKinds, names, ins, outs, attributes, axes) := row
    let stages := o.stages.map (·.name)
    let parts := ins ++ outs ++ stages.eraseDups ++ attributes
    for w in names ++ parts ++ axes do
      unless isWord w do throwError "op columns: `{w}` of {c} is not a word a spec can write"
    for side in [ins, outs, stages, attributes] do
      unless side.eraseDups.length == side.length do
        throwError "op columns: {c} has two parts of one name: {side}"
    for w in (parts ++ axes).eraseDups do
      unless (parts ++ axes).count w == 1 do
        throwError "op columns: {c} has two parts or axes named `{w}`"
    for n in names do
      if let some other := seen[n]? then
        throwError "op columns: {c} and {other} are both named `{n}`"
      seen := seen.insert n c.lastComponentAsString
      if kinds.contains n && rowKinds != [n] then
        throwError "op columns: {c} is named `{n}`, the word of a kind, and is not of that kind"
    let stageTerms ← o.stages.mapM fun s => mkAppM ``Op.Stage.mk #[mkStrLit s.name, mkStrLit s.doc]
    rows := rows.push (← mkAppM ``Op.Columns.Row.mk #[mkStrLit c.lastComponentAsString,
      ← strings rowKinds, ← strings names, ← strings ins, ← strings outs,
      ← mkListLit (Lean.mkConst ``Op.Stage) stageTerms, ← strings attributes, ← strings axes])
  mkListLit (Lean.mkConst ``Op.Columns.Row) rows.toList

end TorchLean.Op.Columns

end

@[expose] public section

namespace TorchLean

variable {ins outs : List Port}

/-- The op kind an override gives the operator, `none` where it is the default. -/
def Op.kindOverride? (op : Op ins outs) : Option Op.Kind := (op_column% kind) ins outs op

/-- The accuracy entry of the operator: `Op.Ulps.find?` at its constructor's name, `none` at an
operator that is not a function. -/
def Op.ulpsEntry (op : Op ins outs) : Option Op.Ulps := Op.Ulps.find? op.tag

/-- The op kind of the operator: the override's, else `Op.Kind.default` by its accuracy entry. -/
def Op.kind (op : Op ins outs) : Op.Kind :=
  op.kindOverride?.getD (Op.Kind.default op.ulpsEntry.isSome)

/-- The operator's name in specs, PyTorch's functional name where it has one. -/
def Op.specName (op : Op ins outs) : String := (op_column% name) ins outs op

/-- The names of the operator's input ports, in port order. -/
def Op.inputNames (op : Op ins outs) : List String := (op_column% inputs) ins outs op

/-- The names of the operator's output ports, in port order. -/
def Op.outputNames (op : Op ins outs) : List String := (op_column% outputs) ins outs op

/-- The operator's stages, those of the algorithm its attributes choose. -/
def Op.stages (op : Op ins outs) : List Op.Stage := (op_column% stages) ins outs op

/-- The operator's attributes, each with the binder that holds it. -/
def Op.attributes (op : Op ins outs) : List Op.Part := (op_column% attributes) ins outs op

/-- The parts of the operator: its input ports, its output ports, its stages, then its
attributes. -/
def Op.parts (op : Op ins outs) : List Op.Part :=
  op.inputNames.zipIdx.map (fun (n, i) => ⟨n, .input i⟩) ++
    op.outputNames.zipIdx.map (fun (n, i) => ⟨n, .output i⟩) ++
    op.stages.zipIdx.map (fun (s, i) => ⟨s.name, .stage i⟩) ++ op.attributes

/-- The named axes of the operator, with their extents. -/
def Op.axes (op : Op ins outs) : List Op.Axis := (op_column% axes) ins outs op

/-- Every op kind, in declaration order (`Op.Kind.mem_all`). -/
def Op.Kind.all : List Op.Kind := op_kinds%

/-- `Op.Kind.all` lists every op kind. -/
theorem Op.Kind.mem_all (k : Op.Kind) : k ∈ Op.Kind.all := by
  cases k <;> decide

/-- Every constructor's columns as data, in declaration order. -/
def Op.Columns.rows : List Op.Columns.Row := op_column_rows%

/-- Every operator has one input name per input port. -/
theorem Op.inputNames_length (op : Op ins outs) : op.inputNames.length = ins.length := by
  cases op <;> (try cases ‹Op.Masking›) <;> (try cases ‹Op.Weighting›) <;>
    (try cases ‹Op.SoftplusTail›) <;> (try cases ‹Op.ClampBounds›) <;>
    (try cases ‹Op.CrossEntropyInput›) <;>
    simp [Op.inputNames, Op.Columns.indexed_length, Op.Masking.portNames, Op.Weighting.portNames,
      Op.SoftplusTail.portNames, Op.ClampBounds.portNames, Op.CrossEntropyInput.portNames]

/-- Every operator has one output name per output port. -/
theorem Op.outputNames_length (op : Op ins outs) : op.outputNames.length = outs.length := by
  cases op <;> simp [Op.outputNames]

end TorchLean
