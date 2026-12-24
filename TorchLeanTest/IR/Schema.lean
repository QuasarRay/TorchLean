/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Artifact
public meta import TorchLean.NN.IR.Artifact

/-!
# The op schema and the codec generated from it

`records` holds a wire record of every constructor of `Op`, as the hand-written encoder of version
21 wrote them before `Op.encode` and `Op.decode` were generated from the schema: one per
constructor, two for `attentionFromScores` (with and without its optional weighting) and two for
`conv` and `pool`. The checks below decode each record and encode the operator again, which gives
the record back field for field, so the generated codec reads and writes what the hand-written one
did. `run` does the same, through JSON and byte for byte, for every operator record of the capture
documents in `TorchLeanTest/IR`.

The other checks: `Op.schema` lists each constructor once, in declaration order, which is the order
of the records. Every record has the fields its tag's entry lists, of the entry's kind where it
gives one, with the optional fields at most. The optional weighting decodes to its default when it
is left out. A record at another version, with an unknown tag, a field list of another length, a
field of another kind, an axis outside the rank or a proof attribute that fails decodes to nothing.
`Op.decode_encode` depends on the standard axioms only.
-/

@[expose] public section

namespace TorchLeanTest.IR.Schema

open TorchLean Lean

/-- A record of every constructor of `Op`, as version 21's hand-written encoder wrote it. -/
def records : List Op.Wire := [
  ⟨21, "relu", [.shape [6, 16]]⟩,
  ⟨21, "sigmoid", [.shape [3]]⟩,
  ⟨21, "tanh", [.shape [3]]⟩,
  ⟨21, "exp", [.shape [2, 3]]⟩,
  ⟨21, "abs", [.shape [2, 3]]⟩,
  ⟨21, "sqrt", [.shape [2, 1], .nat 0]⟩,
  ⟨21, "sin", [.shape [2, 3]]⟩,
  ⟨21, "cos", [.shape [2, 3]]⟩,
  ⟨21, "neg", [.shape [6], .element (.integer true 32)]⟩,
  ⟨21, "add", [.shape [2, 1], .element .scalar]⟩,
  ⟨21, "mul", [.shape [2, 4], .element .scalar]⟩,
  ⟨21, "maximum", [.shape [2, 3], .element .scalar]⟩,
  ⟨21, "log", [.shape [2, 3]]⟩,
  ⟨21, "detach", [.shape []]⟩,
  ⟨21, "straightThrough", [.shape [2, 3]]⟩,
  ⟨21, "softplus", [.shape [2, 3], .bool false]⟩,
  ⟨21, "silu", [.shape [2, 3]]⟩,
  ⟨21, "square", [.shape [2, 3]]⟩,
  ⟨21, "reciprocal", [.shape [2, 3]]⟩,
  ⟨21, "sub", [.shape [2, 4], .element .scalar]⟩,
  ⟨21, "div", [.shape [2, 1], .nat 0, .element .scalar]⟩,
  ⟨21, "minimum", [.shape [2, 3], .element .scalar]⟩,
  ⟨21, "cumsum", [.shape [4], .nat 0, .order .leftFold]⟩,
  ⟨21, "safeLogSoftplus", [.shape [2, 3]]⟩,
  ⟨21, "clamp", [.shape [2, 3], .nat 0, .bool false, .bool false]⟩,
  ⟨21, "scale", [.shape [2, 3]]⟩,
  ⟨21, "elu", [.shape [2, 3]]⟩,
  ⟨21, "leakyReLU", [.shape [2, 3]]⟩,
  ⟨21, "softmax", [.shape [6, 4], .nat 1]⟩,
  ⟨21, "logSoftmax", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "linear", [.shape [6], .nat 8, .nat 4]⟩,
  ⟨21, "attentionFromScores", [.shape [], .nat 2, .nat 3, .nat 4, .bool false, .bool false]⟩,
  ⟨21, "attentionFromScores", [.shape [], .nat 2, .nat 3, .nat 4, .bool true]⟩,
  ⟨21, "sort", [.shape [2, 5], .nat 1, .bool false, .element .scalar]⟩,
  ⟨21, "topk", [.shape [2, 5], .nat 1, .nat 2, .bool true]⟩,
  ⟨21, "gather", [.shape [1], .shape [1], .nats [0], .pairs [], .element .scalar]⟩,
  ⟨21, "rand", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "randn", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "sign", [.shape [2, 3]]⟩,
  ⟨21, "floor", [.shape [2, 3]]⟩,
  ⟨21, "ceil", [.shape [2, 3]]⟩,
  ⟨21, "round", [.shape [2, 3]]⟩,
  ⟨21, "trunc", [.shape [2, 3]]⟩,
  ⟨21, "frac", [.shape [2, 3]]⟩,
  ⟨21, "rsqrt", [.shape [2, 3]]⟩,
  ⟨21, "exp2", [.shape [2, 3]]⟩,
  ⟨21, "expm1", [.shape [2, 3]]⟩,
  ⟨21, "log2", [.shape [2, 3]]⟩,
  ⟨21, "log10", [.shape [2, 3]]⟩,
  ⟨21, "log1p", [.shape [2, 3]]⟩,
  ⟨21, "tan", [.shape [2, 3]]⟩,
  ⟨21, "asinh", [.shape [2, 3]]⟩,
  ⟨21, "acosh", [.shape [2, 3]]⟩,
  ⟨21, "atanh", [.shape [2, 3]]⟩,
  ⟨21, "atan", [.shape [2, 3]]⟩,
  ⟨21, "asin", [.shape [2, 3]]⟩,
  ⟨21, "acos", [.shape [2, 3]]⟩,
  ⟨21, "erf", [.shape [2, 3]]⟩,
  ⟨21, "atan2", [.shape [2, 3]]⟩,
  ⟨21, "fmod", [.shape [2, 3]]⟩,
  ⟨21, "remainder", [.shape [2, 3], .element .scalar]⟩,
  ⟨21, "hypot", [.shape [2, 3]]⟩,
  ⟨21, "copysign", [.shape [2, 5]]⟩,
  ⟨21, "fmax", [.shape [2, 3]]⟩,
  ⟨21, "fmin", [.shape [2, 3]]⟩,
  ⟨21, "nanToNum", [.shape [2, 3]]⟩,
  ⟨21, "select", [.shape [8], .element (.integer true 8)]⟩,
  ⟨21, "lerp", [.shape [2, 3]]⟩,
  ⟨21, "addcmul", [.shape [2, 3]]⟩,
  ⟨21, "addcdiv", [.shape [2, 3]]⟩,
  ⟨21, "mulDiv", [.shape [2, 3]]⟩,
  ⟨21, "mulDivTangent", [.shape [2, 3]]⟩,
  ⟨21, "mulDivJet", [.shape [2, 3], .nat 2]⟩,
  ⟨21, "gelu", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "sinh", [.shape [2, 3]]⟩,
  ⟨21, "cosh", [.shape [2, 3]]⟩,
  ⟨21, "safeInv", [.shape [2, 3]]⟩,
  ⟨21, "smoothAbs", [.shape [2, 3]]⟩,
  ⟨21, "safeDiv", [.shape [2, 3]]⟩,
  ⟨21, "pow", [.shape [2, 3], .element .scalar, .bool false]⟩,
  ⟨21, "cumprod", [.shape [2, 3], .nat 0, .order .leftFold]⟩,
  ⟨21, "cummax", [.shape [2, 5], .nat 1, .order .leftFold]⟩,
  ⟨21, "cummin", [.shape [2, 3], .nat 0, .order .leftFold]⟩,
  ⟨21, "mseLoss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "l1Loss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "huberLoss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "hingeLoss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "poissonNLLLoss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "logCoshLoss", [.shape [2, 3], .bool false]⟩,
  ⟨21, "binaryCrossEntropy", [.shape [2, 3], .bool false]⟩,
  ⟨21, "binaryCrossEntropyWithLogits", [.shape [2, 3]]⟩,
  ⟨21, "cosineLoss", [.shape [2, 3], .nats [0], .bool false]⟩,
  ⟨21, "crossEntropy", [.shape [2, 3], .nat 0, .bool false, .bool false]⟩,
  ⟨21, "distillLoss", [.shape [2, 3], .nat 0, .bool false]⟩,
  ⟨21, "reshape", [.shape [2, 1], .shape [2, 1], .element .scalar]⟩,
  ⟨21, "permute", [.shape [2, 3, 4], .nats [2, 0, 1], .shape [4, 2, 3], .element .scalar]⟩,
  ⟨21, "broadcast", [.shape [], .shape [3], .nats [], .element .scalar]⟩,
  ⟨21, "fullLike", [.shape [2, 3]]⟩,
  ⟨21, "dropout", [.shape [2, 3]]⟩,
  ⟨21, "embedding", [.nat 4, .nat 3, .shape [3]]⟩,
  ⟨21, "matmul", [.shape [], .shape [], .shape [], .nat 2, .nat 3, .nat 4, .bool false, .bool false,
    .order .leftFold]⟩,
  ⟨21, "scaledMatmul", [.shape [], .shape [], .shape [], .nat 2, .nat 3, .nat 4, .bool false,
    .bool false, .order .leftFold]⟩,
  ⟨21, "conv", [.shape [1, 1, 4], .shape [1, 1, 2], .nat 1, .nats [0, 1, 2], .nats [0, 1, 2],
    .nats [1], .nats [0], .nats [0], .nats [1], .nat 1, .shape [1]]⟩,
  ⟨21, "conv", [.shape [1, 2, 4, 4], .shape [3, 2, 2, 2], .nat 2, .nats [0, 1, 2, 3],
    .nats [0, 1, 2, 3], .nats [1, 1], .nats [0, 0], .nats [0, 0], .nats [1, 1], .nat 1,
    .shape [1]]⟩,
  ⟨21, "pool", [.shape [1, 1, 4], .nat 0, .nats [1, 1, 2], .nats [1, 1, 2], .nats [0, 0, 0],
    .nats [0, 0, 0], .nats [1, 1, 1], .bool false, .order .leftFold]⟩,
  ⟨21, "pool", [.shape [1, 2, 4, 4], .nat 1, .nats [1, 1, 2, 2], .nats [1, 1, 2, 2],
    .nats [0, 0, 0, 0], .nats [0, 0, 0, 0], .nats [1, 1, 1, 1], .bool false, .order .leftFold]⟩,
  ⟨21, "smoothMaxPool", [.shape [1, 1, 4], .nats [1, 1, 2], .nats [1, 1, 2], .nats [0, 0, 0],
    .nats [0, 0, 0], .nats [1, 1, 1], .bool false]⟩,
  ⟨21, "layerNorm", [.nat 2, .nat 4, .shape [2], .shape [4]]⟩,
  ⟨21, "batchNorm", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "batchNormRunning", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "multiheadAttention", [.shape [1], .nat 3, .nat 2, .nat 4, .nat 2, .bool true]⟩,
  ⟨21, "convTranspose", [.shape [1, 1, 4], .shape [1, 1, 2], .nat 1, .nats [0, 1, 2],
    .nats [0, 1, 2], .nats [1], .nats [0], .nats [0], .nats [0], .nats [1], .nat 1]⟩,
  ⟨21, "eq", [.shape [8], .element (.integer true 8)]⟩,
  ⟨21, "ne", [.shape [6], .element (.integer true 32)]⟩,
  ⟨21, "lt", [.shape [6], .element (.integer true 32)]⟩,
  ⟨21, "le", [.shape [], .element (.integer true 64)]⟩,
  ⟨21, "gt", [.shape [6], .element (.integer true 32)]⟩,
  ⟨21, "ge", [.shape [], .element (.integer true 64)]⟩,
  ⟨21, "isNaN", [.shape [2, 2]]⟩,
  ⟨21, "isInf", [.shape [2, 3]]⟩,
  ⟨21, "isFinite", [.shape [2, 3]]⟩,
  ⟨21, "logicalNot", [.shape [2, 5]]⟩,
  ⟨21, "logicalAnd", [.shape [6]]⟩,
  ⟨21, "logicalOr", [.shape []]⟩,
  ⟨21, "logicalXor", [.shape [2, 3]]⟩,
  ⟨21, "bitwiseAnd", [.bool true, .nat 64, .shape []]⟩,
  ⟨21, "bitwiseOr", [.bool true, .nat 64, .shape []]⟩,
  ⟨21, "bitwiseXor", [.bool false, .nat 32, .shape [2]]⟩,
  ⟨21, "bitwiseNot", [.bool false, .nat 0, .shape [2, 3]]⟩,
  ⟨21, "bitwiseLeftShift", [.bool false, .nat 64, .shape []]⟩,
  ⟨21, "shiftRight", [.bool false, .nat 64, .shape [], .bool false]⟩,
  ⟨21, "populationCount", [.bool false, .nat 0, .shape [2, 3]]⟩,
  ⟨21, "countLeadingZeros", [.bool false, .nat 0, .shape [2, 3]]⟩,
  ⟨21, "mulhi", [.bool false, .nat 32, .shape [2]]⟩,
  ⟨21, "bitcast", [.shape [2, 3], .nat 32, .nat 1, .nat 0]⟩,
  ⟨21, "cbrt", [.shape [2, 3]]⟩,
  ⟨21, "special", [.name "erfc", .nats [0], .shape [2, 3]]⟩,
  ⟨21, "nextafter", [.shape [2, 3]]⟩,
  ⟨21, "frexp", [.shape [2, 5]]⟩,
  ⟨21, "fma", [.shape [2, 3]]⟩,
  ⟨21, "complexUnary", [.name "exp", .shape [2, 3]]⟩,
  ⟨21, "complexPow", [.shape [2, 3]]⟩,
  ⟨21, "argmax", [.shape [2, 3], .nat 0, .bool false]⟩,
  ⟨21, "argmin", [.shape [2, 3], .nat 0, .bool false]⟩,
  ⟨21, "flip", [.shape [2, 3], .nats [0], .element .scalar]⟩,
  ⟨21, "broadcastedIota", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "cast", [.shape [2, 3], .nat 2]⟩,
  ⟨21, "encodeIndex", [.shape [2, 2], .nats [5], .bool true, .nat 32]⟩,
  ⟨21, "decodeIndex", [.shape [3], .nats [4], .bool true, .nat 64]⟩,
  ⟨21, "scaledDotProductAttention", [.shape [1], .nat 2, .nat 3, .nat 4, .nat 5, .bool true,
    .nat 2]⟩,
  ⟨21, "reduce", [.shape [2, 4], .nat 0, .nats [1], .bool true, .order .leftFold]⟩,
  ⟨21, "mean", [.shape [2, 4], .nats [1], .bool true, .order .leftFold]⟩,
  ⟨21, "contract", [.shape [2, 64], .shape [64, 3], .pairs [(1, 0)], .pairs [], .order .leftFold]⟩,
  ⟨21, "maskedSoftmax", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "slice", [.shape [3, 2], .nats [0], .nats [0], .nats [1], .nats [1], .element .scalar]⟩,
  ⟨21, "pad", [.shape [2, 3, 4], .nats [0, 1, 1], .nats [0, 0, 1], .nats [0, 1, 0],
    .element .scalar]⟩,
  ⟨21, "indexAt", [.shape [2, 3], .nat 0, .nat 0]⟩,
  ⟨21, "cat", [.shape [4, 2, 1], .nat 2, .nats [1, 1], .element (.integer true 64)]⟩,
  ⟨21, "scatter", [.shape [5, 2], .shape [4, 2], .nat 0, .nats [0, 1],
    .element (.integer true 64)]⟩,
  ⟨21, "topkMask", [.shape [6, 4], .nat 1, .nat 2]⟩,
  ⟨21, "bernoulli", [.shape [2, 3], .nat 0]⟩,
  ⟨21, "rfft", [.shape [2, 3], .nat 0, .nat 1]⟩,
  ⟨21, "irfft", [.shape [2, 3], .nat 0, .nat 1]⟩,
  ⟨21, "selectiveScan", [.shape [2, 3], .nat 0, .bool false, .bool false]⟩,
  ⟨21, "custom", [.name "exp", .shapes [[2, 3]], .shape [2, 3]]⟩]

/-- Whether the fields of `w` are those its tag's entry of `Op.schema` lists: the required ones,
and the optional ones at most, each of the entry's kind where it gives one. -/
def fitsSchema (w : Op.Wire) : Bool :=
  match Op.schema.find? (·.tag == w.tag) with
  | none => false
  | some entry =>
    (entry.fields.filter (!·.optional)).length ≤ w.fields.length &&
      w.fields.length ≤ entry.fields.length &&
      (w.fields.zip entry.fields).all fun (f, s) => s.kind.all (· == f.kind)

#guard records.all fun w => (Op.decode w).map Op.encode == some w
#guard (records.map (·.tag)).eraseDups == Op.schema.map (·.tag)
#guard (Op.schema.map (·.tag)).eraseDups.length == Op.schema.length
#guard records.all fitsSchema

-- The weighting of `attentionFromScores` is optional: left out, it is its default `.weighted`.
#guard (Op.decode ⟨21, "attentionFromScores",
    [.shape [], .nat 2, .nat 3, .nat 4, .bool false, .bool true]⟩).map Op.encode ==
  some ⟨21, "attentionFromScores", [.shape [], .nat 2, .nat 3, .nat 4, .bool false]⟩
#guard (Op.decode ⟨21, "attentionFromScores",
    [.shape [], .nat 2, .nat 3, .nat 4, .bool false, .bool false, .bool false]⟩).isNone

-- Records that name no operator.
#guard (Op.decode ⟨20, "relu", [.shape [2]]⟩).isNone
#guard (Op.decode ⟨21, "relus", [.shape [2]]⟩).isNone
#guard (Op.decode ⟨21, "relu", []⟩).isNone
#guard (Op.decode ⟨21, "relu", [.shape [2], .nat 0]⟩).isNone
#guard (Op.decode ⟨21, "relu", [.nat 2]⟩).isNone
#guard (Op.decode ⟨21, "softmax", [.shape [2, 3], .nat 2]⟩).isNone
#guard (Op.decode ⟨21, "topk", [.shape [2, 5], .nat 1, .nat 6, .bool true]⟩).isNone
#guard (Op.decode ⟨21, "add", [.shape [2], .element .bool]⟩).isNone

/-- info: 'TorchLean.Op.decode_encode' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Op.decode_encode

/-- The operator records in `json`: every object with the keys `version`, `tag` and `fields`. -/
partial def recordsIn (json : Json) : List Json :=
  match json with
  | .obj entries =>
    let here := if ["version", "tag", "fields"].all fun key => (json.getObjVal? key).isOk
      then [json] else []
    here ++ entries.toList.flatMap fun (_, value) => recordsIn value
  | .arr values => values.toList.flatMap recordsIn
  | _ => []

/-- Every operator record of the capture documents in `TorchLeanTest/IR` decodes, and the encoder
writes it back byte for byte (the compact JSON of `Json.ofOpRecord`). -/
def run : IO Unit := do
  let mut count := 0
  let files := (← System.FilePath.readDir "TorchLeanTest/IR").filter
    (·.path.extension == some "json")
  for file in files.qsort (·.fileName < ·.fileName) do
    let document ← IO.ofExcept (Json.parse (← IO.FS.readFile file.path))
    for json in recordsIn document do
      let record ← IO.ofExcept (TorchLean.Json.opRecord json)
      let some op := Op.decode record
        | throw (IO.userError s!"{file.fileName}: no operator has the record {json.compress}")
      let written := (TorchLean.Json.ofOpRecord (Op.encode op)).compress
      unless written == json.compress do
        throw (IO.userError s!"{file.fileName}: {json.compress} is written back as {written}")
      count := count + 1
  IO.println s!"op schema: {count} records of {files.size} documents written back byte for byte"

end TorchLeanTest.IR.Schema
