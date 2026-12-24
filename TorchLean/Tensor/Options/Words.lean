/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Options
public import FloatLib.Floats.Formats.BinaryInterchange.Rounding.Mode

/-!
# The words of TorchLean's option tables

The words of TorchLean's option tables, in the namespace `TorchLean.Options.Words`, which
configuration files open (`open TorchLean.Options.Words`): `cls`, `cuda`, `eval`, `mse`, `native`,
`projection` and the others below, each a constant `TorchLean.Options.Words.c : Options.Word c`.
The table of every option type with a value `c` coerces the word to it (`plain_options`), so
`pooling := cls` is `nn.ViT.Pooling.cls`. They are declared here, in a module that every table
imports, so that each table finds them. The table of FloatLib's rounding modes, which TorchLean's
conversions take, is here too, so that `(mode := down)` reads wherever the words do.

Library modules never open `TorchLean.Options.Words` and proofs never use a word, so
`simp [softplus]` and `#check softplus` read `softplus` as they read it without the words, whatever
else they open. Configuration code is an example, a guide page, a test or a Lean block of the
Markdown that opens it. The list is every name of a value of TorchLean's option types that the
options check (`TorchLean.Options.check`) finds unambiguous there: no other declaration of that
name is plain where another open of configuration code makes it so while the words are open
(`Tensor.sum` where an example opens `TorchLean.Tensor`), no declaration at the root has it, no
setting of an option type is called so, and at most one option type has a constructor with
arguments of that name. A value whose name is no word keeps its type's name, as
`Loss.Reduction.sum`. The check fails when a name it finds unambiguous is missing here, and when a
word here is not.

Formats are not words. A value that holds one of FloatLib's formats, as `Precision.binary32`, is
written by FloatLib's name of the format, `precision := binary32`, with the format opened by name
(`open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary32)`); the names of the
safetensors dtypes that hold a format with no name in FloatLib (`c64`, `f8e8m0` and the integers)
stay out of the words too, and keep their type's name. So does `Profiler.Dim.module`: the guide's
pages open Verso's `Verso.Genre.Manual.InlineLean`, whose role `module` a word would make
ambiguous there (the guide's generator checks its pages, `TorchLean.Options.checkPages`),
`Op.Masking.of`, which reads the masking off an optional mask, as a plain `of` would not say, and
`Op.matrixProduct`, which is declared after the table of `Op`.
-/

@[expose] public section

run_cmd TorchLean.Options.declareWords `TorchLean.Options.Words
          (except := #[`c64, `f8e8m0, `i8, `i16, `i32, `i64, `u8, `u16, `u32, `u64].map (·,
              "a safetensors dtype of a format with no name in FloatLib: formats are not words") ++
            #[(`module, "Verso's role `Verso.Genre.Manual.InlineLean.module` is plain in the \
              guide's pages, which open the words"),
              (`of, "`Op.Masking.of` reads the masking off an optional mask, which a plain `of` \
                does not say"),
              (`matrixProduct, "`Op.matrixProduct` is declared after the table of `Op`, which \
                gives the coercions")])
          #[`above, `adam, `adamW, `afterForward, `atenCalls, `atenLaunches,
            `attentionFromScores, `auto, `automatic, `avg, `away, `batchNormRunning, `below,
            `bernoulli, `beta, `binary, `bitcast, `bitwiseAnd, `bitwiseLeftShift, `bitwiseNot,
            `bitwiseOr, `bitwiseXor, `blocked, `both, `cacheHits, `call, `calls, `capsule, `checked,
            `choose, `chunk, `clampLog, `clampNegative, `clampProbability, `closed, `cls,
            `compileNs, `compiles, `complex, `complexPow, `complexUnary, `configured, `constant,
            `context, `cosine, `countLeadingZeros, `cpu, `crop, `crown, `csv, `cuda, `cudaTree,
            `cyclic, `decimal, `decodeIndex, `dense, `denseReference, `deterministic, `direct,
            `disabled, `distance, `doubleQ, `down, `downloadBytes, `droppedMarks, `elu, `encoded,
            `encodeIndex, `entrywise, `eval, `events, `exact, `expectedSarsa, `exponential,
            `external, `fma, `frexp, `frozen, `fullLike, `geluTanh, `halving, `hardtanh, `host,
            `hostReads, `ibp, `identity, `ids, `ieee, `indexAt, `inForward, `jsonFile,
            `kaimingUniform, `launches, `leadingPrefix, `leakyReLU, `leftFold, `libTorch,
            `linearWarmup, `live, `liveMarks, `logits, `maintained, `masked, `maskedSoftmax, `mse,
            `mulDiv, `mulhi, `multiStep, `muon, `named, `native, `nearestAway, `newtonSchulz,
            `nextafter, `npy, `numeric, `ofTree, `oneCycle, `oneLevel, `online, `only,
            `outputBounds, `phase, `populationCount, `posit, `prefer, `probabilities, `projection,
            `propagate, `puct, `qLearning, `rand, `randn, `rational, `real, `recordAndSave,
            `reduced, `reference, `region, `reorder, `replay, `reproducible, `resetAfter,
            `resetBefore, `reverse, `riffle, `running, `safeInv, `safeLogSoftplus, `sameShape,
            `sarsa, `scalarOperands, `scaledMatmul, `sequential, `sgd, `shiftRight, `silu, `skip,
            `smooth, `smoothAbs, `soap, `softplus, `split, `squashedGaussian, `staged, `standard,
            `stateless, `stride, `supplied, `sync, `tasks, `tensor, `tiled, `topkMask, `topLabel,
            `torch, `torchLean, `torchLeanTape, `towardZero, `tpu, `transpose, `trustedExternal,
            `twoLevel, `twoPass, `ucb, `unclamped, `unmasked, `unweighted, `up, `uploadBytes, `user,
            `value, `warmup, `warmupCosine, `weighted, `xavierOf, `xavierUniform, `zero]

/-- FloatLib's rounding modes, written as their words where TorchLean's conversions take one, as
`(mode := down)` or `(mode := towardZero)`. -/
plain_options FloatLib.Floats.Formats.BinaryInterchange.Model.IEEERoundingMode
