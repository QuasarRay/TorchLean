/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Map
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLeanTest.CUDA.Families
public import TorchLeanTest.Harness.CUDA

/-!
# The pointwise kernels against their programs and compositions

`checkHeader` checks that `csrc/libtorch/pointwise_kernels.h`, the kernels the native bridge
compiles, is `TorchLean.LibTorch.Pointwise.header`, the emission of the formulas' programs.

`run` runs every formula on CUDA buffers of binary32, binary64, binary16 and bfloat16 words that
cover the formats' classes: both zeros, the least subnormal, the subnormal and normal boundaries,
one, the largest finite number, both infinities, signaling and quiet NaNs with payloads, each
against each, and pseudo-random words. The bridge's formulas run through their buffer operations
(`cases`), the fused ones through `Pointwise.Fused.run`, and each output word is compared with the
formula's program evaluated on the CPU at the same inputs and constants
(`Kernel.Program.evalAt_eq_reference` says the kernel's expression computes the program's
reference). Where the program's result is one of its input words or a literal, which its
conditionals select, the word must be that word, a NaN's payload and sign included; where an
operation computed it and it is a NaN, any NaN passes, since IEEE 754 leaves that NaN's payload and
sign to the implementation (`evaluate` tells the two apart). In binary16 and bfloat16 the program is
the binary32 one with every operation rounded once to the format (`Kernel.Arithmetic.transfer`), as
ATen's operations round there. A program that calls a function of the vendor's math library (`exp`,
`log`, `log1p`, `tanh`, `sin`, `cos`, `sinh` or `cosh`, which IEEE 754 does not round once) has no
CPU evaluation with the device's function, so its words are compared with a composition of buffer
operations with the same function instead: ATen's operations for the arithmetic, the bridge's kernel
of the function, and the selections and comparisons whose kernels the same run checks against their
programs. A fused formula is compared with its own composition as well. The operations over an array
of buffers run on the words cut into parts of several lengths, which one launch over a table of
parts computes. The checks of the fused formulas come from `Pointwise.fused` when the check runs.

`checkBroadcasts` compares `Buffer.broadcastBinary`, whose kernel reads its operands in place, with
the operation on the broadcast operands, for every operation, at the maps of `Families.broadcasts`.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Pointwise

open TorchLean TorchLean.Kernel TorchLean.LibTorch TorchLean.LibTorch.Pointwise
open TorchLeanTest.Harness.CUDA (bufferWords dtypes)
open FloatLib.Floats.Native (Half BFloat16)

/-- `csrc/libtorch/pointwise_kernels.h` is the header of the formulas' kernels. -/
def checkHeader : IO Unit := do
  let expected ← IO.ofExcept header
  let committed ← IO.FS.readFile "csrc/libtorch/pointwise_kernels.h"
  unless committed == expected do
    throw <| IO.userError "csrc/libtorch/pointwise_kernels.h is not the emission of \
      TorchLean.LibTorch.Pointwise.header: run scripts/generate/pointwise.lean"
  IO.println s!"pointwise kernels: the header holds the kernels of {formulas.length} formulas: ok"

/-- A buffer operation computed by a formula: the formula's name, the operation on the formula's
tensor inputs at a parameter, the formula's constants at a parameter in a dtype, and the parameters
it runs at. -/
structure Case where
  /-- The formula's name in `TorchLean.LibTorch.Pointwise.formulas`. -/
  name : String
  /-- The operation on CUDA buffers, `none` at another count of inputs. -/
  device : Array Buffer → Float → Option Buffer
  /-- The operation over arrays of buffers, when it has one: its result at index `i` is `device` of
  the buffers at index `i`, one array of buffers for each tensor input. -/
  batched : Option (Array (Array Buffer) → Float → Option (Array Buffer)) := none
  /-- The constants at a parameter, rounded to the format as the native bridge rounds them. -/
  constants : DType → Float → Array Float := fun _ _ => #[]
  /-- The parameters. -/
  parameters : Array Float := #[0]
  /-- The operation composed of buffer operations, one for each operation of the formula, which a
  formula whose program calls a function of the vendor's math library is checked against. -/
  composed : Option (Array Buffer → Float → Option Buffer) := none
/-- `v` rounded to the native dtype. -/
def round : DType → Float → Float
  | .float32, v => v.toFloat32.toFloat
  | .float16, v => (Half.ofFloat v).toFloat
  | .bfloat16, v => (BFloat16.ofFloat v).toFloat
  | _, v => v

/-- The sigmoid of `x` composed of buffer operations: with `z = exp (-|x|)`, `1 / (z + 1)` where
`x > 0` and `z / (z + 1)` elsewhere. -/
def sigmoidComposed (x : Buffer) : Buffer :=
  let z := Buffer.exp (Buffer.neg (Buffer.abs x))
  let d := Buffer.add z (Buffer.fullLike x 1)
  Buffer.select (Buffer.gt x (Buffer.zerosLike x)) (Buffer.reciprocal d) (Buffer.div z d)

/-- `exp (0.5 min x 0)`, SiLU's exponential below zero, composed of buffer operations. -/
def siluExponential (x : Buffer) : Buffer :=
  Buffer.exp (Buffer.scale (Buffer.minimum x (Buffer.zerosLike x)) 0.5)

/-- SiLU composed of buffer operations, `Buffer.sigmoid` among them. -/
def siluComposed (x : Buffer) : Buffer :=
  let r := siluExponential x
  let tail := Buffer.div (Buffer.mul (Buffer.mul x r) r)
    (Buffer.add (Buffer.mul r r) (Buffer.fullLike x 1))
  Buffer.select (Buffer.gt x (Buffer.zerosLike x)) (Buffer.mul x (Buffer.sigmoid x)) tail

/-- SiLU's pullback at `x` of `g` composed of buffer operations. -/
def siluBackwardComposed (x g : Buffer) : Buffer :=
  let one := Buffer.fullLike x 1
  let r := siluExponential x
  let d := Buffer.add (Buffer.mul r r) one
  let tail := Buffer.div (Buffer.mul (Buffer.mul (Buffer.add x d) r) r) (Buffer.mul d d)
  let z := Buffer.exp (Buffer.neg (Buffer.abs x))
  let e := Buffer.add z one
  let positive := Buffer.add (Buffer.reciprocal e) (Buffer.mul x (Buffer.div z (Buffer.mul e e)))
  Buffer.mul (Buffer.select (Buffer.gt x (Buffer.zerosLike x)) positive tail) g

/-- GELU's constants `kappa`, `beta` and `3 kappa` in the native dtype, as the native bridge rounds
them: `beta` is the square root of `2` divided by `pi`, each operation rounded once. -/
def geluConstants (dtype : DType) : Float × Float × Float :=
  let r := round dtype
  let kappa := r 0.044715
  (kappa, r (Float.sqrt (r (2 / r 3.141592653589793))), r (3 * kappa))

/-- GELU's inner argument `beta (x + kappa x^3)` composed of buffer operations. -/
def geluInnerComposed (x : Buffer) : Buffer :=
  let (kappa, beta, _) := geluConstants (Buffer.dtype x)
  Buffer.scale (Buffer.add x (Buffer.scale (Buffer.mul (Buffer.mul x x) x) kappa)) beta

/-- GELU in its tanh approximation composed of buffer operations. -/
def geluComposed (x : Buffer) : Buffer :=
  let gate := Buffer.tanh (geluInnerComposed x)
  Buffer.mul (Buffer.scale x 0.5) (Buffer.add gate (Buffer.fullLike x 1))

/-- GELU's pullback at `x` of `g` composed of buffer operations, `Buffer.sigmoid` among them. -/
def geluBackwardComposed (x g : Buffer) : Buffer :=
  let (_, beta, coefficient) := geluConstants (Buffer.dtype x)
  let one := Buffer.fullLike x 1
  let zero := Buffer.zerosLike x
  let inner := geluInnerComposed x
  let gate := Buffer.sigmoid (Buffer.add inner inner)
  let z := Buffer.exp (Buffer.neg (Buffer.abs inner))
  let c := Buffer.div (Buffer.add z z) (Buffer.add (Buffer.mul z z) one)
  let sech := Buffer.mul c c
  let slope := Buffer.scale (Buffer.add (Buffer.mul (Buffer.scale x coefficient) x) one) beta
  let derivative := Buffer.select (Buffer.eq sech zero) zero
    (Buffer.mul (Buffer.mul x sech) slope)
  Buffer.mul (Buffer.scale (Buffer.add (Buffer.add gate gate) derivative) 0.5) g

/-- Settings of the Adam step for its parameter formula: the two bias-correction denominators, `ε`,
the decay and the scale of the update. They reach a reciprocal that overflows in binary32, a decay
of zero, zero, tiny and huge scales, and with the words of `inputWords` every branch of
`adamParameterOf`. -/
def adamSettings : Array (Float × Float × Float × Option Float × Float) :=
  #[(0.1, 0.001, 1e-8, none, -0.001), (1, 1, 1e-8, some (-1e-4), -0.01), (1, 1, 0, none, 1.5),
    (1e-40, 1e-40, 0.5, none, 0), (1, 1, 0, some 0, -0.0), (1, 1, 1e-30, none, -1e-38),
    (0.75, 1, 1e-30, some 0.5, 1e38)]

/-- The setting of `adamSettings` at the index `k`. -/
def adamSetting (k : Float) : Float × Float × Float × Option Float × Float :=
  adamSettings.getD k.toUSize.toNat (1, 1, 1, none, 1)

/-- The parameters of the Adam steps from the parameters `ps` and the new moments `ms` and `vs`, at
the setting `k`: with `β = 1`, the weight `-0` and zero gradients the step keeps the moments it is
given. -/
def adamParameters (ps ms vs : Array Buffer) (k : Float) : Array Buffer :=
  let (d₁, d₂, epsilon, decay, scale) := adamSetting k
  let denominators (d : Float) : FloatArray := ⟨Array.replicate ps.size d⟩
  (Buffer.adamSteps ps (ps.map (Buffer.zerosLike ·)) ms vs 1 (-0.0) 1 (-0.0) (denominators d₁)
    (denominators d₂) epsilon decay scale).map (·.1)

/-- The two moments of the Adam steps at the gradients `gs` and the moments `ms`, both updated with
the weights `β` and `1 - β`. -/
def adamMoments (gs ms : Array Buffer) (β : Float) : Array (Buffer × Buffer) :=
  let denominators : FloatArray := ⟨Array.replicate gs.size 1⟩
  (Buffer.adamSteps gs gs ms ms β (1 - β) β (1 - β) denominators denominators 1 none 0).map (·.2)

/-- The buffer operations the formulas compute. -/
def cases : List Case :=
  [ { name := "mean_update"
      device := fun xs w => Fused.two (Buffer.meanUpdate · · w) xs
      batched := some fun xs w => match xs with
        | #[means, samples] => some (Buffer.meanUpdates means samples w)
        | _ => none
      constants := fun dtype w => let w := round dtype w; #[round dtype (1 - w), w]
      parameters := #[1 / 3, 0.25, 0.5, 1, 1e-7, 0.999999] }
  , { name := "adam_first_moment"
      device := fun xs β => Fused.two (fun g m =>
        (Buffer.adamStep g g m m β (1 - β) β (1 - β) 1 1 1 none 0).2.1) xs
      batched := some fun xs β => match xs with
        | #[gs, ms] => some ((adamMoments gs ms β).map (·.1))
        | _ => none
      constants := fun dtype β => #[round dtype β, round dtype (1 - β)]
      parameters := #[0.9, 0.5, 1] }
  , { name := "adam_second_moment"
      device := fun xs β => Fused.two (fun g v =>
        (Buffer.adamStep g g v v β (1 - β) β (1 - β) 1 1 1 none 0).2.2) xs
      batched := some fun xs β => match xs with
        | #[gs, vs] => some ((adamMoments gs vs β).map (·.2))
        | _ => none
      constants := fun dtype β => #[round dtype β, round dtype (1 - β)]
      parameters := #[0.999, 0.5, 0] }
  , { name := "adam_parameter"
      device := fun xs k => match xs with
        | #[p, m, v] =>
          let (d₁, d₂, epsilon, decay, scale) := adamSetting k
          some (Buffer.adamStep p (Buffer.zerosLike p) m v 1 (-0.0) 1 (-0.0) d₁ d₂ epsilon decay
            scale).1
        | _ => none
      batched := some fun xs k => match xs with
        | #[ps, ms, vs] => some (adamParameters ps ms vs k)
        | _ => none
      constants := fun dtype k =>
        let (d₁, d₂, epsilon, decay, scale) := adamSetting k
        #[1 / d₁, d₁, 1 / d₂, d₂, epsilon, if decay.isSome then 1 else 0, decay.getD 0, scale].map
          (round dtype)
      parameters := (Array.range adamSettings.size).map (·.toFloat) }
  , { name := "max", device := fun xs _ => Fused.two Buffer.maximum xs }
  , { name := "min", device := fun xs _ => Fused.two Buffer.minimum xs }
  , { name := "fmax", device := fun xs _ => Fused.two Buffer.fmax xs }
  , { name := "fmin", device := fun xs _ => Fused.two Buffer.fmin xs }
  , { name := "relu", device := fun xs _ => Fused.one Buffer.relu xs }
  , { name := "relu_bwd", device := fun xs _ => Fused.two Buffer.reluBackward xs }
  , { name := "abs_bwd", device := fun xs _ => Fused.two Buffer.absBackward xs }
  , { name := "sqrt_clamp_negative"
      device := fun xs _ => Fused.one (Buffer.sqrt · .clampNegative) xs }
  , { name := "sqrt_clamp_negative_bwd"
      device := fun xs _ => Fused.two (Buffer.sqrtBackward · · .clampNegative) xs }
  , { name := "sqrt_bwd", device := fun xs _ => Fused.two (Buffer.sqrtBackward · ·) xs }
  , { name := "clamp", device := fun xs lo => Fused.one (Buffer.clamp · lo (lo + 3)) xs
      constants := fun dtype lo => #[round dtype lo, round dtype (lo + 3)]
      parameters := #[-1.5, 0, -0.0, 1e-40] }
  , { name := "clamp_bwd"
      device := fun xs lo => Fused.two (Buffer.clampBackward · · lo (lo + 3)) xs
      constants := fun dtype lo => #[round dtype lo, round dtype (lo + 3)]
      parameters := #[-1.5, 0] }
  , { name := "nan_to_num", device := fun xs v => Fused.one (Buffer.nanToNum · v (v + 1) (-v)) xs
      constants := fun dtype v => #[round dtype v, round dtype (v + 1), round dtype (-v)]
      parameters := #[0, 1e300, 2.5] }
  , { name := "nan_to_num_bwd", device := fun xs _ => Fused.two Buffer.nanToNumBackward xs }
  , { name := "quotient", device := fun xs n => Fused.one (Buffer.divCount · n.toUInt64) xs
      constants := fun _ n => #[n], parameters := #[1, 3, 98, 16777216] }
  , { name := "dropout", device := fun xs p => Fused.two (Buffer.dropout · · p) xs
      constants := fun dtype p => let p := round dtype p; #[p, round dtype (1 - p)]
      parameters := #[0.1, 0.5, 0] }
  , { name := "larger_share", device := fun xs _ => Fused.three (fun a b g =>
        (Buffer.maximumBackward a b g 1).1) xs }
  , { name := "smaller_share", device := fun xs _ => Fused.three (fun a b g =>
        (Buffer.minimumBackward a b g 1).1) xs }
  , { name := "huber_slope", device := fun xs d => Fused.one (Buffer.huberSlope · d) xs
      constants := fun dtype d => #[round dtype d], parameters := #[1, 0.5, 0] }
  , { name := "huber_terms", device := fun xs d => Fused.two (Buffer.huberTerms · · d) xs
      constants := fun dtype d => #[round dtype d], parameters := #[1, 0.5, 0] }
  , { name := "lt", device := fun xs _ => Fused.two Buffer.lt xs }
  , { name := "le", device := fun xs _ => Fused.two Buffer.le xs }
  , { name := "gt", device := fun xs _ => Fused.two Buffer.gt xs }
  , { name := "ge", device := fun xs _ => Fused.two Buffer.ge xs }
  , { name := "eq", device := fun xs _ => Fused.two Buffer.eq xs }
  , { name := "ne", device := fun xs _ => Fused.two Buffer.ne xs }
  , { name := "isnan", device := fun xs _ => Fused.one Buffer.isNaN xs }
  , { name := "isinf", device := fun xs _ => Fused.one Buffer.isInf xs }
  , { name := "isfinite", device := fun xs _ => Fused.one Buffer.isFinite xs }
  , { name := "mask", device := fun xs _ => Fused.two Buffer.mask xs }
  , { name := "select", device := fun xs _ => Fused.three Buffer.select xs }
  , { name := "axpy", device := fun xs c => Fused.two (Buffer.axpy · · c) xs
      constants := fun dtype c => #[round dtype c], parameters := #[0.5, -1, 1e-30] }
  , { name := "scaled_prod_exp", device := fun xs c => Fused.two (Buffer.scaledProdExp · · c) xs
      constants := fun dtype c => #[round dtype c], parameters := #[-2, 0.5, 3.25, -0.125, 1, 0]
      composed := some fun xs c =>
        Fused.two (fun x y => Buffer.exp (Buffer.mul (Buffer.scale x c) y)) xs }
  , { name := "sigmoid", device := fun xs _ => Fused.one Buffer.sigmoid xs
      composed := some fun xs _ => Fused.one sigmoidComposed xs }
  , { name := "silu", device := fun xs _ => Fused.one Buffer.silu xs
      composed := some fun xs _ => Fused.one siluComposed xs }
  , { name := "silu_bwd", device := fun xs _ => Fused.two Buffer.siluBackward xs
      composed := some fun xs _ => Fused.two siluBackwardComposed xs }
  , { name := "gelu", device := fun xs _ => Fused.one (Buffer.gelu · .tanh) xs
      constants := fun dtype _ => let (kappa, beta, _) := geluConstants dtype; #[kappa, beta]
      composed := some fun xs _ => Fused.one geluComposed xs }
  , { name := "gelu_bwd", device := fun xs _ => Fused.two (Buffer.geluBackward · · .tanh) xs
      constants := fun dtype _ =>
        let (kappa, beta, coefficient) := geluConstants dtype; #[kappa, beta, coefficient]
      composed := some fun xs _ => Fused.two geluBackwardComposed xs } ]

/-- A native dtype's name, the bytes of its words, and its words of infinity, of the quiet NaN bit
and of one. -/
def layout : DType → String × ℕ × UInt64 × UInt64 × UInt64
  | .float32 => ("binary32", 4, 0x7f800000, 0x00400000, 0x3f800000)
  | .float16 => ("binary16", 2, 0x7c00, 0x0200, 0x3c00)
  | .bfloat16 => ("bfloat16", 2, 0x7f80, 0x0040, 0x3f80)
  | _ => ("binary64", 8, 0x7ff0000000000000, 0x0008000000000000, 0x3ff0000000000000)

/-- Words that cover the classes of the dtype, as unsigned values: both signs of zero, of the least
subnormal, of the largest subnormal and the least normal, of one, of the largest finite number, of
infinity and of NaNs with payloads, then pseudo-random words. -/
def classWords (dtype : DType) : Array UInt64 := Id.run do
  let (_, width, infinity, quiet, one) := layout dtype
  let bits := 8 * width.toUInt64
  let sign : UInt64 := 1 <<< (bits - 1)
  let mantissa := 2 * quiet - 1
  let mut words := #[]
  for magnitude in [0, 1, mantissa, mantissa + 1, one, infinity - 1, infinity, infinity + 1,
      infinity + quiet - 1, infinity + quiet, infinity + quiet + 0x23, infinity + mantissa] do
    words := words.push magnitude |>.push (sign ||| magnitude)
  let mut state : UInt64 := 0x9e3779b97f4a7c15
  for _ in [0:2048] do
    state := state * 6364136223846793005 + 1442695040888963407
    words := words.push (state >>> (64 - bits))
  return words

/-- The words of `n` tensor inputs: every tuple of the first `special` words in the first two
inputs (the others cycling through them), then the other words, input `j` at a stride of its own. -/
def inputWords (words : Array UInt64) (special n : ℕ) : Array (Array UInt64) :=
  let rest := words.size - special
  let count := special * special + rest
  (Array.range n).map fun j => (Array.range count).map fun i =>
    if i < special * special then
      let k := if j == 0 then i / special else if j == 1 then i % special else (i + 7 * j) % special
      words[k]!
    else words[special + ((i - special * special) * (2 * j + 1) + 1013 * j) % rest]!

/-- The little-endian bytes of `words`, each `width` bytes. -/
def bytesOf (width : ℕ) (words : Array UInt64) : ByteArray :=
  Bytes.pushWords ByteArray.empty width UInt64.toNat words

/-- Whether `word` is a NaN of the dtype. -/
def isNaNWord (dtype : DType) (word : UInt64) : Bool :=
  let (_, _, infinity, quiet, _) := layout dtype
  infinity < word &&& (infinity ||| (2 * quiet - 1))

/-- The arithmetic `A` on values with the word they were read as, if any: a read and a literal
carry their word, an operation's result none, and a conditional the word of the value it selects.
The word is the input's own, a NaN's payload included, which a value of `Float32` or `Float` made by
`ofBits` need not keep. -/
def tagged {α : Type} (A : Arithmetic α) : Arithmetic (α × Option UInt64) where
  binary op x y := (A.binary op x.1 y.1, none)
  neg x := (A.neg x.1, none)
  compare op x y := A.compare op x.1 y.1
  fma x y z := (A.fma x.1 y.1 z.1, none)
  unary op x := (A.unary op x.1, none)
  test kind x := A.test kind x.1

/-- The words of `expression` on the CPU at the tensor inputs `inputs` and the constants
`constants`, in the arithmetic `A`, each with whether an operation computed it (`tagged`): where the
program selects one of the input words or a literal, that word itself. -/
def evaluate {α : Type} (A : Arithmetic α) (expression : Expr α [.index] .scalar)
    (ofWord : UInt64 → α) (toWord : α → UInt64)
    (inputs : Array (Array UInt64)) (constants : Array α) : Except String (Array (UInt64 × Bool)) :=
  let values := inputs.map (·.map ofWord)
  let read : Reader (α × Option UInt64) := fun op i =>
    if h : op < values.size then
      (Reader.ofArray values[op] op i).map fun x => (x, inputs[op]?.bind (·[i.toNat]?))
    else match constants[op - values.size]? with
      | some c => .ok (c, some (toWord c))
      | none => .error (.missingInput op)
  let expression := expression.map fun c => (c, some (toWord c))
  (Array.range ((values[0]?.map (·.size)).getD 0)).mapM fun i =>
    match expression.evalAt (tagged A) read i.toUInt64 with
    | .ok (_, some word) => .ok (word, false)
    | .ok (y, none) => .ok (toWord y, true)
    | .error e => .error s!"the program fails at {i}: {repr e}"

/-- `evaluate` of the formula's program in the native dtype, its failure labelled: in binary16 and
bfloat16 the binary32 program with its constants and every operation rounded to the format. -/
def evaluateIn (label : String) (dtype : DType) (formula : Formula)
    (inputs : Array (Array UInt64)) (constants : Array Float) : IO (Array (UInt64 × Bool)) :=
  let f32 := formula.float32
  let words := match dtype with
    | .float32 => evaluate f32.scalar.arithmetic f32.expression (Float32.ofBits ·.toUInt32)
        (·.toBits.toUInt64) inputs (constants.map Float.toFloat32)
    | .float16 => evaluate (f32.scalar.arithmetic.transfer Half.val Half.ofFloat32)
        (f32.expression.map Half.ofFloat32) (Half.ofBits ·.toUInt16) (·.toBits.toUInt64)
        inputs (constants.map Half.ofFloat)
    | .bfloat16 => evaluate
        (f32.scalar.arithmetic.transfer BFloat16.val BFloat16.ofFloat32)
        (f32.expression.map BFloat16.ofFloat32) (BFloat16.ofBits ·.toUInt16) (·.toBits.toUInt64)
        inputs (constants.map BFloat16.ofFloat)
    | _ => evaluate formula.float64.scalar.arithmetic formula.float64.expression Float.ofBits
        Float.toBits inputs constants
  match words with
  | .ok words => pure words
  | .error message => throw <| IO.userError s!"{label}: {message}"

/-- The first index where the device's words `got` are not the words `expected`, `none` if there
is none: a word an operation computed may be any NaN where the expected one is a NaN, a selected
word must be itself. -/
def mismatch (dtype : DType) (got : Array UInt64) (expected : Array (UInt64 × Bool)) : Option ℕ :=
  if got.size != expected.size then some got.size else
  (Array.range got.size).find? fun i =>
    let g := got[i]!
    let (e, computed) := expected[i]!
    !(g == e || (computed && isNaNWord dtype g && isNaNWord dtype e))

/-- Whether the formula's program calls a function of the vendor's math library in the dtype. -/
def callsVendorIn (formula : Formula) (dtype : DType) : Bool :=
  if dtype == .float64 then formula.float64.expression.callsVendor
  else formula.float32.expression.callsVendor

/-- The check of one case in one dtype. -/
def checkCase (case : Case) (dtype : DType) : IO Unit := do
  let some formula := formulas.find? (·.name == case.name)
    | throw <| IO.userError s!"no pointwise formula {case.name}"
  let (format, width, _) := layout dtype
  let words := inputWords (classWords dtype) 24 formula.tensors
  let buffers ← words.mapM fun w => Buffer.ofBytesIO (bytesOf width w) dtype
  let label := s!"{case.name} in {format}"
  let vendor := callsVendorIn formula dtype
  for p in case.parameters do
    let program ← evaluateIn label dtype formula words (case.constants dtype p)
    let expected ← match vendor, case.composed with
      | false, _ => pure program
      | true, some composed => do
          let some y := composed buffers p
            | throw <| IO.userError s!"{label}: the composition does not take the inputs"
          pure ((← bufferWords width y).zip (program.map (·.2)))
      | true, none => throw <| IO.userError s!"{label}: the program calls a function of the \
          vendor's math library and the case has no composition"
    let some y := case.device buffers p
      | throw <| IO.userError s!"{label}: the operation does not take the inputs"
    let got ← bufferWords width y
    if let some i := mismatch dtype got expected then
      throw <| IO.userError s!"{label} at {p}, entry {i}: the device gives {got[i]?}, the \
        {if vendor then "composition" else "program"} {expected[i]?.map (·.1)}"
    -- The parts of an operation over an array of buffers: lengths 1, 3, 200, 129 and the rest.
    if let some batched := case.batched then
      let cuts := #[0, 1, 4, 204, 333, expected.size]
      let bounds := cuts.zip (cuts.extract 1 cuts.size)
      let parts ← words.mapM fun w => bounds.mapM fun (a, b) =>
        Buffer.ofBytesIO (bytesOf width (w.extract a b)) dtype
      let some results := batched parts p
        | throw <| IO.userError s!"{label}: the operation over parts does not take the inputs"
      for ((a, b), result) in bounds.zip results do
        if let some i := mismatch dtype (← bufferWords width result) (expected.extract a b) then
          throw <| IO.userError s!"{label} over parts at {p}, part from {a}, entry {i}"

/-- The constants a fused formula's check runs at: none, or `0.5` and `1.75` for each. -/
def samples (count : ℕ) : Array (Array Float) :=
  if count == 0 then #[#[]] else #[Array.replicate count 0.5, Array.replicate count 1.75]

/-- The check of a fused formula in one dtype: `Fused.run` against its composition and, where
the program calls no vendor function, against its program. -/
def checkFused (fused : Fused) (dtype : DType) : IO Unit := do
  let formula := fused.formula
  let (format, width, _) := layout dtype
  let words := inputWords (classWords dtype) 24 formula.tensors
  let buffers ← words.mapM fun w => Buffer.ofBytesIO (bytesOf width w) dtype
  let label := s!"{formula.name} in {format}"
  for constants in samples formula.constants do
    let constants := constants.map (round dtype)
    let program ← evaluateIn label dtype formula words constants
    let some composed := fused.composed buffers constants
      | throw <| IO.userError s!"{label}: the composition does not take the inputs"
    let got ← bufferWords width (fused.run buffers constants)
    let composition := (← bufferWords width composed).zip (program.map (·.2))
    if let some i := mismatch dtype got composition then
      throw <| IO.userError s!"{label} at {constants}, entry {i}: the kernel gives {got[i]?}, the \
        composition {composition[i]?.map (·.1)}"
    unless callsVendorIn formula dtype do
      if let some i := mismatch dtype got program then
        throw <| IO.userError s!"{label} at {constants}, entry {i}: the kernel gives {got[i]?}, \
          the program {program[i]?.map (·.1)}"

/-- `Buffer.broadcastBinary` in one dtype at the maps of `Families.broadcasts`: one launch and the
words of the operation on the broadcast operands, a mask's selected NaNs exactly and an arithmetic
NaN as any NaN. -/
def checkBroadcasts (dtype : DType) : IO Unit := do
  let (format, width, _) := layout dtype
  let words := classWords dtype
  let take (stride : ℕ) (shape : Array ℕ) : IO Buffer :=
    Buffer.ofBytesIO (bytesOf width ((Array.range (shape.foldl (· * ·) 1)).map fun i =>
      words[(i * stride + 5 * (i / words.size)) % words.size]!)) dtype
  for (left, right, out) in Families.broadcasts do
    let x ← take 1 (left.elim out (·.1))
    let v ← take 7 right.1
    for op in [Buffer.BroadcastOp.add, .sub, .mul, .div, .mask] do
      let label := s!"broadcast {repr op} of {left} and {right} to {out} in {format}"
      let (got, launches, _) ← Harness.CUDA.countOf fun _ =>
        pure (Buffer.broadcastBinary op x v right.1 out right.2 left)
      unless launches == 1 do
        throw <| IO.userError s!"{label}: {launches} generated kernels launched, one expected"
      let whole := left.elim x fun (shape, map) => Buffer.broadcastTo x shape out map
      let expected := op.apply whole (Buffer.broadcastTo v right.1 out right.2)
      let expected := (← bufferWords width expected).map (·, op != .mask)
      let got ← bufferWords width got
      if let some i := mismatch dtype got expected then
        throw <| IO.userError s!"{label}, entry {i}: the kernel gives {got[i]?}, the composition \
          {expected[i]?.map (·.1)}"

/-- Every case and every fused formula in every native dtype, after checking that every formula of
the bridge has a case, and the broadcasts read in place. -/
def run : IO Unit := do
  for formula in bridge do
    let of := cases.filter (·.name == formula.name)
    if of.isEmpty then
      throw <| IO.userError s!"the pointwise formula {formula.name} has no case"
    for dtype in dtypes do
      if formula.sixteen || !(dtype matches .float16 | .bfloat16) then
        for case in of do checkCase case dtype
  for formula in fused do
    for dtype in dtypes do
      checkFused formula dtype
  for dtype in dtypes do
    checkBroadcasts dtype
  IO.println s!"pointwise kernels: {cases.length} buffer operations and {fused.length} fused \
    formulas give their programs' words, or their compositions' where a program calls a vendor \
    function, in the four native dtypes, selected words exactly, and broadcasts read in place \
    give the broadcast operands' words: ok"

end TorchLeanTest.CUDA.Pointwise
