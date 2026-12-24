/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Wire

/-!
# The accuracy column of the op table

A spec's `ulps = k` lets a function's result lie up to `k` words of the node's output format from
the one computed at the choice (`Op.Choice.steps`, FloatLib's `Contract.steps`). This module is the
op table's entry for it: for each function operator, its range, whether it is monotone, its exact
points, and the bound of each backend at each precision with its source.

* `Op.Ulps.Backend`: `configured`, TorchLean's evaluator at a FloatLib IEEE format
  (`configuredBinaryContext`); `native`, the evaluator at Lean's `Float` and `Float32`, whose
  functions are C's `libm` except `expm1`, `log1p`, `erf`, `rsqrt` and `hypot`; `cuda`, LibTorch's
  CUDA kernels, whose functions are the CUDA Math API's; `libTorch`, its kernels on the CPU, whose
  functions are C's scalar `libm`; `xla`, XLA's compiled CPU code, which the JAX and StableHLO
  references are compared with.
* `Op.Ulps.Source`: a bound is `proved` by the named theorems, `documented` by its vendor, or
  `measured`, the largest error seen on a test suite.
* `Op.Ulps.Against`: what the words are counted from, the correctly rounded value (the meaning of
  `ulps`) or TorchLean's evaluator's value in the same format, as XLA's functions were measured.
* `Op.Ulps.table`: the entry of each function operator, by constructor name, read at an operator by
  `Op.ulpsEntry` (`TorchLean.Tensor.Op.Columns`).
* `Op.Ulps.default?`: a spec's default `ulps` at a precision, the largest bound counted from the
  correctly rounded value there. So every backend with such a bound meets the default.

Only `proved` bounds are theorems. A `documented` or `measured` bound is a premise of that backend's
refinement theorem and is listed in `docs/TRUST_BOUNDARIES.md`, never an assumption of a spec. The
CUDA Math API states each bound as the largest difference in ULPs it observed between the returned
value and the correctly rounded result, and glibc's `libm-test-ulps` as the largest one its tests
saw; both are read as that many words. A function with no bound at some backend has no entry
there: no theorem states the rounding of the configured `sin`, `cos`, `sinh`, `cosh`, `tanh` and
`pow`, and FloatLib's `erf` is proved to round once only where its enclosure certifies the result.

The range, monotonicity and exact points are those of the real function and of IEEE 754's special
values (IEEE 754-2019 section 9.2.1, C's Annex F). The range is the interval the function's values
lie in on its domain, the exact points give its values at the zeros, at one and at the infinities.
No spec reads them: `ulps = k` also allows a word within `k` that leaves the range or misses an
exact point. A backend keeps them by a premise of its refinement theorem. Exact points of the
two-argument functions `atan2`, `pow` and `hypot` are not listed.

`Op.Ulps.reference?` is the computable correctly rounded function a checker compares a run with.
Where it is `none` (`rsqrt`, `erf`) a bound can be stated but not checked on a run.
-/

@[expose] public section

namespace TorchLean

namespace Op.Ulps

/-- A backend TorchLean ships or checks runs of, as far as the accuracy of its functions goes. -/
inductive Backend where
  /-- TorchLean's evaluator at a FloatLib IEEE format, through `configuredBinaryContext`. -/
  | configured
  /-- TorchLean's evaluator at Lean's `Float` and `Float32`, whose functions compile to C's
  `libm` (glibc on Linux). -/
  | native
  /-- LibTorch's CUDA kernels, whose functions are the CUDA Math API's. -/
  | cuda
  /-- LibTorch's kernels on the CPU, which call the scalar functions of C's `libm` at every entry
  (glibc on Linux). -/
  | libTorch
  /-- XLA's compiled CPU code, as the JAX and StableHLO references run it. -/
  | xla
  deriving DecidableEq, Repr, Inhabited

/-- The backend's name in the op table, the name of its constructor. -/
def Backend.word (b : Backend) : String := (ctor_name% Backend) b

/-- The precisions a bound is stated at. -/
inductive Precision where
  /-- IEEE binary32. -/
  | binary32
  /-- IEEE binary64. -/
  | binary64
  /-- Every IEEE binary format FloatLib configures, binary32 and binary64 among them. -/
  | ieee
  deriving DecidableEq, Repr, Inhabited

/-- The precision's name in the op table, the name of its constructor. -/
def Precision.word (p : Precision) : String := (ctor_name% Precision) p

/-- Whether a bound stated at `stated` applies at the precision `p`. -/
def Precision.covers (stated p : Precision) : Bool :=
  stated == .ieee || stated == p

/-- Where a bound comes from. -/
inductive Source where
  /-- Theorems of TorchLean or FloatLib: the backend's function at a finite input with a finite
  result is the real function rounded once. -/
  | proved (theorems : List Lean.Name)
  /-- The vendor's documentation, by title and link. -/
  | documented (title link : String)
  /-- The largest error seen on a test suite, by title and link. -/
  | measured (title link : String)
  deriving DecidableEq, Repr, Inhabited

/-- The source's status in the op table: `proved`, `documented` or `measured`. -/
def Source.status (s : Source) : String := (ctor_name% Source) s

/-- What the words of a bound are counted from. -/
inductive Against where
  /-- The correctly rounded value of the real function at the input, the meaning of `ulps`. -/
  | correctlyRounded
  /-- TorchLean's evaluator's value at the input in the same format. -/
  | evaluator
  deriving DecidableEq, Repr, Inhabited

/-- The name of what a bound is counted from in the op table, the name of its constructor. -/
def Against.word (a : Against) : String := (ctor_name% Against) a

/-- One backend's bound at one precision. -/
structure Bound where
  /-- The backend. -/
  backend : Backend
  /-- The precision. -/
  precision : Precision
  /-- The words of the format the result may lie from the value `against` names. -/
  words : Nat
  /-- Where the bound comes from. -/
  source : Source
  /-- What the words are counted from. -/
  against : Against := .correctlyRounded
  deriving DecidableEq, Repr, Inhabited

/-- An end of a function's range: unbounded, a rational number `q`, or `q` times `π`. -/
inductive End where
  /-- No bound on this side. -/
  | unbounded
  /-- The rational number `q`. -/
  | rat (q : ℚ)
  /-- `q · π`. -/
  | pi (q : ℚ)
  deriving DecidableEq, Repr, Inhabited

/-- The special values an exact point names. -/
inductive Special where
  /-- `+0`. -/
  | posZero
  /-- `-0`. -/
  | negZero
  /-- `1`. -/
  | one
  /-- `-1`. -/
  | negOne
  /-- `+∞`. -/
  | posInf
  /-- `-∞`. -/
  | negInf
  deriving DecidableEq, Repr, Inhabited

/-- The special value's name in the op table, the name of its constructor. -/
def Special.word (v : Special) : String := (ctor_name% Special) v

/-- An exact point: the function's value at `input` is `output`, exactly. -/
structure Point where
  /-- The input. -/
  input : Special
  /-- The value there. -/
  output : Special
  deriving DecidableEq, Repr, Inhabited

/-- How a function of one argument is ordered on its domain. -/
inductive Monotone where
  /-- Increasing. -/
  | increasing
  /-- Decreasing. -/
  | decreasing
  /-- Neither, or a function of two arguments. -/
  | neither
  deriving DecidableEq, Repr, Inhabited

/-- The order's name in the op table, the name of its constructor. -/
def Monotone.word (m : Monotone) : String := (ctor_name% Monotone) m

end Op.Ulps

/-- The accuracy entry of a function operator. -/
structure Op.Ulps where
  /-- The function's name in C and in the CUDA Math API, such as `exp`. -/
  function : String
  /-- The computable correctly rounded function a checker compares a run with, `none` where FloatLib
  has none. -/
  reference? : Option Lean.Name
  /-- The lower and upper end of the interval the function's values lie in on its domain. -/
  range : Op.Ulps.End × Op.Ulps.End
  /-- How the function is ordered. -/
  monotone : Op.Ulps.Monotone
  /-- Its exact points. -/
  points : List Op.Ulps.Point
  /-- The bounds of the backends that state one. -/
  bounds : List Op.Ulps.Bound
  deriving DecidableEq, Repr, Inhabited

namespace Op.Ulps

/-- The bounds of `u` that apply at the precision `p`. -/
def boundsAt (u : Op.Ulps) (p : Precision) : List Bound :=
  u.bounds.filter (·.precision.covers p)

/-- The default `ulps` of a spec at the precision `p`: the largest bound counted from the correctly
rounded value there, `none` where no backend states one. -/
def default? (u : Op.Ulps) (p : Precision) : Option Nat :=
  ((u.boundsAt p).filter (·.against == .correctlyRounded)).foldl
    (fun acc b => some (max (acc.getD 0) b.words)) none

/-- The words of the bound of `backend` at the precision `p`, whatever they are counted from. -/
def window? (u : Op.Ulps) (backend : Backend) (p : Precision) : Option Nat :=
  ((u.boundsAt p).find? (·.backend == backend)).map (·.words)

/-- Whether a checker can compare a run with the correctly rounded value. -/
def checkable (u : Op.Ulps) : Bool := u.reference?.isSome

/-- The FloatLib correctly rounded function `f` of configured binary values. -/
def correctlyRounded (f : String) : Lean.Name :=
  .str `FloatLib.Floats.ExecFloat.Binary.CorrectlyRounded f

/-- The configured backend's bound: correctly rounded at every IEEE format, by `theorems`. -/
def configured (theorems : List Lean.Name) : List Bound :=
  [⟨.configured, .ieee, 0, .proved theorems, .correctlyRounded⟩]

/-- A binary32 and a binary64 bound of `backend` from `source`, counted from `against`. -/
def pair (backend : Backend) (source : Source) (single double : Nat)
    (against : Against := .correctlyRounded) : List Bound :=
  [⟨backend, .binary32, single, source, against⟩, ⟨backend, .binary64, double, source, against⟩]

/-- glibc 2.34's `libm-test-ulps` for x86_64, rounding to nearest. -/
def glibcUlps : Source :=
  .measured "glibc 2.34, sysdeps/x86_64/fpu/libm-test-ulps: the largest error its tests saw, \
    rounding to nearest (a function it does not list has none)"
    ("https://sourceware.org/git/?p=glibc.git;a=blob;" ++
      "f=sysdeps/x86_64/fpu/libm-test-ulps;hb=glibc-2.34")

/-- glibc's bounds at binary32 and binary64 for each of `backends`, which call its function. -/
def glibc (backends : List Backend) (single double : Nat) : List Bound :=
  backends.flatMap fun backend => pair backend glibcUlps single double

/-- The CUDA Math API's accuracy tables. -/
def cudaMathApi : Source :=
  .documented "CUDA Programming Guide, Mathematical Functions: the maximum ULP error, the largest \
    observed difference from the correctly rounded result"
    "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html"

/-- The CUDA Math API's bounds at binary32 and binary64. -/
def cuda (single double : Nat) : List Bound := pair .cuda cudaMathApi single double

/-- TorchLean's comparison of XLA's CPU functions with its own. -/
def xlaComparison : Source :=
  .measured "TorchLean's comparison of XLA's CPU functions with the IR's on the samples of its JAX \
    references: the largest distance seen, for the power at integral exponents and where \
    |y log x| < 1"
    ("https://github.com/lean-dojo/TorchLean/blob/main/docs/IR.md" ++
      "#how-the-checker-reports-these-differences")

/-- XLA's bounds at binary32 and binary64, counted from TorchLean's evaluator. -/
def xla (words : Nat) : List Bound := pair .xla xlaComparison words words .evaluator

/-- The theorems that the configured `exp`, `log`, `log1p` and `expm1` are FloatLib's correctly
rounded `f`, and that it rounds once. -/
def selected (selection : Lean.Name) (f : String) : List Lean.Name :=
  [selection, correctlyRounded s!"toReal_{f}_eq_roundAt"]

/-- The range `[0, ∞)`. -/
def nonnegative : End × End := (.rat 0, .unbounded)

/-- The range `[-1, 1]`. -/
def unit : End × End := (.rat (-1), .rat 1)

/-- No bound on either side. -/
def whole : End × End := (.unbounded, .unbounded)

/-- `f (+0) = +0` and `f (-0) = -0`. -/
def keepsZero : List Point := [⟨.posZero, .posZero⟩, ⟨.negZero, .negZero⟩]

/-- `f (±0) = 1`. -/
def oneAtZero : List Point := [⟨.posZero, .one⟩, ⟨.negZero, .one⟩]

/-- `f (±∞) = ±∞`. -/
def keepsInfinity : List Point := [⟨.posInf, .posInf⟩, ⟨.negInf, .negInf⟩]

/-- The exact points of `exp` and `exp2`. -/
def exponential : List Point := oneAtZero ++ [⟨.negInf, .posZero⟩, ⟨.posInf, .posInf⟩]

/-- The exact points of `log`, `log2` and `log10`. -/
def logarithm : List Point :=
  [⟨.one, .posZero⟩, ⟨.posZero, .negInf⟩, ⟨.negZero, .negInf⟩, ⟨.posInf, .posInf⟩]

/-- The exact points of `tanh` and `erf`. -/
def saturating : List Point := keepsZero ++ [⟨.posInf, .one⟩, ⟨.negInf, .negOne⟩]

/-- The accuracy entry of every function operator, by constructor name. The kind of these operators
is `function` (`Op.kind`). -/
def table : List (String × Op.Ulps) := [
  ("exp", ⟨"exp", correctlyRounded "exp", nonnegative, .increasing, exponential,
    configured (selected `TorchLean.ConfiguredBinary.exp_of_isIEEE "exp") ++
      glibc [.native, .libTorch] 1 1 ++ cuda 2 1⟩),
  ("log", ⟨"log", correctlyRounded "log", whole, .increasing, logarithm,
    configured (selected `TorchLean.ConfiguredBinary.log_of_isIEEE "log") ++
      glibc [.native, .libTorch] 1 1 ++ cuda 1 1⟩),
  ("expm1", ⟨"expm1", correctlyRounded "expm1", (.rat (-1), .unbounded), .increasing,
    keepsZero ++ [⟨.negInf, .negOne⟩, ⟨.posInf, .posInf⟩],
    configured (selected `TorchLean.ConfiguredBinary.expm1_of_isIEEE "expm1") ++
      glibc [.libTorch] 1 1 ++ cuda 1 1⟩),
  ("log1p", ⟨"log1p", correctlyRounded "logp1", whole, .increasing,
    keepsZero ++ [⟨.negOne, .negInf⟩, ⟨.posInf, .posInf⟩],
    configured (selected `TorchLean.ConfiguredBinary.log1p_of_isIEEE "logp1") ++
      glibc [.libTorch] 1 1 ++ cuda 1 1⟩),
  ("exp2", ⟨"exp2", correctlyRounded "exp2", nonnegative, .increasing, exponential,
    configured [`TorchLean.ConfiguredBinary.toReal_exp2] ++ glibc [.native] 1 1 ++ cuda 2 1⟩),
  ("log2", ⟨"log2", correctlyRounded "log2", whole, .increasing, logarithm,
    configured [`TorchLean.ConfiguredBinary.toReal_logb] ++ glibc [.native] 1 2 ++ cuda 1 1⟩),
  ("log10", ⟨"log10", correctlyRounded "log10", whole, .increasing, logarithm,
    configured [`TorchLean.ConfiguredBinary.toReal_logb] ++ glibc [.native] 2 2 ++ cuda 2 1⟩),
  ("sin", ⟨"sin", correctlyRounded "sin", unit, .neither, keepsZero,
    glibc [.native, .libTorch] 1 1 ++ cuda 2 2⟩),
  ("cos", ⟨"cos", correctlyRounded "cos", unit, .neither, oneAtZero,
    glibc [.native, .libTorch] 1 1 ++ cuda 2 2⟩),
  ("tan", ⟨"tan", correctlyRounded "tan", whole, .neither, keepsZero,
    configured [`TorchLean.ConfiguredBinary.toReal_tan] ++ glibc [.native] 1 0 ++ cuda 4 2⟩),
  ("asin", ⟨"asin", correctlyRounded "asin", (.pi (-1/2), .pi (1/2)), .increasing, keepsZero,
    configured [`TorchLean.ConfiguredBinary.toReal_asin] ++ glibc [.native] 1 1 ++ cuda 2 2⟩),
  ("acos", ⟨"acos", correctlyRounded "acos", (.rat 0, .pi 1), .decreasing, [⟨.one, .posZero⟩],
    configured [`TorchLean.ConfiguredBinary.toReal_acos] ++ glibc [.native] 1 1 ++ cuda 2 2⟩),
  ("atan", ⟨"atan", correctlyRounded "atan", (.pi (-1/2), .pi (1/2)), .increasing, keepsZero,
    configured [`TorchLean.ConfiguredBinary.toReal_atan] ++ glibc [.native] 1 1 ++ cuda 2 2⟩),
  ("atan2", ⟨"atan2", correctlyRounded "atan2", (.pi (-1), .pi 1), .neither, [],
    configured [`TorchLean.ConfiguredBinary.toReal_atan2] ++ glibc [.native] 2 0 ++ cuda 3 2⟩),
  ("sinh", ⟨"sinh", correctlyRounded "sinh", whole, .increasing, keepsZero ++ keepsInfinity,
    glibc [.native, .libTorch] 2 2 ++ cuda 3 2⟩),
  ("cosh", ⟨"cosh", correctlyRounded "cosh", (.rat 1, .unbounded), .neither,
    oneAtZero ++ [⟨.posInf, .posInf⟩, ⟨.negInf, .posInf⟩],
    glibc [.native, .libTorch] 2 2 ++ cuda 2 1⟩),
  ("tanh", ⟨"tanh", correctlyRounded "tanh", unit, .increasing, saturating,
    glibc [.native, .libTorch] 2 2 ++ cuda 2 1⟩),
  ("asinh", ⟨"asinh", correctlyRounded "asinh", whole, .increasing, keepsZero ++ keepsInfinity,
    configured [`TorchLean.ConfiguredBinary.toReal_asinh] ++ glibc [.native] 2 2 ++ cuda 3 3⟩),
  ("acosh", ⟨"acosh", correctlyRounded "acosh", nonnegative, .increasing,
    [⟨.one, .posZero⟩, ⟨.posInf, .posInf⟩],
    configured [`TorchLean.ConfiguredBinary.toReal_acosh] ++ glibc [.native] 2 2 ++ cuda 4 3⟩),
  ("atanh", ⟨"atanh", correctlyRounded "atanh", whole, .increasing,
    keepsZero ++ [⟨.one, .posInf⟩, ⟨.negOne, .negInf⟩],
    configured [`TorchLean.ConfiguredBinary.toReal_atanh] ++ glibc [.native] 2 2 ++ cuda 3 2⟩),
  ("pow", ⟨"pow", correctlyRounded "pow", whole, .neither, [],
    glibc [.native, .libTorch] 1 1 ++ cuda 4 2 ++ xla 1⟩),
  ("cbrt", ⟨"cbrt", `FloatLib.Floats.ExecFloat.Binary.rootn, whole, .increasing,
    keepsZero ++ keepsInfinity, configured [`TorchLean.Roundoff.toReal_cbrt] ++ cuda 1 1⟩),
  ("hypot", ⟨"hypot", `FloatLib.Floats.ExecFloat.Binary.hypot, nonnegative, .neither, [],
    configured [`TorchLean.Roundoff.toReal_hypot] ++
      [⟨.native, .binary32, 0,
        .proved [`TorchLean.Roundoff.toReal_ofFloat32_hypot, `TorchLean.Roundoff.toReal_hypot],
        .correctlyRounded⟩] ++
      cuda 3 2⟩),
  ("erf", ⟨"erf", none, unit, .increasing, saturating,
    glibc [.libTorch] 1 1 ++ cuda 2 2⟩),
  ("rsqrt", ⟨"rsqrt", none, nonnegative, .decreasing,
    [⟨.posZero, .posInf⟩, ⟨.negZero, .negInf⟩, ⟨.posInf, .posZero⟩], cuda 2 1 ++ xla 2⟩)]

/-- The entry of the constructor named `tag`, `none` at an operator that is not a function. -/
def find? (tag : String) : Option Op.Ulps :=
  (table.find? (·.1 == tag)).map (·.2)

end Op.Ulps

end TorchLean
