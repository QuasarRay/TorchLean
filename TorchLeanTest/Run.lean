/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Explain
public import TorchLean.Verify.Run.Check
public import TorchLeanTest.Witness
public meta import TorchLean.Verify.Run.Explain
public meta import TorchLeanTest.Witness

/-!
# Runs under settings

On the three-step binary32 trace of `TorchLeanTest.Witness` (an input, its exponential and the sum
of that) and on the same trace in float33:

* `#explain … under … on lean`: TorchLean's evaluator at every step, proved, at the choice each
  step's entry admits: the program's own order, or the pairwise order where a setting says so;
* `#explain … under … on cuda`: the capsule the CUDA profile selects for the exponential, checked
  on each run, within the CUDA Math API's bound, and the deterministic flat sum for the sum,
  proved for its Lean model, which turns on deterministic mode;
* the choice an entry is called at: the deterministic flat sum is the entry of the left fold, and
  LibTorch's exact order kernels run a pairwise sum where a setting pins it;
* refusals before anything runs, each naming the step and the setting: `ulps = 0` where the CUDA
  exponential is not correctly rounded, float33 on CUDA, and a program of index tuples, which a
  capture document does not hold;
* `run … on lean` on `x = [0, 0]`: the capture records the outputs, the choices, one hash per step
  and the fingerprint, with the hash of the resolved choices; the hashes are those
  of the reference run's trace, the record is allowed by the settings it ran under, and the full
  capture holds every step's outputs;
* the session runner of `cuda`, on an eager CPU session: the reference runtime's outputs and step
  hashes;
* `run … on cuda` in a build without LibTorch fails before anything runs, saying so;
* `#explain … on xla`: XLA's compiled code at every step, checked, and refusals before anything
  runs of an exponential, which has no stated XLA bound, and of a pinned sum order; `run … on xla`
  without a configured runtime (`TORCHLEAN_XLA`) is refused before anything runs, and with one, a
  program of a product and a sum gives its outputs, checked against the settings, and a sum of 64
  binary32 entries that XLA adds in another order than the left fold checks with XLA's revealed
  order;
* the kernel tables: the reference row honors every choice the plan gives, a fixed choice is
  within an entry that admits it, a capsule's family is refused by an entry that lists orders, a
  capsule runs the operator's own order only where its policy names it, and `KernelTable.pick`
  takes the strongest evidence;
* `run 1 2` is still an application of `run`.
-/

@[expose] public section

namespace TorchLeanTest.Run

open Lean TorchLean TorchLean.IR
open TorchLean.IR.Program (Value Machine)

/-! ## Settings and programs -/

/-- Every order. -/
abbrev Free : Settings := .every [⟨"sum_order = any", .free `sum_order⟩]

/-- The pairwise order at every order site. -/
abbrev Paired : Settings :=
  .every [⟨"sum_order = pairwise",
    .orders (· == .pairwise) (some [.pairwise]) (by simp)⟩]

/-- No word between an output and the computed one. -/
abbrev Exact : Settings := .every [⟨"ulps = 0", .steps 0⟩]

/-- Settings with an error on every program. -/
abbrev Misspelled : Settings :=
  { errors := fun _ => ["ulps = 0: layers typo matches no node of the program"] }

/-- The trace of `TorchLeanTest.Witness` as a typed program, with nothing in its payload. -/
def trace : TypedProgram :=
  ⟨TorchLeanTest.Witness.trace, { contents := Array.replicate 3 .none }, {}⟩

/-- The same trace in float33, the binary format of 33 bits with 8 exponent bits and 24 fraction
bits. -/
def trace33 : TypedProgram :=
  ⟨{ TorchLeanTest.Witness.trace with
      nodes := TorchLeanTest.Witness.trace.nodes.map fun n =>
        { n with scalar := some (.binary (.ieee 8 24)) } },
    { contents := Array.replicate 3 .none }, {}⟩

/-- The input `x = [0, 0]` in binary32. -/
def zeros : Array (Value Machine.reference) :=
  match loadValue Machine.reference (TorchLeanTest.Witness.vector 0 0) with
  | .ok v => #[v]
  | .error _ => #[]

/-! ## Plans -/

/--
info: `trace` under `Free` on lean:
  step 0: runs as declared
  step 1 (a node of `exp`): TorchLean's evaluator, proved, at the operator's own choice
    sum_order = any
  step 2 (a node of `sum`): TorchLean's evaluator, proved, at the operator's own choice
    sum_order = any
sets: nothing
-/
#guard_msgs in
#explain trace under Free on lean

/--
info: `trace` under `Paired` on lean:
  step 0: runs as declared
  step 1 (a node of `exp`): TorchLean's evaluator, proved, at the operator's own choice
    sum_order = pairwise
  step 2 (a node of `sum`): TorchLean's evaluator, proved, at the choice `order` in the pairwise
  order
    sum_order = pairwise
sets: nothing
-/
#guard_msgs (whitespace := lax) in
#explain trace under Paired on lean

/--
info: `trace` under `Free` on cuda:
  step 0: runs as declared
  step 1 (a node of `exp`): libtorch.exp, checked on each run, trusting the value contract of
  `libtorch.exp`, at the choice within 2 words
    sum_order = any
  step 2 (a node of `sum`): the deterministic flat sum, proved for its Lean model, its agreement
  with the model checked on TorchLeanTest/CUDA/ReduceTree.lean and TorchLeanTest/CUDA/Order.lean, at
  the choice `order` in the grid-256-65535 order, the backend's entry called at the choice `order`
  in the left order
    sum_order = any
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = true
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain trace under Free on cuda

/--
info: `trace` under `Exact` on cuda: refused before running:
  step 1 (a node of `exp`): no kernel of cuda honors the settings there
  (ulps = 0); `libtorch.exp`: its outputs lie up to 2 words
  from the computed ones, and the settings allow 0
-/
#guard_msgs (whitespace := lax) in
#explain trace under Exact on cuda

/--
info: `trace` under `Paired` on cuda:
  step 0: runs as declared
  step 1 (a node of `exp`): libtorch.exp, checked on each run, trusting the value contract of
  `libtorch.exp`, at the choice within 2 words
    sum_order = pairwise
  step 2 (a node of `sum`): libtorch.reduce_sum, checked on each run, trusting the value contract of
  `libtorch.reduce_sum`, at the choice `order` in the pairwise order
    sum_order = pairwise
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = false
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain trace under Paired on cuda

-- Settings with an error on the program refuse the run on every backend, as they refuse a check.
/--
info: `trace` under `Misspelled` on lean: refused before running:
  the settings have errors on the run's program:
  ulps = 0: layers typo matches no node of the program
-/
#guard_msgs (whitespace := lax) in
#explain trace under Misspelled on lean

/--
info: `trace33` under `Free` on cuda: refused before running:
  step 0: the CUDA backend computes binary32 and binary64, not
  binary(8,24,bias=127,encoding=FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.Encoding.ieee)
  (the settings there: sum_order = any)
-/
#guard_msgs (whitespace := lax) in
#explain trace33 under Free on cuda

/-- The matrix product of two 2 × 2 inputs declared pairwise, then the sum of its entries declared
pairwise, in binary32. -/
def productSum : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 (.value [2, 2]), .input 1 (.value [2, 2]),
      .op ⟨_, _, Op.matmul (batchA := []) (batchB := []) (batch := []) (m := 2) (n := 2) (p := 2)
        false false (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl [])
        (Shape.CanBroadcastTo.refl []) .pairwise⟩ #[⟨0, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.reduce (s := [2, 2]) .sum (List.finRange _) false
        (fun h => absurd h (by decide)) .pairwise⟩ #[⟨2, 0⟩]],
    { contents := Array.replicate 4 .none }, {}⟩

-- Where every order is free, each step takes the kernel of the strongest evidence whatever order it
-- declares, and the plan says at which choice the backend's entry is called: the left fold's.
/--
info: `productSum` under `Free` on cuda:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `matmul`): the reproducible product, proved, at the choice `order` in the tree
  order, products fused, the backend's entry called at the choice `order` in the left order
    sum_order = any
  step 3 (a node of `sum`): the deterministic flat sum, proved for its Lean model, its agreement
  with the model checked on TorchLeanTest/CUDA/ReduceTree.lean and TorchLeanTest/CUDA/Order.lean, at
  the choice `order` in the grid-256-65535 order, the backend's entry called at the choice `order`
  in the left order
    sum_order = any
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = true, torch.are_deterministic_algorithms_enabled() = true
trusts: the emitter and the runtime compiler: the launched kernel computes as its source denotes
(`Kernel.CUDA.Thread.Denotes`, `Kernel.CUDA.Block.Denotes`)
-/
#guard_msgs (whitespace := lax) in
#explain productSum under Free on cuda

-- Where a setting pins the pairwise order, LibTorch's kernels of an exact order run it.
/--
info: `productSum` under `Paired` on cuda:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `matmul`): libtorch.matmul, checked on each run, trusting the value contract of
  `libtorch.matmul`, at the choice `order` in the pairwise order
    sum_order = pairwise
  step 3 (a node of `sum`): libtorch.reduce_sum, checked on each run, trusting the value contract of
  `libtorch.reduce_sum`, at the choice `order` in the pairwise order
    sum_order = pairwise
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = false
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain productSum under Paired on cuda

/-- The mean of a binary32 vector of four entries, a left fold. -/
def mean4 : TypedProgram :=
  opProgram (.binary .binary32) (Op.mean (s := [4]) (List.finRange _) false .leftFold)

-- LibTorch computes the mean of a left fold in an order of its own, which no check recomputes.
-- Where the settings leave the order free, the plan takes its kernel of the pairwise order instead.
/--
info: `mean4` under `Free` on cuda:
  step 0: runs as declared
  step 1 (a node of `mean`): libtorch.reduce_mean, checked on each run, trusting the value contract
  of `libtorch.reduce_mean`, at the choice `order` in the pairwise order
    sum_order = any
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = false
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain mean4 under Free on cuda

-- XLA's order of a mean is not known either, and it has no kernel of another, so the plan says that
-- a run may leave the step undecided.
/--
info: `mean4` under `Free` on xla:
  step 0: runs as declared
  step 1 (a node of `mean`): XLA, checked on each run, trusting XLA's compiled code, in an order not
  known here, so a run may leave the step undecided
    sum_order = any
sets: xla_allow_excess_precision = false, xla_cpu_enable_fast_math = false,
xla_cpu_enable_fast_min_max = false, xla_cpu_strict_dot_conv_math = true,
xla_gpu_enable_fast_min_max = false, platform = the one TORCHLEAN_XLA_PLATFORM names, cpu by default
trusts: XLA's compiler and runtime: the compiled module computes each StableHLO operation as the
specification says
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain mean4 under Free on xla

/-- The maximum of a binary32 vector of four entries, a left fold. -/
def max4 : TypedProgram :=
  opProgram (.binary .binary32)
    (Op.reduce (s := [4]) .max (List.finRange _) false (by decide) .leftFold)

-- A maximum is the same in every order but for the payload of a NaN, so a setting that pins the
-- order of sums leaves every backend a kernel of it.
/--
info: `max4` under `Paired` on cuda:
  step 0: runs as declared
  step 1 (a node of `amax`): libtorch.reduce_max, checked on each run, trusting the value contract
  of `libtorch.reduce_max`, at the choice `order` in the pairwise order
    sum_order = pairwise
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = false
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain max4 under Paired on cuda

/--
info: `max4` under `Paired` on xla:
  step 0: runs as declared
  step 1 (a node of `amax`): XLA, checked on each run, trusting XLA's compiled code, at the choice
  `order` in the pairwise order
    sum_order = pairwise
sets: xla_allow_excess_precision = false, xla_cpu_enable_fast_math = false,
xla_cpu_enable_fast_min_max = false, xla_cpu_strict_dot_conv_math = true,
xla_gpu_enable_fast_min_max = false, platform = the one TORCHLEAN_XLA_PLATFORM names, cpu by default
trusts: XLA's compiler and runtime: the compiled module computes each StableHLO operation as the
specification says
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain max4 under Paired on xla

/-- The sum of a bfloat16 vector of four entries, a left fold. -/
def narrowSum : TypedProgram :=
  opProgram (.binary .bfloat16) (Op.reduce (s := [4]) .sum (List.finRange _) false (by simp))

/--
info: `narrowSum` under `Free` on xla: refused before running:
  step 1 (a node of `sum`): no kernel of xla honors the settings there (sum_order = any); xla has no
  kernel for `reduce`: XLA keeps partial sums narrower than binary32 in binary32
-/
#guard_msgs (whitespace := lax) in
#explain narrowSum under Free on xla

/-- An equality of a binary32 input with itself, whose output is Boolean. -/
def equality : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 (.value [2]),
      .op ⟨_, _, Op.eq (s := [2])⟩ #[⟨0, 0⟩, ⟨0, 0⟩]],
    { contents := Array.replicate 2 .none }, {}⟩

-- A step with no float output takes a row as every operator step does.
/--
info: `equality` under `Free` on cuda:
  step 0: runs as declared
  step 1 (a node of `eq`): libtorch.eq, checked on each run, trusting the value contract of
  `libtorch.eq`, at the operator's own choice
    sum_order = any
sets: torch.backends.cuda.matmul.allow_tf32 = false, torch.backends.cudnn.allow_tf32 = false,
torch.backends.cudnn.benchmark = false, torchlean.reproducible_conv = false,
torchlean.reproducible_matmul = false, torch.are_deterministic_algorithms_enabled() = false
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain equality under Free on cuda

/-- The pullback of a sum declared pairwise. -/
def sumPullback : TypedProgram :=
  ⟨{ nodes := #[⟨.node (.input 0 (.value [2])), some (.binary .binary32)⟩,
      ⟨.node (.input 1 (.value [])), some (.binary .binary32)⟩,
      ⟨.pullback (Conformance.sum 2 .pairwise) #[⟨0, 0⟩] #[#[⟨1, 0⟩]], some (.binary .binary32)⟩]
     outputs := #[⟨2, 0⟩] },
    { contents := Array.replicate 3 .none }, {}⟩

-- A pullback's own sums are left folds, whatever order its operator declares, so it runs as
-- declared, and settings that exclude the left fold there do not resolve.
/--
info: `sumPullback` under `Free` on lean:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `sum`): runs as declared
sets: nothing
-/
#guard_msgs (whitespace := lax) in
#explain sumPullback under Free on lean

/--
info: `sumPullback` under `Paired` on lean: refused before running:
  sum_order = pairwise: at step 2 (a node of `sum`), a pullback, which runs as declared, its sums
  left folds
-/
#guard_msgs (whitespace := lax) in
#explain sumPullback under Paired on lean

/-- A program that returns index tuples, which have no words. -/
def tokens : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 ⟨.index [4], [2]⟩],
    { contents := Array.replicate 1 .none }, {}⟩

-- A capture document holds no index tuples, so every backend refuses the program before running it.
/--
info: `tokens` under `Free` on lean: refused before running:
  step 0: a capture document does not hold an input of index tuples, which have no words (the
  settings there: sum_order = any)
-/
#guard_msgs (whitespace := lax) in
#explain tokens under Free on lean

/-! ## XLA -/

/-- `x * x` of an input of two entries, then its sum, in binary32. -/
def squares : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 (.value [2]),
      .op ⟨_, _, Op.mul (s := [2])⟩ #[⟨0, 0⟩, ⟨0, 0⟩], .op (Conformance.sum 2 .leftFold) #[⟨1, 0⟩]],
    { contents := Array.replicate 3 .none }, {}⟩

/-- The sum of 64 binary32 entries. -/
def sum64 : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 (.value [64]),
      .op (Conformance.sum 64 .leftFold) #[⟨0, 0⟩]],
    { contents := Array.replicate 2 .none }, {}⟩

/-- The mean of 64 binary32 entries. -/
def mean64 : TypedProgram :=
  opProgram (.binary .binary32) (Op.mean (s := [64]) (List.finRange _) false .leftFold)

/-- The entries `k / 7 - 4` for `k < 64`, rounded to binary32, which XLA's CPU code adds in
another order than the left fold. -/
def sevenths : Array (Value Machine.reference) :=
  let words := (List.range 64).toArray.map fun k =>
    ((Float.ofNat k / 7.0 - 4.0).toFloat32).toBits.toNat
  match loadValue Machine.reference (tensorToJson (.binary .binary32) [64] words) with
  | .ok v => #[v]
  | .error _ => #[]

/--
info: `squares` under `Free` on xla:
  step 0: runs as declared
  step 1 (a node of `mul`): XLA, checked on each run, trusting XLA's compiled code, at the
  operator's own choice
    sum_order = any
  step 2 (a node of `sum`): XLA, checked on each run, trusting XLA's compiled code
    sum_order = any
sets: xla_allow_excess_precision = false, xla_cpu_enable_fast_math = false,
xla_cpu_enable_fast_min_max = false, xla_cpu_strict_dot_conv_math = true,
xla_gpu_enable_fast_min_max = false, platform = the one TORCHLEAN_XLA_PLATFORM names, cpu by default
trusts: XLA's compiler and runtime: the compiled module computes each StableHLO operation as the
specification says
checked after the run against the settings
-/
#guard_msgs (whitespace := lax) in
#explain squares under Free on xla

/--
info: `trace` under `Free` on xla: refused before running:
  step 1 (a node of `exp`): no kernel of xla honors the settings there
  (sum_order = any); xla has no kernel for `exp`: the op table states no
bound on its function's error there
-/
#guard_msgs (whitespace := lax) in
#explain trace under Free on xla

/--
info: `squares` under `Paired` on xla: refused before running:
  step 2 (a node of `sum`): no kernel of xla honors the settings there
  (sum_order = pairwise); `XLA`: it runs its sums in an
  order of its own
-/
#guard_msgs (whitespace := lax) in
#explain squares under Paired on xla

/-! ## Arguments and hashes -/

/-- The input of `trace` in binary64. -/
def zeros64 : Array (Value Machine.reference) :=
  #[Conformance.binary .binary64 [2] #[0, 0]]

/-- `trace` stored in binary64 by a `dtype` setting. -/
abbrev Double : Settings :=
  .every [⟨"dtype = binary64", .dtype [some (.binary .binary64)]⟩]

-- Only the inputs a `dtype` setting retypes are converted, from the type the program declares:
-- a binary64 argument of the binary32 program is refused where nothing retypes the input.
#guard !((IR.Program.castArguments trace.program trace.program zeros64).bind fun a =>
  (trace.inputsOfArgs a).map fun _ => ()).isOk
#guard ((retyped Double trace).bind fun p =>
  (IR.Program.castArguments trace.program p.program zeros).bind fun a =>
    (p.inputsOfArgs a).map fun _ => ()).isOk

-- A hash covers the whole of each word: `1` and `2` in binary128, whose low 64 bits are zero.
#guard outputsHash [(.binary .binary128, [], #[0x3fff * 2 ^ 112])] !=
  outputsHash [(.binary .binary128, [], #[0x4000 * 2 ^ 112])]

-- The Python package computes the same hashes, of a step's outputs and of the resolved choices:
-- `test_hashes_match_lean` of `scripts/checks/test_python_boundary.py` pins the same values.
#guard hashText (outputsHash [(.binary .binary32, [2], #[0x3F800000, 0x40000000]),
  (.binary .binary128, [], #[0x3fff * 2 ^ 112])]) == "01fd65e64733ae2d"
#guard Fingerprint.jsonHash
  ({ entries := #[], default := { rule := .covering } } : Choices).toJson == "73c8d7329bfc796b"

/-! ## Runs on the reference runtime -/

/-- A run of the trace on `lean` under `Free`, with the full capture where `full`. -/
def leanRun (full : Bool := false) : IO TorchLean.IR.Run :=
  runUnder `lean Free trace zeros { full }

/-- The run term gives the same run. -/
def leanRunTerm : IO TorchLean.IR.Run := run trace under Free on lean zeros

/-- The runs on the reference runtime: outputs, hashes, checks and the full capture. -/
def leanRuns : IO Unit := do
  let r ← leanRun
  let r' ← leanRunTerm
  -- The term and the function run the same.
  unless r.capture == r'.capture do throw <| IO.userError "the term and the function differ"
  -- The fingerprint holds the hash of the choices the settings resolve to, so it tells settings
  -- apart by what they admit.
  let choices (r : TorchLean.IR.Run) := (r.capture.getObjValD "fingerprint").getObjValD "choices"
  unless choices r != choices (← runUnder `lean Exact trace zeros) do
    throw <| IO.userError "the fingerprint does not tell `Free` from `Exact`"
  -- The outputs: `exp 0 + exp 0 = 2`.
  unless (r.capture.getObjValD "reference_outputs").compress ==
      (Json.arr #[tensorToJson (.binary .binary32) [] #[0x40000000]]).compress do
    throw <| IO.userError s!"outputs {(r.capture.getObjValD "reference_outputs").compress}"
  -- The hashes are those of the reference run's trace.
  let some hashes ← IO.ofExcept (NodeHashes.ofDocument r.capture)
    | throw <| IO.userError "no hashes"
  let a ← IO.ofExcept (trace.inputsOfArgs zeros)
  let some t := programRunAt trace (fun _ => {}) a
    | throw <| IO.userError "the reference run failed"
  let recomputed ← IO.ofExcept (traceHashes t)
  unless hashes.firstMismatch recomputed == none && hashes.steps.length == 3 do
    throw <| IO.userError "the hashes are not the reference run's"
  -- The record is allowed by the settings it ran under, and by `Exact`, since the evaluator ran.
  unless checkRecord Free r.capture.compress matches .ok (.allowed 3) do
    throw <| IO.userError "the capture is not allowed under Free"
  unless checkRecord Exact r.capture.compress matches .ok (.allowed 3) do
    throw <| IO.userError "the capture is not allowed under Exact"
  -- The settings member is there, with nothing set on the reference runtime.
  unless (Capture.Settings.ofDocument r.capture) matches .ok (some _) do
    throw <| IO.userError "no settings"
  -- The full capture holds the outputs of the two operator steps in its witness.
  let full ← leanRun (full := true)
  let steps := (full.capture.getObjValD "witness").getObjValD "steps"
  unless (steps.getArr?.toOption.map fun (a : Array Json) => a.size) == some 2 do
    throw <| IO.userError s!"the full capture's witness {steps.compress}"
  unless checkRecord Free full.capture.compress matches .ok (.allowed 3) do
    throw <| IO.userError "the full capture is not allowed under Free"
  IO.println "lean runs: outputs, hashes, checks and the full capture as expected"

/-! ## The program on an eager CPU session -/

/-- The session runner that the CUDA backend uses, on the CPU: the trace's outputs at binary32, the
same words as the reference runtime's, one list of outputs per step. -/
def cpuSession : IO Unit := do
  let doc ← IO.ofExcept do
    pure (Json.mkObj [("artifact", (← trace.artifact).toJson),
      ("arguments", ← valuesJson zeros.toList)])
  let words ← runOnSession Float32 Float.toFloat32 {} (.binary .binary32) doc
  unless words.outputs.compress ==
      (Json.arr #[tensorToJson (.binary .binary32) [] #[0x40000000]]).compress do
    throw <| IO.userError s!"session outputs {words.outputs.compress}"
  unless words.steps.size == 3 && (words.steps[1]!.map (·.length)) == some 1 do
    throw <| IO.userError "session steps"
  -- Its hashes are the reference run's.
  let a ← IO.ofExcept (trace.inputsOfArgs zeros)
  let some t := programRunAt trace (fun _ => {}) a
    | throw <| IO.userError "the reference run failed"
  let recomputed ← IO.ofExcept (traceHashes t)
  let hashes := words.steps.toList.zipIdx.filterMap fun (outs?, i) =>
    outs?.map fun outs => (i, outputsHash outs)
  unless hashes == recomputed do throw <| IO.userError "the session's hashes differ"
  IO.println "the program on a CPU session: the reference runtime's outputs and hashes"

/-! ## A run on CUDA without LibTorch -/

/-- In a build without LibTorch, a run on `cuda` fails before anything runs, saying so. -/
def cudaWithoutLibTorch : IO Unit := do
  if (← LibTorch.RuntimeStatus.query) != LibTorch.RuntimeStatus.notLinked then return
  match ← (runUnder `cuda Free trace zeros).toBaseIO with
  | .ok _ => throw <| IO.userError "a CUDA run without LibTorch returned"
  | .error e =>
    unless ((toString e).splitOn "without LibTorch").length > 1 do
      throw <| IO.userError s!"a CUDA run without LibTorch fails with {e}"
    IO.println "a CUDA run without LibTorch fails before running, saying so"

/-! ## Kernel tables -/

section Tables

open TorchLean.Backend

/-- The exponential at the trace's shape. -/
abbrev expOp := Op.exp (s := [2])

/-- The sum of a vector of two entries in the order `o`. -/
abbrev sumOp (o : Tensor.ReduceOrder) :=
  Op.reduce (s := [2]) .sum (List.finRange _) false (fun h => absurd h (by decide)) o

/-- An entry that lists the pairwise order at the sum's site. -/
def pairedEntry : Choices.Entry := { rule := .anyStart, orders := [("order", [.pairwise])] }

-- The evaluator's row, fixed at an entry, runs at a choice the entry admits.
#guard (((evaluatorRow.honors (sumOp .leftFold)).fix pairedEntry (.binary .binary32)
  (sumOp .leftFold) { orders := [("order", .pairwise)] }).within pairedEntry
  (.binary .binary32) (sumOp .leftFold))
-- A family of orders of its own is not within an entry that lists orders, and is within one that
-- lists none.
#guard !(Honors.family .anyStart 0 false).within pairedEntry (.binary .binary32)
  (sumOp .leftFold)
#guard (Honors.family .anyStart 0 false).within { rule := .anyStart } (.binary .binary32)
  (sumOp .leftFold)
-- Steps beyond the entry's are refused.
#guard !(Honors.family .pinned 2 false).within { rule := .anyStart, steps := 1 }
  (.binary .binary32) expOp

/-- The capsule the CUDA profile selects for the sum, with the reduction policy `r`. -/
def sumCapsule (r : ReductionPolicy) : Option KernelCapsule :=
  (cudaCapsule? #[] (sumOp .leftFold)).map fun c => { c with numericalPolicy := { reduction := r } }

-- A capsule's row runs the sum's own order only where its policy names it: a named site is that
-- order, and a policy that names no site, or no order at all, is the family of orders of its own.
#guard ((sumCapsule (.sites [("order", .pairwise)] false)).bind fun c =>
  capsuleHonors c (sumOp .leftFold) (some .binary32) {}) ==
    some (.exactly { orders := [("order", .pairwise)] })
#guard ((sumCapsule (.sites [] false)).bind fun c =>
  capsuleHonors c (sumOp .leftFold) (some .binary32) {}) == some (.family .anyStart 0 false)
#guard ((sumCapsule .notApplicable).bind fun c =>
  capsuleHonors c (sumOp .leftFold) (some .binary32) {}) == some (.family .anyStart 0 false)

/-- A checked row and a proved row of one operator. -/
def checkedRow : KernelRow :=
  { name := "checked", serves := fun _ => true, honors := fun _ => .any,
    evidence := .checked "a premise" }

-- `pick` takes the proved row, wherever it sits in the table.
#guard (KernelTable.pick [checkedRow, evaluatorRow] fun _ => true).map (·.name) ==
  some "TorchLean's evaluator"
#guard (KernelTable.pick [checkedRow] fun _ => true).map (·.name) == some "checked"
#guard (KernelTable.pick [checkedRow] fun _ => false).isNone

end Tables

/-- Runs on `xla`: refused before running without a configured runtime (`TORCHLEAN_XLA`); with one,
`squares` on `x = [0, 0]` gives `+0`, checked against `Free`, and the sum of `sevenths` is allowed
in the order XLA adds it in, which on the CPU is no left fold and is revealed from XLA's code. -/
def xlaRuns : IO Unit := do
  if ((← IO.getEnv xlaRuntimeVariable).getD "").isEmpty then
    match ← (runUnder `xla Free squares zeros).toBaseIO with
    | .ok _ => throw <| IO.userError "a run on xla without a runtime returned"
    | .error e =>
      unless (toString e).startsWith "run on xla: refused before running: no XLA runtime" do
        throw <| IO.userError s!"a run on xla without a runtime fails with {e}"
      IO.println "a run on xla without a configured runtime is refused before running"
    return
  let r ← run squares under Free on xla zeros
  let outputs := r.capture.getObjValD "reference_outputs"
  let bits : Json := match outputs with
    | .arr xs => (xs[0]?.map fun (o : Json) => o.getObjValD "bits").getD Json.null
    | _ => Json.null
  unless bits.compress == "[0]" do
    throw <| IO.userError s!"xla outputs {outputs.compress}"
  let s ← run sum64 under Free on xla sevenths
  unless s.verdict?.any (·.startsWith "allowed") do
    throw <| IO.userError s!"the sum on xla: {s.verdict?}"
  -- XLA's order of a mean is not revealed, so its run is allowed where the bits agree with the
  -- program's own order, and undecided where they do not.
  let m ← run mean64 under Free on xla sevenths
  unless m.verdict?.any fun v => v.startsWith "allowed" || v.startsWith "undecided" do
    throw <| IO.userError s!"the mean on xla: {m.verdict?}"
  -- The maximum of the two zeros is `+0` in either order, so XLA's has to be.
  let zeros4 := #[Conformance.binary .binary32 [4] #[0x80000000, 0, 0x80000000, 0x80000000]]
  let x ← run max4 under Free on xla zeros4
  unless x.verdict?.any (·.startsWith "allowed") do
    throw <| IO.userError s!"the maximum on xla: {x.verdict?}"
  -- The sum of the two infinities is a NaN, whose sign is the processor's choice.
  let infinities := #[Conformance.binary .binary32 [64]
    (#[0x7f800000, 0xff800000] ++ Array.replicate 62 0x3f800000)]
  let y ← run sum64 under Free on xla infinities
  unless y.verdict?.any fun v => v.startsWith "allowed" || v.startsWith "undecided: step 1" do
    throw <| IO.userError s!"the sum of infinities on xla: {y.verdict?}"
  IO.println s!"runs on xla: {r.verdict?.getD ""}; the sum of 64 entries \
    {s.verdict?.getD ""}; their mean {m.verdict?.getD ""}; the maximum of the two zeros \
    {x.verdict?.getD ""}; the sum of the two infinities {y.verdict?.getD ""}"

/-- The runs of this file, a host test of the suite. -/
def run : IO Unit := do
  leanRuns
  cpuSession
  cudaWithoutLibTorch
  xlaRuns

/-! ## `run` is still a name -/

namespace Name

/-- A local `run` of two arguments, private to this file. -/
private def run (a b : Nat) : Nat := a + b

example : run 1 2 = 3 := rfl

end Name

end TorchLeanTest.Run
