/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.DeepDives.Floats.RoundingBugs
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Runtime
public import TorchLean.NN.Session.Lifecycle
public import TorchLeanTest.Data.Readers
public import TorchLeanTest.IR.Pointwise
public import TorchLeanTest.CUDA.Families
public import TorchLeanTest.IR.MoEImport
public import TorchLeanTest.IR.TupleImport
public import TorchLeanTest.IR.PrimitiveImport
public import TorchLeanTest.IR.Export
public import TorchLeanTest.IR.Names
public import TorchLeanTest.IR.Replay
public import TorchLeanTest.IR.Schema
public import TorchLeanTest.OpTable.Columns
public import TorchLeanTest.Witness
public import TorchLeanTest.Run
public import TorchLeanTest.Run.CUDA
public import TorchLeanTest.Run.Check
public import TorchLeanTest.Run.Example
public import TorchLeanTest.Run.Kernel
public import TorchLeanTest.Conformance
public import TorchLeanTest.Verification.BuilderImport
public import TorchLeanTest.Verification.BranchProof
public import TorchLeanTest.Verification.Bundled
public import TorchLeanTest.Floats.NativePrimitives
public import TorchLeanTest.Floats.Float32Semantics
public import TorchLeanTest.CUDA.MoE
public import TorchLeanTest.CUDA.ParameterAliases
public import TorchLeanTest.CUDA.KernelGradient
public import TorchLeanTest.CUDA.Pointwise
public import TorchLeanTest.CUDA.Parity
public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.Interop.Suite
public import TorchLeanTest.CUDA.Suite
public import TorchLeanTest.Tensor.Elementwise
public import TorchLeanTest.Tensor.FFT
public import TorchLeanTest.Tensor.EinopsOps
public import TorchLeanTest.RL.PolicyKL
public import TorchLeanTest.Profiler.Work
public import TorchLeanTest.Examples.Suite
public import TorchLeanExamples.Tree.Hylos
public import TorchLeanExamples.Tree.Unfolds
public import TorchLean.CUDA.Kernel.Table
import TorchLeanTest.OpTable.Binders
import TorchLeanTest.OpTable.Schedule
import TorchLeanTest.OpTable.Semantics
import TorchLeanTest.Options
import TorchLeanTest.Run.Function
import TorchLeanTest.Run.Readings
import TorchLeanTest.Tensor.Folds
import TorchLeanTest.Tensor.Layout
import TorchLeanTest.Tensor.Pack
import TorchLeanTest.Tensor.ReduceOrder
import TorchLeanTest.Tensor.Strided
import TorchLeanTest.Verification.Bounds
import TorchLeanTest.Verification.FmaWitness
import TorchLeanTest.Verification.Injectivity
import TorchLeanTest.Verification.Kernel
import TorchLeanTest.Verification.Patterns
import TorchLeanTest.Verification.Trust
import TorchLeanTest.Verification.RoundoffRecords
import TorchLeanTest.Verification.RoundoffRules

/-!
# Suite

`run` calls the checks of TorchLean's executable code against references outside Lean's proofs:
recorded PyTorch outputs and captures, ONNX, certificate files, results of CPython and mpmath, the
C kernels in `csrc/`, LibTorch on CUDA and the host's floating point. It also trains the supervised
example models, runs the bundled certificate checks of the built `verify` executable and the
operators' static cost. When LibTorch is linked it runs the CUDA checks too.
With `TORCHLEAN_RGEMM_PROBE` set it makes one rejected call of the reproducible product instead,
and with `TORCHLEAN_GRAPH_PROBE` one rejected host computation on configured buffers of
incompatible storage or one rejected pooling.

`checks` lists those checks for `Harness.runChecks`, which runs them on `TORCHLEAN_TEST_JOBS`
threads (by default the hardware threads, at most 8): the CUDA checks one at a time on the main
thread and the host checks on the others.

It also imports the test modules that check at elaboration time, with `#guard` and `example`,
so that building it runs their checks. Its imports are the one list of the test modules:
`scripts/checks/Library.lean` reaches them through it.
-/

@[expose] public section

open Std

namespace TorchLeanTest.Suite
open TorchLean
open TorchLeanTest.Verification
open TorchLeanTest.Tensor
open TorchLeanTest.IR
open TorchLeanTest.Data
open TorchLeanTest.RL
open TorchLeanTest.Harness (Check)

/-- Help text of the `nn_tests_suite` executable. -/
def usage : String :=
  String.intercalate "\n"
    [ "TorchLean test suite"
    , ""
    , "Usage:"
    , "  scripts/lake.sh build nn_tests_suite && scripts/lake.sh exe nn_tests_suite"
    , "  scripts/lake.sh exe nn_tests_suite examples   # only the example models"
    , "  scripts/lake.sh exe nn_tests_suite examples supervised   # only that family"
    , "  scripts/lake.sh exe nn_tests_suite checks   # only runRegistered and the session checks"
    , ""
    , "Notes:"
    , "  The suite runs the bundled certificate checks of the built verify executable"
    , "  (scripts/lake.sh exe verify -- all); TORCHLEAN_VERIFY overrides its path."
    , "    scripts/lake.sh exe verify -- list   # list all verifier tools"
    , "  TORCHLEAN_TEST_JOBS=<n> runs the checks on n threads (by default the hardware threads,"
    , "  at most 8), the CUDA checks on one of them."
    ]

/-- The host checks of the bundled certificates of the built `verify`, native binary32 parity, MoE
and the parameter-alias snapshots. `run` calls them, and `nn_tests_suite checks` runs them alone,
with the session-reference checks on the host and, when a CUDA device is usable, on CUDA (`run`
reaches those through `Interop.Suite`). -/
def runRegistered : IO Unit := do
  Bundled.run
  BranchProof.run
  TorchLeanTest.Floats.NativePrimitives.run
  IO.println "  native binary32 parity: curated cases match configured binary32"
  TorchLeanTest.CUDA.MoE.run .cpu
  CUDA.ParameterAliases.runCPU

/-- The checks of the suite, for `Harness.runChecks`: the CUDA checks of no host check first, so
the device works while the host checks start, `CUDA.Suite.run` among them (it restores the
process-wide LibTorch settings it changes, and the host checks use none of them); then the host
checks, the longest first, so that no long one starts last: the example models
(`Examples.Suite.families`), then the other long ones. -/
def checks : List Check :=
  [ .onCUDA "CUDA.Suite.run" CUDA.Suite.run
  , .onCUDA "CUDA.MoE.run .cuda" (do TorchLeanTest.CUDA.MoE.run (← Harness.Runtime.device))
  , .onCUDA "Run.CUDA.run" (CUDA.Suite.withReplayCheck Run.CUDA.run) ] ++
  TorchLeanTest.Examples.Suite.families.flatMap TorchLeanTest.Examples.Suite.named ++
  [ .host "Conformance.run" TorchLeanTest.Conformance.run
  , .host "IR.Export.run" IR.Export.run
  , { name := "Interop.Suite.run", run := Interop.Suite.run }
  , .host "Elementwise.run" Elementwise.run
  , .host "Tensor.FFT.sessionRoute" TorchLeanTest.Tensor.FFT.sessionRoute
  , { name := "CUDA.KernelGradient.run", run := CUDA.KernelGradient.run }
  , .host "CUDA.Pointwise.checkHeader" CUDA.Pointwise.checkHeader
  , .host "CUDA.Families.run" CUDA.Families.run
  , .host "CUDA.Parity.runHost" CUDA.Parity.runHost
  , .host "CUDA.Steps.runHost" CUDA.Steps.runHost
  , .host "MoEImport.run" MoEImport.run
  , .host "TupleImport.run" TupleImport.run
  , .host "PrimitiveImport.run" PrimitiveImport.run
  , .host "Witness.run" TorchLeanTest.Witness.run
  , .host "Run.run" TorchLeanTest.Run.run
  , .host "Run.Check.run" TorchLeanTest.Run.Check.run
  , .host "Run.Example.run" TorchLeanTest.Run.Example.run
  , .host "Run.Kernel.run" TorchLeanTest.Run.Kernel.run
  , .host "IR.Pointwise.run" IR.Pointwise.run
  , .host "IR.Schema.run" IR.Schema.run
  , .host "OpTable.Columns.run" OpTable.Columns.run
  , .host "Floats.Float32Semantics.run" TorchLeanTest.Floats.Float32Semantics.run
  , .host "PolicyKL.run" PolicyKL.run
  , .host "runRegistered" runRegistered
  , .host "Readers.run" Readers.run
  , .host "BuilderImport.run" BuilderImport.run
  , .host "Tensor.EinopsOps.run" TorchLeanTest.Tensor.EinopsOps.run
  , .host "RoundingBugs.SoftmaxCrossEntropy.run"
      TorchLeanExamples.DeepDives.Floats.RoundingBugs.SoftmaxCrossEntropy.run
  , .host "Profiler.Work.run" TorchLeanTest.Profiler.Work.run ]

open TorchLeanExamples.Tree in
/-- The checks of a build without LibTorch. In the backend that `unavailable.c` generates from
`abi.h`, every query returns zero, every setting reads as off, and IO actions are rejected, among
them opening a CUDA session, uploading a tree arena and running a table kernel on an empty input;
`Tree.Hylo.run` and `Tree.Unfold.run` return the host results. -/
def runUnlinked : IO Unit := do
  unless (← LibTorch.version) == "unavailable" && (← LibTorch.deviceCount) == 0 &&
      (← LibTorch.getDeviceCapability 0) == (0, 0) && (← LibTorch.Replay.launches) == 0 &&
      (← LibTorch.getDeterministic) == false do
    throw <| IO.userError "a build without LibTorch read a device, a counter or a setting"
  Harness.refuses "synchronize without LibTorch" "built without LibTorch" LibTorch.synchronize
  Harness.refuses "a buffer without LibTorch" "built without LibTorch" (LibTorch.Buffer.zerosIO 4)
  Harness.refuses "a CUDA session without LibTorch" "built without LibTorch"
    (TorchLean.Session.create (α := Float)
      ({ backend := .maintained .cuda } : TorchLean.Session.Config))
  let leaf : Tree.Arena Float :=
    Tree.Arena.encode (σ := Types.BTree.sig) (T := fun _ => Types.BTree Float) (s := 0) .leaf
  Harness.refuses "a tree upload without LibTorch" "built without LibTorch"
    (Tree.Arena.upload Types.BTree.sig leaf)
  let some table := (Kernel.Table.make
      (Kernel.Scalar.arithmetic (α := FloatLib.Floats.ExecFloat.Binary 5 2)) id :)
    | throw <| IO.userError "the table of the identity in 8 bits: Table.make found no table"
  Harness.refuses "a table over no words without LibTorch" "built without LibTorch"
    (table.runDevice #[])
  let fib ← (Hylos.fibHylo (0.0 : Float) 1.0).run 64 ⟨#[0], #[#[5]], #[]⟩ #[]
  unless match fib with | #[.ok y] => y == 5 | _ => false do
    throw <| IO.userError "Tree.Hylo.run without LibTorch: fib 5 is not 5"
  let tree ← (Unfolds.ofRangeUnfold (α := Float)).run 64 ⟨#[0], #[#[0], #[1]], #[]⟩ #[#[2.5]]
  unless match tree with | #[.ok ⟨_, .node .leaf x .leaf⟩] => x == 2.5 | _ => false do
    throw <| IO.userError "Tree.Unfold.run without LibTorch: the range [0, 1) is not one node"

/-- Run the curated tests, or the one probe the environment selects (`CUDA.Suite.isProbe`), with the
CUDA checks when `cuda` (`Harness.Runtime.cudaChecks`). -/
def run (cuda : Bool) : IO Unit := do
  if ← CUDA.Suite.isProbe then return
  IO.println "== TorchLean: curated tests =="
  Harness.runChecks cuda checks
  unless cuda do
    -- `cudaChecks` gives `false` only for a build without LibTorch.
    runUnlinked
    IO.println "  CUDA kernels: skipped (LibTorch not linked)"
  IO.println "== TorchLean: all curated tests passed =="

/-- The checks of the example families `names`, or of every family when there are none, alone: on
the host, and on CUDA when `cuda`. -/
def runExamples (cuda : Bool) (names : List String) : IO Unit := do
  Harness.runChecks cuda (← TorchLeanTest.Examples.Suite.select names)

/-- Run the suite without arguments, the checks of the example models for `examples` followed by
family names, `runRegistered` and the session-reference checks for `checks`, print `usage` for
`--help` or `-h`, and fail on any other arguments. Each selector first settles whether the CUDA
checks run (`Harness.Runtime.cudaChecks`), so `TORCHLEAN_REQUIRE_CUDA=1` and a CUDA build without a
usable device fail every one of them alike. -/
def main (args : List String) : IO Unit := do
  match args with
  | [] => run (← Harness.Runtime.cudaChecks)
  | "examples" :: names => runExamples (← Harness.Runtime.cudaChecks) names
  | ["checks"] =>
      let cuda ← Harness.Runtime.cudaChecks
      runRegistered
      let onCUDA ← CUDA.SessionRefIdentity.run
      if cuda then onCUDA.forM id
  | ["--help"] | ["-h"] => IO.println TorchLeanTest.Suite.usage
  | _ =>
      IO.eprintln s!"Unknown args: {args}"
      IO.eprintln ""
      IO.eprintln TorchLeanTest.Suite.usage
      throw <| IO.userError "bad CLI args"

end TorchLeanTest.Suite
