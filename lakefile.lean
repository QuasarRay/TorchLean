/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

import Lake
import Lake.Util.Proc
open Lake DSL
open System

/-- Whether the build links the LibTorch CUDA backend, selected by `-K cuda=true` or `-K cuda=1`.
Any other value is not a CUDA build. -/
private def isCUDAEnabled : Bool :=
  let value := (get_config? cuda).getD "false"
  value == "true" || value == "1"

/-- Whether the build links the LibTorch backend for a ROCm torch, with the HIP runtime and hipRTC
in place of the CUDA driver and NVRTC, selected by `-K rocm=true` or `-K rocm=1`. -/
private def isROCmEnabled : Bool :=
  let value := (get_config? rocm).getD "false"
  value == "true" || value == "1"

/-- Whether the build links the LibTorch backend: `-K cuda=true` and `-K rocm=true` do, and
`-K libtorch=true` or `-K libtorch=1` links it for the CPU alone, with no GPU runtime. -/
private def isLibTorchEnabled : Bool :=
  let value := (get_config? libtorch).getD "false"
  isCUDAEnabled || isROCmEnabled || value == "true" || value == "1"

/-- Whether the coverage modules, the library `TorchLean.Verify.Roundoff.Coverage`, elaborate with
the roundoff analysis compiled (`torchlean_coverage_shared`), selected by `-K compiledCoverage=true`
or `-K compiledCoverage=1`. Any other value, and the default, leaves the analysis to Lean's
interpreter. Compiled, the analysis is faster, and the kernel checks its theorems as before, but
compiled code spends heartbeats differently, and the analysis decides some of its steps by them, so
the generated theorems can differ from the interpreted ones (in the modules measured, in the order
of the conditions of a hypothesis and the names of bound variables), and the option keeps their
records apart. It needs the C objects of every module the analysis imports, which a build of the
executables compiles anyway and a build of the libraries alone would compile only for this. -/
private def isCoverageCompiled : Bool :=
  let value := (get_config? compiledCoverage).getD "false"
  value == "true" || value == "1"

package TorchLean where
  buildDir := FilePath.mk ((get_config? torchleanBuildDir).getD ".lake/build")
  version := v!"0.1.0"
  description := "Neural network specification, execution, and verification in Lean 4."
  keywords := #["machine-learning", "neural-networks", "verification", "autograd", "cuda"]
  homepage := "https://lean-dojo.github.io/TorchLean/"
  license := "MIT"
  readmeFile := "README.md"
  testDriver := "nn_tests_suite"
  lintDriver := "torchlean_lint"
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩,
    ⟨`relaxedAutoImplicit, false⟩,
    ⟨`warningAsError, true⟩]
  dynlibs := #[`@/torchlean_tensor_cpu_shared]
  -- Windows and macOS include the math functions in their default C runtime.
  moreLinkArgs := if Platform.isWindows || Platform.isOSX then #[] else #["-lm"]

/-!
## Native backend libraries

`-K cuda=true` builds one LibTorch C++ library containing the numerical C ABI exports,
`-K rocm=true` the same library for a ROCm torch on AMD GPUs, and `-K libtorch=true` for the CPU
alone, which the other two serve too. CMake obtains its ABI, language standard, libraries, and
runtime paths from the selected SDK. The default build needs neither LibTorch nor a CUDA toolkit:
it links a small C file that reports the backend as not linked and rejects its computation. Status
and memory queries work in every build, and without LibTorch the memory statistics read zero.
-/

/--
Finds the compiler `name` (on `PATH` when it is a bare name) and traces its invocation path,
resolved path and file hash, so replacing the compiler invalidates cached native objects. The job
takes the first candidate that runs `--version` with exit code 0, so a file that cannot be executed
is skipped. It returns the invocation path with symlinks unresolved, because a `clang++` symlink can
select a different mode from `clang`.
-/
private def nativeCompilerJob (name : String) : SpawnM (Job FilePath) := Job.async do
  let path := FilePath.mk name
  let cwd ← IO.currentDir
  let candidates ←
    if path.isAbsolute || path.components.length > 1 then
      pure [cwd / path]
    else
      pure <| (SearchPath.parse ((← IO.getEnv "PATH").getD "")).map (cwd / · / path)
  for candidate in candidates do
    if (← candidate.pathExists) && !(← candidate.isDir) then
      let compiler := candidate.normalize
      if (← testProc { cmd := compiler.toString, args := #["--version"] }) then
        let resolved ← IO.FS.realPath compiler
        addPureTrace (compiler.toString, resolved.toString) "native tool paths"
        addTrace (.ofHash (← computeFileHash resolved) resolved.toString)
        return compiler
  error s!"native compiler not found: no candidate for {name} runs `--version`"

/-- Numerical primitives built and linked with the selected LibTorch SDK. -/
target torchlean_libtorch pkg : FilePath := do
  let lean ← getLeanInstall
  let scriptJob ← inputFile (pkg.dir / "scripts/libtorch_build.py") false
  scriptJob.mapM fun scriptPath => do
    unless isLibTorchEnabled do
      error "torchlean_libtorch requires -Kcuda=true, -Krocm=true or -Klibtorch=true; \
        the default build does not link LibTorch"
    -- Python's isolated mode (`-I`) keeps `PYTHON*` variables and the user's site-packages out of
    -- the helper and the ABI check it runs, which read the LibTorch SDK.
    let mut args := #["-I", scriptPath.toString, "--package-dir", pkg.dir.toString,
      "--build-dir", pkg.buildDir.toString, "--lean-include", lean.includeDir.toString]
    for (flag, config) in #[
        ("libtorch-home", get_config? libtorch_home), ("cuda-home", get_config? cuda_home)] do
      let path := (config.getD "").trimAscii.toString
      if !path.isEmpty then
        args := args.push s!"--{flag}={path}"
    if isROCmEnabled then
      args := args.push "--rocm"
    else if !isCUDAEnabled then
      args := args.push "--cpu"
    -- Each time a build needs this target, cache hits included, the helper runs and rebuilds
    -- through CMake when the SDK, a tool, a flag or a source file has changed.
    let fingerprint ← captureProc { cmd := "python3", args := args }
    addPureTrace fingerprint "LibTorch SDK, compiler, flags, and native sources"
    addTrace (← getLeanTrace)
    let output ← IO.FS.realPath
      (pkg.buildDir / "libtorch" / nameToSharedLib "torchlean_libtorch")
    addTrace (.ofHash (← computeFileHash output) output.toString)
    return output

/-- `csrc/cpu/torchlean_tensor.c` compiled once with `-fPIC`, as one object file shared by the
static executable link and the dynamic elaborator library. -/
target torchlean_tensor_cpu_object pkg : FilePath := do
  let lean ← getLeanInstall
  let srcJob ← inputFile
    (pkg.dir / "csrc/cpu/torchlean_tensor.c") false
  let oFile := pkg.buildDir / "torchlean_tensor_cpu.o"
  let compilerJob ← nativeCompilerJob "cc"
  compilerJob.bindM fun compiler =>
    buildO oFile srcJob #["-I", lean.includeDir.toString] #["-O3", "-fPIC"] compiler getLeanTrace

/-- Packed host tensor primitives linked into compiled executables. -/
target torchlean_tensor_cpu pkg : FilePath := do
  let oJob ← torchlean_tensor_cpu_object.fetch
  let libFile := pkg.buildDir / nameToStaticLib "torchlean_tensor_cpu"
  buildStaticLib libFile #[oJob]

/-- `csrc/cpu/profiler_thread.c`, the profiler's cached thread id and thread cell, compiled once
with `-fPIC` for the static link and the elaborator's library. -/
target torchlean_profiler_thread_object pkg : FilePath := do
  let lean ← getLeanInstall
  let srcJob ← inputFile (pkg.dir / "csrc/cpu/profiler_thread.c") false
  let compilerJob ← nativeCompilerJob "cc"
  compilerJob.bindM fun compiler =>
    buildO (pkg.buildDir / "torchlean_profiler_thread.o") srcJob #["-I", lean.includeDir.toString]
      #["-O3", "-fPIC"] compiler getLeanTrace

/-- The profiler's per-thread state, linked into every executable that imports a module of
`TorchLean.NN`, so that a program using only the profiler links nothing else of TorchLean's native
code. -/
target torchlean_profiler_thread pkg : FilePath := do
  let oJob ← torchlean_profiler_thread_object.fetch
  buildStaticLib (pkg.buildDir / nameToStaticLib "torchlean_profiler_thread") #[oJob]

/-- `csrc/cupti/loader.c`, the profiler's loader of a device tracer library, compiled once with
`-fPIC` for the static link and the elaborator's library. -/
target torchlean_tracer_loader_object pkg : FilePath := do
  let lean ← getLeanInstall
  let srcJob ← inputFile (pkg.dir / "csrc/cupti/loader.c") false
  let compilerJob ← nativeCompilerJob "cc"
  compilerJob.bindM fun compiler =>
    buildO (pkg.buildDir / "torchlean_tracer_loader.o") srcJob #["-I", lean.includeDir.toString]
      #["-O2", "-fPIC"] compiler getLeanTrace

/-- The profiler's loader of a device tracer, linked with its per-thread state: it opens a tracer
library only when a capture asks for kernels. -/
target torchlean_tracer_loader pkg : FilePath := do
  let oJob ← torchlean_tracer_loader_object.fetch
  buildStaticLib (pkg.buildDir / nameToStaticLib "torchlean_tracer_loader") #[oJob]

/-- CUPTI's header directories and library file: the first of `-K cupti_home=DIR`,
`TORCHLEAN_CUPTI_HOME`, the CUDA toolkit (`CUDA_HOME`, `CUDA_PATH`, then `/usr/local/cuda`, each
with and without `extras/CUPTI`) and the NVIDIA wheels beside the LibTorch SDK
(`TORCHLEAN_LIBTORCH_HOME/../nvidia/{cu13,cu12,cuda_cupti}`) that has `include/cupti.h` and a
`libcupti.so` file in `lib64` or `lib`, with the toolkit's `include` two levels up for
`extras/CUPTI`, where `cuda.h` is. -/
private def findCupti : IO (Option (Array FilePath × FilePath)) := do
  let env (name : String) : IO String := return ((← IO.getEnv name).getD "").trimAscii.toString
  let mut roots : Array FilePath := #[]
  for v in [((get_config? cupti_home).getD "").trimAscii.toString, ← env "TORCHLEAN_CUPTI_HOME"] do
    if !v.isEmpty then roots := roots.push v
  for name in ["CUDA_HOME", "CUDA_PATH"] do
    let dir ← env name
    if !dir.isEmpty then roots := roots ++ #[FilePath.mk dir / "extras/CUPTI", FilePath.mk dir]
  roots := roots ++ #[FilePath.mk "/usr/local/cuda/extras/CUPTI", FilePath.mk "/usr/local/cuda"]
  let home ← env "TORCHLEAN_LIBTORCH_HOME"
  if !home.isEmpty then
    for wheel in ["cu13", "cu12", "cuda_cupti"] do
      roots := roots.push (FilePath.mk home / ".." / "nvidia" / wheel)
  for root in roots do
    if ← (root / "include/cupti.h").pathExists then
      for dir in [root / "lib64", root / "lib"] do
        if ← dir.isDir then
          for entry in ← dir.readDir do
            if entry.fileName.startsWith "libcupti.so" then
              let toolkit := root / ".." / ".." / "include"
              let extra := if ← (toolkit / "cuda.h").pathExists then #[toolkit] else #[]
              return some (#[root / "include"] ++ extra, entry.path)
  return none

/-- The CUDA device tracer, `csrc/cupti/tracer.c` on CUPTI, as the shared library
`lib/libtorchlean_cupti.so` of the build, which the profiler loads only when a capture asks for
kernels (`Profiler.Config.kernels`). It is no default target: CUDA builds of `torchlean`,
`nn_tests_suite` and `gpu_checks` need it, and `findCupti` says where CUPTI comes from. -/
target torchlean_cupti pkg : FilePath := do
  let srcJob ← inputFile (pkg.dir / "csrc/cupti/tracer.c") false
  let compilerJob ← nativeCompilerJob "cc"
  let some (includes, library) ← findCupti
    | error "torchlean_cupti: CUPTI not found; pass -Kcupti_home=DIR (a directory with \
        include/cupti.h and lib64/libcupti.so) or set TORCHLEAN_CUPTI_HOME"
  let oJob ← compilerJob.bindM fun compiler =>
    buildO (pkg.buildDir / "torchlean_cupti.o") srcJob
      (includes.foldl (fun args dir => args ++ #["-I", dir.toString]) #[])
      #["-O2", "-fPIC"] compiler getLeanTrace
  let libFile := pkg.sharedLibDir / nameToSharedLib "torchlean_cupti"
  let libJob ← buildSharedLib "torchlean_cupti" libFile #[oJob] #[] #[]
    #[library.toString, s!"-Wl,-rpath,{library.parent.getD "."}", "-lstdc++", "-lpthread"]
    (linker := "cc")
  return libJob.map (·.path)

/-- The CUDA tracer for the executables of a CUDA build, none otherwise. -/
private def cudaTracerNeeds : Array PartialBuildKey :=
  if isCUDAEnabled then #[torchlean_cupti] else #[]

/-- Packed host tensor primitives and the profiler's per-thread state, loaded by Lean for `#eval`
and documentation examples. -/
target torchlean_tensor_cpu_shared pkg : Dynlib := do
  let oJob ← torchlean_tensor_cpu_object.fetch
  let threadJob ← torchlean_profiler_thread_object.fetch
  let libName := "torchlean_tensor_cpu"
  let libFile := pkg.sharedLibDir / nameToSharedLib libName
  buildLeanSharedLib libName libFile #[oJob, threadJob] #[]

/-- The roundoff analysis compiled, which the coverage modules load with `-K compiledCoverage=true`:
one shared library of the objects with exported symbols (`c.o.export`) of
`TorchLean.Verify.Roundoff.Analysis.Coverage` and of every module it imports, directly or not,
those of FloatLib, Mathlib and the other packages included. With it loaded, Lean runs these modules'
compiled code, FloatLib's `roundoff` tactic, TorchLean's commands and the rules among it, where it
would interpret them, and their initializers too. The executables link the same objects. Lean's own
modules are in its shared libraries, and TorchLean's C functions in `torchlean_tensor_cpu_shared`,
which a module loads before this one. -/
target torchlean_coverage_shared pkg : Dynlib := do
  let analysis := `TorchLean.Verify.Roundoff.Analysis.Coverage
  let some root ← findModule? analysis | error s!"torchlean_coverage_shared: no module {analysis}"
  let imports ← (← root.transImports.fetch).await
  let objects ← (imports.push root).mapM (·.coExport.fetch)
  let libName := "torchlean_coverage"
  buildLeanSharedLib libName (pkg.sharedLibDir / nameToSharedLib libName) objects #[]

/-- GPU ABI exports for builds without LibTorch, generated from the ABI list `abi.h`: the status
query reports the backend as not linked, IO constructors return an error, readings are zero and pure
operations panic. -/
target torchlean_libtorch_unavailable pkg : FilePath := do
  let lean ← getLeanInstall
  let srcJob ← inputFile (pkg.dir / "csrc/libtorch/unavailable.c") false
  let abiJob ← inputFile (pkg.dir / "csrc/libtorch/abi.h") false
  let operationsJob ← inputFile (pkg.dir / "csrc/libtorch/operations.h") false
  let source := srcJob.zipWith (fun src _ => src) (abiJob.mix operationsJob)
  let oFile := pkg.buildDir / "torchlean_libtorch_unavailable.o"
  let compilerJob ← nativeCompilerJob "cc"
  let oJob ← compilerJob.bindM fun compiler =>
    buildO oFile source #["-I", lean.includeDir.toString] #["-O2", "-fPIC"] compiler getLeanTrace
  buildStaticLib (pkg.buildDir / nameToStaticLib "torchlean_libtorch_unavailable") #[oJob]

/-- Lean's pinned mimalloc for Linux links, compiled by `scripts/lean_allocator.py` with PIC,
initial-exec TLS (so shared libraries can use it) and the arena purge-wakeup repair. -/
target torchlean_allocator pkg : FilePath := do
  let lean ← getLeanInstall
  let buildScript := pkg.dir / "scripts/lean_allocator.py"
  let scriptJob ← inputFile buildScript false
  let runtimeJob ← inputFile (pkg.dir / "csrc/runtime/allocator.cpp") false
  let runtimeHeaderJob ← inputFile (lean.includeDir / "lean/lean.h") false
  let compatJob ← inputFile (pkg.dir / "csrc/runtime/lean_libc_compat.h") false
  let headerJob ← inputFile (lean.includeDir / "lean/mimalloc.h") false
  let deps := scriptJob.mix (runtimeJob.mix (runtimeHeaderJob.mix (compatJob.mix headerJob)))
  let compilerJob ← nativeCompilerJob "c++"
  compilerJob.bindM fun compiler => do
    let output := pkg.buildDir / "torchlean_allocator.o"
    buildFileAfterDep output deps (fun _ => do
      proc {
        cmd := "python3"
        args := #[buildScript.toString, "--lean-include", lean.includeDir.toString,
          "--compiler", compiler.toString, "--output", output.toString]
      }) getLeanTrace

-- Libraries: one per module root, in the order TorchLean.Tensor < TorchLean.CUDA < TorchLean.NN <
-- TorchLean.Verify < TorchLean.Verify.Roundoff.Coverage < TorchLeanExamples. A module imports only
-- modules of its own library or of earlier ones, and the tests, TorchLeanTest, may import any
-- library. The coverage modules are a library of their own so that `-K compiledCoverage=true` loads
-- the compiled analysis for them alone: the analysis is part of TorchLean.Verify, whose modules
-- cannot load their own code. The layering gate of `scripts/checks/dependency_audit.py`, run by
-- `scripts/lake.sh lint` and CI, checks the order. The words in which a spec names TorchLean's
-- settings are a package of their own that requires this one, `Repos/TorchLean` of SpecLib
-- (https://github.com/lean-dojo/SpecLib).

/-- Tensors, shapes, the operator table and its specifications, and the packed CPU kernels. -/
@[default_target]
lean_lib TorchLean.Tensor where
  roots := #[]
  globs := #[.submodules `TorchLean.Tensor]
  moreLinkObjs :=
    -- Embedders that link Lean's shared runtime (`-K sharedRuntime=true`) must use its allocator,
    -- so only Linux builds against the static runtime link the pinned one.
    (if Platform.isLinux && (get_config? sharedRuntime).getD "false" != "true" then
      (#[torchlean_allocator] : TargetArray FilePath) else #[]) ++
    (#[torchlean_tensor_cpu] : TargetArray FilePath)

/-- The LibTorch/CUDA boundary: GPU `@[extern]` declarations, CUDA source generation and the native
link. Without `-Kcuda=true`, `-Krocm=true` or `-Klibtorch=true` it links the stub that reports the
backend as not linked. -/
@[default_target]
lean_lib TorchLean.CUDA where
  roots := #[]
  globs := #[.submodules `TorchLean.CUDA]
  moreLinkObjs :=
    if isLibTorchEnabled then (#[torchlean_libtorch] : TargetArray FilePath)
    else (#[torchlean_libtorch_unavailable] : TargetArray FilePath)

/-- Autograd and the tape, the runtime and API, the IR with import and export, and their proofs. -/
@[default_target]
lean_lib TorchLean.NN where
  roots := #[]
  globs := #[.submodules `TorchLean.NN]
  moreLinkObjs := #[torchlean_profiler_thread, torchlean_tracer_loader]

/-- The entries directly under the directory `dir`: the name of each directory, marked `true`, and
the stem of each Lean file, marked `false`. -/
private def dirEntries (dir : System.FilePath) : IO (Array (String × Bool)) := do
  let mut entries := #[]
  unless ← dir.isDir do return entries
  for entry in ← dir.readDir do
    if ← entry.path.isDir then
      entries := entries.push (entry.fileName, true)
    else if entry.path.extension == some "lean" then
      if let some stem := entry.path.fileStem then
        entries := entries.push (stem, false)
  return entries

/-- The globs of the modules under the directory `root` of the package but those under its directory
`out`, from the entries directly under `root/` (`dirEntries`, read when Lake elaborates this file):
one glob for each module and directory but `out`, so that a new directory needs no line here. -/
private def globsBut (root : Lean.Name) (out : String) (entries : Array (String × Bool)) :
    Array Glob :=
  let dirs := entries.filterMap fun (stem, dir) => if dir then some stem else none
  let files := entries.filterMap fun (stem, dir) => if dir then none else some stem
  let stems := (dirs ++ files.filter (!dirs.contains ·)).filter (· != out)
  stems.qsort (· < ·) |>.map fun stem =>
    let name := Lean.Name.str root stem
    if !dirs.contains stem then .one name
    else if files.contains stem then .andSubmodules name
    else .submodules name

/-- The globs of `TorchLean.Verify`: every module under `TorchLean/Verify/`, the coverage modules
too, as in the library `TorchLean.Verify.Roundoff.Coverage`. With `-K compiledCoverage=true`, all
but the coverage modules: one glob for each module and directory directly under `TorchLean/Verify/`
but `Roundoff/`, and under `TorchLean/Verify/Roundoff/` but `Coverage/` (`globsBut`), so that the
two libraries share no module and a new module needs no line here. -/
private def verifyGlobs : Array Glob :=
  if isCoverageCompiled then
    globsBut `TorchLean.Verify "Roundoff" (run_io dirEntries (__dir__ / "TorchLean" / "Verify")) ++
      #[Glob.one `TorchLean.Verify.Roundoff] ++
      globsBut `TorchLean.Verify.Roundoff "Coverage"
        (run_io dirEntries (__dir__ / "TorchLean" / "Verify" / "Roundoff"))
  else #[.submodules `TorchLean.Verify]

/-- CROWN and IBP, certificates, and roundoff proofs. -/
@[default_target]
lean_lib TorchLean.Verify where
  roots := #[]
  globs := verifyGlobs

/-- The roundoff coverage modules: `#roundoff_coverage` on every registered operator, tape
constructor and tensor composite. With `-K compiledCoverage=true` they elaborate with the analysis
compiled (`torchlean_coverage_shared`). -/
@[default_target]
lean_lib TorchLean.Verify.Roundoff.Coverage where
  roots := #[]
  globs := #[.submodules `TorchLean.Verify.Roundoff.Coverage]
  dynlibs := if isCoverageCompiled then (#[torchlean_coverage_shared] : TargetArray Dynlib) else #[]
  -- The analysis' option of the same name, so that the records of a compiled analysis are kept
  -- apart: their keys hold the options.
  leanOptions := if isCoverageCompiled then #[⟨`weak.torchlean.compiledCoverage, true⟩] else #[]

/-- Runnable and narrative examples, and the roots of the executables `verify` and `torchlean`. -/
lean_lib TorchLeanExamples where
  roots := #[]
  globs := #[.submodules `TorchLeanExamples]

/-- Tests run by `scripts/lake.sh test`: every module under `TorchLeanTest/`. -/
lean_lib TorchLeanTest where
  roots := #[]
  globs := #[.submodules `TorchLeanTest]

-- Verification tools: `scripts/lake.sh exe verify -- <tool> [args...]`.
lean_exe verify where
  root := `TorchLeanExamples.Verification.Main

-- The checker on its own: `scripts/lake.sh exe torchlean_check -- <document.json> [request]...`,
-- the command line that `verify ir` runs too, linked with the checker's modules only. Its root
-- is a module of the library `TorchLean.Verify`, so the checker builds from that library alone.
lean_exe torchlean_check where
  root := `TorchLean.Verify.Check.Main

-- Developer-only arithmetic check.
lean_exe native_float32_parity where
  root := `TorchLeanTest.Floats.NativePrimitivesMain

-- Tree kernel checks on the device, in a build with LibTorch.
lean_exe tree_tests where
  root := `TorchLeanTest.Tree.Main

-- A subset of the GPU checks of `nn_tests_suite` and `tree_tests`, one per process, for a node that
-- runs only them: `scripts/lake.sh -Kcuda=true exe gpu_checks list`, and `scripts/amd/lease.sh` on
-- ROCm. The other CUDA checks of `nn_tests_suite` run only there.
lean_exe gpu_checks where
  root := `TorchLeanTest.GPU.Main
  needs := cudaTracerNeeds

-- Runnable examples: `scripts/lake.sh exe torchlean <example> [args...]`.
-- Build with `scripts/lake.sh -Kcuda=true build` before passing `--device cuda` to an example.
lean_exe torchlean where
  root := `TorchLeanExamples.RunnerMain
  needs := cudaTracerNeeds

-- A program that imports only the profiler's modules of `TorchLean.NN` and records a capture on
-- two threads, which `scripts/lake.sh test` runs to check that the profiler links without the
-- rest of TorchLean's native code.
lean_exe profiler_alone where
  root := `TorchLeanTest.Profiler.Alone

-- Native runner for `scripts/lake.sh test`, including tests that call backend externs. The capture
-- tests and the bundled certificate checks run the `verify` executable, and the `chargpt` check
-- the `torchlean` runner, so Lake builds them first. It also builds the two other executables of
-- the test library, so that the build-time checks of their roots run, `profiler_alone`, which
-- the profiler checks run, and `torchlean_check`, so that the checker's own executable links; the
-- suite imports the other test modules whose checks run at build time.
lean_exe nn_tests_suite where
  root := `TorchLeanTest.Main
  needs := (#[verify, torchlean, native_float32_parity, tree_tests, profiler_alone,
    torchlean_check] : Array PartialBuildKey) ++ cudaTracerNeeds

-- Repository policy, layering and library checks: `scripts/lake.sh lint`. Lake builds the
-- libraries first, because the library check imports them.
lean_exe torchlean_lint where
  srcDir := "scripts/checks"
  root := `TorchLeanLint
  needs := #[TorchLean.Tensor, TorchLean.CUDA, TorchLean.NN, TorchLean.Verify,
    TorchLean.Verify.Roundoff.Coverage, TorchLeanExamples, TorchLeanTest]

-- Shared executable numerical formats and refinement proofs. The commit is FloatLib 4.6.0 on Lean
-- 4.37.0, so that updating a package that uses TorchLean does not move it.
require floatlib from git
  "https://github.com/lean-dojo/FloatLib" @ "fdbbf09499c5693bbbdb49c3d3e32ec414521a89"

-- API documentation (HTML): `build TorchLean.Tensor:docInfo TorchLean.CUDA:docInfo
-- TorchLean.NN:docInfo TorchLean.Verify:docInfo TorchLean.Verify.Roundoff.Coverage:docInfo
-- TorchLeanExamples:docInfo +FloatLib:docInfo`,
-- then `exe doc-gen4 fromDb` with no module roots (scripts/docs/build_site.sh). A
-- library's `:docs` facet renders only its root modules.
require «doc-gen4» from git
  "https://github.com/leanprover/doc-gen4" @ "v4.37.0"

-- Keep `mathlib` last so Mathlib’s dependency versions win, which is required for cache tooling.
require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.37.0"
