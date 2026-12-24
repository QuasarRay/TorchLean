/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command

/-!
# Trusted compiled code

A declaration with `@[extern]` or `@[implemented_by]` runs code that Lean does not check: compiled
calls go to a C symbol or to another Lean definition, while proofs and reduction see the
declaration's own body, or nothing for an `opaque`. `@[trusted r f]` on such a declaration records
why that code is trusted, the reason `r` (a constructor of `TorchLean.Trust.Reason`, whose
docstring is the one sentence the ledger prints), and the Lean function `f` the code is trusted to
compute. Without `f` the code is trusted to compute the declaration's own body, and an `opaque`
then has no Lean model.

`f` is resolved when the attribute is applied, in the namespace and open declarations of the
declaration. A function of a module that the declaring module does not import, such as an operator
of `TorchLean.NN` for a kernel of `TorchLean.CUDA`, is recorded as written, with that namespace
and those open declarations, and resolved later (`Entry.resolve`).

The lint (`scripts/checks/Library.lean`) fails when a declaration of the libraries with
`@[extern]` or `@[implemented_by]` has no `@[trusted]`, when one with `@[trusted]` has neither,
or when a function does not resolve to exactly one declaration, and it generates the section
"Native declarations" of `docs/TRUST_BOUNDARIES.md` from these attributes.
-/

public meta section

open Lean

namespace TorchLean.Trust

/-- Why the compiled code of a declaration is trusted. Each constructor's docstring is one sentence,
which the trust ledger prints above the declarations that give it. -/
inductive Reason where
  /-- A C loop of `csrc/cpu/torchlean_tensor.c`, or for one read of a packed array a C expression
  that the declaration states, runs in place of its Lean body, which the theorems describe, and only
  the regression tests compare the two. -/
  | host
  /-- Native code of the LibTorch bridge (`csrc/libtorch`) computes it, on the device or, for the
  host optimizer steps, on the host: ATen's operators through torch's Stable ABI and kernels of the
  bridge's own that NVRTC or hipRTC compiles, or on the CPU the host C++ compiler, which no Lean
  theorem covers. -/
  | device
  /-- The bridge compiles a kernel that TorchLean generates from Lean with NVRTC or hipRTC, or on
  the CPU with the host C++ compiler, and launches it, so the compiler, the driver and the launch
  are trusted to run the kernel that the generated source denotes. -/
  | generated
  /-- The bridge copies values between the host and a device, between devices or within one, in its
  own loops and ATen's copies, converting each value as C's conversions and ATen's rounding do. -/
  | transfer
  /-- It reads or sets state that the native runtime keeps (a buffer's size, dtype and device, the
  devices, allocators, caches, settings and counters), which no Lean model describes. -/
  | runtime
  /-- The bridge records native calls as CUDA or HIP graphs and launches them again, and a replayed
  region is trusted to compute what its recorded calls compute. -/
  | replay
  /-- It calls the operating system or a library loaded at run time (`fsync`, `readlink`,
  thread-local storage, a CUPTI tracer), outside any Lean model of `IO`. -/
  | system
  /-- Lean's evaluator runs a closed term of a command as compiled code (`Lean.Meta.evalExpr`), for
  what the command prints, on which no theorem rests. -/
  | evaluator
  deriving Inhabited, BEq, Repr

/-- The reasons, in the order of the ledger. -/
def Reason.all : List Reason :=
  [.host, .device, .generated, .transfer, .runtime, .replay, .system, .evaluator]

/-- The name of the constructor of a reason, as `@[trusted]` writes it. -/
def Reason.name : Reason → Name
  | .host => `host
  | .device => `device
  | .generated => `generated
  | .transfer => `transfer
  | .runtime => `runtime
  | .replay => `replay
  | .system => `system
  | .evaluator => `evaluator

/-- What `@[trusted]` records of a declaration. -/
structure Entry where
  /-- Why its compiled code is trusted. -/
  reason : Reason
  /-- The Lean function the code is trusted to compute: its full name when it resolved where the
  attribute was applied, else the name as written; `none` for the declaration's own body. -/
  function? : Option Name := none
  /-- Whether `function?` is a full name, resolved where the attribute was applied. -/
  resolved : Bool := true
  /-- The namespace of the declaration, in which an unresolved function is resolved. -/
  scope : Name := .anonymous
  /-- The open declarations of the declaration, with which an unresolved function is resolved. -/
  opens : List OpenDecl := []
  deriving Inhabited

/-- The full name of the function of `entry` in `env`: the recorded name if it resolved, else the
one declaration that the name written resolves to in the recorded namespace and open declarations,
or an error naming the candidates. `none` stands for the declaration's own body. -/
def Entry.resolve (env : Environment) (entry : Entry) : Except String (Option Name) :=
  match entry.function? with
  | none => .ok none
  | some name =>
    if entry.resolved then
      if env.contains name then .ok (some name) else .error s!"`{name}` is not declared"
    else
      let found := (ResolveName.resolveGlobalName env {} entry.scope entry.opens name).filterMap
        fun (candidate, fields) => if fields.isEmpty && env.contains candidate then
          some candidate else none
      match found.eraseDups with
      | [one] => .ok (some one)
      | [] => .error s!"`{name}` resolves to no declaration in `{entry.scope}`"
      | many => .error s!"`{name}` is ambiguous: {many}"

/-- `@[trusted reason function]`: why the compiled code of an `@[extern]` or `@[implemented_by]`
declaration is trusted, and the Lean function it is trusted to compute (`TorchLean.Trust`). -/
syntax (name := trustedStx) "trusted " ident (ppSpace ident)? : attr

/-- The `@[trusted]` attribute. -/
initialize trustedAttr : ParametricAttribute Entry ←
  registerParametricAttribute {
    name := `trustedStx
    descr := "why the compiled code of a native declaration is trusted, and what it computes"
    getParam := fun _ stx => do
      let `(attr| trusted $reason:ident $[$function?:ident]?) := stx |
        throwError "trusted: expected `trusted <reason> <function>`"
      let some reason := Reason.all.find? (·.name == reason.getId) |
        throwErrorAt reason "trusted: the reason {reason.getId} is not one of \
          {Reason.all.map (·.name)} (TorchLean.Trust.Reason)"
      let scope ← getCurrNamespace
      let opens ← getOpenDecls
      let some function := function? | return { reason, scope, opens }
      try
        let name ← withoutExporting <| Elab.realizeGlobalConstNoOverloadWithInfo function
        return { reason, function? := some name, scope, opens }
      catch _ =>
        return { reason, function? := some function.getId, resolved := false, scope, opens } }

end TorchLean.Trust
