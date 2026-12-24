/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Backend.LibTorch
public import TorchLean.NN.Session.Config
public import TorchLean.Verify.NumericalCertificate.Contracts
import TorchLeanTest.Verification.PatternsLoose
import TorchLeanTest.Verification.PatternsPrivate
meta import TorchLean.Tensor.Patterns
meta import TorchLean.Verify.Dispatch
meta import TorchLean.NN.Session.Config
meta import TorchLean.Verify.NumericalCertificate.Contracts

/-!
# Patterns that leave out a default, and order-blind dispatch

`linter.patternDefaults` (`TorchLean.Tensor.Patterns`) on a type of this module whose
constructor `c` has a field with a default, and on the operator table: it refuses a pattern that
leaves the field out, in an equation, a `match` in a term, in tactics and in a `do` block, `if let`,
`matches`, a `do` block's `let ... | ...`, `fun` alternatives, and inside an anonymous constructor,
`some` and `::`. It refuses one that a macro or an elaborator wrote as well, at the call: a
command macro that writes the definition, a term macro that writes the `match`, a pattern macro,
a pattern written by `macro_rules`, and alternatives that an elaborator builds and elaborates.
`linter.all` does not turn it off (`TorchLean.Patterns.enabled`). It passes the patterns that write
the field (a name, `_`, a value, `..`, the field by name), an inaccessible term, and the terms that
leave it to its default, a postponed one included. A `fun`, `intro` or `for` pattern that leaves
the field out is Lean's own "missing cases" error.

`TorchLean.Patterns.check`, which the lint runs on the libraries: it fails on the constructors of
`TorchLeanTest.Verification.PatternsLoose`, whose module does not import the linter, and of
`TorchLeanTest.Verification.PatternsPrivate`, which imports it without `public`, so that its
importers do not load it; and it passes the one of this module, whose public import of the backend
passes the linter on.

`TorchLean.Dispatch.check`, which the lint runs on the implementation tables of the libraries, on
tables declared in a scope that is then dropped: it fails on one whose `contract` alternative binds
the order and never reads it, and passes the same table with the order written.

The refusals at another order: a range transfer of the numerical certificates names the order of
an operator that it covers at the left fold only, and the inputs it expects otherwise; on CUDA,
`Session.Config.refusalNote` names the order of an operator that a CUDA table offers at the left
fold, and says that no CUDA table has an entry for one that none offers at any order.
-/

namespace TorchLeanTest.Verification.Patterns

open TorchLean

/-- A constructor with a field that has a default, as `Op.linear` and its order. -/
inductive T where
  | c (a : Nat) (o : Bool := false)
  | d (a : Nat)
  deriving BEq

/--
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def equation : T → Nat
  | .c a => a
  | _ => 0

/--
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
---
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
---
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def forms (t : T) (p : Nat × T) : Option Nat := do
  if let .c a := t then return a
  let ⟨_, .c b⟩ := p | none
  match t with
  | .c a => pure (a + b)
  | _ => none

/--
error: `.linear` leaves out the field `order`, which has a default, so Lean fills in
`Tensor.ReduceOrder.leftFold`: this pattern matches that value only, and every other one goes on to
a later alternative. Write the field: `_` or a name if the alternative is for every value, or the
value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def isLinear {ins outs : List Port} : Op ins outs → Bool
  | .linear => true
  | _ => false

/-- A command macro that writes a definition by equations. -/
macro "generated_def " n:ident : command =>
  `(def $n : T → Nat
      | .c a => a
      | _ => 0)

/--
error: `.c✝` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: a macro or an elaborator called here wrote this pattern: write the field where it builds the
pattern.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
generated_def fromCommandMacro

/-- A term macro that writes a `match` on its argument. -/
macro "isC% " t:term:max : term => `(match $t:term with | .c _ => true | _ => false)

/--
error: `.c✝` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: a macro or an elaborator called here wrote this pattern: write the field where it builds the
pattern.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def fromTermMacro (t : T) : Bool := isC% t

/-- A pattern macro: the dotted operator alone, as a pattern. -/
macro "linearPat" : term => `(.linear)

/--
error: `.linear✝` leaves out the field `order`, which has a default, so Lean fills in
`Tensor.ReduceOrder.leftFold`: this pattern matches that value only, and every other one goes on to
a later alternative. Write the field: `_` or a name if the alternative is for every value, or the
value it is for.
Note: a macro or an elaborator called here wrote this pattern: write the field where it builds the
pattern.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def fromPatternMacro {ins outs : List Port} : Op ins outs → Bool
  | linearPat => true
  | _ => false

/-- A pattern written by `macro_rules`. -/
syntax "C! " term:max : term

macro_rules | `(C! $a) => `(.c $a)

/--
error: `.c✝` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: a macro or an elaborator called here wrote this pattern: write the field where it builds the
pattern.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def fromMacroRules : T → Nat
  | C! a => a
  | _ => 0

open Lean Elab Command in
/-- An elaborator that builds an alternative and elaborates a definition that splices it in. -/
elab "generated_alts " n:ident : command => do
  let alt ← `(Lean.Parser.Term.matchAltExpr| | .c a => a)
  elabCommand (← `(def $n : T → Nat
      $alt:matchAlt
      | _ => 0))

/--
error: `.c✝` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: a macro or an elaborator called here wrote this pattern: write the field where it builds the
pattern.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
generated_alts fromElaborator

-- `linter.all` does not turn the linter off: it reads its own option only. The repository lint
-- refuses either option in code, so the test sets them as data.
run_cmd do
  unless TorchLean.Patterns.enabled (Lean.Options.empty.setBool `linter.all false) do
    throwError "`linter.all` turned `linter.patternDefaults` off"
  if TorchLean.Patterns.enabled (Lean.Options.empty.setBool `linter.patternDefaults false) then
    throwError "its own option did not turn `linter.patternDefaults` off"
  unless TorchLean.Patterns.enabled Lean.Options.empty do
    throwError "`linter.patternDefaults` is off by default"

/--
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
---
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
---
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
def moreForms (t : T) (ts : List T) : Bool :=
  (t matches .c _) || (match ts with | .c _ :: _ => true | _ => false) ||
    (fun | some (.c _) => true | _ => false : Option T → Bool) (some t)

/--
error: `.c` leaves out the field `o`, which has a default, so Lean fills in `false`: this pattern
matches that value only, and every other one goes on to a later alternative. Write the field: `_` or
a name if the alternative is for every value, or the value it is for.
Note: `set_option linter.patternDefaults false` turns this check off.
-/
#guard_msgs (whitespace := lax) in
example (t : T) : True := by
  match t with
  | .c _ => trivial
  | _ => trivial

/--
error: Missing cases:
(T.c _ true)
(T.d _)
-/
#guard_msgs (whitespace := lax) in
def partialFun : T → Nat := fun (.c a) => a

/--
error: Missing cases:
(T.c _ true)
(T.d _)
-/
#guard_msgs (whitespace := lax) in
example : T → True := by
  intro (.c _)
  trivial

/--
error: Missing cases:
(T.c _ true)
(T.d _)
-/
#guard_msgs (whitespace := lax) in
def partialFor (ts : List T) : Nat := Id.run do
  let mut s := 0
  for .c a in ts do s := s + a
  return s

/-- The written forms pass: a name, `_`, a value, `..` and the field by name. -/
def written : T → T → Nat
  | .c a o, .c .. => if o then a else 0
  | .c _ true, _ => 1
  | .c a (o := false), .d _ => a
  | .d a, _ => a

/-- A term leaves the field to its default, one whose elaboration Lean postpones too. -/
example : T := .c 1

/-- A postponed term: the type of `.c 1` is known only after `==` elaborates both sides. -/
example (t : T) : Bool := t == .c 1

/-- An inaccessible term is a term. -/
def inaccessible : (t : T) → t = .c 1 → Nat
  | .(.c 1), rfl => 0

/-- An operator pattern that writes the order passes. -/
example {ins outs : List Port} : Op ins outs → Bool
  | .linear .leftFold => true
  | _ => false

/--
error: these constructors have a field with a default, but their modules do not pass
`TorchLean.Tensor.Patterns` on to their importers, so a file that matches on them does not run
`linter.patternDefaults`: import it there publicly (`public meta import TorchLean.Tensor.Patterns`):
`TorchLeanTest.Verification.PatternsLoose.Loose.c` (the fields `o`) in
`TorchLeanTest.Verification.PatternsLoose`
`TorchLeanTest.Verification.PatternsPrivate.Hidden.c` (the fields `o`) in
`TorchLeanTest.Verification.PatternsPrivate`
-/
#guard_msgs (whitespace := lax) in
run_cmd TorchLean.Patterns.check
          [`TorchLeanTest.Verification.PatternsLoose, `TorchLeanTest.Verification.PatternsPrivate]

/--
info: constructors under [TorchLeanTest.Verification.Patterns] with a field that has a default: 1,
each declared in a module that passes `TorchLean.Tensor.Patterns` on to its importers
-/
#guard_msgs (whitespace := lax) in
run_cmd TorchLean.Patterns.check [`TorchLeanTest.Verification.Patterns]

/-- A kernel of an operator, typed by its ports, as `LibTorch.OpKernel` is. -/
structure Kernel (ins outs : List Port) where
  /-- The kernel's name. -/
  name : String

/-- The contract the tables below offer. -/
def contract : Backend.KernelContract :=
  Backend.LibTorch.reductionContract "contract" Backend.LibTorch.Coverage.elementwise .torchLeanTape

open Lean Elab Command in
/--
error: an implementation table picks one kernel for every order of these operators, though a kernel
implements one order: write the order the kernel implements in the pattern, or read the order (check
it, or pass it to a proof that the kernel does not depend on it):
`TorchLeanTest.Verification.Patterns.blindKernel`: the alternative
`Op.contract dims✝ batchDims✝ h✝ order✝` binds `order` of `TorchLean.Op.contract` and never reads it
-/
#guard_msgs (whitespace := lax) in
set_option hygiene false in
run_cmd withoutModifyingEnv do
  elabCommand (← `(def blindKernel {ins outs : List Port} : Op ins outs → Option (Kernel ins outs)
    | .contract _ _ _ _ => some ⟨"contraction"⟩
    | _ => none))
  elabCommand (← `(def blind : Backend.Implementation :=
    Backend.Implementation.ofContracts "blind" .libTorch .cuda fun op =>
      (blindKernel op).map fun _ => contract))
  TorchLean.Dispatch.check [(← getEnv).mainModule] ``Backend.Implementation [``Op]
    [``Tensor.ReduceOrder]

open Lean Elab Command in
/--
info: 1 implementation tables under [TorchLeanTest.Verification.Patterns]: none picks one kernel
for every order (5 definitions they reach, 2 alternatives of their matches read)
-/
#guard_msgs (whitespace := lax) in
set_option hygiene false in
run_cmd withoutModifyingEnv do
  elabCommand (← `(def pinnedKernel {ins outs : List Port} : Op ins outs → Option (Kernel ins outs)
    | .contract _ _ _ .leftFold => some ⟨"contraction"⟩
    | _ => none))
  elabCommand (← `(def pinned : Backend.Implementation :=
    Backend.Implementation.ofContracts "pinned" .libTorch .cuda fun op =>
      (pinnedKernel op).map fun _ => contract))
  TorchLean.Dispatch.check [(← getEnv).mainModule] ``Backend.Implementation [``Op]
    [``Tensor.ReduceOrder]

/--
info: "range transfer softmax: node 3 (softmax) adds its denominator in an order other than the left
  fold, which the transfer does not cover"
-/
#guard_msgs (whitespace := lax) in
#eval NumericalCertificate.leftFoldError "softmax" 3
  (.op ⟨_, _, @Op.softmax [2] ⟨0, by decide⟩ .pairwise⟩ #[⟨0, 0⟩]) "one input"

/--
info: "range transfer softmax: node 3 (softmax) expected one input, got 0 input(s)"
-/
#guard_msgs (whitespace := lax) in
#eval NumericalCertificate.leftFoldError "softmax" 3
  (.op ⟨_, _, @Op.softmax [2] ⟨0, by decide⟩ .leftFold⟩ #[]) "one input"

/--
info: "; no CUDA table implements it: `linear` adds its order in an order other than the left fold,
  and the LibTorch entries, which add in ATen's order, are offered at the left fold only"
-/
#guard_msgs (whitespace := lax) in
#eval ({ backend := .maintained .cuda } : Session.Config).refusalNote (@Op.linear [] 3 4 .pairwise)

/--
info: "; no CUDA table implements it: `LibTorch.OpKernel.ofOp` has no entry for it and
  `LibTorch.OpKernel.generated` none either, since its rule needs more than the kernel language's
  arithmetic, comparisons and selections"
-/
#guard_msgs (whitespace := lax) in
#eval ({ backend := .maintained .cuda } : Session.Config).refusalNote
  (@Op.l1Loss [3] .mean .pairwise)

end TorchLeanTest.Verification.Patterns
