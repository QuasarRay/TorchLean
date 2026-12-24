/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Blocked
public import TorchLean.Verify.Run.Check
public import TorchLean.Verify.Run.Explain
public meta import TorchLean.Verify.Conformance
public meta import TorchLean.Verify.Run.Explain
public meta import TorchLean.Verify.Run.Blocked

/-!
# Registered kernels

Two families of kernels of a matrix product, registered here with `@[kernel matmul]`:

* `pairwiseMatmul`, whose entries are the pairwise sums of their products: at a step whose settings
  admit the pairwise order the reference runtime runs it, before TorchLean's evaluator, and the
  capture says so; under the left fold it does not;
* FloatLib's blocked kernel, whose products are fused: it honors its choice, so it is registered,
  and serves no step, since a run's record could not name its tree.

A registration is refused where the op is no word of the table, where a definition without a proof
is not marked `checked`, where the statement is not `OpKernel.Honors`, and where the proof has a
premise that no instance shows. `run`, a host test of the suite, runs the conformance cases of both
(`LeanKernel.part`), a product under the pairwise setting on the registered kernel, and a mean on a
wrong checked kernel, whose run fails.
-/

@[expose] public section

namespace TorchLeanTest.Run.Kernel

open Lean TorchLean TorchLean.IR
open TorchLean.IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-! ## Two families -/

/-- Every input port of a matrix product has a value. -/
private theorem inputs_nonempty (f : FloatFormat) {ins : List Port}
    (h : ins.all (·.kind == .value) = true) : ∀ q ∈ ins,
    Nonempty (@Port.Carrier (Machine.reference.CarrierAt (some (.binary f)))
      (Machine.reference.storageAt (some (.binary f))) q) := by
  rintro ⟨kind, s⟩ hq
  obtain rfl : kind = .value := by simpa using List.all_eq_true.1 h _ hq
  exact ⟨(default : Tensor (Binary.Scalar f) s)⟩

/-- A matrix product whose entries are the pairwise sums of their products. -/
abbrev pairwiseMatmul (f : FloatFormat) (m n p : Nat) : OpKernel f (Op.matrixProduct m n p) :=
  OpKernel.dots f _ (fun n a b => Tensor.ReduceOrder.pairwise.fold n (· + ·) 0 fun k => a k * b k)
    .pairwise

@[kernel matmul]
theorem pairwiseMatmul_honors (f : FloatFormat) (m n p : Nat) : (pairwiseMatmul f m n p).Honors :=
  OpKernel.honors_of_invokeAt _ rfl rfl (opProgram_matrixProduct_check f m n p)
    (inputs_nonempty f rfl) ⟨rfl, fun _ _ => List.not_mem_nil⟩
    (fun _ _ h => OpKernel.dots_runErased (fun _ _ _ => rfl) rfl (by simp [Op.orders]) h)
    (fun _ vs hvs => ⟨_, Op.invokeAt_eq_ok_iff.2 ⟨vs, _, rfl, hvs,
      Op.rule?_matmul_matrix _ _ _ _ _, rfl, rfl⟩⟩)

@[kernel matmul]
theorem blockedMatmul_honors (f : FloatFormat) (m n p : Nat) :
    (OpKernel.blockedFma 32 f (Op.matrixProduct m n p)).Honors :=
  OpKernel.blockedFma_honors (by decide) f _ rfl (List.cons_ne_nil _ _) rfl rfl
    (opProgram_matrixProduct_check f m n p) (inputs_nonempty f rfl)
    (fun _ vs hvs => ⟨_, Op.invokeAt_eq_ok_iff.2 ⟨vs, _, rfl, hvs,
      Op.rule?_matmul_matrix _ _ _ _ _, rfl, rfl⟩⟩)

/-! ## Where a run takes them -/

/-- A `1 × 3` matrix times a `3 × 1` matrix in binary32. -/
abbrev product : TypedProgram := opProgram (.binary .binary32) (Op.matrixProduct 1 3 1)

/-- The setting of one order at every site. -/
abbrev inOrder (o : Tensor.ReduceOrder) (line : String) : Settings :=
  .every [⟨line, .orders (· == o) (some [o]) (by simp)⟩]

/-- The pairwise order. -/
abbrev Paired : Settings := inOrder .pairwise "sum_order = pairwise"

/-- The left fold. -/
abbrev Sequential : Settings := inOrder .leftFold "sum_order = sequential"

/--
info: `product` under `Paired` on lean:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `matmul`): TorchLeanTest.Run.Kernel.pairwiseMatmul_honors, proved, at the choice
  `order` in the pairwise order
    sum_order = pairwise
    registered: `TorchLeanTest.Run.Kernel.pairwiseMatmul_honors` (proved),
    `TorchLeanTest.Run.Kernel.blockedMatmul_honors` (proved; it serves no step here, its choice
    fusing products, keeping partial sums in several formats or taking a shortcut)
sets: nothing
trusts: the compiled code of `TorchLean.Native.arrayBufferTranspose2D`, in the trust ledger under
`host`; the compiled code of `TorchLean.instReprPort.repr`, whose body this module does not see
-/
#guard_msgs (whitespace := lax) in
#explain product under Paired on lean

/--
info: `product` under `Sequential` on lean:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `matmul`): TorchLean's evaluator, proved, at the operator's own
  choice
    sum_order = sequential
    registered: `TorchLeanTest.Run.Kernel.pairwiseMatmul_honors` (proved),
    `TorchLeanTest.Run.Kernel.blockedMatmul_honors` (proved; it serves no step here, its choice
    fusing products, keeping partial sums in several formats or taking a shortcut)
sets: nothing
-/
#guard_msgs (whitespace := lax) in
#explain product under Sequential on lean

/-- `product`, then the sum of its one entry. -/
def larger : TypedProgram :=
  ⟨Conformance.program (.binary .binary32) [.input 0 (.value [1, 3]), .input 1 (.value [3, 1]),
      .op ⟨_, _, Op.matrixProduct 1 3 1⟩ #[⟨0, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.reduce (s := [1, 1]) .sum (List.finRange _) false
        (fun h => absurd h (by decide)) .leftFold⟩ #[⟨2, 0⟩]],
    { contents := Array.replicate 4 .none }, {}⟩

-- A proof that a kernel honors its choice is about the program of its one operator, so inside a
-- larger program the plan lists the kernel as trusted there.
/--
info: `larger` under `Paired` on lean:
  step 0: runs as declared
  step 1: runs as declared
  step 2 (a node of `matmul`): TorchLeanTest.Run.Kernel.pairwiseMatmul_honors, proved, at the choice
  `order` in the pairwise order
    sum_order = pairwise
    registered: `TorchLeanTest.Run.Kernel.pairwiseMatmul_honors` (proved),
    `TorchLeanTest.Run.Kernel.blockedMatmul_honors` (proved; it serves no step here, its choice
    fusing products, keeping partial sums in several formats or taking a shortcut)
  step 3 (a node of `sum`): TorchLean's evaluator, proved, at the choice `order` in the pairwise
  order
    sum_order = pairwise
sets: nothing
trusts: the compiled code of `TorchLean.Native.arrayBufferTranspose2D`, in the trust ledger under
`host`; the compiled code of `TorchLean.instReprPort.repr`, whose body this module does not see;
`TorchLeanTest.Run.Kernel.pairwiseMatmul_honors` at a step of a larger program: it is proved for the
program of its one operator (docs/TRUST_BOUNDARIES.md)
-/
#guard_msgs (whitespace := lax) in
#explain larger under Paired on lean

-- The code a kernel runs in place of a Lean definition is not what its proof is about, so it is
-- listed with the kernel, with its reason where `@[trusted]` puts it in the trust ledger.
/--
info: [(ledgered, in the trust ledger under `host`), (swapped, which is not its Lean definition)]
-/
#guard_msgs (whitespace := lax) in
run_cmd do
  let env ← getEnv
  Elab.Command.elabCommand (← `(
    /-- One more. -/
    def $(mkIdent `other) (n : Nat) : Nat := n + 1))
  Elab.Command.elabCommand (← `(
    /-- The same number, whose compiled code is `other`. -/
    @[implemented_by $(mkIdent `other)] def $(mkIdent `swapped) (n : Nat) : Nat := n))
  Elab.Command.elabCommand (← `(
    /-- The same number again, in the trust ledger. -/
    @[implemented_by $(mkIdent `other), trusted $(mkIdent `host)]
    def $(mkIdent `ledgered) (n : Nat) : Nat := n))
  Elab.Command.elabCommand (← `(
    /-- A caller of `swapped` and `ledgered`. -/
    def $(mkIdent `caller) (n : Nat) : Nat := $(mkIdent `swapped) ($(mkIdent `ledgered) n)))
  let ns ← getCurrNamespace
  let found ← Elab.Command.liftTermElabM (uncheckedCode (ns ++ `caller))
  logInfo m!"{found.toList.map fun (c, why) => (c.replacePrefix ns .anonymous, why)}"
  setEnv env

-- A convolution runs as the definition its `@[csimp]` theorem gives, whose native table of
-- positions a kernel's proof is not about.
/-- info: true -/
#guard_msgs in
run_cmd do
  let found ← Elab.Command.liftTermElabM (uncheckedCode ``Tensor.conv)
  logInfo m!"{(found.map (·.1)).contains ``Shape.Positions.memo}"

/-- **The proof serves every settings that admit the choice**: the kernel's own run is one `Paired`
allows, on every input. -/
example (a : product.Inputs) : ∃ t, (pairwiseMatmul .binary32 1 3 1).trace a = .ok t ∧
    programAllowed product (Paired.Admits product) a t :=
  have := pairwiseMatmul_honors .binary32 1 3 1
  (pairwiseMatmul .binary32 1 3 1).allowed_of_admits (fun i =>
    Settings.every_admits.2 (Won.admits_sound (by revert i; decide))) a

/-! ## Refusals -/

/-- error: kernel: `matmull` is no op or op kind of the op table -/
#guard_msgs in
attribute [kernel matmull] pairwiseMatmul_honors

/--
error: kernel: `TorchLeanTest.Run.Kernel.unproved` is no theorem; a kernel without a proof is
`@[kernel matmul, checked]` on its definition
-/
#guard_msgs (whitespace := lax) in
@[kernel matmul]
def unproved (f : FloatFormat) (m n p : Nat) : OpKernel f (Op.matrixProduct m n p) :=
  OpKernel.ofOp f _

/--
error: kernel: the statement of `TorchLeanTest.Run.Kernel.another` is not that a kernel honors its
choice, `k.Honors` for `k : OpKernel f op`
-/
#guard_msgs (whitespace := lax) in
@[kernel matmul]
theorem another : 1 + 1 = 2 := rfl

/--
error: kernel: `TorchLeanTest.Run.Kernel.conditional` is proved only where `_h : m < n` has a value,
which no instance shows, so it is no proved kernel: until then the kernel is
`@[kernel matmul, checked]` on its definition
-/
#guard_msgs (whitespace := lax) in
@[kernel matmul]
theorem conditional (f : FloatFormat) (m n p : Nat) (_h : m < n) :
    (pairwiseMatmul f m n p).Honors :=
  pairwiseMatmul_honors f m n p

section Unsafe

/-- A value of `Fin 0` by an `unsafe` definition, which Lean's kernel accepts in no theorem. -/
@[instance_reducible] unsafe def forged : Inhabited (Fin 0) := ⟨unsafeCast ()⟩

attribute [local instance] forged

/--
error: kernel: `TorchLeanTest.Run.Kernel.phantom` is proved only where `i : Fin 0` has a value,
which no instance shows, so it is no proved kernel: until then the kernel is
`@[kernel matmul, checked]` on its definition
-/
#guard_msgs (whitespace := lax) in
@[kernel matmul]
theorem phantom (i : Fin 0) : (OpKernel.ofOp .binary32 (Op.matrixProduct 1 1 1)).Honors :=
  i.elim0

end Unsafe

/-! ## Their cases and a run -/

/-- The registered kernels, as the runtime reads them. -/
def kernels : List LeanKernel := registered_kernels%

/-- The mean of a binary32 vector of four entries, a left fold. -/
abbrev mean4 : Op [.value [4]] [.value (Shape.reduce [4] (List.finRange _) false)] :=
  .mean (s := [4]) (List.finRange _) false .leftFold

/-- A checked kernel that is wrong: it claims the mean's own left fold and adds pairwise. -/
def wrongMean : LeanKernel where
  name := `wrongMean
  evidence := .checked "nothing"
  serve :=
    let pairwise := OpKernel.ofOp .binary32 mean4 { orders := [("order", .pairwise)] }
    OpKernel.at? (f := .binary32) (op := mean4) { pairwise with choice := {} }

/-- The run of `mean4` under TorchLean's defaults on the wrong kernel: the mean of `2^24, 1, 1, 1`
is `4194304` in the left fold and `4194304.5` in the pairwise order. The plan knows the order the
kernel claims, so the check recomputes the step there, and the run fails. -/
def runWrong : IO Unit := do
  let x := Conformance.binary .binary32 [4] #[0x4B800000, 0x3F800000, 0x3F800000, 0x3F800000]
  let result ← (runUnder `lean ({} : Settings) (opProgram (.binary .binary32) mean4) #[x]
    { kernels := [wrongMean] }).toBaseIO
  match result with
  | .ok r => throw <| IO.userError s!"a wrong kernel of the mean ran: {r}"
  | .error e =>
    unless (e.toString.splitOn "the check of the run failed").length == 2 do throw e

/-- The conformance cases of the registered kernels, and a run of `product` on the vectors `1, 2, 3`
and `1, 1, 1` under `Paired`, which the pairwise kernel serves: its output is `6`. -/
def run : IO Unit := do
  for k in kernels do
    let built ← IO.ofExcept (k.part.build ())
    for c in built.cases do
      if let .error e := c.run then throw <| IO.userError s!"{k.name}: {e}"
    let served := !built.cases.isEmpty
    unless served == (k.name == ``pairwiseMatmul_honors) do
      throw <| IO.userError s!"{k.name}: {built.cases.size} cases, left out {built.omitted}"
  let vector (s : Shape) (words : Array Nat) : IO (Value Machine.reference) :=
    IO.ofExcept (loadValue Machine.reference (tensorToJson (.binary .binary32) s words))
  let args := #[← vector [1, 3] #[0x3F800000, 0x40000000, 0x40400000],
    ← vector [3, 1] #[0x3F800000, 0x3F800000, 0x3F800000]]
  let r ← run product under Paired on lean args
  unless (r.capture.getObjValD "reference_outputs").compress ==
      (Json.arr #[tensorToJson (.binary .binary32) [1, 1] #[0x40C00000]]).compress do
    throw <| IO.userError s!"the product: {(r.capture.getObjValD "reference_outputs").compress}"
  unless checkRecord Paired r.capture.compress matches .ok (.allowed 3) do
    throw <| IO.userError "the record of the registered kernel's run is not allowed"
  runWrong
  IO.println "registered kernels: their cases pass, a run under the pairwise order takes one, and \
    a wrong one fails its check"

end TorchLeanTest.Run.Kernel
