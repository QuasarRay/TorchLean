/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Conformance
public import TorchLean.Verify.Run.Kernel
public import TorchLean.Verify.Run.Kernels

/-!
# Kernels as rows of the reference runtime's table, and their conformance cases

The table of `lean` (`TorchLean.Verify.Run`) lists the registered kernels (`LeanKernel`) before
TorchLean's evaluator. At an operator step of a typed program, a kernel registered for a family of
operators serves the step when it is the step's operator at the step's format (`OpKernel.at?`), its
parameters read off the operator's wire record and the record checked whole. A proved kernel's
evidence is that the family honors its choice (`OpKernel.Honors` at every parameter), whatever the
settings of the run, and the plan takes it only where the step's settings admit the choice; every
run that uses a checked kernel is checked against the run's settings. A kernel serves only operator
steps of an operator with a value, frozen or detached port and no custom operation (`runsKernels`),
at a choice that fuses no products, keeps partial sums in at most one format and takes no shortcut
(`witnessable`): elsewhere the runtime runs no kernel, a run's record cannot name its choice, or a
plan cannot take it. Using a kernel at a step of a larger program than its one operator's is trusted
(`docs/TRUST_BOUNDARIES.md`).

`LeanKernel.part` gives the kernel's conformance cases (`TorchLean.Conformance`): at every format of
the kit and at sizes `0`, `1`, `2` and `18` of its parameters, the kernel's outputs on the format's
probes and on inputs that separate orders (`kitWords`), certified by the capture checker under the
kernel's claimed orders, schedules, steps and format of partial sums, witnessed at the operator step
with its outputs and admitted there alone, and the outputs with a word moved past what the choice
allows, refused. Arguments are generated at every port kind but the index ports: a capture document
holds no index value, so a sample with an index input or output is left out. A passing case says the
checker accepts that run; it never makes a kernel proved.
-/

@[expose] public section

namespace TorchLean.IR

open IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

variable {ins outs : List Port}

/-! ## The table of `lean` -/

/-- **A kernel the reference runtime's table lists**, from a registration with `@[kernel op]`: its
name, the declaration that registers it; its evidence, that its family honors its choice
(`OpKernel.Honors`) or, for a checked kernel, the choice it claims; at an element type and an
operator it serves, the choice it runs at and its run; the element types and operators of its
conformance cases; and what its evidence does not cover. -/
structure LeanKernel where
  /-- The declaration that registers it. -/
  name : Lean.Name
  /-- Its evidence. -/
  evidence : Backend.KernelEvidence
  /-- At an element type and an operator it serves: its choice and its run. -/
  serve : DType → Operator → Option (Op.Choice × Runner)
  /-- The element types and operators of its conformance cases. -/
  samples : List (DType × Operator) := []
  /-- What its evidence does not cover: the code its run calls in place of Lean definitions
  (`uncheckedCode`). -/
  trusted : List String := []

/-- The binary format of an element type. -/
def binaryOf? : DType → Option FloatFormat
  | .binary f => some f
  | _ => none

/-- Field `i` of a wire record as a natural, or element `j` of its shape or list of naturals. -/
def wireNat (w : Op.Wire) (i : Nat) : Option Nat → Option Nat
  | none => (w.fields[i]?).bind Op.Wire.Field.nat?
  | some j => (w.fields[i]?).bind fun x => (x.shape? <|> x.nats?).bind (·[j]?)

/-- Field `i` of a wire record as a Boolean. -/
def wireBool (w : Op.Wire) (i : Nat) : Option Bool := (w.fields[i]?).bind Op.Wire.Field.bool?

/-- Field `i` of a wire record as a shape. -/
def wireShape (w : Op.Wire) (i : Nat) : Option Shape := (w.fields[i]?).bind Op.Wire.Field.shape?

/-- **The kernel `k` at the element type `d` and the operator `o`**, where it is the kernel of `o`
at `d`'s format, `o`'s wire record being its operator's: its choice and its run. -/
def OpKernel.at? {f : FloatFormat} {op : Op ins outs} (k : OpKernel f op) (d : DType)
    (o : Operator) : Option (Op.Choice × Runner) :=
  if d == .binary f && Op.encode k.operator == Op.encode o then some (k.choice, k.runner) else none

/-- **The operator's own run at the choice `c`, as a kernel** at the format `f`: what TorchLean's
evaluator computes there (`Op.invokeAt`), for a kernel registered checked, or the kit's cases. -/
def OpKernel.ofOp (f : FloatFormat) (op : Op ins outs) (c : Op.Choice := {}) : OpKernel f op where
  run vs := do Port.Values.ofErased outs (← op.invokeAt c (Port.Values.toErased ins vs))
  choice := c

/-- The sizes of the conformance cases of a kernel's natural parameters: none, one, two, and
eighteen, two past a block of sixteen, so that a blocked order of width up to sixteen adds the last
two terms apart from the others. -/
def sampleNats : Array Nat := #[0, 1, 2, 18]

/-- The Booleans of the conformance cases of a kernel's Boolean parameters. -/
def sampleBools : Array Bool := #[false, true]

/-- The shapes of the conformance cases of a kernel's shape parameters: a scalar, a vector of two
and of eighteen entries, and a matrix of two rows of eighteen. -/
def sampleShapes : Array Shape := #[[], [2], [18], [2, 18]]

/-! ## Conformance cases -/

/-- **The witness of an operator step that ran `op` at the choice `c`**, with the outputs
`values?` where they are witnessed: the order of each order site of `op` at `c`, the operator's own
where `c` names none (`op.withChoice c`), so that a step without an order in a record is one whose
order is not known; each schedule site that `c` runs otherwise than the operator's own; the dot tree
of TorchLean's matrix product (`Kernel.Matmul.witness`) where `c` fuses products; and the format of
its partial sums where `c` names one. -/
def choiceWitness (op : Op ins outs) (c : Op.Choice)
    (values? : Option (List (Value Machine.reference))) : Witness.Step :=
  let dot? := if c.fma then (op.dotCount?).map fun k => ⟨k, Kernel.Matmul.witness k⟩ else none
  let op' := op.withChoice c
  { orders := if dot?.isSome then [] else op'.orders
    schedules := op'.schedules.filter fun q => (op.schedules.lookup q.1).any (· != q.2)
    dot?, values?, accumulate? := c.accumulate.head? }

/-- **Whether a plan can take a kernel at the choice `c` and its run's record name it**: `c` fuses
no products, whose dot tree is the kernel's own and not one the record can read off its definition,
keeps its partial sums in at most one format, the one a witness holds, and takes no shortcut, which
no plan takes (`Backend.Honors.within`). A registered kernel whose choice is not witnessable serves
no step and has no conformance cases. -/
def witnessable (c : Op.Choice) : Bool :=
  !c.fma && c.accumulate.length ≤ 1 && c.shortcuts.isEmpty

/-- **Whether the reference runtime runs a kernel at a step of the operator `o`**: `o` has a value,
frozen or detached port, so that its step has a scalar, at which `stepWith` runs a kernel, and is
no custom operation, whose step runs its own program. At any other operator the step runs as
TorchLean's evaluator runs it, so a kernel of it serves no step and has no conformance cases. -/
def runsKernels (o : Operator) : Bool :=
  (o.1 ++ o.2.1).any (·.kind.isScalar) && (Program.Step.node (.op o #[])).custom?.isNone

/-- The entry of a step of the operator `op` that admits the choice `c`: each order site of `op` in
the order `c` runs it in, its own where `c` sets none; each schedule site in the schedule `c` runs
it in; fused products where `c` fuses them; the formats of its partial sums; and its steps. -/
def entryOfChoice (op : Op ins outs) (c : Op.Choice) : IR.Choices.Entry where
  rule := .anyStart
  orders := (op.withChoice c).orders.map fun q => (q.1, [q.2])
  schedules := (op.withChoice c).schedules.map fun q => (q.1, [q.2])
  steps := c.steps
  fma := c.fma
  accumulate := if c.accumulate.isEmpty then .own else .formats c.accumulate

section Kit

open TorchLean.Conformance (Claim Case Part binary witnessAt entryAt)
open FloatLib.Floats.Formats.BinaryInterchange (Model)

/-- **The argument at the port `q` of a kit case at the format `f`**, entry `j` read from the word
`word j`: at a value, frozen or detached port the word in the format, at a Boolean port whether it
is odd, and at an integer port its low bits; none at an index port, whose values a capture document
does not hold. -/
def kitArgument (f : FloatFormat) (q : Port) (word : Nat → Nat) :
    Option (Value Machine.reference) :=
  let words (s : Shape) := (Array.range s.size).map word
  match q with
  | ⟨.value, s⟩ => some (binary f s (words s))
  | ⟨.frozen, s⟩ => some ⟨⟨⟨.frozen, s⟩, some (.binary f)⟩, (binary f s (words s)).tensor⟩
  | ⟨.detached, s⟩ => some ⟨⟨⟨.detached, s⟩, some (.binary f)⟩, (binary f s (words s)).tensor⟩
  | ⟨.bool, s⟩ => some ⟨⟨⟨.bool, s⟩, none⟩, Tensor.ofFlatFn fun j => word j.val % 2 == 1⟩
  | ⟨.integer signed width, s⟩ => some ⟨⟨⟨.integer signed width, s⟩, none⟩,
      Tensor.ofFlatFn fun j => BitVec.ofNat width (word j.val)⟩
  | ⟨.index _, _⟩ => none

/-- The arguments of a kit case of the operator `o` at the format `f`, entry `j` of input `k` read
from the word `word k j` (`kitArgument`); none where an input is an index port. -/
def kitArguments (f : FloatFormat) (o : Operator) (word : Nat → Nat → Nat) :
    Option (Array (Value Machine.reference)) :=
  ((o.1.mapIdx fun k q => kitArgument f q (word k)).mapM id).map List.toArray

/-- **The words of the kit's cases at the format `f`**, by name: `probes`, input `k` cycling
through the format's probes (`Model.probes`) from position `7 k`; and `separating`, the first entry
of the first input `2^p` for the format's precision `p` and every other entry one, so that a sum of
it and ones depends on how the order groups the ones. -/
def kitWords (f : FloatFormat) : List (String × (Nat → Nat → Nat)) :=
  let probes := ((Model.probes f).map Model.toNatBits).toArray
  let one := (Model.posOne f).toNatBits
  let exp := f.exponentBias + f.fracWidth + 1
  let large := (Model.ofFields f false exp 0).toNatBits
  ("probes", fun k j => probes[(j + 7 * k) % max probes.size 1]!) ::
    if exp ≤ f.maxFiniteExpField then
      [("separating", fun k j => if k == 0 && j == 0 then large else one)]
    else []

/-- The outputs of the program of the operator `o` at `d` on `args`, every step at the choice `c`,
with the runner `run?` at its operator step where given, and TorchLean's evaluator otherwise. -/
def kitRun (d : DType) (o : Operator) (c : Op.Choice) (run? : Option Runner)
    (args : Array (Value Machine.reference)) : Except String (List (Value Machine.reference)) := do
  let p := opProgram d o.2.2
  let (t, _) ← p.program.run Machine.reference p.payload args
    (stepWith p.program p.payload args (fun _ => c)
      (fun i => if i = o.1.length then run? else none))
  p.program.outputs.toList.mapM (·.read t)

/-- The outputs with a word of the first output at a value port of the format `f` moved `2 k + 1`
words up, farther from every word the choice's `k` steps allow than they are; none where there is
no such output, or no word of it moves that far without reaching a NaN. -/
def kitMoved (f : FloatFormat) (k : Nat) (outputs : List (Value Machine.reference)) :
    Except String (Option (List (Value Machine.reference))) := do
  let some i := outputs.findIdx? fun v =>
      v.type.scalar == some (.binary f) && v.type.port.kind == .value | return none
  let some out := outputs[i]? | return none
  let (_, _, words) ← out.words
  let isNaN (w : Nat) : Bool := (Model.ofNatBits w : Model f).isNaN
  let far (w : Nat) : Option Nat := (List.range (2 * k + 1)).foldlM (init := w) fun v _ =>
    let v' := (Model.nextUp (Model.ofNatBits v : Model f)).toNatBits
    if v' == v || isNaN v' then none else some v'
  let some j := words.findIdx? fun w => !isNaN w && (far w).isSome | return none
  let some w := far words[j]! | return none
  return some (outputs.set i (binary f out.type.port.shape (words.set! j w)))

/-- **The conformance cases of a registered kernel**: at each of its samples it serves and at each
word set of the kit (`kitWords`), the kernel's outputs certified under its choice, the choice
witnessed at the operator step with the kernel's outputs (`choiceWitness`) and admitted there alone
(`entryOfChoice`); and the same with a word moved past what the choice allows (`kitMoved`),
refused. A sample it does not serve, at an element type that is no binary format, of an operator
the runtime runs no kernel at (`runsKernels`), at a choice that is not `witnessable`, or with an
index input or output, whose values a capture document does not hold, is listed as left out, and
so is a word set on whose arguments TorchLean's evaluator itself has no result (the operator is
outside its domain there). An error of the kernel's run elsewhere is an error of the part. -/
def LeanKernel.part (r : LeanKernel) : Part where
  name := s!"kernel-{r.name}"
  build _ := do
    let mut cases : Array Case := #[]
    let mut omitted : Array String := #[]
    for (d, o) in r.samples do
      let some f := binaryOf? d
        | omitted := omitted.push s!"{r.name}: {d.describe} is no binary format"; continue
      let some (c, run) := r.serve d o
        | omitted := omitted.push s!"{r.name}: it does not serve its sample {o.2.2.tag}"; continue
      unless runsKernels o do
        omitted := omitted.push s!"{r.name}: {o.2.2.tag} has no value, frozen or detached port, \
          or is a custom operation, so the runtime runs no kernel at it"
        continue
      unless witnessable c do
        omitted := omitted.push s!"{r.name}: its choice fuses products, keeps partial sums in \
          several formats or takes a shortcut"
        continue
      if o.2.1.any (·.kind matches .index _) then
        omitted := omitted.push s!"{r.name}: {o.2.2.tag} returns indices, which a capture document \
          does not hold"
        continue
      let n := o.1.length + 1
      let i := o.1.length
      let prog := (opProgram d o.2.2).program
      for (words, word) in kitWords f do
        let some args := kitArguments f o word
          | omitted := omitted.push s!"{r.name}: {o.2.2.tag} reads indices, which a capture \
              document does not hold"
            break
        -- an operator with no result on these arguments is outside the kit's domain there
        if let .error e := kitRun d o c none args then
          omitted := omitted.push s!"{r.name}: {o.2.2.tag} has no result on the {words} \
            arguments: {e}"
          continue
        let outputs ← kitRun d o c (some run) args
        let claim (outs : List (Value Machine.reference)) : Claim :=
          { program := prog, arguments := args, outputs := outs,
            witness := witnessAt n i (choiceWitness o.2.2 c (some outs))
            choices := entryAt n i (entryOfChoice o.2.2 c) }
        let name := s!"kernel-{r.name}-{cases.size}-{words}"
        cases := cases.push (← (claim outputs).case s!"{name}-certify" #["certify"] true
          #["certified"])
        if let some moved ← kitMoved f c.steps outputs then
          cases := cases.push (← (claim moved).case s!"{name}-moved" #["certify"] false #["failed"])
    pure { cases, omitted }

end Kit

end TorchLean.IR
