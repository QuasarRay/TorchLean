/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Record
public import TorchLeanTest.Run
public meta import TorchLean.Verify.Run.Record
public meta import TorchLeanTest.Run

/-!
# The choices settings resolve to, and recorded runs checked against them

On the three-step binary32 trace of the conformance kit (`Conformance.traced`: an input, its
exponential and the sum of that, the sum a left fold):

* the choices `choicesOf` resolves: every order of the sum under `sum_order = any`, the
  pairwise order where a setting says so, the op table's steps where `ulps` is unset and the stated
  ones where it is set;
* refusals that name the setting: a direction no step rounds in, and a `dtype` stored less precisely
  by an operator or an input;
* records checked with `checkRecord`: the exact run is allowed; the run whose `exp` outputs are one
  step up is allowed with its witness under `ulps = 1`, rejected under `ulps = 0`, and without it
  only within the family bound of the free sum; a tampered output is rejected, or found within that
  bound; a run summed pairwise is allowed under `sum_order = pairwise` only with its witness;
* the family bound (`familyBound?`) at a sum, a contraction, matrix products with matrix and vector
  operands and a linear map: a run in another order is within it, an output beyond it is not, and
  neither an infinite nor a NaN output, nor a finite one of an infinite term, is;
* the runs no check decides (`Witness.undecidedSteps`): a mean recorded in an order nobody names,
  where the settings leave it free, a NaN with another word than the computed one, of a sum, a
  maximum or a function, and a wrong step after an undecided one, which is refused;
* one choice per step (`graphSemantics`): settings that admit one step in the left fold, or no step
  in the pairwise order, do not admit one step from the pairwise sum;
* what `Capture.runRecord` reads of those records: the formats, the order each site ran where the
  witness names it and none where it does not, and no steps where the artifact has control flow.

`run`, a host test of the suite: on the recorded block documents of `TorchLeanTest/IR/`, `certify`
under the choices `sum_order = any` resolves on each document's program gives the verdict of
`compare`, and a changed reference word fails both.
-/

@[expose] public section

namespace TorchLeanTest.Run.Check

open Lean TorchLean TorchLean.IR
open TorchLeanTest.Run (Free Paired Exact Misspelled Double trace)

/-! ## The choices of settings -/

/-- At most one word between an output and the computed one. -/
abbrev Loose : Settings := .every [⟨"ulps = 1", .steps 1⟩]

/-- Rounding upward. -/
abbrev Upward : Settings := .every [⟨"rounding = up", .rounding (· == .up)⟩]

/-- Values stored in binary16 or a format that includes it. -/
abbrev Halves : Settings :=
  .every [⟨"dtype = binary16", .dtype [some (.binary .binary16)]⟩]

/-- What `choicesOf` gives on the trace: the orders and the steps of its operator steps, or
the refusal. -/
def resolved (S : Settings) :
    Except String (List (List (String × List Tensor.ReduceOrder) × Nat)) :=
  return ((← choicesOf S trace).entries.toList.filterMap id).map fun e => (e.orders, e.steps)

-- Every order of the sum, and the op table's two words for the exponential.
#guard resolved Free matches .ok [([], 2), ([], 0)]
#guard resolved Paired matches .ok [([], 2), ([("order", [.pairwise])], 0)]
-- Under `ulps = 1` both operator steps get one step.
#guard resolved Loose matches .ok [([], 1), ([], 1)]
#guard (choicesOf Upward trace) matches
  .error "rounding = up: at step 1 (a node of `exp`), which rounds nearest_even"
-- binary32 holds every value of binary16, so the trace meets `dtype = binary16` (excess precision).
#guard (choicesOf Halves trace) matches .ok _
#guard (choicesOf Double trace) matches
  .error "dtype = binary64: at step 0, which stores its values in binary32"

/-- A program that returns its input, a value of format `d`, or its conversion to `to?`. -/
def stored (d : DType) (to? : Option DType := none) : TypedProgram :=
  let input : Program.Typed := ⟨.node (.input 0 (.value [])), some d⟩
  let converted := to?.map fun e =>
    (⟨.cast .nearest ⟨0, 0⟩ (.value []), some e⟩ : Program.Typed)
  ⟨{ nodes := #[input] ++ converted.toArray, outputs := #[⟨converted.toArray.size, 0⟩] },
    { contents := #[] }, {}⟩

-- No operator reads a choice there, but `dtype` still speaks of what the step stores: less
-- precise values are refused, more precise ones are excess precision, and a recorded conversion
-- keeps its format.
#guard (choicesOf Double (stored (.binary .binary32)))
  matches .error _
#guard (choicesOf Double (stored (.binary .binary64))) matches .ok _
#guard (choicesOf Halves (stored (.binary .binary32))) matches .ok _
#guard (choicesOf Double
  (stored (.binary .binary64) (some (.binary .binary32))))
  matches .ok _

-- The resolved choices read back from their JSON.
#guard match choicesOf Free trace with
  | .ok A => IR.Choices.ofJson A.toJson == .ok A
  | .error _ => false

/-! ## Records -/

/-- The capture document of the kit's trace on `[0, 0]`, with the reference output `output` and
the witness `w`. -/
def document (output : Nat) (w : Witness.Run := #[]) : Json :=
  let claim : Conformance.Claim :=
    { Conformance.traced with
      outputs := [Conformance.binary .binary32 [] #[output]]
      witness := w }
  claim.document.toOption.getD .null

/-- The check of that document against `S`. -/
def checkTrace (S : Settings) (output : Nat) (w : Witness.Run := #[]) :
    Except String Verdict :=
  checkRecord S (document output w).compress

/-- The kit's witness that the `exp` step gave `1` one step up, twice. -/
abbrev expUp : Witness.Run := Conformance.traced.witness

/-- The witness that the sum ran pairwise. -/
def pairwiseWitness : Witness.Run := Conformance.witnessAt 3 2 { orders := [("order", .pairwise)] }

-- `exp 0 = 1`, so the trace computes `2`, which every settings here allow.
#guard checkTrace Free 0x40000000 matches .ok (.allowed 3)
#guard checkTrace Exact 0x40000000 matches .ok (.allowed 3)
#guard checkTrace Misspelled 0x40000000 matches .error _
-- The run whose `exp` outputs are one step up: allowed with its witness under one step, refused
-- at no step, and without the witness only within the family bound of its sum, whose order the
-- settings leave free: never allowed.
#guard checkTrace Loose 0x40000001 expUp matches .ok (.allowed 3)
#guard checkTrace Exact 0x40000001 expUp matches .error _
#guard checkTrace Loose 0x40000001 matches .ok (.withinBound 3)
-- A tampered output is not allowed: beyond the family bound of the free sum it fails, and within
-- it, it is found only within the bound.
#guard checkTrace Free 0x40000002 matches .error _
#guard checkTrace Loose 0x40000002 expUp matches .ok (.withinBound 3)
#guard checkTrace Loose 0x40400000 expUp matches .error _
-- The sum of two equal entries is the same in both orders, and the witness that it ran pairwise
-- is checked against the settings: pairwise is allowed under `sum_order = pairwise`, and a run that
-- says nothing is computed in the program's left fold, which `sum_order = pairwise` does not allow.
#guard checkTrace Paired 0x40000000 pairwiseWitness matches .ok (.allowed 3)
#guard checkTrace Paired 0x40000000 matches .error _

/--
info: the recorded outputs are not those of a run the settings allow: witness: step 2 (reduce): the
choices do not admit its orders, schedules, fused products and accumulator
-/
#guard_msgs (whitespace := lax) in
#eval match checkTrace Paired 0x40000000 with
  | .error e => IO.println e
  | .ok _ => IO.println "allowed"

-- An infinite or NaN output is not within the bound of finite terms: the step is recomputed.
#guard checkTrace Free 0x7f800000 matches .error _
#guard checkTrace Free 0x7fc00000 matches .error _

/-- The words of `1`, `2 ^ 24` and `-2 ^ 24` in binary32: `0` summed by a left fold, `1` when the
last two are added first. -/
abbrev cancelling : List Nat := [0x3f800000, 0x4b800000, 0xcb800000]

/-- The words of `1`, `1` and `1` in binary32. -/
abbrev ones : List Nat := [0x3f800000, 0x3f800000, 0x3f800000]

/-- The capture document of the binary32 program of one operator, on `inputs` in words, with the
output `output` and the witness `step` of the operator. -/
def recordOne (op : Operator) (inputs : List (Shape × List Nat)) (output : Shape × List Nat)
    (step : Witness.Step := {}) : Except String String := do
  let n := inputs.length
  let reads := (List.range n).map fun i => Node.input i (.value (inputs.getD i ([], [])).1)
  let claim : Conformance.Claim :=
    { program := Conformance.program (.binary .binary32)
        (reads ++ [.op op ((List.range n).map (⟨·, 0⟩)).toArray])
      arguments := (inputs.map fun (s, ws) => Conformance.binary .binary32 s ws.toArray).toArray
      outputs := [Conformance.binary .binary32 output.1 output.2.toArray]
      witness := Conformance.witnessAt (n + 1) n step }
  return (← claim.document).compress

/-- The check of that document (`recordOne`) against `S`. -/
def checkOne (op : Operator) (inputs : List (Shape × List Nat)) (output : Shape × List Nat)
    (S : Settings := Free) (step : Witness.Step := {}) : Except String Verdict := do
  checkRecord S (← recordOne op inputs output step)

/-- The sum of three entries, a left fold. -/
abbrev sum3 : Operator :=
  ⟨_, _, Op.reduce (s := [3]) .sum [⟨0, by decide⟩] false (by simp) .leftFold⟩

/-- The product of a row and a column of three entries. -/
abbrev product3 : Operator :=
  ⟨_, _, Op.matmul (batchA := []) (batchB := []) (batch := []) (m := 1) (n := 3) (p := 1)
    false false (by simp) (by simp) (by decide) (by decide) .leftFold⟩

/-- The mean of three entries, a left fold. -/
abbrev mean3 : Operator :=
  ⟨_, _, Op.mean (s := [3]) [⟨0, by decide⟩] false .leftFold⟩

/-- The product of two vectors of three entries. -/
abbrev vectors3 : Operator :=
  ⟨_, _, Op.matmul (batchA := []) (batchB := []) (batch := []) (m := 1) (n := 3) (p := 1)
    true true (by simp) (by simp) (by decide) (by decide) .leftFold⟩

/-- A linear map from three entries to one. -/
abbrev linear3 : Operator := ⟨_, _, Op.linear (lead := []) (inDim := 3) (outDim := 1) .leftFold⟩

-- The left fold gives `0`, which is what the program computes, and another order `1`.
#guard checkOne sum3 [([3], cancelling)] ([], [0]) matches .ok (.allowed 2)
#guard checkOne sum3 [([3], cancelling)] ([], [0x3f800000]) matches .ok (.withinBound 2)
#guard checkOne product3 [([1, 3], cancelling), ([3, 1], ones)] ([1, 1], [0x3f800000])
  matches .ok (.withinBound 3)
#guard checkOne vectors3 [([3], cancelling), ([3], ones)] ([], [0x3f800000])
  matches .ok (.withinBound 3)
-- The bias `-1` and `2 ^ 24` are added to the sum the order gives: `1 - 1` and `1 + 2 ^ 24`, which
-- rounds to `2 ^ 24`.
#guard checkOne linear3 [([1, 3], cancelling), ([1], [0xbf800000]), ([3], ones)] ([1], [0])
  matches .ok (.withinBound 4)
#guard checkOne linear3 [([1, 3], cancelling), ([1], [0x4b800000]), ([3], ones)]
  ([1], [0x4b800000]) matches .ok (.allowed 4)
-- Beyond the bound, `100` where the exact sum is `1` and the bound is about `6`.
#guard checkOne sum3 [([3], cancelling)] ([], [0x42c80000]) matches .error _
#guard checkOne product3 [([1, 3], cancelling), ([3, 1], ones)] ([1, 1], [0x42c80000])
  matches .error _
#guard checkOne linear3 [([1, 3], cancelling), ([1], [0xbf800000]), ([3], ones)]
  ([1], [0x42c80000]) matches .error _
-- A mean has no family bound, so one in an order the record does not give is undecided, where the
-- settings leave the order free; the program's own order still is, and a pinned order refuses it.
#guard checkOne mean3 [([3], cancelling)] ([], [0]) matches .ok (.allowed 2)
#guard checkOne mean3 [([3], cancelling)] ([], [0x3eaaaaab]) matches .ok (.undecided ⟨[1], [], []⟩)
#guard checkOne mean3 [([3], cancelling)] ([1], [0x3eaaaaab]) matches .error _
#guard checkOne mean3 [([3], cancelling)] ([], [0x3eaaaaab]) Paired matches .error _

-- A record that names the order is recomputed in it, the operator's own order too, so a wrong
-- output there is refused and not left undecided.
#guard checkOne mean3 [([3], cancelling)] ([], [0]) Free { orders := [("order", .leftFold)] }
  matches .ok (.allowed 2)
#guard checkOne mean3 [([3], cancelling)] ([], [0x3eaaaaab]) Free
  { orders := [("order", .leftFold)] } matches .error _

/-- The maximum of three entries, a left fold. -/
abbrev max3 : Operator :=
  ⟨_, _, Op.reduce (s := [3]) .max [⟨0, by decide⟩] false (by decide) .leftFold⟩

/-- The maximum over the one window of three entries, a left fold. -/
abbrev maxPool3 : Operator :=
  ⟨_, _, Op.pool (s := [3]) .max { kernel := fun _ => 3 } false .leftFold⟩

-- A maximum is the same in every order: `3` of `1, 2, 3`, and never `7`. Which of two NaNs it is
-- depends on the order and the processor: the left fold gives the first, so a record of the second
-- is undecided, whether or not it names an order, and one of a number is refused.
#guard checkOne max3 [([3], [0x7fc00001, 0x7fc00002, 0])] ([], [0x7fc00001]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7fc00001]] } matches .ok (.allowed 2)
#guard checkOne max3 [([3], [0x7fc00001, 0x7fc00002, 0])] ([], [0x7fc00002]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7fc00002]] }
  matches .ok (.undecided ⟨[], [1], []⟩)
#guard checkOne max3 [([3], [0x7fc00001, 0x7fc00002, 0])] ([], [0x7fc00002]) Free
  { orders := [("order", .leftFold)]
    values? := some [Conformance.binary .binary32 [] #[0x7fc00002]] }
  matches .ok (.undecided ⟨[], [1], []⟩)
#guard checkOne max3 [([3], [0x7fc00001, 0x7fc00002, 0])] ([], [0x3f800000]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x3f800000]] } matches .error _
#guard checkOne max3 [([3], [0x3f800000, 0x40000000, 0x40400000])] ([], [0x40400000])
  matches .ok (.allowed 2)
#guard checkOne max3 [([3], [0x3f800000, 0x40000000, 0x40400000])] ([], [0x40e00000])
  matches .error _
#guard checkOne maxPool3 [([3], [0x3f800000, 0x40000000, 0x40400000])] ([1], [0x40400000])
  matches .ok (.allowed 2)
#guard checkOne maxPool3 [([3], [0x3f800000, 0x40000000, 0x40400000])] ([1], [0x40e00000])
  matches .error _

-- A setting that pins the order says no more of the NaN.
#guard checkOne max3 [([3], [0x7fc00001, 0x7fc00002, 0])] ([], [0x7fc00002]) Paired
  { orders := [("order", .pairwise)]
    values? := some [Conformance.binary .binary32 [] #[0x7fc00002]] }
  matches .ok (.undecided ⟨[], [1], []⟩)
-- So is any other reduction with recorded outputs: the sum of `+inf` and `-inf` is a NaN, on x86
-- one with the sign set.
#guard checkOne sum3 [([3], [0x7f800000, 0xff800000, 0x3f800000])] ([], [0xffc00000]) Free
  { values? := some [Conformance.binary .binary32 [] #[0xffc00000]] }
  matches .ok (.undecided ⟨[], [1], []⟩)
#guard checkOne sum3 [([3], [0x7f800000, 0xff800000, 0x3f800000])] ([], [0x7f800000]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7f800000]] } matches .error _
-- Arithmetic gives no signaling NaN, so a record of one is refused, but a maximum may select one.
#guard checkOne sum3 [([3], [0x7f800000, 0xff800000, 0x3f800000])] ([], [0x7f800001]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7f800001]] } matches .error _
#guard checkOne max3 [([3], [0x7f800001, 0x3f800000, 0])] ([], [0x7f800001]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7f800001]] }
  matches .ok (.undecided ⟨[], [1], []⟩)

/-- The logarithm of a number. -/
abbrev log0 : Operator := ⟨_, _, Op.log (s := [])⟩

-- A function with an accuracy bound is like a sum: `log (-1)` is a NaN of the processor's choice.
#guard checkOne log0 [([], [0xbf800000])] ([], [0xffc00000]) Free
  { values? := some [Conformance.binary .binary32 [] #[0xffc00000]] }
  matches .ok (.undecided ⟨[], [1], []⟩)
#guard checkOne log0 [([], [0xbf800000])] ([], [0x7f800001]) Free
  { values? := some [Conformance.binary .binary32 [] #[0x7f800001]] } matches .error _
#guard checkOne log0 [([], [0xbf800000])] ([], [0xbf800000]) Free
  { values? := some [Conformance.binary .binary32 [] #[0xbf800000]] } matches .error _
#guard (Verdict.undecided ⟨[], [1], []⟩).text == "undecided: step 1 gives a NaN with another sign \
  or payload than the reference runtime's; every other step checks"

/-- The sums of the two rows of a `2 × 3` matrix, left folds. -/
abbrev rowSums : Operator :=
  ⟨_, _, Op.reduce (s := [2, 3]) .sum [⟨1, by decide⟩] false (by simp) .leftFold⟩

-- Beside an entry that is not finite, the finite ones may be another order's within the bound: the
-- left fold gives `0` in the second row, and `1` is another order's, but `100` is none's.
#guard checkOne rowSums [([2, 3], [0x7f800000, 0xff800000, 0x3f800000] ++ cancelling)]
  ([2], [0x7fc00000, 0x3f800000]) matches .ok (.undecided ⟨[1], [], []⟩)
#guard checkOne rowSums [([2, 3], [0x7f800000, 0x3f800000, 0x3f800000] ++ cancelling)]
  ([2], [0x7f800000, 0x3f800000]) matches .ok (.undecided ⟨[1], [], []⟩)
#guard checkOne rowSums [([2, 3], [0x7f800000, 0xff800000, 0x3f800000] ++ cancelling)]
  ([2], [0x7fc00000, 0x42c80000]) matches .error _
#guard checkOne rowSums [([2, 3], [0x7f800000, 0xff800000, 0x3f800000] ++ cancelling)]
  ([2], [0x7f800000, 0x3f800000]) matches .error _

/-- Attention of one query to one key, in two passes. -/
abbrev attention1 : Operator :=
  ⟨_, _, Op.scaledDotProductAttention (batch := []) (rows := 1) (keys := 1) (depth := 1)
    (width := 1) .unmasked .twoPass⟩

/-- A query and a key `0`, and a value and a scale `1`. -/
abbrev attentionInputs : List (Shape × List Nat) :=
  [([1, 1], [0]), ([1, 1], [0]), ([1, 1], [0x3f800000]), ([], [0x3f800000])]

-- A schedule the settings do not admit is refused, though the record names no order.
#guard checkOne attention1 attentionInputs ([1, 1], [0x40000000])
  matches .ok (.undecided ⟨[4], [], []⟩)
#guard checkOne attention1 attentionInputs ([1, 1], [0x3f800000]) Free
  { schedules := [("schedule", .online ⟨1⟩)] } matches .error _

/-- The record of the mean of the row `cancelling` times the identity, in orders it does not give,
the product with the words `row` and the mean with the word `y`. -/
def meanOfProduct (row : List Nat) (y : Nat) : Except String Verdict := do
  let claim : Conformance.Claim :=
    { program := Conformance.program (.binary .binary32)
        [.input 0 (.value [1, 3]), .input 1 (.value [3, 1]), .op product3 #[⟨0, 0⟩, ⟨1, 0⟩],
          .op ⟨_, _, Op.mean (s := [1, 1]) [⟨0, by decide⟩, ⟨1, by decide⟩] false .leftFold⟩
            #[⟨2, 0⟩]]
      arguments := #[Conformance.binary .binary32 [1, 3] cancelling.toArray,
        Conformance.binary .binary32 [3, 1] ones.toArray]
      outputs := [Conformance.binary .binary32 [] #[y]]
      witness := Conformance.witnessAt 4 2
        { values? := some [Conformance.binary .binary32 [1, 1] row.toArray] } }
  checkRecord Free (← claim.document).compress

-- The verdict names the product, which checks only within its family bound, beside the mean.
#guard meanOfProduct [0x3f800000] 0x3f800001 matches .ok (.undecided ⟨[3], [], [2]⟩)
#guard meanOfProduct [0] 0x3f800001 matches .ok (.undecided ⟨[3], [], []⟩)
#guard meanOfProduct [0x42c80000] 0x42c80000 matches .error _
#guard (Verdict.undecided ⟨[3], [], [2]⟩).text == "undecided: the record does not give the order \
  step 3 ran in, and the settings leave it free; step 2 checks only within the family bound; every \
  other step checks"

/-- The check of the program of `steps` on the binary32 inputs `inputs`, whose record holds the word
`word` as the output of step `i`, a scalar, and the output `output`. -/
def checkAfter (inputs : List (Shape × List Nat)) (steps : List Node) (i word : Nat)
    (output : IR.Program.Value IR.Program.Machine.reference) : Except String Verdict := do
  let reads := inputs.zipIdx.map fun (q, n) => Node.input n (.value q.1)
  let claim : Conformance.Claim :=
    { program := Conformance.program (.binary .binary32) (reads ++ steps)
      arguments := (inputs.map fun (s, ws) => Conformance.binary .binary32 s ws.toArray).toArray
      outputs := [output]
      witness := Conformance.witnessAt (inputs.length + steps.length) i
        { values? := some [Conformance.binary .binary32 [] #[word]] } }
  checkRecord Free (← claim.document).compress

/-- The check of the negated mean of `cancelling`, whose mean's record is another order's, with the
output `y`. -/
def negatedMean (y : Nat) : Except String Verdict :=
  checkAfter [([3], cancelling)] [.op mean3 #[⟨0, 0⟩], .op ⟨_, _, Op.neg (s := [])⟩ #[⟨1, 0⟩]]
    1 0x3eaaaaab (Conformance.binary .binary32 [] #[y])

-- The steps after an undecided one are still checked, against its recorded outputs.
#guard negatedMean 0xbeaaaaab matches .ok (.undecided ⟨[1], [], []⟩)
#guard negatedMean 0x3eaaaaab matches .error _

/-- The check of a NaN's word sent to binary32 and back to an integer, both recorded as `word`. -/
def bitcastTwice (word : Nat) : Except String Verdict := do
  let toWord : Operator := ⟨_, _, Op.bitcast (s := []) 32 .scalar (.integer false)⟩
  let ofWord : Operator := ⟨_, _, Op.bitcast (s := []) 32 (.integer false) .scalar⟩
  checkAfter [([], [0x7fc00001])]
    [.op toWord #[⟨0, 0⟩], .op ofWord #[⟨1, 0⟩], .op toWord #[⟨2, 0⟩]] 2 word
    (← loadValue .reference (tensorToJson (.integer false (some 32)) [] #[word]))

/-- The check of `copysign 1 (neg x)` at the NaN `x = 0x7fc00000`, with the negation recorded as
`word` and the result `y`. -/
def signOfNegation (word y : Nat) : Except String Verdict :=
  checkAfter [([], [0x3f800000]), ([], [0x7fc00000])]
    [.op ⟨_, _, Op.neg (s := [])⟩ #[⟨1, 0⟩],
      .op ⟨_, _, Op.copysign (s := [])⟩ #[⟨0, 0⟩, ⟨2, 0⟩]] 2 word
    (Conformance.binary .binary32 [] #[y])

/-- The check of a sum of `+inf` and `-inf` that both the program and its bitcast to an integer
return, without a witness, both recorded as `word`. -/
def sumAndWord (word : Nat) : Except String Verdict := do
  let sum : Operator :=
    ⟨_, _, Op.reduce (s := [2]) .sum [⟨0, by decide⟩] false (by decide) .leftFold⟩
  let toWord : Operator := ⟨_, _, Op.bitcast (s := []) 32 .scalar (.integer false)⟩
  let program := Conformance.program (.binary .binary32)
    [.input 0 (.value [2]), .op sum #[⟨0, 0⟩], .op toWord #[⟨1, 0⟩]]
  let claim : Conformance.Claim :=
    { program := { program with outputs := #[⟨1, 0⟩, ⟨2, 0⟩] }
      arguments := #[Conformance.binary .binary32 [2] #[0x7f800000, 0xff800000]]
      outputs := [Conformance.binary .binary32 [] #[word],
        ← loadValue .reference (tensorToJson (.integer false (some 32)) [] #[word])]
      witness := #[] }
  checkRecord Free (← claim.document).compress

-- A later step reads the sum's recorded NaN, which x86 gives with the sign set, but no addition
-- gives a signaling one.
#guard sumAndWord 0x7fc00000 matches .ok (.allowed 3)
#guard sumAndWord 0xffc00000 matches .ok (.undecided ⟨[1], [], []⟩)
#guard sumAndWord 0x7f800001 matches .error _

-- An operator that fixes the word of a NaN is not excused another: a bitcast keeps every bit, and a
-- negation flips the sign, which `copysign` reads.
#guard bitcastTwice 0x7fc00001 matches .ok (.allowed 4)
#guard bitcastTwice 0x7fc00002 matches .error _
#guard signOfNegation 0xffc00000 0xbf800000 matches .ok (.allowed 4)
#guard signOfNegation 0x7fc00000 0x3f800000 matches .error _
-- An infinite term gives an infinite sum in every order, which the program computes too, and never
-- a finite one.
#guard checkOne sum3 [([3], [0x7f800000, 0, 0])] ([], [0x7f800000]) matches .ok (.allowed 2)
#guard checkOne sum3 [([3], [0x7f800000, 0, 0])] ([], [0x3f800000]) matches .error _
#guard checkOne product3 [([1, 3], [0x7f800000, 0, 0]), ([3, 1], ones)] ([1, 1], [0x3f800000])
  matches .error _
#guard checkOne product3 [([1, 3], cancelling), ([3, 1], ones)] ([1, 1], [0x7fc00000])
  matches .error _
#guard checkOne linear3 [([1, 3], [0x7f800000, 0, 0]), ([1], [0]), ([3], ones)] ([1], [0x3f800000])
  matches .error _

/-! ## One choice per step -/

/-- The left fold with one step of tolerance, or the pairwise order with none. -/
def foldLooseOrPairwiseExact (c : Op.Choice) : Prop :=
  c = { orders := [("order", .leftFold)], steps := 1 } ∨
    c = { orders := [("order", .pairwise)], steps := 0 }

-- The orders and the steps of a step are those of one choice: what is allowed is one step from the
-- left fold, or the pairwise sum itself, so never one step from the pairwise sum.
example {ins outs : List Port} (op : Op ins outs)
    (xs ys : List (ErasedValue (Binary.Scalar .binary32)))
    (h : (graphSemantics (n := 1) (fun _ => foldLooseOrPairwiseExact) 0).allows op xs ys) :
    (∃ ys', (atChoice Stored.binary? { orders := [("order", .leftFold)], steps := 1 }).allows
        op xs ys' ∧ Stored.near 1 ys ys') ∨
      ∃ ys', (atChoice Stored.binary? { orders := [("order", .pairwise)] }).allows op xs ys' ∧
        Stored.near 0 ys ys' := by
  obtain ⟨c, hc, ys', hrun, hnear⟩ := h
  rcases (show foldLooseOrPairwiseExact c from hc) with rfl | rfl
  · exact .inl ⟨ys', hrun, hnear⟩
  · exact .inr ⟨ys', hrun, hnear⟩

/-! ## What a capture records -/

/-- The formats and the orders a capture records of its steps, `none` with control flow. -/
def recorded (text : String) :
    Except String (Option (List (Option FloatLib.Floats.Formats.BinaryInterchange.FloatFormat ×
      Option (List Tensor.ReduceOrder)))) :=
  return (← Capture.runRecord text).steps?.map (·.map fun s => (s.format?, s.orders?))

#guard (recorded (document 0x40000000 pairwiseWitness).compress).toOption ==
  some (some [(some .binary32, some []), (some .binary32, some []),
    (some .binary32, some [.pairwise])])
-- A witness that names no order of the sum leaves its order open.
#guard (recorded (document 0x40000000 #[none, none, some {}]).compress).toOption ==
  some (some [(some .binary32, some []), (some .binary32, some []), (some .binary32, none)])
#guard (recorded (document 0x40000000).compress).toOption ==
  some (some [(some .binary32, none), (some .binary32, none), (some .binary32, none)])
-- A dot tree gives the order of the step it is recorded at.
#guard
  let tree : FusedDot.Witness 3 := .ofOrder .pairwise 3
  let steps := (recordOne product3 [([1, 3], cancelling), ([3, 1], ones)] ([1, 1], [0])
    { dot? := some ⟨3, tree⟩ }).bind recorded
  steps.toOption.bind id == some [(some .binary32, some []), (some .binary32, some []),
    (some .binary32, some [tree.order])]
-- A file that is no capture is refused.
#guard (Capture.runRecord "{}") matches .error _

/-! ## `certify` under resolved choices, on the recorded captures -/

/-- **`certify` under the choices of `Free` gives `compare`'s verdict** on each recorded block
document, and fails, as `compare` does, once a reference word is changed. -/
def run : IO Unit := do
  let blocks := ["backward", "item_arithmetic", "moe", "scales"]
  for name in blocks do
    let path := s!"TorchLeanTest/IR/{name}.json"
    let document ← IO.ofExcept (Json.parse (← IO.FS.readFile path))
    let p ← IO.ofExcept (TypedProgram.ofDocument document)
    let A ← IO.ofExcept (choicesOf Free p)
    let verdicts (d : Json) : Option String × Option String :=
      let report := Capture.check d #["compare", "certify"] false A
      (TorchLeanTest.Witness.status report "compare", TorchLeanTest.Witness.status report "certify")
    match verdicts document with
    | (some "compared", some "certified") | (some "failed", some "failed") => pure ()
    | _ => throw (IO.userError s!"{name}: compare and certify disagree under Free's choices")
    let some tampered := TorchLeanTest.Witness.changed document
      | throw (IO.userError s!"{name}: no reference word to change")
    unless verdicts tampered == (some "failed", some "failed") do
      throw (IO.userError s!"{name}: a changed reference word is not refused")
  -- Control flow keeps no list of steps, and the record says what wrote it.
  let flow ← IO.ofExcept (Capture.runRecord (← IO.FS.readFile "TorchLeanTest/IR/platform.json"))
  unless flow.steps?.isNone && flow.frontend? == some "jaxpr" && flow.platform? == some "cpu" do
    throw (IO.userError "platform: the record of a capture with control flow")
  IO.println s!"certify under resolved choices: {blocks.length} documents agree with \
    compare"

end TorchLeanTest.Run.Check
