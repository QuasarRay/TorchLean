/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Choices
public import TorchLean.NN.IR.Loaded
public import TorchLean.Verify.Capture.Compare
public import TorchLean.Verify.Floats.IEEE754.Mixed
public import FloatLib.Floats.Formats.BinaryInterchange.Contract

/-!
# Witnesses of runs, and their check

A run whose outputs differ from TorchLean's evaluator can still be one a spec allows: its sums may
run in another order, its attention by another schedule, its dot products may fuse products into
their additions and keep their partial sums in a wider format, and its functions may be a few steps
of their format away from the ones TorchLean computes. A witness says what the implementation did,
step by step (`Witness.Step`): the order at each order site, where it is known and may be another
than the program's, the schedule at each schedule site, the tree of the dot products of an operator
step with its fused products as pair leaves (`FusedDot.Witness`) and the format of their partial
sums, and the outputs of a step where they may differ from the ones its computation gives. The check
(`Witness.check`) runs the program once on the reference runtime:

- an operator step runs at the choice its witness gives (`Step.choice`), the empty choice where it
  has none, on its inputs, where the step's entry of the resolved choices (`IR.Choices`) admits
  that choice: at a plain choice (`Op.Choice.plain`) the operator run at it (`Op.invokeAt`), and
  otherwise every entry of a dot-product operator computed along the witnessed tree, or the
  rounded tree of the operator's order, by the reference runtime's arithmetic in the witnessed
  accumulator format (`accumulators`, `IEEE754.wideDot`: operands converted to nearest, the result
  converted back once, as `Model.reduceAlong` evaluates a reduction) or in the result's own
  (`Op.invokeDot`); a step without arithmetic, or a custom operation, runs as declared and takes no
  order, schedule, dot tree or accumulator;
- an operator or pullback step whose witness gives outputs keeps them where they lie within the
  entry's `steps` of the computed ones, value by value and entry by entry (`near?`), and the
  computed ones at `0` steps, where they must have the same words;
- every other step runs as declared (`Program.step`);

and then compares the program's outputs with the claimed ones (`Capture.compareAll`). It is linear
in the run and the witness: each step runs once, each dot tree is checked once and each witnessed
value is compared once. `TorchLean.Verify.Witness` proves what an accepted run is
(`Witness.check_sound`).

`Witness.checkDocument` checks a capture document: its device (`IR.loadDevice`), its program
(`IR.loadFlow`, an artifact without control flow), its arguments and reference outputs, and its
optional `"witness"`. Documents without a witness and checkers that do not know the member read the
document as before.

## JSON

```json
{"version": 1, "steps": [[3, {"orders": {"order": "pairwise"}}],
                         [4, {"dot": [[[null, {"fma": 0}], {"fma": 1}], 2],
                              "accumulate": "float32"}],
                         [5, {"schedules": {"schedule": {"online": 64}}, "values": [V, ...]}]]}
```

lists the witnessed steps by id, strictly increasing and below the number of steps, each with any
of five keys: `orders`, the order of each listed order site of an operator step
(`Json.reduceOrder`); `schedules`, the schedule of each listed schedule site (`Json.schedule`);
`dot`, the tree every dot product of the step adds its terms along (`Witness.dotTree`: `null` the
zero, `"start"` the start value, an index a term whose product is rounded, `{"fma": i}` a term
fused into the addition that takes it, `[left, right]` a node), which gives the order of every
order site, so a step with it has no `orders`; `accumulate`, the format of the partial sums of its
dot products (`Json.floatFormat`); and `values`, the outputs of an operator or pullback step, as
tensors that `IR.loadValue` reads. `Witness.ofJson` rejects another version, an unknown key, a site
the step's operator lacks, a term index past the dot product's count, a dot tree or accumulator at
an operator without dot products, and orders, schedules, dot trees, accumulators or values at a
step that takes none. `Witness.ofOrders` builds the witness of an implementation whose reductions
run in a given order per step, as `TorchLean.Reveal` recovers it from a kernel
(`Reveal.Record.order`).
-/

@[expose] public section

namespace TorchLean

/-- **Whether the order of an operator's reductions can change its values**: it has an order site
and its reductions add or multiply. A maximum or a minimum (of `reduce`, `pool`, `cummax` or
`cummin`) is one of its terms, the same value in every order that reads them all, up to the payload
of a NaN, which is that of one of its NaN terms. -/
def Op.readsOrder : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .reduce op .. => op == .sum || op == .prod
  | _, _, .pool op .. => !(op matches .max | .min)
  | _, _, .cummax .. | _, _, .cummin .. => false
  | _, _, op => !op.orders.isEmpty

end TorchLean

namespace TorchLean.Witness

open Lean TorchLean.Json
open IR
open IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Floats.ExecFloat (ConversionStatus)

/-- What an implementation reports about one step it ran: the order at each order site, which it may
leave out where it ran in the program's or does not know the order, the schedule at each schedule
site it ran by another schedule, the tree of its dot products where it fused products or kept
partial sums in another format, the format of those partial sums, and its outputs where they may
differ from the ones its computation gives. -/
structure Step where
  /-- The order of each witnessed order site, by name. -/
  orders : List (String × Tensor.ReduceOrder) := []
  /-- The schedule of each witnessed schedule site, by name. -/
  schedules : List (String × Softmax.Schedule) := []
  /-- The outputs of the step, where they are witnessed. -/
  values? : Option (List (Value Machine.reference)) := none
  /-- The tree every dot product of an operator step adds its terms along, its fused products as
  pair leaves (`FusedDot.Witness`), where it is witnessed. -/
  dot? : Option ((n : Nat) × FusedDot.Witness n) := none
  /-- The format the partial sums of the dot products of an operator step are kept in, where it is
  not the result's. -/
  accumulate? : Option FloatFormat := none

/-- The choice a witnessed step ran at: its orders and schedules, its products fused where its dot
tree has a pair leaf, and its partial sums in its accumulator format, or the result's. -/
def Step.choice (s : Step) : Op.Choice :=
  { orders := s.orders, schedules := s.schedules, fma := s.dot?.any fun w => !w.2.rounded?,
    accumulate := s.accumulate?.toList }

/-- A witness of one run, by step id: `none` where nothing is witnessed. -/
abbrev Run := Array (Option Step)

/-- The witness of step `i`: the empty one where nothing is witnessed. -/
def Run.at (w : Run) (i : Nat) : Step := (w[i]?.join).getD {}

/-- The version of the JSON of a witness, which `Witness.ofJson` requires. -/
def formatVersion : Nat := 1

/-! ## Values within a number of steps -/

/-- Whether the words `a` and `b` of the element type `d` lie within `k` steps: in a binary format,
as `Arithmetic.within?` of FloatLib's `Model.arithmetic` counts them (within none only the same
word; from one on, at most `k` steps apart with the two zeros one word); in any other element type
they are the same word. -/
def wordNear? (k : Nat) (d : DType) (a b : Nat) : Bool :=
  match d with
  | .binary f => (Model.arithmetic f).within? k (Model.ofNatBits a : Model f) (Model.ofNatBits b)
  | _ => a == b

/-- Whether the values `v` and `w` lie within `k` steps: they have words of one element type and
shape, and their words lie within `k` steps entry by entry (`wordNear?`). -/
def valueNear? (k : Nat) (v w : Value Machine.reference) : Bool :=
  match v.words, w.words with
  | .ok (d, s, a), .ok (d', s', b) =>
      d == d' && s == s' && a.size == b.size &&
        (a.zip b).all fun q => wordNear? k d q.1 q.2
  | _, _ => false

/-- Whether `vs` lie within `k` steps of `ws`, value by value (`valueNear?`). -/
def near? (k : Nat) (vs ws : List (Value Machine.reference)) : Bool :=
  vs.length == ws.length && (vs.zip ws).all fun q => valueNear? k q.1 q.2

/-- Words within `k` steps are within every larger number of steps. -/
theorem wordNear?_mono {k k' : Nat} (hk : k ≤ k') {d : DType} {a b : Nat}
    (h : wordNear? k d a b = true) : wordNear? k' d a b = true := by
  cases d with
  | binary f =>
      exact FloatLib.Numerics.Refine.Arithmetic.within?_iff.2
        ((FloatLib.Numerics.Refine.Arithmetic.within?_iff.1 h).mono hk)
  | _ => exact h

/-- Values within `k` steps are within every larger number of steps. -/
theorem valueNear?_mono {k k' : Nat} (hk : k ≤ k') {v w : Value Machine.reference}
    (h : valueNear? k v w = true) : valueNear? k' v w = true := by
  unfold valueNear? at h ⊢
  split at h
  · simp only [Bool.and_eq_true, Array.all_eq_true] at h ⊢
    exact ⟨h.1, fun i hi => wordNear?_mono hk (h.2 i hi)⟩
  · cases h

/-- Lists of values within `k` steps are within every larger number of steps. -/
theorem near?_mono {k k' : Nat} (hk : k ≤ k') {vs ws : List (Value Machine.reference)}
    (h : near? k vs ws = true) : near? k' vs ws = true := by
  simp only [near?, Bool.and_eq_true, List.all_eq_true] at h ⊢
  exact ⟨h.1, fun q hq => valueNear?_mono hk (h.2 q hq)⟩

/-! ## Accumulators -/

/-- **The reference runtime's dot-product arithmetic in each accumulator format**, at a binary
element type `F`: the operands converted to the accumulator format to nearest (`IR.Binary.cast`),
products, sums and fused multiply-adds in its arithmetic, and the result converted back once
(`IEEE754.wideDot`), as FloatLib's `Model.reduceAlong` evaluates a reduction in an accumulator
format; none at another element type. -/
def accumulators : (d : DType) → Op.Accumulators (Machine.reference.Carrier d)
  | .binary F => fun G => some ⟨IR.Binary.Scalar G, IEEE754.wideDot
      (fun x => (IR.Binary.cast F G .nearest x).1) (fun y => (IR.Binary.cast G F .nearest y).1)⟩
  | _ => fun _ => none

/-- The dot-product arithmetic of a witnessed step at the element type `e`: the scalar's own
(`Op.nativeDot`) without an accumulator, and the reference runtime's in the accumulator's format
(`accumulators`) with one. -/
def dotArith (e : DType) [Context (Machine.reference.Carrier e)] :
    Option FloatFormat → Option ((γ : Type) × FusedDot.Dot (Machine.reference.Carrier e) γ)
  | none =>
      letI := Machine.reference.capabilities e
      some ⟨_, Op.nativeDot⟩
  | some G => accumulators e G

/-- Whether step `i` of `p` is at a scalar with arithmetic, where an operator but a custom one runs
at a choice (`opAt`); elsewhere it runs as declared. -/
def hasArithmetic (p : Program) (i : Nat) : Bool :=
  (p.scalar i).any fun e => (Machine.reference.arithmetic e).isSome

/-! ## The check -/

section Run

variable (A : IR.Choices) (p : Program) (P : Program.Payload Machine.reference)
  (args : Array (Value Machine.reference)) (w : Run)

/-- Step `i`, `n`, run as declared, where the choice `c` sets no order or schedule and is plain
(`Op.Choice.plain`): an operator without arithmetic or a custom operation has none to set. -/
def declared (c : Op.Choice) (earlier : Array (List (Value Machine.reference))) (i : Nat)
    (n : Program.Step) : Except String (List (Value Machine.reference) × ConversionStatus) := do
  unless c.orders.isEmpty && c.schedules.isEmpty && c.plain do
    throw s!"witness: step {i}: an order, a schedule, a dot tree or an accumulator at a step that \
      runs as declared"
  p.step Machine.reference P args earlier i n

/-- **Operator step `i` of `o` reading `refs`, with the witnessed step `s`**: at a scalar `e` with
arithmetic and an operator that is not a custom operation, where the step's entry of `A` admits
the choice `c` of `s` (`Step.choice`), the operator on its inputs read at `e`: run at `c`
(`Op.invokeAt`) where `c` is plain, and otherwise each entry computed along the witnessed dot tree,
or the rounded tree of the operator's order at `c`, by the arithmetic of the witnessed accumulator
(`dotArith`, `Op.invokeDot`); at any other step the step as declared (`declared`). -/
def opAt (s : Step) (earlier : Array (List (Value Machine.reference))) (i : Nat)
    (o : Operator) (refs : Array Ref) :
    Except String (List (Value Machine.reference) × ConversionStatus) :=
  match (Program.Step.node (.op o refs)).custom?, p.scalar i with
  | none, some e => match Machine.reference.arithmetic e with
    | some ctx =>
        letI := Machine.reference.storage e
        letI := ctx
        letI := Machine.reference.capabilities e
        do
        unless (A.entry i).admits e o.2.2 s.choice do
          throw s!"witness: step {i} ({o.2.2.tag}): the choices do not admit its orders, \
            schedules, fused products and accumulator"
        let inputs ← refs.toList.mapM fun r => do (← r.read earlier).toErased (some e)
        let results ← if s.choice.plain then o.2.2.invokeAt s.choice inputs else do
          let some n := o.2.2.dotCount?
            | throw s!"witness: step {i} ({o.2.2.tag}): a dot tree or an accumulator at an \
                operator without dot products"
          let w := s.dot?.getD
            ⟨n, FusedDot.Witness.ofOrder ((o.2.2.withChoice s.choice).order?.getD .leftFold) n⟩
          let some D := dotArith e s.accumulate?
            | throw s!"witness: step {i}: no arithmetic for its accumulator at {e}"
          o.2.2.invokeDot s.choice D.2 w.2 inputs
        pure (results.map (Value.ofErased (some e)), {})
    | none => declared p P args s.choice earlier i (.node (.op o refs))
  | _, _ => declared p P args s.choice earlier i (.node (.op o refs))

/-- The outputs a step keeps, of the computed outputs `ws` and the witnessed ones `values?`, at `k`
steps: `ws` where nothing is witnessed, and where the witnessed outputs lie within `k` steps of
`ws` (`near?`) the witnessed ones, or `ws` at `0` steps, where both have the same words. -/
def keep (k i : Nat) (values? : Option (List (Value Machine.reference)))
    (ws : List (Value Machine.reference)) : Except String (List (Value Machine.reference)) :=
  match values? with
  | none => pure ws
  | some vs =>
      if near? k vs ws then pure (if k = 0 then ws else vs)
      else throw s!"witness: step {i}: the witnessed outputs are not within {k} steps of the \
        computed ones"

/-- **The step of a checked run**, around `Program.step`: an operator step at its witnessed choice
(`opAt`), an operator or pullback step with its witnessed outputs where they are within its entry's
steps (`keep`), and every other step as declared. -/
def step (earlier : Array (List (Value Machine.reference))) (i : Nat) :
    Program.Step → Except String (List (Value Machine.reference) × ConversionStatus)
  | .node (.op o refs) => do
      let (ws, flags) ← opAt A p P args (w.at i) earlier i o refs
      pure (← keep (A.entry i).steps i (w.at i).values? ws, flags)
  | .pullback o refs cotangents => do
      let (ws, flags) ← p.step Machine.reference P args earlier i (.pullback o refs cotangents)
      pure (← keep (A.entry i).steps i (w.at i).values? ws, flags)
  | n => p.step Machine.reference P args earlier i n

end Run

/-- **The check**: one run of `p` on `args` by `Program.run` with the step of a checked run
(`step`), then each output against the claimed one of `outs` under the NaN policy `bitwise`
(`Capture.compareAll`). -/
def check (A : IR.Choices) (p : Program) (P : Program.Payload Machine.reference) (bitwise : Bool)
    (args : Array (Value Machine.reference)) (outs : List (Value Machine.reference)) (w : Run) :
    Except String Unit := do
  let (values, _) ← p.run Machine.reference P args (step A p P args w)
  let results ← p.outputs.toList.mapM (·.read values)
  Capture.compareAll bitwise results outs

/-! ## JSON -/

/-- The dot tree of `n` terms from its JSON: `null` the zero, `"start"` the start value, an index
`i` term `i` with its product rounded, `{"fma": i}` term `i` fused into the addition that takes it,
and `[left, right]` a node, every index below `n`. -/
def dotTree (n : Nat) (ctx : String) : Json → Except String (FusedDot.Witness n)
  | .null => pure (.leaf .zero)
  | .str "start" => pure (.leaf .start)
  | .arr ⟨[left, right]⟩ => do pure (.node (← dotTree n ctx left) (← dotTree n ctx right))
  | .arr _ => throw s!"JSON: {ctx}: a node of a dot tree has two entries"
  | .obj o => do
      let [("fma", index)] := o.toList
        | throw s!"JSON: {ctx}: a fused term of a dot tree is {"{"}\"fma\": index}"
      let i ← nat ctx index
      if h : i < n then pure (.leaf (.pair ⟨i, h⟩))
      else throw s!"JSON: {ctx}: term {i} of a dot product of {n} terms"
  | json => do
      let i ← nat ctx json
      if h : i < n then pure (.leaf (.value ⟨i, h⟩))
      else throw s!"JSON: {ctx}: term {i} of a dot product of {n} terms"

/-- The JSON `dotTree` reads for a dot tree. -/
def ofDotTree {n : Nat} : FusedDot.Witness n → Json
  | .leaf .zero => .null
  | .leaf .start => "start"
  | .leaf (.value i) => Lean.toJson i.val
  | .leaf (.pair i) => Json.mkObj [("fma", Lean.toJson i.val)]
  | .node left right => .arr #[ofDotTree left, ofDotTree right]

/-- The witness of one step from its JSON, for the step `n`: `orders`, `schedules`, `dot` and
`accumulate` only at an operator step, the sites naming sites of its operator and the dot tree and
the accumulator only where its operator computes dot products (`Op.dotCount?`), with no `orders`
beside a dot tree, whose order (`FusedDot.Witness.order`) every order site of the operator then
takes; and `values` only at an operator or pullback step, each value read from `tensors` where it is
an entry of the document's tensors file (`loadValue`). -/
def Step.ofJson (n : Program.Step) (ctx : String) (json : Json) (tensors : Tensors := ∅) :
    Except String Step := do
  let o ← object ctx json
  let keys := ["accumulate", "dot", "orders", "schedules", "values"]
  unless o.toList.all (keys.contains ·.1) do
    throw s!"JSON: {ctx}: the keys of a witnessed step are among {keys}, not {json.compress}"
  let sites (key : String) (names : List String) {α : Type} (read : Json → Except String α) :
      Except String (List (String × α)) := match o.get? key with
    | none => pure []
    | some json => do
        (← object s!"{ctx}.{key}" json).toList.mapM fun (name, value) => do
          unless names.contains name do
            throw s!"JSON: {ctx}.{key}: no site {name} at step's operator"
          pure (name, ← read value)
  let (orderSites, scheduleSites, terms?) : List String × List String × Option Nat := match n with
    | .node (.op ⟨_, _, op⟩ _) => (op.orders.map (·.1), op.schedules.map (·.1), op.dotCount?)
    | _ => ([], [], none)
  let values? ← match o.get? "values", n with
    | none, _ => pure none
    | some json, .node (.op ..) | some json, .pullback .. =>
        pure (some (← (← array s!"{ctx}.values" json).mapM
          (loadValue Machine.reference · tensors)).toList)
    | some _, _ => throw s!"JSON: {ctx}: values at a step that is no operator or pullback"
  let dot? : Option ((k : Nat) × FusedDot.Witness k) ← match o.get? "dot", terms? with
    | none, _ => pure none
    | some json, some k => pure (some ⟨k, ← dotTree k s!"{ctx}.dot" json⟩)
    | some _, none =>
        throw s!"JSON: {ctx}: a dot tree at a step whose operator computes no dot products"
  let accumulate? : Option FloatFormat ← match o.get? "accumulate", terms? with
    | none, _ => pure none
    | some json, some _ => pure (some (← floatFormat s!"{ctx}.accumulate" json))
    | some _, none =>
        throw s!"JSON: {ctx}: an accumulator at a step whose operator computes no dot products"
  let orders ← match dot? with
    | some w => do
        if o.contains "orders" then
          throw s!"JSON: {ctx}: a dot tree gives the order of the step, so it takes no orders"
        pure (orderSites.map fun name => (name, w.2.order))
    | none => sites "orders" orderSites reduceOrder
  pure { orders, schedules := ← sites "schedules" scheduleSites schedule, values?, dot?,
         accumulate? }

/-- The witness of the JSON `{"version": 1, "steps": [[id, step], ...]}` for the program `p`: ids
strictly increasing and below its number of steps, each step read by `Step.ofJson` with the
tensors `tensors`. -/
def ofJson (p : Program) (json : Json) (tensors : Tensors := ∅) : Except String Run := do
  let o ← exactObject "witness" ["steps", "version"] json
  let version ← natField "witness" "version" o
  unless version = formatVersion do
    throw s!"witness: version {version}, not {formatVersion}"
  let mut run : Run := Array.replicate p.nodes.size none
  let mut next := 0
  for entry in ← array "witness.steps" (← field "witness" "steps" o) do
    let pair ← array "witness.steps" entry
    unless pair.size = 2 do
      throw s!"witness: a witnessed step is [id, step], not {entry.compress}"
    let id ← nat "witness.steps" pair[0]!
    unless next ≤ id do
      throw s!"witness: the step ids increase strictly, and {id} comes after a larger one"
    let some node := p.nodes[id]?
      | throw s!"witness: no step {id} in a program of {p.nodes.size} steps"
    run := run.set! id (some (← Step.ofJson node.step s!"witness.steps[{id}]" pair[1]! tensors))
    next := id + 1
  pure run

/-- The JSON of a witnessed step that `Step.ofJson` reads, or an error at a value without words.
A step with a dot tree writes the tree in place of its orders. -/
def Step.toJson (s : Step) : Except String Json := do
  let values ← match s.values? with
    | none => pure []
    | some vs => pure [("values", Json.arr (← vs.mapM valueToJson).toArray)]
  pure <| Json.mkObj <|
    (if s.orders.isEmpty || s.dot?.isSome then []
      else [("orders", Json.mkObj (s.orders.map fun q => (q.1, ofReduceOrder q.2)))]) ++
    (if s.schedules.isEmpty then []
      else [("schedules", Json.mkObj (s.schedules.map fun q => (q.1, ofSchedule q.2)))]) ++
    (s.dot?.toList.map fun w => ("dot", ofDotTree w.2)) ++
    (s.accumulate?.toList.map fun G => ("accumulate", ofFloatFormat G)) ++
    values

/-- The JSON of a witness that `Witness.ofJson` reads, or an error at a value without words. -/
def toJson (w : Run) : Except String Json := do
  let steps ← (w.toList.zipIdx.filterMap fun q => q.1.map (q.2, ·)).mapM fun (i, s) => do
    pure (Json.arr #[Lean.toJson i, ← s.toJson])
  pure (Json.mkObj [("steps", Json.arr steps.toArray), ("version", Lean.toJson formatVersion)])

/-- The witness of an implementation whose reductions at step `i` run in `orders i`: every order
site of the operator at step `i` in that order, and nothing at a step without one, as
`TorchLean.Reveal` recovers the order from a kernel (`Reveal.Record.order`). -/
def ofOrders (p : Program) (orders : Nat → Option Tensor.ReduceOrder) : Run :=
  p.nodes.mapIdx fun i n => match n.step, orders i with
    | .node (.op ⟨_, _, op⟩ _), some order =>
        if op.orders.isEmpty then none
        else some { orders := op.orders.map fun q => (q.1, order) }
    | _, _ => none

/-- **A document's check**: its device (`IR.loadDevice`), its program and payload (`IR.loadFlow`,
refused for an artifact with control flow), its arguments and reference outputs, its `"witness"`
if it has one, each tensor read from `tensors` where it is an entry of the document's tensors file,
then `check` with the choices `A` and the NaN policy `bitwise`. -/
def checkDocument (document : Json) (A : IR.Choices) (bitwise : Bool) (tensors : Tensors := ∅) :
    Except String Unit := do
  let device ← loadDevice document
  let (flow, _) ← loadFlow document device tensors
  let .block (p, P) := flow
    | throw "certify: the artifact has control flow; certify checks artifacts without it"
  let args ← loadArguments Machine.reference document tensors
  let outs ← loadOutputs Machine.reference document tensors
  let w ← match document.getObjVal? "witness" with
    | .ok json => ofJson p json tensors
    | .error _ => pure #[]
  check A p P bitwise args outs.toList w

end TorchLean.Witness
