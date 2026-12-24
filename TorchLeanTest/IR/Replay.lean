/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Imported
public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.IR.Artifact
public import TorchLean.NN.IR.Recompute
public import TorchLean.NN.IR.Fuse.Composite
public meta import TorchLean.NN.IR.Imported
public meta import TorchLean.NN.IR.Lowering
public meta import TorchLean.NN.IR.Artifact
public meta import TorchLean.NN.IR.Recompute
public meta import TorchLean.NN.IR.Fuse.Composite

/-!
# Replays, lifted bundles and imported documents

`IR.Replay.run_rel` (a replay under the checked pure interpreter is `Graph.run`) and
`IR.LoweredGraph.run_lift` (a lifted bundle runs as the bundle) hold for every graph; these checks
run both on small cases at `Float`, where `Imported.eval` replays the lifted graph.

* `scaled`, `x * w + w`, lowered from Lean, reads its parameter `w` twice; its lifted form has one
  state input that both reads share, and evaluates on its state as the bundle's graph does.
* `document` is a capture document with a data input, a listed state input, a constant of the
  scalar, a Boolean constant and its conversion to binary64. It reads as a bundle with one state
  read (`Imported.bundle`) and as the lifted form whose state is the listed input and then the
  constant, a buffer named `constant 2` (`Imported.ofDocument`); both evaluate to
  `(x + w) * c + b`. Its lifting table (`LoweredGraph.liftTable`) is `liftIndex` at every node.
* `chain` applies `relu` and `neg` alternately twenty times, each node read once by the next, as
  the compiled `Graph.eval` (`Graph.evalLive`, which releases each value after its last use) and as
  `Graph.run` with every value kept: both give one result.
* `fork` reads `relu x` at its last node; computed again there (`Graph.recompute`), it evaluates to
  the same values (`Graph.eval_recompute`).
* `arith`, `-(((x + y) * x - y) / y)`, has one region after its two inputs (`Graph.fuse`), which
  evaluates to the same values (`Graph.eval_fuse`); so do `movement`, a bias broadcast, a function,
  a transposition, a slice and a left-fold sum in one region, `gridSum`, a default-order sum of
  fibers of 200 entries unrolled as its grid, `foldSum 256`, while the left fold `foldSum 257` stays
  an operator, `gridMean`, the mean of a square, and `activations`,
  the ReLU, sigmoid, SiLU and tanh GELU joined by the IEEE extrema.
* `squared` is a `linear` layer whose weight is a graph value, the square of its parameter: the
  recorder takes it as one `linear` step (`IR.recordAll`).
-/

@[expose] public section

namespace TorchLeanTest.IR.Replay
open TorchLean

/-- The entries of a result that is one value, and none for any other result. -/
def entries : Except String (List (ErasedValue Float)) → Option (Array Float)
  | .ok [⟨⟨.value, s⟩, y⟩] => some (Tensor.toArray (y : Tensor Float s))
  | _ => none

/-- `x * w + w` on `[3]`, which reads its parameter `w` twice. -/
def scaled : Program Float [[3], [3]] [3] :=
  fun {m} _ _ => fun w x => (do
    let y ← Ops.apply (m := m) (α := Float) (.mul (s := [3])) (x, w, ())
    Ops.apply (m := m) (α := Float) (.add (s := [3])) (y, w, ())
    : m (Ops.Ref (m := m) (α := Float) [3]))

/-- The parameter `[1, 2, 3]`. -/
def weight : Tensor Float [3] := Tensor.ofFn fun i => i.val.toFloat + 1

/-- The input `[3, 4, 5]`. -/
def input : Tensor Float [3] := Tensor.ofFn fun i => i.val.toFloat + 3

/-- `scaled` lowered with its parameter trainable. -/
def lowered : Except String (IR.LoweredGraph Float) :=
  IR.lowerForward scaled (.cons weight .nil) (.cons .trainable .nil)

-- Both reads of `w` are slot 0, so the lifted form has one state input, trainable.
#guard ((do
    let m ← (← lowered).lift
    pure (m.state.length, m.inputs, m.state.map (·.role)) :
      Except String (Nat × List Port × List StateRole))).toOption ==
  some (1, [.value [3]], [.trainable])

-- `x * w + w` at `x = [3, 4, 5]`, `w = [1, 2, 3]` is `[4, 10, 18]`, as the bundle's graph and as
-- the lifted form on its initial state.
#guard entries (do let b ← lowered; b.graph.eval b.payload [⟨.value [3], input⟩]) ==
  some #[4, 10, 18]
#guard entries (do
    let m ← (← lowered).lift
    m.eval [⟨.value [3], input⟩] (m.state.map fun e => ⟨e.shape, e.value⟩)) == some #[4, 10, 18]

/-- The binary64 words of a vector, as a capture document holds them. -/
def words (t : Tensor Float [3]) : List Nat := (Tensor.toArray t).toList.map (·.toBits.toNat)

/-- A capture document of `(x + w) * c + b`: data input 0 and the state input 1, named `w`, at
value ports `[3]` of binary64, the constant `c = [1.5, 1.5, 1.5]`, the Boolean constant
`[true, false, true]` and its conversion `b` to binary64. -/
def document : Lean.Json :=
  let f64 := some (IR.DType.binary .binary64)
  let c : Tensor Float [3] := Tensor.ofFn fun _ => 1.5
  let a : IR.Artifact := ⟨⟨#[
      ⟨⟨.node (.input 0 (.value [3])), f64⟩, none⟩,
      ⟨⟨.node (.input 1 (.value [3])), f64⟩, none⟩,
      ⟨⟨.node (.const (.value [3])), f64⟩, some (words c).toArray⟩,
      ⟨⟨.node (.const (.bool [3])), none⟩, some #[1, 0, 1]⟩,
      ⟨⟨.cast .nearest ⟨3, 0⟩ (.value [3]), f64⟩, none⟩,
      ⟨⟨.node (.op ⟨_, _, Op.add (s := [3])⟩ #[⟨0, 0⟩, ⟨1, 0⟩]), f64⟩, none⟩,
      ⟨⟨.node (.op ⟨_, _, Op.mul (s := [3])⟩ #[⟨5, 0⟩, ⟨2, 0⟩]), f64⟩, none⟩,
      ⟨⟨.node (.op ⟨_, _, Op.add (s := [3])⟩ #[⟨6, 0⟩, ⟨4, 0⟩]), f64⟩, none⟩],
    #[⟨7, 0⟩]⟩, {}⟩
  Lean.Json.mkObj [("artifact", a.toJson),
    ("state", Lean.Json.arr #[Lean.Json.mkObj [("input", Lean.toJson (1 : Nat)),
      ("name", Lean.Json.str "w"), ("role", Lean.Json.str "trainable"),
      ("value", Lean.Json.mkObj [("dtype", (IR.DType.binary .binary64).toJson),
        ("shape", Lean.toJson [3]), ("bits", Lean.toJson (words weight))])]])]

-- The bundle reads the listed input as a constant of slot 0; the lifted form's state is that input
-- and then the constant `c` as a buffer, after the one data input.
#guard ((IR.Imported.bundle document).map (·.state.size)).toOption == some 1
#guard ((do
    let m ← IR.Imported.ofDocument document
    pure (m.inputs, m.state.map (·.name), m.state.map (·.role)) :
      Except String (List Port × List String × List StateRole))).toOption ==
  some ([.value [3]], ["w", "constant 2"], [.trainable, .buffer])

-- `(x + w) * c + b` at `x = [3, 4, 5]`, `w = [1, 2, 3]` is `[7, 9, 13]`, as the bundle's graph
-- and as the lifted form on its initial state.
#guard entries (do
    let b ← IR.Imported.bundle document
    b.graph.eval b.payload [⟨.value [3], input⟩]) == some #[7, 9, 13]
#guard entries (do
    let m ← IR.Imported.ofDocument document
    m.eval [⟨.value [3], input⟩] (m.state.map fun e => ⟨e.shape, e.value⟩)) == some #[7, 9, 13]

-- The lifting table reads `liftIndex` at every node of the bundle.
#guard ((do
    let b ← IR.Imported.bundle document
    pure (b.liftTable.toList == (List.range b.graph.nodes.size).map b.liftIndex) :
      Except String Bool)).toOption == some true

/-- `document` as version `version`, with the words of the constant `c` and of the state's `w` as
the entries `c` and `w` of a tensors file. -/
def namedDocument (version : Nat) : Lean.Json :=
  let artifact := (document.getObjValD "artifact")
  let constants := (artifact.getObjValD "constants").getArr?.toOption.getD #[]
  let entry := ((document.getObjValD "state").getArr?.toOption.getD #[])[0]?.getD .null
  ((document.setObjVal! "version" (Lean.toJson version)).setObjVal! "tensors" (.str "x")
    |>.setObjVal! "artifact" (artifact.setObjVal! "constants" (.arr (constants.set! 2 (.str "c"))))
    |>.setObjVal! "state" (.arr #[entry.setObjVal! "value"
      ((entry.getObjValD "value").setObjVal! "bits" (.str "w"))]))

/-- A tensors file whose entries `c` and `w` hold binary64 words at a dtype and shape. -/
def namedTensors (dtype : Checkpoint.Safetensors.DType) (shape : List Nat) : IR.Tensors :=
  let c : Tensor Float [3] := Tensor.ofFn fun _ => 1.5
  let data (x : Tensor Float [3]) := Bytes.pushWords .empty 8 id (words x).toArray
  .ofFile { entries := [⟨"c", dtype, shape, data c⟩, ⟨"w", dtype, shape, data weight⟩] }

/-- `namedDocument` read with the given tensors and run on `input`. -/
def runNamed (version : Nat) (tensors : IR.Tensors) : Except String (List (ErasedValue Float)) := do
  let m ← IR.Imported.ofDocument (namedDocument version) tensors
  m.eval [⟨.value [3], input⟩] (m.state.map fun e => ⟨e.shape, e.value⟩)

-- The entries of the tensors file at their element type and shape, and at the unsigned words of its
-- width and a flat shape, give the document's result. An entry of another element type of the same
-- width, or of another shape, a version above the readers' and a missing file are refused.
#guard entries (runNamed 2 (namedTensors .f64 [3])) == some #[7, 9, 13]
#guard entries (runNamed 2 (namedTensors .u64 [3])) == some #[7, 9, 13]
#guard entries (runNamed 2 (namedTensors .i64 [3])) == none
#guard entries (runNamed 2 (namedTensors .f32 [6])) == none
#guard entries (runNamed 2 (namedTensors .f64 [3, 1])) == none
#guard entries (runNamed 3 (namedTensors .f64 [3])) == none
#guard entries (runNamed 2 ∅) == none

-- A state that lists one input twice, or an input that the program lacks, is refused.
#guard ((IR.stateInputs document 2).map (·.length)).toOption == some 1
#guard (IR.stateInputs document 1).toOption.isNone
#guard (IR.stateInputs (document.setObjVal! "state" (.arr (((document.getObjValD "state").getArr?
  |>.toOption.getD #[]) ++ ((document.getObjValD "state").getArr?.toOption.getD #[])))) 2
  |>.toOption.isNone)

/-- `relu` and `neg` alternately, twenty times, on graph input `[3]`. -/
def chain : IR.Graph :=
  { nodes := #[.input 0 (.value [3])] ++ (Array.range 20).map fun i =>
      .op (if i % 2 = 0 then ⟨_, _, Op.relu (s := [3])⟩ else ⟨_, _, Op.neg (s := [3])⟩)
        #[⟨i, 0⟩]
    outputs := #[⟨20, 0⟩] }

-- The compiled evaluation, which releases each value after its last use, is the run that keeps
-- every value, read at the outputs.
#guard entries (chain.eval {} [⟨.value [3], input⟩]) ==
  entries (do
    let values ← chain.run ({} : IR.Payload Float) [⟨.value [3], input⟩]
    chain.outputs.toList.mapM (·.read values))
#guard (chain.releases.toList.map (·.toList)).take 3 == [[], [0], [1]]

/-- `relu x`, `neg x` and their sum, on graph input `[3]`. -/
def fork : IR.Graph :=
  { nodes := #[.input 0 (.value [3]), .op ⟨_, _, Op.relu (s := [3])⟩ #[⟨0, 0⟩],
      .op ⟨_, _, Op.neg (s := [3])⟩ #[⟨0, 0⟩], .op ⟨_, _, Op.add (s := [3])⟩ #[⟨1, 0⟩, ⟨2, 0⟩]]
    outputs := #[⟨3, 0⟩] }

-- `relu x` computed again before the sum: one node more, the same values.
#guard (fork.recompute 1 3).nodes.size == 5
#guard entries ((fork.recompute 1 3).eval (({} : IR.Payload Float).recompute 1 3)
    [⟨.value [3], input⟩]) == entries (fork.eval {} [⟨.value [3], input⟩])

/-- `-(((x + y) * x - y) / y)` on graph inputs `[3]`, each node read once by the next. -/
def arith : IR.Graph :=
  { nodes := #[.input 0 (.value [3]), .input 1 (.value [3]),
      .op ⟨_, _, Op.add (s := [3])⟩ #[⟨0, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.mul (s := [3])⟩ #[⟨2, 0⟩, ⟨0, 0⟩],
      .op ⟨_, _, Op.sub (s := [3])⟩ #[⟨3, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.div (s := [3]) .none⟩ #[⟨4, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.neg (s := [3])⟩ #[⟨5, 0⟩]]
    outputs := #[⟨6, 0⟩] }

/-- `arith` with its regions planned. -/
def planned : IR.Graph × IR.Payload Float := arith.fuse {} IR.Fuse.agrees_float

-- One region after the two inputs, with the same values.
#guard planned.1.nodes.size == 3
#guard entries (planned.1.eval planned.2 [⟨.value [3], input⟩, ⟨.value [3], weight⟩]) ==
  entries (arith.eval {} [⟨.value [3], input⟩, ⟨.value [3], weight⟩])

/-- `sum₀ (slice₀ (permute (exp (x + broadcast b))))` on graph inputs `[2, 3]` and `[3]`: a bias
broadcast along the rows, a function, a transposition, a slice of rows 1 and 2 and a left-fold sum
over the first axis. -/
def movement : IR.Graph :=
  { nodes := #[.input 0 (.value [2, 3]), .input 1 (.value [3]),
      .op ⟨_, _, (Op.broadcast (fun _ => ⟨1, by decide⟩) (by decide) :
        Op [.value [3]] [.value [2, 3]])⟩ #[⟨1, 0⟩],
      .op ⟨_, _, Op.add (s := [2, 3])⟩ #[⟨0, 0⟩, ⟨2, 0⟩],
      .op ⟨_, _, Op.exp (s := [2, 3])⟩ #[⟨3, 0⟩],
      .op ⟨_, _, Op.permute (s := [2, 3]) (Equiv.swap ⟨0, by decide⟩ ⟨1, by decide⟩) [3, 2]
        (by decide)⟩ #[⟨4, 0⟩],
      .op ⟨_, _, Op.slice (s := [3, 2]) [⟨0, by decide⟩] [1] [3] [1] (by decide)⟩ #[⟨5, 0⟩],
      .op ⟨_, _, Op.reduce (s := [2, 2]) .sum [⟨0, by decide⟩] false
        (fun h => absurd h (by decide)) .leftFold⟩ #[⟨6, 0⟩]]
    outputs := #[⟨7, 0⟩] }

/-- `movement` with its regions planned. -/
def movementPlanned : IR.Graph × IR.Payload Float := movement.fuse {} IR.Fuse.agrees_float

/-- An input of `[2, 3]`. -/
def wide : Tensor Float [2, 3] := Tensor.ofFlatFn fun i => i.val.toFloat / 4 - 0.5

-- One region after the two inputs, with the same values.
#guard movementPlanned.1.nodes.size == 3
#guard entries (movementPlanned.1.eval movementPlanned.2 [⟨.value [2, 3], wide⟩,
    ⟨.value [3], weight⟩]) ==
  entries (movement.eval {} [⟨.value [2, 3], wide⟩, ⟨.value [3], weight⟩])

/-- `sum₁ (x + x)` on graph input `[2, 200]`, the sum in the default order (`cudaTree`, a grid
of 256 lanes), each fiber of 200 entries one block. -/
def gridSum : IR.Graph :=
  { nodes := #[.input 0 (.value [2, 200]),
      .op ⟨_, _, Op.add (s := [2, 200])⟩ #[⟨0, 0⟩, ⟨0, 0⟩],
      .op ⟨_, _, Op.reduce (s := [2, 200]) .sum [⟨1, by decide⟩] false
        (fun h => absurd h (by decide)) .cudaTree⟩ #[⟨1, 0⟩]]
    outputs := #[⟨2, 0⟩] }

/-- `gridSum` with its regions planned. -/
def gridSumPlanned : IR.Graph × IR.Payload Float := gridSum.fuse {} IR.Fuse.agrees_float

/-- An input of `[2, 200]`. -/
def rows : Tensor Float [2, 200] := Tensor.ofFlatFn fun i => (i.val % 17).toFloat / 3 - 2

-- One region after the input, the unrolled grid of the default order, with the same values.
#guard gridSumPlanned.1.nodes.size == 2
#guard entries (gridSumPlanned.1.eval gridSumPlanned.2 [⟨.value [2, 200], rows⟩]) ==
  entries (gridSum.eval {} [⟨.value [2, 200], rows⟩])

/-- `sum₁ (x + x)` on graph input `[2, n]` in the left fold. -/
def foldSum (n : Nat) : IR.Graph :=
  { nodes := #[.input 0 (.value [2, n]),
      .op ⟨_, _, Op.add (s := [2, n])⟩ #[⟨0, 0⟩, ⟨0, 0⟩],
      .op ⟨_, _, Op.reduce (s := [2, n]) .sum [⟨1, Nat.one_lt_two⟩] false
        (fun h => absurd h (by decide)) .leftFold⟩ #[⟨1, 0⟩]]
    outputs := #[⟨2, 0⟩] }

-- A left fold of 256 entries is a region, and one of 257 stays an operator after its operand.
#guard ((foldSum 256).fuse {} IR.Fuse.agrees_float).1.nodes.size == 2
#guard ((foldSum 257).fuse {} IR.Fuse.agrees_float).1.nodes.size == 3

/-- `mean₁ (x * x)` on graph input `[2, 200]` in the default order. -/
def gridMean : IR.Graph :=
  { nodes := #[.input 0 (.value [2, 200]),
      .op ⟨_, _, Op.mul (s := [2, 200])⟩ #[⟨0, 0⟩, ⟨0, 0⟩],
      .op ⟨_, _, Op.mean (s := [2, 200]) [⟨1, by decide⟩] false .cudaTree⟩ #[⟨1, 0⟩]]
    outputs := #[⟨2, 0⟩] }

/-- `gridMean` with its regions planned. -/
def gridMeanPlanned : IR.Graph × IR.Payload Float := gridMean.fuse {} IR.Fuse.agrees_float

-- A mean of the default order is a region too, the sum unrolled and divided by the count.
#guard gridMeanPlanned.1.nodes.size == 2
#guard entries (gridMeanPlanned.1.eval gridMeanPlanned.2 [⟨.value [2, 200], rows⟩]) ==
  entries (gridMean.eval {} [⟨.value [2, 200], rows⟩])

/-- `max (relu x) (min (sigmoid x) (silu y)) + gelu y` on graph inputs `x, y : [36]`. -/
def activations : IR.Graph :=
  { nodes := #[.input 0 (.value [36]), .input 1 (.value [36]),
      .op ⟨_, _, Op.relu (s := [36])⟩ #[⟨0, 0⟩],
      .op ⟨_, _, Op.sigmoid (s := [36])⟩ #[⟨0, 0⟩],
      .op ⟨_, _, Op.silu (s := [36])⟩ #[⟨1, 0⟩],
      .op ⟨_, _, Op.minimum (s := [36])⟩ #[⟨3, 0⟩, ⟨4, 0⟩],
      .op ⟨_, _, Op.maximum (s := [36])⟩ #[⟨2, 0⟩, ⟨5, 0⟩],
      .op ⟨_, _, Op.gelu (s := [36]) .tanh⟩ #[⟨1, 0⟩],
      .op ⟨_, _, Op.add (s := [36])⟩ #[⟨6, 0⟩, ⟨7, 0⟩]]
    outputs := #[⟨8, 0⟩] }

/-- `f x y` and its ReLU on graph inputs `x, y : [36]`. -/
def extrema (f : Op [.value [36], .value [36]] [.value [36]]) : IR.Graph :=
  { nodes := #[.input 0 (.value [36]), .input 1 (.value [36]), .op ⟨_, _, f⟩ #[⟨0, 0⟩, ⟨1, 0⟩],
      .op ⟨_, _, Op.relu (s := [36])⟩ #[⟨2, 0⟩]]
    outputs := #[⟨3, 0⟩, ⟨2, 0⟩] }

/-- Values on every branch of the activations and the extrema: both zeros, both infinities and a
NaN among them. -/
def exceptional : Array Float := #[0, -0.0, 1.5, -2.25, 1 / 0, 0 / 0]

/-- Every pair of `exceptional`, the first entries and the second ones. -/
def pairs : Tensor Float [36] × Tensor Float [36] :=
  (Tensor.ofFlatFn fun i => exceptional.getD (i.val / 6) 0,
    Tensor.ofFlatFn fun i => exceptional.getD (i.val % 6) 0)

/-- The words of a graph's values on `pairs`. -/
def pairWords (g : IR.Graph) (P : IR.Payload Float) : Option (Array (Array UInt64)) :=
  (g.eval P [⟨.value [36], pairs.1⟩, ⟨.value [36], pairs.2⟩]).toOption.map fun ys =>
    ys.toArray.map fun
      | ⟨⟨.scalar .value, s⟩, y⟩ => (Tensor.toArray (y : Tensor Float s)).map (·.toBits)
      | _ => #[]

-- One region after the two inputs, with the same words at every pair.
#guard (activations.fuse {} IR.Fuse.agrees_float).1.nodes.size == 3
#guard let planned := activations.fuse {} IR.Fuse.agrees_float
  pairWords planned.1 planned.2 == pairWords activations {} && (pairWords activations {}).isSome
#guard [Op.maximum (s := [36]), Op.minimum (s := [36])].all fun f =>
  let planned := (extrema f).fuse {} IR.Fuse.agrees_float
  pairWords planned.1 planned.2 == pairWords (extrema f) {} && (pairWords (extrema f) {}).isSome

-- The row differential of layer normalization is one entry of its own shape, over its five inputs.
#guard ((IR.rowDifferentialGraph 3 5).entry? (α := Float)).map (·.1) == some [3, 5]
#guard ((IR.rowDifferentialGraph 0 5).entry? (α := Float32)).map (·.1) == some [0, 5]

/-- `linear (w * w) b x` on `[2]`, whose weight is computed from the parameter `w`. -/
def squared : Program Float [[2, 2], [2], [2]] [2] :=
  fun {m} _ _ => fun w b x => (do
    let w₂ ← Ops.apply (m := m) (α := Float) (.mul (s := [2, 2])) (w, w, ())
    Ops.apply (m := m) (α := Float) (Op.linear (lead := []) (inDim := 2) (outDim := 2))
      (w₂, b, x, ())
    : m (Ops.Ref (m := m) (α := Float) [2]))

-- At `w = [[1, 2], [3, 4]]`, `b = [0.5, -1]` and `x = [1, 1]` it is `[5.5, 24]`.
#guard entries (do
    let b ← IR.lowerForward squared
      (.cons (Tensor.ofFlatFn (s := [2, 2]) fun i => i.val.toFloat + 1)
        (.cons (Tensor.ofFn fun i => if i.val = 0 then 0.5 else -1) .nil))
      (.cons .trainable (.cons .trainable .nil))
    b.graph.eval b.payload [⟨.value [2], Tensor.ofFn fun _ => 1⟩]) == some #[5.5, 24]

/-- The replay theorem at `Float`, which has no differentiation metadata. -/
example [Op.Capabilities Float] {g : IR.Graph} {P : IR.Payload Float}
    (hcustom : ∀ j name shapes output (refs : Array IR.Ref),
      g.nodes[j]? = some (.op ⟨_, _, .custom name shapes output⟩ refs) → P.custom? j = none)
    (inputs : Array (IR.Replay.Value (Except String) Float)) (W : Array (List (ErasedValue Float)))
    (h : g.run P (inputs.toList.map IR.Replay.Value.erase) = .ok W) :
    ∃ V, IR.Replay.run g.nodes P #[] inputs ‹_› = .ok (.ok V) ∧
      V.map (·.map (·.map IR.Replay.Value.erase)) = W.map (·.map some) :=
  (IR.Replay.run_rel rfl hcustom inputs).2 W h

end TorchLeanTest.IR.Replay
