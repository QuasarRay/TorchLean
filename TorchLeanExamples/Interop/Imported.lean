/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Imported
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Data.NPY

/-!
# Running and training an imported model

`torchlean imported --document DOC.json --images X.npy ...` loads a capture document, with the
tensors file it names beside it (`IR.readDocument`), as a model (`IR.Imported.ofDocument`, then
`IR.Imported.layer`): one data input, a value of shape `σ = B :: rest`, and one output, a value of
shape `τ`. The images file holds rows of shape `rest`; batch `k` is rows `k * B` to `(k + 1) * B`,
taken cyclically.

* With `--out Y.bin` it writes the evaluation-mode outputs on the first `--batches N` batches
  (default 1) as binary64 words, little-endian.
* With `--inputs A.npy,B.npy,...`, one file per data input of any value, integer or Boolean port
  (token ids, say), it runs the program on those inputs instead, and writes every output to
  `--out`, in order: on the CPU at binary64 under the checked pure interpreter
  (`IR.Imported.eval`), and with `--device cuda` or `--device libtorch` through a session there at
  `--precision` (`IR.Imported.run`), value inputs uploaded and the others passed as data, every
  output a value.
* With `--labels L.npy` (class indices, one per row) and an output `[B, classes]`, it runs
  `--steps N` SGD updates (`--lr`, `--momentum`) with `Trainer.create` against cross-entropy over
  the class axis, on consecutive batches, and prints the training loss of each update. With
  `--save PATH` it then writes the trained state with `Session.save`.

The runtime flags of `Trainer.RunConfig.parse` (`--device`, `--precision`, `--arithmetic`) choose
where and in which format the model runs; the defaults are binary32 on the CPU. The model is the
document's program at that one format (`IR.Imported`), whatever the element types of its steps.
-/

@[expose] public section

namespace TorchLeanExamples.Interop.Imported
open TorchLean
open FloatLib.Floats.Native (Half BFloat16)
open TorchLean.Options.Words
open autograd.Model (Target)
open autograd.Model.Loss (crossEntropy)

/-- Command name used in diagnostics and by the top-level example runner. -/
def exeName : String := "imported"

/-- Command-line help. -/
def usage : String :=
  String.intercalate "\n"
    [ "Run or train an imported model (a capture document whose program is an operator graph)"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean imported --document DOC.json --images X.npy [options]"
    , ""
    , "Options:"
    , "  --out PATH         write the outputs on the first batches as binary64 words"
    , "  --batches N        batches that --out covers (default 1)"
    , "  --inputs A,B,...   NPY files of the data inputs: run on them (CPU: binary64)"
    , "  --labels PATH      class indices: train on consecutive batches"
    , "  --steps N          SGD updates (default 100)"
    , "  --save PATH        write the state after the last update"
    , "  --lr X             learning rate (default 0.01)"
    , "  --momentum X       momentum (default 0, plain SGD)"
    , s!"  --device auto|{Backend.Device.choices}"
    , "  --precision binary32|binary64|binary16|bfloat16"
    ]

/-- Rows `k * n` to `(k + 1) * n` of `values`, rows of `width` entries, taken cyclically, as a
tensor of shape `s`. -/
def batch (values : FloatArray) (width n k : Nat) (s : Shape) : Except String (Tensor Float s) := do
  let rows := values.size / width
  unless 0 < rows do throw s!"{exeName}: the images file is empty"
  unless values.size % width == 0 do
    throw s!"{exeName}: the images file holds {values.size} entries, not whole rows of {width}"
  let entries := Array.ofFn (n := n * width) fun i =>
    values.get! (((k * n + i.val / width) % rows) * width + i.val % width)
  if h : entries.size = Shape.size s then pure (Tensor.ofArray entries h)
  else throw s!"{exeName}: a batch has {entries.size} entries, the input {Shape.size s}"

/-- The binary64 words of `values`, little-endian. -/
def bytes (values : Array Float) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (8 * values.size)
  for v in values do
    let w := v.toBits
    for k in [0:8] do
      out := out.push (w >>> (8 * k).toUInt64).toUInt8
  pure out

/-- The erased value at `port` holding `values`, the entries of an NPY file of shape `shape`: a
value tensor, integer words (each value rounded toward zero) or Booleans (nonzero values). The file
must have the port's shape. The NPY reader gives every entry as binary64, which holds each integer
of magnitude below `2^53` exactly, so an integer input of magnitude `2^53` or more (or a NaN) is
refused. -/
def erasedOf (port : Port) (shape : Array Nat) (values : FloatArray) :
    Except String (ErasedValue Float) := do
  unless shape.toList == port.shape do
    throw s!"{exeName}: an NPY file of shape {shape.toList} for an input of shape {port.shape}"
  match port with
  | ⟨.value, s⟩ =>
      if h : values.data.size = Shape.size s then pure ⟨⟨.value, s⟩, Tensor.ofArray values.data h⟩
      else throw s!"{exeName}: {values.size} values for an input of shape {s}"
  | ⟨.integer signed width, s⟩ =>
      unless values.data.all fun v => Float.abs v < 9007199254740992.0 do
        throw s!"{exeName}: an integer input holds an entry of magnitude 2^53 or more, which its \
          binary64 staging cannot hold exactly"
      let words := values.data.map fun v => BitVec.ofInt width v.toInt64.toInt
      if h : words.size = Shape.size s then
        pure ⟨⟨.integer signed width, s⟩, Tensor.ofArray words h⟩
      else throw s!"{exeName}: {values.size} values for an input of shape {s}"
  | ⟨.bool, s⟩ =>
      let bits := values.data.map (· != 0.0)
      if h : bits.size = Shape.size s then pure ⟨⟨.bool, s⟩, Tensor.ofArray bits h⟩
      else throw s!"{exeName}: {values.size} values for an input of shape {s}"
  | _ => throw s!"{exeName}: an input at a frozen, detached or index port"

/-- The entries of an output as binary64 values: a value tensor's, integer words as signed or
unsigned integers, Booleans as 0 and 1. -/
def floatsOf : ErasedValue Float → Array Float
  | ⟨⟨.value, _⟩, x⟩ => x.toArray
  | ⟨⟨.integer true _, _⟩, x⟩ => x.toArray.map fun w => Float.ofInt w.toInt
  | ⟨⟨.integer false _, _⟩, x⟩ => x.toArray.map fun w => w.toNat.toFloat
  | ⟨⟨.bool, _⟩, x⟩ => x.toArray.map fun b => if b then 1.0 else 0.0
  | _ => #[]

/-- The outputs of `imported` on `inputs` through a session on `device` at the scalar `α`, every
value converted by `encode` and read back by `back`: value inputs and the state as the session's
inputs, Boolean and integer inputs as data (`Ops.dataConst`). An output that is not a value is
an error. `nospecialize` keeps the replay of the graph from being compiled once for each scalar. -/
@[nospecialize]
def onSession (α : Type) [Storage α] [Context α] [TensorTransfer α] [caps : Op.Capabilities α]
    (device : Backend.Device)
    (imported : IR.Imported) (inputs : List (ErasedValue Float)) (encode : Float → α)
    (back : α → Float) : IO (List (Array Float)) := do
  let session ← Session.create (α := α) { backend := device } (gradEnabled := false)
  let value (s : Shape) (x : Tensor Float s) : IO (IR.Replay.Value (SessionM α) α) := do
    pure ⟨⟨.value, s⟩, ← session.input (Tensor.map encode x)⟩
  let xs ← inputs.mapM fun
    | ⟨⟨.value, s⟩, x⟩ => value s x
    | ⟨⟨.integer signed width, s⟩, x⟩ =>
        pure (⟨⟨.integer signed width, s⟩, Ops.dataConst x⟩ : IR.Replay.Value (SessionM α) α)
    | ⟨⟨.bool, s⟩, x⟩ => pure (⟨⟨.bool, s⟩, Ops.dataConst x⟩ : IR.Replay.Value (SessionM α) α)
    | _ => throw (IO.userError s!"{exeName}: an input at a frozen, detached or index port")
  let state ← imported.state.mapM fun e => value e.shape e.value
  match ← (imported.run (mm := SessionM α) xs state caps).run session with
  | .error e => throw (IO.userError s!"{exeName}: {e}")
  | .ok ys => ys.mapM fun
    | ⟨⟨.value, _⟩, y⟩ => do pure ((Tensor.toArray (← session.getValue y)).map back)
    | _ => throw (IO.userError s!"{exeName}: an output that is not a value")

/-- The outputs of `imported` on `values` as `main` describes for `--inputs`: through a
session on the run's device at its precision under CUDA and LibTorch, and under the checked pure
interpreter at binary64 on the CPU tape. -/
def evaluate (run : Trainer.RunConfig) (imported : IR.Imported)
    (values : List (ErasedValue Float)) : IO (List (Array Float)) :=
  let device := run.toConfig.device
  if run.toConfig.usesLibTorch then
    match run.precision with
    | .binary32 => onSession Float32 device imported values Float.toFloat32 Float32.toFloat
    | .binary64 => onSession Float device imported values id id
    | .binary16 => onSession Half device imported values Half.ofFloat Half.toFloat
    | .bfloat16 => onSession BFloat16 device imported values BFloat16.ofFloat BFloat16.toFloat
  else do
    let ys ← IO.ofExcept (imported.eval values (imported.state.map fun e => ⟨e.shape, e.value⟩))
    pure (ys.map floatsOf)

/-- Write the outputs on the first `batches` batches to `out?`, train for `steps` updates on
`labels?` and write the trained state to `save?`, as `main` describes. -/
def train {σ τ : Shape} (model : nn.Sequential σ τ) (run : Trainer.RunConfig)
    (imagesPath : System.FilePath) (labels? out? save? : Option System.FilePath)
    (steps batches : Nat) : IO Unit := do
  let images ← IO.ofExcept (← Data.NPY.read imagesPath)
  let n := σ.head?.getD 1
  let width := Shape.size σ / n
  if let some outPath := out? then
    let trainer := Trainer.create model { run with }
    let session ← trainer.open
    IO.FS.withFile outPath .write fun handle => do
      for k in [0:batches] do
        let y ← session.predict (← IO.ofExcept (batch images.values width n k σ))
        handle.write (bytes y.toArray)
    IO.println s!"{exeName}: wrote {batches} outputs of shape {τ} to {outPath}"
  let some labelsPath := labels? | return
  let labels ← IO.ofExcept (← Data.NPY.read labelsPath)
  unless labels.values.size == images.values.size / width do
    throw (IO.userError s!"{exeName}: {labels.values.size} labels for \
      {images.values.size / width} images")
  let (some b, some classes) := (τ[0]?, τ[1]?)
    | throw (IO.userError s!"{exeName}: training needs logits of shape [batch, classes]")
  if h : τ = [b, classes] then
    unless b == n do throw (IO.userError s!"{exeName}: the output's batch is not the input's")
    let logits : nn.Sequential σ [b, classes] := h ▸ model
    let trainer : TorchLean.Trainer σ [b, classes] (Target.labels [b] [] classes) :=
      Trainer.create logits { run with target := Target.labels [b] [] classes,
                                       objective := crossEntropy 1 }
    let session ← trainer.open
    for k in [0:steps] do
      let input ← IO.ofExcept (batch images.values width n k σ)
      let rows := labels.values.size
      let classOf (i : Nat) : IO (Fin classes) := do
        -- A label is a class index: a whole number in `[0, classes)`, never cut to one.
        let value := labels.values.get! ((k * b + i) % rows)
        let c := value.toUInt64.toNat
        if hc : value ≥ 0 ∧ value.floor == value ∧ c < classes then pure ⟨c, hc.2.2⟩
        else throw (IO.userError s!"{exeName}: label {value} is not a class index below {classes}")
      let entries ← (Array.range b).mapM classOf
      let target ← if hs : entries.size = Shape.size [b] then pure (Tensor.ofArray entries hs)
        else throw (IO.userError s!"{exeName}: a label batch has the wrong size")
      let begin ← IO.monoMsNow
      let loss ← session.step ({ input, target } : Sample.Supervised Float σ [b] (Fin classes))
        (loss := true)
      IO.println s!"step {k} loss {loss} ms {(← IO.monoMsNow) - begin}"
    if let some path := save? then session.save path
  else throw (IO.userError s!"{exeName}: training needs logits of shape [batch, classes]")

/-- Entry point. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (document?, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "document"
  let (images?, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "images"
  let (labels?, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "labels"
  let (out?, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "out"
  let (save?, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "save"
  let (batches, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "batches" (default := 1)
  let (inputs?, args) ← CLI.orThrow exeName <| CLI.takeFlagValue? args "inputs"
  let (steps, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "steps" (default := 100)
  let (lr, args) ← CLI.orThrow exeName <| CLI.takePositiveFloatFlag args exeName "lr" 0.01
  let (momentum, args) ←
    CLI.orThrow exeName <| CLI.takeNonnegativeFloatFlag args exeName "momentum" 0.0
  let some documentPath := document? | throw (IO.userError s!"{exeName}: --document is required")
  let optimizer := optim.sgd { lr, momentum := if momentum == 0.0 then none else some momentum }
  let run ← Trainer.RunConfig.parseCommandLine exeName args { optimizer }
  let started ← IO.monoMsNow
  let (document, tensors) ← IR.readDocument documentPath
  let imported ← IO.ofExcept (IR.Imported.ofDocument document tensors)
  IO.println s!"{exeName}: {imported.graph.nodes.size} nodes, {imported.state.length} state \
    tensors, loaded in {(← IO.monoMsNow) - started} ms"
  if let some paths := inputs? then
    let files := (paths.splitOn ",").filter (!·.isEmpty)
    unless files.length == imported.inputs.length do
      throw (IO.userError s!"{exeName}: {files.length} input files for \
        {imported.inputs.length} data inputs")
    let values ← (files.zip imported.inputs).mapM fun (path, port) => do
      let contents ← IO.ofExcept (← Data.NPY.read path)
      IO.ofExcept (erasedOf port contents.shape contents.values)
    let begin ← IO.monoMsNow
    let ys ← evaluate run imported values
    IO.println s!"{exeName}: ran in {(← IO.monoMsNow) - begin} ms"
    if let some outPath := out? then
      IO.FS.writeBinFile outPath (bytes (ys.foldl (· ++ ·) #[]))
      IO.println s!"{exeName}: wrote {ys.length} outputs to {outPath}"
    return
  let some imagesPath := images? | throw (IO.userError s!"{exeName}: --images is required")
  let [⟨.value, σ⟩] := imported.inputs
    | throw (IO.userError s!"{exeName}: the model needs one data input, a value")
  let some ⟨.value, τ⟩ := imported.graph.outputs[0]?.bind imported.port?
    | throw (IO.userError s!"{exeName}: the model's output is not a value")
  match imported.layer σ τ with
  | .error e => throw (IO.userError s!"{exeName}: {e}")
  | .ok layer =>
      train (nn.Sequential.fromLayer layer) run imagesPath labels? out? save? steps batches

end TorchLeanExamples.Interop.Imported
