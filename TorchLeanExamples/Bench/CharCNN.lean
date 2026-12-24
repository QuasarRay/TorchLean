/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Zoo.CNN
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Bytes

/-!
# The character CNN of Zhang, Zhao and LeCun on AG News

`bench_charcnn` trains the small model of Zhang, Zhao and LeCun (2015, Table 1) on AG News:

- the input is the one-hot `70 × 1014` quantization of the text, the characters read from the end,
  one channel per letter of the paper's alphabet and an all-zero column for any other character.
  The model reads the character indices (`scripts/datasets/prepare_bench_data.py ag_news` writes
  them, `0` outside the alphabet), and its first step builds the one-hot texts from them on the
  device, as an embedding of a frozen identity table (`oneHot`), so a minibatch crosses to the
  device as `128 × 1014` indices;
- six one-dimensional convolutions into 256 channels with ReLU, of widths 7, 7, 3, 3, 3 and 3,
  the first, second and sixth followed by max pooling of width 3 and stride 3, so the head reads
  `256 × 34` features;
- two fully connected layers of 1,024 units with ReLU and dropout 0.5, then the four classes.

It follows the paper's optimizer: SGD with momentum 0.9 at learning rate 0.01, halved every three
epochs, on minibatches of 128, for 30 epochs. The convolutions start from the paper's Gaussian of
standard deviation 0.05; `MLP.Config` has no initialization option, so the fully connected layers
start from `nn.linear`'s default.

The protocol flags are those of `CLI.Training.ReplayOptions`. The test accuracy over all
7,600 test texts is logged after every epoch; the last batch is padded with empty texts, which are
not counted.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.CharCNN
open TorchLean
open autograd.Model.Loss (crossEntropy)

/-- The command's name. -/
def exeName : String := "bench_charcnn"

/-- Text length and alphabet size of the quantization. -/
abbrev length : Nat := 1014
abbrev alphabet : Nat := 70
abbrev classes : Nat := 4

/-- A one-dimensional window of width `k` and stride `stride`. -/
abbrev window (k : Nat) (stride : Nat := 1) : Shape.Window 1 :=
  { kernel := ![k], stride := ![stride], padLow := ![0] }

/-- The small model of Zhang et al. (2015, Table 1), with dropout `p` (their 0.5) after each
hidden fully connected layer; `p = 0` leaves dropout out. -/
def config (p : Float := 0.5) : nn.CNN.Config 1 :=
  let conv (k : Nat) : nn.ConvBlock.Config 1 :=
    { convolution :=
      { window k with outChannels := 256, weightInit? := some (Init.Scheme.normal 0 0.05) } }
  { inChannels := alphabet, spatial := [length], classCount := classes
    stages :=
      [ { block := conv 7, pooling := window 3 3 }
      , { block := conv 7, pooling := window 3 3 }
      , { leading := [conv 3, conv 3, conv 3], block := conv 3, pooling := window 3 3 } ]
    head := { hiddenWidths := [1024, 1024], dropout? := if p == 0 then none else some p } }

/-- The rows of the one-hot quantization: row `0`, for a character outside the alphabet, is zero,
and row `c` is the unit vector of the alphabet's `c`-th letter. -/
def oneHotTable {α : Type} [Storage α] [Context α] : Tensor α [alphabet + 1, alphabet] :=
  Tensor.ofFlatFn fun i => if i.val / alphabet == i.val % alphabet + 1 then 1 else 0

/-- The one-hot texts of a minibatch of character indices, the model's first step: each index reads
its row of `oneHotTable` (`nn.functional.embedding`), a constant the optimizer never sees, and the
alphabet axis moves before the text positions. Every entry is an exact `0` or `1`, so the
convolution reads the words of the one-hot batch built on the host. -/
def oneHot (batch : Nat) :
    nn.IndexedModel [batch, length] [batch, alphabet, length] (Fin (alphabet + 1)) :=
  { kind := s!"OneHot({alphabet + 1}, {alphabet})"
    stateShapes := []
    init := .nil
    roles := .nil
    forward := fun _ {α} _ _ {m} _ _ indices =>
      (show m (Ops.Ref (m := m) (α := α) [batch, alphabet, length]) from do
        let table ← Ops.const (m := m) (α := α) oneHotTable
        let rows ← nn.functional.embedding (m := m) (α := α) indices table
        Ops.apply (m := m) (α := α)
          (Op.permute (s := [batch, length, alphabet])
            (Shape.adjacentSwap [batch, length, alphabet] 1)
            (Shape.swapAdjacentAtDepth [batch, length, alphabet] 1)
            (Shape.permute_adjacentSwap [batch, length, alphabet] 1).symm) (rows, ())) }

/-- The model on minibatches of `batch` texts: `oneHot`, then the CNN of `config p`. -/
def model (p : Float) (batch : Nat) :
    nn.Builder (nn.IndexedModel [batch, length] [batch, classes] (Fin (alphabet + 1))) :=
  (nn.cnn (config p) [batch]).map (oneHot batch).andThen

/-- The command's flags. -/
structure Flags where
  dataDir : System.FilePath
  lr : Float
  batch : Nat
  halveEvery : Nat
  dropout : Float
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 0.01)
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := 128)
  let (halveEvery, args) ← CLI.takePositiveNatFlag args exeName "halve-every-epochs" (default := 3)
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  let (dropout, args) ← CLI.takeNonnegativeFloatFlag args exeName "dropout" (default := 0.5)
  pure ({ dataDir := dataDir, lr := lr, batch := batch, halveEvery := halveEvery,
           dropout := dropout, protocol := protocol }, args)



/-- A split: the character indices (`int32`, `rows × 1014`) and the classes (`float32`). -/
structure Split where
  text : ByteArray
  textAt : Nat
  label : ByteArray
  labelAt : Nat
  rows : Nat

/-- Load the split `name`. -/
def loadSplit (dir : System.FilePath) (name : String) : IO Split := do
  let (text, textAt) ← npyData (dir / "ag_news" / s!"ag_news_{name}_X.npy")
  let (label, labelAt) ← npyData (dir / "ag_news" / s!"ag_news_{name}_y.npy")
  let rows := (label.size - labelAt) / 4
  unless (text.size - textAt) == 4 * rows * length do
    throw <| IO.userError s!"{exeName}: {name}: {text.size - textAt} text bytes for {rows} rows"
  pure { text, textAt, label, labelAt, rows }

/-- The class of row `r`. -/
def Split.classOf (s : Split) (r : Nat) : Nat :=
  (Float32.ofBits (u32At s.label (s.labelAt + 4 * r))).toFloat.toUInt64.toNat

/-- The character index at position `j` of row `r`. -/
@[inline] def Split.charAt (s : Split) (r j : Nat) : Nat :=
  (u32At s.text (s.textAt + 4 * (r * length + j))).toNat

/-- The model's index of the character at position `j` of `row`: its letter's place in the
alphabet, `1` to `70`, and `0` for any other character and for a padding row (`none`). -/
def Split.indexAt (s : Split) (row : Option Nat) (j : Nat) : Fin (alphabet + 1) :=
  match row with
  | some r =>
      let c := s.charAt r j
      if h : c ≤ alphabet then ⟨c, Nat.lt_succ_of_le h⟩ else 0
  | none => 0

/-- The minibatch of `rows` (`none` for a padding row): the character indices and one-hot
classes. -/
def Split.batch (s : Split) (n : Nat) (rows : Array (Option Nat)) :
    Sample.Supervised (Fin (alphabet + 1)) [n, length] [n, classes] Float :=
  { input := Tensor.ofFlatFn fun i =>
      s.indexAt (rows.getD (i.val / length) default) (i.val % length)
    target := Tensor.ofFlatFn fun i =>
      match rows.getD (i.val / classes) default with
      | some r => if s.classOf r == i.val % classes then 1 else 0
      | none => 0 }

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let batch := flags.batch
  let train ← loadSplit flags.dataDir "train"
  let test ← loadSplit flags.dataDir "test"
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
    (rows? := some train.rows)
  let steps := flags.protocol.budget order.size
  let perEpoch := train.rows / batch
  let trainer := Trainer.create (model flags.dropout batch)
    { runtime with
      optimizer := optim.sgd { lr := flags.lr, momentum := some 0.9 }
      objective := crossEntropy 1 }
  let session ← trainer.open
    (scheduler := some (Trainer.Schedule.step flags.lr (flags.halveEvery * perEpoch) 0.5))
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let accuracy : IO Float := do
    let mut correct := 0
    for chunk in [0:(test.rows + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        let r := chunk * batch + k
        if r < test.rows then some r else none
      let logits := (← session.predict (test.batch batch rows).input).toArray
      for k in [0:batch] do
        let r := chunk * batch + k
        if r < test.rows then
          if argmaxAt logits (k * classes) classes == test.classOf r then correct := correct + 1
    pure (100 * correct.toFloat / test.rows.toFloat)
  for step in [0:steps] do
    let b := train.batch batch ((order.getD step default).map some)
    let _ ← metrics.update step (session.step b (loss := true))
    if (step + 1) % perEpoch == 0 then
      metrics.eval (step + 1) [("epoch", ((step + 1) / perEpoch).toFloat), ("accuracy", ← accuracy)]
  let final ← accuracy
  metrics.finish exeName steps [("accuracy", final)]
  IO.println s!"{exeName}: {steps} updates, test accuracy {final}%"

/-- `bench_charcnn`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.CharCNN
