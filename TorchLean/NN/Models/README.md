# `TorchLean/NN/Models`

We use `MLP.forward`, `Transformer.forward` and `T5.forward` to specify the forward pass in terms
of the tensors and layers in `TorchLean/Tensor`. We do the same for the diffusion samplers, the
generative models and the Hopfield network, and prove properties of these definitions.

A model belongs here when it carries a family theorem or when another library module uses it.
`Recurrent/Stack/Correctness.lean` is of the first kind: for every scalar with `Storage` and
`Context`, `run` is the state recursion. `Transformer.lean` is of the second: it has no theorem,
but the sequential builder and `T5.lean` build on its layers. The models with neither, such as
`nn.cnn`, `nn.resnet`, `nn.vit` and `nn.bert`, are in
[`TorchLeanExamples/Zoo`](../../../TorchLeanExamples/Zoo/README.md) (`TorchLeanExamples.Zoo.CNN`).
A zoo model joins the library once it has a family theorem or a library user.

## An example

```lean
import TorchLean.NN.Models.FNO
import TorchLean.NN.Module
open TorchLean

-- A one-dimensional Fourier neural operator on eight grid points that keeps two modes.
def config : nn.FNO.Config 1 := { spatial := [8], modes := [2], width := 4, layerCount := 2 }

def fno : nn.Sequential [8] [8] := nn.build 2026 (nn.fno config)

def main : IO Unit := do
  let module ← nn.Module.instantiate fno (α := Float)
  module.eval
  let output ← module.forward (Tensor.full [8] 0.5)
  IO.println (Tensor.pretty output)
```

`nn.build` fixes the initialization seed and plan of every layer from the seed `2026`, and
`nn.Module.instantiate` draws the parameters from those plans into binary64 storage that a forward
pass reads.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the models. A file imports the model it uses, such as
`TorchLean.NN.Models.FNO`, and `Trainer.create` trains an architecture as in
[the NN layer's example](../README.md). The files, by family:

- Sequences: `Transformer.lean` and `T5.lean`; `Recurrent/Stack.lean`, the RNN, LSTM and GRU stack;
  `Mamba/Recurrence.lean`, `Mamba/Block.lean` and `S4.lean`, the state-space recurrences that
  `TorchLean/NN/StateSpace/Causality.lean` proves causal. The trainable encoder-decoder Transformer
  is `nn.encoderDecoder` with `nn.transformerDecoder` (`TorchLean/NN/Builder/EncoderDecoder.lean`).
- Graphs: `GCN.lean` propagates along an edge list (`nn.Graph`, PyTorch Geometric's `edge_index`)
  with the message passing of `TorchLean/NN/Functional/Graph.lean` (`propagate`, `segmentSoftmax`,
  `scatterRows`), so no `[n, n]` tensor is built. `nn.Graph.ofAdjacency` gives the graph of a
  Boolean adjacency matrix.
- Generative: `Autoencoder.lean`, `VAE.lean`, `VQVAE.lean`, `GAN.lean`, `NormalizingFlow.lean`,
  `Diffusion.lean`.
- Operators and dynamics: `FNO.lean`, `Hopfield.lean`.
- Classical: `LinearRegression.lean`.
- Reinforcement learning: `PPO.lean`, `ContinuousControl.lean`.
- Heads and the MLP: `Classifier.lean`, `MLP.lean`.

A subdirectory with a model's name holds its parts and the proofs about it.

A model's training objective is best written with registered operators, so that the autograd
tape differentiates it, as the linear regression here and the logistic regression and the SVMs of
the zoo do. A hand-written backward comes with a theorem that ties it to the derivative, as
`MLP.vjpOp` does (`MLP.vjpOp_backward_eq_fderiv`).

## Documentation

[`TorchLeanExamples/Models`](../../../TorchLeanExamples/Models/README.md) trains these models and
the zoo's from the command line. The guide's pages [Modern Models][modern] and
[Generative Models][generative] cover several of them.

[modern]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Modern-Models/
[generative]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Generative-Models/
