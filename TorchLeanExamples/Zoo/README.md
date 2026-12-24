# `TorchLeanExamples/Zoo`

These models are built from TorchLean's tensors and layers like those of
[`TorchLean/NN/Models`](../../TorchLean/NN/Models/README.md), but none of them carries a theorem
and no library module uses them. They keep their names in the `TorchLean` namespaces: `nn.cnn`,
`nn.resnet`, `nn.vit`, `nn.unet` and `nn.bert` are written as in the library, after
`import TorchLeanExamples.Zoo.CNN` and so on. A model moves into the library once it has a family
theorem or a library user.

## An example

```lean
import TorchLeanExamples.Zoo.CNN
import TorchLean.NN.Module
open TorchLean

-- LeNet-5 reads one 32 × 32 channel and gives ten logits.
def leNet : nn.Sequential [1, 32, 32] [10] :=
  nn.build 2026 (nn.cnn nn.CNN.Config.leNet5)

def main : IO Unit := do
  let module ← nn.Module.instantiate leNet (α := Float)
  module.eval
  let logits ← module.forward (Tensor.full [1, 32, 32] 0.5)
  IO.println (Tensor.pretty logits)
```

## The models

- Vision: `CNN.lean` (with `nn.CNN.Config.leNet5`, `alexNet` and `vgg`), `ResNet.lean`,
  `MobileNet.lean`, `DenseNet.lean`, `ViT.lean`, `UNet.lean`, `CLIP.lean`.
- Sequences: `BERT.lean`, `CausalTransformer.lean` (GPT and LLaMA configurations) with
  `CausalTransformer/LanguageModel.lean`, `Mamba.lean`, `Recurrent.lean`, `Word2Vec.lean`.
  Key-value cached decoding: `Transformer/Decode.lean` (every causal stack of encoder or decoder
  layers) and `CausalTransformer/Decode.lean` (`Decoder.decode` and `Decoder.generate` from a
  model's parameters).
- Graphs: `GAT.lean` (`nn.gatConv`) and `GraphSAGE.lean` (`nn.sageConv`), with the message passing
  of `TorchLean/NN/Functional/Graph.lean`.
- Generative: `Generative.lean`, `MaskedPatchReconstructor.lean`, `Diffusion/Loss.lean`.
- Operators: `DeepONet.lean`, `KAN.lean`.
- Classical: `LogisticRegression.lean`, `SVM.lean`, `PCA.lean`, `KMeans.lean`, `KNN.lean`,
  `NaiveBayes.lean`, `GMM.lean`, `HMM.lean`, `DecisionTree.lean`, `RandomForest.lean`,
  `GradientBoostedTrees.lean`, `Perceptron.lean`.

`scripts/lake.sh build TorchLeanExamples` builds them, and the commands of
[`TorchLeanExamples/Models`](../Models/README.md) train them on the CPU or the GPU. The library's
linters and its rules for model APIs check them as they check `TorchLean/NN/Models`.
