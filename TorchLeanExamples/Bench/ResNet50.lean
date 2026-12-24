/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.ResNet20
public import TorchLeanExamples.Zoo.DenseNet

/-!
# ResNet-50 on images of 224 × 224

The ImageNet network of He, Zhang, Ren and Sun (2016, Table 1) as torchvision's `resnet50` builds
it: a `7 × 7` convolution of stride 2 into 64 channels and a `3 × 3` maximum pool of stride 2, then
3, 4, 6 and 3 bottleneck blocks of widths 64, 128, 256 and 512 on grids of 56, 28, 14 and 7, global
average pooling and a linear layer into 1,000 classes, 25,557,032 parameters in all. A bottleneck
is a `1 × 1` convolution to its width `w`, a `3 × 3` one, which has the stride of the block, and a
`1 × 1` one to `4 w` channels. Batch normalization follows every convolution. The first block of a
stage projects its shortcut by a `1 × 1` convolution (option B).
`bench_wide --model resnet50` times its training step.
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLeanExamples.Bench.ResNet50
open TorchLean
open ResNet20 (normalized conv3)
open nn.DenseNet.Config (stemPool)

/-- A `1 × 1` convolution with no bias, of stride `stride`. -/
abbrev conv1 (outChannels stride : Nat) : nn.Conv.Config 2 :=
  { outChannels, kernel := ![1, 1], stride := ![stride, stride], bias := false }

/-- The branch of a bottleneck of width `w`: `c` channels on an `n × n` grid to `4 w` on `m × m`. -/
def branch (batch c w n m stride : Nat)
    (h₁ : (conv1 w 1).convOutputSpatial ([n, n] : Tensor Nat [2]) = ([n, n] : Tensor Nat [2]))
    (h₂ : (conv3 w stride).convOutputSpatial ([n, n] : Tensor Nat [2]) =
      ([m, m] : Tensor Nat [2]))
    (h₃ : (conv1 (4 * w) 1).convOutputSpatial ([m, m] : Tensor Nat [2]) =
      ([m, m] : Tensor Nat [2])) :
    nn.Builder (nn.Sequential [batch, c, n, n] [batch, 4 * w, m, m]) := do
  let reduce ← normalized batch c n n (conv1 w 1) h₁
  let spatial ← normalized batch w n m (conv3 w stride) h₂
  let expand ← normalized batch w m m (conv1 (4 * w) 1) h₃
  let relu₁ ← nn.activation (s := [batch, w, n, n]) Op.relu
  let relu₂ ← nn.activation (s := [batch, w, m, m]) Op.relu
  pure (nn.compose![reduce, relu₁, spatial, relu₂, expand])

/-- A stage: the projecting block, then `more` blocks with the identity shortcut. -/
def stage (batch c w n m stride more : Nat)
    (h₁ : (conv1 w 1).convOutputSpatial ([n, n] : Tensor Nat [2]) = ([n, n] : Tensor Nat [2]))
    (h₂ : (conv3 w stride).convOutputSpatial ([n, n] : Tensor Nat [2]) =
      ([m, m] : Tensor Nat [2]))
    (h₃ : (conv1 (4 * w) stride).convOutputSpatial ([n, n] : Tensor Nat [2]) =
      ([m, m] : Tensor Nat [2]))
    (h₄ : (conv1 w 1).convOutputSpatial ([m, m] : Tensor Nat [2]) = ([m, m] : Tensor Nat [2]))
    (h₅ : (conv3 w 1).convOutputSpatial ([m, m] : Tensor Nat [2]) = ([m, m] : Tensor Nat [2]))
    (h₆ : (conv1 (4 * w) 1).convOutputSpatial ([m, m] : Tensor Nat [2]) =
      ([m, m] : Tensor Nat [2])) :
    nn.Builder (nn.Sequential [batch, c, n, n] [batch, 4 * w, m, m]) := do
  let relu ← nn.activation (s := [batch, 4 * w, m, m]) Op.relu
  let first ← branch batch c w n m stride h₁ h₂ h₆
  let shortcut ← normalized batch c n m (conv1 (4 * w) stride) h₃
  let mut blocks := nn.compose![nn.addBranches first shortcut, relu]
  for _ in [0:more] do
    let next ← branch batch (4 * w) w m m 1 h₄ h₅ h₆
    blocks := nn.compose![blocks, nn.addBranches next (.id _), relu]
  pure blocks

/-- The stem's convolution: `7 × 7`, stride 2, padding 3, into 64 channels. -/
abbrev stem : nn.Conv.Config 2 :=
  { outChannels := 64, kernel := ![7, 7], stride := ![2, 2], padLow := ![3, 3], bias := false }

/-- ResNet-50 on minibatches of `batch` images of `3 × 224 × 224`. -/
def model (batch : Nat) : nn.Builder (nn.Sequential [batch, 3, 224, 224] [batch, 1000]) := do
  let first ← normalized batch 3 224 112 stem (by rfl)
  let relu ← nn.activation (s := [batch, 64, 112, 112]) Op.relu
  let pooled ← nn.maxPool (channels := 64) ([112, 112] : Tensor Nat [2]) stemPool [batch]
  have hPool : [batch] ++ Shape.dim 64
      ((stemPool.poolOutputSpatial ([112, 112] : Tensor Nat [2]) false).to Shape) =
        [batch, 64, 56, 56] := rfl
  let pooled : nn.Sequential [batch, 64, 112, 112] [batch, 64, 56, 56] := hPool ▸ pooled
  let s₁ ← stage batch 64 64 56 56 1 2 (by rfl) (by rfl) (by rfl) (by rfl) (by rfl) (by rfl)
  let s₂ ← stage batch 256 128 56 28 2 3 (by rfl) (by rfl) (by rfl) (by rfl) (by rfl) (by rfl)
  let s₃ ← stage batch 512 256 28 14 2 5 (by rfl) (by rfl) (by rfl) (by rfl) (by rfl) (by rfl)
  let s₄ ← stage batch 1024 512 14 7 2 2 (by rfl) (by rfl) (by rfl) (by rfl) (by rfl) (by rfl)
  let mean ← nn.globalAvgPool (channels := 2048) ([7, 7] : Tensor Nat [2]) (batchShape := [batch])
  let head ← nn.linear 2048 1000 [batch]
  pure (nn.compose![first, relu, pooled, s₁, s₂, s₃, s₄, mean, head])

end TorchLeanExamples.Bench.ResNet50
