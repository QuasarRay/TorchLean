# `TorchLean`

The library is in five layers, each built on the ones before it:

- [`Tensor`](Tensor/README.md): shape-indexed tensors, their operations and the operator table.
- [`CUDA`](CUDA/README.md): the GPU library and the compiler for custom computations.
- [`NN`](NN/README.md): models, training, differentiation and the graph IR.
- [`Verify`](Verify/README.md): checkers, bound propagation and rounding error.

[docs/MAP.md](../docs/MAP.md) has one line for every folder below these, with its namespace, and
says what to import for each task.
