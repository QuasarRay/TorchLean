# Languages

The packages that connect TorchLean to other languages.

- [`python`](python/README.md): the `torchlean` Python package, which imports PyTorch and JAX
  graphs, StableHLO modules and ONNX models into the IR, with the checker as an [optional
  extension](python/README.md#installing).
- [`rust`](rust/README.md): the optional bridge that reads Rust functions translated by Charon and
  Aeneas. It is its own Lake package and is not in TorchLean's default build.

Every package connects the same way. A producer writes what ran as a capture document, the program
in TorchLean's operators with its arguments, its outputs and optionally a witness of the choices it
made, and `torchlean_check certify` accepts the run only when the outputs are ones the program
allows under the given choices (`Witness.checkDocument_sound`), so the producer is never trusted.
Python writes these documents for PyTorch, JAX, StableHLO and ONNX, and runs and checks a model
under choices with `torchlean.run` and `torchlean.check`, which also take the name of a spec where
the Python package of SpecLib's `Repos/TorchLean` is installed. Rust writes them for
runs of plain Rust code (`rust/check`), and reads code translated by Charon and Aeneas as a
refinement whose `none` is a failure or a run that does not end.
[`docs/FRONTEND.md`](../docs/FRONTEND.md) says what a producer in another language writes.
