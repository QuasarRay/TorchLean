# `TorchLean/Verify`

We use `TorchLean.Verify` to check properties of models, graphs, datasets and PDE residuals. In
many cases we can do the expensive computation outside Lean and check a certificate here.

We treat external JSON as untrusted input. Each checker tests a specific predicate, and its
soundness theorem tells us what we can conclude when it succeeds.

## An example

This query asks whether `relu(x) + relu(-x) < 3/2` for every real `x` in `[-1, 1]`:

```json
{
  "format": "crown_query_v1",
  "input_dim": 1,
  "input": {"lo": ["-1"], "hi": ["1"]},
  "layers": [
    {"kind": "linear", "weights": [["1"], ["-1"]], "bias": ["0", "0"]},
    {"kind": "relu", "alpha": ["1/2", "1/2"]},
    {"kind": "linear", "weights": [["1", "1"]], "bias": ["0"]}
  ],
  "query": {"weights": [["1"]], "bias": ["-3/2"], "strict": true}
}
```

`scripts/lake.sh exe verify -- crown-query query.json` reports that the query is proved for every
real input in the box. The checker recomputes the CROWN bounds in exact rational arithmetic, each
chord slope rounded down to a multiple of `2⁻⁶⁴`, and
`Certificate.CROWNQuery.isTextAccepted_sound` proves that an accepted document's inequalities hold
for every real input in its box.

## Building and using it

`scripts/lake.sh build TorchLean.Verify TorchLean.Verify.Roundoff.Coverage` builds the layer with its
roundoff coverage modules (`Roundoff/Coverage/`, a library of their own).
`scripts/lake.sh exe verify -- all` runs the curated verification suite, and
`scripts/lake.sh exe verify --help` lists the commands. A trained model is checked with
`trained.verify center (radius := r)` from `TorchLean.Verify.Trainer`.

- [`CROWN/`](CROWN/README.md): IBP and CROWN bound propagation over graphs of registered
  operators, and its soundness theorems.
- `Certificate/`: JSON certificate formats and their checkers.
- [`Roundoff/`](Roundoff/README.md) and [`Floats/`](Floats/README.md): rounding-error
  theorems for runtime operators, and the rounded reals of a binary format.
- [`UniversalApproximation/`](UniversalApproximation/README.md) and
  [`LibTorch/`](LibTorch/README.md): ReLU approximation in binary arithmetic, and the contract for
  native LibTorch arithmetic. Lipschitz and margin bounds are in
  [`TorchLean/NN/Robustness`](../NN/Robustness/README.md).
- `Roundoff/Coverage/`: the `#roundoff_coverage` runs over the operator specifications.
- `Reading/`: the readings of code that a translator wrote from another language, and the reader
  that proves `f.reads : Rel f f.spec` for a translated definition `f`. The
  [Rust bridge](../../languages/rust/README.md) builds on it.
- `Reveal/`: rebuilds the binary tree a native sum adds along from its outputs on chosen inputs
  (`#reveal_order`). By `reveal_eq_canon`, when the labels read from the probes are the meet sizes
  of a binary tree without repeated leaves, the rebuilt tree is that tree up to the order of each
  node's children. `reveal_fold` proves that the labels have this form for a fold whose addition
  satisfies the probe laws; for a native kernel the revealed tree is a measurement.

## Documentation

[docs/VERIFY.md](../../docs/VERIFY.md) describes every directory, the workflows, which safety
verdicts rest on a theorem about the real semantics, the public imports and the certificate
formats. The [verification examples](../../TorchLeanExamples/Verification/README.md) run the
checkers, and the guide's page [Neural Network Verification][guide] works through them.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Formal-Verification-and-Certificates/Neural-Network-Verification/
