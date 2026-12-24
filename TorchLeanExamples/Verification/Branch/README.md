# A branch-and-bound proof

`verify -- certificate` checks this proof when it gets no options. The network has two inputs, two
hidden layers of six ReLUs and two outputs. `property.vnnlib` names two unsafe regions of outputs
over the box `[-1, 1]²`: one bounds `y₀ - y₁` from above, and the other bounds both outputs. CROWN's
bound without splits does not refute the first, so the proof splits ReLUs into their two phases.

| File | What it holds |
| --- | --- |
| `network.json` | The network as `python3 -m torchlean.onnx` writes it, with its weights. |
| `property.vnnlib` | The property. |
| `proof.json` | The leaves, their cuts, and the multiplier of every cut. |
| `proof.json.slopes` | The slope of the line below each unstable ReLU, one byte each. |

```bash
scripts/lake.sh exe verify -- certificate
```

prints one line for the reals and one for `float32`, the network's format, each with
`"accepted":true`. The proof is the output of
`scripts/verification/branch/prove.py --split phase --root-iterations 0` on the system that
`verify -- certificate --system` writes.
[VERIFY.md](../../../docs/VERIFY.md#vnn-lib-properties-from-branch-and-bound-proofs) describes the
check and its theorems.
