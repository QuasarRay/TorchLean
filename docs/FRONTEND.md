# Connecting another language

Any framework or language connects to TorchLean the same way. It writes what ran as a capture
document, and TorchLean's checker says whether the run is one the program allows. The producer is
never trusted: a wrong order, schedule or output makes the check fail and can't make a wrong result
pass. A Lean model is one more producer, and so is a kernel nobody modelled.

<img src="figures/frontend.svg" width="100%" alt="Producers in any language write capture documents and witnesses from the op table's schema. One checker, compiled by default and in the kernel on request, accepts a run only when Lean's theorem says its outputs are ones the program allows.">

This page says what a producer writes, what it can ask, and what a pass means.
[`docs/IR.md`](IR.md) has the formats in full, and [the guide's chapter on
specs](https://lean-dojo.github.io/TorchLean/blueprint/Writing-Specs/) reads the same relations
through the spec language.

## What a producer writes

A capture document ([`docs/IR.md`](IR.md#capture-documents)) holds:

- `"artifact"`: the program, a `torchlean.ir` artifact of TorchLean's operators, with the record
  of each operator step that Lean's `Op.encode` writes;
- `"arguments"` and `"reference_outputs"`: each tensor by element type, shape and every
  interchange word, or by the name of an entry of the safetensors file beside the document;
- `"declared_types"`: the element type and shape the producer's own metadata gives each value it
  lowered, which loading checks;
- `"frontend"` and `"reference_platform"`: who wrote it and for which device;
- optionally `"witness"`: what the implementation did where the program leaves it a choice, by step
  id: the order of a sum it ran in another order, the schedule of an attention, the tree and
  accumulator of a dot product with its fused products, and the outputs of a step where they may
  differ from the computed ones ([witnesses and certificates](IR.md#witnesses-and-certificates));
- optionally `"settings"`: the framework settings the run asked for and read back, under the
  framework's own names. No check reads them.

Producers write the program in its own orders, the left fold where the framework names none. The
freedom an implementation has is not in the document. It is in the choices the check is asked to
allow: `choicesOf S p` resolves the settings `S` into them
([runs under settings](IR.md#runs-under-settings)), and SpecLib's `#spec_export S on p` prints them for
a spec.

A producer needs no table of operators of its own. `torchlean_check --op-schema <schema.json>`
writes every operator's record fields with their kinds and defaults, and `torchlean_check
--op-table <table.json> <dtype>...` writes the op table at those element types. The Python
package's operator records (`languages/python/torchlean/_ops.py`) and the Rust check crate
(`languages/rust/check`) are generated from the schema, so a new operator in Lean needs no code in
either.

## Requests and reports

```bash
torchlean_check [--bitwise] [--choices <choices.json>] <document.json> [types|execute|compare|certify]...
```

- `types` loads the document and checks the program, its payload and its declared types.
- `execute` runs the program on the reference runtime.
- `compare` compares the reference outputs with that run, word for word. Two NaNs agree whatever
  their sign and payload, and with `--bitwise` their words must match too.
- `certify` checks the reference outputs against everything the choices allow, with the witness.
  Without `--choices` the choices are empty and every step is pinned, so `certify` agrees with
  `compare`.

The report is one JSON object with `"ok"` and a finding per check. `verify ir` takes the same
arguments, Python calls it through `torchlean.verify` and `torchlean.check`, and Rust through
`Checker::check` in `languages/rust/check`. The Python package's [optional
extension](../languages/python/README.md#installing) runs the same checker in the Python process.

## What `certify` proves

`Witness.checkDocument` runs the program once on the reference runtime: each operator step at its
witnessed choice, where the step's entry of the choices admits it, keeping witnessed outputs where
they lie within the entry's steps of the computed ones. Then it compares the program's outputs with
the reference outputs. Each step runs once, so the check is linear in the run and the witness.

`Witness.checkDocument_sound` says what a pass means: the document loads as an artifact without
control flow, and its reference outputs match, under the NaN policy, outputs the program allows
under the choices (`Witness.Certified`), whoever produced the run and the witness. Under the empty
choices those are the evaluator's outputs (`Witness.certified_empty`). The check is not vacuous: the
evaluator's own outputs pass with no witness under every choices that keep each operator as it is
(`Witness.check_eval`). An artifact with control flow is not certified.

An entry's steps count from the output computed at the choice, in the output's format, not from the
correctly rounded value. Where a spec leaves a sum's order free and the record has no witness of
it, Lean's `check … against` bounds each such sum by its family bound instead, and says "within the
bound", never "allowed".

## Producers and claims

| producer | writes | claim | checked by | statement | trusted |
| --- | --- | --- | --- | --- | --- |
| PyTorch, JAX, StableHLO, ONNX (`languages/python`) | documents, records from the schema | the framework's outputs on these arguments | `certify` under a spec's choices (`torchlean.check`) | `Witness.checkDocument_sound` | the importer's translation: the document is about the IR program it wrote |
| a native kernel probed by `TorchLean.Reveal` | a witness of its orders (`Witness.ofOrders`) | its outputs in the order it revealed | `certify` with the orders allowed | `Witness.checkDocument_sound` | nothing beyond the checker. Outputs that differ from the witnessed order's fail; a pass shows the outputs allowed, not which tree ran |
| any implementation, in any language, written by a person or a model | outputs, and optionally a witness with values | each step within the entry's steps of its operator at its inputs | `certify` with `steps` in the choices | `Witness.checkDocument_sound` | nothing beyond the checker |
| a Lean program (`IR.Graph`) | `IR.Artifact.ofGraph` | the same as any producer | the same | the same, with `Artifact.program_graph?_ofGraph` | nothing |
| Rust, by what it computes (`languages/rust/check`) | documents from the schema | the Rust code's outputs | `certify` | `Witness.checkDocument_sound` | nothing the crate writes |
| Rust, by its code, through Charon and Aeneas (`languages/rust`) | Lean functions and `f.reads` | for all inputs | Lean's kernel | `Reading.rel_fn_iff`, `refines_of_isSome` | rustc's MIR, Charon and Aeneas, and Aeneas's six axioms |
| generated elementwise CUDA kernels | the kernel's program | for all inputs | Lean's kernel | `Kernel.Elementwise.refines` | the GPU compiler, the driver and the device |

A Rust reading `f.spec` returns `none` when the function panics, overflows, reads out of bounds or
does not terminate. So a reading on its own promises no run, and a claim that the function returns
adds the theorem that the reading is `some` on the assumed inputs (`refines_of_isSome`,
[`languages/rust`](../languages/rust/README.md#readings-are-refinements)).

## The conformance kit

```bash
torchlean_check --kit <directory> [part]...
```

writes the kit's cases as files, each a request, a document and the report it must get, so a
checker or a producer in another language runs the same cases. Its parts are every pointwise
operator at every binary format the frameworks name, on the format's probe values; sums whose
claimed order differs from the program's; a two-step trace with witnessed values; and nine
malformed documents that must fail `types`. Every case runs on this checker before it is written,
and what the kit leaves out is listed with the reason. For a producer, passing means that for each
kit computation it can express, its document passes `types` and its program `compare`s bitwise
with the kit's outputs on the kit's arguments.

## Compiled by default, the kernel on request

`torchlean_check` runs compiled Lean code, so it trusts Lean's compiler and runtime,
`Lean.Json.parse` and the executable replacements of what it imports
([`docs/TRUST_BOUNDARIES.md`](TRUST_BOUNDARIES.md#lean-axioms-and-hidden-implementations)). The
same statement can be proved by `decide +kernel` for a run written as a Lean term
(`TorchLeanTest/Verification/Kernel.lean` does it for two cases of the kit), which trusts Lean's kernel and none of that code. It is for small runs: the kernel
reads every word.

## Reference interpreter, target interpreter, proof checker

A verifier built from a reference interpreter of the source language, an interpreter of the target
and a proof checker, which shows that the target's results equal the reference's, is one instance
of this:

| piece | here |
| --- | --- |
| the source program | an IR program (`torchlean.ir`), from any producer |
| the reference interpreter | `Program.eval .reference`, which the program allows under pinned choices |
| the target interpreter | any implementation as a relation, or a black box seen through its outputs and witness |
| the proof | a Lean proof of `Refines`, checked by the kernel, or a witness checked by a `Certificate` |
| the proof checker | Lean's kernel for proofs; `Witness.check`, compiled or by `decide +kernel`, for witnesses |
| "target equals reference" | `Refines Eq Level.bits impl (Spec.fn RefInterp)` |

That last line is equality only as refinement both ways, for a total and deterministic target.
TorchLean is more general in three places: the spec is a relation (any order a spec allows, `k`
steps of a format, the schedules of attention), the level is a parameter (the bits, the reals
through a rounding map, within a tolerance) and so is the scalar. It gives no target semantics of
its own for a TPU or any other chip, and its proofs stop at the Lean semantics of the CUDA source
it generates. Verifiers with a checker that needs no Mathlib, proofs about compiled target code or
target models with communication are ahead there, and they plug in through the same extension
points ([the guide](https://lean-dojo.github.io/TorchLean/blueprint/Writing-Specs/Kernels-and-Runs/)).

## Meanings by scalar type

What each operator computes at each scalar type, the reals, the binary formats and the native
floats, is [in `docs/IR.md`](IR.md#meanings-by-scalar-type), and that text is the normative one.
