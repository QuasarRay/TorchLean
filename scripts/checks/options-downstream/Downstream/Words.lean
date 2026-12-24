/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Options.Words

/-!
# The words of a library that builds on TorchLean

`declareWords` with the library's own words namespace, `Downstream.Words`:
`Downstream.Words.gentle`, `Downstream.Words.brisk`, `Downstream.Words.steady`,
`Downstream.Words.swift` and `Downstream.Words.tuned`, which the library's tables coerce as
TorchLean's tables coerce its words, where a configuration file opens `Downstream.Words`.
-/

@[expose] public section

run_cmd TorchLean.Options.declareWords `Downstream.Words #[`gentle, `brisk, `steady, `swift, `tuned]
