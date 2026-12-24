/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# A word for a value that holds a format

A second library's words, `DownstreamWrong.Words`, with the word `single`, the name of
`Downstream.Width.single`, which holds FloatLib's `binary32`: a format has no word, so the options
check, run with this library's root, refuses it.
-/

@[expose] public section

run_cmd TorchLean.Options.declareWords `DownstreamWrong.Words #[`single]
