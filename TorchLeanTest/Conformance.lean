/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Conformance
public import TorchLean.Verify.Check.Run

/-!
# The conformance kit

`run` builds every part of the conformance kit (`TorchLean.Conformance.parts`) and runs each of
its cases (`TorchLean.Conformance.Case.run`) on one thread, beside the other checks of the suite,
and prints the number of cases and of what the parts leave out. `torchlean_check --kit` writes the
same cases. A document check of the command line without resolved choices is the check at the
empty choices.
-/

@[expose] public section

namespace TorchLeanTest.Conformance

-- The old call is the call at the empty choices.
example (path : String) (requests : List String) (bitwise : Bool) :
    TorchLean.Check.checkIR path requests bitwise =
      TorchLean.Check.checkIR path requests bitwise {} :=
  rfl

/-- Run every case of the conformance kit. -/
def run : IO Unit := do
  let summary ← TorchLean.Conformance.run 1
  IO.println s!"  conformance kit: {summary.cases} cases passed, {summary.omitted.size} omitted"

end TorchLeanTest.Conformance
