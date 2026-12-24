/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Explain
public meta import TorchLean.Verify.Run.Explain

/-!
# The example of "Runs under settings" in `docs/IR.md`

The declarations of that section, word for word (`run` compares the texts), with the plan
`#explain` prints for them and the run: the sum `10`, in the pairwise order.
-/

@[expose] public section

namespace TorchLeanTest.Run.Example

open TorchLean TorchLean.IR

/-- The sum of four binary32 entries. -/
def p : TypedProgram :=
  opProgram (.binary .binary32)
    (Op.reduce (s := [4]) .sum (List.finRange _) false (fun h => nomatch h))

/-- Every sum in the pairwise order, and every function correctly rounded. -/
def S : Settings := .every
  [⟨"sum_order = pairwise", .orders (· == .pairwise) (some [.pairwise]) (by simp)⟩,
   ⟨"ulps = 0", .steps 0⟩]

/-- The input `1, 2, 3, 4`, by its binary32 words. -/
def x : Array (IR.Program.Value .reference) :=
  match loadValue .reference (tensorToJson (.binary .binary32) [4]
      #[0x3F800000, 0x40000000, 0x40400000, 0x40800000]) with
  | .ok v => #[v]
  | .error _ => #[]

/--
info: `p` under `S` on lean:
  step 0: runs as declared
  step 1 (a node of `sum`): TorchLean's evaluator, proved, at the choice `order` in the pairwise
  order
    sum_order = pairwise
    ulps = 0
sets: nothing
-/
#guard_msgs (whitespace := lax) in
#explain p under S on lean

/-- `docs/IR.md` holds the declarations of this file as they are here, and the run of its example
gives `10`. A host test of the suite, from the package's directory. -/
def run : IO Unit := do
  let source ← IO.FS.readFile "TorchLeanTest/Run/Example.lean"
  let page ← IO.FS.readFile "docs/IR.md"
  let first := "/-- The sum of four binary32 entries. -/"
  let last := "  | .error _ => #[]\n"
  let example? := (source.splitOn first)[1]?.bind fun rest => (rest.splitOn last)[0]?
  let some text := example? | throw <| IO.userError "docs/IR.md: this file has no example"
  unless (page.splitOn (first ++ text ++ last)).length == 2 do
    throw <| IO.userError "docs/IR.md: the example of its section on runs is not the tested one"
  let r ← run p under S on lean x
  let outputs := (r.capture.getObjValD "reference_outputs").compress
  let ten := tensorToJson (.binary .binary32) [] #[0x41200000]
  unless outputs == (Lean.Json.arr #[ten]).compress do
    throw <| IO.userError s!"the example of docs/IR.md: outputs {outputs}, not [10]"
  IO.println "the example of docs/IR.md runs: 1 + 2 + 3 + 4 = 10 in the pairwise order"

end TorchLeanTest.Run.Example
