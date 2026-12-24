/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command
public meta import Lean.Util.CollectAxioms

/-!
# The axiom check

`Axioms.check roots` runs `Lean.collectAxioms`, the function behind `#print axioms`, on every
theorem of the imported modules whose names start with one of `roots`, including private theorems
and the ones Lean generates, such as equation lemmas and the auxiliary theorems of a definition's
proofs. It fails unless each depends on at most `propext`, `Classical.choice` and `Quot.sound`,
and names every theorem that depends on another axiom.

A module does not import the private theorems of the modules it reads, nor the bodies of their
definitions that are not exposed, so the check refuses to run inside a module. It runs in a file
that is not one: `scripts/checks/Library.lean` checks TorchLean's libraries with it, and
`languages/rust/scripts/Axioms.lean` the Rust bridge and its tests.
-/

public meta section

namespace TorchLean.Axioms

open Lean Elab Command

/-- The axioms a theorem may depend on: `propext`, `Classical.choice` and `Quot.sound`. -/
def standard : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]

/-- Fail unless every theorem of the imported modules under `roots` (a module is under a root when
the root is a prefix of its name) depends on at most the axioms of `standard`; otherwise log how
many theorems of how many modules were checked. It fails inside a module, where the private
theorems of the imported modules are not imported. -/
def check (roots : List Name) : CommandElabM Unit := do
  let env ← getEnv
  if env.header.isModule then
    throwError "the axiom check reads private theorems, which a module does not import: run it \
      in a file that is not a module"
  let mut modules : Nat := 0
  let mut theorems : Nat := 0
  let mut offenders := #[]
  for module in env.header.moduleNames, data in env.header.moduleData do
    unless roots.any (·.isPrefixOf module) do continue
    let mut declared := 0
    for name in data.constNames do
      let some (.thmInfo _) := env.find? name | continue
      declared := declared + 1
      let axioms ← collectAxioms name
      unless axioms.all standard.contains do
        offenders := offenders.push m!"{name} ({module}): {axioms}"
    if declared > 0 then
      modules := modules + 1
      theorems := theorems + declared
  unless offenders.isEmpty do
    throwError m!"theorems with axioms other than propext, Classical.choice and Quot.sound:\n\
      {MessageData.joinSep offenders.toList "\n"}"
  logInfo m!"the {theorems} theorems of {modules} modules depend on at most propext, \
    Classical.choice and Quot.sound"

end TorchLean.Axioms
