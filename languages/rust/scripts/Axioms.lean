/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

import TorchLean.Verify.Axioms
import TorchLeanRust.Library
import TorchLeanRustTest.Reads

/-!
# The axiom check of the Rust bridge

Every theorem of `TorchLeanRust` and `TorchLeanRustTest`, the readings that `rust_reads` adds
included, those of Aeneas's library that `TorchLeanRust.Library` adds and those of the structs and
enums it reads, depends on at most `propext`, `Classical.choice` and `Quot.sound`. It is TorchLean's
axiom check (`TorchLean.Axioms.check`), which reads private theorems and so runs in a file that is
not a module. After building the package, from the TorchLean checkout:

```bash
TORCHLEAN_PACKAGE_ROOT="$PWD/languages/rust" \
  scripts/lake.sh env lean "$PWD/languages/rust/scripts/Axioms.lean"
```
-/

run_cmd TorchLean.Axioms.check [`TorchLeanRust, `TorchLeanRustTest]
