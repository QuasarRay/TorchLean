/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanRust.Array
public import TorchLeanRust.Overflow
public import TorchLeanRust.Word
meta import TorchLeanRust.Derive
import all Aeneas.Std.Scalar.CheckedOps.Add
import all Aeneas.Std.Scalar.CheckedOps.Sub
import all Aeneas.Std.Scalar.CheckedOps.Mul
import all Aeneas.Std.Scalar.CheckedOps.Div
import all Aeneas.Std.Scalar.CheckedOps.Rem
import all Aeneas.Std.Scalar.SaturatingOps
import all Aeneas.Std.Scalar.OverflowingOps.Add
import all Aeneas.Std.Scalar.OverflowingOps.Sub
import all Aeneas.Std.Scalar.OverflowingOps.Mul

/-!
# Reading Aeneas's library

Aeneas models the part of Rust's standard library a translation calls in its own Lean library
(`Aeneas.Std`): its types, such as `core.result.Result` and the traits as structures of
functions, and its functions, many of them declared once for every integer type, as
`U8.checked_add` and `core.num.U16.wrapping_add`, from a definition over every width. This module
reads that library as `rust_reads_all` reads a translated crate (`TorchLean.Rust.readNamespace`),
from the readings of the other modules of the package: every struct and enum it can, then every
definition it can. A translation that calls a library function then reads as a call of its
`spec`. Import this module to read a crate.

A module sees the definition of another module's function only if that module exposes it or the
module imports it with `import all`. Aeneas does not expose its checked, saturating and
overflowing operations, so this module imports their modules that way. The command logs how many
definitions and types it read.
-/

@[expose] public section

open Lean Elab Command in
run_cmd do
  let report ← TorchLean.Rust.readNamespace `Aeneas.Std
  logInfo m!"{report.read.size} of {report.read.size + report.failed.size} definitions and \
    {report.types.size} of {report.types.size + report.typesFailed.size} types of `Aeneas.Std` read"
