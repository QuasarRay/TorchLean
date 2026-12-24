/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public meta import Lean.Elab.Command

/-!
# FloatLib's names of its binary formats

A float format has one name, FloatLib's own declaration: `FloatFormat.binary32` is `binary32`,
`FloatFormat.e4m3` is `e4m3`. `catalogFormats` lists FloatLib's catalog formats, each under the
name of its declaration, read off FloatLib's catalog module when this module is elaborated: every
declaration of type `FloatFormat` there, so no name is written a second time, and a format that
FloatLib adds to its catalog is here at once. `formatName? f` is FloatLib's name of `f` when `f`
is one of them, and `none` for any other format, which is written by its parameters. Settings of a
run name a port's binary format with it.

PyTorch's and JAX's names of the formats (`float32`, `float8_e4m3fn`) are data: Python, the
importers, file and wire strings (`IR.DType.describe` keeps `float32` on the wire).
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let catalog := `FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
  let some idx := env.getModuleIdx? catalog
    | throwError "FloatLib's catalog module {catalog} is not imported"
  let formats := (env.header.moduleData[idx.toNat]!.constNames.filter fun n =>
    !n.isInternal && match env.find? n with
      | some (.defnInfo d) => d.type == mkConst ``FloatFormat
      | _ => false).qsort (·.toString < ·.toString)
  let rows ← formats.mapM fun n => `(($(quote n.componentsRev.head!), $(mkIdent n)))
  elabCommand (← `(
    /-- FloatLib's catalog formats, each under the name of its declaration (`binary32` for
    `FloatFormat.binary32`), sorted by name. -/
    def $(mkIdent `catalogFormats) : List (Lean.Name × FloatFormat) := [$rows,*]))

/-- FloatLib's name of the binary format `f`, the name of its catalog declaration, or `none` for a
format that FloatLib's catalog does not declare. -/
def formatName? (f : FloatFormat) : Option Lean.Name :=
  (catalogFormats.find? fun (_, g) => g = f).map (·.1)

end TorchLean
