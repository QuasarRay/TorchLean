/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Tactic.Roundoff.Extension
public import TorchLean.Tensor.ComplexFn
public import TorchLean.Tensor.Layers.Loss
public import TorchLean.Tensor.Layers.PositionalEncoding
public import TorchLean.Tensor.Numeric.Quotient
public import TorchLean.Verify.Roundoff.Analysis.Rules.Native
public meta import FloatLib.Tactic.Roundoff.Extension

/-!
# Fields of native pairs for `roundoff`

FloatLib does not open a core operation of a native carrier that no proved law reads through its
import, and `Prod.fst` and `Prod.snd` are core operations. So a field of a pair that a definition
computes at `Float32` or `Float`, such as the sine and cosine of `PositionalEncoding.sinCos`, the
factors of `Loss.Cosine.normFactors`, the parts of `Tensor.pairAt` or the value of a checked
operation of `QuotientArithmetic`, needs a law: its import is the import of the field that the
definition builds, by definition, and it is finite exactly when that import is.

`native_field_rules f₁ f₂ …` states and registers those laws for each pair-valued definition `fᵢ`,
each of its fields whose type is the carrier and each of the two native carriers. It unfolds `fᵢ`
and the class fields it selects, at every argument, to the pair it builds, and names the laws
`fᵢ.toReal_ofFloat32_fst`, `fᵢ.isFinite_ofFloat32_fst` and so on. The instances of `fᵢ` are the
carrier's own, except its storage, which the analysis abstracts and the laws take as an implicit
argument.

A scalar that computes its tables in binary64 (`Algebraic.binary64Tables`), as Lean's `Float32`
and every configured binary format do, rounds each entry of the binary64 table once
(`PositionalEncoding.ofBinary64`): where the entry and its rounding are finite, the rounding is the
nearest-even rounding of the entry's value (`toReal_ofBinary64` and, for an import of `Float32`,
`toReal_ofFloat32_ofBinary64`). The rules `abs_toReal_ofBinary64_sub_le`,
`ofBinary64_rounding` and their native forms give `roundoff` that one rounding, absolute and mixed,
and the analysis continues into the binary64 table, a computation of FloatLib's configured binary64
that the other rules read.
-/

public meta section

namespace TorchLean.Roundoff

open Lean Meta Elab Term Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toReal isFinite ofFloat32 ofFloat)

/-- Field `i` of the pair that `value` computes, unfolding at most `fuel` definitions and selected
class fields, or none. A value whose head neither unfolds nor is a pair, such as a branch on a class
field of the carrier (`Algebraic.binary64Tables`), is reduced once with the carrier's instances
unfolded. -/
partial def pairField? (value : Expr) (i : Nat) (fuel : Nat := 16) : MetaM (Option Expr) := do
  let value ← whnfCore value
  if value.isAppOfArity ``Prod.mk 4 then return value.getArg! (2 + i)
  let .const name _ := value.getAppFn | return none
  if fuel == 0 then return none
  let next? ← if (← getProjectionFnInfo? name).any (·.fromClass) then unfoldProjInst? value
    else unfoldDefinition? value
  let some next := next? | do
    let reduced ← whnfD value
    return if reduced.isAppOfArity ``Prod.mk 4 then some (reduced.getArg! (2 + i)) else none
  pairField? next i (fuel - 1)

/-- Bind the arguments `arguments` of a definition that neither the carrier nor an instance
assigned as local variables, with the binder names `names` and kinds `kinds` (an instance becomes
implicit), and run `k` on them. -/
partial def withFreeArguments {β : Type} (arguments : List Expr) (names : List Name)
    (kinds : List BinderInfo) (k : Array Expr → MetaM β) (bound : Array Expr := #[]) :
    MetaM β := do
  match arguments, names, kinds with
  | argument :: arguments, name :: names, kind :: kinds =>
    if ← argument.mvarId!.isAssigned then
      return ← withFreeArguments arguments names kinds k bound
    let argumentType ← instantiateMVars (← argument.mvarId!.getType)
    let kind := if kind.isInstImplicit then .implicit else kind
    withLocalDecl name kind argumentType fun fresh => do
      argument.mvarId!.assign fresh
      withFreeArguments arguments names kinds k (bound.push fresh)
  | _, _, _ => k bound

/-- The binder names of the leading `∀`s of a type. -/
def binderNames : Expr → List Name
  | .forallE name _ body _ => name :: binderNames body
  | _ => []

/-- Add the laws of field `i` of `producer` at the native carrier `carrier`, whose imports are
observed by `observe` and tested finite by `finite`, named after `tag`, if that field is a value of
the carrier. -/
def addFieldRules (producer : Name) (carrier observe finite : Expr) (tag : String) (i : Nat) :
    MetaM (Option (Name × Name)) := do
  let info ← getConstInfo producer
  let (arguments, kinds, result) ← forallMetaTelescope info.type
  let some (first, second) := (← whnfR result).app2? ``Prod | return none
  unless ← isDefEq (if i == 0 then first else second) carrier do return none
  for argument in arguments, kind in kinds do
    let argumentType ← instantiateMVars (← inferType argument)
    if kind.isInstImplicit && !argumentType.isAppOf ``TorchLean.Storage then
      if let .some found ← trySynthInstance argumentType then
        argument.mvarId!.assign found
  withFreeArguments arguments.toList (binderNames info.type) kinds.toList fun locals => do
    let value := Lean.mkConst producer (info.levelParams.map mkLevelParam)
    let application ← instantiateMVars (mkAppN value arguments)
    let some field ← pairField? application i |
      throwError "native_field_rules: `{producer}` does not compute a pair"
    let projection ← mkAppM (if i == 0 then ``Prod.fst else ``Prod.snd) #[application]
    let suffix := if i == 0 then "fst" else "snd"
    let valueName := producer ++ Name.mkSimple s!"toReal_{tag}_{suffix}"
    let lhs := (mkApp observe projection).headBeta
    let statement ← mkForallFVars locals (← mkEq lhs (mkApp observe field).headBeta)
    let proof ← mkLambdaFVars locals (← mkEqRefl lhs)
    addDecl <| .thmDecl ⟨⟨valueName, info.levelParams, statement⟩, proof, [valueName]⟩
    addDocStringCore valueName s!"The import of field {i} of a native `{producer}` is the import \
      of the field its definition builds."
    let finiteName := producer ++ Name.mkSimple s!"isFinite_{tag}_{suffix}"
    let (statement, proof) ← withLocalDeclD `hresult (mkApp finite field).headBeta fun hresult =>
      return (← mkForallFVars (locals.push hresult) (mkApp finite projection).headBeta,
        ← mkLambdaFVars (locals.push hresult) hresult)
    addDecl <| .thmDecl ⟨⟨finiteName, info.levelParams, statement⟩, proof, [finiteName]⟩
    addDocStringCore finiteName s!"The import of field {i} of a native `{producer}` is finite \
      when the import of the field its definition builds is."
    return some (valueName, finiteName)

/-- `native_field_rules f₁ f₂ …` registers, for each pair-valued definition `fᵢ`, the laws that
read each field of `fᵢ` at `Float32` and at `Float` through its import as the field that `fᵢ`
builds (`TorchLean/Verify/Roundoff/Analysis/Rules/Fields.lean`). -/
syntax (name := nativeFieldRules) "native_field_rules" (ppSpace ident)+ : command

@[command_elab nativeFieldRules, inherit_doc nativeFieldRules]
def elabNativeFieldRules : CommandElab := fun stx => do
  for id in stx[1].getArgs do
    let producer ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
    let names ← liftTermElabM do
      let carriers := #[(← `(Float32), ← `(fun x : Float32 => toReal (ofFloat32 x : Binary32)),
          ← `(fun x : Float32 => isFinite (ofFloat32 x : Binary32) = true), "ofFloat32"),
        (← `(Float), ← `(fun x : Float => toReal (ofFloat x : Binary64)),
          ← `(fun x : Float => isFinite (ofFloat x : Binary64) = true), "ofFloat")]
      let mut names := #[]
      for (carrier, observe, finite, tag) in carriers do
        let carrier ← elabTermAndSynthesize carrier none
        let observe ← instantiateMVars (← elabTermAndSynthesize observe none)
        let finite ← instantiateMVars (← elabTermAndSynthesize finite none)
        for i in [0, 1] do
          if let some (valueName, finiteName) ←
              addFieldRules producer carrier observe finite tag i then
            names := names.push valueName |>.push finiteName
      return names
    if names.isEmpty then
      throwErrorAt id "native_field_rules: no field of `{producer}` is a native value"
    for name in names do
      elabCommand (← `(attribute [roundoff_rule] $(mkIdent name)))

end TorchLean.Roundoff

end

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toReal isFinite ofFloat32 ofRat)

/-- A finite binary64 value reads as the rational `toRat?` gives, with the same real value. -/
private theorem toRat?_of_isFinite_binary64 {x : Binary64} (hx : isFinite x = true) :
    ∃ q : ℚ, ExecFloat.Binary.toRat? x = some q ∧ toReal x = q := by
  have hsome : (ExecFloat.Binary.toRat? x).isSome = true := by
    rw [ExecFloat.Binary.toRat?, Model.Algebraic.toRat?_isSome_eq_isFinite]
    exact hx
  obtain ⟨q, hq⟩ := Option.isSome_iff_exists.1 hsome
  exact ⟨q, hq, Model.Algebraic.toReal_of_toRat?_eq_some hq⟩

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A finite binary64 table entry rounded into a configured format, where the rounding is finite,
is the nearest-even rounding of the entry. -/
theorem toReal_ofBinary64 (x : Binary64) (hx : isFinite x = true)
    (hresult : isFinite (PositionalEncoding.ofBinary64 x : Value) = true)
    (hformat : format.isIEEE = true) :
    toReal (PositionalEncoding.ofBinary64 x : Value) = Model.roundAt format (toReal x) := by
  obtain ⟨q, hq, hval⟩ := toRat?_of_isFinite_binary64 hx
  have hcast : (PositionalEncoding.ofBinary64 x : Value) = (ofRat q : Value) := by
    simp only [PositionalEncoding.ofBinary64, hq]
    rfl
  rw [hcast] at hresult ⊢
  rw [ExecFloat.Binary.toReal_ofRat_eq_roundAt q hresult hformat, hval]

/-- A finite binary64 table entry rounded into a configured format is within half an ulp of the
entry. -/
@[roundoff_rule] theorem abs_toReal_ofBinary64_sub_le (x : Binary64)
    (hx : isFinite x = true) (hresult : isFinite (PositionalEncoding.ofBinary64 x : Value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (PositionalEncoding.ofBinary64 x : Value) - toReal x| ≤
      Model.halfUlpAt format (toReal x) := by
  rw [toReal_ofBinary64 x hx hresult hformat]
  exact Model.abs_roundAt_sub_le format (toReal x)

/-- A finite binary64 table entry rounded into a configured format has the mixed error of one
rounding. -/
@[roundoff_rule] theorem ofBinary64_rounding (x : Binary64)
    (hx : isFinite x = true) (hresult : isFinite (PositionalEncoding.ofBinary64 x : Value) = true)
    (hformat : format.isIEEE = true) :
    FloatLib.Numerics.MixedError (toReal (PositionalEncoding.ofBinary64 x : Value)) (toReal x)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt (toReal_ofBinary64 x hx hresult hformat)

end Configured

/-- The import of a finite binary64 table entry rounded into `Float32`, where the import is finite,
is the nearest-even binary32 rounding of the entry. -/
theorem toReal_ofFloat32_ofBinary64 (x : Binary64) (hx : isFinite x = true)
    (hresult : isFinite (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32) = true) :
    toReal (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32) =
      Model.roundAt .binary32 (toReal x) := by
  obtain ⟨q, hq, hval⟩ := toRat?_of_isFinite_binary64 hx
  have hcast : (PositionalEncoding.ofBinary64 x : Float32) = (q : Float32) := by
    simp only [PositionalEncoding.ofBinary64, hq]
  rw [hcast] at hresult ⊢
  have hfinite : isFinite (ofRat q : Binary32) = true :=
    (ofFloat32_hostOfRat q).1.symm.trans hresult
  rw [toReal_ofFloat32_ratCast q, ExecFloat.Binary.toReal_ofRat_eq_roundAt q hfinite, hval]
  rfl

/-- The import of a finite binary64 table entry rounded into `Float32` is within half a binary32
ulp of the entry. -/
@[roundoff_rule] theorem abs_toReal_ofFloat32_ofBinary64_sub_le (x : Binary64)
    (hx : isFinite x = true)
    (hresult : isFinite (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32) = true) :
    |toReal (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32) - toReal x| ≤
      Model.halfUlpAt .binary32 (toReal x) := by
  rw [toReal_ofFloat32_ofBinary64 x hx hresult]
  exact Model.abs_roundAt_sub_le .binary32 (toReal x)

/-- The import of a finite binary64 table entry rounded into `Float32` has the mixed error of one
binary32 rounding. -/
@[roundoff_rule] theorem ofFloat32_ofBinary64_rounding (x : Binary64)
    (hx : isFinite x = true)
    (hresult : isFinite (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32) = true) :
    FloatLib.Numerics.MixedError
      (toReal (ofFloat32 (PositionalEncoding.ofBinary64 x : Float32) : Binary32)) (toReal x)
      (Model.unitRoundoffAt .binary32) (Model.underflowErrorAt .binary32) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt (toReal_ofFloat32_ofBinary64 x hx hresult)

end TorchLean.Roundoff

namespace TorchLean

native_field_rules PositionalEncoding.sinCos Loss.Cosine.normFactors Tensor.pairAt
  Numeric.NativeFormat.addWithFlags Numeric.NativeFormat.subWithFlags
  Numeric.NativeFormat.mulWithFlags Numeric.NativeFormat.divWithFlags
  Numeric.QuotientArithmetic.addWithFlags Numeric.QuotientArithmetic.subWithFlags
  Numeric.QuotientArithmetic.mulWithFlags Numeric.QuotientArithmetic.divWithFlags

end TorchLean
