/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.Roundoff.Analysis
public import TorchLean.Verify.Roundoff.Analysis.Rules.Broadcast -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Convolution -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Elementwise -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Fields -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.InverseTrigonometric -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Literal -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Native -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.OnlineSoftmax -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Power -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Products -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Softmax -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Tensor -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.SoftmaxReplay
public import TorchLean.Verify.Roundoff.Analysis.Routes
public import TorchLean.Verify.Roundoff.Analysis.Rules.Composite -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Movement -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Ordering -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.ReduceOrder -- shake: keep
public import TorchLean.Verify.Roundoff.Analysis.Rules.Reduction -- shake: keep
public meta import Lean.Elab.DeclarationRange
public meta import TorchLean.Tensor.Tactic.Init
public import TorchLean.Tensor.Tactic.Init

/-!
# Statements of the roundoff coverage analysis

The parts of `#roundoff_coverage` (`TorchLean.Verify.Roundoff.Analysis.Coverage`) that its
analyses build on: the update lemmas and the discrete readings of comparisons that its theorems
apply, the record of an analyzed route (`CoverageEntry`) and the environment extension that keeps
the records (`coverageExtension`), the contracts of the host's functions and of function parameters
(`hostContracts`, `variableContracts`), and the statements generated for each route with the
propagation theorems they apply.
-/

public section

namespace TorchLean.Roundoff

/-- A bound at `t` on `f` against `r` gives the bound at every point on `f` against `f` updated to
`r` at `t`, within the budget `e` at `t` and `0` elsewhere. -/
theorem abs_sub_update_le {C : Sort*} [DecidableEq C] (f : C → ℝ) (t : C) {r e : ℝ}
    (h : |f t - r| ≤ e) (c : C) :
    |f c - Function.update f t r c| ≤ Function.update (fun _ => (0 : ℝ)) t e c := by
  rcases eq_or_ne c t with rfl | hc
  · simpa using h
  · simp [Function.update_of_ne hc]

/-- A mixed error at `t` of `f` against `r` gives the mixed error at every point of `f` against `f`
updated to `r` at `t`, within the budgets `ρ` and `α` at `t` and `0` elsewhere. -/
theorem mixedError_update {C : Sort*} [DecidableEq C] (f : C → ℝ) (t : C) {r ρ α : ℝ}
    (h : FloatLib.Numerics.MixedError (f t) r ρ α) (c : C) :
    FloatLib.Numerics.MixedError (f c) (Function.update f t r c)
      (Function.update (fun _ => (0 : ℝ)) t ρ c) (Function.update (fun _ => (0 : ℝ)) t α c) := by
  rcases eq_or_ne c t with rfl | hc
  · simpa using h
  · simp [Function.update_of_ne hc]

/-! ### Discrete readings

A discrete route reads its comparisons through these: at finite configured and native `Float32`
values, and at every rounded real, a comparison or a classification is the one of the real
values. -/

namespace Discrete

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Floats.Formats.Flocq

/-- A selection of two indices by `move` is its definition, applied or not, so that the reading of
a fold of `ReduceOrder.pick move value` compares the entries of `value`, which the finiteness
hypotheses read, and not the arguments of `move`. -/
theorem pick_eq {γ : Type*} {n : Nat} (move : γ → γ → Bool) (value : Fin n → γ) :
    Tensor.ReduceOrder.pick move value = fun a b =>
      if a ≤ b then (if move (value a) (value b) then b else a)
      else if move (value b) (value a) then a else b :=
  rfl

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- Between finite configured values, `<` is the order of their real values. -/
theorem decide_lt {a b : Value} [Decidable (a < b)] (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    decide (a < b) = decide (ExecFloat.Binary.toReal a < ExecFloat.Binary.toReal b) :=
  decide_eq_decide.mpr (ExecFloat.Binary.lt_iff_toReal_lt ha hb)

/-- Between finite configured values, `≤` is the order of their real values. -/
theorem decide_le {a b : Value} [Decidable (a ≤ b)] (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    decide (a ≤ b) = decide (ExecFloat.Binary.toReal a ≤ ExecFloat.Binary.toReal b) :=
  decide_eq_decide.mpr (ExecFloat.Binary.le_iff_toReal_le ha hb)

/-- Between finite configured values, `==` is the equality of their real values. -/
theorem beq {a b : Value} (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    (a == b) = decide (ExecFloat.Binary.toReal a = ExecFloat.Binary.toReal b) :=
  ExecFloat.Binary.beq_eq_decide_toReal_eq ha hb

/-- A finite configured value is not a NaN (`Roundoff.isNaN_eq_false_of_isFinite`). -/
theorem isNaN {a : Value} (ha : ExecFloat.Binary.isFinite a = true) : Algebraic.isNaN a = false :=
  isNaN_eq_false_of_isFinite ha

/-- A finite configured value is not an infinity (`Roundoff.isInf_eq_false_of_isFinite`). -/
theorem isInf {a : Value} (ha : ExecFloat.Binary.isFinite a = true) : Algebraic.isInf a = false :=
  isInf_eq_false_of_isFinite ha

end Configured

section Native

open ExecFloat.Binary (ofFloat32)

/-- Between finite native `Float32` values, `<` is the order of the real values of their binary32
imports (`lt_iff_toReal_ofFloat32_lt`). -/
theorem decide_lt_native {a b : Float32} [Decidable (a < b)] (ha : a.isFinite = true)
    (hb : b.isFinite = true) :
    decide (a < b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) <
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) :=
  decide_eq_decide.mpr (lt_iff_toReal_ofFloat32_lt ha hb)

/-- Between finite native `Float32` values, `≤` is the order of the real values of their binary32
imports (`le_iff_toReal_ofFloat32_le`). -/
theorem decide_le_native {a b : Float32} [Decidable (a ≤ b)] (ha : a.isFinite = true)
    (hb : b.isFinite = true) :
    decide (a ≤ b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) ≤
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) :=
  decide_eq_decide.mpr (le_iff_toReal_ofFloat32_le ha hb)

/-- Between finite native `Float32` values, `==` is the equality of the real values of their
binary32 imports: core's comparison of the unpacked models is the one of the real values
(`compare_toModel_eq`). -/
theorem beq_native {a b : Float32} (ha : a.isFinite = true) (hb : b.isFinite = true) :
    (a == b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) =
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at ha hb
  unfold ExecFloat.Binary.isFinite at ha hb
  unfold ExecFloat.Binary.toReal
  change (a.toModel.unpack.compare b.toModel.unpack == some .eq) = _
  rw [unpack_eq_toModel_ofFloat32, unpack_eq_toModel_ofFloat32,
    compare_toModel_eq (by decide) ha hb, Bool.eq_iff_iff, beq_iff_eq, Option.some.injEq,
    compare_eq_iff_eq, decide_eq_true_iff]

/-- A finite native `Float32` value is not a NaN. -/
theorem isNaN_native {a : Float32} (ha : a.isFinite = true) : Algebraic.isNaN a = false := by
  change a.toModel.unpack.isNaN = false
  change a.toModel.unpack.isFinite = true at ha
  revert ha
  cases a.toModel.unpack <;> simp [Float.Model.UnpackedFloat.isFinite,
    Float.Model.UnpackedFloat.isNaN]

/-- A finite native `Float32` value is not an infinity. -/
theorem isInf_native {a : Float32} (ha : a.isFinite = true) : Algebraic.isInf a = false := by
  change a.toModel.unpack.isInf = false
  change a.toModel.unpack.isFinite = true at ha
  revert ha
  cases a.toModel.unpack <;> simp [Float.Model.UnpackedFloat.isFinite,
    Float.Model.UnpackedFloat.isInf]

end Native

variable {β : FloatLib.Numerics.Radix} {fexp : ℤ → ℤ} {rnd : ℝ → ℤ}

/-- A rounded real is less than another when its value is. -/
theorem decide_lt_val {a b : NF β fexp rnd} [Decidable (a < b)] :
    decide (a < b) = decide (a.val < b.val) :=
  decide_eq_decide.mpr Iff.rfl

/-- A rounded real is at most another when its value is. -/
theorem decide_le_val {a b : NF β fexp rnd} [Decidable (a ≤ b)] :
    decide (a ≤ b) = decide (a.val ≤ b.val) :=
  decide_eq_decide.mpr Iff.rfl

/-- Two rounded reals are equal when their values are. -/
theorem beq_val (a b : NF β fexp rnd) : (a == b) = decide (a.val = b.val) := by
  rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_iff]
  exact ⟨congrArg NF.val, fun h => by cases a; cases b; cases h; rfl⟩

variable [ValidExp fexp]

/-- A rounded real is not a NaN. -/
theorem isNaN_val (a : NF β fexp rnd) : Algebraic.isNaN a = false := by
  simp [Algebraic.isNaN]

/-- A rounded real is not an infinity: `a - a` is the rounded `0`. -/
theorem isInf_val (a : NF β fexp rnd) : Algebraic.isInf a = false := by
  have h : a - a = 0 := congrArg (NF.ofReal (β := β) (fexp := fexp) (rnd := rnd)) (sub_self a.val)
  simp [Algebraic.isInf, h]

end Discrete

end TorchLean.Roundoff

end

public meta section

namespace TorchLean.Roundoff

open Lean Meta Elab Term Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff
  (caughtDepths conjuncts decodedValue? isFiniteness mentions normalizeRule primitiveRoundings
    primitiveEnclosures roundoffRules Session)

/-- The outcome of analyzing one route. -/
inductive CoverageStatus where
  /-- A theorem without premises whose reference and budget decode inputs only. -/
  | proved
  /-- A theorem with premises or caveats, each recorded. -/
  | conditional
  /-- The analysis found an operation without a numerical rule. -/
  | unsupported
  /-- The analysis stopped for another reason. -/
  | failed
  deriving Inhabited, BEq

/-- The record of one analyzed route. -/
structure CoverageEntry where
  /-- The family the operator is registered in. -/
  family : Name
  /-- The registered declaration. -/
  operator : Name
  /-- The route, or `none` for the outcome of a declaration that has no route analyzed. -/
  route : Option RouteName := none
  /-- The scalar the route was analyzed for. -/
  scalar : String
  /-- `absolute` or `mixed`. -/
  mode : String
  /-- The outcome of the analysis. -/
  status : CoverageStatus
  /-- The generated theorem, or `.anonymous`. -/
  evidence : Name := .anonymous
  /-- The real reference of the generated bound, pretty-printed. -/
  reference : String := ""
  /-- The number of distinct subterms of the generated budgets, or `0` when each is the numeral
  `0`. -/
  budgetSize : Nat := 0
  /-- The number of premises of each class. -/
  premiseCounts : Array (String × Nat) := #[]
  /-- Why the theorem is weaker than an a priori bound. -/
  caveats : Array String := #[]
  /-- The primitive theorems the proof uses: correctly rounded functions and enclosures. -/
  primitives : Array Name := #[]
  /-- Whether the proof uses the hypothesis that the format is IEEE, which the theorem then
  keeps. -/
  usesIEEE : Bool := false
  /-- The functions the declaration takes whose contracts the theorem assumes. -/
  functions : Array String := #[]
  /-- The analysis' message for an unsupported or failed route. -/
  reason : String := ""
  /-- The operator specification and route whose outcome this route shares. -/
  link? : Option (Name × RouteName) := none
  /-- The generated theorems of other routes that the proof applies as rules. -/
  propagations : Array Name := #[]
  deriving Inhabited

/-- The text of the route of `entry` (`RouteName.render`), empty when it has none. -/
def CoverageEntry.routeText (entry : CoverageEntry) : String :=
  (entry.route.map (·.render)).getD ""

/-- The routes analyzed by `#roundoff_coverage`, in the order they were analyzed. -/
initialize coverageExtension :
    SimplePersistentEnvExtension CoverageEntry (Array CoverageEntry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-! ## Function contracts -/

/-- A value a function variable takes or returns. -/
inductive ValueKind where
  /-- The scalar. -/
  | scalar
  /-- A tensor of `shape` over the scalar. -/
  | tensor (shape : Expr)
  /-- A function from `index`, a type without the scalar, to the scalar, such as `Fin n → α`. -/
  | vector (index : Expr)
  /-- A pair of such values. -/
  | pair (first second : ValueKind)
  /-- A value of a type without the scalar, such as an exponent, the name of a function or the
  orders of a derivative: a contract passes it to the model as it is. -/
  | data
  deriving Inhabited

/-- `kind` with `f` applied to its shapes and index types. -/
def ValueKind.map (f : Expr → Expr) : ValueKind → ValueKind
  | .tensor shape => .tensor (f shape)
  | .vector index => .vector (f index)
  | .pair first second => .pair (first.map f) (second.map f)
  | kind => kind

/-- The kind of the values of `type` over `scalar`, if it has one. -/
partial def valueKind? (scalar type : Expr) : MetaM (Option ValueKind) := do
  if ← withReducible (isDefEq type scalar) then return some .scalar
  let type ← whnfR type
  if type.isAppOfArity ``Tensor 3 then
    if ← withReducible (isDefEq type.getAppArgs[0]! scalar) then
      return some (.tensor type.getAppArgs[1]!)
  if type.isAppOfArity ``Prod 2 then
    let some first ← valueKind? scalar type.appFn!.appArg! | return none
    let some second ← valueKind? scalar type.appArg! | return none
    if first matches .data && second matches .data then return some .data
    return some (.pair first second)
  let holdsScalar (term : Expr) := (term.find? (· == scalar)).isSome
  if let .forallE _ index codomain _ := type then
    if !codomain.hasLooseBVars && !holdsScalar index then
      if ← withReducible (isDefEq codomain scalar) then return some (.vector index)
  return if holdsScalar type then none else some .data

/-- A function that a route may apply and that the declaration takes as a parameter: a variable or
a field of a structure variable, from scalars, tensors and vectors over the scalar, pairs of them
and data to one scalar, tensor or vector, selected by pair projections from its result. -/
structure FunctionComponent where
  /-- The variable, or the field of a structure variable. -/
  function : Expr
  /-- The type and kind of each of its arguments, over the arguments before it as loose bound
  variables: a type may depend on earlier data, as `Fin n → α` on `n`. -/
  parameters : Array (Expr × ValueKind)
  /-- The pair projections selecting the value from its result, the first applied first. -/
  projections : Array Nat
  /-- The kind of the selected value, a scalar, a tensor or a vector, over all the arguments. -/
  resultKind : ValueKind
  /-- The function as the record names it, such as `f`, `g.forward` or `backward.1`. -/
  label : String
  /-- The prefix of the names of its contract's variables. -/
  stem : String

/-- The scalars, tensors and vectors in a result of kind `kind`, with the pair projections that
select them and the suffixes of their labels and stems. -/
private def selections : ValueKind → Array (Array Nat × String × String × ValueKind)
  | .pair first second =>
    (selections first).map (fun (path, label, stem, kind) =>
        (#[0] ++ path, ".1" ++ label, "Fst" ++ stem, kind)) ++
      (selections second).map fun (path, label, stem, kind) =>
        (#[1] ++ path, ".2" ++ label, "Snd" ++ stem, kind)
  | .data => #[]
  | kind => #[(#[], "", "", kind)]

/-- The components of `function` when it maps values of kinds over `scalar`, one of them at least
holding the scalar, to such a value. The type of an argument and of the result may depend on
earlier data only. -/
def functionComponents (scalar function : Expr) (label stem : String) :
    MetaM (Array FunctionComponent) := do
  forallTelescope (← inferType function) fun arguments result => do
    let mut data : Array FVarId := #[]
    let mut parameters := #[]
    for h : index in [:arguments.size] do
      let argument := arguments[index]
      let type ← inferType argument
      let known := data
      if type.hasAnyFVar fun id => arguments.any (·.fvarId! == id) && !known.contains id then
        return #[]
      let some kind ← valueKind? scalar type | return #[]
      if kind matches .data then data := data.push argument.fvarId!
      parameters := parameters.push
        (type.abstractRange index arguments, kind.map (·.abstractRange index arguments))
    if parameters.all (·.2 matches .data) then return #[]
    let known := data
    if result.hasAnyFVar fun id => arguments.any (·.fvarId! == id) && !known.contains id then
      return #[]
    let some kind ← valueKind? scalar result | return #[]
    let kind := kind.map (·.abstract arguments)
    return (selections kind).map fun (projections, labelSuffix, stemSuffix, result) =>
      { function, parameters, projections, resultKind := result, label := label ++ labelSuffix
        stem := stem ++ stemSuffix }

/-- The function components of a variable of the declaration: the variable itself, or the fields
of a structure variable that is not a tensor. A class is taken only when `capability` is set: an
instance of a class of scalar functions, such as `InverseTrig`, that the scalar does not provide is
a variable of the route, and its fields are functions it applies. -/
def variableComponents (scalar parameter : Expr) (capability : Bool := false) :
    MetaM (Array FunctionComponent) := do
  let name := (← parameter.fvarId!.getUserName).eraseMacroScopes.toString
  let direct ← functionComponents scalar parameter name name
  unless direct.isEmpty do return direct
  let type ← whnfR (← inferType parameter)
  if (← valueKind? scalar type).isSome then return #[]
  let some owner := type.getAppFn.constName? | return #[]
  let environment ← getEnv
  unless isStructure environment owner && (capability || !isClass environment owner) do
    return #[]
  (getStructureFields environment owner).mapIdx (·, ·) |>.flatMapM fun (index, field) =>
    functionComponents scalar (.proj owner index parameter) s!"{name}.{field}"
      (name ++ field.toString.capitalize)

/-- Run `k` on new variables `x`, `y`, `z`, `w`, `x5`, … for the arguments of `component`, with
their kinds. -/
private def withParameters {α : Type} (component : FunctionComponent)
    (k : Array Expr → Array ValueKind → TermElabM α) : TermElabM α :=
  go component.parameters.toList #[] #[]
where
  go : List (Expr × ValueKind) → Array Expr → Array ValueKind → TermElabM α
    | [], arguments, kinds => k arguments kinds
    | (type, kind) :: rest, arguments, kinds =>
      let index := arguments.size
      withLocalDeclD (#[`x, `y, `z, `w][index]?.getD (.mkSimple s!"x{index + 1}"))
          (type.instantiateRev arguments) fun argument =>
        go rest (arguments.push argument) (kinds.push (kind.map (·.instantiateRev arguments)))

/-- The finiteness premise and the real value of a scalar of `backend`: the binary value
`CoverageScalar.encode` gives, or a rounded real, which is finite and has no such premise. -/
private def decodeScalar (backend : CoverageScalar) (value : Expr) :
    TermElabM (Option Expr × Expr) := do
  if backend matches .rounded then return (none, ← backend.decode value)
  let binary ← backend.encode value
  return (some (← Roundoff.Tuple.finiteness binary), ← mkAppM ``ExecFloat.Binary.toReal #[binary])

/-- The finiteness premises and the real value of an argument of kind `kind`: for a tensor or a
vector, the finiteness of each coordinate and the function decoding its coordinates, for a pair
those of its parts, and data as it is. -/
private partial def decodeArgument (backend : CoverageScalar) (kind : ValueKind)
    (argument : Expr) : TermElabM (Array Expr × Expr) := do
  let pointwise (index : Expr) (read : Expr → TermElabM Expr) :
      TermElabM (Array Expr × Expr) :=
    withLocalDeclD `j index fun coordinate => do
      let (finite?, value) ← decodeScalar backend (← read coordinate)
      return (← finite?.toArray.mapM (mkForallFVars #[coordinate] ·),
        ← mkLambdaFVars #[coordinate] value)
  match kind with
  | .scalar => do
    let (finite?, value) ← decodeScalar backend argument
    return (finite?.toArray, value)
  | .tensor shape =>
    pointwise (← mkAppM ``Shape.Coord #[shape]) fun coordinate =>
      mkAppM ``Tensor.get #[argument, coordinate]
  | .vector index => pointwise index fun coordinate => pure (mkApp argument coordinate)
  | .pair first second => do
    let (firstPremises, firstValue) ← decodeArgument backend first
      (← mkAppM ``Prod.fst #[argument])
    let (secondPremises, secondValue) ← decodeArgument backend second
      (← mkAppM ``Prod.snd #[argument])
    return (firstPremises ++ secondPremises, ← mkAppM ``Prod.mk #[firstValue, secondValue])
  | .data => return (#[], argument)

/-- The type of the real value of an argument of kind `kind` and type `type`. -/
private partial def realType (kind : ValueKind) (type : Expr) : TermElabM Expr := do
  let real := Lean.mkConst ``Real
  match kind with
  | .scalar => pure real
  | .tensor shape => mkArrow (← mkAppM ``Shape.Coord #[shape]) real
  | .vector index => mkArrow index real
  | .pair first second =>
    let type ← whnfR type
    mkAppM ``Prod #[← realType first type.appFn!.appArg!, ← realType second type.appArg!]
  | .data => pure type

/-- The contract of `component` for its real `model`, its `domain` and its budgets: at finite
arguments whose real values are in the domain, the selected value, at each coordinate of a tensor
or a vector, is finite with mixed error `(u, η)` against the model, or in absolute analysis
differs from it by at most `ε`. A scalar is read as `decodeScalar` reads it, data as it is. -/
private def contractStatement (mixed : Bool) (backend : CoverageScalar)
    (component : FunctionComponent) (model domain : Expr) (budgets : Array Expr) :
    TermElabM Expr := do
  withParameters component fun arguments kinds => do
    let mut premises := #[]
    let mut decoded := #[]
    for argument in arguments, kind in kinds do
      let (finite, value) ← decodeArgument backend kind argument
      premises := premises ++ finite
      decoded := decoded.push value
    let mut result := mkAppN component.function arguments
    for projection in component.projections do
      result ← mkAppM (if projection == 0 then ``Prod.fst else ``Prod.snd) #[result]
    let bound (value reference : Expr) : TermElabM Expr := do
      let (finite?, observed) ← decodeScalar backend value
      if mixed then
        let error ← mkAppM ``FloatLib.Numerics.MixedError
          #[observed, reference, budgets[0]!, budgets[1]!]
        match finite? with
        | some finite => mkAppM ``And #[finite, error]
        | none => pure error
      else
        mkAppM ``LE.le #[← mkAppM ``abs #[← mkAppM ``HSub.hSub #[observed, reference]],
          budgets[0]!]
    let pointwise (index : Expr) (read : Expr → TermElabM Expr) : TermElabM Expr :=
      withLocalDeclD `i index fun coordinate => do
        let value ← read coordinate
        let point := decoded.push coordinate
        mkForallFVars #[coordinate] (← mkArrow (mkAppN domain point).headBeta
          (← bound value (mkAppN model point).headBeta))
    let conclusion ← match component.resultKind.map (·.instantiateRev arguments) with
      | .tensor shape => do
        pointwise (← mkAppM ``Shape.Coord #[shape]) fun coordinate =>
          mkAppM ``Tensor.get #[result, coordinate]
      | .vector index => pointwise index fun coordinate => pure (mkApp result coordinate)
      | _ => do
        mkArrow (mkAppN domain decoded).headBeta (← bound result (mkAppN model decoded).headBeta)
    mkForallFVars arguments (← premises.foldrM (fun premise body => mkArrow premise body)
      conclusion)

/-- Run `k` on the variables of the contract of `component`, its hypothesis last. They are a real
model, unless `model?` fixes it, and a domain over the real values of the arguments, data as they
are, and the coordinate of a tensor or vector result, the mixed budgets `(u, η)` or in absolute
analysis the bound `ε`, and the contract. A scalar is read as `decodeScalar` reads it. -/
def withContract {α : Type} (mixed : Bool) (backend : CoverageScalar)
    (component : FunctionComponent) (model? : Option Expr) (k : Array Expr → TermElabM α) :
    TermElabM α := do
  let real := Lean.mkConst ``Real
  -- The types of the arguments' real values, over the arguments before them as `parameters`.
  let decoded ← withParameters component fun arguments kinds =>
    (Array.range arguments.size).mapM fun index => do
      let type ← realType kinds[index]! (← inferType arguments[index]!)
      return type.abstractRange index arguments
  let over (codomain : Expr) : TermElabM Expr := withParameters component fun arguments kinds => do
    let codomain ← match component.resultKind.map (·.instantiateRev arguments) with
      | .tensor shape => do mkArrow (← mkAppM ``Shape.Coord #[shape]) codomain
      | .vector index => mkArrow index codomain
      | _ => pure codomain
    -- Data that a later type depends on is bound by name, as the function binds it.
    (Array.range arguments.size).foldrM (init := codomain) fun index codomain => do
      let argument := arguments[index]!
      if kinds[index]! matches .data && codomain.containsFVar argument.fvarId! then
        mkForallFVars #[argument] codomain
      else mkArrow (decoded[index]!.instantiateRev (arguments.extract 0 index)) codomain
  let name (suffix : String) : Name := .mkSimple (component.stem ++ suffix)
  let withBudgets (body : Array Expr → TermElabM α) : TermElabM α :=
    if mixed then
      withLocalDeclD (name "Relative") real fun relative =>
        withLocalDeclD (name "Absolute") real fun absolute => body #[relative, absolute]
    else withLocalDeclD (name "Error") real fun error => body #[error]
  let withModel (body : Array Expr → Expr → TermElabM α) : TermElabM α := do
    match model? with
    | some model => body #[] model
    | none => withLocalDeclD (name "Model") (← over real) fun model => body #[model] model
  withModel fun modelBinders model => do
  withLocalDeclD (name "Domain") (← over (mkSort .zero)) fun domain => do
  withBudgets fun budgets => do
  withLocalDeclD (name "Contract")
      (← contractStatement mixed backend component model domain budgets)
    fun contract => k (modelBinders.push domain ++ budgets.push contract)

/-- Bind the contracts of `components`, each with its fixed model if it has one, in turn and run
`k` on their variables. -/
private def bindContracts {α : Type} (mixed : Bool) (backend : CoverageScalar) :
    List (FunctionComponent × Option Expr) → Array (Array Expr) →
      (Array (Array Expr) → TermElabM α) → TermElabM α
  | [], bound, k => k bound
  | (component, model?) :: rest, bound, k =>
    withContract mixed backend component model? fun binders =>
      bindContracts mixed backend rest (bound.push binders) k

/-- Lean's `Float32` functions that call the host's C library, such as `expf`, each with the real
function it computes. In Lean's library they are opaque `extern` constants, which no law reads, so
a native route that applies one is analyzed under its contract against this model: the accuracy
the host library documents, which Lean does not check. `Float32.round` is C's `roundf`, which
rounds half away from zero. -/
def hostFunctions : TermElabM (Array (Name × Expr)) := do
  let models : Array (Name × Term) := #[
    (``Float32.exp, ← `(Real.exp)), (``Float32.exp2, ← `(fun x : ℝ => (2 : ℝ) ^ x)),
    (``Float32.log, ← `(Real.log)), (``Float32.log2, ← `(Real.logb 2)),
    (``Float32.log10, ← `(Real.logb 10)), (``Float32.pow, ← `(fun x y : ℝ => x ^ y)),
    (``Float32.cbrt, ← `(TorchLean.cbrt)), (``Float32.sin, ← `(Real.sin)),
    (``Float32.cos, ← `(Real.cos)), (``Float32.tan, ← `(Real.tan)),
    (``Float32.asin, ← `(Real.arcsin)), (``Float32.acos, ← `(Real.arccos)),
    (``Float32.atan, ← `(Real.arctan)),
    (``Float32.atan2, ← `(fun y x : ℝ => Complex.arg ⟨x, y⟩)),
    (``Float32.sinh, ← `(Real.sinh)), (``Float32.cosh, ← `(Real.cosh)),
    (``Float32.tanh, ← `(Real.tanh)), (``Float32.asinh, ← `(Real.arsinh)),
    (``Float32.acosh, ← `(Real.arcosh)), (``Float32.atanh, ← `(Real.artanh)),
    (``Float32.floor, ← `(fun x : ℝ => (⌊x⌋ : ℝ))), (``Float32.ceil, ← `(fun x : ℝ => (⌈x⌉ : ℝ))),
    (``Float32.round,
      ← `(fun x : ℝ => if x < 0 then -(⌊-x + 1 / 2⌋ : ℝ) else (⌊x + 1 / 2⌋ : ℝ)))]
  models.mapM fun (name, model) => do
    let model ← elabTerm model none
    synthesizeSyntheticMVarsNoPostponing
    return (name, ← instantiateMVars model)

/-- `statement`, built when the next macro scope was `start` and taking `count` of them, with the
macro scopes of its binder names that building it took moved to those building it now would take,
and the next macro scope moved past them: a statement a cache keeps is the one building it again
would give. -/
def takeScopes (statement : Expr) (start count : Nat) : CoreM Expr := do
  let now := (← getThe Core.State).nextMacroScope
  modifyThe Core.State fun state => { state with nextMacroScope := now + count }
  if now == start then return statement
  let move (name : Name) : Name :=
    if !name.hasMacroScopes then name else
      let view := extractMacroScopes name
      { view with scopes := view.scopes.map fun scope =>
          if start ≤ scope && scope < start + count then scope - start + now else scope }.review
  Core.transform statement (post := fun
    | .forallE name type body info => return .done (.forallE (move name) type body info)
    | .lam name type body info => return .done (.lam (move name) type body info)
    | .letE name type value body nondep =>
      return .done (.letE (move name) type value body nondep)
    | e => return .done e)

/-- The contracts of function components that `withCachedContract` built, by mode, backend,
scalar, function type, projections, label and stem: the statement `fun f => ∀ variables, True`,
the number of variables, the macro scope its build started at and the scopes it took. -/
initialize variableContracts :
    IO.Ref (Std.HashMap (Bool × String × Expr × Expr × Array Nat × String × String)
      (Expr × Nat × Nat × Nat)) ← IO.mkRef {}

/-- `withContract mixed backend component none k`, from the statement that `variableContracts`
keeps of the contract of a component of the same type and kind, built once, when the type of its
function is closed. -/
def withCachedContract {α : Type} (mixed : Bool) (backend : CoverageScalar) (scalar : Expr)
    (component : FunctionComponent) (k : Array Expr → TermElabM α) : TermElabM α := do
  let type ← instantiateMVars (← inferType component.function)
  if type.hasFVar || type.hasMVar || type.hasLevelMVar then
    return ← withContract mixed backend component none k
  let key := (mixed, backend.label, scalar, type, component.projections, component.label,
    component.stem)
  let (closed, size) ← match (← variableContracts.get)[key]? with
    | some (closed, size, start, count) => pure (← takeScopes closed start count, size)
    | none => do
      let start := (← getThe Core.State).nextMacroScope
      let (closed, size) ← withLocalDeclD `f type fun function => do
        withContract mixed backend { component with function } none fun binders => do
          let statement ← instantiateMVars (← mkForallFVars binders (mkConst ``True))
          return (← mkLambdaFVars #[function] statement, binders.size)
      let count := (← getThe Core.State).nextMacroScope - start
      unless closed.hasMVar || closed.hasLevelMVar do
        variableContracts.modify (·.insert key (closed, size, start, count))
      pure (closed, size)
  forallBoundedTelescope (mkApp closed component.function).headBeta (some size)
    fun binders _ => k binders

/-- `withCachedContract` for each of `components` in turn. -/
private def bindCachedContracts {α : Type} (mixed : Bool) (backend : CoverageScalar)
    (scalar : Expr) : List FunctionComponent → Array (Array Expr) →
      (Array (Array Expr) → TermElabM α) → TermElabM α
  | [], bound, k => k bound
  | component :: rest, bound, k =>
    withCachedContract mixed backend scalar component fun binders =>
      bindCachedContracts mixed backend scalar rest (bound.push binders) k

/-- The contracts of the `hostFunctions` of native `Float32`, absolute or mixed: the macro scopes
finding their components took, and the statement `∀ variables, True` over the variables of each
contract in turn with the number of variables and the label of each, the macro scope its build
started at and the scopes it took (`withHostContracts`). -/
initialize hostContracts :
    IO.Ref (Std.HashMap Bool (Nat × Expr × Array (Nat × String) × Nat × Nat)) ← IO.mkRef {}

/-- The host contracts of `mixed`: those `hostContracts` keeps, after taking the macro scopes
finding their components took, or their components, found now. -/
def hostComponents (mixed : Bool) :
    TermElabM ((Expr × Array (Nat × String) × Nat × Nat) ⊕
      (Array (FunctionComponent × Option Expr) × Nat)) := do
  let start := (← getThe Core.State).nextMacroScope
  if let some (found, built) := (← hostContracts.get)[mixed]? then
    modifyThe Core.State fun state => { state with nextMacroScope := start + found }
    return .inl built
  let mut owned := #[]
  for (function, model) in ← hostFunctions do
    for component in ← functionComponents (mkConst ``Float32) (mkConst function)
        function.toString function.getString! do
      owned := owned.push (component, some model)
  return .inr (owned, (← getThe Core.State).nextMacroScope - start)

/-- Run `k` on the variables of the host contracts `hostComponents` gave, one array for each, and
their labels: bound now, or introduced again from the statement `hostContracts` keeps. -/
def withHostContracts {α : Type} (mixed : Bool)
    (host : (Expr × Array (Nat × String) × Nat × Nat) ⊕
      (Array (FunctionComponent × Option Expr) × Nat))
    (k : Array (Array Expr) → Array String → TermElabM α) : TermElabM α := do
  let (statement, shapes) : Expr × Array (Nat × String) ← match host with
    | .inl (statement, shapes, start, count) => pure (← takeScopes statement start count, shapes)
    | .inr (owned, found) => do
      let start := (← getThe Core.State).nextMacroScope
      let built ← bindContracts mixed .native owned.toList #[] fun bound => do
        let statement ← instantiateMVars (← mkForallFVars bound.flatten (mkConst ``True))
        return (statement, (owned.zip bound).map fun ((component, _), contract) =>
          (contract.size, component.label))
      let count := (← getThe Core.State).nextMacroScope - start
      unless built.1.hasMVar || built.1.hasLevelMVar do
        hostContracts.modify (·.insert mixed (found, built.1, built.2, start, count))
      pure built
  let count := shapes.foldl (fun count shape => count + shape.1) 0
  forallBoundedTelescope statement (some count) fun introduced _ => do
    let mut bound := #[]
    let mut start := 0
    for (size, _) in shapes do
      bound := bound.push (introduced.extract start (start + size))
      start := start + size
    k bound (shapes.map (·.2))

/-- Run `k` on `computation`, a route of `backend`, with the contracts of the function components of
its variables, each bound after the variable it constrains, and for native `Float32` when `hosted`
those of the `hostFunctions` after all of them, with the positions of the new binders and, for each
contract hypothesis, its position and the function's label. -/
def withContracts {α : Type} (backend : CoverageScalar) (computation : Expr) (mixed : Bool)
    (k : Expr → Array Nat → Array (Nat × String) → TermElabM α) (hosted := true) :
    TermElabM α :=
  lambdaTelescope computation fun arguments body => do
    let scalar ← if backend matches .native then pure (Lean.mkConst ``Float32)
      else inferType body.appArg!
    let mut owned := #[]
    for h : index in [:arguments.size] do
      let argument := arguments[index]
      if ← isProp (← inferType argument) then continue
      let capability := (← argument.fvarId!.getDecl).binderInfo.isInstImplicit
      for component in ← variableComponents scalar argument capability do
        owned := owned.push (index, component)
    -- The host's components are found before the variables' contracts are bound, so that the
    -- macro scopes run as when nothing is cached.
    let host? ← if (backend matches .native) && hosted then some <$> hostComponents mixed
      else pure none
    let withHost (k : Array (Array Expr) → Array String → TermElabM α) : TermElabM α :=
      match host? with
      | some host => withHostContracts mixed host k
      | none => k #[] #[]
    bindCachedContracts mixed backend scalar (owned.toList.map (·.2)) #[] fun bound =>
      withHost fun hostBound hostLabels => do
        let mut binders := #[]
        let mut added := #[]
        let mut hypotheses := #[]
        -- Each contract is bound after the variable it constrains, those of the host after all.
        let place (contract : Array Expr) (label : String) (binders : Array Expr)
            (added : Array Nat) (hypotheses : Array (Nat × String)) :=
          (binders ++ contract, added ++ (Array.range contract.size).map (binders.size + ·),
            hypotheses.push (binders.size + contract.size - 1, label))
        for h : index in [:arguments.size] do
          binders := binders.push arguments[index]
          for ((owner, component), contract) in owned.zip bound do
            if owner != index then continue
            (binders, added, hypotheses) := place contract component.label binders added hypotheses
        for (contract, label) in hostBound.zip hostLabels do
          (binders, added, hypotheses) := place contract label binders added hypotheses
        k (← instantiateMVars (← mkLambdaFVars binders body)) added hypotheses

/-- The positions of the implicit arguments, instances and hypotheses among the local variables
`arguments`, such as the scalar's format, storage plan and storage and the hypothesis that the
format is IEEE: a generated theorem keeps them only where its statement, its proof or the type of
an argument it keeps uses them (`dropUnused`). -/
def optionalArguments (arguments : Array Expr) : MetaM (Array Nat) :=
  (Array.range arguments.size).filterM fun index => do
    let argument := arguments[index]!
    return !(← argument.fvarId!.getDecl).binderInfo.isExplicit ||
      (← isProp (← inferType argument))

/-- `proof` and its type `type`, whose first `arity` binders are the computation's arguments,
without the binders at `optional` that neither uses, with the positions of the binders they keep
and the labels of the contract hypotheses at `hypotheses` among these. -/
def dropUnused (proof type : Expr) (arity : Nat) (optional : Array Nat)
    (hypotheses : Array (Nat × String) := #[]) : MetaM (Expr × Expr × Array Nat × Array String) :=
  lambdaBoundedTelescope proof arity fun arguments body => do
    if arguments.size != arity then
      return (proof, type, Array.range arity, hypotheses.map (·.2))
    let statement ← instantiateForall type arguments
    let mut used := collectFVars (collectFVars {} body) statement
    let mut kept := #[]
    let mut labels := #[]
    for index in (List.range arity).reverse do
      let argument := arguments[index]!
      if optional.contains index && !used.fvarSet.contains argument.fvarId! then continue
      kept := kept.push index
      if let some (_, label) := hypotheses.find? (·.1 == index) then labels := labels.push label
      used := collectFVars used (← instantiateMVars (← inferType argument))
    kept := kept.reverse
    let binders := kept.map (arguments[·]!)
    return (← mkLambdaFVars binders body, ← mkForallFVars binders statement, kept, labels.reverse)

/-! ## Generated statements -/

/-- A local variable, a field or coordinate of one, a literal, the model of one of these, the
binary32 reading `ExecFloat.Binary.ofFloat32` of one of these, or a `match` each of whose
alternatives is one of these, such as a read at an optional source coordinate that is zero in the
padding. The variables an alternative binds are not inputs (`bound`). -/
private partial def isInputRead (value : Expr) (bound : Array Expr := #[]) : MetaM Bool := do
  match value.consumeMData with
  | .fvar id => return !bound.contains (.fvar id) && (← id.getDecl).value?.isNone
  | .proj _ _ source => isInputRead source bound
  | value =>
    if value.isAppOfArity ``Tensor.get 5 then
      return ← isInputRead value.getAppArgs[3]! bound
    if let some app ← matchMatcherApp? value then
      return ← app.alts.allM fun alt =>
        lambdaTelescope alt fun binders body => isInputRead body (bound ++ binders)
    if value.isAppOf ``ExecFloat.Binary.toModel then return ← isInputRead value.appArg! bound
    if value.isAppOfArity ``ExecFloat.Binary.ofFloat32 4 then
      return ← isInputRead value.appFn!.appArg! bound
    if value.isAppOf ``OfNat.ofNat || value.isAppOf ``OfScientific.ofScientific then return true
    let some name := value.getAppFn.constName? | return false
    let some field ← getProjectionFnInfo? name | return false
    if field.fromClass || value.getAppNumArgs != field.numParams + 1 then return false
    isInputRead value.getAppArgs[field.numParams]! bound

/-- The full applications of `heads` in `term` and its projections out of the structures
`structures`, visiting each distinct subterm once. -/
partial def applicationsOf (heads : Array Name) (term : Expr)
    (structures : Array Name := #[]) : Array Expr :=
  (visit term ({}, #[])).2
where
  visit (term : Expr) : Std.HashSet Expr × Array Expr → Std.HashSet Expr × Array Expr
    | (seen, found) =>
      if seen.contains term then (seen, found) else
      let state := (seen.insert term, found)
      match term with
      | .app .. =>
        let state := if heads.any term.isAppOf then (state.1, state.2.push term) else state
        term.getAppArgs.foldl (fun state argument => visit argument state)
          (visit term.getAppFn state)
      | .lam _ type body _ | .forallE _ type body _ => visit body (visit type state)
      | .letE _ type value body _ => visit body (visit value (visit type state))
      | .proj name _ inner =>
        visit inner (if structures.contains name then (state.1, state.2.push term) else state)
      | .mdata _ inner => visit inner state
      | _ => state

/-- `type` in weak head normal form with the carrier `ExecFloat` of an executable format kept, so
that a configured scalar stays an application of `ExecFloat`. -/
def scalarHead (type : Expr) : MetaM Expr :=
  withCanUnfoldPred (fun config info =>
    if info.name == ``ExecFloat then pure false else canUnfoldDefault config info) (whnfD type)

/-- Whether `type` is a floating-point scalar: of a configured format, `Float32` or rounded. -/
def isFloatScalar (type : Expr) : MetaM Bool := do
  let scalar ← scalarHead type
  return scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 ||
    scalar.isAppOf ``FloatLib.Floats.Formats.Flocq.NF

/-- Whether `term` passes a function of the statement, such as the model of a contract, data that
holds a floating-point scalar other than an input read, such as an exponent computed from a rounded
value. -/
private def passesComputedData (term : Expr) : MetaM Bool := do
  let computed ← IO.mkRef false
  discard <| Meta.transform term (pre := fun application => do
    if (← computed.get) || !application.getAppFn.isFVar then return .continue
    for argument in application.getAppArgs do
      let type ← inferType argument
      if (type.find? (·.isConstOf ``Real)).isSome || (← isProp type) || (← isType argument) ||
          (← isClass? type).isSome then
        continue
      discard <| Meta.transform argument (pre := fun value => do
        unless ← isFloatScalar (← inferType value) do return .continue
        unless ← isInputRead value do computed.set true
        return .done value)
    return .continue)
  computed.get

/-- Whether `term` reads a computed scalar: a decoding or classification of a scalar that is not
an input read, a comparison of floating-point scalars with an operand that is neither an input read
nor a negated literal, data holding such a scalar that it passes a function of the statement
(`passesComputedData`), or the error of a `TrackedSum` or a `RoundedSum`, which decodes its partial
sums. A reference that branches on such a comparison depends on the rounded computation. -/
def isDependentOnComputedValue (term : Expr) : MetaM Bool := do
  unless (applicationsOf #[``TrackedSum.error, ``RoundedSum.error] term).isEmpty do return true
  let observations := applicationsOf #[``ExecFloat.Binary.toReal, ``ExecFloat.Binary.toModel,
    ``ExecFloat.Binary.isFinite, ``ExecFloat.Binary.isNaN, ``ExecFloat.Binary.isInfinite,
    ``ExecFloat.Binary.isZero, ``FloatLib.Floats.Formats.Flocq.NF.val] term
    (structures := #[``FloatLib.Floats.Formats.Flocq.NF])
  if ← observations.anyM fun
    | .proj _ _ value => return !(← isInputRead value)
    | observation => return !(← isInputRead observation.appArg!) then
    return true
  let comparisons := applicationsOf #[``LT.lt, ``LE.le, ``GT.gt, ``GE.ge, ``BEq.beq, ``bne,
    ``Ord.compare, ``Eq, ``Ne] term
  for comparison in comparisons do
    let arguments := comparison.getAppArgs
    let first := if comparison.isAppOfArity ``Eq 3 || comparison.isAppOfArity ``Ne 3 then 1 else 2
    unless arguments.size == first + 2 do continue
    unless ← isFloatScalar arguments[0]! do continue
    for value in arguments.extract first do
      let negativeLiteral := value.isAppOf ``Neg.neg &&
        (value.appArg!.isAppOf ``OfNat.ofNat || value.appArg!.isAppOf ``OfScientific.ofScientific)
      unless negativeLiteral || (← isInputRead value) do return true
  passesComputedData term

/-- The number of distinct subterms of `terms`. -/
partial def distinctSubterms (terms : Array Expr) : Nat :=
  (terms.foldl (fun seen term => visit term seen) {}).size
where
  visit (term : Expr) (seen : Std.HashSet Expr) : Std.HashSet Expr :=
    if seen.contains term then seen else
    let seen := seen.insert term
    match term with
    | .app function argument => visit argument (visit function seen)
    | .lam _ type body _ | .forallE _ type body _ => visit body (visit type seen)
    | .letE _ type value body _ => visit body (visit value (visit type seen))
    | .mdata _ inner | .proj _ _ inner => visit inner seen
    | _ => seen

/-- The classes of generated premises, the most informative first. The contracts of functions
the declaration takes are counted apart, as the class `function contract`. -/
def premiseClasses : Array String :=
  #["finite intermediate", "computed condition", "other", "contract domain", "range",
    "finite input", "IEEE descriptor"]

/-- The class of a generated premise: the first class in `premiseClasses` of a conjunct of its
conclusion, under its binders and hypotheses. -/
def premiseClass (premise : Expr) : MetaM String :=
  forallTelescope premise fun _ body => do
    let classes ← (conjuncts body).mapM fun fact => do
      if let some (_, left, _) := fact.eq? then
        if left.isAppOf ``FloatFormat.isIEEE then return "IEEE descriptor"
        if left.isAppOf ``ExecFloat.Binary.isFinite || left.isAppOf ``Model.isFinite then
          return if ← isInputRead left.appArg! then "finite input" else "finite intermediate"
      if ← isDependentOnComputedValue fact then return "computed condition"
      -- The domain of a function's contract is a predicate variable of the theorem.
      if fact.getAppFn.isFVar then return "contract domain"
      if fact.isAppOf ``LT.lt || fact.isAppOf ``LE.le then return "range"
      return "other"
    return (premiseClasses.find? classes.contains).getD "other"

/-- The parts of a generated conclusion. -/
structure BoundParts where
  /-- The value the conclusion bounds or reads, computed at the scalar of the route. -/
  computed : Expr
  /-- The reference. -/
  reference : Expr
  /-- `r` and `a` of a mixed bound, `ε` of an absolute one, none of an exact reading. -/
  budgets : Array Expr
  /-- The finiteness of the computed value that the conclusion states before its bound, if any. -/
  finite? : Option Expr := none

/-- The parts of a generated conclusion: an absolute bound `|computed - reference| ≤ ε` or a mixed
bound, alone or after the finiteness `isFinite value = true` of the floating-point value that
`computed` decodes (`decodedValue?`), or the exact reading `computed = reference` of a discrete
route. A bound after any other conjunct, such as `True`, `computed ≠ 0` or the finiteness of
another value, has no parts. -/
def boundParts? (conclusion : Expr) : Option BoundParts := do
  if conclusion.isAppOfArity ``Eq 3 then
    return { computed := conclusion.appFn!.appArg!, reference := conclusion.appArg!,
             budgets := #[] }
  let (finite?, bound) := match conclusion.and? with
    | some (finite, bound) => (some finite, bound)
    | none => (none, conclusion)
  let parts : BoundParts ← if bound.isAppOfArity ``FloatLib.Numerics.MixedError 4 then
      let arguments := bound.getAppArgs
      pure { computed := arguments[0]!, reference := arguments[1]!,
             budgets := #[arguments[2]!, arguments[3]!] }
    else if bound.isAppOfArity ``LE.le 4 && (bound.getArg! 2).isAppOfArity ``abs 4 then
      let difference := (bound.getArg! 2).appArg!
      guard (difference.isAppOfArity ``HSub.hSub 6)
      pure { computed := difference.getArg! 4, reference := difference.appArg!,
             budgets := #[bound.appArg!] }
    else none
  let some finite := finite? | return parts
  guard (isFiniteness finite && decodedValue? parts.computed == some (finite.getArg! 1).appArg!)
  return { parts with finite? }

/-- A propagation theorem generated in a module: its statement and proof, the positions of its
input-bound hypotheses among its binders, and the propagation theorems, auxiliary lemmas and
primitive theorems its proof uses. -/
structure PropagationTheorem where
  /-- The statement. -/
  type : Expr
  /-- The proof. -/
  proof : Expr
  /-- The positions of the input-bound hypotheses among the statement's binders. -/
  bounds : Array Nat
  /-- The propagation theorems the proof applies. -/
  propagations : Array Name
  /-- The auxiliary lemmas the analysis added that the proof uses (`addedDeclarations`). -/
  auxiliary : Array ConstantInfo
  /-- The primitive theorems, correctly rounded functions and enclosures, that the proof and the
  auxiliary lemmas use. -/
  primitives : Array Name

/-- A declared propagation theorem as the modules importing it read it: its name, the positions of
its input-bound hypotheses, the propagation theorems its proof applies and the primitive theorems
its proof and auxiliary lemmas use. Their proofs are not visible to an importing module. -/
structure DeclaredPropagation where
  /-- The theorem. -/
  name : Name
  /-- The positions of the input-bound hypotheses among the statement's binders. -/
  bounds : Array Nat
  /-- The propagation theorems the proof applies. -/
  propagations : Array Name
  /-- The primitive theorems the proof and its auxiliary lemmas use. -/
  primitives : Array Name

/-- The record of `generated` declared as `name`. -/
def PropagationTheorem.toDeclaredPropagation (generated : PropagationTheorem) (name : Name) :
    DeclaredPropagation :=
  { name, bounds := generated.bounds, propagations := generated.propagations,
    primitives := generated.primitives }

/-- The propagation theorems generated in each module, by the name they are applied under: their
own, or that of an earlier propagation theorem with their statement (`recordPropagation`), and the
imported ones the module applies, as their declaring modules recorded them (`recordDeclared`). A
composite that does not prove drops the declarations it made, and a later one declares them again
from here. -/
initialize generatedPropagations : IO.Ref (Std.HashMap (Name × Name) PropagationTheorem) ←
  IO.mkRef {}

/-- Why the propagation theorem of a route was not generated, by module, name and a hash of the
registered rules it was analyzed with, on which the analysis depends. -/
initialize propagationFailures : IO.Ref (Std.HashMap (Name × Name × UInt64) String) ←
  IO.mkRef {}

/-- The propagation theorem `arm` generated in this module. The environment may not hold its proof
yet while the kernel checks it. -/
def propagationTheorem? (arm : Name) : CoreM (Option PropagationTheorem) := do
  return (← generatedPropagations.get).get? (← getMainModule, arm)

/-- The propagation theorems declared by `#roundoff_coverage` and `#roundoff_propagation`, in a
module and the modules it imports. -/
initialize propagationExtension :
    SimplePersistentEnvExtension DeclaredPropagation (Array DeclaredPropagation) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- The earlier propagation theorem with the same statement that the name of a route's propagation
theorem stands for in each module (`recordPropagation`). -/
initialize propagationAliases : IO.Ref (Std.HashMap (Name × Name) Name) ← IO.mkRef {}

/-- The propagation theorem that `name` stands for in this module: an earlier one with the same
statement (`recordPropagation`), or `name`. -/
def propagationName (name : Name) : CoreM Name := do
  return ((← propagationAliases.get).get? (← getMainModule, name)).getD name

/-- A propagation theorem other than `name` whose statement is `type`: one generated in this module,
or one declared in it or in a module it imports (`propagationExtension`). -/
def samePropagation? (name : Name) (type : Expr) : CoreM (Option Name) := do
  let module ← getMainModule
  let found := (← generatedPropagations.get).toList.find? fun ((owner, arm), generated) =>
    owner == module && arm != name && generated.type == type
  if let some ((_, arm), _) := found then return some arm
  let environment ← getEnv
  return (propagationExtension.getState environment).findSome? fun declared =>
    if declared.name != name && (environment.find? declared.name).any (·.type == type) then
      some declared.name
    else none

/-- Record the declared propagation theorem `name` and those its proof applies, unless this module
generated them, as their declaring modules recorded them (`propagationExtension`): each proved by
its own constant, with no auxiliary lemmas to declare. -/
partial def recordDeclared (name : Name) : CoreM Unit := do
  let module ← getMainModule
  if (← generatedPropagations.get).contains (module, name) then return
  let environment ← getEnv
  let (some declared, some info) :=
      ((propagationExtension.getState environment).find? (·.name == name), environment.find? name) |
    throwError "roundoff: no declared propagation theorem {name}"
  generatedPropagations.modify (·.insert (module, name)
    { type := info.type, proof := mkConst name, bounds := declared.bounds,
      propagations := declared.propagations
      auxiliary := #[], primitives := declared.primitives })
  declared.propagations.forM recordDeclared

/-- Record `generated`, the propagation theorem of a route analyzed for `name` in this module, and
return the name to apply it under: that of an earlier propagation theorem with its statement
(`samePropagation?`), which `name` then stands for, or `name`. The earlier theorem keeps its own
record (`recordDeclared`): its proof may apply other propagation and primitive theorems than
`generated`'s. -/
def recordPropagation (name : Name) (generated : PropagationTheorem) : CoreM Name := do
  let module ← getMainModule
  let some earlier ← samePropagation? name generated.type |
    generatedPropagations.modify (·.insert (module, name) generated)
    return name
  propagationAliases.modify (·.insert (module, name) earlier)
  recordDeclared earlier
  return earlier

/-- The constants of `terms` and of the statements and values of `auxiliary`. -/
def usedConstants (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) : NameSet :=
  let bodies := auxiliary.foldl (fun bodies info => (bodies.push info.type) ++ info.value?.toArray)
    terms
  bodies.foldl (fun used term => term.getUsedConstants.foldl (·.insert ·) used) {}

/-- The primitive theorems, correctly rounded functions and enclosures, among the constants of
`terms` and of the auxiliary lemmas `auxiliary`. -/
def primitivesOf (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) : Array Name :=
  let used := usedConstants terms auxiliary
  (primitiveRoundings ++ primitiveEnclosures).filter used.contains

/-- The propagation theorems among the constants of `terms` and of the auxiliary lemmas
`auxiliary`. -/
def usedPropagations (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) :
    CoreM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return (usedConstants terms auxiliary).foldl (init := #[]) fun arms constant =>
    if generated.contains (module, constant) then arms.push constant else arms

/-- `arm` and the propagation theorems its proof applies, directly or through others, after those
already in `state`, each after the ones its proof applies. -/
private partial def closePropagation (generated : Std.HashMap (Name × Name) PropagationTheorem)
    (module arm : Name) (state : NameSet × Array Name) : NameSet × Array Name :=
  if state.1.contains arm then state else
  let state := (state.1.insert arm, state.2)
  let dependencies := (generated.get? (module, arm)).map (·.propagations) |>.getD #[]
  let (seen, order) := dependencies.foldl
    (fun state arm => closePropagation generated module arm state) state
  (seen, order.push arm)

/-- The propagation theorems that `terms` and the auxiliary lemmas `auxiliary` apply, directly or
through the proofs and auxiliary lemmas of others, each after the ones its own proof applies. -/
def propagationClosure (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) :
    CoreM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return ((← usedPropagations terms auxiliary).foldl
    (fun state arm => closePropagation generated module arm state) ({}, #[])).2

/-- `term` with each proof in it replaced by `True.intro`, so that a search reads only what the
term computes. -/
def withoutProofs (term : Expr) : MetaM Expr :=
  Meta.transform term (pre := fun e => do
    if ← isProof e then return .done (mkConst ``True.intro) else return .continue)

/-- `k` applied to the premises and the conclusion of `body`, the statement of a generated theorem
after the computation's arguments: the conjuncts of its first binder if that binder is a condition,
one its conclusion reads only inside proofs, such as the bound of a list index, or not at all. -/
def withPremises {α : Type} (body : Expr) (k : Array Expr → Expr → MetaM α) : MetaM α := do
  let .forallE name conditions conclusion info := body | k #[] body
  unless conclusion.hasLooseBVars do return ← k (conjuncts conditions) conclusion
  unless ← isProp conditions do return ← k #[] body
  withLocalDecl name info conditions fun hypothesis => do
    let conclusion := conclusion.instantiate1 hypothesis
    if (← withoutProofs conclusion).containsFVar hypothesis.fvarId! then k #[] body
    else k (conjuncts conditions) conclusion

/-- What `describeTheorem` finds of a generated theorem but its printed reference: these read only
the statement, the proof, the propagation theorems it applies and the names of FloatLib and of the
roundoff analysis, so the record of a route (`RouteRecord`) keeps them for a later build. -/
structure Description where
  /-- `proved` or `conditional`. -/
  status : CoverageStatus
  /-- `CoverageEntry.budgetSize`. -/
  budgetSize : Nat
  /-- `CoverageEntry.premiseCounts`. -/
  premiseCounts : Array (String × Nat)
  /-- `CoverageEntry.caveats`. -/
  caveats : Array String
  /-- `CoverageEntry.primitives`. -/
  primitives : Array Name
  /-- `CoverageEntry.usesIEEE`. -/
  usesIEEE : Bool

/-- The description of the theorem of `entry` but its printed reference. -/
def CoverageEntry.description (entry : CoverageEntry) : Description :=
  { status := entry.status, budgetSize := entry.budgetSize, premiseCounts := entry.premiseCounts,
    caveats := entry.caveats, primitives := entry.primitives, usesIEEE := entry.usesIEEE }

/-- Describe the generated theorem `type`, whose first `arity` binders are the computation's
arguments it keeps, with proof `proof` and the auxiliary lemmas `auxiliary` it keeps. The contracts
of `functions` are among those binders. With `known?`, the description of the same theorem that an
earlier build found, only the reference is printed. -/
def describeTheorem (entry : CoverageEntry) (arity : Nat) (type proof : Expr)
    (functions : Array String) (auxiliary : Array ConstantInfo := #[])
    (known? : Option Description := none) : MetaM CoverageEntry :=
  forallBoundedTelescope type arity fun _ body =>
    withPremises (Tactic.instantiateOuterLets body) fun premises conclusion => do
      let some { reference, budgets, .. } := boundParts? conclusion |
        throwError "#roundoff_coverage: unexpected generated conclusion {conclusion}"
      if let some known := known? then
        return { entry with
          status := known.status, reference := (← ppExpr reference).pretty 1000000,
          budgetSize := known.budgetSize, premiseCounts := known.premiseCounts,
          caveats := known.caveats, primitives := known.primitives, usesIEEE := known.usesIEEE,
          functions }
      let mut classes : Array (String × Nat) :=
        if functions.isEmpty then #[] else #[("function contract", functions.size)]
      for premise in premises do
        let kind ← premiseClass premise
        classes := match classes.findIdx? (·.1 == kind) with
          | some index => classes.modify index fun (kind, count) => (kind, count + 1)
          | none => classes.push (kind, 1)
      -- A composed proof also uses the primitive theorems of the propagation theorems it applies
      -- and of the auxiliary lemmas they keep.
      let mut used := usedConstants #[proof] auxiliary
      for arm in entry.propagations do
        if let some generated ← propagationTheorem? arm then
          used := generated.primitives.foldl (·.insert ·) used
      let contracts := (primitiveRoundings ++ primitiveEnclosures).filter used.contains
      let mut caveats := #[]
      if ← budgets.anyM isDependentOnComputedValue then
        caveats := caveats.push "budget decodes computed values"
      if ← isDependentOnComputedValue reference then
        caveats := caveats.push "reference decodes computed values"
      if primitiveEnclosures.any used.contains then
        caveats := caveats.push "enclosure in place of a rounding theorem"
      let apriori := caveats.isEmpty && classes.isEmpty
      let usesIEEE ← lambdaBoundedTelescope proof arity fun arguments value =>
        arguments.anyM fun argument => do
          let isHypothesis := ((← inferType argument).eq?.map fun (_, left, _) =>
            left.isAppOf ``FloatFormat.isIEEE).getD false
          return isHypothesis && mentions value (· == argument.fvarId!)
      return { entry with
        status := if apriori then .proved else .conditional
        reference := (← ppExpr reference).pretty 1000000
        budgetSize := if budgets.all (·.nat? == some 0) then 0 else distinctSubterms budgets
        premiseCounts := classes, caveats, primitives := contracts, usesIEEE, functions }

end TorchLean.Roundoff
