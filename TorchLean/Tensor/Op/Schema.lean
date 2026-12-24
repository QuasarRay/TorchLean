/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Wire
public meta import Lean.Elab.Command
public meta import Lean.Elab.Tactic.Basic
public meta import Lean.Meta.Tactic.Subst

/-!
# The op schema, and the codec generated from it

The record of a registered operator is read off the declaration of `Op` (`Op.Layout.ofCtor`). It
holds one field for every binder of the constructor that is not a proof, in binder order, written
by the codec of the binder's type (`Op.Wire.Codec`). A binder whose type has no codec and is a
structure is written as its fields: a pooling window as five fields, the axes of a convolution as
two. `Op.Layout.overrides` lists the three kinds of exception:

* a record order other than binder order, where version 21 has one: `topk` writes its axis before
  `k`, and `special` the name of its function before the orders of its arguments.
* binders that an equation binder `h : x = e` gives, which the record leaves out and the decoder
  sets to `e` with `h := rfl`: the input shape of `layerNorm`, the input and result shapes of
  `conv`.
* optional binders, which the record leaves out at their default when no later field is written
  (`Op.Wire.writeOptional`): `attentionFromScores` leaves out its weighting at `.weighted`. A binder
  added to a constructor after version 21 is listed here with a default, so that every record
  written before keeps its bytes and decodes to the default. Every order site (a binder of type
  `Tensor.ReduceOrder`) is optional at its default, the left fold, without a listing, except those
  of the ten constructors whose version 21 records write the order (`requiredOrderSites`).

From that one analysis `op_encode%` writes the encoder `Op.encode`, one arm per constructor,
`op_decode%` the decoder `Op.decode`, one arm per tag, and `op_schema%` the schema `Op.schema`. The
schema lists for each tag its fields in record order (binder, kind, default, optional), the
propositions the decoder decides, the binders it computes, and the ports. The decoder reads the
binders in binder order, so a field's check can use the binders before it, as an axis uses its
rank. It decides each proof binder with `Op.Wire.prop?` and fails on a field list of another
length.

`Op.encode_tag` proves that the tag of every record is `Op.tag`, the constructor's name.
`TorchLean.Tensor.Op.Codec` proves the round trip, `Op.decode (Op.encode op) = some op`, from the
codecs' laws alone, the same way for every constructor (`wire_unfold`, then one `simp`).
-/

@[expose] public section

namespace TorchLean

/-- One field of the record of a constructor in `Op.schema`. -/
structure Op.Schema.Field where
  /-- The binder it holds, `window.kernel` for a field of the structure binder `window`. -/
  binder : String
  /-- The kind of the field, `none` where the value decides it (`Op.Wire.Codec.kind`). -/
  kind : Option Op.Wire.Field.Kind
  /-- The field of the binder's default value, when the binder has one. -/
  default : Option Op.Wire.Field
  /-- Whether a record leaves the field out at the default when no later field is written. -/
  optional : Bool
  deriving DecidableEq, Repr

/-- The record of one constructor of `Op`. -/
structure Op.Schema where
  /-- The record's tag, the constructor's name. -/
  tag : String
  /-- The fields, in record order. -/
  fields : List Op.Schema.Field
  /-- The proof binders, which the decoder decides, as Lean prints them. -/
  decides : List String
  /-- The equations that give the binders the record leaves out, as Lean prints them. -/
  solves : List String
  /-- The input ports, as Lean prints them over the binders. -/
  inputs : String
  /-- The output ports, as Lean prints them over the binders. -/
  outputs : String
  deriving DecidableEq, Repr

end TorchLean

end

public meta section

open Lean Meta Elab Term

namespace TorchLean

namespace Op.Layout

/-- How the record of one constructor departs from its binders in binder order, every binder that
is not a proof written once. -/
structure Override where
  /-- The constructor, by its name in `Op`. -/
  ctor : String
  /-- The written binders in the order the record writes them, when it is not binder order. -/
  order : List Name := []
  /-- The equation binders `h : x = e` whose `x` the record leaves out. -/
  solved : List Name := []
  /-- The binders the record leaves out at their default when no later field is written. -/
  optional : List Name := []

/-- The departures of version 21 records from binder order. -/
def overrides : List Override := [
  { ctor := "topk", order := [`s, `dim, `k, `largest] },
  { ctor := "special", order := [`f, `orders, `s] },
  { ctor := "layerNorm", solved := [`hx] },
  { ctor := "conv", solved := [`hx, `hy] },
  { ctor := "attentionFromScores", optional := [`weighting] }]

/-- The constructors whose version 21 records write their order site, so that it stays a required
field: every other order site is an optional field at the left fold. -/
def requiredOrderSites : List String :=
  ["reduce", "mean", "contract", "matmul", "scaledMatmul", "pool", "cumsum", "cumprod", "cummax",
    "cummin"]

/-- How one binder of a constructor is written. -/
inductive Role where
  /-- As one field, by the codec of its type. -/
  | field
  /-- As the fields of the structure `name`, each by the codec of its type. -/
  | struct (name : Name) (fields : Array Name)
  /-- Not at all: a proof the decoder decides. -/
  | decided
  /-- Not at all: the equation binder at position `eq` gives it. -/
  | solved (eq : Nat)
  /-- Not at all: an equation that gives the binder at position `var`, proved by `rfl`. -/
  | equation (var : Nat)
  deriving Inhabited

/-- One binder of a constructor in its layout. -/
structure Binder where
  /-- The binder's name in the declaration of `Op`. -/
  name : Name
  /-- How it is written. -/
  role : Role
  /-- Whether the record leaves it out at its default. -/
  optional : Bool := false
  deriving Inhabited

/-- The fields a binder takes in a record. -/
def Binder.width (b : Binder) : Nat :=
  match b.role with
  | .struct _ fs => fs.size
  | .field => 1
  | _ => 0

end Op.Layout

/-- The layout of one constructor of `Op`: its binders and the order in which the record writes
the written ones. -/
structure Op.Layout where
  /-- The constructor. -/
  ctor : Name
  /-- Its binders, in binder order. -/
  binders : Array Op.Layout.Binder
  /-- The positions of the written binders, in record order: the required ones, then the optional
  ones. -/
  record : Array Nat
  deriving Inhabited

namespace Op.Layout

/-- The written binders that every record holds, in record order. -/
def required (l : Op.Layout) : Array Nat := l.record.filter fun i => !l.binders[i]!.optional

/-- The optional binders, in record order. -/
def optionals (l : Op.Layout) : Array Nat := l.record.filter fun i => l.binders[i]!.optional

/-- The number of fields of the required binders. -/
def width (l : Op.Layout) : Nat := l.required.foldl (fun n i => n + l.binders[i]!.width) 0

/-- The codec of a binder type: `Codec.shape` and `Codec.shapes` for the types `Shape` and
`List Shape` as written, since `Shape` abbreviates `List Nat`, and its `Codec` instance
otherwise. -/
def codec? (type : Expr) : MetaM (Option Expr) := do
  if type.isConstOf ``TorchLean.Shape then return some (Lean.mkConst ``Op.Wire.Codec.shape)
  if type.isAppOfArity ``List 1 && type.appArg!.isConstOf ``TorchLean.Shape then
    return some (Lean.mkConst ``Op.Wire.Codec.shapes)
  synthInstance? (← mkAppM ``Op.Wire.Codec #[type])

/-- The codec of a binder type, or an error naming it. -/
def codec (type : Expr) : MetaM Expr := do
  let some c ← codec? type | throwError "op schema: no wire codec for the type {type}"
  pure c

/-- The field of `x : type`. -/
def write (type x : Expr) : MetaM Expr :=
  return mkApp3 (Lean.mkConst ``Op.Wire.Codec.write) type (← codec type) x

/-- The value of type `type` read from the field `w`. -/
def read (type w : Expr) : MetaM Expr :=
  return mkApp3 (Lean.mkConst ``Op.Wire.Codec.read) type (← codec type) w

/-- The layout of the constructor `c` of `Op`, from its declaration and `overrides`. -/
def ofCtor (c : Name) : MetaM Op.Layout := do
  let info ← getConstInfoCtor c
  let short := c.lastComponentAsString
  let given := (overrides.find? (·.ctor == short)).getD { ctor := short }
  forallTelescope info.type fun xs _ => do
    let names ← xs.mapM fun x => return (← x.fvarId!.getDecl).userName
    let mut solvedBy : Std.HashMap Nat Nat := {}
    let mut solves : Std.HashMap Nat Nat := {}
    for name in given.solved do
      let some i := names.idxOf? name | throwError "op schema: {c} has no binder {name}"
      let some (_, lhs, _) := (← inferType xs[i]!).cleanupAnnotations.eq?
        | throwError "op schema: the binder {name} of {c} is not an equation"
      let some j := xs.idxOf? lhs
        | throwError "op schema: the equation {name} of {c} does not give a binder"
      solvedBy := solvedBy.insert j i
      solves := solves.insert i j
    let mut binders : Array Binder := #[]
    for i in [0:xs.size] do
      let type := (← inferType xs[i]!).cleanupAnnotations
      let role ← do
        if let some e := solvedBy[i]? then pure (Role.solved e)
        else if let some j := solves[i]? then pure (Role.equation j)
        else if (← isProp type) then pure .decided
        else if (← codec? type).isSome then pure .field
        else
          let .const s _ := (← whnfR type).getAppFn
            | throwError "op schema: no wire codec for {names[i]!} : {type} of {c}"
          unless isStructure (← getEnv) s do
            throwError "op schema: no wire codec for {names[i]!} : {type} of {c}"
          pure (.struct s (getStructureFields (← getEnv) s))
      let orderSite := type.isConstOf ``TorchLean.Tensor.ReduceOrder &&
        !requiredOrderSites.contains short
      binders := binders.push
        { name := names[i]!, role, optional := given.optional.contains names[i]! || orderSite }
    let written := (Array.range xs.size).filter fun i => binders[i]!.width > 0
    let record ← if given.order.isEmpty then pure written else
      given.order.toArray.mapM fun name => do
        let some i := names.idxOf? name | throwError "op schema: {c} has no binder {name}"
        pure i
    unless record.toList.isPerm written.toList do
      throwError "op schema: the record order of {c} does not list its written binders once each"
    let layout : Op.Layout := { ctor := c, binders, record }
    let kinds := layout.record.map fun i => layout.binders[i]!.optional
    unless kinds.toList == (kinds.toList.filter (!·)) ++ (kinds.toList.filter id) do
      throwError "op schema: the optional binders of {c} must come last in its record"
    let optional := (Array.range xs.size).filter fun i => binders[i]!.optional
    unless optional == layout.optionals do
      throwError "op schema: the optional binders of {c} must be in binder order"
    for i in optional do
      unless (← inferType xs[i]!).isOptParam do
        throwError "op schema: the optional binder {names[i]!} of {c} has no default"
    pure layout

/-- The default of the binder at `i` of the constructor `c`, which mentions no other binder. -/
def binderDefault (c : Name) (i : Nat) : MetaM Expr := do
  forallTelescope (← getConstInfoCtor c).type fun xs _ => do
    let some d := (← inferType xs[i]!).getOptParamDefault?
      | throwError "op schema: the binder {i} of {c} has no default"
    if d.hasFVar then throwError "op schema: the default of the binder {i} of {c} uses binders"
    pure d

/-- The fields of the required binders of the record of `l` at the binder values `xs`, in record
order, and the list of the fields of its optional binders. -/
def encodeParts (l : Op.Layout) (xs : Array Expr) : MetaM (Array Expr × Expr) := do
  let field := Lean.mkConst ``Op.Wire.Field
  let mut tail := mkApp (Lean.mkConst ``List.nil [0]) field
  for i in l.optionals.reverse do
    let type := (← inferType xs[i]!).cleanupAnnotations
    tail ← mkAppOptM ``Op.Wire.writeOptional
      #[type, ← codec type, none, xs[i]!, ← binderDefault l.ctor i, tail]
  let mut fields := #[]
  for i in l.required do
    match l.binders[i]!.role with
    | .struct _ fs =>
      for f in fs do
        let p ← mkProjection xs[i]! f
        fields := fields.push (← write ((← inferType p).cleanupAnnotations) p)
    | _ => fields := fields.push (← write ((← inferType xs[i]!).cleanupAnnotations) xs[i]!)
  pure (fields, tail)

/-- The record of the constructor of `l` at the binder values `xs`. -/
def encode (l : Op.Layout) (xs : Array Expr) : MetaM Expr := do
  let (fields, tail) ← encodeParts l xs
  let list := fields.foldr
    (fun f acc => mkApp3 (Lean.mkConst ``List.cons [0]) (Lean.mkConst ``Op.Wire.Field) f acc) tail
  mkAppM ``Op.Wire.mk #[Lean.mkConst ``Op.Wire.formatVersion,
    mkStrLit l.ctor.lastComponentAsString, list]

/-- `⟨ins, outs, op⟩ : Σ ins outs, Op ins outs` for `op : Op ins outs`. -/
def erase (op : Expr) : MetaM Expr := do
  let type ← whnfR (← inferType op)
  let ins := type.appFn!.appArg!
  let outs := type.appArg!
  let ports := mkApp (Lean.mkConst ``List [0]) (Lean.mkConst ``TorchLean.Port)
  let opType (i o : Expr) := mkApp2 (Lean.mkConst ``TorchLean.Op) i o
  let inner := mkLambda `outs .default ports (opType ins (.bvar 0))
  let outer := mkLambda `ins .default ports
    (mkApp2 (Lean.mkConst ``Sigma [0, 0]) ports (mkLambda `outs .default ports
      (opType (.bvar 1) (.bvar 0))))
  return mkApp4 (Lean.mkConst ``Sigma.mk [0, 0]) ports outer ins
    (mkApp4 (Lean.mkConst ``Sigma.mk [0, 0]) ports inner outs op)

/-- The operator of the layout `l` read from the fields `ws` of its required binders and, when it
has optional binders, the list `tail?` of the fields after them: each binder in binder order. -/
partial def decode (l : Op.Layout) (ws : Array Expr) (tail? : Option Expr) : MetaM Expr := do
  let mut slots : Std.HashMap Nat Nat := {}
  let mut p := 0
  for i in l.required do
    slots := slots.insert i p
    p := p + l.binders[i]!.width
  let slot := slots
  let rec go (i : Nat) (type : Expr) (vals : Array Expr) (tail : Option Expr) : MetaM Expr := do
    let some b := l.binders[i]? | do
      let erased ← erase (mkAppN (Lean.mkConst l.ctor) vals)
      match tail with
      | some t =>
        mkAppOptM ``cond #[none, ← mkAppM ``List.isEmpty #[t], ← mkAppM ``Option.some #[erased],
          ← mkAppOptM ``Option.none #[← inferType erased]]
      | none => mkAppM ``Option.some #[erased]
    let .forallE _ declared body _ := type | throwError "op schema: the binders of {l.ctor}"
    let dom := declared.cleanupAnnotations
    let next (v : Expr) (tail : Option Expr) : MetaM Expr :=
      go (i + 1) (body.instantiate1 v) (vals.push v) tail
    match b.role with
    | .solved e =>
      let v ← forallBoundedTelescope type (some (e - i + 1)) fun ys _ => do
        let some (_, _, rhs) := (← inferType ys[e - i]!).cleanupAnnotations.eq?
          | throwError "op schema: the equation of {b.name} of {l.ctor}"
        if ys.any (rhs.containsFVar ·.fvarId!) then
          throwError "op schema: the equation of {b.name} of {l.ctor} uses later binders"
        pure rhs
      next v tail
    | .equation _ =>
      let some (_, lhs, _) := dom.eq? | throwError "op schema: the equation {b.name} of {l.ctor}"
      next (← mkEqRefl lhs) tail
    | .decided =>
      let decide ← mkAppOptM ``Op.Wire.prop? #[dom, none]
      withLocalDeclD b.name (← mkAppM ``PLift #[dom]) fun h => do
        let rest ← next (← mkAppM ``PLift.down #[h]) tail
        mkAppM ``Option.bind #[decide, ← mkLambdaFVars #[h] rest]
    | .field =>
      if b.optional then
        let some t := tail | throwError "op schema: {l.ctor} has no optional fields"
        let some d := declared.getOptParamDefault? | throwError "op schema: {b.name} of {l.ctor}"
        let get ← mkAppOptM ``Op.Wire.readOptional #[dom, ← codec dom, d, t]
        let pair ← mkAppM ``Prod
          #[dom, mkApp (Lean.mkConst ``List [0]) (Lean.mkConst ``Op.Wire.Field)]
        withLocalDeclD b.name pair fun q => do
          let rest ← next (← mkAppM ``Prod.fst #[q]) (some (← mkAppM ``Prod.snd #[q]))
          mkAppM ``Option.bind #[get, ← mkLambdaFVars #[q] rest]
      else
        let get ← read dom ws[slot[i]!]!
        withLocalDeclD b.name dom fun x => do
          mkAppM ``Option.bind #[get, ← mkLambdaFVars #[x] (← next x tail)]
    | .struct s fs =>
      let structType ← whnfR dom
      let mk := mkAppN (Lean.mkConst (getStructureCtor (← getEnv) s).name
        structType.getAppFn.constLevels!) structType.getAppArgs
      let base := slot[i]!
      let rec fields (k : Nat) (fieldType : Expr) (fvals : Array Expr) : MetaM Expr := do
        if h : k < fs.size then
          let .forallE _ fdom fbody _ := fieldType | throwError "op schema: the fields of {s}"
          let fdom := fdom.cleanupAnnotations
          let get ← read fdom ws[base + k]!
          withLocalDeclD fs[k] fdom fun y => do
            let rest ← fields (k + 1) (fbody.instantiate1 y) (fvals.push y)
            mkAppM ``Option.bind #[get, ← mkLambdaFVars #[y] rest]
        else next (mkAppN mk fvals) tail
      fields 0 (← inferType mk) #[]
  go 0 (← getConstInfoCtor l.ctor).type #[] tail?

/-- `encode_arm% c x₀ … xₙ` is the record of `Op.c x₀ … xₙ`, all binders given. -/
syntax (name := encodeArm) "encode_arm% " ident term:max* : term

/-- `decode_arm% c w₀ … wₖ` is the operator `Op.c` read from the fields `w₀ …` of its required
binders. When `c` has optional binders, the last argument is the list of the fields after them. -/
syntax (name := decodeArm) "decode_arm% " ident term:max* : term

/-- Elaborates `encode_arm%`. -/
@[term_elab encodeArm] def elabEncodeArm : TermElab := fun stx _ => do
  let xs ← stx[2].getArgs.mapM (elabTerm · none)
  encode (← ofCtor (``TorchLean.Op ++ stx[1].getId)) xs

/-- Elaborates `decode_arm%`. -/
@[term_elab decodeArm] def elabDecodeArm : TermElab := fun stx _ => do
  let l ← ofCtor (``TorchLean.Op ++ stx[1].getId)
  let args ← stx[2].getArgs.mapM (elabTerm · none)
  if l.optionals.isEmpty then decode l args none else decode l args.pop (some args.back!)

/-- `op_encode%` is the encoder of `Op`: one arm per constructor, `encode_arm%` of its binders. -/
elab "op_encode%" : term <= expected => do
  let alts ← (← getConstInfoInduct ``TorchLean.Op).ctors.toArray.mapM fun c => do
    let n ← forallTelescope (← getConstInfoCtor c).type fun xs _ => pure xs.size
    let xs := (Array.range n).map fun i => mkIdent (.mkSimple s!"x{i}")
    let short := mkIdent (.mkSimple c.lastComponentAsString)
    `(Lean.Parser.Term.matchAltExpr| | ⟨_, _, @$(mkIdent c) $xs*⟩ => encode_arm% $short $xs*)
  elabTermEnsuringType (← `(fun $alts:matchAlt*)) expected

/-- `op_decode% tag fields` is the decoder of `Op` at a record's tag and fields: one arm per tag,
`decode_arm%` of its fields, and `none` at an unknown tag or a field list of another length. -/
elab "op_decode% " tag:term:max fields:term:max : term <= expected => do
  let alts ← (← getConstInfoInduct ``TorchLean.Op).ctors.toArray.mapM fun c => do
    let l ← ofCtor c
    let ws := (Array.range l.width).map fun i => mkIdent (.mkSimple s!"w{i}")
    let short := mkIdent (.mkSimple c.lastComponentAsString)
    let tag := Syntax.mkStrLit c.lastComponentAsString
    if l.optionals.isEmpty then
      `(Lean.Parser.Term.matchAltExpr| | $tag, [$ws,*] => decode_arm% $short $ws*)
    else
      let rest := mkIdent `rest
      let pattern ← ws.foldrM (fun w acc => `($w :: $acc)) (rest : Term)
      `(Lean.Parser.Term.matchAltExpr| | $tag, $pattern => decode_arm% $short $ws* $rest)
  elabTermEnsuringType (← `(match $tag:term, $fields:term with $alts:matchAlt* | _, _ => none))
    expected

/-- The kind of the fields of `type`, from its codec, as a closed term. -/
def kind (type : Expr) : MetaM Expr := do
  let k ← whnfD (mkApp2 (Lean.mkConst ``Op.Wire.Codec.kind) type (← codec type))
  let k ← if k.isAppOfArity ``Option.some 2 then
      mkAppM ``Option.some #[← whnfD k.appArg!] else pure k
  if k.hasFVar then throwError "op schema: the field kind of {type} depends on binders"
  pure k

/-- The schema of the constructor of `l` (`Op.Schema`), as a term. -/
def schema (l : Op.Layout) : MetaM Expr := do
  forallTelescope (← getConstInfoCtor l.ctor).type fun xs op => do
    let mk (name : String) (type : Expr) (default : Option Expr) (optional : Bool) :
        MetaM Expr := do
      let default ← match default with
        | some d => do mkAppM ``Option.some #[← write type d]
        | none => mkAppOptM ``Option.none #[Lean.mkConst ``Op.Wire.Field]
      mkAppM ``Op.Schema.Field.mk #[mkStrLit name, ← kind type, default, toExpr optional]
    let mut fields := #[]
    for i in l.record do
      let b := l.binders[i]!
      let type := (← inferType xs[i]!).cleanupAnnotations
      match b.role with
      | .struct _ fs =>
        for f in fs do
          let fieldType := (← inferType (← mkProjection xs[i]! f)).cleanupAnnotations
          fields := fields.push (← mk s!"{b.name}.{f}" fieldType none false)
      | _ =>
        let d := (← inferType xs[i]!).getOptParamDefault?
        let d := d.filter (!·.hasFVar)
        fields := fields.push (← mk b.name.toString type d b.optional)
    let print (e : Expr) : MetaM Expr := return mkStrLit ((← ppExpr e).pretty 1000)
    let mut decides := #[]
    let mut solves := #[]
    for i in [0:xs.size] do
      match l.binders[i]!.role with
      | .decided => decides := decides.push (← print (← inferType xs[i]!))
      | .equation _ => solves := solves.push (← print (← inferType xs[i]!))
      | _ => pure ()
    let string := Lean.mkConst ``String
    let opType ← whnfR op
    mkAppM ``Op.Schema.mk #[mkStrLit l.ctor.lastComponentAsString,
      ← mkListLit (Lean.mkConst ``Op.Schema.Field) fields.toList,
      ← mkListLit string decides.toList, ← mkListLit string solves.toList,
      ← print opType.appFn!.appArg!, ← print opType.appArg!]

/-- `op_schema%` is the schema of every constructor of `Op`, in declaration order. -/
elab "op_schema%" : term => do
  let entries ← (← getConstInfoInduct ``TorchLean.Op).ctors.mapM fun c => do schema (← ofCtor c)
  mkListLit (Lean.mkConst ``Op.Schema) entries

end Op.Layout

namespace Op.Wire

open Lean.Elab.Tactic in
/-- `wire_unfold` turns the goal `Op.decode (Op.encode ⟨_, _, Op.c x₀ …⟩) = rhs`, after `cases` on
the operator, into the decoder's reading of the encoder's fields of `Op.c` (`decode_arm%` at the
fields `encode_arm%` writes), once the equation binders that give other binders are substituted.
The kernel checks the step. -/
elab "wire_unfold" : tactic => withMainContext do
  let operator (goal : MVarId) : MetaM Expr := do
    let some (_, lhs, _) := (← instantiateMVars (← goal.getType)).eq?
      | throwError "wire_unfold: the goal is not an equation"
    pure lhs.appArg!.appArg!.appArg!.appArg!
  let mut goal ← getMainGoal
  let op ← operator goal
  let l ← Op.Layout.ofCtor op.getAppFn.constName!
  for i in [0:l.binders.size] do
    if let .equation _ := l.binders[i]!.role then
      goal ← subst goal op.getAppArgs[i]!.fvarId!
  goal.withContext do
    let some (_, _, rhs) := (← instantiateMVars (← goal.getType)).eq? | throwError "wire_unfold"
    let (fields, tail) ← Op.Layout.encodeParts l (← operator goal).getAppArgs
    let body ← Op.Layout.decode l fields (if l.optionals.isEmpty then none else some tail)
    replaceMainGoal [← goal.replaceTargetDefEq (← mkEq body rhs)]

end Op.Wire

end TorchLean

end

@[expose] public section

namespace TorchLean

/-- The schema of every constructor of `Op`, in declaration order, from the same analysis of the
declaration (`Op.Layout.ofCtor`) as `Op.encode` and `Op.decode`. -/
def Op.schema : List Op.Schema := op_schema%

open Op.Wire in
/-- The wire record of an erased operator: the format version, the constructor's name as its tag,
and the fields of its layout (`Op.Layout.ofCtor`), each binder's by the codec of its type. -/
def Op.encode : (Σ ins outs, Op ins outs) → Op.Wire := op_encode%

open Op.Wire in
/-- The erased operator of a wire record of version `Op.Wire.formatVersion` whose tag is known and
whose fields are the tag's, in order. Each field must be one the codec of its binder reads back (an
axis below the rank, a numeric element on an arithmetic operator), each proof binder must hold, and
`Op.check` checks further attributes, such as the positive width of an index adapter. -/
def Op.decode (wire : Op.Wire) : Option (Σ ins outs, Op ins outs) :=
  if wire.version = Op.Wire.formatVersion then op_decode% wire.tag wire.fields else none

/-- The tag of every operator's wire record is `Op.tag`: for every constructor and every value of
its shapes and attributes. -/
theorem Op.encode_tag {ins outs : List Port} (op : Op ins outs) :
    (Op.encode ⟨ins, outs, op⟩).tag = op.tag := by
  cases op <;> rfl

end TorchLean
