/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Cert
public meta import Lean.Elab.Command
public meta import FloatLib.Util.Declaration

/-!
# Generated certificates of the pointwise operators and their companions

Four commands declare theorems whose statement the operator fixes, one entry per operator.

`pointwise_certs` declares `derivative` certificates of operators that act entry by entry. The
entry `| name binders : op inputs, d := law` states, for the operator `op` at `inputs` (one term,
or a tuple `(x, y, …)` of all its inputs), that the slope map `Tensor.slopeCLM d` is the
derivative of the real forward in the first input at that input, and that the stored backward of
the cotangent `δ`, a binder of the theorem, is its adjoint:

```
pointwise_certs
  | exp_backward_eq_adjoint (x δ : Tensor ℝ s) : Op.exp (s := s) x, fun c => Real.exp (x c) :=
      fun c => Real.hasDerivAt_exp (x c) using Tensor.exp
```

`at y` makes the input `y` vary instead. Two slopes `d₀, d₁` make two inputs vary jointly, on the
L2 product of their tensors, with derivative `(slopeCLM d₀).comp fst + (slopeCLM d₁).comp snd`.
The law is the scalar derivative at every entry, `∀ c, HasDerivAt (f c) (d c) (x c)`, or
`∀ c, HasFDerivAt (f c) (d₀ c • fst + d₁ c • snd) (x c, y c)` for two inputs, and fixes the
scalar function `f`. The proof is `Op.pointwise_backward_eq_adjoint` (or
`pointwise₂_backward_eq_adjoint`) from the law and the entry facts: the forward at each entry is
`f`, and the backward at each entry is the slope times the cotangent. For them the statement is
written again with the rule as `Option.get (some _) Option.isSome_some`, which a type ascription
checks by unfolding `Op.rule?`, and reduced to the operator's arm (`dsimp only`, and `delta
Option.get` where `dsimp` leaves an `Option.get` applied to arguments). `simp` and `rw` cannot do
that step: the statements' proofs `rfl` that the rule is `some` have their type only after
`Op.rule?` unfolds, and the arms read their ports with projections that type-check only after
`Port.Values` unfolds. Each entry fact is then closed by `simp only` with the entry lemmas of
`Tensor.map`, `Tensor.zipWith`, `Tensor.zipWith3` and `Tensor.full`, the arithmetic of tensors and
the names after `using`, and then by `rfl` or `ring1`. `with` gives the entry facts' proofs
instead, forward first, then one backward fact per varying input, `_` for the default. `from
proof` proves the whole statement, as a corollary does. The theorem is registered with `op_cert
<operator> derivative`, with the varying positions when the operator has other inputs.

`jvp_adjoints` declares `algebraic` certificates of forward-mode rules. The entry
`| name binders : op inputs tangents δ, d` states that `jvp?` at the inputs and the tangents,
paired with `δ`, is the sum of each tangent paired with its pullback of `δ`. For one input it is
proved by `Op.dot_slope_comm` from the slopes `d`, with the entry facts as for `pointwise_certs`
(`using`, `with`); otherwise by `from proof`.

`smooth_ops` declares `name : op.Smooth` from the operator's `derivative` certificate. The entry
`| name binders : op inputs := cert` gives `cert` as a function of the cotangent that applies the
certificate at the inputs; it is read through `Op.Rule.HasPullbackAt.of_cert_nested` on the nested
L2 product of the value inputs, as `DifferentiableAt` or `HasFDerivAt` as the certificate states.

`dual_tangents binders for c₁ c₂ … using lemmas` declares `Op.dualTangent_c` for each constructor
`Op.c`, at the binders' variables as the arguments of those names: the rule at the dual scalar
`Dual α` computes the forward-mode rule at `α` (`Op.Rule.DualTangent`), by comparing one entry of
the two sides with `simp` and `lemmas`.

An entry without a documentation comment gets the one of its family. The theorems are declared in
the order of the entries, so they are registered in that order.
-/

public meta section

namespace TorchLean.Op.Generate

open Lean Meta Elab Term Command

/-! ## Syntax -/

/-- The law of a `pointwise_certs` or `jvp_adjoints` entry: the scalar law (for `jvp_adjoints`
nothing), the definitions that the entry facts unfold, and proofs of the entry facts. -/
syntax certLaw := (" := " term)? (" using " ident,+)? (" with " term,+)?

/-- A proof of the whole statement of an entry. -/
syntax certFrom := " from " term

/-- An entry of `pointwise_certs`. See the module documentation. -/
syntax pointwiseCert := ppLine atomic((docComment)? "| ") ident (ppSpace bracketedBinder)* " : "
  term (" at " ident)? (", " term)+ (certFrom <|> certLaw)

/-- Declare `derivative` certificates of pointwise operators, one per entry: the slope map is the
derivative of the real forward and the stored backward its adjoint. See the module
documentation. -/
syntax (name := pointwiseCerts) "pointwise_certs" pointwiseCert+ : command

/-- An entry of `jvp_adjoints`. See the module documentation. -/
syntax jvpAdjoint := ppLine atomic((docComment)? "| ") ident (ppSpace bracketedBinder)* " : "
  term (", " term)? (certFrom <|> certLaw)

/-- Declare the `algebraic` certificates of the forward-mode rules of operators: `jvp?` is
adjoint to the pullback. See the module documentation. -/
syntax (name := jvpAdjoints) "jvp_adjoints" jvpAdjoint+ : command

/-- An entry of `smooth_ops`. See the module documentation. -/
syntax smoothOp := ppLine atomic((docComment)? "| ") ident (ppSpace bracketedBinder)* " : "
  term " := " term

/-- Declare that operators are smooth over `ℝ` (`Op.Smooth`), each from its `derivative`
certificate. See the module documentation. -/
syntax (name := smoothOps) "smooth_ops" smoothOp+ : command

/-- Declare `Op.dualTangent_c` for each constructor `Op.c` after `for`: the rule at `Dual α`
computes the forward-mode rule at `α`. See the module documentation. -/
syntax (name := dualTangents) "dual_tangents" (ppSpace bracketedBinder)* " for" (ppSpace ident)+
  " using " ident,+ : command

/-! ## Reading entries -/

/-- The operator and its last `n` explicit arguments, in `op a₁ … aₙ`. -/
def splitArgs (app : Term) (n : Nat) : CommandElabM (Term × Array Term) := do
  unless app.raw.isOfKind ``Parser.Term.app do
    throwErrorAt app "expected an operator applied to {n} argument(s)"
  let fn : Term := ⟨app.raw[0]⟩
  let args := app.raw[1].getArgs
  unless n ≤ args.size do
    throwErrorAt app "expected an operator applied to {n} argument(s)"
  let last := args.extract (args.size - n) args.size
  for a in last do
    if a.isOfKind ``Parser.Term.namedArgument || a.isOfKind ``Parser.Term.ellipsis then
      throwErrorAt a "expected an explicit argument"
  let rest := args.extract 0 (args.size - n)
  let op : Term := if rest.isEmpty then fn else ⟨mkNode ``Parser.Term.app #[fn, mkNullNode rest]⟩
  return (op, last.map (⟨·⟩))

/-- The terms of a tuple `(a, b, …)`, or the term itself. -/
def tupleItems (t : Term) : Array Term :=
  match t with
  | `(($a, $bs,*)) => #[a] ++ bs.getElems
  | `(($a)) => #[a]
  | _ => #[t]

/-- The tuple `(a₁, …, aₙ, ())` of the ports of a rule. -/
def portTuple (xs : Array Term) : CommandElabM Term := do
  let unit ← `(())
  let xs := xs.push unit
  if h : 1 < xs.size then
    let rest := xs.extract 1 xs.size
    `(($(xs[0]), $rest,*))
  else
    return unit

/-- Component `i` of a tuple of ports: `(t).1`, `(t).2.1`, … -/
def component (t : Term) (i : Nat) : CommandElabM Term := do
  let mut e := t
  for _ in [0:i] do
    e ← `(($e).2)
  `(($e).1)

/-- The variables that the binder `binder` declares, with its type, none for an instance
binder. -/
def binderVariables (binder : TSyntax ``Parser.Term.bracketedBinder) : Array (Ident × Term) :=
  if binder.raw.isOfKind ``Parser.Term.explicitBinder ||
      binder.raw.isOfKind ``Parser.Term.implicitBinder ||
      binder.raw.isOfKind ``Parser.Term.strictImplicitBinder then
    let type : Term := ⟨binder.raw[2][1]⟩
    binder.raw[1].getArgs.filterMap fun x => if x.isIdent then some (⟨x⟩, type) else none
  else #[]

/-- The type of the variable `x` in `binders`. -/
def typeOf (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) (x : Term) :
    CommandElabM Term := do
  let some name := (if x.raw.isIdent then some x.raw.getId else none)
    | throwErrorAt x "expected a variable of the binders"
  let some (_, type) := (binders.flatMap binderVariables).find? (·.1.getId == name)
    | throwErrorAt x "{name} is not a variable of the binders"
  return type

/-- Whether `binders` declare a variable named `name`. -/
def declares (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) (name : Name) : Bool :=
  (binders.flatMap binderVariables).any (·.1.getId == name)

/-- The constructor of `TorchLean.Op` that the operator `op` applies, and its name without the
namespace `TorchLean.Op`. -/
def constructorOf (op : Term) : CommandElabM (Name × String) := do
  let head := if op.raw.isOfKind ``Parser.Term.app then op.raw[0] else op.raw
  let head := if head.isOfKind ``Parser.Term.explicit then head[1] else head
  unless head.isIdent do throwErrorAt op "name the operator by its constructor"
  let ctor ← liftCoreM <| realizeGlobalConstNoOverload head
  let some (.ctorInfo info) := (← getEnv).find? ctor
    | throwErrorAt op "{ctor} is not a constructor"
  unless info.induct == ``TorchLean.Op do throwErrorAt op "{ctor} is not an operator"
  return (ctor, ctor.replacePrefix ``TorchLean.Op .anonymous |>.toString)

/-- Whether each input port of the operator `op`, elaborated under `binders`, is a value port, and
the number of its output ports. Both port lists must reduce to literal lists. -/
def portsOf (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) (op : Term) :
    CommandElabM (Array Bool × Nat) :=
  runTermElabM fun _ => Term.elabBinders binders fun _ => do
    let e ← Term.elabTermAndSynthesize op none
    let type ← whnf (← inferType e)
    unless type.isAppOfArity ``TorchLean.Op 2 do
      throwErrorAt op "{e} is not an operator: its type is {type}"
    let some ins ← TorchLean.Op.literalPorts type.appFn!.appArg!
      | throwErrorAt op "the input ports of {e} are not a literal list"
    let some outs ← TorchLean.Op.literalPorts type.appArg!
      | throwErrorAt op "the output ports of {e} are not a literal list"
    let values ← ins.toArray.mapM fun p => return (← TorchLean.Op.DerivCheck.portKind p).1
    return (values, outs.length)

/-- The documentation comment of an entry, or `default` as one. -/
def docOr (doc? : Option (TSyntax ``Parser.Command.docComment)) (default : String) :
    TSyntax ``Parser.Command.docComment :=
  doc?.getD (FloatLib.Floats.ExecFloat.generatedDoc s!" {default} ")

/-! ## Proofs of the entry facts -/

/-- The rule of `op` at the reals, as the statements write it: `(op.rule? (α := ℝ)).get rfl`. -/
def ruleOf (op : Term) : CommandElabM Term :=
  `((($op).rule? (α := Real) |>.get rfl))

/-- A term `t` as `Option.get (some _) Option.isSome_some`, of the type of `t`, for an `Option.get`
whose option unfolds to `some`. Unified with `t`, the hole becomes the value, and the proof has the
type that `Option.get_some` asks for: the statements' own proofs `rfl` that an option is `some`
have their type only after `Op.rule?` unfolds, so `simp` and `dsimp`, which match at reducible
transparency, cannot rewrite those. -/
def unfoldedGet (t : Term) : CommandElabM Term :=
  `((Option.get (some _) Option.isSome_some : type_of% $t))

/-- The rule of `op` as `unfoldedGet`, which unifies with `ruleOf op` by unfolding to the operator's
arm. -/
def armOf (op : Term) : CommandElabM Term := do
  unfoldedGet (← ruleOf op)

set_option hygiene false in
/-- A proof of a statement about `ruleOf op`: `(by tac : statement)`, where `statement` is the same
statement with the rule written as `armOf op`, so the type ascription unfolds `Op.rule?` to the
operator's arm without recording the arm in the proof. `tac` reduces the arm (`dsimp only` with
`Option.get_some`; `delta Option.get` for an `Option.get` applied to arguments, which `dsimp`
leaves), runs `refine proof`, and closes each entry fact it leaves by `simp only` with the entry
lemmas of the tensor operations, the arithmetic of tensors and `extras`, then by `rfl` or `ring1`;
a fact left open is an error that says how to close it. `simp` and `rw` cannot do the reduction:
the arms read their ports with projections that type-check only after `Port.Values` unfolds. -/
def proveWithArm (statement : Term) (proof : Term) (extras : Array Ident) : CommandElabM Term := do
  let extras ← extras.mapM fun e => `(Lean.Parser.Tactic.simpLemma| $e:ident)
  `((by
      dsimp only [Option.get_some]
      try delta Option.get
      try dsimp only
      refine $proof
      all_goals (try simp only [TorchLean.Tensor.map_apply, TorchLean.Tensor.zipWith_apply,
        TorchLean.Tensor.zipWith3_apply, TorchLean.Tensor.full_apply, TorchLean.Tensor.add_def,
        TorchLean.Tensor.sub_def, TorchLean.Tensor.mul_def, TorchLean.Tensor.div_def, $extras,*])
      all_goals first
        | rfl
        | ring1
        | fail "this entry fact is left open: name the definitions it unfolds after `using`, or \
            prove it after `with`" : $statement))

/-- The law, the extra definitions and the proofs of the entry facts of a `certLaw`, or the proof
of a `certFrom`. -/
inductive Tail where
  /-- The scalar law, the names that the entry facts unfold, and proofs of the entry facts. -/
  | law (law? : Option Term) (extras : Array Ident) (facts : Array Term)
  /-- A proof of the whole statement. -/
  | proof (proof : Term)

/-- The part after the keyword of an optional `(" keyword " p)?`, whose node holds both. -/
def keyed? (stx : Syntax) : Option Syntax :=
  if stx.getNumArgs == 2 then some stx[1] else none

/-- Read the tail of an entry. -/
def readTail (stx : Syntax) : CommandElabM Tail := do
  if stx.isOfKind ``certFrom then return .proof ⟨stx[1]⟩
  let law? := (keyed? stx[0]).map (⟨·⟩)
  let extras := ((keyed? stx[1]).map (·.getSepArgs.map (⟨·⟩))).getD #[]
  let facts := ((keyed? stx[2]).map (·.getSepArgs.map (⟨·⟩))).getD #[]
  return .law law? extras facts

/-- The proof of entry fact `i`: the one given after `with`, unless that is `_`, or `default`. -/
def fact (facts : Array Term) (i : Nat) (default : Term) : Term :=
  match facts[i]? with
  | some t => if t.raw.isOfKind ``Parser.Term.hole then default else t
  | none => default

/-! ## `pointwise_certs` -/

set_option hygiene false in
/-- The statement of a `pointwise_certs` entry about the rule `rule` (`ruleOf` or `armOf` of the
operator): at the inputs `inputs`, with the varying inputs from `first`, one per slope, the
cotangent `δ` with `()` at the `outputs - 1` other outputs, and the bound variable `v` of a
function of one input. -/
def certStatement (binders : Array (TSyntax ``Parser.Term.bracketedBinder)) (rule : Term)
    (inputs slopes : Array Term) (first outputs : Nat) (v : Ident) : CommandElabM Term := do
  let δ := mkIdent `δ
  let cotangent ← portTuple (#[(δ : Term)] ++ (Array.replicate (outputs - 1) (← `(()))))
  let backward ← `(($rule).backward $(← portTuple inputs) $cotangent)
  if slopes.size == 1 then
    let x := inputs[first]!
    let forward ← `(fun $v => (($rule).forward $(← portTuple (inputs.set! first v))).1)
    `(HasFDerivAt $forward (TorchLean.Tensor.slopeCLM $(slopes[0]!)) $x ∧
      $(← component backward first) = (fderiv Real $forward $x).adjoint $δ)
  else
    let x := inputs[first]!
    let y := inputs[first + 1]!
    let tx ← typeOf binders x
    let ty ← typeOf binders y
    let point ← `(WithLp.toLp 2 ($x, $y))
    let pinputs := (inputs.set! first (mkIdent `p.fst)).set! (first + 1) (mkIdent `p.snd)
    let forward ← `(fun $(mkIdent `p) : WithLp 2 ($tx × $ty) =>
      (($rule).forward $(← portTuple pinputs)).1)
    `(HasFDerivAt $forward
        ((TorchLean.Tensor.slopeCLM $(slopes[0]!)).comp (WithLp.fstL 2 Real ($tx) ($ty)) +
          (TorchLean.Tensor.slopeCLM $(slopes[1]!)).comp (WithLp.sndL 2 Real ($tx) ($ty)))
        $point ∧
      WithLp.toLp 2 ($(← component backward first), $(← component backward (first + 1))) =
        (fderiv Real $forward $point).adjoint $δ)

set_option hygiene false in
/-- Declare the certificate of one `pointwise_certs` entry. -/
def declarePointwiseCert (entry : Syntax) : CommandElabM Unit := withRef entry do
  let doc? : Option (TSyntax ``Parser.Command.docComment) := entry[0].getOptional?.map (⟨·⟩)
  let name : Ident := ⟨entry[2]⟩
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := entry[3].getArgs.map (⟨·⟩)
  let (op, inputs) ← splitArgs ⟨entry[5]⟩ 1
  let inputs := tupleItems inputs[0]!
  let slopes : Array Term := entry[7].getArgs.map fun s => ⟨s[1]⟩
  let (ctor, short) ← constructorOf op
  let (_, outputs) ← portsOf binders op
  let first ← match keyed? entry[6] with
    | none => pure 0
    | some v =>
      match inputs.findIdx? fun t => t.raw.isIdent && t.raw.getId == v.getId with
      | some i => pure i
      | none => throwErrorAt v "{v.getId} is not an input"
  unless slopes.size ≤ 2 do throwErrorAt entry[7] "one slope per varying input, at most two"
  unless first + slopes.size ≤ inputs.size do
    throwErrorAt entry[7] "more varying inputs than inputs"
  let positions := if inputs.size == 1 || slopes.size == inputs.size then []
    else (List.range slopes.size).map (first + ·)
  let v := mkIdent (if declares binders `y then `z else `y)
  let statement ← certStatement binders (← ruleOf op) inputs slopes first outputs v
  let x := inputs[first]!
  let δ := mkIdent `δ
  let proof ← match ← readTail entry[8] with
    | .proof p => pure p
    | .law law? extras facts => do
      let some law := law? | throwErrorAt entry[8] "give the law after `:=`, or `from proof`"
      let arm ← certStatement binders (← armOf op) inputs slopes first outputs v
      let open₀ ← `(fun c => ?_)
      if slopes.size == 1 then
        proveWithArm arm (← `(TorchLean.Op.pointwise_backward_eq_adjoint _ _ $(slopes[0]!) $x $δ _
          $(fact facts 0 (← `(fun $v c => ?_))) $law $(fact facts 1 open₀))) extras
      else
        proveWithArm arm (← `(TorchLean.Op.pointwise₂_backward_eq_adjoint _ _ $(slopes[0]!)
          $(slopes[1]!) $x $(inputs[first + 1]!) $δ _ _ $(fact facts 0 (← `(fun p c => ?_))) $law
          $(fact facts 1 open₀) $(fact facts 2 open₀))) extras
  let doc := docOr doc? (if slopes.size == 1 then
      s!"`{short}` has its slope map as derivative, and its pullback is the adjoint of the \
        derivative."
    else
      s!"`{short}` has the sum of the slope maps of its two inputs as derivative on their L2 \
        product, and its pair of pullbacks is the adjoint of the derivative.")
  let positions := positions.toArray.map fun i => Syntax.mkNumLit (toString i)
  elabCommand (← `($doc:docComment
    @[op_cert $(mkIdent ctor):ident derivative $positions*]
    theorem $name $binders* : $statement := $proof))

@[command_elab pointwiseCerts, inherit_doc pointwiseCerts]
def elabPointwiseCerts : CommandElab := fun stx => do
  for entry in stx[1].getArgs do
    declarePointwiseCert entry

/-! ## `jvp_adjoints` -/

set_option hygiene false in
/-- The statement of a `jvp_adjoints` entry about the rule `rule`, with `jvp` its forward-mode
rule: `jvp` at `inputs` and `tangents`, paired with `δ`, is the sum of each tangent paired with its
pullback of `δ`, with `()` at the `outputs - 1` other outputs. -/
def jvpStatement (rule jvp : Term) (inputs tangents : Array Term) (δ : Term) (outputs : Nat) :
    CommandElabM Term := do
  let cotangent ← portTuple (#[δ] ++ (Array.replicate (outputs - 1) (← `(()))))
  let backward ← `($(mkIdent `rule.backward) $(← portTuple inputs) $cotangent)
  let mut rhs ← `(TorchLean.Tensor.dotProduct $(tangents[0]!) $(← component backward 0))
  for i in [1:tangents.size] do
    rhs ← `($rhs + TorchLean.Tensor.dotProduct $(tangents[i]!) $(← component backward i))
  `(let $(mkIdent `rule) := $rule
    TorchLean.Tensor.dotProduct ($jvp $(← portTuple inputs) $(← portTuple tangents)).1 $δ = $rhs)

set_option hygiene false in
/-- Declare the certificate of one `jvp_adjoints` entry. -/
def declareJvpAdjoint (entry : Syntax) : CommandElabM Unit := withRef entry do
  let doc? : Option (TSyntax ``Parser.Command.docComment) := entry[0].getOptional?.map (⟨·⟩)
  let name : Ident := ⟨entry[2]⟩
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := entry[3].getArgs.map (⟨·⟩)
  let (op, args) ← splitArgs ⟨entry[5]⟩ 3
  let inputs := tupleItems args[0]!
  let tangents := tupleItems args[1]!
  let δ := args[2]!
  unless inputs.size == tangents.size do
    throwErrorAt args[1]! "one tangent per input"
  let (ctor, short) ← constructorOf op
  let (_, outputs) ← portsOf binders op
  let jvp ← `(($(mkIdent `rule.jvp?.get) rfl))
  let statement ←
    jvpStatement (← `(($op).rule? (α := Real) |>.get rfl)) jvp inputs tangents δ outputs
  let proof ← match ← readTail entry[7] with
    | .proof p => pure p
    | .law law? extras facts => do
      if let some law := law? then throwErrorAt law "a forward-mode rule takes no law"
      let some slope := (keyed? entry[6]).map (⟨·⟩)
        | throwErrorAt entry[5] "give the slopes after `,`, or `from proof`"
      unless tangents.size == 1 do
        throwErrorAt entry[5] "slopes for one input only; prove the others with `from`"
      let open₀ ← `(fun c => ?_)
      let jvpArm ← unfoldedGet (← `(($(← ruleOf op)).jvp?.get rfl))
      proveWithArm (← jvpStatement (← armOf op) jvpArm inputs tangents δ outputs)
        (← `(TorchLean.Op.dot_slope_comm $slope $(tangents[0]!) $δ _ _ $(fact facts 0 open₀)
          $(fact facts 1 open₀))) extras
  let doc := docOr doc? s!"The forward-mode rule of `{short}` is adjoint to its pullback, at every \
    real input."
  elabCommand (← `($doc:docComment
    @[op_cert $(mkIdent ctor):ident algebraic]
    theorem $name $binders* : $statement := $proof))

@[command_elab jvpAdjoints, inherit_doc jvpAdjoints]
def elabJvpAdjoints : CommandElab := fun stx => do
  for entry in stx[1].getArgs do
    declareJvpAdjoint entry

/-! ## `smooth_ops` -/

/-- Whether the certificate that `cert` applies states the derivative itself
(`HasFDerivAt f D x ∧ …`) rather than `DifferentiableAt ℝ f x ∧ …`. -/
def statesDerivative (cert : Term) : CommandElabM Bool := do
  let body := if cert.raw.isOfKind ``Parser.Term.fun then cert.raw[1][3] else cert.raw
  let head := if body.isOfKind ``Parser.Term.app then body[0] else body
  unless head.isIdent do throwErrorAt cert "apply a certificate by name"
  let c ← liftCoreM <| realizeGlobalConstNoOverload head
  liftTermElabM do
    forallTelescopeReducing (← getConstInfo c).type fun _ body => do
      let some (lhs, _) := body.and? | throwErrorAt cert "{c} is not a certificate `… ∧ …`"
      return lhs.isAppOf ``HasFDerivAt

set_option hygiene false in
/-- Declare one `smooth_ops` entry. -/
def declareSmoothOp (entry : Syntax) : CommandElabM Unit := withRef entry do
  let doc? : Option (TSyntax ``Parser.Command.docComment) := entry[0].getOptional?.map (⟨·⟩)
  let name : Ident := ⟨entry[2]⟩
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := entry[3].getArgs.map (⟨·⟩)
  let (op, inputs) ← splitArgs ⟨entry[5]⟩ 1
  let inputs := tupleItems inputs[0]!
  let cert : Term := ⟨entry[7]⟩
  let (_, short) ← constructorOf op
  let (values, _) ← portsOf binders op
  unless inputs.size == values.size do
    throwErrorAt entry[5] "{values.size} input(s), not {inputs.size}"
  let nested ← (List.range ((values.filter id).size - 1)).toArray.mapM fun _ => `(_)
  let parts ← inputs.mapM fun x => do
    unless x.raw.isIdent do throwErrorAt x "name each input by a variable"
    `(Lean.Parser.Tactic.rcasesPatLo| $(⟨x.raw⟩):ident)
  let parts := parts.push (← `(Lean.Parser.Tactic.rcasesPatLo| ⟨⟩))
  let destructure ← `(tactic| obtain ⟨$parts,*⟩ := xs)
  let pullback ← if ← statesDerivative cert then
      `(fun δ => ($cert δ).imp_left HasFDerivAt.differentiableAt)
    else `(fun δ => $cert δ)
  elabCommand (← `($(docOr doc? s!"`{short}` is smooth."):docComment
    theorem $name $binders* : ($op).Smooth := by
      intro caps rule hrule
      cases hrule
      refine ⟨rfl, fun units xs => ?_⟩
      $destructure:tactic
      cases units
      exact TorchLean.Op.Rule.HasPullbackAt.of_cert_nested [$nested,*] $pullback))

@[command_elab smoothOps, inherit_doc smoothOps]
def elabSmoothOps : CommandElab := fun stx => do
  for entry in stx[1].getArgs do
    declareSmoothOp entry

/-! ## `dual_tangents` -/

set_option hygiene false in
@[command_elab dualTangents, inherit_doc dualTangents]
def elabDualTangents : CommandElab := fun stx => do
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := stx[1].getArgs.map (⟨·⟩)
  let lemmas ← stx[5].getSepArgs.mapM fun e => `(Lean.Parser.Tactic.simpLemma| $(⟨e⟩):ident)
  let bound := binders.flatMap binderVariables
  for constructor in stx[3].getArgs do withRef constructor do
    let constructor : Ident := ⟨constructor⟩
    let arguments ← bound.mapM fun (x, _) => `(Parser.Term.namedArgument| ($x:ident := $x))
    let head := mkIdentFrom constructor (``TorchLean.Op ++ constructor.getId)
    let op ← if arguments.isEmpty then pure (head : Term)
      else `($head $(arguments.map (⟨·.raw⟩))*)
    let (_, short) ← constructorOf op
    let name := mkIdentFrom constructor (.mkSimple s!"dualTangent_{constructor.getId}")
    elabCommand (← `($(docOr none s!"The dual forward of `{short}` computes its `jvp?`."):docComment
      theorem $name $binders* :
          ((($op).rule? (α := TorchLean.Dual α)).get rfl).DualTangent
            ((($op).rule? (α := α)).get rfl) := by
        first
        | refine ⟨_, rfl, fun ⟨x, ()⟩ ⟨dx, ()⟩ => ?_⟩
        | refine ⟨_, rfl, fun ⟨x, y, ()⟩ ⟨dx, dy, ()⟩ => ?_⟩
        unfold TorchLean.Op.rule?
        simp only [Option.get, TorchLean.Port.Values.dualize, TorchLean.Port.Values.tangents,
          TorchLean.Port.dualize, TorchLean.Port.tangentOf]
        congr 1
        apply TorchLean.Tensor.ext
        intro c
        simp [$lemmas,*]
        try rfl))

end TorchLean.Op.Generate
