/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.LeanKernel
public meta import Lean.AddDecl
public meta import Lean.Util.CollectAxioms
public meta import Lean.Util.CollectLevelParams
public meta import TorchLean.Tensor.Op.Columns
public meta import TorchLean.Tensor.Trust
public meta import TorchLean.Verify.Axioms
public meta import TorchLean.Verify.Run.LeanKernel

/-!
# The registry of kernels: `@[kernel op]`

`@[kernel op]` registers a kernel (`OpKernel`) of the op or op kind `op`, a word of the op table,
with the reference runtime, which then lists it in the kernel table of a run on `lean`
(`TorchLean.Verify.Run`):

```
@[kernel matmul]
theorem blocked_honors (f : FloatFormat) (m n p : Nat) : (blocked f m n p).Honors := …
```

A proved kernel is a theorem, or an instance, that says that a family of kernels honors its choice
(`OpKernel.Honors`) at every value of its parameters. `@[kernel op, checked]` on the definition of
a family of kernels registers one with no proof yet: every run that uses it is checked.

What a registered kernel must be is `checkKernel`, which every registration and every reading of
the registry runs: a proved one is a theorem whose statement is `k.Honors` after its binders, each
of which has a value that an instance shows (so the theorem is about some kernel), and it rests on
`propext`, `Classical.choice` and `Quot.sound` alone. Kernels are listed by priority (Lean's,
`@[kernel high matmul]`) and then by name, never in import order.

`readRegisteredKernels` reads the registered kernels as rows of the runtime's table (`LeanKernel`)
where a `run` or an `#explain` is elaborated. Each parameter of a family is read at a step from the
step's format or from a field of the operator's wire record. A registration it cannot read, or one
that serves no step, is reported with why (`Reading`) and never makes a run fail.
-/

public meta section

namespace TorchLean.IR

open Lean Meta Elab Term

/-- The concrete words of a column name of the op table: a name with `{r}` at the ranks 1 to 3, one
with `{i}` at the positions 0 to 15, and any other name as it is. -/
def columnWords (name : String) : List String :=
  if (name.splitOn "{r}").length > 1 then
    [1, 2, 3].map fun r => name.replace "{r}" (toString r)
  else if (name.splitOn "{i}").length > 1 then
    (List.range 16).map fun i => name.replace "{i}" (toString i)
  else [name]

/-- A registered kernel: its op, its declaration, whether it is only checked, and its priority. -/
structure Kernel where
  /-- The op or op kind it implements. -/
  op : Name
  /-- The proof that a proved kernel honors its choice, or the definition of a checked one. -/
  decl : Name
  /-- Whether its runs are checked, there being no proof yet. -/
  checked : Bool
  /-- Its priority: kernels are listed by priority, highest first, then by name. -/
  priority : Nat := eval_prio default
  deriving Inhabited, BEq, Repr

/-- Whether `op` is an op or an op kind of the op table. -/
def isOpWord (op : Name) : Bool :=
  let w := op.toString
  Op.Kind.all.any (·.word == w) ||
    Op.Columns.rows.any fun r => r.names.any fun n => (columnWords n).contains w

/-- Whether `proof` shows that the type `t` has a value for every value of the local context: Lean's
kernel accepts it as a theorem, so it uses no `unsafe` definition, and it rests on `propext`,
`Classical.choice` and `Quot.sound` alone. `proof` is a proof of `Nonempty t`. -/
def showsValue (t proof : Expr) : MetaM Bool := do
  let xs := (← getLCtx).getFVars
  let type ← instantiateMVars (← mkForallFVars xs (← mkAppM ``Nonempty #[t]))
  let value ← instantiateMVars (← mkLambdaFVars xs proof)
  if value.hasMVar then return false
  let levelParams := (collectLevelParams (collectLevelParams {} type) value).params.toList
  let name ← Core.mkFreshUserName `value
  unless (Lean.Kernel.Environment.addDecl (← getEnv).toKernelEnv (← getOptions)
      (.thmDecl { name, levelParams, type, value })) matches .ok _ do return false
  value.getUsedConstants.allM fun c => return (← collectAxioms c).all Axioms.standard.contains

/-- The premises of the statement `type`, after `found`, when it says that a kernel honors its
choice (`OpKernel.Honors`) after its binders: the binders whose value no instance shows
(`showsValue`), of the class itself for an instance argument and of `Nonempty` otherwise, each read
given the ones before it and written `` `name : type` ``. `none` when the statement is another
one. -/
partial def honorsPremises (type : Expr) (found : Array String := #[]) :
    MetaM (Option (Array String)) := do
  let type' ← if type.isForall then pure type else whnfR type
  let .forallE n t b bi := type'
    | return if type'.isAppOf ``OpKernel.Honors then some found else none
  let ofClass ← do
    if (← isClass? t).isNone then pure false
    else if let some i ← synthInstance? t then showsValue t (← mkAppM ``Nonempty.intro #[i])
    else pure false
  let shown ← if ofClass then pure true
    else if let some i ← synthInstance? (← mkAppM ``Nonempty #[t]) then showsValue t i
    else pure false
  withLocalDecl n bi t fun x => do
    let premise := s!"`{← ppExpr x} : {← ppExpr t}`"
    let found := if shown then found else found.push premise
    honorsPremises (b.instantiate1 x) found

/-- **What a registered kernel must be**: its op a word of the op table; for a checked kernel, a
definition of a family of kernels; for a proved one, a theorem or an instance that says that a
family of kernels honors its choice, with a value for each of its parameters (`honorsPremises`),
resting on `propext`, `Classical.choice` and `Quot.sound` alone. -/
def checkKernel (k : Kernel) : MetaM Unit := do
  unless isOpWord k.op do
    throwError "kernel: `{k.op}` is no op or op kind of the op table"
  let some info := ((← getEnv).setExporting false).find? k.decl
    | throwError "kernel: no declaration `{k.decl}`"
  let proof ← isProp info.type
  if k.checked then
    if proof then
      throwError "kernel: `{k.decl}` is checked, so it is the definition of the kernel"
    let family ← forallTelescopeReducing info.type fun _ body =>
      return (← whnfR body).isAppOf ``OpKernel
    unless family do throwError "kernel: `{k.decl}` is no `OpKernel`"
  else
    unless proof do
      throwError "kernel: `{k.decl}` is no theorem; a kernel without a proof is \
        `@[kernel {k.op}, checked]` on its definition"
    let some premises ← honorsPremises info.type
      | throwError "kernel: the statement of `{k.decl}` is not that a kernel honors its choice, \
          `k.Honors` for `k : OpKernel f op`"
    unless premises.isEmpty do
      let named := premises.toList
      let list := if named.length == 1 then s!"{named.head!} has a value"
        else s!"{", ".intercalate named.dropLast} and {named.getLast!} have values"
      throwError "kernel: `{k.decl}` is proved only where {list}, which no instance shows, so it \
        is no proved kernel: until then the kernel is `@[kernel {k.op}, checked]` on its definition"
  let axioms ← collectAxioms k.decl
  if let some a := axioms.find? (!Axioms.standard.contains ·) then
    if !k.checked || a == ``sorryAx then
      throwError "kernel: `{k.decl}` rests on the axiom `{a}`"

/-- The registered kernels, one per op and declaration, the last registration of each. -/
initialize kernelExt : SimpleScopedEnvExtension Kernel (Array Kernel) ←
  registerSimpleScopedEnvExtension {
    initial := #[]
    addEntry := fun ks k => (ks.filter fun k' => !(k'.op == k.op && k'.decl == k.decl)).push k }

/-- `@[kernel op]` on the proof that a kernel honors its choice, `@[kernel op, checked]` on the
definition of a kernel with no proof yet, with Lean's optional priority first. -/
syntax (name := opKernelAttr) "kernel " (prio ppSpace)? ident (atomic(", " &"checked"))? : attr

initialize registerBuiltinAttribute {
  name := `opKernelAttr
  descr := "a kernel of an op: the proof that it honors its choice, or with `checked` a definition \
    whose runs are checked"
  applicationTime := .afterCompilation
  add := fun decl stx attrKind => do
    let priority ← getAttrParamOptPrio stx[1]
    let k : Kernel := { op := stx[2].getId, decl, checked := !stx[3].isNone, priority }
    MetaM.run' (checkKernel k)
    kernelExt.add k attrKind }

/-- The registered kernels, by priority, highest first, and then by name, each checked again
(`checkKernel`), so an entry added some other way than the attribute is refused where it is read. -/
def registered : MetaM (Array Kernel) := do
  let ks := (kernelExt.getState (← getEnv)).qsort fun a b =>
    a.priority > b.priority || a.priority == b.priority &&
      ((a.decl.quickCmp b.decl).isLT || a.decl == b.decl && (a.op.quickCmp b.op).isLT)
  ks.forM checkKernel
  return ks

/-- The registered kernels of `op`, an op or an op kind, in the order of `registered`. -/
def kernelsFor (op : Name) : MetaM (Array Kernel) := return (← registered).filter (·.op == op)

/-! ## Reading the registered kernels -/

/-- Where a kernel's parameter is read from at a step: the step's format, or a field of the
operator's wire record (a natural, an element of a shape or a list of naturals, a Boolean, a
shape). -/
inductive ParameterSource where
  /-- The step's binary format. -/
  | format
  /-- Field `field` as a natural, or its element `elem`. -/
  | nat (field : Nat) (elem : Option Nat)
  /-- Field `field` as a Boolean. -/
  | bool (field : Nat)
  /-- Field `field` as a shape. -/
  | shape (field : Nat)
  deriving Inhabited

/-- The elements of a list term, read by unfolding it. -/
def listElements (e : Expr) : MetaM (Array Expr) := do
  let mut out := #[]
  let mut e := e
  for _ in [0:100000] do
    let e' ← whnf e
    match e'.getAppFnArgs with
    | (``List.cons, #[_, a, l]) => out := out.push a; e := l
    | _ => return out
  return out

/-- Where the parameter `x` of a kernel at the format `f`, with the wire record `fields`, is read
from. -/
def sourceOf (f : Expr) (fields : Array Expr) (x : Expr) : MetaM (Option ParameterSource) := do
  if (← whnfR f) == x then return some .format
  for i in [0:fields.size] do
    let fe ← whnf fields[i]!
    match fe.getAppFnArgs with
    | (``Op.Wire.Field.nat, #[v]) => if (← whnfR v) == x then return some (.nat i none)
    | (``Op.Wire.Field.bool, #[v]) => if (← whnfR v) == x then return some (.bool i)
    | (``Op.Wire.Field.shape, #[v]) =>
      if (← whnfR v) == x then return some (.shape i)
      let vs ← listElements v
      for j in [0:vs.size] do
        if (← whnfR vs[j]!) == x then return some (.nat i (some j))
    | (``Op.Wire.Field.nats, #[v]) =>
      let vs ← listElements v
      for j in [0:vs.size] do
        if (← whnfR vs[j]!) == x then return some (.nat i (some j))
    | _ => pure ()
  return none

/-- The reader of a parameter at a step `d o`, a term of type `Option T`. -/
def readerOf (d o : Expr) : ParameterSource → MetaM Expr
  | .format => mkAppM ``binaryOf? #[d]
  | .nat i j => do mkAppM ``wireNat #[← mkAppM ``Op.encode #[o], toExpr i, toExpr j]
  | .bool i => do mkAppM ``wireBool #[← mkAppM ``Op.encode #[o], toExpr i]
  | .shape i => do mkAppM ``wireShape #[← mkAppM ``Op.encode #[o], toExpr i]

/-- The values a kernel's parameter of the type `t` takes in its conformance cases, as a term of
`Array t`, or none for a type the kit has no values of. -/
def sampleValues (t : Expr) : MetaM (Option Expr) := do
  let t' ← whnfR t
  if t'.isConstOf ``Nat then return some (Lean.mkConst ``sampleNats)
  if t'.isConstOf ``Bool then return some (Lean.mkConst ``sampleBools)
  if t'.isConstOf ``FloatLib.Floats.Formats.BinaryInterchange.FloatFormat then
    return some (← mkAppM ``List.toArray #[Lean.mkConst ``Conformance.formats])
  if ← isDefEq t (Lean.mkConst ``Shape) then return some (Lean.mkConst ``sampleShapes)
  return none

/-- **The code a definition runs that a proof about it is not about**, each declaration with why:
the definitions `decl` reaches outside Lean's own libraries with `@[extern]` or `@[implemented_by]`,
whose compiled code is not their Lean body, with their reason in the trust ledger
(`TorchLean.Trust`) where they have one; and those whose bodies the current module does not see, as
the ones a `module` does not expose, since what they run is not known here. Compiled code runs the
replacement that a `@[csimp]` theorem gives a definition, one of Lean's own too, except in modules
compiled before the theorem, so both are followed; the replacement of a recursor is not, as
elaborated recursion and matches name recursors their compiled code does not run. A plan that runs
`decl` lists them as trusted. -/
def uncheckedCode (decl : Name) : MetaM (Array (Name × String)) := do
  let env := (← getEnv).setExporting false
  let isLean (c : Name) : Bool := (env.getModuleIdxFor? c).any fun i =>
    [`Init, `Std, `Lean].contains env.header.moduleNames[i.toNat]!.getRoot
  let mut seen : NameSet := {}
  let mut todo := #[decl]
  let mut found := #[]
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    -- recursion and matches compile as they are written, not to the recursors their values apply
    unless isAuxRecursor env c || (env.find? c).any (· matches .recInfo _) do
      if let some e := (Compiler.CSimp.ext.getState env).map.find? c then
        todo := todo.push e.toDeclName
    if isLean c then continue
    let native := isExtern env c || (Compiler.implementedByAttr.getParam? env c).isSome
    -- Lean writes the compiled code of an inductive type's `ctorIdx` itself
    if native && !(c matches .str _ "ctorIdx") then
      found := found.push (c, match Trust.trustedAttr.getParam? env c with
        | some entry => s!"in the trust ledger under `{entry.reason.name}`"
        | none => "which is not its Lean definition")
      continue
    match env.find? c with
    | some (.defnInfo d) => todo := todo ++ d.value.getUsedConstants
    | some (.opaqueInfo d) => todo := todo ++ d.value.getUsedConstants
    | some (.axiomInfo d) =>
      -- a definition without its body, unless nothing of it runs: a proof or a type
      unless ← isProp d.type <||> isTypeFormerType d.type do
        found := found.push (c, "whose body this module does not see")
    | _ => pure ()
  return found.qsort fun a b => a.1.lt b.1

/-- How the reference runtime reads a registered kernel: as it is listed; `unserved` with why where
its operator is one the runtime runs no kernel at (`runsKernels`) or its choice is not
`witnessable`, read where these reduce to `false` for the family; and `unread` with why where the
runtime reads no kernel from it. -/
inductive Reading where
  /-- As it is listed. -/
  | asListed
  /-- A kernel that serves no step, with why. -/
  | unserved (why : String)
  /-- A registration not read, with why. -/
  | unread (why : String)

/-- **A registered kernel** for the reference runtime, as a term of `LeanKernel`: a family of
`OpKernel`s over the declaration's parameters, with how `lean` reads it (`Reading`), or why `lean`
does not read it, where a parameter is one it cannot read at a step or sample. Each parameter is
read at a step from the step's format or a field of the operator's wire record. A proved kernel's
evidence is its own registered proof, that every kernel of the family honors its choice; the code it
runs that this proof is not about is listed with it (`uncheckedCode`). -/
def leanKernelOf (e : Kernel) : MetaM (Except String (Expr × Reading)) := do
  let info ← getConstInfo e.decl
  let us := info.levelParams.map fun _ => Level.zero
  let ty := info.type.instantiateLevelParams info.levelParams us
  forallTelescopeReducing ty fun xs body => do
    let k ← if e.checked then pure (mkAppN (.const e.decl us) xs) else
      match (← whnfR body).getAppFnArgs with
      | (``OpKernel.Honors, args) => match args.back? with
        | some k => pure k
        | none => return .error "it registers no kernel"
      | _ => return .error "it registers no kernel"
    let (``OpKernel, #[_, _, f, _]) := (← whnfR (← inferType k)).getAppFnArgs
      | return .error "it registers no kernel"
    let wire ← mkAppM ``Op.encode #[← mkAppM ``OpKernel.operator #[k]]
    let fields ← listElements (← whnf (← mkAppM ``Op.Wire.fields #[wire]))
    let mut sources := #[]
    for x in xs do
      let some s ← sourceOf f fields x
        | return .error ( s!"its parameter `{← ppExpr x}` is read neither from the format nor \
            from the operator's wire record")
      sources := sources.push s
    let pairTy ← mkAppM ``Prod #[Lean.mkConst ``DType, Lean.mkConst ``Operator]
    let mut samples ← mkListLit pairTy
      [← mkAppM ``Prod.mk #[← mkAppM ``DType.binary #[f], ← mkAppM ``OpKernel.operator #[k]]]
    for i' in [0:xs.size] do
      let i := xs.size - 1 - i'
      let some values ← sampleValues (← inferType xs[i]!)
        | return .error ( s!"its parameter `{← ppExpr xs[i]!}` has a type the kernel kit has \
            no values of")
      samples ← mkAppM ``List.flatMap #[← mkLambdaFVars #[xs[i]!] samples,
        ← mkAppM ``Array.toList #[values]]
    let evidence ← if e.checked then
        mkAppM ``Backend.KernelEvidence.checked #[toExpr s!"the choice `{e.decl}` claims"]
      else mkAppM ``Backend.KernelEvidence.proved #[ty, .const e.decl us]
    let serve ← withLocalDeclD `d (Lean.mkConst ``DType) fun d =>
      withLocalDeclD `o (Lean.mkConst ``Operator) fun o => do
        let mut body ← mkAppM ``OpKernel.at? #[k, d, o]
        for i' in [0:xs.size] do
          let i := xs.size - 1 - i'
          body ← mkAppM ``Option.bind #[← readerOf d o sources[i]!, ← mkLambdaFVars #[xs[i]!] body]
        mkLambdaFVars #[d, o] body
    -- an operator the runtime runs no kernel at, or a choice that is not witnessable, where they
    -- reduce to one for the family
    let runs ← whnf (← mkAppM ``runsKernels #[← mkAppM ``OpKernel.operator #[k]])
    let served ← whnf (← mkAppM ``witnessable #[← mkAppM ``OpKernel.choice #[k]])
    let reading : Reading :=
      if runs.isConstOf ``false then .unserved "its operator having no value, frozen or detached \
        port, or being a custom operation"
      else if served.isConstOf ``false then .unserved "its choice fusing products, keeping partial \
        sums in several formats or taking a shortcut"
      else .asListed
    let code ← if e.checked then pure #[] else k.getUsedConstants.mapM (uncheckedCode ·)
    let trusted := code.flatten.toList.eraseDups.map fun (c, why) =>
      s!"the compiled code of `{c}`, {why}"
    return .ok (← mkAppM ``LeanKernel.mk
      #[toExpr e.decl, evidence, serve, samples, toExpr trusted], reading)

/-- **The registered kernels that the reference runtime runs**, as a term of `List LeanKernel`, in
the order of `registered`, and the registrations it reads otherwise than they are listed
(`Reading`). A registration it cannot read is left out, never an error of the `run` or `#explain`
that reads the registry. -/
def readRegisteredKernels : MetaM (Expr × Array (Name × Reading)) := do
  let mut out := #[]
  let mut readings := #[]
  for e in ← registered do
    let read ← tryCatchRuntimeEx (leanKernelOf e) fun ex =>
      if ex.isInterrupt then throw ex else pure (.error "its statement could not be read")
    match read with
    | .ok (r, reading) =>
      out := out.push r
      unless reading matches .asListed do readings := readings.push (e.decl, reading)
    | .error why => readings := readings.push (e.decl, .unread why)
  return (← mkListLit (Lean.mkConst ``LeanKernel) out.toList, readings)

/-- The registered kernels that the reference runtime runs (`readRegisteredKernels`). -/
def registeredKernels : MetaM Expr := return (← readRegisteredKernels).1

/-- `registered_kernels%`: the term of the registered kernels that the reference runtime runs
(`registeredKernels`), for the test driver of the kernel kit. -/
elab "registered_kernels%" : term => registeredKernels

end TorchLean.IR
