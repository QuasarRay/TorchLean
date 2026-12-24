/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command

/-!
# The dispatch check

An implementation table picks a kernel for each operator it offers. A kernel that implements one
reduction order, or one softmax schedule, must not be picked for another: not by a pattern that
the default fills in (`linter.patternDefaults` refuses those), and not by an alternative that
binds the operator's order to a variable and never reads it, which picks the same kernel for
every order.

`Dispatch.check roots tableType ops sites` reads every definition of type `tableType` declared
under `roots` (a module is under a root when the root is a prefix of its name), and every
definition under `roots` that its value reaches, directly or through other definitions. It reads
each `match` in them whose result's type depends on what it matches, as a kernel typed by the
operator's ports (`LibTorch.OpKernel ins outs`) does: a selection of something for that operator.
A check or a label (`Op.check`), whose result has one type for every operator, picks nothing and
is not read. It fails on each alternative of those matches whose pattern binds a field of a
constructor of one of the inductive types `ops`, whose type is one of `sites`, to a variable that
the alternative's right-hand side never reads. An alternative passed on as a
function (the matcher applied to a constant) counts as reading its variables. A selection that is
right for every order reads the order: it checks it, or passes it to a proof that the kernel does
not depend on it. On success it logs how many tables, definitions and alternatives it read.

What a match does not show: a selection by a function of the whole operator (`| op => k op`), and
an `if` on the order. The tables of TorchLean end in `| _ => none` and take their fallbacks
(`OpKernel.dataOnly?`) through the operator's own rule, which reads every order.
-/

public meta section

namespace TorchLean.Dispatch

open Lean Meta Elab Command

/-- The positions among the arguments of the constructor `c` (its parameters included) and the
names of its fields whose type, once `optParam` and the other annotations are removed, is a
constant of `sites`, when `c` is a constructor of one of the inductive types `ops`. -/
def siteFields (ops sites : List Name) (c : Name) : MetaM (Array (Nat × Name)) := do
  let some (.ctorInfo cv) := (← getEnv).find? c | return #[]
  unless ops.contains cv.induct do return #[]
  forallTelescope cv.type fun xs _ => do
    let mut out := #[]
    for h : i in [0:xs.size] do
      let d ← xs[i].fvarId!.getDecl
      if let .const t _ := d.type.cleanupAnnotations then
        if sites.contains t then out := out.push (i, d.userName)
    return out

/-- The variables among `ys` that the pattern `e` puts at a site field: each with its index in
`ys`, the constructor and the field. -/
partial def binderSites (fieldsOf : Name → MetaM (Array (Nat × Name))) (ys : Array Expr)
    (e : Expr) : MetaM (Array (Nat × Name × Name)) := do
  let e := e.consumeMData
  unless e.isApp do return #[]
  let args := e.getAppArgs
  let mut out := #[]
  if let .const c _ := e.getAppFn.consumeMData then
    for (pos, field) in ← fieldsOf c do
      if let some a := args[pos]? then
        if let some j := ys.findIdx? (· == a.consumeMData) then out := out.push (j, c, field)
  for a in args do
    out := out ++ (← binderSites fieldsOf ys a)
  return out

/-- An alternative that binds a site field and never reads it. -/
structure Blind where
  /-- The definition whose value applies the matcher. -/
  decl : Name
  /-- The matcher. -/
  matcher : Name
  /-- The alternative's patterns, printed. -/
  pattern : String
  /-- The constructor and the field. -/
  field : Name × Name

/-- For each alternative of the matcher `M`: its number of variables, the patterns that bind site
fields, printed, and those site fields (`binderSites`). -/
def altSites (fieldsOf : Name → MetaM (Array (Nat × Name))) (M : Name) :
    MetaM (Array (Nat × String × Array (Nat × Name × Name))) := do
  let some info ← getMatcherInfo? M | return #[]
  let cinfo ← getConstInfo M
  let n := info.numParams + 1 + info.numDiscrs + info.numAlts
  forallBoundedTelescope cinfo.type n fun xs _ => do
    unless xs.size == n do return #[]
    let alts := xs.extract (info.numParams + 1 + info.numDiscrs) n
    alts.mapM fun a => do
      forallTelescope (← inferType a) fun ys body => do
        let mut sites := #[]
        let mut shown := #[]
        for p in body.getAppArgs.extract 0 info.numDiscrs do
          let here ← binderSites fieldsOf ys p
          unless here.isEmpty do
            sites := sites ++ here
            shown := shown.push (toString (← ppExpr p))
        return (ys.size, ", ".intercalate shown.toList, sites)

/-- Fail unless no alternative of a `match` in the implementation tables under `roots` binds a site
field and ignores it (see the module docstring); otherwise log what was read. -/
def check (roots : List Name) (tableType : Name) (ops sites : List Name) :
    CommandElabM Unit := do
  let env ← getEnv
  let under (n : Name) : Bool :=
    let m := match env.getModuleIdxFor? n with
      | some i => env.header.moduleNames[i.toNat]!
      | none => env.mainModule
    roots.any (·.isPrefixOf m)
  let isDef (n : Name) : Bool := match env.find? n with
    | some (.defnInfo _) => true
    | _ => false
  let tables := (env.constants.map₁.fold (init := #[]) fun acc n ci =>
      if under n && isDef n && ci.type == .const tableType [] then
        acc.push n else acc)
    |> fun acc => env.constants.map₂.foldl (init := acc) fun acc n ci =>
      if under n && isDef n && ci.type == .const tableType [] then
        acc.push n else acc
  -- the definitions under `roots` that the tables reach
  let mut seen : NameSet := {}
  let mut todo := tables.toList
  while !todo.isEmpty do
    let n := todo.head!
    todo := todo.tail!
    if seen.contains n then continue
    seen := seen.insert n
    if let some (.defnInfo dv) := env.find? n then
      for c in dv.value.getUsedConstants do
        if under c && isDef c && !seen.contains c then todo := c :: todo
  let reached := seen.toList.filter fun n => !isMatcherCore env n
  let (blind, alternatives) ← liftTermElabM do
    let fieldCache ← IO.mkRef ({} : Std.HashMap Name (Array (Nat × Name)))
    let fieldsOf (c : Name) : MetaM (Array (Nat × Name)) := do
      if let some r := (← fieldCache.get)[c]? then return r
      let r ← siteFields ops sites c
      fieldCache.modify (·.insert c r)
      return r
    let altCache ←
      IO.mkRef ({} : Std.HashMap Name (Array (Nat × String × Array (Nat × Name × Name))))
    let out ← IO.mkRef (#[] : Array Blind)
    let count ← IO.mkRef 0
    let keys ← IO.mkRef ({} : Std.HashSet (Name × Nat × Nat))
    for n in reached do
      let some (.defnInfo dv) := env.find? n | continue
      dv.value.forEach' fun e => do
        let .const M _ := e.getAppFn | return true
        unless isMatcherCore env M do return true
        let some info ← getMatcherInfo? M | return true
        let alts ← match (← altCache.get)[M]? with
          | some r => pure r
          | none => do
            let r ← altSites fieldsOf M
            altCache.modify (·.insert M r)
            pure r
        let args := e.getAppArgs
        let base := info.numParams + 1 + info.numDiscrs
        unless args.size ≥ base + info.numAlts && alts.size == info.numAlts do return true
        -- a match whose result has one type for every discriminant, as a check's or a label's,
        -- picks nothing for the operator: only those whose result depends on it are read
        let mut motive := args[info.numParams]!.consumeMData
        let mut bound := 0
        while bound < info.numDiscrs && motive.isLambda do
          motive := motive.bindingBody!
          bound := bound + 1
        if bound == info.numDiscrs && !(List.range bound).any (motive.hasLooseBVar ·) then
          return true
        for h : i in [0:alts.size] do
          let (k, shown, sites) := alts[i]
          count.modify (· + 1)
          if sites.isEmpty then continue
          -- the alternative's lambdas: fewer than `k` means it is passed on as a function
          let mut body := args[base + i]!.consumeMData
          let mut m := 0
          while m < k && body.isLambda do
            body := body.bindingBody!
            m := m + 1
          if m < k then continue
          for (j, c, field) in sites do
            unless body.hasLooseBVar (k - 1 - j) do
              if (← keys.get).contains (M, i, j) then continue
              keys.modify (·.insert (M, i, j))
              out.modify (·.push { decl := n, matcher := M, pattern := shown, field := (c, field) })
        return true
    return (← out.get, ← count.get)
  unless blind.isEmpty do
    let lines := (blind.qsort (fun a b => toString a.decl < toString b.decl)).toList.map fun b =>
      m!"`{privateToUserName b.decl}`: the alternative `{b.pattern}` binds `{b.field.2}` of \
        `{b.field.1}` and never reads it"
    throwError m!"an implementation table picks one kernel for every order of these operators, \
      though a kernel implements one order: write the order the kernel implements in the \
      pattern, or read the order (check it, or pass it to a proof that the kernel does not depend \
      on it):\n{MessageData.joinSep lines "\n"}"
  logInfo m!"{tables.size} implementation tables under {roots}: none picks one kernel for every \
    order ({reached.length} definitions they reach, {alternatives} alternatives of their matches \
    read)"

end TorchLean.Dispatch
