/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program.Ops
public import TorchLean.Tensor.Op.Run
public import TorchLean.Tensor.Op.Table
public import TorchLean.Tensor.Random

/-!
# The pure interpreter

`Ops Id α` reads every reference as a tensor and runs a registered operator by its rule `Op.rule?`,
returning every output of the rule. It is a total denotation of a model whose parameters and buffer
values are passed in. It differs from the checked interpreters (the eager tape, the typed graph, the
verifier recorder) in three ways. It runs neither the attribute check `Op.check` nor the
value-domain check of the rule, and it updates no buffers. Where no rule is available (a `custom`
node, an integer true division or a Boolean scatter other than a replacement), it returns zeros
(`Ops.noRuleOutputs`), an arbitrary totalization: such an operator has no index output, so zeros
exist at every output (`Ops.noIndex_of_rule?_eq_none`).

`Id` keeps no random stream, so a random operator, whose output depends on how many random calls
came before it, has no denotation there: its output is zeros, the same arbitrary totalization.

`Ops (Except String) α` is the checked pure interpreter. It takes the same references, and runs an
operator in the stages of every checked runner (`Ops.checkedApplyAll`): the attributes, the rule,
then the rule's value-domain check. Where the total denotation returns zeros or reads an argument
outside the rule's domain, it fails, as the eager CPU tape does, and where an operation succeeds it
returns the denotation's outputs (`Ops.checkedApplyAll_eq_ok`). It fails at a random operator.

`Ops.Stream m` runs an interpreter `m` with a random stream: its state counts the random calls, and
the call at position `k` under `seed` runs its operator at the key `Random.keyOf seed k`, as a fresh
eager session keys its `k`-th random operation outside a sample's stream (`Session.peekRandomKey`)
and the typed-graph builder its `k`-th random node (`GraphM.nextRandomKey`). So each random call
gets its own key: the keys of the positions below `2 ^ 64` under one seed are distinct
(`Random.eq_of_keyOf_eq`). Every other operation is that of `m`. The pure interpreters of a program
with random operators are `Ops.Stream Id` and `Ops.Stream (Except String)`, under which
`nn.Sequential.functionalCall` runs.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Zeros at the ports `ps`, `false` at a Boolean port, for ports none of which is an index port
(an index below a zero bound has no default). -/
def Ops.noRuleOutputs : (ps : List Port) → (∀ p ∈ ps, ∀ bounds, p.kind ≠ .index bounds) →
    Port.Values α ps
  | [], _ => ()
  | ⟨.value, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.frozen, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.detached, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.index bounds, _⟩ :: _, h => absurd rfl (h _ (.head _) bounds)
  | ⟨.bool, s⟩ :: ps, h => (Tensor.full s false, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.integer _ _, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))

/-- An operator with no rule under the capability record of `supported` has no index output: it is
a `custom` node, an integer true division or a Boolean scatter (`Op.isRuleAdmissible`,
`Op.isSome_rule?_iff`). -/
theorem Ops.noIndex_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op] (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds := by
  have hr : op.isRuleAdmissible = false := by
    cases hr : op.isRuleAdmissible
    · rfl
    · have := (Op.isSome_rule?_iff supported.caps op).2 ⟨hr, supported.available⟩
      rw [h] at this
      cases this
  clear h
  cases op <;> first
    | (cases hr; done)
    | (intro p hp bounds hk
       simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
       subst hp
       revert hk
       (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;> intro hk <;> cases hk)

/-- The outputs of `rule` on `xs`, or zeros (`Ops.noRuleOutputs`) when there is no rule, where
`noIndex` gives the operator no index output. The type of `noIndex` depends on `rule`, so `simp`
cannot rewrite the rule inside it: `Ops.ruleOutputs_of_eq_some` and `Ops.ruleOutputs_of_eq_none`
state the two cases, and `dsimp` rewrites the rule by a theorem proved by `rfl`. -/
def Ops.ruleOutputs {ins outs : List Port} : (rule : Option (Op.Rule α ins outs)) →
    (rule = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds) → Port.Values α ins →
    Port.Values α outs
  | some rule, _, xs => rule.forward xs
  | none, noIndex, _ => Ops.noRuleOutputs outs (noIndex rfl)

/-- At a rule, `Ops.ruleOutputs` is its forward map. -/
theorem Ops.ruleOutputs_of_eq_some {ins outs : List Port} {r : Option (Op.Rule α ins outs)}
    {rule : Op.Rule α ins outs} (h : r = some rule)
    (noIndex : r = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds)
    (xs : Port.Values α ins) : Ops.ruleOutputs r noIndex xs = rule.forward xs := by
  subst h
  rfl

/-- Without a rule, `Ops.ruleOutputs` is zeros. -/
theorem Ops.ruleOutputs_of_eq_none {ins outs : List Port} {r : Option (Op.Rule α ins outs)}
    (h : r = none) (noIndex : r = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds)
    (xs : Port.Values α ins) :
    Ops.ruleOutputs r noIndex xs = Ops.noRuleOutputs outs (noIndex h) := by
  subst h
  rfl

/-- The outputs of the rule of `op` at the capability record of `supported` on `args`, or zeros
(`Ops.noRuleOutputs`) when no rule is available. The zeros are an arbitrary totalization,
unrelated to what a custom node computes. -/
def Ops.pureApplyAll {ins outs : List Port} (op : Op ins outs) [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins) :
    Port.Values α outs :=
  Ops.ruleOutputs (@Op.rule? α _ _ supported.caps _ _ op) (Ops.noIndex_of_rule?_eq_none op)
    (args.values ins)

/-- Where `op` has the rule `rule` under the capability record of `supported`, the pure outputs are
the rule's forward map on the argument values. -/
theorem Ops.pureApplyAll_of_rule?_eq_some {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    {rule : Op.Rule α ins outs} (h : @Op.rule? α _ _ supported.caps _ _ op = some rule) :
    Ops.pureApplyAll op args = rule.forward (args.values ins) :=
  Ops.ruleOutputs_of_eq_some h _ _

/-- Where `op` has no rule under the capability record of `supported`, the pure outputs are
zeros. -/
theorem Ops.pureApplyAll_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    Ops.pureApplyAll op args = Ops.noRuleOutputs outs (Ops.noIndex_of_rule?_eq_none op h) :=
  Ops.ruleOutputs_of_eq_none h _ _

/-- The outputs of the registered operator `op` on `args` under the checked pure interpreter, in the
stages of every checked runner (`Op.checkedRule`): the attributes (`Op.check`) and the rule at the
capability record of `supported`, then the rule's value-domain check (`validate`) and its forward
map. -/
def Ops.checkedApplyAll {ins outs : List Port} (op : Op ins outs) [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins) :
    Except String (Port.Values α outs) := do
  let rule ← @Op.checkedRule α _ _ supported.caps _ _ op
    s!"pure call: {op.tag} has no rule for this scalar"
  rule.validate (args.values ins)
  pure (rule.forward (args.values ins))

/-- A checked call that succeeds returns the outputs of the total denotation. -/
theorem Ops.checkedApplyAll_eq_ok {ins outs : List Port} {op : Op ins outs}
    [supported : Op.Supported α op]
    {args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins}
    {ys : Port.Values α outs} (h : Ops.checkedApplyAll op args = .ok ys) :
    ys = Ops.pureApplyAll op args := by
  unfold Ops.checkedApplyAll at h
  cases hc : op.check with
  | error e =>
    rw [@Op.checkedRule_of_check_eq_error α _ _ supported.caps _ _ _ _ _ hc] at h
    cases h
  | ok u =>
    cases hr : @Op.rule? α _ _ supported.caps _ _ op with
    | none =>
      rw [@Op.checkedRule_of_rule?_eq_none α _ _ supported.caps _ _ _ _ hc hr] at h
      cases h
    | some rule =>
      rw [@Op.checkedRule_of_rule?_eq_some α _ _ supported.caps _ _ _ _ _ hc hr] at h
      rw [Ops.pureApplyAll_of_rule?_eq_some op args hr]
      cases hv : rule.validate (args.values ins) with
      | error e => simp [hv, bind, Except.bind] at h
      | ok v => simpa [hv, bind, Except.bind, pure, Except.pure] using h.symm

/-- Where the attributes pass and `op` has no rule under the capability record of `supported`, the
checked call fails, whatever its arguments: a `custom` node, whose program only a graph stores, is
rejected here. -/
theorem Ops.checkedApplyAll_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    (hc : op.check = .ok ()) (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    Ops.checkedApplyAll op args =
      .error s!"pure call: {(Op.encode ⟨ins, outs, op⟩).tag} has no rule for this scalar" := by
  unfold Ops.checkedApplyAll
  rw [@Op.checkedRule_of_rule?_eq_none α _ _ supported.caps _ _ _ _ hc h, Op.encode_tag]
  rfl

/-- Output values as the outputs of the pure interpreter, `Unit` at a frozen or detached port. -/
def Port.Values.outs (ps : List Port) (xs : Port.Values α ps) : Port.Outs (Tensor α ·) ps :=
  List.TProd.map (Port.Slot.map (fun x => x) (fun _ => ()) (fun _ => ()) (fun x => x)) ps xs

/-- The pure interpreter: references are tensors, and `applyAll` is `Ops.pureApplyAll` (zeros where
no rule is available) with `Unit` at a frozen or detached output. It keeps no random stream, so
`applyRandom` gives zeros; `Ops.Stream Id` runs random operators. -/
instance : Ops Id α where
  Ref := fun s => Tensor α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  const := fun t => pure t
  observe := fun x => pure (Tensor.item x)
  applyAll := fun {_ outs} op [_supported : Op.Supported α op] args =>
    pure (Port.Values.outs outs (Ops.pureApplyAll op args))
  applyRandom := fun {_ s} _ _ _ => pure (Tensor.full s 0)
  fail := fun _ => pure ()

/-- The checked pure interpreter: the references of `Ops Id α`, with `applyAll` through
`Ops.checkedApplyAll`, which fails at an operator with no rule or an argument outside the rule's
domain. It keeps no random stream, so `applyRandom` fails; `Ops.Stream (Except String)` runs random
operators. -/
instance : Ops (Except String) α where
  Ref := fun s => Tensor α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  const := fun t => pure t
  observe := fun x => pure (Tensor.item x)
  applyAll := fun {_ outs} op [_supported : Op.Supported α op] args =>
    Port.Values.outs outs <$> Ops.checkedApplyAll op args
  applyRandom := fun {_ _} _ _ _ =>
    throw "pure call: a random operator needs a random stream; run the program under Ops.Stream"
  fail := fun message => throw message

/-- An interpreter `m` with a random stream: its state is the count of random calls so far. -/
def Ops.Stream (m : Type → Type) (β : Type) : Type := StateT Nat m β

instance {m : Type → Type} [Monad m] : Monad (Ops.Stream m) :=
  inferInstanceAs (Monad (StateT Nat m))

instance {m : Type → Type} [Monad m] [LawfulMonad m] : LawfulMonad (Ops.Stream m) :=
  inferInstanceAs (LawfulMonad (StateT Nat m))

/-- Run a program of `Ops.Stream m` from the start of its stream, the count `0`. -/
def Ops.Stream.run' {m : Type → Type} [Monad m] {β : Type} (program : Ops.Stream m β) : m β :=
  StateT.run' program 0

/-- `m` with a random stream: every operation as `m` runs it, and the random operator of call
`k` of the stream at the key `Random.keyOf seed k`, run as a registered operator by `m`'s
`applyAll`. The buffer hook is not lifted, as no pure interpreter has one. -/
instance {m : Type → Type} [Monad m] [base : Ops m α] : Ops (Ops.Stream m) α where
  Ref := base.Ref
  DataRef := base.DataRef
  dataConst := base.dataConst
  mapData := base.mapData
  rescaledMoments? := base.rescaledMoments?.map fun moments => fun {_ _} x mean variance =>
    (StateT.lift (moments x mean variance) : StateT Nat m _)
  const := fun {_} t => (StateT.lift (base.const t) : StateT Nat m _)
  observe := fun x => (StateT.lift (base.observe x) : StateT Nat m _)
  applyAll := fun {_ _} op [_supported : Op.Supported α op] args =>
    (StateT.lift (base.applyAll op args) : StateT Nat m _)
  applyRandom := fun {_ _} op seed args => (fun counter => do
    let outs ← base.applyAll (op.at (Random.keyOf seed counter)) args
    pure (outs.1, counter + 1) : StateT Nat m _)
  atomic := fun {_} act => (fun counter => base.atomic (act counter) : StateT Nat m _)
  fail := fun message => (StateT.lift (base.fail message) : StateT Nat m _)
  scope? := base.scope?.map fun enter => fun {_} frame act =>
    (fun counter => enter frame (act counter) : StateT Nat m _)

end TorchLean
