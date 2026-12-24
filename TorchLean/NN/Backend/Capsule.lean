/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend
public import TorchLean.Tensor.Op.Codec
public import TorchLean.Tensor.Op.Choice

/-!
# Backend Capsules

A backend capsule is TorchLean's unit of delegation to fast code.

The capsule records the contract TorchLean expects from a foreign implementation: which registered
operator it implements, attributes included (its `Op.Wire` record), what layout and shape
conventions are assumed, how refinement of the operator's canonical value and VJP semantics is
justified, and what trust level the planner must account for. The contract does not prove the
implementation. An `Implementation` offers at most one capsule per operator, and
`Implementation.ofContracts` builds each from a `KernelContract`, which is a contract without its
operator. The planner chooses among the capsules offered for the requested operator. At runtime, a
selected capsule runs only with an implementation whose own capsule names the same operator,
provider and device (`KernelCapsule.isImplementationOf`).

A capsule has four contract fields, for shape safety, tensor layout, forward-value refinement and
the VJP, and each is a `Contract.Descriptor`: a claim about the operator together with the evidence
offered for it. There are five kinds of evidence (`Contract.Evidence`). The implementation may call
the canonical Lean definitions directly (`sharedDefinition`), a named check in the runtime may
enforce the claim (`runtimeGuard`), a named regression suite may test it (`testSuite`), the claim
may be assumed for a recorded reason (`trustedBoundary`), or no evidence may be needed, which only
the claim that there is no VJP allows (`notApplicable`). None of them is a proof that the
implementation refines the operator's semantics. The assurance policy decides which kinds a plan
may rely on (`AssurancePolicy.isEvidenceAccepted`): every policy accepts the first three, and a
trusted boundary only under `allowTrustedExternal`. `KernelCapsule.isContractAligned` checks that
each field states the claim it is for, so evidence for one claim cannot pass for another.

## Kernel tables

A run under settings (`TorchLean.Verify.Run`) picks a kernel for each step from its backend's
kernel table, a list of `KernelRow`s. A row says which operators it serves, the choices its runs of
an operator take (`Honors`: any choice the plan gives, as TorchLean's evaluator runs one; exactly
one choice, as a kernel with a fixed order; or some choice of a family, as a kernel whose order is
its own), the backend settings it runs under, the trusted items it rests on, and its evidence
(`KernelEvidence`): a claim with its proof; a claim proved for a Lean model of the kernel, with the
kernel's agreement with the model a trusted premise checked on fixtures; or no claim, the kernel's
behavior a trusted premise, in which case every run that uses the kernel is checked. A claim is a
proposition and the evidence a proof of it, so a row's name proves nothing. `KernelTable.pick`
takes, among the rows a node's settings admit, one with the strongest evidence, the first in table
order among equals (`List.min?` of the ranks, then `List.find?`), and `pick_mem`, `pick_ok` and
`pick_best` say so. The capsules, the registry and `chooseCapsuleFor?` are unchanged: only runs
under a spec read a kernel table.
-/

@[expose] public section

namespace TorchLean
namespace Backend

/-- Concrete tensor-layout convention named by a backend contract. -/
inductive TensorLayout where
  /-- TorchLean's ordinary typed tensor representation. -/
  | canonical
  /-- Contiguous CUDA tensor storage managed by LibTorch. -/
  | libTorchCUDAView
  deriving DecidableEq, Repr

/-- The four contract fields carried by every kernel capsule. -/
inductive Contract.Obligation where
  /-- Shape safety. -/
  | shape
  /-- Tensor-layout compatibility. -/
  | layout
  /-- Refinement of the forward value. -/
  | value
  /-- Refinement of the VJP, or its intended absence. -/
  | vjp
  deriving DecidableEq, Repr

/-- A structured backend obligation, independent of how evidence for it is obtained. -/
inductive Contract.Claim where
  /-- Inputs and outputs satisfy the shape rule associated with an operation. -/
  | shapeSafety (op : Op.Wire)
  /-- Runtime buffers use the declared layout for an operation. -/
  | layoutCompatibility (op : Op.Wire) (layout : TensorLayout)
  /-- Forward execution refines the canonical semantics of the operation. -/
  | valueRefinement (op : Op.Wire)
  /-- Local backward execution refines the canonical VJP semantics of the operation. -/
  | vjpRefinement (op : Op.Wire) (mode : VJPMode)
  /-- The capsule intentionally supplies no reverse-mode implementation. -/
  | vjpUnavailable (op : Op.Wire)
  deriving DecidableEq, Repr

/-- How a capsule justifies one part of its contract.

The constructors record engineering evidence and trust boundaries with their reasons, and none of
them turns a foreign implementation into a proved refinement.
-/
inductive Contract.Evidence where
  /-- The implementation calls the canonical definitions `names` directly, which records shared
  code, not a separate floating-point accuracy guarantee. Contracts write each name as a
  double-backtick literal, so a name that does not resolve fails to elaborate. -/
  | sharedDefinition (names : List Lean.Name)
  /-- A check in the runtime, named by `name`, enforces the claim at execution, such as the size and
  rank checks at the Lean/native boundary. -/
  | runtimeGuard (name : String)
  /-- The regression suite `name` tests the claim on its cases. -/
  | testSuite (name : String)
  /-- The claim is assumed, for the recorded `reason`; only a policy with `allowTrustedExternal`
  accepts it. -/
  | trustedBoundary (reason : String)
  /-- No evidence, accepted only for the claim `vjpUnavailable`, which needs none. -/
  | notApplicable
  deriving DecidableEq

instance : Repr Contract.Evidence where
  reprPrec evidence _ := Std.Format.text <| match evidence with
    | .sharedDefinition names => s!"sharedDefinition({", ".intercalate (names.map toString)})"
    | .runtimeGuard name => s!"runtimeGuard({name})"
    | .testSuite name => s!"testSuite({name})"
    | .trustedBoundary reason => s!"trustedBoundary({reason})"
    | .notApplicable => "notApplicable"

namespace AssurancePolicy

/-- Whether the policy admits contract evidence of this kind for `claim`. Only a claim that needs
no evidence, `vjpUnavailable`, may rest on `notApplicable`. -/
def isEvidenceAccepted (policy : AssurancePolicy) (claim : Contract.Claim) :
    Contract.Evidence → Bool
  | .trustedBoundary _ => policy.allowTrustedExternal
  | .sharedDefinition _ | .runtimeGuard _ | .testSuite _ => true
  | .notApplicable => claim matches .vjpUnavailable _

end AssurancePolicy

/-- A structured contract claim with its evidence and a human-readable explanation. A nonempty
`qualification` limits the claim, for instance by noting that values from a vendor math library are
not bit-exact to the Lean reference, and reports print it next to the claim. -/
structure Contract.Descriptor where
  /-- The claim, which names the operator it is about. -/
  claim : Claim
  /-- Human-readable explanation of the claim. -/
  summary : String
  /-- How the capsule justifies the claim. -/
  evidence : Evidence
  /-- A limit on the claim that reports print next to it, empty when there is none. -/
  qualification : String := ""
  deriving DecidableEq

instance : Repr Contract.Descriptor where
  reprPrec d _ := Std.Format.text s!"Contract.Descriptor({repr d.claim}, {repr d.evidence})"

/-- Ordering contract for reductions. Different valid orders need not be bitwise equal.

The fixed-left graph certificate propagates a reduction only when the selected capsule promises
the same left fold as the canonical tensor semantics (`fixed leftFold`).
-/
inductive ReductionPolicy where
  /-- The forward folds are in the given order (`Tensor.ReduceOrder`). -/
  | fixed (order : Tensor.ReduceOrder)
  /-- The forward folds are in the given order unless its checked arithmetic selects exact
  replay. -/
  | fixedOrExact (order : Tensor.ReduceOrder)
  /-- The forward folds each named order site in its order, the sites holding different orders,
  with exact replay after range loss where `exact`. -/
  | sites (orders : List (String × Tensor.ReduceOrder)) (exact : Bool)
  /-- The order is the implementation's own and need not be any `Tensor.ReduceOrder`. -/
  | implementationDefined
  /-- Neither the forward map nor the pullback adds terms, so no order applies. -/
  | notApplicable
  deriving DecidableEq, Repr

namespace ReductionPolicy

/-- Stable report label of a reduction order (`Tensor.ReduceOrder`): `left`, `pairwise`,
`blocked-<width>`, `tree`, `halving`, `split-<width>(<inner>,<outer>)`,
`stride-<lanes>(<inner>,<outer>)`, `reverse(<order>)` and `grid-<width>-<blocks>`, so that
`split 256 halving pairwise` reads `split-256(halving,pairwise)`. -/
def orderLabel : Tensor.ReduceOrder → String
  | .leftFold => "left"
  | .pairwise => "pairwise"
  | .blocked width => s!"blocked-{width}"
  | .ofTree _ => "tree"
  | .split width inner outer => s!"split-{width}({orderLabel inner},{orderLabel outer})"
  | .stride lanes inner outer => s!"stride-{lanes}({orderLabel inner},{orderLabel outer})"
  | .halving => "halving"
  | .reverse order => s!"reverse({orderLabel order})"
  | .grid width blocks => s!"grid-{width}-{blocks}"

/-- Stable report label for reduction order: `fixed-` and the order's `orderLabel`, followed by
`-or-exact` where checked arithmetic may select exact replay; for sites in different orders
`fixed-` and `site=order` for each site, comma-separated in brackets, as
`fixed-[mean=left,variance=pairwise]`. -/
def label : ReductionPolicy → String
  | .fixed order => s!"fixed-{orderLabel order}"
  | .fixedOrExact order => s!"fixed-{orderLabel order}-or-exact"
  | .sites orders exact =>
    s!"fixed-[{",".intercalate (orders.map fun (s, o) => s!"{s}={orderLabel o}")}]" ++
      if exact then "-or-exact" else ""
  | .implementationDefined => "implementation-defined"
  | .notApplicable => "n/a"

end ReductionPolicy

/-- Floating-point choices attached to one kernel capsule that numerical certificates consume. -/
structure NumericalPolicy where
  /-- The permitted reduction order. Other sources of numerical variation are left unspecified. -/
  reduction : ReductionPolicy
  deriving DecidableEq, Repr

namespace Contract.Claim

/-- Whether a claim has the kind and operation a capsule contract field expects. A VJP claim must
also fit the capsule's `vjpMode`: `vjpRefinement` for that mode when it is not `none`, and
`vjpUnavailable` when it is. -/
def isMatchForObligation (op : Op.Wire) (vjpMode : VJPMode) :
    Obligation → Claim → Bool
  | .shape, .shapeSafety claimOp => claimOp == op
  | .layout, .layoutCompatibility claimOp _ => claimOp == op
  | .value, .valueRefinement claimOp => claimOp == op
  | .vjp, .vjpRefinement claimOp claimMode =>
      claimOp == op && claimMode == vjpMode && claimMode != .none
  | .vjp, .vjpUnavailable claimOp => claimOp == op && vjpMode == .none
  | _, _ => false

end Contract.Claim

/-- Whether training through an operator with these inputs needs a local VJP: some input port
carries values, which receive a gradient. Random sources, top-`k` routing and `detach` read no
value port. -/
def isVJPRequired (ins : List Port) : Bool :=
  ins.any fun port => port.kind == .value

end Backend
end TorchLean

namespace TorchLean.Op.Wire

/-- Whether training through the operator with this wire record needs a local VJP: the decoded
operator has a value input. A record that does not decode needs one. -/
def isVJPRequired (w : Op.Wire) : Bool :=
  match Op.decode w with
  | some ⟨ins, _, _⟩ => Backend.isVJPRequired ins
  | none => true

/-- The wire record of a typed operator needs a local VJP exactly when the operator does: this links
`Op.Wire.isVJPRequired` to `Backend.isVJPRequired`. -/
theorem isVJPRequired_encode {ins outs : List Port} (op : Op ins outs) :
    (Op.encode ⟨ins, outs, op⟩).isVJPRequired = Backend.isVJPRequired ins := by
  simp [isVJPRequired, Op.decode_encode]

end TorchLean.Op.Wire

namespace TorchLean
namespace Backend

/-- A contract-carrying fast kernel or reference implementation. -/
structure KernelCapsule where
  /-- Name used in selection reports and runtime errors. -/
  name : String
  /-- The registered operator implemented by this capsule, attributes included. -/
  op : Op.Wire
  /-- Provider responsible for the implementation. -/
  provider : Provider
  /-- Device on which the implementation runs. -/
  device : Device
  /-- Assurance level the planner must accept before selection. -/
  trustLevel : TrustLevel
  /-- Whether the capsule supplies forward execution. -/
  supportsForward : Bool := true
  /-- Form of reverse-mode support supplied by the capsule. -/
  vjpMode : VJPMode := .none
  /-- Shape-safety claim and its evidence. -/
  shapeContract : Contract.Descriptor
  /-- Tensor-layout claim and its evidence. -/
  layoutContract : Contract.Descriptor
  /-- Forward-value refinement claim and its evidence. -/
  valueContract : Contract.Descriptor
  /-- Reverse-mode refinement claim and its evidence. -/
  vjpContract : Contract.Descriptor
  /-- Floating-point behavior consumed by numerical certificates. -/
  numericalPolicy : NumericalPolicy
  deriving DecidableEq, Repr

namespace KernelCapsule

/-- Whether each of the four descriptors states the claim of its field about the capsule's
operator: shape safety, layout compatibility and value refinement in the first three, and in the
VJP field VJP refinement in the capsule's `vjpMode` or, when that mode is `none`, `vjpUnavailable`
(`Contract.Claim.isMatchForObligation`).

The contract audit checks evidence field by field, so this guard is what keeps evidence for one
claim from counting for another, for example a value-refinement test placed in the shape field
from passing as shape evidence.
-/
def isContractAligned (c : KernelCapsule) : Bool :=
  c.shapeContract.claim.isMatchForObligation c.op c.vjpMode .shape &&
  c.layoutContract.claim.isMatchForObligation c.op c.vjpMode .layout &&
  c.valueContract.claim.isMatchForObligation c.op c.vjpMode .value &&
  c.vjpContract.claim.isMatchForObligation c.op c.vjpMode .vjp

/-- Compare registration identity only: name, operator, provider and device. Trust level, forward
and VJP support, contracts and numerical policy are ignored, so grouping kernels or comparing
assurance evidence needs full capsule equality. -/
def isSameIdentity (a b : KernelCapsule) : Bool :=
  a.name == b.name && a.op == b.op && a.provider == b.provider && a.device == b.device

/-- Validate the common part of an eager executor request: the requested operator, attributes
included, and device must be the capsule's.

How an operation invokes its provider is left to that operation, and the shared check saves every
runtime operation from reimplementing it before interpreting the capsule locally.
-/
def validateEagerRequest (c : KernelCapsule) (op : Op.Wire) (device : Device) :
    Except String Unit := do
  unless c.op == op do
    throw s!"capsule `{c.name}` implements `{c.op.tag}`, not `{op.tag}`"
  unless c.device == device do
    throw s!"capsule `{c.name}` targets `{c.device.cliName}`, not `{device.cliName}`"

/-- Whether an implementation whose own capsule is `entry` runs the selected capsule: both name the
same operator with its attributes, provider and device. Eager execution checks it before a LibTorch
CUDA entry runs. The check compares these labels alone, so it neither inspects the implementation
nor strengthens the selected capsule's evidence. -/
def isImplementationOf (entry selected : KernelCapsule) : Bool :=
  entry.op == selected.op && entry.provider == selected.provider && entry.device == selected.device

/-- Whether the assurance policy admits this capsule's trust level. -/
def isTrustCompatible (policy : KernelPolicy) (c : KernelCapsule) : Bool :=
  policy.assurance.isTrustAccepted c.trustLevel

/-- Whether the provider preference admits this capsule. -/
def isPreferenceCompatible (policy : KernelPolicy) (c : KernelCapsule) : Bool :=
  match policy.provider with
  | .auto => true
  | .prefer _ => true
  | .only p => p = c.provider

/-- Whether the capsule targets the policy's device. -/
def isDeviceCompatible (policy : KernelPolicy) (c : KernelCapsule) : Bool :=
  policy.device = c.device

/--
Whether the capsule's gradient support is compatible with the policy's `vjpMode`.

`none` is inference mode, where every capsule passes, including one that also advertises a VJP. In
`torchLeanTape` mode TorchLean owns the global tape and backward traversal, and a capsule may
implement its local VJP as TorchLean operations or as a named backend routine. `backend`
accepts only the backend routine. In both gradient modes an operator without a value input needs
no VJP, so any capsule for it passes. The maintained LibTorch routines run with gradient recording
disabled, and neither mode delegates a local or global graph to LibTorch autograd.
-/
def isVJPCompatible (policy : KernelPolicy) (c : KernelCapsule) : Bool :=
  match policy.vjpMode with
  | .none => true
  | .torchLeanTape =>
      c.vjpMode == .torchLeanTape || c.vjpMode == .backend || !c.op.isVJPRequired
  | .backend => c.vjpMode == .backend || !c.op.isVJPRequired

/-- Planner-side admissibility predicate for a single capsule. -/
def isAdmissible (policy : KernelPolicy) (c : KernelCapsule) : Bool :=
  c.supportsForward && c.isContractAligned && c.isTrustCompatible policy &&
      c.isPreferenceCompatible policy &&
    c.isDeviceCompatible policy && c.isVJPCompatible policy

end KernelCapsule

/-- One field of a contract without its operator. The field, the operator and the contract's layout
and VJP mode fix the claim, so a note keeps only the explanation, evidence and qualification. -/
structure Contract.Note where
  /-- Human-readable explanation of the field's claim. -/
  summary : String
  /-- How the capsule justifies the field's claim. -/
  evidence : Evidence
  /-- A limit on the field's claim, empty when there is none. -/
  qualification : String := ""
  deriving DecidableEq, Repr

/-- A capsule's contract without the operator it is offered for: its name, trust level, forward and
VJP support, the layout it assumes, the explanation and evidence of its four contract fields, and
its numerical policy. `KernelContract.capsule` builds the capsule of one operator. -/
structure KernelContract where
  /-- Name used in selection reports and runtime errors. -/
  name : String
  /-- Assurance level the planner must accept before selection. -/
  trustLevel : TrustLevel
  /-- Whether the capsule supplies forward execution. -/
  supportsForward : Bool := true
  /-- Form of reverse-mode support supplied by the capsule. With `none` the VJP field claims
  `vjpUnavailable`. -/
  vjpMode : VJPMode := .none
  /-- Tensor layout named by the layout claim. -/
  layout : TensorLayout
  /-- Explanation, evidence and qualification of the shape-safety claim. -/
  shapeNote : Contract.Note
  /-- Explanation, evidence and qualification of the tensor-layout claim. -/
  layoutNote : Contract.Note
  /-- Explanation, evidence and qualification of the forward-value refinement claim. -/
  valueNote : Contract.Note
  /-- Explanation, evidence and qualification of the reverse-mode claim. -/
  vjpNote : Contract.Note
  /-- Floating-point behavior consumed by numerical certificates. -/
  numericalPolicy : NumericalPolicy
  deriving DecidableEq, Repr

/-- The capsule of `op` under the contract, run by `provider` on `device`. Its identity and each of
its claims name the operator's wire record, and each field states the claim of its obligation
(`vjpUnavailable` when the contract's `vjpMode` is `none`) with its note's summary, evidence and
qualification. -/
def KernelContract.capsule (c : KernelContract) (provider : Provider) (device : Device)
    {ins outs : List Port} (op : Op ins outs) : KernelCapsule :=
  let w := Op.encode ⟨ins, outs, op⟩
  { name := c.name
    op := w
    provider
    device
    trustLevel := c.trustLevel
    supportsForward := c.supportsForward
    vjpMode := c.vjpMode
    shapeContract := { claim := .shapeSafety w, summary := c.shapeNote.summary,
                       evidence := c.shapeNote.evidence, qualification :=
                           c.shapeNote.qualification }
    layoutContract := { claim := .layoutCompatibility w c.layout,
                        summary := c.layoutNote.summary, evidence := c.layoutNote.evidence,
                        qualification := c.layoutNote.qualification }
    valueContract := { claim := .valueRefinement w, summary := c.valueNote.summary,
                       evidence := c.valueNote.evidence, qualification :=
                           c.valueNote.qualification }
    vjpContract :=
      { claim := match c.vjpMode with
          | .none => .vjpUnavailable w
          | mode => .vjpRefinement w mode
        summary := c.vjpNote.summary
        evidence := c.vjpNote.evidence
        qualification := c.vjpNote.qualification }
    numericalPolicy := c.numericalPolicy }

/-- An implementation table as the planner sees it: the capsule it offers for each registered
operator with its attributes, or `none`. Every offered capsule names the operator it is offered for
and the implementation's provider and device. -/
structure Implementation where
  /-- Name of the table. `Registry.validate` rejects two tables with the same name. -/
  name : String
  /-- Provider of every capsule the table offers. -/
  provider : Provider
  /-- Device of every capsule the table offers. -/
  device : Device
  /-- The capsule offered for an operator with its attributes, or `none`. -/
  capsule? : {ins outs : List Port} → Op ins outs → Option KernelCapsule
  /-- Every offered capsule names the operator it is offered for. -/
  capsule_op : ∀ {ins outs : List Port} (op : Op ins outs) (c : KernelCapsule),
    capsule? op = some c → c.op = Op.encode ⟨ins, outs, op⟩
  /-- Every offered capsule has the table's provider. -/
  capsule_provider : ∀ {ins outs : List Port} (op : Op ins outs) (c : KernelCapsule),
    capsule? op = some c → c.provider = provider
  /-- Every offered capsule has the table's device. -/
  capsule_device : ∀ {ins outs : List Port} (op : Op ins outs) (c : KernelCapsule),
    capsule? op = some c → c.device = device

instance : Repr Implementation where
  reprPrec i _ := Std.Format.text
    s!"Implementation({i.name}, {reprStr i.provider}, {i.device.cliName})"

namespace Implementation

/-- The implementation offering, for each operator that `contract?` maps to a contract, that
contract's capsule on `provider` and `device`. -/
def ofContracts (name : String) (provider : Provider) (device : Device)
    (contract? : {ins outs : List Port} → Op ins outs → Option KernelContract) :
    Implementation where
  name
  provider
  device
  capsule? op := (contract? op).map (·.capsule provider device op)
  capsule_op op c h := by
    obtain ⟨contract, -, rfl⟩ := Option.map_eq_some_iff.mp h
    rfl
  capsule_provider op c h := by
    obtain ⟨contract, -, rfl⟩ := Option.map_eq_some_iff.mp h
    rfl
  capsule_device op c h := by
    obtain ⟨contract, -, rfl⟩ := Option.map_eq_some_iff.mp h
    rfl

/-- The implementation offering exactly `capsule`, for every operator whose wire record is the
capsule's. -/
def single (name : String) (capsule : KernelCapsule) : Implementation where
  name
  provider := capsule.provider
  device := capsule.device
  capsule? op := if capsule.op = Op.encode ⟨_, _, op⟩ then some capsule else none
  capsule_op op c h := by
    by_cases hop : capsule.op = Op.encode ⟨_, _, op⟩
    · simp only [hop, ↓reduceIte, Option.some.injEq] at h
      exact h ▸ hop
    · simp [hop] at h
  capsule_provider op c h := by
    by_cases hop : capsule.op = Op.encode ⟨_, _, op⟩
    · simp only [hop, ↓reduceIte, Option.some.injEq] at h
      exact h ▸ rfl
    · simp [hop] at h
  capsule_device op c h := by
    by_cases hop : capsule.op = Op.encode ⟨_, _, op⟩
    · simp only [hop, ↓reduceIte, Option.some.injEq] at h
      exact h ▸ rfl
    · simp [hop] at h

/-- `impls` offers `c` for `op`: some implementation's capsule for `op` is `c`. -/
def Offers (impls : Array Implementation) {ins outs : List Port} (op : Op ins outs)
    (c : KernelCapsule) : Prop :=
  ∃ impl ∈ impls, impl.capsule? op = some c

/-- The capsules `impls` offers for `op`, in implementation order. -/
def candidates (impls : Array Implementation) {ins outs : List Port} (op : Op ins outs) :
    Array KernelCapsule :=
  impls.filterMap (·.capsule? op)

/-- A capsule is a candidate for `op` exactly when `impls` offers it for `op`. -/
theorem mem_candidates {impls : Array Implementation} {ins outs : List Port} {op : Op ins outs}
    {c : KernelCapsule} : c ∈ candidates impls op ↔ Offers impls op c := by
  simp [candidates, Offers, Array.mem_filterMap]

end Implementation

/--
Pick an admissible capsule for a registered operator from the capsules the implementations offer
for it, in implementation order.

`.auto` and `.only` return the first admissible candidate, and under `.only` admissibility already
excludes every other provider. `prefer provider` first searches that provider's admissible
capsules and then falls back to the first admissible candidate, so an admissible capsule of the
preferred provider wins wherever it sits in the implementation order.
-/
def chooseCapsuleFor? (policy : KernelPolicy) {ins outs : List Port} (op : Op ins outs)
    (impls : Array Implementation) : Option KernelCapsule :=
  let capsules := Implementation.candidates impls op
  let eligible := fun c => c.op == Op.encode ⟨ins, outs, op⟩ && c.isAdmissible policy
  match policy.provider with
  | .prefer provider =>
      (capsules.find? fun c => eligible c && c.provider == provider).orElse fun _ =>
        capsules.find? eligible
  | .auto | .only _ =>
      capsules.find? eligible

/-! ## Kernel tables -/

/-- **The choices a kernel's runs of an operator take**:
* `any`: the choice the plan gives it, as TorchLean's evaluator runs an operator at any choice
  (`Op.invokeAt`);
* `exactly c`: the one choice `c`, as a kernel with a fixed order runs, its outputs within
  `c.steps` words of those computed at `c`;
* `family rule steps fma`: some choice whose orders `rule` admits at the operator, at the operator's
  own schedules, with its partial sums in the result's format, its outputs within `steps` words of
  those computed at it and its products fused only where `fma`, as a kernel whose order is its own
  (`ReductionPolicy.implementationDefined`) runs. -/
inductive Honors where
  /-- The choice the plan gives. -/
  | any
  /-- Exactly this choice. -/
  | exactly (choice : Op.Choice)
  /-- Some choice of the family. -/
  | family (rule : Op.OrderRule) (steps : Nat) (fma : Bool)
  deriving DecidableEq, Repr, Inhabited

namespace Honors

/-- **The choices a kernel may run the operator `op` at**: every choice under `any`, the choice
itself under `exactly`, and under `family` the choices whose orders the rule admits at `op`, which
keep the operator's own schedules and the result's format for their partial sums, take no shortcut
(`Op.Choice.shortcuts`), lie within the steps and fuse products only where the family does. -/
def admits {ins outs : List Port} (op : Op ins outs) : Honors → Op.Choice → Prop
  | .any, _ => True
  | .exactly c, c' => c' = c
  | .family rule steps fma, c => rule.admits op c = true ∧
      (op.withChoice c).schedules = op.schedules ∧ c.accumulate = [] ∧ c.shortcuts = [] ∧
      c.steps ≤ steps ∧ (c.fma = true → fma = true)

end Honors

/-- **The evidence for a kernel**, by strength: a proof of its claim; a proof of the claim for a
Lean model of the kernel, with the kernel's agreement with the model a trusted premise checked on
the fixtures `agreement` names; or no claim, the kernel's behavior being the trusted premise
`premise`, so that every run that uses the kernel is checked. A claim is a proposition and its
evidence a proof of it, so a row's name or text proves nothing. -/
inductive KernelEvidence : Type where
  /-- A proof of the kernel's claim. -/
  | proved (claim : Prop) (h : claim)
  /-- A proof of the claim for a Lean model of the kernel, whose agreement with the kernel is
  checked. -/
  | model (claim : Prop) (h : claim) (agreement : String)
  /-- No claim: the kernel's behavior is a trusted premise, and each run that uses it is
  checked. -/
  | checked (premise : String)

-- Lean's equation for two proofs of claims, which proof irrelevance leaves to the claims, is one
-- that simp proves.
attribute [nolint simpNF] KernelEvidence.proved.injEq

namespace KernelEvidence

/-- The strength of evidence, the strongest first: `0` for a proof, `1` for a proved model, `2`
for a checked kernel. -/
def rank : KernelEvidence → Nat
  | .proved .. => 0
  | .model .. => 1
  | .checked _ => 2

/-- How reports name the evidence. -/
def label : KernelEvidence → String
  | .proved .. => "proved"
  | .model _ _ agreement => s!"proved for its Lean model, its agreement with the model checked \
      on {agreement}"
  | .checked premise => s!"checked on each run, trusting {premise}"

end KernelEvidence

/-- **A row of a backend's kernel table**: a kernel, the operators it serves, the choice the
backend's entry is called at to run it, the choices its runs of an operator take, the settings of
the backend it runs under (by the names the backend gives them, each with its value), the trusted
items it rests on beyond its evidence, and its evidence. A backend selects its entry by the
operator it is handed, so a kernel that runs an operator in an order of its own is reached by
calling the entry of the operator at another order (`launch`); what the runs are is `honors`,
stated of the operator itself. -/
structure KernelRow where
  /-- The kernel's name in plans and reports. -/
  name : String
  /-- Whether the kernel runs the operator. -/
  serves : {ins outs : List Port} → Op ins outs → Bool
  /-- The choice at which the backend's entry of an operator is called to run the kernel: the
  operator as it is, unless the row says otherwise. -/
  launch : {ins outs : List Port} → Op ins outs → Op.Choice := fun _ => {}
  /-- The choices its runs of an operator take. -/
  honors : {ins outs : List Port} → Op ins outs → Honors
  /-- The backend settings the kernel runs under, each with its value. -/
  settings : List (String × Bool) := []
  /-- The trusted items the kernel rests on beyond its evidence, such as the compiler that turns a
  proved source into the launched kernel. -/
  trusted : List String := []
  /-- The evidence for the kernel. -/
  evidence : KernelEvidence

/-- A backend's kernel table: its rows, in the order in which rows of equal evidence are
preferred. -/
abbrev KernelTable : Type := List KernelRow

namespace KernelTable

/-- **The row a node takes**: among the rows of `table` that `ok` accepts (rows that serve the
node's operator and whose choices the node's settings admit), one with the strongest evidence, the
first in table order among equals; `none` where `ok` accepts none. -/
def pick (table : KernelTable) (ok : KernelRow → Bool) : Option KernelRow :=
  let rows := table.filter ok
  (rows.map fun k => k.evidence.rank).min?.bind fun r => rows.find? (·.evidence.rank == r)

/-- A picked row is a row of the table that `ok` accepts. -/
theorem pick_mem {table : KernelTable} {ok : KernelRow → Bool} {k : KernelRow}
    (h : pick table ok = some k) : k ∈ table ∧ ok k = true := by
  simp only [pick, Option.bind_eq_some_iff] at h
  obtain ⟨_, -, hk⟩ := h
  exact List.mem_filter.mp (List.mem_of_find?_eq_some hk)

/-- A picked row's evidence is at least as strong as that of every row `ok` accepts. -/
theorem pick_best {table : KernelTable} {ok : KernelRow → Bool} {k k' : KernelRow}
    (h : pick table ok = some k) (hk' : k' ∈ table) (hok : ok k' = true) :
    k.evidence.rank ≤ k'.evidence.rank := by
  simp only [pick, Option.bind_eq_some_iff] at h
  obtain ⟨r, hr, hk⟩ := h
  have hrank : k.evidence.rank = r := by simpa using List.find?_some hk
  rw [hrank]
  exact (List.min?_eq_some_iff.mp hr).2 _
    (List.mem_map.mpr ⟨k', List.mem_filter.mpr ⟨hk', hok⟩, rfl⟩)

/-- A node takes some row exactly where `ok` accepts a row of the table. -/
theorem pick_ok {table : KernelTable} {ok : KernelRow → Bool} :
    (pick table ok).isSome ↔ ∃ k ∈ table, ok k = true := by
  constructor
  · intro h
    obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp h
    exact ⟨k, pick_mem hk⟩
  · rintro ⟨k, hk, hok⟩
    have hne : ((table.filter ok).map fun k => k.evidence.rank) ≠ [] := by
      simp only [ne_eq, List.map_eq_nil_iff, List.filter_eq_nil_iff, not_forall, not_not]
      exact ⟨k, hk, hok⟩
    obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp (List.isSome_min?_of_ne_nil hne)
    obtain ⟨k₀, hk₀, hrk⟩ := List.mem_map.mp (List.min?_mem hr)
    have hfind : ((table.filter ok).find? (·.evidence.rank == r)).isSome :=
      List.find?_isSome.mpr ⟨k₀, hk₀, by simp [hrk]⟩
    obtain ⟨k₁, hk₁⟩ := Option.isSome_iff_exists.mp hfind
    simp only [pick, hr, Option.bind_some, hk₁, Option.isSome_some]

end KernelTable

end Backend
end TorchLean
