/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Profile
public import TorchLean.NN.IR.Choices
public import TorchLean.CUDA.Kernel.Matmul.Spec
public import TorchLean.Verify.LibTorch.TreeSum
public import TorchLean.Verify.Run.Allowed

/-!
# The kernel tables of TorchLean's backends

A run under settings (`TorchLean.Verify.Run`) picks, at each step of a typed program, a kernel
from its backend's kernel table (`Backend.KernelTable`): a row that serves the step's operator,
whose choices the step's entry of the resolved choices admits (`Honors.within`), with the strongest
evidence. This module gives the check of a row against an entry, with its soundness, and the rows of
TorchLean's two backends.

* `Honors.within h E d op`: every choice a kernel's runs of `op` may take under `h` is one the
  entry `E` admits at element type `d`. `Honors.fix` first turns `any`, the evaluator's, into the
  choice it runs at: the operator's own where `E` admits it, and otherwise the choice `witness` the
  caller gives. `within_sound` proves the check.
* `evaluatorRow`, the table of `lean`: TorchLean's evaluator on the reference runtime, at the
  choice the plan gives each step. It is proved: a run of the reference runtime at choices a
  predicate admits is one the typed program allows under it (`IR.programRunAt_allowed`).
* The rows of `cuda`, which `cudaTableWith` (`TorchLean.Verify.Run`) lists at each step: the rows of
  the capsules the CUDA session's maintained profile selects for the step's operator (`capsuleRow`,
  `Backend.Profile.libTorchCUDA`) at each choice its entry may be called at (`launchChoices`), a
  capsule's choices read from its reduction policy (`ReductionPolicy`) and from the CUDA Math API's
  bound on its function at the step's precision (`Op.Ulps.window?`). A capsule with an order of its
  own, or whose policy does not name the order of each of the operator's order sites, runs some
  order of the family `anyStart` admits, and fuses products where its operator is a product, a
  convolution or an attention (`Op.Kind`): no row is taken to run the operator's own order unless it
  says so. The capsule rows are checked: their claims are the vendor's documentation, trusted
  premises listed in TorchLean's `docs/TRUST_BOUNDARIES.md`, and every run that uses one is checked.
  Two rows have proofs: the reproducible product (`reproducibleMatmulRow`, under
  `torchlean.reproducible_matmul`), proved for its source (`Kernel.Matmul.source_refines_spec`), the
  emitter and the runtime compiler trusted; and the flat sum under deterministic mode
  (`treeSumRow`), proved for its Lean model (`LibTorch.reduce_sum_cudaTree_mem_allowed`), the native
  sum's agreement with the model checked on fixtures. Both are the kernels the entry of the left
  fold runs under their setting, so they serve an operator that declares any order.

The rows only describe kernels: which kernel a node runs is the plan's, and the capsules, the
registry and their selection are unchanged.
-/

@[expose] public section

namespace TorchLean

open Backend
open IR (Choices DType)

namespace Op.OrderRule

/-- The order rules by the choices they admit: `pinned`, `covering`, `anyStart`. -/
def rank : Op.OrderRule → Nat
  | .pinned => 0
  | .covering => 1
  | .anyStart => 2

/-- A rule of lower rank admits only choices a rule of higher rank admits. -/
theorem admits_of_rank_le {r r' : Op.OrderRule} (h : r.rank ≤ r'.rank) {ins outs : List Port}
    {op : Op ins outs} {c : Op.Choice} (hc : r.admits op c = true) : r'.admits op c = true := by
  cases r <;> cases r' <;> simp only [rank] at h <;> first
    | exact hc
    | omega
    | exact pinned_le_covering _ _ op c hc
    | exact covering_le_anyStart _ _ op c hc
    | exact covering_le_anyStart _ _ op c (pinned_le_covering _ _ op c hc)

end Op.OrderRule

namespace Backend.Honors

variable {ins outs : List Port}

/-- The choice a kernel runs `op` at under the entry `E`, where the plan fixes it: under `any`,
the empty choice, which keeps the operator as it is, where `E` admits it at `d`, and `witness`
otherwise; every other form as it is. -/
def fix (h : Honors) (E : Choices.Entry) (d : DType) (op : Op ins outs) (witness : Op.Choice) :
    Honors :=
  match h with
  | .any => .exactly (if E.admits d op {} then {} else witness)
  | h => h

/-- **Whether every choice a kernel's runs of `op` may take is one the entry `E` admits** at the
element type `d`, taking no shortcut: the choice itself under `exactly`, where it takes none; under
`family`, a rule no wider than the entry's, no listed order site of `op` unless the family pins it
to a listed order, fused products only where the entry lets them, the result's format for the
partial sums where `op` has an order site, and no more steps than the entry's; never under `any`,
which `fix` resolves first. -/
def within (h : Honors) (E : Choices.Entry) (d : DType) (op : Op ins outs) : Bool :=
  match h with
  | .any => false
  | .exactly c => E.admits d op c && c.shortcuts.isEmpty
  | .family rule steps fma =>
      decide (rule.rank ≤ E.rule.rank) &&
        E.orders.all (fun site => (op.orders.lookup site.1).all fun own =>
          rule == .pinned && site.2.contains own) &&
        (!fma || E.fma) && (op.orders.isEmpty || E.accumulate.admits d none) &&
        decide (steps ≤ E.steps)

/-- Looking up a name in a list whose values a map changes, name by name, looks it up in the list
and maps the value. -/
theorem lookup_map_values {β : Type} (l : List (String × β)) (f : String → β → β) (k : String) :
    (l.map fun q => (q.1, f q.1 q.2)).lookup k = (l.lookup k).map (f k) := by
  induction l with
  | nil => rfl
  | cons q l ih =>
    by_cases hk : k = q.1
    · subst hk; simp [List.lookup]
    · have : (k == q.1) = false := by simpa using hk
      simp [List.lookup, this, ih]

/-- **The check is sound**: where `within` holds, every choice the kernel's runs of `op` may take
is one the entry admits. -/
theorem within_sound {h : Honors} {E : Choices.Entry} {d : DType} {op : Op ins outs}
    (hw : h.within E d op = true) {c : Op.Choice} (hc : h.admits op c) :
    E.admits d op c = true := by
  match h, hw, hc with
  | .exactly c', hw, hc =>
    cases hc
    simp only [within, Bool.and_eq_true] at hw
    exact hw.1
  | .family rule steps fma, hw, ⟨hrule, hsched, hacc, _, hsteps, hfma⟩ =>
    simp only [within, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, Bool.not_eq_true',
      List.all_eq_true] at hw
    obtain ⟨⟨⟨⟨hrank, horders⟩, hEfma⟩, hEacc⟩, hEsteps⟩ := hw
    have hord : ((op.withChoice c).orders) =
        op.orders.map fun q => (q.1, (c.orders.lookup q.1).getD q.2) := by
      simp [Op.withChoice]
    simp only [Choices.Entry.admits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
    refine ⟨⟨⟨⟨⟨Op.OrderRule.admits_of_rank_le hrank hrule, fun site hs => ?_⟩, fun q hq => ?_⟩,
      ?_⟩, ?_⟩, by omega⟩
    · have hsite := horders site hs
      cases hl : op.orders.lookup site.1 with
      | none =>
        rw [hord, lookup_map_values (f := fun s o => (c.orders.lookup s).getD o), hl]
        rfl
      | some own =>
        rw [hl] at hsite
        simp only [Option.all_some, Bool.and_eq_true, beq_iff_eq] at hsite
        obtain ⟨rfl, hown⟩ := hsite
        have hpin : (op.withChoice c).orders = op.orders := by
          simp only [Op.OrderRule.admits, Bool.and_eq_true, beq_iff_eq] at hrule
          exact hrule.1
        rw [hpin, hl]
        exact hown
    · rw [hsched, List.zip, List.zipWith_self] at hq
      obtain ⟨a, -, rfl⟩ := List.mem_map.1 hq
      simp
    · cases hcf : c.fma
      · rfl
      · simp only [Bool.not_true, Bool.false_or]
        rcases hEfma with h | h
        · exact absurd (hfma hcf) (by simp [h])
        · exact h
    · simp only [hacc, List.isEmpty_nil, ↓reduceIte]
      rcases hEacc with h | h
      · simp [h]
      · simp [h]

/-- **A kernel's runs take no shortcut** where `within` holds. -/
theorem shortcuts_of_within {h : Honors} {E : Choices.Entry} {d : DType} {op : Op ins outs}
    (hw : h.within E d op = true) {c : Op.Choice} (hc : h.admits op c) : c.shortcuts = [] := by
  match h, hw, hc with
  | .exactly c', hw, hc =>
    cases hc
    simp only [within, Bool.and_eq_true, List.isEmpty_iff] at hw
    exact hw.2
  | .family _ _ _, _, ⟨_, _, _, hsc, _⟩ => exact hsc

/-- Why the choices of a kernel are not all ones the entry `E` admits at `op`, as a refusal says
it. -/
def why {ins outs : List Port} (h : Honors) (E : Choices.Entry) (op : Op ins outs) : String :=
  let steps (k : Nat) := s!"its outputs lie up to {k} words from the computed ones, and the \
    settings allow {E.steps}"
  match h with
  | .any => "it runs at the choice the plan gives"
  | .exactly c =>
    if !c.orders.isEmpty && !E.orders.isEmpty then
      "it runs " ++ ", ".intercalate (c.orders.map fun q =>
        s!"`{q.1}` in the {ReductionPolicy.orderLabel q.2} order")
    else if c.fma && !E.fma then "it fuses products into the additions that take them"
    else if c.steps > E.steps then steps c.steps
    else if !c.shortcuts.isEmpty then "it takes a shortcut"
    else "the choice it runs at is not one the settings admit"
  | .family rule k fma =>
    if rule.rank > E.rule.rank || E.orders.any (fun s => (op.orders.lookup s.1).isSome) then
      "it runs its sums in an order of its own"
    else if fma && !E.fma then "it may fuse products into the additions that take them"
    else if k > E.steps then steps k
    else "the choices it may take are not all ones the settings admit"

/-- Whether a kernel's outputs of `op` are not the ones the reference runtime computes at a choice
the plan knows: they lie some words from them, or its reductions run in an order of its own, which
changes them, if only in the payload of a NaN. A run records them, so that its check reads them. -/
def recorded {ins outs : List Port} (h : Honors) (op : Op ins outs) : Bool :=
  match h with
  | .any => false
  | .exactly c => 0 < c.steps
  | .family _ steps _ => 0 < steps || !op.orders.isEmpty

/-- **The choices of a kernel of `op` that runs its reductions in an order of its own**, at a step
whose settings are the entry `E`, its outputs within `steps` words and its products fused where
`fma`. At an operator without an order site, whose kind fuses none, that is the operator as it is.
At one with order sites it is some order of each that `anyStart` admits; where the settings do not
leave every order free, a maximum or a minimum, whose values no order changes (`Op.readsOrder`),
still has a kernel they admit, at the choice the plan gives, whose outputs the kernel's are up to
the payload of a NaN. An operator without an order site may still add terms (`rfft`,
`selectiveScan`, `smoothMaxPool`): it has one order, its rule's, and a kernel that adds them in
another gives a run that its check refuses unless the bits agree. -/
def ownOrder {ins outs : List Port} (E : Choices.Entry) (op : Op ins outs) (steps : Nat)
    (fma : Bool) : Honors :=
  if op.orders.isEmpty then .exactly { steps }
  else if op.readsOrder || E.rule == .anyStart && E.orders.isEmpty then .family .anyStart steps fma
  else .any

end Backend.Honors

/-- Whether a row runs where the switches `active` are on and the others off: each of its settings
holds there. -/
def Backend.KernelRow.runsUnder (row : Backend.KernelRow) (active : List String) : Bool :=
  row.settings.all fun (name, v) => active.contains name == v

/-- Whether ATen's kernel of an operator of kind `k` may fuse a product into the addition that
takes it: the products, convolutions and attentions, which ATen computes with cuBLAS and cuDNN. -/
def Op.Kind.fusesProducts : Op.Kind → Bool
  | .matmul | .conv | .attention => true
  | _ => false

end TorchLean

namespace TorchLean.IR

open Backend

/-! ## TorchLean's evaluator -/

/-- **TorchLean's evaluator as a kernel**, the one row of `lean`'s table: it runs every operator of
a typed program at the choice the plan gives on the reference runtime, and such a run is one the
program allows under every predicate the plan's choices meet (`programRunAt_allowed`). -/
def evaluatorRow : KernelRow where
  name := "TorchLean's evaluator"
  serves _ := true
  honors _ := .any
  evidence := .proved (type_of% @programRunAt_allowed) @programRunAt_allowed

/-! ## LibTorch on CUDA -/

/-- The names of the settings the CUDA rows run under, as `LibTorch.settingNames` gives them. -/
def reproducibleMatmulSetting : String := "torchlean.reproducible_matmul"

/-- The name of strict deterministic mode, as `LibTorch.settingNames` gives it. -/
def deterministicSetting : String := "torch.are_deterministic_algorithms_enabled()"

/-- **The choices a capsule's runs of `op` take** at a step of precision `prec` whose settings are
the entry `E`: each order site of `op` in the order its reduction policy names for it, or else in
some order `anyStart` admits, at the operator's own schedules, its outputs within the CUDA Math
API's bound on its function (`Op.Ulps.window?`, `0` for an operator without an accuracy entry), and
its products fused where its kind's are (`Honors.ownOrder`). An order of the kernel's own, a site
the policy does not name, and a policy of no order at an operator with an order site all give the
family where the entry leaves every order free, and elsewhere only a maximum or a minimum has a
choice: the operator's own order is assumed only where it has no order site (`Honors.ownOrder`).
`none` for a function without a stated CUDA bound at the precision, and for a policy with exact
replay, which is no choice of the operator. -/
def capsuleHonors (c : KernelCapsule) {ins outs : List Port} (op : Op ins outs)
    (prec : Option Op.Ulps.Precision) (E : Choices.Entry) : Option Honors := do
  let steps ← match op.ulpsEntry, prec with
    | none, _ => some 0
    | some u, some p => u.window? .cuda p
    | some _, none => none
  let own := Honors.ownOrder E op steps op.kind.fusesProducts
  match c.numericalPolicy.reduction with
  | .fixed order => some (.exactly { orders := op.orders.map (·.1, order), steps })
  | .sites orders false =>
    match op.orders.mapM fun q => (orders.lookup q.1).map (q.1, ·) with
    | some named => some (.exactly { orders := named, steps })
    | none => some own
  | .implementationDefined | .notApplicable => some own
  | .fixedOrExact _ | .sites _ true => none

/-- **The row of a LibTorch capsule** whose entry is called at the choice `launch` of an operator,
at a step of precision `prec` and the entry `E`: it serves an operator that is the capsule's at
`launch` where `capsuleHonors` gives its choices there, takes them, and is checked: that the
capsule's entry computes as its value contract says, within the vendor's bound, is a trusted
premise, and every run that uses it is checked against the run's settings. A capsule in an order of
its own keeps that claim under every switch: the deterministic and the reproducible kernels run in
orders of the same family. -/
def capsuleRow (c : KernelCapsule) (launch : Op.Choice) (prec : Option Op.Ulps.Precision)
    (E : Choices.Entry) : KernelRow where
  name := c.name
  serves op := c.op == Op.encode ⟨_, _, op.withChoice launch⟩ &&
    (capsuleHonors c (op.withChoice launch) prec E).isSome
  launch _ := launch
  honors op := (capsuleHonors c (op.withChoice launch) prec E).getD (.exactly {})
  evidence := .checked s!"the value contract of `{c.name}`"

/-- **The choices the CUDA entries of `op` may be called at** under the entry `E` of its step: the
operator as it is, every order site in the left fold, at which LibTorch's own kernels run in orders
of their own, and each assignment of orders to its sites, of those `E` lists at a site, and where it
lists none and leaves the order free, the operator's own and the pairwise order, which LibTorch's
kernels of an exact order run; each once, and only those the operator's check passes. -/
def launchChoices (E : Choices.Entry) {ins outs : List Port} (op : Op ins outs) : List Op.Choice :=
  let free (own : Tensor.ReduceOrder) := if E.rule == .pinned then [own] else [own, .pairwise]
  let listed := op.orders.map fun q => ((E.orders.lookup q.1).getD (free q.2)).map (q.1, ·)
  let leftFolds := op.orders.map fun q => (q.1, Tensor.ReduceOrder.leftFold)
  ((op.orders :: leftFolds :: listed.sections).dedup.map fun orders =>
    if orders == op.orders then {} else { orders }).filter fun c =>
      (op.withChoice c).check matches .ok _

/-- **The reproducible matrix product**, under `torchlean.reproducible_matmul`: it serves the
operators whose entries are dot products (`Op.dotCount?`: `matmul` and `contract`), whatever order
they declare, by the entry of the left fold, at the choice of its tree (`Kernel.Matmul.choice`:
blocks of 32 terms, products fused). Its kernels are proved to
compute results the operator's spec with fused products allows
(`Kernel.Matmul.source_refines_spec`), the emitter and the runtime compiler that turn the source
into the launched kernel trusted. -/
def reproducibleMatmulRow : KernelRow where
  name := "the reproducible product"
  serves op := op.dotCount?.isSome
  launch op := { orders := op.orders.map (·.1, .leftFold) }
  honors op := .exactly (Kernel.Matmul.choice op (op.dotCount?.getD 0))
  settings := [(reproducibleMatmulSetting, true)]
  trusted := ["the emitter and the runtime compiler: the launched kernel computes as its source \
    denotes (`Kernel.CUDA.Thread.Denotes`, `Kernel.CUDA.Block.Denotes`)"]
  evidence := .proved (type_of% @Kernel.Matmul.source_refines_spec)
    @Kernel.Matmul.source_refines_spec

/-- Whether `op` is a flat sum, a sum that keeps no axis (`Shape.otherAxes`), whose order
deterministic mode fixes. -/
def isFlatSum {ins outs : List Port} : Op ins outs → Bool
  | .reduce (s := s) .sum axes _ _ _ => (s.otherAxes axes).isEmpty
  | _ => false

/-- **The flat sum under deterministic mode**, whatever order it declares, by the entry of the left
fold: the native sum follows the tree of `LibTorch.reduceSumTree` (`Tensor.ReduceOrder.cudaTree`).
Its Lean model is proved to be a result the sum's zero-start order family allows, at every shape,
axes and declared order (`LibTorch.reduce_sum_cudaTree_mem_allowed`); that the native sum agrees
with the model is checked on fixtures. -/
def treeSumRow : KernelRow where
  name := "the deterministic flat sum"
  serves op := isFlatSum op
  launch op := { orders := op.orders.map (·.1, .leftFold) }
  honors op := .exactly { orders := op.orders.map (·.1, Tensor.ReduceOrder.cudaTree) }
  settings := [(deterministicSetting, true)]
  evidence := .model (type_of% @LibTorch.reduce_sum_cudaTree_mem_allowed)
    @LibTorch.reduce_sum_cudaTree_mem_allowed
    "TorchLeanTest/CUDA/ReduceTree.lean and TorchLeanTest/CUDA/Order.lean"

end TorchLean.IR
