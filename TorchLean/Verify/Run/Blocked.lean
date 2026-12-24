/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Kernel

/-!
# FloatLib's blocked kernel of a dot product

FloatLib's `BlockedDot.kernelEntry` computes a dot product in a fixed order: blocks of `w` terms,
in each a chain of fused multiply-adds from zero, and the block partials added from left to right.
With IEEE 754 arithmetic that fixes the bits of every result, whatever the shape of the call. This
module makes it a kernel of every operator whose entries are dot products (`Op.dotCount?`:
`Op.matmul` and `Op.contract`), at every block width and format:

* `blockedFmaTree w n`: the kernel's tree over `n` terms, its zeros as the start leaves `none`,
  and `blockedFmaChoice w op`, the choice it runs `op` at: every
  order site in the order of that tree, products fused;
* `Op.dotSpec_blockedFma`: at that choice, the output whose entries are `kernelEntry` at the
  scalar's fused multiply-add is one the operator's dot reading allows (`Op.dotSpec`), whatever the
  accumulators;
* `OpKernel.blockedFma w f op`, the kernel, and `OpKernel.blockedFma_honors`: it honors its choice
  wherever the operator runs, so its results are allowed wherever settings admit the choice
  (`OpKernel.allowed_of_admits`).

A plan does not take a kernel whose choice fuses products (`witnessable`): such a kernel is proved,
and serves no step of `run`.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics (ReductionTree)
open FloatLib.Numerics.BlockedDot (kernelEntry)

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] {ins outs : List Port}

/-- The terms of a dot product of `n` terms read at every index, `0` past the last. -/
def Op.Dots.extend {β : Type} [Zero β] {n : Nat} (a : Fin n → β) (i : Nat) : β :=
  if h : i < n then a ⟨i, h⟩ else 0

/-- **The tree of FloatLib's blocked kernel** over `n` terms in blocks of `w`: in each block a chain
from a zero through its terms, and the block partials added from left to right, every zero a start
leaf `none` (`FusedDot.Witness.kernel`). -/
def blockedFmaTree (w n : Nat) : ReductionTree (Option Nat) :=
  (FusedDot.Witness.kernel w n false).map fun l => l.term?.map Fin.val

/-- **The choice of FloatLib's blocked kernel** at `op`: every order site of `op` in the order of
the kernel's tree over the operator's count of terms, products fused, partial sums in the result's
format. -/
def blockedFmaChoice (w : Nat) (op : Op ins outs) : Op.Choice :=
  { orders := op.orders.map fun q =>
      (q.1, (FusedDot.Witness.kernel w (op.dotCount?.getD 0) false).order),
    fma := true }

/-- **FloatLib's blocked kernel is a result of a dot-product operator at its choice**: where the
operator at the choice passes its checks on inputs at its ports and has the dot products `d`, the
output whose entries are `kernelEntry` of their terms, at the scalar's fused multiply-add and
addition, is one `Op.dotSpec acc` allows, for every accumulator arithmetic `acc`. -/
theorem Op.dotSpec_blockedFma {w : Nat} (hw : 0 < w) (acc : Op.Accumulators α) {op : Op ins outs}
    (hne : op.orders ≠ []) {xs : List (ErasedValue α)} {vs : Port.Values α ins}
    {rule : Op.Rule α ins outs} {d : Op.Dots α}
    (hck : (op.withChoice (blockedFmaChoice w op)).withLeftFold.check = .ok ())
    (hvs : Port.Values.ofErased ins xs = .ok vs)
    (hr : (op.withChoice (blockedFmaChoice w op)).rule? (α := α) = some rule)
    (hval : rule.validate vs = .ok ())
    (hd : (op.withChoice (blockedFmaChoice w op)).dots? vs = some d) :
    Op.dotSpec acc (blockedFmaChoice w op) op xs (d.output fun o =>
      kernelEntry (Op.nativeDot (α := α)).fma (· + ·) 0 (Op.Dots.extend (d.left o))
        (Op.Dots.extend (d.right o)) w d.count none) := by
  have hcount : op.dotCount? = some d.count := by
    rw [← Op.dotCount?_withChoice op (blockedFmaChoice w op), Op.dotCount?_of_dots? hd]
  have hord : d.order = (FusedDot.Witness.kernel w d.count false).order := by
    have h1 := Op.order?_of_dots? hd
    rw [Op.order?_withChoice_const op _ rfl hne, hcount] at h1
    exact (Option.some.inj h1).symm
  simp only [Op.dotSpec, hcount, Option.isSome_some, ↓reduceIte]
  refine ⟨vs, rule, d, hck, hvs, hr, hval, hd, _, rfl, fun o =>
    ⟨⟨α, Op.nativeDot⟩, by simp [Op.Choice.dots, blockedFmaChoice],
      FusedDot.Witness.kernel w d.count false, ⟨?_, .inl rfl⟩,
      FusedDot.Witness.admissible_kernel hw _ false, ?_⟩⟩
  · rw [hord]
    exact FusedDot.Witness.follows_order (FusedDot.Witness.admissible_kernel hw _ false)
  · have key := FusedDot.Dot.native_eval_kernel (Op.nativeDot (α := α)).fma w d.count none
      (Op.Dots.extend (d.left o)) (Op.Dots.extend (d.right o))
    have hl : (fun i : Fin d.count => Op.Dots.extend (d.left o) i) = d.left o :=
      funext fun i => by simp [Op.Dots.extend]
    have hr' : (fun i : Fin d.count => Op.Dots.extend (d.right o) i) = d.right o :=
      funext fun i => by simp [Op.Dots.extend]
    rw [hl, hr'] at key
    exact key

omit [Context α] [Op.Capabilities α] in
/-- The output of a dot-product operator reads at its output ports, as the values it erases to. -/
theorem Op.Dots.ofErased_output {op : Op ins outs} {vs : Port.Values α ins} {d : Op.Dots α}
    (hd : op.dots? vs = some d) (entry : d.shape.Coord → α) :
    ∃ v, Port.Values.ofErased outs (d.output entry) = .ok v ∧
      Port.Values.toErased outs v = d.output entry := by
  obtain rfl := Op.outs_of_dots? hd
  exact ⟨(Tensor.ofCoordFn entry, ()), by
    simp [Op.Dots.output, Port.Values.ofErased, Port.read_self, pure, Except.pure, bind,
      Except.bind], rfl⟩

end TorchLean

namespace TorchLean.IR

open FloatLib.Numerics.BlockedDot (kernelEntry)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)
open IR.Program (Machine)

variable {ins outs : List Port}

/-- **FloatLib's blocked kernel of a dot-product operator** at the format `f`: each output entry is
`kernelEntry` of its terms in blocks of `w`, at the scalar's fused multiply-add and addition,
claimed at `blockedFmaChoice w op`. -/
def OpKernel.blockedFma (w : Nat) (f : FloatFormat) (op : Op ins outs) : OpKernel f op where
  run vs := match (op.withChoice (blockedFmaChoice w op)).dots? vs with
    | some d => Port.Values.ofErased outs (d.output fun o =>
        kernelEntry (Op.nativeDot (α := _)).fma (· + ·) 0 (Op.Dots.extend (d.left o))
          (Op.Dots.extend (d.right o)) w d.count none)
    | none => .error "kernel: the operator computes no dot products"
  choice := blockedFmaChoice w op

/-- **FloatLib's blocked kernel honors its choice** at every positive block width and format, at a
dot-product operator with an order site that has a value port and is no custom operation, whose
program passes its checks and has an input, and that runs at the kernel's orders on every input: the
kernel returns an output its dot reading allows there (`Op.dotSpec_blockedFma`). -/
theorem OpKernel.blockedFma_honors {w : Nat} (hw : 0 < w) (f : FloatFormat) (op : Op ins outs)
    (hdots : op.dotCount?.isSome = true) (hne : op.orders ≠ [])
    (hscalar : (ins ++ outs).any (·.kind.isScalar) = true)
    (hcustom : (Program.Step.node (.op ⟨ins, outs, op⟩ (opRefs ins))).custom? = none)
    (hcheck : (opProgram (.binary f) op).program.check Machine.reference = .ok ())
    (hinputs : ∀ q ∈ ins, Nonempty (@Port.Carrier (Machine.reference.CarrierAt (some (.binary f)))
      (Machine.reference.storageAt (some (.binary f))) q))
    (hrun : ∀ {α : Type} [Storage α] [Context α] [Op.Capabilities α] (xs : List (ErasedValue α))
      (vs : Port.Values α ins), Port.Values.ofErased ins xs = .ok vs →
      ∃ ys, op.invokeAt (blockedFmaChoice w op) xs = .ok ys) :
    (OpKernel.blockedFma w f op).Honors :=
  OpKernel.honors_of_allows _ hscalar hcustom hcheck hinputs fun ctx _ => by
    let _ := Machine.reference.storage (.binary f)
    let _ := ctx
    let _ := Machine.reference.capabilities (.binary f)
    intro xs vs hvs
    obtain ⟨ys, hys⟩ := hrun xs vs hvs
    obtain ⟨vs', rule, hck, hvs', hr, hval, -⟩ := Op.invokeAt_eq_ok_iff.1 hys
    rw [hvs] at hvs'
    cases hvs'
    obtain ⟨d, hd⟩ : ∃ d, (op.withChoice (blockedFmaChoice w op)).dots? vs = some d := by
      have hiff : ((op.withChoice (blockedFmaChoice w op)).dots? vs).isSome =
          (op.withChoice (blockedFmaChoice w op)).dotCount?.isSome := by
        generalize op.withChoice _ = op'
        cases op' <;> rfl
      rw [Op.dotCount?_withChoice, hdots] at hiff
      exact Option.isSome_iff_exists.1 hiff
    let entry := fun o => kernelEntry (Op.nativeDot (α := _)).fma (· + ·) 0
      (Op.Dots.extend (d.left o)) (Op.Dots.extend (d.right o)) w d.count none
    obtain ⟨v, hv, hve⟩ := Op.Dots.ofErased_output hd entry
    refine ⟨d.output entry, ?_, d.output entry, ?_, .inl rfl⟩
    · simp only [OpKernel.runErased, OpKernel.blockedFma, hvs, hd, bind, Except.bind]
      rw [hv]
      simp only [pure, Except.pure, hve]
    · show (atShortcuts _ [] (blockedFmaChoice w op)).allows op xs (d.output entry)
      rw [atShortcuts_nil]
      simp only [Shortcut.base, Op.Choice.plain, blockedFmaChoice]
      exact Op.dotSpec_blockedFma hw _ hne hck hvs hr hval hd

end TorchLean.IR
