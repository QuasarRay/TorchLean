/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Run.Sums
public import TorchLean.Verify.Witness

/-!
# Recorded runs within the family bound

A run of a sum whose order the settings leave free may add its terms in any order. Where its record
names the order (a witness), the check recomputes the sum in that order (`TorchLean.Witness`); a
black box that does not say how it added its terms has no such witness. Every order lies within
the family bound of the exact sum (`familyBound_of_run`), so such a record can still be checked
against the bound, in exact rational arithmetic, which is weaker than allowed. A finite sum has
finite terms, so the check accepts only finite outputs of finite terms: an infinite or NaN output is
recomputed as any other step.

* `withinBudget? v s`: the terms `v` are finite and `s` is within `((1 + u)^n - 1) · Σ |vᵢ|` of
  `Σ vᵢ`, `u` the unit roundoff of the format, computed in rationals (`withinBudget_sound`);
* `Sums.within? d c y`: `Sums.Within` decided at a finite `y`. Where the entry adds a shift `b` to
  its sum (a `linear`), `unshift` searches the values `s` with `s + b = y` for the one nearest the
  exact sum;
* `familyBound? op xs ys`: `FamilyBound` decided on finite outputs, at every operator whose entries
  are sums (`familyBound_of_check`);
* `boundSemantics S free`: `S`, where an operator `free` names may also return finite outputs within
  its family bound, in an IEEE format; `le_boundSemantics`: it allows what `S` does;
  `boundSemantics_among`: where `S` is among a family of semantics, `boundSemantics S free` is
  among theirs;
* `checkBound`: the check of `Witness.check`, but at each step whose resolved entry leaves every
  order of a sum free (`Witness.freeSum`) and whose witness names no order, the step's outputs are
  its witnessed values, or the program's recorded outputs where the step is an output, checked
  against the family bound of the step's inputs (`boundStep`); `checkBound_sound`: an accepted run
  is one the program allows under `boundSemantics (Witness.semantics A i)` at each step `i`.

The check reads each step once, as `Witness.check` does, and each bound in one pass over the
terms of each output entry, with one search per entry of a `linear`.
-/

@[expose] public section

namespace TorchLean.IR

open IR.Program (Value Machine)
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Floats.ExecFloat (ConversionStatus)

-- A scalar's capabilities are its `Stored` choice (`Stored.capabilities`), the ones a claim reads.
attribute [local instance high] Stored.toCapabilities

variable {f : FloatFormat}

/-! ## The family bound in rationals -/

/-- `ratOf` is the value `re` reads. -/
theorem ratOf_cast (x : IR.Binary.Scalar f) : (ratOf x : ℝ) = re x :=
  Model.cast_toRat_eq_toReal _

/-- The relative bound of a sum of `n` terms in every order, `(1 + u)^n - 1`, in rationals. -/
def sumBudgetQ (f : FloatFormat) (n : ℕ) : ℚ := (1 + (2 : ℚ) ^ (-((f.fracWidth : ℤ) + 1))) ^ n - 1

theorem sumBudgetQ_cast (f : FloatFormat) (n : ℕ) : (sumBudgetQ f n : ℝ) = sumBudget f n := by
  simp [sumBudgetQ, sumBudget, Model.unitRoundoffAt_eq]

/-- **Whether `s` is within the family bound of the terms `v`**: the terms are finite, and `s` lies
within `sumBudget f n` times the sum of their magnitudes of their exact sum, in rationals. -/
def withinBudget? {n : ℕ} (v : Fin n → IR.Binary.Scalar f) (s : IR.Binary.Scalar f) : Bool :=
  (List.finRange n).all (fun k => ExecFloat.Binary.isFinite (v k)) &&
    decide (|ratOf s - ∑ k, ratOf (v k)| ≤ sumBudgetQ f n * ∑ k, |ratOf (v k)|)

/-- **The rational check of the family bound is sound.** -/
theorem withinBudget_sound {n : ℕ} {v : Fin n → IR.Binary.Scalar f} {s : IR.Binary.Scalar f}
    (h : withinBudget? v s = true) : (∀ k, ExecFloat.Binary.isFinite (v k) = true) ∧
      |re s - ∑ k, re (v k)| ≤ sumBudget f n * ∑ k, |re (v k)| := by
  simp only [withinBudget?, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, forall_const,
    decide_eq_true_eq] at h
  have hc := (Rat.cast_le (K := ℝ)).2 h.2
  push_cast at hc
  exact ⟨h.1, by simpa only [ratOf_cast, sumBudgetQ_cast] using hc⟩

/-- The place of a value of the format in the order of the reals: its magnitude's word, negated
below zero. Both zeros have place `0`, and an infinity has the place after the largest value. -/
def place (x : IR.Binary.Scalar f) : ℤ :=
  let half := 2 ^ (f.bitWidth - 1)
  let word := ExecFloat.Binary.toNatBits x
  if word < half then word else -((word - half : Nat) : ℤ)

/-- The value at a place (`place`), positive zero at `0`. -/
def atPlace (f : FloatFormat) (i : ℤ) : IR.Binary.Scalar f :=
  ExecFloat.Binary.ofModel ⟨BitVec.ofNat _ (if i < 0 then 2 ^ (f.bitWidth - 1) + i.natAbs
    else i.natAbs)⟩

/-- The place next to where `p` first holds on the way from `lo`, where it does not, to `hi`, where
it does, for a `p` that keeps holding: bisection, in as many steps as `fuel` at most. -/
def bisect (p : ℤ → Bool) : (fuel : Nat) → (lo hi : ℤ) → ℤ
  | 0, _, hi => hi
  | fuel + 1, lo, hi =>
      if (hi - lo).natAbs ≤ 1 then hi
      else
        let mid := (lo + hi) / 2
        if p mid then bisect p fuel lo mid else bisect p fuel mid hi

/-- **The values to try as the sum before a shift `b` gave `y`**: the value nearest `q` among those
`s` with `s + b = y`, found by bisection since rounded addition keeps order, and negative zero,
which alone gives a negative zero. A caller tests each (`Sums.within?`). -/
def unshift (b y : IR.Binary.Scalar f) (q : ℚ) : List (IR.Binary.Scalar f) :=
  let top := place (f := f) (ExecFloat.Binary.ofModel (Model.posMaxFinite f)) + 1
  let start := place (f := f) (ExecFloat.Binary.ofModel (Model.ofRat f q))
  let sum (i : ℤ) := place (addCtx (atPlace f i) b)
  let i :=
    if sum start < place y then bisect (fun i => place y ≤ sum i) (f.bitWidth + 1) start top
    else if place y < sum start then
      bisect (fun i => sum i ≤ place y) (f.bitWidth + 1) start (-top)
    else start
  [atPlace f i, ExecFloat.Binary.ofModel ⟨BitVec.ofNat _ (2 ^ (f.bitWidth - 1))⟩]

/-- **`Sums.Within` decided** at the entry `c` and the value `y`. -/
def Sums.within? (d : Sums f) (c : d.shape.Coord) (y : IR.Binary.Scalar f) : Bool :=
  match d.shift with
  | none => withinBudget? (d.term c) y
  | some b => (unshift (b c) y (∑ k, ratOf (d.term c k))).any fun s =>
      decide (ExecFloat.Binary.toModel y = ExecFloat.Binary.toModel (addCtx s (b c))) &&
        withinBudget? (d.term c) s

/-- **The check of `Sums.Within` is sound.** -/
theorem Sums.within_of_check {d : Sums f} {c : d.shape.Coord} {y : IR.Binary.Scalar f}
    (h : d.within? c y = true) : d.Within c y := by
  unfold Sums.within? at h
  split at h
  · rename_i hs
    exact ⟨y, by simp [hs], withinBudget_sound h⟩
  · rename_i b hs
    obtain ⟨s, -, h⟩ := List.any_eq_true.1 h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    refine ⟨s, ?_, withinBudget_sound h.2⟩
    rw [hs, Option.elim_some, ← ExecFloat.Binary.ofModel_toModel y, h.1,
      ExecFloat.Binary.ofModel_toModel]

/-- Every entry of every tensor among the values is finite. -/
def FiniteValues (ys : List (ErasedValue (IR.Binary.Scalar f))) : Prop :=
  ∀ s (y : Tensor (IR.Binary.Scalar f) s), (⟨.value s, y⟩ : ErasedValue _) ∈ ys →
    ∀ c, ExecFloat.Binary.isFinite (y c) = true

/-- **`FamilyBound` decided on finite outputs**: the operator's entries are sums (`sums?`), and each
output entry is finite and within its bound (`Sums.within?`). -/
def familyBound? {ins outs : List Port} (op : Op ins outs)
    (xs ys : List (ErasedValue (IR.Binary.Scalar f))) : Bool :=
  match Port.Values.ofErased ins xs with
  | .ok vs => match sums? op vs with
    | some d => match Port.Values.ofErased [.value d.shape] ys with
      | .ok (y, ()) => (List.finRange d.shape.size).all fun j =>
          let c := Shape.Coord.unlinearize j
          ExecFloat.Binary.isFinite (y c) && d.within? c (y c)
      | .error _ => false
    | none => false
  | .error _ => false

/-- Whether the word `a` of the element type `d` may be what an arithmetic operation gives where the
reference runtime computes `b`: the same word, or a NaN for a NaN (`Capture.isWordMatch`), then a
quiet one, since arithmetic gives no signaling NaN (IEEE 754-2019, section 6.2). -/
def isComputedMatch (d : DType) (a b : Nat) : Bool :=
  a == b || Capture.isWordMatch false d a b && match d with
    | .binary f => !(Model.ofNatBits a : Model f).isSignaling
    | _ => true

/-- **`familyBound?` where some entries are not finite**: each output entry is finite and within its
bound, or the entry of `zs`, any quiet NaN matching a NaN (`isComputedMatch`). It is no
`FamilyBound`: nothing is claimed of an entry of the second kind but that it is the one of `zs`. -/
def familyBoundOr? {ins outs : List Port} (op : Op ins outs)
    (xs ys zs : List (ErasedValue (IR.Binary.Scalar f))) : Bool :=
  match Port.Values.ofErased ins xs with
  | .ok vs => match sums? op vs with
    | some d => match Port.Values.ofErased [.value d.shape] ys,
        Port.Values.ofErased [.value d.shape] zs with
      | .ok (y, ()), .ok (z, ()) => (List.finRange d.shape.size).all fun j =>
          let c := Shape.Coord.unlinearize j
          ExecFloat.Binary.isFinite (y c) && d.within? c (y c) ||
            isComputedMatch (.binary f) (ExecFloat.Binary.toNatBits (y c))
              (ExecFloat.Binary.toNatBits (z c))
      | _, _ => false
    | none => false
  | .error _ => false

/-- A list that reads at one tensor port is that one tensor. -/
theorem eq_of_ofErased_single {s : Shape} {ys : List (ErasedValue (IR.Binary.Scalar f))}
    {y : Tensor (IR.Binary.Scalar f) s} (h : Port.Values.ofErased [.value s] ys = .ok (y, ())) :
    ys = [⟨.value s, y⟩] := by
  rcases ys with _ | ⟨⟨q, x⟩, _ | ⟨v, ys⟩⟩
  · cases h
  · simp only [Port.Values.ofErased, Port.read] at h
    by_cases hq : q = .value s
    · subst hq
      simp only [↓reduceDIte, pure, Except.pure, bind, Except.bind] at h
      have hx : x = y := congrArg Prod.fst (Except.ok.inj h)
      rw [hx]
    · simp [hq, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
  · obtain ⟨_, -, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨_, h, -⟩ := Except.bind_eq_ok_iff.1 h
    cases h

/-- **The check of `FamilyBound` is sound**, and the outputs it accepts are finite. -/
theorem familyBound_of_check {ins outs : List Port} {op : Op ins outs}
    {xs ys : List (ErasedValue (IR.Binary.Scalar f))} (h : familyBound? op xs ys = true) :
    FiniteValues ys ∧ FamilyBound op xs ys := by
  unfold familyBound? at h
  split at h
  · rename_i vs hvs
    split at h
    · rename_i d hd
      split at h
      · rename_i y hy
        have hys : ys = [⟨.value d.shape, y⟩] := eq_of_ofErased_single hy
        have hc (c) : ExecFloat.Binary.isFinite (y c) = true ∧ d.Within c (y c) := by
          have hc := List.all_eq_true.1 h (Shape.Coord.linearize c) (List.mem_finRange _)
          simp only [Shape.Coord.unlinearize_linearize, Bool.and_eq_true] at hc
          exact ⟨hc.1, Sums.within_of_check hc.2⟩
        refine ⟨fun s y' hm => ?_, vs, d, hvs, hd, y, hys, fun c _ => (hc c).2⟩
        rw [hys, List.mem_singleton] at hm
        cases hm
        exact fun c => (hc c).1
      · cases h
    · cases h
  · cases h

/-! ## Runs within the family bound -/

/-- **What a step may return within the family bound**, at the element type `d`: at an IEEE binary
format, finite outputs (`FiniteValues`) within the family bound of the operator's inputs
(`FamilyBound`); nothing at any other element type. -/
def BoundAt : (d : DType) → {ins outs : List Port} → Op ins outs →
    List (@ErasedValue (Machine.reference.Carrier d) (Machine.reference.storage d)) →
    List (@ErasedValue (Machine.reference.Carrier d) (Machine.reference.storage d)) → Prop
  | .binary f, _, _, op, xs, ys => f.isIEEE = true ∧ FiniteValues ys ∧ FamilyBound op xs ys
  | _, _, _, _, _, _ => False

/-- **The semantics `S` relaxed to the family bound** at the operators `free` names: an operator
there may also return finite outputs within the family bound of its inputs, in an IEEE format
(`BoundAt`). -/
def boundSemantics (S : Program.Semantics Machine.reference) (free : Operator → Bool) :
    Program.Semantics Machine.reference where
  invoke d ctx := @Op.Semantics.mk _ (Machine.reference.storage d) fun op xs ys =>
    @Op.Semantics.allows _ (Machine.reference.storage d) (S.invoke d ctx) _ _ op xs ys ∨
      (free ⟨_, _, op⟩ = true ∧ BoundAt d op xs ys)
  near := S.near

/-- The relaxed semantics allows what `S` does. -/
theorem le_boundSemantics (S : Program.Semantics Machine.reference) (free : Operator → Bool)
    (o : Operator) : S.LeAt (boundSemantics S free) o :=
  ⟨fun _ _ _ _ h => Or.inl h, fun _ _ h => h⟩

/-- **Relaxed at the same operators, a semantics among a family is among the family relaxed.** -/
theorem boundSemantics_among {X : Type*} {S : Program.Semantics Machine.reference}
    {T : X → Program.Semantics Machine.reference} {Q : X → Prop} {free : Operator → Bool}
    {o : Operator} (h : S.AmongAt T Q o) :
    (boundSemantics S free).AmongAt (fun x => boundSemantics (T x) free) Q o := by
  refine ⟨fun d ctx xs ys vs hs hn => ?_, h.2⟩
  rcases (show _ ∨ _ from hs) with hs | hs
  · obtain ⟨x, hx, ha, hnx⟩ := h.1 d ctx xs ys vs hs hn
    exact ⟨x, hx, .inl ha, hnx⟩
  · obtain ⟨x, hx, hnx⟩ := h.2 _ _ hn
    exact ⟨x, hx, .inr hs, hnx⟩

end TorchLean.IR

namespace TorchLean.Witness

open IR
open IR.Program (Value Machine)
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)
open FloatLib.Floats.ExecFloat (ConversionStatus)

variable (A : IR.Choices) (p : IR.Program) (P : IR.Program.Payload Machine.reference)
  (args : Array (Value Machine.reference)) (w : Run) (outs : List (Value Machine.reference))

/-- **Whether a step's entry leaves every order of a sum free**: its operator's entries are sums
(`isSumFamily`), and the entry lists no order at any order site under the rule that admits every
order. -/
def freeSum (E : IR.Choices.Entry) (o : Operator) : Bool :=
  isSumFamily o.2.2 && E.rule == .anyStart && E.orders.isEmpty

/-- **Whether a step's entry leaves the order free of an operator without a family bound**: its
values depend on the order of its reductions (`Op.readsOrder`) and are no sums whose bound is
stated (`isSumFamily`), such as those of a mean, a convolution or an attention, and the entry lists
no order at any site under the rule that admits every order. -/
def freeOrder (E : IR.Choices.Entry) (o : Operator) : Bool :=
  o.2.2.readsOrder && !isSumFamily o.2.2 && E.rule == .anyStart && E.orders.isEmpty

/-- **The outputs a record gives for step `i`** where its witness names no order there: the
witnessed values, or the recorded output where the step's only output is one of the program's. -/
def recordedOutputs (i : Nat) : Option (List (Value Machine.reference)) :=
  if (w.at i).orders.isEmpty && (w.at i).dot?.isNone then
    (w.at i).values? <|>
      ((p.outputs.toList.zip outs).find? fun q => q.1.node == i && q.1.out == 0).map
        fun q => [q.2]
  else none

/-- **The outputs a record claims for step `i`** of the operator `o`, whose order it does not give:
where the step's entry leaves the order free, as `free` says (`freeSum`, `freeOrder`), the step runs
at a choice, at a scalar with arithmetic, and the entry admits the rest of the witnessed choice (its
schedules, fused products and accumulator), the recorded ones (`recordedOutputs`). A choice the
entry does not admit is refused as at any step (`Witness.step`), order or none. -/
def claimed (free : IR.Choices.Entry → Operator → Bool) (i : Nat) (o : Operator) :
    Option (List (Value Machine.reference)) :=
  if free (A.entry i) o && hasArithmetic p i && (p.scalar i).any fun e =>
      (A.entry i).admits e o.2.2 (w.at i).choice then recordedOutputs p w outs i else none

/-- Whether a value over a configured binary format has only finite entries. -/
def finite? {f : FloatFormat} : ErasedValue (IR.Binary.Scalar f) → Bool
  | ⟨.value s, y⟩ => (List.finRange s.size).all fun j =>
      ExecFloat.Binary.isFinite (y (Shape.Coord.unlinearize j))
  | ⟨_, _⟩ => true

/-- **The step of a run checked within the family bound**: an operator step with a claim
(`claimed`), at an IEEE binary format with arithmetic and no custom operation, keeps finite
claimed outputs that lie within the family bound of the step's inputs (`familyBound?`) and refuses
other finite ones; every other step, one that claims an infinity or a NaN included, is the step of a
checked run (`Witness.step`). -/
def boundStep (earlier : Array (List (Value Machine.reference))) (i : Nat) :
    IR.Program.Step → Except String (List (Value Machine.reference) × ConversionStatus)
  | .node (.op o refs) =>
      match claimed A p w outs freeSum i o, (IR.Program.Step.node (.op o refs)).custom?,
        p.scalar i with
      | some vs, none, some (.binary f) =>
          match Machine.reference.arithmetic (.binary f), f.isIEEE with
          | some _, true => do
              let inputs ← refs.toList.mapM fun r => do
                (← r.read earlier).toErased (some (.binary f))
              let ys ← vs.mapM (·.toErased (some (.binary f)))
              if familyBound? o.2.2 inputs ys then
                pure (ys.map (Value.ofErased (some (.binary f))), {})
              else if ys.all finite? then
                throw s!"bound: step {i} ({o.2.2.tag}): the recorded outputs are not within the \
                  family bound of its inputs"
              else Witness.step A p P args w earlier i (.node (.op o refs))
          | _, _ => Witness.step A p P args w earlier i (.node (.op o refs))
      | _, _, _ => Witness.step A p P args w earlier i (.node (.op o refs))
  | n => Witness.step A p P args w earlier i n

/-- **The check within the family bound**: one run of `p` with `boundStep`, then each output
against the claimed one (`Capture.compareAll`). -/
def checkBound (A : IR.Choices) (p : IR.Program) (P : IR.Program.Payload Machine.reference)
    (bitwise : Bool) (args : Array (Value Machine.reference))
    (outs : List (Value Machine.reference)) (w : Run) : Except String Unit := do
  let (values, _) ← p.run Machine.reference P args (boundStep A p P args w outs)
  let results ← p.outputs.toList.mapM (·.read values)
  Capture.compareAll bitwise results outs

/-- Whether the values `v` and `w` have words of one element type and shape that lie within `k`
steps entry by entry (`wordNear?`), or match as `same` says. -/
def nearOr? (same : DType → Nat → Nat → Bool) (k : Nat) (v w : Value Machine.reference) : Bool :=
  match v.words, w.words with
  | .ok (d, s, a), .ok (d', s', b) =>
      d == d' && s == s' && a.size == b.size &&
        (a.zip b).all fun q => wordNear? k d q.1 q.2 || same d q.1 q.2
  | _, _ => false

/-- **The witnessed outputs of step `i` that are its computed ones but for the words of NaNs**: its
operator `o` has an order site or is a function with an accuracy entry (`Op.ulpsEntry`), and the
outputs lie within its entry's steps of the ones it has at its witnessed choice (`opAt`), except
where both are NaNs, and somewhere two NaNs differ (`nearOr?`). Which NaN such an operator returns,
its sign and payload, depends on the order and the processor. It is a quiet one
(`isComputedMatch`), except where the operator selects one of its entries, as an extremum does,
whose values no order changes (`Op.readsOrder`). Any other operator may fix the word, as `neg` and
`bitcast` do, so none is excused there. `none` for any other step. -/
def otherNaNs (earlier : Array (List (Value Machine.reference))) (i : Nat) (o : Operator)
    (refs : Array Ref) : Option (List (Value Machine.reference)) := do
  guard (!o.2.2.orders.isEmpty || o.2.2.ulpsEntry.isSome)
  let vs ← (w.at i).values?
  let (ws, _) ← (opAt A p P args (w.at i) earlier i o refs).toOption
  let k := (A.entry i).steps
  let same := if o.2.2.orders.isEmpty || o.2.2.readsOrder then isComputedMatch
    else Capture.isWordMatch false
  guard (!near? k vs ws && vs.length == ws.length &&
    (vs.zip ws).all fun q => nearOr? same k q.1 q.2)
  return vs

/-- **The outputs a record claims for a free sum with an entry that is not finite**, at step `i` of
the operator `o` (`freeSum`), whose family bound speaks only of finite outputs: each entry is finite
and within its bound, or the one of the operator's own order, any quiet NaN matching a NaN
(`familyBoundOr?`). `none` for any other step. -/
def partlyBounded (earlier : Array (List (Value Machine.reference))) (i : Nat) (o : Operator)
    (refs : Array Ref) : Option (List (Value Machine.reference)) := do
  let vs ← claimed A p w outs freeSum i o
  let some (.binary f) := p.scalar i | none
  let read (vs : List (Value Machine.reference)) :=
    (vs.mapM fun (v : Value Machine.reference) =>
      v.toErased (some (.binary f))).toOption
  let inputs ← read (← (refs.toList.mapM fun (r : Ref) => r.read earlier).toOption)
  let (ws, _) ← (opAt A p P args (w.at i) earlier i o refs).toOption
  let ys ← read vs
  guard (f.isIEEE && !ys.all finite? && familyBoundOr? o.2.2 inputs ys (← read ws))
  return vs

/-- **The step of a run whose free orders are not known**: an operator step that ran in an order the
record does not give, of an operator without a family bound (`freeOrder`), keeps its recorded
outputs, at the ports the operator declares. A reduction or a function whose witnessed outputs are
the computed ones but for the words of NaNs keeps them (`otherNaNs`), and so does a sum whose finite
entries are within the family bound and whose others are the computed ones (`partlyBounded`). Every
other step is the step of a run checked within the family bound (`boundStep`), which refuses a wrong
maximum. -/
def undecidedStep (earlier : Array (List (Value Machine.reference))) (i : Nat) :
    IR.Program.Step → Except String (List (Value Machine.reference) × ConversionStatus)
  | .node (.op o refs) =>
      match claimed A p w outs freeOrder i o with
      | some vs => do
          unless vs.map (·.type) = o.2.1.map (IR.Program.PortType.ofPort (p.scalar i)) do
            throw s!"undecided: step {i} ({o.2.2.tag}): the recorded outputs are not at its ports"
          pure (vs, {})
      | none =>
        match otherNaNs A p P args w earlier i o refs <|>
            partlyBounded A p P args w outs earlier i o refs with
        | some vs => pure (vs, {})
        | none => boundStep A p P args w outs earlier i (.node (.op o refs))
  | n => boundStep A p P args w outs earlier i n

/-- The steps of a run that its record leaves undecided or settles only within a bound, by id. -/
structure Undecided where
  /-- The steps that ran in an order the record does not give and the settings leave free, whose
  outputs no family bound settles: the operator has none, or an entry is not finite. -/
  orders : List Nat
  /-- The other steps whose recorded outputs are the computed ones but for the words of NaNs. -/
  nans : List Nat
  /-- The steps whose recorded outputs check only within the family bound of their sums. -/
  bounded : List Nat
  deriving DecidableEq, Repr

/-- **The steps a record leaves undecided**, and those it settles only within their family bound:
where the program's run with the recorded outputs of these steps kept and every other step checked
(`undecidedStep`) gives the recorded outputs, the steps that ran in an order the record does not
give and no family bound settles (`freeOrder`, `partlyBounded`), those whose recorded NaNs are not
the computed ones (`otherNaNs`), and the sums whose recorded outputs are not those of the operator's
own order and lie within the family bound (`boundStep`). It fails where another step is wrong. No
theorem rests on it: a run it accepts may be one the choices do not allow. -/
def undecidedSteps (bitwise : Bool) : Except String Undecided := do
  let (values, _) ← p.run Machine.reference P args (undecidedStep A p P args w outs)
  let results ← p.outputs.toList.mapM (·.read values)
  Capture.compareAll bitwise results outs
  let steps (test : Nat → Operator → Array Ref → Bool) : List Nat :=
    p.nodes.toList.zipIdx.filterMap fun (n, i) => match n.step with
      | .node (.op o refs) => if test i o refs then some i else none
      | _ => none
  let own (i : Nat) (o : Operator) (refs : Array Ref) : Bool :=
    match Witness.step A p P args w values i (.node (.op o refs)), values[i]? with
    | .ok (ws, _), some vs => near? 0 vs ws
    | _, _ => false
  let nans (i : Nat) (o : Operator) (refs : Array Ref) : Bool :=
    (claimed A p w outs freeOrder i o).isNone && (otherNaNs A p P args w values i o refs).isSome
  let partly (i : Nat) (o : Operator) (refs : Array Ref) : Bool :=
    !nans i o refs && (partlyBounded A p P args w outs values i o refs).isSome
  pure { orders := steps fun i o refs => !own i o refs &&
           ((claimed A p w outs freeOrder i o).isSome || partly i o refs)
         nans := steps nans
         bounded := steps fun i o refs => !own i o refs && !nans i o refs && !partly i o refs &&
           (claimed A p w outs freeSum i o).isSome }

/-- **What the check within the family bound accepts**: claimed outputs that match outputs the
program allows on `args` under the choices `A`, where each step whose entry leaves the order of a
sum free may return any outputs within its family bound. -/
def BoundCertified (A : IR.Choices) (p : IR.Program) (P : IR.Program.Payload Machine.reference)
    (bitwise : Bool) : FloatLib.Numerics.Refine.Spec (Array (Value Machine.reference))
      (List (Value Machine.reference)) :=
  fun args outs => ∃ outs', p.specAt (fun i =>
      boundSemantics (semantics A i) (freeSum (A.entry i))) P args outs' ∧
    List.Forall₂ (Capture.Match bitwise) outs' outs

section Sound

variable {A : IR.Choices} {p : IR.Program} {P : IR.Program.Payload Machine.reference}
  {args : Array (Value Machine.reference)} {w : Run} {outs : List (Value Machine.reference)}

/-- The semantics a checked run is read in at step `i`: the resolved choices, relaxed at the free
sums. -/
abbrev boundOf (A : IR.Choices) (i : Nat) : Program.Semantics Machine.reference :=
  boundSemantics (semantics A i) (freeSum (A.entry i))

/-- A step of a checked run is a step of the run within the family bound. -/
theorem stepSpec_bound {i : Nat} {n : IR.Program.Step}
    {earlier : Array (List (Value Machine.reference))} {vs : List (Value Machine.reference)}
    (h : p.stepSpec (semantics A i) P args i n earlier vs) :
    p.stepSpec (boundOf A i) P args i n earlier vs :=
  IR.Program.stepSpec_mono_at (fun o _ => le_boundSemantics _ _ o) i earlier vs h

/-- **Each step of a run checked within the family bound returns outputs it allows** there, under
the resolved choices relaxed at the free sums. -/
theorem boundStep_sound {earlier : Array (List (Value Machine.reference))} {i : Nat} :
    ∀ {n : IR.Program.Step} {vs : List (Value Machine.reference)} {fl : ConversionStatus},
      boundStep A p P args w outs earlier i n = .ok (vs, fl) →
        p.stepSpec (boundOf A i) P args i n earlier vs
  | .node (.op o refs), vs, fl, h => by
      simp only [boundStep] at h
      split at h
      · rename_i vs f hclaim hcus hsc
        split at h
        · rename_i ctx hctx hieee
          obtain ⟨inputs, hin, h⟩ := Except.bind_eq_ok_iff.1 h
          obtain ⟨ys, hys, h⟩ := Except.bind_eq_ok_iff.1 h
          split at h
          · rename_i hb
            simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, -⟩ := h
            refine ⟨_, .inl rfl, ?_⟩
            unfold IR.Program.opSpec
            simp only [hcus, hsc, hctx]
            refine ⟨inputs, ys, hin, Or.inr ⟨?_, hieee, familyBound_of_check hb⟩, rfl⟩
            have hfree : freeSum (A.entry i) o = true := by
              unfold claimed at hclaim
              split at hclaim
              · rename_i h
                exact (Bool.and_eq_true_iff.1 (Bool.and_eq_true_iff.1 h).1).1
              · cases hclaim
            exact hfree
          · split at h
            · simp [throw, throwThe, MonadExceptOf.throw] at h
            · exact stepSpec_bound (step_sound (w := w) h)
        · exact stepSpec_bound (step_sound (w := w) h)
      · exact stepSpec_bound (step_sound (w := w) h)
  | .pullback o refs cots, vs, fl, h => stepSpec_bound (step_sound (w := w) h)
  | .node (.input _ _), _, _, h | .node (.const _), _, _, h | .cast .., _, _, h
  | .call .., _, _, h | .platform _, _, _, h | .assert .., _, _, h =>
    stepSpec_bound (step_sound (w := w) h)

/-- **The check within the family bound is sound**: whatever produced the claimed outputs and the
witness, an accepted run is within the family bound (`BoundCertified`). -/
theorem checkBound_sound {bitwise : Bool} (h : checkBound A p P bitwise args outs w = .ok ()) :
    BoundCertified A p P bitwise args outs := by
  unfold checkBound at h
  obtain ⟨⟨values, flags⟩, hrun, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨results, hres, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨hc, hP, hs, hspec⟩ := IR.Program.run_eq_ok_iff.1 ⟨flags, hrun⟩
  exact ⟨results, ⟨values,
      ⟨hc, hP, hs, IR.runSpec_mono (fun _ _ _ _ ⟨_, hst⟩ => boundStep_sound hst) _ hspec⟩, hres⟩,
    Capture.compareAll_match h⟩

end Sound

/-- The steps a document's record leaves undecided, and those it settles only within their family
bound (`undecidedSteps`), its parts loaded as `checkDocument` loads them. -/
def undecidedDocument (document : Lean.Json) (A : IR.Choices) (bitwise : Bool) :
    Except String Undecided := do
  let device ← loadDevice document
  let (flow, _) ← loadFlow document device
  let .block (p, P) := flow
    | throw "certify: the artifact has control flow; certify checks artifacts without it"
  let args ← loadArguments Machine.reference document
  let outs ← loadOutputs Machine.reference document
  let w ← match document.getObjVal? "witness" with
    | .ok json => ofJson p json
    | .error _ => pure #[]
  undecidedSteps A p P args w outs.toList bitwise

/-- **A document's check within the family bound**: as `checkDocument`, with `checkBound`. -/
def checkBoundDocument (document : Lean.Json) (A : IR.Choices) (bitwise : Bool) :
    Except String Unit := do
  let device ← loadDevice document
  let (flow, _) ← loadFlow document device
  let .block (p, P) := flow
    | throw "certify: the artifact has control flow; certify checks artifacts without it"
  let args ← loadArguments Machine.reference document
  let outs ← loadOutputs Machine.reference document
  let w ← match document.getObjVal? "witness" with
    | .ok json => ofJson p json
    | .error _ => pure #[]
  checkBound A p P bitwise args outs.toList w

/-- **A document within the family bound**: it loads, as an artifact without control flow, and
its reference outputs are `BoundCertified` on its arguments. -/
def DocumentBound (document : Lean.Json) (A : IR.Choices) (bitwise : Bool) : Prop :=
  ∃ device p P fuel args outs, loadDevice document = .ok device ∧
    loadFlow document device = .ok (.block (p, P), fuel) ∧
    loadArguments Machine.reference document = .ok args ∧
    loadOutputs Machine.reference document = .ok outs ∧
      BoundCertified A p P bitwise args outs.toList

/-- **A document that `checkBoundDocument` accepts is within the family bound.** -/
theorem checkBoundDocument_sound {document : Lean.Json} {A : IR.Choices} {bitwise : Bool}
    (h : checkBoundDocument document A bitwise = .ok ()) : DocumentBound document A bitwise := by
  unfold checkBoundDocument at h
  obtain ⟨device, hd, h⟩ := Except.bind_eq_ok_iff.1 h
  obtain ⟨⟨flow, fuel⟩, hf, h⟩ := Except.bind_eq_ok_iff.1 h
  rcases flow with ⟨p, P⟩ | _ | _ | _ | _ | _
  · obtain ⟨args, ha, h⟩ := Except.bind_eq_ok_iff.1 h
    obtain ⟨outs, ho, h⟩ := Except.bind_eq_ok_iff.1 h
    refine ⟨device, p, P, fuel, args, outs, hd, hf, ha, ho, ?_⟩
    cases hwj : document.getObjVal? "witness" with
    | ok json =>
        simp only [hwj] at h
        obtain ⟨w, -, h⟩ := Except.bind_eq_ok_iff.1 h
        exact checkBound_sound h
    | error e =>
        simp only [hwj, pure, Except.pure, bind, Except.bind] at h
        exact checkBound_sound h
  all_goals simp [throw, throwThe, MonadExceptOf.throw] at h

end TorchLean.Witness
