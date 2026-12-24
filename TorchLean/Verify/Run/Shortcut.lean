/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Dot
public import TorchLean.Tensor.Op.Columns
public import TorchLean.NN.IR.Lowered
public import TorchLean.NN.IR.Scalar
public import TorchLean.Verify.Floats.IEEE754.Mixed
public import FloatLib.Floats.Formats.BinaryInterchange.Contract

/-!
# Shortcuts: what a shortcut lets an operator return

A shortcut word names one freedom of an implementation, such as `reciprocal` or `tf32`. On
TorchLean's graphs and typed programs it is an alternative relation of the operators it reaches:
what an operator may return when the run takes the shortcut. A choice at a node lists the
shortcuts it takes (`Op.Choice.shortcuts`), and `atShortcuts` reads them as one relation:

* `Shortcut.base`: the run at the choice where it is plain, and the dot reading of its accumulate
  and fma coordinates otherwise (`Op.dotSpec`, the reading the builder `Op.allowedWith` takes);
* the op words replace the result of the operators they reach by another computation of the op
  table: `reciprocal` at a true division (`x * reciprocal y`) and at a mean (the sum times the
  reciprocal of the count), `fast_min_max` at `maximum` and `minimum` (each entry the operator's
  or the NaN-ignoring `fmax`'s and `fmin`'s), and `bf16x3` at the dot-product operators
  (`Op.dots?`: each product `a b` computed as the three products of the bfloat16 parts of its
  factors, `hi_a hi_b + hi_a lo_b + lo_a hi_b`, all of them added in any order);
* `excess_precision`: the operator computed in a binary format that holds every value of the
  scalar's (`FloatFormat.Extends`), its inputs converted exactly and its outputs rounded once to
  nearest, or in the scalar's own format;
* the value words relate the values of the operator's inputs and outputs, one entry at a time
  (`Entries`): `flush_denormals` reads subnormal operands as the zeros of their signs and flushes
  subnormal results (FloatLib's flush to zero, `Model.arithmetic`'s `flush`), `tf32` and
  `bf16_matmul` round the factors of the products of a matmul or a convolution (every input of
  the scalar at the value role but `bias`) to `tf32` or `bfloat16`, in one rounding direction for
  the node, `saturation` replaces an infinite result by the largest finite value of its sign, and
  `no_signed_zeros` lets a zero operand or result have either sign.

Each word reads the same way at every scalar. The value words read the scalar's values as the
words of a binary format (`BinaryReading`): the configured binary scalars and Lean's `Float` and
`Float32` are read so, and at a scalar read as no format, such as the exact reals, the value words,
`bf16x3` and `excess_precision` change nothing. The words apply in one fixed order, whatever order a
choice lists them in: the inputs' value words, then the op words and `excess_precision` on the
plain or dot reading, then the outputs' value words.

The words are a table, `Shortcut.words`, in that order, each name with whether a node may take it
where the settings of a run leave it unset, and what it reads. Graphs and typed programs
(`TorchLean.Verify.Run.Allowed`) run every node through `atChoice`, and their defaults leave out the
words of `Shortcut.forbiddenByDefault`. Allowing a word admits more choices and only adds results
(`allowedShortcuts_monotone`). At a choice that takes none of the table's words, keeps partial sums
in the result's format and fuses no product (`Shortcut.Runs`), a node returns what the run at the
choice returns (`atChoice_iff_invokeAt`), so under such choices it allows what `Op.allowed` allows
(`allowedShortcuts_basic`); at a scalar read as no binary format, so does a node of an operator that
no op word reaches and that computes no dot product, at every choice (`invokeAt_of_atChoice_none`).

What a word reads node by node, the whole-trace semantics cannot say more finely: a fused region of
several ops whose values are never rounded between them is read op by op, each op rounding its
outputs; `reciprocal` reaches every true division, where PyTorch's CUDA kernels take it only for a
divisor that is a CPU scalar; `bf16x3` reaches the operators whose entries are dot products and
nothing else (`linear`, the convolutions and attention compute more after their products);
FloatLib's finer flushing rules (operands only, results only) and the parts of a saturating
conversion are not separate words; and an integer result keeps its wrapping.
-/

@[expose] public section

namespace TorchLean.IR

open FloatLib.Floats (ExecFloat)
open FloatLib.Numerics.Refine (Spec)
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

/-! ## Values read as the words of a binary format -/

/-- **A scalar read as the words of a binary format**: the format, the word of each value and the
value of each word. -/
structure BinaryReading (α : Type) where
  /-- The format. -/
  format : FloatFormat
  /-- The word of a value. -/
  toModel : α → Model format
  /-- The value of a word. -/
  ofModel : Model format → α

namespace BinaryReading

variable {α : Type} (r : BinaryReading α)

/-- The configured binary values of the format `F`, read as its words. -/
def binary (F : FloatFormat) : BinaryReading (Binary.Scalar F) :=
  ⟨F, ExecFloat.Binary.toModel, ExecFloat.Binary.ofModel⟩

/-- The values of a host float, `Float` or `Float32`, read as the words of its format. -/
def host (α : Type) [Numeric.HostFloat α] : BinaryReading α :=
  ⟨Numeric.HostFloat.format α, Numeric.HostFloat.toModel, Numeric.HostFloat.ofModel⟩

/-- The value `x` with a subnormal read as the zero of its sign, FloatLib's flush to zero of the
format (`Model.arithmetic`'s `flush`): DAZ on an operand, FTZ on a result. -/
def flush (x : α) : α := r.ofModel ((Model.arithmetic r.format).flush (r.toModel x))

/-- The value `x` rounded to the format `G` in the direction `mode` and read back in the scalar's
format: a value of `G` where `G` is no wider than the scalar's format, such as `tf32` or `bfloat16`
in `binary32`. -/
def roundTo (G : FloatFormat) (mode : Model.IEEERoundingMode) (x : α) : α :=
  r.ofModel (Model.cast G r.format (Model.cast r.format G (r.toModel x) (mode := mode)))

/-- The value `x` with an infinity replaced by the largest finite value of its sign. -/
def saturate (x : α) : α :=
  if Model.isInfinite (r.toModel x) then
    r.ofModel (Model.maxFinite r.format (Model.signBit (r.toModel x)))
  else x

/-- Whether `x` is a zero of either sign. -/
def isZero (x : α) : Bool := Model.isZero (r.toModel x)

/-- The value `x` converted exactly to the configured binary values of `F`, where `F` holds every
value of the reading's format. -/
def up (F : FloatFormat) (x : α) : Binary.Scalar F :=
  ExecFloat.Binary.ofModel (Model.cast r.format F (r.toModel x))

/-- The value `z` of `F` rounded to the reading's format, to nearest. -/
def down (F : FloatFormat) (z : Binary.Scalar F) : α :=
  r.ofModel (Model.cast F r.format (ExecFloat.Binary.toModel z))

end BinaryReading

/-! ## Values related entry by entry -/

section Entries

variable {α : Type} [Storage α]

/-- **`w` is `v` with each entry related by `R`**: the same port; at a port of the scalar, the
entries of the two tensors related one by one in row-major order; at a Boolean, integer or index
port, the same value. -/
def Entries (R : α → α → Prop) (v w : ErasedValue α) : Prop :=
  v.1 = w.1 ∧ match v.1.scalarTensor? v.2, w.1.scalarTensor? w.2 with
    | some x, some y =>
        x.1 = y.1 ∧ List.Forall₂ R (Tensor.toArray x.2).toList (Tensor.toArray y.2).toList
    | _, _ => v = w

/-- Values related entry by entry are at one port. -/
theorem Entries.port {R : α → α → Prop} {v w : ErasedValue α} (h : Entries R v w) : v.1 = w.1 :=
  h.1

/-- A reflexive relation relates every value to itself entry by entry. -/
theorem Entries.refl {R : α → α → Prop} (hR : ∀ x, R x x) (v : ErasedValue α) : Entries R v v := by
  refine ⟨rfl, ?_⟩
  cases h : v.1.scalarTensor? v.2 with
  | none => rfl
  | some x => exact ⟨rfl, List.forall₂_same.2 fun a _ => hR a⟩

/-- A relation that holds wherever a smaller one does relates more values entry by entry. -/
theorem Entries.mono {R R' : α → α → Prop} (hR : ∀ x y, R x y → R' x y) {v w : ErasedValue α}
    (h : Entries R v w) : Entries R' v w := by
  refine ⟨h.1, ?_⟩
  have h2 := h.2
  revert h2
  cases v.1.scalarTensor? v.2 <;> cases w.1.scalarTensor? w.2 <;> simp only <;>
    first | exact id | exact fun ⟨hs, hl⟩ => ⟨hs, hl.imp fun x y => hR x y⟩

/-- Lists of values related one by one, entry by entry, are at the same ports. -/
theorem Entries.ports {R : α → α → Prop} {vs ws : List (ErasedValue α)}
    (h : List.Forall₂ (Entries R) vs ws) : vs.map Sigma.fst = ws.map Sigma.fst := by
  induction h with
  | nil => rfl
  | cons hv _ ih => simp only [List.map_cons, hv.port, ih]

/-- The erased value `v` with `g` applied to each entry of a tensor of the scalar, at the scalar
`β`, and a Boolean, integer or index value kept (`Port.Slot.map`). -/
def mapScalar {β : Type} [Storage β] (g : α → β) (v : ErasedValue α) : ErasedValue β :=
  ⟨v.1, Port.Slot.map (Tensor.map g) (Tensor.map g) (Tensor.map g) id v.1 v.2⟩

/-- Values `w` with each entry chosen from `a` or from `b`, entry by entry: the same port as both,
and at a port of the scalar each entry one of the two entries at its position. -/
def Picks (w a b : ErasedValue α) : Prop :=
  Entries (fun _ _ => True) a w ∧ Entries (fun _ _ => True) b w ∧
    ∀ (s : Shape) (z x y : Tensor α s), w.1.scalarTensor? w.2 = some ⟨s, z⟩ →
      a.1.scalarTensor? a.2 = some ⟨s, x⟩ → b.1.scalarTensor? b.2 = some ⟨s, y⟩ →
      ∀ i, z.getFlat i = x.getFlat i ∨ z.getFlat i = y.getFlat i

end Entries

/-! ## The words -/

/-- Where a value word reads values: every input of the scalar, the factors of the products of a
matmul or a convolution (every input of the scalar but `bias`), or every output of the scalar. -/
inductive Shortcut.Place where
  /-- Every input of the scalar. -/
  | inputs
  /-- The factors of the products of a matmul or a convolution. -/
  | factors
  /-- Every output of the scalar. -/
  | outputs
  deriving DecidableEq, Repr

/-- What a shortcut word lets a node do. -/
inductive Shortcut.Meaning where
  /-- A value word: at each of its places, each entry of a value is related to the one the shortcut
  makes of it, `rel r mode x y`, at the scalar's binary reading `r` and the node's rounding
  direction `mode`. -/
  | values (places : List Shortcut.Place)
      (rel : {α : Type} → Option (BinaryReading α) → Model.IEEERoundingMode → α → α → Prop)
  /-- An op word: the operators it reaches compute another way (`Shortcut.opWords`). -/
  | op
  /-- The operator computed in a format at least as precise as the scalar's. -/
  | wider

/-- A shortcut word of the table: its name, whether a node may take it where the settings leave it
unset, and what it lets a node do. -/
structure Shortcut where
  /-- The word. -/
  name : Lean.Name
  /-- Whether a node may take it where the settings leave it unset. -/
  default : Bool
  /-- What taking it lets a node do. -/
  meaning : Shortcut.Meaning

/-- The relation of a value word that a scalar without a binary reading reads as equality. -/
def Shortcut.readingRel (f : {α : Type} → BinaryReading α → Model.IEEERoundingMode → α → α) :
    {α : Type} → Option (BinaryReading α) → Model.IEEERoundingMode → α → α → Prop :=
  fun r mode x y => match r with
    | some r => y = f r mode x
    | none => y = x

open Shortcut in
/-- **The shortcut words**, in the order they apply to a node: the
inputs' value words, then the op words and `excess_precision`, then the outputs' value words. The
op words read `Shortcut.opWords`. `fma` is the choice's fma coordinate
(`Op.Choice.fma`), not a word of this table. -/
def Shortcut.words : List Shortcut := [
  ⟨`flush_denormals, false, .values [.inputs, .outputs] (readingRel fun r _ => r.flush)⟩,
  ⟨`tf32, false, .values [.factors] (readingRel fun r mode => r.roundTo .tf32 mode)⟩,
  ⟨`bf16_matmul, false, .values [.factors] (readingRel fun r mode => r.roundTo .bfloat16 mode)⟩,
  ⟨`no_signed_zeros, false, .values [.inputs, .outputs] fun r _ x y => y = x ∨
    match r with
    | some r => r.isZero x = true ∧ r.isZero y = true
    | none => False⟩,
  ⟨`saturation, false, .values [.outputs] (readingRel fun r _ => r.saturate)⟩,
  ⟨`reciprocal, false, .op⟩,
  ⟨`fast_min_max, false, .op⟩,
  ⟨`bf16x3, false, .op⟩,
  ⟨`excess_precision, true, .wider⟩]

/-- The words a node may not take where the settings leave them unset. -/
def Shortcut.forbiddenByDefault : List Lean.Name :=
  (words.filter (!·.default)).map (·.name)

/-! ## The shortcut coordinate read as one relation -/

namespace Shortcut

section Values

variable {α : Type}

/-- The relation `R₁ ; R₂ ; …`: `z` reached from `x` through each relation in turn, `Eq` for
none. -/
def Steps : List (α → α → Prop) → α → α → Prop
  | [] => Eq
  | R :: Rs => fun x z => ∃ y, R x y ∧ Steps Rs y z

/-- The relations the value words of `ws` apply at a value read at the places `places`, in the
table's order, at the reading `r` and the rounding direction `mode`. -/
def valueRels (r : Option (BinaryReading α)) (ws : List Lean.Name) (mode : Model.IEEERoundingMode)
    (places : List Shortcut.Place) : List (α → α → Prop) :=
  words.filterMap fun w => match w.meaning with
    | .values ps rel =>
        if w.name ∈ ws ∧ ps.any (places.contains ·) then some (rel r mode) else none
    | _ => none

/-- No value word of an empty list applies. -/
@[simp] theorem valueRels_nil (r : Option (BinaryReading α)) (mode : Model.IEEERoundingMode)
    (places : List Shortcut.Place) : valueRels r [] mode places = [] := by
  simp only [valueRels, List.filterMap_eq_nil_iff]
  intro w _
  split <;> simp

/-- **A list of shortcuts that takes none of the table's words**: no name of `words` is in it. A
name the table does not have changes nothing (`atShortcuts_untaken`). -/
def Untaken (ws : List Lean.Name) : Prop := ∀ n ∈ words.map (·.name), n ∉ ws

/-- **Through relations that each keep a value, a value reaches only itself.** -/
theorem Steps.eq_of {Rs : List (α → α → Prop)} (h : ∀ R ∈ Rs, ∀ x y, R x y → y = x) :
    ∀ {x z : α}, Steps Rs x z → z = x := by
  induction Rs with
  | nil => exact fun hxz => hxz.symm
  | cons R Rs ih =>
      rintro x z ⟨y, hxy, hyz⟩
      rw [ih (fun R' hR' => h R' (List.mem_cons_of_mem _ hR')) hyz,
        h R List.mem_cons_self x y hxy]

/-- No value word of a list that takes none of the table's words applies. -/
theorem valueRels_untaken {r : Option (BinaryReading α)} {ws : List Lean.Name} (h : Untaken ws)
    (mode : Model.IEEERoundingMode) (places : List Shortcut.Place) :
    valueRels r ws mode places = [] := by
  simp only [valueRels, List.filterMap_eq_nil_iff]
  intro w hw
  have hn := h w.name (List.mem_map_of_mem hw)
  split <;> simp [hn]

/-- **At a scalar read as no binary format, every value word keeps its value.** -/
theorem valueRels_none {ws : List Lean.Name} {mode : Model.IEEERoundingMode}
    {places : List Shortcut.Place} :
    ∀ R ∈ valueRels (none : Option (BinaryReading α)) ws mode places, ∀ x y, R x y → y = x := by
  intro R hR x y hxy
  simp only [valueRels, List.mem_filterMap] at hR
  obtain ⟨w, hw, hwR⟩ := hR
  simp only [words, List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hwR <;>
    first
    | (obtain ⟨-, rfl⟩ := hwR; simpa [readingRel] using hxy)
    | simp at hwR

end Values

/-- The places of input `i` of `op`: every input is an input, and an input of the scalar at the
value role but `bias` of a matmul or a convolution is a factor of its products. -/
def inputPlaces {ins outs : List Port} (op : Op ins outs) (i : Nat) : List Shortcut.Place :=
  if (op.kind == .matmul || op.kind == .conv) && op.inputNames[i]? != some "bias" &&
      (ins[i]?.map (·.kind)) == some .value then
    [.inputs, .factors]
  else [.inputs]

section Reading

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- **The accumulators of a scalar read as a binary format**: the partial sums of a dot product
kept in the format `G`, its operands converted to `G` and the result rounded back to nearest
(`IEEE754.wideDot`, products, sums and fused multiply-adds in `G`); none at a scalar read as no
format. -/
def accumulatorsOf : Option (BinaryReading α) → Op.Accumulators α
  | some r => fun G => some ⟨Binary.Scalar G, IEEE754.wideDot (r.up G) (r.down G)⟩
  | none => fun _ => none

/-- **The results of an operator at a choice, its shortcuts aside**: the run at the choice where
it is plain, and the dot reading of its accumulate and fma coordinates with the accumulators `acc`
otherwise (`Op.dotSpec`), which is how the builder `Op.allowedWith` reads one choice. -/
def base (acc : Op.Accumulators α) (c : Op.Choice) : Op.Semantics α :=
  ⟨fun op xs ys => if c.plain = true then op.invokeAt c xs = .ok ys else Op.dotSpec acc c op xs ys⟩

/-- `reciprocal` at a division of the rounding `rounding` at the element `e`: at a true division of
the scalar, `x * (1 / y)`, the reciprocal and the product of the op table; `none` otherwise. -/
def divReciprocal (s : Shape) :
    DivRounding → Op.NumericElement → Option (Spec (List (ErasedValue α)) (List (ErasedValue α)))
  | .none, .scalar => some fun xs ys => ∃ x y q, xs = [x, y] ∧
      (Op.reciprocal (s := s)).invoke (.ok [y]) = .ok [q] ∧
      (Op.mul (s := s)).invoke (.ok [x, q]) = .ok ys
  | _, _ => none

/-- **What `reciprocal` makes of an operator**: at a true division of the scalar, `x * (1 / y)`
(`divReciprocal`); at a mean, each fiber's sum in the mean's order times the reciprocal of its
count, rounded once (`Algebraic.divNat 1`), the sum and the scaling of the op table; `none` at every
other operator. -/
def reciprocalAt : {ins outs : List Port} → Op ins outs →
    Option (Spec (List (ErasedValue α)) (List (ErasedValue α)))
  | _, _, @Op.div s rounding e => divReciprocal s rounding e
  | _, _, @Op.mean s dims keepdim order => some fun xs ys => ∃ z,
      (Op.reduce (s := s) .sum dims keepdim (fun h => absurd h (by decide)) order).invoke
        (.ok xs) = .ok [z] ∧
      (Op.scale (s := s.reduce dims keepdim)).invoke
        (.ok [z, ⟨.frozen [], Tensor.scalar
          (Algebraic.divNat (1 : α) (Tensor.meanDenominator (s.selectAxes dims)))⟩]) =
        .ok ys
  | _, _, _ => none

/-- `fast_min_max` at an extremum `op` of the element `e` whose NaN-ignoring form is `quiet`: at the
scalar, each output entry the one the node computes without the word (`S`) or the one of `quiet`;
`none` at an integer element, which has no NaN. -/
def extremumAt (S : Op.Semantics α) {ins outs : List Port} (op : Op ins outs) {s : Shape}
    (quiet : Op [.value s, .value s] [.value s]) (e : Op.NumericElement) :
    Option (Spec (List (ErasedValue α)) (List (ErasedValue α))) :=
  if e = .scalar then
    some fun xs ys => ∃ a b z,
      S op xs [a] ∧ quiet.invoke (.ok xs) = .ok [b] ∧ ys = [z] ∧ Picks z a b
  else none

/-- **What `fast_min_max` makes of an operator**: at `maximum` and `minimum` of the scalar, each
output entry the one the node computes without the word (`S`) or the one of the NaN-ignoring
`fmax` or `fmin` of the op table (`extremumAt`); `none` at every other operator. -/
def fastMinMaxAt (S : Op.Semantics α) : {ins outs : List Port} → Op ins outs →
    Option (Spec (List (ErasedValue α)) (List (ErasedValue α)))
  | _, _, @Op.maximum s e => extremumAt S (Op.maximum (s := s) e) (Op.fmax (s := s)) e
  | _, _, @Op.minimum s e => extremumAt S (Op.minimum (s := s) e) (Op.fmin (s := s)) e
  | _, _, _ => none

/-- The `3 n` terms of a dot product of `n` terms under `bf16x3`: for term `j`, the products of its
factors' parts `hi a · hi b`, `hi a · lo b` and `lo a · hi b`, where `hi x` is `x` rounded to
bfloat16 in the direction `mode` and `lo x` is `x - hi x` rounded the same way. -/
def splitTerms (r : BinaryReading α) (mode : Model.IEEERoundingMode) {n : Nat}
    (a b : Fin n → α) : (Fin (3 * n) → α) × (Fin (3 * n) → α) :=
  let hi (x : α) := r.roundTo .bfloat16 mode x
  let lo (x : α) := r.roundTo .bfloat16 mode (x - hi x)
  let term (k : Fin (3 * n)) : Fin n := ⟨k.val / 3, by omega⟩
  (fun k => if k.val % 3 = 2 then lo (a (term k)) else hi (a (term k)),
   fun k => if k.val % 3 = 1 then lo (b (term k)) else hi (b (term k)))

/-- **What `bf16x3` makes of an operator**: at an operator whose entries are dot products
(`Op.dots?`: `contract` and `matmul`) on inputs where the node computes some result (`S`), every
output entry the scalar's own dot product (`Op.nativeDot`) of the split terms of its terms
(`splitTerms`), in one rounding direction, along any admissible witness that rounds every product
(`FusedDot.Dot.family`); `none` at every other operator and at a scalar read as no format. -/
def bf16x3At (r : Option (BinaryReading α)) (S : Op.Semantics α) {ins outs : List Port}
    (op : Op ins outs) : Option (Spec (List (ErasedValue α)) (List (ErasedValue α))) :=
  match r with
  | none => none
  | some r =>
    if op.dotCount?.isSome then
      some fun xs ys => (∃ ys', S op xs ys') ∧ ∃ vs d entry mode,
        Port.Values.ofErased ins xs = .ok vs ∧ op.dots? vs = some d ∧ ys = d.output entry ∧
        ∀ o, FusedDot.Dot.family (fun w => w.Rounded) Op.nativeDot none
          (splitTerms r mode (d.left o) (d.right o)) (entry o)
    else none

/-- **The op words of the list `ws` at an operator at the choice `c`**: the alternative relation of
the first op word of `ws` that reaches it (`reciprocalAt` at the operator with the orders of `c`,
`fastMinMaxAt`, `bf16x3At`; they reach different operators), and `S`, what the node computes
without them, where none does. -/
def opWords (r : Option (BinaryReading α)) (ws : List Lean.Name) (c : Op.Choice)
    (S : Op.Semantics α) : Op.Semantics α :=
  ⟨fun op xs ys =>
    let alternative := (if `reciprocal ∈ ws then reciprocalAt (op.withChoice c) else none) <|>
      (if `fast_min_max ∈ ws then fastMinMaxAt S op else none) <|>
      (if `bf16x3 ∈ ws then bf16x3At r S op else none)
    match alternative with
    | some R => R xs ys
    | none => S op xs ys⟩

end Reading

/-- **What a node computes at the choice `c` under the op words of `ws`**, at the scalar `β`, read
as `r`: the op words on the plain or dot reading of `c` with `r`'s accumulators. -/
def core (β : Type) [Storage β] [Context β] [Op.Capabilities β] (r : Option (BinaryReading β))
    (ws : List Lean.Name) (c : Op.Choice) : Op.Semantics β :=
  opWords r ws c (base (accumulatorsOf r) c)

section Wider

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- **A node computed in the binary format `F`**: its inputs converted to `F` exactly (`up`), the
op words of `ws` on the plain or dot reading of `c` at the configured binary values of `F` (`core`),
and its outputs rounded to the reading's format to nearest (`down`). -/
def widened (r : BinaryReading α) (F : FloatFormat) (ws : List Lean.Name) (c : Op.Choice) :
    Op.Semantics α :=
  ⟨fun op xs ys => ∃ zs,
    (core (Binary.Scalar F) (some (BinaryReading.binary F)) ws c).allows op
      (xs.map (mapScalar (r.up F))) zs ∧ ys = zs.map (mapScalar (r.down F))⟩

/-- **What a node computes under the op words and `excess_precision`**: `core`, and where
`excess_precision` is in `ws` and the scalar is read as a binary format, also the node computed in
any binary format that holds every value of the scalar's (`widened`). -/
def inner (r : Option (BinaryReading α)) (ws : List Lean.Name) (c : Op.Choice) : Op.Semantics α :=
  ⟨fun op xs ys => (core α r ws c).allows op xs ys ∨
    `excess_precision ∈ ws ∧ ∃ r' F, r = some r' ∧ r'.format.Extends F ∧
      (widened r' F ws c).allows op xs ys⟩

end Wider

end Shortcut

section Choice

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- **What a node may return at the choice `c` with the shortcuts `ws`**: for some rounding
direction `mode`, its inputs related entry by entry by the inputs' value words
(`Shortcut.valueRels` at `Shortcut.inputPlaces`), the node computed on them under the op words
and `excess_precision` (`Shortcut.inner`), and
its outputs related entry by entry by the outputs' value words. With `ws` empty it is the plain or
dot reading of `c` (`atShortcuts_nil`). -/
def atShortcuts (r : Option (BinaryReading α)) (ws : List Lean.Name) (c : Op.Choice) :
    Op.Semantics α :=
  ⟨fun op xs ys => ∃ mode xs' ys',
    List.Forall₂ (fun (p : ErasedValue α × Nat) v =>
        Entries (Shortcut.Steps (Shortcut.valueRels r ws mode (Shortcut.inputPlaces op p.2))) p.1 v)
        xs.zipIdx xs' ∧
      (Shortcut.inner r ws c).allows op xs' ys' ∧
      List.Forall₂ (Entries (Shortcut.Steps (Shortcut.valueRels r ws mode [.outputs]))) ys' ys⟩

/-- What the node computes at the choice `c` with the shortcuts it lists (`Op.Choice.shortcuts`). -/
def atChoice (r : Option (BinaryReading α)) (c : Op.Choice) : Op.Semantics α :=
  atShortcuts r c.shortcuts c

/-- **What an operator allows under the choices `C`**: what it returns at a choice `C` admits, its
accumulators, fused products and shortcuts read at the scalar (`atChoice`). It is `Op.allowed`
at the choices that take none of them (`allowedShortcuts_basic`). -/
def allowedShortcuts (r : Option (BinaryReading α)) (C : Op.Choices) : Op.Semantics α :=
  ⟨fun op xs ys => ∃ c, C op c ∧ (atChoice r c).allows op xs ys⟩

end Choice

/-- Whether TorchLean's evaluator computes a result the choice `c` allows: `c` takes no shortcut
and keeps every partial sum in the result's format. Whether it may fuse products is free: the run
at the choice is then a result too (`Op.invokeAt_dotSpec`). -/
def Computed (c : Op.Choice) : Bool := c.shortcuts.isEmpty && c.accumulate.isEmpty

/-- **The default of the partial sums' formats**: every format the choice keeps partial sums in
holds every value of the node's binary format `f?` (`FloatFormat.Extends`); at a node whose values
are read as no binary format, every format. -/
def accumulateAny (f? : Option FloatFormat) (c : Op.Choice) : Prop :=
  ∀ G ∈ c.accumulate, ∀ f ∈ f?, f.Extends G

/-- **The choices at which a node returns its run**: plain (`Op.Choice.plain`: partial sums in the
result's format, no fused product) and taking none of the table's words (`atChoice_iff_invokeAt`).
-/
def Shortcut.Runs (c : Op.Choice) : Prop := c.plain = true ∧ Shortcut.Untaken c.shortcuts

/-- The choices of `C` at which a node returns its run (`Shortcut.Runs`). -/
def basicChoices (C : Op.Choices) : Op.Choices :=
  ⟨fun op c => C op c ∧ Shortcut.Runs c⟩

/-! ## Laws -/

section Laws

variable {α : Type} [Storage α]

/-- Values related entry by entry by equality are equal. -/
theorem Entries.eq {v w : ErasedValue α} (h : Entries Eq v w) : v = w := by
  obtain ⟨⟨k, s⟩, x⟩ := v
  obtain ⟨⟨k', s'⟩, y⟩ := w
  obtain ⟨hp, hm⟩ := h
  cases hp
  rcases k with (_ | _ | _) | _ | _ | _ <;>
    simp only [Port.scalarTensor?, List.forall₂_eq_eq_eq, true_and] at hm
  all_goals first
    | exact hm
    | exact congrArg (Sigma.mk _) (Tensor.toArray_injective (Array.toList_inj.mp hm))

/-- Lists of values related one by one by `Entries Eq` are equal. -/
theorem Entries.forall₂_eq_iff {vs ws : List (ErasedValue α)} :
    List.Forall₂ (Entries Eq) vs ws ↔ vs = ws :=
  ⟨fun h => List.forall₂_eq_eq_eq ▸ h.imp fun _ _ e => Entries.eq e,
    fun h => h ▸ List.forall₂_same.2 fun v _ => Entries.refl (fun _ => rfl) v⟩

/-- Mapping the entries keeps the ports of a list. -/
theorem map_mapScalar_ports {β : Type} [Storage β] (g : α → β) (vs : List (ErasedValue α)) :
    (vs.map (mapScalar g)).map Sigma.fst = vs.map Sigma.fst := by
  rw [List.map_map]
  rfl

/-- The ports property of a relation of an operator's inputs and outputs: every output is at the
operator's output ports. -/
abbrev AtPorts {ins outs : List Port} (_op : Op ins outs)
    (R : Spec (List (ErasedValue α)) (List (ErasedValue α))) : Prop :=
  ∀ xs ys, R xs ys → ys.map Sigma.fst = outs

variable [Context α] [Op.Capabilities α]

namespace Shortcut

/-- **The plain or dot reading returns outputs at the operator's output ports.** -/
theorem base_ports {acc : Op.Accumulators α} {c : Op.Choice} {ins outs : List Port}
    (op : Op ins outs) : AtPorts op ((base acc c).allows op) := by
  intro xs ys h
  simp only [base] at h
  split at h
  · obtain ⟨_, _, _, -, -, -, -, rfl⟩ := Op.invokeAt_eq_ok_iff.1 h
    exact Port.Values.toErased_ports _ _
  · simp only [Op.dotSpec] at h
    split at h
    · obtain ⟨vs, -, d, -, -, -, -, hd, entry, rfl, -⟩ := h
      exact Op.output_ports_of_dots? hd entry
    · obtain ⟨_, _, _, -, -, -, -, rfl⟩ := Op.invokeAt_eq_ok_iff.1 h
      exact Port.Values.toErased_ports _ _

/-- **`reciprocal`'s alternatives return outputs at the operator's output ports.** -/
theorem reciprocalAt_ports {ins outs : List Port} {op : Op ins outs}
    {R : Spec (List (ErasedValue α)) (List (ErasedValue α))} (hR : reciprocalAt op = some R) :
    AtPorts op R := by
  intro xs ys h
  unfold reciprocalAt at hR
  split at hR
  · unfold divReciprocal at hR
    split at hR
    · cases hR
      obtain ⟨x, y, q, rfl, -, hm⟩ := h
      obtain ⟨_, _, _, -, -, -, -, -, -, rfl⟩ := Op.invoke_eq_ok hm
      exact Port.Values.toErased_ports _ _
    · cases hR
  · cases hR
    obtain ⟨z, -, hs⟩ := h
    obtain ⟨_, _, _, -, -, -, -, -, -, rfl⟩ := Op.invoke_eq_ok hs
    exact Port.Values.toErased_ports _ _
  · cases hR

/-- **`fast_min_max`'s alternatives return outputs at the operator's output ports** where the
node's own results do. -/
theorem fastMinMaxAt_ports {S : Op.Semantics α}
    (hS : ∀ {ins outs : List Port} (op : Op ins outs), AtPorts op (S op))
    {ins outs : List Port} {op : Op ins outs}
    {R : Spec (List (ErasedValue α)) (List (ErasedValue α))} (hR : fastMinMaxAt S op = some R) :
    AtPorts op R := by
  intro xs ys h
  unfold fastMinMaxAt at hR
  split at hR <;> try (unfold extremumAt at hR; split at hR)
  all_goals cases hR
  all_goals
    obtain ⟨a, b, z, ha, -, rfl, hp, -⟩ := h
    have hz := hS _ _ _ ha
    simp only [List.map_cons, List.map_nil] at hz ⊢
    rw [← hz, hp.port]

/-- **`bf16x3`'s alternatives return outputs at the operator's output ports.** -/
theorem bf16x3At_ports {r : Option (BinaryReading α)} {S : Op.Semantics α} {ins outs : List Port}
    {op : Op ins outs} {R : Spec (List (ErasedValue α)) (List (ErasedValue α))}
    (hR : bf16x3At r S op = some R) : AtPorts op R := by
  intro xs ys h
  unfold bf16x3At at hR
  split at hR
  · cases hR
  · split at hR
    · cases hR
      obtain ⟨-, vs, d, entry, -, -, hd, rfl, -⟩ := h
      exact Op.output_ports_of_dots? hd entry
    · cases hR

/-- **The op words return outputs at the operator's output ports** where the node's own results
do. -/
theorem opWords_ports {r : Option (BinaryReading α)} {ws : List Lean.Name} {c : Op.Choice}
    {S : Op.Semantics α} (hS : ∀ {ins outs : List Port} (op : Op ins outs), AtPorts op (S op))
    {ins outs : List Port} (op : Op ins outs) : AtPorts op ((opWords r ws c S).allows op) := by
  intro xs ys h
  simp only [opWords] at h
  split at h
  · rename_i R hR
    simp only [Option.orElse_eq_orElse, Option.orElse_eq_or, Option.or_eq_some_iff] at hR
    rcases hR with hR | ⟨-, hR | ⟨-, hR⟩⟩ <;> split at hR
    · exact reciprocalAt_ports hR xs ys h
    · cases hR
    · exact fastMinMaxAt_ports hS hR xs ys h
    · cases hR
    · exact bf16x3At_ports hR xs ys h
    · cases hR
  · exact hS op xs ys h

/-- **A node's op words on its plain or dot reading return outputs at its output ports**, at
every scalar. -/
theorem core_ports {β : Type} [Storage β] [Context β] [Op.Capabilities β]
    {r : Option (BinaryReading β)} {ws : List Lean.Name} {c : Op.Choice} {ins outs : List Port}
    (op : Op ins outs) : AtPorts op ((core β r ws c).allows op) :=
  opWords_ports (fun op => base_ports op) op

/-- **What a node computes under the op words and `excess_precision` is at its output ports.** -/
theorem inner_ports {r : Option (BinaryReading α)} {ws : List Lean.Name} {c : Op.Choice}
    {ins outs : List Port} (op : Op ins outs) : AtPorts op ((inner r ws c).allows op) := by
  rintro xs ys (h | ⟨-, r', F, -, -, zs, hz, rfl⟩)
  · exact core_ports op xs ys h
  · rw [map_mapScalar_ports]
    exact core_ports op _ zs hz

end Shortcut

/-- **Every output a node returns under shortcuts is at its operator's output ports.** -/
theorem atShortcuts_ports {r : Option (BinaryReading α)} {ws : List Lean.Name} {c : Op.Choice}
    {ins outs : List Port} (op : Op ins outs) : AtPorts op ((atShortcuts r ws c).allows op) := by
  rintro xs ys ⟨_, xs', ys', -, h, hy⟩
  rw [← Entries.ports hy]
  exact Shortcut.inner_ports op xs' ys' h

/-- **With no shortcut, a node returns what the plain or dot reading of its choice returns.** -/
theorem atShortcuts_nil {r : Option (BinaryReading α)} {c : Op.Choice} {ins outs : List Port}
    {op : Op ins outs} {xs ys : List (ErasedValue α)} :
    (atShortcuts r [] c).allows op xs ys ↔
      (Shortcut.base (Shortcut.accumulatorsOf r) c).allows op xs ys := by
  have inputs (xs' : List (ErasedValue α)) :
      List.Forall₂ (fun (p : ErasedValue α × Nat) v => Entries (Shortcut.Steps []) p.1 v)
        xs.zipIdx xs' ↔ xs = xs' :=
    (List.forall₂_map_left_iff (R := Entries (Shortcut.Steps [])) (f := Prod.fst)).symm.trans
      (by rw [List.zipIdx_map_fst]; exact Entries.forall₂_eq_iff)
  constructor
  · rintro ⟨_, xs', ys', hx, h, hy⟩
    simp only [Shortcut.valueRels_nil] at hx hy
    obtain rfl := (inputs xs').1 hx
    obtain rfl := Entries.forall₂_eq_iff.1 hy
    rcases h with h | ⟨hm, -⟩
    · simpa [Shortcut.core, Shortcut.opWords] using h
    · simp at hm
  · intro h
    refine ⟨.nearest, xs, ys, ?_, .inl (by simpa [Shortcut.core, Shortcut.opWords] using h), ?_⟩
    · simpa only [Shortcut.valueRels_nil] using (inputs xs).2 rfl
    · simp only [Shortcut.valueRels_nil]
      exact Entries.forall₂_eq_iff.2 rfl

/-- **A node reads only the table's words**: under a list of shortcuts that takes none of them, it
returns what it returns under no shortcut. -/
theorem atShortcuts_untaken {r : Option (BinaryReading α)} {ws : List Lean.Name}
    (h : Shortcut.Untaken ws) {c : Op.Choice} {ins outs : List Port} {op : Op ins outs}
    {xs ys : List (ErasedValue α)} :
    (atShortcuts r ws c).allows op xs ys ↔ (atShortcuts r [] c).allows op xs ys := by
  have hn (n : Lean.Name) (hn : n ∈ Shortcut.words.map (·.name)) : n ∉ ws := h n hn
  have hrec := hn `reciprocal (by simp [Shortcut.words])
  have hfm := hn `fast_min_max (by simp [Shortcut.words])
  have hbf := hn `bf16x3 (by simp [Shortcut.words])
  have hex := hn `excess_precision (by simp [Shortcut.words])
  simp only [atShortcuts, Shortcut.inner, Shortcut.core, Shortcut.opWords,
    Shortcut.valueRels_untaken h, Shortcut.valueRels_nil, hrec, hfm, hbf, hex,
    List.not_mem_nil, false_and, or_false, ↓reduceIte]

/-- **At a choice where it returns its run, a node returns what `Op.invokeAt` returns there.** -/
theorem atChoice_iff_invokeAt {r : Option (BinaryReading α)} {c : Op.Choice}
    (h : Shortcut.Runs c) {ins outs : List Port} {op : Op ins outs}
    {xs ys : List (ErasedValue α)} :
    (atChoice r c).allows op xs ys ↔ op.invokeAt c xs = .ok ys := by
  unfold atChoice
  rw [atShortcuts_untaken h.2, atShortcuts_nil]
  simp [Shortcut.base, h.1]

/-- **At a scalar read as no binary format, a node of an operator that no op word reaches and that
computes no dot product returns its run**, at every choice: such a node has no value word, no wider
format and no accumulator to read. -/
theorem invokeAt_of_atChoice_none {c : Op.Choice} {ins outs : List Port} {op : Op ins outs}
    (hd : op.dotCount? = none) (hrec : Shortcut.reciprocalAt (α := α) (op.withChoice c) = none)
    (hfm : ∀ S : Op.Semantics α, Shortcut.fastMinMaxAt S op = none)
    {xs ys : List (ErasedValue α)} (h : (atChoice none c).allows op xs ys) :
    op.invokeAt c xs = .ok ys := by
  obtain ⟨mode, xs', ys', hx, hin, hy⟩ := h
  have hxs : xs = xs' := by
    have := (List.forall₂_map_left_iff (R := Entries Eq) (f := Prod.fst)).2
      (hx.imp fun p v h => Entries.mono (fun _ _ hab =>
        (Shortcut.Steps.eq_of Shortcut.valueRels_none hab).symm) h)
    rw [List.zipIdx_map_fst] at this
    exact Entries.forall₂_eq_iff.1 this
  have hys : ys' = ys := Entries.forall₂_eq_iff.1 (hy.imp fun _ _ h =>
    Entries.mono (fun _ _ hab => (Shortcut.Steps.eq_of Shortcut.valueRels_none hab).symm) h)
  subst hxs hys
  rcases hin with h | ⟨-, r', F, hr, -⟩
  · simp only [Shortcut.core, Shortcut.opWords, hrec, hfm, Shortcut.bf16x3At, ite_self,
      Option.orElse_eq_orElse, Option.orElse_none] at h
    simp only [Shortcut.base, Op.dotSpec, hd, Option.isSome_none, Bool.false_eq_true,
      ↓reduceIte, ite_self] at h
    exact h
  · cases hr

/-- **More choices allow more results**, at every operator. -/
theorem allowedShortcuts_monotone (r : Option (BinaryReading α)) :
    Monotone (allowedShortcuts (α := α) r) := fun _ _ h _ _ op =>
  FloatLib.Numerics.Refine.Refines.of_le fun _ _ ⟨c, hc, hrun⟩ => ⟨c, h _ _ op c hc, hrun⟩

/-- **The run at a computed choice is a result**: where `c` takes no shortcut and keeps partial
sums in the result's format, what `Op.invokeAt` returns at `c` is a result the node allows there,
whether or not `c` lets products be fused. -/
theorem atChoice_of_invokeAt {r : Option (BinaryReading α)} {c : Op.Choice}
    (hc : Computed c = true) {ins outs : List Port} {op : Op ins outs}
    {xs ys : List (ErasedValue α)} (h : op.invokeAt c xs = .ok ys) :
    (atChoice r c).allows op xs ys := by
  simp only [Computed, Bool.and_eq_true, List.isEmpty_iff] at hc
  unfold atChoice
  rw [hc.1, atShortcuts_nil]
  simp only [Shortcut.base]
  split
  · exact h
  · exact Op.invokeAt_dotSpec _ hc.2 h

/-- **The reading of a choice that keeps its partial sums in the result's format does not depend
on the accumulators**: its dot products are computed in the scalar's own arithmetic. -/
theorem Shortcut.base_of_accumulate_nil {c : Op.Choice} (hc : c.accumulate = [])
    (acc acc' : Op.Accumulators α) : Shortcut.base acc c = Shortcut.base acc' c := by
  simp only [Shortcut.base, Op.dotSpec, Op.Choice.dots, hc, List.isEmpty_nil, ↓reduceIte]

/-- **A result of a choice's reading is a result the node allows there**: where `c` takes no
shortcut and keeps its partial sums in the result's format, what `Shortcut.base` allows at `c`,
with any accumulators, the run at `c` or its dot reading where it fuses products, is a result at
`c`. -/
theorem atChoice_of_base {r : Option (BinaryReading α)} {acc : Op.Accumulators α}
    {c : Op.Choice} (hsc : c.shortcuts = []) (hc : c.accumulate = []) {ins outs : List Port}
    {op : Op ins outs} {xs ys : List (ErasedValue α)} (h : (Shortcut.base acc c).allows op xs ys) :
    (atChoice r c).allows op xs ys := by
  unfold atChoice
  rw [hsc, atShortcuts_nil, Shortcut.base_of_accumulate_nil hc]
  exact h

/-- Under choices that `C'` admits and the run computes, what `Op.allowed` gives is allowed. -/
theorem allowed_le_allowedShortcuts {C C' : Op.Choices} (r : Option (BinaryReading α))
    (hle : C ≤ C')
    (hc : ∀ {ins outs : List Port} (op : Op ins outs) c, C op c → Computed c = true) :
    (Op.allowed C : Op.Semantics α) ≤ allowedShortcuts r C' :=
  fun _ _ op => FloatLib.Numerics.Refine.Refines.of_le fun _ _ ⟨c, hC, hrun⟩ =>
    ⟨c, hle _ _ op c hC, atChoice_of_invokeAt (hc op c hC) hrun⟩

/-- **At the choices where a node returns its run, it allows what `Op.allowed` allows**: under the
choices that are plain and take none of the table's words (`basicChoices`), the reading is the run
at the choice.  -/
theorem allowedShortcuts_basic (r : Option (BinaryReading α)) (C : Op.Choices) :
    allowedShortcuts r (basicChoices C) = Op.allowed (basicChoices C) := by
  show Op.Semantics.mk _ = Op.Semantics.mk _
  congr
  funext ins outs op xs ys
  exact propext ⟨fun ⟨c, hc, h⟩ => ⟨c, hc, (atChoice_iff_invokeAt hc.2).1 h⟩,
    fun ⟨c, hc, h⟩ => ⟨c, hc, (atChoice_iff_invokeAt hc.2).2 h⟩⟩

/-- Every output a node returns at a choice is at its operator's output ports. -/
theorem atChoice_ports {r : Option (BinaryReading α)} {c : Op.Choice} {ins outs : List Port}
    (op : Op ins outs) : AtPorts op ((atChoice r c).allows op) :=
  atShortcuts_ports op

end Laws

end TorchLean.IR
