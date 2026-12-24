/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table
public import Mathlib.Data.Fintype.Card
public import Mathlib.Logic.Equiv.Fintype
meta import Lean.Elab.Command

/-!
# The wire records of the registered operators

An erased operator is `Σ ins outs, Op ins outs`. Its wire record (`Op.Wire`) holds the format
version `Op.Wire.formatVersion`, the constructor's name as its tag, and one field
(`Op.Wire.Field`) for each implicit shape and attribute. The fields are shapes, naturals, Booleans,
lists of naturals for axis lists and functions on `Fin r`, and pairs for batch dimensions. A custom
node's name is a string, a generalized operator's element type is an `Op.Element` and a reduction's
order is a `ReduceOrder`.

How a value of an attribute type is written is the type's codec (`Op.Wire.Codec`): the one field of
the value and how a field is read back, with the law that reading gives the value back
(`Op.Wire.Codec.read_write`). Each codec here is one line over a reader and the lemma that inverts
it: an axis below a rank (`fin?`, `fin?_val`), a list of axes (`finList?`), batch pairs
(`finPairs?`), a function on `Fin r` (`fun?`), a function between `Fin` types (`finFun?`), a
bijection (`equiv?`), a key below `2 ^ 64` (`uint64?`), a numeric element type
(`Op.Element.numeric?`), the code of an enumeration (`sqrtPolicyCode`, `divRoundingCode`,
`geluApproximationCode`, `clampBoundsCode`, `bitcastSideCode`, `poolOpCode`, `reduceOpCode`,
`scatterOpCode`, `scheduleCode`), the field of a clamp's tie rule and of a cast source
(`clampTiesField`, `castSourceField`), and a function by its name (`SpecialFn.torchName`,
`ComplexFn.jaxName`). A two-valued attribute is a Boolean (`Codec.ofBool`): whether a loss's
reduction is the mean, `pow`'s exponent is live, `crossEntropy`'s input holds probabilities,
`softplus`'s tail is linear, a clamp bound is a tensor, and an attention operator is masked and
weighted. A shape is a `List Nat` (`Shape` is an abbreviation), so shapes and lists of shapes have
the named codecs `Codec.shape` and `Codec.shapes`, which the generator picks by the binder's type as
written.

`TorchLean.Tensor.Op.Schema` generates the encoder `Op.encode` and the decoder `Op.decode` from the
declaration of `Op` and these codecs, and `TorchLean.Tensor.Op.Codec` proves that decoding inverts
encoding.

Records are version 21 (`Op.Wire.formatVersion`), and `Op.decode` accepts version 21 only. Proof
attributes are not sent, and `Op.decode` decides each one (`prop?`). It checks what the typed
operator needs through the codecs: an axis below the rank, an equivalence that is a bijection, a
key below `2 ^ 64`, a numeric element on an arithmetic operator or a comparison. It rejects any
unknown tag and any field list other than its tag's. It does not run `Op.check`: a decoded pooling
with an ill-formed window is an operator value, which a recorder rejects before reading its input.
The ports are recomputed from the attributes, so two operators at different shapes have different
records.

`Op.tag` reads the tag from the constructor alone, without building the record: one case per
constructor, each its literal name, which `ctor_name%` generates from the declaration of `Op`.
`Op.encode_tag` proves it the tag of `Op.encode` at every operator, so the eager interpreter, the
session and the recorders, which need the tag at every call, read it there.

The record holds attributes only. A frozen scalar (an epsilon, a slope) is a graph input and a
custom node's program is graph payload, so neither is part of the operator value. A record
identifies an operator, not its arithmetic. What the operator computes at a scalar type (the
`InverseTrig` instance that computes `atan`, `Context.sign` at a NaN, the sign of a zero
`remainder`) is that of the TorchLean revision that evaluates the record. An artifact whose results
must be reproduced should cite that revision alongside its records.
-/

meta section

open Lean Elab Term Meta in
/-- `ctor_name% T` is the function from the values of the inductive type `T` to the names of their
constructors (the last component of each), at every value of `T`'s parameters and indices: one
`casesOn` of `T` whose case of the constructor `c` is the literal name of `c`, so it reduces in one
step at a constructor and compiles to a jump on the constructor. -/
elab "ctor_name% " t:ident : term => do
  let ind ← getConstInfoInduct (← realizeGlobalConstNoOverloadWithInfo t)
  let levels := ind.levelParams.map mkLevelParam
  let string := Lean.mkConst ``String
  forallTelescope ind.type fun args _ => do
    let params := args.extract 0 ind.numParams
    let indices := args.extract ind.numParams args.size
    let value := mkAppN (Lean.mkConst ind.name levels) args
    withLocalDeclD `x value fun x => do
      let motive ← mkLambdaFVars indices
        (← withLocalDeclD `y value fun y => mkLambdaFVars #[y] string)
      let cases ← ind.ctors.toArray.mapM fun c => do
        forallTelescope (← inferType (mkAppN (Lean.mkConst c levels) params)) fun fields _ =>
          mkLambdaFVars fields (mkStrLit c.lastComponentAsString)
      let body := mkAppN (Lean.mkConst (mkCasesOnName ind.name) (.succ .zero :: levels))
        (params ++ #[motive] ++ indices ++ #[x] ++ cases)
      mkLambdaFVars (args.push x) body

end

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- The validity of a gather's dimension numbers, decided from its three conditions. -/
instance Shape.decidableGatherValid (s t : Shape) (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) :
    Decidable (Shape.GatherValid s t dims batchDims) :=
  decidable_of_iff ((dims ++ batchDims.map Prod.fst).Nodup ∧ (batchDims.map Prod.snd).Nodup ∧
      ∀ p ∈ batchDims, s.extent p.1 = t.extent p.2)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun h => ⟨h.nodup, h.nodup_snd, h.extent_eq⟩⟩

/-- The validity of a contraction's axis pairs, decided from its three conditions. -/
instance Shape.decidableContractValid (s t : Shape)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) :
    Decidable (Shape.ContractValid s t dims batchDims) :=
  decidable_of_iff (((batchDims ++ dims).map Prod.fst).Nodup ∧
      ((batchDims ++ dims).map Prod.snd).Nodup ∧
      ∀ p ∈ batchDims ++ dims, s.extent p.1 = t.extent p.2)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun h => ⟨h.nodup_left, h.nodup_right, h.extent_eq⟩⟩

/-- One field of an operator's wire record. -/
inductive Op.Wire.Field where
  /-- A shape. -/
  | shape (value : Shape)
  /-- A list of shapes. -/
  | shapes (value : List Shape)
  /-- A natural number. -/
  | nat (value : Nat)
  /-- A list of naturals: an axis list, the images of an equivalence, a function on `Fin r`. -/
  | nats (value : List Nat)
  /-- A list of pairs of naturals: batch dimensions. -/
  | pairs (value : List (Nat × Nat))
  /-- A Boolean. -/
  | bool (value : Bool)
  /-- A name. -/
  | name (value : String)
  /-- The element type of a generalized operator. -/
  | element (value : Op.Element)
  /-- The order of a reduction. -/
  | order (value : ReduceOrder)
  deriving DecidableEq, Hashable, Repr

/-- The wire record of an erased operator. -/
structure Op.Wire where
  /-- The format version. -/
  version : Nat
  /-- The constructor's name. -/
  tag : String
  /-- The implicit shapes and attributes, in binder order. -/
  fields : List Op.Wire.Field
  deriving DecidableEq, Hashable, Repr

namespace Op.Wire

/-- The format version of the records `Op.encode` writes and the one version `Op.decode` reads,
raised by any change that makes a stored record name another operator or other attributes, or fail
to decode. -/
def formatVersion : Nat := 21

/-- `i` as an index below `n`, if it is one: `Tensor.ReduceOrder.position`. -/
def fin? (n i : Nat) : Option (Fin n) := Tensor.ReduceOrder.position n i

/-- `fin? n` reads back every index below `n` from its value. -/
@[simp] theorem fin?_val {n : Nat} (i : Fin n) : fin? n i.val = some i :=
  Tensor.ReduceOrder.position_of_lt i.isLt

/-- Every entry of `l` as an index below `n`, if each is one. -/
def finList? (n : Nat) (l : List Nat) : Option (List (Fin n)) := l.mapM (fin? n)

/-- `finList? n` reads back every list of indices below `n` from their values. -/
@[simp] theorem finList?_map {n : Nat} (l : List (Fin n)) :
    finList? n (l.map (·.val)) = some l := by
  induction l with
  | nil => rfl
  | cons i l ih => simp_all [finList?, List.mapM_cons]

/-- Every pair of `l` as a pair of indices below `m` and `n`, if each is one. -/
def finPairs? (m n : Nat) (l : List (Nat × Nat)) : Option (List (Fin m × Fin n)) :=
  l.mapM fun p => do pure (← fin? m p.1, ← fin? n p.2)

/-- `finPairs? m n` reads back every list of index pairs from their values. -/
@[simp] theorem finPairs?_map {m n : Nat} (l : List (Fin m × Fin n)) :
    finPairs? m n (l.map fun p => (p.1.val, p.2.val)) = some l := by
  induction l with
  | nil => rfl
  | cons p l ih => simp_all [finPairs?, List.mapM_cons]

/-- A proof of `p`, if it holds. -/
def prop? (p : Prop) [Decidable p] : Option (PLift p) := if h : p then some ⟨h⟩ else none

/-- `prop? p` is the proof of `p` when `p` holds. -/
@[simp] theorem prop?_of {p : Prop} [Decidable p] (h : p) : prop? p = some ⟨h⟩ := by
  simp [prop?, h]

/-- The function on `Fin n` reading `l`, if `l` has length `n`. -/
def fun? (n : Nat) (l : List Nat) : Option (Fin n → Nat) :=
  if h : l.length = n then some fun i => l[i.val]'(h ▸ i.isLt) else none

/-- `fun? n` reads back every function on `Fin n` from the list of its values. -/
@[simp] theorem fun?_ofFn {n : Nat} (f : Fin n → Nat) : fun? n (List.ofFn f) = some f := by
  simp [fun?]



/-- The function `Fin m → Fin n` reading `l`, if `l` has length `m` and its entries are below `n`.
It need not be injective or surjective (`equiv?` reads a bijection). -/
def finFun? (m n : Nat) (l : List Nat) : Option (Fin m → Fin n) := do
  let f ← fun? m l
  if h : ∀ i, f i < n then some fun i => ⟨f i, h i⟩ else none

/-- `finFun? m n` reads back every function `Fin m → Fin n` from the list of its values. -/
@[simp] theorem finFun?_ofFn {m n : Nat} (f : Fin m → Fin n) :
    finFun? m n (List.ofFn fun i => (f i).val) = some f := by
  simp [finFun?]

/-- `k` as a 64-bit word, if it is below `2 ^ 64`. -/
def uint64? (k : Nat) : Option UInt64 := if k < UInt64.size then some (UInt64.ofNat k) else none

/-- `uint64?` reads back every 64-bit word from its value. -/
@[simp] theorem uint64?_toNat (k : UInt64) : uint64? k.toNat = some k := by
  simp [uint64?, UInt64.toNat_lt_size]

/-- The equivalence `Fin m ≃ Fin n` sending `i` to the `i`-th entry of `l`, if `l` lists a
bijection. -/
def equiv? (m n : Nat) (l : List Nat) : Option (Fin m ≃ Fin n) :=
  if hlen : l.length = m then
    if hlt : ∀ i : Fin m, l[i.val]'(hlen ▸ i.isLt) < n then
      let f : Fin m → Fin n := fun i => ⟨l[i.val]'(hlen ▸ i.isLt), hlt i⟩
      if hb : Function.Bijective f then
        some ⟨f, Fintype.bijInv hb, Fintype.leftInverse_bijInv hb, Fintype.rightInverse_bijInv hb⟩
      else none
    else none
  else none

/-- `equiv? m n` reads back every equivalence `Fin m ≃ Fin n` from the list of its values. -/
@[simp] theorem equiv?_ofFn {m n : Nat} (e : Fin m ≃ Fin n) :
    equiv? m n (List.ofFn fun i => (e i).val) = some e := by
  unfold equiv?
  simp only [List.length_ofFn, dite_true, List.getElem_ofFn, Fin.is_lt, implies_true]
  split
  · congr 1
    exact Equiv.ext fun i => by simp
  · rename_i h
    exact absurd (by simp) h

/-- A pooling reduction as a natural. -/
def poolOpCode : PoolOp → Nat
  | .sum => 0
  | .max => 1
  | .min => 2
  | .avg false => 3
  | .avg true => 4

/-- The pooling reduction of a code. -/
def poolOp? : Nat → Option PoolOp
  | 0 => some .sum
  | 1 => some .max
  | 2 => some .min
  | 3 => some (.avg false)
  | 4 => some (.avg true)
  | _ => none

/-- `poolOp?` reads back every `PoolOp` from its code. -/
@[simp] theorem poolOp?_code (op : PoolOp) : poolOp? (poolOpCode op) = some op := by
  cases op with
  | avg countIncludePad => cases countIncludePad <;> rfl
  | _ => rfl

/-- A reduction as a natural. -/
def reduceOpCode : Tensor.ReduceOp → Nat
  | .sum => 0
  | .prod => 1
  | .max => 2
  | .min => 3

/-- The reduction of a code. -/
def reduceOp? : Nat → Option Tensor.ReduceOp
  | 0 => some .sum
  | 1 => some .prod
  | 2 => some .max
  | 3 => some .min
  | _ => none

/-- `reduceOp?` reads back every `Tensor.ReduceOp` from its code. -/
@[simp] theorem reduceOp?_code (op : Tensor.ReduceOp) : reduceOp? (reduceOpCode op) = some op := by
  cases op <;> rfl

/-- A scatter operation as a natural: `0` for replacement, one more than the reduction's code for
a reduction that includes the base, and five more for one that leaves it out. -/
def scatterOpCode : Tensor.ScatterOp → Nat
  | .replace => 0
  | .reduce op true => reduceOpCode op + 1
  | .reduce op false => reduceOpCode op + 5

/-- The scatter operation of a code. -/
def scatterOp? : Nat → Option Tensor.ScatterOp
  | 0 => some .replace
  | n + 1 => if n < 4 then (reduceOp? n).map (.reduce · true)
      else (reduceOp? (n - 4)).map (.reduce · false)

/-- `scatterOp?` reads back every `Tensor.ScatterOp` from its code. -/
@[simp] theorem scatterOp?_code (rule : Tensor.ScatterOp) :
    scatterOp? (scatterOpCode rule) = some rule := by
  cases rule with
  | replace => rfl
  | reduce op includeSelf => cases op <;> cases includeSelf <;> rfl

/-- A division's rounding as a natural: `0` for true division, `1` toward zero, `2` flooring. -/
def divRoundingCode : DivRounding → Nat
  | .none => 0
  | .trunc => 1
  | .floor => 2

/-- The division rounding of a code. -/
def divRounding? : Nat → Option DivRounding
  | 0 => some .none
  | 1 => some .trunc
  | 2 => some .floor
  | _ => none

/-- `divRounding?` reads back every `DivRounding` from its code. -/
@[simp] theorem divRounding?_code (rounding : DivRounding) :
    divRounding? (divRoundingCode rounding) = some rounding := by
  cases rounding <;> rfl

/-- A GELU approximation as a natural: `0` for the exact formula, `1` for the tanh formula. -/
def geluApproximationCode : GELUApproximation → Nat
  | .none => 0
  | .tanh => 1

/-- The GELU approximation of a code. -/
def geluApproximation? : Nat → Option GELUApproximation
  | 0 => some .none
  | 1 => some .tanh
  | _ => none

/-- `geluApproximation?` reads back every `GELUApproximation` from its code. -/
@[simp] theorem geluApproximation?_code (approximate : GELUApproximation) :
    geluApproximation? (geluApproximationCode approximate) = some approximate := by
  cases approximate <;> rfl

/-- A square root's policy as a natural: `0` for IEEE's root (`.unclamped`), `1` for the root of
the argument clamped below at zero (`.clampNegative`). -/
def sqrtPolicyCode : Tensor.SqrtPolicy → Nat
  | .unclamped => 0
  | .clampNegative => 1

/-- The square-root policy of a code. -/
def sqrtPolicy? : Nat → Option Tensor.SqrtPolicy
  | 0 => some .unclamped
  | 1 => some .clampNegative
  | _ => none

/-- `sqrtPolicy?` reads back every `Tensor.SqrtPolicy` from its code. -/
@[simp] theorem sqrtPolicy?_code (policy : Tensor.SqrtPolicy) :
    sqrtPolicy? (sqrtPolicyCode policy) = some policy := by
  cases policy <;> rfl

/-- The bounds of a clamp as a natural: `0` for a lower bound, `1` for an upper bound, `2` for
both. -/
def clampBoundsCode : Op.ClampBounds → Nat
  | .below => 0
  | .above => 1
  | .both => 2

/-- The bounds of a clamp of a code. -/
def clampBounds? : Nat → Option Op.ClampBounds
  | 0 => some .below
  | 1 => some .above
  | 2 => some .both
  | _ => none

/-- `clampBounds?` reads back every `Op.ClampBounds` from its code. -/
@[simp] theorem clampBounds?_code (bounds : Op.ClampBounds) :
    clampBounds? (clampBoundsCode bounds) = some bounds := by
  cases bounds <;> rfl

/-- The tie rule of a clamp as a field: for the rules `interior` and `closed` the Boolean that the
rule is `closed`, as records written before the rule `split` existed hold it, and the natural `2`
for `split`. -/
def clampTiesField : Tensor.ClampTies → Field
  | .interior => .bool false
  | .closed => .bool true
  | .split => .nat 2

/-- The tie rule of a clamp of a field. -/
def clampTies? : Field → Option Tensor.ClampTies
  | .bool false => some .interior
  | .bool true => some .closed
  | .nat 2 => some .split
  | _ => none

/-- `clampTies?` reads back every `Tensor.ClampTies` from its field. -/
@[simp] theorem clampTies?_field (ties : Tensor.ClampTies) :
    clampTies? (clampTiesField ties) = some ties := by
  cases ties <;> rfl

/-- A cast source as a record field: the natural `0` for Booleans and `bound + 1` for indices below
`bound`, and the element field of their integer type for integer words. -/
def castSourceField : Op.CastSource → Field
  | .bool => .nat 0
  | .index bound => .nat (bound + 1)
  | .integer signed width => .element (.integer signed width)

/-- The cast source of a field. Every natural is the field of a Boolean or index source, and the
element field of an integer type that of its words. -/
def castSource? : Field → Option Op.CastSource
  | .nat 0 => some .bool
  | .nat (bound + 1) => some (.index bound)
  | .element (.integer signed width) => some (.integer signed width)
  | _ => none

/-- `castSource?` reads back every `Op.CastSource` from its field. -/
@[simp] theorem castSource?_field (source : Op.CastSource) :
    castSource? (castSourceField source) = some source := by
  cases source <;> rfl

/-- The field of an index below `bound` is the natural of an index below `0` plus `bound`, so that
the op table lists one index code. -/
theorem castSourceField_index (bound : Nat) :
    castSourceField (.index bound) = .nat (1 + bound) := by
  simp [castSourceField, Nat.add_comm]

/-- A side of `Op.bitcast` as a natural: `0` for the scalar, `1` for an unsigned and `2` for a
signed integer. -/
def bitcastSideCode : Op.BitcastSide → Nat
  | .scalar => 0
  | .integer false => 1
  | .integer true => 2

/-- The side of `Op.bitcast` of a code. -/
def bitcastSide? : Nat → Option Op.BitcastSide
  | 0 => some .scalar
  | 1 => some (.integer false)
  | 2 => some (.integer true)
  | _ => none

/-- `bitcastSide?` reads back every `Op.BitcastSide` from its code. -/
@[simp] theorem bitcastSide?_code (word : Op.BitcastSide) :
    bitcastSide? (bitcastSideCode word) = some word := by
  obtain _ | ⟨_ | _⟩ := word <;> rfl

/-- A softmax schedule as a natural: `0` for the two-pass schedule, `size + 1` for the online
schedule over blocks of `size` keys. -/
def scheduleCode : Softmax.Schedule → Nat
  | .twoPass => 0
  | .online blocks => blocks.size + 1

/-- The softmax schedule of a code. Every natural is the code of one. -/
def scheduleOfCode : Nat → Softmax.Schedule
  | 0 => .twoPass
  | size + 1 => .online ⟨size⟩

/-- `scheduleOfCode` reads back every `Softmax.Schedule` from its code. -/
@[simp] theorem scheduleOfCode_code (schedule : Softmax.Schedule) :
    scheduleOfCode (scheduleCode schedule) = schedule := by
  cases schedule <;> rfl

/-- The kind of a field of a wire record: the constructor of `Op.Wire.Field` it uses. -/
inductive Field.Kind where
  /-- `Field.shape`. -/
  | shape
  /-- `Field.shapes`. -/
  | shapes
  /-- `Field.nat`. -/
  | nat
  /-- `Field.nats`. -/
  | nats
  /-- `Field.pairs`. -/
  | pairs
  /-- `Field.bool`. -/
  | bool
  /-- `Field.name`. -/
  | name
  /-- `Field.element`. -/
  | element
  /-- `Field.order`. -/
  | order
  deriving DecidableEq, Repr, Inhabited

/-- The kind of a field. -/
def Field.kind : Field → Field.Kind
  | .shape _ => .shape
  | .shapes _ => .shapes
  | .nat _ => .nat
  | .nats _ => .nats
  | .pairs _ => .pairs
  | .bool _ => .bool
  | .name _ => .name
  | .element _ => .element
  | .order _ => .order

/-- The shape of a shape field. -/
@[inline] def Field.shape? : Field → Option Shape
  | .shape s => some s
  | _ => none

/-- The shapes of a shape-list field. -/
@[inline] def Field.shapes? : Field → Option (List Shape)
  | .shapes l => some l
  | _ => none

/-- The natural of a natural field. -/
@[inline] def Field.nat? : Field → Option Nat
  | .nat n => some n
  | _ => none

/-- The naturals of a natural-list field. -/
@[inline] def Field.nats? : Field → Option (List Nat)
  | .nats l => some l
  | _ => none

/-- The pairs of a pair field. -/
@[inline] def Field.pairs? : Field → Option (List (Nat × Nat))
  | .pairs l => some l
  | _ => none

/-- The Boolean of a Boolean field. -/
@[inline] def Field.bool? : Field → Option Bool
  | .bool b => some b
  | _ => none

/-- The name of a name field. -/
@[inline] def Field.name? : Field → Option String
  | .name s => some s
  | _ => none

/-- The element type of an element field. -/
@[inline] def Field.element? : Field → Option Op.Element
  | .element e => some e
  | _ => none

/-- The order of an order field. -/
@[inline] def Field.order? : Field → Option ReduceOrder
  | .order o => some o
  | _ => none

/-- How the values of an attribute type `α` are written in a record: the one field of a value, how
a field is read back, and the law that reading gives the value back. The codecs below and their
instances are `@[inline]`, so the generated encoder and decoder compile to the fields' own
constructors and readers. -/
class Codec (α : Type) where
  /-- The kind of every field `write` writes, or `none` when the value decides it. -/
  kind : Option Field.Kind
  /-- The field of a value. -/
  write : α → Field
  /-- The value of a field, if the field holds one. -/
  read : Field → Option α
  /-- Reading a value's field gives the value. -/
  read_write (a : α) : read (write a) = some a

namespace Codec

/-- Shapes, as shape fields. `Shape` abbreviates `List Nat`, so this codec is not an instance: the
generator takes it for a binder written with the type `Shape`. -/
@[inline, instance_reducible] def shape : Codec Shape :=
  ⟨some .shape, .shape, Field.shape?, fun _ => rfl⟩

/-- Lists of shapes, as shape-list fields, for a binder written with the type `List Shape`. -/
@[inline, instance_reducible] def shapes : Codec (List Shape) :=
  ⟨some .shapes, .shapes, Field.shapes?, fun _ => rfl⟩

/-- Naturals, as natural fields. -/
@[inline, instance_reducible] def nat : Codec Nat := ⟨some .nat, .nat, Field.nat?, fun _ => rfl⟩

/-- Lists of naturals, as natural-list fields. -/
@[inline, instance_reducible] def nats : Codec (List Nat) :=
  ⟨some .nats, .nats, Field.nats?, fun _ => rfl⟩

/-- Lists of pairs of naturals, as pair fields. -/
@[inline, instance_reducible] def pairs : Codec (List (Nat × Nat)) :=
  ⟨some .pairs, .pairs, Field.pairs?, fun _ => rfl⟩

/-- Booleans, as Boolean fields. -/
@[inline, instance_reducible] def bool : Codec Bool :=
  ⟨some .bool, .bool, Field.bool?, fun _ => rfl⟩

/-- Names, as name fields. -/
@[inline, instance_reducible] def name : Codec String :=
  ⟨some .name, .name, Field.name?, fun _ => rfl⟩

/-- Element types, as element fields. -/
@[inline, instance_reducible] def element : Codec Op.Element :=
  ⟨some .element, .element, Field.element?, fun _ => rfl⟩

/-- Reduction orders, as order fields. -/
@[inline, instance_reducible] def order : Codec ReduceOrder :=
  ⟨some .order, .order, Field.order?, fun _ => rfl⟩

/-- Fields themselves, for a type whose values decide the kind of their field. -/
@[inline, instance_reducible] def field : Codec Field := ⟨none, id, some, fun _ => rfl⟩

/-- The codec of `α` written as the value `toRaw a` of the codec `c` and read back by `ofRaw`,
which inverts `toRaw` (`h`). -/
@[inline, reducible] def map {α R : Type} (c : Codec R) (toRaw : α → R) (ofRaw : R → Option α)
    (h : ∀ a, ofRaw (toRaw a) = some a) : Codec α where
  kind := c.kind
  write a := c.write (toRaw a)
  read f := (c.read f).bind ofRaw
  read_write a := by simp [c.read_write, h]

/-- The codec of a type of two values, every value `yes` or `no` (`h`), written as the Boolean
`a = yes`. -/
@[inline, reducible] def ofBool {α : Type} [DecidableEq α] (yes no : α)
    (h : ∀ a, a = yes ∨ a = no) : Codec α :=
  bool.map (fun a => decide (a = yes)) (fun b => some (if b then yes else no)) fun a => by
    by_cases ha : a = yes
    · simp [ha]
    · simp [ha, ((h a).resolve_left ha).symm]

end Codec

@[inline] instance : Codec Nat := Codec.nat
@[inline] instance : Codec (List Nat) := Codec.nats
@[inline] instance : Codec Bool := Codec.bool
@[inline] instance : Codec String := Codec.name
@[inline] instance : Codec Op.Element := Codec.element
@[inline] instance : Codec ReduceOrder := Codec.order
@[inline] instance (n : Nat) : Codec (Fin n) := Codec.nat.map (·.val) (fin? n) fin?_val
@[inline] instance (n : Nat) : Codec (List (Fin n)) :=
  Codec.nats.map (·.map (·.val)) (finList? n) finList?_map
@[inline] instance (m n : Nat) : Codec (List (Fin m × Fin n)) :=
  Codec.pairs.map (·.map fun p => (p.1.val, p.2.val)) (finPairs? m n) finPairs?_map
@[inline] instance (n : Nat) : Codec (Fin n → Nat) := Codec.nats.map List.ofFn (fun? n) fun?_ofFn
@[inline] instance (m n : Nat) : Codec (Fin m → Fin n) :=
  Codec.nats.map (fun f => List.ofFn fun i => (f i).val) (finFun? m n) finFun?_ofFn
@[inline] instance (m n : Nat) : Codec (Fin m ≃ Fin n) :=
  Codec.nats.map (fun e => List.ofFn fun i => (e i).val) (equiv? m n) equiv?_ofFn
@[inline] instance : Codec UInt64 := Codec.nat.map UInt64.toNat uint64? uint64?_toNat
@[inline] instance : Codec Op.NumericElement :=
  Codec.element.map Op.NumericElement.toElement Op.Element.numeric? fun e => by cases e <;> rfl
@[inline] instance : Codec Tensor.SqrtPolicy :=
  Codec.nat.map sqrtPolicyCode sqrtPolicy? sqrtPolicy?_code
@[inline] instance : Codec DivRounding :=
  Codec.nat.map divRoundingCode divRounding? divRounding?_code
@[inline] instance : Codec GELUApproximation :=
  Codec.nat.map geluApproximationCode geluApproximation? geluApproximation?_code
@[inline] instance : Codec Op.ClampBounds :=
  Codec.nat.map clampBoundsCode clampBounds? clampBounds?_code
@[inline] instance : Codec Op.BitcastSide :=
  Codec.nat.map bitcastSideCode bitcastSide? bitcastSide?_code
@[inline] instance : Codec Tensor.PoolOp := Codec.nat.map poolOpCode poolOp? poolOp?_code
@[inline] instance : Codec Tensor.ReduceOp := Codec.nat.map reduceOpCode reduceOp? reduceOp?_code
@[inline] instance : Codec Tensor.ScatterOp :=
  Codec.nat.map scatterOpCode scatterOp? scatterOp?_code
@[inline] instance : Codec Softmax.Schedule :=
  Codec.nat.map scheduleCode (fun c => some (scheduleOfCode c)) fun s => by simp
@[inline] instance : Codec Tensor.ClampTies :=
  Codec.field.map clampTiesField clampTies? clampTies?_field
@[inline] instance : Codec Op.CastSource :=
  Codec.field.map castSourceField castSource? castSource?_field
@[inline] instance (n : Nat) : Codec (SpecialFn n) :=
  Codec.name.map SpecialFn.torchName (SpecialFn.ofTorchName? n) SpecialFn.ofTorchName?_torchName
@[inline] instance : Codec ComplexFn :=
  Codec.name.map ComplexFn.jaxName ComplexFn.ofJaxName? ComplexFn.ofJaxName?_jaxName
@[inline] instance : Codec Op.SoftplusTail :=
  Codec.ofBool .linear .smooth fun a => by cases a <;> simp
@[inline] instance : Codec Op.ClampBound :=
  Codec.ofBool .tensor .frozen fun a => by cases a <;> simp
@[inline] instance : Codec Op.Masking :=
  Codec.ofBool .masked .unmasked fun a => by cases a <;> simp
@[inline] instance : Codec Op.Weighting :=
  Codec.ofBool .weighted .unweighted fun a => by cases a <;> simp
@[inline] instance : Codec Op.PowExponent :=
  Codec.ofBool .live .frozen fun a => by cases a <;> simp
@[inline] instance : Codec Loss.Reduction :=
  Codec.ofBool .mean .sum fun a => by cases a <;> simp
@[inline] instance : Codec Op.CrossEntropyInput :=
  Codec.ofBool .probabilities .logits fun a => by cases a <;> simp

/-- The fields of an optional attribute `a` whose default is `d`, in front of `rest`, the fields of
the optional attributes after it: none when `a` is `d` and `rest` is empty, and `a`'s field
otherwise. So a record at the defaults has the fields it had before the attributes existed. -/
def writeOptional {α : Type} [c : Codec α] [DecidableEq α] (a d : α) (rest : List Field) :
    List Field :=
  if a = d ∧ rest = [] then [] else c.write a :: rest

/-- An optional attribute read from the front of `fields`, with the fields after it: the default
`d` when there are none. -/
def readOptional {α : Type} [c : Codec α] (d : α) : List Field → Option (α × List Field)
  | [] => some (d, [])
  | f :: rest => (c.read f).map (·, rest)

/-- Reading an optional attribute from the fields `writeOptional` wrote gives the attribute and
the fields after it, at its default too. -/
theorem readOptional_writeOptional {α : Type} [c : Codec α] [DecidableEq α] (a d : α)
    (rest : List Field) : readOptional d (writeOptional a d rest) = some (a, rest) := by
  unfold writeOptional
  split
  · next h =>
      obtain ⟨rfl, rfl⟩ := h
      rfl
  · simp [readOptional, c.read_write]

end Op.Wire

/-- The tag of the wire record of `op`, the name of its constructor, read from the constructor
without building the record (`Op.encode_tag`). -/
def Op.tag {ins outs : List Port} (op : Op ins outs) : String := (ctor_name% Op) ins outs op

end TorchLean
