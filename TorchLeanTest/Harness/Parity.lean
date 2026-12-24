/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLean.Tensor.Op.Columns.Ulps
public meta import TorchLean.Tensor.Op.Schema
public meta import TorchLean.Verify.Roundoff.Analysis.Routes

/-!
# Operators recorded from their records, on any session

The pieces of the operator sweep (`TorchLeanTest.CUDA.Parity`) that know nothing of a device.

* `forms` lists the attribute forms of every constructor of `TorchLean.Op`: one for each choice of
  `TorchLean.Roundoff.attributeChoices`, the cases `#roundoff_coverage` analyzes, and for each
  element of an element attribute (the scalar, Booleans and integer words of two widths), as the
  record fields it sets (`Form`). `op_forms%` reads them from the declaration of `Op` when this
  module is built, so a new constructor or a new attribute constructor is swept with no edit here.
  A field of an attribute constructor that the choices leave open is taken at each Boolean and at
  the naturals `openNats`, the bound of an index cast or the width of an integer one.
* `Form.apply` sets the fields of a form in a sample record, and `Op.decode` checks the result, so
  a form that does not fit a sample's shapes names no operator.
* `Fixture` gives every port of an operator its tensor: the edge values (`edges`: signed zeros,
  subnormals of binary64 and binary32, a value that overflows binary32, the infinities and a NaN) or
  ordinary ones (`ordinary`, with repeated values, so that ties occur), rotated at each port, so
  that two operands meet different values; frozen ports read positive constants, index ports
  indices that repeat and reach both ends of their bounds, Boolean ports both values and integer
  ports the extreme words of their width.
  A regression gives some ports their entries, such as the small integers `mixed`, whose sums
  are exact in any order.
* `observe` records an operator on a session from those tensors and reads every output and, for
  each value output, the gradient of every value input at the seed `seeds`.
* `Observed.difference` compares two observations entry by entry within a number of words of the
  format (`Tolerance`): a NaN equals any NaN, as IEEE 754 leaves its sign and payload to the
  implementation, an infinity only the same infinity, and two finite numbers agree when at most
  that many numbers of the format lie between them, `0` meaning the same bits, or, for a scaled
  tolerance, when they are within that many units of the format at the largest finite magnitude
  of the reference.

The recorders are compiled once over the scalar (`@[noinline, nospecialize]`), as
`TorchLeanTest.CUDA.Generated`'s are: a copy specialized at a concrete scalar would carry the rules
of every operator.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Parity

open TorchLean

/-! ## Attribute forms -/

/-- One attribute form of a constructor of `Op`: the constructor's name (the tag of its records),
the labels of the choice (`TorchLean.Roundoff.AttributeChoice.words`) and the record fields it sets,
by position. -/
structure Form where
  /-- The constructor's name. -/
  tag : String
  /-- The labels of the attribute values, in binder order. -/
  labels : List String
  /-- The record fields the form sets, by their position in the record. -/
  fields : List (Nat × Op.Wire.Field)
  deriving Repr, Inhabited

/-- The naturals at which a natural field of an attribute constructor is taken when the choices
leave it open: the bound of an index cast and the width of an integer cast. -/
meta def openNats : List Nat := [8, 64]

end TorchLeanTest.Harness.Parity

namespace TorchLeanTest.Harness.Parity

open Lean Meta Elab Term TorchLean

/-- The position of the first field of the binder at `position` in the records of `layout`. -/
meta def fieldIndex (layout : Op.Layout) (position : Nat) : Option Nat := Id.run do
  let mut index := 0
  for i in layout.record do
    if i == position then return some index
    index := index + layout.binders[i]!.width
  return none

/-- The closed values a way of `constructorPaths` builds at the binder type `domain`, with the
labels of their open fields: every Boolean and every natural of `openNats` at each such field. A
field of another type leaves the way out. -/
meta def closedValues (domain : Expr) (path : List Name) :
    TermElabM (List (Expr × List String)) :=
  TorchLean.Roundoff.withConstructor domain path fun value fields => do
    let lambda ← mkLambdaFVars fields value
    let mut ways : List (Array Expr × List String) := [(#[], [])]
    for field in fields do
      let decl ← field.fvarId!.getDecl
      let name := decl.userName.eraseMacroScopes.toString
      let type ← whnfR decl.type
      let options : List (Expr × String) ←
        if type.isConstOf ``Bool then
          pure [(mkConst ``Bool.false, s!"{name}=false"), (mkConst ``Bool.true, s!"{name}=true")]
        else if type.isConstOf ``Nat then
          pure (openNats.map fun n => (mkNatLit n, s!"{name}={n}"))
        else pure []
      ways := ways.flatMap fun (values, labels) =>
        options.map fun (value, label) => (values.push value, labels ++ [label])
    ways.mapM fun (values, labels) => do
      let closed ← instantiateMVars (lambda.beta values)
      pure (closed, labels)

/-- The elements an element attribute (`Op.Element`, `Op.NumericElement`) is taken at, with their
labels: the scalar, 32-bit signed and 8-bit unsigned words, and for `Op.Element` Booleans. The
roundoff analysis takes such an attribute at the scalar alone (`defaultAttribute?`). -/
meta def elementValues (domain : Expr) : MetaM (List (Expr × String)) := do
  let numeric : List (Expr × String) :=
    [(Lean.mkConst ``Op.NumericElement.scalar, "scalar"),
      (mkApp2 (Lean.mkConst ``Op.NumericElement.integer) (Lean.mkConst ``Bool.true) (mkNatLit 32),
        "int32"),
      (mkApp2 (Lean.mkConst ``Op.NumericElement.integer) (Lean.mkConst ``Bool.false) (mkNatLit 8),
        "uint8")]
  match (← whnfR domain).constName? with
  | some ``Op.NumericElement => pure numeric
  | some ``Op.Element =>
      pure (numeric.map (fun (e, l) => (mkApp (Lean.mkConst ``Op.Element.numeric) e, l)) ++
        [(Lean.mkConst ``Op.Element.bool, "bool")])
  | _ => pure []

/-- The forms of the constructor `ctor`, one for each choice of `attributeChoices`, each closed
value of its attribute constructors (`closedValues`) and each element of its element attribute
(`elementValues`). A choice of a list length (`Op.special`'s orders, `Op.cat`'s sizes) sets no
field: a sample record fixes the length. -/
meta def formsOf (ctor : Name) : TermElabM (List Expr) := do
  let layout ← Op.Layout.ofCtor ctor
  let constant ← mkConstWithFreshMVarLevels ctor
  let tag := ctor.lastComponentAsString
  let choices ← TorchLean.Roundoff.attributeChoices constant
  forallTelescope (← inferType constant) fun binders _ => do
    let mut elements : List (List Expr × List String) := [([], [])]
    for h : position in [:binders.size] do
      let domain ← inferType binders[position]
      let values ← elementValues domain
      if values.isEmpty then continue
      let some index := fieldIndex layout position |
        throwError "op_forms%: {ctor} writes no field for the binder {position}"
      let mut options : List (Expr × String) := []
      for (value, label) in values do
        let field ← Op.Layout.write domain value
        options := options ++ [(← mkAppM ``Prod.mk #[mkNatLit index, field], s!"element={label}")]
      elements := elements.flatMap fun (entries, names) =>
        options.map fun (entry, label) => (entries ++ [entry], names ++ [label])
    let mut forms : List Expr := []
    for choice in choices do
      let mut ways : List (List Expr × List String) := elements
      for (position, taken) in choice do
        match taken with
        | .constructor path labels =>
          let domain ← inferType binders[position]!
          let some index := fieldIndex layout position |
            throwError "op_forms%: {ctor} writes no field for the binder {position}"
          let values ← closedValues domain path
          let mut options : List (Expr × List String) := []
          for (value, extra) in values do
            let field ← Op.Layout.write domain value
            let entry ← mkAppM ``Prod.mk #[mkNatLit index, field]
            options := options ++ [(entry, labels ++ extra)]
          ways := ways.flatMap fun (entries, names) =>
            options.map fun (entry, more) => (entries ++ [entry], names ++ more)
        | other =>
          ways := ways.map fun (entries, names) => (entries, names ++ other.words)
      for (entries, names) in ways do
        let fieldType ← mkAppM ``Prod #[mkConst ``Nat, mkConst ``Op.Wire.Field]
        let fields ← mkListLit fieldType entries
        let labels ← mkListLit (mkConst ``String) (names.map mkStrLit)
        forms := forms ++ [← mkAppM ``Form.mk #[mkStrLit tag, labels, fields]]
    pure forms

/-- `op_forms%` is the list of the attribute forms (`Form`) of every constructor of `Op`, in
declaration order, read from the declaration when the term is elaborated (`formsOf`). -/
elab "op_forms%" : term => do
  let ind ← getConstInfoInduct ``TorchLean.Op
  let mut forms : List Expr := []
  for ctor in ind.ctors do
    forms := forms ++ (← formsOf ctor)
  mkListLit (mkConst ``Form) forms

end TorchLeanTest.Harness.Parity

namespace TorchLeanTest.Harness.Parity

open TorchLean

/-- The attribute forms of every constructor of `Op` (`op_forms%`). -/
def forms : List Form := op_forms%

/-- The record `sample` with the fields of `form` set, or `none` when a field lies beyond the end of
the record by more than one place. A field just past the end is appended, as an optional attribute
that the sample leaves at its default. -/
def Form.apply (form : Form) (sample : Op.Wire) : Option Op.Wire :=
  form.fields.foldlM (init := sample) fun record (index, field) =>
    if index < record.fields.length then
      some { record with fields := record.fields.set index field }
    else if index == record.fields.length then
      some { record with fields := record.fields ++ [field] }
    else none

/-- The record's tag and attribute labels, as a case's name. -/
def Form.label (form : Form) : String :=
  if form.labels.isEmpty then form.tag else s!"{form.tag} {" ".intercalate form.labels}"

/-! ## Inputs -/

/-- Signed zeros, a binary64 subnormal, a binary32 subnormal, ordinary values, a value below
binary32's subnormals that rounds to zero there, one that overflows binary32, the infinities and a
NaN. -/
def edges : Array Float :=
  #[0, -0, 5e-324, -1e-40, 1.5, -0.75, 3, -2, 1e-46, -1e300, 1 / 0, -1 / 0, 0 / 0]

/-- Finite values of both signs and moderate size, some of them repeated, so that ties occur. They
are multiples of `1 / 4`, so their sums are exact in every order. -/
def ordinary : Array Float := #[0.5, -1.25, 2, 0.75, -0.5, 1.5, 0.5, -2, 1, 0.25, -0.75, 1.25]

/-- Finite values of both signs that no binary format holds exactly, so that their sums and products
round, and a sum in another order usually has other bits. -/
def inexact : Array Float :=
  #[0.1, -1.3, 3.7, 0.7, -0.45, 1.9, 0.3, -2.1, 1.1, 0.23, -0.77, 1.7, 0.9]

/-- The entries of the frozen inputs, an epsilon, a slope, a probability or a bound: positive and
below one first, then above it. -/
def constants : Array Float := #[0.5, 1.5, 0.25, 2, 0.75, 3]

/-- The entries of the cotangents: finite, with a binary32 subnormal. -/
def seeds : Array Float := #[1, -2, 0.5, 3, -1.5, 1e-40, 2, -0.25, 7, -3, 1, -1, 0.75]

/-- A small integer of an index list, depending on every coordinate and on `salt`: an entry of the
inputs whose sums are exact in any order. -/
def mix (salt : Nat) (i : List Nat) : Float :=
  Float.ofNat ((i.foldl (fun acc j => acc * 5 + j) salt) % 7) - 3

/-- `mix salt` at every entry of the shape `s`, in row-major order. -/
def mixed (salt : Nat) (s : Shape) : Array Float :=
  Tensor.toArray (Tensor.ofCoordFn (s := s) fun i => mix salt (Shape.Coord.toList s i))

/-- The integers whose words an integer port reads, at each width: zero, one, minus one and small
values, and the extreme words of the width, which `BitVec.ofInt` gives. -/
def integers (width : Nat) : Array Int :=
  #[0, 1, -1, 2 ^ (width - 1) - 1, -(2 ^ (width - 1)), 5, -7, 3]

/-- The entries given for one input port of a case: numbers for a value, frozen or detached port,
and integers for an index port (the components of each tuple in turn), a Boolean port (`0` is
`false`) or an integer port (each word's value, which `BitVec.ofInt` takes modulo `2 ^ width`). -/
inductive Given where
  /-- The numbers of a scalar port, as binary64. -/
  | numbers (values : Array Float)
  /-- The integers of an index, Boolean or integer port. -/
  | integers (values : Array Int)
  deriving Inhabited, Repr

/-- The inputs of one run of a case. Without entries given, the value and detached ports read
`values` and the frozen ports `frozen` from the entry `offset` on, the port at position `k` turned
by `5 k` more, so that two operands meet different values, and the other ports their defaults
(`argument`). A port with an
entry given takes it instead, and a port listed second in `aliases` takes the leaf of the
earlier value port listed first, one node at both positions. The cotangent of each value output
is `seed`, or `seeds` from its start. -/
structure Fixture where
  /-- The name of the inputs in messages. -/
  name : String
  /-- The values of the value and detached ports. -/
  values : Array Float := ordinary
  /-- The values of the frozen ports. -/
  frozen : Array Float := constants
  /-- The entry the first port starts at. -/
  offset : Nat := 0
  /-- The entries given for some ports, by position. -/
  entries : List (Nat × Given) := []
  /-- Pairs of an earlier and a later value port that are one node. -/
  aliases : List (Nat × Nat) := []
  /-- The cotangent of each value output, entry after entry. -/
  seed : Option (Array Float) := none
  deriving Inhabited

/-- The entry `i` of the port at position `k` of a list of `values`. -/
def rotated (values : Array Float) (start k i : Nat) : Float :=
  values[(start + 5 * k + i) % values.size]!

/-- The tuple of indices below `bounds` whose component `j` is `component j` modulo its bound. -/
def tupleBelow : (bounds : List Nat) → (∀ b ∈ bounds, 0 < b) → (Nat → Nat) →
    Port.IndexTuple bounds
  | [], _, _ => fun k => k.elim0
  | [n], h, component => ⟨component 0 % n, Nat.mod_lt _ (h n (by simp))⟩
  | n :: m :: rest, h, component => fun k =>
      ⟨component k % (n :: m :: rest).get k, Nat.mod_lt _ (h _ (List.get_mem _ _))⟩

/-- The components of a tensor of index tuples, entry after entry. -/
def tupleComponents {bounds : List Nat} {s : Shape} (x : Tensor (Port.IndexTuple bounds) s) :
    Array Nat :=
  x.toArray.foldl (fun out tuple => out ++ (Port.IndexTuple.components bounds tuple).toArray) #[]

/-! ## Observations -/

/-- The entries of one output of a recorded operator, or the gradient of one input: the numbers of
a scalar output as binary64 words, and the components of an index, Boolean or integer output as
naturals. -/
inductive Entries where
  /-- Entries of the scalar, as binary64. -/
  | numbers (values : Array Float)
  /-- Index components, Booleans (`1` and `0`) or the naturals of integer words. -/
  | data (values : Array Nat)
  deriving Inhabited, Repr

/-- What a session gives for one recorded case: the outputs of the operator, then for each value
output the gradients of the value inputs at the seed, or the error of a recording or backward pass
that failed. -/
inductive Observed where
  /-- The outputs and, per value output, the gradients of the value inputs. -/
  | ran (outputs : Array Entries) (gradients : Array (Array Entries))
  /-- The recording failed with this message. -/
  | failed (message : String)
  deriving Inhabited

/-- The entries of an observation, for a message. -/
def Observed.show : Observed → String
  | .ran outputs gradients => s!"outputs {repr outputs}, gradients {repr gradients}"
  | .failed message => s!"failed: {message}"

/-- How closely two observations of a number must agree: within `words` numbers of the format,
`0` for the same bits, and, when `scaled`, also within `words` units in the last place of the
largest magnitude among the reference's entries of that output or gradient. A NaN agrees with any
NaN, an infinity only with the same infinity, and, when `zeros`, a zero with a zero of either sign,
as a comparison by value has it. The scaled form is the one of a sum whose terms a backend adds in
an order of its own: the rounding of such a sum is bounded by its terms, not by its value, so an
entry far smaller than the others may lose all its words. -/
structure Tolerance where
  /-- The words allowed between two finite results. -/
  words : Nat
  /-- Whether the words are also counted at the largest magnitude of the reference's entries. -/
  scaled : Bool := false
  /-- Whether the two zeros agree. -/
  zeros : Bool := false
  deriving DecidableEq, Repr, Inhabited

/-- The position of a binary64 number in the order of the format: the integers from
`-(2 ^ 63 - 1)` to `2 ^ 63 - 1` in the order of the numbers, `+0` one above `-0`. -/
def ordinal64 (x : Float) : Int :=
  let bits := x.toBits.toNat
  if bits < 2 ^ 63 then (bits : Int) + 1 else -((bits - 2 ^ 63 : Nat) : Int)

/-- The position of a binary32 number in the order of the format, as `ordinal64`'s. -/
def ordinal32 (x : Float32) : Int :=
  let bits := x.toBits.toNat
  if bits < 2 ^ 31 then (bits : Int) + 1 else -((bits - 2 ^ 31 : Nat) : Int)

/-- The numbers of the format between `a` and `b`, binary32 when `single`. -/
def wordsApart (single : Bool) (a b : Float) : Nat :=
  if single then (ordinal32 a.toFloat32 - ordinal32 b.toFloat32).natAbs
  else (ordinal64 a - ordinal64 b).natAbs

/-- The unit in the last place of the precision at `1`: `2 ^ -23` for binary32 (`single`), `2 ^ -52`
for binary64. -/
def unitAt (single : Bool) : Float :=
  if single then 1.1920928955078125e-7 else 2.220446049250313e-16

/-- Whether `a` and `b` agree within `tolerance` in the format, binary32 when `single`, the
reference's entries having the largest finite magnitude `scale`. -/
def Tolerance.admits (tolerance : Tolerance) (single : Bool) (a b : Float) (scale : Float := 0) :
    Bool :=
  if a.isNaN || b.isNaN then a.isNaN && b.isNaN
  else if a.isInf || b.isInf then a == b
  else tolerance.zeros && a == 0 && b == 0 || wordsApart single a b ≤ tolerance.words ||
    tolerance.scaled && Float.abs (a - b) ≤ Float.ofNat tolerance.words * unitAt single * scale

/-- The largest finite magnitude among `xs`, `0` for none. -/
def largestFinite (xs : Array Float) : Float :=
  xs.foldl (fun m x => if x.isFinite then max m (Float.abs x) else m) 0

/-- The first entry at which two lists of entries differ beyond `tolerance`, with both values; the
first list is the reference, whose largest finite magnitude scales a scaled tolerance. -/
def Entries.difference (tolerance : Tolerance) (single : Bool) :
    Entries → Entries → Option String
  | .numbers xs, .numbers ys =>
      if xs.size != ys.size then some s!"{xs.size} entries against {ys.size}"
      else
        let scale := largestFinite xs
        ((xs.zip ys).zipIdx.find? fun ((x, y), _) => !tolerance.admits single x y scale).map
          fun ((x, y), i) => s!"entry {i}: {x} against {y}, {wordsApart single x y} words apart"
  | .data xs, .data ys =>
      if xs == ys then none else some s!"{repr xs} against {repr ys}"
  | _, _ => some "numbers against data"

/-- How two observations of one case differ beyond `tolerance` in an output or beyond `gradients` in
a gradient, `none` when they agree: both recordings failed, or both ran and every output and
gradient agrees. The gradients are not compared where `gradients` is `none`. -/
def Observed.difference (tolerance : Tolerance) (gradients : Option Tolerance) (single : Bool) :
    Observed → Observed → Option String
  | .failed _, .failed _ => none
  | .failed e, .ran .. => some s!"the first recording failed ({e}), the second ran"
  | .ran .., .failed e => some s!"the first recording ran, the second failed ({e})"
  | .ran xs gs, .ran ys hs => Id.run do
      if xs.size != ys.size || gs.size != hs.size then return some "different output counts"
      for ((x, y), k) in (xs.zip ys).zipIdx do
        if let some d := x.difference tolerance single y then return some s!"output {k}: {d}"
      let some gradients := gradients | return none
      for ((g, h), k) in (gs.zip hs).zipIdx do
        if g.size != h.size then return some s!"gradient of output {k}: different input counts"
        for ((a, b), j) in (g.zip h).zipIdx do
          if let some d := a.difference gradients single b then
            return some s!"gradient of input {j} from output {k}: {d}"
      return none

/-- The largest distance in words between the finite numbers of two lists of entries, `0` for
data. -/
def Entries.farthest (single : Bool) : Entries → Entries → Nat
  | .numbers xs, .numbers ys =>
      (xs.zip ys).foldl (fun m (x, y) =>
        if x.isFinite && y.isFinite then max m (wordsApart single x y) else m) 0
  | _, _ => 0

/-- The largest distances in words of the outputs and of the gradients of two observations that
ran, `(0, 0)` otherwise. -/
def Observed.farthest (single : Bool) : Observed → Observed → Nat × Nat
  | .ran xs gs, .ran ys hs =>
      ((xs.zip ys).foldl (fun m (x, y) => max m (x.farthest single y)) 0,
        (gs.zip hs).foldl (fun m (g, h) =>
          (g.zip h).foldl (fun m (a, b) => max m (a.farthest single b)) m) 0)
  | _, _ => (0, 0)

-- The forms of `clamp` are its three bound sets, two bound kinds and three tie rules.
#guard (forms.filter (·.tag == "clamp")).length == 18
-- A form whose field lies two places past the end of a record names no record.
#guard (Form.apply { tag := "relu", labels := [], fields := [(2, .nat 0)] }
  ⟨21, "relu", [.shape [2]]⟩).isNone
-- `+0` lies one word above `-0`, and the largest binary32 number one below the infinity.
#guard wordsApart false 0 (-0) == 1 && wordsApart true 3.4028234663852886e38 (1 / 0) == 1
#guard (Tolerance.admits { words := 0 } false (0 / 0) (-(0 / 0))) &&
  !(Tolerance.admits { words := 5 } false 1 (1 / 0)) &&
  !(Tolerance.admits { words := 0 } false 0 (-0)) &&
  Tolerance.admits { words := 0, zeros := true } false 0 (-0)

/-! ## Recording -/

section Recording

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]

/-- The tensor of the port at position `k` from `values`. -/
def tensorAt (ofFloat : Float → α) (values : Array Float) (start k : Nat) {s : Shape} :
    Tensor α s :=
  Tensor.ofFlatFn fun i => ofFloat (rotated values start k i.val)

/-- The tensor of the given numbers at `s`, which must be as many as its entries. -/
def givenTensor {β : Type} [Storage β] (label : String) (s : Shape) (values : Array β)
    [Inhabited β] : IO (Tensor β s) := do
  unless values.size == Shape.size s do
    throw <| IO.userError s!"{label}: {values.size} entries given for the shape {s}"
  pure (Tensor.ofFlatFn fun i => values[i.val]!)

/-- The tensor of index tuples below `bounds` at `s` whose components are `component i j`, the
component `j` of the tuple at the flat position `i`, or an error when one is outside its bound. -/
def indexTensor (bounds : List Nat) (s : Shape) (component : Nat → Nat → Int) :
    IO (Tensor (Port.IndexTuple bounds) s) := do
  if h : ∀ b ∈ bounds, 0 < b then
    for i in [:Shape.size s] do
      for (bound, j) in bounds.zipIdx do
        unless 0 ≤ component i j && component i j < bound do
          throw <| IO.userError s!"index component {component i j} is outside [0, {bound})"
    pure (Tensor.ofFlatFn fun i => tupleBelow bounds h fun j => (component i.val j).toNat)
  else if hs : Shape.size s = 0 then
    pure (Tensor.ofFlatFn fun i => Fin.elim0 (Fin.cast hs i))
  else throw <| IO.userError s!"an index port with the bounds {bounds} has no entries"

/-- The argument of the port `p` at position `k` on `session`, and the leaf of a value port. A
value port records a leaf that requires a gradient and a detached port one that does not, from the
fixture's values; a frozen port takes its frozen values; an index port indices that repeat and reach
both ends of their bounds, a Boolean port both values and an integer port the words of `integers`.
An entry the fixture gives replaces these, and a value port that `aliases` pairs with an earlier
one takes that port's leaf (`earlier`). -/
def argument (ofFloat : Float → α) (session : Session α) (fixture : Fixture)
    (earlier : Array (Option (SomeTensorRef α))) : (p : Port) → Nat →
      IO (Session.Args α [p] × Option (SomeTensorRef α))
  | ⟨.value, s⟩, k => do
      if let some (i, _) := fixture.aliases.find? (·.2 == k) then
        if let some (some ⟨s', x⟩) := earlier[i]? then
          if h : s' = s then return ((h ▸ x, ()), none)
        throw <| IO.userError s!"port {k} is paired with port {i}, which is no value of its shape"
      let value ← match fixture.entries.lookup k with
        | some (.numbers xs) => givenTensor s!"port {k}" s (xs.map ofFloat)
        | _ => pure (tensorAt ofFloat fixture.values fixture.offset k (s := s))
      let x ← session.input value (requiresGrad := true)
      pure ((x, ()), some ⟨s, x⟩)
  | ⟨.detached, s⟩, k => do
      let value ← match fixture.entries.lookup k with
        | some (.numbers xs) => givenTensor s!"port {k}" s (xs.map ofFloat)
        | _ => pure (tensorAt ofFloat fixture.values fixture.offset k (s := s))
      pure ((← session.input value, ()), none)
  | ⟨.frozen, s⟩, k => do
      let value ← match fixture.entries.lookup k with
        | some (.numbers xs) => givenTensor s!"port {k}" s (xs.map ofFloat)
        | _ => pure (tensorAt ofFloat fixture.frozen fixture.offset k (s := s))
      pure ((.data value, ()), none)
  | ⟨.index bounds, s⟩, k => do
      let component : Nat → Nat → Int := match fixture.entries.lookup k with
        | some (.integers xs) => fun i j => xs[i * bounds.length + j]?.getD (-1)
        | _ => fun i j => ((5 * i + 2 * j + 3 * k) % (bounds.getD j 1) : Nat)
      pure ((.data (← indexTensor bounds s component), ()), none)
  | ⟨.bool, s⟩, k => do
      let value ← match fixture.entries.lookup k with
        | some (.integers xs) => givenTensor s!"port {k}" s (xs.map (· != 0))
        | _ => pure (Tensor.ofFlatFn fun i => (i.val + k) % 3 != 1)
      pure ((.data value, ()), none)
  | ⟨.integer _ width, s⟩, k => do
      let words := match fixture.entries.lookup k with
        | some (.integers xs) => xs
        | _ => Array.ofFn fun (i : Fin (Shape.size s)) => (integers width)[(i.val + 3 * k) % 8]!
      pure ((.data (← givenTensor s!"port {k}" s (words.map (BitVec.ofInt width))), ()), none)

/-- The arguments of the ports `ps` from the position `k` on (`argument`), and the leaves of the
value ports, the ones before them `earlier`. -/
def arguments (ofFloat : Float → α) (session : Session α) (fixture : Fixture) :
    (ps : List Port) → Nat → Array (Option (SomeTensorRef α)) →
      IO (Session.Args α ps × Array (Option (SomeTensorRef α)))
  | [], _, earlier => pure ((), earlier)
  | p :: ps, k, earlier => do
      let ((x, ()), leaf?) ← argument ofFloat session fixture earlier p k
      let (rest, leaves) ← arguments ofFloat session fixture ps (k + 1) (earlier.push leaf?)
      pure ((x, rest), leaves)

/-- The entries of the output `x` of port `p` (`Entries`), and its reference when it is a value. -/
def output (toFloat : α → Float) (session : Session α) :
    (p : Port) → Session.Outs α [p] → IO (Entries × Option (SomeTensorRef α))
  | ⟨.value, s⟩, (x, ()) => do
      pure (.numbers ((← session.getValue x).toArray.map toFloat), some ⟨s, x⟩)
  | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ => pure (.data #[], none)
  | ⟨.index bounds, s⟩, (x, ()) => do
      let t : Tensor (Port.IndexTuple bounds) s ← match x with
        | .data t => pure t
        | .ref r => session.getData ⟨.index bounds, s⟩ r.id r.identity?
      pure (.data (tupleComponents t), none)
  | ⟨.bool, s⟩, (x, ()) => do
      let t : Tensor Bool s ← match x with
        | .data t => pure t
        | .ref r => session.getData ⟨.bool, s⟩ r.id r.identity?
      pure (.data (t.toArray.map fun b => if b then 1 else 0), none)
  | ⟨.integer signed width, s⟩, (x, ()) => do
      let t : Tensor (BitVec width) s ← match x with
        | .data t => pure t
        | .ref r => session.getData ⟨.integer signed width, s⟩ r.id r.identity?
      pure (.data (t.toArray.map (·.toNat)), none)

/-- The entries of the outputs `ps` (`output`), and the references of the value outputs. -/
def outputs (toFloat : α → Float) (session : Session α) :
    (ps : List Port) → Session.Outs α ps → IO (Array Entries × Array (SomeTensorRef α))
  | [], () => pure (#[], #[])
  | p :: ps, (x, rest) => do
      let (entries, leaf?) ← output toFloat session p (x, ())
      let (more, leaves) ← outputs toFloat session ps rest
      pure (#[entries] ++ more, leaf?.toArray ++ leaves)

/-- Record `op` on `session` from `fixture` after resetting its tape and recording one leaf, so
that node ids differ from positions among a node's parents, read its outputs, and for each value
output the gradient of every value input at the fixture's seed, as binary64. A failure of
the recording, a read or a backward pass is the observation `failed`. Compiled once over the scalar,
so that no copy of the operator rules is made at a concrete scalar. -/
@[noinline, nospecialize]
def observe (ofFloat : Float → α) (toFloat : α → Float) (session : Session α) (fixture : Fixture)
    (label : String) {ins outs : List Port} (op : Op ins outs) : IO Observed := do
  session.resetTape
  try
    -- A leaf first, so that no input's node id is its position among the parents of the node.
    discard <| session.input (Tensor.ofFlatFn (s := [1]) fun _ => ofFloat 0)
    let (args, leaves) ← arguments ofFloat session fixture ins 0 #[]
    let leaves := leaves.filterMap id
    let results ← session.apply label op args
    let (entries, values) ← outputs toFloat session outs results
    let mut gradients := #[]
    for ⟨s, out⟩ in values do
      let seed ← match fixture.seed with
        | some xs => givenTensor "the seed" s (xs.map ofFloat)
        | none => pure (tensorAt ofFloat seeds 0 0 (s := s))
      let grads ← session.backwardDenseAll out seed
      let mut row := #[]
      for ⟨_, leaf⟩ in leaves do
        row := row.push (.numbers ((← Session.grad grads leaf).toArray.map toFloat))
      gradients := gradients.push row
    pure (.ran entries gradients)
  catch e =>
    pure (.failed e.toString)
  finally
    session.resetTape

end Recording

end TorchLeanTest.Harness.Parity
