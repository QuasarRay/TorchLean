/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Einops.Elab.Transform
public import TorchLean.Tensor.Einops.Elab.Einsum
public import TorchLean.Tensor.Einops.Elab.Pack
public import TorchLean.Tensor.Einops.Elab.Transform
public import TorchLean.Tensor.Tactic.Einops.Report
public import TorchLean.NN.IR.Einops
public import TorchLean.NN.IR.Lowering
public import TorchLeanTest.Harness

/-!
# Einops on the operator table

Each line of `run` is one einops pattern at one input shape, run three ways on the same inputs and
compared bit for bit: the elaborated term, which is the program on the operator table
(`TorchLean.Einops.OpTable`) of the plan checked at elaboration, the same program at the plan that
the checker returns at run time for the same pattern and shapes, and a model that calls
`nn.einops` with that plan, lowered to the verifier IR (`IR.lowerForward`) and evaluated. The
macros `rearrange%`, `expand%`, `reduce%`, `einsum%` and `pack%` write the three routes of a line
from its pattern and shapes. The inputs hold signed zeros, a NaN and infinities. Compiled code runs
the einsum program as one flat loop (`OpTable.Einsum.einsumFast`), so an einsum line also compares
the elaborated term with `Semantics.denoteEinsum` read through coordinates, and the program in the
pairwise order with the contraction of its products in that order (`einsum_eq_contraction`).

The lines are every einops pattern of `TorchLeanTest.Tensor.Operations`, then the reductions of the
guide, the einsums of the guide, the tensor example and `TorchLean.Tensor.Rep.Matrix` with batched,
three-operand, outer, elementwise and broadcast ones, and pack and unpack.

The examples at the end prove identities of the programs with the `einops` tactic, at a concrete,
a regrouped and a higher-universe scalar, and run the `einops?` report on every family.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.EinopsOps

open TorchLean
open TorchLean.Tensor
open TorchLean.Einops
open scoped TorchLean.Einops
open TorchLeanTest.Harness (expect)

/-! ## Plans checked at run time -/

/-- The checked transformation of `pattern` at the input shape `s` with the axis lengths
`lengths`. -/
def transformPlan? (kind : TransformKind) (pattern : String) (s : Shape)
    (lengths : SupplementaryLengths := []) : Option (Transform kind) :=
  match TransformPattern.parse pattern with
  | .error _ => none
  | .ok p => (TransformPattern.check kind p s lengths).toOption

/-- The checked einsum of `pattern` at the operand shapes `shapes`. -/
def einsumPlan? (pattern : String) (shapes : List Shape) : Option Einops.Einsum :=
  match EinsumPattern.parse pattern with
  | .error _ => none
  | .ok p => (EinsumPattern.check p shapes).toOption

/-- The checked pack plan of `pattern` at the component shapes `shapes`. -/
def packPlan? (pattern : String) (shapes : List Shape) : Option Einops.Pack :=
  match PackPattern.parse pattern with
  | .error _ => none
  | .ok p => (PackPattern.check p shapes).toOption

/-! ## Inputs and routes -/

/-- Input number `salt` of shape `s`: signed zeros, a NaN, infinities and finite values. -/
def input (s : Shape) (salt : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun k =>
    match (k.val + 5 * salt) % 9 with
    | 0 => -0.0
    | 1 => 0.0
    | 2 => 0.0 / 0.0
    | 3 => 1.0 / 0.0
    | 4 => -1.0 / 0.0
    | j => Float.ofNat (j * (salt + 2)) / 7.0 - 1.5

/-- The bit patterns of the entries. -/
def bits {s : Shape} (x : Tensor Float s) : Array UInt64 :=
  x.toArray.map Float.toBits

/-- The bit patterns of a one-input model's graph of registered operators evaluated on `x`. -/
def irBits {s t : Shape} (model : Program Float [s] t) (x : Tensor Float s) :
    Option (Array UInt64) :=
  match IR.lowerForward (paramShapes := []) (inShape := s) model .nil with
  | .error _ => none
  | .ok g =>
      match g.graph.eval g.payload [⟨.value s, x⟩] with
      | .ok [⟨⟨.value, t'⟩, y⟩] =>
          if t' == t then some ((Tensor.toArray y).map Float.toBits) else none
      | _ => none

/-- Expect the run-time plan's and the IR results of `label` to be the elaborated bits `want`. -/
def expectRoutes (label : String) (want : Array UInt64) (lowered : Array UInt64)
    (ir : Option (Array UInt64)) : IO Unit := do
  expect s!"{label}: the run-time plan differs from the elaborated term" (lowered == want)
  expect s!"{label}: the IR graph differs from the elaborated term" (ir == some want)

/-- The routes of a transformation `pattern` at an input of shape `s`. -/
def transformCase (kind : TransformKind) (pattern : String) (s : Shape)
    (lengths : SupplementaryLengths) (want : Array UInt64)
    (run : (checked : Transform kind) → checked.InputTensor Float →
      checked.OutputTensor Float)
    (model : (checked : Transform kind) →
      Program Float [checked.plan.normalized.inputShape] checked.plan.outputShape) : IO Unit := do
  let some checked := transformPlan? kind pattern s lengths
    | expect s!"{pattern}: the plan checks" false
  if h : s = checked.plan.normalized.inputShape then
    let x := Tensor.castShape (input s 0) h
    expectRoutes pattern want (bits (run checked x)) (irBits (model checked) x)
  else expect s!"{pattern}: the input shape" false

/-- The routes of a reduction `pattern` by `op` at an input of shape `s`, on nonempty fibers. -/
def reduceCase (op : ReduceOp) [ReduceOp.Scalar op Float] (pattern : String) (s : Shape)
    (want : Array UInt64) : IO Unit :=
  transformCase .reduce pattern s [] want
    (fun checked x =>
      if h : 0 < checked.reductionFiberSize then OpTable.reduce op checked x (fun _ => h)
      else Tensor.full _ 0)
    fun checked {_} _ _ x =>
      if h : 0 < checked.reductionFiberSize then nn.einops.reduce op checked (fun _ => h) x
      else Ops.const (Tensor.full _ 0)

/-- The routes of a mean `pattern` at an input of shape `s`. -/
def meanCase (pattern : String) (s : Shape) (want : Array UInt64) : IO Unit :=
  transformCase .reduce pattern s [] want (fun checked x => OpTable.mean checked x)
    fun checked {_} _ _ x => nn.einops.mean checked x

/-- Entry `i` of a tuple over `l`. -/
def tget {β : Shape → Type} : (l : List Shape) → List.TProd β l → (i : Fin l.length) → β (l.get i)
  | [], _, i => i.elim0
  | _ :: _, (x, _), ⟨0, _⟩ => x
  | _ :: l, (_, xs), ⟨i + 1, h⟩ => tget l xs ⟨i, Nat.lt_of_succ_lt_succ h⟩

/-- The inputs of salts `salt, salt + 1, …` at the shapes `l`, as constants of a model. -/
def constants {m : Type → Type} [Monad m] [Ops (m := m) (α := Float)] :
    (l : List Shape) → (salt : Nat) → m (List.TProd (Ops.Ref (m := m) (α := Float)) l)
  | [], _ => pure ()
  | s :: l, salt => do
      let x ← Ops.const (m := m) (α := Float) (input s salt)
      pure (x, ← constants l (salt + 1))

/-- The operands `xs` of a plan whose operand shapes are `l`. -/
def family {β : Shape → Type} {L l : List Shape} (h : L = l) (xs : List.TProd β l) :
    (k : Fin L.length) → β (L.get k) :=
  h ▸ tget l xs

/-- The inputs of salts `salt, salt + 1, …` at the shapes `l`. -/
def inputs : (l : List Shape) → Nat → List.TProd (Tensor Float ·) l
  | [], _ => ()
  | s :: l, salt => (input s salt, inputs l (salt + 1))

/-- The routes of an einsum `pattern` at operands of shapes `shapes`, operand `k` of salt `k`; the
model takes the first operand as its input and the others as constants. -/
def einsumCase (pattern : String) (shapes : List Shape) (want : Array UInt64) : IO Unit := do
  let some checked := einsumPlan? pattern shapes | expect s!"{pattern}: the plan checks" false
  match shapes with
  | [] => expect s!"{pattern}: no operand" false
  | s :: rest =>
      if hs : checked.inputShapes = s :: rest then
        let model : Program Float [s] checked.outputShape := fun {m} _ _ x =>
          show m (Ops.Ref (m := m) (α := Float) _) from do
            let ys ← constants (m := m) rest 1
            nn.einops.einsum (m := m) checked (family hs (x, ys))
        let xs := family hs (inputs _ 0)
        expectRoutes pattern want (bits (OpTable.Einsum.einsum checked xs))
          (irBits model (input s 0))
        expect s!"{pattern}: the denotation differs from the elaborated term"
          (bits (Semantics.denoteEinsum checked xs) == want)
        expect s!"{pattern}: the pairwise order differs from its contraction"
          (bits (OpTable.Einsum.einsum checked xs .pairwise) ==
            bits (Tensor.ofCoordFn (s := checked.outputShape) fun oc =>
              Lowering.einsum.contraction .pairwise
                (checked.contractedAxes.map checked.axisLength) fun r =>
                  Semantics.einsumProduct checked xs (checked.globalCoord oc
                    (AxisTuple.coordEquiv checked.axisLength checked.contractedAxes r))))
      else expect s!"{pattern}: the operand shapes" false

/-- The routes of a pack `pattern` of components of shapes `shapes`, and of its unpack: the model
of the pack takes the first component as its input, that of each unpack the packed tensor. -/
def packCase (pattern : String) (shapes : List Shape) (want : Array UInt64)
    (wantParts : List (Array UInt64)) : IO Unit := do
  let some checked := packPlan? pattern shapes | expect s!"{pattern}: the plan checks" false
  match shapes with
  | [] => expect s!"{pattern}: no component" false
  | s :: rest =>
      if hs : checked.inputShapes = s :: rest then
        let model : Program Float [s] checked.packedShape := fun {m} _ _ x =>
          show m (Ops.Ref (m := m) (α := Float) _) from do
            let ys ← constants (m := m) rest 1
            nn.einops.pack (m := m) checked (family hs (x, ys))
        let packed := OpTable.pack checked (family hs (inputs _ 0))
        expectRoutes s!"pack {pattern}" want (bits packed) (irBits model (input s 0))
        for k in List.finRange checked.inputShapes.length do
          let part : Program Float [checked.packedShape] (checked.inputShapes.get k) :=
            fun {m} _ _ x => nn.einops.unpack (m := m) checked k x
          expectRoutes s!"unpack {pattern}, component {k}" (wantParts.getD k.val #[])
            (bits (OpTable.unpack checked packed k)) (irBits part packed)
      else expect s!"{pattern}: the component shapes" false

/-! ## The three routes of a line -/

/-- `rearrange% "pattern" [shape]`: the routes of a rearrange. -/
macro "rearrange% " p:str s:term:max : term =>
  `(transformCase .rearrange $p $s [] (bits (rearrange (input $s 0) $p)) OpTable.rearrange
      fun checked {_} _ _ x => nn.einops.rearrange checked x)

/-- `expand% "pattern" [shape] with name := length, …`: the routes of an expand. -/
macro "expand% " p:str s:term:max " with " ls:einopsAxisLength,* : term => do
  let pairs ← ls.getElems.mapM fun
    | `(einopsAxisLength| $n:ident := $v) => `(($(Lean.quote n.getId.toString), $v))
    | _ => Lean.Macro.throwUnsupported
  `(transformCase .expand $p $s [$pairs,*] (bits (expand (input $s 0) $p with $ls,*))
      OpTable.expand fun checked {_} _ _ x => nn.einops.expand checked x)

/-- `reduce% "pattern" [shape] by reduction`: the routes of a reduction by `sum`, `prod`, `max`,
`min` or `mean`. -/
macro "reduce% " p:str s:term:max " by " r:ident : term =>
  if r.getId == `mean then
    `(meanCase $p $s (bits (reduce (input $s 0) $p by $r:ident)))
  else
    `(reduceCase $(Lean.mkIdent (`TorchLean.Tensor.ReduceOp ++ r.getId)) $p $s
      (bits (reduce (input $s 0) $p by $r:ident)))

/-- `einsum% "pattern" [shape], …`: the routes of an einsum, operand `k` of salt `k`. -/
macro "einsum% " p:str ss:term:max,+ : term => do
  let xs ← ss.getElems.mapIdxM fun k s => `((input $s $(Lean.quote k)))
  `(einsumCase $p [$ss,*] (bits (einsum $xs,* $p)))

/-- `pack% "pattern" [shape], …`: the routes of a pack and of its unpack. -/
macro "pack% " p:str ss:term:max,+ : term => do
  let xs ← ss.getElems.mapIdxM fun k s => `((input $s $(Lean.quote k)))
  let parts ← (List.range ss.getElems.size).toArray.mapM fun k =>
    `(bits ((unpack (pack $xs,* $p) $p) ⟨$(Lean.quote k), by decide⟩))
  `(packCase $p [$ss,*] (bits (pack $xs,* $p).tensor) [$parts,*])

/-! ## The lines -/

/-- Every einops pattern of `TorchLeanTest.Tensor.Operations`. -/
def operations : IO Unit := do
  rearrange% "row column -> column row" [2, 3]
  rearrange% "row column -> column row" [0, 3]
  rearrange% "column row -> row column" [3, 2]
  expand% "column -> row column" [2] with row := 3
  expand% "column -> batch row column" [2] with batch := 2, row := 3
  expand% "column -> (batch row) column" [2] with batch := 2, row := 3

/-- The reductions of the guide, and one that permutes its kept axes. -/
def reductions : IO Unit := do
  reduce% "row column -> row" [2, 3] by sum
  reduce% "row column -> row" [2, 3] by prod
  reduce% "row column -> row" [2, 3] by max
  reduce% "row column -> row" [2, 3] by min
  reduce% "row column -> row" [2, 3] by mean
  reduce% "a b c -> c a" [2, 3, 4] by sum

/-- The einsums of the guide, the tensor example and `Tensor.Rep.Matrix`. -/
def guideEinsums : IO Unit := do
  einsum% "row contracted, contracted column -> row column" [2, 3], [3, 4]
  einsum% "output input, input -> output" [4, 3], [3]
  einsum% "diagonal diagonal ->" [3, 3]
  einsum% "row column -> row" [2, 3]
  einsum% "row column -> column" [2, 3]
  einsum% "row col -> col row" [2, 3]

/-- Batched, three-operand, outer, elementwise, broadcast and diagonal einsums. -/
def moreEinsums : IO Unit := do
  einsum% "b i j, b j k -> b i k" [2, 2, 3], [2, 3, 2]
  einsum% "i j, j k, k l -> i l" [2, 3], [3, 2], [2, 2]
  einsum% "i, j -> i j" [2], [3]
  einsum% "i j, i j -> i j" [2, 3], [2, 3]
  einsum% "a b, b -> a" [2, 1], [3]
  einsum% "i i j, j -> i" [2, 2, 3], [3]

/-- Pack and unpack. -/
def packs : IO Unit := do
  pack% "*" [2], [2, 3]
  pack% "b *" [2, 3], [2], [2, 2, 2]

/-- Every line. -/
def run : IO Unit := do
  operations
  reductions
  guideEinsums
  moreEinsums
  packs
  IO.println "  einops on the operator table: passed"

/-! ## The `einops` tactic and `einops?` on the programs -/

universe u

example (x : Tensor Float [2, 3]) :
    rearrange (rearrange x "a b -> b a") "b a -> a b" = x := by
  einops?
  einops

example {α : Type} [Storage α] (x : Tensor α [2, 6]) :
    rearrange (rearrange x "a (b c) -> a b c" with b := 2) "a b c -> a (b c)" = x := by
  einops

example {α : Type u} [Storage α] (x : Tensor α [2, 3]) :
    rearrange (rearrange x "a b -> b a") "b a -> a b" = x := by
  einops

example (x : Tensor Float [3]) :
    rearrange (expand x "c -> r c" with r := 2) "r c -> c r" = expand x "c -> c r" with r := 2 := by
  einops

example (x : Tensor Float [2, 3]) (y : Tensor Float [3, 4]) (v : Tensor Float [2]) :
    (reduce x "a b -> a" by sum, reduce x "a b -> a" by max, reduce x "a b -> b" by mean,
      einsum x, y "i j, j k -> i k", (pack v, x "*").tensor) =
    (reduce x "a b -> a" by sum, reduce x "a b -> a" by max, reduce x "a b -> b" by mean,
      einsum x, y "i j, j k -> i k", (pack v, x "*").tensor) := by
  einops?
  rfl

end TorchLeanTest.Tensor.EinopsOps
