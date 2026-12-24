/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Witness
public import TorchLean.CUDA.Kernel.Matmul.Spec
public meta import TorchLean.Verify.Witness.Check
public meta import TorchLean.CUDA.Kernel.Matmul.Spec

/-!
# Fused products and accumulator formats in witnesses

The kernel's witness of FloatLib's blocked dot product (`FusedDot.Witness.kernel`) is admissible
and computes `BlockedDot.kernelEntry`. Choices with fused products and an accumulate setting read
back from their JSON.

Two products checked by `Witness.checkDocument`, at compile time:

- binary32 `[1, 40] × [40, 1]` with terms `-(1 + 2u) · 1` at even positions and `(1 + u) · (1 + u)`
  at odd ones, `u = 2^-12`: along the reproducible product's tree (blocks of 32 from zero, every
  product fused) each block leaves `u²` and the entry is `2u²`, word `0x34000000`, where the
  rounded products cancel to `0`. The run with the dot tree as its witness is certified under
  `anyStart` orders with fused products, and refused where fused products are not allowed, under
  the covering orders (the tree reads the zero twice), and without the witness.
- bfloat16 `[1, 3] × [3, 1]`, the terms `1`, `2^-8` and `2^-8`: with binary32 partial sums the
  entry is `1 + 2^-7`, word `0x3F81`, and in bfloat16 it is `1`. The binary32 accumulator as the
  witness is certified where binary32 is admitted (listed, or `any`) and refused at the result's
  own format; the bfloat16 result without a witness is refused where only binary32 is listed.

The decoders refuse a dot tree or an accumulator at a step without dot products, a term past the
count, orders beside a dot tree, and an accumulator that is no binary format.
-/

@[expose] public section

namespace TorchLeanTest.Verification.FmaWitness

open Lean TorchLean TorchLean.IR
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-! ## The kernel's witness -/

example : (FusedDot.Witness.kernel 2 5 false).admissible? false = true := by decide
example : (FusedDot.Witness.kernel 32 40 true).admissible? true = true := by decide

-- Along it, the dot product at a scalar's own arithmetic is the blocked kernel entry.
example (a b : ℕ → ℤ) (fma : ℤ → ℤ → ℤ → ℤ) :
    (FusedDot.Dot.native fma).eval (FusedDot.Witness.kernel 2 5 false) none (fun i => a i)
      (fun i => b i) = FloatLib.Numerics.BlockedDot.kernelEntry fma (· + ·) 0 a b 2 5 none :=
  FusedDot.Dot.native_eval_kernel fma 2 5 none a b

/-! ## Choices with fused products and accumulator formats -/

/-- An entry with fused products and two accumulator formats. -/
def fused : Choices.Entry :=
  { rule := .anyStart, fma := true, accumulate := .formats [.binary32, .bfloat16] }

/-- Choices of each accumulate setting, with fused products at one step. -/
def choices : Choices :=
  { default := { rule := .covering, accumulate := .any }, entries := #[none, some fused] }

example : Choices.ofJson choices.toJson = .ok choices := Choices.ofJson_toJson choices
#guard match Json.parse choices.toJson.compress >>= Choices.ofJson with
  | .ok c => c == choices
  | .error _ => false
-- An accumulate setting of another name, or of a format that is no binary format, is refused.
#guard (Choices.Accumulate.ofJson "wide").toOption.isNone
#guard (Choices.Accumulate.ofJson (Json.arr #["bool"])).toOption.isNone

/-! ## Checked products -/

/-- The product of a `1 × n` and an `n × 1` matrix. -/
def matmul (n : Nat) :=
  Op.matmul (batchA := []) (batchB := []) (batch := []) (m := 1) (n := n) (p := 1) false false
    (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])

/-- The program of that product at the element type `d`: two inputs and the product. -/
def product (d : DType) (n : Nat) : Program where
  nodes := #[⟨.node (.input 0 (.value [1, n])), some d⟩, ⟨.node (.input 1 (.value [n, 1])), some d⟩,
    ⟨.node (.op ⟨_, _, matmul n⟩ #[⟨0, 0⟩, ⟨1, 0⟩]), some d⟩]
  outputs := #[⟨2, 0⟩]

/-- A capture document of `product d n` on the words `a` and `b`, with the reference output word
`output` and an optional witness of its product step. -/
def document (d : DType) (n : Nat) (a b : Array Nat) (output : Nat)
    (step : Option Json := none) : Json :=
  let p := product d n
  let artifact : Artifact := { nodes := p.nodes.map (⟨·, none⟩), outputs := p.outputs }
  let witness (s : Json) := Json.mkObj [("version", toJson 1),
    ("steps", Json.arr #[Json.arr #[toJson 2, s]])]
  Json.mkObj ([("artifact", artifact.toJson),
    ("arguments", Json.arr #[tensorToJson d [1, n] a, tensorToJson d [n, 1] b]),
    ("reference_outputs", Json.arr #[tensorToJson d [1, 1] #[output]])] ++
    (step.map fun s => [("witness", witness s)]).getD [])

/-- The binary32 terms whose fused products leave `u²` per block: `-(1 + 2u)` and `1` at even
positions, `1 + u` twice at odd ones, `u = 2^-12`. -/
def left (n : Nat) : Array Nat :=
  (Array.range n).map fun i => if i % 2 = 1 then 0x3F800800 else 0xBF801000

@[inherit_doc left]
def right (n : Nat) : Array Nat :=
  (Array.range n).map fun i => if i % 2 = 1 then 0x3F800800 else 0x3F800000

/-- The reproducible product's tree over 40 terms as a witnessed step. -/
def kernelStep : Json := Json.mkObj [("dot", Witness.ofDotTree (Kernel.Matmul.witness 40))]

/-- The choices at every step: `rule` orders, fused products where `fma`. -/
def under (rule : Op.OrderRule) (fma : Bool) : Choices := { default := { rule, fma } }

/-- `2u²` and `0` in binary32. -/
def twice : Nat := 0x34000000

#guard (Witness.checkDocument
  (document (.binary .binary32) 40 (left 40) (right 40) twice kernelStep)
  (under .anyStart true) false).toBool
#guard !(Witness.checkDocument
  (document (.binary .binary32) 40 (left 40) (right 40) twice kernelStep)
  (under .anyStart false) false).toBool
#guard !(Witness.checkDocument
  (document (.binary .binary32) 40 (left 40) (right 40) twice kernelStep)
  (under .covering true) false).toBool
#guard !(Witness.checkDocument (document (.binary .binary32) 40 (left 40) (right 40) twice)
  (under .anyStart true) false).toBool
-- The rounded products cancel: the plain run is `0`.
#guard (Witness.checkDocument (document (.binary .binary32) 40 (left 40) (right 40) 0) {}
  false).toBool

/-- bfloat16 `1`, `2^-8` and `1 + 2^-7`. -/
def one : Nat := 0x3F80
@[inherit_doc one] def small : Nat := 0x3B80
@[inherit_doc one] def above : Nat := 0x3F81

/-- The binary32 accumulator as a witnessed step. -/
def binary32Step : Json := Json.mkObj [("accumulate", Json.ofFloatFormat FloatFormat.binary32)]

/-- The choices at every step with the accumulate setting `a`. -/
def acc (a : Choices.Accumulate) : Choices := { default := { accumulate := a } }

/-- The bfloat16 product of `1, 2^-8, 2^-8` and ones. -/
def bfloat16Witness (output : Nat) (step : Option Json := none) : Json :=
  document (.binary .bfloat16) 3 #[one, small, small] #[one, one, one] output step

#guard (Witness.checkDocument (bfloat16Witness above binary32Step) (acc (.formats [.binary32]))
  false).toBool
#guard (Witness.checkDocument (bfloat16Witness above binary32Step) (acc .any) false).toBool
#guard !(Witness.checkDocument (bfloat16Witness above binary32Step) {} false).toBool
#guard (Witness.checkDocument (bfloat16Witness one) {} false).toBool
#guard (Witness.checkDocument (bfloat16Witness one) (acc .any) false).toBool
#guard !(Witness.checkDocument (bfloat16Witness one) (acc (.formats [.binary32])) false).toBool
#guard !(Witness.checkDocument (bfloat16Witness above) (acc .any) false).toBool

/-! ## Rejected witnesses -/

/-- `Witness.ofJson` on the product of 40 terms, witnessing step `id` with `step`. -/
def decode (id : Nat) (step : Json) : Except String Witness.Run :=
  Witness.ofJson (product (.binary .binary32) 40)
    (Json.mkObj [("version", toJson 1), ("steps", Json.arr #[Json.arr #[toJson id, step]])])

#guard match decode 2 kernelStep with
  | .ok w => (Witness.Run.at w 2).dot?.isSome && !(Witness.Run.at w 2).orders.isEmpty
  | .error _ => false
-- A dot tree or an accumulator at an input step, a term past the count, orders beside a dot
-- tree, and an accumulator that is no binary format.
#guard (decode 0 kernelStep).toOption.isNone
#guard (decode 0 binary32Step).toOption.isNone
#guard (decode 2 (Json.mkObj [("dot", Json.arr #[.null, toJson 40])])).toOption.isNone
#guard (decode 2 (kernelStep.setObjVal! "orders"
  (Json.mkObj [("order", "leftFold")]))).toOption.isNone
#guard (decode 2 (Json.mkObj [("accumulate", "bool")])).toOption.isNone

/-! ## The statements before fused products and accumulator formats -/

section Before

variable {ins outs : List Port}

-- At an entry that fuses no product and keeps the result's format, admission at every element
-- type is the plain admission it was.
example (E : Choices.Entry) (hf : E.fma = false) (ha : E.accumulate = .own) (d : DType)
    (op : Op ins outs) (c : Op.Choice) :
    E.admits d op c = (E.rule.admits op c &&
      E.orders.all (fun site => ((op.withChoice c).orders.lookup site.1).all site.2.contains) &&
      ((op.withChoice c).schedules.zip op.schedules).all
        (fun q => q.1.2 == q.2.2 || ((E.schedules.lookup q.1.1).getD []).contains q.1.2) &&
      c.plain && decide (c.steps ≤ E.steps)) := by
  unfold Choices.Entry.admits Op.Choice.plain
  rw [hf, ha]
  cases hc : c.accumulate <;> cases c.fma <;> simp [Choices.Accumulate.admits]

-- Such an entry that lists no order site keeps every operator.
example (E : Choices.Entry) (h : E.orders = []) (ha : E.accumulate = .own) : E.KeepsOwn :=
  Choices.Entry.keepsOwn_of_orders_nil h fun _ => by simp [ha, Choices.Accumulate.admits]

-- The empty entry and the own choice, at every element type.
example (d : DType) (op : Op ins outs) (c : Op.Choice) :
    ({} : Choices.Entry).admits d op c = true ↔
      op.withChoice c = op ∧ op.check = .ok () ∧ c.accumulate = [] ∧ c.fma = false ∧
        c.steps = 0 :=
  Choices.Entry.admits_empty_iff
example (E : Choices.Entry) (d : DType) (op : Op ins outs) :
    E.admits d op op.ownChoice = E.admits d op {} :=
  Choices.Entry.admits_ownChoice E d op

-- A witnessed step without a dot tree or an accumulator runs at the choice of its orders and
-- schedules, as before.
example (s : Witness.Step) (h : s.dot? = none) (h' : s.accumulate? = none) :
    s.choice = { orders := s.orders, schedules := s.schedules } := by
  simp [Witness.Step.choice, h, h']

end Before

end TorchLeanTest.Verification.FmaWitness
