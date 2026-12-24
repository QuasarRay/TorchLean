/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Matmul
public import TorchLean.Verify.Witness
public import TorchLean.CUDA.Kernel.Matmul.Spec

/-!
# The reproducible product's runs against a spec with fused products

Each case runs the reproducible product on the GPU, with one thread per entry, a tile per thread
or a tile per block, reads its output words back and checks the run with `Witness.checkDocument`
against the program of `Op.matmul` over the batch prefix, on the reference runtime. The witness
of the product step is the reproducible product's tree (`Kernel.Matmul.witness`: blocks of 32
terms from zero, every product fused). Under `anyStart` orders with fused products the run is
certified, and with an output word changed it is refused; where fused products change the result
(the operands of `OperandKind.fused`), the same run is refused when products must be rounded, so
the check tells the two apart. This is the
run-level counterpart of `Kernel.Matmul.source_refines_spec`, in binary32 and binary64, with
transposed operands read through their address maps.
-/

@[expose] public section

namespace TorchLeanTest.GPU.MatmulSpec

open Lean TorchLean TorchLean.IR
open TorchLeanTest.CUDA.Matmul

/-- The program of a case: its two operands as inputs of shapes `[batch, m, k]` and
`[batch, k, p]` at the element type `d`, and their product `Op.matmul` over the batch prefix. -/
def product (d : DType) (c : Case) : Program where
  nodes := #[⟨.node (.input 0 (.value [c.batch, c.m, c.k])), some d⟩,
    ⟨.node (.input 1 (.value [c.batch, c.k, c.p])), some d⟩,
    ⟨.node (.op ⟨_, _, Op.matmul (batchA := [c.batch]) (batchB := [c.batch]) (batch := [c.batch])
      (m := c.m) (n := c.k) (p := c.p) false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)⟩ #[⟨0, 0⟩, ⟨1, 0⟩]), some d⟩]
  outputs := #[⟨2, 0⟩]

/-- The capture document of a run of `c` at the element type `d`: the stored operand words `a`
and `b` read as the program's row-major inputs through the case's address maps (`Case.left`,
`Case.right`), the output words `out`, and the product step witnessed by `step`. -/
def document (d : DType) (c : Case) (a b out : Array UInt64) (step : Json) : Json :=
  let p := product d c
  let artifact : Artifact := { nodes := p.nodes.map (⟨·, none⟩), outputs := p.outputs }
  let left := (Array.range (c.batch * c.m * c.k)).map fun q =>
    (a[c.left (q / (c.m * c.k)) (q / c.k % c.m) (q % c.k)]!).toNat
  let right := (Array.range (c.batch * c.k * c.p)).map fun q =>
    (b[c.right (q / (c.k * c.p)) (q % c.p) (q / c.p % c.k)]!).toNat
  Json.mkObj [("artifact", artifact.toJson),
    ("arguments", Json.arr #[tensorToJson d [c.batch, c.m, c.k] left,
      tensorToJson d [c.batch, c.k, c.p] right]),
    ("reference_outputs", Json.arr #[tensorToJson d [c.batch, c.m, c.p] (out.map (·.toNat))]),
    ("witness", Json.mkObj [("version", toJson 1),
      ("steps", Json.arr #[Json.arr #[toJson 2, step]])])]

/-- The choices at every step: `anyStart` orders, products fused where `fma`. -/
def choices (fma : Bool) : Choices := { default := { rule := .anyStart, fma } }

/-- Run `c` on the GPU in the native format of `α` and check the run against the spec with fused
products, NaNs matching NaNs whatever their payloads; where the operands tell fused products
apart, check that the spec with rounded products refuses it. -/
def check {α : Type} [NativeScalar α] (c : Case) : IO Unit := do
  let width := NativeScalar.bytes α
  let d : DType := if width == 8 then (.binary .binary64) else (.binary .binary32)
  let (sizeA, sizeB) := c.sizes
  let wordsA := (Array.range sizeA).map (word width c.values false c.seed)
  let wordsB := (Array.range sizeB).map (word width c.values true (c.seed + 1))
  let a ← upload width (NativeScalar.dtype α) wordsA
  let b ← upload width (NativeScalar.dtype α) wordsB
  let bytes ← (c.run a b).toBytesIO
  let got := (Array.range (bytes.size / width)).map fun i =>
    (TorchLean.Bytes.wordFromLE bytes (i * width) width).toUInt64
  let tree := Json.mkObj [("dot", Witness.ofDotTree (Kernel.Matmul.witness c.k))]
  let doc := document d c wordsA wordsB got tree
  if let .error e := Witness.checkDocument doc (choices true) false then
    throw <| IO.userError s!"matmul spec {repr c}, {width * 8}-bit: the run is not certified \
      with the reproducible product's tree and fused products: {e}"
  if c.values == .fused && (Witness.checkDocument doc (choices false) false).toBool then
    throw <| IO.userError s!"matmul spec {repr c}, {width * 8}-bit: certified with rounded \
      products too, so the case does not tell fused products apart"
  -- A run with its first word changed is refused (no case here has a NaN there).
  if c.values != .special && got.size > 0 then
    let changed := got.set! 0 (got[0]! ^^^ 1)
    if (Witness.checkDocument (document d c wordsA wordsB changed tree) (choices true) false).toBool
    then throw <| IO.userError s!"matmul spec {repr c}, {width * 8}-bit: a changed word is \
      certified"

/-- The cases: each kernel on operands whose fused products leave `u²` per block, and on normal,
subnormal and special values, with transposed operands. -/
def cases : List Case :=
  [ { m := 3, k := 40, p := 1, values := .fused, variant := some .scalar },
    { m := 3, k := 40, p := 1, values := .fused, variant := some (.tiled ⟨4, 2⟩) },
    { m := 64, k := 40, p := 65, transposeB := true, values := .fused, variant := some .staged },
    { batch := 2, m := 5, k := 70, p := 3, transposeA := true, seed := 3,
      variant := some .scalar },
    { m := 9, k := 65, p := 6, transposeB := true, seed := 7, variant := some (.tiled ⟨4, 4⟩) },
    { batch := 2, m := 65, k := 33, p := 64, seed := 11, variant := some .staged },
    { m := 64, k := 40, p := 65, values := .subnormal, seed := 13, variant := some .staged },
    { m := 4, k := 33, p := 3, values := .special, seed := 17, variant := some (.tiled ⟨8, 2⟩) } ]

/-- Check every case in binary32 and binary64. -/
def run : IO Unit := do
  IO.println "=== CUDA reproducible product against a spec with fused products ==="
  for c in cases do
    check (α := Float32) c
    check (α := Float) c
  IO.println s!"  {2 * cases.length} runs certified with the kernel's tree, refused with a word \
    changed, the fused ones refused with rounded products"

end TorchLeanTest.GPU.MatmulSpec
