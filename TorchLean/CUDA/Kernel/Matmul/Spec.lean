/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.Kernel.Matmul.Launch
public import TorchLean.Tensor.Op.Dot
public import TorchLean.Tensor.Op.Invoke

/-!
# The reproducible product refines the spec of a dot-product operator with fused products

The three kernels of the reproducible product (`TorchLean.Kernel.Matmul.launch`) write at every
output index `q` the same value, `entryAt q`: FloatLib's `BlockedDot.kernelEntry` of the row and
the column of `q`, in blocks of 32 terms, each block a chain of fused multiply-adds from zero
(`Matmul.source_denotes`, `Tiled.source_denotes`, `Staged.source_denotes`; `launch_writes` gathers
them as `Matmul.Writes` for every launch). This module proves that those values are results the
spec of the operator they compute allows when products may be fused:

- `witness k` is the tree of `kernelEntry` over `k` terms (`FusedDot.Witness.kernel`): its pair
  leaves are the fused products and its zeros start the blocks. `choice op k` sets every order
  site of `op` to that tree's order and lets products be fused; a spec admits it where it admits
  the order, for instance under `Op.OrderRule.anyStart`, since the tree reads the zero once per
  block.
- `Problem.Reads s load d` says that the problem reads the dot products `d` of an operator: each
  entry's terms are the problem's operand entries at the addresses of the output entry with the
  same row-major index (`Operand.address`), as for `Op.matmul` and `Op.contract` on operands laid
  out as the problem reads them.
- `entryAt_eq_eval`: an entry the kernel writes is the dot product along `witness` at the scalar's
  own arithmetic (`FusedDot.Dot.native_eval_kernel`), when the kernel's fused multiply-add and
  addition are the scalar's.
- `refines_dotSpec`: the output of those entries is one `Op.allowedWith (Op.dotSpec acc) C` allows
  at the operator, for every `C` that admits the kernel's choice.
- `source_refines_spec`, at the native formats `Float32` and `Float` with the device's arithmetic
  (`ScalarFormat.arithmetic`): every launch writes those entries and they are such a result.
- `source_refines_matmul`, its case at `Op.matmul` over a batch prefix on operands stored as
  `Problem.batched` lays them out, in any transposition, where `Problem.reads_batched` gives the
  reads.

The runtime compiler and the device stay outside: what the device computes for each operation is
the contract of `Kernel.CUDA.Thread.Denotes` and `Kernel.CUDA.Block.Denotes`.
-/

@[expose] public section

namespace TorchLean

open Shape (Coord)

namespace Kernel.Matmul

open TorchLean.Kernel

/-- The tree the reproducible product adds the `k` terms of each entry along: blocks of 32 terms,
in each a chain of fused multiply-adds from the zero, and the block partials from left to right
(`FusedDot.Witness.kernel`). -/
def witness (k : Nat) : FusedDot.Witness k := FusedDot.Witness.kernel 32 k false

/-- The choice the reproducible product runs an operator at: every order site in the order of its
witness (`FusedDot.Witness.order`), products fused, partial sums in the result's format. -/
def choice {ins outs : List Port} (op : Op ins outs) (k : Nat) : Op.Choice :=
  { orders := op.orders.map fun q => (q.1, (witness k).order), fma := true }

/-- **The problem `s` reads the dot products `d`** from its operands `load 0` and `load 1`: each
entry has `s.k` terms, and term `t` of the entry at `o` is read at the addresses of term `t` of the
problem's output entry with `o`'s row-major index (`Operand.address`). -/
structure Problem.Reads {α : Type} (s : Problem) (load : Nat → UInt64 → α) (d : Op.Dots α) :
    Prop where
  /-- Each entry has `s.k` terms. -/
  count : d.count = s.k
  /-- Left factors are read from the left operand. -/
  left : ∀ o (t : Fin d.count), d.left o t = load 0
    (s.left.address (s.matrix (Coord.linearize o).val) (s.row (Coord.linearize o).val) t).toUInt64
  /-- Right factors are read from the right operand. -/
  right : ∀ o (t : Fin d.count), d.right o t = load 1
    (s.right.address (s.matrix (Coord.linearize o).val) (s.col (Coord.linearize o).val) t).toUInt64

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

omit [Storage α] in
/-- **An entry the reproducible product writes is its dot product along the kernel's witness**
(`FusedDot.Witness.kernel`) at the scalar's own arithmetic (`Op.nativeDot`), for an arithmetic of
the kernel whose fused multiply-add and addition are the scalar's. -/
theorem entryAt_eq_eval (A : Arithmetic α)
    (hfma : ∀ x y z, A.fma x y z = (Op.nativeDot (α := α)).fma x y z)
    (hadd : ∀ x y, A.binary .add x y = x + y) {s : Problem} {load : Nat → UInt64 → α}
    {d : Op.Dots α} (h : s.Reads load d) (o : d.shape.Coord) :
    entryAt A 0 s false load (Coord.linearize o).val =
      (Op.nativeDot (α := α)).eval (FusedDot.Witness.kernel 32 d.count false) none
        (d.left o) (d.right o) := by
  have hl : d.left o = fun t : Fin d.count => load 0 (s.left.address
      (s.matrix (Coord.linearize o).val) (s.row (Coord.linearize o).val) t).toUInt64 :=
    funext (h.left o)
  have hr : d.right o = fun t : Fin d.count => load 1 (s.right.address
      (s.matrix (Coord.linearize o).val) (s.col (Coord.linearize o).val) t).toUInt64 :=
    funext (h.right o)
  have hA : A.fma = (Op.nativeDot (α := α)).fma := funext fun x => funext fun y => funext (hfma x y)
  have hB : A.binary .add = (· + ·) := funext fun x => funext (hadd x)
  rw [hl, hr]
  have key := FusedDot.Dot.native_eval_kernel (Op.nativeDot (α := α)).fma 32 d.count none
    (fun t => load 0 (s.left.address (s.matrix (Coord.linearize o).val)
      (s.row (Coord.linearize o).val) t).toUInt64)
    (fun t => load 1 (s.right.address (s.matrix (Coord.linearize o).val)
      (s.col (Coord.linearize o).val) t).toUInt64)
  refine Eq.trans ?_ key.symm
  simp only [entryAt, hA, hB, h.count, Bool.false_eq_true, ↓reduceIte]

/-- **The reproducible product's entries are a result of a dot-product operator's spec with fused
products**: for an operator whose dot products at the kernel's choice (`choice`) the problem reads
(`Problem.Reads`), on inputs at which the operator runs there, the output whose entry at `o` is the
kernel's entry with `o`'s row-major index (`entryAt`) is one `Op.allowedWith (Op.dotSpec acc) C`
allows, for every set of choices `C` that admits the kernel's choice and every accumulator
arithmetic `acc`, where the kernel's arithmetic is the scalar's. -/
theorem refines_dotSpec (A : Arithmetic α)
    (hfma : ∀ x y z, A.fma x y z = (Op.nativeDot (α := α)).fma x y z)
    (hadd : ∀ x y, A.binary .add x y = x + y) (acc : Op.Accumulators α) {C : Op.Choices}
    {ins outs : List Port} {op : Op ins outs} {s : Problem} {load : Nat → UInt64 → α}
    (hC : C op (choice op s.k)) {xs : List (ErasedValue α)} {vs : Port.Values α ins}
    {rule : Op.Rule α ins outs} {d : Op.Dots α}
    (hck : (op.withChoice (choice op s.k)).withLeftFold.check = .ok ())
    (hvs : Port.Values.ofErased ins xs = .ok vs)
    (hr : (op.withChoice (choice op s.k)).rule? (α := α) = some rule)
    (hval : rule.validate vs = .ok ()) (hd : (op.withChoice (choice op s.k)).dots? vs = some d)
    (h : s.Reads load d) :
    Op.allowedWith (Op.dotSpec acc) C op xs
      (d.output fun o => entryAt A 0 s false load (Coord.linearize o).val) := by
  refine ⟨choice op s.k, hC, ?_⟩
  have hp : (choice op s.k).plain = false := rfl
  simp only [hp, Bool.false_eq_true, ↓reduceIte]
  have hsome : op.dotCount?.isSome = true := by
    rw [← Op.dotCount?_withChoice op (choice op s.k), Op.dotCount?_of_dots? hd]
    rfl
  have hne : op.orders ≠ [] := by
    intro h0
    have h1 := Op.order?_of_dots? hd
    have h2 : (op.withChoice (choice op s.k)).orders = [] := by
      simp [Op.withChoice, h0]
    simp [Op.order?, h2] at h1
  have hord : d.order = (witness s.k).order := by
    have h1 := Op.order?_of_dots? hd
    rw [Op.order?_withChoice_const op _ rfl hne] at h1
    exact (Option.some.inj h1).symm
  simp only [Op.dotSpec, hsome, ↓reduceIte]
  refine ⟨vs, rule, d, hck, hvs, hr, hval, hd, _, rfl, fun o =>
    ⟨⟨α, Op.nativeDot⟩, by simp [Op.Choice.dots, choice], FusedDot.Witness.kernel 32 d.count false,
      ⟨?_, .inl rfl⟩, FusedDot.Witness.admissible_kernel (by decide) _ false,
      (entryAt_eq_eval A hfma hadd h o).symm⟩⟩
  rw [hord, witness, ← h.count]
  exact FusedDot.Witness.follows_order (FusedDot.Witness.admissible_kernel (by decide) _ false)

/-! ## What a launch writes -/

/-- **What a launch of the reproducible product writes**, the text of `l` read with the arithmetic
`arithmetic` and the inputs of sizes `size` and contents `load`: one thread per entry storing
`y q` at its index `q` (`Matmul.source_denotes`), a tile of entries per thread storing `y q` at
each valid index `q` of its tile (`Tiled.source_denotes`), or a tile per block of
`Staged.lanes` threads storing `y q` at each valid index of each lane (`Staged.source_denotes`),
each under the guard its source checks. -/
def Writes (format : TorchLean.Kernel.CUDA.Format) (arithmetic : Arithmetic format.Value)
    (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) (s : Problem)
    (l : Kernel.CUDA.Direct)
    (y : Nat → format.Value) : Variant → Prop
  | .scalar => ∃ source, Matmul.source format s false = .ok source ∧ l.text = source.text ∧
      TorchLean.Kernel.CUDA.Thread.Denotes format arithmetic (s.need false).size size load
        source.text fun block blockSize thread count _ =>
          let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
          if index ≥ count then some (.ok none)
          else if TorchLean.Kernel.CUDA.isWithinExtents s.count.toUInt64 (s.need false) size
              count then some (.ok (some (y index.toNat)))
          else some (.ok none)
  | .tiled g => ∃ source, Tiled.source format s g false = .ok source ∧ l.text = source.text ∧
      TorchLean.Kernel.CUDA.Thread.Denotes format arithmetic (s.need false).size size load
        source.text fun block blockSize thread count _ =>
          let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
          if index ≥ count then some (.ok [])
          else if TorchLean.Kernel.CUDA.isWithinExtents (tiles s g).toUInt64 (s.need false) size
              count then
            some (.ok ((List.finRange g.slots).filterMap fun σ =>
              if Tiled.valid s g index.toNat σ then
                some ((Tiled.output s g index.toNat σ).toUInt64, y (Tiled.output s g index.toNat σ))
              else none))
          else some (.ok [])
  | .staged => ∃ source, Staged.source format s false = .ok source ∧ l.text = source.text ∧
      ∃ R, TorchLean.Kernel.CUDA.Block.Denotes format arithmetic (s.need false).size size load
        source.text R ∧
      ∀ b < 2 ^ 32, ∀ count locals junk result,
        (∀ operand n, (s.need false)[operand]? = some n → n ≤ size operand) →
        count = (Staged.workers s).toUInt64 →
        (R b.toUInt32 source.lanes.toUInt32 count locals junk result ↔
          result = some (.ok (if b < tiles s Staged.blockTile then
            ((List.range Staged.lanes).map fun ℓ =>
              (List.finRange Staged.laneTile.slots).filterMap fun σ =>
                if Staged.valid s b ℓ σ then
                  some ((Staged.outputIndex s b ℓ σ).toUInt64, y (Staged.outputIndex s b ℓ σ))
                else none).flatten
            else [])))

/-- **Every launch of the reproducible product writes `entryAt` at each index it stores**, for
every arithmetic: the three kernels' `source_denotes`, for a representable shape and the reader of
inputs of sizes `size` and contents `load`. -/
theorem launch_writes (format : TorchLean.Kernel.CUDA.Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    {s : Problem} (h : s.Representable)
    (hRead : ∀ operand, operand < (s.need false).size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {variant : Variant} {l : Kernel.CUDA.Direct} (hl : launch format s false variant = .ok l) :
    Writes format arithmetic size load s l
      (entryAt arithmetic (TorchLean.Kernel.CUDA.Format.zero format) s false load) variant := by
  obtain ⟨-, -, hv⟩ := exists_source_of_launch_eq_ok hl
  rcases hv with ⟨source, rfl, hs, ht, -, -⟩ | ⟨g, source, rfl, hs, ht, -, -⟩ |
    ⟨source, rfl, hs, ht, -, -⟩
  · exact ⟨source, hs, ht, source_denotes format arithmetic read size load s false h hRead hs⟩
  · have hg : Tiled.Representable s g := by
      unfold Tiled.source at hs
      split at hs
      · assumption
      · cases hs
    exact ⟨source, hs, ht,
      Tiled.source_denotes format arithmetic read size load s g false hg hRead hs⟩
  · have hg : Staged.Representable s := by
      unfold Staged.source at hs
      split at hs
      · split at hs
        · assumption
        · cases hs
      · cases hs
    exact ⟨source, hs, ht,
      Staged.source_denotes format arithmetic read size load s false hg hRead hs⟩

end Kernel.Matmul

/-! ## The native formats -/

namespace Kernel.CUDA.Format

/-- The values of a native format as TorchLean scalars: `Float32` and `Float`. -/
instance storage (f : TorchLean.Kernel.CUDA.Format) : Storage f.Value :=
  match f with
  | .binary32 => (inferInstance : Storage Float32)
  | .binary64 => (inferInstance : Storage Float)

/-- The arithmetic of a native format's values as TorchLean scalars. -/
instance context (f : TorchLean.Kernel.CUDA.Format) : Context f.Value :=
  match f with
  | .binary32 => (inferInstance : Context Float32)
  | .binary64 => (inferInstance : Context Float)

/-- The capabilities of a native format's values as TorchLean scalars, the fused multiply-add
included. -/
instance capabilities (f : TorchLean.Kernel.CUDA.Format) : Op.Capabilities f.Value :=
  match f with
  | .binary32 => (inferInstance : Op.Capabilities Float32)
  | .binary64 => (inferInstance : Op.Capabilities Float)

/-- The arithmetic the device computes a native format in (`ScalarFormat.arithmetic`). -/
def arithmetic : (f : TorchLean.Kernel.CUDA.Format) → Arithmetic f.Value
  | .binary32 => ScalarFormat.arithmetic (.native .binary32)
  | .binary64 => ScalarFormat.arithmetic (.native .binary64)

/-- The device's fused multiply-add is the scalar's. -/
theorem arithmetic_fma (f : TorchLean.Kernel.CUDA.Format) (x y z : f.Value) :
    (arithmetic f).fma x y z = (Op.nativeDot (α := f.Value)).fma x y z := by
  cases f <;> rfl

/-- The device's addition is the scalar's. -/
theorem arithmetic_add (f : TorchLean.Kernel.CUDA.Format) (x y : f.Value) :
    (arithmetic f).binary .add x y = x + y := by
  cases f <;> rfl

/-- The kernel's zero is the scalar's. -/
theorem zero_eq (f : TorchLean.Kernel.CUDA.Format) : zero f = 0 := by
  cases f <;> rfl

end Kernel.CUDA.Format

namespace Kernel.Matmul

open TorchLean.Kernel

/-- **The reproducible product's kernels refine every dot-product operator's spec with fused
products.** For a representable problem `s` in a native format, every launch of every kernel
(`launch`: one thread per entry, a tile per thread or a tile per block) writes at each output index
`q` it stores the kernel's entry `q` (`entryAt`, by `source_denotes`, `Tiled.source_denotes` and
`Staged.source_denotes`, `launch_writes`). For an operator whose dot products the problem reads
(`Problem.Reads`: `Op.contract`, `Op.matmul`), on inputs at which the operator runs at the kernel's
choice (`choice`: its order, products fused), the output whose entry at `o` is the kernel's entry
with `o`'s row-major index is one the operator's spec allows with fused products
(`Op.allowedWith (Op.dotSpec acc) C`), for every set of choices `C` that admits the kernel's choice
and every accumulator arithmetic `acc`. The device computes in the format's arithmetic
(`ScalarFormat.arithmetic`, the operations of `Float32` and `Float`); the runtime compiler and the
device are not modeled. -/
theorem source_refines_spec (format : TorchLean.Kernel.CUDA.Format) (read : Reader format.Value)
    (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) {s : Problem} (hs : s.Representable)
    (hRead : ∀ operand, operand < (s.need false).size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {variant : Variant} {l : Kernel.CUDA.Direct} (hl : launch format s false variant = .ok l)
    (acc : Op.Accumulators format.Value) {C : Op.Choices} {ins outs : List Port}
    {op : Op ins outs} (hC : C op (choice op s.k)) {xs : List (ErasedValue format.Value)}
    {vs : Port.Values format.Value ins} {rule : Op.Rule format.Value ins outs}
    {d : Op.Dots format.Value}
    (hck : (op.withChoice (choice op s.k)).withLeftFold.check = .ok ())
    (hvs : Port.Values.ofErased ins xs = .ok vs)
    (hr : (op.withChoice (choice op s.k)).rule? (α := format.Value) = some rule)
    (hval : rule.validate vs = .ok ()) (hd : (op.withChoice (choice op s.k)).dots? vs = some d)
    (h : s.Reads load d) :
    Writes format (CUDA.Format.arithmetic format) size load s l
        (entryAt (CUDA.Format.arithmetic format) (CUDA.Format.zero format) s false load)
        variant ∧
      Op.allowedWith (Op.dotSpec acc) C op xs (d.output fun o =>
        entryAt (CUDA.Format.arithmetic format) (CUDA.Format.zero format) s false load
          (Coord.linearize o).val) := by
  refine ⟨launch_writes format _ read size load hs hRead hl, ?_⟩
  rw [CUDA.Format.zero_eq]
  exact refines_dotSpec (CUDA.Format.arithmetic format) (CUDA.Format.arithmetic_fma format)
    (CUDA.Format.arithmetic_add format) acc hC hck hvs hr hval hd h


/-! ## `Op.matmul` -/

section Batched

variable {α : Type} [Storage α]

/-- `Op.matmul` over the batch prefix `[batch]`, of `m × k` and `k × p` matrices, in the order
`order`. -/
abbrev batchedMatmul (batch m k p : Nat) (order : Tensor.ReduceOrder := .leftFold) :=
  Op.matmul (batchA := [batch]) (batchB := [batch]) (batch := [batch]) (m := m) (n := k) (p := p)
    false false (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl _)
    (Shape.CanBroadcastTo.refl _) order

/-- **The batched product reads `Op.matmul`'s dot products**: for `batch` products of `m × k` and
`k × p` matrices laid out as `Problem.batched` stores them, in any transposition, the dot products
of `Op.matmul` over the batch prefix `[batch]`, at every order, on operands whose entries are the
stored ones at the problem's addresses. -/
theorem Problem.reads_batched {batch m k p : Nat} {tA tB : Bool} (load : Nat → UInt64 → α)
    {A : Tensor α [batch, m, k]} {B : Tensor α [batch, k, p]}
    (hA : ∀ (b : Fin batch) (i : Fin m) (t : Fin k), A (b, i, t, ()) =
      load 0 ((Problem.batched batch m k p tA tB).left.address b i t).toUInt64)
    (hB : ∀ (b : Fin batch) (t : Fin k) (j : Fin p), B (b, t, j, ()) =
      load 1 ((Problem.batched batch m k p tA tB).right.address b j t).toUInt64)
    (order : Tensor.ReduceOrder) {d : Op.Dots α}
    (hd : (batchedMatmul batch m k p order).dots? (A, B, ()) = some d) :
    (Problem.batched batch m k p tA tB).Reads load d := by
  simp only [Op.dots?, Option.some.injEq] at hd
  subst hd
  have key : ∀ {s : Shape} (h : s.size = s.size) (o : Coord s),
      Coord.unlinearize (Fin.cast h (Coord.linearize o)) = o := fun h o => by
    rw [show Fin.cast h (Coord.linearize o) = Coord.linearize o from Fin.ext rfl,
      Coord.unlinearize_linearize]
  have hlin : ∀ (b : Fin batch) (i : Fin m) (j : Fin p),
      (Coord.linearize (s := [batch, m, p]) (b, i, j, ())).val = b * (m * p) + i * p + j := by
    intro b i j
    erw [Coord.linearize_cons_val, Coord.linearize_cons_val, Coord.linearize_cons_val]
    have h0 : (Coord.linearize (s := []) ()).val = 0 := Nat.lt_one_iff.1 (Coord.linearize _).isLt
    simp only [Shape.size, List.prod_cons, List.prod_nil, h0]
    ring
  have hidx : ∀ (b : Fin batch) (i : Fin m) (j : Fin p),
      (b * (m * p) + i * p + j) / (m * p) = b ∧ (b * (m * p) + i * p + j) / p % m = i ∧
        (b * (m * p) + i * p + j) % p = j := by
    intro b i j
    have hp : 0 < p := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
    have hr : i * p + j < m * p := by
      have := Nat.mul_le_mul_right p (Nat.succ_le_of_lt i.isLt)
      rw [Nat.succ_mul] at this
      omega
    have e : b * (m * p) + i * p + j = j + (b * m + i) * p := by ring
    refine ⟨?_, ?_, ?_⟩
    · rw [show b * (m * p) + i * p + j = i * p + j + b * (m * p) by ring,
        Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
    · rw [e, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt j.isLt, Nat.zero_add,
        Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt i.isLt]
    · rw [e, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
  refine ⟨rfl, fun o t => ?_, fun o t => ?_⟩
  · simp only [Tensor.broadcast_self]
    rcases o with ⟨b, i, j, ⟨⟩⟩
    erw [key, Tensor.reshape_apply, key]
    show A.get (b, i, t, ()) = _
    obtain ⟨h1, h2, -⟩ := hidx b i j
    rw [hA b i t]
    simp only [Problem.matrix, Problem.row, Problem.batched]
    erw [hlin b i j]
    rw [h1, h2]
  · simp only [Tensor.broadcast_self]
    rcases o with ⟨b, i, j, ⟨⟩⟩
    erw [key, Tensor.reshape_apply, key]
    show B.get (b, t, j, ()) = _
    obtain ⟨h1, -, h3⟩ := hidx b i j
    rw [hB b t j]
    simp only [Problem.matrix, Problem.col, Problem.batched]
    erw [hlin b i j]
    rw [h1, h3]

/-- **The reproducible product refines `Op.matmul`'s spec with fused products.** For `batch`
products of `m × k` and `k × p` matrices stored as `Problem.batched` lays them out, in any
transposition, with a representable shape: every launch of every kernel writes the kernel's entries
(`launch_writes`), and the output of those entries is one that the spec of `Op.matmul` over the
batch prefix allows with fused products (`Op.allowedWith (Op.dotSpec acc) C`) on the operands read
from the stored ones, for every `C` that admits the kernel's choice. -/
theorem source_refines_matmul (format : TorchLean.Kernel.CUDA.Format) (read : Reader format.Value)
    (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) {batch m k p : Nat}
    {tA tB : Bool} (hs : (Problem.batched batch m k p tA tB).Representable)
    (hRead : ∀ operand, operand < ((Problem.batched batch m k p tA tB).need false).size →
      ∀ index, read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {variant : Variant} {l : Kernel.CUDA.Direct}
    (hl : launch format (Problem.batched batch m k p tA tB) false variant = .ok l)
    (acc : Op.Accumulators format.Value) {C : Op.Choices}
    (hC : C (batchedMatmul batch m k p) (choice (batchedMatmul batch m k p) k))
    {A : Tensor format.Value [batch, m, k]} {B : Tensor format.Value [batch, k, p]}
    (hA : ∀ (b : Fin batch) (i : Fin m) (t : Fin k), A (b, i, t, ()) =
      load 0 ((Problem.batched batch m k p tA tB).left.address b i t).toUInt64)
    (hB : ∀ (b : Fin batch) (t : Fin k) (j : Fin p), B (b, t, j, ()) =
      load 1 ((Problem.batched batch m k p tA tB).right.address b j t).toUInt64) :
    Writes format (CUDA.Format.arithmetic format) size load
        (Problem.batched batch m k p tA tB) l (entryAt (CUDA.Format.arithmetic format)
          (CUDA.Format.zero format) (Problem.batched batch m k p tA tB) false load) variant ∧
      Op.allowedWith (Op.dotSpec acc) C (batchedMatmul batch m k p)
        [⟨.value [batch, m, k], A⟩, ⟨.value [batch, k, p], B⟩]
        [⟨.value [batch, m, p], Tensor.ofCoordFn fun o => entryAt (CUDA.Format.arithmetic format)
          (CUDA.Format.zero format) (Problem.batched batch m k p tA tB) false load
          (Coord.linearize o).val⟩] := by
  have hd : ((batchedMatmul batch m k p).withChoice (choice (batchedMatmul batch m k p) k)).dots?
      (A, B, ()) = (batchedMatmul batch m k p (witness k).order).dots? (A, B, ()) := rfl
  have hck : ((batchedMatmul batch m k p).withChoice
      (choice (batchedMatmul batch m k p) k)).withLeftFold.check = .ok () :=
    Op.check_of_checkCovers ((Op.checkOrder_eq_ok _ _ _).2 (Tensor.ReduceOrder.covers_leftFold _))
  exact source_refines_spec format read size load hs hRead hl acc hC hck
    (Port.Values.ofErased_toErased (α := format.Value)
      [.value (Shape.matmulLeft false [batch] m k), .value (Shape.matmulRight false [batch] k p)]
      (A, B, ())) (Op.rule?_matmul _ _ _ _ _ _ _) rfl
    (hd.trans rfl) (Problem.reads_batched load hA hB (witness k).order rfl)

end Batched

end Kernel.Matmul

end TorchLean
