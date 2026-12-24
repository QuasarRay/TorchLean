/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.ArgMax
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Rescale

/-!
# Positional encodings (spec layer)

The sinusoidal positional encoding and the rotary position embedding (RoPE) work on tensors of any
shape, with positions along one axis `dim`, features along a different axis `featureDim`, and
every other axis a batch axis. The four tensor definitions take a proof `h : dim ≠ featureDim`
that the two axes differ, and no entry depends on it.

- `Tensor.sinusoidalPositionalEncoding s dim featureDim h startPos` is the table of
  "Attention Is All You Need": feature `2 * i` at position `p` is `sin θ` and feature `2 * i + 1`
  is `cos θ`, for `θ = (p + startPos) / exp (log base * (2 * i / d))`, the feature extent `d` and
  `base = 10000` unless given, exactly over `ℝ` and rounded as below in a binary format. The model
  adds it to its input with broadcasting.
- `Tensor.rope x dim featureDim h startPos` rotates each feature pair `(a, b)` at position `p` to
  `(a * cos θ + (-b) * sin θ, b * cos θ + a * sin θ)` with the same angle `θ` (Su et al., 2021),
  and returns an unpaired last feature (odd feature extent) unchanged. Its factors
  `(cos θ, sin θ)`, `(1, 0)` at an unpaired feature, come from `PositionalEncoding.ropeFactors`,
  and `Tensor.ropeCos` and `Tensor.ropeSin` are their tables, which a layer computes once and
  reuses. Llama 3, for one, sets `base = 500000` (its `rope_theta`).

The scalar chooses where the sines and cosines are computed (`Algebraic.binary64Tables`,
`PositionalEncoding.sinCos`). Lean's `Float` and `Float32`, the 16-bit formats and the configured
binary formats compute them in FloatLib's binary64, from the integer position, and round each once
into the scalar, as PyTorch computes its rotary tables in one wide format and casts them to the
model's dtype. `ℝ`, `ℚ` and `NF` compute them in the scalar itself, so over `ℝ` the factors are
exactly `cos θ` and `sin θ`. The layers store these tables at `Float` (`nn.Layer.RoPE.cosines`,
`nn.Sequential.sinusoidalPositionalEncoding`) and cast them into the model's scalar, which rounds
the same binary64 table once. A narrow format therefore rounds only the two results: in bfloat16 the
positions `256` and `257` keep two rows, where casting the positions would give them one, and the
angles of `151` and `152` stay apart, where rounding the angles to eight bits would merge them.
Each takes a block size, `256` by default. The position `p` is written as `h + l` with
`l = p % b`, for `b` the largest power of two at most the block (`1` at block `0`), and the sines
and cosines of the angles of `h` and `l` are joined by the angle-addition formulas
(`PositionalEncoding.sinCosAt`), so the low digits of a large position are not lost when it is
cast into the format of the computation: binary64 represents every position below `2 ^ 53`
exactly. At block `1` the result is that of the one rounded angle `θ` by bits in an IEEE format,
where `sin 0 = 0` and `cos 0 = 1`. Over `ℝ` every block gives the same result, and below position
`b` the result is that of block `1` by bits.

A learnable positional table needs no definition of its own: it is a parameter tensor added to the
input, as `x + pos[:seqLen]` in PyTorch.

Vaswani et al.'s table is coded by hand, with the feature extent `d` as their `d_model`. RoPE,
also by hand, is eq. (34) of Su et al., the pairwise form of the block-diagonal rotation in
eq. (15). Their frequencies `θ_k = 10000^(-2 (k - 1) / d)` count pairs from `k = 1`, so our pair
`i` (features `2 * i` and `2 * i + 1`) uses `θ_(i+1)`. Su et al. take `d` even, and passing an odd
last feature through is our choice. Both encodings divide the position by `base^(2 * i / d)`, the
way Vaswani et al. write it, where that power and the quotient are finite in the scalar, and
elsewhere take the same power of two out of both (`PositionalEncoding.angle`). Su et al.
multiply `m` by `θ_(i+1)`, which agrees over `ℝ` and can round differently in a binary format.

Reference (sinusoidal): Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin,
"Attention Is All You Need", NIPS 2017, arXiv:1706.03762, Sec. 3.5:
  https://arxiv.org/abs/1706.03762
Reference (RoPE): Su, Lu, Pan, Murtadha, Wen and Liu, "RoFormer: Enhanced Transformer with Rotary
Position Embedding" (2021), arXiv:2104.09864, Sec. 3.2.2 and 3.4.2:
  https://arxiv.org/abs/2104.09864
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Frequency denominator used by both sinusoidal PE and RoPE:

`denom(i; d) = base^(2*i / d)`, by default `base = 10000`,

implemented as:

`exp(log(base) * (2*i / d))`

The base and the exponent `2*i / d` are exact ratios, each cast once into the scalar, and every
other operation uses the selected scalar backend. On a grid that cannot represent the base, the
logarithm receives the rounded base, so its result is not a single rounding of the real `log base`.
The result is not finite where the base or its power overflows, as at every pair for `500000` in
binary16, and `angle` computes another way there. A base that is not positive has no real
logarithm; the layers that store RoPE tables reject it (`nn.RoPE.Config.validate`,
`nn.Layer.multiheadAttention`).
-/
def PositionalEncoding.frequencyDenominator (i d : Nat) (base : Rat := 10000) : α :=
  MathFunctions.exp ((MathFunctions.log (base : α)) * ((2 * i / d : Rat) : α))

/--
Common angle used by sinusoidal PE and RoPE:

`θ(pos, i; d) = pos / base^(2*i/d)`,

the position divided by `frequencyDenominator` where both the denominator and the quotient are
finite. A denominator that is not finite gives way to `0` (`Context.orFinite`), so its quotient is
not finite either. Elsewhere, as where the base or its power overflows, take `e = 2*i/d`,
`base = m * 2^k` with `1 ≤ m < 2` and `j = ⌈e * (k + 1)⌉`: the power is `2^j * c` with
`c = exp((e * k - j) * log 2 + e * log m)`, and the angle is `pos / 2^(j - a)` for
`a = max (j - 2) 0`, an exact ratio cast once, divided by `c` and then by `2^a`, rounded once
(`Algebraic.divNat`). For `0 < e < 1`, `c` lies in `(1/4, 1)`, so it does not overflow, and the
quotient by `c` is above `pos / 4`, so it does not underflow and a subnormal angle is kept: in
binary16 at base `2^48`, `pos = 1`, `i = 1` and `d = 4` the angle is `2^-24`, where
`pos / 2^j = 2^-25` rounds to zero. At `e = 0`, `j = a = 0` and both computations divide the
cast position by `exp 0`, so in an IEEE format pair `0` has the angle `pos` at every base.
-/
def PositionalEncoding.angle (pos i d : Nat) (base : Rat := 10000) : α :=
  Context.orFinite ((pos : α) / Context.orFinite (frequencyDenominator i d base) fun _ => 0)
    fun _ =>
      let e : Rat := 2 * i / d
      let k := Int.log 2 base
      let j := ⌈e * (k + 1)⌉
      let a := (j - 2).toNat
      Algebraic.divNat (((pos / 2 ^ (j - a) : Rat) : α) / MathFunctions.exp
        (((e * k - j : Rat) : α) * MathFunctions.log ((2 : Rat) : α)
          + (e : α) * MathFunctions.log ((base / 2 ^ k : Rat) : α))) (2 ^ a)

/-- The sine and cosine of `θ(pos, i; d)` computed in the scalar, from `pos = h + l` with
`l = pos % 2 ^ Nat.log2 block`, the remainder by the largest power of two at most `block` (`1` at
`block = 0`): the sines and cosines of `angle h i d` and `angle l i d`, joined by the
angle-addition formulas. Both parts take binary digits of `pos`, so a binary format that
represents `pos` exactly represents them. At block `1`, `l = 0`. -/
def PositionalEncoding.sinCosAt (block pos i d : Nat) (base : Rat := 10000) : α × α :=
  let low := pos % 2 ^ Nat.log2 block
  let a : α := angle (pos - low) i d base
  let b : α := angle low i d base
  (MathFunctions.sin a * MathFunctions.cos b + MathFunctions.cos a * MathFunctions.sin b,
    MathFunctions.cos a * MathFunctions.cos b - MathFunctions.sin a * MathFunctions.sin b)

omit [Storage α] in
/-- A binary64 value rounded once into the scalar: the cast of its exact rational value, and
`0 / 0` at a NaN or an infinity, which have no rational value. -/
def PositionalEncoding.ofBinary64 (x : FloatLib.Floats.Binary64) : α :=
  match FloatLib.Floats.ExecFloat.Binary.toRat? x with
  | some q => (q : α)
  | none => 0 / 0

/-- The sine and cosine of `θ(pos, i; d)` in the precision the scalar computes its tables in
(`Algebraic.binary64Tables`): those of `sinCosAt` in FloatLib's binary64, each rounded once into
the scalar (`ofBinary64`), or those of `sinCosAt` in the scalar itself, exact over `ℝ`. -/
def PositionalEncoding.sinCos (block pos i d : Nat) (base : Rat := 10000) : α × α :=
  if Algebraic.binary64Tables (α := α) then
    let θ := sinCosAt (α := FloatLib.Floats.Binary64) block pos i d base
    (ofBinary64 θ.1, ofBinary64 θ.2)
  else sinCosAt block pos i d base

omit [Storage α] in
/-- In a scalar that computes its tables in itself, `ℝ` among them, `sinCos` is `sinCosAt`. -/
theorem PositionalEncoding.sinCos_eq_sinCosAt (h : Algebraic.binary64Tables (α := α) = false)
    (block pos i d : Nat) (base : Rat) :
    sinCos (α := α) block pos i d base = sinCosAt block pos i d base := by
  simp [sinCos, h]

/-- The RoPE factors `(cos θ, sin θ)` of feature `j` of `d` at position `pos`, for the angle `θ`
of pair `j / 2` (`sinCos`), and `(1, 0)` at an unpaired last feature (`j` even and `j + 1 = d`),
which the rotation returns unchanged. -/
def PositionalEncoding.ropeFactors (block pos j d : Nat) (base : Rat := 10000) : α × α :=
  let θ : α × α := sinCos block pos (j / 2) d base
  (if j % 2 = 0 ∧ j + 1 = d then 1 else θ.2, if j % 2 = 0 ∧ j + 1 = d then 0 else θ.1)

end TorchLean

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- The sinusoidal positional encoding of shape `s`, positions along `dim` and features along
`featureDim`: feature `2 * i` is `sin θ` and feature `2 * i + 1` is `cos θ` for the angle
`θ(p + startPos, i; d)` of position `p` and feature extent `d`, formed with `block` and `base`
(`PositionalEncoding.sinCos`). -/
def sinusoidalPositionalEncoding (s : Shape) (dim featureDim : Fin s.rank)
    (_h : dim ≠ featureDim) (startPos : Nat := 0)
    (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    let j := (Shape.Coord.get c featureDim).val
    let θ : α × α := PositionalEncoding.sinCos block (startPos + (Shape.Coord.get c dim).val)
      (j / 2) (s.extent featureDim) base
    if j % 2 = 0 then θ.1 else θ.2

/-- The cosine factors of `rope` on shape `s`, positions along `dim` and features along
`featureDim`: the first component of `PositionalEncoding.ropeFactors`, `cos θ` at feature `j` for
the angle `θ` of pair `j / 2`, formed with `block` and `base`, and `1` at an unpaired last
feature. -/
def ropeCos (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.ropeFactors (α := α) block (startPos + (Shape.Coord.get c dim).val)
      (Shape.Coord.get c featureDim).val (s.extent featureDim) base).1

/-- The sine factors of `rope` on shape `s`, positions along `dim` and features along
`featureDim`: the second component of `PositionalEncoding.ropeFactors`, `sin θ` at feature `j`
for the angle `θ` of pair `j / 2`, formed with `block` and `base`, and `0` at an unpaired last
feature. -/
def ropeSin (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.ropeFactors (α := α) block (startPos + (Shape.Coord.get c dim).val)
      (Shape.Coord.get c featureDim).val (s.extent featureDim) base).2

/-- Rotary position embedding of `x`, positions along `dim` and feature pairs along `featureDim`:
the pair `(a, b)` becomes `(a * cos θ + (-b) * sin θ, b * cos θ + a * sin θ)` with the factors
`(cos θ, sin θ)` of `PositionalEncoding.ropeFactors`, read once per entry, and an unpaired last
feature is returned unchanged. -/
def rope {s : Shape} (x : Tensor α s) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    let j := Shape.Coord.get c featureDim
    let factors : α × α := PositionalEncoding.ropeFactors block
      (startPos + (Shape.Coord.get c dim).val) j.val (s.extent featureDim) base
    if j.val % 2 = 0 then
      if hNext : j.val + 1 < s.extent featureDim then
        x c * factors.1 + -x (Shape.Coord.update c featureDim ⟨j.val + 1, hNext⟩) * factors.2
      else x c
    else
      x c * factors.1 + x (Shape.Coord.update c featureDim
        ⟨j.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ 1) j.isLt⟩) * factors.2

end TorchLean.Tensor

/-! ## The tables, each angle once

The definitions above compute an entry from its position and pair alone, so a table of `n`
positions and `d` features evaluates `4 n d` sines and cosines and `2 n d` powers of the base. A
position enters through its low digits and its high digits, and there are at most `b` of the one
and `n / b + 2` of the other: `PositionalEncoding.sinCosColumn` computes the sine and cosine of
each once per pair, and the power of the base once per pair, and joins them at every position. The
pairs run in parallel. The `@[csimp]` theorems below prove the four definitions equal to the
functions that read these tables, at every scalar. -/

namespace TorchLean.PositionalEncoding

variable {α : Type} [Context α]

/-- The sine and cosine of `angle m i d base`, with `frequencyDenominator i d base` given. -/
def sinCosOver (denominator : α) (m i d : Nat) (base : Rat) : α × α :=
  let θ : α := Context.orFinite ((m : α) / Context.orFinite denominator fun _ => 0)
    fun _ => angle m i d base
  (MathFunctions.sin θ, MathFunctions.cos θ)

/-- `sinCosAt` at pair `i` and the `n` positions from `start` on, each distinct angle computed
once. -/
def sinCosColumn (block start n i d : Nat) (base : Rat) : Array (α × α) :=
  let b := 2 ^ Nat.log2 block
  let first := start / b
  let denominator : α := frequencyDenominator i d base
  let low := Array.ofFn fun l : Fin (min b n) => sinCosOver denominator ((start + l) % b) i d base
  let high := Array.ofFn fun q : Fin ((start + n) / b - first + 1) =>
    sinCosOver denominator ((first + q) * b) i d base
  Array.ofFn fun p : Fin n =>
    let x := high[(start + p) / b - first]'(by
      simpa only [high, Array.size_ofFn] using Nat.lt_succ_of_le
        (Nat.sub_le_sub_right (Nat.div_le_div_right (Nat.add_le_add_left p.isLt.le start)) first))
    let y := low[p.val % b]'(by
      simpa only [low, Array.size_ofFn] using Nat.lt_min.2
        ⟨Nat.mod_lt _ (Nat.two_pow_pos _), (Nat.mod_le _ _).trans_lt p.isLt⟩)
    (x.1 * y.2 + x.2 * y.1, x.2 * y.2 - x.1 * y.1)

/-- `sinCos` at every pair of `d` features and the `n` positions from `start` on, each pair in a
task of its own (`Task.spawn`). -/
def sinCosTable (block start n d : Nat) (base : Rat) : Array (Array (α × α)) :=
  let column (i : Nat) : Array (α × α) :=
    if Algebraic.binary64Tables (α := α) then
      (sinCosColumn (α := FloatLib.Floats.Binary64) block start n i d base).map fun θ =>
        (ofBinary64 θ.1, ofBinary64 θ.2)
    else sinCosColumn block start n i d base
  (Array.ofFn fun i : Fin ((d + 1) / 2) => Task.spawn fun _ => column i).map Task.get

/-- `sinCosTable` over the extents of the axes `dim` and `featureDim` of `s`, and no table where a
tensor of shape `s` has no entry to read it. -/
def tableOf (s : Shape) (dim featureDim : Fin s.rank) (block start : Nat) (base : Rat) :
    Array (Array (α × α)) :=
  if s.size = 0 then #[] else sinCosTable block start (s.extent dim) (s.extent featureDim) base

/-- A tensor with an entry `c` reads the whole table. -/
theorem tableOf_eq {s : Shape} (c : s.Coord) (dim featureDim : Fin s.rank) (block start : Nat)
    (base : Rat) :
    tableOf (α := α) s dim featureDim block start base =
      sinCosTable block start (s.extent dim) (s.extent featureDim) base :=
  ite_eq_right (Nat.ne_of_gt (Nat.zero_lt_of_lt (Shape.Coord.linearize c).isLt))

/-- `sinCos` at position `p` of pair `i`, read from its table. -/
def readTable (table : Array (Array (α × α))) (p i : Nat) : α × α :=
  (table.getD i #[]).getD p (0, 0)

/-- With the pair's denominator given, `sinCosOver` is the sine and cosine of `angle`. -/
theorem sinCosOver_eq (m i d : Nat) (base : Rat) :
    sinCosOver (α := α) (frequencyDenominator i d base) m i d base =
      (MathFunctions.sin (angle m i d base), MathFunctions.cos (angle m i d base)) := by
  have again (x : α) (f : Unit → α) :
      Context.orFinite x (fun _ => Context.orFinite x f) = Context.orFinite x f := by
    unfold Context.orFinite
    by_cases hx : Context.isFinite x = true
    · simp [hx]
    · by_cases hf : Context.isFinite (f ()) = true <;> simp [hx, hf]
  have h : Context.orFinite ((m : α) / Context.orFinite (frequencyDenominator i d base) fun _ => 0)
      (fun _ => angle m i d base) = angle m i d base := again _ _
  simp only [sinCosOver, h]

/-- The column of pair `i` is `sinCosAt` at each of its positions. -/
theorem sinCosColumn_eq (block start n i d : Nat) (base : Rat) :
    sinCosColumn (α := α) block start n i d base =
      Array.ofFn fun p : Fin n => sinCosAt block (start + p) i d base := by
  unfold sinCosColumn
  refine congrArg Array.ofFn (funext fun p => ?_)
  have hle : start / 2 ^ Nat.log2 block ≤ (start + p) / 2 ^ Nat.log2 block :=
    Nat.div_le_div_right (Nat.le_add_right _ _)
  have hhigh : (start / 2 ^ Nat.log2 block +
      ((start + p) / 2 ^ Nat.log2 block - start / 2 ^ Nat.log2 block)) * 2 ^ Nat.log2 block =
      start + p - (start + p) % 2 ^ Nat.log2 block := by
    rw [Nat.add_sub_cancel' hle, Nat.div_mul_self_eq_mod_sub_self]
  simp only [sinCosAt, Array.getElem_ofFn, sinCosOver_eq, hhigh, Nat.add_mod_mod]

/-- The table holds `sinCos` at every position and pair. -/
theorem readTable_sinCosTable (block start : Nat) {n d : Nat} (base : Rat) (p : Fin n)
    (j : Fin d) :
    readTable (sinCosTable (α := α) block start n d base) p (j / 2) =
      sinCos block (start + p) (j / 2) d base := by
  have h : j.val / 2 < (d + 1) / 2 := by omega
  by_cases ht : Algebraic.binary64Tables (α := α) = true <;>
    simp [readTable, sinCosTable, sinCos, sinCosColumn_eq, Task.spawn, Array.getD, h, ht]

/-- `ropeFactors` at feature `j` of `d`, read from a table of `sinCos`. -/
def readFactors (table : Array (Array (α × α))) (p j d : Nat) : α × α :=
  if j % 2 = 0 ∧ j + 1 = d then (1, 0) else
    let θ := readTable table p (j / 2)
    (θ.2, θ.1)

/-- The factors read from the table are `ropeFactors`. -/
theorem readFactors_sinCosTable (block start : Nat) {n d : Nat} (base : Rat) (p : Fin n)
    (j : Fin d) :
    readFactors (sinCosTable (α := α) block start n d base) p j d =
      ropeFactors block (start + p) j d base := by
  rw [readFactors, ropeFactors, readTable_sinCosTable]
  split <;> rfl

end TorchLean.PositionalEncoding

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- `sinusoidalPositionalEncoding` from one table. -/
def sinusoidalPositionalEncodingFast (s : Shape) (dim featureDim : Fin s.rank)
    (_h : dim ≠ featureDim) (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) :
    Tensor α s :=
  let table := PositionalEncoding.tableOf (α := α) s dim featureDim block startPos base
  Tensor.ofCoordFn fun c =>
    let j := Shape.Coord.get c featureDim
    let θ := PositionalEncoding.readTable table (Shape.Coord.get c dim) (j / 2)
    if j.val % 2 = 0 then θ.1 else θ.2

/-- `ropeCos` from one table. -/
def ropeCosFast (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  let table := PositionalEncoding.tableOf (α := α) s dim featureDim block startPos base
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.readFactors table (Shape.Coord.get c dim) (Shape.Coord.get c featureDim)
      (s.extent featureDim)).1

/-- `ropeSin` from one table. -/
def ropeSinFast (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  let table := PositionalEncoding.tableOf (α := α) s dim featureDim block startPos base
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.readFactors table (Shape.Coord.get c dim) (Shape.Coord.get c featureDim)
      (s.extent featureDim)).2

/-- `rope` with the factors of one table. -/
def ropeFast {s : Shape} (x : Tensor α s) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  let table := PositionalEncoding.tableOf (α := α) s dim featureDim block startPos base
  Tensor.ofCoordFn fun c =>
    let j := Shape.Coord.get c featureDim
    let factors := PositionalEncoding.readFactors table (Shape.Coord.get c dim) j
      (s.extent featureDim)
    if j.val % 2 = 0 then
      if hNext : j.val + 1 < s.extent featureDim then
        x c * factors.1 + -x (Shape.Coord.update c featureDim ⟨j.val + 1, hNext⟩) * factors.2
      else x c
    else
      x c * factors.1 + x (Shape.Coord.update c featureDim
        ⟨j.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ 1) j.isLt⟩) * factors.2

/-- The encoding read from one table is `sinusoidalPositionalEncoding`, at every scalar. -/
@[csimp] theorem sinusoidalPositionalEncoding_eq_sinusoidalPositionalEncodingFast :
    @sinusoidalPositionalEncoding = @sinusoidalPositionalEncodingFast := by
  funext α _ _ s dim featureDim h startPos block base
  unfold sinusoidalPositionalEncoding sinusoidalPositionalEncodingFast
  refine congrArg Tensor.ofCoordFn (funext fun c => ?_)
  simp only [PositionalEncoding.tableOf_eq c, PositionalEncoding.readTable_sinCosTable]

/-- The cosines read from one table are `ropeCos`, at every scalar. -/
@[csimp] theorem ropeCos_eq_ropeCosFast : @ropeCos = @ropeCosFast := by
  funext α _ _ s dim featureDim h startPos block base
  unfold ropeCos ropeCosFast
  refine congrArg Tensor.ofCoordFn (funext fun c => ?_)
  simp only [PositionalEncoding.tableOf_eq c, PositionalEncoding.readFactors_sinCosTable]

/-- The sines read from one table are `ropeSin`, at every scalar. -/
@[csimp] theorem ropeSin_eq_ropeSinFast : @ropeSin = @ropeSinFast := by
  funext α _ _ s dim featureDim h startPos block base
  unfold ropeSin ropeSinFast
  refine congrArg Tensor.ofCoordFn (funext fun c => ?_)
  simp only [PositionalEncoding.tableOf_eq c, PositionalEncoding.readFactors_sinCosTable]

/-- The rotation by the factors of one table is `rope`, at every scalar. -/
@[csimp] theorem rope_eq_ropeFast : @rope = @ropeFast := by
  funext α _ _ s x dim featureDim h startPos block base
  unfold rope ropeFast
  refine congrArg Tensor.ofCoordFn (funext fun c => ?_)
  simp only [PositionalEncoding.tableOf_eq c, PositionalEncoding.readFactors_sinCosTable]

end TorchLean.Tensor
