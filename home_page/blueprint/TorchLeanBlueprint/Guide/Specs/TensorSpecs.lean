import VersoManual
import TorchLeanBlueprint.Roles

open Verso.Genre Manual

/-! Guide page: specs of tensor computations: sums in any order and pinned, mixed precision,
formats given by their Lean definitions, and tie rules. -/

#doc (Manual) "Specs of Tensor Computations" =>
%%%
tag := "specs-tensors"
file := "Specs-of-Tensor-Computations"
%%%

# Sums in Any Order, and Pinned
%%%
tag := "specs-tensors-orders"
%%%

Frameworks fix no order for a sum, and in floating point the order changes the result. A spec can
leave it free and still say something about every order: here a contraction of two binary32
inputs followed by a sum of each row, `einsum x, w "i j, j k -> i k"` and then
`reduce y "i k -> i" by sum`. The point of this example is the order, so it sets `sum_order`:

```specSource "TorchLeanSpecExamples/Contraction.lean"
/-- TorchLean's arithmetic, the order of every sum free, partial sums in binary32. -/
spec AnyOrder extends strict where
  sum_order = any
  accumulate = binary32

/-- `AnyOrder`, every sum added pairwise. -/
spec Pinned extends AnyOrder where
  sum_order = pairwise

/-- `AnyOrder`, with the contraction and the row sums within their family bounds. -/
spec Bounded extends AnyOrder where
  for every contract, sum: require sums_within_family_bound

/-- **In every order, each sum is within its family bound.** -/
theorem scores_bounded : scores meets Bounded := by spec_auto

/-- **Every run `Pinned` allows, `AnyOrder` allows.** -/
theorem pinned_refines :
    Refines Eq Eq (Pinned.completed scores) (AnyOrder.completed scores) := by
  spec_auto
```

`scores_bounded` holds in every order: each sum is within its family bound, the bound that every
order of an `n`-term sum meets, `((1 + u)^n - 1)` times the sum of the magnitudes of its terms in a
format of unit roundoff `u`. `pinned_refines` says that every run `Pinned` allows, `AnyOrder`
allows too. The converse fails, and a run shows it. On `x` with rows `1, 2^24, 1, -2^24, 1, 1, 1, 1`
and `w` of ones, each dot product is `4` in the left fold and `5` pairwise. TorchLean's evaluator
adds in the left fold, so its record is allowed by `AnyOrder` and rejected by `Pinned`, and the
record of a pairwise run with its witness is allowed by both. The file checks these records with
`checkRecord` when it is built.

# Mixed Precision
%%%
tag := "specs-tensors-mixed"
%%%

A chain of two matrix products stores everything in bfloat16. Its specs differ only in the format
of the partial sums:

```specSource "TorchLeanSpecExamples/MixedPrecision.lean"
/-- bfloat16 storage, binary32 partial sums in the matrix products. -/
spec Mixed where
  dtype = bfloat16
  for every matmul: accumulate = binary32

/-- bfloat16 storage, bfloat16 partial sums. -/
spec Narrow where
  dtype = bfloat16
  for every matmul: accumulate = bfloat16

/-- bfloat16 storage, partial sums in binary32 or bfloat16. -/
spec Either where
  dtype = bfloat16
  for every matmul: accumulate = binary32 or bfloat16

/-- **Float32 partial sums are one of the choices `Either` allows.** -/
theorem mixed_either : Refines Eq Eq (Mixed.completed chain) (Either.completed chain) := by
  spec_auto
```

`spec_auto` compares the formats each `dtype` and `accumulate` line names, so both `Mixed` and
`Narrow` refine `Either`. With bfloat16 partial sums the file also proves each product within its
family bound (`narrow_bounded`). TorchLean proves that bound only for partial sums in the result's
format, so `Mixed` has no bound here, and `run` and `check` refuse its `accumulate` line, since
they keep every partial sum in the step's own format.

# Formats by Their Lean Definitions
%%%
tag := "specs-tensors-formats"
%%%

A format is any Lean definition of one. `float33` is IEEE 754's binary format with one more
fraction bit than float32, and `nf4` is QLoRA's four-bit codebook as a FloatLib `Table`:

```specSource "TorchLeanSpecExamples/Formats.lean"
/-- IEEE 754's binary format with an eight-bit exponent and 24 fraction bits. -/
def float33 : FloatFormat := .ieee 8 24

/-- TorchLean's arithmetic, the products stored in float33. -/
spec Wider extends strict where
  for every mul: dtype = float33

/-- **NF4 as a FloatLib table**: a word per code, its value and its sign. -/
def nf4 : FloatLib.Numerics.Refine.Table where
  words := nf4Values.map fun v => (.finite v, decide (v < 0))
  nonempty := by decide +kernel
  zero_mem := by decide +kernel

/-- Values stored in NF4. -/
spec Stored where
  dtype = nf4

/-- **binary32 holds every value NF4 holds**, at every layout. -/
theorem float32_holds_nf4 :
    (Format.binary `binary32 .binary32).Includes (Format.words `nf4 nf4.arithmetic) := by
  have hv : ∀ w : nf4.Word, nf4.value w = .finite (nf4Values.getD w.val 0) := by
    decide +kernel
  intro L x hx i
  obtain ⟨w, q, hw, hq⟩ := hx i
  have hq' : q = nf4Values.getD w.val 0 := by
    have : (NumericalValue.finite q : NumericalValue ℚ) = .finite (nf4Values.getD w.val 0) :=
      hw.symm.trans (hv w)
    exact NumericalValue.finite.inj this
  exact ⟨_, q, hq' ▸ codes_float32 ⟨w.val, by simpa [nf4, nf4Values] using w.isLt⟩, hq⟩
```

`run dot under Wider on lean` computes the products in float33, between conversions from and to
float32. CUDA computes float32 and float64 only, so it refuses `Wider` before anything runs. On
FloatLib's own target a program computes in the codebook's arithmetic, and FloatLib's search finds
a multiply-add of codes where rounding to nearest and rounding toward zero differ
(`nearest_not_towardZero`).

# Ties in Sort and Topk
%%%
tag := "specs-tensors-ties"
%%%

TorchLean's sort keeps tied entries in input order, and its topk keeps the tied entries of lower
index, at every shape, axis and direction:

```specSource "TorchLeanSpecExamples/SortTopK.lean"
/-- **A sort keeps ties in input order**, over the reals, at every shape, axis and direction. -/
theorem sort_ties {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank) (descending : Bool)
    (c : s.Coord) {p q : Fin (s.extent dim)} (hpq : p < q)
    (htie : (sort x dim descending).1 (Shape.Coord.update c dim p) =
      (sort x dim descending).1 (Shape.Coord.update c dim q)) :
    (sort x dim descending).2 (Shape.Coord.update c dim p) <
      (sort x dim descending).2 (Shape.Coord.update c dim q) :=
  sort_snd_lt_of_tie x dim descending c id (fun _ => by simp) (fun _ _ => Iff.rfl) hpq htie

/-- **A topk keeps the tied entries of lower index**, over the reals: two kept positions with equal
values hold their indices in input order. -/
theorem topk_ties {s : Shape} (x : Tensor ℝ s) (k : Nat) (dim : Fin s.rank)
    (h : k ≤ s.extent dim) (largest : Bool) (c : s.Coord) {p q : Fin k} (hpq : p < q)
    (htie : (topk x k dim h largest).1 (Shape.prefixCoord s dim k c p) =
      (topk x k dim h largest).1 (Shape.prefixCoord s dim k c q)) :
    (topk x k dim h largest).2 (Shape.prefixCoord s dim k c p) <
      (topk x k dim h largest).2 (Shape.prefixCoord s dim k c q) :=
  topk_snd_lt_of_tie x k dim h largest c id (fun _ => by simp) (fun _ _ => Iff.rfl) hpq htie
```

JAX's `top_k` and PyTorch's stable `sort` break ties the same way. The file checks two captures
that TorchLean's importers recorded against `strict`, and the JAX one with its two tied indices
swapped is rejected: a run that breaks a tie otherwise is one no spec allows.
