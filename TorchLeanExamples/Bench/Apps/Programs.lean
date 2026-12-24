/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional
public import TorchLean.NN.Functional.Graph
public import TorchLean.NN.Functional.Fourier

/-!
# Scientific and numerical programs on TorchLean's tensors (`bench_apps`)

Ten computations outside machine learning, each written once with TorchLean's tensor operations
(`nn.functional` and the registered operators through `Ops.apply`), for every scalar type and every
interpreter: the same definition runs on a CPU session, on a CUDA session, under the pure
interpreter or into a typed graph. `TorchLeanExamples.Bench.Apps.Main` runs them on the CPU and on
CUDA at binary32, and `scripts/bench/apps.py` runs the same algorithms in PyTorch and NumPy.

* `heatSteps`: explicit Euler steps of the two-dimensional heat equation on an `n × n` grid with
  zero boundary values, the five-point stencil written with shifted copies of the grid.
* `nbodyStep`: one step of the softened all-pairs gravitational `N`-body problem (semi-implicit
  Euler), the pairwise differences as broadcasts.
* `gemm` and `bmm`: one matrix product and one batched matrix product.
* `sumAndScan`: the sum and the cumulative sum of a long vector.
* `sortAndTopk`: a stable sort of a long vector and its `k` largest entries.
* `pagerank`: power iterations of PageRank on an edge list, by gather and scatter-add along the
  edges (`nn.functional.propagate`), with no dense adjacency.
* `blur`: a depthwise two-dimensional convolution of a multi-channel image with a fixed kernel.
* `monteCarloPi`: the mean of `4 / (1 + u²)` over uniform draws `u`, which estimates `π`.
* `spectrum`: the real Fourier transform of a batch of signals.

The dense solve of `bench_apps` (`Tensor.solveRidge`) has no registered operator, so it runs on the
host tensor type only, in `TorchLeanExamples.Bench.Apps.Main`.

Shapes are runtime numbers here, so where an operator's result shape is a computed expression the
programs view it at the shape it equals with `recast`, which checks the equality when it runs.
-/

@[expose] public section

open TorchLean

namespace TorchLeanExamples.Bench.Apps

open nn.functional Ops

variable {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- `x` at the shape `t`, which must be its own shape: the shapes are compared when the program
runs, and a difference is a failure of the interpreter. -/
def recast {s : Shape} (t : Shape) (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) t) :=
  if h : s = t then pure (Ref.cast h x)
  else do
    Ops.fail (m := m) (α := α) s!"bench_apps: a value of shape {s} where {t} was expected"
    Ops.const (m := m) (α := α) (Tensor.zeros t)

/-- `x` viewed at the shape `t` of the same number of entries (one `Op.reshape`). -/
def view {s : Shape} (t : Shape) (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) t) :=
  if h : s.size = t.size then Ops.apply (m := m) (α := α) (Op.reshape h) (x, ())
  else do
    Ops.fail (m := m) (α := α) s!"bench_apps: no view of shape {s} at {t}"
    Ops.const (m := m) (α := α) (Tensor.zeros t)

/-! ## The heat equation -/

/-- The grid moved one row down along axis `0` (row `i` holds row `i - 1`), with a zero row
shifted in at the top: `torch.cat([zeros(1, n), u[:-1]], 0)`. With `up := false` it moves one row
up (`torch.cat([u[1:], zeros(1, n)], 0)`). -/
def shiftRows {r c : Nat} (u : Ref (m := m) (α := α) [r, c]) (up : Bool) :
    m (Ref (m := m) (α := α) [r, c]) := do
  if h : 0 < r then
    let zero ← full (m := m) (α := α) [1, c] 0
    let rest ← narrow (m := m) (α := α) u ⟨0, by simp⟩ (if up then 1 else 0) (r - 1)
      (by simp only [Shape.extent]; split <;> simp; omega)
    let rest ← recast [r - 1, c] rest
    if up then
      recast [r, c] (← catAfter (m := m) (α := α) (lead := []) (tail := [c]) rest zero)
    else
      recast [r, c] (← catAfter (m := m) (α := α) (lead := []) (tail := [c]) zero rest)
  else pure u

/-- The grid moved one column right along axis `1` (column `j` holds column `j - 1`), a zero column
shifted in at the left, or one column left with `left := true`. -/
def shiftColumns {r c : Nat} (u : Ref (m := m) (α := α) [r, c]) (left : Bool) :
    m (Ref (m := m) (α := α) [r, c]) := do
  if h : 0 < c then
    let zero ← full (m := m) (α := α) [r, 1] 0
    let rest ← narrowAfter (m := m) (α := α) (lead := [r]) (tail := []) (n := c)
      (← recast ([r] ++ Shape.dim c []) u) (if left then 1 else 0) (c - 1)
      (by split <;> omega)
    if left then
      recast [r, c] (← catAfter (m := m) (α := α) (lead := [r]) (tail := [])
        rest (← recast ([r] ++ Shape.dim 1 []) zero))
    else
      recast [r, c] (← catAfter (m := m) (α := α) (lead := [r]) (tail := [])
        (← recast ([r] ++ Shape.dim 1 []) zero) rest)
  else pure u

/-- `steps` explicit Euler steps of `∂u/∂t = Δu` on an `n × n` grid with the value zero outside
it: `u ← u + r (u↑ + u↓ + u← + u→ - 4u)` with `r = Δt / h²` (stable for `r ≤ 1/4`). -/
def heatSteps {n : Nat} (steps : Nat) (r : α) (u : Ref (m := m) (α := α) [n, n]) :
    m (Ref (m := m) (α := α) [n, n]) := do
  let mut u := u
  for _ in [0:steps] do
    let neighbors ← add (m := m) (α := α)
      (← add (m := m) (α := α) (← shiftRows u false) (← shiftRows u true))
      (← add (m := m) (α := α) (← shiftColumns u false) (← shiftColumns u true))
    let laplacian ← sub (m := m) (α := α) neighbors (← scale (m := m) (α := α) u 4)
    u ← add (m := m) (α := α) u (← scale (m := m) (α := α) laplacian r)
  pure u

/-! ## The `N`-body problem -/

/-- One semi-implicit Euler step of `N` bodies under softened gravity (`G = 1`): with
`d_ij = x_j - x_i`, the acceleration of body `i` is `Σ_j m_j d_ij / (|d_ij|² + ε)^{3/2}`, then
`v ← v + Δt a` and `x ← x + Δt v`. Returns the new positions and velocities. -/
def nbodyStep {N : Nat} (dt eps : α) (x v : Ref (m := m) (α := α) [N, 3])
    (mass : Ref (m := m) (α := α) [N]) :
    m (Ref (m := m) (α := α) [N, 3] × Ref (m := m) (α := α) [N, 3]) := do
  -- `x[None, :, :] - x[:, None, :]`
  let xj : Ref (m := m) (α := α) [N, N, 3] ← broadcastTo (m := m) (α := α) x
  let xi : Ref (m := m) (α := α) [N, N, 3] ←
    broadcastTo (m := m) (α := α) (← view (m := m) (α := α) [N, 1, 3] x)
  let d ← sub (m := m) (α := α) xj xi
  let r2 ← recast [N, N] (← sum (m := m) (α := α) (← square (m := m) (α := α) d)
    (some [⟨2, by simp [Shape.rank]⟩]))
  let softened ← shift (m := m) (α := α) r2 eps
  -- `1 / √r²` as two operators: `Op.rsqrt` has no CUDA entry.
  let inv ← Ops.apply (m := m) (α := α) (Op.reciprocal (s := [N, N]))
    ((← Ops.apply (m := m) (α := α) (Op.sqrt (s := [N, N]) Tensor.SqrtPolicy.unclamped)
      (softened, ())), ())
  let inv3 ← mul (m := m) (α := α) (← mul (m := m) (α := α) inv inv) inv
  let w ← mul (m := m) (α := α) inv3
    (← broadcastTo (m := m) (α := α) (s := [N]) (t := [N, N]) mass)
  let w3 : Ref (m := m) (α := α) [N, N, 3] ←
    broadcastTo (m := m) (α := α) (← view (m := m) (α := α) [N, N, 1] w)
  let a ← recast [N, 3] (← sum (m := m) (α := α) (← mul (m := m) (α := α) d w3)
    (some [⟨1, by simp [Shape.rank]⟩]))
  let v ← add (m := m) (α := α) v (← scale (m := m) (α := α) a dt)
  let x ← add (m := m) (α := α) x (← scale (m := m) (α := α) v dt)
  pure (x, v)

/-! ## Dense linear algebra -/

/-- The matrix product `a @ b` (`nn.functional.matmul`). -/
def gemm {p q r : Nat} (a : Ref (m := m) (α := α) [p, q]) (b : Ref (m := m) (α := α) [q, r]) :
    m (Ref (m := m) (α := α) [p, r]) :=
  matmul (m := m) (α := α) (batchA := []) (batchB := []) a b

/-- The batched matrix product `a @ b` of `batch` pairs (`torch.bmm`, `nn.functional.matmul`). -/
def bmm {batch p q r : Nat} (a : Ref (m := m) (α := α) [batch, p, q])
    (b : Ref (m := m) (α := α) [batch, q, r]) : m (Ref (m := m) (α := α) [batch, p, r]) :=
  matmul (m := m) (α := α) (batchA := [batch]) (batchB := [batch]) a b

/-! ## Reductions, scans, sorting -/

/-- The sum of `x` and its cumulative sum. -/
def sumAndScan {n : Nat} (x : Ref (m := m) (α := α) [n]) :
    m (Ref (m := m) (α := α) Shape.scalar × Ref (m := m) (α := α) [n]) := do
  let total ← sum (m := m) (α := α) x
  let scan ← cumsum (m := m) (α := α) x ⟨0, by simp [Shape.rank]⟩
  pure (total, scan)

/-- `x` sorted ascending (stable) and its `k` largest entries, largest first. -/
def sortAndTopk {n : Nat} (k : Nat) (hk : k ≤ n) (x : Ref (m := m) (α := α) [n]) :
    m (Ref (m := m) (α := α) [n] × Ref (m := m) (α := α) [k]) := do
  let sorted := (← sort (m := m) (α := α) x (⟨0, by simp [Shape.rank]⟩ : Fin (Shape.rank [n]))).1
  let top ← Ops.apply (m := m) (α := α)
    (Op.topk (s := [n]) k ⟨0, by simp [Shape.rank]⟩ (by simpa [Shape.extent] using hk)) (x, ())
  pure (sorted, ← recast [k] top)

/-! ## PageRank -/

/-- `iterations` power iterations of PageRank with damping `d` (`damping`) on the graph `g` of `n`
nodes, from `rank`: `r ← t + d · Σ_{j → i} r_j / outdeg_j` with `t = (1 - d) / n` (`teleport`),
the sum along the edges by `propagate` (gather at the sources, scatter-add at the targets).
`inverseDegree` holds `1 / outdeg_j` (every node of the benchmark graphs has an outgoing edge). -/
def pagerank {n : Nat} (g : nn.Graph n) (iterations : Nat) (damping teleport : α)
    (rank inverseDegree : Ref (m := m) (α := α) [n, 1]) : m (Ref (m := m) (α := α) [n, 1]) := do
  let mut r := rank
  for _ in [0:iterations] do
    let share ← mul (m := m) (α := α) r inverseDegree
    let incoming ← propagate (m := m) (α := α) g share none
    r ← affine (m := m) (α := α) incoming damping teleport
  pure r

/-! ## Image filtering -/

/-- The image `[channels, height, width]` convolved with the kernel `[channels, 1, k, k]`, each
channel by its own kernel (`groups = channels`), zero padding `k / 2` on every side
(`torch.nn.functional.conv2d(image, kernel, padding=k // 2, groups=channels)`). -/
def blur {c h w k : Nat} (image : Ref (m := m) (α := α) [c, h, w])
    (kernel : Ref (m := m) (α := α) [c, 1, k, k]) : m (Ref (m := m) (α := α) [c, h, w]) := do
  let window : Shape.Window 2 := { kernel := ![k, k], padLow := ![k / 2, k / 2] }
  let spatial : Tensor Nat [2] := Tensor.ofFn ![h, w]
  if valid : (Shape.ConvDims.channelsFirst (n := 1) (c := c) (o := c) (i := 1)
      (spatial := spatial.to (List Nat)) (kernel := List.ofFn window.kernel) (by simp)).Valid
      (fun j => window.stride (Fin.cast (by simp) j)) (fun _ => 1)
      (fun j => window.dilation (Fin.cast (by simp) j)) c 1 then
    let y ← conv (m := m) (α := α) (leadingShape := []) (inC := c) (outC := c) (kernelIn := 1)
      (inSpatial := spatial) window
      (← recast ([] ++ (c :: spatial.to (List Nat))) image)
      (← recast (c :: 1 :: List.ofFn window.kernel) kernel) none c valid
    recast [c, h, w] y
  else do
    Ops.fail (m := m) (α := α)
      s!"bench_apps: blur: no convolution of {c} channels of {h} x {w} by {k} x {k}"
    Ops.const (m := m) (α := α) (Tensor.zeros [c, h, w])

/-! ## Monte Carlo -/

/-- The mean of `4 / (1 + u²)` over `n` uniform draws `u` in `[0, 1)` under `seed`, an estimate of
`π = ∫₀¹ 4 / (1 + u²) du` with standard deviation about `0.642 / √n`. -/
def monteCarloPi (n seed : Nat) : m (Ref (m := m) (α := α) Shape.scalar) := do
  let u ← Ops.applyRandom (m := m) (α := α) (.rand (s := [n])) seed ()
  let f ← scale (m := m) (α := α) (← Ops.apply (m := m) (α := α) (Op.reciprocal (s := [n]))
    ((← shift (m := m) (α := α) (← square (m := m) (α := α) u) 1), ())) 4
  mean (m := m) (α := α) f

/-! ## Spectra -/

/-- The real Fourier transform of each of the `batch` signals of length `n`: `n / 2 + 1` bins of
(real, imaginary) parts (`torch.fft.rfft(x)` as `torch.view_as_real`). -/
def spectrum {batch n : Nat} (hn : 0 < n) (x : Ref (m := m) (α := α) [batch, n]) :
    m (Ref (m := m) (α := α) [batch, n / 2 + 1, 2]) :=
  rfft (m := m) (α := α) (batch := [batch]) hn x

end TorchLeanExamples.Bench.Apps
