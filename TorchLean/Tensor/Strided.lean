/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.List.GetD
public import TorchLean.Tensor.ArgMax
public import TorchLean.Tensor.Movement.Positions

/-!
# Strided offsets and the flat scan

A row-major tensor stores the entry at a coordinate at the flat offset `∑ d, c d * stride d`
(`Shape.Coord.linearize_val_eq_sum`). The compiled paths of the contraction, window and scan
families read their operands at such offsets, computed from flat indices and tables, and never
build a coordinate per read. This module holds what they share.

* `Shape.Coord.linearize_update` is the incremental update of a flat offset: moving the index along
  `d` to `j` moves the offset by `j * stride d` from the start of the fiber.
  `Shape.Coord.val_get_eq_div_mod` (in `TorchLean.Tensor.Stride`) reads an index back from the
  offset.
* `Shape.strideWeights c w` (in `TorchLean.Tensor.Stride`) lists the strides of `c` with a weight
  per axis, so that `Shape.weightedIndex` sends a flat index of `c` to `∑ q, index q * w[q]`.
  `weightedIndex_div_div`, `weightedIndex_div_mod` and `weightedIndex_mod` read the parts of a flat
  index of `a ++ b ++ c` the same way, with no coordinate built.
* `Tensor.getFlatOr x size hsize default i` is the entry at the flat index `i`, or `default` past
  the end, against a size computed once by the caller (`getFlatOr_linearize`).
* `Tensor.stridedScan s dim start step` is the flat scan of a tensor of shape `s` along `dim`: the
  entry at a coordinate folds `step` over the indices `0, ..., c dim` of its fiber, from
  `start base`, where `base` is the flat offset of the fiber's first entry (`stridedScan_apply`). It
  writes the entries in row-major order and reads the previous entry of the same fiber from the
  output, one step per entry (`Strided.scanLoop`, proved by `Strided.toArray_scanLoop` for every
  step and start value). `stridedScan_fold_apply` and `stridedScan_select_apply` are the two
  instances the cumulative operators use: a prefix fold of the entries, and a running selection of
  a flat offset.
-/

@[expose] public section

namespace TorchLean.Shape

namespace Coord

/-- Moving the index along `d` to `j` moves the flat offset by `j * stride d` from the start of the
fiber, the offset with index `0` along `d`. -/
theorem linearize_update {s : Shape} (c : s.Coord) (d : Fin s.rank) (j : Fin (s.extent d)) :
    (linearize (c.update d j)).val = (linearize c).val - (get c d).val * s.stride d +
      j.val * s.stride d := by
  have hsum : ∀ (j : Fin (s.extent d)),
      (linearize (c.update d j)).val + (get c d).val * s.stride d =
        (linearize c).val + j.val * s.stride d := by
    intro j
    rw [linearize_val_eq_sum, linearize_val_eq_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ d),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ d)]
    have hrest : ∑ x ∈ Finset.univ.erase d, (get (c.update d j) x).val * s.stride x =
        ∑ x ∈ Finset.univ.erase d, (get c x).val * s.stride x :=
      Finset.sum_congr rfl fun x hx => by rw [get_update_of_ne _ _ (Finset.ne_of_mem_erase hx)]
    rw [hrest, get_update_self]
    omega
  have hle : (get c d).val * s.stride d ≤ (linearize c).val := by
    have := hsum ⟨0, Nat.zero_lt_of_lt (get c d).isLt⟩
    simp only [Nat.zero_mul, Nat.add_zero] at this
    omega
  have := hsum j
  omega

end Coord

/-- At the flat index of `c`, the coordinate of the leading shape `l` of `l ++ m` has the leading
indices of `c`. -/
theorem index_unlinearize_div {l m : Shape} (c : Coord (l ++ m)) {k : Nat} (hk : k < l.length) :
    Coord.index (Coord.unlinearize (s := l)
      ⟨(Coord.linearize c).val / Shape.size m, div_size_lt (Coord.linearize c).isLt⟩) k =
      Coord.index c k := by
  have h := Coord.appendEquiv_unlinearize l m (Coord.linearize c)
  rw [Coord.unlinearize_linearize] at h
  have := Coord.index_appendEquiv_fst l m c k hk
  rwa [h] at this

/-- At the flat index of `c`, the coordinate of the trailing shape `m` of `l ++ m` has the
trailing indices of `c`. -/
theorem index_unlinearize_mod {l m : Shape} (c : Coord (l ++ m)) (k : Nat) :
    Coord.index (Coord.unlinearize (s := m)
      ⟨(Coord.linearize c).val % Shape.size m, mod_size_lt (Coord.linearize c).isLt⟩) k =
      Coord.index c (k + l.length) := by
  have h := Coord.appendEquiv_unlinearize l m (Coord.linearize c)
  rw [Coord.unlinearize_linearize] at h
  have := Coord.index_appendEquiv_snd l m c k
  rwa [h] at this

/-- The weighted index of the leading part of a flat index of `l ++ m`. -/
theorem weightedIndex_div (l m : Shape) (c : Coord (l ++ m)) (w : List Nat) :
    weightedIndex (l.strideWeights w) ((Coord.linearize c).val / Shape.size m) =
      ∑ q ∈ Finset.range l.length, Coord.index c q * w.getD q 0 := by
  rw [weightedIndex_strideWeights l w
    ⟨(Coord.linearize c).val / Shape.size m, div_size_lt (Coord.linearize c).isLt⟩]
  exact Finset.sum_congr rfl fun q hq => by
    rw [index_unlinearize_div c (Finset.mem_range.mp hq)]

/-- The weighted index of the trailing part of a flat index of a coordinate of `u = l ++ m`. -/
theorem weightedIndex_mod (l m : Shape) {u : Shape} (c : Coord u) (hu : u = l ++ m)
    (w : List Nat) :
    weightedIndex (m.strideWeights w) ((Coord.linearize c).val % Shape.size m) =
      ∑ q ∈ Finset.range m.length, Coord.index c (l.length + q) * w.getD q 0 := by
  subst hu
  rw [weightedIndex_strideWeights m w
    ⟨(Coord.linearize c).val % Shape.size m, mod_size_lt (Coord.linearize c).isLt⟩]
  exact Finset.sum_congr rfl fun q _ => by rw [index_unlinearize_mod c, Nat.add_comm]

/-- The weighted index of the outer part of a flat index of a coordinate of `u = a ++ b ++ c`. -/
theorem weightedIndex_div_div (a b c : Shape) {u : Shape} (o : Coord u) (hu : u = a ++ b ++ c)
    (w : List Nat) :
    weightedIndex (a.strideWeights w) ((Coord.linearize o).val / Shape.size c / Shape.size b) =
      ∑ q ∈ Finset.range a.length, Coord.index o q * w.getD q 0 := by
  subst hu
  let lead : Coord (a ++ b) := Coord.unlinearize
    ⟨(Coord.linearize o).val / Shape.size c, div_size_lt (Coord.linearize o).isLt⟩
  have hlead : (Coord.linearize lead).val = (Coord.linearize o).val / Shape.size c := by
    simp [lead]
  rw [← hlead, weightedIndex_div a b lead w]
  refine Finset.sum_congr rfl fun q hq => ?_
  have hq' := Finset.mem_range.mp hq
  rw [show Coord.index lead q = Coord.index o q from
    index_unlinearize_div (l := a ++ b) (m := c) o (by rw [List.length_append]; omega)]

/-- The weighted index of the middle part of a flat index of a coordinate of `u = a ++ b ++ c`. -/
theorem weightedIndex_div_mod (a b c : Shape) {u : Shape} (o : Coord u) (hu : u = a ++ b ++ c)
    (w : List Nat) :
    weightedIndex (b.strideWeights w) ((Coord.linearize o).val / Shape.size c % Shape.size b) =
      ∑ q ∈ Finset.range b.length, Coord.index o (a.length + q) * w.getD q 0 := by
  subst hu
  let lead : Coord (a ++ b) := Coord.unlinearize
    ⟨(Coord.linearize o).val / Shape.size c, div_size_lt (Coord.linearize o).isLt⟩
  have hlead : (Coord.linearize lead).val = (Coord.linearize o).val / Shape.size c := by
    simp [lead]
  rw [← hlead, weightedIndex_mod a b lead rfl w]
  refine Finset.sum_congr rfl fun q hq => ?_
  have hq' := Finset.mem_range.mp hq
  rw [show Coord.index lead (a.length + q) = Coord.index o (a.length + q) from
    index_unlinearize_div (l := a ++ b) (m := c) o (by rw [List.length_append]; omega)]

end TorchLean.Shape

namespace TorchLean.Strided

universe u

/-- The remainder one step later. -/
private theorem succ_mod {a n : Nat} (hn : 0 < n) :
    (a + 1) % n = if a % n + 1 = n then 0 else a % n + 1 := by
  have h1 := Nat.mod_lt a hn
  have h2 := Nat.div_add_mod a n
  split_ifs with h
  · rw [show a + 1 = n * (a / n + 1) by rw [Nat.mul_add, Nat.mul_one]; omega, Nat.mul_mod_right]
  · rw [show a + 1 = (a % n + 1) + n * (a / n) by omega, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt (by omega)]

/-- The quotient one step later. -/
private theorem succ_div {a n : Nat} (hn : 0 < n) :
    (a + 1) / n = if a % n + 1 = n then a / n + 1 else a / n := by
  have h1 := Nat.mod_lt a hn
  have h2 := Nat.div_add_mod a n
  split_ifs with h
  · rw [show a + 1 = n * (a / n + 1) by rw [Nat.mul_add, Nat.mul_one]; omega,
      Nat.mul_div_cancel_left _ hn]
  · rw [show a + 1 = (a % n + 1) + n * (a / n) by omega, Nat.add_mul_div_left _ _ hn,
      Nat.div_eq_of_lt (by omega), Nat.zero_add]

/-- One step back from a positive remainder. -/
private theorem sub_one_mod {q n : Nat} (h : 0 < q % n) : (q - 1) % n = q % n - 1 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have h1 := Nat.mod_lt q hn
  have h2 := Nat.div_add_mod q n
  rw [show q - 1 = (q % n - 1) + n * (q / n) by omega, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt (by omega)]

/-- The entry of the flat scan at the flat index `m`, for fibers of `fiber` entries spaced by
`inner`: with `k = m / inner % fiber` the index of `m` along its fiber and `base = m - k * inner`
the flat index of the fiber's first entry, the left fold of `step acc base j` over
`j = 0, ..., k` from `start base`. -/
def scanValue {σ : Type u} (fiber inner : Nat) (start : Nat → σ) (step : σ → Nat → Nat → σ)
    (m : Nat) : σ :=
  (List.range (m / inner % fiber + 1)).foldl
    (fun acc j => step acc (m - m / inner % fiber * inner) j)
    (start (m - m / inner % fiber * inner))

/-- The flat scan from the flat index `m` on, where `k` and `i` are the index of `m` along its
fiber and its offset inside the stride, both moved by one step at each entry. The entry at `m` is
`step` of the entry `inner` places before (the previous entry of the same fiber, read back from the
output) or of `start` at the first entry of a fiber; it is pushed, so the output holds the entries
`0, ..., m` in row-major order. -/
@[specialize] def scanLoop {σ : Type u} [storage : Storage σ] (fiber inner total : Nat)
    (start : Nat → σ) (step : σ → Nat → Nat → σ) (m k i : Nat) (out : storage.Buffer) :
    storage.Buffer :=
  if m < total then
    let previous := if k = 0 then start m
      else if h : m - inner < storage.size out then storage.get out (m - inner) h
      else start (m - k * inner)
    let out := storage.push out (step previous (m - k * inner) k)
    if i + 1 = inner then
      scanLoop fiber inner total start step (m + 1) (if k + 1 = fiber then 0 else k + 1) 0 out
    else scanLoop fiber inner total start step (m + 1) k (i + 1) out
  else out
termination_by total - m

/-- Past the first entry of a fiber, the scan entry is `step` of the entry `inner` places before. -/
theorem scanValue_step {σ : Type u} {fiber inner : Nat} (start : Nat → σ)
    (step : σ → Nat → Nat → σ) (m : Nat) (hk : 0 < m / inner % fiber) :
    scanValue fiber inner start step m =
      step (scanValue fiber inner start step (m - inner)) (m - m / inner % fiber * inner)
        (m / inner % fiber) := by
  have hq : 0 < m / inner := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hk
  have hle : inner ≤ m := by
    by_contra hlt
    exact absurd (Nat.div_eq_of_lt (Nat.lt_of_not_le hlt)) (Nat.pos_iff_ne_zero.mp hq)
  have hdiv : (m - inner) / inner = m / inner - 1 := by
    have := Nat.sub_mul_div m inner 1
    rwa [Nat.mul_one] at this
  have hmod : (m - inner) / inner % fiber = m / inner % fiber - 1 := by
    rw [hdiv]
    exact sub_one_mod hk
  have hkle : m / inner % fiber * inner ≤ m :=
    calc m / inner % fiber * inner ≤ m / inner * inner :=
          Nat.mul_le_mul_right _ (Nat.mod_le _ _)
      _ ≤ m := Nat.div_mul_le_self m inner
  have hbase : m - inner - (m / inner % fiber - 1) * inner = m - m / inner % fiber * inner := by
    rw [Nat.sub_one_mul]
    have : inner ≤ m / inner % fiber * inner := Nat.le_mul_of_pos_left _ hk
    omega
  unfold scanValue
  rw [hmod, hbase, Nat.sub_add_cancel hk, List.range_succ, List.foldl_append, List.foldl_cons,
    List.foldl_nil]

/-- **The flat scan, for every step and start value.** Started at `m` with the counters of `m` and
an output holding the scan entries below `m`, the loop ends with the scan entries below `total`. -/
theorem toArray_scanLoop {σ : Type u} [storage : Storage σ] {fiber inner total : Nat}
    (hi : 0 < inner) (hf : 0 < fiber) (start : Nat → σ) (step : σ → Nat → Nat → σ) :
    ∀ (n m k i : Nat) (out : storage.Buffer), total - m = n → m ≤ total →
      k = m / inner % fiber → i = m % inner →
      storage.toArray out = Array.ofFn (fun j : Fin m => scanValue fiber inner start step j) →
      storage.toArray (scanLoop fiber inner total start step m k i out) =
        Array.ofFn (fun j : Fin total => scanValue fiber inner start step j) := by
  intro n
  induction n with
  | zero =>
    intro m k i out hn hm _ _ hout
    obtain rfl : m = total := by omega
    rw [scanLoop, ite_eq_right (Nat.lt_irrefl _)]
    exact hout
  | succ n ih =>
    intro m k i out hn hm hk hi' hout
    have hlt : m < total := by omega
    have hsize : storage.size out = m := by
      rw [← storage.toArray_size, hout, Array.size_ofFn]
    have hv : step (if k = 0 then start m
        else if h : m - inner < storage.size out then storage.get out (m - inner) h
        else start (m - k * inner))
          (m - k * inner) k = scanValue fiber inner start step m := by
      subst hk
      by_cases h0 : m / inner % fiber = 0
      · simp only [h0, ite_true, Nat.zero_mul, Nat.sub_zero, scanValue, Nat.zero_add,
          List.range_one, List.foldl_cons, List.foldl_nil]
      · have hpos : 0 < m / inner % fiber := Nat.pos_of_ne_zero h0
        have hq : 0 < m / inner := Nat.pos_of_ne_zero fun h' => by simp [h'] at hpos
        have hle : inner ≤ m := by
          by_contra hlt'
          exact absurd (Nat.div_eq_of_lt (Nat.lt_of_not_le hlt')) (Nat.pos_iff_ne_zero.mp hq)
        rw [ite_eq_right h0, dite_eq_left (show m - inner < storage.size out by omega),
          Storage.get_eq_toArray_getElem]
        simp only [hout, Array.getElem_ofFn]
        exact (scanValue_step start step m hpos).symm
    rw [scanLoop, ite_eq_left hlt]
    dsimp only
    rw [hv]
    have hpush : storage.toArray (storage.push out (scanValue fiber inner start step m)) =
        Array.ofFn (fun j : Fin (m + 1) => scanValue fiber inner start step j) := by
      rw [storage.toArray_push, hout, Array.ofFn_succ (f := fun j : Fin (m + 1) =>
        scanValue fiber inner start step j)]
      rfl
    have hmod := succ_mod (a := m) hi
    have hdiv := succ_div (a := m) hi
    by_cases hwrap : i + 1 = inner
    · rw [ite_eq_left hwrap]
      apply ih (m + 1) _ 0 _ (by omega) (by omega) _ _ hpush
      · rw [hdiv, ← hi', ite_eq_left hwrap, succ_mod hf, ← hk]
      · rw [hmod, ← hi', ite_eq_left hwrap]
    · rw [ite_eq_right hwrap]
      apply ih (m + 1) k (i + 1) _ (by omega) (by omega) _ _ hpush
      · rw [hdiv, ← hi', ite_eq_right hwrap, hk]
      · rw [hmod, ← hi', ite_eq_right hwrap]

end TorchLean.Strided

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s : Shape}

/-- The entry of `x` at the flat index `i`, or `default` past the end; `size` is `Shape.size s`,
which the caller computes once outside its loops. -/
@[inline] def getFlatOr (x : Tensor α s) (size : Nat) (hsize : Shape.size s = size) (default : α)
    (i : Nat) : α :=
  if h : i < size then x.getFlat ⟨i, hsize ▸ h⟩ else default

/-- At the flat offset of a coordinate, `getFlatOr` reads the entry there, whatever size it is
given with its proof. -/
theorem getFlatOr_linearize (x : Tensor α s) {size : Nat} {hsize : Shape.size s = size}
    (default : α) (c : s.Coord) {i : Nat} (hi : i = (Shape.Coord.linearize c).val) :
    x.getFlatOr size hsize default i = x c := by
  subst hsize hi
  simp only [getFlatOr, (Shape.Coord.linearize c).isLt, dite_true]
  rfl

/-- The flat scan of a tensor of shape `s` along `dim` (`Strided.scanLoop`): the entry at the flat
index `m` is `Strided.scanValue (s.extent dim) (s.stride dim) start step m`. -/
def stridedScan {σ : Type} [storage : Storage σ] (s : Shape) (dim : Fin s.rank)
    (start : Nat → σ) (step : σ → Nat → Nat → σ) : Tensor σ s where
  buffer := Strided.scanLoop (s.extent dim) (s.stride dim) (Shape.size s) start step 0 0 0
    (storage.emptyWithCapacity (Shape.size s))
  size_eq := by
    by_cases h : Shape.size s = 0
    · rw [h, Strided.scanLoop, ite_eq_right (Nat.lt_irrefl 0), ← storage.toArray_size,
        storage.toArray_emptyWithCapacity]
      rfl
    · obtain ⟨hi, hf⟩ := Shape.stride_pos_and_extent_pos dim h
      rw [← storage.toArray_size, Strided.toArray_scanLoop hi hf start step _ 0 0 0 _ rfl
        (Nat.zero_le _) (by simp) (by simp) (by simp [storage.toArray_emptyWithCapacity]),
        Array.size_ofFn]

/-- An entry of the flat scan at a flat index. -/
theorem stridedScan_getFlat {σ : Type} [storage : Storage σ] (s : Shape) (dim : Fin s.rank)
    (start : Nat → σ) (step : σ → Nat → Nat → σ) (m : Fin (Shape.size s)) :
    (stridedScan s dim start step).getFlat m =
      Strided.scanValue (s.extent dim) (s.stride dim) start step m := by
  have h : Shape.size s ≠ 0 := Nat.pos_iff_ne_zero.mp (Nat.zero_lt_of_lt m.isLt)
  obtain ⟨hi, hf⟩ := Shape.stride_pos_and_extent_pos dim h
  have harr := Strided.toArray_scanLoop (storage := storage) (total := Shape.size s) hi hf start
    step (Shape.size s - 0) 0 0 0 (storage.emptyWithCapacity (Shape.size s)) rfl (Nat.zero_le _)
    (by simp) (by simp) (by simp [storage.toArray_emptyWithCapacity])
  change storage.get _ m.val _ = _
  rw [Storage.get_eq_toArray_getElem]
  simp only [stridedScan, harr, Array.getElem_ofFn]

/-- **An entry of the flat scan at a coordinate** folds `step` over the indices `0, ..., c dim` of
its fiber from `start base`, where `base` is the flat offset of the fiber's first entry. -/
theorem stridedScan_apply {σ : Type} [Storage σ] (s : Shape) (dim : Fin s.rank)
    (start : Nat → σ) (step : σ → Nat → Nat → σ) (c : s.Coord) :
    stridedScan s dim start step c =
      (List.range ((Shape.Coord.get c dim).val + 1)).foldl
        (fun acc j => step acc
          ((Shape.Coord.linearize c).val - (Shape.Coord.get c dim).val * s.stride dim) j)
        (start ((Shape.Coord.linearize c).val - (Shape.Coord.get c dim).val * s.stride dim)) := by
  change (stridedScan s dim start step).getFlat (Shape.Coord.linearize c) = _
  rw [stridedScan_getFlat, Strided.scanValue, ← Shape.Coord.val_get_eq_div_mod]

/-- The flat scan that folds `step` over each prefix of a fiber along `dim`, reading the entries
with `read`, which reads `x` at flat offsets, is at an entry the left fold over the prefix of its
fiber through it. -/
theorem stridedScan_fold_apply {σ : Type} [Storage σ] (x : Tensor α s) (dim : Fin s.rank)
    (read : Nat → α) (hread : ∀ c : s.Coord, read (Shape.Coord.linearize c).val = x c)
    (start : σ) (step : σ → α → σ) (c : s.Coord) :
    stridedScan s dim (fun _ => start)
        (fun acc base j => step acc (read (base + j * s.stride dim))) c =
      (List.finRange ((Shape.Coord.get c dim).val + 1)).foldl
        (fun acc i => step acc (x (c.update dim (Fin.castLE (Shape.Coord.get c dim).isLt i))))
        start := by
  rw [stridedScan_apply, ← List.map_coe_finRange_eq_range, List.foldl_map]
  congr 1
  funext acc i
  rw [← hread, Shape.Coord.linearize_update]
  rfl

/-- The flat scan that runs a selection through each prefix of a fiber along `dim`, keeping the
flat offset of the selected entry and moving to the entry at index `j` when the test `move` on the
two offsets holds, is at an entry the offset of the entry that the selection over the prefix of
its fiber through it ends at, from index `0`, when `move` on offsets is `better` on the entries of
`x` there. -/
theorem stridedScan_select_apply (x : Tensor α s) (dim : Fin s.rank) (better : α → α → Bool)
    (move : Nat → Nat → Bool)
    (hmove : ∀ c c' : s.Coord, move (Shape.Coord.linearize c).val (Shape.Coord.linearize c').val =
      better (x c) (x c'))
    (c : s.Coord) :
    stridedScan s dim (fun base => base)
        (fun p base j => if move p (base + j * s.stride dim) then base + j * s.stride dim else p)
        c =
      (Shape.Coord.linearize (c.update dim
        (((List.finRange ((Shape.Coord.get c dim).val + 1)).map
          (Fin.castLE (Shape.Coord.get c dim).isLt)).foldl
            (fun best j =>
              if better (x (c.update dim best)) (x (c.update dim j)) then j else best)
            ⟨0, Nat.zero_lt_of_lt (Shape.Coord.get c dim).isLt⟩))).val := by
  rw [stridedScan_apply, ← List.map_coe_finRange_eq_range, List.foldl_map, List.foldl_map]
  have hoffset : ∀ j : Fin (s.extent dim), (Shape.Coord.linearize (c.update dim j)).val =
      (Shape.Coord.linearize c).val - (Shape.Coord.get c dim).val * s.stride dim +
        j.val * s.stride dim := fun j => Shape.Coord.linearize_update c dim j
  have key : ∀ (l : List (Fin ((Shape.Coord.get c dim).val + 1))) (p : Nat)
      (best : Fin (s.extent dim)), p = (Shape.Coord.linearize (c.update dim best)).val →
      l.foldl (fun acc i =>
          if move acc ((Shape.Coord.linearize c).val -
              (Shape.Coord.get c dim).val * s.stride dim + i.val * s.stride dim) then
            (Shape.Coord.linearize c).val - (Shape.Coord.get c dim).val * s.stride dim +
              i.val * s.stride dim
          else acc) p =
        (Shape.Coord.linearize (c.update dim (l.foldl (fun best i =>
          if better (x (c.update dim best))
              (x (c.update dim (Fin.castLE (Shape.Coord.get c dim).isLt i))) then
            Fin.castLE (Shape.Coord.get c dim).isLt i
          else best) best))).val := by
    intro l
    induction l with
    | nil => intro p best hp; exact hp
    | cons i l ih =>
      intro p best hp
      simp only [List.foldl_cons]
      apply ih
      have hq : (Shape.Coord.linearize c).val - (Shape.Coord.get c dim).val * s.stride dim +
          i.val * s.stride dim =
          (Shape.Coord.linearize (c.update dim (Fin.castLE (Shape.Coord.get c dim).isLt i))).val :=
        (hoffset (Fin.castLE (Shape.Coord.get c dim).isLt i)).symm
      rw [hp, hq, hmove]
      split_ifs
      · rfl
      · rfl
  exact key _ _ _ (by rw [hoffset]; simp)

end TorchLean.Tensor
