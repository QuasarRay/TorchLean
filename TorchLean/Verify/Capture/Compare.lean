/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded

/-!
# Comparing results with references

The comparison that the checker's `compare` and `certify` share. `Capture.compareResult` compares
one result with its reference, word by word: two words agree when they are equal, or when both are
NaNs and `bitwise` is off (`Capture.isWordMatch`). It reports the positions of the elements that
disagree and counts the NaNs whose sign or payload differs (`Capture.Mismatch`).

`Capture.Match bitwise v w` says what an empty report means: `v` and `w` have one element type and
shape and agree word by word under the NaN policy (`Capture.compareResult_match`). Every value with
words matches itself (`Capture.compareResult_self`). `Capture.compareAll` compares lists of results
with lists of references, `Capture.compareAll_match` and `Capture.compareAll_self` lift the two
facts to lists.
-/

@[expose] public section

namespace TorchLean.Capture

open TorchLean.IR
open IR.Program (Value Machine)
open FloatLib.Floats.Formats.BinaryInterchange

/-- FloatLib's classification of one binary word: whether it is a NaN and whether it is
subnormal, under the format's exceptional-value encoding. -/
def binaryWordClass (format : FloatFormat) (word : Nat) : Bool × Bool :=
  let model : Model format := Model.ofNatBits word
  (Model.isNaN model, Model.isSubnormal model)

/-- Whether two words of `dtype` agree: equal, or both NaNs unless `bitwise` is set. -/
def isWordMatch (bitwise : Bool) (dtype : DType) (a b : Nat) : Bool :=
  a == b || !bitwise && match dtype with
    | .binary format => (Capture.binaryWordClass format a).1 && (Capture.binaryWordClass format b).1
    | _ => false

/-- The elements of one result that disagree with its reference. -/
structure Mismatch where
  /-- Positions of the elements that disagree under the requested NaN policy. -/
  elements : Array Nat := #[]
  /-- Elements where both words are NaNs with a different sign or payload. -/
  nanWords : Nat := 0
  /-- Elements of the result. -/
  total : Nat := 0

/-- Compare one result with its reference. Two NaNs agree unless `bitwise` is set. A result of
index tuples fails, since a reference tensor has an element type and holds no index tuples. -/
def compareResult (bitwise : Bool)
    (output expected : Value Machine.reference) :
    Except String Capture.Mismatch :=
  match output.type.port.kind with
  | .index bounds =>
      throw s!"index tuples below {bounds}, and a reference tensor holds no index tuples"
  | _ =>
      if output.type.dtype? == expected.type.dtype? &&
          output.type.port.shape == expected.type.port.shape then do
        let (dtype, _, actual) ← IR.Program.Value.words output
        let (_, _, wanted) ← IR.Program.Value.words expected
        pure (actual.size.fold (init := { total := actual.size }) fun index _ result =>
          let a := actual[index]
          let b := wanted[index]!
          { result with
            nanWords :=
              if a != b && Capture.isWordMatch false dtype a b then result.nanWords + 1
              else result.nanWords
            elements :=
              if Capture.isWordMatch bitwise dtype a b then result.elements
              else result.elements.push index })
      else throw "a different element type or shape"

/-- A fold that pushes an index exactly where `M` fails ends with no elements exactly when it
started with none and `M` holds at every index. -/
private theorem fold_elements_eq_empty (M : Nat → Bool) :
    ∀ (n : Nat) (f : (i : Nat) → i < n → Mismatch → Mismatch) (init : Mismatch),
      (∀ i h r, (f i h r).elements = if M i then r.elements else r.elements.push i) →
        ((n.fold f init).elements = #[] ↔ init.elements = #[] ∧ ∀ i < n, M i = true)
  | 0, _, _, _ => by simp
  | n + 1, f, init, hf => by
      rw [Nat.fold_succ, hf]
      have ih := fold_elements_eq_empty M n (fun i h => f i (by omega)) init
        (fun i h r => hf i _ r)
      by_cases hn : M n = true
      · simp only [hn, ↓reduceIte, ih]
        exact ⟨fun ⟨h0, hall⟩ => ⟨h0, fun i hi => by
            rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
            · exact hall i hi
            · exact hn⟩,
          fun ⟨h0, hall⟩ => ⟨h0, fun i hi => hall i (by omega)⟩⟩
      · simp only [hn, Bool.false_eq_true, ↓reduceIte]
        constructor
        · intro h
          have := congrArg Array.size h
          simp at this
        · rintro ⟨-, hall⟩
          exact absurd (hall n (by omega)) hn

/-- **Two values match**: the same element type and shape, and at each entry the same word, or two
NaNs where `bitwise` is off (`isWordMatch`). -/
def Match (bitwise : Bool) (v w : Value Machine.reference) : Prop :=
  ∃ d s a b, v.words = .ok (d, s, a) ∧ w.words = .ok (d, s, b) ∧ ∃ h : a.size = b.size,
    ∀ i (hi : i < a.size), isWordMatch bitwise d a[i] (b[i]'(h ▸ hi)) = true

/-- **A comparison that reports no differing element means the values match.** -/
theorem compareResult_match {bitwise : Bool} {v w : Value Machine.reference} {m : Mismatch}
    (h : compareResult bitwise v w = .ok m) (hm : m.elements = #[]) : Match bitwise v w := by
  unfold compareResult at h
  split at h
  · simp [throw, throwThe, MonadExceptOf.throw] at h
  · split at h
    · rename_i hty
      simp only [Bool.and_eq_true, beq_iff_eq] at hty
      cases hv : v.words with
      | error e => simp [hv, bind, Except.bind] at h
      | ok rv =>
        obtain ⟨d, s, a⟩ := rv
        cases hw : w.words with
        | error e => simp [hv, hw, bind, Except.bind] at h
        | ok rw =>
          obtain ⟨d', s', b⟩ := rw
          simp only [hv, hw, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          subst h
          obtain ⟨hvd, hvs, hva⟩ := Program.Value.words_eq_ok hv
          obtain ⟨hwd, hws, hwb⟩ := Program.Value.words_eq_ok hw
          have hd : d = d' := Option.some.inj (hvd.symm.trans (hty.1.trans hwd))
          have hs : s = s' := hvs.symm.trans (hty.2.trans hws)
          subst hd hs
          have hsize : a.size = b.size := hva.trans hwb.symm
          have hall := ((fold_elements_eq_empty (fun i => isWordMatch bitwise d a[i]! b[i]!)
            a.size _ { total := a.size } (fun i hi r => by
              simp only [getElem!_pos a i hi])).1 hm).2
          refine ⟨d, s, a, b, hv, hw, hsize, fun i hi => ?_⟩
          have := hall i hi
          simpa [getElem!_pos a i hi, getElem!_pos b i (hsize ▸ hi)] using this
    · simp [throw, throwThe, MonadExceptOf.throw] at h

/-- **Every value with words matches itself**: its comparison with itself reports no differing
element. -/
theorem compareResult_self (bitwise : Bool) {v : Value Machine.reference}
    (hv : v.words.isOk = true) : ∃ m, compareResult bitwise v v = .ok m ∧ m.elements = #[] := by
  cases hw : v.words with
  | error e => simp [hw, Except.isOk, Except.toBool] at hv
  | ok rv =>
    obtain ⟨d, s, a⟩ := rv
    unfold compareResult
    split
    · rename_i bounds hk
      exact (Program.Value.words_index hk hw).elim
    · simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, bind, Except.bind, hw, pure,
        Except.pure, Except.ok.injEq, exists_eq_left']
      exact ((fold_elements_eq_empty (fun i => isWordMatch bitwise d a[i]! a[i]!)
        a.size _ { total := a.size } (fun i hi r => by
          simp only [getElem!_pos a i hi])).2 ⟨rfl, fun i _ => by simp [isWordMatch]⟩)

/-- Compare results with references, one by one (`compareResult`), the first with index `start`:
`ok` when there are as many of each and every result matches its reference, and otherwise the
first difference. -/
def compareAll (bitwise : Bool) : List (Value Machine.reference) → List (Value Machine.reference) →
    (start : Nat := 0) → Except String Unit
  | [], [], _ => pure ()
  | r :: rs, e :: es, start => do
      let m ← (compareResult bitwise r e).mapError (s!"result {start}: " ++ ·)
      unless m.elements.isEmpty do
        throw s!"result {start}: {m.elements.size} of {m.total} elements differ"
      compareAll bitwise rs es (start + 1)
  | rs, es, start =>
      throw s!"{start + rs.length} results for {start + es.length} references"

/-- A comparison of lists that passes means the lists match, result by result. -/
theorem compareAll_match {bitwise : Bool} :
    ∀ {rs es : List (Value Machine.reference)} {start : Nat},
      compareAll bitwise rs es start = .ok () → List.Forall₂ (Match bitwise) rs es
  | [], [], _, _ => .nil
  | [], _ :: _, _, h => by simp [compareAll, throw, throwThe, MonadExceptOf.throw] at h
  | _ :: _, [], _, h => by simp [compareAll, throw, throwThe, MonadExceptOf.throw] at h
  | r :: rs, e :: es, start, h => by
      simp only [compareAll, bind, Except.bind, Except.mapError] at h
      cases hc : compareResult bitwise r e with
      | error msg => simp [hc] at h
      | ok m =>
        simp only [hc] at h
        by_cases hm : m.elements.isEmpty = true
        · simp only [hm, ↓reduceIte] at h
          exact .cons (compareResult_match hc (by simpa using hm)) (compareAll_match h)
        · simp [hm, throw, throwThe, MonadExceptOf.throw] at h

/-- Every list of values with words passes its comparison with itself. -/
theorem compareAll_self (bitwise : Bool) :
    ∀ {vs : List (Value Machine.reference)} {start : Nat}, (∀ v ∈ vs, v.words.isOk = true) →
      compareAll bitwise vs vs start = .ok ()
  | [], _, _ => rfl
  | v :: vs, start, h => by
      obtain ⟨m, hc, hm⟩ := compareResult_self bitwise (h v (by simp))
      simp only [compareAll, bind, Except.bind, Except.mapError, hc, hm, Array.isEmpty_empty,
        ↓reduceIte]
      exact compareAll_self bitwise fun w hw => h w (by simp [hw])

end TorchLean.Capture
