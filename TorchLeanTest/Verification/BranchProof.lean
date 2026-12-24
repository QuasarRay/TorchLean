/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Branch.Load
public import TorchLean.Verify.Certificate.Branch.Proof
public import TorchLeanExamples.Verification.BranchCertificate

/-!
# Branch-and-bound proofs that must be refused

The checker of `verify -- certificate` accepts the bundled proof, and refuses it after each change
that would make its verdict unfounded: a leaf left out, a cut moved so that the leaves leave a gap,
no multipliers for the cuts, no proof at all where CROWN needs a split, and a property that a point
of the region violates. Each refusal is by its own reason. The same network with its weights widened
to binary64 is read in its own format and accepted from the same proof in both arithmetics.
-/

@[expose] public section

namespace TorchLeanTest.Verification.BranchProof

open Lean (Json)
open TorchLean TorchLean.Certificate.Branch TorchLeanExamples.Verification

/-- The proof with its first region's first search changed. -/
def change (P : Proof) (f : Array LeafProof → Array LeafProof) : Proof :=
  { P with regions := P.regions.modify 0 fun r => { r with trees := r.trees.modify 0 f } }

/-- VNN-LIB texts the reader refuses, with a word of the reason: a declaration without the sort
`Real`, of a function or out of order, an assertion on a variable not declared before it, a number
in quotation marks and an `or` of nothing. -/
def malformed : List (String × String) :=
  [ ("(declare-const X_0)", "unknown command")
  , ("(declare-const X_0 Bool)", "unknown command")
  , ("(declare-fun X_0 (Real) Real)", "unknown command")
  , ("(declare-const X_1 Real)", "out of order")
  , ("(declare-const X_00 Real)", "neither X_i nor Y_i")
  , ("(declare-const X_0 Real) (assert (<= X_1 0))", "not declared")
  , ("(assert (<= X_0 0)) (declare-const X_0 Real)", "not declared")
  , ("(declare-const X_0 Real) (assert (<= X_0 \"1.5\"))", "neither a variable nor a number")
  , ("(assert (or))", "of no formula") ]

/-- The document with binary32 replaced by binary64: the element type of each step and tensor, and
the words of each tensor, which binary64 holds exactly. -/
partial def widened : Json → Json
  | .arr xs => .arr (xs.map widened)
  | json@(.obj fields) =>
      if json == (IR.DType.binary .binary32).toJson then (IR.DType.binary .binary64).toJson
      else Json.mkObj <| fields.toList.map fun
        | ("dtype", .str "float32") => ("dtype", "float64")
        | ("bits", .arr words) => ("bits", .arr <| words.map fun w =>
            Lean.toJson (Float32.ofBits (w.getNat?.toOption.getD 0).toUInt32).toFloat.toBits.toNat)
        | (key, value) => (key, widened value)
  | json => json

/-- Check the bundled proof and its changed forms in both arithmetics. -/
def run : IO Unit := do
  let read := fun (name : String) => IO.FS.readFile (BranchCertificate.bundled ++ name)
  let (document, tensors) ← IR.readDocument (BranchCertificate.bundled ++ "network.json")
  let ⟨format, network⟩ ← IO.ofExcept <| Network.load document tensors
  let text ← read "property.vnnlib"
  let property ← IO.ofExcept <| VNNLib.Document.parse text
  for (text, reason) in malformed do
    match VNNLib.Document.parse text with
    | .ok _ => throw <| IO.userError s!"{text}: accepted"
    | .error e => unless e.contains reason do
        throw <| IO.userError s!"{text}: refused with \"{e}\", not \"{reason}\""
  let _ ← IO.ofExcept <| VNNLib.Document.parse
    "(declare-fun X_0 () Real) (declare-const Y_0 Real) (assert (<= X_0 Y_0))"
  let proof ← IO.ofExcept <| Proof.ofJson (← IO.ofExcept <| Json.parse (← read "proof.json"))
    (← IO.FS.readBinFile (BranchCertificate.bundled ++ "proof.json.slopes"))
  let leaves := ((proof.regions[0]?.bind (·.trees[0]?)).getD #[]).size
  unless 2 ≤ leaves do throw <| IO.userError "the bundled proof does not split"
  let violated ← IO.ofExcept <|
    VNNLib.Document.parse ((text.splitOn "(assert (or")[0]?.getD "" ++ "(assert (>= Y_0 -1000.0))")
  let gap := fun l : LeafProof => { l with cuts := l.cuts.modify 0 fun c =>
    { c with bound := c.bound + if c.upper then -1 else 1 } }
  let cases : List (String × VNNLib.Document × Proof × Option String) :=
    [ ("the bundled proof", property, proof, none)
    , ("a leaf left out", property, change proof (·.pop), some "do not cover")
    , ("a gap between two leaves", property, change proof (·.map gap), some "do not cover")
    , ("no multipliers", property,
        change proof (·.map fun l => { l with choice := l.choice.map fun c => (c.1, []) }),
        some "no margin")
    , ("no proof", property, {}, some "no margin")
    , ("a violated property", violated, proof, some "no margin") ]
  for rounded in [false, true] do
    for (name, d, P, refusal) in cases do
      match network.verify rounded P.scales d P.prover, refusal with
      | .ok _, none => pure ()
      | .error e, some reason => unless e.contains reason do
          throw <| IO.userError s!"{name}: refused with \"{e}\", not \"{reason}\""
      | .ok _, some _ => throw <| IO.userError s!"{name}: accepted"
      | .error e, none => throw <| IO.userError s!"{name}: refused with \"{e}\""
  let ⟨wide, widerNetwork⟩ ← IO.ofExcept <| Network.load (widened document) tensors
  unless format = .binary32 && wide = .binary64 do
    throw <| IO.userError "the format of a network is not its document's"
  for rounded in [false, true] do
    discard <| IO.ofExcept <| widerNetwork.verify rounded proof.scales property proof.prover
  IO.println s!"  branch-and-bound proofs: {leaves} leaves accepted, changed proofs refused"

end TorchLeanTest.Verification.BranchProof
