/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Run
public import TorchLean.NN.Builder
public import TorchLean.NN.IR.Program
public meta import TorchLean.NN.Trainer.Constructor
public meta import TorchLean.NN.Trainer.Run
public meta import TorchLean.NN.Builder
public meta import TorchLean.NN.IR.Program
public meta import TorchLean.Tensor.Options.Check

/-!
# Plain options

The options as a user writes them, with the opens of a configuration file (`open TorchLean`,
`open TorchLean.Options.Words` for the words, and FloatLib's formats opened by name), elaborate to
the values of the internal types: the words (`cuda`, `ieee`, `mse`, `blocked 4`), FloatLib's formats
(`precision := binary64`, `mixed := some bfloat16`) and the objects (`Op.relu`) coerce, and the
coercion unfolds, so the elaborated term is the constructor. The functions named like a choice
keep their meaning: `simp [relu]`, `unfold relu`, `#check relu` and applications of `relu` are
those of `Tensor.relu`, and with `TorchLean.Activation` open, `simp [softplus]`, `unfold softplus`
and `#check softplus` are those of `Activation.softplus`, since that section does not open the
words. Then, for every table, the checks generated from it: each word, format and object it lists
coerces to its value, and no word is a declaration at the root. Then how the options check reads
code: a guide page's Lean code, a Markdown file's Lean blocks, and the opens and proofs of a source
as Lean's parser reads them. Last, the refusals: an object whose instance arguments an option would
leave unsolved, and a word that is a word already.
-/

open TorchLean
open TorchLean.Tensor
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (bfloat16 binary64)

namespace TorchLeanTest.Options

section
open TorchLean.Options.Words

/-- A run configuration as a user writes it. -/
def session : Session.Config := { backend := cuda, mixed := some bfloat16, deterministic := true }

#guard session.device == .cuda
#guard session.mixed == some .bfloat16

/-- A backend given by its profile. -/
def profiled : Session.Config := { backend := Backend.Profile.checkedCUDA }

#guard profiled.backend.profile.name == "checked_cuda"

/-- A run in IEEE binary64, FloatLib's `binary64`. -/
def run : Trainer.RunConfig := { precision := binary64, arithmetic := ieee, backend := cpu }

#guard run.precision == .binary64 && run.arithmetic == .ieee && run.device == .cpu

/-- An activation given by its operator. -/
def mlp : nn.MLP.Config := { hiddenWidths := [8], activation := Op.relu }

#guard mlp.activation == .relu

/-- Layers of operators. -/
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 8, nn.op Op.relu, nn.activation Op.tanh, nn.linear 8 1]

/-- A trainer of `model` against the mean squared error at its default reduction, the word `mse`,
which no namespace this file opens holds otherwise. -/
def trainer : Trainer [2] [1] :=
  Trainer.create model { objective := mse, backend := cpu }

/-- A log written to a file, given by its path. -/
def logged : Trainer.TrainOptions := { steps := 1, logDestination := "run.json" }

#guard logged.logDestination == .jsonFile "run.json"

/-! ## Words

The checks generated from the tables, below, coerce every word without arguments; a word that
stands for a value with arguments is checked applied, by what it elaborates to (no proof uses a
word). -/

/-- info: ReduceOrder.blocked 4 : ReduceOrder -/
#guard_msgs in
#check (blocked 4 : ReduceOrder)

-- The coercion unfolds: the elaborated term is the value itself.
/-- info: Arithmetic.ieee : Arithmetic -/
#guard_msgs in
#check (ieee : Arithmetic)

/-- info: TorchLean.Options.Words.cuda : Options.Word `cuda -/
#guard_msgs in
#check cuda

-- A format coerces through its table's row: FloatLib's `binary64` is `Precision.binary64`.
/-- info: Precision.binary64 : Precision -/
#guard_msgs in
#check (binary64 : Precision)

-- Precision's rows are those of `Precision.format`.
example : [Precision.binary32, .binary64, .binary16, .bfloat16].map Precision.format =
    [FloatFormat.binary32, .binary64, .binary16, .bfloat16] := rfl

end

/-! ## The operators keep their meaning -/

example (x : Tensor Float [2]) : relu x = Tensor.map Activation.relu x := by
  simp [relu]

example (x : Tensor Float [2]) : relu x = Tensor.map Activation.relu x := by
  unfold relu
  rfl

/-- info: TorchLean.Tensor.relu {α : Type} [Storage α] [Zero α] [Max α] [BEq α] {s : Shape}
  (t : Tensor α s) : Tensor α s -/
#guard_msgs (whitespace := lax) in
#check relu

#guard (relu (Tensor.ofFn fun (_ : Fin 2) => (-1.0 : Float))) ==
  Tensor.ofFn fun (_ : Fin 2) => (0.0 : Float)

section
open TorchLean.Activation

example (x : Float) : softplus x = softplus x := by
  simp [softplus]

example (x : Float) : softplus x = softplus x := by
  unfold softplus
  rfl

/-- info: TorchLean.Activation.softplus {α : Type} [Context α] (x : α) : α -/
#guard_msgs (whitespace := lax) in
#check softplus

end

/-! ## The checks generated from the tables -/

-- The opens of a configuration file only, so that each spelling elaborates as a user's does: the
-- meta code below names Lean's declarations in full.
open TorchLean.Options.Words in
run_elab do
  let env ← Lean.getEnv
  let tables ← TorchLean.Options.readTables [`TorchLean]
  let mut coerced : Nat := 0
  for entry in TorchLean.Options.tables env do
    -- an option type without parameters: each word, format and object it lists coerces to its value
    let some info := env.find? entry.type | throwError "{entry.type} is no declaration"
    let type : Lean.Expr := .const entry.type (info.levelParams.map fun _ => Lean.Level.zero)
    unless ← Lean.Meta.isType type do continue
    for spelling in entry.spellings do
      if spelling.text.startsWith "a value of" then continue
      -- a word that stands for a value with an argument it needs is checked applied, in the
      -- examples above
      let some valueInfo := env.find? spelling.value
        | throwError "{spelling.value} is no declaration"
      let needs ← Lean.Meta.forallTelescopeReducing valueInfo.type fun xs _ =>
        xs.anyM fun x => return (← x.fvarId!.getBinderInfo).isExplicit &&
          !(← Lean.Meta.inferType x).isOptParam
      if spelling.format?.isNone && (tables.wordOfValue.get? spelling.value).any
          (·.toString == spelling.text) && needs then
        continue
      -- a format is FloatLib's declaration, which this test reads by its full name
      let text := match spelling.format? with
        | some f => f.toString
        | none => spelling.text
      let object ← match Lean.Parser.runParserCategory env `term text with
        | .ok object => pure object
        | .error e => throwError "`{text}` of `{entry.type}` does not parse: {e}"
      let value ← tryCatch (Lean.Elab.Term.withoutErrToSorry do
          let value ← Lean.Elab.Term.elabTermEnsuringType object (some type)
          Lean.Elab.Term.synthesizeSyntheticMVarsNoPostponing
          Lean.instantiateMVars value)
        fun e => throwError "`{text}` does not elaborate at `{entry.type}`: {e.toMessageData}"
      -- `cudaTree` stands for an abbreviation, which weak head reduction unfolds
      unless value.getAppFn.constName? == some spelling.value ||
          (← Lean.Meta.whnfR value).getAppFn.constName? == some spelling.value do
        throwError "`{spelling.text}` does not coerce to `{spelling.value}`: it gives {value}"
      coerced := coerced + 1
  -- each word is declared in TorchLean's words namespace, no declaration at the root shares its
  -- name, and no value that holds one of FloatLib's formats has a word
  for e in TorchLean.Options.wordEntries env do
    let some w := e.word? | continue
    unless env.contains w do throwError "the word `{w}` is not declared"
    unless e.root == `TorchLean.Options.Words || !(`TorchLean).isPrefixOf e.root do
      throwError "the word `{w}` is outside `TorchLean.Options.Words`"
    if env.contains e.name then throwError "the word `{w}` is also `{e.name}` at the root"
    for v in tables.byName.getD e.name.toString #[] do
      if tables.formatOfValue.contains v then
        throwError "the word `{w}` stands for `{v}`, which holds one of FloatLib's formats"
  -- the tables of the modules this test imports: every spelling above elaborates, 102 of them
  unless coerced == 102 do
    throwError "the tables coerce {coerced} spellings, not 102"

/-! ## How the options check reads code

A guide page's prose reads as no code: its header and its ```` ```lean ```` blocks are kept, its
other lines are empty. Each Lean block of a Markdown file is a source of its own, with the file's
line numbers. An `open` continued on its next line and one from `_root_` open what Lean's `open`
opens there, and an example after `set_option … in` is a proof. A proof that writes a notation of
its own file, which does not parse in the check, runs to the next command, one after `open … in`
included, and an `open … in` inside a term or a tactic block opens for its body: two beside each
other on one line are never open together, and two nested ones are. A dotted `namespace` opens a
block for each component, and an `end` closes as many as its name has. A declaration `A.B.c` is in
the namespace `A.B`; what a source declares and the environment does not have is open where the
source opens it, a protected name only by name, and so are the outer namespace of a dotted one and
the namespace of a type; a declaration of another command, as `alias`, is read with its full name;
and the identifiers named like a word are read with the end of their command, or of the source for a
`variable`'s, token by token in a command that does not parse whole, and not where they name a
field, a named argument or a projection. In a Lean block of a Markdown file a proof writes no name
of a word where the words are open. -/

#guard TorchLean.Options.codeOfPage
    "import A\nopen B\n#doc (Manual) \"T\" =>\nnamespace prose\n```lean\nopen C\n```\nend prose" ==
  "import A\nopen B\n\n\n\nopen C\n\n"

#guard TorchLean.Options.leanBlocksOfMarkdown
    "Text\n```lean\nopen A\n```\n```bash\nopen B\n```" == #["\n\nopen A"]

run_meta do
  let src ← TorchLean.Options.readSource <| "open TorchLean.Options.Words\n  TorchLean\n" ++
    "open _root_.TorchLean.Options.Words\nset_option pp.all true in example : True := trivial"
  unless src.opens.map (·.opened) ==
        #[#[`TorchLean.Options.Words], #[`TorchLean], #[`TorchLean.Options.Words]] &&
      src.proofs == #[(⟨3, 26⟩, ⟨3, 51⟩)] do
    throwError "the check reads {src.opens.map (·.opened)} and the proofs {src.proofs}"

run_meta do
  let src ← TorchLean.Options.readSource <| "local infix:50 \" ≋≋ \" => Eq\n" ++
    "theorem same : 1 ≋≋ 1 := by\n  open TorchLean in\n  rfl\n\ndef one : Nat :=\n" ++
    "  open TorchLean.Options.Words in\n  1\ntheorem last : 1 ≋≋ 1 :=\n  rfl"
  let opens := src.opens.map fun o => (o.opened, o.start, o.stop)
  unless src.proofs == #[(⟨1, 0⟩, ⟨5, 0⟩), (⟨8, 0⟩, ⟨10, 0⟩)] &&
      opens == #[(#[`TorchLean], ⟨2, 2⟩, ⟨5, 0⟩),
        (#[`TorchLean.Options.Words], ⟨6, 2⟩, ⟨7, 3⟩)] do
    throwError "the check reads {opens} and the proofs {src.proofs}"

run_meta do
  let src ← TorchLean.Options.readSource <| "theorem same : 1 ≋≋ 1 := rfl\n" ++
    "open TorchLean in def one : 1 ≋≋ 1 := rfl\ndef two := 2"
  unless src.proofs == #[(⟨0, 0⟩, ⟨1, 0⟩)] do throwError "the check reads the proofs {src.proofs}"

run_meta do
  let meets (text : String) : Lean.Meta.MetaM Bool := do
    let src ← TorchLean.Options.readSource text
    let #[a, b] := src.opens | throwError "the check reads {src.opens.size} opens"
    return a.meets b
  if ← meets "def a := (open TorchLean in 1, open Lean in 2)" then
    throwError "two opens of terms beside each other meet"
  unless ← meets "def a := open TorchLean in (1, open Lean in 2)" do
    throwError "two nested opens of terms do not meet"

run_meta do
  let src ← TorchLean.Options.readSource <| "section\nopen TorchLean\nnamespace A.B\nend B\n" ++
    "end A\nend\nnamespace A\nopen Lean\nnamespace B\nend A.B\nexport Nat (succ)"
  unless src.opens.map (·.stop) == #[⟨5, 0⟩, ⟨9, 0⟩] && src.exports == #[(10, `Nat.succ)] &&
      [2, 3, 4, 8, 9].map (fun line => src.namespaceAt ⟨line, 0⟩) ==
        [`A.B, `A, .anonymous, `A.B, .anonymous] do
    throwError "the check reads {src.opens.map (·.stop)}, {src.blocks} and {src.exports}"

run_meta do
  let src ← TorchLean.Options.readSource <| "namespace A\nprivate def B.c := 1\nend A\n" ++
    "open A.B (c)\nnamespace Mine\nprotected def d := 1\nend Mine\nopen Mine\nopen Mine (d)\n" ++
    "section A.B\nopen Lean in def e := 1\nend B\nend A\n" ++
    "def _root_.TorchLean.Options.Words.f := 1\nnamespace D\n" ++
    "with_weak_namespace _root_.C def g := 1"
  let #[named, whole, hidden, inner] := src.opens
    | throwError "the check reads {src.opens.size} opens"
  let resolves (o : TorchLean.Options.OpenScope) (c : Lean.Name) : List Lean.Name :=
    (Lean.ResolveName.resolveGlobalName src.env {} .anonymous o.decls c).map (·.1)
  unless resolves named `c == [`A.B.c] && resolves whole `d == [] &&
      resolves hidden `d == [`Mine.d] && inner.named == ⟨10, 9⟩ &&
      src.namespaceAt ⟨1, 16⟩ == `A.B && src.namespaceAt ⟨15, 32⟩ == `C &&
      src.outside.map (fun (a, _, n) => (a.line, n)) == #[(13, `TorchLean.Options.Words.f)] do
    throwError "the check reads {src.opens.map (·.opened)}, {src.blocks} and {src.outside}"

run_meta do
  let src ← TorchLean.Options.readSource <| "namespace Outer.Inner\nend Outer.Inner\n" ++
    "open Outer\nstructure Trip where\n  legs : Nat\nopen Trip\nnamespace A\n" ++
    "alias B.c := Nat.succ\ninitialize D.e : Nat ← pure 0\nclass abbrev F.G := Inhabited Nat\n" ++
    "end A\nopen A.F.G A.D\nstructure Tour extends Trip, back : A.F.G Nat where\n  tour ::\n" ++
    "open Trip (mk rec)\nopen Tour (tour toTrip back casesOn)\nopen A.F.G (toInhabited)"
  -- what a name reads under the open of each line
  let resolves (line : Nat) (c : Lean.Name) : List Lean.Name :=
    (Lean.ResolveName.resolveGlobalName src.env {} .anonymous
      ((src.opens.filter (·.start.line == line)).toList.flatMap (·.decls)) c).map (·.1)
  unless src.opens.all (!·.decls.isEmpty) && resolves 5 `legs == [`Trip.legs] &&
      resolves 11 `e == [`A.D.e] && resolves 11 `mk == [`A.F.G.mk] &&
      resolves 14 `mk == [`Trip.mk] && resolves 14 `rec == [`Trip.rec] &&
      [`tour, `toTrip, `back, `casesOn].all (fun c => resolves 15 c == [`Tour ++ c]) &&
      resolves 16 `toInhabited == [`A.F.G.toInhabited] &&
      src.outside.map (fun (a, _, n) => (a.line, n)) == #[(7, `A.B.c), (8, `A.D.e), (9, `A.F.G)] do
    throwError "the check reads {src.opens.map (·.opened)} and {src.outside}"

run_meta do
  let src ← TorchLean.Options.readSource <| "def f (eval n : Nat) := eval.succ\n" ++
    "variable (mse : Nat)\ndef same : 1 ≋≋ 1 := eval\ndef two := 2"
  unless src.names.map (fun (n, p, _, b) => (n, p.line, b.line)) ==
        #[(`eval, 0, 0), (`eval.succ, 0, 0), (`mse, 1, 4), (`eval, 2, 3)] &&
      src.broken == #[(⟨2, 0⟩, ⟨3, 0⟩)] do
    throwError "the check reads the names {src.names} and leaves {src.broken}"

run_meta do
  let src ← TorchLean.Options.readSource <| "def a := f { eval := 1, mse } (cpu := 2)\n" ++
    "def b := (g 1).cuda + (h |>.eval mse) + k .mse\n" ++
    "def c := 1 ≋≋ (g 2).cuda + eval \"cpu\" -- mse"
  unless src.names.map (fun (n, p, _, _) => (n, p.line)) == #[(`mse, 0), (`mse, 1), (`eval, 2)] do
    throwError "the check reads the names {src.names}"

run_meta do
  let lines (text : String) : Lean.Meta.MetaM (Array String) := do
    let src ← TorchLean.Options.readSource text
    return (TorchLean.Options.blockProofFindings "T.md" src).map fun m => (m.take 7).toString
  let words := "open TorchLean.Options.Words\n"
  unless (← lines (words ++ "example : f eval = 1 := rfl")) == #["T.md:2:"] do
    throwError "a proof of a Markdown block that uses a word passes"
  for (open?, word) in [("", "TorchLean.Options.Words.eval"),
      ("open TorchLean\n", "Options.Words.eval"), ("", "_root_.TorchLean.Options.Words.eval")] do
    unless (← lines (open? ++ s!"example : f {word} = 1 := rfl")).size == 1 do
      throwError "a proof of a Markdown block that writes `{word}` passes"
  for proof in ["theorem a : 1 ≋≋ 1 := by\n  exact eval", "theorem a : 1 = 1 := f 1 ≋≋\n  eval",
      "theorem a : 1 ≋≋ 1 := by exact h; exact h <;>\n  exact eval ≋≋ 1",
      "theorem a : 1 = 1 := f 1 ≋≋ \"cpu\" /- cpu -/\n  (eval) ≋≋ 1\ndef b := 1 -- eval"] do
    unless (← lines (words ++ proof)) == #["T.md:3:"] do
      throwError "a word after a notation in a proof of a Markdown block passes"
  for text in ["example (eval : Nat) : eval = eval := rfl", words ++ "def a := eval",
      words ++ "example : f (eval := 1) = Mode.eval := rfl",
      "open TorchLean.Options.Words in\ndef a := eval\nexample : f eval = 1 := rfl",
      words ++ "example : f 1 = 1 := rfl -- eval\nrun_it eval\n#show eval\ndef a := eval"] do
    unless (← lines text).isEmpty do throwError "the check refuses{Lean.indentD text}"

/-! ## The refusals -/

/-- A choice for the refusal below. -/
inductive Kind where
  | rectified
  | other

/--
error: plain_options: `TorchLean.Tensor.relu` takes an instance argument before its explicit ones,
which an option value leaves unsolved; name an object without one, as an operator of the op table
-/
#guard_msgs (whitespace := lax) in
plain_options Kind where
  | Tensor.relu => .rectified

/-- error: declareWords: `cls` is the word `TorchLean.Options.Words.cls` already -/
#guard_msgs in
run_cmd TorchLean.Options.declareWords `TorchLeanTest #[`cls]

end TorchLeanTest.Options
