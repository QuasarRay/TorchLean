/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command
public meta import Lean.Elab.Open
public meta import Lean.Parser.Module
public meta import Lean.Server.References
public meta import TorchLean.Tensor.Options

/-!
# The options check

`TorchLean.Options.check roots examples texts` checks the user-facing files of a library against
the option tables (`plain_options`) and the words (`declareWords`), and fails with one line per
finding, each saying what to write instead. `roots` are the library's root namespaces, `examples`
the folders of its example modules, which the check reads through their `.ilean` files (so the
examples are built first), and `texts` the folders and files of its Markdown, Python and Lean
sources, whose comments, code blocks and code spans it reads. Optional arguments add guide pages,
read whole (`pages`), the folders of test modules (`tests`), the types of settings that are data
rather than options, each with its reason (`data`), and the path of the table of spellings to write
(`table?`), and the folders of pages that their own package checks (`elsewhere`). TorchLean's lint
calls it in one line, and a library that builds on TorchLean calls it the same way with its own
roots. `TorchLean.Options.checkPages roots pages` checks guide pages in the environment of their
own imports, which the lint does not have (the guide's Verso): the guide's generator runs it.

The words of a library live in its words namespace (TorchLean's `TorchLean.Options.Words`), which
configuration code opens: the Lean files under `examples`, `pages` and `tests` and the Lean blocks
of the Markdown files, where they open it. Library modules never open it, and no proof (a
theorem, a lemma or an example) uses a word, so a word clashes with nothing that a library module
or a proof reads. The Lean files' `.ilean` files tell which names of a proof are words. A Lean block
of a Markdown file has none, since the check reads it and does not elaborate it, so there a proof
writes no name that reads as a word, plain where the words are open or with its namespace, for a
variable either.

The check reads Lean code with Lean's parser, in its own environment (`readSource`): a source's
commands, its blocks (`namespace`, `section`, `end`, `mutual`), its `open`s, each elaborated as
Lean's `open` elaborates it (`elabOpens`, through `Lean.Elab.elabOpenDecl`), so that an open
continued on its next line, an open from `_root_`, `hiding`, `renaming` and an open of a protected
name by name open what Lean opens, from where they stand to the `end` of their block, or for `cmd in
cmd'` to the end of `cmd'`, its `export`s, and its proofs, also after `set_option … in` and inside
another command (`#guard_msgs in`), and the `open … in`s inside its terms and tactic blocks. A
declaration `A.B.c` is read in the namespace `A.B`, as Lean elaborates it, and what the commands of
a source declare and the environment does not have, as a private declaration, is added to it with
its namespaces (`Source.env`). A proof that does not parse whole there, as one that writes a
notation of its own file, runs to the next command. A word is ambiguous where Lean resolves its
name, under an open of the configuration code or at the root, to another declaration
(`wordClashes`): in that environment, which holds the whole library, so that a word stays plain
where a file imports less or declares more later. A guide page's prose is no code (`codeOfPage`),
and each Lean block of a Markdown file is a source of its own (`leanBlocksOfMarkdown`).

The findings:

* a value of an option type written with a leading dot, or with its type's name where the value
  has a word (`Backend.Device.cuda` for `cuda`), outside the patterns of a match. In the example
  modules every value is found, with its type. In text a leading dot before a word is found
  wherever it stands, and one before another value only where a setting or a builder gives its
  type, since text does not show the type a leading dot is read in;
* a value that holds one of FloatLib's formats (a table's row reads the format), written in a
  setting with its type's name (`precision := Precision.binary32`), in the examples and in text,
  or plainly where the name reads that value rather than FloatLib's format: write FloatLib's name,
  `binary32`, which the file opens by name. And in text, a setting of a type that holds formats or
  a spec line that gives a format by another name, as the dtype tag `float32` for FloatLib's
  `binary32`;
* a user-facing Lean file (an example, a guide page, and configuration code of a test or of the
  Markdown) that opens the namespace of an option type, or opens a value of one by name, for one
  command too where the words are open, and a library module (a Lean file under `texts`) that opens
  a words namespace;
* a declaration in a words namespace, which `declareWords` alone declares in: in any Lean source it
  reads, by a command that writes the name, and in the module of one that the environment has, by
  any command, as one of a macro;
* a second name of a word or of one of FloatLib's formats, which an open's `renaming` gives, or of
  one of these or a value of an option type, which an `export` gives, in any Lean source it reads;
* a proof (a theorem, a lemma or an example) of an example, a test, a guide page or a Lean block of
  a Markdown file that uses a word: a proof writes each value with its type's name;
* an `open` of configuration code of a namespace that the environment does not have, whose names
  the check cannot see (outside the Lean files under `elsewhere`);
* a word of the roots that is ambiguous, because configuration code that opens some namespace
  where a words namespace is open too sees another declaration of its name there
  (`Activation.softplus` where an example opens `TorchLean.Activation`), so that the word would
  make that name ambiguous; or because a declaration at the root has its name, a setting of an
  option type is called so, or two option types have a constructor with arguments of that name. A
  word named like a value that holds one format, which is FloatLib's format's name to write
  instead. And a name of a value of the roots' tables that is none of these but no word either;
* a type of the roots that a defaulted field or a named parameter with a default takes, an
  inductive type other than a structure, with no table and not listed as data.

The table of spellings has the three columns type, value and spelling, one row for each value of
each table of the roots: the word, FloatLib's format, the object, or the value's name where it has
none of them.
-/

public meta section

namespace TorchLean.Options

open Lean Meta Elab Term Command

/-- The head constant of a binder or field type: through `optParam`, `autoParam`, `Option`,
`List` and `Array`, and through implicit and instance binders, as the shape of
`{s : Shape} → optim.Muon.Backend α s`. -/
partial def settingHead? (type : Expr) : Option Name :=
  if let .forallE _ _ body bi := type then
    if bi.isExplicit then none else settingHead? body
  else
  match type.getAppFn.constName? with
  | some n =>
    if (n == ``optParam || n == ``autoParam) && type.getAppNumArgs == 2 then
      settingHead? (type.getArg! 0)
    else if (n == ``Option || n == ``List || n == ``Array) && type.getAppNumArgs == 1 then
      settingHead? type.appArg!
    else some n
  | none => none

/-- What the check knows of the tables, the words and the settings. -/
structure Tables where
  /-- Each registered type with its table. -/
  entries : Std.HashMap Name Entry := {}
  /-- Each value with its type. -/
  valueType : Std.HashMap Name Name := {}
  /-- Each value name (the last component) with the values of that name. -/
  byName : Std.HashMap String (Array Name) := {}
  /-- Each field or parameter name with the registered types it takes. -/
  settings : Std.HashMap String (Array Name) := {}
  /-- Each value that a word can stand for, with its number of explicit arguments. -/
  wordValues : Std.HashMap Name Nat := {}
  /-- Each value with the word that spells it. -/
  wordOfValue : Std.HashMap Name Name := {}
  /-- The registered types with parameters or indices, whose values' types a positional argument
  may leave open. -/
  parameterized : Std.HashSet Name := {}
  /-- The names of the words that the libraries of the environment declare. -/
  words : Std.HashSet String := {}
  /-- Each value that holds one of FloatLib's formats, with the format (`Precision.binary32` with
  `FloatFormat.binary32`): a table's row reads the format. -/
  formatOfValue : Std.HashMap Name Name := {}
  /-- The name of each value that holds one format, with that format, where the two names differ,
  as the dtype tag `float32` with FloatLib's `binary32`. -/
  aliases : Std.HashMap String Name := {}
  /-- The option types with a value that holds one of FloatLib's formats, as `Precision`. -/
  formatHolders : Std.HashSet Name := {}
  /-- The words namespaces of the libraries of the environment. -/
  wordSpaces : Std.HashSet Name := {}
  /-- The declarations that an `open` can make plain, by their last component, the values of the
  tables aside (`plainDeclarations`). -/
  others : Std.HashMap String (Array Name) := {}
  /-- The names `c` of a declaration `T.c` of a type `T` that has no table, an inductive type, a
  structure or a definition of a type, as the port kind `Port.value` or the schedule
  `ReductionSchedule.halving`: text cannot tell which type a leading dot `.c` reads, so `.c` is no
  word's spelling there. -/
  shared : Std.HashSet String := {}

/-- Whether a name is under one of the roots. -/
def underRoots (roots : List Name) (n : Name) : Bool :=
  roots.any (·.isPrefixOf n)

/-- Read the tables, the words and the settings of the roots once. -/
def readTables (roots : List Name) : MetaM Tables := do
  let env ← getEnv
  let mut t : Tables := {}
  for e in wordEntries env do
    if e.word?.isSome then
      t := { t with words := t.words.insert e.name.toString,
                    wordSpaces := t.wordSpaces.insert e.root }
  for e in tables env do
    t := { t with entries := t.entries.insert e.type e }
    for sp in e.spellings do
      if let some f := sp.format? then
        -- a row from one of FloatLib's formats: the value holds that format, and has no word
        t := { t with formatOfValue := t.formatOfValue.insert sp.value f,
                      formatHolders := t.formatHolders.insert e.type }
        let last := sp.value.componentsRev.head!.toString
        if last != sp.text then t := { t with aliases := t.aliases.insert last f }
        continue
      -- a row's spelling first, as an object that is a word
      if (wordOf? env (.mkSimple sp.text)).isSome && !t.wordOfValue.contains sp.value then
        t := { t with wordOfValue := t.wordOfValue.insert sp.value (.mkSimple sp.text) }
  let addValue (t : Tables) (type value : Name) : Tables :=
    let last := value.componentsRev.head!.toString
    { t with valueType := t.valueType.insert value type
             byName := t.byName.insert last ((t.byName.getD last #[]).push value) }
  for (type, _) in t.entries.toList do
    match env.find? type with
    | some (.inductInfo info) =>
      if info.numParams + info.numIndices > 0 then
        t := { t with parameterized := t.parameterized.insert type }
    | some info => if info.type.isForall then
        t := { t with parameterized := t.parameterized.insert type }
    | none => pure ()
    if let some (.inductInfo info) := env.find? type then
      for c in info.ctors do
        t := addValue t type c
        if let some n ← valueArity? type c true then
          t := { t with wordValues := t.wordValues.insert c n }
  for (name, info) in env.constants.toList do
    if isGenerated env name then continue
    -- definitions in the namespace of a registered type whose type ends in it
    if let .defnInfo d := info then
      let pre := name.getPrefix
      if t.entries.contains pre then
        let ok ← forallTelescopeReducing d.type fun _ body => do
          return (← whnfR body).getAppFn.constName? == some pre
        if ok then
          t := addValue t pre name
          if let some n ← valueArity? pre name false then
            t := { t with wordValues := t.wordValues.insert name n }
    unless underRoots roots name do continue
    -- fields of structures and named parameters of definitions
    let mut names : Array (String × Name) := #[]
    if isStructure env name then
      for f in getStructureFieldsFlattened env name (includeSubobjectFields := false) do
        if let some proj := getProjFnForField? env name f then
          if let some pinfo := env.find? proj then
            let body := Id.run do
              let mut b := pinfo.type
              while b.isForall do b := b.bindingBody!
              return b
            if let some h := settingHead? body then
              names := names.push (f.toString, h)
    else if info matches .defnInfo _ then
      let mut type := info.type
      while type.isForall do
        let n := type.bindingName!
        if !n.hasMacroScopes && !n.isAnonymous then
          if let some h := settingHead? type.bindingDomain! then
            names := names.push (n.toString, h)
        type := type.bindingBody!
    for (n, h) in names do
      if t.entries.contains h then
        let old := t.settings.getD n #[]
        unless old.contains h do t := { t with settings := t.settings.insert n (old.push h) }
  return t

/-- How the table of `type` writes `value`: FloatLib's name of the format it holds, its word, its
object, the type it is coerced from, or its name. -/
def spelling (t : Tables) (type value : Name) : String := Id.run do
  if let some f := t.formatOfValue.get? value then return f.componentsRev.head!.toString
  if let some w := t.wordOfValue.get? value then return w.toString
  let named := (value.replacePrefix `TorchLean .anonymous).toString
  let some e := t.entries.get? type | return named
  match e.spellings.find? (·.value == value) with
  | some sp =>
    if sp.text.startsWith "a value of" then
      return s!"the {sp.text.drop 11} value itself"
    return sp.text
  | none => return named

/-- A spelling in a message: as code, or as it is when it describes the value. -/
def render (spelling : String) : String :=
  if spelling.startsWith "the " then spelling else s!"`{spelling}`"

/-- Whether `c` can end an identifier or a term, so that a dot after it is field notation, as
after the placeholder in `(·.name)`, or ends a file name pattern, as in `*.npy`. -/
def closesTerm (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\'' || c == '!' || c == '?' || c == ')' || c == ']' ||
    c == '}' || c == '⟩' || c == '.' || c == '»' || c == '`' || c == '·' || c == '*' ||
    (c.val > 127 && !"⟨←→∀∃λ×≤≥≠∘↑".contains c)

/-- Whether the text before a value, on its line, makes it a pattern of a match: an arm, the
first of its line or one after another, or the right side of `matches`. -/
def inPattern (before : String) : Bool :=
  let trimmed := before.trimAsciiStart.toString
  let last := before.trimAsciiEnd.toString
  (trimmed.startsWith "|" && !(trimmed.splitOn "=>").length > 1) || last.endsWith "|" ||
    last.endsWith "matches"

/-- The leading-dot values `(name, column)` of a line: a `.` followed by a lower-case letter, after
no character that ends a term. -/
def dotValues (line : String) : Array (String × Nat) := Id.run do
  let cs := line.toList.toArray
  let mut out := #[]
  for i in [0:cs.size] do
    if cs[i]! == '.' && i + 1 < cs.size && cs[i+1]!.isLower &&
        (i == 0 || !closesTerm cs[i-1]!) then
      let mut j := i + 1
      while j < cs.size && (cs[j]!.isAlphanum || cs[j]! == '_') do j := j + 1
      out := out.push (String.ofList (cs.extract (i+1) j).toList, i)
  return out

/-- The dotted names `(path, column)` of a line: identifiers of two or more components that start
no field access, as `nn.Mode.eval`. -/
def dottedNames (line : String) : Array (String × Nat) := Id.run do
  let cs := line.toList.toArray
  let isId (c : Char) : Bool := c.isAlphanum || c == '_' || c == '\''
  let mut out := #[]
  let mut i := 0
  while i < cs.size do
    if cs[i]!.isAlpha && (i == 0 || (!isId cs[i-1]! && cs[i-1]! != '.' && cs[i-1]! != '@' &&
        cs[i-1]! != '`')) then
      let mut j := i
      let mut dots := 0
      while j < cs.size && (isId cs[j]! || (cs[j]! == '.' && j + 1 < cs.size &&
          cs[j+1]!.isAlpha)) do
        if cs[j]! == '.' then dots := dots + 1
        j := j + 1
      if dots > 0 then out := out.push (String.ofList (cs.extract i j).toList, i)
      i := j
    else
      i := i + 1
  return out

/-- The text `before` with trailing spaces, an opening parenthesis and named arguments
`(x := …)` removed from its end. -/
partial def stripTail (before : String) : String :=
  let b := before.trimAsciiEnd.toString
  if b.endsWith "(" then stripTail (b.dropEnd 1).toString
  else if b.endsWith ")" then
    -- a named argument `(x := …)` ends here: drop it when its opening parenthesis is found
    let cs := b.toList.toArray
    Id.run do
      let mut depth := 0
      let mut k := cs.size
      while k > 0 do
        k := k - 1
        if cs[k]! == ')' then depth := depth + 1
        else if cs[k]! == '(' then
          depth := depth - 1
          if depth == 0 then break
      let group := String.ofList (cs.extract k cs.size).toList
      if (group.splitOn ":=").length > 1 then
        return stripTail (String.ofList (cs.extract 0 k).toList)
      return b
  else b

/-- The registered type that a text context gives a value named `name`: a setting `field := `,
`field := some `, `(field := `, a builder argument, or a backend selection's constructor
`maintained` or `supplied` written with a leading dot. -/
def contextType? (t : Tables) (before name : String) : Option Name := Id.run do
  let values := t.byName.getD name #[]
  if values.isEmpty then return none
  let typeOf (ty : Name) : Option Name :=
    if values.any (t.valueType.get? · == some ty) then some ty else none
  let b := before.trimAsciiEnd.toString
  let b := if b.endsWith "(" then (b.dropEnd 1).trimAsciiEnd.toString else b
  let b := if b.endsWith "some" then (b.dropEnd 4).trimAsciiEnd.toString else b
  if b.endsWith ":=" then
    let lhs := (b.dropEnd 2).trimAsciiEnd.toString
    let field := String.ofList (lhs.toList.reverse.takeWhile fun c =>
      c.isAlphanum || c == '_' || c == '?' || c == '!' || c == '\'').reverse
    for ty in t.settings.getD field #[] do
      if let some ty := typeOf ty then return some ty
    return none
  let tail := stripTail before
  for (builder, ty) in [("nn.op", `TorchLean.Op), ("Ops.apply", `TorchLean.Op),
      ("GraphM.apply", `TorchLean.Op), ("nn.activation", `TorchLean.Activation.Kind),
      (".maintained", `TorchLean.Backend.Device), (".open", `TorchLean.Trainer.Session.Scalar)] do
    if tail.endsWith builder then
      if let some ty := typeOf ty then return some ty
  if name == "maintained" || name == "supplied" then
    return typeOf `TorchLean.Backend.Selection
  return none

/-- The text `before` a value on its line, or where the value starts its line, the nearest line
above that is not blank: `above k` is the `k`-th line above, none when there is none. -/
partial def textBefore (above : Nat → Option String) (before : String) (k : Nat := 1) : String :=
  if !before.trimAscii.toString.isEmpty then before
  else match above k with
    | some line => textBefore above line (k + 1)
    | none => before

/-- Whether a code span holds one leading-dot name and nothing else, as `` `.closed` `` or
`` `.npy` ``: prose that mentions a value or a file extension, not code that a user writes. -/
def mentionOnly (span : String) : Bool :=
  match span.toList with
  | '.' :: c :: rest => c.isLower && rest.all fun c => c.isAlphanum || c == '_'
  | _ => false

/-- The code of numbered lines of Markdown or of comments: the lines of fenced blocks and the
code spans of the other lines, except the spans that only mention a value (`mentionOnly`), as the
guide pages' text, read whole, reads them too. -/
def codeOfLines (lines : Array (Nat × String)) : Array (Nat × String) := Id.run do
  let mut out := #[]
  let mut fence := false
  for (n, line) in lines do
    let s := line.trimAsciiStart.toString
    if s.startsWith "```" || s.startsWith "~~~" then
      fence := !fence
      continue
    if fence then
      out := out.push (n, line)
    else
      let parts := (line.splitOn "`").toArray
      let mut k := 1
      while k < parts.size do
        unless mentionOnly parts[k]! do out := out.push (n, parts[k]!)
        k := k + 2
  return out

/-- The numbered lines of a guide page without its expected outputs, the ```` ```leanOutput ````
blocks, which hold what Lean prints rather than what a user writes. -/
def withoutOutputs (lines : Array (Nat × String)) : Array (Nat × String) := Id.run do
  let mut out := #[]
  let mut inOutput := false
  for (n, line) in lines do
    let s := line.trimAsciiStart.toString
    if inOutput then
      if s.startsWith "```" then inOutput := false
      continue
    if s.startsWith "```leanOutput" then
      inOutput := true
      continue
    out := out.push (n, line)
  return out

/-- The code of a Markdown file: its fenced blocks and its code spans, by line number. -/
def codeOfMarkdown (text : String) : Array (Nat × String) :=
  codeOfLines ((text.splitOn "\n").toArray.mapIdx fun i l => (i + 1, l))

/-- The comments of a Lean source, each line with its line number: line comments and the lines of
block comments and docstrings. -/
def commentsOfLean (text : String) : Array (Nat × String) := Id.run do
  let mut out := #[]
  let mut depth := 0
  let mut n := 0
  for line in text.splitOn "\n" do
    n := n + 1
    let cs := line.toList.toArray
    let mut buf := ""
    let mut i := 0
    while i < cs.size do
      if depth == 0 && i + 1 < cs.size && cs[i]! == '-' && cs[i+1]! == '-' then
        buf := buf ++ String.ofList (cs.extract (i+2) cs.size).toList
        break
      if i + 1 < cs.size && cs[i]! == '/' && cs[i+1]! == '-' then
        depth := depth + 1; i := i + 2; continue
      if depth > 0 && i + 1 < cs.size && cs[i]! == '-' && cs[i+1]! == '/' then
        depth := depth - 1; i := i + 2; continue
      if depth > 0 then buf := buf.push cs[i]!
      i := i + 1
    out := out.push (n, buf)
  return out

/-- The value that a dotted name `path` names: a registered value whose name ends in `path`. -/
def dottedValue? (t : Tables) (path : String) : Option Name := Id.run do
  let comps := path.splitOn "."
  let some last := comps.getLast? | return none
  for v in t.byName.getD last #[] do
    let full := v.toString
    if full == path || full.endsWith ("." ++ path) then return some v
  return none

/-- Whether the text `before` a key, on its line, puts the key where a spec line has one: at the
start of the line where a spec line may start there (`atStart`) or at the start of a code span,
after the scope of a clause (`for layers embed: dtype = …`), or among the arguments of a format
(`blocks(e4m3, scale = binary32)`). Not after a command or another term, as the equation of
`#check single = single`. -/
def specKeyContext (before : String) (atStart : Bool := true) : Bool := Id.run do
  let s := before.trimAscii.toString
  if s.isEmpty then return atStart
  if s.endsWith "`" then return true
  if s.startsWith "for " && s.endsWith ":" then return true
  -- an argument of a format: an open parenthesis right after a name, before the key
  let cs := s.toList.toArray
  let mut depth := 0
  let mut k := cs.size
  while k > 0 do
    k := k - 1
    if cs[k]! == ')' then depth := depth + 1
    else if cs[k]! == '(' then
      if depth == 0 then return k > 0 && (cs[k-1]!.isAlphanum || cs[k-1]! == '_')
      depth := depth - 1
  return false

/-- The identifiers `(key, name, column, spec)` that a line gives as a value: right after `:=`, or
after a lone `=` with a space before it where a spec line has its key (`spec`, `specKeyContext`, at
the start of the line where `atStart` says a spec line may start there), or after `some` there,
and alone, the line, a list or a record ending after them (so not a function applied to
arguments), each with the identifier just before the `:=` or the `=`, the setting or the key that
the value is given to. A tag such as `dtype=binary32`, with no space, is data, not a
setting. -/
def givenValues (line : String) (atStart : Bool := true) :
    Array (String × String × Nat × Bool) := Id.run do
  let cs := line.toList.toArray
  let isId (c : Char) : Bool := c.isAlphanum || c == '_' || c == '\''
  let mut out := #[]
  for i in [0:cs.size] do
    unless cs[i]! == '=' do continue
    if i + 1 < cs.size && cs[i+1]! == '=' then continue
    if i > 0 && "=<>!≠≤≥".contains cs[i-1]! then continue
    -- a lone `=` is a spec line's only with a space before it
    if i > 0 && cs[i-1]! != ':' && cs[i-1]! != ' ' then continue
    let spec := i == 0 || cs[i-1]! != ':'
    -- the setting or the key: the identifier before the `:=` or the `=`
    let mut b := if spec then i else i - 1
    while b > 0 && cs[b-1]! == ' ' do b := b - 1
    let mut a := b
    while a > 0 && isId cs[a-1]! do a := a - 1
    let key := String.ofList (cs.extract a b).toList
    if spec && !specKeyContext (String.ofList (cs.extract 0 a).toList) atStart then continue
    let mut j := i + 1
    while j < cs.size && cs[j]! == ' ' do j := j + 1
    let word (k : Nat) : String := String.ofList ((cs.extract k cs.size).toList.takeWhile isId)
    if word j == "some" then
      j := j + 4
      while j < cs.size && cs[j]! == ' ' do j := j + 1
    let w := word j
    if w.isEmpty || !(cs[j]!.isAlpha) then continue
    -- the value alone, not a function applied to arguments: the line, a list or a record ends,
    -- or a comment starts
    let mut k := j + w.length
    while k < cs.size && cs[k]! == ' ' do k := k + 1
    unless k == cs.size || ",})]`".contains cs[k]! ||
        (k + 1 < cs.size && cs[k]! == '-' && cs[k+1]! == '-') do continue
    out := out.push (key, w, j, spec)
  return out

/-- The findings of lines of code: a leading-dot value whose context gives a registered type, a
leading dot before a word wherever it stands (a positional argument, an element of a list, the
line after the function it is applied by), since the word spells every value of its name, and a
value with a word written with its type's name in a setting's context. Text alone does not show
the type a leading dot is read in, so a leading dot before a name that is no word is a finding
only in a setting's or a builder's context, and one before a word only where no type without a
table has a value of that name (`Tables.shared`). And a format given by another name in a setting
of a type that holds formats or in a spec line, as the dtype tag `float32` for FloatLib's
`binary32`; and a value that holds one of FloatLib's formats written with its type's name in a
setting's context. A key at the start of an indented line of code is a spec line's only under a
`spec` command: where the outermost line above it in its run of lines, among those indented less,
starts a spec, so the continued equation of a definition is no spec line. In the proofs of the text,
which stand at `proofs` (`Source.proofs`), a value keeps its type's name, since a proof never uses a
word. -/
def textFindings (t : Tables) (file : String) (lines : Array (Nat × String))
    (proofs : Array (Lsp.Position × Lsp.Position) := #[]) : Array String :=
  let indent (s : String) : Nat := (s.toList.takeWhile (· == ' ')).length
  (Array.range lines.size).foldl (init := #[]) fun acc i => Id.run do
    let (n, line) := lines[i]!
    let mut acc := acc
    let atStart := Id.run do
      let mut depth := indent line
      let mut top? : Option String := none
      let mut k := i
      while k > 0 && depth > 0 do
        let (m, l) := lines[k-1]!
        unless m + 1 == lines[k]!.1 do break
        k := k - 1
        if !l.trimAscii.toString.isEmpty && indent l < depth then
          depth := indent l
          top? := some l
      return top?.all (·.trimAscii.toString.startsWith "spec ")
    for (key, name, _, spec) in givenValues line atStart do
      let some f := t.aliases.get? name | continue
      -- a spec line's key, or a setting of a type that holds formats: after another `:=` the name
      -- is another declaration's, as the value of a definition
      unless spec || (t.settings.getD key #[]).any t.formatHolders.contains do continue
      let fname := f.componentsRev.head!
      acc := acc.push s!"{file}:{n}: `{name}` names FloatLib's format `{fname}` by another \
        name; write `{fname}`"
    let inProof (col : Nat) : Bool :=
      let p : Lsp.Position := ⟨n - 1, Lean.String.codepointPosToUtf16Pos line col⟩
      proofs.any fun (a, b) => a ≤ p && p < b
    -- the `k`-th line above, where the numbered lines have it
    let above (k : Nat) : Option String := do
      guard (k ≤ i)
      let (m, l) ← lines[i - k]?
      guard (m + k == n)
      return l
    for (name, col) in dotValues line do
      let before := String.ofList (line.toList.take col)
      if inPattern before then continue
      let before := textBefore above before
      if let some ty := contextType? t before name then
        let value := (t.byName.getD name #[]).find? (t.valueType.get? · == some ty)
          |>.getD name.toName
        let write := if inProof col && t.wordOfValue.contains value then
            s!"`{value.replacePrefix `TorchLean .anonymous}`"
          else render (spelling t ty value)
        acc := acc.push s!"{file}:{n}: `.{name}` is a value of `{ty}` written with a leading \
          dot; write {write}"
      else if t.words.contains name && !t.shared.contains name then
        let write := if inProof col then "the value with its type's name"
          else s!"the word `{name}`, or a value of another type with its type's name"
        acc := acc.push s!"{file}:{n}: `.{name}` is written with a leading dot; write {write}"
    for (path, col) in dottedNames line do
      let some v := dottedValue? t path | continue
      -- a path that another declaration's name also ends with may be that declaration
      let last := v.componentsRev.head!.toString
      if (t.others.getD last #[]).any fun o =>
          o.toString == path || o.toString.endsWith ("." ++ path) then continue
      let before := String.ofList (line.toList.take col)
      if inPattern before then continue
      let before := textBefore above before
      let ty := t.valueType.getD v .anonymous
      if let some f := t.formatOfValue.get? v then
        -- a value that holds one format, in a setting of its type: FloatLib's name of the format
        if contextType? t before last == some ty then
          let fname := f.componentsRev.head!
          acc := acc.push s!"{file}:{n}: `{path}` is a value of `{ty}` written with its type's \
            name; write `{fname}`, FloatLib's format, opened by name \
            (`open {f.getPrefix} ({fname})`)"
        continue
      let some w := t.wordOfValue.get? v | continue
      if inProof col then continue
      -- a value of a type with parameters needs a setting's type: a builder's argument leaves
      -- the parameters to the value
      if t.parameterized.contains ty then
        let b := before.trimAsciiEnd.toString
        let b := if b.endsWith "(" then (b.dropEnd 1).trimAsciiEnd.toString else b
        let b := if b.endsWith "some" then (b.dropEnd 4).trimAsciiEnd.toString else b
        unless b.endsWith ":=" do continue
      if contextType? t before (v.componentsRev.head!.toString) == some ty then
        acc := acc.push s!"{file}:{n}: `{path}` is a value of `{ty}` written with its type's \
          name; write `{w}`"
    return acc

/-- The files under `path` with extension `ext`, sorted, or `path` itself when it is such a
file. -/
def filesUnder (path : System.FilePath) (ext : String) : IO (Array System.FilePath) := do
  unless ← path.isDir do
    return if (← path.pathExists) && path.extension == some ext then #[path] else #[]
  let all ← path.walkDir fun p => return p.fileName != some ".lake" && p.fileName != some "_out"
  return (all.filter (·.extension == some ext)).qsort (·.toString < ·.toString)

/-- The Lean code of a source: a Verso page's header, its lines before `#doc`, and the lines of
its ```` ```lean ```` blocks, every other line empty, so that no line of a page's prose reads as a
command; the whole source when it has no `#doc` line. -/
def codeOfPage (text : String) : String := Id.run do
  let lines := text.splitOn "\n"
  unless lines.any (·.startsWith "#doc") do return text
  let mut out := #[]
  let mut doc := false
  let mut fence := false
  for line in lines do
    let s := line.trimAsciiStart.toString
    if !doc then
      doc := line.startsWith "#doc"
      out := out.push (if doc then "" else line)
    else if fence then
      fence := !s.startsWith "```"
      out := out.push (if fence then line else "")
    else
      fence := s.startsWith "```lean" && !s.startsWith "```leanOutput"
      out := out.push ""
  return "\n".intercalate out.toList

/-- The Lean blocks of a Markdown file, the fenced blocks whose language is `lean`, each as a Lean
source of its own with the file's line numbers: its lines in their places, every line before
them empty, and nothing after them. -/
def leanBlocksOfMarkdown (text : String) : Array String := Id.run do
  let lines := (text.splitOn "\n").toArray
  let mut blocks : Array (Nat × Nat) := #[]
  let mut start? : Option (Nat × Bool) := none
  for i in [0:lines.size] do
    let s := lines[i]!.trimAsciiStart.toString
    unless s.startsWith "```" || s.startsWith "~~~" do continue
    match start? with
    | none => start? := some (i, (s.drop 3).trimAsciiStart.toString.startsWith "lean")
    | some (a, lean) =>
      if lean then blocks := blocks.push (a + 1, i)
      start? := none
  return blocks.map fun (a, b) => "\n".intercalate
    ((lines.extract 0 b).mapIdx fun i l => if a ≤ i then l else "").toList

/-- One `open` of a Lean source: the namespace as written, what it opens as Lean elaborates it, and
where its names are open. The positions are those of an `.ilean` file, lines and columns counted
from zero. -/
structure OpenScope where
  /-- The namespace opened, as written. -/
  ns : Name
  /-- The namespaces whose names it opens; none when the environment has no such namespace. -/
  opened : Array Name
  /-- Whether it opens for one command, term or tactic block only, `open … in`. -/
  one : Bool
  /-- Where the `open` starts. -/
  start : Lsp.Position
  /-- Where its own text ends, before the command, term or tactic block of an `open … in`: up to
  there it names what it opens, and reads none of it. -/
  named : Lsp.Position
  /-- Where its names are no longer open: the `end` of its block, or for `open … in` the end of what
  it opens them for; the end of the source when they stay open up to there. -/
  stop : Lsp.Position
  /-- What it opens, as Lean's `open` elaborates it: empty when it names what the environment does
  not have. -/
  decls : List OpenDecl

/-- Whether an `open` makes a name `c` plain: every name of a namespace it opens but those it
hides, and the names it opens by name. -/
def OpenScope.shows (o : OpenScope) (c : String) : Bool :=
  o.decls.any fun
    | .simple _ hidden => !hidden.contains c.toName
    | .explicit id _ => id == c.toName

/-- Whether an `open` makes the declaration `decl` plain under its last name `c`. -/
def OpenScope.makesPlain (o : OpenScope) (c decl : Name) : Bool :=
  o.decls.any fun
    | .simple ns hidden => ns ++ c == decl && !hidden.contains c
    | .explicit id d => id == c && d == decl

/-- Whether two `open`s are both open somewhere. -/
def OpenScope.meets (o w : OpenScope) : Bool :=
  o.start < w.stop && w.start < o.stop

/-- The `open`s of the body of an `open` command, each as Lean elaborates it where the namespace
`current` is current and `decls` are open, the newest first: one for each namespace of
`open A B`, each read where the earlier ones are open, as `open Lean Elab` opens `Lean.Elab`, and
one for `open N (x y)`, `open N hiding x` and `open N renaming x → y`, with the namespace as
written and the declarations it opens, none when the environment does not have what it names.
`open scoped`, which opens no names, gives none. -/
def elabOpens (current : Name) (decls : List OpenDecl) (body : Syntax) :
    MetaM (Array (Name × List OpenDecl)) := do
  let env ← getEnv
  if body.isOfKind ``Parser.Command.openScoped then return #[]
  if body.isOfKind ``Parser.Command.openSimple then
    let mut acc := decls
    let mut out := #[]
    for id in body[0].getArgs do
      let new := (ResolveName.resolveNamespace env current acc id.getId).map (.simple · [])
      acc := new ++ acc
      out := out.push (id.getId, new)
    return out
  let saved ← saveState
  let new ← try
      let all ← withTheReader Core.Context
          (fun c => { c with currNamespace := current, openDecls := decls }) <|
        withEnableInfoTree false <| elabOpenDecl ⟨body⟩
      pure (all.take (all.length - decls.length))
    catch _ => pure []
  saved.restore
  return #[(body[0].getId, new)]

/-- What a Lean source opens and declares, read by Lean's parser in the environment of the check:
its `open`s, its `export`s, its blocks, its proofs and its identifiers named like a word, each with
its positions, the end excluded. -/
structure Source where
  /-- The environment of the check with what the source itself declares and exports and that
  environment does not have, its private declarations and those of a block of Markdown, each as an
  alias of its own name. -/
  env : Environment
  /-- The `open`s, with where their names are open. -/
  opens : Array OpenScope := #[]
  /-- The declarations that the `export`s name, each with the line of its `export`. -/
  exports : Array (Nat × Name) := #[]
  /-- The blocks, each with the namespace current in it, an inner one before those around it. A
  declaration `A.B.c` is in the blocks `A` and `A.B`, which Lean opens for it. -/
  blocks : Array (Lsp.Position × Lsp.Position × Name) := #[]
  /-- The declarations that stand in no block of their namespace, each with its command: one written
  from the root (`_root_.A.c`), and one of another command than Lean's declarations, as
  `alias A.c := d` or `initialize A.c : T ← e`. -/
  outside : Array (Lsp.Position × Lsp.Position × Name) := #[]
  /-- The theorems, lemmas and examples. -/
  proofs : Array (Lsp.Position × Lsp.Position) := #[]
  /-- The identifiers with a component that is the name of a word (`identifiers`), as `cpu`,
  `cpu.describe` and `Options.Words.cpu`: the name as it is written, where it stands, and where its
  command starts and ends, or for a `variable`, which the later commands see, the end of the
  source. -/
  names : Array (Name × Lsp.Position × Lsp.Position × Lsp.Position) := #[]
  /-- The commands that do not parse whole in the check, as one that writes a notation of its own
  file, whose identifiers are read as tokens (`identifierTokens`). -/
  broken : Array (Lsp.Position × Lsp.Position) := #[]

/-- The namespace current at a position of a source. -/
def Source.namespaceAt (src : Source) (p : Lsp.Position) : Name :=
  match src.blocks.find? fun (a, b, _) => a ≤ p && p < b with
  | some (_, _, ns) => ns
  | none => .anonymous

/-- The state of reading a source (`readCommand`). -/
structure Reading where
  /-- The blocks open, the outermost first: each its namespace component (`none` for a section),
  where it starts, the `open`s in it, by their index in `opens`, and what they open, the newest
  first. As in Lean, `namespace A.B` and `section A.B` open a block for each component. -/
  blocks : Array (Option Name × Lsp.Position × Array Nat × List OpenDecl) :=
    #[(none, ⟨0, 0⟩, #[], [])]
  /-- What is read so far; the blocks are those closed. -/
  source : Source

/-- The namespace current in the blocks of a reading; `_root_`, as in
`with_weak_namespace _root_.A`, starts again from the root. -/
def Reading.current (r : Reading) : Name :=
  r.blocks.foldl (init := .anonymous) fun n (b, _, _, _) => match b with
    | some m => if m == rootNamespace then .anonymous else n ++ m
    | none => n

/-- What the `open`s of the blocks of a reading open, the newest first. -/
def Reading.decls (r : Reading) : List OpenDecl :=
  r.blocks.foldl (init := []) fun ds (_, _, _, d) => d ++ ds

/-- Close the innermost block of a reading at `stop`: its `open`s are open up to there. -/
def Reading.close (r : Reading) (stop : Lsp.Position) : Reading :=
  match r.blocks.back? with
  | none => r
  | some (_, start, opens, _) =>
    { blocks := r.blocks.pop
      source := { r.source with
        blocks := r.source.blocks.push (start, stop, r.current)
        opens := opens.foldl (init := r.source.opens) fun os i =>
          os.modify i ({ · with stop }) } }

/-- Whether a command declares a proof: a theorem, a lemma or an example. -/
def isProof (cmd : Syntax) : Bool :=
  (cmd.isOfKind ``Parser.Command.declaration &&
      (cmd[1].isOfKind ``Parser.Command.theorem || cmd[1].isOfKind ``Parser.Command.example)) ||
    cmd.getKind.componentsRev.head? == some `lemma

/-- The names that a command declares, as they are written: of a definition, a theorem, a lemma, a
type or a named instance, and of another command that takes the modifiers of a declaration, as
`alias a := b`, `alias ⟨a, b⟩ := c`, `initialize a : T ← e` and `class abbrev C := D`, the names
before its `:=`. -/
def declaredNames (cmd : Syntax) : Array Name :=
  if let some id := #[cmd[1][1], cmd[1][3][0]].find? (·.isOfKind ``Parser.Command.declId) then
    #[id[0].getId]
  else if cmd.isOfKind ``Parser.Command.declaration then #[]
  else
    let args := cmd.getArgs[1:].toArray.flatMap fun a =>
      if a.isOfKind nullKind then a.getArgs else #[a]
    (args.takeWhile (!·.isToken ":=")).filterMap fun a =>
      let id := if a.isOfKind ``Parser.Command.declId || a.isOfKind ``binderIdent then a[0] else a
      if id.isIdent then some id.getId else none

/-- The name of the field that holds the parent `type` of a structure, where the declaration gives
none: `toP` for the parent `A.P x`. -/
def parentName? (type : Syntax) : Option Name :=
  match (type.find? (·.isIdent)).map (·.getId.eraseMacroScopes) with
  | some (Name.str _ s) => some (.mkSimple ("to" ++ s))
  | _ => none

/-- The names of the constructors, the fields and the parents' fields that the declaration of a type
writes. -/
partial def memberNames (stx : Syntax) : Array Name :=
  if [``Parser.Command.ctor, ``Parser.Command.structCtor, ``Parser.Command.structSimpleBinder,
      ``Parser.Command.structExplicitBinder, ``Parser.Command.structImplicitBinder,
      ``Parser.Command.structInstBinder].contains stx.getKind then
    stx.getArgs.flatMap fun a =>
      (if a.isOfKind nullKind then a.getArgs else #[a]).filterMap fun a =>
        if a.isIdent then some a.getId else none
  else if stx.isOfKind ``Parser.Command.structParent then
    (if stx[0].isNone then parentName? stx[1] else some stx[0][0].getId).toArray
  else stx.getArgs.flatMap memberNames

/-- The names that a declaration of a type puts in the type's namespace, each with whether it is
protected, and none for another command: those it writes (`memberNames`), a structure's constructor
`mk` where it names none, and the eliminators that Lean makes for every type. -/
def typeMembers (cmd : Syntax) : Array (Name × Bool) := Id.run do
  let isAbbrev := cmd.isOfKind ``Parser.Command.classAbbrev
  let isStructure := isAbbrev || cmd[1].isOfKind ``Parser.Command.structure
  if !isStructure && ![``Parser.Command.inductive, ``Parser.Command.coinductive,
      ``Parser.Command.classInductive].contains cmd[1].getKind then #[]
  else
    let written := if isAbbrev then cmd.getArgs.back!.getArgs.filterMap (parentName? ·[0])
      else memberNames cmd[1]
    let unnamed := isStructure && (cmd.find? (·.isOfKind ``Parser.Command.structCtor)).isNone
    (written ++ if unnamed then #[`mk] else #[]).map (·, false) ++
      #[`rec, `recOn, `casesOn, `noConfusion].map (·, true)

/-- Register the namespace `ns` and those around it, as Lean does where a block opens it and where a
declaration is added to it. -/
def registerNamespaces (env : Environment) (ns : Name) : Environment :=
  match ns with
  | .str p _ => (registerNamespaces env p).registerNamespace ns
  | _ => env

/-- Add a declaration of the source that the environment does not have, a private one or one of a
block of Markdown, as an alias of its own name, which Lean resolves as it resolves the
declaration, with its namespaces. -/
def addDeclared (env : Environment) (n : Name) (isProtected : Bool) : Environment :=
  let env := registerNamespaces env n.getPrefix
  if env.contains n || !(getAliases env n (skipProtected := false)).isEmpty then env
  else addAlias (if isProtected then addProtected env n else env) n n

/-- Where a syntax tree starts in its source, or with `tail` where it ends. -/
def positionOf (fileMap : FileMap) (stx : Syntax) (tail : Bool := false) : Lsp.Position :=
  fileMap.utf8PosToLspPos ((if tail then stx.getTailPos? else stx.getPos?).getD 0)

/-- Read the `open`s of the body of an `open` that starts at `start`, with the declarations `extra`
that the `open … in`s around it open: open up to `stop?`, or with none to the end of the innermost
block. Returns what they open, the newest first. -/
def addOpens (fileMap : FileMap) (start : Lsp.Position) (body : Syntax) (extra : List OpenDecl)
    (stop? : Option Lsp.Position) : StateT Reading MetaM (List OpenDecl) := do
  let r ← get
  let named := positionOf fileMap body true
  let mut new := []
  for (ns, decls) in ← elabOpens r.current (extra ++ r.decls) body do
    new := decls ++ new
    let opened := decls.foldl (init := #[]) fun acc d =>
      let n := match d with
        | .simple ns _ => ns
        | .explicit _ d => d.getPrefix
      if acc.contains n then acc else acc.push n
    let o : OpenScope := { ns, opened, one := stop?.isSome, start, named, decls,
                           stop := stop?.getD start }
    modify fun r => Id.run do
      let r := { r with source.opens := r.source.opens.push o }
      if stop?.isSome then return r
      let some (b, a, opens, ds) := r.blocks.back? | return r
      return { r with blocks := r.blocks.pop.push (b, a, opens.push (r.source.opens.size - 1),
        decls ++ ds) }
  return new

/-- Read the `open … in`s inside a term or a tactic block, each open for its body. -/
partial def readInnerOpens (fileMap : FileMap) (stx : Syntax) (extra : List OpenDecl) :
    StateT Reading MetaM Unit := do
  if stx.isOfKind ``Parser.Term.open || stx.isOfKind ``Parser.Tactic.open then
    let new ← addOpens fileMap (positionOf fileMap stx) stx[1] extra
      (some (positionOf fileMap stx true))
    readInnerOpens fileMap stx[3] (new ++ extra)
  else if stx.isOfKind choiceKind then
    readInnerOpens fileMap stx[0] extra
  else
    for a in stx.getArgs do readInnerOpens fileMap a extra

/-- Read a command of a source, with the declarations `extra` that the `open … in`s around it open
for it, and `stop?`, the end of the command they open them for, where its own `open`s end. `cmd in
cmd'` reads `cmd'` under `cmd`, and an `open` there opens for `cmd'`; `namespace` and `section` open
blocks, one for each component of their name, and `end` closes as many as its name has components,
as Lean's do, and the `open`s of a block are open to its `end`; a declaration `A.B.c` is read in the
blocks of the namespace `A.B`, as Lean elaborates it, and another command that declares, as `alias`,
where it stands; `with_weak_namespace` reads its command in its namespace; an `export` names
declarations as the `open` of the same names does; the commands of a `mutual` block are read in
turn; a theorem, a lemma or an example is a proof; and the commands inside another command, as
`#guard_msgs in cmd`, are read for that command. An `open … in` inside a term or a tactic block
opens for its body. -/
partial def readCommand (fileMap : FileMap) (cmd : Syntax) (extra : List OpenDecl)
    (stop? : Option Lsp.Position) : StateT Reading MetaM Unit := do
  let start := positionOf fileMap cmd
  let stop := positionOf fileMap cmd true
  let openBlocks (components : List (Option Name)) : StateT Reading MetaM Unit := do
    modify fun r => { r with blocks := r.blocks ++ components.toArray.map (·, start, #[], []) }
    let current := (← get).current
    modifyEnv (registerNamespaces · current)
  let inNamespace (ns : Name) (read : StateT Reading MetaM Unit) : StateT Reading MetaM Unit := do
    openBlocks (ns.components.map some)
    read
    for _ in ns.components do modify (·.close stop)
  -- Lean's own `with_weak_namespace` or Mathlib's, which parse alike
  if cmd[0].isToken "with_weak_namespace" then
    inNamespace cmd[1].getId (readCommand fileMap cmd[2] extra stop?)
  else if cmd.isOfKind choiceKind then readCommand fileMap cmd[0] extra stop?
  else match cmd.getKind with
  | ``Parser.Command.in =>
    let inner := cmd[2]
    let stop := positionOf fileMap inner true
    if cmd[0].isOfKind ``Parser.Command.open then
      let new ← addOpens fileMap start cmd[0][1] extra (some stop)
      readCommand fileMap inner (new ++ extra) (some stop)
    else
      readCommand fileMap inner extra (some stop)
  | ``Parser.Command.open => discard <| addOpens fileMap start cmd[1] extra stop?
  | ``Parser.Command.export =>
    let r ← get
    -- `export N (x y)` reads its names as `open N (x y)` does
    let names := mkNode ``Parser.Command.openOnly cmd.getArgs[1:].toArray
    for (_, decls) in ← elabOpens r.current (extra ++ r.decls) names do
      for d in decls do
        if let .explicit c full := d then
          modify fun r => { r with source.exports := r.source.exports.push (start.line, full) }
          modifyEnv (addAlias · (r.current ++ c) full)
  | ``Parser.Command.namespace => openBlocks (cmd[1].getId.components.map some)
  | ``Parser.Command.section => openBlocks <|
      if cmd[2].isNone then [none] else cmd[2][0].getId.components.map fun _ => none
  | ``Parser.Command.end =>
    for _ in [0:if cmd[1].isNone then 1 else cmd[1][0].getId.getNumParts] do
      modify fun r => if r.blocks.size > 1 then r.close start else r
  | ``Parser.Command.mutual =>
    for c in cmd[1].getArgs do readCommand fileMap c extra stop?
  | _ =>
    if isProof cmd then
      modify fun r => { r with source.proofs := r.source.proofs.push (start, stop) }
    -- one of Lean's declarations, which Lean elaborates in the blocks of its name
    let isDeclaration := isProof cmd || cmd.isOfKind ``Parser.Command.declaration
    if isDeclaration || cmd[0].isOfKind ``Parser.Command.declModifiers then
      let isProtected := (cmd[0].find? (·.isOfKind ``Parser.Command.protected)).isSome
      let current := (← get).current
      let mut blocks : Name := .anonymous
      for written in declaredNames cmd do
        let rooted := rootNamespace.isPrefixOf written
        let full := if rooted then written.replacePrefix rootNamespace .anonymous
          else current ++ written
        if rooted || !isDeclaration then
          modify fun r => { r with source.outside := r.source.outside.push (start, stop, full) }
        else blocks := written.getPrefix
        modifyEnv (addDeclared · full isProtected)
        for (m, isProtected) in typeMembers cmd do
          modifyEnv (addDeclared · (full ++ m) isProtected)
      inNamespace blocks (readInnerOpens fileMap cmd extra)
    else
      -- a command inside another, as `#guard_msgs in example …`, read for that command: an
      -- argument of the command, or of an optional or repeated part of it
      let mut todo := cmd.getArgs.toList
      repeat
        match todo with
        | [] => break
        | a :: rest =>
          todo := rest
          if a.isOfKind ``Parser.Command.in || a.isOfKind ``Parser.Command.open ||
              a[0].isOfKind ``Parser.Command.declModifiers || isProof a then
            readCommand fileMap a extra (some (stop?.getD stop))
          else if a.isOfKind nullKind then
            todo := a.getArgs.toList ++ rest
          else
            readInnerOpens fileMap a extra

/-- Whether a command that did not parse whole is inside a term or a tactic block of the command
before it, which the parser left where it stopped: an `open … in` or a `set_option … in` with no
command after it. One with a command after it, as `open N in def …`, is a command of its own. -/
partial def isInner (cmd : Syntax) : Bool :=
  if cmd.isOfKind ``Parser.Command.in then cmd[2].isMissing || isInner cmd[2]
  else cmd.isOfKind ``Parser.Command.open || cmd.isOfKind ``Parser.Command.set_option

/-- The identifiers of a syntax tree that name a variable or a declaration: not those of a leading
dot (`.c`), of a projection (`e.c`, `e |>.c`), of a named argument (`(c := e)`) or of a field of a
structure instance (`{ c := e }`; `{ c }` reads the variable `c`). -/
partial def identifiers (stx : Syntax) : Array Syntax :=
  if stx.isIdent then #[stx]
  else
    let args := match stx.getKind with
      | ``Parser.Term.dotIdent => #[]
      | ``Parser.Term.proj => #[stx[0]]
      -- the value, the universes and the arguments, all but the field's name
      | ``Parser.Term.pipeProj => stx.getArgs.eraseIdx! 2
      | ``Parser.Term.namedArgument => #[stx[3]]
      | ``Parser.Term.structInstField => if stx[1].getNumArgs == 0 then #[stx[0]] else #[stx[1]]
      | _ => stx.getArgs
    args.flatMap identifiers

/-- The identifiers of a source from `start` to `stop`, read token by token, but for those after a
dot and the name of a tactic where one starts (`exact h`, first on its line or after a token such as
`by`): those of a command that does not parse whole, which no syntax tree has. -/
def identifierTokens (ictx : Parser.InputContext) (pmctx : Parser.ParserModuleContext)
    (start stop : String.Pos.Raw) : Array Syntax := Id.run do
  let tokens := Parser.getTokenTable pmctx.env
  let isTactic (n : Name) : Bool :=
    ((Parser.parserExtension.getState pmctx.env).categories.find? `tactic).any
      (·.tables.leadingTable.contains n)
  let run (p : Parser.ParserFn) (pos : String.Pos.Raw) : Parser.ParserState :=
    p.run ictx pmctx tokens { cache := Parser.initCacheForInput ictx.inputString, pos }
  let mut out := #[]
  let mut pos := start
  let mut previous := Syntax.missing
  while pos < stop do
    let space := run Parser.whitespace pos
    pos := space.pos
    if pos ≥ stop then break
    let lineStart := ictx.fileMap.lineStart (ictx.fileMap.toPosition pos).line
    let startsLine := (lineStart.extract ictx.inputString pos).all Char.isWhitespace
    let s := run (Parser.tokenFn []) pos
    -- a character that starts no token, as one of a notation, is passed over
    if space.hasError || s.hasError || s.pos ≤ pos then
      pos := pos.next ictx.inputString
      previous := .missing
    else
      let token := s.stxStack.back
      let afterDot := [".", "|>."].any (previous.isToken ·)
      let tacticStarts := startsLine || ["by", ";", "<;>", "·", "=>", "|"].any (previous.isToken ·)
      if token.isIdent && !afterDot && !(tacticStarts && isTactic token.getId) then
        out := out.push token
      previous := token
      pos := s.pos
  return out

/-- Read a Lean source, its commands one by one, as Lean's parser reads them in the environment of
the check (`Source`). Of a command that does not parse whole there, as one that writes a notation of
its own file, the parser gives the part before the error, or before the notation where that part is
a command by itself (`def a := b ≋ c`), and goes on at the next command, so the proofs and the
`open … in`s of that part are read to where the next command starts, and its identifiers as tokens
(`identifierTokens`); an `open … in` or a `set_option … in` that has no command after it is still
inside it, where a term or a tactic writes one (`isInner`). A line after a whole command that starts
at the margin with a name or `#` is no part of it: it is a command that the check does not know, and
is passed over. What the source declares and exports is added to the environment as it is read
(`Source.env`), so that the later `open`s of the source find it. -/
def readSource (text : String) : MetaM Source := withoutModifyingEnv do
  let ictx := Parser.mkInputContext text "<source>"
  let (_, state, _) ← Parser.parseHeader ictx
  let pmctx : Parser.ParserModuleContext := { env := ← getEnv, options := {} }
  -- the line after the last one
  let last : Lsp.Position := ⟨(text.splitOn "\n").length, 0⟩
  let later (a b : Lsp.Position) : Lsp.Position := if a < b then b else a
  let words : Std.HashSet Name := (wordEntries (← getEnv)).foldl (·.insert ·.name) {}
  let namesOf (ids : Array Syntax) (start stop : Lsp.Position) :=
    (ids.filter (·.getId.components.any words.contains)).map fun id =>
      (id.getId, positionOf ictx.fileMap id, start, stop)
  -- whether a command that ends at `tail` has nothing after it before the next one, at `pos`, but
  -- space, comments and commands that the check does not know
  let endsAt (tail pos : String.Pos.Raw) : Bool :=
    let next := (Parser.whitespace.run ictx pmctx (Parser.getTokenTable pmctx.env)
      { cache := Parser.initCacheForInput text, pos := tail }).pos
    let c := next.get text
    next ≥ pos || (ictx.fileMap.utf8PosToLspPos next).character == 0 && (c.isAlpha || c == '#')
  let mut state := state
  let mut r : Reading := { source := { env := ← getEnv } }
  -- the command before: what was read before it, where it starts and ends, where the variables it
  -- binds end, and whether it parsed whole
  let mut previous? : Option (Source × String.Pos.Raw × String.Pos.Raw × Lsp.Position × Bool) :=
    none
  repeat
    let (cmd, state', _) := Parser.parseCommand ictx pmctx state {}
    state := state'
    let terminal := Parser.isTerminalCommand cmd
    let pos := cmd.getPos?.getD text.rawEndPos
    if let some (before, first, tail, stop, whole) := previous? then
      unless whole && endsAt tail pos do
        if !terminal && state.recovering && isInner cmd then
          previous? := some (before, first, tail, stop, false)
        else
          let next := if terminal then last else positionOf ictx.fileMap cmd
          let start := ictx.fileMap.utf8PosToLspPos first
          r := { r with
            source.opens := r.source.opens.mapIdx fun k o =>
              if before.opens.size ≤ k && o.one then { o with stop := later o.stop next } else o
            source.blocks := r.source.blocks.mapIdx fun k (a, b, ns) =>
              (a, if before.blocks.size ≤ k then later b next else b, ns)
            source.proofs := r.source.proofs.mapIdx fun k (a, b) =>
              (a, if before.proofs.size ≤ k then later b next else b)
            source.names := before.names ++
              namesOf (identifierTokens ictx pmctx first pos) start (later stop next)
            source.broken := before.broken.push (start, next) }
          previous? := none
    if terminal then break
    let start := positionOf ictx.fileMap cmd
    let stop := if cmd.isOfKind ``Parser.Command.variable then last
      else positionOf ictx.fileMap cmd true
    if previous?.all fun (_, _, _, _, whole) => whole then
      previous? := some (r.source, pos, cmd.getTailPos?.getD pos, stop, !state.recovering)
    r := { r with source.names := r.source.names ++ namesOf (identifiers cmd) start stop }
    let ((), r') ← (readCommand ictx.fileMap cmd [] none).run r
    r := r'
  while r.blocks.size > 0 do r := r.close last
  return { r.source with env := ← getEnv }

/-- The opens of a Lean source that meet an open of a words namespace, where both are open: the
opens of its configuration code. -/
def configurationScopes (t : Tables) (scopes : Array OpenScope) : Array OpenScope :=
  let words := scopes.filter (·.opened.any t.wordSpaces.contains)
  scopes.filter fun o => words.any o.meets

/-- The modules that each module of the environment imports. -/
def importGraph (env : Environment) : Std.HashMap Name (Array Name) := Id.run do
  let mut g := {}
  for i in [0:env.header.moduleNames.size] do
    let imports := env.header.moduleData[i]!.imports.map (·.module)
    g := g.insert env.header.moduleNames[i]! imports
  return g

/-- Whether `m` imports `target`, directly or through its imports. -/
partial def importsModule (g : Std.HashMap Name (Array Name)) (m target : Name) : Bool :=
  go [m] {}
where
  go : List Name → Std.HashSet Name → Bool
    | [], _ => false
    | n :: rest, seen =>
      if n == target then true
      else if seen.contains n then go rest seen
      else go ((g.getD n #[]).toList ++ rest) (seen.insert n)

/-- The constants that are the words of every library in the environment. -/
def wordConstants (env : Environment) : Std.HashSet Name :=
  .ofArray ((wordEntries env).filterMap (·.word?))

/-- The findings of the proofs of a module, its theorems, lemmas and examples, which stand at
`proofs` (`Source.proofs`), that use a word, read from the module's `.ilean` file: proofs never
use a word, so a proof writes each value with its type's name. -/
def proofWordFindings (source : String) (proofs : Array (Lsp.Position × Lsp.Position))
    (ilean : Lean.Server.Ilean) : MetaM (Array String) := do
  let words := wordConstants (← getEnv)
  let mut out := #[]
  for (ident, info) in ilean.references do
    let .const _ nameStr := ident | continue
    let w := nameStr.toName
    unless words.contains w do continue
    for u in info.usages do
      if proofs.any fun (a, b) => a ≤ u.range.start && u.range.start < b then
        out := out.push s!"{source}:{u.startPosLine + 1}: a proof uses the word \
          `{w.componentsRev.head!}`; proofs (theorems, lemmas and examples) never use a word, \
          so write the value with its type's name"
  return out

/-- The findings of the proofs of a Lean block of the Markdown file `file` that write a name which
Lean resolves to a word there: a plain one where the block's opens make the word plain, and one with
its namespace, as `TorchLean.Options.Words.cpu`, wherever that namespace is in reach. A block has no
`.ilean` file, since the check reads it and does not elaborate it, so a variable of the proof with
the name of a word is refused too: it takes another name, or the words are open for the block's
other commands only. -/
def blockProofFindings (file : String) (src : Source) : Array String := Id.run do
  let words := wordConstants src.env
  let mut out := #[]
  for (n, p, _, _) in src.names do
    unless src.proofs.any fun (a, b) => a ≤ p && p < b do continue
    -- an `open` names what it opens; it reads none of it
    if src.opens.any fun o => o.start ≤ p && p < o.named then continue
    let decls := (src.opens.filter fun o => o.start ≤ p && p < o.stop).toList.flatMap (·.decls)
    if (ResolveName.resolveGlobalName src.env {} (src.namespaceAt p) decls n).any
        (words.contains ·.1) then
      let found := s!"{file}:{p.line + 1}: a proof writes `{n}`, which names a word there; proofs \
        (theorems, lemmas and examples) never use a word, so write the value with its type's \
        name, or give the variable another name"
      unless out.contains found do out := out.push found
  return out

/-- The findings of the modules under `dir`, read from their `.ilean` files: leading-dot values,
values with a word written with their type's name, values that hold one of FloatLib's formats
written with their type's name in a setting, or plainly where the name reads them rather than the
format, and proofs that use a word. A module without an `.ilean` file is not built, and the
build of the examples comes first. A value keeps its name where its word is not plain: the module
does not import the word or its words namespace is not open there with its name (the module
is no configuration file there), a declaration of the namespace there has its name, the command
there writes its name for something that is no declaration, as a local variable or a local function
it binds, or does not parse whole in the check, so that what it binds is not all read, a `variable`
before it binds the name, the module declares the value's table (which may come after
the use), the value is in a proof, which never uses a word (`proofWordFindings`), or
the value's type has parameters and the value is no setting's (a positional argument leaves the
parameters to the value). -/
def moduleFindings (t : Tables) (dir : System.FilePath) : MetaM (Array String) := do
  let env ← getEnv
  let graph := importGraph env
  let formats : Std.HashSet Name := t.formatOfValue.fold (init := {}) fun s _ f => s.insert f
  let mut out := #[]
  for source in ← filesUnder dir "lean" do
    let module := (source.withExtension "").components.foldl (· ++ ·.toName) Name.anonymous
    let ileanPath := (← Lean.findOLean module).withExtension "ilean"
    unless ← ileanPath.pathExists do
      out := out.push s!"{source}: no .ilean file; build the examples first"
      continue
    let ilean ← Lean.Server.Ilean.load ileanPath
    let text ← IO.FS.readFile source
    let lines := (text.splitOn "\n").toArray
    let src ← readSource (codeOfPage text)
    -- the places that name a declaration, but for those that declare it by the name of a word,
    -- which a command then binds (a function after `where`), and those that name one of FloatLib's
    -- formats, which a row turns into a value
    let mut constants : Std.HashSet (Nat × Nat) := {}
    let mut formatPlaces : Std.HashSet (Nat × Nat) := {}
    for (ident, info) in ilean.references do
      let .const _ nameStr := ident | continue
      let isFormat := formats.contains nameStr.toName
      let binds := t.words.contains (nameStr.toName.componentsRev.head!.toString)
      for u in info.usages ++ (if binds then #[] else info.definition?.toArray) do
        constants := constants.insert (u.startPosLine, u.startPosCharacter)
        if isFormat then
          formatPlaces := formatPlaces.insert (u.startPosLine, u.startPosCharacter)
    -- whether the word of `value` is plain at a position: imported, its words namespace open there
    -- with its name (the module is a configuration file there), not in a proof, and shadowed
    -- neither by a variable, an identifier of its name that names no declaration, nor by a
    -- declaration of the namespace there
    let plainWord? (value : Name) (p : Lsp.Position) : Option Name := do
      let w ← t.wordOfValue.get? value
      let word ← wordOf? env w
      let some idx := env.getModuleIdxFor? word | none
      guard (importsModule graph module env.header.moduleNames[idx.toNat]!)
      guard <| src.opens.any fun o => o.makesPlain w word && o.start ≤ p && p < o.stop
      guard <| !src.proofs.any fun (a, b) => a ≤ p && p < b
      guard <| !src.broken.any fun (a, b) => a ≤ p && p < b
      guard <| !src.names.any fun (n, q, a, b) => n.getRoot == w && a ≤ p && p < b &&
        !constants.contains (q.line, q.character)
      guard <| (ResolveName.resolveGlobalName src.env {} (src.namespaceAt p) [] w).all (·.1 == word)
      return w
    for (ident, info) in ilean.references do
      let .const _ nameStr := ident | continue
      let value := nameStr.toName
      let some ty := t.valueType.get? value | continue
      for u in info.usages do
        unless u.startPosLine == u.endPosLine do continue
        let line := lines[u.startPosLine]?.getD ""
        let cs := line.toList.toArray
        -- an `.ilean` file counts columns in UTF-16 units
        let col := Lean.String.utf16PosToCodepointPos line u.startPosCharacter
        let stop := Lean.String.utf16PosToCodepointPos line u.endPosCharacter
        let before := String.ofList (cs.extract 0 col).toList
        if inPattern before then continue
        -- the text before a value that starts its line is that of the lines above
        let before := textBefore (fun k => if k ≤ u.startPosLine then lines[u.startPosLine - k]?
          else none) before
        let named := (value.replacePrefix `TorchLean .anonymous).toString
        if cs[col]? == some '.' then
          if col > 0 && closesTerm cs[col-1]! then continue
          let here := (t.entries.get? ty).any (·.module == module)
          let write := match plainWord? value u.range.start with
            | some w => if here then s!"`{named}`" else s!"`{w}`"
            | none => if t.wordOfValue.contains value then s!"`{named}`"
                else render (spelling t ty value)
          out := out.push s!"{source}:{u.startPosLine + 1}: `.{value.componentsRev.head!}` is \
            a value of `{ty}` written with a leading dot; write {write}"
        else if let some f := t.formatOfValue.get? value then
          -- a value that holds one format: FloatLib's name of the format, opened by name
          let fname := f.componentsRev.head!
          let text := String.ofList (cs.extract col stop).toList
          if col > 0 && (cs[col-1]! == '@' || cs[col-1]! == '`') then continue
          if (text.splitOn ".").length < 2 then
            -- the bare name of the value, which no FloatLib format's name in its place reads
            let bare := text.all fun c => c.isAlphanum || c == '_' || c == '\''
            let formatInside := formatPlaces.toList.any fun (l, c) =>
              l == u.startPosLine && u.startPosCharacter ≤ c && c < u.endPosCharacter
            -- an `open` names the value; it does not read it
            let opens := src.opens.any fun o => o.start ≤ u.range.start && u.range.start < o.named
            if bare && !formatInside && !opens then
              out := out.push s!"{source}:{u.startPosLine + 1}: `{text}` reads `{value}` here, \
                not FloatLib's format `{f}`; write `{fname}` where it reads FloatLib's format"
          else if contextType? t before (value.componentsRev.head!.toString) == some ty then
            out := out.push s!"{source}:{u.startPosLine + 1}: `{text}` is a value of `{ty}` \
              written with its type's name; write `{fname}`, FloatLib's format, opened by \
              name (`open {f.getPrefix} ({fname})`)"
        else
          let some w := plainWord? value u.range.start | continue
          -- a table declared in this module may come after the use, where its coercion is not
          -- declared yet
          if (t.entries.get? ty).any (·.module == module) then continue
          let text := String.ofList (cs.extract col stop).toList
          if (text.splitOn ".").length < 2 then continue
          if col > 0 && (cs[col-1]! == '@' || cs[col-1]! == '`') then continue
          if t.parameterized.contains ty && contextType? t before w.toString != some ty then
            continue
          out := out.push s!"{source}:{u.startPosLine + 1}: `{text}` is a value of `{ty}` \
            written with its type's name; write `{w}`"
    out := out ++ (← proofWordFindings source.toString src.proofs ilean)
  return out

/-- The findings of the modules under `dir`, tests or guide pages, read from their `.ilean` files
(a module without one, as a test of a folder that is off, is left out): a proof that uses a word
(`proofWordFindings`). -/
def proofFindings (dir : System.FilePath) : MetaM (Array String) := do
  let mut out := #[]
  for source in ← filesUnder dir "lean" do
    let module := (source.withExtension "").components.foldl (· ++ ·.toName) Name.anonymous
    let some ileanPath ← (try pure (some ((← Lean.findOLean module).withExtension "ilean"))
        catch _ => pure none) | continue
    unless ← ileanPath.pathExists do continue
    let ilean ← Lean.Server.Ilean.load ileanPath
    let src ← readSource (codeOfPage (← IO.FS.readFile source))
    out := out ++ (← proofWordFindings source.toString src.proofs ilean)
  return out

/-- Whether an `open` that names the declaration `full` opens a value of an option type that the
check spells: a constructor, a value with a word, or a value that holds one of FloatLib's formats.
-/
def isSpelledValue (env : Environment) (t : Tables) (full : Name) : Bool :=
  t.entries.contains full.getPrefix &&
    (t.wordOfValue.contains full || t.formatOfValue.contains full ||
      (env.find? full).any (· matches .ctorInfo _))

/-- The findings of the opens `scopes` of the user-facing Lean source `file`: an open of the
namespace of an option type, which makes its values plain names there, or of a value of one by name
(`isSpelledValue`), as Lean elaborates each open. An `open … in` that no open of a words namespace
meets opens a namespace for one command outside configuration code, and is left out. -/
def openScopeFindings (t : Tables) (file : String) (scopes : Array OpenScope) :
    MetaM (Array String) := do
  let env ← getEnv
  let words := scopes.filter (·.opened.any t.wordSpaces.contains)
  let mut out := #[]
  for o in scopes do
    if o.one && !words.any o.meets then continue
    for d in o.decls do
      match d with
      | .simple ns _ =>
        if t.entries.contains ns then
          out := out.push s!"{file}:{o.start.line + 1}: it opens the option type `{ns}`, whose \
            values become plain names there; write its values as its table does"
      | .explicit _ full =>
        if isSpelledValue env t full then
          out := out.push s!"{file}:{o.start.line + 1}: it opens `{full}` by name; write \
            {render (spelling t full.getPrefix full)} instead"
  return out

/-- The findings of user-facing Lean files, each its name and its reading, that open the namespace
of an option type, which makes its values plain names there, or open a value of one by name
(`openScopeFindings`). -/
def openFindings (t : Tables) (files : Array (String × Source)) : MetaM (Array String) := do
  let mut out := #[]
  for (file, src) in files do
    out := out ++ (← openScopeFindings t file src.opens)
  return out

/-- The declarations that an `open` can make plain, by their last component: every declaration
and alias that is neither protected, private, internal nor generated, other than the words and
the values of the tables, sorted by name. -/
def plainDeclarations (t : Tables) : MetaM (Std.HashMap String (Array Name)) := do
  let env ← getEnv
  let words := wordConstants env
  let mut out : Std.HashMap String (Array Name) := {}
  for (n, _) in env.constants.toList do
    let .str _ last := n | continue
    if isGenerated env n || isPrivateName n || n.hasMacroScopes || isProtected env n ||
        t.valueType.contains n || words.contains n then continue
    out := out.insert last ((out.getD last #[]).push n)
  for (n, _) in (getAliasState env).toList do
    let .str _ last := n | continue
    unless words.contains n do out := out.insert last ((out.getD last #[]).push n)
  return out.fold (init := {}) fun acc k ns => acc.insert k (ns.qsort (·.toString < ·.toString))

/-- An open of a words namespace in configuration code, with what stands beside it. -/
structure WordsScope where
  /-- The source, as a message names it. -/
  file : String
  /-- The environment of the source (`Source.env`). -/
  env : Environment
  /-- The open of the words namespace. -/
  words : OpenScope
  /-- Another open that is open somewhere where the words are, or none for the root alone. -/
  other? : Option OpenScope

/-- Why the name `c` cannot be a word, each reason once, or none when it can. A word is plain where
a configuration file opens its words namespace, beside every declaration that the file's other opens
make plain there, so a word named like one would make that name ambiguous. So `c` is no word where
the words' open of one of `scopes` shows `c`, and the other open, or the root, resolves `c`, as Lean
resolves a name under it (`ResolveName.resolveGlobalName`), to a declaration other than the word,
through an `export` too, and to a private declaration of the file. A value of an option type that
the open itself makes plain is a finding of its own (`openScopeFindings`). Lean resolves the names
in the environment of the check, which holds the whole library, and a file's declarations count
wherever they stand in it: a word that clashes there is refused also where the file imports less or
declares the name later, so that a word stays plain as a file grows. Nor when a declaration at the
root has the name, a setting of an option type is called so, two values with arguments have the
name, or it is no identifier. Library modules never open a words namespace and proofs never use a
word, so what they open does not count, and a declaration of the namespace current where a word is
used shadows the word there (Lean resolves the current namespace first). -/
def wordClashes (t : Tables) (scopes : Array WordsScope) (c : Name) : MetaM (Array String) := do
  let env ← getEnv
  let word? := wordOf? env c
  let mut out := #[]
  let mut root : Array Name := #[]
  for (n, _) in ResolveName.resolveGlobalName env {} .anonymous [] c do
    root := root.push n
    if some n != word? then out := out.push s!"`{n}` is `{c}` at the root"
  for s in scopes do
    unless s.words.shows c.toString do continue
    let decls := (s.other?.map (·.decls)).getD []
    for (n, _) in ResolveName.resolveGlobalName s.env {} .anonymous decls c do
      -- a name at the root is a reason of its own, whatever is open
      if some n == word? || root.contains n || s.other?.isSome &&
          (ResolveName.resolveGlobalName s.env {} .anonymous [] c).any (·.1 == n) then continue
      let plain := s.other?.any (·.makesPlain c n)
      let opensType := decls.any fun
        | .simple ns _ => ns == n.getPrefix && t.entries.contains ns
        | _ => false
      if plain && (opensType || isSpelledValue env t n) then continue
      let why := match s.other? with
        | some o => if plain then s!"`{n}` is `{c}` where `{n.getPrefix}` is open, as in {s.file}"
            else s!"`{n}` is `{c}` where `{o.ns}`, which exports it, is open, as in {s.file}"
        | none => s!"`{n}` is `{c}` at the root of {s.file}"
      unless out.contains why do out := out.push why
  if t.settings.contains c.toString then
    out := out.push s!"`{c}` names a setting"
  let withArgs := (t.byName.getD c.toString #[]).filter fun v =>
    (t.wordValues.get? v).any (· > 0)
  if withArgs.size > 1 then
    out := out.push s!"several values with arguments are `{c}`: {withArgs.toList}"
  match Parser.runParserCategory env `term c.toString with
  | .ok stx => if !stx.isIdent then out := out.push s!"`{c}` is no identifier"
  | .error _ => out := out.push s!"`{c}` is no identifier"
  return out

/-- Whether the file `file`, as a path, is the file or folder `dir` or under it. -/
def isUnder (file : String) (dir : System.FilePath) : Bool :=
  file == dir.toString || file.startsWith (dir.toString ++ "/")

/-- The findings of the `open`s of the configuration code among `sources`, each a source's name and
its reading, that name what the environment does not have, whose names the check cannot see, outside
the Lean files under the folders `elsewhere`, pages that their own package checks in the
environment of their imports (`checkPages`). -/
def unknownOpenFindings (t : Tables) (sources : Array (String × Source))
    (elsewhere : List System.FilePath := []) : MetaM (Array String) := do
  let mut out := #[]
  for (file, src) in sources do
    if file.endsWith ".lean" && elsewhere.any (isUnder file) then continue
    for o in configurationScopes t src.opens do
      if o.decls.isEmpty then
        out := out.push s!"{file}:{o.start.line + 1}: `open {o.ns}` names no namespace that the \
          check knows, where the words are open, so the check cannot see the names it makes plain; \
          check the file where its imports are (`TorchLean.Options.checkPages`)"
  return out

/-- The findings of the words: a word of the roots that is ambiguous (`wordClashes`, with each open
of a words namespace in the configuration code among `sources`, each a source's name and its
reading, and each other open that it meets), or named
like a value that holds one of FloatLib's formats, which has no word; and, when the environment
holds the whole library (`complete`), a value name of the roots' tables that could be a word but is
none and is not left out with a reason. -/
def wordFindings (t : Tables) (roots : List Name) (sources : Array (String × Source))
    (complete : Bool := true) : MetaM (Array String) := do
  let env ← getEnv
  let mut out := #[]
  let mut scopes : Array WordsScope := #[]
  for (file, src) in sources do
    let words := src.opens.filter (·.opened.any t.wordSpaces.contains)
    for w in words do
      scopes := scopes.push { file, env := src.env, words := w, other? := none }
      for o in src.opens do
        if o.opened.all t.wordSpaces.contains || !o.meets w then continue
        scopes := scopes.push { file, env := src.env, words := w, other? := some o }
  for e in wordEntries env do
    unless underRoots roots e.root do continue
    if let some w := e.word? then
      for why in ← wordClashes t scopes e.name do
        out := out.push s!"the word `{w}` is ambiguous: {why}; leave it out of the words"
      -- a format has one name, FloatLib's: no word stands for a value that holds one
      for v in t.byName.getD e.name.toString #[] do
        if let some f := t.formatOfValue.get? v then
          out := out.push s!"the word `{w}` names `{v}`, which holds FloatLib's format `{f}`; \
            leave it out of the words and write `{f.componentsRev.head!}`"
  let ours : Std.HashSet Name := t.entries.fold (init := {}) fun s ty e =>
    if underRoots roots e.module then s.insert ty else s
  -- every value whose name is a word has the coercion from it, except a value that holds one
  -- format, which no word stands for (a word of the roots named like one is refused above)
  for (v, _) in t.wordValues.toList do
    let some ty := t.valueType.get? v | continue
    unless ours.contains ty do continue
    if t.formatOfValue.contains v then continue
    let c := Name.mkSimple v.componentsRev.head!.toString
    if let some w := wordOf? env c then
      unless t.wordOfValue.contains v do
        out := out.push s!"the table of `{ty}` gives no coercion from the word `{w}` to `{v}`; \
          declare the table where `{v}` is seen"
  unless complete do return out
  let mut seen : Std.HashSet Name := {}
  for (v, _) in t.wordValues.toList do
    let some ty := t.valueType.get? v | continue
    unless ours.contains ty do continue
    -- a value that holds one format is written by FloatLib's name of the format, never by a word
    if t.formatOfValue.contains v then continue
    let c := Name.mkSimple v.componentsRev.head!.toString
    if seen.contains c then continue
    seen := seen.insert c
    if (wordEntries env).any (·.name == c) then continue
    if (← wordClashes t scopes c).isEmpty then
      out := out.push s!"`{c}` (`{v}`) is unambiguous but no word; add it to the words of \
        `{roots.headD .anonymous}`"
  return out

/-- The findings of the types of settings: an inductive type of the roots, other than a
structure, that a defaulted field or a named parameter with a default takes, with no table and not
listed as data. -/
def typeFindings (t : Tables) (roots : List Name) (data : List (Name × String)) :
    MetaM (Array String) := do
  let env ← getEnv
  let mut need : Std.HashMap Name Name := {}
  for (name, info) in env.constants.toList do
    if isGenerated env name || !underRoots roots name then continue
    let mut heads : Array Name := #[]
    if isStructure env name then
      for f in getStructureFieldsFlattened env name (includeSubobjectFields := false) do
        if (getDefaultFnForField? env name f).isSome then
          if let some proj := getProjFnForField? env name f then
            if let some pinfo := env.find? proj then
              let mut b := pinfo.type
              while b.isForall do b := b.bindingBody!
              if let some h := settingHead? b then heads := heads.push h
    else if info matches .defnInfo _ || info matches .ctorInfo _ then
      let mut type := info.type
      while type.isForall do
        let d := type.bindingDomain!
        if d.isAppOfArity ``optParam 2 then
          if let some h := settingHead? d then heads := heads.push h
        type := type.bindingBody!
    for h in heads do
      if let some (.inductInfo _) := env.find? h then
        if !isStructure env h && underRoots roots h && !t.entries.contains h &&
            !data.any (·.1 == h) then
          need := need.insert h name
  return need.toArray.qsort (·.1.toString < ·.1.toString) |>.map fun (h, user) =>
    s!"`{h}` is the type of a setting of `{user}` with a default, but has no table: declare \
      `plain_options {h}` beside it, or list it as data with the reason"

/-- The rows `type, value, spelling` of the table of spellings, for the tables of the roots. -/
def spellingRows (t : Tables) (roots : List Name) : Array String := Id.run do
  let mut rows := #[]
  for (v, ty) in t.valueType.toList do
    let some e := t.entries.get? ty | continue
    unless underRoots roots e.module do continue
    rows := rows.push s!"{ty}\t{v.componentsRev.head!}\t{spelling t ty v}"
  return rows.qsort (· < ·)

/-- The findings of library modules, the Lean sources `files` under `texts`, each its name and its
reading, that open a words namespace: library code never reads a word, so a word clashes with
nothing it opens. -/
def libraryOpenFindings (t : Tables) (files : Array (String × Source)) : Array String := Id.run do
  let mut out := #[]
  for (file, src) in files do
    for o in src.opens do
      for n in o.opened do
        if t.wordSpaces.contains n then
          out := out.push s!"{file}:{o.start.line + 1}: a library module opens the words namespace \
            `{n}`, which only configuration files open; write each value with its type's name"
  return out

/-- The findings of the Lean sources `files`, each its name and its reading, that declare in a words
namespace, in a `namespace` block of it, by a dotted name (`def TorchLean.Options.Words.c`), by one
from the root or by another command that writes the name (`alias TorchLean.Options.Words.c := d`):
its words are plain there with no open, and a declaration there that is no word is plain wherever
the words are. Where the environment has the module of a source, the declarations that the module
adds there are read too, and one that no command of the source shows, as one of a macro, is a
finding, the first of them for each source. -/
def wordSpaceFindings (t : Tables) (files : Array (String × Source)) : MetaM (Array String) := do
  let env ← getEnv
  let words := wordConstants env
  let wordSpace? (n : Name) : Option Name := t.wordSpaces.toList.find? (·.isPrefixOf n)
  let mut out := #[]
  for (file, src) in files do
    let mut found : Array (String × String × Name) := #[]
    for (start, _, ns) in src.blocks do
      if t.wordSpaces.contains ns then found := found.push (s!":{start.line + 1}", "", ns)
    for (start, _, n) in src.outside do
      let some ns := wordSpace? n | continue
      -- one in a block of the namespace is found with the block
      unless src.blocks.any fun (a, b, m) => m == ns && a ≤ start && start < b do
        found := found.push (s!":{start.line + 1}", "", ns)
    let module := (System.FilePath.withExtension file "").components.foldl (init := .anonymous)
      (· ++ ·.toName)
    if let some i := if file.endsWith ".lean" then env.getModuleIdx? module else none then
      let hidden := env.header.moduleData[i]!.constNames.filter fun n =>
        (wordSpace? n).isSome && !words.contains n && !n.isInternalDetail &&
          !src.blocks.any (·.2.2 == n.getPrefix) && !src.outside.any (·.2.2.isPrefixOf n)
      if let some n := (hidden.qsort (·.toString < ·.toString))[0]? then
        if let some ns := wordSpace? n then found := found.push ("", s!" `{n}`", ns)
    for (line, name, ns) in found do
      out := out.push s!"{file}{line}: it declares{name} in the words namespace `{ns}`, whose \
        words are plain there; only `declareWords` declares there"
  return out

/-- The findings of the Lean sources `files`, each its name and its reading, that give a word, one
of FloatLib's formats or a value of an option type a second name: an `open` that renames a word or a
format, and an `export` of any of them, which makes it plain wherever its namespace is open or
current, with no open of its own namespace. -/
def secondNameFindings (t : Tables) (files : Array (String × Source)) : MetaM (Array String) := do
  let env ← getEnv
  let isWord (n : Name) : Bool := t.wordSpaces.contains n.getPrefix
  let isFormat (n : Name) : Bool :=
    (env.find? n).any (·.type.getAppFn.constName?.any formatTypes.contains)
  let mut out := #[]
  for (file, src) in files do
    for o in src.opens do
      for d in o.decls do
        let .explicit id full := d | continue
        if !id.isSuffixOf full && (isWord full || isFormat full) then
          out := out.push s!"{file}:{o.start.line + 1}: it opens `{full}` under the name `{id}`; \
            a word and a format have one name, so open it as `{full.componentsRev.head!}`"
    for (line, full) in src.exports do
      if isWord full || isFormat full || t.valueType.contains full then
        out := out.push s!"{file}:{line + 1}: it exports `{full}`, which makes it plain under a \
          second name; a word, a format and a value of an option type are never exported"
  return out

/-- Check the user-facing files of a library with root namespaces `roots`: the example modules under
`examples` (read through their `.ilean` files, so they are built first), the Markdown, Python and
Lean sources under `texts` (their code blocks, code spans and comments), the guide pages under
`pages` (read whole), and the test modules under `tests` (their opens, and through their `.ilean`
files their proofs). Configuration code opens the library's words namespace: the Lean files under
`examples`, `pages` and `tests` and the Lean blocks of the Markdown files that open it. A word must
not share its name with a declaration that another open of the configuration code makes plain where
the words are open too, configuration code must not open an option type's namespace, a proof (a
theorem, a lemma or an example) of an example, a test or a Lean block of the Markdown must not use a
word (`proofWordFindings`, `blockProofFindings`), and a Lean file under `texts`, a library module,
must not open the words namespace. No Lean source declares in it
(`wordSpaceFindings`), gives a word or one of FloatLib's formats a second name, by an `open …
renaming` or an `export`, or exports a value of an option type (`secondNameFindings`). An `open` of
configuration code must name a namespace of the environment, so that the check sees what it makes
plain, except in the pages under `elsewhere`, which their own package checks in the environment of
their imports (`checkPages`). The types in `data` are left out of the check of the types of
settings, each with its reason. With `table?`, write the table of spellings there. Fails with one
line per finding; logs a summary otherwise. -/
def check (roots : List Name) (examples texts : List System.FilePath)
    (pages : List System.FilePath := []) (tests : List System.FilePath := [])
    (data : List (Name × String) := []) (table? : Option System.FilePath := none)
    (elsewhere : List System.FilePath := []) : MetaM Unit := do
  let t ← readTables roots
  let env ← getEnv
  let others ← plainDeclarations t
  -- whether `n` is a type: an inductive type, a structure, or a definition of a type
  let isType (n : Name) : Bool := match env.find? n with
    | some info => Id.run do
        let mut ty := info.type
        while ty.isForall do ty := ty.bindingBody!
        return ty.isSort
    | none => false
  let shared := others.fold (init := ({} : Std.HashSet String)) fun s c ns =>
    if ns.any (fun n => isType n.getPrefix && !t.entries.contains n.getPrefix) then s.insert c
    else s
  let t := { t with others, shared }
  let mut findings := #[]
  let mut leanFiles := #[]
  for dir in examples do
    findings := findings ++ (← moduleFindings t dir)
    leanFiles := leanFiles ++ (← filesUnder dir "lean")
  for dir in pages do
    for file in ← filesUnder dir "lean" do
      leanFiles := leanFiles.push file
      let text ← IO.FS.readFile file
      let lines := (text.splitOn "\n").toArray.mapIdx fun i l => (i + 1, l)
      let src ← readSource (codeOfPage text)
      findings := findings ++ textFindings t file.toString (withoutOutputs lines) src.proofs
  let mut library : Array (String × Source) := #[]
  for dir in examples ++ texts do
    for file in ← filesUnder dir "lean" do
      let text ← IO.FS.readFile file
      if texts.contains dir then library := library.push (file.toString, ← readSource text)
      let code := codeOfLines (commentsOfLean text)
      findings := findings ++ textFindings t file.toString code
  -- the configuration code that the words must not clash with: the Lean files of the examples,
  -- the guide pages and the tests, and the Lean blocks of the Markdown files; the opens of the
  -- tests and of the Markdown that meet the words' are their configuration code's
  let mut sources : Array (String × Source) := #[]
  for file in leanFiles do
    sources := sources.push (file.toString, ← readSource (codeOfPage (← IO.FS.readFile file)))
  let userFacing := sources
  for dir in tests do
    findings := findings ++ (← proofFindings dir)
    for file in ← filesUnder dir "lean" do
      let src ← readSource (codeOfPage (← IO.FS.readFile file))
      sources := sources.push (file.toString, src)
      findings := findings ++
        (← openScopeFindings t file.toString (configurationScopes t src.opens))
  for dir in examples ++ texts ++ pages do
    for ext in ["md", "py"] do
      for file in ← filesUnder dir ext do
        let text ← IO.FS.readFile file
        let mut proofs := #[]
        if ext == "md" then
          -- each Lean block a source of its own, as a reader runs it
          for block in leanBlocksOfMarkdown text do
            let src ← readSource block
            sources := sources.push (file.toString, src)
            proofs := proofs ++ src.proofs
            findings := findings ++ blockProofFindings file.toString src ++
              (← openScopeFindings t file.toString (configurationScopes t src.opens))
        findings := findings ++ textFindings t file.toString (codeOfMarkdown text) proofs
  -- a file given both as an example and as a library module is read once for its second names
  let once := library.filter fun (file, _) => !sources.any (·.1 == file)
  findings := findings ++ (← openFindings t userFacing) ++ libraryOpenFindings t library ++
    (← wordSpaceFindings t (once ++ sources)) ++ (← secondNameFindings t (once ++ sources)) ++
    (← wordFindings t roots sources) ++ (← typeFindings t roots data) ++
    (← unknownOpenFindings t sources elsewhere)
  unless findings.isEmpty do
    throwError m!"the options check:\n{"\n".intercalate (findings.qsort (· < ·)).toList}"
  let rows := spellingRows t roots
  if let some path := table? then
    IO.FS.writeFile path ("type\tvalue\tspelling\n" ++ "\n".intercalate rows.toList ++ "\n")
  let words := (wordEntries (← getEnv)).filter fun e => underRoots roots e.root && e.word?.isSome
  let plain := rows.filter fun r => (r.splitOn "\t").getLast?.any fun s => !s.contains '.'
  let ours := t.entries.toList.filter fun (_, e) => underRoots roots e.module
  let formats := t.valueType.toList.filter fun (v, ty) =>
    t.formatOfValue.contains v && (t.entries.get? ty).any (underRoots roots ·.module)
  logInfo m!"the options check: {ours.length} option types with {rows.size} values, \
    {plain.size} of them written plainly, {formats.length} of these by FloatLib's name of their \
    format, and {words.size} words; no leading dot, and no type's name before a value with a word \
    or a format, in a user-facing file"

/-- Check the pages under `pages`, the Lean files there, each the module of its path, in the
environment that imports them, as a guide's generator does: that environment has the namespaces that
the pages open, a guide's Verso among them, which the library's lint does not have (`check` leaves
them to this check through its `elsewhere`). A word of the roots must not share its name with a
declaration that another open of a page makes plain where the words are open too, a page must not
open an option type's namespace, or a value that has a word by name, or give a word or a format a
second name, or declare in a words namespace, an `open` there must name a namespace of the
environment, and a proof (a theorem, a lemma or an example) of a page must not use a word, read from
the pages' `.ilean` files, so the pages are built first. The environment holds the pages' imports,
not the whole library, so the check asks for no new word. Fails with one line per finding; logs a
summary otherwise. -/
def checkPages (roots : List Name) (pages : List System.FilePath) : MetaM Unit := do
  let t ← readTables roots
  let others ← plainDeclarations t
  let t := { t with others }
  let mut findings := #[]
  let mut sources : Array (String × Source) := #[]
  for dir in pages do
    findings := findings ++ (← proofFindings dir)
    for file in ← filesUnder dir "lean" do
      sources := sources.push (file.toString, ← readSource (codeOfPage (← IO.FS.readFile file)))
  if sources.isEmpty then
    throwError m!"the options check of the pages: no Lean file under {pages}"
  findings := findings ++ (← openFindings t sources) ++ (← wordSpaceFindings t sources) ++
    (← secondNameFindings t sources) ++
    (← wordFindings t roots sources (complete := false)) ++ (← unknownOpenFindings t sources)
  unless findings.isEmpty do
    throwError m!"the options check of the pages:\n\
      {"\n".intercalate (findings.qsort (· < ·)).toList}"
  let env ← getEnv
  let words := (wordEntries env).filter fun e => underRoots roots e.root && e.word?.isSome
  let configuration := sources.filter fun (_, src) =>
    src.opens.any (·.opened.any t.wordSpaces.contains)
  logInfo m!"the options check of the pages: {sources.size} Lean files, {configuration.size} of \
    them opening the words, and {words.size} words; no word is ambiguous there, every open \
    names a namespace, and no proof uses a word"

end TorchLean.Options
