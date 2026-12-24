/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Examples.Run
public import Downstream.Examples.Opens
public import Downstream.Handle
public import Downstream.Wrong.Dots
public import Downstream.Wrong.Opens
public import Downstream.Wrong.Library
public import Downstream.Wrong.Bare
public import Downstream.Wrong.Proof
public import Downstream.Wrong.Words
public import Downstream.Tests.Proof
public import Downstream.Tests.Opens
public import Downstream.Scopes.Nested
public import Downstream.Pages.Page
public meta import TorchLean.Tensor.Options.Check

/-!
# The options check on the library

`TorchLean.Options.check` with the library's root and folders, in one line: it passes on the
examples (opens that leave out the names of the words, opens of some of the words beside a name of
another, an open of the words for one command on its line, at the left margin and indented, an open
of one name continued on its next line, terms beside each other on one line with an open each, a
block that `end` closes with the block around it, a section where the words are not open, values
with their type's name where a variable, a function after `where` or a declaration of the namespace
has the word's name, Markdown equations of a name that a width also has, on a command's line and on
the next, a Markdown block's opens of namespaces that the block declares, and Markdown proofs with
values by their type's name and with a variable named like a word that is not open) and the
library's sources, and it refuses the spellings of `Downstream.Wrong`, in its Lean files and in its
Markdown: values with a leading dot or their types' names, a width written with its type's name, by
another name than FloatLib's format, or read as the library's own value, the words that opens make
ambiguous there (a relative open, an open of one name, an open that hides another, an open continued
on its next line, a renaming, an open of a protected name by name, an open of a namespace that
exports a value of an option type, an open after both blocks of a dotted namespace have ended, an
open of a private declaration of the file, and a private declaration at the root), an option type's
value that is a definition opened by name, a word and a format that an open renames, a value of an
option type opened by name for one command beside the words, proofs that use a word (a theorem, an
example, an indented theorem, a theorem after `open … in`, an example after `set_option … in`, one
inside `#guard_msgs in`, one after a notation of its own file, and proofs of a Markdown block, one
of them with a variable named like a word), a library module that opens the words, by a command and
inside a term, declarations in the words namespace, in a block of it, by a dotted name, by an
`alias` and by a macro, and, with a second library's root, a word for a value that holds a format;
and, from `Downstream/Tests`, a test's open that makes a word ambiguous, a test's open of a value by
name beside the words, and a test's theorem that uses a word. Each clash of a word is a line of its
own. On `Downstream/Scopes` it refuses the word that nested `open … in`s make ambiguous, in a
Markdown block beside the words an open of a namespace that it does not know and an option type's
namespace opened, and in the library module `Downstream.Handle` the exports of a word, of a value of
an option type and of a format. `TorchLean.Options.checkPages` on `Downstream/Pages` refuses a
page's open that makes a word ambiguous, a page's opens of an option type's namespace and of a value
of one, its renamings of a word and of a format, its export, its declaration in the words namespace,
and its example that uses a word; and on `Downstream/Elsewhere`, whose modules are not imported
here, a page's open of a namespace that the check does not know. The other examples, the tests and
the pages are imported here, so that they are built, with their `.ilean` files, before the check
reads them.
-/

/-- info: the options check: 2 option types with 7 values, 7 of them written plainly, 2 of these by
FloatLib's name of their format, and 5 words; no leading dot, and no type's name before a value with
a word or a format, in a user-facing file -/
#guard_msgs (whitespace := lax) in
run_meta TorchLean.Options.check [`Downstream] ["Downstream/Examples"] ["Downstream/Pace.lean"]

/-- error: the options check:
Downstream/Tests/Opens.lean:24: it opens `Downstream.Pace.brisk` by name; write `brisk` instead
Downstream/Tests/Proof.lean:27: a proof uses the word `gentle`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Bare.lean:26: `single` reads `Downstream.Width.single` here, not FloatLib's format
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32`; write `binary32` where it reads
FloatLib's format
Downstream/Wrong/Bare.lean:28: `single` reads `Downstream.Width.single` here, not FloatLib's format
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32`; write `binary32` where it reads
FloatLib's format
Downstream/Wrong/Bare.lean:32: `single` reads `Downstream.Width.single` here, not FloatLib's format
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32`; write `binary32` where it reads
FloatLib's format
Downstream/Wrong/Dots.lean:27: `.brisk` is a value of `Downstream.Pace` written with a leading dot;
write `brisk`
Downstream/Wrong/Dots.lean:30: `Backend.Device.cuda` is a value of `TorchLean.Backend.Device`
written with its type's name; write `cuda`
Downstream/Wrong/Dots.lean:30: `Pace.gentle` is a value of `Downstream.Pace` written with its type's
name; write `gentle`
Downstream/Wrong/Dots.lean:33: `Width.double` is a value of `Downstream.Width` written with its
type's name; write `binary64`, FloatLib's format, opened by name (`open
FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary64)`)
Downstream/Wrong/Dots.lean:44: `.brisk` is a value of `Downstream.Pace` written with a leading dot;
write `brisk`
Downstream/Wrong/Dots.lean:49: `.gentle` is a value of `Downstream.Pace` written with a leading dot;
write `gentle`
Downstream/Wrong/Library.lean: it declares `Downstream.Words.Late.pace` in the words namespace
`Downstream.Words`, whose words are plain there; only `declareWords` declares there
Downstream/Wrong/Library.lean:23: a library module opens the words namespace `Downstream.Words`,
which only configuration files open; write each value with its type's name
Downstream/Wrong/Library.lean:31: a library module opens the words namespace `Downstream.Words`,
which only configuration files open; write each value with its type's name
Downstream/Wrong/Library.lean:35: it declares in the words namespace `Downstream.Words`, whose words
are plain there; only `declareWords` declares there
Downstream/Wrong/Library.lean:42: it declares in the words namespace `Downstream.Words`, whose words
are plain there; only `declareWords` declares there
Downstream/Wrong/Library.lean:45: it declares in the words namespace `Downstream.Words`, whose words
are plain there; only `declareWords` declares there
Downstream/Wrong/Opens.lean:46: it opens `Downstream.Pace.brisk` by name; write `brisk` instead
Downstream/Wrong/Opens.lean:60: it opens `TorchLean.Reveal.Params.binary32` by name; write
`binary32` instead
Downstream/Wrong/Opens.lean:62: it opens `Downstream.Words.steady` under the name `calm`; a word and
a format have one name, so open it as `steady`
Downstream/Wrong/Opens.lean:63: it opens
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32` under the name `narrow`; a word and
a format have one name, so open it as `binary32`
Downstream/Wrong/Proof.lean:30: a proof uses the word `brisk`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:32: a proof uses the word `steady`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:36: a proof uses the word `swift`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:40: a proof uses the word `gentle`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:43: a proof uses the word `swift`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:46: a proof uses the word `brisk`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:51: a proof uses the word `steady`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/Proof.lean:53: a proof uses the word `gentle`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Wrong/README.md:10: `.gentle` is written with a leading dot; write the word `gentle`, or
a value of another type with its type's name
Downstream/Wrong/README.md:11: `single` names FloatLib's format `binary32` by another name; write
`binary32`
Downstream/Wrong/README.md:12: `Width.double` is a value of `Downstream.Width` written with its
type's name; write `binary64`, FloatLib's format, opened by name (`open
FloatLib.Floats.Formats.BinaryInterchange.FloatFormat (binary64)`)
Downstream/Wrong/README.md:28: a proof writes `gentle`, which names a word there; proofs (theorems,
lemmas and examples) never use a word, so write the value with its type's name, or give the
variable another name
Downstream/Wrong/README.md:29: a proof writes `steady`, which names a word there; proofs (theorems,
lemmas and examples) never use a word, so write the value with its type's name, or give the
variable another name
Downstream/Wrong/README.md:31: a proof writes `brisk`, which names a word there; proofs (theorems,
lemmas and examples) never use a word, so write the value with its type's name, or give the
variable another name
Downstream/Wrong/README.md:32: a proof writes `swift`, which names a word there; proofs (theorems,
lemmas and examples) never use a word, so write the value with its type's name, or give the
variable another name
Downstream/Wrong/README.md:33: a proof writes `Downstream.Words.brisk`, which names a word there;
proofs (theorems, lemmas and examples) never use a word, so write the value with its type's name, or
give the variable another name
Downstream/Wrong/README.md:34: a proof writes `swift`, which names a word there; proofs (theorems,
lemmas and examples) never use a word, so write the value with its type's name, or give the
variable another name
Downstream/Wrong/README.md:8: `.brisk` is written with a leading dot; write the word `brisk`, or a
value of another type with its type's name
the word `Downstream.Words.brisk` is ambiguous: `Downstream.Pace.brisk` is `brisk` where
`Downstream.Handle`, which exports it, is open, as in Downstream/Wrong/Opens.lean; leave it out of
the words
the word `Downstream.Words.brisk` is ambiguous: `Downstream.Tint.brisk` is `brisk` where
`Downstream.Tint` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.brisk` is ambiguous: `Downstream.Tint.other` is `brisk` where
`Downstream.Tint` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.gentle` is ambiguous: `Downstream.Faint.gentle` is `gentle` where
`Downstream.Faint` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.gentle` is ambiguous: `Downstream.Shade.gentle` is `gentle` where
`Downstream.Shade` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.steady` is ambiguous: `Downstream.Dial.steady` is `steady` where
`Downstream.Dial` is open, as in Downstream/Tests/Proof.lean; leave it out of the words
the word `Downstream.Words.steady` is ambiguous: `Downstream.Dial.steady` is `steady` where
`Downstream.Dial` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.steady` is ambiguous: `Downstream.Lever.steady` is `steady` where
`Downstream.Lever` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.swift` is ambiguous: `Downstream.Knob.swift` is `swift` where
`Downstream.Knob` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.swift` is ambiguous: `Downstream.Knob.swift` is `swift` where
`Downstream.Knob` is open, as in Downstream/Wrong/README.md; leave it out of the words
the word `Downstream.Words.tuned` is ambiguous: `Downstream.Gear.tuned` is `tuned` where
`Downstream.Gear` is open, as in Downstream/Wrong/Opens.lean; leave it out of the words
the word `Downstream.Words.tuned` is ambiguous: `tuned` is `tuned` at the root of
Downstream/Wrong/Opens.lean; leave it out of the words
the word `DownstreamWrong.Words.single` names `Downstream.Width.single`, which holds FloatLib's
format `FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32`; leave it out of the words
and write `binary32` -/
#guard_msgs (whitespace := lax) in
run_meta do
  TorchLean.Options.check [`Downstream, `DownstreamWrong] ["Downstream/Wrong"]
    ["Downstream/Wrong/Library.lean"] (tests := ["Downstream/Tests"])

/-- error: the options check:
Downstream/Handle.lean:23: it exports `Downstream.Pace.brisk`, which makes it plain under a second
name; a word, a format and a value of an option type are never exported
Downstream/Handle.lean:24: it exports `Downstream.Words.gentle`, which makes it plain under a second
name; a word, a format and a value of an option type are never exported
Downstream/Handle.lean:25: it exports
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary64`, which makes it plain under a
second name; a word, a format and a value of an option type are never exported
Downstream/Scopes/README.md:10: it opens the option type `Downstream.Pace`, whose values become
plain names there; write its values as its table does
Downstream/Scopes/README.md:9: `open Missing.Library` names no namespace that the check knows, where
the words are open, so the check cannot see the names it makes plain; check the file where its
imports are (`TorchLean.Options.checkPages`)
the word `Downstream.Words.swift` is ambiguous: `Downstream.Knob.swift` is `swift` where
`Downstream.Knob` is open, as in Downstream/Scopes/Nested.lean; leave it out of the words -/
#guard_msgs (whitespace := lax) in
run_meta do
  TorchLean.Options.check [`Downstream] ["Downstream/Scopes"]
    ["Downstream/Pace.lean", "Downstream/Handle.lean"]

/-- error: the options check of the pages:
Downstream/Pages/Page.lean:28: a proof uses the word `gentle`; proofs (theorems, lemmas and
examples) never use a word, so write the value with its type's name
Downstream/Pages/Page.lean:31: it opens the option type `Downstream.Pace`, whose values become plain
names there; write its values as its table does
Downstream/Pages/Page.lean:35: it opens `Downstream.Pace.brisk` by name; write `brisk` instead
Downstream/Pages/Page.lean:39: it opens `Downstream.Words.steady` under the name `calm`; a word and
a format have one name, so open it as `steady`
Downstream/Pages/Page.lean:40: it opens
`FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary32` under the name `narrow`; a word and
a format have one name, so open it as `binary32`
Downstream/Pages/Page.lean:44: it exports `Downstream.Pace.tuned`, which makes it plain under a
second name; a word, a format and a value of an option type are never exported
Downstream/Pages/Page.lean:49: it declares in the words namespace `Downstream.Words`, whose words
are plain there; only `declareWords` declares there
the word `Downstream.Words.swift` is ambiguous: `Downstream.Knob.swift` is `swift` where
`Downstream.Knob` is open, as in Downstream/Pages/Page.lean; leave it out of the words -/
#guard_msgs (whitespace := lax) in
run_meta TorchLean.Options.checkPages [`Downstream] ["Downstream/Pages"]

/-- error: the options check of the pages:
Downstream/Elsewhere/Page.lean:22: `open Downstream.Beyond` names no namespace that the check knows,
where the words are open, so the check cannot see the names it makes plain; check the file where its
imports are (`TorchLean.Options.checkPages`) -/
#guard_msgs (whitespace := lax) in
run_meta TorchLean.Options.checkPages [`Downstream] ["Downstream/Elsewhere"]
