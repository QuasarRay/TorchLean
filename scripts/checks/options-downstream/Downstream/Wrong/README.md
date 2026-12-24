# Plans written with dots in text

The check reads the code blocks of a Markdown file as text. It refuses a leading dot before a word
wherever it stands, a format given by another name than FloatLib's, and a value that holds a
format written with its type's name:

```lean
#eval Downstream.Wrong.speed .brisk
#eval Downstream.Wrong.speed
  .gentle
def narrow : Downstream.Plan := { width := single }
def wide : Downstream.Plan := { width := Width.double }
```

A Lean block that opens the words is configuration code: there `open Downstream.Knob` makes the
word `swift` ambiguous with `Knob.swift`.

```lean
open Downstream.Words
open Downstream.Knob
```

A proof uses no word there, and so writes the name of none, for a variable either, also after a
notation that the check does not know, with its namespace, and in an argument after `|>.`:

```lean
open Downstream.Words
example : ({ pace := gentle } : Downstream.Plan).pace = Downstream.Pace.gentle := rfl
theorem same (steady : Nat) : steady = steady := rfl
local infix:50 " ≋≋ " => Eq
example : Downstream.Pace.brisk ≋≋ brisk := rfl
example : Prop := Downstream.Pace.swift ≋≋ swift
example : Downstream.Words.brisk = Downstream.Pace.brisk := rfl
example (f : Downstream.Pace → Nat) (x : Nat) : (x |>.add (f swift)) =
    x + f Downstream.Pace.swift := rfl
```
