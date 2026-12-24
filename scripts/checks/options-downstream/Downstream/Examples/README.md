# A name of a width outside a setting

The check reads the code blocks of a Markdown file as text. A name that a width's value also has,
given as the value of a definition rather than of a setting of a width, or in an equation, which
is no spec line, on its command's line or on the next, is that definition's:

```lean
def single : Nat := 1
def count : Nat := single
#check single = single
def same : Prop :=
  single = single
```

A block that opens the words may open a namespace that it declares itself, the outer one of a dotted
name or a type's own, all of it or a constructor that Lean names. A proof there writes a value with its type's name, and a proof where the words
are not open names its variables as it likes:

```lean
open Downstream.Words
namespace Trail.Inner
end Trail.Inner
open Trail
structure Trip where
  legs : Nat
open Trip
structure Tour extends Trip
open Tour (mk toTrip)
def swiftTrip : Downstream.Plan := { pace := swift }
example : ({ pace := Downstream.Pace.gentle } : Downstream.Plan).pace = Downstream.Pace.gentle :=
  rfl
```

```lean
example (gentle : Nat) : gentle = gentle := rfl
```
