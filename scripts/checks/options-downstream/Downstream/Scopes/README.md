# Opens that the check cannot see, and an option type opened

A Lean block that opens the words is configuration code. There an open must name a namespace that
the check knows, since the check cannot see what an open of another namespace makes plain, and an
open of an option type's namespace makes its values plain names beside the words:

```lean
open Downstream.Words
open Missing.Library
open Downstream.Pace
```
