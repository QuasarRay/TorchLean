/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Downstream.Pace

/-!
# A library module that opens the words

Library code never opens a words namespace, so that no word clashes with what it opens: the
options check refuses this module, given to it as a library module, for the `open` command and for
the `open … in` inside a term. No source declares in a words namespace either, where the words are
plain with no open: in a block of the namespace, by a dotted name, by another command that declares,
as `alias`, or by a macro, whose declaration the source does not show.
-/

@[expose] public section

open Downstream.Words

namespace Downstream.Wrong

/-- A pace in a library module, written with the word. -/
def quick : Downstream.Pace := brisk

/-- A pace written with the word, which an `open … in` inside the term opens. -/
def slow : Downstream.Pace := open Downstream.Words in gentle

end Downstream.Wrong

namespace Downstream.Words

/-- A pace in the words namespace, where the word is plain. -/
def Quick.pace : Downstream.Pace := swift

end Downstream.Words

/-- A pace declared in the words namespace by its name, where the word is plain. -/
def Downstream.Words.Slow.pace : Downstream.Pace := gentle

/-- A number that an alias declares in the words namespace, plain wherever the words are open. -/
alias Downstream.Words.rest := Nat.succ

/-- Declare a pace in the words namespace, by a name that the command does not show. -/
local macro "declare_late_pace" : command =>
  `(/-- A pace that a macro declares. -/
    def $(Lean.mkIdent `Downstream.Words.Late.pace) : Downstream.Pace := Downstream.Pace.brisk)

declare_late_pace
