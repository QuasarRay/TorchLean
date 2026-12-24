import VersoManual
import TorchLeanBlueprint.Roles

open Verso.Genre Manual

/-! Guide page: the spec language in a preset and six words, the claims, where lines apply, and
how specs combine. -/

#doc (Manual) "A Preset and Six Words" =>
%%%
tag := "specs-six-words"
file := "A-Preset-and-Six-Words"
%%%

A spec says what a computation may do and what must hold of every result. Most specs need a preset
and six words: `spec … extends`, `dtype`, `accumulate`, `for`, `require` and `assume`. Here is one
from the heat step of the scientific computing examples:

```specSource "TorchLeanSpecExamples/HeatStep.lean"
/-- TorchLean's evaluator over the reals, on nonnegative values. -/
spec Positive extends strict where
  dtype = real
  accumulate = real
  assume x ≥ 0
  require out ≥ 0
```

`extends strict` is the preset, `dtype` the format the values are stored in and `accumulate` the
format of partial sums, here the reals. `assume` says what is given and `require` what must hold of
every result. The presets say how much freedom an implementation has:

- `strict` is TorchLean's evaluator bit for bit: every operation in working precision, sums in a
  fixed order, no fused products, every result the correctly rounded one. It leaves `accumulate`
  open, so a spec that extends it names the format of its partial sums.
- `pytorch_cpu`, `pytorch_cuda`, `jax_cpu`, `jax_gpu` and `jax_tpu` are what that framework does
  by default, one line per documented setting, each with its source.
- `fast` allows every shortcut.
- With no `extends`, a spec allows what frameworks already leave free: sums in any order, fused
  products, partial sums in any format at least as precise as the result.

The other keys (`sum_order`, `ulps`, `rounding`, `algorithm`), the `allow`, `forbid` and
`require <word>` lines and PyTorch's aliases are fine print. The examples use them only where the
knob is the point, and {specLib "Repos/TorchLean/docs/SPECS.md"}[the words page] lists every one.

`for` says where lines apply. The Fourier layer keeps its spectrum zero past the third frequency,
which is a fact about one node, its `pad`:

```specSource "TorchLeanSpecExamples/FourierLayer.lean"
/-- The evaluator in the format `f`, and on finite runs the spectrum zero from the fourth frequency
on. -/
spec Truncated (f : Format) extends strict where
  accumulate = f
  assume finite
  for every pad: require out[k, :] = 0 when k ≥ 3

/-- **In binary32 the layer keeps only the 3 lowest frequencies.** -/
theorem truncated32 : (layer .binary32) meets Truncated (.binary `binary32 .binary32) := by
  spec_auto
  exact witnessed (by decide +kernel) (by decide +kernel) (by decide +kernel)
```

`spec_auto` proves the claim up to one goal, that the spec allows some run of the layer, and
`witnessed` closes it with the run on the zero signal.

# What a Claim Says
%%%
tag := "specs-claims"
%%%

There are three claims, and a spec also configures runs:

- `g meets S`: every run that `S` allows the program `g`, on an input `S` assumes, satisfies what
  `S` requires. It never mentions a backend, so it is proved once. For a Lean function `f` on
  tensors, `(traced f) meets S` is the claim about the graph recorded from `f`.
- `impl refines S`: the implementation returns only results `S` allows, returns one on every input
  `S` assumes and allows a result on, and has the implementation properties `S` requires. A
  failure (a trap, a panic, a kernel that fails to launch) is an outcome no spec allows, so an
  implementation that returns nothing refines nothing.
- `check "run.json" against S`: a recorded run is one `S` allows, recomputed from its recorded
  inputs and choices. Where `S` leaves the order of a sum free and the record has no witness of
  the order it took, the check is against that sum's family bound, which is weaker, and the report
  says "within the bound", never "allowed".
- `run p under S on B x` runs the typed program `p` on the backend `B` (`lean`, `cuda` or `xla`),
  sets the backend's switches from `S`, and refuses up front, naming the step and the line, what
  the backend cannot honor.

No claim holds for nothing. A spec that allows nothing would be met by every program, and it is easy
to write one by accident, so every claim also says that the spec is well formed for the program
(every path and name it uses matches something) and satisfiable. `spec_auto` shows both, or leaves
them as named goals. In `meets` a key the spec leaves unset is free, so a spec of facts holds under
every recipe; `refines` and `run` fill unset keys with the target's defaults.

# Where Lines Apply
%%%
tag := "specs-scopes"
%%%

Every scope is one form, a `for` line with the lines it scopes indented under it or after its
colon, and nested `for`s narrow each other. What follows `for` is one of five things:

- `every matmul`, `every contract, sum`: op kinds or ops, and `every linear in attn` inside layers;
- `layers attn, proj`: the nodes inside layers, by path;
- `calls to laplacian`: the nodes computed inside a call of a Lean function;
- `nodes satisfying t`: the nodes that pass the test `t`;
- plain names: parts of ops such as attention's `weights`, phases, roles, groups and `let` names.

The most specific scope wins, and line order never matters. Two lines at the same level that set
one key differently are an error that names both. A path or a name that matches nothing in the
program is an error, since it is usually a typo, and a requirement or an assumption whose scope
matches no node makes the claim fail.

# Combining Specs
%%%
tag := "specs-combining"
%%%

`spec C extends A` copies the lines of `A`, with the child's settings winning, and `S and T` keeps
the choices both allow. The law of `and` goes one way: if a program meets `S` and meets `T`, and
both are closed (their relational requirements still hold on any subset of the runs), it meets
`S and T` (`SpecLib.Description.meets_and`). The converse fails, since `S and T` allows fewer runs
than `S`. A relational requirement, such as `causal` or `monotone`, compares runs and inputs, and a
refinement keeps one only when it is closed in this sense; `impl meets S` asks for the others on
the implementation's own runs.

The pages after this one go through the examples of {specLib "Repos/TorchLean"}[SpecLib's
`Repos/TorchLean`]: tensors, scientific computing, machine learning, and kernels and runs. The
operators' own meanings, which every spec reads, are
{ref "spec-layer"}[the operators' specifications].
