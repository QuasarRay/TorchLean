# Rust bridge

This optional package reads Lean functions that [Charon](https://github.com/AeneasVerif/charon) and
[Aeneas](https://github.com/AeneasVerif/aeneas) translate from Rust. Aeneas keeps Rust's machine
integers, slices, vectors, arrays and `Result` in its own types. `rust_reads f` restates a
translated function `f` over `ℕ`, `ℤ`, lists and TorchLean tensors, as a function `f.spec` that
returns `none` exactly when the Rust function panics, overflows, reads out of bounds or does not
end, and proves `f.reads : Rel f f.spec`.

The reader itself is TorchLean's (`TorchLean/Verify/Reading`) and knows nothing about Rust. This
package adds Aeneas's types, the readings of Rust's integers, containers and control flow, one
reading of every struct and enum, and the two commands. Aeneas is a dependency of this package only. TorchLean's own `lakefile.lean` and
`lake-manifest.json` do not mention it, the package is not a default target, and a build of
TorchLean neither fetches nor builds Aeneas.

## An example

```rust
pub fn midpoint(lo: usize, hi: usize) -> usize {
    lo + (hi - lo) / 2
}
```

Aeneas translates it to `midpoint : Usize → Usize → Result Usize`, and `rust_reads midpoint` adds

```lean
def midpoint.spec : ℕ → ℕ → Option ℕ := fun lo' hi' =>
  (if lo' ≤ hi' then some (hi' - lo') else none).bind fun i' =>
    (if 2 ≠ 0 then some (i' / 2) else none).bind fun i1' =>
      if lo' + i1' ≤ UScalar.max UScalarTy.Usize then some (lo' + i1') else none

theorem midpoint.reads : Rel midpoint midpoint.spec
```

`Rel midpoint midpoint.spec` says that for `lo` and `hi` with values `lo'` and `hi'`,
`midpoint lo hi` returns a value `r` exactly when `midpoint.spec lo' hi'` is `some` of the value
of `r` (`rel_some_iff`, and `rel_some_iff_spec` for the form Aeneas's `step` uses). `rust_reads_all ns`
reads every definition of a namespace and reports the ones it could not read, with the reason.

## Readings are refinements

At function types `Rel f g` is `Refines Rel Rel (Spec.fn f) (Spec.fn g)`, a refinement of
FloatLib's one core (`Reading.rel_fn_iff`), so a reading composes with every other refinement. On
its own it promises no run: a function that always panics reads as `fun _ => none`. A claim that
the function returns adds one theorem, that the reading is `some` on the inputs the claim assumes,
and `refines_of_isSome` makes the two a refinement that does promise a run. For the fixture's
`must_be_small`, which panics above `100`:

```lean
theorem smoke.must_be_small_isSome (x : ℕ) (hx : x ≤ 100) :
    (smoke.must_be_small.spec x).isSome

example : Refines (fun x x' => Rel x x' ∧ x' ≤ 100) (fun r y' => Rel r (some y'))
    (Spec.fn smoke.must_be_small) (fun x' y' => smoke.must_be_small.spec x' = some y') :=
  refines_of_isSome smoke.must_be_small.reads smoke.must_be_small_isSome
```

Rust's integer arithmetic reaches TorchLean's integer words, `BitVec w`, the same way.
`refines_of_bv_spec` turns Aeneas's bit-vector specification of a binary operation into a
refinement of the `BitVec` operation it names, under the premise that the result fits the type, and
`UScalar.add_refines` is the one for `+` at every unsigned width.

## What is read

The readings are stated once per family and tagged `reading`, and the reader applies them to the
definition of a function, one subterm at a time. Each integer reading holds at every width, and a
cast at every pair of widths. Slices, vectors and arrays share one model, a list of entries with a
bound (`ListModel`), so indexing, assignment and `&mut c[i]` are read once for all three, and each
container's readings are those at its own operations.

| Rust | reading | module |
| --- | --- | --- |
| `u8` to `u128`, `usize`; `i8` to `i128`, `isize` | `ℕ`; `ℤ`, within the bounds of the type | `Scalar` |
| `+`, `-`, `*`, `/`, `%`, unary `-`, `<`, `≤`, `==`, `!=`, literals | the operation of `ℕ` or `ℤ` when it succeeds, `/` and `%` rounded toward zero on signed integers | `Scalar` |
| `x as T` between integers and from `bool` | truncation or sign extension of the value | `Bits` |
| `&`, `\|`, `^`, `!`, `<<`, `>>` | the operation of `ℕ`, of the word for signed integers, a shift when its amount is below the width | `Bits` |
| `checked_`, `wrapping_`, `saturating_`, `overflowing_` operations | `none` on overflow, the value modulo `2 ^ N`, clamped to the bounds, the wrapped value with the flag | `Overflow` |
| `Result`, `panic!`, `assert!`, `if`, `match` | `Option`, `none` on failure | `Reads`, `Control` |
| `loop`, `while` | the same iteration in `Option` (`Rust.loop`), with no invariant to supply | `Control` |
| structs and enums, `Option`, `Result<T, E>` | the same constructors over the readings of the fields | `Types` |
| `[T]`, `Vec<T>`: length, indexing, assignment, `&mut v[i]`, `push` | lists | `Seq` |
| `[T; N]`: indexing, assignment, `&mut a[i]`, `&a[..]` | `Tensor T' [N]` | `Array` |
| functions of Aeneas's library, such as `u8::checked_add` and `Clone` for integers | their readings, as for a translated function | `Library` |

`rust_reads T` reads a struct or an enum `T` in one pass, whatever its fields. When every field
reads as its own type, as in `struct Pair<T> { first: T, second: T }`, `T` reads as itself at the
readings of its type parameters. Otherwise it gets `T.spec`, with the same constructors over the
readings of the fields: `struct Point { x: u32, y: u32 }` reads as a `Point.spec` with two fields
in `ℕ`. A value reads as a value of the same constructor whose fields read its fields, and the
constructors, the fields and `match` read as theirs, so a function that builds, reads or matches on
`Point` reads with no code for `Point`. `rust_reads_all` reads the structs and enums of a namespace
before its functions.

`TorchLeanRust.Library` reads Aeneas's own library the same way, so that a call of a library
function reads as a call of its `spec`. At the pinned Aeneas it reads 457 of the library's 1,427
definitions and 57 of its 86 types, its traits among them.

Not read yet: trait-bounded generics, so also iterators and closures passed through a trait,
strings and formatting, recursive functions and recursive types, array literals and nested arrays
as tensors of higher rank. Aeneas does not translate floating-point arithmetic, so `f32` and `f64`
have no reading.

## Building it

The package needs Aeneas's Lean library on Lean 4.37, which is Aeneas at `ab0f2177` with the
toolchain bump. `lakefile.toml` requires that bump, `b1c188c1` on the branch `lean-4.37` of the
fork `Robertboy18/aeneas`, which is open upstream as
[AeneasVerif/aeneas#1670](https://github.com/AeneasVerif/aeneas/pull/1670). Lake fetches and builds
it the first time it builds the package. From the TorchLean checkout:

```bash
TORCHLEAN_PACKAGE_ROOT="$PWD/languages/rust" scripts/lake.sh build TorchLeanRust TorchLeanRustTest
TORCHLEAN_PACKAGE_ROOT="$PWD/languages/rust" \
  scripts/lake.sh env lean "$PWD/languages/rust/scripts/Axioms.lean"
```

The wrapper builds TorchLean's CPU profile once and shares its packages, as it does for the Python
binding. `TorchLeanRustTest` reads the translation of the crate in `fixture/` and checks the
readings it states. The second command runs TorchLean's axiom check on the package and its tests:
every theorem, the readings `rust_reads` adds included, depends on at most `propext`,
`Classical.choice` and `Quot.sound`. CI runs both, and the crate of the next section with its
example, when the workflow is started by hand with the Rust bridge selected.

To read a crate of your own, run `charon cargo --preset=aeneas` in it and
`aeneas -backend lean` on the result, import the Lean file with `TorchLeanRust.Library`, and run
`rust_reads_all` on its namespace. `fixture/translate.sh` does the first two steps for the fixture
and writes `TorchLeanRustTest/Smoke.lean`.

## Checking a run from Rust

Readings are about Rust code Aeneas translates. A Rust program can also be checked by what it
computes: `check/` is a crate, `torchlean-check`, that writes a run as a TorchLean capture document,
the program in TorchLean's operators with its arguments and the outputs the Rust code produced,
every value as its interchange word. TorchLean's checker loads the program, runs it on its
reference runtime and compares, and with `certify` a pass means that the outputs are ones the
program allows (`Witness.checkDocument_sound`). The operators come from the op schema the checker
writes (`torchlean_check --op-schema`), so every operator of TorchLean's table is available and the
crate has no code per operator. `Checker::check` runs the checker from Rust and returns its report.

The crate's example computes a two-layer network at binary32 in plain Rust. Its second layer sums
in two lanes, as a kernel with two accumulators does, and the program states that order, so
`certify` checks the outputs at it:

```bash
scripts/lake.sh build torchlean_check
cd languages/rust/check
cargo run -- "$PWD/../../../.lake/build/bin/torchlean_check" capture.json
```

It prints `certify: certified`. A capture with one output word changed fails, and so does the same
run whose program states a left fold for those sums: two hidden units of size `2²⁴` cancel there,
and left to right the small products vanish into them.

## What is trusted

A reading is a Lean theorem about the Lean function that Aeneas wrote. That this function has the
behaviour of the Rust source is not proved here: it rests on rustc's MIR, on Charon's extraction
of it and on Aeneas's translation. Where Aeneas's model differs from Rust, the reading follows the
model: Rust panics on `i64::MIN % -1`, Aeneas returns `0`. Aeneas's library also declares six
axioms, and the pin is a fork of Aeneas. A run checked from Rust trusts nothing the crate writes:
`certify` is a theorem about TorchLean's reference runtime, and the checker trusts Lean's compiler
and runtime.
[`docs/TRUST_BOUNDARIES.md`](../../docs/TRUST_BOUNDARIES.md#rust-translated-by-charon-and-aeneas)
states these boundaries.
