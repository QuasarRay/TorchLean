#!/usr/bin/env bash
# Translate the fixture crate with Charon and Aeneas and write ../TorchLeanRustTest/Smoke.lean.
#
# Needs `charon` and `aeneas` on PATH, built from the Aeneas revision whose Lean library
# ../lakefile.toml requires, and the Rust toolchain Charon asks for. The script keeps Aeneas's
# output as it is, except that it adds the license header and the module docstring and drops the
# `set_option` lines Aeneas writes at the top (linters and limits).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# Translate a copy, so that Cargo writes its lock file and build outside the source tree.
mkdir "$work/crate"
cp -R "$here/Cargo.toml" "$here/src" "$work/crate/"
(cd "$work/crate" && CARGO_TARGET_DIR="$work/target" charon cargo --preset=aeneas \
  --dest-file "$work/crate.llbc")
aeneas -backend lean "$work/crate.llbc" -dest "$work" -no-progress-bar
{
  cat <<'HEADER'
/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

HEADER
  awk '
    /^@\[expose\] public section$/ && !doc {
      print ""
      print "/-!"
      print "# The translation of the fixture crate"
      print ""
      print "Aeneas'"'"'s translation of `languages/rust/fixture` (the crate `smoke`: integer arithmetic,"
      print "casts, bit operations, the checked, wrapping, saturating and overflowing operations, a"
      print "slice, a loop, a vector, arrays, a panic, structs and enums, `Result` as data, and a"
      print "recursive function), which `TorchLeanRustTest.Reads` reads. It is the output of"
      print "`charon cargo --preset=aeneas` and `aeneas -backend lean`, written by"
      print "`fixture/translate.sh`, which adds the license header and this comment and drops the"
      print "`set_option` lines Aeneas writes at the top (linters and limits)."
      print "-/"
      print ""
      doc = 1
    }
    /^set_option / { next }
    /^\/- You can set the `max/ { next }
    { print }
  ' "$work/Crate.lean" | cat -s
} > "$here/../TorchLeanRustTest/Smoke.lean"
