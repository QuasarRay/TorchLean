#!/usr/bin/env python3
"""Tests of the check that compiled code calls no definition a `@[csimp]` theorem replaces
(`csimp_calls.py`), on the C of one module written for the test.

In that C, `f` is replaced by `g` and `h` by `hFast`. A call of `f` is counted in a function of the
module, once however often it names `f`'s code, in a copy of `f` specialized at a call site, in a
closed term, in a lambda lifted out of `h` and where an initializer of a module other than `f`'s
sets `f`'s value. It is not counted in `f`'s own code and its copies, in `g`'s code, in `h`'s own
code, where the initializer of `f`'s module sets and keeps `f`'s own value, in a prototype, in a C
string, or where a name only shares `f`'s symbol as a prefix or names a lambda lifted out of `f`.
The lambda of `h` counts as shared only once a function outside `h`'s code names it. The lines that
name `f` come out the same from `grep` and from the Python reading used without it.
`scripts/lake.sh lint` runs the tests before the check.
"""

from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import csimp_calls as cc

REPLACEMENT = cc.Replacement("P.f_eq_g", "P", "P.f", "P", "lp_P_P_f", "P.g", "lp_P_P_g")
OTHER = cc.Replacement("P.h_eq_hFast", "P", "P.h", "P", "lp_P_P_h", "P.hFast", "lp_P_P_hFast")
SYMBOLS = {r.replaced_symbol.encode(): r for r in (REPLACEMENT, OTHER)}

C = """// Lean compiler output
LEAN_EXPORT lean_object* lp_P_P_f(lean_object*);
LEAN_EXPORT lean_object* lp_P_P_f___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_P_P_f(lean_object* x_1){
_start:
{
x_2 = lp_P_P_f___redArg(x_1);
return x_2;
}
}
LEAN_EXPORT lean_object* lp_P_P_g(lean_object* x_1){
x_2 = lp_P_P_f___redArg(x_1);
}
LEAN_EXPORT lean_object* lp_P_P_caller(lean_object* x_1){
x_2 = lp_P_P_f___redArg(x_1);
x_3 = lean_alloc_closure((void*)(lp_P_P_f___boxed), 1, 0);
}
LEAN_EXPORT lean_object* lp_P_P_shares(lean_object* x_1){
x_2 = lp_P_P_f___redArg___lam__0(x_1);
x_3 = lp_P_P_fFast(x_1);
x_4 = lp_P_P_f_match__1(x_1);
}
LEAN_EXPORT lean_object* lp_P_P_specialized(lean_object* x_1){
x_2 = lp_P_P_f___at___00Q_h_spec__0(x_1);
}
LEAN_EXPORT lean_object* lp_P_P_f___at___00Q_h_spec__0(lean_object* x_1){
x_2 = lp_P_P_f___at___00Q_h_spec__0(x_1);
}
static lean_object* _init_lp_P_P_c___closed__0(){
x_1 = lp_P_P_f(lean_box(0));
}
LEAN_EXPORT lean_object* lp_P_P_h___redArg(lean_object* x_1){
x_2 = lp_P_P_f___redArg(x_1);
}
LEAN_EXPORT lean_object* lp_P_P_h___lam__0(lean_object* x_1){
x_2 = lp_P_P_f___redArg(x_1);
}
LEAN_EXPORT lean_object* lp_P_P_text(lean_object* x_1){
x_2 = lean_mk_string_unchecked("lp_P_P_f(x) \\" lp_P_P_f(", 18, 18);
}
LEAN_EXPORT lean_object* initialize_P(uint8_t builtin){
lp_P_P_f = _init_lp_P_P_f();
lean_mark_persistent(lp_P_P_f);
}
"""


class Calls(unittest.TestCase):
    """`csimp_calls.calls` on `C`."""

    def lines(self, grep: bool) -> list[tuple[int, bytes]]:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "P.c"
            path.write_text(C, encoding="utf-8")
            which = cc.shutil.which if grep else (lambda _: None)
            with mock.patch.object(cc.shutil, "which", which):
                return cc.lines_naming([path], [REPLACEMENT.replaced_symbol.encode()]).get(path, [])

    def found(self, module: str) -> list[str]:
        return sorted(function for function, _ in
                      cc.calls(C.encode(), self.lines(grep=True), SYMBOLS, module))

    def test_counts_the_calls(self) -> None:
        self.assertEqual(self.found("P"), [
            "_init_lp_P_P_c___closed__0", "lp_P_P_caller", "lp_P_P_h___lam__0",
            "lp_P_P_specialized"])

    def test_counts_the_initializer_of_another_module(self) -> None:
        self.assertEqual(self.found("Q"), [
            "_init_lp_P_P_c___closed__0", "initialize_P", "lp_P_P_caller", "lp_P_P_h___lam__0",
            "lp_P_P_specialized"])

    def test_shared_lambdas(self) -> None:
        lam = b"lp_P_P_h___lam__0"
        sharer = ("LEAN_EXPORT lean_object* lp_P_P_sharer(lean_object* x_1){\n"
                  "x_2 = lean_alloc_closure((void*)(lp_P_P_h___lam__0___boxed), 1, 0);\n}\n")
        for text, expected in [(C, set()), (C + sharer, {lam})]:
            with self.subTest(shared=bool(expected)), tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "P.c"
                path.write_text(text, encoding="utf-8")
                self.assertEqual(cc.shared({lam: b"lp_P_P_h"}, [path], SYMBOLS), expected)

    def test_reads_the_same_lines_without_grep(self) -> None:
        self.assertEqual(self.lines(grep=True), self.lines(grep=False))

    def test_names(self) -> None:
        symbol = REPLACEMENT.replaced_symbol.encode()
        for name, code in [("lp_P_P_f", True), ("lp_P_P_f___redArg___boxed", True),
                           ("lp_P_P_f___at___00Q_h_spec__0___redArg", True),
                           ("lp_P_P_f___at___00Q_h_spec__0___lam__1", False),
                           ("lp_P_P_f___closed__0", False), ("lp_P_P_fFast", False)]:
            with self.subTest(name):
                self.assertEqual(cc.names_code_of(name.encode(), symbol), code)


if __name__ == "__main__":
    unittest.main()
