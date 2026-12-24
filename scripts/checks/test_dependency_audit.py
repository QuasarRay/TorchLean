#!/usr/bin/env python3
"""Tests of the layering gate (`dependency_audit.py`): its rule on other packages' import-only
modules (gate rule 6), how it reads the `@[extern]` declarations (gate rule 4), and its command
line.

Rule 6 refuses an import, by a module of the libraries, of a module of another package of
lake-manifest.json that declares nothing and only imports (`module_kind`), but the entry points
(`ENTRY_POINTS`), and an entry point that no module imports or that declares something. Its cases
run on a tree with a path package of two such modules and one that declares something, written for
the test, and check exactly the findings, by file and line.

Rule 4 reads both forms of `@[extern]`, a C symbol and an inline C expression: the case checks the
declarations read from one module, with their full names and parameter counts, and that an inline
expression outside the native modules is refused as a symbol is.

End to end, the gate's command line as the lint runs it (`dependency_audit.py --fail-on-error`)
fails on a copy of this repository with an import of a higher library, an example that the library
check does not reach and, with its packages present, an import of one of FloatLib's import-only
modules, and names each. `scripts/lake.sh lint` runs the tests before the gate.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import dependency_audit as da

def write_tree(root: pathlib.Path, files: dict[str, str]) -> None:
    """Write `files` (path, text) under `root`."""
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


# A tree with a path package `dep` of three modules, two that only import and one that declares
# something, and a library module that imports all three: (path, text).
PACKAGE_TREE = {
    "lake-manifest.json": '{"version": "1.3.0", "packagesDir": ".lake/packages", "packages": '
                          '[{"type": "path", "name": "dep", "dir": "dep"}]}\n',
    "dep/Dep/Barrel.lean": "module\n\npublic import Dep.Code\n\n/-! Everything. -/\n\n"
                           "@[expose] public section\n",
    "dep/Dep/Entry.lean": "module\n\npublic import Dep.Code\n",
    "dep/Dep/Code.lean": "module\n\npublic section\n\ndef one : Nat := 1\n",
    "TorchLean/Verify/A.lean": "module\n\npublic import Dep.Barrel\npublic import Dep.Entry\n"
                               "public import Dep.Code\n\npublic section\n\ndef two : Nat := 2\n",
}


def package_findings(root: pathlib.Path, entries: dict[str, str]) -> list[tuple[str, int, str]]:
    """The findings of gate rule 6 on the tree at `root` with `entries` as the entry points, as
    (path, line, the module the finding names), sorted."""
    saved = da.ENTRY_POINTS
    da.ENTRY_POINTS = entries
    try:
        findings, _ = da.layering_gate(root)
    finally:
        da.ENTRY_POINTS = saved
    return sorted((f.path, f.line, f.message.split("`")[3])
                  for f in findings if "package" in f.message or "ENTRY_POINTS" in f.message)


class ForeignImportOnly(unittest.TestCase):
    """Gate rule 6 on `PACKAGE_TREE`."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)
        write_tree(self.root, PACKAGE_TREE)

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_refuses_the_import_only_modules(self) -> None:
        self.assertEqual(package_findings(self.root, {}), [
            ("TorchLean/Verify/A.lean", 3, "Dep.Barrel"),
            ("TorchLean/Verify/A.lean", 4, "Dep.Entry")])

    def test_accepts_an_entry_point(self) -> None:
        self.assertEqual(package_findings(self.root, {"Dep.Entry": "the area's import"}),
                         [("TorchLean/Verify/A.lean", 3, "Dep.Barrel")])

    def test_refuses_an_entry_point_that_is_not_one(self) -> None:
        entries = {"Dep.Entry": "the area's import", "Dep.Code": "declares something",
                   "Dep.Other": "imported by nothing"}
        self.assertEqual(package_findings(self.root, entries), [
            ("TorchLean/Verify/A.lean", 3, "Dep.Barrel"),
            ("scripts/checks/dependency_audit.py", 1, "Dep.Code"),
            ("scripts/checks/dependency_audit.py", 1, "Dep.Other")])

    def test_warns_without_the_packages(self) -> None:
        (self.root / "lake-manifest.json").write_text(
            '{"packages": [{"type": "git", "name": "absent"}]}', encoding="utf-8")
        findings, _ = da.layering_gate(self.root)
        self.assertEqual([f.level for f in findings if "gate rule 6" in f.message], ["WARN"])


class ExternForms(unittest.TestCase):
    """Rule 4 on `@[extern "symbol"]` and `@[extern c inline "expression"]`."""

    TEXT = ('module\n\nnamespace A\n\n@[extern "a_push"]\n'
            'def push (a : @& B) (x : Float32) : B := f a x\n\n'
            '@[extern c inline "g(#1)[#2]", trusted host]\n'
            'def get (a : @& B) (i : @& Nat) (h : i < a.size) : Float32 := g a i\n\nend A\n')

    def test_reads_both_forms(self) -> None:
        found = da.extern_declarations("A.lean", self.TEXT, da.mask_comments_and_strings(self.TEXT))
        self.assertEqual([(e.line, e.name, e.value, e.inline, e.arity) for e in found],
                         [(5, "A.push", "a_push", False, 2), (8, "A.get", "g(#1)[#2]", True, 3)])

    def test_refuses_both_outside_the_native_modules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            write_tree(root, {"TorchLean/NN/A.lean": self.TEXT})
            findings, _ = da.layering_gate(root)
        self.assertEqual([f.line for f in findings if "outside TorchLean/CUDA/" in f.message],
                         [5, 8])


def mirror(root: pathlib.Path) -> None:
    """Make `root` a copy of this repository's files as the gate reads them: its directories, and
    each file git lists as a link to the file."""
    listed = subprocess.run(
        ["git", "-C", str(da.REPO_ROOT), "ls-files", "-z", "--cached", "--others",
         "--exclude-standard"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    for name in sorted(set(listed.decode("utf-8", errors="surrogateescape").split("\0"))):
        source = da.REPO_ROOT / name
        if name and source.is_file():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source, root / name)


def insert_after(root: pathlib.Path, rel: str, anchor: str, text: str) -> int:
    """Insert the lines of `text` after the one line `anchor` of the file `rel` under `root`, as a
    file of its own in place of the link, and return the line where `text` starts."""
    path = root / rel
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines.count(anchor) != 1:
        raise AssertionError(f"{rel}: no single line `{anchor}`")
    at = lines.index(anchor) + 1
    path.unlink()
    path.write_text("\n".join(lines[:at] + text.split("\n") + lines[at:]), encoding="utf-8")
    return at + 1


@unittest.skipUnless((da.REPO_ROOT / ".git").exists(), "needs a git checkout of the repository")
class EndToEnd(unittest.TestCase):
    """The gate's command line as `scripts/lake.sh lint` runs it, on a copy of this repository with
    an import of the examples in a verification module and a test module that nothing imports: it
    fails, and names each."""

    def test_the_lint_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            mirror(root)
            upward = insert_after(root, "TorchLean/Verify/Check/Run.lean", "module",
                                  "public import TorchLeanExamples.Verification.CLI")
            write_tree(root, {"TorchLeanTest/Alone.lean": "module\n\ndef alone : Nat := 1\n"})
            expected = [f"- `ERROR` TorchLean/Verify/Check/Run.lean:{upward}",
                        "- `ERROR` TorchLeanTest/Alone.lean:1"]
            packages = da.REPO_ROOT / ".lake" / "packages"
            if packages.is_dir():
                (root / ".lake").mkdir()
                os.symlink(packages, root / ".lake" / "packages")
                umbrella = insert_after(root, "TorchLeanTest/Tree/Arena.lean", "module",
                                        "public import FloatLib.Floats")
                expected.append(f"- `ERROR` TorchLeanTest/Tree/Arena.lean:{umbrella}")
            result = subprocess.run(
                [sys.executable, "-B", str(pathlib.Path(da.__file__)), "--root", str(root),
                 "--fail-on-error", "--max-findings", "1000"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(result.returncode, 1, result.stdout[-2000:])
            errors = [line for line in result.stdout.splitlines() if line.startswith("- `ERROR`")]
            self.assertEqual(sorted(line.split(": ", 1)[0] for line in errors), sorted(expected),
                             "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
