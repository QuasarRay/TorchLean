#!/usr/bin/env python3
"""Tests of the banned words of the repository lint (`repo_lint.py`, `BANNED_REGEXES`).

Each banned word is written once in code, where the lint refuses it, and once in a comment and once
in a string, where it does not, on texts written for the test and read as the lint reads a Lean
file (`mask_lean`, then `banned_findings`). The words are assembled from parts, so this file does
not contain them. A word added to the table without a case here fails the test. `scripts/lake.sh
lint` runs it before the lint itself.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import repo_lint  # noqa: E402

# One line of code per banned word, in the order of `BANNED_REGEXES`.
CODE = [
    "theorem t : True := by " + "native" + "_decide",
    "theorem t : True := by " + "sor" + "ry",
    "theorem t : True := by " + "ad" + "mit",
    "theorem t : True := by simp [" + "*]",
    "set_option " + "maxHeart" + "beats 400000 in",
    "public import " + "Mathlib.Tactic" + ".Ring",
    "import " + "Mathlib.Tactic",
    "@[" + "depre" + "cated] def t := 0",
    "set_option linter." + "all" + " false in",
]


def findings(text: str) -> list[str]:
    """The messages of the banned words the lint finds in the Lean text `text`."""
    path = repo_lint.REPO_ROOT / "Test.lean"
    return [f.message for f in repo_lint.banned_findings(path, text, repo_lint.mask_lean(text))]


class BannedWords(unittest.TestCase):
    def test_every_word_has_a_case(self) -> None:
        self.assertEqual(len(CODE), len(repo_lint.BANNED_REGEXES))

    def test_refused_in_code(self) -> None:
        for (rx, message), line in zip(repo_lint.BANNED_REGEXES, CODE):
            with self.subTest(line=line):
                self.assertEqual(findings(line + "\n"), [rx.search(line).expand(message)])

    def test_read_in_code_only(self) -> None:
        for line in CODE:
            with self.subTest(line=line):
                self.assertEqual(findings(f"/-- {line} -/\n-- {line}\n"), [])
                self.assertEqual(findings(f'def s : String := "{line}"\n'), [])

    def test_linter_options(self) -> None:
        # Every linter's option is refused, by its name and where it is set: `linter.patternDefaults`,
        # `linter.all`, which would switch every linter off, and one of Lean's own.
        path = repo_lint.REPO_ROOT / "Test.lean"
        for name in ("patternDefaults", "all", "unusedVariables"):
            with self.subTest(name=name):
                text = "def f := 0\nset_option linter." + name + " false in\ndef g := 1\n"
                found = repo_lint.banned_findings(path, text, repo_lint.mask_lean(text))
                self.assertEqual(
                    [(f.line, f.col, f.message) for f in found],
                    [(2, 1, f"suppresses Lean linter `{name}`; fix the diagnostic instead.")],
                )


if __name__ == "__main__":
    unittest.main()
