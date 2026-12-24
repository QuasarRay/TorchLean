#!/usr/bin/env python3
"""Tests of the record of the inputs of Lake's configuration (`scripts/lake_inputs.py`), on a
lakefile written for the test.

Its code that runs at elaboration reads an environment variable by name and, through a definition
of the file, a directory named from `__dir__`: both are recorded. A read in a comment, in a string,
in a syntax quotation or in a definition that no such code calls is not. A variable by a computed
name and a file read through a definition of the file are named, so every run passes `-R`. The
script asks for `-R` with no record and when an option or a recorded value changed, and not when
nothing did. `scripts/lake.sh lint` runs the tests.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "lake_inputs.py"
sys.path.insert(0, str(SCRIPT.parent))
import lake_inputs  # noqa: E402

LAKEFILE = '''import Lake
open Lake DSL

/-- Not read: `run_io IO.getEnv "IN_DOC"`. -/
private def entries (dir : System.FilePath) : IO Nat := do
  return (← dir.readDir).size

private def unused : IO Unit := do
  discard <| IO.getEnv "UNUSED"

def label : String := "run_io IO.getEnv \\"IN_STRING\\""
def built : Nat := run_io do
  let _ ← IO.getEnv "USED"
  entries (__dir__ / "data")
def quoted := `(run_io IO.getEnv "QUOTED")

package demo
'''

FLAGGED = '''import Lake
private def text : IO String := IO.FS.readFile "x"
def name : String := "N"
def computed := run_io IO.getEnv name
def fromFile := run_io text
'''


class Inputs(unittest.TestCase):
    def lakefile(self, text: str) -> pathlib.Path:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = pathlib.Path(temporary.name)
        (directory / "data").mkdir()
        (directory / "lakefile.lean").write_text(text, encoding="utf-8")
        return directory

    def test_recorded(self) -> None:
        root = self.lakefile(LAKEFILE)
        with mock.patch.dict(os.environ, {"USED": "1"}):
            variables, directories, other = lake_inputs.inputs(root / "lakefile.lean")
        self.assertEqual(variables, {"USED": "1"})
        self.assertEqual(list(directories), [str(root / "data")])
        self.assertEqual(other, [])

    def test_named(self) -> None:
        root = self.lakefile(FLAGGED)
        _, _, other = lake_inputs.inputs(root / "lakefile.lean")
        self.assertEqual(len(other), 2, other)
        self.assertIn("not a string literal", other[0])
        self.assertIn("IO.FS", other[1])

    def test_reconfigure(self) -> None:
        root = self.lakefile(LAKEFILE)
        (root / ".lake").mkdir()
        following = root / ".lake" / "lake-inputs.json.next"

        def ask(*options: str) -> str:
            """The script's answer, with its record then kept, as `scripts/lake.sh` keeps it."""
            answer = subprocess.run([sys.executable, "-B", str(SCRIPT), str(root), str(following),
                                     *options], capture_output=True, text=True,
                                    check=True).stdout.strip()
            following.replace(root / ".lake" / "lake-inputs.json")
            return answer

        self.assertEqual(ask("cuda=false"), "-R")
        self.assertEqual(ask("cuda=false"), "")
        self.assertEqual(ask("cuda=true"), "-R")
        (root / "data" / "new.lean").write_text("", encoding="utf-8")
        self.assertEqual(ask("cuda=true"), "-R")
        self.assertEqual(ask("cuda=true"), "")


if __name__ == "__main__":
    unittest.main()
