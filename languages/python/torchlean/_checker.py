"""Call the same Lean checker through the package's optional extension or an executable."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
import subprocess
import sys
import sysconfig
from types import ModuleType

from . import _paths


#: The names a document and its tensors file have in the checker's directory.
DOCUMENT, TENSORS = "artifact.json", "artifact.safetensors"

#: The status of the finding of each check when that check passed. Every other status, and every
#: status of a check not named here, is a failure.
PASSED = {"types": "checked", "execute": "executed", "compare": "compared",
          "certify": "certified"}

#: The statuses a finding may have.
STATUSES = frozenset(PASSED.values()) | {"failed", "unsupported"}


def passed(finding: dict) -> bool:
    """Whether the finding `finding` of a validated report records a passed check."""
    return finding["status"] == PASSED.get(finding["name"])


def extension() -> ModuleType | None:
    """The package's compiled module ``torchlean._native`` (``TorchLeanPython.lean``), None where
    the package was built without it and on a Python it is not built for: it needs CPython 3.14 or
    newer, not free-threaded, and an editable install leaves it in the source tree, where other
    Pythons see it."""
    if sys.version_info < (3, 14) or sysconfig.get_config_var("Py_GIL_DISABLED"):
        return None
    try:
        return importlib.import_module("torchlean._native")
    except ModuleNotFoundError as error:
        if error.name != "torchlean._native":
            raise
        return None


class Checker:
    """Resolve the checker once.

    The executable is ``checker`` if given, else ``TORCHLEAN_VERIFY`` if set, each a ``verify`` or
    a ``torchlean_check``, both of which take the checker's arguments after ``ir``. Without either,
    the package's ``extension`` is used where it was built, and the checker built in the checkout
    otherwise (``_paths.checker()``: ``torchlean_check``, or ``verify ir`` where only that is
    built).
    """

    def __init__(self, checker: str | Path | Sequence[str] | None):
        self._native = None
        self._command: list[str] = []
        configured = os.environ.get("TORCHLEAN_VERIFY")
        if checker is None and not configured:
            self._native = extension()
            if self._native is not None:
                return
        if isinstance(checker, (str, Path)):
            self._command = [str(checker), "ir"]
        elif checker is not None:
            if (not isinstance(checker, Sequence) or not checker
                    or not all(isinstance(argument, str) for argument in checker)):
                raise TypeError("checker must be a path or a nonempty sequence of command arguments")
            self._command = list(checker)
        elif configured:
            self._command = [configured, "ir"]
        else:
            command = _paths.checker()
            if not Path(command[0]).is_file():
                raise FileNotFoundError(
                    f"No checker at {command[0]}. Build it with scripts/lake.sh build "
                    "torchlean_check in the checkout this package is installed from with pip "
                    "install -e, or install the package with its extension "
                    "(languages/python/README.md). You can also give the path of a built "
                    "torchlean_check or verify as checker= or in TORCHLEAN_VERIFY. Verification "
                    "never starts a build.")
            self._command = command
        # The checker `op_table` reads this one's table from (`reads_tensors`), which it resolves as
        # this does.
        self._table_checker = checker

    def _run(self, arguments: Sequence[str], *,
             report: bool = False) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(self._command + list(arguments), capture_output=True,
                                text=True, check=False)
        if result.returncode not in ((0, 1) if report else (0,)):
            raise RuntimeError(
                f"TorchLean checker exited with {result.returncode}: {result.stderr.strip()}")
        return result

    def op_table(self, names: Sequence[str], directory: Path) -> str:
        """Return the JSON text of Lean's op table for the dtypes `names`."""
        if self._native is not None:
            return self._native.op_table(list(names))
        path = directory / "op-table.json"
        self._run(["--op-table", str(path), *names])
        return path.read_text(encoding="utf-8")

    def reads_tensors(self) -> bool:
        """Whether this checker reads capture documents whose tensors are entries of a safetensors
        file beside them (version 2, `_artifact.dumps`): the extension always, the executable where
        its op table names a `document_version` of at least that version. Documents for another
        checker hold their tensors as arrays of words."""
        if self._native is not None:
            return True
        from ._artifact import DOCUMENT_VERSION
        from ._table import op_table
        version = op_table(self._table_checker).get("document_version", 1)
        return type(version) is int and version >= DOCUMENT_VERSION

    def encode(self, document: Mapping) -> tuple[bytes, bytes | None]:
        """The UTF-8 JSON text of the capture document `document` for this checker and, where it
        reads them (`reads_tensors`), the bytes of its tensors file, which the text names
        `TENSORS` (`_artifact.encode`); else None, every tensor an array of words."""
        from ._artifact import encode
        return encode(document, TENSORS if self.reads_tensors() else None)

    def check(self, document: bytes, tensors: bytes | None, request: dict,
              directory: Path) -> dict:
        """Run the checks of `request` on the document of the UTF-8 JSON text `document` and
        validate the report the same way for native and subprocess calls. `tensors` are the bytes
        of the tensors file the document names `TENSORS`, or None where it names none (`encode`).

        `request` has exactly the keys `"checks"`, the list of their names, `"bitwise"`, whether
        `compare` and `certify` also compare the bit patterns of NaNs, and `"choices"`, the JSON
        object of Lean's `IR.Choices` that `certify` checks the document's outputs and witness
        under, or None for the empty choices. The extension takes the three arguments as they are.
        The executable reads the document and its tensors file from `directory`, and the request
        from its command line, with the choices in a file (`--choices <file>`).

        The report must name the requested checks in order, give each finding a known status and a
        message, and give the verdict `ok` exactly when every finding has its check's passing
        status, and a subprocess must exit with 0 exactly then.
        """
        checks, bitwise, choices = request["checks"], request["bitwise"], request["choices"]
        if choices is not None and not isinstance(choices, Mapping):
            raise TypeError("choices must be the JSON object of IR.Choices or None")
        status = None
        stderr = ""
        if self._native is None:
            path = directory / DOCUMENT
            path.write_bytes(document)
            if tensors is not None:
                (directory / TENSORS).write_bytes(tensors)
            flags = ["--bitwise"] if bitwise else []
            if choices is not None:
                chosen = directory / "choices.json"
                chosen.write_text(json.dumps(choices), encoding="utf-8")
                flags += ["--choices", str(chosen)]
            result = self._run([*flags, str(path), *checks], report=True)
            output, stderr, status = result.stdout, result.stderr, result.returncode
        else:
            output = self._native.check(document, tensors, request)
        try:
            report = json.loads(output)
        except (json.JSONDecodeError, TypeError) as error:
            raise RuntimeError(f"checker did not produce a JSON report: {stderr.strip()}") from error
        if not isinstance(report, dict) or report.get("format") != "torchlean.verification":
            raise RuntimeError("checker returned an unknown verification report format")
        if report.get("version") != 1:
            raise RuntimeError(f"checker returned a verification report of version "
                               f"{report.get('version')}; this package reads version 1")
        findings = report.get("checks")
        if (not isinstance(findings, list) or not all(isinstance(item, dict) for item in findings)
                or [item.get("name") for item in findings] != list(checks)
                or type(report.get("ok")) is not bool):
            raise RuntimeError("checker report does not cover the requested checks")
        if not all(item.get("status") in STATUSES and isinstance(item.get("message"), str)
                   for item in findings):
            raise RuntimeError("checker report has a finding without a known status and message")
        if report["ok"] != all(passed(item) for item in findings):
            raise RuntimeError("checker verdict conflicts with the statuses of its checks")
        if status is not None and (status == 0) != report["ok"]:
            raise RuntimeError("checker exit status conflicts with its verification report")
        return report
