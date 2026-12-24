"""Tests of the Python side of the Lean checker boundary: report validation in
`torchlean._checker.Checker.check` and op-table validation in `torchlean._table.op_table`.

A report must be of version 1, name the requested checks in order, give each finding a known status
and a message, and give the verdict `ok` exactly when every finding has its check's passing status;
through the executable, the exit status must be 0 exactly then. These cases send hand-made reports through both
transports, a stand-in extension and a stand-in executable, and need no PyTorch. The request
reaches the extension as the dict it is and the executable as its command line, with the resolved
choices of `certify` in `--choices <file>`, and without a checker, `TORCHLEAN_VERIFY` or an
extension the checker is the checkout's built `torchlean_check`, or `verify ir` where only that is
built. With the built `torchlean_check`, the orders and trace cases of the conformance kit that it
writes (`--kit`) get the reports the cases give through the executable, and through the package's
extension `torchlean._native` where it was built. There the extension must return the executable's
op table, read a request as `json.dumps` writes it, and refuse malformed documents, tensors and
requests with `ValueError` or `TypeError`.
An op table must have each field of its type, the JSON of every dtype the captures name, the
versions they write and the columns of every operator, and the cached table must be immutable at
every depth. `columns`, `tags_named` and `default_ulps` read the columns, on a stand-in table and on
the built checker's. `derived` computes a value of a table once for each table read, again for the
table read from a changed file, and at each call for a copy; with the built checker, what
`_artifact.lower` keeps with the cached table changes no byte of the artifact of a graph of 1,000
nodes at binary32, Booleans and int32, nor, with PyTorch, of the captures of four models. Inside an
`operation` the source of a table is looked at once, so a checker rebuilt between two PyTorch
captures is read by the second one and one rebuilt during a capture by the next. The operator
records of `torchlean._ops` must check each value against its field's kind and leave an optional
binder out at its default; with the built `torchlean_check`, the module must be the one that
`scripts/checks/op_schema.py` generates from its op schema, the function of every operator must
write the schema's fields, and every operator record of the documents in `TorchLeanTest/IR` must be
what its function writes from the record's binders.

With PyTorch installed, `torchlean.state` must give the bit representation of a lazily negated
view. With the
built `verify` executable (`$TORCHLEAN_VERIFY`, else `.lake/build/bin/verify`) too, captures checked
by it must keep the caller's grad mode, aliases, strides and lazy negation, reject or keep apart a
top-k mask of a wider dtype, disclose the cutoff assumption of a partial top-k mask, lower
torch.export's functorch levels (`torch.vmap`) and `flat_apply`, report any other unsupported
higher-order operator by name, report an exception raised inside `torch.export` as an unsupported
capture, lower `as_strided_scatter`, and lower the joint forward-backward graph of convolutions
without a bias and of batch, group and instance norms to PyTorch's gradient. Clamps must be
captured at the tie rule of the running PyTorch version, the piecewise-linear activations
(hardsigmoid, hardswish, hardshrink, softshrink, threshold, relu6, prelu, rrelu in evaluation)
must give PyTorch's words at every floating dtype and PyTorch's gradient through their backward
kernels, MobileNetV3-Small and LR-ASPP must capture, and the exact GELU and `torch.erf` must
execute at every floating dtype within a few units in the last place of PyTorch's words.

A capture document of version 2, its tensors entries of a safetensors file beside the JSON, gets
the report of the same document with arrays of words, through the built executable and the
extension. `write_document` writes the document and its tensors file, which `read_document` reads
back to a document that checks as the capture does; a `.json` export is one file with arrays of
words; the documents of version 1 of `TorchLeanTest/IR` still check. Captures under
`torch.inference_mode()`, whose tensors have no version counter, check, and a grouped convolution
whose kernel a JAX function closes over, or a StableHLO module holds as a constant, at two and four
groups, is one constant in its own layout and type-checks.

Every capture names its steps (`TorchLean.IR.Names`): a PyTorch capture by the module paths of
`nn_module_stack`, with every alias of a shared module and the paths and roles of parameters and
buffers; a JAX capture by its name stack, its `jax.jit` calls, its phases under `jax.grad` and the
key paths of pytree arguments; a StableHLO import by the operations' locations and its `func.call`
stack; an ONNX import by its node and initializer names. The checker reads each named document,
and an artifact without names keeps the old format.

`torchlean.run` runs a model under resolved choices, records the settings it set and read back and
one hash per step, and puts the settings back: a model PyTorch computes exactly checks, and a changed
output word fails. `torchlean.from_hf` on the tiny configuration of
`languages/python/tests/fixtures/hf-tiny` writes a graph with the module paths Hugging Face prints,
and a configuration that needs its own code is refused without `trust_remote_code`. Without the
package `torchlean_spec` of SpecLib's `Repos/TorchLean`, a spec by name and `spec_of` raise an error
that names it, and `from_hf` writes no base spec. `torchlean.check` certifies a recorded capture
through the extension where it was built, else through the built `torchlean_check`.

With JAX and the built `verify`, TorchLean's reverse mode of the import of
`lax.linalg.tridiagonal_solve` at the identity system, executed by the checker, must be finite and
agree with JAX's vjp, and the import of each StableHLO module of `scripts/checks/stablehlo/` must
give the outputs that its producer recorded. With JAX and the built `torchlean_check`, each module
TorchLean's StableHLO emitter writes for those modules and for the JAX capture documents of
`TorchLeanTest/IR` must read back as the same graph, and XLA's CPU run of it must give TorchLean's
outputs (`scripts/checks/stablehlo/roundtrip.py`).

A frontend counts as installed when it imports at its release in `scripts/checks/frontends.py` or a
later one. The cases that need a frontend or `verify` skip without them, and
`TORCHLEAN_REQUIRE_INTEROP=1` makes them fail, the other cases still running.
Run with `python3 -B scripts/checks/test_python_boundary.py`.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "languages" / "python"))
sys.path.insert(0, str(ROOT / "scripts/checks"))
sys.path.insert(0, str(ROOT / "scripts/checks/stablehlo"))

import frontends  # noqa: E402
import op_schema  # noqa: E402
from torchlean import _checker, _ops, _paths, _table  # noqa: E402

#: The checker of the live captures, read before `main` clears `TORCHLEAN_VERIFY` for the stand-in
#: extension.
CHECKER = Path(os.environ.get("TORCHLEAN_VERIFY") or ROOT / ".lake/build/bin/verify")
#: The checker beside it, which writes the op schema.
SCHEMA = CHECKER.with_name("torchlean_check")
#: What the live cases need, each (present, what): a frontend at its release, onnx, a checker.
TORCH = (frontends.installed("torch"), frontends.requirement("torch"))
JAX = (frontends.installed("jax"), frontends.requirement("jax"))
TRANSFORMERS = (frontends.installed("transformers"), frontends.requirement("transformers"))
#: The tiny Hugging Face configuration of the bridge's tests.
HF_TINY = ROOT / "languages/python/tests/fixtures/hf-tiny"
ONNX = (importlib.util.find_spec("onnx") is not None, "onnx")
BUILT = (CHECKER.is_file(), f"the built checker {CHECKER}")
KIT = (SCHEMA.is_file(), f"the built checker {SCHEMA}")
#: The package's extension, for the cases through it, None where the package has none.
NATIVE = _checker.extension()


def live(*needs: tuple[bool, str]):
    """The decorator of a class of live cases with the `needs` (present, what): it skips them,
    naming each need that is missing, unless all are present, and under
    `TORCHLEAN_REQUIRE_INTEROP=1` makes them fail instead, the other classes still running."""
    missing = [what for present, what in needs if not present]
    reason = "needs " + " and ".join(missing)
    if not missing or os.environ.get("TORCHLEAN_REQUIRE_INTEROP") != "1":
        return unittest.skipUnless(not missing, reason)

    def failing(case: type) -> type:
        def setUpClass(cls) -> None:
            raise RuntimeError(f"TORCHLEAN_REQUIRE_INTEROP=1: {case.__name__} {reason}")

        case.setUpClass = classmethod(setUpClass)
        return case

    return failing


REQUESTS = ["types", "execute", "compare"]


def request(checks: list[str] = REQUESTS, *, bitwise: bool = False,
            choices: dict | None = None) -> dict:
    """The request of `Checker.check` for `checks`."""
    return {"checks": checks, "bitwise": bitwise, "choices": choices}


def report(ok: bool, statuses: list[str | None], *, messages: bool = True) -> dict:
    """A report on `REQUESTS` with verdict `ok` and the finding statuses `statuses`."""
    findings = []
    for name, status in zip(REQUESTS, statuses):
        finding: dict = {"name": name}
        if status is not None:
            finding["status"] = status
        if messages:
            finding["message"] = f"{name}: {status}"
        findings.append(finding)
    return {"format": "torchlean.verification", "version": 1, "ok": ok, "checks": findings}


PASSING = ["checked", "executed", "compared"]

#: Reports the checker must reject, with the text of the error.
REFUSED = [
    ("a pass over failed checks", report(True, ["failed"] * 3), "verdict conflicts"),
    ("a failure over passed checks", report(False, PASSING), "verdict conflicts"),
    ("a pass over an unsupported check", report(True, PASSING[:2] + ["unsupported"]),
     "verdict conflicts"),
    ("another check's passing status", report(True, ["checked", "checked", "compared"]),
     "verdict conflicts"),
    ("a finding without a status", report(True, PASSING[:2] + [None]), "known status"),
    ("an unknown status", report(True, PASSING[:2] + ["ok"]), "known status"),
    ("findings without messages", report(True, PASSING, messages=False), "known status"),
    ("another version", {**report(True, PASSING), "version": 2}, "version 2"),
]

#: Resolved choices as Lean's `IR.Choices.toJson` writes them: covering orders by default.
CHOICES = {"version": 1, "entries": [],
           "default": {"rule": "covering", "orders": [], "schedules": [], "steps": 0, "fma": False,
                       "accumulate": "own"}}

#: Reports the checker must accept and return unchanged.
ACCEPTED = [
    ("every check passed", report(True, PASSING)),
    ("a failed check", report(False, PASSING[:2] + ["failed"])),
    ("an unsupported check", report(False, ["unsupported", "executed", "compared"])),
]


class NativeTransport(unittest.TestCase):
    """Reports from a stand-in extension."""

    def checker(self, document: dict, calls: list[tuple] | None = None) -> _checker.Checker:
        """A checker whose extension returns `document`, appending the arguments of each call to
        `calls`."""
        native = types.ModuleType("torchlean._native")

        def check(*arguments: object) -> str:
            if calls is not None:
                calls.append(arguments)
            return json.dumps(document)

        native.check = check
        native.op_table = lambda names: "{}"
        with mock.patch.object(_checker, "extension", return_value=native):
            return _checker.Checker(None)

    def test_refused(self) -> None:
        for label, document, text in REFUSED:
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(RuntimeError, text):
                    self.checker(document).check(b"{}", None, request(), Path(directory))

    def test_accepted(self) -> None:
        for label, document in ACCEPTED:
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(self.checker(document).check(b"{}", None, request(),
                                                              Path(directory)), document)

    def test_request(self) -> None:
        """The extension is sent the document, its tensors and the request as they are."""
        for tensors, asked in ((None, request()), (b"tensors", request(bitwise=True)),
                               (None, request(choices=CHOICES))):
            sent: list[tuple] = []
            with self.subTest(request=asked), tempfile.TemporaryDirectory() as directory:
                self.checker(ACCEPTED[0][1], sent).check(b"{}", tensors, asked, Path(directory))
                self.assertEqual(sent, [(b"{}", tensors, asked)])

    def test_choices_type(self) -> None:
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(TypeError):
            self.checker(ACCEPTED[0][1]).check(b"{}", None, request(choices="{}"), Path(directory))


class ExecutableTransport(unittest.TestCase):
    """Reports from a stand-in executable, which exits with `status`."""

    def check(self, document: dict, status: int, *, bitwise: bool = False,
              flags: list[str] | None = None) -> dict:
        """Check through a stand-in that prints `document` and, unless `flags` is none, fails
        unless its arguments before the document's path are `flags`."""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "checker.py"
            guard = "" if flags is None else (
                f"if sys.argv[1:-{len(REQUESTS) + 1}] != {flags!r}:\n    sys.exit(2)\n")
            script.write_text(f"import sys\n{guard}print({json.dumps(json.dumps(document))})\n"
                              f"sys.exit({status})\n", encoding="utf-8")
            return _checker.Checker([sys.executable, str(script)]).check(
                b"{}", None, request(bitwise=bitwise), Path(directory))

    def test_refused(self) -> None:
        for label, document, text in REFUSED:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, text):
                self.check(document, 0 if document["ok"] else 1)

    def test_exit_status(self) -> None:
        for label, document, status in [("exit 0 on a failure", ACCEPTED[1][1], 0),
                                        ("exit 1 on a pass", ACCEPTED[0][1], 1)]:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, "exit status"):
                self.check(document, status)

    def test_accepted(self) -> None:
        for label, document in ACCEPTED:
            with self.subTest(label):
                self.assertEqual(self.check(document, 0 if document["ok"] else 1), document)

    def test_request(self) -> None:
        """The executable is given `--bitwise` before the document exactly when it is set."""
        for bitwise, flags in ((False, []), (True, ["--bitwise"])):
            with self.subTest(bitwise=bitwise):
                self.assertEqual(self.check(ACCEPTED[0][1], 0, bitwise=bitwise, flags=flags),
                                 ACCEPTED[0][1])

    def test_choices(self) -> None:
        """The executable is given `--choices` and a file holding the choices before the
        document, after `--bitwise`."""
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "checker.py"
            script.write_text(
                "import json, sys\n"
                f"if sys.argv[1:3] != ['--bitwise', '--choices'] or len(sys.argv) != "
                f"{len(REQUESTS) + 5}:\n    sys.exit(2)\n"
                "with open(sys.argv[3], encoding='utf-8') as file:\n"
                f"    if json.load(file) != {CHOICES!r}:\n        sys.exit(3)\n"
                f"print({json.dumps(json.dumps(ACCEPTED[0][1]))})\n", encoding="utf-8")
            self.assertEqual(_checker.Checker([sys.executable, str(script)]).check(
                b"{}", None, request(bitwise=True, choices=CHOICES), Path(directory)),
                ACCEPTED[0][1])


class DefaultChecker(unittest.TestCase):
    """Without a checker, `TORCHLEAN_VERIFY` or an extension, the checker is the checkout's built
    `torchlean_check`, or `verify ir` where only that is built, and with neither built an error
    names `torchlean_check`. A build that lacks it, as one for another device, leaves the CPU
    build's."""

    def test_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ), \
                mock.patch.dict(sys.modules, {"torchlean._native": None}), \
                mock.patch.object(_paths, "checkout", return_value=Path(directory)):
            os.environ.pop("TORCHLEAN_VERIFY", None)
            built = Path(directory) / ".lake/build/bin"
            built.mkdir(parents=True)
            with self.assertRaisesRegex(FileNotFoundError, "torchlean_check"):
                _checker.Checker(None)
            (built / "verify").write_text("", encoding="utf-8")
            self.assertEqual(_checker.Checker(None)._command, [str(built / "verify"), "ir"])
            (built / "torchlean_check").write_text("", encoding="utf-8")
            self.assertEqual(_checker.Checker(None)._command, [str(built / "torchlean_check")])

    def test_other_device(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(_paths, "checkout", return_value=Path(directory)):
            builds = Path(directory).resolve() / "builds"
            for device in ("cpu", "cuda"):
                (builds / device / "bin").mkdir(parents=True)
            (Path(directory) / ".lake").mkdir()
            (Path(directory) / ".lake/build").symlink_to(builds / "cuda")
            (builds / "cpu/bin/torchlean_check").write_text("", encoding="utf-8")
            self.assertEqual(_paths.checker(), [str(builds / "cpu/bin/torchlean_check")])
            (builds / "cuda/bin/torchlean_check").write_text("", encoding="utf-8")
            self.assertEqual(_paths.checker(),
                             [str(Path(directory) / ".lake/build/bin/torchlean_check")])
            # The last build's `verify` comes before another build's `torchlean_check`.
            (builds / "cuda/bin/torchlean_check").rename(builds / "cuda/bin/verify")
            self.assertEqual(_paths.checker(),
                             [str(Path(directory) / ".lake/build/bin/verify"), "ir"])
            # With no checker in the last build, the newest one of the others.
            (builds / "cuda/bin/verify").unlink()
            (builds / "cpu-libtorch/bin").mkdir(parents=True)
            newest = builds / "cpu-libtorch/bin/torchlean_check"
            newest.write_text("", encoding="utf-8")
            os.utime(builds / "cpu/bin/torchlean_check", (1, 1))
            self.assertEqual(_paths.checker(), [str(newest)])

    def test_checkout(self) -> None:
        self.assertEqual(_paths.checkout(), ROOT)


class Passed(unittest.TestCase):
    """`passed`, which `torchlean.verify`'s compilation reads failures by."""

    def test_passing_statuses(self) -> None:
        for name, status in [*zip(REQUESTS, PASSING), ("certify", "certified")]:
            self.assertTrue(_checker.passed({"name": name, "status": status}))
            self.assertFalse(_checker.passed({"name": name, "status": "failed"}))
        self.assertFalse(_checker.passed({"name": "execute", "status": "checked"}))
        self.assertFalse(_checker.passed({"name": "certify", "status": "compared"}))
        self.assertFalse(_checker.passed({"name": "unknown", "status": "checked"}))


def op_table(**changes: object) -> dict:
    """A table of the shape of Lean's `IR.opTable`, with the fields `changes` replaced."""
    table = {"format": "torchlean.ir", "version": _table._VERSION,
             "flow_version": _table._FLOW_VERSION,
             "dtypes": {name: "bool" if name == "bool" else {"kind": "named", "name": name}
                        for name in _table.DTYPES},
             "codes": {"div": {"none": 0}},
             "pointwise": {"add": [{"keyword": None, "arity": 2,
                                    "forms": {"float32": {"float32": {"steps": [
                                        {"args": [["operand", 0]],
                                         "record": {"tag": 1, "fields": [{"shape": []}]}}]}}}}]},
             "kinds": ["conv", "function", "elementwise"],
             "columns": {
                 "add": {"kinds": ["elementwise"], "names": ["add"], "inputs": ["x", "y"],
                         "outputs": ["out"], "stages": [], "attributes": ["element"], "axes": [],
                         "ulps": None},
                 "conv": {"kinds": ["conv"], "names": ["conv{r}d"], "inputs": ["weight", "x"],
                          "outputs": ["out"], "stages": [], "attributes": [], "axes": [],
                          "ulps": None},
                 "exp": {"kinds": ["function"], "names": ["exp"], "inputs": ["x"],
                         "outputs": ["out"], "stages": [], "attributes": [], "axes": [],
                         "ulps": {"default": {"binary32": 2, "binary64": 1, "ieee": 0}}}}}
    table.update(changes)
    return table


class OpTable(unittest.TestCase):
    """`op_table` on tables read from `TORCHLEAN_OP_TABLE`."""

    def path(self, document: object) -> str:
        """A new file holding `document`, so a new entry of the cache."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "op-table.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return str(path)

    def read(self, path: str) -> dict:
        with mock.patch.dict(os.environ, {"TORCHLEAN_OP_TABLE": path}):
            return _table.op_table()

    def test_refused(self) -> None:
        incomplete = op_table()
        del incomplete["flow_version"]
        dtypes = {name: {} for name in _table.DTYPES if name != "uint64"}
        numbered = {**dtypes, "uint64": 64}
        for label, document, text in [
                ("an array", [], "did not produce a TorchLean op table"),
                ("no flow version", incomplete, "no int field 'flow_version'"),
                ("a Boolean version", op_table(version=True), "no int field 'version'"),
                ("codes in an array", op_table(codes=[]), "no dict field 'codes'"),
                ("a dtype without its JSON", op_table(dtypes=dtypes), "no JSON for uint64"),
                ("a dtype's JSON a number", op_table(dtypes=numbered), "no JSON for uint64"),
                ("another codec version", op_table(version=_table._VERSION - 1),
                 f"codec records of version {_table._VERSION - 1}"),
                ("another codec version, no other field",
                 {"version": _table._VERSION - 1}, "rebuild the checker"),
                ("another flow version", op_table(flow_version=_table._FLOW_VERSION + 1),
                 f"control-flow artifacts of version {_table._FLOW_VERSION + 1}"),
                ("columns in an array", op_table(columns=[]), "no dict field 'columns'"),
                ("no kinds", op_table(kinds=None), "no list field 'kinds'"),
                ("a row without stages", op_table(columns={"add": {
                    "kinds": [], "names": [], "inputs": [], "outputs": [], "axes": [],
                    "ulps": None}}), "no columns for 'add'")]:
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, text):
                self.read(self.path(document))

    def test_read_only(self) -> None:
        path = self.path(op_table())
        table = self.read(path)
        form = table["pointwise"]["add"][0]["forms"]["float32"]["float32"]
        record = form["steps"][0]["record"]
        for label, change in [
                ("a field", lambda: table.__setitem__("version", 99)),
                ("a removed field", lambda: table.pop("codes")),
                ("an update", lambda: table["codes"].update(div={})),
                ("a default", lambda: table["dtypes"].setdefault("float8", {})),
                ("a nested record", lambda: record.__setitem__("tag", 2)),
                ("an appended step", lambda: form["steps"].append({})),
                ("an extended array", lambda: record["fields"].__iadd__([{}])),
                ("a replaced entry", lambda: record["fields"].__setitem__(0, {})),
                ("a sorted array", lambda: table["pointwise"]["add"].sort()),
                ("a removed entry", lambda: record["fields"].__delitem__(0))]:
            with self.subTest(label), self.assertRaisesRegex(TypeError, "read-only"):
                change()
        # The cached table, read again, is the one first read and checked.
        self.assertIs(self.read(path), table)
        self.assertEqual(table, op_table())

    def test_copies(self) -> None:
        table = self.read(self.path(op_table()))
        for label, duplicate in [("deep", copy.deepcopy(table)),
                                 ("pickled", pickle.loads(pickle.dumps(table)))]:
            with self.subTest(label):
                self.assertEqual(duplicate, op_table())
                record = duplicate["pointwise"]["add"][0]["forms"]["float32"]["float32"]
                record["steps"].append({})
                duplicate["version"] = 99
                self.assertEqual(table, op_table())
        shallow = copy.copy(table)
        shallow["version"] = 99
        self.assertEqual(table["version"], _table._VERSION)
        self.assertEqual(json.loads(json.dumps(table)), op_table())


class Columns(unittest.TestCase):
    """The op table's columns, read through `columns`, `tags_named` and `default_ulps`."""

    def test_reading(self) -> None:
        table = op_table()
        self.assertEqual(_table.columns("add", table)["inputs"], ["x", "y"])
        self.assertEqual(_table.tags_named("elementwise", table), ["add"])
        self.assertEqual(_table.tags_named("conv2d", table), ["conv"])
        self.assertEqual(_table.tags_named("convd", table), [])
        self.assertEqual(_table.default_ulps("exp", "binary32", table), 2)
        self.assertIsNone(_table.default_ulps("add", "binary64", table))
        with self.assertRaisesRegex(KeyError, "no registered operator is tagged 'relus'"):
            _table.columns("relus", table)
        with self.assertRaisesRegex(ValueError, "no precision 'binary16'"):
            _table.default_ulps("exp", "binary16", table)


class Derived(unittest.TestCase):
    """`derived` on tables read from `TORCHLEAN_OP_TABLE` and on a copy."""

    def test_once_per_table(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "op-table.json"
        calls = []

        def compute(table: dict) -> int:
            calls.append(table)
            return len(calls)

        def read(document: dict) -> dict:
            path.write_text(json.dumps(document), encoding="utf-8")
            with mock.patch.dict(os.environ, {"TORCHLEAN_OP_TABLE": str(path)}):
                return _table.op_table()

        table = read(op_table())
        self.assertEqual([_table.derived(table, compute) for _ in range(3)], [1, 1, 1])
        plain = copy.deepcopy(table)
        self.assertEqual([_table.derived(plain, compute) for _ in range(2)], [2, 3])
        # The file changed, so the table is read again, and its values computed again.
        changed = read(op_table(codes={"div": {"none": 0, "trunc": 1}}))
        self.assertIsNot(changed, table)
        self.assertEqual([_table.derived(changed, compute) for _ in range(2)], [4, 4])
        self.assertEqual(_table.derived(table, compute), 1)
        self.assertEqual(len(calls), 4)


class Operation(unittest.TestCase):
    """`operation` on a table read from `TORCHLEAN_OP_TABLE`: inside one, nested ones included, the
    file is looked at once and a changed file is read by the next operation; outside one, at every
    call."""

    def test_one_look(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "op-table.json"
        path.write_text(json.dumps(op_table()), encoding="utf-8")
        with mock.patch.dict(os.environ, {"TORCHLEAN_OP_TABLE": str(path)}), \
                mock.patch.object(_table, "_key", wraps=_table._key) as looked:
            with _table.operation():
                first = _table.op_table()
                path.write_text(json.dumps(op_table(codes={"div": {"none": 0, "trunc": 1}})),
                                encoding="utf-8")
                with _table.operation():
                    self.assertIs(_table.op_table(), first)
                self.assertIs(_table.op_table(), first)
            self.assertEqual(looked.call_count, 1)
            with _table.operation():
                second = _table.op_table()
                self.assertIs(_table.op_table(), second)
            self.assertEqual(second["codes"]["div"], {"none": 0, "trunc": 1})
            self.assertEqual(looked.call_count, 2)
            self.assertIs(_table.op_table(), second)
            self.assertIs(_table.op_table(), second)
            self.assertEqual(looked.call_count, 4)


@live(BUILT)
class LiveColumns(unittest.TestCase):
    """The same readers on the built checker's op table."""

    def test_columns(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("TORCHLEAN_OP_TABLE", None)
            table = _table.op_table(str(CHECKER))
        self.assertEqual(_table.tags_named("sum", table), ["reduce"])
        self.assertEqual(_table.tags_named("conv2d", table), ["conv"])
        self.assertEqual(set(_table.tags_named("matmul", table)),
                         {"linear", "matmul", "scaledMatmul", "contract"})
        self.assertEqual(_table.default_ulps("rsqrt", "binary32", table), 2)
        self.assertEqual(_table.default_ulps("exp", "ieee", table), 0)
        attention = _table.columns("scaledDotProductAttention", table)
        self.assertEqual(attention["axes"], ["batch", "rows", "keys", "depth", "width"])
        self.assertIn("row_max", [stage["name"] for stage in attention["stages"]])


class OpRecords(unittest.TestCase):
    """The operator records of `_ops`, generated from Lean's op schema: each value checked against
    its field's kind, an optional binder left out at its default, and named codes."""

    def test_records(self) -> None:
        self.assertEqual(_ops.topk(s=[2, 5], dim=1, k=2),
                         {"version": _ops.VERSION, "tag": "topk",
                          "fields": [{"shape": [2, 5]}, {"nat": 1}, {"nat": 2}, {"bool": True}]})
        scores = dict(batch=(), rows=2, keys=3, width=4)
        self.assertEqual(len(_ops.attentionFromScores(**scores)["fields"]), 5)
        self.assertEqual(len(_ops.attentionFromScores(**scores, weighting=False)["fields"]), 6)
        clamp = _ops.clamp(s=[1], bounds=_ops.code("clamp", "both"),
                           ties=_ops.code("clamp_ties", "split"))
        self.assertEqual(_ops.resolved(clamp, {"clamp": {"both": 2}, "clamp_ties": {"split": 2}}),
                         _ops.clamp(s=[1], bounds=2, ties=2))
        for build, error, text in [
                (lambda: _ops.relu(s=[2, -1]), ValueError, "relu: s is a shape field"),
                (lambda: _ops.softmax(s=[2], dim=True), TypeError, "a Boolean is not a natural"),
                (lambda: _ops.topk(s=[2], dim=0, k=1, largest=1), TypeError, "not a Boolean"),
                (lambda: _ops.contract(s=[2], t=[2], dims=[[0, 0, 0]], batchDims=[]), TypeError,
                 "not a pair"),
                (lambda: _ops.reshape(s=[2], t=[2], e=None), TypeError, "an element field"),
                (lambda: _ops.relu(s=_ops.code("clamp", "both")), TypeError, "not a sequence"),
                (lambda: _ops.record("relus", s=[]), ValueError, "no registered operator"),
                (lambda: _ops.relu(s=[1], t=[1]), TypeError, "'t'")]:
            with self.subTest(text), self.assertRaisesRegex(error, text):
                build()


@live((SCHEMA.is_file(), f"the built checker {SCHEMA}"))
class LiveOpSchema(unittest.TestCase):
    """`_ops` against the built checker's op schema: it is the module that
    `scripts/checks/op_schema.py` writes, every operator's function writes the schema's fields,
    and every operator record of the documents of `TorchLeanTest/IR`, which Lean's encoder writes
    back byte for byte, is what its function writes from the record's binders."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = op_schema.read([str(SCHEMA)])

    def binders(self, record: dict) -> dict:
        """The binders of `record` by its tag's schema entry: each field's value, or the field
        itself where its value decides its kind."""
        entry = next(op for op in self.schema["ops"] if op["tag"] == record["tag"])
        self.assertLessEqual(len(record["fields"]), len(entry["fields"]))
        return {op_schema._identifier(f["binder"], "binder"): v if f["kind"] is None else
                v[f["kind"]] for f, v in zip(entry["fields"], record["fields"])}

    def test_current(self) -> None:
        self.assertEqual((ROOT / "languages/python/torchlean/_ops.py").read_text(encoding="utf-8"),
                         op_schema.render(self.schema),
                         "_ops.py is stale: run python3 scripts/checks/op_schema.py")

    def test_every_operator(self) -> None:
        # A value of each kind, and another for a binder whose default is the first.
        values = [{"shape": [2], "shapes": [[2]], "nat": 1, "nats": [0], "pairs": [[0, 0]],
                   "bool": True, "name": "exp", "element": "scalar", "order": "pairwise",
                   None: {"nat": 1}},
                  {"shape": [3], "shapes": [], "nat": 2, "nats": [], "pairs": [], "bool": False,
                   "name": "log", "element": "bool", "order": "leftFold", None: {"nat": 2}}]
        for op in self.schema["ops"]:
            with self.subTest(op["tag"]):
                given, required = {}, {}
                for f in op["fields"]:
                    name, kind, default = op_schema._identifier(f["binder"], "binder"), \
                        f["kind"], f["default"]
                    default = default if kind is None or default is None else default[kind]
                    given[name] = values[values[0][kind] == default][kind]
                    if default is None:
                        required[name] = given[name]
                record = _ops.record(op["tag"], **given)
                self.assertEqual([list(f)[0] for f in record["fields"]],
                                 [f["kind"] or "nat" for f in op["fields"]])
                self.assertEqual(self.binders(record), given)
                self.assertEqual(len(_ops.record(op["tag"], **required)["fields"]),
                                 sum(not f["optional"] for f in op["fields"]))

    def test_documents(self) -> None:
        def records(value: object) -> list:
            if isinstance(value, dict):
                return ([value] if {"version", "tag", "fields"} <= set(value) else []) + \
                    [r for v in value.values() for r in records(v)]
            return [r for v in value for r in records(v)] if isinstance(value, list) else []
        found = [r for path in sorted((ROOT / "TorchLeanTest/IR").glob("*.json"))
                 for r in records(json.loads(path.read_text(encoding="utf-8")))]
        self.assertGreater(len(found), 1000)
        for record in found:
            with self.subTest(record["tag"]):
                self.assertEqual(_ops.record(record["tag"], **self.binders(record)), record)


@live(KIT)
class LiveCertify(unittest.TestCase):
    """The orders and trace cases of the conformance kit that the built `torchlean_check` writes
    get the verdicts and statuses the cases give, through the executable and through the
    extension."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        subprocess.run([str(SCHEMA), "--kit", cls.directory.name, "orders", "trace"], check=True,
                       capture_output=True)
        root = Path(cls.directory.name)
        index = json.loads((root / "index.json").read_text(encoding="utf-8"))
        cls.cases = [json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
                     for name in index["cases"]]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    def run_cases(self, checker: _checker.Checker) -> None:
        self.assertGreater(len(self.cases), 0)
        self.assertTrue(any("certify" in case["checks"] and case["ok"] for case in self.cases))
        for case in self.cases:
            with self.subTest(case["name"]), tempfile.TemporaryDirectory() as directory:
                report = checker.check(
                    json.dumps(case["document"]).encode(), None,
                    request(case["checks"], bitwise=case["bitwise"], choices=case["choices"]),
                    Path(directory))
                self.assertEqual((report["ok"], [f["status"] for f in report["checks"]]),
                                 (case["ok"], case["statuses"]))

    def test_executable(self) -> None:
        self.run_cases(_checker.Checker([str(SCHEMA)]))

    @unittest.skipUnless(NATIVE, "needs the extension torchlean._native")
    def test_native(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("TORCHLEAN_VERIFY", None)
            checker = _checker.Checker(None)
        self.assertIsNotNone(checker._native)
        self.run_cases(checker)

    def test_check(self) -> None:
        """`torchlean.check` of a recorded PyTorch capture under resolved choices certifies it
        through the checker it picks by default: the extension where it was built, else the
        built `torchlean_check`; a changed reference word fails."""
        import torchlean

        document = json.loads((ROOT / "TorchLeanTest/IR/backward.json").read_text(encoding="utf-8"))
        with mock.patch.dict(os.environ):
            os.environ.pop("TORCHLEAN_VERIFY", None)
            report = torchlean.check(document, CHOICES)
            document["reference_outputs"][0]["bits"][0] ^= 1
            changed = torchlean.check(document, CHOICES)
        self.assertEqual([f["status"] for f in report["checks"]], ["certified"], report)
        self.assertEqual([f["status"] for f in changed["checks"]], ["failed"], changed)


@unittest.skipUnless(NATIVE, "needs the extension torchlean._native")
class Extension(unittest.TestCase):
    """The arguments of the functions of the built `torchlean._native`."""

    #: A document whose artifact does not load: its report fails, whatever is asked.
    DOCUMENT = b"{}"

    @unittest.skipUnless(*KIT)
    def test_op_table(self) -> None:
        """The table is the text the executable writes, for any iterable of names; no name and an
        unknown one are refused."""
        with tempfile.TemporaryDirectory() as directory:
            expected = _checker.Checker([str(SCHEMA)]).op_table(_table.DTYPES, Path(directory))
        self.assertEqual(NATIVE.op_table(list(_table.DTYPES)), expected)
        self.assertEqual(NATIVE.op_table(_table.DTYPES), expected)
        for names, error in (([], ValueError), (["no_such_type"], ValueError),
                             ([1], TypeError), (1, TypeError)):
            with self.subTest(names=names), self.assertRaises(error):
                NATIVE.op_table(names)

    def test_request(self) -> None:
        """A request is read as the JSON `json.dumps` writes, tuples as lists, and any other value
        is refused, one that holds itself and one with a missing or an unknown key included."""
        report = json.loads(NATIVE.check(self.DOCUMENT, None, request(("types", "other"))))
        self.assertEqual([(f["name"], f["status"]) for f in report["checks"]],
                         [("types", "failed"), ("other", "unsupported")])
        for value in (CHOICES, dict(CHOICES, version=1.0)):
            NATIVE.check(self.DOCUMENT, None, request(choices=value))
        endless: dict = {}
        endless["entries"] = [endless]
        for label, asked, error in (
                ("no key", {}, ValueError), ("another key", dict(request(), more=1), ValueError),
                ("a string of checks", request("types"), ValueError),
                ("an integer for bitwise", request(bitwise=1), ValueError),
                ("a set", request({"types"}), TypeError),
                ("a key that is no str", request(choices={1: 2}), TypeError),
                ("a wrong version", request(choices=dict(CHOICES, version=2 ** 70)), ValueError),
                ("a fractional version", request(choices=dict(CHOICES, version=1.5)), ValueError),
                ("a NaN", request(choices=dict(CHOICES, version=float("nan"))), ValueError),
                ("endless choices", request(choices=endless), ValueError),
                ("JSON text", json.dumps(request()), TypeError)):
            with self.subTest(label), self.assertRaises(error):
                NATIVE.check(self.DOCUMENT, None, asked)

    def test_document(self) -> None:
        """A document that is not UTF-8 JSON, one of an unknown version, and a tensors file that is
        named but not given or does not decode are refused."""
        named = b'{"version": 2, "tensors": "artifact.safetensors"}'
        for document, tensors in ((b"\xff", None), (b"{", None), (b'{"version": 3}', None),
                                  (named, None), (named, b"short")):
            with self.subTest(document=document, tensors=tensors), self.assertRaises(ValueError):
                NATIVE.check(document, tensors, request())
        with self.assertRaises(TypeError):
            NATIVE.check("{}", None, request())


@live(TORCH)
class StateExport(unittest.TestCase):
    """`torchlean.state.document` on PyTorch's lazily negated views."""

    def test_negated_views(self) -> None:
        """The imaginary part of a conjugate is a view with PyTorch's negative bit, whose words
        are those of the negated values, the sign of a zero included."""
        import torch
        from torchlean import state

        for imag, word in ((2.0, 0xC0000000), (0.0, 0x80000000)):
            value = torch.tensor(complex(1, imag), dtype=torch.complex64).conj().imag
            self.assertTrue(value.is_neg())
            self.assertEqual(state.document({"x": value})["entries"]["x"],
                             {"dtype": "float32", "shape": [], "words": [word]})


EXECUTE = ("types", "execute")
COMPARE = EXECUTE + ("compare",)


def words(tensor) -> list[int]:
    """The unsigned words of a float32 tensor in row-major order."""
    import torch

    flat = tensor.detach().resolve_neg().contiguous().reshape(-1).view(torch.int32)
    return [word & 0xFFFFFFFF for word in flat.tolist()]


def steps(document: dict) -> list[dict]:
    """The steps of the artifact of a capture document without control flow."""
    return document["artifact"]["nodes"]


def tags(document: dict) -> list[str]:
    """The record tags of the operator steps of a capture document."""
    return [step["op"]["record"]["tag"] for step in steps(document) if "op" in step]


@live(TORCH, BUILT)
class PyTorchCapture(unittest.TestCase):
    """`torchlean.verify` on PyTorch callables, checked by the built checker."""

    def verify(self, function, *inputs, checks=COMPARE, export=None) -> dict:
        import torchlean

        return torchlean.verify(function, *inputs, checks=checks, checker=str(CHECKER),
                                export=export)

    def assert_passes(self, report: dict) -> None:
        self.assertTrue(report["ok"], [(check["name"], check["status"], check["message"])
                                       for check in report["checks"]])

    def test_zeros_like(self) -> None:
        """`torch.zeros_like` at its operand's dtype and at another, floating or integer."""
        import torch

        for dtype in (None, torch.float64, torch.int64):
            with self.subTest(dtype=dtype):
                self.assert_passes(self.verify(
                    lambda x: torch.zeros_like(x, dtype=dtype).to(torch.float32) + x,
                    torch.tensor([[1.0, -2.0], [0.5, 3.0]])))

    def test_grad_mode(self) -> None:
        """The reference runs in the caller's grad mode and leaves it set."""
        import torch

        def branch(x):
            return x + 10 if torch.is_grad_enabled() else x - 10

        x = torch.tensor([2.0], requires_grad=True)
        for enabled, expected in ((True, 12.0), (False, -8.0)):
            with self.subTest(grad_enabled=enabled), torch.set_grad_enabled(enabled):
                report = self.verify(branch, x)
                self.assert_passes(report)
                self.assertEqual(report["outputs"][0]["bits"], words(torch.tensor([expected])))
                self.assertEqual(torch.is_grad_enabled(), enabled)

    def test_inference_mode(self) -> None:
        """`torchlean.verify` inside `torch.inference_mode()`, whose tensors have no version
        counter: the capture still encodes each tensor once, and the check passes."""
        import torch

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(),
                                    torch.nn.Linear(8, 2)).eval()
        x = torch.randn(1, 4)
        with torch.inference_mode():
            report = self.verify(model, x, checks=EXECUTE)
        self.assert_passes(report)

    def test_views(self) -> None:
        """The capture and its reference read the caller's tensors, not compact copies: one
        strided view at an offset given twice, and a lazily negated view."""
        import torch

        base = torch.arange(12., requires_grad=True)
        view = base.reshape(3, 4)[:, 1::2]

        def layout(a, b):
            same = a is b and a.stride() == (4, 2) and a.storage_offset() == 1
            return a + 1 if same else a + 2

        report = self.verify(layout, view, view)
        self.assert_passes(report)
        self.assertEqual(report["outputs"][0]["bits"], words(view + 1))
        torch.testing.assert_close(base, torch.arange(12.))

        imag = torch.tensor([1 + 2j, 3 + 4j]).conj().imag.detach()

        def sign(x):
            return x + 10 if x.is_neg() and x.stride() == (2,) else x - 10

        report = self.verify(sign, imag)
        self.assert_passes(report)
        self.assertEqual(report["outputs"][0]["bits"], words(torch.tensor([8.0, 6.0])))

    def test_variance(self) -> None:
        """The variance at a count that the dtype does not hold, 65536 in binary16 and 257 in
        bfloat16, is PyTorch's word for word, with each correction and over one, two and all axes,
        and within four units in the last place in binary32 and binary64, where PyTorch's
        recurrence rounds otherwise. It is NaN over one entry at the correction 1 and over no
        entries. Sums that are exact are divided once, also where the mean of the squares would
        underflow. At the correction 0 a capture divides by the count in the IR's `mean` and holds
        no constant of it."""
        import torch

        generator = torch.Generator().manual_seed(0)
        cases = [(torch.float16, (1, 65536)), (torch.bfloat16, (257, 2)), (torch.float32, (4, 8)),
                 (torch.float64, (3, 5, 2))]
        for dtype, shape in cases:
            x = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype)
            for dims, correction, keepdim in [(None, 0, False), (None, 1, True), (0, 0, True),
                                              ((0, 1), 2, False)]:
                with self.subTest(dtype=dtype, dims=dims, correction=correction):
                    def variance(x):
                        return torch.var(x, dim=dims, correction=correction, keepdim=keepdim)
                    if dtype in (torch.float16, torch.bfloat16):
                        self.assert_passes(self.verify(variance, x))
                        continue
                    report = self.verify(variance, x, checks=EXECUTE)
                    self.assert_passes(report)
                    integer = torch.int32 if dtype == torch.float32 else torch.int64
                    expected = variance(x).reshape(-1).view(integer).tolist()
                    for word, wanted in zip(report["outputs"][0]["bits"], expected, strict=True):
                        self.assertLessEqual(abs(word - wanted), 4)
        for shape in ((1,), (0,)):
            with self.subTest(shape=shape):
                self.assert_passes(self.verify(lambda x: torch.var(x), torch.ones(shape)))
        tiny = torch.tensor([-(2.0 ** -537), 2.0 ** -537, 0, 0], dtype=torch.float64)
        for x, correction in ((torch.tensor([3.0, -3, 0, 0, 0, 0, 0]), 1), (tiny, 3), (tiny, 4)):
            with self.subTest(x=x, correction=correction):
                self.assert_passes(self.verify(lambda x: torch.var(x, correction=correction), x))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "variance.json"
            self.verify(lambda x: torch.var(x, correction=0), torch.ones(4), export=path)
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(tags(document).count("mean"), 2)
            self.assertNotIn("divElem", tags(document))

    def test_wide_top_k_mask(self) -> None:
        """A routing mask of another dtype than its scores is never captured as a top-k mask of the
        scores' dtype: one whose `zeros_like` sets the dtype, or has a wider operand, is captured
        at its own dtype with no top-k mask."""
        import torch

        def mask(zeros):
            return lambda x: zeros(x).scatter(-1, torch.topk(x, 2, dim=-1).indices, 1.0)

        x = torch.tensor([[0.5, 2.0, -1.0, 3.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "narrow.json"
            self.assert_passes(self.verify(mask(torch.zeros_like), x, export=path))
            self.assertEqual(tags(json.loads(path.read_text(encoding="utf-8"))).count("topkMask"),
                             1)
            for label, zeros, element in [
                    ("a wider dtype", lambda x: torch.zeros_like(x, dtype=torch.float64), "float64"),
                    ("a narrower dtype", lambda x: torch.zeros_like(x, dtype=torch.float16),
                     "float16"),
                    ("a wider operand", lambda x: torch.zeros_like(x.double()), "float64")]:
                with self.subTest(label):
                    path = Path(directory) / f"{label}.json"
                    report = self.verify(mask(zeros), x, export=path)
                    self.assert_passes(report)
                    self.assertEqual(report["outputs"][0]["element_type"], element)
                    self.assertNotIn("topkMask", tags(json.loads(path.read_text(encoding="utf-8"))))

    def test_top_k_cutoff_assumption(self) -> None:
        """Of masks of the top 0, 2 and 4 of tied scores, only the partial one depends on which
        tied entries are selected: the capture and the report name its assumption and its step."""
        import torch

        def masks(x):
            return tuple(torch.zeros_like(x).scatter(-1, torch.topk(x, k, dim=-1).indices, 1.0)
                         for k in (0, 2, 4))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "masks.json"
            report = self.verify(masks, torch.tensor([[1.0, 1.0, 1.0, 1.0]]), checks=EXECUTE,
                                 export=path)
            self.assert_passes(report)
            document = json.loads(path.read_text(encoding="utf-8"))
        constraints = document["capture_constraints"]
        self.assertEqual(len(constraints), 1)
        constraint = constraints[0]
        self.assertEqual({key: constraint[key] for key in ("kind", "k", "axis", "status",
                                                             "assumptions")},
                         {"kind": "top_k_mask_agreement", "k": 2, "axis": 1,
                          "status": "not_checked",
                          "assumptions": ["finite_scores", "strict_cutoff_gap"]})
        op = steps(document)[constraint["ref"][0]]["op"]
        self.assertEqual(op["record"]["tag"], "topkMask")
        self.assertEqual(op["record"]["fields"][1:], [{"nat": 1}, {"nat": 2}])
        self.assertEqual(op["inputs"], [constraint["value_ref"]])
        self.assertEqual(steps(document)[constraint["value_ref"][0]]["input"]["index"], 0)
        self.assertEqual(report["capture_constraints"], constraints)
        self.assertEqual(report["capture_constraints_status"], "not_checked")

    def test_functorch_regions(self) -> None:
        """torch.export records `torch.vmap` as a functorch level and indexing under
        TransformGetItemToIndex as `flat_apply` of `ModIndex` (transformers' masks), which the
        capture replaces by the ATen operators they run: a vmap of an indexing, a nested vmap of a
        number added to `exp`, and a vmap over the rows of a matmul by a parameter."""
        import torch
        from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

        def masked(x):
            keep = x[0] > 0
            with TransformGetItemToIndex():
                mask = torch.vmap(lambda i: keep[i])(torch.arange(x.shape[1]))
            return x * mask

        weight = torch.tensor([[1.0, -2.0], [0.5, 4.0], [3.0, 0.25]], dtype=torch.float64)
        x = torch.tensor([[1.0, -2.0, 3.0], [0.5, 0.25, -1.0]], dtype=torch.float64)
        for label, function in [
                ("indexing", masked),
                ("nested", lambda x: torch.vmap(torch.vmap(lambda a: a.exp() + 1))(x)),
                ("rows", lambda x: torch.vmap(lambda r: torch.tanh(r @ weight))(x))]:
            with self.subTest(label):
                self.assert_passes(self.verify(function, x))

    def test_fresh_in_place_write(self) -> None:
        """An in-place pointwise write into a fresh tensor (`add_` and `mul_` of an `arange`, as
        transformers' masks write) is its functional operator, and one into an input is refused."""
        import torch

        def shifted(x):
            positions = torch.arange(x.shape[1], dtype=x.dtype)
            positions.add_(2).mul_(0.5)
            return x * positions

        x = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64)
        self.assert_passes(self.verify(shifted, x))
        report = self.verify(lambda x: x.add_(1) * 2, x.clone())
        self.assertEqual([check["status"] for check in report["checks"]],
                         ["unsupported"] * len(COMPARE))

    def test_unsupported_higher_order(self) -> None:
        """A higher-order operator or transform the capture does not lower ends in the report
        "Capture is unsupported" naming it, never in an exception: `scan`, and `torch.func.grad`,
        whose differentiated input torch.export lifts as a constant that a functorch level still
        wraps."""
        import torch
        from torch._higher_order_ops.scan import scan

        def scanned(x):
            return scan(lambda c, xs: (c + xs, c * xs), torch.zeros(3, dtype=x.dtype), x)[1]

        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
        for function, name in [(scanned, "scan"),
                               (lambda x: torch.func.grad(lambda a: a.sin().sum())(x[0]),
                                "a tensor constant that a functorch transform level still wraps")]:
            with self.subTest(name):
                report = self.verify(function, x)
                self.assertFalse(report["ok"])
                self.assertTrue(all(check["status"] == "unsupported"
                                    for check in report["checks"]))
                self.assertIn(name, report["checks"][0]["message"])
                self.assertTrue(report["checks"][0]["message"].startswith(
                    "Capture is unsupported: "))

    def test_backward_output_masks(self) -> None:
        """A joint forward-backward graph (aot_export_module, trace_joint) whose backward
        operators skip results by their output masks lowers through the pullbacks of their
        forward operators, and its gradient is PyTorch's up to rounding: a convolution without a
        bias (`bias_sizes = [0]`), batch norm in training (`_native_batch_norm_legit_functional`,
        whose running statistics the backward reads updated), a group norm without affine
        parameters (saved statistics read through `detach`), a depthwise convolution and an
        instance norm (`Tensor()` running statistics)."""
        import struct

        import torch
        from torch._functorch.aot_autograd import aot_export_module

        torch.manual_seed(0)
        layers = torch.nn.Sequential(
            torch.nn.Conv2d(2, 4, 3, bias=False), torch.nn.BatchNorm2d(4),
            torch.nn.GroupNorm(2, 4, affine=False),
            torch.nn.Conv2d(4, 4, 3, groups=4, padding=1, bias=False),
            torch.nn.InstanceNorm2d(4)).double()
        for parameter in layers.parameters():
            parameter.requires_grad_(False)

        class Loss(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = layers
                self.x = torch.nn.Parameter(torch.randn(2, 2, 5, 5, dtype=torch.float64))

            def forward(self):
                y = self.layers(self.x)
                return ((y * y.detach().sin()).sum(),)

        loss = Loss()
        graph, signature = aot_export_module(loss, (), trace_joint=True, output_loss_index=0)
        backward = {str(node.target) for node in graph.graph.nodes
                    if node.op == "call_function" and "backward" in str(node.target)}
        self.assertEqual(backward, {"aten.convolution_backward.default",
                                    "aten.native_batch_norm_backward.default",
                                    "aten.native_group_norm_backward.default"})
        state = {**dict(loss.named_parameters()), **dict(loss.named_buffers())}
        arguments = [state[name].detach().clone()
                     for name in (*signature.parameters, *signature.buffers)]
        expected = graph(*[argument.clone() for argument in arguments])
        report = self.verify(graph, *arguments, checks=EXECUTE)
        self.assert_passes(report)
        for output, value in zip(report["outputs"], expected):
            if not value.is_floating_point():
                continue
            got = torch.tensor(struct.unpack(f"<{len(output['bits'])}d",
                                             struct.pack(f"<{len(output['bits'])}Q",
                                                         *output["bits"])),
                               dtype=torch.float64).reshape(value.shape)
            torch.testing.assert_close(got, value, rtol=1e-12, atol=1e-12)

    def test_as_strided_scatter(self) -> None:
        """`as_strided_scatter` is a scatter into the entries of its operand's clone that the view
        addresses, in rows, columns and a transposed operand, and refused where it writes a
        storage word twice."""
        import torch

        x = torch.arange(12.0, dtype=torch.float64).reshape(3, 4)
        src = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], dtype=torch.float64)
        for label, function in [
                ("rows", lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (4, 1), 1)),
                ("columns", lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (1, 4), 5)),
                ("transposed", lambda x, s: torch.as_strided_scatter(x.t(), s, (2, 2), (3, 1), 2))]:
            with self.subTest(label):
                self.assert_passes(self.verify(function, x, src))
        report = self.verify(lambda x, s: torch.as_strided_scatter(x, s, (2, 2), (0, 1), 0),
                             x, src)
        self.assertEqual([check["status"] for check in report["checks"]],
                         ["unsupported"] * len(COMPARE))
        # torch.export of PyTorch 2.15 and later refuses the overlapping view itself.
        message = report["checks"][0]["message"]
        self.assertTrue("as_strided_scatter writing a storage word twice" in message
                        or "torch.export raised" in message
                        and "refers to a single memory location" in message, message)


    def captured(self, function, *inputs, checks=COMPARE) -> tuple[dict, dict]:
        """The report of `function` at `inputs` and the capture document it checked."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            report = self.verify(function, *inputs, checks=checks, export=str(path))
            return report, json.loads(path.read_text())

    def clamp_pullback(self, call, operands, seed) -> list:
        """TorchLean's pullback of the one clamp record that the capture of `call` at the binary64
        `operands` writes, at the cotangent `seed`, run by the checker as a `pullback` step of that
        record: one binary64 tensor per operand, the cotangent of the record's input of that
        position."""
        import struct

        import torch

        report, document = self.captured(lambda *xs: (call(*xs[:-1]), xs[-1]),
                                         *operands, seed, checks=EXECUTE)
        self.assert_passes(report)
        nodes = document["artifact"]["nodes"]
        (step,) = [i for i, node in enumerate(nodes)
                   if node.get("op", {}).get("record", {}).get("tag") == "clamp"]
        (seeded,) = [i for i, node in enumerate(nodes)
                     if node.get("input", {}).get("index") == len(operands)]
        body = nodes[step]["op"]
        nodes.append({"pullback": {"record": body["record"], "inputs": body["inputs"],
                                   "cotangents": [[[seeded, 0]]]}})
        artifact = document["artifact"]
        artifact["scalars"].append(artifact["scalars"][step])
        artifact["constants"].append(None)
        artifact["outputs"] = [[len(nodes) - 1, j] for j in range(len(operands))]
        document.pop("reference_outputs", None)
        pulled = self.verify(document, checks=EXECUTE)
        self.assert_passes(pulled)
        return [torch.tensor(struct.unpack(f"<{len(output['bits'])}d",
                                           struct.pack(f"<{len(output['bits'])}Q", *output["bits"])),
                             dtype=torch.float64) for output in pulled["outputs"]]

    def test_clamp_tie_rules(self) -> None:
        """Each clamp is captured at the tie rule of the running PyTorch (`Tensor.ClampTies`,
        measured on 2.13.0, 2.14.1, 2.15.0 and 2.17.0.dev20261209), with PyTorch's values:
        hardtanh and relu6 at `interior` on every version; clamp, clip, clamp_min and clamp_max
        at number bounds at `closed` up to 2.13 and `interior` since 2.14; at one or two tensor
        bounds at `closed` up to 2.13 and `split` since 2.14. The record's tie field is the
        Boolean `ties = closed` at `interior` and `closed`, and the natural 2 at `split`."""
        import torch
        import torch.nn.functional as F

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 14)
        number = ("clamp", "interior" if since else "closed")
        tensor = ("clamp", "split" if since else "closed")
        fields = {"interior": {"bool": False}, "closed": {"bool": True}, "split": {"nat": 2}}
        x = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0], dtype=torch.float64)
        lo, hi = torch.zeros(5, dtype=torch.float64), torch.ones(5, dtype=torch.float64)
        cases = [
            ("hardtanh", lambda x: F.hardtanh(x, 0.0, 1.0), (x,), ("clamp", "interior")),
            ("relu6", F.relu6, (x,), ("clamp", "interior")),
            ("clamp at numbers", lambda x: torch.clamp(x, 0.0, 1.0), (x,), number),
            ("clip at numbers", lambda x: torch.clip(x, 0.0, 1.0), (x,), number),
            ("clamp at a number", lambda x: torch.clamp(x, min=0.0), (x,), number),
            ("clamp_min at a number", lambda x: torch.clamp_min(x, 0.0), (x,), number),
            ("clamp_max at a number", lambda x: torch.clamp_max(x, 1.0), (x,), number),
            ("clamp at a tensor", lambda x, lo: torch.clamp(x, min=lo), (x, lo), tensor),
            ("clamp_max at a tensor", lambda x, hi: torch.clamp_max(x, hi), (x, hi), tensor),
            ("clamp at tensors", lambda x, lo, hi: torch.clamp(x, lo, hi), (x, lo, hi),
             tensor)]
        for label, function, inputs, (tag, rule) in cases:
            with self.subTest(label):
                report, document = self.captured(function, *inputs)
                self.assert_passes(report)
                ops = [step["op"]["record"] for step in steps(document) if "op" in step
                       and step["op"]["record"]["tag"] in ("clamp", "maximum", "minimum")]
                self.assertEqual([op["tag"] for op in ops], [tag])
                self.assertEqual(ops[0]["fields"][-1], fields[rule])

    def test_clamp_gradients(self) -> None:
        """TorchLean's pullback of the clamp that the capture writes for the running PyTorch, run
        by the checker as a `pullback` step of the captured record, is PyTorch's gradient in
        every word, at one and at two tensor bounds: at ordinary ties, at `x < lo = hi`,
        `x = lo = hi` and `x > lo = hi`, at reversed bounds and with a NaN in `x`, `lo` or `hi`.
        Since 2.14 the record is `split`, PyTorch's rule: at a NaN operand the input receives
        the seed unless `x < lo` or `x > hi` holds, no operand receives it at `x` beyond one bound
        with the other NaN, and the upper bound receives it too at a NaN `x` with `lo > hi`. Up to
        2.13 it is `closed`, which differs from 2.13 at two of these points: at
        `x < lo = hi`, where 2.13 gives the lower bound nothing and `closed` the seed, and at
        `x > hi` with a NaN `lo`, where 2.13's upper bound (`hi < x or hi < lo`) receives it and
        `closed`'s, which first compares `x` with `lo`, does not. (A joint graph would not test
        this: autograd writes clamp's backward formula as `where` and comparisons.)"""
        import struct

        import torch

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 14)
        nan = float("nan")
        both = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0), (0.5, 2.0, 1.0), (3.0, 2.0, 1.0), (0.5, 0.0, 1.0),
                (-2.0, 0.0, 1.0), (3.0, 0.0, 1.0), (nan, 0.0, 1.0), (0.5, nan, 1.0),
                (0.5, 0.0, nan), (-1.0, 0.0, nan), (2.0, nan, 1.0), (nan, nan, nan)]
        one = [(1.0, 1.0), (0.0, 1.0), (2.0, 1.0), (nan, 1.0), (1.0, nan)]
        for label, points, call in [
                ("two tensor bounds", both, torch.clamp),
                ("tensor lower bound", one, lambda x, b: torch.clamp(x, min=b)),
                ("clamp_max at a tensor", one, torch.clamp_max)]:
            with self.subTest(label):
                operands = [torch.tensor(column, dtype=torch.float64)
                            for column in zip(*points)]
                seed = torch.arange(1.0, len(points) + 1, dtype=torch.float64)
                pulled = self.clamp_pullback(call, operands, seed)
                leaves = [operand.clone().requires_grad_() for operand in operands]
                expected = torch.autograd.grad(call(*leaves), leaves, seed)
                for index, (got, value) in enumerate(zip(pulled, expected)):
                    count = len(got)
                    # 2.13 at x < lo = hi (point 2, the lower bound) and at x > hi with a NaN lo
                    # (point 14, the upper bound): `closed` gives (3, 0) where 2.13 gives (0, 15).
                    known = {1: (2, 3.0, 0.0), 2: (14, 0.0, 15.0)}
                    if not since and label == "two tensor bounds" and index in known:
                        point, ours, theirs = known[index]
                        self.assertEqual((got[point].item(), value[point].item()), (ours, theirs))
                        got[point] = value[point]
                    self.assertEqual(struct.pack(f"<{count}d", *got.tolist()),
                                     struct.pack(f"<{count}d", *value.tolist()),
                                     (index, got.tolist(), value.tolist()))

    def test_hardtanh_nan(self) -> None:
        """At a NaN input the pullback of the captured `hardtanh` and `relu6` (`ties = interior`)
        gives the input `0`, and the seed strictly inside the bounds, at NaNs in the first entry,
        an inner one and the last of 33 (PyTorch's vectorized loop and its scalar tail). Since 2.16
        that is PyTorch's gradient word for word. Up to 2.15 PyTorch's CPU `hardtanh_backward`
        gives the seed at a NaN in its scalar loop and `0` in its vectorized loop, so there the
        test compares the entries without a NaN only."""
        import struct

        import torch
        import torch.nn.functional as F

        since = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 16)
        nan = float("nan")
        values = [-7.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 6.0, 7.0, float("inf")] * 3
        for position in (0, 10, 32):
            values[position] = nan
        x = torch.tensor(values, dtype=torch.float64)
        seed = torch.arange(1.0, len(values) + 1, dtype=torch.float64)
        for label, call in [("hardtanh", lambda v: F.hardtanh(v, -1.0, 3.0)), ("relu6", F.relu6)]:
            with self.subTest(label):
                got = self.clamp_pullback(call, [x], seed)[0]
                self.assertEqual([got[p].item() for p in (0, 10, 32)], [0.0, 0.0, 0.0])
                leaf = x.clone().requires_grad_()
                (expected,) = torch.autograd.grad(call(leaf), (leaf,), seed)
                kept = torch.ones(len(values), dtype=torch.bool) if since else ~torch.isnan(x)
                self.assertEqual(struct.pack(f"<{int(kept.sum())}d", *got[kept].tolist()),
                                 struct.pack(f"<{int(kept.sum())}d", *expected[kept].tolist()),
                                 (got.tolist(), expected.tolist()))

    def test_piecewise_activations(self) -> None:
        """hardsigmoid, hardswish, hardshrink, softshrink, threshold, relu6, prelu, rrelu in
        evaluation and hardtanh at its own bounds are compositions of IR operators whose words are
        PyTorch's at binary64, binary32, binary16 and bfloat16, at the kinks, zero, infinities and
        a NaN, through `torch.export` and through FX's symbolic trace of the modules. Their joint
        forward-backward graph (rrelu's excepted) lowers each backward kernel through the
        pullback of the composition, and the gradient is PyTorch's at the kinks too."""
        import struct

        import torch
        import torch.nn.functional as F
        from torch._functorch.aot_autograd import aot_export_module

        class Activations(torch.nn.Module):
            def __init__(self, rrelu=True):
                super().__init__()
                self.rrelu = rrelu
                self.prelu = torch.nn.PReLU(3)
                with torch.no_grad():
                    self.prelu.weight.copy_(torch.tensor([0.25, -0.5, 0.1]))

            def forward(self, x):
                rrelu = (F.rrelu(x, 0.1, 0.3, training=False),) if self.rrelu else ()
                return (F.hardsigmoid(x), F.hardswish(x), F.hardshrink(x, 0.1),
                        F.softshrink(x, 0.1), F.threshold(x, 0.1, 0.3), F.relu6(x),
                        self.prelu(x), F.hardtanh(x, -2.0, 3.0), *rrelu)

        # Without -0, which the IR's clamp at the lower bound +0 maps to +0 where relu6 keeps it,
        # and without negative entries inside [-0.1, 0.1], to which PyTorch's scalar loop of
        # binary16 and bfloat16 softshrink gives -0 and its vectorized loop +0.
        kinks = [-7.0, -6.0, -3.0, -2.999, -2.0, -1.0, -0.5, -0.2, 0.0, 0.1, 0.25, 0.5, 1.0,
                 2.999, 3.0, 6.0, 7.0, 0.05]
        special = [float("inf"), float("-inf"), float("nan")]
        values = torch.tensor(kinks + special + [0.75] * 3, dtype=torch.float64).reshape(2, 3, 4)
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                self.assert_passes(self.verify(Activations().to(dtype), values.to(dtype)))
        modules = torch.nn.Sequential(torch.nn.Hardswish(), torch.nn.Hardsigmoid(),
                                      torch.nn.Hardshrink(0.2), torch.nn.Softshrink(0.05),
                                      torch.nn.Threshold(0.3, -1.0), torch.nn.RReLU().eval(),
                                      torch.nn.ReLU6())
        from torchlean import export
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNotNone(export.export_torchlean_graph_json(
                modules, values.float(), Path(directory) / "fx.json", prefer_torch_export=False))

        class Loss(torch.nn.Module):
            def __init__(self, outputs):
                super().__init__()
                # rrelu's joint graph calls rrelu_with_noise_functional, which is not imported.
                self.layers, self.outputs = Activations(rrelu=False).double(), outputs
                for parameter in self.layers.parameters():
                    parameter.requires_grad_(False)
                self.x = torch.nn.Parameter(torch.tensor(kinks + [0.75] * 6,
                                                         dtype=torch.float64).reshape(2, 3, 4))

            def forward(self):
                ys = self.outputs(self.layers(self.x))
                return (sum((y * (y.detach().sin() + 2)).sum() for y in ys),)

        # PyTorch's binary64 hardsigmoid_backward multiplies by 1/6 rounded to binary32
        # (`0.1666666716337204` at x = 0), where the pullback multiplies by 1/6 in binary64: its
        # gradient is compared to a relative 2^-24, the others to 1e-12.
        for label, outputs, tolerance, kernels in [
                ("all but hardsigmoid", lambda ys: ys[1:], 1e-12,
                 {"aten.hardswish_backward.default", "aten.threshold_backward.default",
                  "aten.hardtanh_backward.default", "aten._prelu_kernel_backward.default"}),
                ("hardsigmoid", lambda ys: ys[:1], 2.0 ** -24,
                 {"aten.hardsigmoid_backward.default"})]:
            with self.subTest(label):
                loss = Loss(outputs)
                graph, signature = aot_export_module(loss, (), trace_joint=True,
                                                     output_loss_index=0)
                backward = {str(node.target) for node in graph.graph.nodes
                            if node.op == "call_function" and "backward" in str(node.target)}
                self.assertTrue(kernels <= backward, backward)
                state = {**dict(loss.named_parameters()), **dict(loss.named_buffers())}
                arguments = [state[name].detach().clone()
                             for name in (*signature.parameters, *signature.buffers)]
                expected = graph(*[argument.clone() for argument in arguments])
                report = self.verify(graph, *arguments, checks=EXECUTE)
                self.assert_passes(report)
                self.assertEqual(len(report["outputs"]), len(expected))
                for output, value in zip(report["outputs"], expected):
                    count = len(output["bits"])
                    got = torch.tensor(struct.unpack(f"<{count}d",
                                                     struct.pack(f"<{count}Q", *output["bits"])),
                                       dtype=torch.float64).reshape(value.shape)
                    torch.testing.assert_close(got, value, rtol=tolerance, atol=1e-12)

    def test_mobilenet_v3(self) -> None:
        """torchvision's MobileNetV3-Small (hardswish, hardsigmoid in its squeeze-excitation
        blocks) and LR-ASPP on MobileNetV3-Large, a segmentation model, capture and type check at
        a 64 x 64 image."""
        import torch
        import torchvision

        torch.manual_seed(0)
        x = torch.randn(1, 3, 64, 64)
        for label, model in [
                ("mobilenet_v3_small", torchvision.models.mobilenet_v3_small(weights=None)),
                ("lraspp_mobilenet_v3_large", torchvision.models.segmentation
                 .lraspp_mobilenet_v3_large(weights=None, weights_backbone=None))]:
            with self.subTest(label):
                self.assert_passes(self.verify(model.eval(), x, checks=("types",)))

    def test_exact_gelu(self) -> None:
        """The exact GELU and `torch.erf` execute at every floating dtype. Their `erf` is
        FloatLib's `Model.erf` to nearest even, so the words are those of the GELU's schedule
        `(x * RN(1/2)) * (1 + erf(x * √RN(1/2)))` with each operation and `erf` correctly rounded,
        in binary32 for binary16 and bfloat16 and then rounded once, computed here with exact
        rationals and 200-digit mpmath. PyTorch's `erf` is its own approximation, and where
        `1 + erf` cancels its GELU differs more: PyTorch 2.13's binary32 `gelu(-3)` is 1140 units
        in the last place from the real value."""
        from fractions import Fraction
        import struct

        import mpmath
        import torch
        import torch.nn.functional as F

        mpmath.mp.dps = 200
        formats = {torch.float64: (53, -1022, 1023), torch.float32: (24, -126, 127)}

        def rounded(value, dtype):
            # `value` (a Fraction or an mpf) rounded to nearest even in the format of `dtype`.
            precision, emin, emax = formats[dtype]
            exact = value if isinstance(value, Fraction) else Fraction(
                int(mpmath.nint(value * mpmath.mpf(2) ** 1300)), 2 ** 1300)
            if exact == 0:
                return 0.0
            magnitude = abs(exact)
            exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
            if Fraction(2) ** exponent > magnitude:
                exponent -= 1
            quantum = Fraction(2) ** (max(exponent, emin) - precision + 1)
            result = round(magnitude / quantum) * quantum
            result = float("inf") if result >= 2 ** (emax + 1) else float(result)
            return -result if exact < 0 else result

        def erf(x, dtype):
            if x == 0 or x in (float("inf"), float("-inf")):
                return x if x == 0 else (1.0 if x > 0 else -1.0)
            return rounded(mpmath.erf(mpmath.mpf(x)), dtype)

        def gelu(x, dtype):
            if x in (float("inf"), float("-inf")):
                return x if x > 0 else -0.0
            half = rounded(Fraction(1, 2), dtype)
            root = rounded(mpmath.sqrt(mpmath.mpf(half)), dtype)
            value = erf(rounded(Fraction(x) * Fraction(root), dtype), dtype)
            left = x * half if x == 0 else rounded(Fraction(x) * Fraction(half), dtype)
            right = rounded(1 + Fraction(value), dtype)
            # A zero factor gives the zero of IEEE 754's sign rule, which a Fraction drops.
            return left * right if left == 0 or right == 0 else \
                rounded(Fraction(left) * Fraction(right), dtype)

        x = torch.tensor([-30.0, -6.0, -3.0, -1.0, -0.5, -1e-3, -0.0, 0.0, 1e-3, 0.5, 1.0, 3.0,
                          6.0, 30.0], dtype=torch.float64)
        codes = {torch.float64: ("<{}Q", "<{}d"), torch.float32: ("<{}I", "<{}f"),
                 torch.float16: ("<{}H", "<{}e"), torch.bfloat16: ("<{}H", None)}
        for dtype in codes:
            for label, function, schedule in (("gelu", F.gelu, gelu), ("erf", torch.erf, erf)):
                with self.subTest(f"{label} {dtype}"):
                    value = x.to(dtype)
                    report = self.verify(function, value, checks=EXECUTE)
                    self.assert_passes(report)
                    bits = report["outputs"][0]["bits"]
                    word, real = (code.format(len(bits)) if code else None
                                  for code in codes[dtype])
                    if real is None:
                        got = [struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in bits]
                    else:
                        got = list(struct.unpack(real, struct.pack(word, *bits)))
                    work = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                    wanted = torch.tensor([schedule(v, work) for v in value.to(work).tolist()],
                                          dtype=work).to(dtype).double().tolist()
                    self.assertEqual([struct.pack("<d", v) for v in got],
                                     [struct.pack("<d", v) for v in wanted], (got, wanted))

    def test_export_errors(self) -> None:
        """An exception that torch.export raises itself is the report "Capture is unsupported:
        torch.export raised" with the exception's type and message: `associative_scan` on the CPU
        (torch 2.13), `torch.func.hessian` (2.13 and 2.15) and a vmap over dimension 1 (2.13 to
        the 2.17 nightly). Where torch.export captures the program the report names what the
        capture refuses."""
        import torch
        from torch._higher_order_ops.associative_scan import associative_scan

        class Function(torch.nn.Module):
            def __init__(self, function):
                super().__init__()
                self.function = function

            def forward(self, x):
                return self.function(x)

        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
        for label, function in [
                ("associative_scan", lambda x: associative_scan(lambda a, b: a + b, x, 0)),
                ("hessian", lambda x: torch.func.hessian(lambda a: a.sin().sum())(x[0])),
                ("vmap over dimension 1",
                 lambda x: torch.vmap(lambda c: c.cumsum(0) * c, in_dims=1, out_dims=1)(x))]:
            with self.subTest(label):
                try:
                    torch.export.export(Function(function), (x.clone(),))
                    raised = None
                except Exception as error:  # noqa: BLE001 - any exception is the case
                    raised = error
                report = self.verify(function, x)
                self.assertFalse(report["ok"])
                self.assertTrue(all(check["status"] == "unsupported"
                                    for check in report["checks"]))
                message = report["checks"][0]["message"]
                if raised is None:
                    self.assertTrue(message.startswith("Capture is unsupported: "), message)
                else:
                    self.assertEqual(message, "Capture is unsupported: torch.export raised "
                                     f"{type(raised).__name__}: {raised}")

    def test_state_guard(self) -> None:
        """`_graph._torch_state` puts back what a capture leaves open or changed when it fails
        inside: a forward-AD dual level, vmap, grad and jvp levels, a torch dispatch mode and a
        torch-function mode entered and never left, grad and forward-grad modes off, CPU autocast
        and an included dispatch key. After it, `torch.func.hessian` runs."""
        import torch
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode
        from torchlean._graph import _torch_state

        functorch = torch._C._functorch
        key = torch._C.DispatchKey.Negative

        def state():
            return (len(functorch.get_interpreter_stack() or ()), torch.is_grad_enabled(),
                    torch._C._is_fwd_grad_enabled(),
                    torch.is_autocast_enabled("cpu"), torch._C._len_torch_dispatch_stack(),
                    torch._C._len_torch_function_stack(),
                    torch._C._dispatch_tls_is_dispatch_key_included(key))

        before = state()
        with self.assertRaises(RuntimeError):
            with _torch_state():
                torch._C._enter_dual_level()
                functorch._vmap_increment_nesting(2, "error")
                functorch._grad_increment_nesting()
                functorch._jvp_increment_nesting()
                TorchDispatchMode().__enter__()
                TorchFunctionMode().__enter__()
                torch._C._set_grad_enabled(False)
                torch._C._set_fwd_grad_enabled(False)
                torch.set_autocast_enabled("cpu", True)
                torch._C._dispatch_tls_set_dispatch_key_included(key, True)
                raise RuntimeError("the capture fails here")
        self.assertEqual(state(), before)
        x = torch.tensor([0.3, -1.2], dtype=torch.float64)
        hessian = torch.func.hessian(lambda v: (v.sin() * v).sum())(x)
        self.assertTrue(torch.allclose(hessian, torch.diag(2 * x.cos() - x * x.sin()),
                                       rtol=1e-12, atol=1e-12))

    def test_state_guard_other_threads(self) -> None:
        """`_graph._torch_state` leaves process-wide settings as they are: another thread sets the
        default dtype while a capture runs, between two barriers, and the capture leaves it at
        that thread's value when it succeeds and when it fails, while its own grad mode, which is
        the thread's, is put back. The default dtype it changes itself stays changed too, as it
        would after running the model eagerly."""
        import threading

        import torch
        from torchlean._graph import _torch_state

        entry = torch.get_default_dtype()
        try:
            for fails in (False, True):
                torch.set_default_dtype(torch.float32)
                started, written = threading.Barrier(2), threading.Barrier(2)

                def other() -> None:
                    started.wait()
                    torch.set_default_dtype(torch.float64)
                    written.wait()

                thread = threading.Thread(target=other)
                thread.start()
                try:
                    with _torch_state():
                        torch._C._set_grad_enabled(False)
                        started.wait()
                        written.wait()
                        if fails:
                            raise RuntimeError("the capture fails here")
                except RuntimeError:
                    pass
                thread.join()
                self.assertEqual(torch.get_default_dtype(), torch.float64, f"fails={fails}")
                self.assertTrue(torch.is_grad_enabled())
            torch.set_default_dtype(torch.float32)
            with _torch_state():
                torch.set_default_dtype(torch.float64)
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(entry)

    def test_capture_restores_state(self) -> None:
        """A capture leaves no PyTorch state behind, refused or not. After `verify` of each of
        `torch.func.hessian`, `jacfwd`, `jacrev`, `jvp`, `grad`, `vmap` (captured, chunked and
        refused, of a `grad`) and of two programs torch.export refuses, in this one process: no
        functorch level, mode or forward-AD dual level is open, the grad modes and dispatch keys
        are as before, a second `verify` gives the same report, and every transform, forward AD,
        backward and torch.export run eagerly with their closed-form results. On the 2.17
        nightly a refused hessian left a dual level open, and the next hessian raised "Nested
        forward mode AD is not supported"."""
        import torch
        import torch.autograd.forward_ad as forward_ad

        def f(v):
            return (v.sin() * v).sum()

        def g(v):
            return v.sin() * v

        def branch(v):
            return v.sin() if v.sum() > 0 else v.cos()  # torch.export refuses the branch

        class Function(torch.nn.Module):
            def __init__(self, function):
                super().__init__()
                self.function = function

            def forward(self, x):
                return self.function(x)

        def dual_level_free():
            try:
                level = torch._C._enter_dual_level()
            except RuntimeError:
                return False
            torch._C._exit_dual_level(level=level)
            return True

        def state():
            keys = torch._C.DispatchKey.__members__.values()
            return (len(torch._C._functorch.get_interpreter_stack() or ()), dual_level_free(),
                    torch.is_grad_enabled(), torch._C._is_fwd_grad_enabled(),
                    torch._C._len_torch_dispatch_stack(), torch._C._len_torch_function_stack(),
                    [torch._C._dispatch_tls_is_dispatch_key_included(key) for key in keys],
                    [torch._C._dispatch_tls_is_dispatch_key_excluded(key) for key in keys])

        def forward_tangent(x, t):
            with forward_ad.dual_level():
                return forward_ad.unpack_dual(g(forward_ad.make_dual(x, t))).tangent

        def backward(x):
            v = x.clone().requires_grad_()
            f(v).backward()
            return v.grad

        x = torch.tensor([0.3, -1.2, 2.5], dtype=torch.float64)
        rows = x.unsqueeze(0).expand(2, -1)
        d = x.sin() + x * x.cos()
        eager = {
            "hessian": (lambda: torch.func.hessian(f)(x), torch.diag(2 * x.cos() - x * x.sin())),
            "jacfwd": (lambda: torch.func.jacfwd(g)(x), torch.diag(d)),
            "jacrev": (lambda: torch.func.jacrev(g)(x), torch.diag(d)),
            "jvp": (lambda: torch.func.jvp(g, (x,), (torch.ones_like(x),))[1], d),
            "grad": (lambda: torch.func.grad(f)(x), d),
            "vmap": (lambda: torch.vmap(g)(rows), g(rows)),
            "vmap of grad": (lambda: torch.vmap(torch.func.grad(f))(rows), d.expand(2, -1)),
            "forward AD": (lambda: forward_tangent(x, torch.ones_like(x)), d),
            "backward": (lambda: backward(x), d),
            "torch.export": (lambda: torch.export.export(Function(g), (x,)).module()(x), g(x))}
        captures = [
            ("hessian", lambda x: torch.func.hessian(f)(x)),
            ("jacfwd", lambda x: torch.func.jacfwd(g)(x)),
            ("jacrev", lambda x: torch.func.jacrev(g)(x)),
            ("jvp", lambda x: torch.func.jvp(g, (x,), (torch.ones_like(x),))[1]),
            ("grad", lambda x: torch.func.grad(f)(x)),
            ("vmap", lambda x: torch.vmap(g)(x.unsqueeze(0).expand(2, -1))),
            ("vmap of grad",
             lambda x: torch.vmap(torch.func.grad(f))(x.unsqueeze(0).expand(2, -1))),
            ("chunked vmap", lambda x: torch.vmap(lambda r: r.softmax(0), chunk_size=1)(
                x.unsqueeze(0).expand(2, -1))),
            ("vmap over dimension 1", lambda x: torch.vmap(
                lambda c: c.cumsum(0) * c, in_dims=1, out_dims=1)(x.unsqueeze(0).expand(2, -1))),
            ("data-dependent branch", branch)]
        for label, function in captures:
            with self.subTest(label):
                before = state()
                first = self.verify(function, x, checks=("types",))["checks"][0]
                self.assertEqual(state(), before)
                for name, (run, expected) in eager.items():
                    with self.subTest(f"{label}, then {name}"):
                        self.assertTrue(torch.allclose(run(), expected, rtol=1e-12, atol=1e-12))
                second = self.verify(function, x, checks=("types",))["checks"][0]
                self.assertEqual((second["status"], second["message"]),
                                 (first["status"], first["message"]))
                if label == "vmap":
                    self.assertEqual(first["status"], "checked", first["message"])
                else:
                    self.assertEqual(first["status"], "unsupported", first["message"])


@live(JAX, BUILT)
class JaxCapture(unittest.TestCase):
    """`torchlean.verify` on a JAX function, checked by the built checker."""

    def test_grouped_convolution(self) -> None:
        """A grouped convolution whose kernel the function closes over, at two and four groups:
        the kernel is one constant in JAX's layout, output channels then each group's input
        channels, the IR convolution's second operand, and the capture type-checks and runs."""
        import jax.numpy as jnp
        import numpy as np
        import torchlean
        from jax import lax

        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.standard_normal((1, 4, 6, 6)).astype(np.float32))
        for groups in (2, 4):
            kernel = jnp.asarray(rng.standard_normal((4, 4 // groups, 3, 3)).astype(np.float32))

            def convolution(x):
                return lax.conv_general_dilated(x, kernel, (1, 1), [(1, 1), (1, 1)],
                                                dimension_numbers=("NCHW", "OIHW", "NCHW"),
                                                feature_group_count=groups)

            with self.subTest(groups=groups):
                document = torchlean._capture(convolution, (x,), "jax", EXECUTE,
                                              checker=str(CHECKER))
                constants = [len(words) for words in document["artifact"]["constants"]
                             if words is not None]
                # The kernel and the convolution's zero bias, one word per output channel.
                self.assertEqual(sorted(constants), sorted([kernel.size, 4]))
                report = torchlean.verify(document, checks=EXECUTE, checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])

    def test_tridiagonal_solve_reverse_mode(self) -> None:
        """The import of `tridiagonal_solve` computes both arms of each pivot choice and selects
        one. At the identity system the swapping arm, not taken, would have the multiplier
        `d[i] / dl[i + 1] = 1 / 0`, and the zero cotangent that the selection gives it would make
        `0 * inf = NaN`. The capture with a pullback node per input of the system
        (`_artifact._pullbacks`) holds the solution and the IR's pullback steps of it, which the
        checker executes in binary32: finite, and within rounding of JAX's value and vjp, which
        differentiates the system implicitly."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        import torchlean
        from torchlean import _artifact, jaxpr

        solve = jax.lax.linalg.tridiagonal_solve
        inputs = [jnp.zeros(3, jnp.float32), jnp.ones(3, jnp.float32), jnp.zeros(3, jnp.float32),
                  jnp.ones((3, 2), jnp.float32)]
        value, vjp = jax.vjp(solve, *inputs)
        cotangent = jnp.arange(value.size, dtype=jnp.float32).reshape(value.shape) - 2
        lower = _artifact.lower

        def with_pullbacks(nodes, input_ids, output_ids, table):
            # The solution and its pullback to each input of the system along the last input.
            pullbacks = []
            for i, leaf in enumerate(input_ids[:4]):
                pullbacks.append(len(nodes))
                nodes.append(dict(id=len(nodes), kind="custom", primitive="pullback", outputs=1,
                                  inputs=4, input=i, parents=output_ids + input_ids,
                                  shape=nodes[leaf]["shape"], dtype=nodes[leaf]["dtype"]))
            return lower(nodes, input_ids, output_ids + pullbacks, table)

        with mock.patch.object(_artifact, "lower", with_pullbacks):
            document = jaxpr.export(lambda *xs: solve(*xs[:4]), *inputs, cotangent,
                                    checker=str(CHECKER))
        document["arguments"] = [jaxpr.encode(x) for x in (*inputs, cotangent)]
        report = torchlean.verify(document, checks=EXECUTE, checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])
        for output, want in zip(report["outputs"], [value, *vjp(cotangent)], strict=True):
            self.assertEqual(output["element_type"], "float32")
            got = np.asarray(output["bits"], np.uint32).view(np.float32)
            self.assertTrue(np.isfinite(got).all(), got)
            np.testing.assert_allclose(got, np.asarray(want).reshape(-1), rtol=1e-6)


@live(JAX)
class JaxReference(unittest.TestCase):
    """The reference outputs of a JAX capture against the plain Python call."""

    def test_dictionary_order(self) -> None:
        """JAX's pytrees sort a dictionary's keys, so for `{"z": 9, "a": 2}` the call
        `next(iter(d.values())) + 1` returns 10 in Python and 3 under `jax.jit`. The reference
        rejects such a function instead of recording 3 as the function's output, and keeps a
        function that reads its dictionary by key."""
        import jax
        import jax.numpy as jnp
        from torchlean import _jax_reference, jaxpr

        d = {"z": jnp.array([9.0], jnp.float32), "a": jnp.array([2.0], jnp.float32)}

        def first(d):
            return next(iter(d.values())) + 1

        self.assertEqual(float(first(d)[0]), 10.0)
        self.assertEqual(float(jax.jit(first)(d)[0]), 3.0)
        with self.assertRaises(jaxpr.Unsupported):
            _jax_reference.references(first, d)
        record = _jax_reference.references(lambda d: d["z"] * 2 + d["a"], d)
        want = jaxpr.encode(jnp.array([20.0], jnp.float32))
        self.assertEqual(record["reference_outputs"], [want])
        # The public capture flattens the arguments before tracing, so it checks the order itself:
        # `verify` reports the capture as unsupported instead of comparing the trace with itself.
        import torchlean

        with self.assertRaises(NotImplementedError):
            torchlean._capture(first, (d,), "jax", ("compare",))
        with self.assertRaises(NotImplementedError):
            torchlean._capture(lambda x, d: x + next(iter(d.values())),
                               (jnp.array([1.0], jnp.float32),), "jax", ("compare",),
                               kwargs={"d": d})
        # A dictionary inside a namedtuple is sorted too; static leaves stay as they are; the
        # model the caller passed is not called (the check runs on a copy, as the trace does).
        import collections

        Box = collections.namedtuple("Box", "d")
        with self.assertRaises(NotImplementedError):
            torchlean._capture(lambda b: next(iter(b.d.values())) + 1, (Box(d),), "jax",
                               ("compare",))

        class Counting:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, d, mode="sum"):
                self.calls += 1
                return d["z"] + d["a"] if mode == "sum" else d["z"]

        model = Counting()
        document = torchlean._capture(model, (d,), "jax", ("compare",), kwargs={"mode": "sum"})
        self.assertIn("reference_outputs", document)
        self.assertEqual(model.calls, 0)
        if CHECKER.is_file():
            report = torchlean.verify(first, d, frontend="jax", checks=("compare",),
                                      checker=str(CHECKER))
            self.assertFalse(report["ok"])
            self.assertEqual([c["status"] for c in report["checks"]], ["unsupported"])


@live(JAX, BUILT)
class StableHLOImport(unittest.TestCase):
    """`torchlean.stablehlo` on the modules of `scripts/checks/stablehlo/`, which JAX, PyTorch
    through torch_xla and TensorFlow emitted, printed without locations or module attributes
    (`jax_window.mlirbc` is the portable artifact that `jax.export` serializes). `records.json`
    gives the source of each, its arguments and the outputs of the producer's run of it on XLA's
    CPU backend, which the checker's run of the import must give word for word. Most arguments are
    small integers, so that every sum is exact and the outputs are those of every reduction
    order; the last argument of `jax_affine.mlir` is not, and reaches only an `fma`, rounded
    once."""

    def test_grouped_convolution(self) -> None:
        """A grouped convolution whose kernel is a constant of the module, at two and four
        groups: the import passes the kernel in its own layout, and the document type-checks."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        import torchlean
        from jax import lax
        from torchlean import stablehlo

        rng = np.random.default_rng(0)
        for groups in (2, 4):
            kernel = np.asarray(rng.standard_normal((4, 4 // groups, 3, 3)), np.float32)

            def convolution(x):
                return lax.conv_general_dilated(x, jnp.asarray(kernel), (1, 1),
                                                [(1, 1), (1, 1)],
                                                dimension_numbers=("NCHW", "OIHW", "NCHW"),
                                                feature_group_count=groups)

            with self.subTest(groups=groups):
                module = jax.jit(convolution).lower(jnp.ones((1, 4, 6, 6), jnp.float32)).as_text()
                document = stablehlo.lower(module, checker=str(CHECKER))
                report = torchlean.verify(document, checks=("types",), checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])

    def test_recorded_modules(self) -> None:
        import torchlean
        from torchlean import stablehlo

        folder = ROOT / "scripts/checks/stablehlo"
        records = json.loads((folder / "records.json").read_text())
        for name, record in records.items():
            with self.subTest(name=name):
                path = folder / name
                module = path.read_bytes() if path.suffix == ".mlirbc" else path.read_text()
                document = stablehlo.lower(module, checker=str(CHECKER))
                document.update(arguments=record["arguments"],
                                reference_outputs=record["outputs"])
                report = torchlean.verify(document, checks=COMPARE, bitwise=True,
                                          checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])


@live(JAX, BUILT)
class JAXComposed(unittest.TestCase):
    """The primitives that JAX defines by functions of its other primitives
    (`torchlean._jax_composed`), and the requests that leave the import one choice."""

    def functions(self) -> dict:
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.scipy import special

        def gradient(f):
            return jax.grad(lambda x: jnp.sum(f(x)))

        x = jnp.linspace(-0.9, 0.9, 7, dtype=jnp.float32)
        cases = {f"{name} at {dtype}": (getattr(lax, name), x.astype(dtype))
                 for name in ("sinpi", "cospi", "tanpi", "asinpi", "acospi", "atanpi", "exp2m1",
                              "log2p1")
                 for dtype in ("float32", "float16", "bfloat16")}
        cases.update({f"fmuladd at {dtype}": (lax.fmuladd, *[x.astype(dtype)] * 3)
                      for dtype in ("float32", "float16", "bfloat16")})
        return cases | {
            "atan2pi": (lax.atan2pi, jnp.array([1.0, -1, 0, -0.0]), jnp.array([-1.0, 2, -0.0, 1])),
            "one_minus_square": (gradient(jnp.tanh), x),
            "polynomial of 4 coefficients": (lambda c: jnp.polyval(c, x), jnp.ones(4)),
            "polynomial of 12 coefficients": (lambda c: jnp.polyval(c, x), jnp.linspace(-1, 2, 12)),
            "polynomial of integers": (lambda c: jnp.polyval(c, jnp.arange(5)), jnp.arange(4)),
            "select_n of an integer": (lambda v: jnp.select([v < 0, v < 0.5, v < 0.8],
                                                            [v, 2 * v, 3 * v], 9.0), x),
            "an accuracy mode": (gradient(special.erf), x),
            "stop_gradient of an integer": (lambda v: lax.stop_gradient(v) + v, jnp.arange(3)),
            "an unstable sort": (jnp.median, jnp.array([3.0, 1, 2, 5])),
        }

    def test_values(self) -> None:
        """Lean's run gives JAX's values to four units of the format at the largest one. XLA fuses
        a product and a sum that JAX writes apart, so the words can differ."""
        import jax.numpy as jnp
        import numpy as np
        import torchlean

        for name, (function, *inputs) in self.functions().items():
            with self.subTest(name=name):
                report = torchlean.verify(function, *inputs, checks=EXECUTE, checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])
                want = function(*inputs)
                word = np.dtype(f"uint{8 * want.dtype.itemsize}")
                got = jnp.asarray(np.asarray(report["outputs"][0]["bits"], word)).view(want.dtype)
                got = np.asarray(got.reshape(want.shape), np.float64)
                unit = float(jnp.finfo(want.dtype).eps) if want.dtype.kind != "i" else 0
                want = np.asarray(want, np.float64)
                np.testing.assert_allclose(got, want, rtol=0,
                                           atol=4 * unit * max(1.0, np.max(np.abs(want))))

    def test_refused(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax import lax
        from torchlean import jaxpr

        x = jnp.array([3.0, 1, 2])
        for function in (lambda v: lax.exp(v, accuracy=lax.Tolerance(atol=1e-3, rtol=0, ulps=0)),
                         lambda v: lax.sort((v, jnp.arange(3)), is_stable=False)[1]):
            with self.assertRaises(jaxpr.Unsupported):
                jaxpr.lower(jax.make_jaxpr(function)(x), checker=str(CHECKER))


@live(JAX, KIT)
class StableHLOEmit(unittest.TestCase):
    """The round trip of TorchLean's StableHLO emitter (`scripts/checks/stablehlo/roundtrip.py`):
    every recorded module of `scripts/checks/stablehlo/` and every JAX capture document of
    `TorchLeanTest/IR` that `torchlean_check --stablehlo` writes is read back as the same graph,
    and XLA's CPU run of it at the recorded arguments gives TorchLean's outputs bit for bit, but
    for the cases the emitter refuses by name (`roundtrip.REFUSED`)."""

    def test_round_trip(self) -> None:
        import roundtrip
        with tempfile.TemporaryDirectory() as directory:
            for name, document, arguments in roundtrip.cases(SCHEMA):
                with self.subTest(name=name):
                    ok, line = roundtrip.check(name, document, arguments, SCHEMA, Path(directory))
                    self.assertTrue(ok, line)


def entries(document: dict) -> dict:
    """`document` with the words of each argument and reference output of a width of 1, 2, 4 or 8
    bytes as a `torchlean.Words`, which a document of version 2 writes as an entry."""
    from torchlean._artifact import Words

    def width(dtype) -> int | None:
        if dtype == "bool":
            return 1
        bits = {"float16": 16, "bfloat16": 16, "float32": 32, "float64": 64}.get(dtype) \
            if isinstance(dtype, str) else dtype.get("width") if dtype.get("kind") == "integer" \
            else 1 + dtype["exponent_bits"] + dtype["fraction_bits"]
        return None if bits is None or (bits + 7) // 8 not in (1, 2, 4, 8) else (bits + 7) // 8

    def tensor(value: dict) -> dict:
        w = width(value["dtype"])
        if w is None:
            return value
        code = {1: "B", 2: "H", 4: "I", 8: "Q"}[w]
        return dict(value, bits=Words(struct.pack(f"<{len(value['bits'])}{code}", *value["bits"]),
                                      w))

    return dict(document, **{key: [tensor(value) for value in document[key]]
                             for key in ("arguments", "reference_outputs") if key in document})


@live(BUILT)
class Tensors(unittest.TestCase):
    """A document of version 2, its arguments and reference outputs entries of its tensors file,
    gets the report of the same document with arrays of words (version 1), through the built
    executable and, where it was built, the extension."""

    def test_entries(self) -> None:
        from torchlean import _artifact

        for name in ("moe", "scales", "top_k", "integer_division"):
            with self.subTest(document=name), tempfile.TemporaryDirectory() as directory:
                plain = json.loads((ROOT / "TorchLeanTest/IR" / f"{name}.json").read_text())
                expected = _checker.Checker(str(CHECKER)).check(
                    json.dumps(plain).encode(), None, request(), Path(directory))
                source, tensors = _artifact.encode(entries(plain), _checker.TENSORS)
                self.assertIn(b'"version": 2', source)
                checkers = [_checker.Checker(str(CHECKER))]
                if NATIVE:
                    checkers.append(_checker.Checker(None))
                for checker in checkers:
                    self.assertTrue(checker.reads_tensors())
                    report = checker.check(source, tensors, request(), Path(directory))
                    self.assertEqual(report, expected)


@live(TORCH, BUILT)
class Documents(unittest.TestCase):
    """Capture documents of both versions: with every tensor an array of words (version 1), and
    with the tensors in a safetensors file beside the JSON (version 2, which the built checker
    reads and `torchlean.verify` sends it)."""

    def test_two_files(self) -> None:
        """`write_document` writes a capture as the document of version 2 and its tensors file
        beside it, whose entries are the tensors, each once, and `read_document` reads it back to
        a document that checks as the capture does, as does its form with arrays of words; a
        `.json` export is one file with arrays of words."""
        import torch
        import torchlean
        from torchlean import _artifact

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(),
                                    torch.nn.Linear(4, 2)).eval()
        x = torch.randn(2, 3)
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "export.json"
            report = torchlean.verify(model, x, checks=EXECUTE, checker=str(CHECKER),
                                      export=export)
            self.assertTrue(report["ok"], report["checks"])
            self.assertNotIn("tensors", json.loads(export.read_text(encoding="utf-8")))
            captured = torchlean._capture(model, (x,), "pytorch", EXECUTE, checker=str(CHECKER))
            path = Path(directory) / "model.json"
            self.assertEqual(torchlean.write_document(captured, path),
                             [path, path.with_suffix(".safetensors")])
            text = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((text["version"], text["tensors"]), (2, "model.safetensors"))
            document = torchlean.read_document(path)
            self.assertNotIn("tensors", document)
            weights = [words for words in document["artifact"]["constants"] if words is not None]
            self.assertEqual(sorted(len(words) for words in weights), [2, 4, 8, 12])
            self.assertTrue(all(isinstance(words, torchlean.Words) for words in weights))
            for form in (document, json.loads(_artifact.dumps(document)),
                         torchlean.read_document(export)):
                again = torchlean.verify(form, checks=EXECUTE, checker=str(CHECKER))
                self.assertEqual(again["outputs"], report["outputs"])
            with self.assertRaises(FileExistsError):
                torchlean.write_document(captured, path)
            with self.assertRaises(ValueError):
                torchlean.verify(text, checker=str(CHECKER))

    def test_old_documents(self) -> None:
        """The documents of version 1 of `TorchLeanTest/IR` still check."""
        import torchlean

        for path in sorted((ROOT / "TorchLeanTest/IR").glob("*.json"))[:4]:
            with self.subTest(path=path.name):
                document = json.loads(path.read_text(encoding="utf-8"))
                report = torchlean.verify(document, checker=str(CHECKER))
                self.assertTrue(report["ok"], report["checks"])


class NamesSidecar(unittest.TestCase):
    """`_artifact.lower` writes the names of the nodes as the artifact's `"names"` columns, one
    entry per step, and no `"names"` when no node has one."""

    def test_columns(self) -> None:
        from torchlean import _artifact

        self.assertIsNone(_artifact.names())
        self.assertEqual(_artifact.names([["a", "b"], []], ["f"], ["x"], "backward", "params"),
                         {"paths": [["a", "b"]], "calls": ["f"], "let": ["x"],
                          "phase": "backward", "role": "params"})
        with self.assertRaises(ValueError):
            _artifact.names(role="weights")
        self.assertIsNone(_artifact.names_sidecar([None, None]))
        self.assertEqual(_artifact.names_sidecar([None, {"paths": [["m"]], "role": "buffers"}]),
                         {"version": 1, "paths": [[], [["m"]]], "calls": [[], []],
                          "let": [[], []], "phase": [None, None], "role": [None, "buffers"]})

    def test_lower(self) -> None:
        """Every step a node's block writes gets the node's names; without names the artifact has
        exactly the members it had before."""
        from torchlean import _artifact

        table = _table.op_table(CHECKER) if CHECKER.is_file() else None
        if table is None:
            self.skipTest("needs the built verify executable")
        nodes = [dict(id=0, kind="input", parents=[], shape=[2], dtype="float64")]
        plain, _, _ = _artifact.lower(copy.deepcopy(nodes), [0], [0], table)
        self.assertEqual(sorted(plain), ["constants", "format", "nodes", "outputs", "scalars"])
        nodes[0]["names"] = _artifact.names([["model", "x"]])
        named, _, _ = _artifact.lower(nodes, [0], [0], table)
        self.assertEqual(named["names"]["paths"], [[["model", "x"]]])
        self.assertEqual({k: v for k, v in named.items() if k != "names"}, plain)


def _computed(table: dict, compute) -> object:
    """`compute(table)` at each call, `_table.derived` without its cache."""
    return compute(table)


@live(BUILT)
class DerivedLowering(unittest.TestCase):
    """`_artifact.lower` keeps what it reads off the op table alone with the cached table
    (`_artifact._Booking`) and writes the same bytes as without it."""

    def test_graph(self) -> None:
        """A graph of 1,000 nodes of the table's pointwise operators at binary32, Booleans and
        int32, through the cached table twice, through a copy of it and without the cache, and
        each step's scalar as `_booked` gives it."""
        from torchlean import _artifact

        int32 = {"kind": "integer", "signed": True, "width": 32}
        dtypes = {"float32": "float32", "bool": "bool", "int32": int32}
        nodes = [dict(id=0, kind="input", parents=[], shape=[4], dtype="float32"),
                 dict(id=1, kind="input", parents=[], shape=[4], dtype=int32)]
        # Each node reads the last values of its operand types; the first is a `gt`, so a
        # Boolean value exists before a node reads one.
        last = {"float32": 0, "int32": 1}
        kinds = [("gelu", "float32", ["float32"], {"approximate": "none"}),
                 ("add", "float32", ["float32", "float32"], {}),
                 ("gt", "bool", ["float32", "float32"], {}),
                 ("where", "float32", ["bool", "float32", "float32"], {}),
                 ("div", "float32", ["float32", "float32"], {}),
                 ("bitwise_and", "int32", ["int32", "int32"], {}),
                 ("gelu", "float32", ["float32"], {"approximate": "tanh"}),
                 ("logical_not", "bool", ["bool"], {}),
                 # At binary32 operands, a logical operator's steps carry no scalar.
                 ("logical_xor", "bool", ["float32", "float32"], {})]
        while len(nodes) < 1000:
            kind, result, operands, extra = kinds[len(nodes) % len(kinds)]
            nodes.append(dict(id=len(nodes), kind=kind, parents=[last[o] for o in operands],
                              shape=[4], dtype=dtypes[result], **extra))
            last[result] = len(nodes) - 1
        outputs = [last["float32"], last["bool"], last["int32"]]

        def written(table: dict) -> bytes:
            artifact, refs, origin = _artifact.lower(copy.deepcopy(nodes), [0, 1], outputs, table)
            return _artifact.encode({"artifact": artifact, "refs": refs, "origin": origin},
                                    None)[0]

        with mock.patch.dict(os.environ):
            os.environ.pop("TORCHLEAN_OP_TABLE", None)
            table = _table.op_table(str(CHECKER))
        kept = written(table)
        booking = _table.derived(table, _artifact._Booking)
        self.assertEqual(written(table), kept)
        self.assertIs(_table.derived(table, _artifact._Booking), booking)
        self.assertEqual(written(copy.deepcopy(table)), kept)
        with mock.patch.object(_table, "derived", _computed):
            self.assertEqual(written(table), kept)
        # The scalar of each step of a node is what `_booked` gives the step's own record at its
        # form's type, as when it was found step by step.
        artifact, _, origin = _artifact.lower(copy.deepcopy(nodes), [0, 1], outputs, table)
        scalarless, blocks = _artifact._scalarless(table), {}
        for k, i in enumerate(origin):
            blocks.setdefault(i, []).append(k)
        for i, node in enumerate(nodes[2:], 2):
            if node["kind"] in _artifact._PROJECTED:
                continue
            operand = nodes[node["parents"][0]]["dtype"]
            form = _artifact._entry(table["pointwise"][node["kind"]], node)["forms"][
                _artifact._name(operand)][_artifact._name(node["dtype"])]
            steps = blocks[i][-len(form["steps"]):]
            self.assertEqual([artifact["scalars"][k] for k in steps],
                             [_artifact._booked(artifact["nodes"][k]["op"]["record"], form["at"],
                                                table, scalarless) for k in steps])
        self.assertIn(None, artifact["scalars"])
        self.assertIn(table["dtypes"]["float32"], artifact["scalars"])


@live(TORCH, BUILT)
class DerivedCaptures(unittest.TestCase):
    """The captures of four PyTorch models are the same bytes with and without the values kept
    with the cached table: an MLP, two transformer-style blocks (layer norm, GELU, `where`,
    division), integer and Boolean operators, and a convolution with a batch norm, hardswish and
    a max pool."""

    def test_models(self) -> None:
        import torch
        import torchlean
        from torchlean import _artifact

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm, self.up = torch.nn.LayerNorm(16), torch.nn.Linear(16, 64)
                self.down = torch.nn.Linear(64, 16)

            def forward(self, x):
                h = self.down(torch.nn.functional.gelu(self.up(self.norm(x))))
                return torch.where(h > 0, h / 3, h * 0.5) + x

        class Integers(torch.nn.Module):
            def forward(self, x, n):
                m = torch.bitwise_and(n, 6) | 1
                return torch.clamp(x.round() / 2, -1, 1), torch.logical_not(m > 2), m * 3

        torch.manual_seed(0)
        models = [
            ("mlp", torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(),
                                        torch.nn.Linear(8, 3), torch.nn.Softmax(-1)),
             (torch.randn(2, 4),)),
            ("blocks", torch.nn.Sequential(Block(), Block()), (torch.randn(2, 16),)),
            ("integers", Integers(),
             (torch.randn(3, 5), torch.randint(-4, 9, (3, 5), dtype=torch.int32))),
            ("convolution", torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1),
                                                torch.nn.BatchNorm2d(4), torch.nn.Hardswish(),
                                                torch.nn.MaxPool2d(2)),
             (torch.randn(1, 3, 8, 8),))]
        for label, model, inputs in models:
            with self.subTest(label):
                def written() -> bytes:
                    document = torchlean._capture(model.eval(), inputs, "pytorch", ("types",),
                                                  checker=str(CHECKER))
                    return _artifact.encode(document, None)[0]

                kept = written()
                self.assertEqual(written(), kept)
                with mock.patch.object(_table, "derived", _computed):
                    self.assertEqual(written(), kept)


@live(TORCH, BUILT)
class RebuiltChecker(unittest.TestCase):
    """Each capture is one operation of the op table (`_table.operation`): it looks at its checker
    once, so a checker rebuilt between two captures is read by the second one, and one rebuilt
    during a capture is read by the next."""

    def test_captures(self) -> None:
        import torch
        import torchlean
        from torchlean import _flow

        with mock.patch.dict(os.environ):
            os.environ.pop("TORCHLEAN_OP_TABLE", None)
            built = _table.op_table(str(CHECKER))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        checker, formats = root / "verify", []

        def rebuild() -> None:
            # A new build of a stand-in checker whose op table is the built one's with the build
            # in its format, which every artifact copies.
            build = f"torchlean.ir.build{len(formats)}"
            table = root / f"{build}.json"
            table.write_text(json.dumps(dict(built, format=build)), encoding="utf-8")
            fresh = root / "verify.new"
            fresh.write_text(f"#!{sys.executable}\nimport shutil, sys\n"
                             f"shutil.copy({str(table)!r}, sys.argv[3])\n", encoding="utf-8")
            fresh.chmod(0o755)
            os.replace(fresh, checker)
            formats.append(build)

        # The GELU's mode is read off the table before the lowering writes the artifact.
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.GELU())
        x = torch.randn(2, 4)

        def captured() -> str:
            document = torchlean._capture(model, (x,), "pytorch", ("types",),
                                          checker=str(checker))
            return document["artifact"]["format"]

        rebuild()
        self.assertEqual(captured(), formats[0])
        rebuild()
        self.assertEqual(captured(), formats[1])
        flat = _flow.flat

        def rebuilding(*arguments, **keywords):
            rebuild()
            return flat(*arguments, **keywords)

        with mock.patch.object(_flow, "flat", rebuilding), \
                mock.patch.object(_table, "_key", wraps=_table._key) as looked:
            self.assertEqual(captured(), formats[1])
        self.assertEqual((looked.call_count, len(formats)), (1, 3))
        self.assertEqual(captured(), formats[2])


def _named_steps(document: dict) -> list:
    """Each step's kind with its paths, calls, phase and role, from a document's `"names"`."""
    artifact = document["artifact"]
    names = artifact.get("names")
    return [(next(iter(step)), names["paths"][i], names["calls"][i], names["phase"][i],
             names["role"][i]) for i, step in enumerate(artifact["nodes"])]


@live(TORCH, BUILT)
class PyTorchNames(unittest.TestCase):
    """A torch.export capture names its steps by `nn_module_stack` and its parameters by their
    paths and roles, a shared module by each of its paths, and the checker reads the document."""

    def test_module_paths(self) -> None:
        import torch
        import torchlean
        from torchlean import export

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up = torch.nn.Linear(4, 4)
                self.register_buffer("scale", torch.full((4,), 2.0))

            def forward(self, x):
                return torch.relu(self.up(x)) * self.scale

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block(), Block()])
                self.last = self.layers[1]

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        with tempfile.TemporaryDirectory() as directory:
            os.environ["TORCHLEAN_VERIFY"] = str(CHECKER)
            try:
                document = export.export_torchlean_graph_json(
                    Model().eval(), torch.randn(2, 4), str(Path(directory) / "m.json"),
                    require_torch_export=True)
            finally:
                os.environ.pop("TORCHLEAN_VERIFY", None)
        steps = _named_steps(document)
        ops = [step for step in steps if step[0] == "op"]
        self.assertIn(("op", [["layers", "0", "up"]], [], None, None), ops)
        self.assertIn(("op", [["layers", "1", "up"], ["last", "up"]], [], None, None), ops)
        self.assertIn(("op", [["layers", "0"]], [], None, None), ops)
        roles = {tuple(map(tuple, step[1])): step[4] for step in steps if step[4] is not None}
        self.assertEqual(roles[(("layers", "0", "up", "weight"),)], "params")
        self.assertEqual(roles[(("layers", "0", "scale"),)], "buffers")
        report = torchlean.verify(document, checks=["types"], checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])


@live(JAX, BUILT)
class JaxNames(unittest.TestCase):
    """A JAX capture names its steps by its name stack, its `jax.jit` calls and its phases, its
    pytree arguments by their key paths, and a StableHLO import by its locations."""

    @staticmethod
    def model():
        import jax
        import jax.numpy as jnp

        @jax.jit
        def inner(x):
            with jax.named_scope("mlp"):
                return jnp.exp(x * 2.0)

        def model(x):
            with jax.named_scope("model"):
                with jax.named_scope("block"):
                    y = inner(x)
                return jnp.sum(y)

        return model

    def test_name_stack(self) -> None:
        import jax
        import jax.numpy as jnp
        import torchlean
        from torchlean import jaxpr

        x = jnp.ones(3, jnp.float32)
        steps = _named_steps(jaxpr.export(self.model(), x, checker=str(CHECKER)))
        self.assertIn(("op", [["model", "block", "mlp"]], ["inner"], None, None), steps)
        self.assertIn(("op", [["model"]], [], None, None), steps)
        document = jaxpr.export(jax.grad(self.model()), x, checker=str(CHECKER))
        phases = {step[3] for step in _named_steps(document) if step[0] == "op"}
        self.assertEqual(phases, {"forward", "backward"})
        report = torchlean.verify(document, checks=["types"], checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])

    def test_pytree_paths(self) -> None:
        import jax.numpy as jnp
        import torchlean

        params = {"params": {"dense": {"w": jnp.ones((3, 3), jnp.float32)}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            report = torchlean.verify(lambda p, x: p["params"]["dense"]["w"] @ x, params,
                                      jnp.ones(3, jnp.float32), checks=["types"],
                                      checker=str(CHECKER), export=str(path))
            document = json.loads(path.read_text())
        self.assertTrue(report["ok"], report["checks"])
        inputs = [step[1] for step in _named_steps(document) if step[0] == "input"]
        self.assertEqual(inputs, [[["0", "params", "dense", "w"]], [["1"]]])

    def test_stablehlo_locations(self) -> None:
        import jax
        import jax.numpy as jnp
        import torchlean
        from torchlean import stablehlo

        text = jax.jit(self.model()).lower(jnp.ones(3, jnp.float32)).as_text(debug_info=True)
        document = stablehlo.lower(text, checker=str(CHECKER))
        ops = [step for step in _named_steps(document) if step[0] == "op"]
        self.assertTrue(any(step[1] == [["model", "reduce_sum"]] and "main" in step[2]
                            for step in ops), ops)
        self.assertTrue(any(step[1] and step[1][0][-1] == "exp" for step in ops), ops)
        report = torchlean.verify(document, checks=["types"], checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])


@live(JAX, ONNX, BUILT)
class OnnxNames(unittest.TestCase):
    """An ONNX import names each step by the name of the node whose rule wrote it, split at `/`
    and `.`, and each parameter by its initializer's name, with its role."""

    def test_node_names(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import torchlean
        from torchlean import onnx as onnx_import

        weight = numpy_helper.from_array(np.ones((4, 3), np.float32), "mlp.up.weight")
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "mlp.up.weight"], ["h"], name="/mlp/up/MatMul"),
             helper.make_node("Relu", ["h"], ["y"], name="/mlp/Relu")],
            "named", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.checker.check_model(model)
        document = onnx_import.lower(model, checker=str(CHECKER))
        steps = _named_steps(document)
        self.assertIn(("input", [["mlp", "up", "weight"]], [], None, "params"), steps)
        self.assertIn(("op", [["mlp", "up", "MatMul"]], [], None, None), steps)
        self.assertIn(("op", [["mlp", "Relu"]], [], None, None), steps)
        report = torchlean.verify(document, checks=["types"], checker=str(CHECKER))
        self.assertTrue(report["ok"], report["checks"])


@contextlib.contextmanager
def without_specs():
    """The package `torchlean_spec` of SpecLib's `Repos/TorchLean` as not installed. Only its own
    entry of `sys.modules` is put back after, since torch refuses to be imported twice."""
    missing = object()
    before = sys.modules.get("torchlean_spec", missing)
    sys.modules["torchlean_spec"] = None
    try:
        yield
    finally:
        if before is missing:
            del sys.modules["torchlean_spec"]
        else:
            sys.modules["torchlean_spec"] = before


class NoSpecPackage(unittest.TestCase):
    """Without the package `torchlean_spec`, what reads specs names it."""

    def test_errors(self) -> None:
        """A spec by name and `spec_of` raise `SpecError` with the package and its repository, and
        the JSON of `IR.Choices`, as an object or a file, still stands for a spec."""
        import torchlean
        from torchlean import _spec

        with without_specs():
            for call in (lambda: _spec.resolve("Project.Forward", {}),
                         lambda: torchlean.check({}, "Project.Forward"),
                         lambda: torchlean.spec_of({})):
                with self.assertRaisesRegex(torchlean.SpecError,
                                            "needs the Python package torchlean_spec of SpecLib's "
                                            "Repos/TorchLean, which is not installed"):
                    call()
            self.assertEqual(_spec.resolve(CHOICES, {}), _spec.Resolved(CHOICES))
            with tempfile.TemporaryDirectory() as directory:
                file = Path(directory) / "choices.json"
                file.write_text(json.dumps(CHOICES), encoding="utf-8")
                self.assertEqual(_spec.resolve(file, {}), _spec.Resolved(CHOICES))
        with self.assertRaisesRegex(torchlean.SpecError, "is not the JSON of IR.Choices"):
            _spec.resolve({"version": 1}, {})


@live(TORCH, BUILT)
class RunUnderChoices(unittest.TestCase):
    """`torchlean.run` and `check` under resolved choices, on a model PyTorch computes exactly."""

    def test_hashes_match_lean(self) -> None:
        """The hashes of a step's outputs and of the resolved choices are the ones Lean computes,
        at the values that `TorchLeanTest/Run.lean` pins."""
        from torchlean import _run, _table

        table = _table.op_table(str(CHECKER))
        quad = {"kind": "binary", "exponent_bits": 15, "fraction_bits": 112, "bias": 16383,
                "encoding": "ieee"}
        self.assertEqual("01fd65e64733ae2d", _run.outputs_hash(
            [{"dtype": "float32", "shape": [2], "bits": [0x3F800000, 0x40000000]},
             {"dtype": quad, "shape": [], "bits": [0x3FFF << 112]}], table))
        self.assertEqual("73c8d7329bfc796b", _run._text_hash(CHOICES))

    def test_round_trip(self) -> None:
        """The run returns the model's outputs and puts PyTorch's switches back; its capture has
        the settings set and read back and one hash per step; it checks as certified, with no
        premises, and a changed output word fails."""
        import torch
        import torchlean
        from torchlean import _run, _table

        class Exact(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x) * 0.5 + x.flip(-1)

        x = torch.tensor([[1.5, -2.0, 3.25, 0.1], [0.0, -0.0, 7.0, -1.0]])
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("medium")
        self.addCleanup(torch.set_float32_matmul_precision, precision)
        out, run = torchlean.run(Exact(), x, spec=CHOICES, checker=str(CHECKER))
        self.assertTrue(torch.equal(out, Exact()(x)))
        self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        settings = run.document["settings"]
        self.assertIn(["torch.get_float32_matmul_precision()", "highest"], settings["requested"])
        self.assertIn(["torch.get_float32_matmul_precision()", "highest"], settings["read_back"])
        (step, _), = run.document["artifact"]["outputs"]
        self.assertIn([step, _run.outputs_hash(
            run.document["reference_outputs"], _table.op_table(str(CHECKER)))],
                      run.document["node_hashes"]["steps"])
        report = torchlean.check(run, checker=str(CHECKER))
        self.assertEqual([f["status"] for f in report["checks"]], ["certified"], report)
        self.assertIn("the hashes of", report["capture"])
        self.assertIsNone(report["premises"])
        tampered = copy.deepcopy(run.document)
        # A document's words are immutable `Words`: change one through the list of them.
        output = tampered["reference_outputs"][0]
        output["bits"] = [output["bits"][0] ^ 1, *output["bits"][1:]]
        self.assertFalse(torchlean.check(tampered, run.choices, checker=str(CHECKER))["ok"])


@live(TORCH, TRANSFORMERS, BUILT)
class HuggingFace(unittest.TestCase):
    """`torchlean.from_hf` on the tiny configuration, without the package `torchlean_spec`."""

    def test_export(self) -> None:
        """The graph names its steps by Hugging Face's module paths and takes the parameters as
        inputs after `input_ids`, each with its path and the role `params`, or with `weights=True`
        the checkpoint's tensors as constants; both pass the checker. There is no base spec. A
        configuration with its own code is refused without `trust_remote_code`, and an export is
        never replaced."""
        import torch
        import torchlean
        from torchlean import hf
        from transformers import AutoConfig, AutoModelForCausalLM

        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(HF_TINY))
        with tempfile.TemporaryDirectory() as directory, without_specs():
            out = Path(directory) / "exports"
            export = torchlean.from_hf(HF_TINY, out, attn_implementation="eager",
                                       checker=str(CHECKER))
            self.assertEqual([path.name for path in out.iterdir()], ["graph.json"])
            with self.assertRaises(FileExistsError):
                torchlean.from_hf(HF_TINY, out)
            model.save_pretrained(Path(directory) / "model")
            weighted = torchlean.from_hf(Path(directory) / "model", weights=True,
                                         attn_implementation="eager",
                                         checker=str(CHECKER)).document
            own = Path(directory) / "own"
            own.mkdir()
            config = {"model_type": "tiny-own", "auto_map": {"AutoConfig": "own.OwnConfig"}}
            (own / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(hf.Refusal, "^configuration: .*trust_remote_code"):
                torchlean.from_hf(own)
        self.assertEqual((export.spec, export.name), (None, None))
        steps = _named_steps(export.document)
        self.assertIn(("input", [["model", "layers", "0", "self_attn", "q_proj", "weight"]], [],
                       None, "params"), steps)
        self.assertIn(("op", [["model", "layers", "0", "self_attn", "q_proj"]], [], None, None),
                      steps)
        self.assertEqual([step for step in _named_steps(weighted) if step[0] == "input"],
                         [("input", [], [], None, None)])
        self.assertIn(("const", [["model", "embed_tokens", "weight"]], [], None, "params"),
                      _named_steps(weighted))
        for document in (export.document, weighted):
            report = torchlean.verify(document, checks=["types"], checker=str(CHECKER))
            self.assertTrue(report["ok"], report["checks"])


if __name__ == "__main__":
    os.environ.pop("TORCHLEAN_VERIFY", None)
    unittest.main()
