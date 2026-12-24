"""Runs under choices: ``torchlean.run``, ``torchlean.check`` and ``torchlean.spec_of``.

``run(model, *examples, spec=...)`` captures the model's graph as ``verify`` does, resolves the spec
on the captured program (``_spec.resolve``: resolved choices as they are, a Lean spec by name
through ``torchlean_spec``), sets the framework's switches that those choices fix, runs the captured
program, puts the switches back, and returns the run's outputs with a ``Run``: the capture document
of the run and the choices it is checked under.

The switches: products and convolutions in IEEE binary32, with no TF32 and no reduced-precision
reductions, since resolved choices never admit those; and PyTorch's math kernel of
``scaled_dot_product_attention`` alone unless a schedule site admits an online softmax. Each is
recorded under PyTorch's name, as the run requested it and as it read back, beside the settings
the run only reads (determinism, cuDNN benchmarking, autocast). A JAX run sets
``jax_default_matmul_precision`` to ``highest`` and records ``XLA_FLAGS``.

The capture holds the run's arguments and outputs, the settings, and one hash per step whose
outputs the run computed (``node_hashes``: 64-bit FNV-1a over each output's rank, extents and
words). A PyTorch run runs the exported
program node by node, so it knows the value of every node of the graph, which is a step's output
through the capture's ``declared_types``; ``full=True`` keeps those outputs too
(``node_outputs``). A framework records no summation order, so the capture has no witness, and
``check`` recomputes every step from the arguments at the choices the spec resolved to.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sysconfig
import tempfile
from typing import Any

from . import _artifact, _paths, _spec, _table
from ._checker import Checker

#: The 64-bit FNV-1a offset basis and prime.
_BASIS, _PRIME, _MASK = 14695981039346656037, 1099511628211, (1 << 64) - 1


def _fnv(data: bytes) -> int:
    # 64-bit FNV-1a over `data`.
    h = _BASIS
    for byte in data:
        h = ((h ^ byte) * _PRIME) & _MASK
    return h


def outputs_hash(outputs: Sequence[Mapping[str, Any]], table: dict) -> str:
    """The hash of a step's outputs, each the JSON of a tensor (dtype, shape, words), as sixteen
    hexadecimal digits, as Lean's ``TorchLean.IR.outputsHash`` computes it: FNV-1a over each
    output's rank and extents, each as eight little-endian bytes, and its words, each as eight
    little-endian bytes for each 64 bits of its element type's width, rounded up. ``table`` is
    the op table (``_table.op_table``)."""
    data = bytearray()
    for value in outputs:
        size = 8 * (((_artifact._bit_width(value["dtype"], table) or 1) + 63) // 64)
        for extent in (len(value["shape"]), *value["shape"]):
            data += extent.to_bytes(8, "little")
        for word in value["bits"]:
            data += int(word).to_bytes(size, "little")
    return f"{_fnv(bytes(data)):016x}"


def _text_hash(value: Any) -> str:
    # FNV-1a over the compact JSON text with sorted keys, every tensor an array of words.
    text = _artifact.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=True)
    return f"{_fnv(text.encode()):016x}"


@dataclass
class Run:
    """A run under a spec: its capture document, the choices of the spec on its program, the
    spec's name, whether the capture also keeps the outputs of every step the run computed
    (``full``), and the spec's guards (``premises``, None where the run was given choices)."""

    document: dict[str, Any]
    choices: dict[str, Any]
    spec: str | None
    full: bool = False
    premises: list[str] | None = None

    def save(self, path: str | Path) -> Path:
        """Write the capture document to ``path``, which must not exist, and return it: one JSON
        file, every tensor an array of words."""
        path = Path(path)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(_artifact.dumps(self.document) + "\n")
        return path


@dataclass
class _Switch:
    # A framework setting a run records under the framework's name: how to read it, and how to
    # set it with the value a run requests, or no setter for a setting the run only reads.
    name: str
    read: Any
    write: Any = None
    value: Any = None


def _online(choices: Mapping[str, Any]) -> bool:
    # Whether a schedule site of the choices admits an online softmax.
    entries = [entry for entry in choices.get("entries", []) if entry] + [choices.get("default")]
    return any(isinstance(schedule, dict) and "online" in schedule
               for entry in entries if entry
               for _, schedules in entry.get("schedules", []) for schedule in schedules)


def _torch_switches(choices: Mapping[str, Any]) -> list[_Switch]:
    import torch

    cuda = torch.backends.cuda
    matmul, cudnn = cuda.matmul, torch.backends.cudnn

    def attribute(owner, name, label):
        return _Switch(label, lambda: getattr(owner, name),
                       lambda value: setattr(owner, name, value), False)

    online = _online(choices)
    sdp = [(f"torch.backends.cuda.{kind}_sdp_enabled()", getattr(cuda, f"{kind}_sdp_enabled"),
            getattr(cuda, f"enable_{kind}_sdp"), kind == "math" or online)
           for kind in ("flash", "mem_efficient", "math", "cudnn")]
    return [
        _Switch("torch.get_float32_matmul_precision()", torch.get_float32_matmul_precision,
                torch.set_float32_matmul_precision, "highest"),
        attribute(matmul, "allow_tf32", "torch.backends.cuda.matmul.allow_tf32"),
        attribute(cudnn, "allow_tf32", "torch.backends.cudnn.allow_tf32"),
        attribute(matmul, "allow_fp16_reduced_precision_reduction",
                  "torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction"),
        attribute(matmul, "allow_bf16_reduced_precision_reduction",
                  "torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction"),
        *(_Switch(name, read, write, value) for name, read, write, value in sdp),
        _Switch("torch.are_deterministic_algorithms_enabled()",
                torch.are_deterministic_algorithms_enabled),
        _Switch("torch.backends.cudnn.deterministic", lambda: cudnn.deterministic),
        _Switch("torch.backends.cudnn.benchmark", lambda: cudnn.benchmark),
        _Switch("torch.is_autocast_enabled()", torch.is_autocast_enabled),
    ]


def _jax_switches(choices: Mapping[str, Any]) -> list[_Switch]:
    import jax

    return [
        _Switch("jax.config.jax_default_matmul_precision",
                lambda: jax.config.jax_default_matmul_precision,
                lambda value: jax.config.update("jax_default_matmul_precision", value),
                "highest"),
        _Switch("jax.config.jax_enable_x64", lambda: bool(jax.config.jax_enable_x64)),
        _Switch("XLA_FLAGS", lambda: os.environ.get("XLA_FLAGS", "")),
    ]


@contextmanager
def _switched(switches: Sequence[_Switch]):
    # Set each switch with a setter to its value and read every switch back, and put the switches
    # back as they were afterwards, also when the run fails. Yields the settings.
    previous = []
    try:
        for switch in switches:
            if switch.write is not None:
                previous.append((switch, switch.read()))
                switch.write(switch.value)
        yield {"version": 1,
               "requested": [[s.name, s.value] for s in switches if s.write is not None],
               "read_back": [[s.name, s.read()] for s in switches]}
    finally:
        for switch, value in reversed(previous):
            switch.write(value)


def _outputs(tag: str | None, checker) -> int | None:
    # The number of outputs of the operator `tag`, from the op table's columns, None where it
    # varies (a name with `{i}`) or the tag is not registered.
    from . import _table

    try:
        names = _table.columns(tag, _table.op_table(checker))["outputs"]
    except KeyError:
        return None
    return None if any("{i}" in name for name in names) else len(names)


class Recorder:
    """What a capture of ``torchlean.run`` does instead of the reference call of ``verify``: it
    resolves the spec on the lowered document, then runs under the switches."""

    def __init__(self, spec, *, source=None, imports=None, project=None, full=False,
                 checker=None):
        self.spec, self.source, self.imports, self.project = spec, source, imports, project
        self.full, self.checker = full, checker
        self.choices: dict | None = None
        self.premises: list[str] | None = None
        self.settings: dict | None = None
        self.values: dict[str, Any] = {}
        self.outputs: Any = None
        self.frontend, self.device, self.wanted = None, "cpu", set()

    @contextmanager
    def under(self, document: Mapping[str, Any], frontend: str):
        """Resolve the spec on ``document``'s program, then run the body under its switches."""
        resolved = _spec.resolve(self.spec, document, source=self.source, imports=self.imports,
                                 project=self.project)
        self.choices, self.premises = resolved.choices, resolved.premises
        self.frontend = frontend
        self.wanted = {declared.get("origin") for declared in document.get("declared_types", [])}
        switches = (_jax_switches if frontend == "jax" else _torch_switches)(self.choices)
        with _switched(switches) as settings:
            self.settings = settings
            yield

    def run_pytorch(self, runnable, leaves: Sequence[Any]):
        """Run the copy ``runnable`` of the exported program (``ExportedProgram.module()``) on the
        flat inputs ``leaves``, keeping the tensor value of every node the capture places at a step
        (``declared_types``), by node name, and return its outputs."""
        import torch

        values, wanted = self.values, self.wanted
        devices = [leaf.device.type for leaf in leaves if isinstance(leaf, torch.Tensor)]
        self.device = devices[0] if devices else "cpu"

        class Recording(torch.fx.Interpreter):
            def run_node(self, node):
                value = super().run_node(node)
                if node.name in wanted and isinstance(value, torch.Tensor):
                    values[node.name] = value.detach()
                return value

        self.outputs = Recording(runnable).run(*leaves)
        return self.outputs

    def record(self, document: dict[str, Any]) -> None:
        """Add the settings, the hashes, the outputs of every step the run knows (with ``full``)
        and the fingerprint of the run to its capture document. A step's outputs are known when
        the run computed each of them: the value of the graph node that the capture's
        ``declared_types`` place there."""
        from ._fx import _tensor_value

        steps: dict[int, dict[int, Any]] = {}
        for declared in document.get("declared_types", []):
            value = self.values.get(declared.get("origin"))
            if value is not None and "block" not in declared:
                step, output = declared["ref"]
                steps.setdefault(step, {})[output] = value
        nodes = document["artifact"].get("nodes", [])
        hashes, held = [], []
        for step in sorted(steps):
            node = nodes[step] if step < len(nodes) else {}
            if "op" in node:
                count = _outputs(node["op"].get("record", {}).get("tag"), self.checker)
            else:
                count = 1 if {"input", "const", "cast"} & set(node) else None
            if count is None or sorted(steps[step]) != list(range(count)):
                continue
            written = [_tensor_value(steps[step][k]) for k in range(count)]
            hashes.append([step, outputs_hash(written, _table.op_table(self.checker))])
            held.append([step, written])
        document["settings"] = self.settings
        document["node_hashes"] = {"version": 1, "algorithm": "fnv1a-64", "steps": hashes}
        if self.full:
            document["node_outputs"] = {"version": 1, "steps": held}
        document["fingerprint"] = self.fingerprint(document)

    def fingerprint(self, document: Mapping[str, Any]) -> dict:
        """What the run ran at and with, the ``Fingerprint`` of Lean's
        ``TorchLean.Verify.Run.Capture``: ``choices`` is the hash of the choices the spec resolved
        to on the program, ``program`` that of the artifact with its constants, ``backend`` the
        framework and device, ``lean`` the toolchain of the checkout, and ``torch`` the release of
        PyTorch, if it ran. ``check`` does not read it."""
        toolchain = _paths.checkout() / "lean-toolchain"
        lean = toolchain.read_text().strip().rsplit(":v", 1)[-1] if toolchain.is_file() else None
        release = None
        if self.frontend == "pytorch":
            import torch
            release = torch.__version__
        return {"version": 1, "hash": "fnv1a-64", "choices": _text_hash(self.choices),
                "program": _text_hash(document["artifact"]),
                "backend": f"{self.frontend}-{self.device}",
                "lean": lean, "platform": sysconfig.get_platform(), "torch": release}


@_table.operation()
def run(model: Any, *examples: Any, spec: Any, source: str | Path | None = None,
        imports: Sequence[str] | None = None, project: str | Path | None = None,
        full: bool = False, frontend: str = "auto",
        example_kwargs: Mapping[str, Any] | None = None, checker=None) -> tuple[Any, Run]:
    """Run ``model`` on ``examples`` under the spec ``spec`` and return its outputs and the
    ``Run``.

    The capture is ``verify``'s (a copy of the model and the inputs, ``frontend`` and
    ``example_kwargs`` as there), and the spec is resolved on its program as ``_spec.resolve``
    says: resolved choices, a ``.json`` file of them, or, with the package ``torchlean_spec``, a
    Lean name (in ``source``, the Lean file that declares it, or the modules ``imports``, in the
    Lake project ``project``). A refusal raises ``SpecError`` before anything runs, and a capture
    the importers do not take raises ``NotImplementedError`` naming what they refused.
    ``full=True`` also keeps the outputs of every step the run computed."""
    from . import _capture

    if not isinstance(full, bool):
        raise TypeError("full must be True or False")
    recorder = Recorder(spec, source=source, imports=imports, project=project, full=full,
                        checker=checker)
    document = _capture(model, examples, frontend, ("certify",), kwargs=example_kwargs,
                        checker=checker, recorder=recorder)
    recorder.record(document)
    name = spec if isinstance(spec, str) and not spec.endswith(".json") else None
    return recorder.outputs, Run(document, recorder.choices, name, full, recorder.premises)


def kind(document: Mapping[str, Any]) -> str:
    """What a capture holds, as a check's report names it."""
    held = (document.get("node_outputs") or {}).get("steps", [])
    hashes = (document.get("node_hashes") or {}).get("steps", [])
    what = f"the outputs, the settings and the hashes of {len(hashes)} steps"
    if held:
        what += ", with the outputs of those steps"
    return f"a capture of {what}: the check recomputes every step from the arguments"


@_table.operation()
def check(run: Run | Mapping[str, Any] | str | Path, spec: Any = None, *,
          source: str | Path | None = None, imports: Sequence[str] | None = None,
          project: str | Path | None = None, checker=None, bitwise: bool = False) -> dict:
    """Check a run against a spec through the compiled checker: ``torchlean_check --choices``, or
    the package's extension where it was built and no checker is named (see ``verify``).

    ``run`` is a ``Run``, a capture document or the path of one (``read_document``, with the
    tensors file beside it where it names one). The spec is the run's own unless
    ``spec`` names another (resolved as ``run`` resolves it). The report is the checker's for
    ``certify``, whose meaning is Lean's ``Witness.checkDocument_sound``, with ``capture`` saying
    what the capture held and ``premises`` the guards of the spec (its assumptions on runs), which
    the check does not decide: a certified run is one the spec allows where they hold. It is
    None where choices stood in for the spec, since they hold no guards."""
    if isinstance(run, Run):
        document, choices, premises = run.document, run.choices, run.premises
    else:
        document = dict(run) if isinstance(run, Mapping) else _artifact.read_document(run)
        choices, premises = None, None
    if spec is not None:
        resolved = _spec.resolve(spec, document, source=source, imports=imports, project=project)
        choices, premises = resolved.choices, resolved.premises
    if choices is None:
        raise ValueError("name the spec to check a capture document against")
    runner = Checker(checker)
    source, tensors = runner.encode(document)
    with tempfile.TemporaryDirectory(prefix="torchlean-check-") as temporary:
        report = runner.check(source, tensors, {"checks": ["certify"], "bitwise": bitwise,
                                                "choices": choices}, Path(temporary))
    report["capture"], report["premises"] = kind(document), premises
    return report


def spec_of(run: Run | Mapping[str, Any] | str | Path, *, project: str | Path | None = None,
            name: str = "run") -> str:
    """The spec of what a run did, as Lean's ``#spec_of`` prints it for the capture saved as
    ``name.json``, through the package ``torchlean_spec`` (its ``spec_of``, in the Lake project
    ``project``). A recorded setting is a comment; nothing is read off the outputs."""
    reader = _spec.required("spec_of")
    if isinstance(run, (str, Path)):
        return reader.spec_of(Path(run), project=project)
    document = run.document if isinstance(run, Run) else dict(run)
    with tempfile.TemporaryDirectory(prefix="torchlean-spec-of-") as temporary:
        file = Path(temporary) / f"{name}.json"
        file.write_text(_artifact.dumps(document) + "\n", encoding="utf-8")
        return reader.spec_of(file, project=project)
