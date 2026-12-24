"""Compile framework graphs to TorchLean IR, or check one concrete capture with ``verify``.

``@torchlean.compile`` selects PyTorch or JAX on a normal call, lowers the
framework's captured graph, and checks its structure and types. Framework
execution and automatic differentiation are preserved. ``.torchlean`` provides
the captured IR and the check reports.

``verify(model, example)`` checks the captured graph's declared structure and
types. Add ``checks=("types", "compare")`` to compare CPU reference IR execution
with the frontend on that example, and ``bitwise=True`` to compare NaN words too.
``certify`` checks that the frontend's outputs are outputs the program allows under
the resolved choices of ``choices=``. None of these results is a proof of frontend
equivalence or correctness on every input.

Capture and translation happen automatically. ``export="Model.lean"`` optionally
keeps that same artifact in a self-contained Lean module for further proofs, and
``export="model.json"`` saves the interchange artifact.

A capture document holds every tensor as a ``Words``, the tensor's bytes. ``verify`` sends
the checker the document's JSON with its tensors in a safetensors file beside it, or the same
bytes in memory to the extension. ``write_document(document, "x.json")`` writes the two
files and ``read_document("x.json")`` reads a document of either version back.

``out, run = run(model, x, spec=choices)`` runs the model under resolved choices: the switches they
fix set, the run recorded with its settings and one hash per step (``torchlean._run``), and
``check(run)`` checks it through the compiled checker. With the package ``torchlean_spec`` of
SpecLib's ``Repos/TorchLean`` installed, ``spec`` can also be the name of a spec in Lean, and
``spec_of(run)`` prints the spec of what the run did. ``from_hf("org/model", out="exports/")``
exports a Hugging Face model into a graph (``torchlean.hf``), with that package beside a base spec.

The package's optional extension ``torchlean._native`` calls the same checker in process.
Setting ``checker=`` or ``TORCHLEAN_VERIFY`` selects an executable even where it was built.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

from . import _table
from ._artifact import Words, read_document, write_document
from ._checker import Checker


_NO_EXAMPLE = object()


def _detect_frontend(model: Any, examples: tuple[Any, ...],
                     kwargs: Mapping[str, Any] | None = None, frontend: str = "auto") -> str:
    """Identify framework values without importing either optional dependency."""
    if frontend not in ("auto", "pytorch", "jax"):
        raise ValueError(f"unknown frontend {frontend!r}; use auto, pytorch, or jax")
    if frontend != "auto":
        return frontend
    found: set[str] = set()
    numpy_input = False

    def inspect(value: Any) -> None:
        nonlocal numpy_input
        modules = {base.__module__.split(".")[0] for base in type(value).__mro__}
        if "torch" in modules:
            found.add("pytorch")
        if modules & {"jax", "jaxlib"}:
            found.add("jax")
        numpy_input |= "numpy" in modules
        if isinstance(value, Mapping):
            for item in value.values():
                inspect(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                inspect(item)

    arguments = (examples, dict(kwargs or {}))
    inspect(arguments)
    # Registered pytree nodes can hide all of a call's tensor arguments. Use
    # frameworks the caller already imported, so a plain PyTorch call
    # neither imports JAX nor depends on its optional installation. Inspect both
    # registries even after finding a tensor to reject mixed-framework trees.
    for module_name, flatten_name in (("torch.utils._pytree", "tree_leaves"),
                                      ("jax.tree_util", "tree_leaves")):
        module = sys.modules.get(module_name)
        flatten = getattr(module, flatten_name, None)
        if flatten is not None:
            for value in flatten(arguments):
                inspect(value)
    inspect(getattr(model, "__self__", model))
    if len(found) > 1:
        raise NotImplementedError("mixed PyTorch and JAX tensor arguments are unsupported")
    if len(found) == 1:
        return found.pop()
    if numpy_input:
        return "jax"
    raise NotImplementedError("cannot detect a frontend; supply PyTorch or JAX example tensors")


def _frontend_key(model: Any, examples: tuple[Any, ...],
                  kwargs: Mapping[str, Any] | None = None) -> tuple:
    """What ``_detect_frontend`` reads of a call, without the modules of the values' classes: the
    type of every value it inspects, through mappings, tuples and lists and the leaves of the
    pytree registries already imported, and of the model's owner. Two calls with one key have one
    frontend, so ``torchlean.compile`` detects it once per key."""
    types: list[type] = []

    def visit(value: Any) -> None:
        types.append(type(value))
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)

    arguments = (examples, dict(kwargs or {}))
    visit(arguments)
    for module_name, flatten_name in (("torch.utils._pytree", "tree_leaves"),
                                      ("jax.tree_util", "tree_leaves")):
        flatten = getattr(sys.modules.get(module_name), flatten_name, None)
        if flatten is not None:
            types.append(module_name)
            types.extend(type(value) for value in flatten(arguments))
    types.append(type(getattr(model, "__self__", model)))
    return tuple(types)


def _check_static(leaves: Sequence[Any], dynamic: Sequence[bool], framework: str) -> None:
    """Require each leaf not marked ``dynamic`` to be None, a bool, an int, a float or a str."""
    if any(not tensor and type(value) not in (type(None), bool, int, float, str)
           for value, tensor in zip(leaves, dynamic)):
        raise NotImplementedError(f"{framework} static arguments must be None, bool, int, float "
                                  "or str (register structured arguments as pytrees)")


def _copy(value: Any, what: str) -> Any:
    """A deep copy of ``value``, the JAX capture's ``what``. An object that cannot be copied (one
    holding a lock, say) is rejected."""
    try:
        return copy.deepcopy(value)
    except Exception as error:
        raise NotImplementedError(f"the JAX capture copies the {what}, which raised "
                                  f"{type(error).__name__}: {error}") from error


def _flatten_call(function: Any, leaves: Sequence[Any], dynamic: Sequence[bool],
                  structure: Any) -> Any:
    """Return ``function`` as a function of the tensor leaves of the JAX pytree ``structure``.

    The positional inputs fill the leaves marked ``dynamic``, in order, and the other leaves keep
    their values in ``leaves``.
    """
    import jax

    def call(*inputs):
        inputs = iter(inputs)
        values = [next(inputs) if tensor else value for value, tensor in zip(leaves, dynamic)]
        args, keywords = jax.tree.unflatten(structure, values)
        return function(*args, **keywords)

    return call


def _key_names(path: Sequence[Any]) -> dict[str, Any] | None:
    """The names of a tensor argument of a JAX call at the key path ``path`` of the pytree
    ``(args, kwargs)``: the path of its keys after the positional argument's index or the keyword,
    such as ``["0", "params", "Dense_0", "kernel"]`` for a Flax variables dictionary passed
    first."""
    from ._artifact import names

    def key(entry: Any) -> str:
        for field in ("key", "idx", "name"):
            if hasattr(entry, field):
                return str(getattr(entry, field))
        return str(entry)

    return names([[key(entry) for entry in path[1:]]])


@contextmanager
def _preserve_random_state():
    """Tracing and sample checks must not consume the caller's host RNG streams."""
    state = random.getstate()
    numpy = sys.modules.get("numpy")
    numpy_state = numpy.random.get_state() if numpy is not None else None
    try:
        yield
    finally:
        random.setstate(state)
        if numpy_state is not None:
            numpy.random.set_state(numpy_state)


def _lower_pytorch_graph(model: Any, graph: Any, input_names: Sequence[str], *,
                         tensor_values: Mapping[str, Any] | None = None,
                         signature: Any = None, example_tensors: Sequence[Any] = (),
                         checker: str | Path | Sequence[str] | None = None,
                         dialect: str | None = None
                         ) -> tuple[dict[str, Any], list[str]]:
    """Return the capture document of the PyTorch graph ``graph`` and the buffers it updates.

    ``tensor_values`` maps lifted placeholders to their tensors, and ``signature`` is the graph
    signature of an exported program (None for an FX graph, which updates no buffer). ``dialect``
    is the exported program's (``"TRAINING"`` for ``torch.export.export``, ``"ATEN"`` after
    ``run_decompositions``), None for an FX graph. The records follow the op table of
    ``checker``, a checker as in ``verify``.
    """
    from . import _fx, _hop, _structure, export
    from ._graph import (_DIALECT, _capture_state, _check_graph_operators,
                         _inline_disabled_autocast, _mode_refusal)

    with _capture_state(signature, checker):
        _DIALECT[0] = dialect
        _fx._TENSOR_VALUES.update(tensor_values or {})
        # Mode regions may own submodules outside the model; reject them before reading attributes.
        _inline_disabled_autocast(graph)
        mode_refusal = _mode_refusal(graph)
        if mode_refusal is not None:
            raise NotImplementedError(mode_refusal)
        _fx._TENSOR_VALUES.update(_hop.tensor_attributes(graph, model))
        _check_graph_operators(graph, model)
        document = export._document(model, graph, input_names, example_tensors=example_tensors)
        return document, _structure._updated_buffers()


@_table.operation()
def _capture(model: Any, examples: tuple[Any, ...], frontend: str, checks: Sequence[str], *,
             kwargs: Mapping[str, Any] | None = None,
             checker: str | Path | Sequence[str] | None = None,
             recorder: Any = None) -> dict[str, Any]:
    """Lower a framework trace, retaining its flat tensor input order.

    Container structure and scalar leaves are specialized to this call. The input tensors (unused
    ones included) remain dynamic IR inputs, and the records follow the op table of ``checker``.
    With a ``recorder`` of ``torchlean.run`` (``_run.Recorder``), the reference outputs are those of
    the run it makes under the spec's switches: of the exported program node by node, for PyTorch.
    """
    # `compare` and `certify` read the frontend's outputs, and each check that runs the program
    # its arguments.
    reference = "compare" in checks or "certify" in checks
    execute = reference or "execute" in checks
    kwargs = dict(kwargs or {})
    frontend = _detect_frontend(model, examples, kwargs, frontend)
    original = getattr(model, "__torchlean_original__", None)
    if original is not None:
        owner = getattr(model, "__self__", None)
        model = original.__get__(owner, type(owner)) if owner is not None else original
    if frontend == "jax":
        import jax
        from .jaxpr import Unsupported, canonical, encode, lower
        from ._jax_reference import check_dictionary_order, reference_outputs

        arguments = _copy((examples, kwargs), "arguments")
        leaves, structure = jax.tree.flatten(arguments)
        dynamic = [hasattr(value, "shape") and hasattr(value, "dtype") for value in leaves]
        # The tensors as JAX traces them (a float64 one is float32 with 64-bit mode off): the
        # trace, the serialized arguments and the reference all use these same values.
        tensors = canonical([value for value, tensor in zip(leaves, dynamic) if tensor])
        if not tensors:
            raise NotImplementedError("JAX capture requires at least one tensor argument")
        _check_static(leaves, dynamic, "JAX")
        flattened = _flatten_call(_copy(model, "model"), leaves, dynamic, structure)

        try:
            with _preserve_random_state():
                # The trace sees dictionaries in sorted key order; reject a model whose output
                # depends on their insertion order before recording that trace.
                # The call in insertion order runs on copies, as the trace does, with each
                # tensor as the trace sees it and every static leaf as it is.
                isolated = _copy(model, "model")
                check_dictionary_order(
                    lambda positional, named: isolated(*positional, **named),
                    list(_copy([examples, kwargs], "arguments")), flattened(*tensors),
                    leaf=lambda value: canonical([value])[0]
                    if hasattr(value, "shape") and hasattr(value, "dtype") else value)
                closed = jax.make_jaxpr(flattened)(*tensors)
                document = lower(closed, checker, inputs=[
                    _key_names(path) for (path, _), tensor in
                    zip(jax.tree_util.tree_flatten_with_path(arguments)[0], dynamic) if tensor])
                if execute:
                    document["arguments"] = [encode(value) for value in tensors]
                if recorder is not None:
                    with recorder.under(document, "jax"):
                        recorder.outputs = flattened(*tensors)
                        document.update(reference_outputs(closed, tensors, recorder.outputs))
                elif reference:
                    document.update(reference_outputs(closed, tensors, flattened(*tensors)))
        except Unsupported as error:
            raise NotImplementedError(str(error)) from error
        return document
    import torch

    from . import _fx
    from ._graph import _export_inputs, _torch_state
    from ._compiler import _capture_scope
    from ._pytorch import copy_input, reference_inputs

    # Capture may execute code, so it runs on deep copies of the model and input. Other effects
    # of user Python code are outside this API.
    if not isinstance(model, torch.nn.Module):
        if not callable(model):
            raise TypeError("PyTorch capture requires a module or callable")

        class Function(torch.nn.Module):
            def __init__(self, function):
                super().__init__()
                self.function = function

            def forward(self, *inputs, **keywords):
                return self.function(*inputs, **keywords)

        model = Function(model)
    memo: dict[int, Any] = {}
    leaves, structure = torch.utils._pytree.tree_flatten((examples, kwargs))
    _check_static(leaves, [isinstance(value, torch.Tensor) for value in leaves], "PyTorch")
    copied = [copy_input(value, memo) if isinstance(value, torch.Tensor) else value
              for value in leaves]
    tensors = [value for value in copied if isinstance(value, torch.Tensor)]
    if not tensors:
        raise NotImplementedError("PyTorch capture requires at least one tensor argument")
    # A buffer can be a view or even the same tensor as an argument. Seed deepcopy
    # with the tensor snapshots so the model and the example see the same aliases.
    for tensor in (*model.parameters(), *model.buffers()):
        if not torch.nn.parameter.is_lazy(tensor):
            copy_input(tensor, memo)
    model = copy.deepcopy(model, memo)
    examples, kwargs = torch.utils._pytree.tree_unflatten(copied, structure)
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    # `_torch_state` puts back the PyTorch state that the export, the lowering's traces or the
    # sample run leave changed, whether the capture succeeds or is refused.
    with _torch_state(), _capture_scope(), _preserve_random_state(), \
            torch.random.fork_rng(devices=devices):
        try:
            exported = torch.export.export(model, examples, kwargs=kwargs)
        except Exception as error:
            # torch.export refused the program before any TorchLean code ran (a higher-order
            # operator it cannot trace, a fake-tensor failure, an error of the model's own code):
            # the report names the exception and keeps its message.
            raise NotImplementedError(
                f'torch.export raised {type(error).__name__}: {error}') from error
        # A run under a spec runs a copy of the program made before the lowering rewrites its
        # graph.
        runnable = exported.module() if recorder is not None else None
        names, tensor_values = _export_inputs(exported)
        if len(names) != len(tensors):
            raise NotImplementedError(
                "exported tensor input order does not match the example pytree")
        # A buffer update is an output after the program's own. Other mutations are rejected.
        document, updated = _lower_pytorch_graph(model, exported.graph, names,
                                                 tensor_values=tensor_values,
                                                 signature=exported.graph_signature,
                                                 example_tensors=tensors,
                                                 checker=checker,
                                                 dialect=getattr(exported, "dialect", None))
        if execute:
            document["arguments"] = [_fx._tensor_value(value) for value in tensors]
        if reference:
            # Use the capture's grad mode: a model can branch on torch.is_grad_enabled().
            if recorder is not None:
                with recorder.under(document, "pytorch"):
                    result = recorder.run_pytorch(runnable, copied)
                owner = runnable
            else:
                with reference_inputs([*tensors, *model.buffers()]):
                    result = model(*examples, **kwargs)
                owner = model
            outputs, _ = torch.utils._pytree.tree_flatten(result)
            if not all(isinstance(value, torch.Tensor) for value in outputs):
                raise ValueError("sample comparison requires tensor outputs")
            # The program returns each updated buffer after its own outputs: the reference
            # reads them from the model that ran after the call.
            targets = {spec.arg.name: spec.target
                       for spec in exported.graph_signature.input_specs
                       if spec.kind.name == "BUFFER"}
            outputs += [owner.get_buffer(targets[name]) for name in updated]
            document["reference_outputs"] = [_fx._tensor_value(value) for value in outputs]
    return document


def _lean_string(value: str) -> str:
    escapes = {'"': '\\"', '\\': '\\\\', '\n': '\\n', '\r': '\\r', '\t': '\\t'}
    return '"' + ''.join(escapes.get(char, f"\\u{ord(char):04x}" if ord(char) < 32 else char)
                         for char in value) + '"'


def _lean_json(value: Any, indent: int = 2) -> str:
    """Quote JSON constructors so Lean can reduce the importer inside proofs."""
    if value is None:
        return ".null"
    if isinstance(value, bool):
        return ".bool " + ("true" if value else "false")
    if isinstance(value, (int, Decimal)):
        number = Decimal(value)
        sign, digits, exponent = number.as_tuple()
        mantissa = int("".join(map(str, digits))) * (-1 if sign else 1)
        if exponent > 0:
            mantissa *= 10 ** exponent
        return f".num ⟨{mantissa}, {max(0, -exponent)}⟩"
    if isinstance(value, str):
        return ".str " + _lean_string(value)
    if isinstance(value, list):
        opening = ".arr #["
        entries = [_lean_json(item, indent + 2) for item in value]
    else:
        opening = "Lean.Json.mkObj ["
        entries = [f"({_lean_string(key)}, {_lean_json(item, indent + 2)})"
                   for key, item in value.items()]
    inline = opening + ", ".join(entries) + "]"
    if "\n" not in inline and len(inline) + indent <= 96:
        return inline
    padding = " " * (indent + 2)
    return opening + "\n" + padding + (",\n" + padding).join(entries) + "\n" + " " * indent + "]"


def _json_values(value: Any) -> int:
    """The number of JSON values in `value`, itself included."""
    if isinstance(value, list):
        return 1 + sum(map(_json_values, value))
    if isinstance(value, dict):
        return 1 + sum(map(_json_values, value.values()))
    return 1


def _capture_module(document: Mapping[str, Any], name: str) -> str:
    # Json.parse is partial and cannot reduce in the kernel. Quote its data
    # constructors, decoding decimal literals without another float conversion.
    literal = _lean_json(document)
    # The compiler's recursion through the literal grows with the document:
    # 6000 is too shallow for a capture of 4422 values, 12000 enough.
    depth = max(512, 16 * _json_values(document))
    if "flow" not in document.get("artifact", {}):
        kind = "Artifact"
        decoded = "The typed program and constant words of the document's artifact."
        paragraph = """\
typed TorchLean IR program with the words of its constants. The constants, types, casts and
input/output order belong to the same capture as the check report. The proofs below establish
artifact decoding and `Program.check` at the reference runtime, the program's dependency, shape,
type and interface checks. The report also validates the constant payload and `declared_types`
through `IR.load`. Those load checks, frontend equivalence and kernel equivalence are not proved
here."""
        checked = '''/-- The captured typed program. -/
def program : TorchLean.IR.Program := artifact.program

/-- The program passes `Program.check` at the reference runtime. -/
theorem program_checked : program.check Machine.reference = .ok () := by
  have success : (program.check Machine.reference).toBool = true := by decide +kernel
  cases h : program.check Machine.reference with
  | error message => simp [h, Except.toBool] at success
  | ok value => rfl'''
    else:
        kind = "FlowArtifact"
        decoded = "The flow of typed programs, their constant words and the fuel of the artifact."
        paragraph = """\
flow of typed TorchLean IR programs (`IR.FlowArtifact`) with the words of their constants. The
constants, types, casts and input/output order belong to the same capture as the check report.
The proofs below establish artifact decoding and `Program.check` at the reference runtime of the
program of each block, its dependency, shape, type and interface checks. The report also validates
the constant payload and `declared_types` through `IR.loadFlow`. Those load checks, frontend
equivalence and kernel equivalence are not proved here."""
        checked = '''/-- The program of each block of the captured flow passes `Program.check` at
the reference runtime. -/
theorem programs_checked :
    ∀ a ∈ artifact.flow.blocks, a.program.check Machine.reference = .ok () := by
  have success :
      artifact.flow.blocks.all (fun a => (a.program.check Machine.reference).toBool) := by
    decide +kernel
  intro a member
  have holds := List.all_eq_true.1 success a member
  cases h : a.program.check Machine.reference with
  | error message => simp [h, Except.toBool] at holds
  | ok value => rfl'''
    # The kernel unfolds only definitions whose bodies the module imports, and
    # the proofs reduce the importer and the checker: `import all` brings the
    # bodies of the core modules they reach.
    return f'''module

public import TorchLean.NN.IR.Loaded
import all Init.Data.Array.Basic
import all Lean.Data.Json.Basic
import all Lean.Data.Name
import all Init.Data.Ord.String
import all Init.Data.Range.Basic
import all Init.Prelude
import all Init.Meta.Defs

/-!
# Captured tensor program

This module embeds the capture document written by `torchlean.verify`, whose artifact is a
{paragraph}
Further properties can use the tensor semantics, with constants decoded by `artifact.load`.
-/

-- The compiler's recursion through `document`, and the time the proofs take to decode it, grow
-- with the size of the capture.
set_option maxRecDepth {depth}
set_option maxHeartbeats 0

@[expose] public section

namespace «{name}»

open TorchLean.IR.Program (Machine)

/-- The capture document, including its artifact's exact element words and operation records. -/
def document : Lean.Json :=
  {literal}

/-- {decoded} -/
def artifact : TorchLean.IR.{kind} :=
  (TorchLean.IR.{kind}.ofJson (document.getObjValD "artifact")).toOption.get (by decide +kernel)

/-- `artifact` is the decoding of this exact document's artifact. -/
theorem artifact_decoded :
    TorchLean.IR.{kind}.ofJson (document.getObjValD "artifact") = .ok artifact := by
  have success :
      (TorchLean.IR.{kind}.ofJson (document.getObjValD "artifact")).toOption.isSome := by
    decide +kernel
  cases h : TorchLean.IR.{kind}.ofJson (document.getObjValD "artifact") with
  | error message => simp [h, Except.toOption] at success
  | ok value => simp [artifact, h, Except.toOption]

{checked}

end «{name}»
'''


def _export(document: Mapping[str, Any], path: Path) -> None:
    """Write the export `path` of the capture document `document`, every tensor an array of
    words: a `.json` export is the document's JSON, the form every reader takes, and a `.lean`
    export embeds it."""
    from ._artifact import dumps
    text = dumps(document) + "\n"
    content = text if path.suffix == ".json" else _capture_module(
        json.loads(text, parse_float=Decimal), path.stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An export may become a hand-written proof file. Never replace it on recapture.
    with path.open("x", encoding="utf-8") as output:
        output.write(content)


def _not_run(checks: Sequence[str], status: str, message: str) -> dict[str, Any]:
    """The report for a document the checker never read: every request gets `status`."""
    return dict(format="torchlean.verification", version=1, ok=False, checker="not_run",
                checks=[dict(name=name, status=status, message=message) for name in checks],
                bitwise=None, choices=None, witness=None, outputs=None, conversion_flags=None,
                frontend_equivalence="not_checked",
                frontend_device_layout_constraints="not_checked", external_kernels="not_checked")


@_table.operation()
def verify(model: Any, example: Any = _NO_EXAMPLE, *examples: Any, frontend: str = "auto",
           checks: Sequence[str] = ("types",), bitwise: bool = False,
           checker: str | Path | Sequence[str] | None = None,
           export: str | Path | None = None,
           example_kwargs: Mapping[str, Any] | None = None,
           choices: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check a captured computation or a typed IR artifact.

    ``model`` is a PyTorch module, a JAX function, or a capture document: a mapping, such as the
    one ``read_document`` reads or a frontend's ``lower`` returns. The frontend is
    detected from the example tensors unless ``frontend`` names it. Both frontends accept tensor
    pytrees, as in ``verify(function, x, y)`` or
    ``verify(function, {"x": x}, example_kwargs={"y": y})``. Scalar arguments (None, bool, int,
    float and str) specialize the capture to their supplied values. ``checks`` may request
    ``types``, the check of the typed program's dependencies, shapes, types and casts,
    ``execute``, ``compare`` and ``certify``. ``compare`` lets two NaN results agree whatever
    their sign and payload, and with ``bitwise=True`` compares their words too. ``certify``
    checks that the reference outputs are outputs the program allows under ``choices``, the
    JSON object of Lean's ``IR.Choices`` (the empty choices when None), step by step at the
    orders, schedules and outputs of the document's ``"witness"``; its meaning is Lean's
    ``Witness.checkDocument_sound``. Unknown requests produce unsupported entries, not a pass.

    Capture and translation are automatic. Optional ``export="model.json"`` saves the document
    sent to Lean as one JSON file, every tensor an array of words, and ``export="Model.lean"``
    embeds it in a Lean module exposing
    ``Model.program`` and proofs of artifact decoding and ``Program.check`` at the reference
    runtime; for an artifact with control flow, ``Model.artifact.flow`` and that check of each
    block's program.
    The report also validates the constant payload and ``declared_types`` through ``IR.load``
    (``IR.loadFlow`` with control flow).
    The export includes no proof of those load checks. Further mathematical proofs can refer to
    this program without recapturing the function. Export writes proof source: opening or
    compiling the Lean module checks its proofs. The Lean filename must be an ASCII identifier.
    Existing files are never replaced. The export is written before the checks run, so a failed
    check or a checker error leaves it for inspection. An unsupported capture creates no file.
    A document with no UTF-8 JSON text (a NaN, a value JSON lacks, a lone surrogate) fails
    every request and creates no file.

    ``checker`` is the path of a ``verify`` executable (the ``ir`` subcommand is appended),
    or a complete argument sequence already ending in the IR checker command. No shell
    is used. Omitting it uses ``TORCHLEAN_VERIFY``, the package's optional extension,
    or the checker built in the checkout (``torchlean_check``, or ``verify`` where only
    that is built), in that order. The extension's errors
    propagate, and no other checker is tried. The capture reads Lean's op table from
    the same checker, unless ``TORCHLEAN_OP_TABLE`` names the table's file.

    The returned ``ok`` covers only the requested checks. Inspect ``checks`` for
    their scope. PyTorch sample comparison copies the inputs and rejects inspection of a
    non-leaf input's backward graph. A sample comparison is not an all-input theorem,
    and a mismatch may reflect different reduction or transcendental
    implementations rather than a frontend bug. PyTorch's tanh GELU depends on the
    CPU capability level its kernel runs at. The IR follows the DEFAULT level, which
    rounds ``kappa x^3`` and ``x + kappa x^3`` separately. The AVX2 and AVX-512
    kernels fuse that sum on x86-64. We have not measured other processors or CUDA.

    For JAX, the reference is ``model(*examples)``, which the capture document records as
    ``reference_execution``: ``"jit"`` for a ``jax.jit`` function, ``"eager"`` otherwise, with
    the platform that computed it and the jaxlib version. When ``jax.jit`` compiles any part of
    the function, the document also holds the outputs of evaluating it one primitive at a time.
    Every mismatch fails. When the reference came from XLA's CPU backend, the artifact has no
    control flow and re-running the program as XLA's CPU code computes it (as far as that is
    exactly emulable) reproduces every differing element, the failed entry lists those
    documented behaviours in ``consistent_with``. Under ``jax.jit`` this also needs the
    primitive-by-primitive outputs to agree with the IR or to be reproduced the same way. The
    field is advice: an importer error with the same effect cannot be ruled out, and some
    coincide with XLA's own rewrites. The checker trusts the recorded execution, platform and
    outputs, so a forged record can at most add this advice to a failure.
    """
    if (isinstance(checks, str) or not isinstance(checks, Sequence)
            or not all(isinstance(name, str) for name in checks)):
        raise TypeError("checks must be a sequence of names, not a single string")
    if not checks:
        raise ValueError("request at least one check")
    if not isinstance(bitwise, bool):
        raise TypeError("bitwise must be True or False")
    if choices is not None and not isinstance(choices, Mapping):
        raise TypeError("choices must be the JSON object of IR.Choices or None")
    if example_kwargs is not None and (
            not isinstance(example_kwargs, Mapping)
            or not all(isinstance(key, str) for key in example_kwargs)):
        raise TypeError("example_kwargs must be a mapping with string argument names")
    if isinstance(model, Mapping) and (
            (example is not _NO_EXAMPLE and example is not None) or examples or example_kwargs):
        raise ValueError("an artifact already contains its arguments; do not supply example tensors")
    if isinstance(model, Mapping) and "tensors" in model:
        raise ValueError("the document names its tensors file and holds none of its tensors: read "
                         "it with read_document, which reads them too")
    if export is not None and not isinstance(export, (str, Path)):
        raise TypeError("export must be a .json or .lean file path")
    destination = Path(export) if export is not None else None
    if destination is not None:
        if destination.suffix not in (".json", ".lean"):
            raise ValueError("export must end in .json or .lean")
        if destination.suffix == ".lean" and not (
                destination.stem.isascii() and destination.stem.isidentifier()):
            raise ValueError("a Lean export filename must be an ASCII identifier, such as Model.lean")
        if destination.exists():
            raise FileExistsError(f"refusing to replace existing export: {destination}")
    runner = Checker(checker)
    with tempfile.TemporaryDirectory(prefix="torchlean-verify-") as temporary:
        directory = Path(temporary)
        try:
            arguments = () if example is _NO_EXAMPLE else (example, *examples)
            document = dict(model) if isinstance(model, Mapping) else _capture(
                model, arguments, frontend, checks, kwargs=example_kwargs, checker=checker)
        except NotImplementedError as error:
            # No Lean checks ran. Keep every request visible rather than fabricating
            # a successful result for a smaller graph or a different frontend.
            return _not_run(checks, "unsupported", f"Capture is unsupported: {error}")
        # The tensors travel as the bytes of a safetensors file beside the document where the
        # checker reads them.
        try:
            source, tensors = runner.encode(document)
        except (TypeError, ValueError) as error:
            # Neither the checker nor an export can read a document without UTF-8 JSON text.
            return _not_run(checks, "failed", f"The document has no UTF-8 JSON text: {error}")
        if destination is not None:
            _export(document, destination)
        return runner.check(source, tensors, {"checks": list(checks), "bitwise": bitwise,
                                              "choices": choices}, directory)


from ._compiler import compile
from ._run import Run, check, run, spec_of
from ._spec import SpecError


def __getattr__(name: str) -> Any:
    # `from_hf` comes from `torchlean.hf` on first use, so `python -m torchlean.hf` runs that
    # module once.
    if name == "from_hf":
        from .hf import from_hf
        return from_hf
    raise AttributeError(f"module 'torchlean' has no attribute {name!r}")


__all__ = ["compile", "verify", "run", "check", "spec_of", "from_hf", "Run", "SpecError",
           "Words", "read_document", "write_document"]
