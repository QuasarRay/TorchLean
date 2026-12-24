"""What a run is checked under: resolved choices, or a Lean spec by name.

Resolved choices are the JSON of ``IR.Choices``, which ``torchlean_check --choices`` and the
extension read. A spec is Lean code of SpecLib, whose ``Repos/TorchLean`` resolves it on a captured
program, so a spec's name needs the Python package of ``Repos/TorchLean`` (``torchlean_spec``)
beside this one. ``package`` finds it, and says so plainly where it is not installed; everything
else in ``torchlean`` works without it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

#: Where the package that reads specs is.
_HOME = "https://github.com/lean-dojo/SpecLib/tree/main/Repos/TorchLean"


class SpecError(RuntimeError):
    """A spec that does not resolve on a program, with Lean's refusal or error verbatim, or that
    needs the package ``torchlean_spec`` where it is not installed."""


@dataclass
class Resolved:
    """What a spec resolves to on a program: its ``choices``, the JSON object of ``IR.Choices``, and
    its ``premises``, the guards an accepted run is allowed under, one text each. ``premises`` is
    None where the choices were given instead of a spec's name, since choices hold no guards."""

    choices: dict[str, Any]
    premises: list[str] | None = None


def package() -> ModuleType | None:
    """The package ``torchlean_spec`` of SpecLib's ``Repos/TorchLean``, or None where it is not
    installed."""
    try:
        return importlib.import_module("torchlean_spec")
    except ModuleNotFoundError as error:
        if error.name != "torchlean_spec":
            raise
        return None


def required(what: str) -> ModuleType:
    """The package ``torchlean_spec``, or ``SpecError`` saying that ``what`` needs it."""
    found = package()
    if found is None:
        raise SpecError(f"{what} needs the Python package torchlean_spec of SpecLib's "
                        f"Repos/TorchLean, which is not installed: see {_HOME}")
    return found


def choices(value: Any, where: str) -> dict:
    """A copy of the resolved choices ``value``, the JSON object of ``IR.Choices``, or
    ``SpecError`` naming ``where`` it came from."""
    if not isinstance(value, Mapping) or value.get("version") != 1 or \
            not {"entries", "default"} <= set(value):
        raise SpecError(f"{where} is not the JSON of IR.Choices")
    return json.loads(json.dumps(value))


def resolve(spec: Any, document: Mapping[str, Any], **where: Any) -> Resolved:
    """What ``spec`` gives on the typed program of the capture document ``document``.

    ``spec`` is the JSON object of resolved choices, the path of a ``.json`` file holding one, or
    the Lean name of a spec, which ``torchlean_spec.resolve`` resolves; ``where`` says where that
    name is found (``source``, ``imports`` and ``project`` there)."""
    if isinstance(spec, Mapping):
        return Resolved(choices(spec, "spec"))
    if isinstance(spec, Path) or isinstance(spec, str) and spec.endswith(".json"):
        path = Path(spec)
        return Resolved(choices(json.loads(path.read_text(encoding="utf-8")), str(path)))
    if not isinstance(spec, str) or not spec:
        raise TypeError("spec is a Lean name, resolved choices or the path of a .json file")
    return required(f"the spec {spec}").resolve(spec, document, **where)
