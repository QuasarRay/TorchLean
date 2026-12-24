#!/usr/bin/env python3
"""Generate the Python package's operator records from Lean's op schema.

`languages/python/torchlean/_ops.py` has one function for each registered operator of
`TorchLean.Op`, named by its tag, that takes the binders of its record by name and returns the
record that Lean's `Op.encode` writes. This script writes that module from the op schema, the JSON
that `torchlean_check --op-schema` writes (`TorchLean.IR.opSchema` of `Op.schema`), and from
nothing else: the tags, the binders in record order, the kind of each field, the defaults, the
optional binders and the docstrings all come from the schema.

    python3 scripts/checks/op_schema.py            # write _ops.py from the built checker's schema
    python3 scripts/checks/op_schema.py --check    # fail unless _ops.py is what it would write

`--checker CMD` names the checker (default: the built `torchlean_check` under `.lake/build/bin`),
and `--schema FILE` reads a schema written before instead. Run it after a change to `TorchLean.Op`
or its codec; `scripts/checks/test_python_boundary.py` runs the check against the built checker.
"""

from __future__ import annotations

import argparse
import ast
import json
import keyword
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "languages" / "python" / "torchlean" / "_ops.py"
CHECKER = ROOT / ".lake" / "build" / "bin" / "torchlean_check"

#: The kinds of fields that the static part of the module converts, by the names Lean gives them
#: (`Op.Wire.Field.Kind.word`); `None` is a kind that the value decides.
KINDS = ("shape", "shapes", "nat", "nats", "pairs", "bool", "name", "element", "order", None)

#: The format name of the schemas this script reads.
FORMAT = "torchlean.ir"

#: The column limit of the module's lines.
WIDTH = 100

HEADER = '''\
"""The codec records of the registered operators of `TorchLean.Op`, generated from Lean's schema.

Do not edit this module: `scripts/checks/op_schema.py` writes it from the op schema that
`torchlean_check --op-schema` writes (`TorchLean.IR.opSchema` of `Op.schema`), and its `--check`
fails when the module is not the one the built checker's schema gives.

Each function is named by its operator's tag and takes the binders of its record by name, with
Lean's names: a field `f` of a structure binder `b` is `b_f`, and a Python keyword takes a trailing
`_`. It returns the record that Lean's `Op.encode` writes, `{"version": VERSION, "tag": ...,
"fields": [...]}`, with one field for each binder (or structure field) in record order, of the kind
the schema gives. A binder with a default may be left out, and an optional binder is left out of
the record at its default when no later field is written, as `Op.Wire.writeOptional` leaves it
out. Each value is checked against its kind: a shape or a list of naturals is any sequence of
naturals, a natural any integer other than a Boolean, an element type or an order the JSON that
`Json.opField` reads, and a binder whose value decides the kind of its field (a clamp's tie rule,
a cast's source) takes the field as Lean's op table lists its codes: a natural for a natural
field, else the field itself. A value of another kind raises TypeError, and a negative natural
ValueError. `record(tag, **binders)` calls the function of `tag`.

A natural or a field that Lean's op table lists among its codes may be given as `code(group,
name)`, the code `op_table(checker)["codes"][group][name]`, which `resolved` puts in its place:
`torchlean.jaxpr.lower` resolves the records given to `torchlean.jaxpr.ir_operator` against the
checker's table, so such a record can name a code without reading a table.
"""

from __future__ import annotations

import copy
import operator
from typing import Any

'''

STATIC = '''

def code(group: str, name: str) -> dict:
    \"\"\"The code `name` of the group `group` of Lean's op table, as a natural or a field of a
    record given to `torchlean.jaxpr.ir_operator`, which `torchlean.jaxpr.lower` reads from the
    table (`resolved`).\"\"\"
    return {"code": [str(group), str(name)]}


def _natural(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("a Boolean is not a natural")
    value = operator.index(value)
    if value < 0:
        raise ValueError(f"{value} is negative")
    return value


def _sequence(value: Any) -> Any:
    if isinstance(value, (str, bytes, dict)):
        raise TypeError("not a sequence")
    return value


def _naturals(value: Any) -> list[int]:
    return [_natural(n) for n in _sequence(value)]


def _pair(value: Any) -> list[int]:
    pair = _naturals(value)
    if len(pair) != 2:
        raise TypeError(f"{len(pair)} entries, not a pair")
    return pair


def _boolean(value: Any) -> bool:
    # A Python or a NumPy Boolean.
    if isinstance(value, bool):
        return value
    if str(getattr(value, "dtype", "")) == "bool" and getattr(value, "shape", None) == ():
        return bool(value)
    raise TypeError("not a Boolean")


def _string(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("not a string")
    return value


def _json(*kinds: type) -> Any:
    # A copy of a JSON value of one of the types `kinds`, for the kinds whose values Lean reads
    # (`Json.opField`).
    def read(value: Any) -> Any:
        if not isinstance(value, kinds):
            raise TypeError("not the JSON of " + " or ".join(kind.__name__ for kind in kinds))
        return copy.deepcopy(value)
    return read


# The value of a field of each kind, from the binder's value.
_KINDS = {"shape": _naturals, "shapes": lambda value: [_naturals(s) for s in _sequence(value)],
          "nat": _natural, "nats": _naturals,
          "pairs": lambda value: [_pair(p) for p in _sequence(value)], "bool": _boolean,
          "name": _string, "element": _json(str, dict), "order": _json(str, dict, list)}


def _field(tag: str, binder: str, kind: str | None, value: Any) -> dict:
    # The field of `value` for the binder `binder` of `tag`, of the kind `kind`. For the kind
    # `None` the value is a field as Lean's op table lists its codes: a natural for a natural
    # field, else the field itself. A natural or a field may also be a code.
    try:
        if isinstance(value, dict) and list(value) == ["code"] and kind in ("nat", None):
            group, name = _sequence(value["code"])
            return {"code": [_string(group), _string(name)]}
        if kind is not None:
            return {kind: _KINDS[kind](value)}
        if not isinstance(value, dict):
            return {"nat": _natural(value)}
        if len(value) != 1:
            raise TypeError("not a field, an object with one key")
        ((name, inner),) = value.items()
        if name not in _KINDS:
            raise TypeError(f"no field kind is named {name!r}")
        return {name: _KINDS[name](inner)}
    except (TypeError, ValueError) as error:
        what = "a field" if kind is None else f"{'an' if kind[0] in 'aeiou' else 'a'} {kind} field"
        raise type(error)(f"{tag}: {binder} is {what}, not {value!r}: {error}") from None


def _record(tag: str, *fields: tuple, optional: tuple = ()) -> dict:
    # The record of `tag`: the field of each (binder, kind, value), then those of the optional
    # binders, each (binder, kind, value, default), the last ones left out at their defaults.
    written = [_field(tag, *field) for field in fields]
    tail: list[dict] = []
    for binder, kind, value, default in reversed(optional):
        field = _field(tag, binder, kind, value)
        if tail or field != _field(tag, binder, kind, default):
            tail.insert(0, field)
    return {"version": VERSION, "tag": tag, "fields": written + tail}


def resolved(record: dict, codes: dict) -> dict:
    """`record` with each field `code(group, name)` replaced by `codes[group][name]`, Lean's op
    table's codes: a natural as a natural field, a field as itself."""
    fields = []
    for field in record["fields"]:
        if list(field) == ["code"]:
            group, name = field["code"]
            value = codes[group][name]
            field = copy.deepcopy(value) if isinstance(value, dict) else {"nat": _natural(value)}
        fields.append(field)
    return {**record, "fields": fields}


def record(tag: str, **binders: Any) -> dict:
    \"\"\"The record of the registered operator `tag` at `binders`, by its function in
    `BUILDERS`.\"\"\"
    build = BUILDERS.get(tag)
    if build is None:
        raise ValueError(f"no registered operator is tagged {tag!r}")
    return build(**binders)
'''


def read(checker: list[str]) -> dict:
    """The op schema that the checker command `checker` writes with `--op-schema`."""
    with tempfile.TemporaryDirectory(prefix="torchlean-schema-") as directory:
        path = Path(directory) / "op-schema.json"
        done = subprocess.run([*checker, "--op-schema", str(path)], capture_output=True,
                              text=True, check=False)
        if done.returncode != 0:
            raise SystemExit(f"op schema: {' '.join(checker)} --op-schema failed "
                             f"({done.returncode}):\n{done.stderr}")
        return json.loads(path.read_text(encoding="utf-8"))


def _literal(value: Any) -> str:
    """Python source for the JSON value `value`, strings in double quotes."""
    if value is None or isinstance(value, (bool, int)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_literal(k)}: {_literal(v)}" for k, v in value.items()) + "}"
    raise SystemExit(f"op schema: a default {value!r} is not JSON")


def _identifier(name: str, what: str) -> str:
    """The Python name of the Lean name `name`: `.` as `_`, a keyword with a trailing `_`."""
    python = name.replace(".", "_")
    if not python.isidentifier() or python.startswith("_"):
        raise SystemExit(f"op schema: the {what} {name!r} is no Python name")
    return python + "_" if keyword.iskeyword(python) else python


def _pack(head: str, items: list[str], indent: str, tail: str) -> list[str]:
    """`head`, then `items` joined by commas, then `tail`, in lines of at most `WIDTH` columns,
    each continuation line indented by `indent`."""
    lines, line = [], head
    for i, item in enumerate(items):
        piece = item + (", " if i + 1 < len(items) else tail)
        if len(line + piece.rstrip()) > WIDTH and line not in (head, indent):
            lines.append(line.rstrip())
            line = indent
        line += piece
    if not items:
        line += tail
    lines.append(line.rstrip())
    return lines


def _docstring(text: str) -> list[str]:
    """The docstring `text` of a function, in lines of at most `WIDTH` columns, broken at spaces."""
    lines, line = [], '    """'
    for word in text.replace("\\", "\\\\").split(" "):
        if len(line) + len(word) + 1 > WIDTH and line.strip() not in ("", '"""'):
            lines.append(line.rstrip())
            line = "    "
        line += word + " "
    line = line.rstrip()
    if len(line) + 3 > WIDTH:
        lines.append(line)
        line = "    "
    lines.append(line + '"""')
    return lines


def _doc(op: dict) -> str:
    """The docstring of the function of `op`: the constructor, its ports, the equations that give
    the binders that the record leaves out, and the propositions that `Op.decode` checks."""
    text = f"`Op.{op['tag']}`, from `{op['inputs']}` to `{op['outputs']}`"
    if op["solves"]:
        text += ", where " + ", ".join(f"`{e}`" for e in op["solves"])
    if op["decides"]:
        text += "; `Op.decode` checks " + ", ".join(f"`{d}`" for d in op["decides"])
    return text + "."


def _builder(op: dict, reserved: set[str]) -> list[str]:
    """The function of the schema entry `op`."""
    tag = op["tag"]
    name = _identifier(tag, "tag")
    if name in reserved:
        raise SystemExit(f"op schema: the tag {tag!r} is a name the module uses itself")
    parameters, required, optional, seen = [], [], [], set()
    for field in op["fields"]:
        binder, kind, default = field["binder"], field["kind"], field["default"]
        if kind not in KINDS:
            raise SystemExit(f"op schema: {tag}: the kind {kind!r} of {binder} has no converter "
                             "in scripts/checks/op_schema.py")
        python = _identifier(binder, f"binder of {tag}")
        if python in seen:
            raise SystemExit(f"op schema: {tag}: two binders are named {python} in Python")
        seen.add(python)
        value = None
        if default is not None:
            # The binder's value at its default: the field's value, or for the kind that the value
            # decides the field itself.
            if kind is not None and list(default) != [kind]:
                raise SystemExit(f"op schema: {tag}: the default of {binder} is not a {kind} field")
            value = default if kind is None else default[kind]
        parameters.append(python if default is None else f"{python}={_literal(value)}")
        entry = [_literal(binder), _literal(kind), python]
        if field["optional"]:
            if default is None:
                raise SystemExit(f"op schema: {tag}: the optional binder {binder} has no default")
            optional.append("(" + ", ".join(entry + [_literal(value)]) + ")")
        else:
            if optional:
                raise SystemExit(f"op schema: {tag}: a required binder follows an optional one")
            required.append("(" + ", ".join(entry) + ")")
    lines = _pack(f"def {name}(" + ("*, " if parameters else ""), parameters,
                  " " * (len(name) + 5), "):")
    lines += _docstring(_doc(op))
    call = f"    return _record({_literal(tag)}"
    # The optional entries are items of their own, so that a long tuple breaks between them.
    if optional:
        optional[0] = "optional=(" + optional[0]
        optional[-1] += ",)"
    items = required + optional
    lines += _pack(call + (", " if items else ""), items, " " * 19, ")")
    return lines


def _reserved() -> set[str]:
    """The names that the static part of the module defines or reads. A function named by a tag
    shadows a builtin of the same name in the module (`abs`, `round`), so no tag may be one of
    these."""
    names = {"VERSION", "BUILDERS"}
    for node in ast.walk(ast.parse(HEADER + STATIC)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
    return names


def render(schema: Any) -> str:
    """The text of `_ops.py` for the op schema `schema`."""
    if not isinstance(schema, dict) or schema.get("format") != FORMAT or \
            not isinstance(schema.get("version"), int) or not isinstance(schema.get("ops"), list):
        raise SystemExit("op schema: not an op schema of the format torchlean.ir")
    reserved = _reserved()
    tags = [op["tag"] for op in schema["ops"]]
    if len(set(tags)) != len(tags):
        raise SystemExit("op schema: a tag is listed twice")
    out = [HEADER.rstrip("\n"), "", "#: The codec record version, Lean's `Op.Wire.formatVersion`.",
           f"VERSION = {schema['version']}", STATIC.rstrip("\n")]
    for op in schema["ops"]:
        out += ["", ""] + _builder(op, reserved)
    entries = [f"{_literal(tag)}: {_identifier(tag, 'tag')}" for tag in tags]
    out += ["", "", "#: The function of every registered operator, by tag, in the order of `Op`."]
    out += _pack("BUILDERS = {", entries, " " * 12, "}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write `_ops.py`, or with `--check` compare it with what this script would write."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="fail unless the module is what this script would write")
    parser.add_argument("--schema", type=Path, help="read the op schema from this file")
    parser.add_argument("--checker", nargs="+", default=[str(CHECKER)],
                        help="the checker command (default: the built torchlean_check)")
    args = parser.parse_args(argv)
    if args.schema is not None:
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
    else:
        schema = read(args.checker)
    text = render(schema)
    if args.check:
        current = MODULE.read_text(encoding="utf-8") if MODULE.exists() else None
        if current != text:
            print(f"op schema: {MODULE} is not the module of the checker's op schema; run "
                  "python3 scripts/checks/op_schema.py to write it", file=sys.stderr)
            return 1
        print(f"op schema: {len(schema['ops'])} operators, the module is current")
        return 0
    MODULE.write_text(text, encoding="utf-8")
    print(f"op schema: wrote {len(schema['ops'])} operators to {MODULE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
