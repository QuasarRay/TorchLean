"""Lean's operator table, the codec facts and pointwise forms the Python captures read from Lean.

`op_table(checker)` returns the JSON of `IR.opTable` for the 13 dtypes in `DTYPES`: the
artifact format name, the codec record version, each dtype's JSON and the typed forms of every
pointwise operator. It also holds the codes the codec writes for division rounding, GELU
approximation, reductions, pools, scatters, square root policies, bitcast words and cast sources,
and the spec language's op kinds and columns: for every registered operator, by tag, its kinds,
spec names, port names, stages, attribute and axis names, and its accuracy entry (Lean's
`Op.Columns.rows` and `Op.ulpsEntry`). `columns`, `tags_named` and `default_ulps` read them.
A capture reads it from the caller's checker, so a `checker=` argument supplies the table too. A
table whose codec record version differs from `_VERSION` is rejected: the captures name operators
by the tags of that version, so such a checker would decode none of their records. The same holds
for a control-flow artifact version other than `_FLOW_VERSION`, the layout `_flow.lower` writes.

Each top-level operation (a capture, an import, a `verify`, `run` or `check` call) is one
`operation`: it looks at the table's source once and reads that table at every node, so a checker
rebuilt meanwhile is read by the next operation, never partway through one.

The table is checked when it is read: each field of `_FIELDS` of its type, the JSON of every
dtype of `DTYPES` and the fields of every operator's columns. Every capture of the process shares
the cached table, so its objects and arrays are immutable; a `copy.copy` or `copy.deepcopy` of one
is a plain, mutable `dict` or `list`. What is computed from the table alone, such as the scalars
`_artifact.lower` reads off its pointwise forms, is computed once and kept with the cached table
(`derived`); a table read again from a changed source computes it again.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, NoReturn

from . import _ops, _paths
from ._checker import Checker

DTYPES = ("float16", "bfloat16", "float32", "float64", "bool", "int8", "int16", "int32",
          "int64", "uint8", "uint16", "uint32", "uint64")

# The fields of an op table and their JSON types (an integer is never a Boolean).
_FIELDS = (("format", str), ("version", int), ("flow_version", int), ("dtypes", dict),
           ("codes", dict), ("pointwise", dict), ("kinds", list), ("columns", dict))

# The fields of an operator's columns, each a list, and its accuracy entry.
_COLUMNS = ("kinds", "names", "inputs", "outputs", "stages", "attributes", "axes")

# The precisions an accuracy entry gives a default at.
PRECISIONS = ("binary32", "binary64", "ieee")

# The codec record version the captures write, Lean's `Op.Wire.formatVersion`, which `_ops` was
# generated at.
_VERSION = _ops.VERSION

# The control-flow artifact version `_flow.lower` writes, Lean's `Flow.formatVersion`.
_FLOW_VERSION = 1

# Cache by the resolved checker choice and optional table file. Environment overrides can change
# during a process, so a default argument alone does not identify the source of a table.
_TABLES: dict[tuple, dict] = {}

# The tables of the running operation (`operation`) by their choice of source (`op_table`); None
# outside an operation.
_OPERATION: ContextVar[dict | None] = ContextVar("torchlean_operation", default=None)


def _refuse(*args: object, **kwargs: object) -> NoReturn:
    raise TypeError("Lean's op table is shared by every capture and read-only: change a "
                    "copy.deepcopy of it")


class _Object(dict):
    """An immutable JSON object of the cached table; a copy of it is a plain `dict`."""

    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse

    def __copy__(self) -> dict:
        return dict(self)

    def __deepcopy__(self, memo: dict) -> dict:
        return {key: copy.deepcopy(value, memo) for key, value in self.items()}

    def __reduce_ex__(self, protocol: Any) -> tuple:
        return dict, (dict(self),)


class _Array(list):
    """An immutable JSON array of the cached table; a copy of it is a plain `list`."""

    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = clear = extend = insert = pop = remove = reverse = sort = _refuse

    def __copy__(self) -> list:
        return list(self)

    def __deepcopy__(self, memo: dict) -> list:
        return [copy.deepcopy(value, memo) for value in self]

    def __reduce_ex__(self, protocol: Any) -> tuple:
        return list, (list(self),)


class _Table(_Object):
    """The top object of a table `op_table` read, which also keeps the values computed from the
    table alone (`derived`)."""

    __slots__ = ("_derived",)

    def __init__(self, table: dict):
        super().__init__(table)
        self._derived: dict = {}


def derived(table: dict, compute: Callable[[dict], Any]) -> Any:
    """`compute(table)`, for a function `compute` that reads nothing but the table: computed once
    for a table `op_table` returned and kept with it, and at each call for any other table, such
    as a stand-in or a copy, which may change between calls."""
    if type(table) is not _Table:
        return compute(table)
    values = table._derived
    if compute not in values:
        values[compute] = compute(table)
    return values[compute]


def _array(value: list) -> _Array:
    """The read-only array of parsed JSON `value`, whose objects are read-only already."""
    return _Array(_array(item) if type(item) is list else item for item in value)


def _object(pairs: list) -> _Object:
    """The read-only object of the key-value pairs `json.loads` parsed, with its arrays read-only:
    as `object_pairs_hook`, it makes every object and array of a table read-only while it is
    parsed, so the objects are not walked a second time."""
    return _Object((key, _array(item) if type(item) is list else item) for key, item in pairs)


def _checked(table: Any) -> dict:
    """Return `table` if it is an op table of the versions the captures write; raise otherwise."""
    if not isinstance(table, dict):
        raise RuntimeError("the checker did not produce a TorchLean op table")

    def field(name: str, kind: type) -> Any:
        value = table.get(name)
        if not isinstance(value, kind) or isinstance(value, bool):
            raise RuntimeError(f"the checker's op table has no {kind.__name__} field {name!r}")
        return value

    # The codec version comes first: a table of another version may lack the other fields, and
    # the remedy is the same either way.
    if field("version", int) != _VERSION:
        raise RuntimeError(
            f"the checker reads codec records of version {table['version']}, and these "
            f"captures write version {_VERSION}: rebuild the checker "
            "(scripts/lake.sh build torchlean_check verify)")
    for name, kind in _FIELDS:
        field(name, kind)
    for tag, row in table["columns"].items():
        if not isinstance(row, dict) or any(not isinstance(row.get(name), list)
                                            for name in _COLUMNS) or "ulps" not in row:
            raise RuntimeError(f"the checker's op table has no columns for {tag!r}")
    # A dtype's JSON (Lean's `DType.toJson`) is a string or an object.
    missing = [name for name in DTYPES if not isinstance(table["dtypes"].get(name), (str, dict))]
    if missing:
        raise RuntimeError(f"the checker's op table has no JSON for {', '.join(missing)}")
    if table["flow_version"] != _FLOW_VERSION:
        raise RuntimeError(
            f"the checker reads control-flow artifacts of version {table['flow_version']}, and "
            f"these captures write version {_FLOW_VERSION}: rebuild the checker "
            "(scripts/lake.sh build torchlean_check verify)")
    return table


def _file_key(path: str | Path) -> tuple:
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (str(path),)
    return (str(path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


def _command(checker: str | Path | Sequence[str] | None) -> tuple | None:
    """The command of the checker `checker`, found without the file system: None for the default
    one (the package's extension or `_paths.checker()`)."""
    if checker is None:
        return None
    if isinstance(checker, (str, Path)):
        return (str(checker), "ir")
    # `Checker` raises TypeError for a malformed command, so only a valid command forms a key.
    Checker(checker)
    return tuple(checker)


def _key(command: tuple | None) -> tuple:
    """The cache key of the checker `command` (`_command`): its executable's file and state."""
    if command is None:
        command = _paths.checker()
        return (None, _file_key(command[0]), tuple(command[1:]))
    return (_file_key(shutil.which(command[0]) or command[0]), command[1:])


@contextmanager
def operation() -> Iterator[None]:
    """One top-level operation: inside it, `op_table` looks at the source of each table once, and
    every later call with the same checker and table file returns the table that call read. A
    checker rebuilt during the operation is read by the next one. An operation inside another is
    part of it. As a decorator, it makes each call of the function one operation."""
    if _OPERATION.get() is not None:
        yield
        return
    token = _OPERATION.set({})
    try:
        yield
    finally:
        _OPERATION.reset(token)


def op_table(checker: str | Path | Sequence[str] | None = None) -> dict:
    """Return the parsed op table for `DTYPES`, read-only and cached until its source changes.

    The table is the file named by `TORCHLEAN_OP_TABLE` when that variable is set, else the one
    `Checker(checker).op_table` returns, `checker` as in `torchlean.verify`: None finds
    `TORCHLEAN_VERIFY`, else the package's extension (`_checker.extension`), else the checker built
    in the checkout (`_paths.checker()`). Inside an `operation`, the source is looked at by the first
    call only.
    """
    path = os.environ.get("TORCHLEAN_OP_TABLE")
    selected = checker if checker is not None else os.environ.get("TORCHLEAN_VERIFY")
    command = _command(selected)
    tables = _OPERATION.get()
    if tables is not None and (command, path) in tables:
        return tables[command, path]
    key = (_key(command), _file_key(path) if path else None)
    table = _TABLES.get(key)
    if table is None:
        if path:
            text = Path(path).read_text(encoding="utf-8")
        else:
            with tempfile.TemporaryDirectory(prefix="torchlean-table-") as temporary:
                text = Checker(checker).op_table(DTYPES, Path(temporary))
        table = _Table(_checked(json.loads(text, object_pairs_hook=_object)))
        _TABLES[key] = table
    if tables is not None:
        tables[command, path] = table
    return table


def columns(tag: str, table: dict) -> dict:
    """The columns of the registered operator `tag` (Lean's `Op.Columns.Row`): its `kinds` and
    `names` (every op kind and spec name it may take; `{r}` stands for a rank and `{i}` for a
    position), the names of its `inputs` and `outputs`, its `stages` (each a `name` and a `doc`),
    the names of its `attributes` and `axes`, and `ulps`, its accuracy entry or None."""
    row = table["columns"].get(tag)
    if row is None:
        raise KeyError(f"no registered operator is tagged {tag!r}")
    return row


def _named(pattern: str, word: str) -> bool:
    """Whether `word` is the name `pattern`, or an instance of it with digits for `{r}` or `{i}`."""
    for hole in ("{r}", "{i}"):
        pre, found, post = pattern.partition(hole)
        if found:
            middle = word[len(pre):len(word) - len(post)]
            return word.startswith(pre) and word.endswith(post) and middle.isdigit()
    return pattern == word


def tags_named(word: str, table: dict) -> list[str]:
    """The tags of the operators a spec reaches with `for every word`: those of that kind and those
    with a spec name that `word` is, `conv2d` an instance of `conv{r}d`, in declaration order."""
    return [tag for tag, row in table["columns"].items()
            if word in row["kinds"] or any(_named(name, word) for name in row["names"])]


def default_ulps(tag: str, precision: str, table: dict) -> int | None:
    """The default `ulps` of the operator `tag` at `precision` (one of `PRECISIONS`): the largest
    bound counted from the correctly rounded value there, or None where no backend states one or
    the operator has no accuracy entry. Only proved bounds are theorems; the documented and
    measured ones are trusted premises of their backends (docs/TRUST_BOUNDARIES.md)."""
    if precision not in PRECISIONS:
        raise ValueError(f"no precision {precision!r}: use one of {', '.join(PRECISIONS)}")
    entry = columns(tag, table)["ulps"]
    return None if entry is None else entry["default"][precision]
