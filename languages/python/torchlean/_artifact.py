"""Lower a capture's internal nodes to a typed TorchLean artifact, for the PyTorch and JAX captures.

`lower(nodes, input_ids, output_ids, table)` returns the artifact, the `[step, output]` reference of
each node's value, and for each step the node it comes from. `table` is Lean's op table for the
capture's checker, as `op_table(checker)` returns it: the format name, the record version, the JSON
of each dtype, the codec codes (including those of the bitcast words and of the cast sources) and
the typed form of every pointwise operator.

A node is an input, a constant, a custom node (a conversion, a bitcast, a call or a registered
operator record), an `indices` node, a pointwise operator of the table, an operator of the
capture vocabulary that `_project` names, or a `result` node. A `result` node selects result
`output` of the registered operator node it reads, as a reference `[step, output]` into that
node's steps. So an operator with several results is a single step, and an index result is the
operator's index written in the node's integer type by one `encodeIndex` step. Every other node's
value is read from its own steps.

A node may carry ``names``, the names its frontend gives it (``names``): its layer paths, the
functions it was computed in, the ``let`` names of its values, its phase and its role. Every step a
node's block writes gets the node's names, and an artifact with a named step gets the sidecar
``"names"`` (``TorchLean.IR.Names``); one without any keeps the format it had before.

A step's scalar is the DType JSON of the binary format it runs at when one of its ports carries
values (`Program.Node.ports`), and null otherwise. The record of an operator that is generic in its
element type ends with an `element` field, which is "scalar" at a binary format. At Booleans or an
integer type the field holds that element type, and Lean decides whether it supports the operator
there when `Artifact.load` checks every step again. An operator whose record `_project` writes
without an `element` field, and so only at binary formats (`reduce`, `mean`, `abs`, `exp`,
`logSoftmax`, ...), is rejected here at Booleans or an integer type with that reason, since Lean's
decoder has no form of it there.

Every tensor of a capture is a `Words`, its bytes as `_bytes` encodes them once, and a constant
step holds the `Words` of its tensor. `dumps` writes a capture document's JSON with each tensor an
entry of its safetensors file (`Tensors`, version 2) or an array of words (version 1), and
`loads`, `read_document` and `write_document` read and write the files.

Every operator record is written by the functions of `_ops`, generated from Lean's op schema. A
reduction, mean, contraction, matrix product, pool or cumulative scan leaves its order to the
default of its binder, the left fold (`Tensor.ReduceOrder.leftFold`): PyTorch, JAX, ONNX and
StableHLO fix no order for these.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import struct
import sys
from typing import Any, Callable

from . import _ops, _table

# The 8-bit formats of FloatLib's catalog (FloatFormat.e5m2, e4m3, e4m3fnuz, e5m2fnuz), by their
# NumPy (ml_dtypes) and PyTorch names: exponent and fraction widths, bias and the encoding of the
# exceptional values. ``float8_e8m0fnu`` has no sign bit and no fraction, which no IR binary
# descriptor holds.
_FLOAT8 = {'float8_e5m2': (5, 2, 15, 'ieee'), 'float8_e4m3fn': (4, 3, 7, 'finiteMaxNaN'),
           'float8_e4m3fnuz': (4, 3, 8, 'finiteUnsignedZero'),
           'float8_e5m2fnuz': (5, 2, 16, 'finiteUnsignedZero')}

Refuse = Callable[[str], str]

# The version of the names sidecar, `TorchLean.IR.Names.formatVersion`, and the phases and roles a
# step may have (`Names.Phase`, `Names.Role`).
NAMES_VERSION = 1
PHASES = ('forward', 'backward')
ROLES = ('params', 'buffers', 'constants')


def names(paths=(), calls=(), lets=(), phase: str | None = None,
          role: str | None = None) -> dict | None:
    """The names of a node (`TorchLean.IR.Names.Entry`): its layer paths, each a list of segments,
    the functions it was computed in and the `let` names of its values, innermost first, its phase
    and its role. None when it has no name, so a missing name stays absent."""
    entry: dict[str, Any] = {}
    paths = [[str(part) for part in path] for path in paths if path]
    if paths:
        entry['paths'] = paths
    if calls:
        entry['calls'] = [str(call) for call in calls]
    if lets:
        entry['let'] = [str(name) for name in lets]
    if phase is not None:
        if phase not in PHASES:
            raise ValueError(f'names: unknown phase {phase}')
        entry['phase'] = phase
    if role is not None:
        if role not in ROLES:
            raise ValueError(f'names: unknown role {role}')
        entry['role'] = role
    return entry or None


def names_sidecar(entries: list) -> dict | None:
    """The sidecar of the names of an artifact's steps, one entry or None per step, as Lean's
    `Names.ofJson` reads it: parallel columns of paths, calls, `let` names, phases and roles. None
    when no step has a name."""
    if not any(entries):
        return None
    rows = [entry or {} for entry in entries]
    return {'version': NAMES_VERSION, 'paths': [row.get('paths', []) for row in rows],
            'calls': [row.get('calls', []) for row in rows],
            'let': [row.get('let', []) for row in rows],
            'phase': [row.get('phase') for row in rows], 'role': [row.get('role') for row in rows]}


def _integer(dtype: Any) -> tuple[bool, int] | None:
    """The signedness and width of an integer element type of positive width, else None."""
    if isinstance(dtype, dict) and dtype.get('kind') == 'integer':
        width = dtype.get('width')
        if isinstance(width, int) and width > 0:
            return bool(dtype.get('signed')), width
    return None


def _binary(dtype: Any, table: dict) -> dict | None:
    """The DType JSON of a binary format, named in `table` or given as its own JSON, else None."""
    if isinstance(dtype, str):
        value = table['dtypes'].get(dtype)
        return dict(value) if isinstance(value, dict) and value.get('kind') == 'binary' else None
    if isinstance(dtype, dict) and dtype.get('kind') == 'binary':
        return dict(dtype)
    return None


def _float8(name: str) -> dict | None:
    """The binary descriptor of the float8 format `name` of `_FLOAT8`, else None."""
    if name not in _FLOAT8:
        return None
    exponent, fraction, bias, encoding = _FLOAT8[name]
    return dict(kind='binary', exponent_bits=exponent, fraction_bits=fraction, bias=bias,
                encoding=encoding)


# The safetensors dtype of each element type a frontend names (NumPy, ml_dtypes and PyTorch names),
# for the header of a tensors file (`Words.kind`). The words of an element type without one are
# written at the unsigned dtype of their width (`_UNSIGNED`).
_SAFETENSORS = {'bool': 'BOOL', 'float16': 'F16', 'bfloat16': 'BF16', 'float32': 'F32',
                'float64': 'F64', 'int8': 'I8', 'int16': 'I16', 'int32': 'I32', 'int64': 'I64',
                'uint8': 'U8', 'uint16': 'U16', 'uint32': 'U32', 'uint64': 'U64',
                'float8_e5m2': 'F8_E5M2', 'float8_e4m3fn': 'F8_E4M3',
                'float8_e4m3fnuz': 'F8_E4M3FNUZ', 'float8_e5m2fnuz': 'F8_E5M2FNUZ',
                'float8_e8m0fnu': 'F8_E8M0'}

# The bytes of one word of each safetensors dtype a tensors file may hold, Lean's
# `IR.wordBytes?`: the bytes of its element.
_WORD_BYTES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'F8_E5M2': 1, 'F8_E4M3': 1, 'F8_E8M0': 1,
               'F8_E4M3FNUZ': 1, 'F8_E5M2FNUZ': 1, 'I16': 2, 'U16': 2, 'F16': 2, 'BF16': 2,
               'I32': 4, 'U32': 4, 'F32': 4, 'F64': 8, 'I64': 8, 'U64': 8}

# The unsigned safetensors dtype of each word width, and the `struct` code of its words.
_UNSIGNED = {1: 'U8', 2: 'U16', 4: 'U32', 8: 'U64'}
_CODES = {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}


class Words:
    """The words of a tensor, each element's bit pattern as an unsigned word, held as little-endian
    bytes: `width` bytes per word, in row-major order (`_bytes`). A capture keeps every tensor in
    this form. A document's JSON gives each one either as the array of its words or as the name of
    an entry of the safetensors file beside it whose bytes are these (`dumps`), and Lean reads both
    (`IR.Tensors.words`). `kind` is the entry's safetensors dtype, the element type's own where it
    has one (so other tools read the file as the tensor it is) and else the unsigned dtype of the
    width, and `shape` the entry's shape. A `Words` is an immutable sequence of its words, so a copy
    of a document shares it; it compares equal to another of the same bytes and width, and to the
    list of its words."""

    __slots__ = ('data', 'width', 'kind', 'shape')

    def __init__(self, data: bytes, width: int, kind: str | None = None,
                 shape: list[int] | None = None):
        if width not in _UNSIGNED or len(data) % width:
            raise ValueError(f'{len(data)} bytes are no words of {width} bytes')
        self.data, self.width = bytes(data), int(width)
        count = len(self.data) // self.width
        if kind not in _WORD_BYTES or _WORD_BYTES[kind] != width or shape is None or \
                _size([int(n) for n in shape]) != count:
            kind, shape = _UNSIGNED[width], [count]
        self.kind, self.shape = kind, [int(n) for n in shape]

    def __len__(self) -> int:
        return len(self.data) // self.width

    def at(self, shape: list[int]) -> 'Words':
        """These words as a tensor of `shape`, the shape its document declares: a constant's port,
        or a tensor's own. Lean refuses an entry of another shape (`IR.holds`)."""
        return self if self.shape == shape else Words(self.data, self.width, self.kind, shape)

    def tolist(self) -> list[int]:
        """The words, as Python integers."""
        return list(struct.unpack_from(f'<{len(self)}{_CODES[self.width]}', self.data))

    def __getitem__(self, index: int | slice) -> int | list[int]:
        """Word `index`, or the list of the words of a slice."""
        if isinstance(index, slice):
            return self.tolist()[index]
        count = len(self)
        if not -count <= index < count:
            raise IndexError('word index out of range')
        start = (index % count) * self.width
        return int.from_bytes(self.data[start:start + self.width], 'little')

    def __iter__(self):
        return iter(self.tolist())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Words):
            return self.width == other.width and self.data == other.data
        if isinstance(other, list):
            return self.tolist() == other
        return NotImplemented

    __hash__ = None

    def __copy__(self) -> 'Words':
        return self

    def __deepcopy__(self, memo: dict) -> 'Words':
        return self

    def __repr__(self) -> str:
        return f'Words({len(self)} words of {self.width} bytes)'


def _bytes(value: Any) -> Words:
    """The words of the tensor `value`, a PyTorch tensor or an array NumPy reads (a NumPy or JAX
    array), as `Words`: each element's bit pattern in its element type's width, little-endian, in
    row-major order. A Boolean is 0 or 1 even where its byte holds another nonzero value, and a
    complex element is its real and imaginary parts, the paired-real form of the importers. This is
    the one encoder of the tensors of the captures and of `torchlean.state`."""
    shape = [int(n) for n in value.shape]
    if hasattr(value, 'untyped_storage'):
        import ctypes
        import torch
        flat = value.detach().cpu()
        if flat.is_complex():
            flat = torch.view_as_real(flat.resolve_conj())
            shape = shape + [2]
        name = str(flat.dtype).removeprefix('torch.')
        # The imaginary part of a conjugate, and a negated view, hold PyTorch's negative bit,
        # which `view` to another dtype rejects until it is resolved.
        flat = flat.resolve_neg().contiguous().reshape(-1)
        if flat.dtype == torch.bool:
            flat = flat.to(torch.uint8)
        width = flat.element_size()
        if sys.byteorder == 'big' and width > 1:
            flat = flat.view(torch.uint8).reshape(-1, width).flip(1).contiguous()
        # The bytes of the contiguous tensor, read without NumPy.
        data = ctypes.string_at(flat.data_ptr(), flat.numel() * flat.element_size()) \
            if flat.numel() else b''
        return Words(data, width, _SAFETENSORS.get(name), shape)
    import numpy as np
    array = np.asarray(value)
    if array.dtype.kind == 'c':
        array = array.view(np.dtype(f'{array.dtype.byteorder}f{array.dtype.itemsize // 2}'))
        array = array.reshape(shape + [2])
        shape = shape + [2]
    name = array.dtype.name
    if array.dtype.kind == 'b':
        array = array.astype(np.uint8)
    width = array.dtype.itemsize
    if width > 1 and (array.dtype.byteorder == '>' or
                      array.dtype.byteorder == '=' and sys.byteorder == 'big'):
        array = array.astype(array.dtype.newbyteorder('<'))
    array = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return Words(array.tobytes(), width, _SAFETENSORS.get(name), shape)


def _width(dtype: Any, table: dict) -> int | None:
    """The bytes of a word of the element type `dtype`: its width in whole bytes, one for a Boolean,
    and None for a type without words."""
    if dtype == 'bool':
        return 1
    bits = _bit_width(dtype, table)
    return None if bits is None else (bits + 7) // 8


def _zeros(dtype: Any, count: int, table: dict) -> Words | list[int]:
    """The words of `count` zeros of `dtype`: word 0 is +0 in every binary format."""
    width = _width(dtype, table)
    return Words(bytes(width * count), width) if width in _UNSIGNED else [0] * count


def _indices(values: list) -> Words:
    """The words of the components of index tuples, eight bytes each, as Lean's index ports read
    them."""
    return Words(struct.pack(f'<{len(values)}Q', *(int(v) for v in values)), 8)


def _flags(values: list) -> Words:
    """The words of Booleans, one byte each."""
    return Words(bytes(1 if v else 0 for v in values), 1, 'BOOL', [len(values)])


#: The version of the capture documents `dumps` writes with a tensors file, Lean's
#: `IR.documentVersion`. A document without `"version"` is of version 1, whose tensors are arrays of
#: words.
DOCUMENT_VERSION = 2


class Tensors:
    """The tensors of one capture document beside its JSON: one entry of a safetensors file per
    distinct tensor, named in the order `dumps` meets them (`t0`, `t1`, ...). Two equal tensors
    (the same bytes, dtype and shape) are one entry."""

    def __init__(self):
        self.entries: list[tuple[str, Words]] = []
        self.named: dict[tuple, str] = {}

    def name(self, words: Words) -> str:
        """The entry of `words`, added if it is new."""
        key = (words.kind, tuple(words.shape), words.data)
        name = self.named.get(key)
        if name is None:
            name = self.named[key] = f't{len(self.entries)}'
            self.entries.append((name, words))
        return name

    def file(self) -> bytes:
        """The safetensors file of the entries: the header length, the header (each entry's dtype,
        shape and data offsets, in order, padded with spaces to a multiple of 8 bytes, as the
        `safetensors` crate writes it), then the entries' bytes one after another."""
        header, offset = {}, 0
        for name, words in self.entries:
            header[name] = {'dtype': words.kind, 'shape': words.shape,
                            'data_offsets': [offset, offset + len(words.data)]}
            offset += len(words.data)
        text = json.dumps(header, separators=(',', ':')).encode()
        text += b' ' * (-len(text) % 8)
        return b''.join([struct.pack('<Q', len(text)), text,
                         *(words.data for _, words in self.entries)])


def _word_list(value: Any) -> Any:
    if isinstance(value, Words):
        return value.tolist()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def dumps(document: Any, tensors: Tensors | None = None, file: str | None = None,
          **options: Any) -> str:
    """The JSON text of a capture document. With `tensors`, each tensor's words name their entry
    there, and the document is of version `DOCUMENT_VERSION` with `"tensors": file`, the name of
    its safetensors file beside it (`Tensors.file`); without, every tensor's words are an array,
    the form of version 1, which every version reads and a Lean export embeds. `options` go to
    `json.dumps`. A value JSON lacks raises ValueError or TypeError."""
    options = dict(ensure_ascii=False, allow_nan=False) | options
    if tensors is None:
        return json.dumps(document, default=_word_list, **options)

    def entry(value: Any) -> Any:
        if isinstance(value, Words):
            return tensors.name(value)
        raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')

    if 'tensors' in document:
        raise ValueError(f'the document names the tensors file {document["tensors"]!r} and holds '
                         'no tensors of its own: read it with read_document')
    marked = {'version': DOCUMENT_VERSION, 'tensors': file, **document}
    return json.dumps(marked, default=entry, **options)


def encode(document: Any, file: str | None) -> tuple[bytes, bytes | None]:
    """The UTF-8 text of the JSON of a capture document, ending in a newline, and with `file` the
    bytes of its tensors file of that name (`dumps`, `Tensors.file`); without, None and every
    tensor an array of words. A value JSON lacks, or text with no UTF-8 form (a lone surrogate),
    raises ValueError or TypeError."""
    tensors = None if file is None else Tensors()
    text = (dumps(document, tensors, file) + '\n').encode('utf-8')
    return text, None if tensors is None else tensors.file()


def loads(text: str | bytes, tensors: bytes | None = None) -> Any:
    """The capture document of the JSON `text`, as a capture holds it: where the document names a
    tensors file, `tensors` are its bytes, and each tensor named by an entry becomes its `Words`
    (the bits of a tensor object, a constant of an artifact, at any depth), the document then
    without its `"version"` and `"tensors"`. A document that names a tensors file needs its
    bytes."""
    document = json.loads(text)
    if not isinstance(document, dict) or 'tensors' not in document:
        return document
    if tensors is None:
        raise ValueError(f'the document names the tensors file {document["tensors"]!r}; '
                         'give its bytes')
    (size,) = struct.unpack_from('<Q', tensors)
    header = json.loads(tensors[8:8 + size])
    data = memoryview(tensors)[8 + size:]
    entries = {}
    for name, info in header.items():
        if name != '__metadata__':
            start, stop = info['data_offsets']
            entries[name] = Words(data[start:stop], _WORD_BYTES[info['dtype']], info['dtype'],
                                  info['shape'])
    document.pop('tensors')
    document.pop('version', None)

    def walk(value: Any) -> Any:
        if isinstance(value, list):
            return [walk(item) for item in value]
        if not isinstance(value, dict):
            return value
        value = {key: walk(item) for key, item in value.items()}
        if isinstance(value.get('bits'), str) and 'dtype' in value:
            value['bits'] = entries[value['bits']]
        if isinstance(value.get('constants'), list) and 'nodes' in value:
            value['constants'] = [entries[c] if isinstance(c, str) else c
                                  for c in value['constants']]
        return value

    return walk(document)


def write_document(document: Any, path: str | Path, *, tensors: bool = True) -> list[Path]:
    """Write the capture document `document` to `path`, a `.json` file, and return the files
    written. With `tensors`, the document is of version 2 and its tensors are entries of
    `path` with the suffix `.safetensors`, beside it; without, one file holds every tensor as an
    array of words (version 1). Neither file may exist."""
    path = Path(path)
    beside = path.with_suffix('.safetensors')
    text, data = encode(document, beside.name if tensors else None)
    files = [path] + ([beside] if tensors else [])
    existing = [str(file) for file in files if file.exists()]
    if existing:
        raise FileExistsError(f'refusing to replace {", ".join(existing)}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(text)
    if data is not None:
        with beside.open('xb') as handle:
            handle.write(data)
    return files


def read_document(path: str | Path) -> Any:
    """The capture document at `path` and, where it names one, the tensors file beside it, as a
    capture holds it (`loads`). Every version reads."""
    path = Path(path)
    text = path.read_bytes()
    document = json.loads(text)
    name = document.get('tensors') if isinstance(document, dict) else None
    if name is None:
        return document
    if not isinstance(name, str) or Path(name).name != name or name in ('', '.', '..'):
        raise ValueError(f'{path}: the tensors file {name!r} is not a file name')
    return loads(text, (path.parent / name).read_bytes())


def _name(dtype: Any) -> str | None:
    """The op table's name of an element type: a name as given, an integer type by its width."""
    if isinstance(dtype, str):
        return dtype
    integer = _integer(dtype)
    if integer is not None:
        return f"{'int' if integer[0] else 'uint'}{integer[1]}"
    return None


def _describe(dtype: Any) -> str:
    if isinstance(dtype, dict) and dtype.get('kind') == 'integer':
        width = dtype.get('width')
        if width is None:
            return 'Int' if dtype.get('signed') else 'Nat'
        return f"{'int' if dtype.get('signed') else 'uint'}{width}"
    return str(dtype)


def _element(dtype: Any, table: dict) -> Any:
    """The element of a record at `dtype`: Booleans, an integer type, the scalar, or None."""
    if dtype == 'bool':
        return 'bool'
    integer = _integer(dtype)
    if integer is not None:
        return {'integer': {'signed': integer[0], 'width': integer[1]}}
    if _binary(dtype, table) is not None:
        return 'scalar'
    return None


def _port(dtype: Any, shape: list[int], table: dict) -> dict | None:
    """The port of a value of element type `dtype` at `shape` (`Program.Typed.ofDType?`)."""
    if dtype == 'bool':
        return {'bool': list(shape)}
    integer = _integer(dtype)
    if integer is not None:
        return {'integer': {'shape': list(shape), 'signed': integer[0], 'width': integer[1]}}
    if _binary(dtype, table) is not None:
        return {'value': list(shape)}
    return None


def _port_shape(port: dict) -> list[int]:
    """The shape of the entries of a port, at an index port with the components of a tuple last."""
    ((sort, shape),) = port.items()
    if sort == 'index':
        return [*shape['shape'], len(shape['bounds'])]
    return list(shape['shape'] if sort == 'integer' else shape)


def _carries(port: dict) -> bool:
    """Whether a port carries its step's scalar: a value, frozen or detached port."""
    return any(key in port for key in ('value', 'frozen', 'detached'))


def _op(record: dict, inputs: list) -> dict:
    return {'op': {'inputs': [list(r) for r in inputs], 'record': record}}


def _size(shape: list[int]) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def _axis(a: Any, rank: int) -> int:
    """Axis `a` of a shape of rank `rank`, a negative axis counted from the last one."""
    a = int(a)
    return a + rank if -rank <= a < 0 else a


def _dims(name: str, shape: list[int], dims: list) -> list[int]:
    """`IR.dimsOf`: distinct dimensions of `shape`, negative ones counted from the end."""
    given = [int(a) for a in dims]
    dims = [_axis(a, len(shape)) for a in given]
    if any(a < 0 or a >= len(shape) for a in dims) or len(set(dims)) != len(dims):
        raise NotImplementedError(f'{name}: dimensions {given} are not distinct dimensions of '
                                  f'{list(shape)}')
    return dims


def _dim(name: str, shape: list[int], dim: Any) -> int:
    return _dims(name, shape, [dim])[0]


def _matmul(a: list[int], b: list[int], out: list[int]) -> tuple[dict, list[int]]:
    """The record of `Op.matmul` on operands of shapes `a` and `b` whose result has shape `out`,
    and the shape of the result it gives.

    An operand of rank one is a vector, the matrix extents are the operands' last axes, and the
    batch is what `out` has before its matrix axes. The result's shape comes from the framework's
    shape rule (PyTorch's, NumPy's or ONNX's), so the record is read off the shapes rather than
    inferred: Lean's decoder checks that both operand batches broadcast to the batch
    (`Op.decode`), and `TorchLeanTest.IR.Matmul` checks the result shapes against Lean's rule
    `IR.inferMatmulOutShape`. A batch larger than the operand batches' broadcast (`[3]` for two
    empty batches) passes the decoder's check and repeats the product, so a batch other than the
    broadcast of the operand batches is rejected here.
    """
    if not a or not b:
        raise NotImplementedError(f'matmul: expected non-scalar inputs, got {a} and {b}')
    lv, rv = len(a) == 1, len(b) == 1
    rows, inner, cols = 1 if lv else a[-2], a[-1], 1 if rv else b[-1]
    if b[0 if rv else -2] != inner:
        raise NotImplementedError(f'matmul: inner dims mismatch: {inner} vs {b[0 if rv else -2]}')
    matrix = ([] if lv else [rows]) + ([] if rv else [cols])
    batch = list(out[:max(len(out) - len(matrix), 0)])
    left, right = list(a[:-2]), list(b[:-2])
    rank = max(len(left), len(right))
    pairs = list(zip([1] * (rank - len(left)) + left, [1] * (rank - len(right)) + right))
    if all(m == n or 1 in (m, n) for m, n in pairs) and \
            batch != [n if m == 1 else m for m, n in pairs]:
        raise NotImplementedError(f'matmul: the result batch {batch} is not the broadcast of the '
                                  f'operand batches {left} and {right}')
    return (_ops.matmul(batchA=a[:-2], batchB=b[:-2], batch=batch, m=rows, n=inner, p=cols, lv=lv,
                        rv=rv), batch + matrix)


# `Random.splitmix64 0`, Vigna's first SplitMix64 output; `TorchLeanTest.Models.Trees` checks it.
_SPLITMIX64_ZERO = 0xe220a8397b1dcdaf


def _random_key(position: int, counter_count: int) -> int:
    # The key of the RNG node at capture position j: splitmix64(0) + j * 2 ** 32 modulo 2 ** 64.
    # The node reads the counters key + t for t < counter_count, one per entry for
    # Op.rand and Op.bernoulli and two per entry for Op.randn. Nodes reading at most
    # 2 ** 32 counters at positions below 2 ** 32 therefore read disjoint counters, though not
    # always distinct values: the reduction modulo 2 ** 32 and the rounding can repeat one.
    # Running the artifact again repeats its draws, and editing the graph can move a node and
    # change them.
    if position < 0 or counter_count < 0:
        raise ValueError('an RNG node position and counter count are nonnegative')
    if position >= 2 ** 32 or counter_count > 2 ** 32:
        raise NotImplementedError('an RNG node at or beyond position 2 ** 32 or reading more '
                                  'than 2 ** 32 counters')
    return (_SPLITMIX64_ZERO + position * 2 ** 32) % 2 ** 64


# The capture vocabulary's operators of one shape: the kind and its tag.
_UNARY = {'abs': 'abs', 'inv': 'reciprocal', 'relu': 'relu', 'tanh': 'tanh',
          'sigmoid': 'sigmoid', 'exp': 'exp', 'log': 'log', 'sin': 'sin', 'cos': 'cos',
          'silu': 'silu', 'detach': 'detach'}
_BINARY = {'add': 'add', 'sub': 'sub', 'mul_elem': 'mul', 'max_elem': 'maximum',
           'min_elem': 'minimum'}
_ALONG = {'log_softmax': 'logSoftmax', 'cumsum': 'cumsum', 'cumprod': 'cumprod',
          'cummax': 'cummax', 'cummin': 'cummin'}

# The kinds `_project` names. They win over a pointwise operator of the same name.
_PROJECTED = frozenset(_UNARY) | frozenset(_BINARY) | frozenset(_ALONG) | frozenset({
    'sqrt', 'contract', 'reshape', 'broadcast', 'permute', 'slice', 'pad', 'cat', 'flip', 'gather',
    'scatter', 'reduce', 'mean', 'matmul', 'linear', 'softmax', 'sort', 'layer_norm', 'batch_norm',
    'top_k_mask', 'topk', 'conv', 'max_pool', 'avg_pool', 'leaky_relu', 'elu', 'softplus'})


def _words(node: dict, name: str, refuse: Refuse) -> Words | list[int]:
    words = node.get(f'{name}_bits')
    if isinstance(words, Words):
        return words
    if not isinstance(words, list):
        raise NotImplementedError(refuse(f'no {name} payload'))
    return [int(w) for w in words]


def _contract(node: dict, s: list[int], t: list[int], out: list[int], refuse: Refuse,
              located: Refuse) -> tuple:
    """The batch axes, the other axes of `s`, then the other axes of `t`, as `Shape.contract`
    computes them."""
    dims = [[_axis(a, len(s)), _axis(b, len(t))] for a, b in node.get('dims', [])]
    batch = [[_axis(a, len(s)), _axis(b, len(t))] for a, b in node.get('batch_dims', [])]
    pairs = batch + dims
    lefts, rights = [a for a, _ in pairs], [b for _, b in pairs]
    if (any(not 0 <= a < len(s) for a in lefts) or any(not 0 <= b < len(t) for b in rights)
            or len(set(lefts)) != len(lefts) or len(set(rights)) != len(rights)
            or any(s[a] != t[b] for a, b in pairs)):
        raise NotImplementedError(located(f'contract: pairs {dims} and batch pairs {batch} are '
                                          f'not valid for {s} and {t}'))
    shape = ([s[a] for a, _ in batch] + [e for a, e in enumerate(s) if a not in lefts]
             + [e for b, e in enumerate(t) if b not in rights])
    if shape != out:
        raise NotImplementedError(refuse(f'the contracted shape is not the declared {out}'))
    return (_ops.contract(s=s, t=t, dims=dims, batchDims=batch),
            [('parent', 0, s), ('parent', 1, t)], 0, shape)


def _project(node: dict, hints: list, refuse: Refuse, located: Refuse, table: dict) -> tuple:
    """The registered operator of a node of the capture vocabulary with parent shapes `hints`, as
    (record, feeds, keep, out). A feed is ('parent', j, shape) or ('const', port, words)."""
    kind, out = node['kind'], list(node['shape'])
    ps = [list(h) for h in hints]
    codes = table['codes']
    # The element of a generalized operator: the node's element, "scalar" at a binary format.
    e = _element(node.get('dtype'), table)

    def parents(count: int) -> None:
        if len(ps) != count:
            raise NotImplementedError(refuse('unsupported node'))

    if kind in _UNARY:
        parents(1)
        return _ops.record(_UNARY[kind], s=out), [('parent', 0, out)], 0, out
    if kind == 'sqrt':
        # IEEE squareRoot, the codec's `Op.sqrt unclamped`.
        parents(1)
        return (_ops.sqrt(s=out, policy=codes['sqrt']['unclamped']), [('parent', 0, out)], 0,
                out)
    if kind in _BINARY:
        parents(2)
        if e == 'bool':
            # The arithmetic operators take a numeric element (`Op.Element.numeric?`).
            raise NotImplementedError(refuse(f'{_BINARY[kind]} has no Boolean form in the IR'))
        return (_ops.record(_BINARY[kind], s=out, e=e), [('parent', 0, out), ('parent', 1, out)],
                0, out)
    if kind == 'contract':
        parents(2)
        return _contract(node, ps[0], ps[1], out, refuse, located)
    if kind == 'reshape':
        parents(1)
        if _size(ps[0]) != _size(out):
            raise NotImplementedError(refuse(f'reshape: {ps[0]} has {_size(ps[0])} entries, '
                                             f'{out} has {_size(out)}'))
        return _ops.reshape(s=ps[0], t=out, e=e), [('parent', 0, ps[0])], 0, out
    if kind == 'broadcast':
        parents(1)
        dims = [_axis(a, len(out)) for a in node['dims']]
        return (_ops.broadcast(s=ps[0], t=out, dims=dims, e=e), [('parent', 0, ps[0])], 0,
                out)
    if kind == 'permute':
        parents(1)
        dims = [_axis(a, len(ps[0])) for a in node['dims']]
        if sorted(dims) != list(range(len(ps[0]))):
            raise NotImplementedError(refuse(f'permute: invalid permutation {dims} for shape '
                                             f'{ps[0]}'))
        permuted = [ps[0][a] for a in dims]
        return (_ops.permute(s=ps[0], perm=dims, out=permuted, e=e), [('parent', 0, ps[0])], 0,
                permuted)
    if kind == 'slice':
        parents(1)
        dims = _dims('slice', ps[0], node['dims'])
        starts, stops, steps = ([int(a) for a in node[key]] for key in ('starts', 'stops', 'steps'))
        return (_ops.slice(s=ps[0], dims=dims, starts=starts, stops=stops, steps=steps, e=e),
                [('parent', 0, ps[0])], 0, out)
    if kind == 'pad':
        # The second parent is the scalar padding value.
        parents(2)
        s = ps[0]
        low, high, interior = ([int(a) for a in node[key]] for key in ('low', 'high', 'interior'))
        for values in (low, high, interior):
            if len(values) != len(s):
                raise NotImplementedError(located(f'pad: expected {len(s)} values, one per '
                                                  f'dimension of {s}, got {values}'))
        padded = [lo + hi + n + max(n - 1, 0) * k for lo, hi, n, k in zip(low, high, s, interior)]
        if padded != out:
            raise NotImplementedError(refuse(f'the padded shape is not the declared {out}'))
        return (_ops.pad(s=s, low=low, high=high, interior=interior, e=e),
                [('parent', 0, s), ('parent', 1, [])], 0, out)
    if kind == 'cat':
        if not ps:
            raise NotImplementedError(refuse('unsupported node'))
        dim = _dim('cat', ps[0], node['dim'])
        sizes = [p[dim] if dim < len(p) else 0 for p in ps]
        feeds = [('parent', j, ps[0][:dim] + [sizes[j]] + ps[0][dim + 1:]) for j in range(len(ps))]
        return _ops.cat(s=ps[0], dim=dim, sizes=sizes, e=e), feeds, 0, out
    if kind == 'flip':
        parents(1)
        dims = _dims('flip', ps[0], node['dims'])
        return _ops.flip(s=ps[0], dims=dims, e=e), [('parent', 0, ps[0])], 0, out
    if kind == 'gather':
        parents(1)
        s = ps[0]
        dims = _dims('gather', s, node['dims'])
        index = node['indices']
        t = [int(a) for a in index['shape']]
        batch = [[_axis(a, len(s)), _axis(b, len(t))] for a, b in node.get('batch_dims', [])]
        port = {'index': {'bounds': [s[a] for a in dims], 'shape': t}}
        return (_ops.gather(s=s, t=t, dims=dims, batchDims=batch, e=e),
                [('parent', 0, s), ('const', port, _indices(index['values']))], 0, out)
    if kind == 'scatter':
        parents(2)
        s = ps[0]
        rule = node.get('reduce')
        if rule not in codes['scatter']:
            raise NotImplementedError(refuse('unsupported node'))
        dims = _dims('scatter', s, node['dims'])
        index = node['indices']
        t = [int(a) for a in index['shape']]
        port = {'index': {'bounds': [s[a] for a in dims], 'shape': t}}
        return (_ops.scatter(s=s, t=t, reduce=codes['scatter'][rule], dims=dims, e=e),
                [('parent', 0, s), ('const', port, _indices(index['values'])),
                 ('parent', 1, ps[1])], 0, out)
    if kind == 'reduce':
        parents(1)
        s = ps[0]
        op = node.get('op')
        if op not in codes['reduce']:
            raise NotImplementedError(refuse('unsupported node'))
        dims = _dims('reduce', s, node['dims'])
        if op in ('max', 'min') and any(s[a] == 0 for a in dims):
            raise NotImplementedError(refuse(f'reduce: {op} over an empty dimension'))
        return (_ops.reduce(s=s, op=codes['reduce'][op], dims=dims, keepdim=bool(node['keepdim'])),
                [('parent', 0, s)], 0, out)
    if kind == 'mean':
        parents(1)
        s = ps[0]
        dims = _dims('mean', s, node['dims'])
        if _size([s[a] for a in dims]) == 0 and _size(out) != 0:
            # The IR mean divides an empty sum by one, where 0 / 0 is NaN.
            raise NotImplementedError(refuse('a mean over an empty fiber is refused: PyTorch and '
                                             'JAX return NaN, the IR mean divides the empty sum '
                                             'by one'))
        return (_ops.mean(s=s, dims=dims, keepdim=bool(node['keepdim'])), [('parent', 0, s)], 0,
                out)
    if kind == 'matmul':
        parents(2)
        record, shape = _matmul(ps[0], ps[1], out)
        return record, [('parent', 0, ps[0]), ('parent', 1, ps[1])], 0, shape
    if kind == 'linear':
        # The weight is the second parent and the bias the third, or zero words of the payload
        # where the node has none.
        bias = 'bias_bits' not in node
        parents(2 + bias)
        s = ps[0]
        if not s:
            raise NotImplementedError(refuse('unsupported lowering (a linear node of a scalar '
                                             'input)'))
        lead, in_dim = s[:-1], s[-1]
        out_dim = out[-1] if out else 0
        dtype = node['dtype']
        return (_ops.linear(lead=lead, inDim=in_dim, outDim=out_dim),
                [('parent', 1, [out_dim, in_dim]),
                 ('parent', 2, [out_dim]) if bias else
                 ('const', _port(dtype, [out_dim], table), _words(node, 'bias', refuse)),
                 ('parent', 0, s)], 0, lead + [out_dim])
    if kind == 'softmax':
        parents(1)
        s = ps[0]
        dim = _dim('softmax', s, node['dim'])
        mask = node.get('mask')
        if mask is None:
            return _ops.softmax(s=s, dim=dim), [('parent', 0, s)], 0, s
        shape, allowed = [int(e) for e in mask['shape']], list(mask['allowed'])
        if shape != s:
            raise NotImplementedError(located(f'hard mask: expected shape {s}, but the payload '
                                              f'has shape {shape}'))
        if len(allowed) != _size(s):
            raise NotImplementedError(located(f'hard mask: shape {s} requires {_size(s)} entries, '
                                              f'but the payload contains {len(allowed)}'))
        return (_ops.maskedSoftmax(s=s, dim=dim),
                [('parent', 0, s), ('const', {'bool': s}, _flags(allowed))], 0, s)
    if kind in _ALONG or kind == 'sort':
        parents(1)
        s = ps[0]
        dim = _dim(kind, s, node['dim'])
        extra = {'descending': bool(node['descending']), 'e': e} if kind == 'sort' else {}
        record = _ops.record(_ALONG.get(kind, 'sort'), s=s, dim=dim, **extra)
        return record, [('parent', 0, s)], 0, s
    if kind == 'layer_norm':
        # gamma and beta are the payload, or the next parents where they are not known at
        # capture, gamma first.
        operands = [name for name in ('gamma', 'beta') if f'{name}_bits' not in node]
        parents(1 + len(operands))
        s = ps[0]
        dims = _dims('layer_norm', s, node['dims'])
        # The normalized axes are a nonempty trailing run, lead the axes before them. Every
        # extent is allowed.
        axis = dims[0] if dims else len(s)
        lead, normalized = s[:axis], s[axis:]
        if not dims or dims != list(range(axis, len(s))):
            raise NotImplementedError(refuse('unsupported lowering (a layer norm other than over '
                                             'trailing axes)'))
        dtype = node['dtype']
        frozen = _port(dtype, [], table)
        frozen = {'frozen': frozen['value']} if frozen and 'value' in frozen else frozen
        return (_ops.layerNorm(seqLen=_size(lead), embedDim=_size(normalized), lead=lead,
                               normalized=normalized),
                [('parent', 0, s),
                 ('parent', 1, normalized) if 'gamma' in operands else
                 ('const', _port(dtype, normalized, table), _words(node, 'gamma', refuse)),
                 ('parent', len(operands), normalized) if 'beta' in operands else
                 ('const', _port(dtype, normalized, table), _words(node, 'beta', refuse)),
                 ('const', frozen, _words(node, 'eps', refuse))], 0, s)
    if kind == 'batch_norm':
        # As for layer_norm, gamma, beta, mean and var are the payload or the next parents, in
        # that order. The statistics feed frozen ports, which accept a parent's values.
        operands = [name for name in ('gamma', 'beta', 'mean', 'var')
                    if f'{name}_bits' not in node]
        parents(1 + len(operands))
        s = ps[0]
        dim = _dim('batch_norm', s, node['dim'])
        channels, dtype = s[dim], node['dtype']
        value = _port(dtype, [channels], table)
        frozen = {'frozen': [channels]} if value and 'value' in value else value
        eps = {'frozen': []} if value and 'value' in value else _port(dtype, [], table)
        def feed(name, port):
            if name in operands:
                return ('parent', 1 + operands.index(name), [channels])
            return ('const', port, _words(node, name, refuse))
        return (_ops.batchNormRunning(s=s, dim=dim),
                [('parent', 0, s), feed('gamma', value), feed('beta', value),
                 feed('mean', frozen), feed('var', frozen),
                 ('const', eps, _words(node, 'eps', refuse))], 0, s)
    if kind in ('leaky_relu', 'elu', 'softplus'):
        # Op.leakyReLU with the negative slope, Op.elu with alpha, scale and input_scale and
        # Op.softplus with beta and, at its linear tail, the threshold, the payload, as frozen
        # scalar inputs.
        parents(1)
        frozen = _port(node['dtype'], [], table)
        frozen = {'frozen': frozen['value']} if frozen and 'value' in frozen else frozen
        if kind == 'leaky_relu':
            names, record = ('slope',), _ops.leakyReLU(s=out)
        elif kind == 'elu':
            names, record = ('alpha', 'scale', 'input_scale'), _ops.elu(s=out)
        else:
            linear = 'threshold_bits' in node
            names = ('beta', 'threshold') if linear else ('beta',)
            record = _ops.softplus(s=out, tail=linear)
        return (record, [('parent', 0, out)]
                + [('const', frozen, _words(node, name, refuse)) for name in names], 0, out)
    if kind == 'top_k_mask':
        parents(1)
        s = ps[0]
        dim = _dim('top_k_mask', s, node['dim'])
        return _ops.topkMask(s=s, dim=dim, k=int(node['k'])), [('parent', 0, s)], 0, s
    if kind == 'topk':
        parents(1)
        s = ps[0]
        dim, k = _dim('topk', s, node['dim']), int(node['k'])
        if k > s[dim]:
            raise NotImplementedError(refuse(f"topk: k = {k} exceeds dimension {dim} of {s}"))
        kept = s[:dim] + [k] + s[dim + 1:]
        return (_ops.topk(s=s, dim=dim, k=k, largest=bool(node['largest'])), [('parent', 0, s)],
                0, kept)
    if kind == 'conv':
        # The kernel is the second parent, in PyTorch's and JAX's layout, output channels then each
        # group's input channels, which is `Conv.packedKernel`'s; the bias is the third, or zero
        # words of the payload where the node has none.
        bias = 'bias_bits' not in node
        parents(2 + bias)
        s = ps[0]
        r, axis = int(node['spatial_rank']), int(node['channel_axis'])
        spatial = s[axis + 1:]
        if len(spatial) != r:
            raise NotImplementedError(refuse('unsupported lowering (a conv whose spatial axes do '
                                             'not match its kernel)'))
        lead, groups = s[:axis], int(node['groups'])
        in_c, out_c = int(node['in_channels']), int(node['out_channels'])
        kernel = [int(a) for a in node['kernel']]
        if groups <= 0 or out_c % groups != 0:
            raise NotImplementedError(refuse('unsupported lowering (a conv whose groups do not '
                                             'divide its output channels)'))
        packed = [out_c, in_c // groups] + kernel
        dtype = node['dtype']
        return (_ops.conv(s=[_size(lead), in_c] + spatial, k=packed, r=r,
                          dims_input=list(range(r + 2)), dims_kernel=list(range(r + 2)),
                          stride=[int(a) for a in node['stride']],
                          padLow=[int(a) for a in node['padding']],
                          padHigh=[int(a) for a in node['padding_after']],
                          dilation=[int(a) for a in node['dilation']], groups=groups, lead=lead),
                [('parent', 1, packed), ('parent', 2, [out_c]) if bias else
                 ('const', _port(dtype, [out_c], table), _words(node, 'bias', refuse)),
                 ('parent', 0, s)], 0, out)
    if kind in ('max_pool', 'avg_pool'):
        parents(1)
        s = ps[0]
        r = int(node['spatial_rank'])
        if r <= 0 or r > len(s):
            raise NotImplementedError(refuse(f'{kind}: kernel rank {r} exceeds input rank '
                                             f'{len(s)}'))
        # The window lists every axis: the leading axes have the unit window.
        lead = len(s) - r
        padding = [0] * lead + [int(a) for a in node['padding']]
        code = codes['pool']['max' if kind == 'max_pool' else 'avg']
        return (_ops.pool(s=s, op=code, window_kernel=[1] * lead + [int(a) for a in node['kernel']],
                          window_stride=[1] * lead + [int(a) for a in node['stride']],
                          window_padLow=padding, window_padHigh=padding,
                          window_dilation=[1] * len(s), ceilMode=False),
                [('parent', 0, s)], 0, out)
    raise NotImplementedError(refuse('unsupported node'))


def _index_ports(record: dict) -> tuple[dict, dict]:
    """The index ports of a registered operator the captures record: ({input: (bounds, shape)},
    {output: (bounds, shape)})."""
    tag, fields = record['tag'], [list(f.values())[0] for f in record['fields']]
    if tag == 'embedding':
        return {1: ([fields[0]], fields[2])}, {}
    if tag in ('gather', 'scatter'):
        s, t, dims = fields[0], fields[1], fields[3] if tag == 'scatter' else fields[2]
        return {1: ([s[a] for a in dims], t)}, {}
    if tag in ('argmax', 'argmin'):
        s, dim, keep = fields[0], fields[1], fields[2]
        out = [1 if a == dim else e for a, e in enumerate(s)] if keep else s[:dim] + s[dim + 1:]
        return {}, {0: ([s[dim]], out)}
    if tag in ('sort', 'cummax', 'cummin'):
        s, dim = fields[0], fields[1]
        return {}, {1: ([s[dim]], s)}
    if tag == 'topk':
        s, dim, k = fields[0], fields[1], fields[2]
        return {}, {1: ([s[dim]], s[:dim] + [k] + s[dim + 1:])}
    return {}, {}


def _bit_width(dtype: Any, table: dict) -> int | None:
    integer = _integer(dtype)
    if integer is not None:
        return integer[1]
    binary = _binary(dtype, table)
    if binary is not None:
        return 1 + int(binary['exponent_bits']) + int(binary['fraction_bits'])
    return None


def _bitcast(source: Any, target: Any, s: list[int], table: dict) -> list | None:
    """The bitcast records from `source` to `target` at `s`, each with the type it runs at, or
    None where the widths differ or a side has no words. The codes of the sides (`Op.Word`: the
    scalar, an unsigned and a signed integer) are the table's `codes.word`."""
    width, other = _bit_width(source, table), _bit_width(target, table)
    if width is None or width != other:
        return None
    codes = table['codes']['word']

    def word(dtype: Any) -> int:
        integer = _integer(dtype)
        if integer is None:
            return codes['scalar']
        return codes['signed'] if integer[0] else codes['unsigned']

    def record(a: int, b: int) -> dict:
        return _ops.bitcast(s=s, width=width, source=a, target=b)

    if _integer(source) is not None and _integer(target) is not None:
        return [(record(word(source), word(target)), source)]
    if _binary(source, table) is not None and _integer(target) is not None:
        return [(record(codes['scalar'], word(target)), source)]
    if _integer(source) is not None and _binary(target, table) is not None:
        return [(record(word(source), codes['scalar']), target)]
    if _binary(source, table) is not None and _binary(target, table) is not None:
        # Two binary formats of one width meet at their unsigned words.
        return [(record(codes['scalar'], codes['unsigned']), source),
                (record(codes['unsigned'], codes['scalar']), target)]
    return None


def _entry(entries: list, node: dict) -> dict | None:
    """The table entry whose keyword the node carries: [key, value] matches node[key] == value,
    and a null keyword matches where the other entries' keys are absent, None or "none"."""
    keys = {entry['keyword'][0] for entry in entries if entry['keyword'] is not None}
    for entry in entries:
        keyword = entry['keyword']
        if keyword is None:
            if all(node.get(key) in (None, 'none') for key in keys):
                return entry
        elif node.get(keyword[0]) == keyword[1]:
            return entry
    return None


def _shaped(record: dict, s: list[int]) -> dict:
    """The record of a table template (Lean's `Pointwise.Template`) at the node's shape `s`: each
    `operand_shape` field is the shape `s` and every other field is kept."""
    record = copy.deepcopy(record)
    record['fields'] = [{'shape': list(s)} if field == {'operand_shape': None} else field
                        for field in record['fields']]
    return record


def _sentinel(record: dict) -> tuple[str, str]:
    """A record's tag and fields with every shape cleared. Two records that agree on it have
    ports of the same sorts."""
    fields = [{'shape': []} if 'shape' in field else field for field in record['fields']]
    return record['tag'], json.dumps(fields, sort_keys=True)


def _at_scalar(record: dict) -> bool:
    """Whether a record is at the scalar: each of its `element` fields is "scalar"."""
    return all(field['element'] == 'scalar' for field in record['fields'] if 'element' in field)


def _scalarless(table: dict) -> frozenset:
    """The sentinels of the records without a value, frozen or detached port, read off the forms
    of `table` that run at Booleans or an integer type. Such a form books each step at that type,
    so a step of it at the scalar carries no scalar."""
    found = set()
    for entries in table['pointwise'].values():
        for entry in entries:
            for results in entry['forms'].values():
                for form in results.values():
                    if _binary(form['at'], table) is not None:
                        continue
                    for item in form['steps']:
                        record = _shaped(item['record'], [])
                        if _at_scalar(record):
                            found.add(_sentinel(record))
    return frozenset(found)


def _booked(record: dict, at: Any, table: dict, scalarless: frozenset) -> dict | None:
    """The scalar of an operator step that runs at `at`: its DType JSON where the record has a
    value, frozen or detached port, else None."""
    if not _at_scalar(record) or _sentinel(record) in scalarless:
        return None
    return _binary(at, table)


class _Booking:
    """What `lower` reads off the op table alone: the sentinels of `_scalarless`, and the scalars
    the steps of each pointwise form book, found when the form is first lowered. A cached table
    keeps one (`_table.derived`)."""

    def __init__(self, table: dict):
        self.table, self.scalarless, self.forms = table, _scalarless(table), {}

    def form(self, form: dict) -> list:
        """The scalar each step of the table's pointwise form `form` books (`_booked`), at every
        shape: `_shaped` changes only shapes, which `_at_scalar` and `_sentinel` do not read."""
        # The table holds its forms, so the id of one names it while this object lives.
        booked = self.forms.get(id(form))
        if booked is None:
            booked = self.forms[id(form)] = [
                _booked(_shaped(item['record'], []), form['at'], self.table, self.scalarless)
                for item in form['steps']]
        return booked


def _block(nodes: list, input_ids: list[int], refs: list, base: int, i: int, node: dict,
           table: dict, booking: _Booking) -> tuple[list, list[int]]:
    """The steps of node `i`, the first at `base`, as (step, scalar, words), and the reference of
    its value."""
    d, s, kind = node.get('dtype'), list(node['shape']), node['kind']
    if d == 'bool' and kind in ('max_elem', 'min_elem'):
        # The Boolean maximum and minimum, false below true, are logical or and and, as StableHLO
        # defines `maximum` and `minimum` of Booleans (its spec, "maximum" and "minimum") and
        # PyTorch's `maximum` and `minimum` of Boolean tensors compute them.
        kind = 'logical_or' if kind == 'max_elem' else 'logical_and'

    def refuse(what: str) -> str:
        return f'IR import: node {i}: {what} ({kind})'

    def located(message: str) -> str:
        return f'IR eval: node {i}: {message} ({kind})'

    for name in ('weight', 'bias', 'gamma', 'beta', 'mean', 'var', 'eps'):
        if f'{name}_dtype' in node and node[f'{name}_dtype'] != d:
            raise NotImplementedError(f"IR types: node {i}: {name}_dtype has "
                                      f"{_describe(node[f'{name}_dtype'])}, expected "
                                      f"{_describe(d)}")
    port = _port(d, s, table)
    if port is None:
        raise NotImplementedError(refuse(f'no port carries {_describe(d)}'))
    # `_port` gives a value port exactly at a binary format, so an input, a constant, a
    # conversion or a call of this node carries `scalar` exactly when it is not None.
    scalar = _binary(d, table)

    def ref(j: int) -> list[int]:
        if not (0 <= j < len(refs)):
            raise NotImplementedError(f'IR import: node {i}: parent {j} is not earlier')
        return refs[j]

    parents = [int(j) for j in node.get('parents', [])]
    if kind == 'input':
        if i not in input_ids:
            raise NotImplementedError(refuse('an input not in the arguments'))
        return [({'input': {'index': input_ids.index(i), 'port': port}}, scalar, None)], [base, 0]
    if kind == 'const':
        bits = node['bits']
        return [({'const': port}, scalar,
                 bits if isinstance(bits, Words) else [int(w) for w in bits])], [base, 0]
    if kind == 'custom':
        primitive = node.get('primitive')
        if primitive == 'cast':
            if not parents:
                raise NotImplementedError(refuse('a cast without an operand'))
            step = {'cast': {'rounding': node['rounding'], 'source': list(ref(parents[0])),
                             'port': port}}
            return [(step, scalar, None)], [base, 0]
        if primitive == 'platform':
            # The position of the choice naming the device the program runs on, or else of the
            # default, null, as the int32 scalar that JAX's platform_index returns.
            if port != _port({'kind': 'integer', 'signed': True, 'width': 32}, [], table):
                raise NotImplementedError(refuse('a platform index that is no int32 scalar'))
            return [({'platform': {'choices': node['choices']}}, None, None)], [base, 0]
        if primitive == 'assert':
            # The value of the second parent where the Boolean scalar of the first holds, and a
            # failure with the message where it does not (Lean's Program.Step.assert).
            if len(parents) != 2 or nodes[parents[0]].get('dtype') != 'bool' or \
                    list(nodes[parents[0]]['shape']):
                raise NotImplementedError(refuse('an assertion of a value that is no Boolean '
                                                 'scalar'))
            if nodes[parents[1]].get('dtype') != d or list(nodes[parents[1]]['shape']) != s:
                raise NotImplementedError(refuse('an assertion of a value of another type'))
            step = {'assert': {'holds': list(ref(parents[0])), 'value': list(ref(parents[1])),
                               'port': port, 'message': str(node['message'])}}
            return [(step, scalar, None)], [base, 0]
        if primitive == 'bitcast':
            if not parents:
                raise NotImplementedError(refuse('a bitcast without an operand'))
            previous = list(ref(parents[0]))
            ops = _bitcast(nodes[parents[0]].get('dtype'), d, s, table)
            if ops is None:
                raise NotImplementedError(refuse('a bitcast between types of other widths'))
            steps = []
            for record, at in ops:
                steps.append((_op(record, [previous]), _binary(at, table), None))
                previous = [base + len(steps) - 1, 0]
            return steps, previous
        if primitive == 'call':
            args = [list(ref(j)) for j in parents]
            signature = []
            for j in parents:
                typed = _port(nodes[j].get('dtype'), nodes[j]['shape'], table)
                if typed is None:
                    raise NotImplementedError(refuse(f'no port carries the argument {j}'))
                signature.append({'port': typed, 'scalar': _binary(nodes[j].get('dtype'), table)})
            name = node.get('name')
            if isinstance(name, str):
                name = name.split('.')
            if not isinstance(name, list) or not name:
                raise NotImplementedError(refuse('a call without a name'))
            step = {'call': {'name': [str(c) for c in name], 'inputs': args,
                             'signature': signature, 'port': port}}
            return [(step, scalar, None)], [base, 0]
        if primitive != 'op':
            raise NotImplementedError(refuse('a custom node without a primitive'))
        record, k = node['op'], int(node.get('output', 0))
        value = _binary(node.get('scalar'), table)
        if value is None and _at_scalar(record) and _sentinel(record) not in booking.scalarless:
            # A record at Booleans or an integer type books no scalar (`_booked`).
            raise NotImplementedError(refuse(f"an operator record at "
                                             f"{_describe(node.get('scalar'))}, which is not a "
                                             'binary format'))
        index_in, index_out = _index_ports(record)
        steps, operands = [], []
        for position, j in enumerate(parents):
            operand = list(ref(j))
            if position in index_in:
                bounds, shape = index_in[position]
                integer = _integer(nodes[j].get('dtype'))
                if integer is None:
                    raise NotImplementedError(
                        f'IR import: node {i}: an index operand of element type '
                        f'{_describe(nodes[j].get("dtype"))}')
                steps.append((_op(_ops.decodeIndex(s=shape, bounds=bounds, signed=integer[0],
                                                   width=integer[1]), [operand]), None, None))
                operands.append([base + len(steps) - 1, 0])
            else:
                operands.append(operand)
        if record.get('tag') == 'custom':
            raise NotImplementedError(refuse('an operator record of Op.custom'))
        at = base + len(steps)
        steps.append(({'op': {'inputs': operands, 'record': copy.deepcopy(record)}},
                      _booked(record, value, table, booking.scalarless), None))
        if k in index_out:
            bounds, shape = index_out[k]
            integer = _integer(d)
            if integer is None:
                raise NotImplementedError(refuse(f'an index result of element type '
                                                 f'{_describe(d)}'))
            steps.append((_op(_ops.encodeIndex(s=shape, bounds=bounds, signed=integer[0],
                                               width=integer[1]), [[at, k]]), None, None))
            return steps, [at + 1, 0]
        return steps, [at, k]
    if kind == 'result':
        # Result `output` of the registered operator that the one parent computes, read at the
        # parent's step rather than computed again. The parent's own value must be one of the
        # operator's results, not an index it encodes, so that its reference names the step.
        if len(parents) != 1:
            raise NotImplementedError(refuse('a result of other than one operator'))
        producer = nodes[parents[0]]
        if producer.get('kind') != 'custom' or producer.get('primitive') != 'op':
            raise NotImplementedError(refuse('a result of a node that is no registered operator'))
        _, index_out = _index_ports(producer['op'])
        if int(producer.get('output', 0)) in index_out:
            raise NotImplementedError(refuse('a result of an operator read at an index result'))
        at, k = ref(parents[0])[0], int(node['output'])
        if k not in index_out:
            return [], [at, k]
        bounds, shape = index_out[k]
        integer = _integer(d)
        if integer is None:
            raise NotImplementedError(refuse(f'an index result of element type {_describe(d)}'))
        return [(_op(_ops.encodeIndex(s=shape, bounds=bounds, signed=integer[0],
                                      width=integer[1]), [[at, k]]), None, None)], [base, 0]
    if kind == 'indices':
        # The coordinate along `dim` of each entry, cast from its index to the scalar.
        if parents:
            raise NotImplementedError(refuse('indices with parents'))
        a = _axis(node['dim'], len(s))
        if not 0 <= a < len(s):
            raise NotImplementedError(located(f"indices: dimension {node['dim']} is out of range "
                                              f'for shape {s}'))
        if scalar is None:
            raise NotImplementedError(refuse(f'indices of element type {_describe(d)}, which is '
                                             'not a binary format'))
        # The table's `codes.cast.index` is the cast source code of `.index 0`. Indices below
        # `bound` have that code plus `bound`.
        code = table['codes']['cast']['index'] + s[a]
        return [(_op(_ops.broadcastedIota(s=s, dim=a), []), None, None),
                (_op(_ops.cast(s=s, source=code), [[base, 0]]), scalar, None)], [base + 1, 0]
    entries = None if kind in _PROJECTED else table['pointwise'].get(kind)
    if entries is not None:
        args = [list(ref(j)) for j in parents]
        operand = nodes[parents[0]].get('dtype') if parents else d
        missing = refuse(f'{kind} has no implementation for {_describe(d)}')
        entry = _entry(entries, node)
        if entry is None or len(parents) != entry['arity']:
            raise NotImplementedError(missing)
        form = entry['forms'].get(_name(operand) or '', {}).get(_name(d) or '')
        if form is None:
            raise NotImplementedError(missing)
        steps = []
        if form['zero']:
            zero = _port(operand, s, table)
            steps.append(({'const': zero}, _binary(operand, table) if _carries(zero) else None,
                          _zeros(operand, _size(s), table)))
        first = base + len(steps)
        for item, booked in zip(form['steps'], booking.form(form)):
            inputs = []
            for arg in item['args']:
                if arg[0] == 'operand':
                    inputs.append(list(args[arg[1]]))
                elif arg[0] == 'zero':
                    inputs.append([base, 0])
                else:
                    inputs.append([first + arg[1], 0])
            steps.append(({'op': {'inputs': inputs, 'record': _shaped(item['record'], s)}},
                          None if booked is None else dict(booked), None))
        return steps, [base + len(steps) - 1, 0]
    for j in parents:
        ref(j)
    hints = [list(nodes[j]['shape']) for j in parents]
    record, feeds, keep, out = _project(node, hints, refuse, located, table)
    for f in feeds:
        if f[0] == 'parent' and hints[f[1]] != list(f[2]):
            raise NotImplementedError(f'IR lower: node {i}: parent {parents[f[1]]} has shape '
                                      f'{hints[f[1]]}, its port has shape {f[2]} ({kind})')
    if list(out) != s:
        raise NotImplementedError(f'IR lower: node {i}: the kept output has shape {list(out)}, '
                                  f'not the declared {s} ({kind})')
    for j in parents:
        if nodes[j].get('dtype') != d:
            raise NotImplementedError(refuse(f'parent {j} has another element type'))
    element = _element(d, table)
    if element != 'scalar':
        # Lean decides whether it supports the operator at this element when it loads the
        # artifact. A record without an `element` field has no form at this element in Lean's
        # decoder. Its value constants hold that element, and index and mask constants keep their
        # ports.
        if not any('element' in field for field in record['fields']):
            raise NotImplementedError(refuse(f"{record['tag']} runs at a binary format only, not "
                                             f'at {_describe(d)}'))
        feeds = [('const', _port(d, list(f[1].values())[0], table), f[2])
                 if f[0] == 'const' and _carries(f[1]) else f for f in feeds]
    steps, inputs = [], []
    for f in feeds:
        if f[0] == 'parent':
            inputs.append(list(ref(parents[f[1]])))
        else:
            inputs.append([base + len(steps), 0])
            steps.append(({'const': f[1]}, scalar if _carries(f[1]) else None, f[2]))
    at = base + len(steps)
    steps.append((_op(record, inputs), scalar, None))
    return steps, [at, keep]


def _operands(step: dict) -> list:
    """The references a step reads."""
    form, body = next(iter(step.items()))
    if form in ('op', 'call'):
        return [list(r) for r in body['inputs']]
    if form == 'cast':
        return [list(body['source'])]
    if form == 'pullback':
        return [list(r) for r in body['inputs']] + \
            [list(r) for refs in body['cotangents'] for r in refs]
    if form == 'assert':
        return [list(body['holds']), list(body['value'])]
    return []


def _pullbacks(steps: list, scalars: list, refs: list, base: int, i: int, node: dict,
               nodes: list, table: dict, swept: dict) -> tuple[list, list[int]]:
    """The steps of a pullback node (`_pullback.py`), the first at `base`, and the reference of
    its value. Its parents are the values of `outputs` results, of `inputs` inputs and the
    cotangent of each result. The first pullback node of those parents writes the pullback step
    of each operator step between the inputs and the results that a cotangent reaches, from the
    last to the first, the step's cotangents being the outputs of later pullback steps at its
    results; `swept` keeps, for each input, the pullback outputs at it. A node's value is the sum
    of those of its input, written by `add` steps, or zero where none reaches it."""
    def refuse(what: str) -> str:
        return f'IR import: node {i}: {what} (pullback)'

    parents = [int(j) for j in node['parents']]
    m, n, wanted = int(node['outputs']), int(node['inputs']), int(node['input'])
    if len(parents) != 2 * m + n or not 0 <= wanted < n:
        raise NotImplementedError(refuse(f'{len(parents)} parents for {m} results and {n} '
                                         'inputs'))
    if any(not 0 <= j < len(refs) for j in parents):
        raise NotImplementedError(refuse('a parent is not earlier'))
    outs, leaves, seeds = ([tuple(refs[j]) for j in parents[:m]],
                           [tuple(refs[j]) for j in parents[m:m + n]],
                           [list(refs[j]) for j in parents[m + n:]])
    if len(set(leaves)) != n:
        raise NotImplementedError(refuse('two inputs are one value'))
    block = []
    key = tuple(parents[:2 * m + n])
    if key not in swept:
        first, last = min(r[0] for r in leaves), max(r[0] for r in outs)
        live = set()
        for t in range(first, last + 1):
            if scalars[t] is not None and any(tuple(r) in leaves or r[0] in live
                                              for r in _operands(steps[t])):
                live.add(t)
        reached = {leaf: [] for leaf in leaves}
        cotangents: dict = {}
        for out, seed in zip(outs, seeds):
            if out in reached:
                reached[out].append(seed)
            elif out[0] in live:
                cotangents.setdefault(out, []).append(seed)
        for t in range(last, first - 1, -1):
            at = sorted(k for s, k in cotangents if s == t)
            if t not in live or not at:
                continue
            form, body = next(iter(steps[t].items()))
            if form != 'op':
                raise NotImplementedError(refuse(f'a derivative through step {t}, which is no '
                                                 'operator'))
            new = base + len(block)
            block.append(({'pullback': {'record': copy.deepcopy(body['record']),
                                        'inputs': [list(r) for r in body['inputs']],
                                        'cotangents': [cotangents.get((t, k), [])
                                                       for k in range(at[-1] + 1)]}},
                          scalars[t], None))
            for j, r in enumerate(body['inputs']):
                r = tuple(r)
                if r in reached:
                    reached[r].append([new, j])
                elif r[0] in live:
                    cotangents.setdefault(r, []).append([new, j])
        swept[key] = reached
    d, s = node.get('dtype'), list(node['shape'])
    leaf = nodes[parents[m + wanted]]
    if leaf.get('dtype') != d or list(leaf['shape']) != s:
        raise NotImplementedError(refuse('its value is not of its input\'s type'))
    terms = swept[key][leaves[wanted]]
    if not terms:
        block.append(({'const': _port(d, s, table)}, _binary(d, table), _zeros(d, _size(s), table)))
        return block, [base + len(block) - 1, 0]
    total = terms[0]
    for term in terms[1:]:
        block.append((_op(_ops.add(s=s), [total, term]), _binary(d, table), None))
        total = [base + len(block) - 1, 0]
    return block, list(total)


def lower(nodes: list, input_ids: list[int], output_ids: list[int],
          table: dict) -> tuple[dict, list, list[int]]:
    """The typed artifact of the internal nodes under the op table `table`, the `[step, output]`
    of each node's value, and the internal node whose block wrote each step."""
    booking = _table.derived(table, _Booking)
    steps, scalars, constants, refs, origin, swept = [], [], [], [], [], {}
    input_ids = [int(j) for j in input_ids]
    for i, node in enumerate(nodes):
        if node['id'] != i:
            raise NotImplementedError(f"IR import: node {i} has id {node['id']}")
        base = len(steps)
        pulled = node['kind'] == 'custom' and node.get('primitive') == 'pullback'
        if pulled:
            block, ref = _pullbacks(steps, scalars, refs, base, i, node, nodes, table, swept)
        else:
            block, ref = _block(nodes, input_ids, refs, base, i, node, table, booking)
        # A value is read from its node's own steps, or from its operator's step at another
        # result for a `result` node without steps, or for a pullback node from the pullback
        # steps of its first sibling.
        if not (base <= ref[0] < base + len(block) or pulled or not block and
                node['kind'] == 'result' and ref[0] == refs[int(node['parents'][0])][0]):
            raise NotImplementedError(f'IR import: node {i}: its value is not read from its steps')
        for step, scalar, words in block:
            steps.append(step)
            scalars.append(scalar)
            constants.append(words.at(_port_shape(step['const'])) if isinstance(words, Words)
                             else words)
            origin.append(i)
        refs.append(list(ref))
    outputs = []
    for j in output_ids:
        if not (0 <= j < len(refs)):
            raise NotImplementedError(f'IR import: output {j} is no node')
        outputs.append(refs[j])
    artifact = {'format': table['format'], 'nodes': steps, 'outputs': outputs, 'scalars': scalars,
                'constants': constants}
    sidecar = names_sidecar([nodes[i].get('names') for i in origin])
    if sidecar is not None:
        artifact['names'] = sidecar
    return artifact, refs, origin
