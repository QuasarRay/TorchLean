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

#: The codec record version, Lean's `Op.Wire.formatVersion`.
VERSION = 21


def code(group: str, name: str) -> dict:
    """The code `name` of the group `group` of Lean's op table, as a natural or a field of a
    record given to `torchlean.jaxpr.ir_operator`, which `torchlean.jaxpr.lower` reads from the
    table (`resolved`)."""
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
    """The record of the registered operator `tag` at `binders`, by its function in
    `BUILDERS`."""
    build = BUILDERS.get(tag)
    if build is None:
        raise ValueError(f"no registered operator is tagged {tag!r}")
    return build(**binders)


def relu(*, s):
    """`Op.relu`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("relu", ("s", "shape", s))


def sigmoid(*, s):
    """`Op.sigmoid`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("sigmoid", ("s", "shape", s))


def tanh(*, s):
    """`Op.tanh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("tanh", ("s", "shape", s))


def exp(*, s):
    """`Op.exp`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("exp", ("s", "shape", s))


def abs(*, s):
    """`Op.abs`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("abs", ("s", "shape", s))


def sqrt(*, s, policy):
    """`Op.sqrt`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("sqrt", ("s", "shape", s), ("policy", "nat", policy))


def sin(*, s):
    """`Op.sin`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("sin", ("s", "shape", s))


def cos(*, s):
    """`Op.cos`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("cos", ("s", "shape", s))


def neg(*, s, e="scalar"):
    """`Op.neg`, from `[NumericElement.port Port.Role.value e s]` to `[NumericElement.port
    Port.Role.value e s]`."""
    return _record("neg", ("s", "shape", s), ("e", "element", e))


def add(*, s, e="scalar"):
    """`Op.add`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("add", ("s", "shape", s), ("e", "element", e))


def mul(*, s, e="scalar"):
    """`Op.mul`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("mul", ("s", "shape", s), ("e", "element", e))


def maximum(*, s, e="scalar"):
    """`Op.maximum`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("maximum", ("s", "shape", s), ("e", "element", e))


def log(*, s):
    """`Op.log`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("log", ("s", "shape", s))


def detach(*, s):
    """`Op.detach`, from `[Port.detached s]` to `[Port.value s]`."""
    return _record("detach", ("s", "shape", s))


def straightThrough(*, s):
    """`Op.straightThrough`, from `[Port.value s, Port.detached s]` to `[Port.value s]`."""
    return _record("straightThrough", ("s", "shape", s))


def softplus(*, s, tail=False):
    """`Op.softplus`, from `Port.value s :: Port.frozen [] :: tail.ports` to `[Port.value s]`."""
    return _record("softplus", ("s", "shape", s), ("tail", "bool", tail))


def silu(*, s):
    """`Op.silu`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("silu", ("s", "shape", s))


def square(*, s):
    """`Op.square`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("square", ("s", "shape", s))


def reciprocal(*, s):
    """`Op.reciprocal`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("reciprocal", ("s", "shape", s))


def sub(*, s, e="scalar"):
    """`Op.sub`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("sub", ("s", "shape", s), ("e", "element", e))


def div(*, s, roundingMode, e="scalar"):
    """`Op.div`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("div", ("s", "shape", s), ("roundingMode", "nat", roundingMode),
                   ("e", "element", e))


def minimum(*, s, e="scalar"):
    """`Op.minimum`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("minimum", ("s", "shape", s), ("e", "element", e))


def cumsum(*, s, dim, order="leftFold"):
    """`Op.cumsum`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("cumsum", ("s", "shape", s), ("dim", "nat", dim), ("order", "order", order))


def safeLogSoftplus(*, s):
    """`Op.safeLogSoftplus`, from `[Port.value s, Port.frozen []]` to `[Port.value s]`."""
    return _record("safeLogSoftplus", ("s", "shape", s))


def clamp(*, s, bounds=2, bound=False, ties={"bool": False}):
    """`Op.clamp`, from `Port.value s :: ClampBounds.ports (ClampBound.port s bound) bounds` to
    `[Port.value s]`."""
    return _record("clamp", ("s", "shape", s), ("bounds", "nat", bounds), ("bound", "bool", bound),
                   ("ties", None, ties))


def scale(*, s):
    """`Op.scale`, from `[Port.value s, Port.frozen []]` to `[Port.value s]`."""
    return _record("scale", ("s", "shape", s))


def elu(*, s):
    """`Op.elu`, from `[Port.value s, Port.frozen [], Port.frozen [], Port.frozen []]` to
    `[Port.value s]`."""
    return _record("elu", ("s", "shape", s))


def leakyReLU(*, s):
    """`Op.leakyReLU`, from `[Port.value s, Port.frozen []]` to `[Port.value s]`."""
    return _record("leakyReLU", ("s", "shape", s))


def softmax(*, s, dim, denominator="leftFold"):
    """`Op.softmax`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("softmax", ("s", "shape", s), ("dim", "nat", dim),
                   optional=(("denominator", "order", denominator, "leftFold"),))


def logSoftmax(*, s, dim, denominator="leftFold"):
    """`Op.logSoftmax`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("logSoftmax", ("s", "shape", s), ("dim", "nat", dim),
                   optional=(("denominator", "order", denominator, "leftFold"),))


def linear(*, lead, inDim, outDim, order="leftFold"):
    """`Op.linear`, from `[Port.value [outDim, inDim], Port.value [outDim], Port.value (lead ++
    [inDim])]` to `[Port.value (lead ++ [outDim])]`."""
    return _record("linear", ("lead", "shape", lead), ("inDim", "nat", inDim),
                   ("outDim", "nat", outDim), optional=(("order", "order", order, "leftFold"),))


def attentionFromScores(*, batch, rows, keys, width, masking=False, weighting=True,
                        denominator="leftFold", values="leftFold"):
    """`Op.attentionFromScores`, from `Port.value (batch ++ [rows, keys]) :: Port.value (batch ++
    [keys, width]) :: weightPorts weighting (batch ++ [rows, keys]) (maskPorts masking [rows,
    keys])` to `[Port.value (batch ++ [rows, width])]`."""
    return _record("attentionFromScores", ("batch", "shape", batch), ("rows", "nat", rows),
                   ("keys", "nat", keys), ("width", "nat", width), ("masking", "bool", masking),
                   optional=(("weighting", "bool", weighting, True),
                   ("denominator", "order", denominator, "leftFold"),
                   ("values", "order", values, "leftFold"),))


def sort(*, s, dim, descending, e="scalar"):
    """`Op.sort`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value e s,
    Port.index [s.extent dim] s]`."""
    return _record("sort", ("s", "shape", s), ("dim", "nat", dim),
                   ("descending", "bool", descending), ("e", "element", e))


def topk(*, s, dim, k, largest=True):
    """`Op.topk`, from `[Port.value s]` to `[Port.value (s.slice [dim] [0] [k] [1]), Port.index
    [s.extent dim] (s.slice [dim] [0] [k] [1])]`; `Op.decode` checks `k ≤ s.extent dim`."""
    return _record("topk", ("s", "shape", s), ("dim", "nat", dim), ("k", "nat", k),
                   ("largest", "bool", largest))


def gather(*, s, t, dims, batchDims, e="scalar"):
    """`Op.gather`, from `[Element.port Port.Role.value e s, Port.index (List.map s.extent dims)
    t]` to `[Element.port Port.Role.value e (t ++ s.eraseAxes (dims ++ List.map Prod.fst
    batchDims))]`; `Op.decode` checks `s.GatherValid t dims batchDims`."""
    return _record("gather", ("s", "shape", s), ("t", "shape", t), ("dims", "nats", dims),
                   ("batchDims", "pairs", batchDims), ("e", "element", e))


def rand(*, s, key):
    """`Op.rand`, from `[]` to `[Port.value s]`."""
    return _record("rand", ("s", "shape", s), ("key", "nat", key))


def randn(*, s, key):
    """`Op.randn`, from `[]` to `[Port.value s]`."""
    return _record("randn", ("s", "shape", s), ("key", "nat", key))


def sign(*, s):
    """`Op.sign`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("sign", ("s", "shape", s))


def floor(*, s):
    """`Op.floor`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("floor", ("s", "shape", s))


def ceil(*, s):
    """`Op.ceil`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("ceil", ("s", "shape", s))


def round(*, s):
    """`Op.round`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("round", ("s", "shape", s))


def trunc(*, s):
    """`Op.trunc`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("trunc", ("s", "shape", s))


def frac(*, s):
    """`Op.frac`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("frac", ("s", "shape", s))


def rsqrt(*, s):
    """`Op.rsqrt`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("rsqrt", ("s", "shape", s))


def exp2(*, s):
    """`Op.exp2`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("exp2", ("s", "shape", s))


def expm1(*, s):
    """`Op.expm1`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("expm1", ("s", "shape", s))


def log2(*, s):
    """`Op.log2`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("log2", ("s", "shape", s))


def log10(*, s):
    """`Op.log10`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("log10", ("s", "shape", s))


def log1p(*, s):
    """`Op.log1p`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("log1p", ("s", "shape", s))


def tan(*, s):
    """`Op.tan`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("tan", ("s", "shape", s))


def asinh(*, s):
    """`Op.asinh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("asinh", ("s", "shape", s))


def acosh(*, s):
    """`Op.acosh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("acosh", ("s", "shape", s))


def atanh(*, s):
    """`Op.atanh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("atanh", ("s", "shape", s))


def atan(*, s):
    """`Op.atan`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("atan", ("s", "shape", s))


def asin(*, s):
    """`Op.asin`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("asin", ("s", "shape", s))


def acos(*, s):
    """`Op.acos`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("acos", ("s", "shape", s))


def erf(*, s):
    """`Op.erf`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("erf", ("s", "shape", s))


def atan2(*, s):
    """`Op.atan2`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("atan2", ("s", "shape", s))


def fmod(*, s):
    """`Op.fmod`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("fmod", ("s", "shape", s))


def remainder(*, s, e="scalar"):
    """`Op.remainder`, from `[NumericElement.port Port.Role.value e s, NumericElement.port
    Port.Role.value e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("remainder", ("s", "shape", s), ("e", "element", e))


def hypot(*, s):
    """`Op.hypot`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("hypot", ("s", "shape", s))


def copysign(*, s):
    """`Op.copysign`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("copysign", ("s", "shape", s))


def fmax(*, s):
    """`Op.fmax`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("fmax", ("s", "shape", s))


def fmin(*, s):
    """`Op.fmin`, from `[Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("fmin", ("s", "shape", s))


def nanToNum(*, s):
    """`Op.nanToNum`, from `[Port.value s, Port.frozen [], Port.frozen [], Port.frozen []]` to
    `[Port.value s]`."""
    return _record("nanToNum", ("s", "shape", s))


def select(*, s, e="scalar"):
    """`Op.select`, from `[Port.bool s, Element.port Port.Role.value e s, Element.port
    Port.Role.value e s]` to `[Element.port Port.Role.value e s]`."""
    return _record("select", ("s", "shape", s), ("e", "element", e))


def lerp(*, s):
    """`Op.lerp`, from `[Port.value s, Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("lerp", ("s", "shape", s))


def addcmul(*, s):
    """`Op.addcmul`, from `[Port.value s, Port.value s, Port.value s, Port.frozen []]` to
    `[Port.value s]`."""
    return _record("addcmul", ("s", "shape", s))


def addcdiv(*, s):
    """`Op.addcdiv`, from `[Port.value s, Port.value s, Port.value s, Port.frozen []]` to
    `[Port.value s]`."""
    return _record("addcdiv", ("s", "shape", s))


def mulDiv(*, s):
    """`Op.mulDiv`, from `[Port.value s, Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("mulDiv", ("s", "shape", s))


def mulDivTangent(*, s):
    """`Op.mulDivTangent`, from `[Port.value s, Port.value s, Port.value s, Port.value s,
    Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("mulDivTangent", ("s", "shape", s))


def mulDivJet(*, s, k):
    """`Op.mulDivJet`, from `List.replicate (3 * 2 ^ k) (Port.value s)` to `[Port.value s]`;
    `Op.decode` checks `2 ≤ k`."""
    return _record("mulDivJet", ("s", "shape", s), ("k", "nat", k))


def gelu(*, s, approximate):
    """`Op.gelu`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("gelu", ("s", "shape", s), ("approximate", "nat", approximate))


def sinh(*, s):
    """`Op.sinh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("sinh", ("s", "shape", s))


def cosh(*, s):
    """`Op.cosh`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("cosh", ("s", "shape", s))


def safeInv(*, s):
    """`Op.safeInv`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("safeInv", ("s", "shape", s))


def smoothAbs(*, s):
    """`Op.smoothAbs`, from `[Port.value s, Port.frozen []]` to `[Port.value s]`."""
    return _record("smoothAbs", ("s", "shape", s))


def safeDiv(*, s):
    """`Op.safeDiv`, from `[Port.value s, Port.frozen s]` to `[Port.value s]`."""
    return _record("safeDiv", ("s", "shape", s))


def pow(*, s, e="scalar", exponent=False):
    """`Op.pow`, from `[NumericElement.port Port.Role.value e s, NumericElement.port exponent.role
    e s]` to `[NumericElement.port Port.Role.value e s]`."""
    return _record("pow", ("s", "shape", s), ("e", "element", e), ("exponent", "bool", exponent))


def cumprod(*, s, dim, order="leftFold"):
    """`Op.cumprod`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("cumprod", ("s", "shape", s), ("dim", "nat", dim), ("order", "order", order))


def cummax(*, s, dim, order="leftFold"):
    """`Op.cummax`, from `[Port.value s]` to `[Port.value s, Port.index [s.extent dim] s]`."""
    return _record("cummax", ("s", "shape", s), ("dim", "nat", dim), ("order", "order", order))


def cummin(*, s, dim, order="leftFold"):
    """`Op.cummin`, from `[Port.value s]` to `[Port.value s, Port.index [s.extent dim] s]`."""
    return _record("cummin", ("s", "shape", s), ("dim", "nat", dim), ("order", "order", order))


def mseLoss(*, s, reduction, order="leftFold"):
    """`Op.mseLoss`, from `[Port.value s, Port.value s]` to `[Port.value Shape.scalar]`."""
    return _record("mseLoss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def l1Loss(*, s, reduction, order="leftFold"):
    """`Op.l1Loss`, from `[Port.value s, Port.frozen s]` to `[Port.value Shape.scalar]`."""
    return _record("l1Loss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def huberLoss(*, s, reduction, order="leftFold"):
    """`Op.huberLoss`, from `[Port.value s, Port.frozen s, Port.frozen []]` to `[Port.value
    Shape.scalar]`."""
    return _record("huberLoss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def hingeLoss(*, s, reduction, order="leftFold"):
    """`Op.hingeLoss`, from `[Port.value s, Port.frozen s]` to `[Port.value Shape.scalar]`."""
    return _record("hingeLoss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def poissonNLLLoss(*, s, reduction, order="leftFold"):
    """`Op.poissonNLLLoss`, from `[Port.value s, Port.frozen s]` to `[Port.value Shape.scalar]`."""
    return _record("poissonNLLLoss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def logCoshLoss(*, s, reduction, order="leftFold"):
    """`Op.logCoshLoss`, from `[Port.value s, Port.frozen s]` to `[Port.value Shape.scalar]`."""
    return _record("logCoshLoss", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def binaryCrossEntropy(*, s, reduction, order="leftFold"):
    """`Op.binaryCrossEntropy`, from `[Port.value s, Port.frozen s, Port.frozen []]` to
    `[Port.value Shape.scalar]`."""
    return _record("binaryCrossEntropy", ("s", "shape", s), ("reduction", "bool", reduction),
                   optional=(("order", "order", order, "leftFold"),))


def binaryCrossEntropyWithLogits(*, s):
    """`Op.binaryCrossEntropyWithLogits`, from `[Port.value s, Port.value s]` to `[Port.value s]`.
    """
    return _record("binaryCrossEntropyWithLogits", ("s", "shape", s))


def cosineLoss(*, s, dims, keepdim, order="leftFold"):
    """`Op.cosineLoss`, from `[Port.value s, Port.frozen s, Port.frozen []]` to `[Port.value
    (s.reduce dims keepdim)]`."""
    return _record("cosineLoss", ("s", "shape", s), ("dims", "nats", dims),
                   ("keepdim", "bool", keepdim), optional=(("order", "order", order, "leftFold"),))


def crossEntropy(*, s, dim, reduction, input, denominator="leftFold", order="leftFold"):
    """`Op.crossEntropy`, from `input.ports s` to `[Port.value Shape.scalar]`."""
    return _record("crossEntropy", ("s", "shape", s), ("dim", "nat", dim),
                   ("reduction", "bool", reduction), ("input", "bool", input),
                   optional=(("denominator", "order", denominator, "leftFold"),
                   ("order", "order", order, "leftFold"),))


def distillLoss(*, s, dim, reduction, denominator="leftFold", order="leftFold"):
    """`Op.distillLoss`, from `[Port.value s, Port.detached s]` to `[Port.value Shape.scalar]`."""
    return _record("distillLoss", ("s", "shape", s), ("dim", "nat", dim),
                   ("reduction", "bool", reduction),
                   optional=(("denominator", "order", denominator, "leftFold"),
                   ("order", "order", order, "leftFold"),))


def reshape(*, s, t, e="scalar"):
    """`Op.reshape`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value e
    t]`; `Op.decode` checks `s.size = t.size`."""
    return _record("reshape", ("s", "shape", s), ("t", "shape", t), ("e", "element", e))


def permute(*, s, perm, out, e="scalar"):
    """`Op.permute`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value e
    out]`; `Op.decode` checks `out = s.permute perm`."""
    return _record("permute", ("s", "shape", s), ("perm", "nats", perm), ("out", "shape", out),
                   ("e", "element", e))


def broadcast(*, s, t, dims, e="scalar"):
    """`Op.broadcast`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value
    e t]`; `Op.decode` checks `s.BroadcastDims t dims`."""
    return _record("broadcast", ("s", "shape", s), ("t", "shape", t), ("dims", "nats", dims),
                   ("e", "element", e))


def fullLike(*, s):
    """`Op.fullLike`, from `[Port.value s, Port.frozen []]` to `[Port.value s]`."""
    return _record("fullLike", ("s", "shape", s))


def dropout(*, s):
    """`Op.dropout`, from `[Port.value s, Port.detached s, Port.frozen []]` to `[Port.value s]`."""
    return _record("dropout", ("s", "shape", s))


def embedding(*, num, dim, t):
    """`Op.embedding`, from `[Port.value [num, dim], Port.index [num] t]` to `[Port.value (t ++
    [dim])]`."""
    return _record("embedding", ("num", "nat", num), ("dim", "nat", dim), ("t", "shape", t))


def matmul(*, batchA, batchB, batch, m, n, p, lv, rv, order="leftFold"):
    """`Op.matmul`, from `[Port.value (Shape.matmulLeft lv batchA m n), Port.value
    (Shape.matmulRight rv batchB n p)]` to `[Port.value (Shape.matmulOut lv rv batch m p)]`;
    `Op.decode` checks `lv = true → m = 1`, `rv = true → p = 1`, `batchA.CanBroadcastTo batch`,
    `batchB.CanBroadcastTo batch`."""
    return _record("matmul", ("batchA", "shape", batchA), ("batchB", "shape", batchB),
                   ("batch", "shape", batch), ("m", "nat", m), ("n", "nat", n), ("p", "nat", p),
                   ("lv", "bool", lv), ("rv", "bool", rv), ("order", "order", order))


def scaledMatmul(*, batchA, batchB, batch, m, n, p, lv, rv, order="leftFold"):
    """`Op.scaledMatmul`, from `[Port.value (Shape.matmulLeft lv batchA m n), Port.value
    (Shape.matmulRight rv batchB n p), Port.frozen []]` to `[Port.value (Shape.matmulOut lv rv
    batch m p)]`; `Op.decode` checks `lv = true → m = 1`, `rv = true → p = 1`,
    `batchA.CanBroadcastTo batch`, `batchB.CanBroadcastTo batch`."""
    return _record("scaledMatmul", ("batchA", "shape", batchA), ("batchB", "shape", batchB),
                   ("batch", "shape", batch), ("m", "nat", m), ("n", "nat", n), ("p", "nat", p),
                   ("lv", "bool", lv), ("rv", "bool", rv), ("order", "order", order))


def conv(*, s, k, r, dims_input, dims_kernel, stride, padLow, padHigh, dilation, groups, lead,
         order="leftFold"):
    """`Op.conv`, from `[Port.value k, Port.value [k.extent (dims.kernel ⟨0, ⋯⟩)], Port.value x]`
    to `[Port.value y]`, where `x = s.expandAxis (dims.input ⟨0, ⋯⟩) lead`, `y = (s.conv k dims
    stride padLow padHigh (fun x ↦ 1) dilation 1).expandAxis ((dims.output stride padLow padHigh
    (fun x ↦ 1) dilation 1) ⟨0, ⋯⟩) lead`; `Op.decode` checks `s.extent (dims.input ⟨0, ⋯⟩) =
    lead.size`, `dims.Valid stride (fun x ↦ 1) dilation groups 1`."""
    return _record("conv", ("s", "shape", s), ("k", "shape", k), ("r", "nat", r),
                   ("dims.input", "nats", dims_input), ("dims.kernel", "nats", dims_kernel),
                   ("stride", "nats", stride), ("padLow", "nats", padLow),
                   ("padHigh", "nats", padHigh), ("dilation", "nats", dilation),
                   ("groups", "nat", groups), ("lead", "shape", lead),
                   optional=(("order", "order", order, "leftFold"),))


def pool(*, s, op, window_kernel, window_stride, window_padLow, window_padHigh, window_dilation,
         ceilMode, order="leftFold"):
    """`Op.pool`, from `[Port.value s]` to `[Port.value (s.pool window ceilMode)]`."""
    return _record("pool", ("s", "shape", s), ("op", "nat", op),
                   ("window.kernel", "nats", window_kernel),
                   ("window.stride", "nats", window_stride),
                   ("window.padLow", "nats", window_padLow),
                   ("window.padHigh", "nats", window_padHigh),
                   ("window.dilation", "nats", window_dilation), ("ceilMode", "bool", ceilMode),
                   ("order", "order", order))


def smoothMaxPool(*, s, window_kernel, window_stride, window_padLow, window_padHigh,
                  window_dilation, ceilMode):
    """`Op.smoothMaxPool`, from `[Port.value s, Port.frozen []]` to `[Port.value (s.pool window
    ceilMode)]`."""
    return _record("smoothMaxPool", ("s", "shape", s), ("window.kernel", "nats", window_kernel),
                   ("window.stride", "nats", window_stride),
                   ("window.padLow", "nats", window_padLow),
                   ("window.padHigh", "nats", window_padHigh),
                   ("window.dilation", "nats", window_dilation), ("ceilMode", "bool", ceilMode))


def layerNorm(*, seqLen, embedDim, lead, normalized, mean="leftFold", variance="leftFold"):
    """`Op.layerNorm`, from `[Port.value x, Port.value normalized, Port.value normalized,
    Port.frozen []]` to `[Port.value x]`, where `x = lead ++ normalized`; `Op.decode` checks
    `seqLen = lead.size`, `embedDim = normalized.size`."""
    return _record("layerNorm", ("seqLen", "nat", seqLen), ("embedDim", "nat", embedDim),
                   ("lead", "shape", lead), ("normalized", "shape", normalized),
                   optional=(("mean", "order", mean, "leftFold"),
                   ("variance", "order", variance, "leftFold"),))


def batchNorm(*, s, dim, mean="leftFold", variance="leftFold"):
    """`Op.batchNorm`, from `[Port.value s, Port.value [s.extent dim], Port.value [s.extent dim],
    Port.frozen []]` to `[Port.value s]`."""
    return _record("batchNorm", ("s", "shape", s), ("dim", "nat", dim),
                   optional=(("mean", "order", mean, "leftFold"),
                   ("variance", "order", variance, "leftFold"),))


def batchNormRunning(*, s, dim):
    """`Op.batchNormRunning`, from `[Port.value s, Port.value [s.extent dim], Port.value [s.extent
    dim], Port.frozen [s.extent dim], Port.frozen [s.extent dim], Port.frozen []]` to `[Port.value
    s]`."""
    return _record("batchNormRunning", ("s", "shape", s), ("dim", "nat", dim))


def multiheadAttention(*, batch, n, numHeads, dModel, headDim, masking=False,
                       projections="leftFold", scores="leftFold", denominator="leftFold",
                       values="leftFold"):
    """`Op.multiheadAttention`, from `Port.value [numHeads * headDim, dModel] :: Port.value
    [numHeads * headDim, dModel] :: Port.value [numHeads * headDim, dModel] :: Port.value [dModel,
    numHeads * headDim] :: Port.value (batch ++ [n, dModel]) :: maskPorts masking [n, n]` to
    `[Port.value (batch ++ [n, dModel])]`; `Op.decode` checks `n ≠ 0`."""
    return _record("multiheadAttention", ("batch", "shape", batch), ("n", "nat", n),
                   ("numHeads", "nat", numHeads), ("dModel", "nat", dModel),
                   ("headDim", "nat", headDim), ("masking", "bool", masking),
                   optional=(("projections", "order", projections, "leftFold"),
                   ("scores", "order", scores, "leftFold"),
                   ("denominator", "order", denominator, "leftFold"),
                   ("values", "order", values, "leftFold"),))


def convTranspose(*, s, k, r, dims_input, dims_kernel, stride, padLow, padHigh, outputPadding,
                  dilation, groups, order="leftFold"):
    """`Op.convTranspose`, from `[Port.value k, Port.value [groups * k.extent (dims.kernel ⟨0,
    ⋯⟩)], Port.value s]` to `[Port.value (s.convTranspose k dims stride padLow padHigh
    outputPadding dilation groups)]`."""
    return _record("convTranspose", ("s", "shape", s), ("k", "shape", k), ("r", "nat", r),
                   ("dims.input", "nats", dims_input), ("dims.kernel", "nats", dims_kernel),
                   ("stride", "nats", stride), ("padLow", "nats", padLow),
                   ("padHigh", "nats", padHigh), ("outputPadding", "nats", outputPadding),
                   ("dilation", "nats", dilation), ("groups", "nat", groups),
                   optional=(("order", "order", order, "leftFold"),))


def eq(*, s, e="scalar"):
    """`Op.eq`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("eq", ("s", "shape", s), ("e", "element", e))


def ne(*, s, e="scalar"):
    """`Op.ne`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("ne", ("s", "shape", s), ("e", "element", e))


def lt(*, s, e="scalar"):
    """`Op.lt`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("lt", ("s", "shape", s), ("e", "element", e))


def le(*, s, e="scalar"):
    """`Op.le`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("le", ("s", "shape", s), ("e", "element", e))


def gt(*, s, e="scalar"):
    """`Op.gt`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("gt", ("s", "shape", s), ("e", "element", e))


def ge(*, s, e="scalar"):
    """`Op.ge`, from `[NumericElement.port Port.Role.frozen e s, NumericElement.port
    Port.Role.frozen e s]` to `[Port.bool s]`."""
    return _record("ge", ("s", "shape", s), ("e", "element", e))


def isNaN(*, s):
    """`Op.isNaN`, from `[Port.frozen s]` to `[Port.bool s]`."""
    return _record("isNaN", ("s", "shape", s))


def isInf(*, s):
    """`Op.isInf`, from `[Port.frozen s]` to `[Port.bool s]`."""
    return _record("isInf", ("s", "shape", s))


def isFinite(*, s):
    """`Op.isFinite`, from `[Port.frozen s]` to `[Port.bool s]`."""
    return _record("isFinite", ("s", "shape", s))


def logicalNot(*, s):
    """`Op.logicalNot`, from `[Port.bool s]` to `[Port.bool s]`."""
    return _record("logicalNot", ("s", "shape", s))


def logicalAnd(*, s):
    """`Op.logicalAnd`, from `[Port.bool s, Port.bool s]` to `[Port.bool s]`."""
    return _record("logicalAnd", ("s", "shape", s))


def logicalOr(*, s):
    """`Op.logicalOr`, from `[Port.bool s, Port.bool s]` to `[Port.bool s]`."""
    return _record("logicalOr", ("s", "shape", s))


def logicalXor(*, s):
    """`Op.logicalXor`, from `[Port.bool s, Port.bool s]` to `[Port.bool s]`."""
    return _record("logicalXor", ("s", "shape", s))


def bitwiseAnd(*, signed, width, s):
    """`Op.bitwiseAnd`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("bitwiseAnd", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def bitwiseOr(*, signed, width, s):
    """`Op.bitwiseOr`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("bitwiseOr", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def bitwiseXor(*, signed, width, s):
    """`Op.bitwiseXor`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("bitwiseXor", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def bitwiseNot(*, signed, width, s):
    """`Op.bitwiseNot`, from `[Port.integer signed width s]` to `[Port.integer signed width s]`."""
    return _record("bitwiseNot", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def bitwiseLeftShift(*, signed, width, s):
    """`Op.bitwiseLeftShift`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("bitwiseLeftShift", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def shiftRight(*, signed, width, s, arithmetic):
    """`Op.shiftRight`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("shiftRight", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s), ("arithmetic", "bool", arithmetic))


def populationCount(*, signed, width, s):
    """`Op.populationCount`, from `[Port.integer signed width s]` to `[Port.integer signed width
    s]`."""
    return _record("populationCount", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def countLeadingZeros(*, signed, width, s):
    """`Op.countLeadingZeros`, from `[Port.integer signed width s]` to `[Port.integer signed width
    s]`."""
    return _record("countLeadingZeros", ("signed", "bool", signed), ("width", "nat", width),
                   ("s", "shape", s))


def mulhi(*, signed, width, s):
    """`Op.mulhi`, from `[Port.integer signed width s, Port.integer signed width s]` to
    `[Port.integer signed width s]`."""
    return _record("mulhi", ("signed", "bool", signed), ("width", "nat", width), ("s", "shape", s))


def bitcast(*, s, width, source, target):
    """`Op.bitcast`, from `[source.inputPort width s]` to `[target.outputPort width s]`."""
    return _record("bitcast", ("s", "shape", s), ("width", "nat", width), ("source", "nat", source),
                   ("target", "nat", target))


def cbrt(*, s):
    """`Op.cbrt`, from `[Port.value s]` to `[Port.value s]`."""
    return _record("cbrt", ("s", "shape", s))


def special(*, f, orders, s):
    """`Op.special`, from `List.map (fun x ↦ Port.value s) orders` to `[Port.value s]`."""
    return _record("special", ("f", "name", f), ("orders", "nats", orders), ("s", "shape", s))


def nextafter(*, s):
    """`Op.nextafter`, from `[Port.frozen s, Port.frozen s]` to `[Port.value s]`."""
    return _record("nextafter", ("s", "shape", s))


def frexp(*, s):
    """`Op.frexp`, from `[Port.value s]` to `[Port.value s, Port.integer true 32 s]`."""
    return _record("frexp", ("s", "shape", s))


def fma(*, s):
    """`Op.fma`, from `[Port.value s, Port.value s, Port.value s]` to `[Port.value s]`."""
    return _record("fma", ("s", "shape", s))


def complexUnary(*, f, s):
    """`Op.complexUnary`, from `[Port.value (s ++ [2])]` to `[Port.value (s ++ [2])]`."""
    return _record("complexUnary", ("f", "name", f), ("s", "shape", s))


def complexPow(*, s):
    """`Op.complexPow`, from `[Port.value (s ++ [2]), Port.value (s ++ [2])]` to `[Port.value (s ++
    [2])]`."""
    return _record("complexPow", ("s", "shape", s))


def argmax(*, s, dim, keepdim):
    """`Op.argmax`, from `[Port.frozen s]` to `[Port.index [s.extent dim] (s.reduce [dim]
    keepdim)]`; `Op.decode` checks `0 < s.extent dim`."""
    return _record("argmax", ("s", "shape", s), ("dim", "nat", dim), ("keepdim", "bool", keepdim))


def argmin(*, s, dim, keepdim):
    """`Op.argmin`, from `[Port.frozen s]` to `[Port.index [s.extent dim] (s.reduce [dim]
    keepdim)]`; `Op.decode` checks `0 < s.extent dim`."""
    return _record("argmin", ("s", "shape", s), ("dim", "nat", dim), ("keepdim", "bool", keepdim))


def flip(*, s, dims, e="scalar"):
    """`Op.flip`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value e
    s]`."""
    return _record("flip", ("s", "shape", s), ("dims", "nats", dims), ("e", "element", e))


def broadcastedIota(*, s, dim):
    """`Op.broadcastedIota`, from `[]` to `[Port.index [s.extent dim] s]`."""
    return _record("broadcastedIota", ("s", "shape", s), ("dim", "nat", dim))


def cast(*, s, source):
    """`Op.cast`, from `[source.port s]` to `[Port.value s]`."""
    return _record("cast", ("s", "shape", s), ("source", None, source))


def encodeIndex(*, s, bounds, signed, width):
    """`Op.encodeIndex`, from `[Port.index bounds s]` to `[Port.integer signed width { kind :=
    Port.Kind.index bounds, shape := s }.irShape]`."""
    return _record("encodeIndex", ("s", "shape", s), ("bounds", "nats", bounds),
                   ("signed", "bool", signed), ("width", "nat", width))


def decodeIndex(*, s, bounds, signed, width):
    """`Op.decodeIndex`, from `[Port.integer signed width { kind := Port.Kind.index bounds, shape
    := s }.irShape]` to `[Port.index bounds s]`; `Op.decode` checks `(∀ b ∈ bounds, 0 < b) ∨ s.size
    = 0`."""
    return _record("decodeIndex", ("s", "shape", s), ("bounds", "nats", bounds),
                   ("signed", "bool", signed), ("width", "nat", width))


def scaledDotProductAttention(*, batch, rows, keys, depth, width, masking, schedule,
                              scores="leftFold", denominator="leftFold", values="leftFold"):
    """`Op.scaledDotProductAttention`, from `Port.value (batch ++ [rows, depth]) :: Port.value
    (batch ++ [keys, depth]) :: Port.value (batch ++ [keys, width]) :: Port.frozen [] :: maskPorts
    masking [rows, keys]` to `[Port.value (batch ++ [rows, width])]`."""
    return _record("scaledDotProductAttention", ("batch", "shape", batch), ("rows", "nat", rows),
                   ("keys", "nat", keys), ("depth", "nat", depth), ("width", "nat", width),
                   ("masking", "bool", masking), ("schedule", "nat", schedule),
                   optional=(("scores", "order", scores, "leftFold"),
                   ("denominator", "order", denominator, "leftFold"),
                   ("values", "order", values, "leftFold"),))


def reduce(*, s, op, dims, keepdim, order="leftFold"):
    """`Op.reduce`, from `[Port.value s]` to `[Port.value (s.reduce dims keepdim)]`; `Op.decode`
    checks `op = Tensor.ReduceOp.max ∨ op = Tensor.ReduceOp.min → ∀ d ∈ dims, 0 < s.extent d`."""
    return _record("reduce", ("s", "shape", s), ("op", "nat", op), ("dims", "nats", dims),
                   ("keepdim", "bool", keepdim), ("order", "order", order))


def mean(*, s, dims, keepdim, order="leftFold"):
    """`Op.mean`, from `[Port.value s]` to `[Port.value (s.reduce dims keepdim)]`."""
    return _record("mean", ("s", "shape", s), ("dims", "nats", dims), ("keepdim", "bool", keepdim),
                   ("order", "order", order))


def contract(*, s, t, dims, batchDims, order="leftFold"):
    """`Op.contract`, from `[Port.value s, Port.value t]` to `[Port.value (s.contract t dims
    batchDims)]`; `Op.decode` checks `s.ContractValid t dims batchDims`."""
    return _record("contract", ("s", "shape", s), ("t", "shape", t), ("dims", "pairs", dims),
                   ("batchDims", "pairs", batchDims), ("order", "order", order))


def maskedSoftmax(*, s, dim, denominator="leftFold"):
    """`Op.maskedSoftmax`, from `[Port.value s, Port.bool s]` to `[Port.value s]`."""
    return _record("maskedSoftmax", ("s", "shape", s), ("dim", "nat", dim),
                   optional=(("denominator", "order", denominator, "leftFold"),))


def slice(*, s, dims, starts, stops, steps, e="scalar"):
    """`Op.slice`, from `[Element.port Port.Role.value e s]` to `[Element.port Port.Role.value e
    (s.slice dims starts stops steps)]`; `Op.decode` checks `s.SliceValid dims starts stops steps`.
    """
    return _record("slice", ("s", "shape", s), ("dims", "nats", dims), ("starts", "nats", starts),
                   ("stops", "nats", stops), ("steps", "nats", steps), ("e", "element", e))


def pad(*, s, low, high, interior, e="scalar"):
    """`Op.pad`, from `[Element.port Port.Role.value e s, Element.port Port.Role.value e []]` to
    `[Element.port Port.Role.value e (s.pad low high interior)]`."""
    return _record("pad", ("s", "shape", s), ("low", "nats", low), ("high", "nats", high),
                   ("interior", "nats", interior), ("e", "element", e))


def indexAt(*, s, dim, index):
    """`Op.indexAt`, from `[Port.value s]` to `[Port.value (List.eraseIdx s ↑dim)]`."""
    return _record("indexAt", ("s", "shape", s), ("dim", "nat", dim), ("index", "nat", index))


def cat(*, s, dim, sizes, e="scalar"):
    """`Op.cat`, from `List.map (fun n ↦ Element.port Port.Role.value e (List.set s (↑dim) n))
    sizes` to `[Element.port Port.Role.value e (List.set s (↑dim) sizes.sum)]`."""
    return _record("cat", ("s", "shape", s), ("dim", "nat", dim), ("sizes", "nats", sizes),
                   ("e", "element", e))


def scatter(*, s, t, reduce, dims, e="scalar"):
    """`Op.scatter`, from `[Element.port Port.Role.value e s, Port.index (List.map s.extent dims)
    t, Element.port Port.Role.value e (t ++ s.eraseAxes dims)]` to `[Element.port Port.Role.value e
    s]`; `Op.decode` checks `dims.Nodup`."""
    return _record("scatter", ("s", "shape", s), ("t", "shape", t), ("reduce", "nat", reduce),
                   ("dims", "nats", dims), ("e", "element", e))


def topkMask(*, s, dim, k):
    """`Op.topkMask`, from `[Port.detached s]` to `[Port.value s]`."""
    return _record("topkMask", ("s", "shape", s), ("dim", "nat", dim), ("k", "nat", k))


def bernoulli(*, s, key):
    """`Op.bernoulli`, from `[Port.frozen []]` to `[Port.value s]`."""
    return _record("bernoulli", ("s", "shape", s), ("key", "nat", key))


def rfft(*, s, dim, n):
    """`Op.rfft`, from `[Port.value s]` to `[Port.value (List.set s (↑dim) (n / 2 + 1) ++ [2])]`;
    `Op.decode` checks `0 < n`."""
    return _record("rfft", ("s", "shape", s), ("dim", "nat", dim), ("n", "nat", n))


def irfft(*, s, dim, n):
    """`Op.irfft`, from `[Port.value (s ++ [2])]` to `[Port.value (List.set s (↑dim) n)]`;
    `Op.decode` checks `0 < n`."""
    return _record("irfft", ("s", "shape", s), ("dim", "nat", dim), ("n", "nat", n))


def selectiveScan(*, s, dim, sharedA, sharedB):
    """`Op.selectiveScan`, from `[Port.value (Tensor.scanCoefficientShape s dim sharedA),
    Port.value (Tensor.scanCoefficientShape s dim sharedB), Port.value s, Port.value (List.eraseIdx
    s ↑dim)]` to `[Port.value s]`."""
    return _record("selectiveScan", ("s", "shape", s), ("dim", "nat", dim),
                   ("sharedA", "bool", sharedA), ("sharedB", "bool", sharedB))


def custom(*, name, inputs, output):
    """`Op.custom`, from `List.map Port.value inputs` to `[Port.value output]`."""
    return _record("custom", ("name", "name", name), ("inputs", "shapes", inputs),
                   ("output", "shape", output))


#: The function of every registered operator, by tag, in the order of `Op`.
BUILDERS = {"relu": relu, "sigmoid": sigmoid, "tanh": tanh, "exp": exp, "abs": abs, "sqrt": sqrt,
            "sin": sin, "cos": cos, "neg": neg, "add": add, "mul": mul, "maximum": maximum,
            "log": log, "detach": detach, "straightThrough": straightThrough, "softplus": softplus,
            "silu": silu, "square": square, "reciprocal": reciprocal, "sub": sub, "div": div,
            "minimum": minimum, "cumsum": cumsum, "safeLogSoftplus": safeLogSoftplus,
            "clamp": clamp, "scale": scale, "elu": elu, "leakyReLU": leakyReLU, "softmax": softmax,
            "logSoftmax": logSoftmax, "linear": linear, "attentionFromScores": attentionFromScores,
            "sort": sort, "topk": topk, "gather": gather, "rand": rand, "randn": randn,
            "sign": sign, "floor": floor, "ceil": ceil, "round": round, "trunc": trunc,
            "frac": frac, "rsqrt": rsqrt, "exp2": exp2, "expm1": expm1, "log2": log2,
            "log10": log10, "log1p": log1p, "tan": tan, "asinh": asinh, "acosh": acosh,
            "atanh": atanh, "atan": atan, "asin": asin, "acos": acos, "erf": erf, "atan2": atan2,
            "fmod": fmod, "remainder": remainder, "hypot": hypot, "copysign": copysign,
            "fmax": fmax, "fmin": fmin, "nanToNum": nanToNum, "select": select, "lerp": lerp,
            "addcmul": addcmul, "addcdiv": addcdiv, "mulDiv": mulDiv,
            "mulDivTangent": mulDivTangent, "mulDivJet": mulDivJet, "gelu": gelu, "sinh": sinh,
            "cosh": cosh, "safeInv": safeInv, "smoothAbs": smoothAbs, "safeDiv": safeDiv,
            "pow": pow, "cumprod": cumprod, "cummax": cummax, "cummin": cummin, "mseLoss": mseLoss,
            "l1Loss": l1Loss, "huberLoss": huberLoss, "hingeLoss": hingeLoss,
            "poissonNLLLoss": poissonNLLLoss, "logCoshLoss": logCoshLoss,
            "binaryCrossEntropy": binaryCrossEntropy,
            "binaryCrossEntropyWithLogits": binaryCrossEntropyWithLogits, "cosineLoss": cosineLoss,
            "crossEntropy": crossEntropy, "distillLoss": distillLoss, "reshape": reshape,
            "permute": permute, "broadcast": broadcast, "fullLike": fullLike, "dropout": dropout,
            "embedding": embedding, "matmul": matmul, "scaledMatmul": scaledMatmul, "conv": conv,
            "pool": pool, "smoothMaxPool": smoothMaxPool, "layerNorm": layerNorm,
            "batchNorm": batchNorm, "batchNormRunning": batchNormRunning,
            "multiheadAttention": multiheadAttention, "convTranspose": convTranspose, "eq": eq,
            "ne": ne, "lt": lt, "le": le, "gt": gt, "ge": ge, "isNaN": isNaN, "isInf": isInf,
            "isFinite": isFinite, "logicalNot": logicalNot, "logicalAnd": logicalAnd,
            "logicalOr": logicalOr, "logicalXor": logicalXor, "bitwiseAnd": bitwiseAnd,
            "bitwiseOr": bitwiseOr, "bitwiseXor": bitwiseXor, "bitwiseNot": bitwiseNot,
            "bitwiseLeftShift": bitwiseLeftShift, "shiftRight": shiftRight,
            "populationCount": populationCount, "countLeadingZeros": countLeadingZeros,
            "mulhi": mulhi, "bitcast": bitcast, "cbrt": cbrt, "special": special,
            "nextafter": nextafter, "frexp": frexp, "fma": fma, "complexUnary": complexUnary,
            "complexPow": complexPow, "argmax": argmax, "argmin": argmin, "flip": flip,
            "broadcastedIota": broadcastedIota, "cast": cast, "encodeIndex": encodeIndex,
            "decodeIndex": decodeIndex, "scaledDotProductAttention": scaledDotProductAttention,
            "reduce": reduce, "mean": mean, "contract": contract, "maskedSoftmax": maskedSoftmax,
            "slice": slice, "pad": pad, "indexAt": indexAt, "cat": cat, "scatter": scatter,
            "topkMask": topkMask, "bernoulli": bernoulli, "rfft": rfft, "irfft": irfft,
            "selectiveScan": selectiveScan, "custom": custom}
