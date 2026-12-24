"""FX node readers of the PyTorch capture: dtypes, shapes, operator matching, payloads and axes.

`_TENSOR_VALUES` maps the name of a placeholder or `get_attr` node to the tensor the capture lifted
for it (a parameter, buffer or constant), and `_graph._reset` empties it at each capture. `_reset`
also records the caller's checker in `_CHECKER`, and `_op_table` reads Lean's op table from it.
The main declarations are `_dtype_of`, `_node_shape`, `_is_op`, `_node_refs`, `_tensor_value`, the
payloads of linear, convolution and normalization nodes, and `_normalize_axis`.

`_node_names` gives the names of an FX node (`_artifact.names`): the module path PyTorch records in
`node.meta["nn_module_stack"]`, the dotted path of `named_modules()` (`model.layers.0.mlp`, Hugging
Face's names), with every other path the same module is reachable by, and for a parameter, buffer
or lifted constant its path in `named_parameters()`, `named_buffers()` or the exported program and
its role. `_LIFTED` holds the role and target of each lifted placeholder of an exported program,
which `_graph._reset` reads from its signature.
"""

from __future__ import annotations

import inspect
import operator

import torch

from ._artifact import _FLOAT8, _bytes, _float8, names
from ._table import op_table


# The element type of each PyTorch dtype `_dtype_of` has met, by the dtype: a name, or a
# descriptor that every call gets a copy of.
_DTYPES = {}


def _dtype_of(value):
    dtype = getattr(value, 'dtype', None)
    try:
        known = _DTYPES.get(dtype)
    except TypeError:
        known = None
    if known is None:
        known = _describe_dtype(dtype)
        try:
            _DTYPES[dtype] = known
        except TypeError:
            pass
    return dict(known) if isinstance(known, dict) else known


def _describe_dtype(dtype):
    name = str(dtype).removeprefix('torch.')
    if name in ('float16', 'bfloat16', 'float32', 'float64', 'bool'): return name
    if name in _FLOAT8:
        return _float8(name)
    if name.startswith(('int', 'uint')) and name.lstrip('uint').isdigit():
        return {'kind': 'integer', 'signed': not name.startswith('uint'),
                'width': int(name.lstrip('uint'))}
    raise NotImplementedError(f'unsupported PyTorch element type: {dtype}')


def _node_dtype(node):
    return _dtype_of(node.meta.get('val', node.meta.get('tensor_meta')))


def _shape_of(value):
    if hasattr(value, "shape"):
        return [int(x) for x in tuple(value.shape)]
    if isinstance(value, (tuple, list)) and value and hasattr(value[0], "shape"):
        return [int(x) for x in tuple(value[0].shape)]
    return []


def _node_shape(node):
    return _shape_of(node.meta.get("val", node.meta.get("tensor_meta")))


def _shape_from_arg(arg):
    return _node_shape(arg) if hasattr(arg, "meta") else []


def _tuple_shapes_of_node(node):
    val = node.meta.get("val", None)
    if isinstance(val, (tuple, list)) and not hasattr(val, "shape"):
        return [_shape_of(x) for x in val]
    tm = node.meta.get("tensor_meta", None)
    if hasattr(tm, "shape"):
        return []
    if isinstance(tm, (tuple, list)):
        return [_shape_of(x) for x in tm]
    return []


def _is_getitem(node):
    return node.op == "call_function" and node.target is operator.getitem


def _is_getattr(node):
    return node.op == "call_function" and node.target is getattr


# The name of each ATen overload `_is_op` and `_target_name` have met, by the overload, which
# PyTorch keeps one of.
_OVERLOADS = {}


def _overload_name(target):
    name = _OVERLOADS.get(target)
    if name is None:
        name = _OVERLOADS[target] = str(target)
    return name


def _target_name(target):
    # An operator's name without `torch.ops.`; a Python function's or class's qualified name, so a
    # report names it rather than its address.
    if inspect.isfunction(target) or inspect.isclass(target):
        return f'{target.__module__}.{target.__qualname__}'
    text = _overload_name(target) if isinstance(target, torch._ops.OpOverload) else str(target)
    return text.replace("torch.ops.", "")


def _is_op(node, aten=(), functions=(), methods=()):
    # ATen overloads have distinct contracts: exp.out writes to an output tensor.
    # FX keeps Python callables or method names, which match by identity or by name. An overload's
    # name is computed once (`_overload_name`).
    if node.op == "call_function":
        if isinstance(node.target, torch._ops.OpOverload):
            return _overload_name(node.target) in aten
        return any(node.target is function for function in functions)
    return node.op == "call_method" and node.target in methods


def _node_refs(obj, node_to_id, strict=False):
    refs = []
    def visit(x):
        if isinstance(x, torch.fx.Node):
            ref = node_to_id.get(x, None)
            if ref is not None:
                refs.append(ref)
            elif strict:
                raise NotImplementedError('graph result has no tensor lowering')
        elif isinstance(x, (tuple, list)):
            for y in x: visit(y)
        elif isinstance(x, dict):
            for y in x.values(): visit(y)
        elif strict:
            raise NotImplementedError('graph return leaves must be tensors')
    visit(obj)
    return refs


def _spatial_tuple(x, rank, default):
    if x is None: return [int(default)] * rank
    if isinstance(x, int): return [int(x)] * rank
    if isinstance(x, (tuple, list)) and len(x) == rank: return [int(v) for v in x]
    raise NotImplementedError(f"expected an integer or length-{rank} spatial tuple, got {x!r}")


def _top_k_mask(node):
    if not _is_op(node, ('aten.scatter.value',)): return None
    base, dim, index, value = (list(node.args) + [None] * 4)[:4]
    if value is None: value = node.kwargs.get('value')
    if not isinstance(value, (int, float)) or float(value) != 1.0: return None
    if not _is_getitem(index) or index.args[1] != 1: return None
    topk = index.args[0]
    if not _is_op(topk, ('aten.topk.default',)): return None
    source, k = topk.args[0], topk.args[1]
    rank = len(_shape_from_arg(source))
    topk_dim = topk.args[2] if len(topk.args) > 2 else topk.kwargs.get('dim', -1)
    largest = topk.args[3] if len(topk.args) > 3 else topk.kwargs.get('largest', True)
    if not largest or _normalize_axis(topk_dim, rank) != rank - 1 or _normalize_axis(dim, rank) != rank - 1: return None
    if not _zeros_like(base) or _shape_from_arg(base) != _shape_from_arg(source): return None
    if _node_dtype(base) != _node_dtype(source) or _node_dtype(node) != _node_dtype(source): return None
    return source, int(k)


# The words of each tensor this capture encoded, by identity, with the tensor and the version it
# had (`_tensor_bits`); `_graph._reset` empties it.
_WORDS = {}


def _tensor_bits(value):
    # The words of `value` (`_artifact._bytes`), each tensor encoded once per capture: again only
    # after an in-place write changed its version. An inference tensor has no version, and none
    # is written in place while a capture runs.
    name = str(value.dtype).removeprefix('torch.')
    if not (name in ('bool', 'float16', 'bfloat16', 'float32', 'float64', *_FLOAT8)
            or name.startswith(('int', 'uint'))):
        raise NotImplementedError(f'no binary word encoding for {name}')
    version = None if value.is_inference() else value._version
    held = _WORDS.get(id(value))
    if held is None or held[0] is not value or held[1] != version:
        held = _WORDS[id(value)] = (value, version, _bytes(value))
    return held[2]


def _binary_payload(name, value):
    return {name + '_bits': _tensor_bits(value), name + '_dtype': _dtype_of(value)}


def _tensor_value(value):
    # A tensor as `IR.loadValue` reads it: its dtype, shape and row-major words.
    return {'dtype': _dtype_of(value), 'shape': list(value.shape), 'bits': _tensor_bits(value)}


def _constant(value):
    return {'kind': 'const', **_tensor_value(value)}


_TENSOR_VALUES = {}

# The constant node of each tensor a lowering reads as an operand without an FX node, by identity,
# with the tensor (`_pointwise._operand`); `_graph._reset` empties it.
_TENSOR_NODES = {}

# The role and target of each lifted placeholder of an exported program, by placeholder name, such
# as ("params", "layers.0.up.weight"). `_graph._reset` fills it from the graph signature.
_LIFTED = {}
_LIFTED_ROLES = {'PARAMETER': 'params', 'BUFFER': 'buffers', 'CONSTANT_TENSOR': 'constants'}


def _read_lifted(signature):
    # The roles and targets of the lifted placeholders of `signature`, None for an FX graph.
    _LIFTED.clear()
    for spec in getattr(signature, 'input_specs', ()):
        role = _LIFTED_ROLES.get(getattr(spec.kind, 'name', ''))
        if role is not None and spec.target is not None:
            _LIFTED[spec.arg.name] = (role, spec.target)


def _aliases(model):
    # Every name of each module, parameter and buffer of `model`, by the object: a module reachable
    # by two attribute paths has both (`named_modules(remove_duplicate=False)`).
    names_of = {}
    for method in ('named_modules', 'named_parameters', 'named_buffers'):
        listing = getattr(model, method, None)
        if listing is None:
            continue
        for name, value in listing(remove_duplicate=False):
            names_of.setdefault(id(value), []).append(name)
    return {name: group for group in names_of.values() for name in group}


def _paths(target, aliases):
    # The paths of the dotted name `target`, it first and then the other names of its object.
    group = [target] + [name for name in aliases.get(target, ()) if name != target]
    return [name.split('.') for name in group if name]


def _node_names(node, model_parameters, aliases):
    # The names of an FX node (`_artifact.names`): a lifted placeholder's or attribute's path and
    # role, and the module path of every other node, None where PyTorch records none.
    # `model_parameters` maps each parameter and buffer name of the model to its role.
    if node.op == 'placeholder' and node.name in _LIFTED:
        role, target = _LIFTED[node.name]
        return names(_paths(target, aliases), role=role)
    if node.op == 'get_attr':
        target = str(node.target)
        return names(_paths(target, aliases), role=model_parameters.get(target, 'constants'))
    stack = node.meta.get('nn_module_stack')
    if not stack:
        return None
    path = list(stack.values())[-1][0]
    return names(_paths(path, aliases)) if isinstance(path, str) else None


def _model_parameters(model):
    # The role of each parameter and buffer of `model` by its name.
    roles = {}
    for method, role in (('named_parameters', 'params'), ('named_buffers', 'buffers')):
        listing = getattr(model, method, None)
        if listing is not None:
            roles.update((name, role) for name, _ in listing(remove_duplicate=False))
    return roles

# The caller's checker for the running capture, which `_graph._reset` records. The capture's
# records follow its op table.
_CHECKER = [None]


def _op_table():
    return op_table(_CHECKER[0])


def _resolve_tensor(value):
    if isinstance(value, torch.Tensor): return value
    if isinstance(value, torch.fx.Node) and value.name in _TENSOR_VALUES: return _TENSOR_VALUES[value.name]
    raise NotImplementedError(f"could not resolve tensor argument {value!r} into the exported payload")


def _known(value):
    # Whether the capture holds the tensor of `value` (`_resolve_tensor`).
    return isinstance(value, torch.Tensor) or \
        isinstance(value, torch.fx.Node) and value.name in _TENSOR_VALUES


def _held_shape(value):
    # The shape of the tensor of `value` where the capture holds it, and else of its FX node.
    return _shape_of(_resolve_tensor(value)) if _known(value) else _shape_from_arg(value)


def _linear_payload(weight, bias, source=None):
    # The dimensions, and the weight and the bias as operands of the node after `source`
    # (`_operands`), the weight first (`_artifact._project`): an FX node, or a tensor the capture
    # holds, which is one constant node (`_pointwise._operand`). A missing bias is zero words of
    # the payload.
    shape = _held_shape(weight)
    if len(shape) != 2:
        raise NotImplementedError(f"linear weight must have rank 2, got shape {tuple(shape)}")
    out_dim, in_dim = (int(value) for value in shape)
    payload = {"out_dim": out_dim, "in_dim": in_dim}
    if bias is None:
        # Word 0 is +0 in every binary format.
        payload.update(bias_bits=[0] * out_dim, bias_dtype=_held_dtype(weight))
    else:
        bias_shape = _held_shape(bias)
        if bias_shape != [out_dim]:
            raise NotImplementedError(f"linear bias must have shape {(out_dim,)}, got {tuple(bias_shape)}")
    payload['_operands'] = [source, weight] + ([] if bias is None else [bias])
    return payload


def _convolution_payload(weight, bias, groups, source=None):
    # The channels, and the weight and the bias as operands of the node after `source`
    # (`_operands`), as for a linear node: the weight in PyTorch's layout, output channels then
    # each group's input channels, which is the IR convolution's kernel operand
    # (`_artifact._project`). A missing bias is zero words of the payload.
    groups = int(groups)
    shape = _held_shape(weight)
    if len(shape) < 3:
        raise NotImplementedError(f"convolution weight must have rank at least 3, got shape {tuple(shape)}")
    if groups <= 0:
        raise NotImplementedError(f"convolution groups must be positive, got {groups}")
    out_channels = int(shape[0])
    in_channels_per_group = int(shape[1])
    if out_channels % groups != 0:
        raise NotImplementedError(f"convolution out_channels={out_channels} is not divisible by groups={groups}")
    in_channels = in_channels_per_group * groups
    payload = {"in_channels": in_channels, "out_channels": out_channels}
    if bias is None:
        # Word 0 is +0 in every binary format.
        payload.update(bias_bits=[0] * out_channels, bias_dtype=_held_dtype(weight))
    else:
        bias_shape = _held_shape(bias)
        if bias_shape != [out_channels]:
            raise NotImplementedError(f"convolution bias must have shape {(out_channels,)}, got {tuple(bias_shape)}")
    payload['_operands'] = [source, weight] + ([] if bias is None else [bias])
    return payload


def _held_dtype(value):
    # The element type of the tensor of `value` where the capture holds it, and else of its FX
    # node.
    return _dtype_of(_resolve_tensor(value)) if _known(value) else _node_dtype(value)


def _normalization(kind, source, eps, attributes, shape, **parameters):
    # A layer_norm or batch_norm node, emitted with its parameters by _emit_structure.
    # A weight, bias or running statistic is an operand after `source`, in the order gamma, beta,
    # mean, var (`_artifact._project`): an FX node, or a tensor the capture holds, one constant node
    # (`_pointwise._operand`). An absent weight or bias is one or zero of the computing dtype over
    # `shape`, in the payload. Both take the root of var + eps as it stands, as PyTorch does, so a
    # negative or NaN sum gives NaN in its row or channel.
    eps = float(eps)
    shape = [int(size) for size in shape]
    operands = []
    for name in ('gamma', 'beta', 'mean', 'var'):
        value = parameters.get(name)
        if value is None:
            continue
        if _held_shape(value) != shape:
            raise NotImplementedError(f'a {kind} {name} of shape '
                                      f'{tuple(_held_shape(value))} over {tuple(shape)}')
        operands.append(parameters.pop(name))
    return {'kind': kind, '_plan': {'op': 'normalization', 'operands': [source, *operands],
            'attributes': {'kind': kind, **attributes}, 'eps': eps,
            'shape': shape, 'parameters': parameters}}


def _reshape_kind():
    # The node's declared shape is the target of a reshape.
    return {"kind": "reshape"}


def _broadcast_kind(source_shape, target_shape):
    # PyTorch broadcasting aligns the source with the trailing target axes.
    start = len(target_shape) - len(source_shape)
    return {"kind": "broadcast", "dims": list(range(start, len(target_shape)))}


def _normalize_axis(axis, rank):
    axis = int(axis)
    axis = axis + rank if axis < 0 else axis
    if axis < 0 or axis >= rank:
        raise NotImplementedError(f"axis {axis} is outside rank {rank}")
    return axis


def _reduction_axes(axis, rank, op_name):
    # PyTorch reduces every axis for dim=None and for an empty dim list.
    raw = tuple(axis) if isinstance(axis, (tuple, list)) else () if axis is None else (axis,)
    raw = raw or range(rank)
    axes = [_normalize_axis(value, rank) for value in raw]
    if len(set(axes)) != len(axes):
        raise NotImplementedError(f"{op_name} has duplicate reduction axes {axes}")
    return axes


_REDUCED_FLOATS = ('bfloat16', 'float16')


def _torch_dtype(dtype):
    if isinstance(dtype, str):
        return getattr(torch, dtype)
    if dtype['kind'] == 'binary':
        return getattr(torch, next(name for name in _FLOAT8 if _float8(name) == dtype))
    return getattr(torch, ('int' if dtype['signed'] else 'uint') + str(dtype['width']))


_FLOATING = ('float64', 'float32', 'bfloat16', 'float16')
# The conversions to a node's dtype (`_emit._lower_kind`). torch.export writes Tensor.cpu() and
# to(device=...) as to.dtype_layout, and to(device, dtype) and to(other) as to.device.
_CONVERSIONS = (('aten._to_copy.default', 'aten.to.dtype', 'aten.to.dtype_layout',
                 'aten.to.device'), (), ('to', 'float', 'double', 'half', 'bfloat16'))
_INT64 = {'kind': 'integer', 'signed': True, 'width': 64}
_INDEX_DTYPES = (_INT64, {'kind': 'integer', 'signed': True, 'width': 32})


def _zeros_like(node):
    return _is_op(node, ('aten.zeros_like.default',))
