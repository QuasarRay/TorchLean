#!/usr/bin/env python3
"""Count the operators of PyTorch, JAX, ONNX and StableHLO that the Python importers take.

  import_coverage.py SOURCE        the counts of one source as JSON: aten, jax, onnx or stablehlo

The operators of a source are those its own release lists, and what becomes of each is read from
the importer's tables and dispatch in `languages/python/torchlean`:

* `aten`: the overloads that PyTorch tags as core ATen (`torch.Tag.core`). One is taken when the
  PyTorch importer names it, in full or as a pattern over a table, or when it is a backward operator
  that `_pullback.py` replaces by the pullback of a forward operator the importer names.
* `jax`: the primitives that exist once `jax.lax`, `jax.random` and `jax.scipy.linalg` are loaded.
  One is taken when a branch or a table of the JAX importer has its name.
* `onnx`: the operators of the default domain in `onnx.defs` that are not deprecated. One is taken
  when `onnx.py` registers a rule for it, or is `If`, which it reads as a conditional.
* `stablehlo`: the operations of the dialect in `jaxlib`. One is taken when `stablehlo.py` has it
  in its elementwise table or has a method of its name.

An operator that is not taken is refused by name when a model uses it. `between` counts those that
communicate between devices: the primitives of `jax.lax.parallel`, and the StableHLO operations with
a channel or replica groups. `figures.py --import-coverage` saves the output in the data file of
the plots.
"""

import argparse
import ast
import gc
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "languages/python/torchlean"


def constants(*trees):
    """The strings and the numbers, as words, that the code writes out."""
    return {str(n.value) for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Constant)}


def tables(tree):
    """The values of the module's own names, by name."""
    return {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}


def templates(tree):
    """(pattern, words) for every name `aten.*` that the code writes with a hole: the names it may
    stand for are those with a word of the loops around it in each hole."""
    known = tables(tree)

    def visit(node, loops):
        if isinstance(node, ast.JoinedStr):
            parts = [re.escape(v.value) if isinstance(v, ast.Constant) else r"(\w+?)"
                     for v in node.values]
            if parts[0].startswith("aten"):
                named = [known[n.id] for loop in loops for n in ast.walk(loop)
                         if isinstance(n, ast.Name) and n.id in known]
                yield re.compile("".join(parts)), constants(*loops, *named)
        inner = [node.iter] if isinstance(node, ast.For) else \
            [g.iter for g in getattr(node, "generators", ())]
        for child in ast.iter_child_nodes(node):
            yield from visit(child, loops + inner)

    return list(visit(tree, []))


def compared(module, functions):
    """The names that `functions` of `module` compare a primitive's `name` with."""
    named = set()
    for function in functions:
        for n in ast.walk(function):
            if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and n.left.id == "name" \
                    and isinstance(n.ops[0], (ast.Eq, ast.In)):
                try:
                    value = eval(compile(ast.Expression(n.comparators[0]), "", "eval"), vars(module))
                except NameError:  # a table of the function itself
                    local = {t.id: a.value for a in ast.walk(function) if isinstance(a, ast.Assign)
                             for t in a.targets if isinstance(t, ast.Name)}
                    table = local.get(getattr(n.comparators[0], "id", None))
                    value = constants(*table.keys) if isinstance(table, ast.Dict) else ()
                named |= {value} if isinstance(value, str) else set(value)
    return named


def aten():
    import torch
    from torchlean import _pullback
    core = set()
    for name in torch._C._dispatch_get_all_op_names():
        namespace, _, rest = name.partition("::")
        base, _, overload = rest.partition(".")
        if namespace == "aten":
            overload = overload or "default"
            op = getattr(getattr(torch.ops.aten, base, None), overload, None)
            if op is not None and torch.Tag.core in op.tags:
                core.add(f"aten.{base}.{overload}")
    named = set()
    for file in PACKAGE.glob("*.py"):
        tree = ast.parse(file.read_text())
        named |= {c for c in constants(tree) if re.fullmatch(r"aten\.\w+\.\w+", c)}
        for pattern, words in templates(tree):
            named |= {op for op in core if (m := pattern.fullmatch(op)) and words.issuperset(m.groups())}
    formulas = _pullback.formulas()
    named |= {op for op in core for rows in [formulas.get(_pullback._SPECIALIZED.get(op, (op,))[0], ())]
              if any(_pullback._target_name(forward) in named for forward, _, _ in rows)}
    return torch.__version__, core, named, set()


def jax():
    import jax
    import jax.random
    import jax.scipy.linalg
    from torchlean import _jax_complex, _jax_composed, jaxpr
    primitive = jax.extend.core.Primitive
    primitives = {o.name for o in gc.get_objects() if isinstance(o, primitive)}
    primitives.discard(jaxpr._IR_OPERATOR.name)
    named = set()
    for module in (jaxpr, _jax_complex, _jax_composed):
        tree = ast.parse(Path(module.__file__).read_text())
        named |= compared(module, [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)])
    between = {o.name for o in vars(jax._src.lax.parallel).values() if isinstance(o, primitive)}
    return jax.__version__, primitives, named - set(jaxpr._REFUSED), between


def onnx():
    import onnx
    from torchlean import onnx as importer
    schemas = {s.name for s in onnx.defs.get_all_schemas() if s.domain == "" and not s.deprecated}
    return onnx.__version__, schemas, set(importer._RULES) | {"If"}, set()


def stablehlo():
    import jaxlib
    from jaxlib.mlir.dialects import stablehlo as dialect
    from torchlean import stablehlo as importer
    # `return` ends a region and computes nothing.
    classes = {c.OPERATION_NAME.removeprefix("stablehlo."): c for c in vars(dialect).values()
               if hasattr(c, "OPERATION_NAME")}
    operations = set(classes) - {"return"}
    between = {name for name, c in classes.items()
               if hasattr(c, "channel_handle") or hasattr(c, "replica_groups")}
    methods = {m[1:] for c in vars(importer).values() if isinstance(c, type) for m in vars(c)
               if m[0] == "_" and m[1:] in operations}
    taken = methods | set(importer._ELEMENTWISE)
    return jaxlib.__version__, operations, taken - set(importer._REFUSED), between


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("source", choices=["aten", "jax", "onnx", "stablehlo"])
    a = p.parse_args()
    sys.path.insert(0, str(PACKAGE.parent))
    version, operators, taken, between = globals()[a.source]()
    missing = operators - taken
    record = {"source": a.source, "version": version, "total": len(operators),
              "taken": len(operators & taken), "between": len(missing & between),
              "missing": sorted(missing)}
    json.dump(record, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
