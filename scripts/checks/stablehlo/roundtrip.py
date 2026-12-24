"""The round trip of TorchLean's StableHLO emitter, and XLA's runs of the modules it writes.

The cases are the recorded modules of this folder (`records.json`, which JAX, PyTorch through
torch_xla and TensorFlow emitted) and the JAX capture documents of `TorchLeanTest/IR`. For each:

1. The artifact: the importer's (`torchlean.stablehlo.lower`) for a module, the document's own for
   a capture.
2. `torchlean_check --stablehlo` writes its module (`TorchLean.IR.StableHLO.emitJson`), or refuses
   it with the step and the reason.
3. The importer reads that module back, and the artifact it gives is the same graph
   (`same_graph`): the same steps that the outputs read, with the same records, ports, scalars and
   words, in an order in which independent steps may trade places, constants compared by value,
   and a conversion of a constant compared as the constant it computes, which JAX folds when it
   traces the module (NumPy's conversion, as `stablehlo.convert` rounds). A flow is the same flow
   with each block the same graph.
4. XLA runs the module on its CPU backend at the recorded arguments, with the flags
   `torchlean.stablehlo.STRICT_FLAGS`, through the command line that `run … on xla` calls
   (`python -m torchlean.stablehlo execute`), and `torchlean_check --bitwise` finds its outputs to
   be TorchLean's own: `compare` of the artifact's program at the arguments, word for word.

Run it with an interpreter that has JAX 0.12.1 or later:
`python3 -B scripts/checks/stablehlo/roundtrip.py [--checker .lake/build/bin/torchlean_check]`.
It prints one line per case and exits with status 1 if any case fails. The emitter refuses the
cases of `REFUSED`, naming the step.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "languages" / "python"))

from torchlean import _artifact  # noqa: E402

#: The JAX capture documents of `TorchLeanTest/IR`.
DOCUMENTS = ("integer_division", "platform", "random", "reductions", "scales",
             "select_and_scatter", "top_k", "while_batched")
#: The cases the emitter refuses, each with what its refusal says: `reductions.json` computes in a
#: binary format of 580 fraction bits, which StableHLO has no element type for.
REFUSED = {"reductions.json": "step 236: StableHLO has no element type for binary(11,580,"}


def operands(step: dict) -> list[tuple[int, int]]:
    """The references a step reads, in order (`Program.Step.operands`)."""
    (kind, body), = step.items()
    if kind in ("op", "call"):
        return [tuple(r) for r in body["inputs"]]
    if kind == "cast":
        return [tuple(body["source"])]
    if kind == "pullback":
        return [tuple(r) for r in body["inputs"]] + [tuple(r) for rs in body["cotangents"]
                                                     for r in rs]
    if kind == "assert":
        return [tuple(body["holds"]), tuple(body["value"])]
    return []


def _replaced(step: dict, refs: list[Any]) -> dict:
    """The step reading `refs` in place of its operands, in order."""
    (kind, body), = step.items()
    body = dict(body)
    if kind in ("op", "call"):
        body["inputs"] = refs
    elif kind == "cast":
        body["source"] = refs[0]
    elif kind == "assert":
        body["holds"], body["value"] = refs
    elif kind == "pullback":
        count = len(body["inputs"])
        body["inputs"], rest = refs[:count], refs[count:]
        cotangents = []
        for row in body["cotangents"]:
            cotangents.append(rest[:len(row)])
            rest = rest[len(row):]
        body["cotangents"] = cotangents
    return {kind: body}


def _numpy(port: dict, scalar: Any) -> Any:
    """The NumPy type of a port at a scalar, where it has one."""
    import ml_dtypes
    import numpy as np
    (kind, body), = port.items()
    if kind == "bool":
        return np.dtype(np.bool_)
    if kind == "integer":
        return np.dtype(f"{'int' if body['signed'] else 'uint'}{body['width']}")
    if kind in ("value", "frozen", "detached") and isinstance(scalar, dict):
        key = (scalar["exponent_bits"], scalar["fraction_bits"], scalar["bias"],
               scalar["encoding"])
        types = {(5, 10, 15, "ieee"): np.float16, (8, 7, 127, "ieee"): ml_dtypes.bfloat16,
                 (8, 23, 127, "ieee"): np.float32, (11, 52, 1023, "ieee"): np.float64}
        return np.dtype(types[key]) if key in types else None
    return None


def folded(artifact: dict) -> dict:
    """The artifact with each conversion of a constant made the constant it computes, as JAX folds
    a `convert_element_type` of a constant when it traces: NumPy's conversion, which rounds to
    nearest even into a floating-point type and toward zero into an integer type, as
    `stablehlo.convert` does, at the conversions of those roundings only."""
    import numpy as np
    nodes, constants = list(artifact["nodes"]), list(artifact["constants"])
    scalars = artifact["scalars"]
    for i, step in enumerate(nodes):
        if "cast" not in step:
            continue
        cast = step["cast"]
        j = cast["source"][0]
        if "const" not in nodes[j]:
            continue
        source, target = _numpy(nodes[j]["const"], scalars[j]), _numpy(cast["port"], scalars[i])
        if source is None or target is None:
            continue
        floating = target.kind == "f" or target.name == "bfloat16"
        if source.kind in "fV" or floating:
            if cast["rounding"] != ("nearestEven" if floating else "towardZero"):
                continue
        words = np.array(list(constants[j]), dtype=np.uint64)
        values = (words.astype(bool) if source.kind == "b" else
                  words.astype(np.dtype(f"uint{8 * source.itemsize}")).view(source))
        with np.errstate(all="ignore"):
            converted = values.astype(target)
        out = (converted.astype(np.uint8) if target.kind == "b" else
               converted.view(np.dtype(f"uint{8 * target.itemsize}")))
        nodes[i], constants[i] = {"const": cast["port"]}, [int(w) for w in out.reshape(-1)]
    return dict(artifact, nodes=nodes, constants=constants)


def canonical(artifact: dict) -> tuple[list, list]:
    """The steps the outputs read and the outputs, numbered in a canonical order: the inputs by
    index, then each step after the steps it reads, in a depth-first walk from the outputs over
    operands in order. A constant is its port, scalar and words."""
    nodes = artifact["nodes"]
    number: dict[int, int] = {}
    order: list[int] = []

    def key(ref: tuple[int, int]) -> Any:
        j = ref[0]
        if "const" in nodes[j]:
            return ["const", nodes[j], artifact["scalars"][j], artifact["constants"][j]]
        return [number[j], ref[1]]

    for _, i in sorted((step["input"]["index"], i) for i, step in enumerate(nodes)
                       if "input" in step):
        number[i] = len(order)
        order.append(i)
    for root, _ in artifact["outputs"]:
        stack = [(root, 0)]
        while stack:
            j, k = stack.pop()
            if j in number or "const" in nodes[j]:
                continue
            refs = operands(nodes[j])
            if k < len(refs):
                stack.append((j, k + 1))
                stack.append((refs[k][0], 0))
            else:
                number[j] = len(order)
                order.append(j)
    steps = [_artifact.dumps([_replaced(nodes[j], [key(r) for r in operands(nodes[j])]),
                              artifact["scalars"][j], artifact["constants"][j]],
                             sort_keys=True, allow_nan=True)
             for j in order]
    return steps, [key(tuple(r)) for r in artifact["outputs"]]


def same_graph(a: dict, b: dict) -> str | None:
    """None where the artifacts are the same graph (module documentation), else where they
    differ."""
    if ("flow" in a) != ("flow" in b):
        return "one is a flow and the other is not"
    if "flow" in a:
        if a["fuel"] != b["fuel"]:
            return f"fuel {a['fuel']} and {b['fuel']}"
        return _same_flow(a["flow"], b["flow"], "flow")
    (sa, oa), (sb, ob) = canonical(folded(a)), canonical(folded(b))
    for k, (x, y) in enumerate(zip(sa, sb)):
        if x != y:
            return f"step {k}: {x[:160]} and {y[:160]}"
    if len(sa) != len(sb) or oa != ob:
        return f"{len(sa)} and {len(sb)} steps, outputs {oa} and {ob}"
    return None


def _same_flow(f: list, g: list, where: str) -> str | None:
    if f[0] != g[0] or len(f) != len(g):
        return f"{where}: {f[0]} and {g[0]}"
    if f[0] == "block":
        why = same_graph(f[1], g[1])
        return None if why is None else f"{where}: {why}"
    for k, (x, y) in enumerate(zip(f[1:], g[1:])):
        why = (_same_flow(x, y, f"{where}.{f[0]}[{k}]") if isinstance(x, list) else
               None if x == y else f"{where}: {x} and {y}")
        if why:
            return why
    return None


def cases(checker: Path) -> list[tuple[str, dict, list]]:
    """Each case's name, its capture document and its arguments."""
    from torchlean import stablehlo
    records = json.loads((FOLDER / "records.json").read_text())
    found = []
    for name, record in records.items():
        path = FOLDER / name
        module = path.read_bytes() if path.suffix == ".mlirbc" else path.read_text()
        found.append((name, stablehlo.lower(module, checker=[str(checker)]), record["arguments"]))
    for name in DOCUMENTS:
        document = json.loads((ROOT / "TorchLeanTest/IR" / f"{name}.json").read_text())
        found.append((f"{name}.json", document, document["arguments"]))
    return found


def check(name: str, document: dict, arguments: list, checker: Path,
          directory: Path) -> tuple[bool, str]:
    """The round trip and the XLA run of one case: whether it passed, and its line."""
    from torchlean import stablehlo
    source, module = directory / "document.json", directory / "module.mlir"
    source.write_text(_artifact.dumps(document))
    emitted = subprocess.run([str(checker), "--stablehlo", str(source), str(module)],
                             capture_output=True, text=True)
    if emitted.returncode != 0:
        why = emitted.stderr.strip().splitlines()[-1]
        expected = name in REFUSED and REFUSED[name] in why
        return expected, f"{name}: refused{' as expected' if expected else ''}: {why}"
    if name in REFUSED:
        return False, f"{name}: written, where the emitter refuses it"
    back = stablehlo.lower(module.read_text(), checker=[str(checker)])["artifact"]
    why = same_graph(document["artifact"], back)
    if why is not None:
        return False, f"{name}: another graph: {why}"
    request = directory / "request.json"
    request.write_text(json.dumps({"arguments": arguments, "platform": "cpu"}))
    environment = dict(os.environ, XLA_FLAGS=" ".join(stablehlo.STRICT_FLAGS),
                       PYTHONPATH=str(ROOT / "languages" / "python"))
    run = subprocess.run([sys.executable, "-B", "-m", "torchlean.stablehlo", "execute",
                          str(module), str(request)], capture_output=True, text=True,
                         env=environment)
    if run.returncode != 0:
        return False, f"{name}: XLA failed: {run.stderr.strip()[-400:]}"
    outputs = json.loads(run.stdout)["outputs"]
    compared = {key: value for key, value in document.items()
                if key not in ("reference_outputs", "eager_reference_outputs")}
    compared.update(arguments=arguments, reference_outputs=outputs)
    compared.setdefault("frontend", "stablehlo")
    compared.setdefault("declared_types", [])
    source.write_text(_artifact.dumps(compared))
    report = subprocess.run([str(checker), "--bitwise", str(source), "types", "compare"],
                            capture_output=True, text=True)
    if report.returncode != 0:
        return False, f"{name}: XLA's outputs are not TorchLean's: {report.stdout.strip()[:400]}"
    return True, f"{name}: the same graph; XLA on CPU agrees with TorchLean bit for bit"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checker", type=Path,
                        default=ROOT / ".lake/build/bin/torchlean_check")
    args = parser.parse_args(argv)
    failed = 0
    with tempfile.TemporaryDirectory() as scratch:
        for name, document, arguments in cases(args.checker):
            ok, line = check(name, document, arguments, args.checker, Path(scratch))
            print(line)
            failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
