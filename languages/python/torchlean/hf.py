"""The Hugging Face bridge: a model's configuration into a TorchLean graph.

``from_hf(source, out)`` takes a Hugging Face model, a repository id or a local directory, and

1. reads its configuration through ``transformers``' config object (``AutoConfig``);
2. builds the model on fake tensors (``FakeTensorMode``, no memory and no weights), or with its
   weights when ``weights=True``, which is the only case that downloads them, and exports the
   forward pass in evaluation mode with ``torch.export`` under ``torch.no_grad()``, at
   ``input_ids`` of shape ``(1, sequence)``. The graph keeps the module paths Hugging Face prints
   (``model.layers.0.self_attn.q_proj``). Without weights the parameters and buffers are inputs of
   the graph after ``input_ids``, in the exported signature's order, each named by its path and
   role (``IR.Names``);
3. lowers the graph through TorchLean's PyTorch importer and writes ``graph.json``, the capture
   document. With the package ``torchlean_spec`` of SpecLib's ``Repos/TorchLean`` installed it also
   writes ``Base.lean``, a base spec of the model to edit (``torchlean_spec.base_spec``).

A model that needs ``trust_remote_code`` is refused unless the caller passes it. Every failure
names its stage (``configuration``, ``construction``, ``tracing``, ``lowering`` or ``mapping``) and
what PyTorch or the importer named, such as an operator torch.export or the importer does not take.
From a shell: ``python -m torchlean.hf SOURCE --out DIR``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
from typing import Any

from . import _artifact, _spec


class Refusal(RuntimeError):
    """A model the bridge does not export, with the stage that refused it."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"{stage}: {message}")
        self.stage = stage


@dataclass
class Export:
    """What ``from_hf`` made: the capture document of the graph, the text of ``Base.lean`` and the
    name of its spec (each None without the package ``torchlean_spec``, and the name also where the
    configuration gives the spec no line), the attention implementation the graph was exported
    with, the configuration values and library versions the export read, and the files it wrote, if
    any."""

    document: dict[str, Any]
    spec: str | None
    name: str | None
    attn_implementation: str
    recorded: dict[str, Any]
    files: list[Path] = field(default_factory=list)


def _module(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        raise Refusal("configuration", f"the bridge needs {name}: {error}") from error


def _configuration(source: str, trust_remote_code: bool):
    transformers = _module("transformers")
    try:
        return transformers.AutoConfig.from_pretrained(source, trust_remote_code=trust_remote_code)
    except ValueError as error:
        if "trust_remote_code" in str(error) and not trust_remote_code:
            raise Refusal("configuration", f"{source} needs its own code to build: pass "
                          "trust_remote_code=True to run it") from error
        raise Refusal("configuration", f"{source}: {error}") from error
    except OSError as error:
        raise Refusal("configuration", f"{source}: {error}") from error


def _model_class(config, trust_remote_code: bool):
    # The class the checkpoint names (`config.architectures`), else the causal LM or base model the
    # auto classes map the configuration to.
    transformers = _module("transformers")
    for name in getattr(config, "architectures", None) or ():
        cls = getattr(transformers, name, None)
        if isinstance(cls, type):
            return cls, False
    auto = transformers.AutoModelForCausalLM
    if type(config) not in auto._model_mapping and \
            not (trust_remote_code and getattr(config, "auto_map", None)):
        auto = transformers.AutoModel
    return auto, True


def _build(source, config, weights, attn_implementation, trust_remote_code):
    cls, auto = _model_class(config, trust_remote_code)
    options = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    if auto:
        options["trust_remote_code"] = trust_remote_code
    try:
        if weights:
            model = cls.from_pretrained(source, config=config, **options)
        else:
            from torch._subclasses.fake_tensor import FakeTensorMode
            with FakeTensorMode(allow_non_fake_inputs=True):
                model = cls.from_config(config, **options) if auto else \
                    cls._from_config(config, **options)
    except Exception as error:
        raise Refusal("construction", f"{cls.__name__}: {type(error).__name__}: {error}") \
            from error
    return model.eval()


def _sequence(config, sequence):
    text = config.get_text_config()
    limit = getattr(text, "max_position_embeddings", None)
    if sequence is None:
        sequence = 8 if limit is None else min(8, int(limit))
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        raise ValueError("sequence must be a positive integer")
    if limit is not None and sequence > limit:
        raise ValueError(f"sequence {sequence} is above max_position_embeddings {limit}")
    return sequence, limit


def _export(model, sequence, weights, checker):
    # torch.export of the forward pass at input ids of shape (1, sequence), and its lowering.
    import torch
    from . import _lower_pytorch_graph, _preserve_random_state
    from ._compiler import _capture_scope
    from ._graph import _export_inputs, _torch_state

    reads = getattr(model, "main_input_name", "input_ids")
    if reads != "input_ids":
        raise Refusal("tracing", f"{type(model).__name__} reads {reads}, and the bridge exports "
                      "at input_ids")
    keywords = {"input_ids": torch.zeros((1, sequence), dtype=torch.long)}
    if "use_cache" in inspect.signature(model.forward).parameters:
        keywords["use_cache"] = False
    with _torch_state(), _capture_scope(), _preserve_random_state(), torch.no_grad():
        try:
            exported = torch.export.export(model, (), kwargs=keywords)
        except Exception as error:
            raise Refusal("tracing", f"torch.export raised {type(error).__name__}: {error}") \
                from error
        names, values = _export_inputs(exported, weights)
        try:
            document, _ = _lower_pytorch_graph(model, exported.graph, names, tensor_values=values,
                                               signature=exported.graph_signature,
                                               checker=checker,
                                               dialect=getattr(exported, "dialect", None))
        except NotImplementedError as error:
            raise Refusal("lowering", str(error)) from error
    return document


def _quantization(source, config) -> dict[str, Any] | None:
    # The configuration of the checkpoint's quantization, from `quantization_config` or ModelOpt's
    # `hf_quant_config.json`, or None.
    quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        quantization = _quant_file(source)
    if quantization is None or isinstance(quantization, dict):
        return quantization
    return quantization.to_dict()


def _quant_file(source):
    path = Path(source) / "hf_quant_config.json"
    if not path.is_file():
        try:
            from transformers.utils import cached_file
            found = cached_file(source, "hf_quant_config.json",
                                _raise_exceptions_for_missing_entries=False)
        except Exception:
            found = None
        if found is None:
            return None
        path = Path(found)
    return json.loads(path.read_text(encoding="utf-8"))


def _recorded(config, attn_implementation, sequence, limit, quantization) -> dict[str, Any]:
    # Every configuration value the export read, the attention implementation and the versions.
    import torch
    import transformers
    values = config.to_diff_dict()
    values.pop("transformers_version", None)
    text = config.get_text_config()
    values["rope_scaling"] = getattr(text, "rope_scaling", None)
    values["max_position_embeddings"] = limit
    values["attn_implementation"] = attn_implementation
    values["sequence"] = sequence
    if quantization is not None:
        values["quantization"] = quantization
    values["versions"] = {"transformers": transformers.__version__, "torch": torch.__version__}
    return values


def from_hf(source: str | Path, out: str | Path | None = None, *, weights: bool = False,
            attn_implementation: str | None = None, trust_remote_code: bool = False,
            sequence: int | None = None, checker=None) -> Export:
    """Export the Hugging Face model ``source`` (a repository id or a local directory) into a
    TorchLean graph, written to ``out/graph.json`` when ``out`` is given, and, with the package
    ``torchlean_spec`` installed, its base spec, written to ``out/Base.lean``.

    ``attn_implementation`` is the attention the model is built with (``config.json`` never
    records it; by default, what ``transformers`` resolves). ``sequence`` is the length of the
    exported ``input_ids``, at most ``max_position_embeddings`` (8 or that limit by default):
    ``torch.export`` specializes the graph to it. ``weights=True`` loads the checkpoint and keeps
    its tensors as the graph's constants; without it nothing but the configuration is read.
    ``checker`` is the checker whose op table the records follow, as in ``verify``. Existing files
    are never replaced."""
    if not isinstance(weights, bool) or not isinstance(trust_remote_code, bool):
        raise TypeError("weights and trust_remote_code are True or False")
    source = str(source)
    config = _configuration(source, trust_remote_code)
    sequence, limit = _sequence(config, sequence)
    specs = _spec.package()
    files = []
    if out is not None:
        out = Path(out)
        files = [out / "graph.json"] + ([out / "Base.lean"] if specs is not None else [])
        existing = [str(path) for path in files if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to replace {', '.join(existing)}")
    model = _build(source, config, weights, attn_implementation, trust_remote_code)
    attn = getattr(model.config, "_attn_implementation", None) or "eager"
    document = _export(model, sequence, weights, checker)
    try:
        recorded = _recorded(config, attn, sequence, limit, _quantization(source, config))
        name, spec = (None, None) if specs is None else specs.base_spec(model, config, recorded)
    except Exception as error:
        raise Refusal("mapping", f"{type(error).__name__}: {error}") from error
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        with files[0].open("x", encoding="utf-8") as handle:
            handle.write(_artifact.dumps(document, sort_keys=True) + "\n")
        if spec is not None:
            with files[1].open("x", encoding="utf-8") as handle:
                handle.write(spec)
    return Export(document, spec, name, attn, recorded, files)


def main(argv=None) -> None:
    """The command line ``python -m torchlean.hf SOURCE --out DIR``."""
    parser = argparse.ArgumentParser(
        prog="python -m torchlean.hf",
        description="Export a Hugging Face model into a TorchLean graph, and its base spec with "
                    "the package torchlean_spec")
    parser.add_argument("source", help="a repository id or a local model directory")
    parser.add_argument("--out", required=True, help="the directory of graph.json, and of Base.lean")
    parser.add_argument("--weights", action="store_true",
                        help="load the checkpoint and keep its tensors in the graph")
    parser.add_argument("--attn-implementation", default=None,
                        help="the attention to build the model with (default: transformers')")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="run the repository's own code to build the model")
    parser.add_argument("--sequence", type=int, default=None,
                        help="the length of the exported input_ids")
    args = parser.parse_args(argv)
    try:
        exported = from_hf(args.source, args.out, weights=args.weights,
                           attn_implementation=args.attn_implementation,
                           trust_remote_code=args.trust_remote_code, sequence=args.sequence)
    except (Refusal, FileExistsError, ValueError) as error:
        parser.exit(1, f"torchlean.hf: {error}\n")
    steps = len(exported.document["artifact"].get("nodes", []))
    spec = f"and {exported.files[1]}" if exported.spec is not None else \
        "and no base spec, which needs the package torchlean_spec of SpecLib's Repos/TorchLean"
    print(f"wrote {exported.files[0]} ({steps} steps, {exported.attn_implementation} attention) "
          f"{spec}")


if __name__ == "__main__":
    main()
