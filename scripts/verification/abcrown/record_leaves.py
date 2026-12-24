#!/usr/bin/env python3
"""Run α,β-CROWN on one property and record the leaves of its branch and bound.

α,β-CROWN prunes a domain once its bound exceeds the threshold, and keeps no list of them. This
script runs its own entry point with the functions wrapped that drop them, after the bounds of a
batch of ReLU splits and at the filter of input splits, and records the history of the splits of a
domain, or its input box. `scripts/verification/branch/prove.py --leaves` reads the file. α,β-CROWN
itself is not changed, and everything recorded is untrusted.

    python3 record_leaves.py --abcrown <checkout>/complete_verifier --output leaves.json -- \
        --config exp_configs/vnncomp22/mnistfc.yaml --onnx_path net.onnx --vnnlib_path p.vnnlib

The output is an object with the `verdict` and the wall-clock `seconds` that α,β-CROWN reports, the
number of `domains` it visited, the sizes of the split `layers` in the order of its graph, and the
`leaves`. A leaf has the rows `c` and thresholds `rhs` of the unsafe conjunction (the leaf shows
`c y > rhs` for one row) with either `phases`, a list of `[layer, entry, active]`, or `box`, the
lower and the upper ends of the inputs.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--abcrown", required=True, help="the complete_verifier directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-leaves", type=int, default=1000000,
                        help="stop recording beyond this many")
    parser.add_argument("arguments", nargs="*", help="arguments of abcrown.py, after `--`")
    options = parser.parse_args()
    output = Path(options.output).resolve()
    results = Path(f"{output}.verdict").resolve()
    os.chdir(options.abcrown)
    sys.path.insert(0, os.getcwd())

    import torch
    import abcrown
    from beta_CROWN_solver import LiRPANet
    from input_split.branching_domains import UnsortedInputDomainList

    leaves: list[dict] = []
    layers: dict[str, int] = {}
    sizes: list[int] = []

    def record(leaf: dict, c, rhs) -> None:
        if len(leaves) < options.max_leaves:
            leaves.append({"c": c.tolist(), "rhs": rhs.tolist(), **leaf})

    # The steps that turn the bounds of a batch of domains into the packet for the domain list.
    for name in ("update_bounds_precompute_extract", "update_bounds_precompute_biccos_extract",
                 "update_bounds_extract_no_mask_no_precompute"):
        def wrap(extract):
            @functools.wraps(extract)
            def extract_recorded(self, *args, core_ctx, **kwargs):
                if not layers:
                    for node in self.net.get_splittable_activations():
                        for read in node.inputs:
                            if read.perturbed:
                                layers[read.name] = len(sizes)
                                sizes.append(int(torch.tensor(read.output_shape[1:]).prod()))
                histories = (kwargs if "history" in kwargs else kwargs["d"])["history"]
                thresholds = core_ctx.decision_thresh.to(core_ctx.lb.device)
                for i in torch.nonzero((core_ctx.lb > thresholds).any(1)).flatten().tolist():
                    phases = [[layers[layer], int(entry), int(sign > 0)]
                              for layer, history in histories[i].items()
                              for entry, sign in zip(history[0], history[1])]
                    record({"phases": phases}, core_ctx.c[i], thresholds[i])
                return extract(self, *args, core_ctx=core_ctx, **kwargs)
            return extract_recorded
        setattr(LiRPANet, name, wrap(getattr(LiRPANet, name)))

    # The step that drops the boxes whose bound exceeds the threshold.
    keep_unverified = UnsortedInputDomainList.filter_verified_domains

    @functools.wraps(keep_unverified)
    def filter_recorded(batch, lb, dm_l, dm_u, alpha, cs, threshold, *args, **kwargs):
        for i in torch.nonzero((lb > threshold).any(1)).flatten().tolist():
            record({"box": [dm_l[i].flatten().tolist(), dm_u[i].flatten().tolist()]}, cs[i],
                   threshold[i])
        return keep_unverified(batch, lb, dm_l, dm_u, alpha, cs, threshold, *args, **kwargs)

    UnsortedInputDomainList.filter_verified_domains = staticmethod(filter_recorded)

    begun = time.monotonic()
    verifier = abcrown.ABCROWN(args=[*options.arguments, "--results_file", str(results)])
    verifier.main()
    seconds = time.monotonic() - begun
    verdict = results.read_text().split()[0] if results.exists() else "none"
    output.write_text(json.dumps({
        "verdict": verdict, "seconds": round(seconds, 3),
        "domains": int(sum(entry[2] for entry in verifier.logger.bab_ret)),
        "layers": sizes, "leaves": leaves}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
