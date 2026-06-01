#!/usr/bin/env python3
"""Generate attention-profile artifacts for scale-invariant attention.

The experiment follows the paper's Gaussian-logit analysis: IID standard normal
base logits are transformed by each attention scheme, softmaxed, and summarized
over logarithmic token ranges. The raw metrics are written for eval/ to score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scale_invariant_attention import (
    attention_entropy,
    logn_transform,
    stable_softmax,
    transform_logits,
)


METHODS = ("no_scale", "logn", "scale_invariant")


def range_summaries(weights: np.ndarray, ranges: list[tuple[int, int]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for start, end in ranges:
        region = weights[:, start:end]
        region_mass = region.sum(axis=1)
        region_dist = region / np.clip(region_mass[:, None], 1e-300, None)
        out[f"{start}_{end}"] = {
            "mass_mean": float(region_mass.mean()),
            "mass_std": float(region_mass.std(ddof=1)),
            "entropy_mean": float(attention_entropy(region_dist).mean()),
            "entropy_std": float(attention_entropy(region_dist).std(ddof=1)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/attention_analysis/metrics.json")
    parser.add_argument("--sequence-length", type=int, default=65536)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--logn-scale", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    base = rng.standard_normal((args.samples, args.sequence_length), dtype=np.float64)

    # t = 0 is the immediately previous token in this simulation. Ranges are
    # logarithmic and mirror the paper's examples: 10-100, 100-1000, ...
    ranges = [(10, 100), (100, 1000), (1000, 10000), (10000, args.sequence_length)]
    result = {
        "metadata": {
            "sequence_length": args.sequence_length,
            "samples": args.samples,
            "tau": args.tau,
            "logn_scale": args.logn_scale,
            "seed": args.seed,
            "ranges": ranges,
        },
        "methods": {},
    }

    for method in METHODS:
        if method == "scale_invariant":
            logits = transform_logits(base, tau=args.tau)
        elif method == "logn":
            logits = logn_transform(base, scale=args.logn_scale)
        else:
            logits = base

        weights = stable_softmax(logits)
        local_mass = weights[:, :100].sum(axis=1)
        result["methods"][method] = {
            "global_entropy_mean": float(attention_entropy(weights).mean()),
            "global_entropy_std": float(attention_entropy(weights).std(ddof=1)),
            "local_100_mass_mean": float(local_mass.mean()),
            "local_100_mass_std": float(local_mass.std(ddof=1)),
            "ranges": range_summaries(weights, ranges),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

