#!/usr/bin/env python3
"""Generate attention-profile artifacts for scale-invariant attention.

The experiment follows the paper's Gaussian-logit analysis: IID standard normal
base logits are transformed by each attention scheme, softmaxed, and summarized
over logarithmic token ranges. The raw metrics are written for eval/ to score.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from scale_invariant_attention import (
    logn_multiplier,
    scale_invariant_tables,
)


METHODS = ("no_scale", "logn", "scale_invariant")


class RunningStats:
    def __init__(self) -> None:
        self.n = 0
        self.total = 0.0
        self.total_sq = 0.0

    def add(self, value: float) -> None:
        self.n += 1
        self.total += value
        self.total_sq += value * value

    def mean(self) -> float:
        return self.total / self.n

    def std(self) -> float:
        if self.n < 2:
            return 0.0
        variance = (self.total_sq - self.total * self.total / self.n) / (self.n - 1)
        return math.sqrt(max(variance, 0.0))


def weighted_entropy(weight_sum: float, weight_log_weight_sum: float) -> float:
    if weight_sum <= 0.0:
        return 0.0
    return math.log(weight_sum) - weight_log_weight_sum / weight_sum


def summarize_sample(logits: list[float], ranges: list[tuple[int, int]]) -> tuple[float, float, list[tuple[float, float]]]:
    max_logit = max(logits)
    weights = [math.exp(x - max_logit) for x in logits]
    z = sum(weights)
    w_log_w = sum(w * math.log(max(w, 1e-300)) for w in weights)
    global_entropy = weighted_entropy(z, w_log_w)
    local_100_mass = sum(weights[:100]) / z

    range_values = []
    for start, end in ranges:
        region = weights[start:end]
        mass = sum(region)
        region_w_log_w = sum(w * math.log(max(w, 1e-300)) for w in region)
        range_values.append((mass / z, weighted_entropy(mass, region_w_log_w)))
    return global_entropy, local_100_mass, range_values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/attention_analysis/metrics.json")
    parser.add_argument("--sequence-length", type=int, default=65536)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--logn-scale", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    si_a, si_m = scale_invariant_tables(args.sequence_length, tau=args.tau)
    logn = logn_multiplier(args.sequence_length, scale=args.logn_scale)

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
        "methods": {
            method: {
                "global_entropy": RunningStats(),
                "local_100_mass": RunningStats(),
                "ranges": {
                    f"{start}_{end}": {"mass": RunningStats(), "entropy": RunningStats()}
                    for start, end in ranges
                },
            }
            for method in METHODS
        },
    }

    for _ in range(args.samples):
        base = [rng.gauss(0.0, 1.0) for _ in range(args.sequence_length)]
        logits_by_method = {
            "no_scale": base,
            "logn": [x * logn for x in base],
            "scale_invariant": [x * si_a[t] + si_m[t] for t, x in enumerate(base)],
        }
        for method, logits in logits_by_method.items():
            global_entropy, local_mass, range_values = summarize_sample(logits, ranges)
            method_stats = result["methods"][method]
            method_stats["global_entropy"].add(global_entropy)
            method_stats["local_100_mass"].add(local_mass)
            for (start, end), (mass, entropy) in zip(ranges, range_values):
                range_stats = method_stats["ranges"][f"{start}_{end}"]
                range_stats["mass"].add(mass)
                range_stats["entropy"].add(entropy)

    serializable = {k: v for k, v in result.items() if k != "methods"}
    serializable["methods"] = {}
    for method, stats in result["methods"].items():
        serializable["methods"][method] = {
            "global_entropy_mean": stats["global_entropy"].mean(),
            "global_entropy_std": stats["global_entropy"].std(),
            "local_100_mass_mean": stats["local_100_mass"].mean(),
            "local_100_mass_std": stats["local_100_mass"].std(),
            "ranges": {},
        }
        for key, range_stats in stats["ranges"].items():
            serializable["methods"][method]["ranges"][key] = {
                "mass_mean": range_stats["mass"].mean(),
                "mass_std": range_stats["mass"].std(),
                "entropy_mean": range_stats["entropy"].mean(),
                "entropy_std": range_stats["entropy"].std(),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(serializable, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
