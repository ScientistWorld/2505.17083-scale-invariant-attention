#!/usr/bin/env python3
"""Evaluate attention-profile artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REFERENCE_METHOD_NAMES = {
    "no_scale": "no_scale_gaussian",
    "logn": "logn_gaussian",
    "scale_invariant": "scale_invariant_gaussian",
}


def coefficient_of_variation(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(variance) / max(mean, 1e-300)


def entropy_log_slope(ranges: dict[str, dict[str, float]]) -> float:
    xs = []
    ys = []
    for key, stats in ranges.items():
        start, end = [int(x) for x in key.split("_")]
        midpoint = math.sqrt(start * end)
        xs.append(math.log(midpoint))
        ys.append(stats["entropy_mean"])
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    return numerator / denominator


def evaluate(artifact: Path) -> dict:
    raw = json.loads(artifact.read_text())
    results = {}
    for raw_name, method in raw["methods"].items():
        ranges = method["ranges"]
        masses = [v["mass_mean"] for v in ranges.values()]
        entropies = [v["entropy_mean"] for v in ranges.values()]
        results[REFERENCE_METHOD_NAMES[raw_name]] = {
            "range_mass_cv": coefficient_of_variation(masses),
            "entropy_log_slope": entropy_log_slope(ranges),
            "local_100_mass": method["local_100_mass_mean"],
            "global_entropy": method["global_entropy_mean"],
            "max_range_mass_share": max(masses) / max(sum(masses), 1e-300),
            "mean_range_entropy": sum(entropies) / len(entropies),
        }
    return {
        "experiments": {
            "gaussian_attention_profile": {
                "results": results,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/attention_analysis/metrics.json")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()
    scores = evaluate(Path(args.artifact))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
