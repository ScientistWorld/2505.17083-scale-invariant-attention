#!/usr/bin/env python3
"""Evaluate attention-profile artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


REFERENCE_METHOD_NAMES = {
    "no_scale": "no_scale_gaussian",
    "logn": "logn_gaussian",
    "scale_invariant": "scale_invariant_gaussian",
}


def coefficient_of_variation(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=0) / np.clip(arr.mean(), 1e-300, None))


def entropy_log_slope(ranges: dict[str, dict[str, float]]) -> float:
    xs = []
    ys = []
    for key, stats in ranges.items():
        start, end = [int(x) for x in key.split("_")]
        midpoint = np.sqrt(start * end)
        xs.append(np.log(midpoint))
        ys.append(stats["entropy_mean"])
    slope, _ = np.polyfit(np.asarray(xs), np.asarray(ys), deg=1)
    return float(slope)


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
            "max_range_mass_share": float(max(masses) / np.clip(sum(masses), 1e-300, None)),
            "mean_range_entropy": float(np.mean(entropies)),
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
