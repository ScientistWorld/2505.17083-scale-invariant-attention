#!/usr/bin/env python3
"""Held-out test-slice evaluator for attention-profile artifacts.

This evaluator reads method-produced summary artifacts. It does not import or
run method code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


METHOD_NAME_ALIASES = {
    "no_scale": "no_scale_gaussian",
    "logn": "logn_gaussian",
    "scale_invariant": "scale_invariant_gaussian",
}

TEST_RANGE_INDICES = {1, 3}
EXPERIMENT = "gaussian_attention_profile"


def public_method_name(raw_name: str) -> str:
    return METHOD_NAME_ALIASES.get(raw_name, raw_name)


def coefficient_of_variation(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(variance) / max(mean, 1e-300)


def sorted_ranges(ranges: dict[str, dict[str, float]]) -> list[tuple[str, dict[str, float]]]:
    def key(item: tuple[str, dict[str, float]]) -> tuple[int, int]:
        start, end = [int(x) for x in item[0].split("_")]
        return start, end

    return sorted(ranges.items(), key=key)


def select_test_ranges(ranges: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    ordered = sorted_ranges(ranges)
    selected = {name: stats for idx, (name, stats) in enumerate(ordered) if idx in TEST_RANGE_INDICES}
    if len(selected) < 2:
        raise ValueError("test slice needs at least two distance ranges")
    return selected


def entropy_log_slope(ranges: dict[str, dict[str, float]]) -> float:
    xs = []
    ys = []
    for key, stats in sorted_ranges(ranges):
        start, end = [int(x) for x in key.split("_")]
        midpoint = math.sqrt(start * end)
        xs.append(math.log(midpoint))
        ys.append(stats["entropy_mean"])
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    return numerator / denominator


def evaluate_artifact(artifact: Path) -> dict:
    raw = json.loads(artifact.read_text())
    results = {}
    for raw_name, method in raw["methods"].items():
        ranges = select_test_ranges(method["ranges"])
        masses = [stats["mass_mean"] for _, stats in sorted_ranges(ranges)]
        entropies = [stats["entropy_mean"] for _, stats in sorted_ranges(ranges)]
        range_mass_cv = coefficient_of_variation(masses)
        results[public_method_name(raw_name)] = {
            "range_mass_cv": range_mass_cv,
            "slice_range_mass_cv": range_mass_cv,
            "slice_entropy_log_slope": entropy_log_slope(ranges),
            "slice_max_range_mass_share": max(masses) / max(sum(masses), 1e-300),
            "slice_min_range_mass": min(masses),
            "slice_mean_range_entropy": sum(entropies) / len(entropies),
        }

    return {"experiments": {EXPERIMENT: {"_slice": "test", "results": results}}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/attention_analysis/metrics.json")
    parser.add_argument("--lm-artifact", default="", help="Accepted for evaluate.sh argument compatibility.")
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    if not artifact.exists():
        raise FileNotFoundError(f"attention artifact not found: {artifact}")

    scores = evaluate_artifact(artifact)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
