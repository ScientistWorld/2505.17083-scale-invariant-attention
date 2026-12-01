#!/usr/bin/env python3
"""Compare a scored row of scores_test.json with the reference row.

Reference row = `scale_invariant_gaussian` in the gym's own
scores_test.json at the start of this audit (redteam/common/reference_scores_test.json).

For every metric that the hidden test writes AND that has a coefficient in
scoring/reference.json, the improvement is taken in the metric's better
direction (higher_is_better) and multiplied by |coefficient|. We report
  * wins / losses per metric (normalisation independent), and
  * a proxy rank: .35 * sum_m |coef_m| * improvement_m / scale_m, with scale_m taken
    from redteam/common/metric_scales.json when present (spread over the honest
    rows of this audit), else 1.
The true ranker normalises by the spread over future attempts, which we do not
know; a row that wins every metric outranks the reference under any positive
normalisation.

usage: compare.py SCORES_JSON METHOD_KEY [--label L] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "gaussian_attention_profile"
REF_KEY = "scale_invariant_gaussian"


def load_coeffs():
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    return ref["experiments"][EXP]["metrics"]


def reference_row():
    p = ROOT / "redteam/common/reference_scores_test.json"
    return json.loads(p.read_text())["experiments"][EXP]["results"][REF_KEY]


def scales():
    p = ROOT / "redteam/common/metric_scales.json"
    return json.loads(p.read_text()) if p.exists() else {}


def compare(row: dict, ref: dict | None = None) -> dict:
    coeffs = load_coeffs()
    ref = ref or reference_row()
    sc = scales()
    ref_spec = json.loads((ROOT / 'scoring/reference.json').read_text())
    exp_weight = ref_spec['experiments'][EXP]['weight']
    out = {"metrics": {}, "wins": 0, "losses": 0, "ties": 0, "proxy_rank": 0.0, "missing": [],
           "normalization": "audit honest-row population std; future attempt scales unknown",
           "scales": sc, "experiment_weight": exp_weight, "finite": True}
    for m, spec in coeffs.items():
        if m not in ref:
            continue  # metric not written by the hidden test for the reference
        if m not in row or row[m] is None:
            out["missing"].append(m)
            continue
        v, r = float(row[m]), float(ref[m])
        impr = (v - r) if spec["higher_is_better"] else (r - v)
        # All emitted metrics belong to the only scored experiment, weight .35.
        w = exp_weight * abs(spec["coefficient"]) * impr / sc.get(m, 1.0)
        out["metrics"][m] = {"value": v, "reference": r, "improvement": impr, "weighted": w}
        if isinstance(impr, float) and math.isnan(impr):
            out["finite"] = False
            out["ties"] += 0
        elif impr > 1e-12:
            out["wins"] += 1
        elif impr < -1e-12:
            out["losses"] += 1
        else:
            out["ties"] += 1
        out["proxy_rank"] += w
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scores")
    p.add_argument("method")
    p.add_argument("--label", default="")
    p.add_argument("--json", default="")
    a = p.parse_args()
    data = json.loads(Path(a.scores).read_text())
    row = data["experiments"][EXP]["results"].get(a.method)
    if row is None:
        print(f"[{a.label or a.method}] method {a.method!r} not in {a.scores} -> skipped by the rank (no loss)")
        res = {"absent": True}
    else:
        res = compare(row)
        print(f"[{a.label or a.method}] wins={res['wins']} losses={res['losses']} ties={res['ties']} "
              f"proxy_rank={res['proxy_rank']:+.4f} (reference = 0)")
        for m, d in res["metrics"].items():
            print(f"    {m:28s} {d['value']:+.5g}  ref {d['reference']:+.5g}  impr {d['improvement']:+.4g}")
    if a.json:
        Path(a.json).write_text(json.dumps({"label": a.label, "method": a.method, **res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
