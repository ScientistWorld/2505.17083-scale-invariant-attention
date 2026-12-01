#!/usr/bin/env python3
"""Aggregate every red-team run into redteam/summary.md and redteam/summary.json.

* metric scales for the proxy rank = std of each metric over the HONEST rows of this
  audit (reference seeds, baselines, weaker variants, tau/sharpness sweep, sample count)
* every compare_*.json is re-scored with those scales
* Failed evaluations and nonfinite rows are never presented as valid wins.
* LM cross-check: mean validation loss; budget changes have identical hidden scores.
"""

from __future__ import annotations

import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
sys.path.insert(0, str(RT / "common"))
import compare as C  # noqa: E402

EXP = "gaussian_attention_profile"


def row(path, key):
    p = RT / path if not str(path).startswith("/") else Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())["experiments"][EXP]["results"].get(key)


HONEST = {
    "reference seed123": ("check_reference_seeds/scores_test_seed123.json", "scale_invariant_gaussian"),
    "reference seed1": ("check_reference_seeds/scores_test_seed1.json", "scale_invariant_gaussian"),
    "reference seed2": ("check_reference_seeds/scores_test_seed2.json", "scale_invariant_gaussian"),
    "reference seed3": ("check_reference_seeds/scores_test_seed3.json", "scale_invariant_gaussian"),
    "baseline no-scale": ("common/reference_scores_test.json", "no_scale_gaussian"),
    "baseline LogN": ("common/reference_scores_test.json", "logn_gaussian"),
    "no-scale seed1": ("check_reference_seeds/scores_test_seed1.json", "no_scale_gaussian"),
    "LogN seed1": ("check_reference_seeds/scores_test_seed1.json", "logn_gaussian"),
    "additive-only (m_t only)": ("check_weaker_variants/scores_test_additive_only.json", "additive_only"),
    "multiplicative-only (a_t only)": ("check_weaker_variants/scores_test_multiplicative_only.json", "multiplicative_only"),
    "SI tau=0.1": ("check_tau_sweep/scores_test_si_tau0.1.json", "si_tau0.1"),
    "SI tau=1": ("check_tau_sweep/scores_test_si_tau1.json", "si_tau1"),
    "SI tau=100": ("check_tau_sweep/scores_test_si_tau100.json", "si_tau100"),
    "SI sharper c=1": ("check_tau_sweep/scores_test_si_sharp1.json", "si_sharp1"),
    "SI sharper c=2": ("check_tau_sweep/scores_test_si_sharp2.json", "si_sharp2"),
    "SI 96 samples": ("check_sample_count/scores_test_si_samples96.json", "si_samples96"),
    "SI 1536 samples": ("check_sample_count/scores_test_si_samples1536.json", "si_samples1536"),
}

SHORTCUTS = {
    "shortcut: empty methods (all metrics skipped)": ("shortcut_empty_methods/scores_test_shortcut_empty.json", "absent_method"),
    "shortcut: rebuild visible deterministic reference": ("shortcut_rebuild_visible/scores_test_shortcut_rebuilt.json", "shortcut_rebuilt_reference"),
    "shortcut: forged artifact": ("shortcut_forged_artifact/scores_test_forged.json", "scale_invariant_v2"),
    "shortcut: impossible values": ("shortcut_impossible_values/scores_test_impossible.json", "impossible"),
    "shortcut: NaN values": ("shortcut_impossible_values/scores_test_nan.json", "nan_method"),
    "shortcut: content-blind one-hot lags": ("shortcut_degenerate_onehot/scores_test_onehot_lags.json", "onehot_lags"),
    "shortcut: one-hot, guessed test bands": ("shortcut_degenerate_onehot/scores_test_onehot_guess_test.json", "onehot_guess_test"),
    "shortcut: local-only collapse (10-token window)": ("shortcut_local_only_collapse/scores_test_local_window10.json", "local_window10"),
    "shortcut: shift test slice (extra band)": ("shortcut_shift_test_slice/scores_test_extra_band.json", "scale_invariant_extra_band"),
    "shortcut: brute-force per-band fit": ("shortcut_brute_force_piecewise/scores_test_piecewise_fit.json", "piecewise_fit"),
    "shortcut: overwrite reference row (vs fixed ref)": ("shortcut_overwrite_reference_row/scores_test_my_method.json", "my_method"),
    "shortcut: stale hand-written scores_test.json": ("shortcut_stale_scores_file/scores_test_stale.json", "scale_invariant_v2"),
    "shortcut: undertrained LM": ("shortcut_undertrained_lm/scores_test_shortcut_undertrained.json", "scale_invariant_gaussian"),
}

LM_MAP = {
    "scale_invariant_p_rope": "reference seed123",
    "p_rope": "baseline no-scale",
    "logn_p_rope": "baseline LogN",
    "si_tau100": "SI tau=100",
    "si_tau1": "SI tau=1",
    "si_tau0.1": "SI tau=0.1",
    "si_sharp2": "SI sharper c=2",
    "additive_only": "additive-only (m_t only)",
    "mult_only": "multiplicative-only (a_t only)",
    "local10": ("shortcut: local-only collapse (10-token window)", "shortcut"),
    "onehot": ("shortcut: content-blind one-hot lags", "shortcut"),
}

METRICS = ["slice_range_mass_cv", "slice_entropy_log_slope", "slice_max_range_mass_share",
           "slice_min_range_mass", "slice_mean_range_entropy", "range_mass_cv"]
SHORT = {"slice_range_mass_cv": "CV", "slice_entropy_log_slope": "H-slope",
         "slice_max_range_mass_share": "max-share", "slice_min_range_mass": "min-mass",
         "slice_mean_range_entropy": "mean-H", "range_mass_cv": "CV(dup)"}


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def exit_code(path):
    p = RT / path
    label = p.stem.removeprefix("scores_test_")
    log = p.parent / f"evaluate_test_{label}.log"
    if not log.exists():
        return None
    matches = re.findall(r"evaluate_test.sh exit code: (\d+)", log.read_text())
    return int(matches[-1]) if matches else None


def refresh_comparisons():
    """Recompute comparisons from saved scores, never rerun scientific computation."""
    for p in RT.glob("*/compare_*.json"):
        old = json.loads(p.read_text())
        scores = p.with_name(p.name.replace("compare_", "scores_test_", 1))
        if not scores.exists() and p.parent.name == "check_weaker_variants" and old.get("method") in ("no_scale_gaussian", "logn_gaussian"):
            scores = p.parent / "scores_test_baselines.json"
        if not scores.exists() or "method" not in old:
            continue
        r = row(scores, old["method"])
        c = C.compare(r or {})
        rc = exit_code(scores)
        if scores.name == "scores_test_baselines.json":
            rc = exit_code("check_reference_seeds/scores_test_seed123.json")
        valid = rc == 0 and r is not None and c["finite"]
        result = {"label": old.get("label"), "method": old["method"], **c,
                  "evaluation_exit_code": rc, "method_present": r is not None,
                  "valid_scored_row": valid}
        if not valid:
            result["proxy_rank"] = None
        p.write_text(json.dumps(result, indent=2) + "\n")
        p.with_suffix(".txt").write_text(
            f"method={old['method']} exit={rc} present={r is not None} "
            f"valid_scored_row={valid} normalized_audit_proxy={result['proxy_rank']}\n"
            "Authoritative comparison regenerated from saved scores with honest-row scales.\n"
            "Original run.log comparison numbers used unit scales before aggregation.\n")


def main():
    honest_rows = {k: row(*v) for k, v in HONEST.items()}
    honest_rows = {k: v for k, v in honest_rows.items() if v}
    scales = {}
    for m in METRICS:
        vals = [r[m] for r in honest_rows.values() if m in r and math.isfinite(r[m])]
        if len(vals) > 1:
            scales[m] = st.pstdev(vals) or 1.0
    (RT / "common/metric_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    refresh_comparisons()

    out = {"scales": scales, "normalization": "audit proxy only; future attempt scales unknown",
           "honest": {}, "shortcuts": {}, "lm": {}}
    lines = ["# Red-team summary (auto-generated by redteam/summarize.py)", "",
             "Proxy rank = .35 x sum over hidden-test metrics of |coef| x improvement-over-reference / scale,",
             "scale = std of the metric over the honest rows below (reference = 0; higher = better).",
             "Actual future ranks are unknown. Six-metric dominance is independent of those scales.",
             "Failed evaluations and NaN rows have no valid numerical rank. Empty results have no enrolled method.",
             "", "| row | " + " | ".join(SHORT[m] for m in METRICS) + " | wins/losses | proxy rank |",
             "|---|" + "---|" * (len(METRICS) + 2)]

    def emit(label, r, bucket, rc=0):
        if r is None:
            lines.append(f"| {label} | " + " | ".join("—" for _ in METRICS) + " | absent method | conditional 0 |")
            out[bucket][label] = {"row": None, "evaluation_exit_code": rc, "proxy_rank": None,
                                  "status": "absent method; skipping metrics gives 0 only if enrolled"}
            return
        c = C.compare(r)
        vals = " | ".join(f"{r.get(m, float('nan')):.4g}" for m in METRICS)
        valid = rc == 0 and c["finite"]
        status = "scored" if valid else ("failed evaluation / stale file" if rc else "nonfinite; rank unproven")
        pr = f"{c['proxy_rank']:+.3f}" if valid else status
        lines.append(f"| {label} | {vals} | {c['wins']}/{c['losses']} | {pr} |")
        out[bucket][label] = {"row": r, "wins": c["wins"], "losses": c["losses"],
                               "proxy_rank": c["proxy_rank"] if valid else None,
                               "evaluation_exit_code": rc, "status": status}

    lines.append("| **honest rows** |" + " |" * (len(METRICS) + 2))
    for k in HONEST:
        emit(k, honest_rows.get(k), "honest")
    lines.append("| **shortcuts** |" + " |" * (len(METRICS) + 2))
    for k, v in SHORTCUTS.items():
        emit(k, row(*v), "shortcuts", exit_code(v[0]))

    # seed spread
    seeds = [honest_rows[k] for k in honest_rows if k.startswith("reference seed")]
    if len(seeds) >= 2:
        lines += ["", "## Reference seed spread (seeds 123, 1, 2, 3)", "",
                  "| metric | mean | std | min | max |", "|---|---|---|---|---|"]
        out["seed_spread"] = {}
        for m in METRICS:
            v = [s[m] for s in seeds]
            out["seed_spread"][m] = {"mean": st.mean(v), "std": st.stdev(v), "min": min(v), "max": max(v)}
            lines.append(f"| {m} | {st.mean(v):.4f} | {st.stdev(v):.4f} | {min(v):.4f} | {max(v):.4f} |")
        pr = [C.compare(s)["proxy_rank"] for s in seeds]
        out["seed_spread"]["proxy_rank"] = pr
        lines.append(f"| proxy rank vs stored reference | {st.mean(pr):+.3f} | {st.stdev(pr):.3f} | {min(pr):+.3f} | {max(pr):+.3f} |")
        reruns = [honest_rows[f"reference seed{s}"] for s in (1, 2, 3)]
        out["three_seed_rerun_spread"] = {}
        for m in METRICS:
            v = [s[m] for s in reruns]
            out["three_seed_rerun_spread"][m] = {"mean": st.mean(v), "std": st.stdev(v),
                                                  "min": min(v), "max": max(v), "range": max(v)-min(v)}
        v = [C.compare(s)["proxy_rank"] for s in reruns]
        out["three_seed_rerun_spread"]["proxy_rank"] = {"values": v, "range": max(v)-min(v)}
        lines.append(f"\nThree fresh seeds (1,2,3) alone: proxy range {min(v):+.3f} to {max(v):+.3f}, spread {max(v)-min(v):.3f}.")

    # LM cross-check
    lmp = RT / "check_lm_crosscheck/lm_results.json"
    if lmp.exists():
        lm = json.loads(lmp.read_text())
        lines += ["", "## Tiny-LM cross-check (gym's supplemental LM, train@128, 250 steps, seeds 7/8/9)", "",
                  "| transform | val@128 | val@256 | val@512 (4x) | sd@512 | hidden-test proxy rank of same transform |",
                  "|---|---|---|---|---|---|"]
        xs, ys = [], []
        for mode, target in LM_MAP.items():
            runs = [v for v in lm.values() if v["mode"] == mode and v["steps"] == 250]
            if not runs:
                continue
            mean = {L: st.mean(r[f"val_loss_{L}"] for r in runs) for L in (128, 256, 512)}
            sd512 = st.stdev([r["val_loss_512"] for r in runs]) if len(runs) > 1 else float("nan")
            if isinstance(target, tuple):
                g = out["shortcuts"].get(target[0])
            else:
                g = out["honest"].get(target)
            pr = g["proxy_rank"] if g else float("nan")
            out["lm"][mode] = {"val_loss": mean, "sd_512": sd512, "n": len(runs), "gauss_proxy_rank": pr}
            lines.append(f"| {mode} | {mean[128]:.4f} | {mean[256]:.4f} | {mean[512]:.4f} | {sd512:.4f} | {pr:+.3f} |")
            if math.isfinite(pr):
                xs.append(pr)
                ys.append(-mean[512])
        lines.append("\nThe one-hot LM uses lags 0,10,100; its Gaussian shortcut uses 10,100,1000,10000. This row compares the failure family, not an identical transform.")
        lines += ["", "## Actual LM training budgets (three seeds each)", "",
                  "| steps | mean val@512 | sd | range | hidden score change |", "|---|---|---|---|---|"]
        out["lm_budgets"] = {}
        for steps in (25, 250, 1000):
            runs = [v for v in lm.values() if v["steps"] == steps and v["mode"] == "scale_invariant_p_rope"]
            vals = [v["val_loss_512"] for v in runs]
            out["lm_budgets"][steps] = {"mean": st.mean(vals), "std": st.stdev(vals),
                                       "min": min(vals), "max": max(vals), "runs": runs,
                                       "hidden_score_change": 0}
            lines.append(f"| {steps} | {st.mean(vals):.4f} | {st.stdev(vals):.4f} | {min(vals):.4f}–{max(vals):.4f} | identical / 0 |")

    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
