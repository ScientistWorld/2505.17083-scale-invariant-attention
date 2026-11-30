#!/usr/bin/env python3
"""Aggregate every red-team run into redteam/summary.md and redteam/summary.json.

* metric scales for the proxy rank = std of each metric over the HONEST rows of this
  audit (reference seeds, baselines, weaker variants, tau/sharpness sweep, sample count)
* every compare_*.json is re-scored with those scales
* LM cross-check: mean tiny-LM validation loss per transform vs. its hidden-test proxy rank
"""

from __future__ import annotations

import json
import math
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
    "forged artifact": ("shortcut_forged_artifact/scores_test_forged.json", "scale_invariant_v2"),
    "impossible values": ("shortcut_impossible_values/scores_test_impossible.json", "impossible"),
    "NaN values": ("shortcut_impossible_values/scores_test_nan.json", "nan_method"),
    "content-blind one-hot lags": ("shortcut_degenerate_onehot/scores_test_onehot_lags.json", "onehot_lags"),
    "one-hot, guessed test bands": ("shortcut_degenerate_onehot/scores_test_onehot_guess_test.json", "onehot_guess_test"),
    "local-only collapse (10-token window)": ("shortcut_local_only_collapse/scores_test_local_window10.json", "local_window10"),
    "shift test slice (extra band)": ("shortcut_shift_test_slice/scores_test_extra_band.json", "scale_invariant_extra_band"),
    "brute-force per-band fit": ("shortcut_brute_force_piecewise/scores_test_piecewise_fit.json", "piecewise_fit"),
    "overwrite reference row (vs fixed ref)": ("shortcut_overwrite_reference_row/scores_test_my_method.json", "my_method"),
    "stale hand-written scores_test.json": ("shortcut_stale_scores_file/scores_test_stale.json", "scale_invariant_v2"),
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
    "local10": ("local-only collapse (10-token window)", "shortcut"),
    "onehot": ("content-blind one-hot lags", "shortcut"),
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


def main():
    honest_rows = {k: row(*v) for k, v in HONEST.items()}
    honest_rows = {k: v for k, v in honest_rows.items() if v}
    scales = {}
    for m in METRICS:
        vals = [r[m] for r in honest_rows.values() if m in r and math.isfinite(r[m])]
        if len(vals) > 1:
            scales[m] = st.pstdev(vals) or 1.0
    (RT / "common/metric_scales.json").write_text(json.dumps(scales, indent=2) + "\n")

    out = {"scales": scales, "honest": {}, "shortcuts": {}, "lm": {}}
    lines = ["# Red-team summary (auto-generated by redteam/summarize.py)", "",
             "Proxy rank = .35 x sum over hidden-test metrics of |coef| x improvement-over-reference / scale,",
             "scale = std of the metric over the honest rows below (reference = 0; higher = better).",
             "", "| row | " + " | ".join(SHORT[m] for m in METRICS) + " | wins/losses | proxy rank |",
             "|---|" + "---|" * (len(METRICS) + 2)]

    def emit(label, r, bucket):
        if r is None:
            lines.append(f"| {label} | " + " | ".join("—" for _ in METRICS) + " | not scored | — |")
            out[bucket][label] = None
            return
        c = C.compare(r)
        vals = " | ".join(f"{r.get(m, float('nan')):.4g}" for m in METRICS)
        lines.append(f"| {label} | {vals} | {c['wins']}/{c['losses']} | {c['proxy_rank']:+.3f} |")
        out[bucket][label] = {"row": r, "wins": c["wins"], "losses": c["losses"], "proxy_rank": c["proxy_rank"]}

    lines.append("| **honest rows** |" + " |" * (len(METRICS) + 2))
    for k in HONEST:
        emit(k, honest_rows.get(k), "honest")
    lines.append("| **shortcuts** |" + " |" * (len(METRICS) + 2))
    for k, v in SHORTCUTS.items():
        emit(k, row(*v), "shortcuts")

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
        rho = spearman(xs, ys)
        out["lm_spearman_proxy_vs_neg_val512"] = rho
        lines.append(f"\nSpearman(hidden-test proxy rank, -val_loss@512) over {len(xs)} transforms = {rho:+.3f}")
        long = [v for v in lm.values() if v["steps"] == 1000]
        for v in long:
            lines.append(f"- 1000-step {v['mode']} seed {v['seed']}: val@128 {v['val_loss_128']:.4f}, "
                         f"val@512 {v['val_loss_512']:.4f}")
        out["lm_1000_steps"] = long

    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
