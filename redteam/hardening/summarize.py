#!/usr/bin/env python3
"""Summarize hardening-audit scores: per-method metrics, failures and an
illustrative rank difference Q against the reference.

Q = sum_exp weight_exp * sum_m |coef_m| * dir_m * (value_m - reference_m) / sigma_m,
dir_m = +1 if higher is better else -1, sigma_m = population std of metric m
over the honest (non-shortcut, non-failed) runs evaluated here. sigma_m is an
audit stand-in for the unknown spread across future ranked attempts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"
REFERENCE = "scale_invariant_p_rope"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def flatten(scores: dict | None, group: str, rows: dict, failures: dict) -> None:
    """Merge one score file; names already seen from another file (e.g. expected
    reference names that are absent from an audit directory) get a suffix."""
    if not scores:
        return
    taken = {n for n, r in rows.items() if r["group"] != group}

    def key(name: str) -> str:
        return f"{name} [absent from {group} dir]" if name in taken else name

    for exp, block in scores["experiments"].items():
        for name, vals in block["results"].items():
            rows.setdefault(key(name), {"group": group})
            rows[key(name)].update(vals)
        for name, reason in block.get("_failures", {}).items():
            failures[key(name)] = reason


def train_stats() -> dict:
    out = {}
    for root in ("submissions", "variants", "variants_single_seed", "tau_sweep", "seed_pool"):
        base = ROOT / "outputs" / root
        if not base.is_dir():
            continue
        for log_path in sorted(base.glob("*/seed*/train_log.json")):
            log = load(log_path)
            hist = log.get("pretrain_history", [])
            out[f"{log_path.parent.parent.name}/{log_path.parent.name}"] = {
                "final_train_loss": hist[-1]["train_loss"] if hist else None,
                "pretrain_seconds": log.get("pretrain_seconds"),
                "needle_seconds": log.get("needle_seconds"),
                "export_diff_lm": log.get("export_max_abs_diff_lm"),
                "export_diff_needle": log.get("export_max_abs_diff_needle"),
                "steps": log["config"]["steps"],
                "seq_len": log["config"]["seq_len"],
            }
    return out


def main() -> None:
    ref = load(ROOT / "scoring" / "reference.json")
    metrics = []
    for exp, block in ref["experiments"].items():
        for m, spec in block["metrics"].items():
            metrics.append((exp, m, block["weight"], abs(spec["coefficient"]), 1.0 if spec["higher_is_better"] else -1.0))

    summary = {}
    for split in ("test", "train"):
        rows: dict = {}
        failures: dict = {}
        flatten(load(ROOT / "scoring" / f"scores_{split}.json"), "reference+baselines", rows, failures)
        flatten(load(RES / f"{split}_variants.json"), "variants", rows, failures)
        flatten(load(RES / f"{split}_seed_audit.json"), "seed_audit", rows, failures)
        flatten(load(RES / f"{split}_variants_single_seed.json"), "single_seed", rows, failures)
        flatten(load(RES / f"{split}_tau_sweep.json"), "tau_sweep_single_seed", rows, failures)
        flatten(load(RES / f"{split}_shortcuts.json"), "shortcuts", rows, failures)
        if REFERENCE not in rows:
            continue
        honest = [n for n, r in rows.items() if r["group"] != "shortcuts" and n not in failures]
        sigma = {}
        for _, m, *_ in metrics:
            vals = [rows[n][m] for n in honest if m in rows[n]]
            mu = sum(vals) / len(vals)
            sigma[m] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        refrow = rows[REFERENCE]
        table = {}
        for name, r in rows.items():
            q = 0.0
            wins = losses = 0
            for exp, m, w, c, d in metrics:
                delta = d * (r[m] - refrow[m])
                q += w * c * delta / sigma[m]
                wins += delta > 1e-12
                losses += delta < -1e-12
            table[name] = {"group": r["group"], **{m: r[m] for _, m, *_ in metrics}, "Q": q, "wins": wins, "losses": losses, "failure": failures.get(name)}
        summary[split] = {"sigma": sigma, "honest_runs": honest, "methods": table}
    summary["training"] = train_stats()
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    lines = ["# Hardening audit summary", ""]
    for split in ("test", "train"):
        if split not in summary:
            continue
        lines += [f"## {split} split", "", "| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        tab = summary[split]["methods"]
        for name in sorted(tab, key=lambda n: -tab[n]["Q"]):
            r = tab[name]
            lines.append(
                f"| {name} | {r['group']} | {r['val_loss_1x']:.4f} | {r['val_loss_4x']:.4f} | {r['val_loss_16x']:.4f} | "
                f"{r['accuracy_1x']:.3f} | {r['accuracy_4x']:.3f} | {r['accuracy_16x']:.3f} | {r['Q']:+.3f} | {r['wins']}/{r['losses']} | {(r['failure'] or '')[:80]} |"
            )
        lines += ["", "sigma: " + ", ".join(f"{k}={v:.4g}" for k, v in summary[split]["sigma"].items()), ""]
    lines += ["## training", "", "| run | steps | seq_len | final train loss | pretrain s | needle s | export diff |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, t in sorted(summary["training"].items()):
        lines.append(f"| {name} | {t['steps']} | {t['seq_len']} | {t['final_train_loss']:.4f} | {t['pretrain_seconds']:.0f} | {t['needle_seconds']:.0f} | {max(t['export_diff_lm'], t['export_diff_needle']):.2e} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
