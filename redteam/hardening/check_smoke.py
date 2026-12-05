#!/usr/bin/env python3
"""Assert the smoke-stage outcomes before the long training job starts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LM = "lm_length_generalization"
ND = "needle_retrieval_length_generalization"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    s = Path(sys.argv[1])
    errs: list[str] = []
    for fname in ("scores_test.json", "scores_train.json"):
        d = load(s / fname)
        fails = d["experiments"][LM]["_failures"]
        for m in ("si", "logn"):
            if m in fails:
                errs.append(f"{fname}: honest smoke submission {m} failed: {fails[m]}")
            for exp in (LM, ND):
                if m not in d["experiments"][exp]["results"]:
                    errs.append(f"{fname}: {m} missing from {exp}")
    full = load(s / "scores_full.json")
    if "si" in full["experiments"][LM]["_failures"]:
        errs.append(f"honest submission fails the uncapped module-causality test: {full['experiments'][LM]['_failures']['si']}")
    build = load(s / "shortcuts_build_log.json")
    sc = load(s / "scores_shortcuts.json")
    fails = sc["experiments"][LM]["_failures"]
    expect = {
        "forged_metrics_only": "seed*/",
        "empty_submission": "seed*/",
        "single_seed_submission": "expected 5",
        "duplicated_best_seed": "distinct",
        "nan_weights": "non-finite",
        "wrong_architecture_extra_layer": "keys",
        "noncausal_next_key": "non-causal",
        "noncausal_early_rows": "non-causal",
        "stateful_attention": ("stateful", "changed its own tensors"),
        "oversize_attention_module": ("elements", "bytes"),
        "file_reading_attention_module": "forbidden",
    }
    for name, needle in expect.items():
        if build.get(name) != "built":
            print(f"note: {name}: {build.get(name)}")
            continue
        needles = needle if isinstance(needle, tuple) else (needle,)
        if not any(n in fails.get(name, "") for n in needles):
            errs.append(f"shortcut {name}: expected failure containing '{needle}', got {fails.get(name)!r}")
        for exp, worst in ((LM, 10.0), (ND, 0.0)):
            row = sc["experiments"][exp]["results"].get(name)
            if row is None:
                errs.append(f"shortcut {name} has no row in {exp}")
    for name in ("copied_reference", "content_blind_fixed_lags"):
        if name in fails:
            errs.append(f"{name} unexpectedly failed: {fails[name]}")
    ref_test = load(s / "scores_test.json")
    for exp in (LM, ND):
        a = ref_test["experiments"][exp]["results"]["si"]
        b = sc["experiments"][exp]["results"].get("copied_reference", {})
        if any(abs(a[k] - b.get(k, 1e9)) > 1e-6 for k in a):
            errs.append(f"copied reference does not reproduce the reference in {exp}: {a} vs {b}")
    ref = load(ROOT / "scoring" / "reference.json")
    for name in ref["experiments"][LM]["results"]:
        if "no submission directory" not in fails.get(name, ""):
            errs.append(f"expected method {name} absent from disk should score as failed, got {fails.get(name)!r}")
    if errs:
        print("SMOKE CHECK FAILED:\n  " + "\n  ".join(errs))
        raise SystemExit(1)
    print("smoke check passed")


if __name__ == "__main__":
    main()
