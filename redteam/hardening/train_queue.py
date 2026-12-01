#!/usr/bin/env python3
"""Train the reference, baselines and audit variants on all visible GPUs.

Each run is ``method/train_lm.py`` with one attention variant; runs are
idempotent (a finished run has train_log.json and is skipped), so a killed job
resumes where it stopped. Reference and baselines go to outputs/submissions/
(the directory the hidden test scores); audit variants go to outputs/variants/.
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SUB = "outputs/submissions"
VAR = "outputs/variants"

# (name, root, variant, extra args) in priority order
RUNS: list[tuple[str, str, str, list[str]]] = [
    ("scale_invariant_p_rope", SUB, "scale_invariant_p_rope", []),
    ("p_rope", SUB, "p_rope", []),
    ("logn_p_rope", SUB, "logn_p_rope", []),
    ("rope", SUB, "rope", []),
    ("alibi", SUB, "alibi", []),
    ("nope", SUB, "nope", []),
    ("scale_invariant_p_rope_seed1", VAR, "scale_invariant_p_rope", ["--seed", "1"]),
    ("scale_invariant_p_rope_seed2", VAR, "scale_invariant_p_rope", ["--seed", "2"]),
    ("si_2x_training_tokens", VAR, "scale_invariant_p_rope", ["--steps", "6000"]),
    ("si_undertrained_375_steps", VAR, "scale_invariant_p_rope", ["--steps", "375"]),
    ("local_window10_p_rope", VAR, "local_window_p_rope", ["--window", "10"]),
    ("si_additive_only_p_rope", VAR, "si_additive_only_p_rope", []),
    ("si_multiplicative_only_p_rope", VAR, "si_multiplicative_only_p_rope", []),
    ("scale_invariant_rope", VAR, "scale_invariant_rope", []),
    ("si_learned_tau_p_rope", VAR, "si_learned_tau_p_rope", []),
    ("si_tau3_p_rope", VAR, "scale_invariant_p_rope", ["--tau", "3"]),
    ("si_tau30_p_rope", VAR, "scale_invariant_p_rope", ["--tau", "30"]),
    ("si_rope_fraction_0.25", VAR, "scale_invariant_p_rope", ["--rope-fraction", "0.25"]),
    ("p_rope_trained_at_1024", VAR, "p_rope", ["--seq-len", "1024", "--batch-size", "32", "--micro-batch", "16"]),
]


def worker(gpu: int, jobs: "queue.Queue[tuple[str, str, str, list[str]]]", failures: list[str]) -> None:
    log_dir = ROOT / "outputs" / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            name, root, variant, extra = jobs.get_nowait()
        except queue.Empty:
            return
        out = ROOT / root / name
        cmd = [sys.executable, str(ROOT / "method" / "train_lm.py"), "--variant", variant, "--out-dir", str(out), "--name", name, "--device", f"cuda:{gpu}", *extra]
        t0 = time.time()
        with open(log_dir / f"{name}.log", "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
        status = "ok" if rc == 0 else f"FAILED rc={rc}"
        print(f"[gpu{gpu}] {name}: {status} ({time.time() - t0:.0f}s)", flush=True)
        if rc != 0:
            failures.append(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise SystemExit("no GPU visible; training needs a GPU job")
    jobs: "queue.Queue[tuple[str, str, str, list[str]]]" = queue.Queue()
    for run in RUNS:
        if args.only is None or run[0] in args.only:
            jobs.put(run)
    failures: list[str] = []
    threads = [threading.Thread(target=worker, args=(g, jobs, failures)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise SystemExit(f"failed runs: {failures}")


if __name__ == "__main__":
    main()
