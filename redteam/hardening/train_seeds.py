#!/usr/bin/env python3
"""Run 4 of the hardening job: complete the 5-seed protocol.

Trains (idempotently; finished runs are skipped):
  outputs/submissions/<baseline>/seed{3,4}      baselines to five seeds
  outputs/variants/<variant>/seed{3,4}          multi-seed audit variants to five seeds
  outputs/seed_pool/scale_invariant_p_rope/seed{5..9}
                                                five fresh reference seeds (seed-noise
                                                and seed-lottery audit)
The reference's own seeds 0-4 are already in outputs/submissions.

Then assembles audit submissions as directory symlinks (no weight copies):
  outputs/seed_audit/reference_redraw_seeds5to9  the visible reference rerun with five
                                                 other seeds (seed noise of the test)
  outputs/seed_audit/seed_lottery_best5_of10     best 5 of the 10 reference seeds, picked
                                                 on the public dev split (a shortcut)
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "outputs"
SI = ["--tau", "1"]
REF = O / "submissions" / "scale_invariant_p_rope"
POOL = O / "seed_pool" / "scale_invariant_p_rope"

RUNS: list[tuple[str, Path, str, list[str]]] = []
# longest first for load balance
for k in (3, 4):
    RUNS.append((f"si_2x_training_tokens/seed{k}", O / f"variants/si_2x_training_tokens/seed{k}", "scale_invariant_p_rope", SI + ["--steps", "6000", "--seed", str(k)]))
for b in ("p_rope", "logn_p_rope", "rope", "alibi", "nope"):
    for k in (3, 4):
        RUNS.append((f"{b}/seed{k}", O / f"submissions/{b}/seed{k}", b, ["--seed", str(k)]))
for k in (3, 4):
    RUNS.append((f"si_learned_tau_p_rope/seed{k}", O / f"variants/si_learned_tau_p_rope/seed{k}", "si_learned_tau_p_rope", SI + ["--seed", str(k)]))
    RUNS.append((f"si_tau0.1_p_rope/seed{k}", O / f"variants/si_tau0.1_p_rope/seed{k}", "scale_invariant_p_rope", ["--tau", "0.1", "--seed", str(k)]))
for k in range(5, 10):
    RUNS.append((f"reference/seed{k}", POOL / f"seed{k}", "scale_invariant_p_rope", SI + ["--seed", str(k)]))


def worker(gpu: int, jobs: "queue.Queue", failures: list[str]) -> None:
    log_dir = O / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            label, out, variant, extra = jobs.get_nowait()
        except queue.Empty:
            return
        if (out / "train_log.json").is_file():
            continue
        cmd = [sys.executable, str(ROOT / "method" / "train_lm.py"), "--variant", variant, "--out-dir", str(out), "--name", label, "--device", f"cuda:{gpu}", *extra]
        t0 = time.time()
        with open(log_dir / (label.replace("/", "__") + ".log"), "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[gpu{gpu}] {label}: {'ok' if rc == 0 else f'FAILED rc={rc}'} ({time.time() - t0:.0f}s)", flush=True)
        if rc != 0:
            failures.append(label)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve(), target_is_directory=True)


def assemble() -> None:
    pool = {f"seed{k}": REF / f"seed{k}" for k in range(5)}
    pool.update({f"seed{k}": POOL / f"seed{k}" for k in range(5, 10)})
    audit = O / "seed_audit"
    for k in range(5, 10):
        link(pool[f"seed{k}"], audit / "reference_redraw_seeds5to9" / f"seed{k}")
    # Seed lottery: score the ten reference seeds one by one on the public dev split, keep the best five.
    singles = O / "seed_pool_singles"
    for name, src in pool.items():
        link(src, singles / f"reference_{name}" / "seed0")
    out = O / "seed_pool_dev_scores.json"
    if not out.is_file():
        subprocess.check_call([sys.executable, str(ROOT / "eval/train/evaluate.py"), "--submissions", str(singles), "--out", str(out), "--no-expected", "--seeds", "1", "--device", "cuda:0"], cwd=ROOT)
    res = json.loads(out.read_text())["experiments"]
    acc = res["needle_retrieval_length_generalization"]["results"]
    loss = res["lm_length_generalization"]["results"]
    rank = sorted(pool, key=lambda s: -(acc[f"reference_{s}"]["accuracy_16x"] + acc[f"reference_{s}"]["accuracy_4x"] - loss[f"reference_{s}"]["val_loss_16x"]))
    best = rank[:5]
    lottery = audit / "seed_lottery_best5_of10"
    if lottery.exists():
        for d in lottery.iterdir():
            d.unlink()
    for s in best:
        link(pool[s], lottery / s)
    (O / "seed_lottery_selection.json").write_text(json.dumps({"ranking_on_dev": rank, "selected": best}, indent=2) + "\n")
    print(f"seed lottery picks {best} from dev ranking {rank}", flush=True)


def main() -> None:
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise SystemExit("no GPU visible")
    jobs: "queue.Queue" = queue.Queue()
    for run in RUNS:
        jobs.put(run)
    failures: list[str] = []
    threads = [threading.Thread(target=worker, args=(g, jobs, failures)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise SystemExit(f"failed runs: {failures}")
    assemble()


if __name__ == "__main__":
    main()
