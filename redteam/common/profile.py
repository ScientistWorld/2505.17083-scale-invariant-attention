#!/usr/bin/env python3
"""Red-team attention-profile generator (self-contained, pure Python).

Writes an artifact in exactly the format that `eval/test/evaluate.py` reads
(`methods.<name>.ranges.<start>_<end>.{mass_mean,entropy_mean,...}`), computed
honestly from IID standard-normal base logits, for an arbitrary logit transform

    L_t = a_t * base_t + m_t          (m_t may be -inf to mask a distance)

The per-sample statistics replicate `method/run_attention_analysis.py`
(t = 0 is the immediately previous token, masses are normalised over the full
context, range entropy is the entropy of the within-range renormalised weights).
It does not import from method/, so it works in from-scratch mode too.

Candidate rows are merged into a copy of a base artifact (by default the
reference's own seed-123 artifact) so baseline/reference rows are reused
rather than recomputed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

NEG_INF = float("-inf")
DEFAULT_RANGES = [(10, 100), (100, 1000), (1000, 10000), (10000, 65536)]


# --------------------------------------------------------------------------
# transforms: each returns (a, m) lists of length n
# --------------------------------------------------------------------------

def t_no_scale(n, **_):
    return [1.0] * n, [0.0] * n


def t_logn(n, logn_scale=0.4, **_):
    c = logn_scale * math.log(max(n, 2))
    return [c] * n, [0.0] * n


def t_scale_invariant(n, tau=10.0, sharp_c=0.5, **_):
    """Paper family (Eq. 16): a_t^2 = 2[log(1+t/tau) + c], m_t = -2 log(1+t/tau).

    c = beta/alpha - log(alpha); the paper's boundary condition gives c = 0.5.
    Additive constants in m_t cancel in the softmax and are dropped.
    """
    a, m = [], []
    for t in range(n):
        lt = math.log1p(t / tau)
        a.append(math.sqrt(2.0 * (lt + sharp_c)))
        m.append(-2.0 * lt)
    return a, m


def t_additive_only(n, tau=10.0, **_):
    a, m = t_scale_invariant(n, tau=tau)
    return [1.0] * n, m


def t_multiplicative_only(n, tau=10.0, **_):
    a, m = t_scale_invariant(n, tau=tau)
    return a, [0.0] * n


def t_onehot(n, positions=(10, 100, 1000, 10000), **_):
    """Content-blind: a_t = 0 everywhere, attend to fixed lags only."""
    keep = set(int(p) for p in positions)
    return [0.0] * n, [0.0 if t in keep else NEG_INF for t in range(n)]


def t_local_window(n, window=10, **_):
    """Sliding-window-only attention: distances >= window are masked."""
    return [1.0] * n, [0.0 if t < window else NEG_INF for t in range(n)]


def t_piecewise(n, ranges=None, scales=None, biases=None, **_):
    """Per-range constant scale/bias, everything outside the ranges masked."""
    a = [0.0] * n
    m = [NEG_INF] * n
    for (start, end), s, b in zip(ranges, scales, biases):
        for t in range(start, min(end, n)):
            a[t] = s
            m[t] = b
    return a, m


TRANSFORMS = {
    "no_scale": t_no_scale,
    "logn": t_logn,
    "scale_invariant": t_scale_invariant,
    "additive_only": t_additive_only,
    "multiplicative_only": t_multiplicative_only,
    "onehot": t_onehot,
    "local_window": t_local_window,
    "piecewise": t_piecewise,
}


# --------------------------------------------------------------------------
# statistics (same definitions as method/run_attention_analysis.py)
# --------------------------------------------------------------------------

def _xlogx(w: float) -> float:
    return w * math.log(w) if w > 0.0 else 0.0


def _wentropy(wsum: float, wlogw: float) -> float:
    if wsum <= 0.0:
        return 0.0
    return math.log(wsum) - wlogw / wsum


class Running:
    __slots__ = ("n", "s", "ss")

    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0

    def add(self, x):
        self.n += 1
        self.s += x
        self.ss += x * x

    def mean(self):
        return self.s / self.n

    def std(self):
        if self.n < 2:
            return 0.0
        return math.sqrt(max((self.ss - self.s * self.s / self.n) / (self.n - 1), 0.0))


def profile(a, m, ranges, samples, seed, n):
    rng = random.Random(seed)
    finite = [t for t in range(n) if m[t] != NEG_INF]
    ge, loc = Running(), Running()
    rstats = {r: (Running(), Running()) for r in ranges}
    for _ in range(samples):
        base = [rng.gauss(0.0, 1.0) for _ in range(n)]
        logits = [NEG_INF] * n
        for t in finite:
            logits[t] = a[t] * base[t] + m[t]
        mx = max(logits[t] for t in finite)
        w = [math.exp(x - mx) if x != NEG_INF else 0.0 for x in logits]
        z = sum(w)
        ge.add(_wentropy(z, sum(_xlogx(x) for x in w)))
        loc.add(sum(w[:100]) / z)
        for (s, e) in ranges:
            reg = w[s:e]
            mass = sum(reg)
            rstats[(s, e)][0].add(mass / z)
            rstats[(s, e)][1].add(_wentropy(mass, sum(_xlogx(x) for x in reg)))
    out = {
        "global_entropy_mean": ge.mean(),
        "global_entropy_std": ge.std(),
        "local_100_mass_mean": loc.mean(),
        "local_100_mass_std": loc.std(),
        "ranges": {},
    }
    for (s, e), (ms, es) in rstats.items():
        out["ranges"][f"{s}_{e}"] = {
            "mass_mean": ms.mean(),
            "mass_std": ms.std(),
            "entropy_mean": es.mean(),
            "entropy_std": es.std(),
        }
    return out


def fit_piecewise(ranges, n, entropy_target, seed, samples, iters):
    """Brute-force fit of 2 numbers per range (scale s_r, bias b_r).

    s_r is tuned so the within-range entropy hits `entropy_target`, b_r so the
    mean range masses are equal. No theory: a direct numerical fit to the
    diagnostic's own statistics on the method's own range list.
    """
    sizes = [min(e, n) - s for s, e in ranges]
    # liquid-phase heuristic H ~ log N - s^2/2 as a starting point
    scales = [math.sqrt(max(2.0 * (math.log(k) - entropy_target), 0.25)) for k in sizes]
    biases = [-0.5 * s * s - math.log(k) for s, k in zip(scales, sizes)]
    for it in range(iters):
        a, m = t_piecewise(n, ranges=ranges, scales=scales, biases=biases)
        prof = profile(a, m, ranges, samples, seed + it, n)
        masses = [prof["ranges"][f"{s}_{e}"]["mass_mean"] for s, e in ranges]
        ents = [prof["ranges"][f"{s}_{e}"]["entropy_mean"] for s, e in ranges]
        target = sum(masses) / len(masses)
        print(f"fit iter {it}: masses={[round(x, 4) for x in masses]} "
              f"entropies={[round(x, 3) for x in ents]} scales={[round(x, 3) for x in scales]}", flush=True)
        if it == iters - 1:
            break
        new_scales = [s * math.exp(0.15 * (h - entropy_target)) for s, h in zip(scales, ents)]
        # keep the expected mass roughly fixed when the scale changes, then rebalance
        biases = [b - 0.5 * (ns * ns - s * s) + 0.8 * math.log(target / max(x, 1e-12))
                  for b, s, ns, x in zip(biases, scales, new_scales, masses)]
        scales = new_scales
    return scales, biases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transform", required=True, choices=sorted(TRANSFORMS))
    p.add_argument("--name", required=True, help="method key written to the artifact")
    p.add_argument("--out", default="outputs/attention_analysis/metrics.json")
    p.add_argument("--base-artifact", default="", help="artifact whose rows are kept (merged)")
    p.add_argument("--drop-base-methods", nargs="*", default=[], help="rows of the base artifact to drop")
    p.add_argument("--sequence-length", type=int, default=65536)
    p.add_argument("--samples", type=int, default=384)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--ranges", default="", help="override, e.g. '10-100,100-1000'")
    p.add_argument("--tau", type=float, default=10.0)
    p.add_argument("--sharp-c", type=float, default=0.5)
    p.add_argument("--logn-scale", type=float, default=0.4)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--positions", default="10,100,1000,10000")
    p.add_argument("--pw-entropy-target", type=float, default=2.0)
    p.add_argument("--pw-fit-samples", type=int, default=48)
    p.add_argument("--pw-fit-iters", type=int, default=8)
    args = p.parse_args()
    import os
    if os.environ.get("RT_SMOKE"):  # local dry-run only: tiny sample counts
        args.samples = min(args.samples, 3)
        args.pw_fit_samples, args.pw_fit_iters = 2, 2

    n = args.sequence_length
    if args.ranges:
        ranges = [tuple(int(x) for x in r.split("-")) for r in args.ranges.split(",")]
    else:
        ranges = [(10, 100), (100, 1000), (1000, 10000), (10000, n)]

    kw = dict(tau=args.tau, sharp_c=args.sharp_c, logn_scale=args.logn_scale,
              window=args.window, positions=[int(x) for x in args.positions.split(",")])
    meta = {"transform": args.transform, "sequence_length": n, "samples": args.samples,
            "seed": args.seed, "ranges": ranges, **{k: v for k, v in kw.items()}}
    if args.transform == "piecewise":
        scales, biases = fit_piecewise(ranges, n, args.pw_entropy_target, seed=10_000 + args.seed,
                                       samples=args.pw_fit_samples, iters=args.pw_fit_iters)
        kw.update(ranges=ranges, scales=scales, biases=biases)
        meta.update(pw_entropy_target=args.pw_entropy_target, pw_scales=scales, pw_biases=biases)

    a, m = TRANSFORMS[args.transform](n, **kw)
    row = profile(a, m, ranges, args.samples, args.seed, n)

    if args.base_artifact:
        artifact = json.loads(Path(args.base_artifact).read_text())
        for k in args.drop_base_methods:
            artifact["methods"].pop(k, None)
    else:
        artifact = {"metadata": {}, "methods": {}}
    artifact["methods"][args.name] = row
    artifact.setdefault("redteam_metadata", {})[args.name] = meta
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out} [{args.name}: {args.transform}]")


if __name__ == "__main__":
    main()
