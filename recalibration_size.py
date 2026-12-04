#!/usr/bin/env python3
"""How much benign local traffic does per-site conformal recalibration need?

  python recalibration_size.py --results results

Part 1 (analytic, no data needed). For a cell with n benign calibration scores and per-cell budget
e = eps_t * m_c, the split-conformal threshold is the k-th smallest score with k = ceil((n + 1)(1 - e)).
The tier can be certified only if k <= n, i.e. n >= 1/e - 1. For continuous, exchangeable scores the
false-positive rate realised by one calibration set (the probability that a new benign request exceeds that
set's threshold) follows Beta(n + 1 - k, k); its mean is the exact bound (n + 1 - k)/(n + 1) <= e. For each
tier and cell we report the minimum n, and the smallest n from which on the 95th percentile of the realised
rate stays within 1.5 and 2 times the budget. The cell multipliers m_c are read from the saved tier files.

Part 2 (empirical check on the saved scores). CARTA's benign validation and test scores of every seed are
pooled; n of them are drawn at random as "local" calibration traffic, a global threshold is computed for each
tier, and the false-positive rate is measured on the remaining benign scores. Repeated --reps times per seed.
Ties in the scores (the isotonic maps are step functions) can only lower the realised rate. For large n the
measured spread also contains the sampling noise of the remaining evaluation scores, so it exceeds the Beta law.

Writes recalibration_size.json in the results folder.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.proposed import DEFAULT_BUDGETS, conformal_threshold  # noqa: E402

TIERS = ["low", "medium", "high", "critical"]


def k_of(n: np.ndarray, e: float) -> np.ndarray:
    return np.ceil((n + 1) * (1 - e) - 1e-12).astype(int)


def analytic(e: float, n_max: int = 400_000) -> dict:
    n = np.arange(1, n_max + 1)
    k = k_of(n, e)
    ok = k <= n
    n_min = int(n[ok][0])
    a, b = (n + 1 - k)[ok], k[ok]
    p95 = np.full(len(n), np.inf)
    p95[ok] = beta.ppf(0.95, a, b)
    out = {"budget": e, "n_min": n_min}
    for f in (1.5, 2.0):
        bad = np.where(p95 > f * e)[0]  # last n that still violates the condition (sawtooth in n)
        out[f"n_p95_within_{f:g}x"] = int(n[bad[-1] + 1]) if len(bad) and bad[-1] + 1 < len(n) else None
    for nn in (500, 1000, 2000, 5000, 10000, 20000):
        kk = int(k_of(np.array([nn]), e)[0])
        if kk <= nn:
            out[f"n{nn}"] = {"mean": (nn + 1 - kk) / (nn + 1), "p95": float(beta.ppf(0.95, nn + 1 - kk, kk))}
        else:
            out[f"n{nn}"] = None
    return out


def multipliers(rd: Path) -> dict:
    """Mean cell multipliers per tier over the saved seeds (the cells pooled at a tier are absent)."""
    acc: dict = {}
    for f in sorted(glob.glob(str(rd / "tiers_seed*.json"))):
        per = json.load(open(f))["carta_mondrian"]["config"]["per_tier"]
        for t in TIERS:
            for c, m in per[t]["mult"].items():
                acc.setdefault(t, {}).setdefault(c, []).append(m)
    return {t: {c: float(np.mean(v)) for c, v in d.items()} for t, d in acc.items()}


def empirical(rd: Path, reps: int, sizes, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    res = {t: {str(n): [] for n in sizes} for t in TIERS}
    for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
        P = np.load(f, allow_pickle=True)
        s = np.concatenate([P["carta_va"][P["y_va"] == 0], P["carta"][P["y_te"] == 0]]).astype(float)
        for n in sizes:
            for _ in range(reps):
                idx = rng.permutation(len(s))
                cal, ev = s[idx[:n]], s[idx[n:]]
                for t in TIERS:
                    tau = conformal_threshold(cal, DEFAULT_BUDGETS[t])
                    res[t][str(n)].append(float((ev > tau).mean()) if math.isfinite(tau) else 0.0)
    out = {}
    for t in TIERS:
        out[t] = {}
        for n in sizes:
            v = np.array(res[t][str(n)])
            k = int(k_of(np.array([n]), DEFAULT_BUDGETS[t])[0])
            out[t][str(n)] = {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)),
                              "beta_mean": (n + 1 - k) / (n + 1) if k <= n else None,
                              "beta_p95": float(beta.ppf(0.95, n + 1 - k, k)) if k <= n else None,
                              "draws": int(len(v))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--reps", type=int, default=400)
    a = ap.parse_args()
    rd = Path(a.results)
    mult = multipliers(rd)
    ana = {"global": {t: analytic(DEFAULT_BUDGETS[t]) for t in TIERS}}
    for t in TIERS:
        for c, m in mult[t].items():
            ana.setdefault(f"cell_{c}", {})[t] = dict(analytic(DEFAULT_BUDGETS[t] * m), multiplier=m)
    sizes = [500, 1000, 2000, 5000, 10000]
    emp = empirical(rd, a.reps, sizes)
    out = {"analytic": ana, "empirical_global_carta": emp, "multipliers": mult,
           "note": "budgets as fractions; empirical: CARTA benign validation+test scores pooled per seed, "
                   f"{a.reps} random calibration draws per seed and size, rate measured on the remaining benign scores"}
    (rd / "recalibration_size.json").write_text(json.dumps(out, indent=1))
    print("tier       cell     budget%   n_min  n(p95<=1.5x)  n(p95<=2x)")
    for c in ana:
        for t, r in ana[c].items():
            print(f"{t:9s} {c:12s} {100 * r['budget']:7.4f} {r['n_min']:7d} {str(r['n_p95_within_1.5x']):>12s} {str(r['n_p95_within_2x']):>10s}")
    print("\nempirical (global, CARTA scores): mean / p95 realised FPR (%) vs Beta law")
    for t in TIERS:
        for n in sizes:
            r = emp[t][str(n)]
            bm = "-" if r["beta_mean"] is None else f"{100 * r['beta_mean']:.3f}/{100 * r['beta_p95']:.3f}"
            print(f"{t:9s} n={n:6d}  {100 * r['mean']:.3f}/{100 * r['p95']:.3f}   beta {bm}")


if __name__ == "__main__":
    main()
