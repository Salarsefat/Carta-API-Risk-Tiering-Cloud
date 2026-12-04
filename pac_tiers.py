#!/usr/bin/env python3
"""Marginal versus training-conditional (PAC) conformal thresholds.

  python pac_tiers.py --results results --delta 0.05 --resplits 1000 --sims 20000

Proposition 1 of the paper is a marginal guarantee: the benign FPR is at most the budget on average over
calibration sets and test requests. The rate realised with one calibration set is random; for continuous
scores it follows Beta(n + 1 - k, k), k = ceil((n + 1)(1 - e)) (Vovk 2012, "Conditional validity of inductive
conformal predictors"). A training-conditional threshold instead uses the smallest rank k with
P(Beta(n + 1 - k, k) > e) <= delta, so that the realised FPR exceeds e with probability at most delta over the
calibration set.

Part A (exact, Mondrian cells of the paper, from results/tiers_seed*.json):
  for every seed, tier and cell: the probability that one calibration's realised FPR exceeds the cell budget,
  the 95th percentile of the realised FPR, the PAC rank and the smallest n for which a PAC threshold exists;
  and, by simulation of the exact law plus binomial test sampling, the probability that one test split's
  aggregate tier FPR exceeds the tier budget and the p-values of the observed single-split and five-seed-mean
  test FPRs of Table 10 under the least favourable valid null (continuous scores, FPR at its bound).
Part B (empirical, one global cell, from results/preds_seed*.npz; the files hold no validation cells):
  marginal and PAC thresholds from each seed's benign validation scores, applied to test (FPR, false positives,
  recall), and 1000 re-splits of pooled benign validation and test scores into calibration and evaluation
  halves (share of re-splits whose realised FPR exceeds the budget).
Writes pac_tiers.json to --out (default: the results folder).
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
from carta.proposed import DEFAULT_BUDGETS  # noqa: E402

TIERS = ["low", "medium", "high", "critical"]


def rank_marginal(n: int, e: float) -> int:
    return int(math.ceil((n + 1) * (1 - e) - 1e-12))


def rank_pac(n: int, e: float, delta: float) -> int | None:
    """Smallest k <= n with P(Beta(n+1-k, k) > e) <= delta; None if even k = n fails."""
    k0 = max(1, rank_marginal(n, e))
    if k0 > n or beta.sf(e, 1, n) > delta:
        return None
    lo, hi = k0, n  # P(Beta(n+1-k,k) > e) decreases in k: binary search
    while lo < hi:
        mid = (lo + hi) // 2
        if beta.sf(e, n + 1 - mid, mid) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def n_pac_min(e: float, delta: float) -> int:
    """Smallest n with (1 - e)^n <= delta, i.e. a PAC threshold exists (k = n)."""
    return int(math.ceil(math.log(delta) / math.log(1 - e)))


def threshold(cal: np.ndarray, k: int | None) -> float:
    if k is None or k > len(cal) or k < 1:
        return math.inf
    return float(np.sort(cal)[k - 1])


def part_a(rd: Path, delta: float, sims: int, rng) -> dict:
    files = sorted(glob.glob(str(rd / "tiers_seed*.json")))
    seeds, cells_out, sim_out = [], {t: [] for t in TIERS}, {t: [] for t in TIERS}
    for f in files:
        T = json.load(open(f))
        seeds.append(T["seed"])
        ntest = T["n_test_benign_per_cell"]
        for t in TIERS:
            cfg = T["carta_mondrian"]["config"]["per_tier"][t]
            eps = T["budgets"][t]
            rows, draws = [], []
            n_test_tot = 0
            for c, n in cfg["n_cal_benign"].items():
                e = eps * cfg["mult"][c]
                k = rank_marginal(n, e)
                kp = rank_pac(n, e, delta)
                row = {"seed": T["seed"], "cell": c, "n": n, "cell_budget": e, "k": k,
                       "exact_bound": (n + 1 - k) / (n + 1) if k <= n else None,
                       "p_realised_above_budget": float(beta.sf(e, n + 1 - k, k)) if k <= n else None,
                       "q95_realised_over_budget": float(beta.ppf(0.95, n + 1 - k, k) / e) if k <= n else None,
                       "k_pac": kp, "pac_expected_fpr": (n + 1 - kp) / (n + 1) if kp else None,
                       "n_pac_min": n_pac_min(e, delta)}
                rows.append(row)
                # test benign requests of the (possibly pooled) cell
                nt = sum(v for src, v in ntest.items() if cfg["cell_map"].get(src, src) == c)
                n_test_tot += nt
                F = rng.beta(n + 1 - k, k, size=sims) if k <= n else np.zeros(sims)
                draws.append(rng.binomial(nt, F))
            cells_out[t].extend(rows)
            fpr_sim = np.sum(draws, axis=0) / n_test_tot
            obs = T["carta_mondrian"]["test"][t]["fpr"]
            sim_out[t].append({"seed": T["seed"], "observed_test_fpr": obs, "fp": T["carta_mondrian"]["test"][t]["fp"],
                               "n_test_benign": n_test_tot,
                               "p_single_split_above_budget": float((fpr_sim > eps).mean()),
                               "p_value_observed": float((fpr_sim >= obs - 1e-15).mean()),
                               "_sim": fpr_sim})
    summary = {}
    for t in TIERS:
        eps = DEFAULT_BUDGETS[t]
        S = sim_out[t]
        mean_sim = np.mean([s["_sim"] for s in S], axis=0)  # seeds treated as independent
        obs_mean = float(np.mean([s["observed_test_fpr"] for s in S]))
        summary[t] = {"budget": eps,
                      "cells": cells_out[t],
                      "seeds": [{k: v for k, v in s.items() if k != "_sim"} for s in S],
                      "observed_mean_test_fpr": obs_mean,
                      "n_seeds_above_budget": int(sum(s["observed_test_fpr"] > eps for s in S)),
                      "expected_n_seeds_above_budget": float(sum(s["p_single_split_above_budget"] for s in S)),
                      "p_value_five_seed_mean": float((mean_sim >= obs_mean - 1e-15).mean()),
                      "p_mean_of_five_above_budget": float((mean_sim > eps).mean())}
    return {"seeds": seeds, "sims": sims, "tiers": summary}


def part_b(rd: Path, delta: float, resplits: int, rng) -> dict:
    out = {}
    for sysname, (kva, kte) in {"carta": ("carta_va", "carta"), "prior": ("prior_va", "prior")}.items():
        single = {t: {"marginal": [], "pac": []} for t in TIERS}
        resp = {t: {"marginal": [], "pac": []} for t in TIERS}
        for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
            P = np.load(f, allow_pickle=True)
            yv, yt = P["y_va"].astype(int), P["y_te"].astype(int)
            sv, st = P[kva].astype(float), P[kte].astype(float)
            ben_v, ben_t, att_t = sv[yv == 0], st[yt == 0], st[yt == 1]
            for t in TIERS:
                e = DEFAULT_BUDGETS[t]
                for kind, k in (("marginal", rank_marginal(len(ben_v), e)), ("pac", rank_pac(len(ben_v), e, delta))):
                    tau = threshold(ben_v, k)
                    single[t][kind].append({"k": k, "n_cal": int(len(ben_v)), "fp": int((ben_t > tau).sum()),
                                            "n_benign": int(len(ben_t)), "fpr": float((ben_t > tau).mean()),
                                            "tp": int((att_t > tau).sum()), "recall": float((att_t > tau).mean())})
            pool = np.concatenate([ben_v, ben_t])
            half = len(pool) // 2
            km = {t: rank_marginal(half, DEFAULT_BUDGETS[t]) for t in TIERS}
            kp = {t: rank_pac(half, DEFAULT_BUDGETS[t], delta) for t in TIERS}
            for _ in range(resplits):
                idx = rng.permutation(len(pool))
                cal = np.sort(pool[idx[:half]])
                ev = pool[idx[half:]]
                for t in TIERS:
                    for kind, k in (("marginal", km[t]), ("pac", kp[t])):
                        tau = math.inf if (k is None or k > half) else cal[k - 1]
                        resp[t][kind].append(float((ev > tau).mean()))
        res = {}
        for t in TIERS:
            e = DEFAULT_BUDGETS[t]
            res[t] = {"budget": e}
            for kind in ("marginal", "pac"):
                s = single[t][kind]
                r = np.array(resp[t][kind])
                res[t][kind] = {"per_seed": s,
                                "mean_test_fpr": float(np.mean([x["fpr"] for x in s])),
                                "mean_test_fp": float(np.mean([x["fp"] for x in s])),
                                "mean_test_recall": float(np.mean([x["recall"] for x in s])),
                                "seeds_above_budget": int(sum(x["fpr"] > e for x in s)),
                                "resplit_mean_fpr": float(r.mean()),
                                "resplit_share_above_budget": float((r > e).mean()),
                                "resplit_p95_fpr": float(np.percentile(r, 95))}
        out[sysname] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--resplits", type=int, default=1000)
    ap.add_argument("--sims", type=int, default=20000)
    a = ap.parse_args(argv)
    rd = Path(a.results)
    od = Path(a.out) if a.out else rd
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = {"delta": a.delta, "part_a_mondrian_exact": part_a(rd, a.delta, a.sims, rng),
           "part_b_global_empirical": part_b(rd, a.delta, a.resplits, rng)}
    (od / "pac_tiers.json").write_text(json.dumps(out, indent=1))
    A = out["part_a_mondrian_exact"]["tiers"]
    print("== Part A: Mondrian tiers, exact law (validation cells of each seed)")
    for t in TIERS:
        c = A[t]["cells"]
        pe = [x["p_realised_above_budget"] for x in c if x["p_realised_above_budget"] is not None]
        q95 = [x["q95_realised_over_budget"] for x in c if x["q95_realised_over_budget"] is not None]
        nopac = sorted({(x["cell"], x["n"], x["n_pac_min"]) for x in c if x["k_pac"] is None})
        print(f"{t:9s} P(realised > cell budget) {min(pe):.3f}-{max(pe):.3f}; q95/budget {min(q95):.2f}-{max(q95):.2f}; "
              f"single split P(test FPR > budget) {np.mean([s['p_single_split_above_budget'] for s in A[t]['seeds']]):.3f}; "
              f"observed seeds above {A[t]['n_seeds_above_budget']}/5 (expected {A[t]['expected_n_seeds_above_budget']:.2f}); "
              f"5-seed mean {100 * A[t]['observed_mean_test_fpr']:.3f}% p={A[t]['p_value_five_seed_mean']:.3f}; "
              f"per-seed p {[round(s['p_value_observed'], 3) for s in A[t]['seeds']]}; no PAC rank: {nopac[:3]}")
    B = out["part_b_global_empirical"]
    for sysname, res in B.items():
        print(f"== Part B: {sysname}, one global cell, validation -> test (mean over seeds)")
        for t in TIERS:
            m, p = res[t]["marginal"], res[t]["pac"]
            print(f"{t:9s} budget {100 * res[t]['budget']:.2f}% | marginal: FPR {100 * m['mean_test_fpr']:.3f}% "
                  f"(FP {m['mean_test_fp']:.1f}) recall {100 * m['mean_test_recall']:.2f}% seeds>budget {m['seeds_above_budget']} "
                  f"resplits>budget {100 * m['resplit_share_above_budget']:.1f}% | PAC: FPR {100 * p['mean_test_fpr']:.3f}% "
                  f"(FP {p['mean_test_fp']:.1f}) recall {100 * p['mean_test_recall']:.2f}% seeds>budget {p['seeds_above_budget']} "
                  f"resplits>budget {100 * p['resplit_share_above_budget']:.1f}%")
    return out


if __name__ == "__main__":
    main()
