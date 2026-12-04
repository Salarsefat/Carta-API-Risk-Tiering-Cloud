#!/usr/bin/env python3
"""Absolute counts, exact intervals and template-clustered bootstrap.

  python uncertainty_counts.py --results results --boot 1000

1. Counts at the validation-chosen 0.1% and 1% FPR thresholds (Section 4.1): false positives among the benign
   test requests, detected and missed attacks, with exact Clopper-Pearson 95% intervals, per seed and pooled.
2. Counts per risk tier (Mondrian tiers of Table 10, from results/tiers_seed*.json) with exact intervals.
3. Uncertainty of recall at 0.1% FPR (the ROC point of Table 7) and of the difference to the prior pipeline,
   by a paired bootstrap over requests and by a paired cluster bootstrap that resamples whole clusters of
   related requests. The saved files hold no request text, so clusters are approximated from scores: requests
   with an identical structure-token score (same float32 value) share their structure-token sequence, i.e. the
   same request template after digits and long identifiers are replaced by placeholders (the largest such cluster
   holds 1124 benign log requests with 1123 different character-model scores). Near-saturated scores (>= 0.9999)
   can also coincide for different attacks; such accidental clusters hold at most 19 requests and only widen the
   intervals. `extra_experiments.py template-bootstrap` builds the clusters from the request text instead,
   when the datasets are available. The five-seed mean difference is bootstrapped by averaging independent
   per-seed replicates.
Writes uncertainty_counts.json to --out (default: the results folder).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.metrics import recall_at_fpr, threshold_at_fpr  # noqa: E402

TIERS = ["low", "medium", "high", "critical"]


def cp(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def boot_recall(y, s_list, groups, B, rng, fprs=(0.001, 0.01)):
    """Paired bootstrap of recall at fixed FPRs (ROC points); groups=None resamples requests.
    Returns an array (draws, len(fprs) * len(s_list)), FPR-major."""
    n = len(y)
    if groups is None:
        draws = (rng.integers(0, n, n) for _ in range(B))
    else:
        uniq, inv = np.unique(groups, return_inverse=True)
        members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        K = len(uniq)

        def gen():
            for _ in range(B):
                pick = rng.integers(0, K, K)
                yield np.concatenate([members[i] for i in pick])
        draws = gen()
    out = []
    for idx in draws:
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        out.append([recall_at_fpr(yy, s[idx], f)[0] for f in fprs for s in s_list])
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    rd = Path(a.results)
    od = Path(a.out) if a.out else rd
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = {"thresholds": {}, "tiers": {}, "bootstrap": {}, "clusters": {}}
    pooled, reps = {}, {}
    for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
        seed = int(Path(f).stem.split("seed")[1])
        P = np.load(f, allow_pickle=True)
        yv, yt = P["y_va"].astype(int), P["y_te"].astype(int)
        nb, na = int((yt == 0).sum()), int((yt == 1).sum())
        for det, kva in (("carta", "carta_va"), ("prior", "prior_va")):
            for e in (0.001, 0.01):
                tau = threshold_at_fpr(yv, P[kva].astype(float), e)
                hit = P[det].astype(float) >= tau
                fp, tp = int(hit[yt == 0].sum()), int(hit[yt == 1].sum())
                d = {"seed": seed, "n_benign": nb, "n_attack": na, "fp": fp, "tp": tp, "fn": na - tp,
                     "fpr": fp / nb, "fpr_ci": cp(fp, nb), "recall": tp / na, "recall_ci": cp(tp, na)}
                out["thresholds"].setdefault(f"{det}@{e}", []).append(d)
                pl = pooled.setdefault(f"{det}@{e}", [0, 0, 0, 0])
                pl[0] += fp
                pl[1] += nb
                pl[2] += tp
                pl[3] += na
        # clusters approximated from the structure-token score
        g_tpl = P["base_struct"].astype(np.float32).view(np.uint32)
        _, inv, cnt = np.unique(g_tpl, return_inverse=True, return_counts=True)
        out["clusters"][str(seed)] = {"n_requests": int(len(yt)), "n_clusters": int(len(cnt)), "largest": int(cnt.max()),
                                      "requests_in_clusters_of_2_or_more": int((cnt[inv] > 1).sum()),
                                      "clusters_with_both_labels": int(sum(0 < yt[inv == i].sum() < c for i, c in enumerate(cnt) if c > 1))}
        S = [P["carta"].astype(float), P["prior"].astype(float), P["prior_nlp"].astype(float)]
        res = {"point": {f"{nm}@{f}": recall_at_fpr(yt, s, f)[0] for f in (0.001, 0.01)
                         for nm, s in zip(("carta", "prior", "prior_nlp"), S)}}
        for name, groups in (("requests", None), ("template", g_tpl)):
            R = boot_recall(yt, S, groups, a.boot, rng)
            reps.setdefault(name, []).append(R)
            q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
            d = {"n_boot": int(len(R))}
            for j, f in enumerate((0.001, 0.01)):
                c, p_, n_ = R[:, 3 * j], R[:, 3 * j + 1], R[:, 3 * j + 2]
                d[f"carta@{f}_ci"] = q(c)
                d[f"diff_prior@{f}_ci"] = q(c - p_)
                d[f"diff_prior_nlp@{f}_ci"] = q(c - n_)
                d[f"diff_prior@{f}_sd"] = float(np.std(c - p_, ddof=1))
                d[f"diff_prior_nlp@{f}_sd"] = float(np.std(c - n_, ddof=1))
            res[name] = d
        out["bootstrap"][str(seed)] = res
    out["five_seed_mean"] = {}
    for name, Rs in reps.items():
        m = min(len(R) for R in Rs)
        M = np.mean([R[:m] for R in Rs], axis=0)
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        out["five_seed_mean"][name] = {f"diff_prior@{f}_ci": q(M[:, 3 * j] - M[:, 3 * j + 1]) for j, f in enumerate((0.001, 0.01))}
        out["five_seed_mean"][name].update({f"diff_prior_nlp@{f}_ci": q(M[:, 3 * j] - M[:, 3 * j + 2]) for j, f in enumerate((0.001, 0.01))})
    out["thresholds_pooled"] = {k: {"fp": v[0], "n_benign": v[1], "fpr": v[0] / v[1], "fpr_ci": cp(v[0], v[1]),
                                    "tp": v[2], "n_attack": v[3], "recall": v[2] / v[3], "recall_ci": cp(v[2], v[3]),
                                    "missed": v[3] - v[2]} for k, v in pooled.items()}
    for f in sorted(glob.glob(str(rd / "tiers_seed*.json"))):
        T = json.load(open(f))
        for t in TIERS:
            r = T["carta_mondrian"]["test"][t]
            nb = int(sum(c["n_benign"] for c in r["cells"].values()))
            na = int(sum(c["n_attack"] for c in r["cells"].values()))
            out["tiers"].setdefault(t, []).append({"seed": T["seed"], "fp": r["fp"], "n_benign": nb, "fpr_ci": cp(r["fp"], nb),
                                                   "tp": r["tp"], "n_attack": na, "missed": na - r["tp"]})
    for t, rows in out["tiers"].items():
        fp, nb = sum(r["fp"] for r in rows), sum(r["n_benign"] for r in rows)
        tp, na = sum(r["tp"] for r in rows), sum(r["n_attack"] for r in rows)
        out.setdefault("tiers_pooled", {})[t] = {"fp": fp, "n_benign": nb, "fpr": fp / nb, "fpr_ci": cp(fp, nb),
                                                 "fp_per_seed": [r["fp"] for r in rows], "missed_per_seed": [r["missed"] for r in rows],
                                                 "tp": tp, "n_attack": na}
    (od / "uncertainty_counts.json").write_text(json.dumps(out, indent=1))
    for k, v in out["thresholds_pooled"].items():
        per = out["thresholds"][k]
        print(f"{k:13s} FP per seed {[r['fp'] for r in per]} of ~{per[0]['n_benign']} benign; pooled FPR {100 * v['fpr']:.3f}% "
              f"[{100 * v['fpr_ci'][0]:.3f}, {100 * v['fpr_ci'][1]:.3f}]; missed per seed {[r['fn'] for r in per]} of ~{per[0]['n_attack']}; "
              f"pooled recall {100 * v['recall']:.2f}% [{100 * v['recall_ci'][0]:.2f}, {100 * v['recall_ci'][1]:.2f}]")
    for t, v in out["tiers_pooled"].items():
        print(f"tier {t:9s} FP per seed {v['fp_per_seed']}, pooled FPR {100 * v['fpr']:.3f}% [{100 * v['fpr_ci'][0]:.3f}, {100 * v['fpr_ci'][1]:.3f}], missed per seed {v['missed_per_seed']}")
    for s, c in out["clusters"].items():
        print("seed", s, c)
    for s_, r in out["bootstrap"].items():
        print(f"seed {s_}: point " + ", ".join(f"{k} {100 * v:.2f}" for k, v in r["point"].items()))
        for name in ("requests", "template"):
            b = r[name]
            print(f"   {name:9s} " + " | ".join(f"@{f}: CARTA [{100 * b[f'carta@{f}_ci'][0]:.2f},{100 * b[f'carta@{f}_ci'][1]:.2f}] "
                                               f"vs prior [{100 * b[f'diff_prior@{f}_ci'][0]:.2f},{100 * b[f'diff_prior@{f}_ci'][1]:.2f}] "
                                               f"vs NLP [{100 * b[f'diff_prior_nlp@{f}_ci'][0]:.2f},{100 * b[f'diff_prior_nlp@{f}_ci'][1]:.2f}]"
                                               for f in (0.001, 0.01)))
    for name, d in out["five_seed_mean"].items():
        print("five-seed mean", name, {k: [round(100 * x, 2) for x in v] for k, v in d.items()})
    return out


if __name__ == "__main__":
    main()
