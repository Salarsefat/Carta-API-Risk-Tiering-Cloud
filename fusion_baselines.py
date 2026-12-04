#!/usr/bin/env python3
"""Fusion rules and calibration under one protocol, from the saved base scores.

  python fusion_baselines.py --results results --folds 5

The saved test files hold the raw scores of CARTA's four base learners (character LR, structure-token LR,
boosted trees, Isolation Forest), trained on the training split. With the base learners fixed, this script
compares ways of fusing them under one protocol: every learned part (isotonic maps of the bases, fusion
weights) is fitted by stratified K-fold cross-fitting on the test split and evaluated on the held-out fold, so
all rules see the same data. CARTA's own stack (fitted on training out-of-fold scores, Table 7) and the prior
pipeline are listed for reference.

Separately, every score (fused or not) is passed through the same isotonic calibration, cross-fitted on the
out-of-fold scores with a second fold split, so calibration is evaluated as a layer of its own: ranking metrics
(ROC-AUC, recall at a fixed FPR) do not change under a monotone map, the ECE does.

Rules: each base alone; mean of calibrated probabilities (four bases; three supervised bases); mean of logits of
calibrated probabilities; maximum of calibrated probabilities (also without the boosted trees, as a diagnostic);
mean of empirical CDF values (rank fusion; also without the Isolation Forest, as a diagnostic);
logistic stacking on logits of calibrated probabilities (CARTA's meta-learner without context indicators);
logistic stacking on raw logits; boosted-tree stacking on raw base scores.
Writes fusion_baselines.json to --out (default: the results folder).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.metrics import ece, recall_at_fpr  # noqa: E402

BASES = ["base_char", "base_struct", "base_gbdt", "base_iforest"]
NAMES = {"base_char": "character model", "base_struct": "structure-token model", "base_gbdt": "boosted trees",
         "base_iforest": "Isolation Forest"}


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def iso(x_tr, y_tr):
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(x_tr, y_tr)


def ecdf(train_vals):
    s = np.sort(train_vals)
    return lambda x: np.searchsorted(s, x, side="right") / len(s)


def cross_fit_rules(B: np.ndarray, y: np.ndarray, folds) -> dict[str, np.ndarray]:
    n = len(y)
    out = {k: np.zeros(n) for k in ("mean of calibrated probabilities (4 bases)",
                                    "mean of calibrated probabilities (3 supervised bases)",
                                    "mean of logits (4 bases)", "maximum of calibrated probabilities",
                                    "rank fusion (mean of empirical CDFs)",
                                    "logistic stacking on calibrated logits (CARTA meta without context)",
                                    "logistic stacking on raw logits", "boosted-tree stacking on raw scores",
                                    "maximum of calibrated probabilities, without boosted trees (diagnostic)",
                                    "rank fusion, without Isolation Forest (diagnostic)")}
    for tr, te in folds:
        cal = [iso(B[tr, j], y[tr]) for j in range(B.shape[1])]
        Ptr = np.stack([c.predict(B[tr, j]) for j, c in enumerate(cal)], axis=1)
        Pte = np.stack([c.predict(B[te, j]) for j, c in enumerate(cal)], axis=1)
        out["mean of calibrated probabilities (4 bases)"][te] = Pte.mean(1)
        out["mean of calibrated probabilities (3 supervised bases)"][te] = Pte[:, :3].mean(1)
        out["mean of logits (4 bases)"][te] = logit(Pte).mean(1)
        out["maximum of calibrated probabilities"][te] = Pte.max(1)
        cdfs = [ecdf(B[tr, j]) for j in range(B.shape[1])]
        out["rank fusion (mean of empirical CDFs)"][te] = np.mean([f(B[te, j]) for j, f in enumerate(cdfs)], axis=0)
        # diagnostics: which component makes the maximum and the rank average weak
        out["maximum of calibrated probabilities, without boosted trees (diagnostic)"][te] = Pte[:, [0, 1, 3]].max(1)
        out["rank fusion, without Isolation Forest (diagnostic)"][te] = np.mean([cdfs[j](B[te, j]) for j in range(3)], axis=0)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(logit(Ptr), y[tr])
        out["logistic stacking on calibrated logits (CARTA meta without context)"][te] = m.predict_proba(logit(Pte))[:, 1]
        m = LogisticRegression(C=1.0, max_iter=2000).fit(logit(B[tr]), y[tr])
        out["logistic stacking on raw logits"][te] = m.predict_proba(logit(B[te]))[:, 1]
        g = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                           random_state=0).fit(B[tr], y[tr])
        out["boosted-tree stacking on raw scores"][te] = g.predict_proba(B[te])[:, 1]
    return out


def iso_cross_fit(s: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
    out = np.zeros(len(y))
    for tr, te in folds:
        out[te] = iso(s[tr], y[tr]).predict(s[te])
    return out


def metrics(y, s, s_cal=None, is_prob=True) -> dict:
    d = {"roc_auc": float(roc_auc_score(y, s)),
         "recall_at_0.1pct_fpr": recall_at_fpr(y, s, 0.001)[0],
         "recall_at_1pct_fpr": recall_at_fpr(y, s, 0.01)[0],
         "ece_as_output": float(ece(y, np.clip(s, 0, 1))) if is_prob else None}
    if s_cal is not None:
        d["ece_after_isotonic"] = float(ece(y, s_cal))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    rd = Path(a.results)
    od = Path(a.out) if a.out else rd
    od.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
        seed = int(Path(f).stem.split("seed")[1])
        P = np.load(f, allow_pickle=True)
        y = P["y_te"].astype(int)
        B = np.stack([P[b].astype(float) for b in BASES], axis=1)
        folds = list(StratifiedKFold(a.folds, shuffle=True, random_state=seed).split(B, y))
        folds2 = list(StratifiedKFold(a.folds, shuffle=True, random_state=seed + 1000).split(B, y))
        res = {}
        for j, b in enumerate(BASES):
            res[f"{NAMES[b]} alone"] = metrics(y, B[:, j], iso_cross_fit(B[:, j], y, folds2), is_prob=True)
        for name, s in cross_fit_rules(B, y, folds).items():
            res[name] = metrics(y, s, iso_cross_fit(s, y, folds2), is_prob=not name.startswith("mean of logits"))
        for name, key in (("CARTA stack, fitted on training out-of-fold scores (Table 7)", "carta"),
                          ("prior pipeline, 0.6/0.4 fusion", "prior"), ("prior NLP branch", "prior_nlp"),
                          ("prior ML branch", "prior_ml")):
            s = P[key].astype(float)
            res[name] = metrics(y, s, iso_cross_fit(s, y, folds2), is_prob=True)
        # the prior's own two branches, fused with learned weights under the same cross-fitting
        Bp = np.stack([P["prior_ml"].astype(float), P["prior_nlp"].astype(float)], axis=1)
        s = np.zeros(len(y))
        for tr, te in folds:
            cal = [iso(Bp[tr, j], y[tr]) for j in range(2)]
            Ltr = logit(np.stack([c.predict(Bp[tr, j]) for j, c in enumerate(cal)], axis=1))
            Lte = logit(np.stack([c.predict(Bp[te, j]) for j, c in enumerate(cal)], axis=1))
            s[te] = LogisticRegression(C=1.0, max_iter=2000).fit(Ltr, y[tr]).predict_proba(Lte)[:, 1]
        res["prior ML and NLP branches, logistic stacking (cross-fitted)"] = metrics(y, s, iso_cross_fit(s, y, folds2))
        per_seed.append({"seed": seed, "results": res})
    rows = per_seed[0]["results"].keys()
    agg = {}
    for r in rows:
        agg[r] = {}
        for m in per_seed[0]["results"][r]:
            vals = [ps["results"][r][m] for ps in per_seed if ps["results"][r][m] is not None]
            if vals:
                agg[r][m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    out = {"folds": a.folds, "seeds": [p["seed"] for p in per_seed], "mean_sd": agg, "per_seed": per_seed}
    (od / "fusion_baselines.json").write_text(json.dumps(out, indent=1))
    print(f"{'rule':72s} {'AUC':>7s} {'R@0.1%':>14s} {'R@1%':>14s} {'ECE out':>9s} {'ECE iso':>9s}")
    for r, d in agg.items():
        e_out = f"{100 * d['ece_as_output']['mean']:.2f}" if "ece_as_output" in d else "  -"
        print(f"{r:72s} {100 * d['roc_auc']['mean']:7.3f} {100 * d['recall_at_0.1pct_fpr']['mean']:7.2f}±{100 * d['recall_at_0.1pct_fpr']['sd']:5.2f} "
              f"{100 * d['recall_at_1pct_fpr']['mean']:7.2f}±{100 * d['recall_at_1pct_fpr']['sd']:5.2f} {e_out:>9s} "
              f"{100 * d['ece_after_isotonic']['mean']:9.2f}")
    return out


if __name__ == "__main__":
    main()
