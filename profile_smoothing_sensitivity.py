#!/usr/bin/env python3
"""Sensitivity of CARTA to the smoothing constant delta of the profile scores (Eq. 6).

  python profile_smoothing_sensitivity.py --results results --seed 0 --deltas 0.25 1 4

The profile scores are z = (x - mu) / (sigma + delta), with delta = 1 character for value lengths and
delta_H = 0.25 bit for value entropies in the paper. Each setting scales both constants by the same factor
(delta, delta_H) = (d, d / 4) and refits the tabular part of CARTA (endpoint profiles inside every
cross-fitting fold, boosted trees, Isolation Forest), the calibration maps, the meta-learner and the tiers on
the same split; the two text models are reused from the saved model, so only what depends on delta changes.
Reports test ROC-AUC, recall at 0.1% and 1% FPR and ECE of CARTA and of its boosted trees alone.

Needs bench/bench_seed{seed}.pkl and models_seed{seed}.joblib from run_experiments.py --save-models.
Writes profile_smoothing_seed{seed}.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.metrics import summary  # noqa: E402
from carta.proposed import CARTA  # noqa: E402


def report(y, s):
    r = summary(y, s)
    return {k: r[k] for k in ("roc_auc", "recall@fpr0.001", "recall@fpr0.01", "ece")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.25, 1.0, 4.0])
    a = ap.parse_args()
    rd = Path(a.results)
    bench = pd.read_pickle(rd / "bench" / f"bench_seed{a.seed}.pkl")
    tr, va, te = (bench[bench.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    y_te = te["label"].to_numpy().astype(int)
    ref = joblib.load(rd / f"models_seed{a.seed}.joblib")["carta"]
    out = {"seed": a.seed, "settings": {}}
    for d in a.deltas:
        t0 = time.time()
        if d == 1.0:
            m = ref  # the model of the paper (delta = 1, delta_H = 0.25)
        else:
            m = CARTA(seed=a.seed, profile_kwargs={"len_smooth": d, "ent_smooth": d / 4}).fit(tr, va, reuse=ref)
        pr = m.predict(te)
        out["settings"][str(d)] = {"delta_len": d, "delta_entropy": d / 4, "fit_s": time.time() - t0,
                                   "carta": report(y_te, pr["p"]), "gbdt_alone": report(y_te, pr["base"]["gbdt"]),
                                   "calibration_used": m.calibration_used_}
        c = out["settings"][str(d)]["carta"]
        print(f"delta={d:g}: ROC-AUC {100 * c['roc_auc']:.2f}% R@0.1% {100 * c['recall@fpr0.001']:.2f}% "
              f"R@1% {100 * c['recall@fpr0.01']:.2f}% ECE {100 * c['ece']:.2f}%", flush=True)
    (rd / f"profile_smoothing_seed{a.seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
