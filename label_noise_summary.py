#!/usr/bin/env python3
"""Summary of the label-noise sensitivity analysis.

  python label_noise_summary.py --results results

Reads label_noise_seed*.json (written by label_noise.py) and split_pvalues_seed*.json (split_pvalues.py) and
reports, per seed and averaged over seeds:
  * how many benign-labelled test requests of the web-server logs match the fixed signature list of
    label_noise.py (the list is applied mechanically; the same relabelling is used for both detectors);
  * recall at 0.1% FPR and the high/critical-tier FPRs of both detectors with the original and the corrected
    labels, so that the effect of the relabelling on each detector can be compared;
  * the one-sided p-values of the single validation->test split within the re-split distribution
    (Mondrian tiers, 5 seeds x 4 tiers = 20 cases) with the ORIGINAL labels, the number of cases with
    p <= 0.05, and a Bonferroni and a Sidak view of the smallest p-value over the 20 cases.
Nothing is refitted; the inputs are the saved result files.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

TIERS = ["low", "medium", "high", "critical"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rd = Path(a.results)
    L = {int(json.load(open(f))["seed"]): json.load(open(f)) for f in sorted(glob.glob(str(rd / "label_noise_seed*.json")))}
    S = {int(json.load(open(f))["seed"]): json.load(open(f)) for f in sorted(glob.glob(str(rd / "split_pvalues_seed*.json")))}
    seeds = sorted(L)
    per_seed = {}
    for s in seeds:
        d = L[s]
        row = {"n_test_relabelled": d["n_test_relabelled"]}
        for name in ("carta", "prior"):
            for lab in ("original", "corrected"):
                r = d[name][lab]
                row[f"{name}_{lab}_recall@0.1%"] = r["recall@fpr0.001"]
                for mode in ("mondrian", "global"):
                    for t in ("high", "critical"):
                        row[f"{name}_{lab}_{mode}_{t}_fpr"] = r[f"{mode}_{t}_fpr"]
        per_seed[s] = row
    mean = {k: float(np.mean([per_seed[s][k] for s in seeds])) for k in per_seed[seeds[0]]}
    gain = {name: float(np.mean([per_seed[s][f"{name}_corrected_recall@0.1%"] - per_seed[s][f"{name}_original_recall@0.1%"]
                                 for s in seeds])) for name in ("carta", "prior")}
    p_orig = {f"seed{s}_{t}": S[s]["original"]["mondrian"][t]["p_one_sided"] for s in sorted(S) for t in TIERS}
    p_corr = {f"seed{s}_{t}": S[s]["corrected"]["mondrian"][t]["p_one_sided"] for s in sorted(S) for t in TIERS}
    m = len(p_orig)
    pmin = min(p_orig.values())
    out = {"seeds": seeds, "per_seed": per_seed, "mean_over_seeds": mean,
           "mean_recall_gain_from_relabelling_pp": {k: 100 * v for k, v in gain.items()},
           "pvalues_mondrian_original": p_orig, "pvalues_mondrian_corrected": p_corr,
           "n_cases": m, "n_p_le_0.05_original": int(sum(p <= 0.05 for p in p_orig.values())),
           "expected_p_le_0.05_under_validity": 0.05 * m,
           "min_p_original": pmin, "bonferroni_threshold_0.05": 0.05 / m,
           "min_p_bonferroni_adjusted": min(1.0, m * pmin), "min_p_sidak_adjusted": 1 - (1 - pmin) ** m}
    (rd / "label_noise_summary.json").write_text(json.dumps(out, indent=1))
    print(f"test requests relabelled per seed: {[per_seed[s]['n_test_relabelled'] for s in seeds]}")
    for name in ("carta", "prior"):
        print(f"{name:6s} recall@0.1% FPR original {100 * mean[f'{name}_original_recall@0.1%']:.2f}%  corrected "
              f"{100 * mean[f'{name}_corrected_recall@0.1%']:.2f}%  (gain {100 * gain[name]:+.2f} pp)")
    print(f"Mondrian p-values, original labels: {m} cases, {out['n_p_le_0.05_original']} with p <= 0.05 "
          f"(expected {0.05 * m:.1f} if valid); min p = {pmin:.4f}, Bonferroni-adjusted {out['min_p_bonferroni_adjusted']:.3f}, "
          f"Sidak-adjusted {out['min_p_sidak_adjusted']:.3f}")


if __name__ == "__main__":
    main()
