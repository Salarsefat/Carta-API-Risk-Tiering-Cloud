#!/usr/bin/env python3
"""Tables of the paper with every rate in percent.

  python paper_tables.py --results results

Reads the per-seed result files and writes PAPER_TABLES.md in the results folder: the detection table
(ROC-AUC, recall at 0.1% and 1% FPR, ECE; mean +- s.d. over seeds), the per-source table, the ablation table
(seed 0) and the single-source table (seed 0), all in percent. ROC-AUC is the probability that a random
attack scores above a random benign request and ECE is an average absolute gap between predicted
probability and observed frequency, so both are shown in percent like recall and FPR.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

METHODS = [("prior_weighted", "Prior pipeline, 0.6/0.4 fusion"), ("prior_adaptive", "Prior pipeline, adaptive fusion"),
           ("prior_ml_branch", "Prior ML branch"), ("prior_nlp_branch", "Prior NLP branch"),
           ("carta_component_char", "CARTA character model alone"),
           ("carta_component_struct", "CARTA structure-token model alone"),
           ("carta_component_gbdt", "CARTA boosted trees alone"), ("carta", "CARTA (full stack)")]
ABLATION = [("full", "Full CARTA"), ("drop_gbdt", "Without boosted trees"),
            ("text_only(char+struct)", "Text models only (no context features)"),
            ("tabular_only(gbdt+iforest)", "Tabular models only (with context features)"),
            ("no_endpoint_profile", "Without endpoint profiles"), ("base_calibration_none", "Without isotonic base calibration"),
            ("drop_struct", "Without structure tokens"), ("drop_char", "Without character n-grams"),
            ("no_context_anywhere", "Without context features"), ("drop_iforest", "Without Isolation Forest")]
CROSS = ["csic2010->csic2010", "httpparams->httpparams", "weblogs2019->weblogs2019", "csic2010->httpparams",
         "httpparams->csic2010", "csic2010->weblogs2019", "httpparams->weblogs2019", "weblogs2019->csic2010",
         "weblogs2019->httpparams"]


def ms(v, nd=2):
    v = 100 * np.asarray(v, float)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v[0]:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rd = Path(a.results)
    R = [json.load(open(f)) for f in sorted(glob.glob(str(rd / "results_seed*.json")))]
    L = ["# Tables of the paper (all values in %)", "",
         f"Seeds {[r['seed'] for r in R]}; mean ± s.d. over seeds unless a seed is named.", "",
         "## Detection on the test split", "",
         "| Model | ROC-AUC (%) | Recall @ 0.1% FPR (%) | Recall @ 1% FPR (%) | ECE (%) |", "|---|---|---|---|---|"]
    for k, name in METHODS:
        t = [r["methods"][k]["test"] for r in R]
        L.append(f"| {name} | {ms([x['roc_auc'] for x in t])} | {ms([x['recall@fpr0.001'] for x in t])} | "
                 f"{ms([x['recall@fpr0.01'] for x in t])} | {ms([x['ece'] for x in t])} |")
    L += ["", "## Per-source results (thresholds within each source)", "",
          "| Source | ROC-AUC CARTA (%) | ROC-AUC prior (%) | R@0.1% CARTA | R@0.1% prior | R@1% CARTA | R@1% prior |",
          "|---|---|---|---|---|---|---|"]
    for src in ("csic2010", "httpparams", "weblogs2019"):
        P = [r["per_source"][src] for r in R]
        cells = []
        for metric in ("roc_auc", "recall@fpr0.001", "recall@fpr0.01"):
            cells += [ms([p["carta"][metric] for p in P]), ms([p["prior_weighted"][metric] for p in P])]
        L.append(f"| {src} | " + " | ".join(cells) + " |")
    r0 = next(r for r in R if r["seed"] == 0)
    if "ablation" in r0:
        L += ["", "## Ablations (seed 0)", "", "| Variant | ROC-AUC (%) | R@0.1% (%) | R@1% (%) | ECE (%) |", "|---|---|---|---|---|"]
        for k, name in ABLATION:
            t = r0["ablation"][k]["test"]
            L.append(f"| {name} | {100 * t['roc_auc']:.2f} | {100 * t['recall@fpr0.001']:.2f} | {100 * t['recall@fpr0.01']:.2f} | {100 * t['ece']:.2f} |")
    if "cross_dataset" in r0:
        L += ["", "## Single-source training (seed 0)", "",
              "| Trained on -> tested on | ROC-AUC CARTA (%) | ROC-AUC prior (%) | R@1% CARTA (%) | R@1% prior (%) |", "|---|---|---|---|---|"]
        for k in CROSS:
            c = r0["cross_dataset"][k]
            L.append(f"| {k} | {100 * c['carta']['roc_auc']:.2f} | {100 * c['prior_weighted']['roc_auc']:.2f} | "
                     f"{100 * c['carta']['recall@fpr0.01']:.2f} | {100 * c['prior_weighted']['recall@fpr0.01']:.2f} |")
    L += optional_tables(rd)
    (rd / "PAPER_TABLES.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def optional_tables(rd: Path) -> list[str]:
    """Tables 8, 12 and the labelled recalibration check, if their result files exist."""
    L = []
    f = rd / "fusion_baselines.json"
    if f.exists():
        F = json.load(open(f))["mean_sd"]
        L += ["", "## Fusion rules and calibration under one protocol (Table 8)", "",
              "| Scores and fusion rule | ROC-AUC (%) | R@0.1% (%) | R@1% (%) | ECE as output (%) | ECE after isotonic map (%) |",
              "|---|---|---|---|---|---|"]
        for k, d in F.items():
            eo = f"{100 * d['ece_as_output']['mean']:.2f}" if "ece_as_output" in d else "-"
            L.append(f"| {k} | {100 * d['roc_auc']['mean']:.2f} | {100 * d['recall_at_0.1pct_fpr']['mean']:.2f} ± "
                     f"{100 * d['recall_at_0.1pct_fpr']['sd']:.2f} | {100 * d['recall_at_1pct_fpr']['mean']:.2f} ± "
                     f"{100 * d['recall_at_1pct_fpr']['sd']:.2f} | {eo} | {100 * d['ece_after_isotonic']['mean']:.2f} |")
    f = rd / "pac_tiers.json"
    if f.exists():
        B = json.load(open(f))["part_b_global_empirical"]["carta"]
        L += ["", "## Marginal and training-conditional thresholds, CARTA, one global cell (Table 12)", "",
              "| Tier | Budget (%) | Marginal: test FPR % (FP) | Marginal: recall (%) | Marginal: re-splits above budget (%) | "
              "PAC: test FPR % (FP) | PAC: recall (%) | PAC: re-splits above budget (%) |", "|---|---|---|---|---|---|---|---|"]
        for t in ("low", "medium", "high", "critical"):
            m, q = B[t]["marginal"], B[t]["pac"]
            L.append(f"| {t} | {100 * B[t]['budget']:.2f} | {100 * m['mean_test_fpr']:.3f} ({m['mean_test_fp']:.1f}) | "
                     f"{100 * m['mean_test_recall']:.2f} | {100 * m['resplit_share_above_budget']:.1f} | "
                     f"{100 * q['mean_test_fpr']:.3f} ({q['mean_test_fp']:.1f}) | {100 * q['mean_test_recall']:.2f} | "
                     f"{100 * q['resplit_share_above_budget']:.1f} |")
    f = rd / "recal_contamination.json"
    if f.exists():
        G = json.load(open(f))["groups"]["weblogs2019"]
        L += ["", "## Recalibration on unlabelled traffic, labelled web-server logs (Table 18, last two rows)", "",
              "| Detector | Budget (%) | Alert rate (%) | Benign FPR (%) | Recall (%) | Recall, benign-only calibration (%) |",
              "|---|---|---|---|---|---|"]
        for det in ("carta", "prior"):
            for e in ("0.05", "0.01", "0.002"):
                u, o = G[det][e]["unlabelled_calibration"], G[det][e]["benign_only_calibration"]
                L.append(f"| {det} | {100 * float(e):.1f} | {100 * u['alert_rate']:.3f} | {100 * u['benign_fpr']:.3f} | "
                         f"{100 * u['recall']:.2f} | {100 * o['recall']:.2f} |")
    return L


if __name__ == "__main__":
    main()
