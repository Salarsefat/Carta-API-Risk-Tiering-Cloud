#!/usr/bin/env python3
"""Recalibration on unlabelled traffic that contains attacks.

  python recal_contamination.py --results results --reps 200

Section 4.7 recalibrates the tiers on half of an unlabelled site log and measures the share of alerted requests
on the other half. Because the log contains attacks, that share is an alert rate, not a benign FPR. This script
repeats the procedure on labelled traffic, where both can be measured: for every seed and source, the test
requests of that source (attacks included, labels hidden) are split at random into a calibration and an
evaluation half; thresholds for budgets of 5%, 1% and 0.2% are conformal quantiles of *all* calibration scores
(as on the unlabelled site) or, for comparison, of the benign calibration scores only (labels used). On the
evaluation half it records the alert rate a, the benign FPR, the recall, the attack share pi and the bound
a / (1 - pi). The identity a = (1 - pi) FPR + pi TPR gives FPR = (a - pi TPR) / (1 - pi) <= a / (1 - pi) for every
split, and FPR <= a whenever TPR >= a.

For the unlabelled Access Log it also checks which recalibrated alerts lie inside the 100 top-ranked requests
that were inspected by hand (results/site_shift_top100_annotation_seed0.csv): with n requests split into halves,
a conformal threshold at rank k of the calibration half leaves at most (half - k) calibration requests above it,
so every evaluation-half alert ranks within the top (half - k) + alerts of all n requests.
Writes recal_contamination.json to --out (default: the results folder).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.proposed import conformal_threshold  # noqa: E402

BUDGETS = (0.05, 0.01, 0.002)


def one_source(y, s, reps, rng):
    n = len(y)
    half = n // 2
    rec = {e: {m: [] for m in ("alert", "fpr", "recall", "pi", "bound", "fpr_le_alert")} for e in BUDGETS}
    ora = {e: {m: [] for m in ("alert", "fpr", "recall")} for e in BUDGETS}
    for _ in range(reps):
        idx = rng.permutation(n)
        c, v = idx[:half], idx[half:]
        yc, sc, yv, sv = y[c], s[c], y[v], s[v]
        pi = float(yv.mean())
        for e in BUDGETS:
            for store, cal in ((rec, sc), (ora, sc[yc == 0])):
                tau = conformal_threshold(cal, e)
                hit = sv > tau
                a = float(hit.mean())
                fpr = float(hit[yv == 0].mean())
                r = float(hit[yv == 1].mean()) if (yv == 1).any() else float("nan")
                store[e]["alert"].append(a)
                store[e]["fpr"].append(fpr)
                store[e]["recall"].append(r)
                if store is rec:
                    store[e]["pi"].append(pi)
                    store[e]["bound"].append(a / (1 - pi))
                    store[e]["fpr_le_alert"].append(fpr <= a + 1e-12)
    return rec, ora


def access_log_check(rd: Path) -> dict | None:
    js, ann = rd / "site_shift_seed0.json", rd / "site_shift_top100_annotation_seed0.csv"
    if not (js.exists() and ann.exists()):
        return None
    S = json.load(open(js))
    rows = list(csv.DictReader(open(ann)))
    n = int(S["n_requests"])
    half = n // 2
    out = {"n_requests": n, "half": half,
           "signature_attacks": S["signature_attacks"]["n"], "signature_share": S["signature_attacks"]["fraction"]}
    for det in ("carta", "prior"):
        lab = [r["label"] for r in sorted((r for r in rows if r["detector"] == det), key=lambda r: int(r["rank"]))]
        top_attack = 0
        for x in lab:  # length of the leading run of confirmed attacks
            if x != "attack":
                break
            top_attack += 1
        res = {}
        for e in BUDGETS:
            k = int(math.ceil((half + 1) * (1 - e)))
            alerts = round(S["recalibrated"][str(e)][f"{det}_alert_rate_eval_half"] * (n - half))
            worst_rank = (half - k) + alerts  # every evaluation alert ranks at or above this among all n
            sig_eval = S["signature_attacks"]["fraction"] * (n - half)
            res[str(e)] = {"k": k, "calibration_above_threshold_max": half - k, "eval_alerts": alerts,
                           "worst_overall_rank_of_an_alert": worst_rank,
                           "all_alerts_inside_inspected_top": bool(worst_rank <= top_attack),
                           "verified_benign_fpr_zero": bool(worst_rank <= top_attack),
                           "max_recall_on_signature_attacks_eval_half": min(1.0, alerts / sig_eval) if sig_eval else None}
        out[det] = {"leading_confirmed_attacks_in_top100": top_attack, "budgets": res}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args(argv)
    rd = Path(a.results)
    od = Path(a.out) if a.out else rd
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    acc: dict = {}
    for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
        P = np.load(f, allow_pickle=True)
        y, src = P["y_te"].astype(int), P["source"].astype(str)
        groups = {s: src == s for s in sorted(set(src)) if (y[src == s] == 0).any()}
        groups["all sources"] = np.ones(len(y), bool)
        for g, m in groups.items():
            for det in ("carta", "prior"):
                rec, ora = one_source(y[m], P[det].astype(float)[m], a.reps, rng)
                d = acc.setdefault(g, {}).setdefault(det, {"n": [], "pi": [], "rec": [], "ora": []})
                d["n"].append(int(m.sum()))
                d["pi"].append(float(y[m].mean()))
                d["rec"].append(rec)
                d["ora"].append(ora)
    out = {"reps_per_seed": a.reps, "budgets": BUDGETS, "groups": {}}
    for g, dets in acc.items():
        out["groups"][g] = {}
        for det, d in dets.items():
            res = {"n_test_requests_mean": float(np.mean(d["n"])), "attack_share_mean": float(np.mean(d["pi"]))}
            for e in BUDGETS:
                R = {m: np.concatenate([np.asarray(r[e][m], float) for r in d["rec"]]) for m in d["rec"][0][e]}
                O = {m: np.concatenate([np.asarray(r[e][m], float) for r in d["ora"]]) for m in d["ora"][0][e]}
                res[str(e)] = {
                    "unlabelled_calibration": {"alert_rate": float(R["alert"].mean()), "benign_fpr": float(R["fpr"].mean()),
                                               "recall": float(np.nanmean(R["recall"])),
                                               "bound_alert_over_1_minus_pi": float(R["bound"].mean()),
                                               "share_splits_fpr_above_budget": float((R["fpr"] > e).mean()),
                                               "share_splits_fpr_le_alert_rate": float(R["fpr_le_alert"].mean())},
                    "benign_only_calibration": {"alert_rate": float(O["alert"].mean()), "benign_fpr": float(O["fpr"].mean()),
                                                "recall": float(np.nanmean(O["recall"])),
                                                "share_splits_fpr_above_budget": float((O["fpr"] > e).mean())}}
            out["groups"][g][det] = res
    out["access_log_top100_check"] = access_log_check(rd)
    (od / "recal_contamination.json").write_text(json.dumps(out, indent=1))
    for g, dets in out["groups"].items():
        for det, res in dets.items():
            print(f"== {g} / {det}: n {res['n_test_requests_mean']:.0f}, attack share {100 * res['attack_share_mean']:.2f}%")
            for e in BUDGETS:
                u, o = res[str(e)]["unlabelled_calibration"], res[str(e)]["benign_only_calibration"]
                print(f"  budget {100 * e:.1f}%: unlabelled cal -> alert {100 * u['alert_rate']:.3f}%, benign FPR {100 * u['benign_fpr']:.3f}%, "
                      f"recall {100 * u['recall']:.2f}%, bound {100 * u['bound_alert_over_1_minus_pi']:.3f}%, "
                      f"splits FPR>budget {100 * u['share_splits_fpr_above_budget']:.1f}%, FPR<=alert {100 * u['share_splits_fpr_le_alert_rate']:.1f}% | "
                      f"benign-only cal -> FPR {100 * o['benign_fpr']:.3f}%, recall {100 * o['recall']:.2f}%, "
                      f"splits FPR>budget {100 * o['share_splits_fpr_above_budget']:.1f}%")
    print(json.dumps(out["access_log_top100_check"], indent=1))
    return out


if __name__ == "__main__":
    main()
