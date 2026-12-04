#!/usr/bin/env python3
"""Expected cost when the deployment prevalence differs from the design prevalence.

  python cost_prevalence.py --results results

Table 12 evaluates the expected cost (Equation 10) with class-conditional rates measured on the test split
and a stated prevalence (1% or 5%) instead of the test split's own attack share (33.5%): it assumes label
shift, i.e. the score distribution of each class is the same at deployment, and only the class proportions
differ, and it assumes the prevalence is known when the threshold is chosen on validation. This script keeps
the first assumption and relaxes the second: the alert threshold is chosen for a design prevalence of 1% and
the cost is evaluated at other true prevalences, with the threshold kept or re-optimised for the true value.
Writes cost_prevalence.json to --out (default: the results folder).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.proposed import cost_optimal_threshold, expected_cost  # noqa: E402

TRUE_PREV = (0.001, 0.003, 0.01, 0.03, 0.10)
C_FN = (10.0, 100.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--design-prevalence", type=float, default=0.01)
    a = ap.parse_args(argv)
    rd = Path(a.results)
    od = Path(a.out) if a.out else rd
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(rd / "preds_seed*.npz"))):
        seed = int(Path(f).stem.split("seed")[1])
        P = np.load(f, allow_pickle=True)
        yv, yt = P["y_va"].astype(int), P["y_te"].astype(int)
        for det, kva in (("carta", "carta_va"), ("prior", "prior_va")):
            pv, pt = P[kva].astype(float), P[det].astype(float)
            for cfn in C_FN:
                tau_d = cost_optimal_threshold(pv, yv, 1.0, cfn, a.design_prevalence)
                for pi in TRUE_PREV:
                    tau_t = cost_optimal_threshold(pv, yv, 1.0, cfn, pi)
                    kept = expected_cost(pt, yt, tau_d, 1.0, cfn, pi)
                    reopt = expected_cost(pt, yt, tau_t, 1.0, cfn, pi)
                    rows.append({"seed": seed, "detector": det, "c_fn": cfn, "true_prevalence": pi,
                                 "cost_kept_threshold": kept["cost_per_10k"], "cost_reoptimised": reopt["cost_per_10k"],
                                 "alert_rate_kept": kept["alert_rate"], "alert_rate_reoptimised": reopt["alert_rate"]})
    summ = []
    for cfn in C_FN:
        for pi in TRUE_PREV:
            sel = lambda d: [r for r in rows if r["detector"] == d and r["c_fn"] == cfn and r["true_prevalence"] == pi]  # noqa: E731
            c, p = sel("carta"), sel("prior")
            m = lambda rs, k: float(np.mean([r[k] for r in rs]))  # noqa: E731
            ratio_kept = [pr["cost_kept_threshold"] / cr["cost_kept_threshold"] for cr, pr in zip(c, p)]
            ratio_reopt = [pr["cost_reoptimised"] / cr["cost_reoptimised"] for cr, pr in zip(c, p)]
            summ.append({"c_fn": cfn, "true_prevalence": pi,
                         "carta_cost_kept": m(c, "cost_kept_threshold"), "carta_cost_reoptimised": m(c, "cost_reoptimised"),
                         "prior_cost_kept": m(p, "cost_kept_threshold"), "prior_cost_reoptimised": m(p, "cost_reoptimised"),
                         "ratio_prior_over_carta_kept": [float(min(ratio_kept)), float(max(ratio_kept))],
                         "ratio_prior_over_carta_reoptimised": [float(min(ratio_reopt)), float(max(ratio_reopt))],
                         "carta_regret_pct": 100 * (m(c, "cost_kept_threshold") / m(c, "cost_reoptimised") - 1),
                         "prior_regret_pct": 100 * (m(p, "cost_kept_threshold") / m(p, "cost_reoptimised") - 1)})
    out = {"design_prevalence": a.design_prevalence, "c_fp": 1.0, "summary": summ, "per_seed": rows}
    (od / "cost_prevalence.json").write_text(json.dumps(out, indent=1))
    for s in summ:
        print(f"c_FN {s['c_fn']:5.0f} true pi {100 * s['true_prevalence']:5.1f}%: CARTA kept {s['carta_cost_kept']:8.1f} reopt {s['carta_cost_reoptimised']:8.1f} "
              f"(regret {s['carta_regret_pct']:5.1f}%) | prior kept {s['prior_cost_kept']:8.1f} reopt {s['prior_cost_reoptimised']:8.1f} "
              f"(regret {s['prior_regret_pct']:5.1f}%) | ratio kept {s['ratio_prior_over_carta_kept'][0]:.1f}-{s['ratio_prior_over_carta_kept'][1]:.1f} "
              f"reopt {s['ratio_prior_over_carta_reoptimised'][0]:.1f}-{s['ratio_prior_over_carta_reoptimised'][1]:.1f}")
    return out


if __name__ == "__main__":
    main()
