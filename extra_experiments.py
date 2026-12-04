#!/usr/bin/env python3
"""Additional experiments that need the datasets. Each subcommand rebuilds the de-duplicated
benchmark exactly as run_experiments.py does (same sources, seed and split), so the rows of the test split are
in the order of the saved results/preds_seed*.npz files; every subcommand checks that alignment first.

  D=path/to/data
  COMMON="--csic-csv $D/csic_database.csv --httpparams $D/payload_full.csv \
          --webpayloads $D/WEB_APPLICATION_PAYLOADS.jsonl --weblogs $D/zanbil_sample.csv"

  # bootstrap over request templates built from the request text (no refitting; minutes)
  python extra_experiments.py template-bootstrap $COMMON --results results --seeds 0 1 2 3 4 --boot 1000

  # blinded annotation. 1) draw the sheet; 2) two annotators label sheet.csv independently, without
  # scores; 3) score their labels (Cohen's kappa) and recompute the metrics with the adjudicated labels
  python extra_experiments.py blinded-sample $COMMON --results results --seed 0 --top 50 --random 300 --attacks 50 --out annotation
  python extra_experiments.py blinded-score --results results --seed 0 --key annotation/key_seed0.csv \
         --a1 annotation/annotator1.csv --a2 annotation/annotator2.csv [--adjudicated annotation/adjudicated.csv]

  # target-application data needed for retraining (one CARTA fit per size and mode; hours)
  python extra_experiments.py learning-curve $COMMON --seed 0 --source csic2010 --target weblogs2019 \
         --sizes 0 250 1000 4000 all --modes labelled benign --out results

  # tuned supervised baselines and early feature fusion under CARTA's calibration and metrics (hours)
  python extra_experiments.py tuned-baselines $COMMON --seed 0 --out results

Outputs: results/template_bootstrap.json, annotation/{sheet,key}_seed<k>.csv and results/blinded_annotation_seed<k>.json,
results/learning_curve_seed<k>.json, results/tuned_baselines_seed<k>.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.benchmark import build  # noqa: E402
from carta.features import structure_tokens  # noqa: E402
from carta.metrics import ece, recall_at_fpr  # noqa: E402
from carta.proposed import CARTA, DEFAULT_BUDGETS, conformal_threshold, static_block  # noqa: E402
from run_experiments import load_sources  # noqa: E402

FPRS = (0.001, 0.01)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bench_splits(sources, files, seed, args):
    with tempfile.TemporaryDirectory() as tmp:  # the manifests of the paper are not overwritten
        bench = build(sources, seed=seed, out_dir=tmp, input_files=files,
                      background_min_dup=None if args.strict_split else args.background_min_dup,
                      twin_merge=args.twin_merge)
    return tuple(bench[bench.split == s].reset_index(drop=True) for s in ("train", "val", "test"))


def load_aligned(args, seed):
    sources, files = load_sources(args)
    tr, va, te = bench_splits(sources, files, seed, args)
    P = np.load(Path(args.results) / f"preds_seed{seed}.npz", allow_pickle=True)
    ok = (len(te) == len(P["y_te"]) and np.array_equal(te["label"].to_numpy(), P["y_te"])
          and np.array_equal(te["source"].astype(str).to_numpy(), P["source"].astype(str)))
    if not ok:
        raise SystemExit(f"seed {seed}: the rebuilt test split does not match results/preds_seed{seed}.npz "
                         "(different data files or options?)")
    return tr, va, te, P


# ------------------------------------------------------------------ template clusters
_NUM = re.compile(r"\d+")


def endpoint_template(method, path, query, body) -> str:
    """Endpoint-level template: method, path with digit runs collapsed, sorted parameter names."""
    names = sorted({k for part in (query or "", body or "") for k, _ in parse_qsl(part, keep_blank_values=True)})
    return f"{method} {_NUM.sub('#', path or '')} ?{'&'.join(names)}"


def cluster_boot(y, scores, groups, B, rng):
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    K = len(uniq)
    out = []
    for _ in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, K, K)])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        out.append([recall_at_fpr(yy, s[idx], f)[0] for f in FPRS for s in scores])
    return np.array(out)


def cmd_template_bootstrap(args):
    rng = np.random.default_rng(0)
    res, reps = {}, {}
    for seed in args.seeds:
        _, _, te, P = load_aligned(args, seed)
        y = P["y_te"].astype(int)
        S = [P["carta"].astype(float), P["prior"].astype(float), P["prior_nlp"].astype(float)]
        groups = {"endpoint_template": np.array([endpoint_template(m, p, q, b) for m, p, q, b in
                                                 zip(te["method"], te["path"], te["query"], te["body"])]),
                  "structure_tokens": np.array([structure_tokens(t) for t in te["text"]])}
        r = {"point": {f"{n}@{f}": recall_at_fpr(y, s, f)[0] for f in FPRS for n, s in zip(("carta", "prior", "prior_nlp"), S)}}
        for gname, g in groups.items():
            R = cluster_boot(y, S, g, args.boot, rng)
            reps.setdefault(gname, []).append(R)
            q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
            d = {"n_clusters": int(len(np.unique(g)))}
            for j, f in enumerate(FPRS):
                d[f"carta@{f}_ci"] = q(R[:, 3 * j])
                d[f"diff_prior@{f}_ci"] = q(R[:, 3 * j] - R[:, 3 * j + 1])
                d[f"diff_prior_nlp@{f}_ci"] = q(R[:, 3 * j] - R[:, 3 * j + 2])
            r[gname] = d
            log(f"seed {seed} {gname}: {d}")
        res[str(seed)] = r
    mean = {}
    for gname, Rs in reps.items():
        m = min(len(R) for R in Rs)
        M = np.mean([R[:m] for R in Rs], axis=0)
        mean[gname] = {f"diff_{o}@{f}_ci": [float(np.percentile(M[:, 3 * j] - M[:, 3 * j + k], 2.5)),
                                            float(np.percentile(M[:, 3 * j] - M[:, 3 * j + k], 97.5))]
                       for j, f in enumerate(FPRS) for k, o in ((1, "prior"), (2, "prior_nlp"))}
    out = {"boot": args.boot, "per_seed": res, "five_seed_mean": mean}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "template_bootstrap.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(mean, indent=1))


# ------------------------------------------------------------------ blinded annotation
def cmd_blinded_sample(args):
    _, _, te, P = load_aligned(args, args.seed)
    rng = np.random.default_rng(args.seed + 7)
    y = P["y_te"].astype(int)
    ben = np.where(y == 0)[0]
    strata = {}
    for det in ("carta", "prior", "prior_nlp"):
        s = P[det].astype(float)
        for i in ben[np.argsort(-s[ben], kind="mergesort")[:args.top]]:
            strata.setdefault(int(i), set()).add(f"top{args.top}_{det}")
    rest = np.setdiff1d(ben, np.array(sorted(strata), dtype=int))
    for i in rng.choice(rest, size=min(args.random, len(rest)), replace=False):
        strata.setdefault(int(i), set()).add("random_benign")
    att = np.where(y == 1)[0]
    for i in rng.choice(att, size=min(args.attacks, len(att)), replace=False):
        strata.setdefault(int(i), set()).add("random_attack_control")
    idx = np.array(sorted(strata))
    rng.shuffle(idx)
    sheet = pd.DataFrame({"item": [f"R{k:04d}" for k in range(len(idx))],
                          "method": te["method"].iloc[idx].to_numpy(), "path": te["path"].iloc[idx].to_numpy(),
                          "query": te["query"].iloc[idx].to_numpy(), "body": te["body"].iloc[idx].to_numpy(),
                          "label_attack_or_benign": "", "attack_family_if_attack": "", "comment": ""})
    key = pd.DataFrame({"item": sheet["item"], "test_index": idx, "original_label": y[idx],
                        "strata": [";".join(sorted(strata[i])) for i in idx],
                        "carta": P["carta"][idx], "prior": P["prior"][idx], "prior_nlp": P["prior_nlp"][idx]})
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(od / f"sheet_seed{args.seed}.csv", index=False)
    key.to_csv(od / f"key_seed{args.seed}.csv", index=False)
    log(f"{len(idx)} items: sheet_seed{args.seed}.csv for the annotators (no scores, labels or detector names), "
        f"key_seed{args.seed}.csv for the person who adjudicates; n benign-labelled test requests = {len(ben)}")


def _labels(path):
    d = pd.read_csv(path)
    v = d["label_attack_or_benign"].astype(str).str.strip().str.lower()
    return dict(zip(d["item"], v.map(lambda s: 1 if s.startswith("a") else (0 if s.startswith("b") else -1))))


def cmd_blinded_score(args):
    P = np.load(Path(args.results) / f"preds_seed{args.seed}.npz", allow_pickle=True)
    key = pd.read_csv(args.key)
    a1, a2 = _labels(args.a1), _labels(args.a2)
    k = key[key["item"].map(lambda i: a1.get(i, -1) >= 0 and a2.get(i, -1) >= 0)].copy()
    l1, l2 = k["item"].map(a1).to_numpy(), k["item"].map(a2).to_numpy()
    po = float((l1 == l2).mean())
    pe = float(l1.mean() * l2.mean() + (1 - l1.mean()) * (1 - l2.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    if args.adjudicated:
        adj = _labels(args.adjudicated)
        k["final"] = [adj.get(i, a) if a != b else a for i, a, b in zip(k["item"], l1, l2)]
    else:
        k["final"] = np.where(l1 == l2, l1, -1)  # disagreements stay unresolved
    y = P["y_te"].astype(int).copy()
    y_adj = y.copy()
    for i, f in zip(k["test_index"], k["final"]):
        if f >= 0:
            y_adj[int(i)] = f
    by_stratum = {}
    for st in sorted({s for v in k["strata"] for s in v.split(";")}):
        m = k["strata"].str.contains(st) & (k["final"] >= 0)
        n, x = int(m.sum()), int((k.loc[m, "final"] == 1).sum())
        lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
        hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
        by_stratum[st] = {"n": n, "judged_attack": x, "share": x / n if n else None, "ci95": [lo, hi]}
    n_ben = int((y == 0).sum())
    rb = by_stratum.get("random_benign")
    est = None if not rb or not rb["n"] else {"share_of_benign_labelled_that_are_attacks": rb["share"], "ci95": rb["ci95"],
                                              "implied_count_in_test_benign": [rb["ci95"][0] * n_ben, rb["ci95"][1] * n_ben]}
    metrics = {}
    for name, yy in (("original_labels", y), ("adjudicated_labels", y_adj)):
        metrics[name] = {f"{d}@{f}": recall_at_fpr(yy, P[d].astype(float), f)[0] for d in ("carta", "prior", "prior_nlp") for f in FPRS}
    out = {"n_items_scored": int(len(k)), "observed_agreement": po, "cohen_kappa": kappa,
           "unresolved_disagreements": int((k["final"] < 0).sum()), "by_stratum": by_stratum,
           "label_error_rate_estimate_from_random_benign": est, "metrics": metrics,
           "note": "Labels change only for annotated items; the random stratum estimates the residual error rate."}
    Path(args.results).mkdir(parents=True, exist_ok=True)
    (Path(args.results) / f"blinded_annotation_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))


# ------------------------------------------------------------------ learning curve on a target application
def _fit_eval(train, val, test, seed, with_prior=False):
    carta = CARTA(seed=seed).fit(train, val)
    S = static_block(test)
    p = carta.proba_from_base(carta.base_predict(test, S), S["ctx"])
    y = test["label"].to_numpy()
    r = {"carta": {"roc_auc": float(roc_auc_score(y, p)), **{f"recall@{f}": recall_at_fpr(y, p, f)[0] for f in FPRS}}}
    tau = conformal_threshold(carta.val_scores_[carta.val_labels_ == 0], 0.01)
    r["carta"]["test_fpr_at_val_1pct_threshold"] = float((p[y == 0] > tau).mean())
    r["carta"]["recall_at_val_1pct_threshold"] = float((p[y == 1] > tau).mean())
    if with_prior:
        from carta.baseline import PriorPipeline
        pt = PriorPipeline(seed=seed).fit(train).predict(test)["final"]
        r["prior"] = {"roc_auc": float(roc_auc_score(y, pt)), **{f"recall@{f}": recall_at_fpr(y, pt, f)[0] for f in FPRS}}
    return r


def cmd_learning_curve(args):
    sources, files = load_sources(args)
    tr, va, te = bench_splits(sources, files, args.seed, args)
    src_tr = tr[tr.source == args.source]
    tgt_tr, tgt_va, tgt_te = (d[d.source == args.target].reset_index(drop=True) for d in (tr, va, te))
    log(f"source {args.source}: {len(src_tr)} training rows; target {args.target}: train {len(tgt_tr)} "
        f"({int(tgt_tr.label.sum())} attacks), val {len(tgt_va)}, test {len(tgt_te)} ({int(tgt_te.label.sum())} attacks)")
    rng = np.random.default_rng(args.seed)
    out = {"seed": args.seed, "source": args.source, "target": args.target, "runs": []}
    zero_done = False
    for mode in args.modes:
        pool = tgt_tr if mode == "labelled" else tgt_tr[tgt_tr.label == 0]
        for size in args.sizes:
            n = len(pool) if size == "all" else min(int(size), len(pool))
            if n == 0 and zero_done:  # the source-only fit is the same in both modes
                continue
            zero_done = zero_done or n == 0
            add = pool.iloc[rng.permutation(len(pool))[:n]] if n else pool.iloc[:0]
            train = pd.concat([src_tr, add], ignore_index=True)
            log(f"mode {mode}, {n} target rows ({int(add.label.sum()) if n else 0} attacks): fitting")
            r = _fit_eval(train, tgt_va, tgt_te, args.seed, with_prior=args.with_prior)
            out["runs"].append({"mode": mode, "target_rows": n, "target_attacks": int(add.label.sum()) if n else 0, **r})
            log(json.dumps(out["runs"][-1]))
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / f"learning_curve_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    # target-only reference: the target's own training split alone
    out["target_only"] = _fit_eval(tgt_tr, tgt_va, tgt_te, args.seed, with_prior=args.with_prior)
    (Path(args.out) / f"learning_curve_seed{args.seed}.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ tuned baselines and early fusion
def _metrics(yv, sv, yt, st):
    cal = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(sv, yv)
    return {"roc_auc": float(roc_auc_score(yt, st)), **{f"recall@{f}": recall_at_fpr(yt, st, f)[0] for f in FPRS},
            "ece_after_validation_isotonic": float(ece(yt, cal.predict(st)))}


def _select(cands, yv):
    """Pick by validation recall at 1% FPR, ties by validation ROC-AUC."""
    best = max(cands, key=lambda c: (recall_at_fpr(yv, c["sv"], 0.01)[0], roc_auc_score(yv, c["sv"])))
    return best


def cmd_tuned_baselines(args):
    sources, files = load_sources(args)
    tr, va, te = bench_splits(sources, files, args.seed, args)
    ytr, yv, yt = (d["label"].to_numpy() for d in (tr, va, te))
    log(f"train {len(tr)}, val {len(va)}, test {len(te)}")
    res = {}
    carta = CARTA(seed=args.seed).fit(tr, va)
    St = static_block(te)
    res["CARTA (paper settings)"] = _metrics(yv, carta.val_scores_, yt,
                                             carta.proba_from_base(carta.base_predict(te, St), St["ctx"]))
    aux = carta.models["tab"]["aux"]
    Xtab = {k: carta._tab(d, static_block(d), aux) for k, d in (("tr", tr), ("va", va), ("te", te))}
    texts = {k: d["text"].tolist() for k, d in (("tr", tr), ("va", va), ("te", te))}
    vchar = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, max_features=400_000, sublinear_tf=True,
                            lowercase=False, dtype=np.float32)
    Xc = {"tr": vchar.fit_transform(texts["tr"])}
    Xc.update({k: vchar.transform(texts[k]) for k in ("va", "te")})
    vstr = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), min_df=2, max_features=300_000,
                           sublinear_tf=True, lowercase=False, dtype=np.float32)
    st_tok = {k: [structure_tokens(t) for t in texts[k]] for k in texts}
    Xs = {"tr": vstr.fit_transform(st_tok["tr"])}
    Xs.update({k: vstr.transform(st_tok[k]) for k in ("va", "te")})

    def run(name, make, X, grid, score):
        cands = []
        for g in grid:
            m = make(g).fit(X["tr"], ytr)
            cands.append({"g": g, "m": m, "sv": score(m, X["va"])})
            log(f"{name} {g}: val recall@1% {recall_at_fpr(yv, cands[-1]['sv'], 0.01)[0]:.4f}")
        b = _select(cands, yv)
        res[name] = {"selected": str(b["g"]), **_metrics(yv, b["sv"], yt, score(b["m"], X["te"]))}
        log(f"{name}: {res[name]}")

    proba = lambda m, X: m.predict_proba(X)[:, 1]  # noqa: E731
    dec = lambda m, X: m.decision_function(X)  # noqa: E731
    run("LR, character 1-5-grams (C tuned)", lambda C: LogisticRegression(C=C, max_iter=3000, class_weight="balanced"),
        Xc, (0.25, 1.0, 4.0, 16.0), proba)
    run("LR, structure-token 1-3-grams (C tuned)", lambda C: LogisticRegression(C=C, max_iter=3000, class_weight="balanced"),
        Xs, (0.25, 1.0, 4.0, 16.0), proba)
    run("linear SVM, character 1-5-grams (C tuned)", lambda C: LinearSVC(C=C, class_weight="balanced"),
        Xc, (0.1, 1.0, 10.0), dec)
    run("boosted trees, tabular view (tuned)", lambda g: HistGradientBoostingClassifier(
        learning_rate=g[0], max_leaf_nodes=g[1], max_iter=500, early_stopping=True, class_weight="balanced",
        random_state=args.seed), Xtab, [(lr, lv) for lr in (0.05, 0.1) for lv in (15, 31, 63)], proba)
    run("random forest, tabular view (tuned)", lambda mf: RandomForestClassifier(
        n_estimators=500, max_features=mf, class_weight="balanced", n_jobs=-1, random_state=args.seed),
        Xtab, ("sqrt", 0.3), proba)
    sc = StandardScaler().fit(Xtab["tr"])
    Xf = {k: sparse.hstack([Xc[k], Xs[k], sparse.csr_matrix(sc.transform(Xtab[k]).astype(np.float32))]).tocsr()
          for k in ("tr", "va", "te")}
    run("early fusion: one LR on character + structure-token + tabular features (C tuned)",
        lambda C: LogisticRegression(C=C, max_iter=5000, class_weight="balanced"), Xf, (0.25, 1.0, 4.0), proba)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"tuned_baselines_seed{args.seed}.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        log(f"{k:80s} AUC {100 * v['roc_auc']:.2f} R@0.1% {100 * v['recall@0.001']:.2f} R@1% {100 * v['recall@0.01']:.2f} "
            f"ECE {100 * v['ece_after_validation_isotonic']:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p):
        p.add_argument("--csic-dir")
        p.add_argument("--csic-csv")
        p.add_argument("--httpparams")
        p.add_argument("--webpayloads")
        p.add_argument("--accesslog")
        p.add_argument("--accesslog-rows", type=int, default=200_000)
        p.add_argument("--weblogs")
        p.add_argument("--max-rows", type=int, default=None)
        p.add_argument("--strict-split", action="store_true")
        p.add_argument("--background-min-dup", type=int, default=20)
        p.add_argument("--twin-merge", action="store_true")
        p.add_argument("--results", default="results")

    p = sub.add_parser("template-bootstrap")
    data_args(p)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--out", default="results")
    p = sub.add_parser("blinded-sample")
    data_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--random", type=int, default=300)
    p.add_argument("--attacks", type=int, default=50)
    p.add_argument("--out", default="annotation")
    p = sub.add_parser("blinded-score")
    p.add_argument("--results", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--key", required=True)
    p.add_argument("--a1", required=True)
    p.add_argument("--a2", required=True)
    p.add_argument("--adjudicated")
    p = sub.add_parser("learning-curve")
    data_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", default="csic2010")
    p.add_argument("--target", default="weblogs2019")
    p.add_argument("--sizes", nargs="+", default=["0", "250", "1000", "4000", "all"])
    p.add_argument("--modes", nargs="+", default=["labelled", "benign"], choices=["labelled", "benign"])
    p.add_argument("--with-prior", action="store_true")
    p.add_argument("--out", default="results")
    p = sub.add_parser("tuned-baselines")
    data_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    {"template-bootstrap": cmd_template_bootstrap, "blinded-sample": cmd_blinded_sample,
     "blinded-score": cmd_blinded_score, "learning-curve": cmd_learning_curve,
     "tuned-baselines": cmd_tuned_baselines}[a.cmd](a)


if __name__ == "__main__":
    main()
