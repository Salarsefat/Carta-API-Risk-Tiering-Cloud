#!/usr/bin/env python3
"""Latency and throughput of CARTA under concurrent load.

  python concurrency_bench.py --results results --seed 0 --workers 1 2 --loads 0.25 0.5 0.75 0.9 --duration 30

Open-loop load test with Poisson arrivals, so that slow responses do not slow down the arrivals (no
coordinated omission). A generator issues single API requests (raw fields of the test split) at a fixed mean
rate; W worker processes, each with one CPU thread (OMP_NUM_THREADS=1) and its own copy of the saved seed
models, take requests from one shared queue and score each request end to end (text views, request
statistics, rules, profiles, all base models and the meta-learner), one request at a time, as a gateway that
holds each request until it is scored. The latency of a request runs from its scheduled arrival to the end of
its scoring, so it includes the time spent waiting in the queue. Offered loads are fractions of the capacity
of W workers, W / (mean single-request service time), measured first with one request in flight at a time.

The saturation runs queue every request at once and report the completion rate, with one request per scoring
call (--batches 1) and with micro-batches of up to B queued requests per call (e.g. --batches 1 8 32).

Loads models_seed{seed}.joblib and bench/bench_seed{seed}.pkl written by run_experiments.py --save-models.
Writes concurrency_seed{seed}.json. Run it with nothing else on the machine.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

RAW = ["source", "method", "path", "query", "body", "headers", "label", "attack_type"]


def _worker(wid, model_path, sample_path, q_in, q_out, batch, ready):
    import joblib
    carta = joblib.load(model_path)["carta"]
    sample = pd.read_pickle(sample_path)
    for i in range(min(30, len(sample))):  # warm-up
        carta.predict_proba(sample.iloc[[i]], raw=True)
    ready.set()
    stop = False
    while not stop:
        item = q_in.get()
        if item is None:
            break
        items = [item]
        while len(items) < batch:  # micro-batching: take what is already queued, never wait for more
            try:
                nxt = q_in.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                stop = True
                break
            items.append(nxt)
        t_start = time.perf_counter()
        carta.predict_proba(sample.iloc[[it[1] for it in items]], raw=True)
        t_end = time.perf_counter()
        q_out.put([(rid, t_arr, t_start, t_end, wid, len(items)) for rid, _, t_arr in items])


class Pool:
    def __init__(self, n, model_path, sample_path, batch):
        ctx = mp.get_context("spawn")
        self.q_in, self.q_out = ctx.Queue(), ctx.Queue()
        self.ready = [ctx.Event() for _ in range(n)]
        self.procs = [ctx.Process(target=_worker, args=(w, model_path, sample_path, self.q_in, self.q_out, batch,
                                                        self.ready[w]), daemon=True) for w in range(n)]
        for p in self.procs:
            p.start()
        for e in self.ready:
            e.wait()

    def close(self):
        for _ in self.procs:
            self.q_in.put(None)
        for p in self.procs:
            p.join(timeout=60)


def _collect(q_out, n, out):
    got = 0
    while got < n:
        rows = q_out.get()
        out.extend(rows)
        got += len(rows)


def _stats(rows, t0=None):
    lat = np.array([(t_end - t_arr) * 1e3 for _, t_arr, _, t_end, _, _ in rows])
    svc = np.array([(t_end - t_start) * 1e3 / b for _, _, t_start, t_end, _, b in rows])
    wait = np.array([(t_start - t_arr) * 1e3 for _, t_arr, t_start, _, _, _ in rows])
    t_first = min(r[1] for r in rows) if t0 is None else t0
    span = max(r[3] for r in rows) - t_first
    q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    return {"n": int(len(rows)), "throughput_rps": float(len(rows) / span),
            "latency_ms": {"p50": q(lat, 50), "p95": q(lat, 95), "p99": q(lat, 99), "max": float(lat.max()),
                           "mean": float(lat.mean())},
            "queue_wait_ms": {"p50": q(wait, 50), "p95": q(wait, 95), "p99": q(wait, 99)},
            "service_ms_per_request": {"p50": q(svc, 50), "mean": float(svc.mean())}}


def service_time(model_path, sample_path, n=200):
    """Mean single-request service time with one request in flight (one worker, closed loop)."""
    pool = Pool(1, model_path, sample_path, 1)
    rows = []
    for k in range(n):
        pool.q_in.put((k, k % n, time.perf_counter()))
        rows.extend(pool.q_out.get())
    pool.close()
    return _stats(rows)


def open_loop(model_path, sample_path, n_sample, workers, rate, duration, seed):
    rng = np.random.default_rng(seed)
    n_req = max(50, int(rate * duration))
    gaps = rng.exponential(1.0 / rate, n_req)
    pool = Pool(workers, model_path, sample_path, 1)
    rows: list = []
    th = threading.Thread(target=_collect, args=(pool.q_out, n_req, rows), daemon=True)
    th.start()
    t0 = time.perf_counter() + 0.2
    arr = t0 + np.cumsum(gaps)
    for k, ta in enumerate(arr):
        d = ta - time.perf_counter()
        if d > 0:
            time.sleep(d)
        pool.q_in.put((k, int(rng.integers(n_sample)), float(ta)))  # scheduled arrival time
    th.join()
    pool.close()
    return _stats(rows, t0)


def saturation(model_path, sample_path, n_sample, workers, batch, n_req):
    pool = Pool(workers, model_path, sample_path, batch)
    rows: list = []
    th = threading.Thread(target=_collect, args=(pool.q_out, n_req, rows), daemon=True)
    th.start()
    t0 = time.perf_counter()
    for k in range(n_req):
        pool.q_in.put((k, k % n_sample, t0))
    th.join()
    pool.close()
    s = _stats(rows, t0)
    return {"throughput_rps": s["throughput_rps"], "n": s["n"], "service_ms_per_request": s["service_ms_per_request"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--loads", type=float, nargs="+", default=[0.25, 0.5, 0.75, 0.9])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--duration", type=float, default=30.0, help="seconds of offered load per configuration")
    ap.add_argument("--n-sample", type=int, default=2000, help="test requests replayed by the generator")
    ap.add_argument("--n-saturation", type=int, default=6000)
    a = ap.parse_args()
    rd = Path(a.results)
    model_path = str(rd / f"models_seed{a.seed}.joblib")
    bench = pd.read_pickle(rd / "bench" / f"bench_seed{a.seed}.pkl")
    te = bench[bench.split == "test"].reset_index(drop=True)
    sample = te.sample(n=min(a.n_sample, len(te)), random_state=a.seed).reset_index(drop=True)[RAW]
    with tempfile.TemporaryDirectory() as tmp:
        sample_path = str(Path(tmp) / "sample.pkl")
        sample.to_pickle(sample_path)
        svc = service_time(model_path, sample_path)
        s_mean = svc["service_ms_per_request"]["mean"] / 1e3
        print(f"single-request service time: mean {1e3 * s_mean:.1f} ms, p50 {svc['service_ms_per_request']['p50']:.1f} ms", flush=True)
        out = {"seed": a.seed, "cpu": os.popen("lscpu | grep 'Model name' | head -1").read().strip(),
               "n_cpu": os.cpu_count(), "threads_per_worker": os.environ.get("OMP_NUM_THREADS"),
               "service_time": svc, "open_loop": [], "saturation": []}
        for w in a.workers:
            cap = w / s_mean
            for rho in a.loads:
                r = open_loop(model_path, sample_path, len(sample), w, rho * cap, a.duration, a.seed)
                r.update(workers=w, offered_load=rho, offered_rps=rho * cap)
                out["open_loop"].append(r)
                L = r["latency_ms"]
                print(f"W={w} load={rho:.2f} offered={rho * cap:6.1f} rps achieved={r['throughput_rps']:6.1f} rps | "
                      f"p50={L['p50']:.1f} p95={L['p95']:.1f} p99={L['p99']:.1f} ms", flush=True)
            for b in a.batches:
                r = saturation(model_path, sample_path, len(sample), w, b, a.n_saturation)
                r.update(workers=w, max_batch=b)
                out["saturation"].append(r)
                print(f"W={w} saturation, micro-batch<={b}: {r['throughput_rps']:.1f} rps", flush=True)
    (rd / f"concurrency_seed{a.seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
