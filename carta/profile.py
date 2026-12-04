"""Endpoint-conditional parameter profiles (schema-aware anomaly features).

For every (endpoint path, parameter name) seen in *benign training* traffic we learn a
compact profile: how often the parameter occurs, whether its value is numeric, the
distribution of value lengths, the character set, and (for low-cardinality parameters)
the value vocabulary.  At inference a request is scored by how far each of its parameters
departs from the profile of *its own endpoint*.  This is the context-conditional
counterpart of the global text model: the same string can be normal for one endpoint and
anomalous for another.  Unknown endpoints fall back to a global profile.

Options (the defaults are the settings of every reported result):
* ``len_smooth`` / ``ent_smooth`` expose the additive smoothing of the length and entropy scores
  (delta = 1 character and 0.25 bit in the paper), z = (x - mu) / (sigma + delta), for sensitivity checks.
* ``json_bodies=True`` reads JSON request bodies (RFC 8259) as parameters: every leaf value becomes one
  parameter named by its path (``user.address.zip``, list items as ``tags[]``), so the profiles apply to
  JSON APIs. For GraphQL-over-HTTP bodies that name an ``operationName``, the profile key is the path plus
  the operation name (``/graphql#getuser``), because all GraphQL operations share one URL path.
  This option was not used for any result of the paper (no benchmark request has a JSON body).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .normalize import normalize

PROFILE_FEATURES = [
    "pf_known_endpoint", "pf_n_params", "pf_unknown_param_frac", "pf_missing_required",
    "pf_type_violations", "pf_max_len_z", "pf_mean_len_z", "pf_charset_violation_frac",
    "pf_novel_value_frac", "pf_rare_param_frac", "pf_method_unseen", "pf_max_value_entropy_z",
]


def _json_body(body: str):
    """The parsed JSON value of a body that is a JSON object or array, else None."""
    b = (body or "").lstrip()
    if not b.startswith(("{", "[")):
        return None
    try:
        return json.loads(b)
    except ValueError:
        return None


def _flatten_json(obj, prefix: str = "", out: list | None = None, max_leaves: int = 500) -> list[tuple[str, str]]:
    """Leaf values of a JSON document as (path, value) pairs; list items share the name ``path[]``."""
    out = [] if out is None else out
    if len(out) >= max_leaves:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_json(v, f"{prefix}.{k}" if prefix else str(k), out, max_leaves)
    elif isinstance(obj, list):
        for v in obj:
            _flatten_json(v, f"{prefix}[]", out, max_leaves)
    else:
        out.append((prefix or "_value", "" if obj is None else str(obj)))
    return out


def _endpoint(path: str, body: str, json_bodies: bool = False) -> str:
    """Profile key of a request: the normalised path; with json_bodies, GraphQL bodies that name an
    operation are keyed by path#operationName."""
    ep = normalize(path)
    if json_bodies:
        obj = _json_body(body)
        if isinstance(obj, dict) and isinstance(obj.get("operationName"), str) and obj["operationName"]:
            ep = f"{ep}#{normalize(obj['operationName'])}"
    return ep


def _params(method: str, query: str, body: str, json_bodies: bool = False) -> list[tuple[str, str]]:
    """(name, value) pairs, fixpoint-normalised. Payload-only rows (method PARAM) carry a
    single anonymous value. With json_bodies, a JSON body contributes its flattened leaves."""
    if (method or "").upper() == "PARAM":
        return [("_value", normalize(body))]
    out = []
    obj = _json_body(body) if json_bodies else None
    for s in (query or "", "" if obj is not None else (body or "")):
        if not s:
            continue
        for kv in s.split("&"):
            if not kv:
                continue
            k, _, v = kv.partition("=")
            out.append((normalize(k)[:64], normalize(v)))
    if obj is not None:
        out.extend((normalize(k)[:64], normalize(v)) for k, v in _flatten_json(obj))
    return out


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


class _ParamStats:
    __slots__ = ("n", "numeric", "lens", "chars", "vocab", "ents")

    def __init__(self):
        self.n = 0
        self.numeric = 0
        self.lens = []
        self.chars = set()
        self.vocab = Counter()
        self.ents = []

    def add(self, v: str):
        self.n += 1
        if v.replace(".", "", 1).replace("-", "", 1).isdigit():
            self.numeric += 1
        self.lens.append(len(v))
        self.chars.update(v)
        if len(self.vocab) < 2000:
            self.vocab[v] += 1
        self.ents.append(_entropy(v))

    def finalize(self, len_smooth: float = 1.0, ent_smooth: float = 0.25):
        L = np.array(self.lens or [0], dtype=float)
        E = np.array(self.ents or [0], dtype=float)
        # additive smoothing delta of z = (x - mu) / (sigma + delta): keeps the score finite for parameters
        # whose length (or entropy) never varied in benign history (sigma = 0)
        self.lens = (float(L.mean()), float(L.std() + len_smooth))
        self.ents = (float(E.mean()), float(E.std() + ent_smooth))
        self.numeric = self.numeric / max(1, self.n)
        self.vocab = dict(self.vocab) if len(self.vocab) < 2000 else None


class EndpointProfile:
    def __init__(self, min_endpoint_count: int = 20, len_smooth: float = 1.0, ent_smooth: float = 0.25,
                 json_bodies: bool = False):
        self.min_endpoint_count = min_endpoint_count
        self.len_smooth, self.ent_smooth = len_smooth, ent_smooth
        self.json_bodies = json_bodies

    def fit(self, df: pd.DataFrame):
        """df: benign training rows."""
        self.ep_count: Counter = Counter()
        self.ep_methods: dict[str, set] = defaultdict(set)
        self.stats: dict[tuple[str, str], _ParamStats] = {}
        self.global_stats: dict[str, _ParamStats] = {}
        jb = getattr(self, "json_bodies", False)
        for m, p, q, b in zip(df["method"], df["path"], df["query"], df["body"]):
            ep = _endpoint(p, b, jb)
            self.ep_count[ep] += 1
            self.ep_methods[ep].add((m or "").upper())
            for k, v in _params(m, q, b, jb):
                self.stats.setdefault((ep, k), _ParamStats()).add(v)
                self.global_stats.setdefault(k, _ParamStats()).add(v)
        for s in list(self.stats.values()) + list(self.global_stats.values()):
            s.finalize(getattr(self, "len_smooth", 1.0), getattr(self, "ent_smooth", 0.25))
        # required parameters: present in >= 95% of an endpoint's benign requests
        self.required: dict[str, set] = {}
        for (ep, k), s in self.stats.items():
            if self.ep_count[ep] >= self.min_endpoint_count and s.n / self.ep_count[ep] >= 0.95:
                self.required.setdefault(ep, set()).add(k)
        return self

    def _feat(self, m, p, q, b) -> dict:
        jb = getattr(self, "json_bodies", False)  # saved profiles without this attribute use the default
        ep = _endpoint(p, b, jb)
        known = self.ep_count.get(ep, 0) >= self.min_endpoint_count
        params = _params(m, q, b, jb)
        f = {k: 0.0 for k in PROFILE_FEATURES}
        f["pf_known_endpoint"] = 1.0 if known else 0.0
        f["pf_n_params"] = float(len(params))
        if known:
            f["pf_method_unseen"] = 0.0 if (m or "").upper() in self.ep_methods.get(ep, set()) else 1.0
            present = {k for k, _ in params}
            req = self.required.get(ep, set())
            f["pf_missing_required"] = float(len(req - present))
        if not params:
            return f
        unknown = type_v = charset_v = novel = rare = 0
        len_z, ent_z = [], []
        for k, v in params:
            s = self.stats.get((ep, k)) if known else None
            if s is None:
                s = self.global_stats.get(k)
                if s is None:
                    unknown += 1
                    continue
                if known:
                    unknown += 1  # param never seen on this endpoint (but seen elsewhere)
            if s.n < 5:
                rare += 1
            if s.numeric >= 0.99 and not v.replace(".", "", 1).replace("-", "", 1).isdigit():
                type_v += 1
            mu, sd = s.lens
            len_z.append((len(v) - mu) / sd)
            emu, esd = s.ents
            ent_z.append((_entropy(v) - emu) / esd)
            if any(ch not in s.chars for ch in v):
                charset_v += 1
            if s.vocab is not None and len(s.vocab) <= 50 and v not in s.vocab:
                novel += 1
        n = len(params)
        f["pf_unknown_param_frac"] = unknown / n
        f["pf_type_violations"] = float(type_v)
        f["pf_max_len_z"] = max(len_z) if len_z else 0.0
        f["pf_mean_len_z"] = float(np.mean(len_z)) if len_z else 0.0
        f["pf_charset_violation_frac"] = charset_v / n
        f["pf_novel_value_frac"] = novel / n
        f["pf_rare_param_frac"] = rare / n
        f["pf_max_value_entropy_z"] = max(ent_z) if ent_z else 0.0
        return f

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        rows = [self._feat(m, p, q, b) for m, p, q, b in zip(df["method"], df["path"], df["query"], df["body"])]
        return pd.DataFrame(rows)[PROFILE_FEATURES].to_numpy(dtype=float)
