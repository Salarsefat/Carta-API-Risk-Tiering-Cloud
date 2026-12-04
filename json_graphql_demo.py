#!/usr/bin/env python3
"""How CARTA's request views represent JSON and GraphQL requests.

  python json_graphql_demo.py [--out results/json_graphql_demo.json]

Illustration only, no detection claim: the benchmark of the paper contains no JSON or GraphQL bodies, so no
model is trained or scored here. For a few hand-written requests the script prints what each view of CARTA
receives: the fixpoint-normalised request text (character model), the structure tokens (structure-token
model), the rule families that fire, the JSON flag of the request statistics, and the parameters that the
endpoint profiles would read with the default form parser and with the optional JSON reader (json_bodies).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carta.features import RULE_FAMILIES, rule_row, static_numeric_row, STATIC_NUMERIC, structure_tokens  # noqa: E402
from carta.normalize import canonical_request_text, content_view  # noqa: E402
from carta.profile import _endpoint, _params  # noqa: E402

JSON_CT = {"content-type": "application/json"}
EXAMPLES = [
    ("JSON, benign", "POST", "/api/v1/orders", "", '{"order": {"id": 1042, "items": [{"sku": "A-17", "qty": 2}]}}'),
    ("JSON, SQL injection in a nested value", "POST", "/api/v1/orders", "",
     '{"order": {"id": "1042\' OR \'1\'=\'1", "items": [{"sku": "A-17", "qty": 2}]}}'),
    ("JSON, NoSQL operator injection", "POST", "/api/v1/login", "", '{"user": "admin", "password": {"$ne": null}}'),
    ("GraphQL, benign", "POST", "/graphql", "",
     '{"operationName": "GetUser", "query": "query GetUser($id: ID!) { user(id: $id) { name } }", "variables": {"id": "42"}}'),
    ("GraphQL, SQL injection in a variable", "POST", "/graphql", "",
     '{"operationName": "GetUser", "query": "query GetUser($id: ID!) { user(id: $id) { name } }", '
     '"variables": {"id": "42 UNION SELECT password FROM users--"}}'),
]


def describe(label, method, path, query, body):
    text = canonical_request_text(method, path, query, body, JSON_CT)
    rules = rule_row(content_view(path, query, body))
    stats = dict(zip(STATIC_NUMERIC, static_numeric_row(method, path, query, body, JSON_CT)))
    return {"example": label, "request": f"{method} {path} {body}",
            "normalised_text": text,
            "structure_tokens": structure_tokens(text),
            "rules_strong": [f for f, r in zip(RULE_FAMILIES, rules) if r >= 1.0],
            "rules_partial": {f: r for f, r in zip(RULE_FAMILIES, rules) if 0 < r < 1.0},
            "is_json_payload": stats["is_json_payload"],
            "profile_key_default": _endpoint(path, body), "profile_params_default": _params(method, query, body),
            "profile_key_json": _endpoint(path, body, json_bodies=True),
            "profile_params_json": _params(method, query, body, json_bodies=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/json_graphql_demo.json")
    a = ap.parse_args()
    out = [describe(*e) for e in EXAMPLES]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for d in out:
        print(f"== {d['example']}")
        for k in ("normalised_text", "structure_tokens", "rules_strong", "rules_partial", "is_json_payload",
                  "profile_key_default", "profile_params_default", "profile_key_json", "profile_params_json"):
            print(f"  {k}: {d[k]}")


if __name__ == "__main__":
    main()
