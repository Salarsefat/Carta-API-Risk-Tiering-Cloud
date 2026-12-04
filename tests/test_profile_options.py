"""Options of the endpoint profiles (carta/profile.py): default behaviour, JSON bodies, smoothing."""
import numpy as np
import pandas as pd

from carta.profile import EndpointProfile, PROFILE_FEATURES, _endpoint, _params


def _frame(rows):
    return pd.DataFrame(rows, columns=["method", "path", "query", "body"])


def test_default_parameter_extraction():
    # query and form-encoded body
    assert _params("POST", "id=7&q=x%27", "name=Bob+Smith&cc=1234") == [
        ("id", "7"), ("q", "x'"), ("name", "bob smith"), ("cc", "1234")]
    # a JSON body is NOT parsed by default: it is read as one form field
    assert _params("POST", "", '{"a": 1}') == [('{"a": 1}', "")]
    assert _params("PARAM", "", "1' or '1'='1") == [("_value", "1' or '1'='1")]
    assert _endpoint("/GraphQL", '{"operationName": "GetUser"}') == "/graphql"


def test_json_bodies_are_flattened_into_named_leaves():
    body = '{"user": {"id": 7, "tags": ["a", "b"], "addr": {"zip": "1000"}}, "note": null}'
    got = _params("POST", "v=2", body, json_bodies=True)
    assert got == [("v", "2"), ("user.id", "7"), ("user.tags[]", "a"), ("user.tags[]", "b"),
                   ("user.addr.zip", "1000"), ("note", "")]
    # not JSON (or invalid JSON): falls back to the form reading
    assert _params("POST", "", "x=1", json_bodies=True) == [("x", "1")]
    assert _params("POST", "", "{bad json", json_bodies=True) == [("{bad json", "")]


def test_graphql_operations_get_their_own_profile_key():
    body = '{"operationName": "GetUser", "query": "query GetUser($id: ID!) { user(id: $id) { name } }", ' \
           '"variables": {"id": "42"}}'
    assert _endpoint("/graphql", body, json_bodies=True) == "/graphql#getuser"
    names = [k for k, _ in _params("POST", "", body, json_bodies=True)]
    assert names == ["operationname", "query", "variables.id"]


def test_default_profile_features_match_explicit_defaults():
    rng = np.random.default_rng(0)
    rows = [("GET", "/p", f"id={rng.integers(1, 999)}&mode=view", "") for _ in range(60)]
    test = _frame([("GET", "/p", "id=12345678901&mode=view", ""), ("GET", "/p", "id=1' or '1'='1&mode=x", "")])
    a = EndpointProfile().fit(_frame(rows)).transform(test)
    b = EndpointProfile(min_endpoint_count=20, len_smooth=1.0, ent_smooth=0.25, json_bodies=False).fit(_frame(rows)).transform(test)
    assert np.array_equal(a, b)


def test_length_smoothing_caps_the_score_of_constant_length_parameters():
    rows = [("GET", "/p", "code=ABCD", "") for _ in range(30)]  # length 4, sigma = 0
    test = _frame([("GET", "/p", "code=ABCDEF", "")])  # two characters longer
    j = PROFILE_FEATURES.index("pf_max_len_z")
    for delta in (0.5, 1.0, 4.0):
        z = EndpointProfile(len_smooth=delta).fit(_frame(rows)).transform(test)[0, j]
        assert abs(z - 2.0 / delta) < 1e-9
