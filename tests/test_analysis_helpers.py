"""Unit tests of the helpers of pac_tiers.py and uncertainty_counts.py and of the alert-rate identity used in
recal_contamination.py (no data needed)."""
import math

import numpy as np
from scipy.stats import beta

from pac_tiers import n_pac_min, rank_marginal, rank_pac
from uncertainty_counts import cp


def test_rank_marginal_matches_equation_8():
    for n, e in ((1000, 0.01), (8369, 0.002), (99, 0.01)):
        assert rank_marginal(n, e) == math.ceil((n + 1) * (1 - e))


def test_rank_pac_is_smallest_rank_with_tail_at_most_delta():
    n, e, d = 8369, 0.01, 0.05
    k = rank_pac(n, e, d)
    assert beta.sf(e, n + 1 - k, k) <= d < beta.sf(e, n + 2 - k, k - 1)
    assert k >= rank_marginal(n, e)


def test_rank_pac_absent_below_minimum_n():
    e, d = 0.00087, 0.05
    m = n_pac_min(e, d)
    assert rank_pac(m - 1, e, d) is None and rank_pac(m, e, d) == m


def test_alert_rate_identity_bounds_benign_fpr():
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = rng.random(1000) < rng.uniform(0, 0.5)
        hit = rng.random(1000) < 0.1
        a, pi = hit.mean(), y.mean()
        fpr = hit[~y].mean()
        assert fpr <= a / (1 - pi) + 1e-12
        if y.any() and hit[y].mean() >= a:
            assert fpr <= a + 1e-12


def test_clopper_pearson_covers_point():
    lo, hi = cp(6, 8370)
    assert lo < 6 / 8370 < hi and cp(0, 10)[0] == 0.0
