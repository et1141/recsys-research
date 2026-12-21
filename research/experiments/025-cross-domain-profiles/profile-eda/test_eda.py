"""Checks of the statistics on synthetic data with a known answer."""

import numpy as np
import pytest
from eda import (
    cluster_means,
    controlled_slope,
    icc1,
    interaction_slope,
    leave_one_out_residual,
    split_profile_r,
)


def test_icc_recovers_known_value_with_unequal_groups():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(4000), rng.integers(2, 10, 4000))
    y = rng.normal(0, 1, 4000)[g] + rng.normal(0, np.sqrt(3), len(g))  # 1 / (1 + 3)
    assert icc1(y, g) == pytest.approx(0.25, abs=0.02)
    assert icc1(rng.permutation(y), g) == pytest.approx(0, abs=0.02)


def test_leave_one_out_residual():
    r = leave_one_out_residual([1.0, 2.0, 6.0, 5.0], ["a", "a", "a", "b"])
    np.testing.assert_allclose(r[:3], [-3.0, -1.5, 4.5])
    assert np.isnan(r[3])


def test_item_choice_is_not_counted_as_taste():
    """Users who pick similar items but score like everyone else get a user ICC near 0."""
    rng = np.random.default_rng(1)
    user = np.repeat(np.arange(1000), 10)
    item = (user % 2) * 100 + rng.integers(0, 100, len(user))
    y = np.where(item >= 100, 1.0, -1.0) + rng.normal(0, 0.5, len(user))
    assert icc1(y, user) > 0.7
    assert icc1(leave_one_out_residual(y, item), user) == pytest.approx(0, abs=0.02)


def test_interaction_slope_and_clustered_ci():
    rng = np.random.default_rng(2)
    u = np.repeat(np.arange(1000), 20)
    p, f = rng.normal(size=1000)[u], rng.normal(size=len(u))
    y = 0.3 * p - 0.2 * f + 0.1 * p * f + rng.normal(size=len(u))
    slope, draws = interaction_slope(y, p, f, u, rng, 300)
    assert slope == pytest.approx(0.1, abs=0.03)
    assert np.percentile(draws, 2.5) < slope < np.percentile(draws, 97.5)
    null, _ = interaction_slope(y, rng.normal(size=1000)[u], f)
    assert null == pytest.approx(0, abs=0.03)


def test_controlled_slope_removes_a_film_quality_confounder():
    """Users with a high preference only react more to film quality, not to the property."""
    rng = np.random.default_rng(5)
    u = np.repeat(np.arange(2000), 20)
    p, f = rng.normal(size=2000)[u], rng.normal(size=len(u))
    base = 0.7 * f + rng.normal(size=len(u))
    y = rng.normal(size=2000)[u] + 0.3 * p * base + rng.normal(size=len(u))
    assert interaction_slope(y, p, f)[0] > 0.15
    assert controlled_slope(y, p, f, base, u, rng, 50)[0] == pytest.approx(0, abs=0.03)


def test_cluster_means_counts_users_not_rows():
    rng = np.random.default_rng(3)
    u = np.repeat(np.arange(200), 50)
    y = rng.normal(size=200)[u]  # 50 copies per user: 200 independent values
    mean, draws, n = cluster_means(y, np.zeros(len(u), int), u, 1, rng)
    assert mean[0] == pytest.approx(y.mean())
    assert n[0] == len(u)
    assert draws.std() == pytest.approx(1 / np.sqrt(200), rel=0.2)


def test_split_profile_r_follows_spearman_brown():
    rng = np.random.default_rng(4)
    u = np.repeat(np.arange(3000), 40)
    y = rng.normal(size=3000)[u] + rng.normal(0, 3, len(u))  # single-review r = 0.1
    v = np.column_stack([y, rng.normal(size=len(u))])
    for n in (1, 20):
        r = split_profile_r(v, u, n, rng, 5)
        assert r[0] == pytest.approx(n * 0.1 / (1 + (n - 1) * 0.1), abs=0.04)
        assert r[1] == pytest.approx(0, abs=0.04)
