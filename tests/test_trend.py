"""Tests de signed_cleavage.metrics.trend y signed_cleavage.graph.subsample (datos sintéticos)."""

import numpy as np
import pytest
from scipy.stats import t as tdist

from signed_cleavage.graph.subsample import n_active_nodes, subsample_edges_node_cap
from signed_cleavage.metrics.trend import (mann_kendall, newey_west_lags, ols_hac,
                                 residualize, sen_slope)


def test_newey_west_lags():
    assert newey_west_lags(25) == 2
    assert newey_west_lags(100) == 4


def test_ols_hac_recovers_slope_and_uses_t():
    rng = np.random.default_rng(0)
    n = 25
    t = np.arange(n) / 2
    y = 1.0 + 0.3 * t + rng.normal(0, 0.05, n)
    X = np.column_stack([np.ones(n), t])
    h = ols_hac(y, X)
    assert h.beta[1] == pytest.approx(0.3, abs=0.02)
    assert h.df == n - 2 and h.lags == 2
    half = (h.ci_high[1] - h.ci_low[1]) / 2
    assert half / h.se[1] == pytest.approx(tdist.ppf(0.975, n - 2))
    assert h.p[1] < 1e-6


def test_ols_hac_lag0_is_hc0_times_small_sample():
    rng = np.random.default_rng(1)
    n = 30
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [0.5, 2.0] + rng.normal(size=n)
    h0 = ols_hac(y, X, lags=0, small_sample=False)
    h1 = ols_hac(y, X, lags=0, small_sample=True)
    XtX_inv = np.linalg.inv(X.T @ X)
    u = y - X @ h0.beta
    V = XtX_inv @ (X.T * u**2) @ X @ XtX_inv
    assert np.allclose(h0.se, np.sqrt(np.diag(V)))
    assert np.allclose(h1.se, h0.se * np.sqrt(n / (n - 2)))


def test_mann_kendall_hand_example():
    mk = mann_kendall([1, 2, 3, 4, 5])
    assert mk.s == 10 and mk.tau == 1.0
    assert mk.var_s == pytest.approx(5 * 4 * 15 / 18)
    assert mk.z == pytest.approx(9 / np.sqrt(50 / 3))
    assert mk.p == pytest.approx(0.02745, abs=1e-4)


def test_mann_kendall_ties_reduce_variance():
    assert mann_kendall([1, 1, 2, 3, 3]).var_s < mann_kendall([1, 2, 3, 4, 5]).var_s


def test_hamed_rao_inflates_variance_under_positive_autocorrelation():
    rng = np.random.default_rng(3)
    n = 60
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.9 * e[i - 1] + rng.normal()
    mk = mann_kendall(e + 0.02 * np.arange(n))
    assert mk.n_ns > 1
    assert mk.var_s_hr > mk.var_s
    assert mk.p_hr > mk.p


def test_hamed_rao_white_noise_close_to_uncorrected():
    rng = np.random.default_rng(4)
    mk = mann_kendall(rng.normal(size=40))
    assert mk.n_ns == pytest.approx(1.0, abs=0.5)


def test_sen_slope_and_residualize():
    x = 3 + 0.25 * np.arange(20)
    assert sen_slope(x) == pytest.approx(0.25)
    assert np.allclose(residualize(x, np.arange(20.0)), 0, atol=1e-10)


def test_node_cap_subsample():
    rng = np.random.default_rng(5)
    n = 60
    iu = np.triu_indices(n, 1)
    keep = rng.random(len(iu[0])) < 0.3
    r, c = iu[0][keep], iu[1][keep]
    pick = subsample_edges_node_cap(r, c, M=100, N=40, rng=rng)
    assert pick is not None and len(pick) == 100 and len(set(pick)) == 100
    assert n_active_nodes(r[pick], c[pick]) <= 40


def test_node_cap_infeasible_returns_none():
    # camino de 10 nodos: con 4 nodos caben a lo más 3 aristas
    r, c = np.arange(9), np.arange(1, 10)
    assert subsample_edges_node_cap(r, c, M=5, N=4,
                                    rng=np.random.default_rng(0)) is None
