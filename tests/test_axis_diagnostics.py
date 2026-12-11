"""
tests/test_axis_diagnostics.py
==============================
Funciones de la revisión 2026-12-10 (PR-04, PR-05, PR-06) sobre casos sintéticos.
"""

import numpy as np
import pytest
from scipy import stats
from scipy.sparse import csr_matrix

from signed_cleavage.metrics.axis_diagnostics import (abs_pearson, degree_stratified_relabel, ipr,
                                            largest_component, n_for_mass, new_actor_fraction,
                                            normalized_adjacency, normalized_axis,
                                            transition_position)
from signed_cleavage.metrics.temporal import side_agreement


def _sym(n, edges):
    A = np.zeros((n, n))
    for i, j, s in edges:
        A[i, j] = A[j, i] = s
    return csr_matrix(A)


# ---- transition_position ---------------------------------------------------- #

def test_transition_position_rank_percentile_and_interval():
    v = np.array([0.80, 0.82, 0.84, 0.86, 0.88, 0.70])
    pos = transition_position(v, 5)
    assert pos["rank_low"] == 1 and pos["percentile"] == 0.0
    others = v[:5]
    mu, sd, m = others.mean(), others.std(ddof=1), 5
    se = sd * np.sqrt(1 + 1 / m)
    assert pos["pi_lo"] == pytest.approx(mu - stats.t.ppf(0.975, m - 1) * se)
    assert pos["thr_5"] == pytest.approx(mu - stats.t.ppf(0.95, m - 1) * se)
    assert pos["mde_50"] == pytest.approx(mu - pos["thr_5"])
    assert pos["mde_80"] > pos["mde_50"]
    assert pos["drop"] == pytest.approx(mu - 0.70)
    assert pos["value"] < pos["thr_5"] and pos["p_one_sided"] < 0.05   # caída detectada


def test_transition_position_median_value_not_flagged():
    v = np.linspace(0.7, 0.9, 21)
    pos = transition_position(v, 10)
    assert pos["percentile"] == 50.0
    assert abs(pos["z"]) < 1e-9
    assert pos["pi_lo"] < pos["value"] < pos["pi_hi"]
    assert pos["p_one_sided"] == pytest.approx(0.5, abs=1e-9)


# ---- new_actor_fraction ------------------------------------------------------ #

def test_new_actor_fraction_all_and_implicated():
    nodes_t = ["a", "b", "c"]
    nodes_t1 = ["a", "b", "x", "y"]
    u_t1 = np.array([0.1, 0.1, 0.7, 0.7])       # los nuevos son los más implicados
    assert new_actor_fraction(None, nodes_t, u_t1, nodes_t1) == 0.5
    assert new_actor_fraction(None, nodes_t, u_t1, nodes_t1, implicated_only=True) == 1.0


# ---- localización ------------------------------------------------------------- #

def test_ipr_and_mass_on_uniform_and_localized_vectors():
    n = 16
    uni = np.ones(n) / np.sqrt(n)
    assert 1 / ipr(uni) == pytest.approx(n)
    assert n_for_mass(uni) == n // 2 + 1                 # > 50 %, no >=
    loc = np.zeros(n)
    loc[[0, 1]] = [0.9, np.sqrt(1 - 0.81)]
    assert n_for_mass(loc) == 1
    assert 1 / ipr(loc) < 2


def test_abs_pearson_signed_vs_magnitude():
    u = np.array([0.6, 0.4, 0.2, -0.2, -0.4, -0.6])
    c = np.abs(u)                                        # "centralidad" = magnitud
    assert abs_pearson(u, c) == pytest.approx(0.0, abs=1e-12)
    assert abs_pearson(np.abs(u), c) == pytest.approx(1.0)


def test_normalized_adjacency_and_axis_on_two_balanced_blocks():
    # dos cliques positivas de 4 unidas por aristas negativas + una díada aislada
    edges = [(i, j, 1) for b in (0, 4) for i in range(b, b + 4) for j in range(i + 1, b + 4)]
    edges += [(0, 4, -1), (1, 5, -1), (2, 6, -1), (8, 9, 1)]
    A = _sym(10, edges)
    N = normalized_adjacency(A).toarray()
    d = np.abs(A.toarray()).sum(1)
    assert N[0, 1] == pytest.approx(1 / np.sqrt(d[0] * d[1]))
    mask = largest_component(A)
    assert mask.sum() == 8 and not mask[8] and not mask[9]
    v, m = normalized_axis(A)
    assert len(v) == 8
    s = np.sign(v)
    assert len(set(s[:4])) == 1 and len(set(s[4:])) == 1 and s[0] != s[4]
    # sin restringir a la componente, el autovalor 1 de la díada balanceada compite
    v_all, _ = normalized_axis(A, lcc_only=False)
    assert len(v_all) == 10


# ---- null de identidad -------------------------------------------------------- #

def test_degree_stratified_relabel_preserves_values_within_strata():
    rng = np.random.default_rng(0)
    # estrella (hub de grado alto) + camino: el hub queda solo en su estrato
    edges = [(0, j, 1) for j in range(1, 6)] + [(j, j + 1, -1) for j in range(6, 19)]
    A = _sym(20, edges)
    u = rng.normal(size=20)
    out = degree_stratified_relabel(u, A, rng, n_bins=10)
    assert sorted(out) == pytest.approx(sorted(u))
    deg = np.asarray(abs(A).sum(1)).ravel()
    assert out[0] == u[0]                                # el hub es el único de su estrato
    low = deg <= 2                                       # grados 1 y 2: nunca se mezclan con el hub
    assert sorted(out[low]) == pytest.approx(sorted(u[low]))


def test_identity_null_breaks_side_agreement_but_keeps_bipartition():
    rng = np.random.default_rng(1)
    n = 60
    nodes = [f"n{i}" for i in range(n)]
    u = np.r_[np.linspace(1, .1, n // 2), -np.linspace(1, .1, n // 2)]
    A = csr_matrix(np.ones((n, n)) - np.eye(n))          # grado constante: un solo estrato efectivo
    obs = side_agreement(u, nodes, u, nodes)
    null = [side_agreement(u, nodes, degree_stratified_relabel(u, A, rng), nodes)
            for _ in range(200)]
    assert obs == 1.0
    assert np.mean(null) < 0.8
    v = degree_stratified_relabel(u, A, rng)
    assert (np.sign(v) > 0).sum() == n // 2               # bipartición intacta


def test_side_shuffle_keeps_magnitudes_and_block_sizes():
    from signed_cleavage.metrics.axis_diagnostics import side_shuffle
    rng = np.random.default_rng(2)
    u = np.r_[np.linspace(1, .1, 10), -np.linspace(.9, .2, 6)]
    v = side_shuffle(u, rng)
    assert np.allclose(np.abs(v), np.abs(u))
    assert (v > 0).sum() == 10
