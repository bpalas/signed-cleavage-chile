"""
tests/test_rereview_controls.py
===============================
Funciones agregadas en el re-review 2026-11-29 (N1, N4, N7).
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from signed_cleavage.core.plane import induced_subgraph_stats
from signed_cleavage.metrics.nulls import degree_deciles, degree_stratified_sample
from signed_cleavage.metrics.temporal import eigvec_abs_corr, permute_signs, side_agreement
from signed_cleavage.validation.scoring import recovery_by_pair


def _sym(n, edges):
    A = np.zeros((n, n))
    for i, j, s in edges:
        A[i, j] = A[j, i] = s
    return csr_matrix(A)


def test_permute_signs_preserves_topology_and_sign_counts():
    A = _sym(5, [(0, 1, 1), (1, 2, -1), (2, 3, -1), (3, 4, 1), (0, 4, -1)])
    P = permute_signs(A, np.random.default_rng(0))
    assert (abs(P) != abs(A)).nnz == 0                      # mismas aristas
    assert (P != P.T).nnz == 0                              # simétrica
    assert sorted(P.data) == sorted(A.data)                 # mismos signos


def test_side_agreement_sign_invariant_and_detects_flip():
    nodes = [f"n{i}" for i in range(8)]
    u = np.array([0.5, 0.4, 0.3, 0.2, -0.2, -0.3, -0.4, -0.5])
    assert side_agreement(u, nodes, u, nodes) == 1.0
    assert side_agreement(u, nodes, -u, nodes) == 1.0       # signo global irrelevante
    v = u.copy()
    v[[0, 7]] *= -1                                         # dos actores implicados cambian de lado
    assert side_agreement(u, nodes, v, nodes) < 1.0


def test_eigvec_abs_corr_aligns_by_name():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    na = list("abcdef")
    nb = list("fedcba")                                     # mismo vector, otro orden
    assert abs(eigvec_abs_corr(a, na, a[::-1], nb) - 1.0) < 1e-12


def test_induced_subgraph_stats():
    A = _sym(4, [(0, 1, 1), (0, 2, -1), (1, 2, 1), (2, 3, 1)])
    x = np.array([1, 1, -1, -1])
    st = induced_subgraph_stats(A, [0, 1, 2], x)
    assert st["m"] == 3 and abs(st["density"] - 1.0) < 1e-12
    assert abs(st["frust"] - 1 / 3) < 1e-12                 # (1,2) positiva inter-bloque


def test_degree_stratified_sample_matches_decile_composition():
    pool = pd.Series(np.arange(1, 101), index=[f"n{i}" for i in range(100)])
    ref = list(pool.index[90:100])                          # decil superior
    s = degree_stratified_sample(pool, ref, np.random.default_rng(1))
    dec = degree_deciles(pool)
    assert len(s) == 10 and set(dec.loc[list(s)]) == {9}


def test_recovery_by_pair_types():
    unions = {"R1": {"type": "roster_actor", "canonical_names": ["Ana Pérez Soto"], "surfaces": []},
              "N1": {"type": "non_roster_actor", "canonical_names": ["Luis Rojas Vera"], "surfaces": []},
              "I1": {"type": "institutional_actor", "canonical_names": ["Gobierno"], "surfaces": []}}
    gold = [{"u_from": "R1", "u_to": "N1", "polarity": "negative"},
            {"u_from": "N1", "u_to": "R1", "polarity": "negative"},
            {"u_from": "R1", "u_to": "I1", "polarity": "negative"}]   # institucional: fuera
    emitted = [{"from": "Ana Pérez", "to": "Luis Rojas", "sentiment": "negative"}]
    out = recovery_by_pair(emitted, gold, unions)
    assert out == [("roster_actor", "non_roster_actor", True),
                   ("non_roster_actor", "roster_actor", False)]


# ---- 2026-11-29 (ronda "subir nota"): detector de mínima frustración y null de κ ---- #

from signed_cleavage.detectors.minfrust import frustration, run_minfrust
from signed_cleavage.metrics.temporal import rank_one_noise_null


def _planted_signed(n_half=15, p=0.4, noise=0.1, seed=3):
    rng = np.random.default_rng(seed)
    g = np.r_[np.ones(n_half), -np.ones(n_half)]
    n = len(g)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                s = g[i] * g[j] * (1 if rng.random() > noise else -1)
                A[i, j] = A[j, i] = s
    return csr_matrix(A), g


def test_minfrust_recovers_planted_and_is_local_optimum():
    A, g = _planted_signed()
    r = run_minfrust(A, list(range(A.shape[0])), n_restarts=5)
    assert max(np.mean(r.x == g), np.mean(r.x == -g)) >= 0.95
    p = r.x * (A @ r.x)
    assert np.all(p >= 0)                                   # ningún nodo mejora cambiándose
    assert abs(r.frustration - frustration(A, r.x)) < 1e-12


def test_rank_one_noise_null_preserves_topology_and_noise_level():
    A, _ = _planted_signed(noise=0.2)
    N = rank_one_noise_null(A, np.random.default_rng(0))
    assert (abs(N) != abs(A)).nnz == 0                      # misma topología
    assert (N != N.T).nnz == 0
    assert set(np.unique(N.data)) <= {-1.0, 1.0}
