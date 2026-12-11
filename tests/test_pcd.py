"""
PCD: the local search must optimise exactly the objective used to rank restarts.

Regression test for the factor-2 bug (Nov 2026): the local search used
M = 2·A·X without doubling the size penalty, so it optimised
2·pol - β·Σ|S|² while restarts were ranked by pol - β·Σ|S|².
See maths/derivaciones.md, D14.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from signed_cleavage.detectors.pcd import _compute_objective, _local_gains, run_pcd


def _random_signed_graph(n, p, rng):
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i, j] = A[j, i] = rng.choice([-1.0, 1.0])
    return A


def _objective_with(A_s, x, i, c, k, alpha, beta):
    y = x.copy()
    y[i] = c
    return _compute_objective(A_s, y, k, alpha, beta)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("alpha,beta", [(1.0, 0.01), (1.0, 0.5), (0.5, 0.2)])
def test_local_gain_equals_exact_objective_difference(seed, alpha, beta):
    rng = np.random.default_rng(seed)
    n, k = 12, 2
    A = _random_signed_graph(n, 0.4, rng)
    A_s = csr_matrix(A)
    x = rng.integers(0, k + 1, size=n)

    X = np.stack([(x == m + 1).astype(float) for m in range(k)], axis=1)
    M = A @ X
    sizes = np.array([(x == m + 1).sum() for m in range(k)], dtype=float)

    for i in range(n):
        G = _local_gains(M, sizes, i, int(x[i]), k, alpha, beta)
        f0 = _objective_with(A_s, x, i, 0, k, alpha, beta)
        for c in range(k + 1):
            expected = _objective_with(A_s, x, i, c, k, alpha, beta) - f0
            assert G[c] == pytest.approx(expected, abs=1e-9), (i, c)


@pytest.mark.parametrize("seed", range(5))
def test_result_is_local_optimum_of_reported_objective(seed):
    rng = np.random.default_rng(100 + seed)
    n, k, alpha, beta = 30, 2, 1.0, 0.05
    A = _random_signed_graph(n, 0.25, rng)
    A_s = csr_matrix(A)
    nodes = [f"v{i}" for i in range(n)]

    res = run_pcd(A, nodes, k=k, alpha=alpha, beta=beta,
                  n_restarts=3, max_iter=200, seed=seed)
    x = np.array([res.partition[v] for v in nodes])
    f = _compute_objective(A_s, x, k, alpha, beta)

    # Reported objective is f of the returned partition
    assert res.objective == pytest.approx(f)

    # No single-node move improves the same f
    for i in range(n):
        for c in range(k + 1):
            assert _objective_with(A_s, x, i, c, k, alpha, beta) <= f + 1e-9


def test_planted_bipartition_is_recovered():
    # Two cliques of positive edges, all negative between them
    n1, n2 = 8, 8
    n = n1 + n2
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < n1) == (j < n1)
            A[i, j] = A[j, i] = 1.0 if same else -1.0
    nodes = [str(i) for i in range(n)]
    res = run_pcd(A, nodes, k=2, alpha=1.0, beta=0.01, n_restarts=5, seed=0)
    x = np.array([res.partition[v] for v in nodes])
    assert (x != 0).all()
    assert len(set(x[:n1])) == 1 and len(set(x[n1:])) == 1
    assert x[0] != x[-1]


def _objective_brute(A, x, k, alpha, beta):
    n = len(x); ip = in_ = ep = en = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            v = A[i, j]
            if v == 0 or x[i] == 0 or x[j] == 0:
                continue
            if x[i] == x[j]:
                ip, in_ = ip + max(v, 0), in_ + max(-v, 0)
            else:
                ep, en = ep + max(v, 0), en + max(-v, 0)
    return (ip - in_) + alpha * (en - ep) - beta * sum((x == m).sum() ** 2 for m in range(1, k + 1))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("k", [2, 3])
def test_vectorised_objective_matches_brute_force(seed, k):
    rng = np.random.default_rng(seed)
    A = _random_signed_graph(15, 0.4, rng) * rng.integers(1, 4, size=(15, 15))
    A = np.triu(A, 1); A = A + A.T
    x = rng.integers(0, k + 1, size=15)
    assert _compute_objective(csr_matrix(A), x, k, 0.7, 0.05) == pytest.approx(
        _objective_brute(A, x, k, 0.7, 0.05))


def test_self_loops_are_ignored():
    rng = np.random.default_rng(7)
    A = _random_signed_graph(40, 0.2, rng)
    B = A.copy(); np.fill_diagonal(B, rng.choice([-3.0, 3.0], size=40))
    nodes = [str(i) for i in range(40)]
    assert run_pcd(A, nodes).partition == run_pcd(B, nodes).partition


def test_input_formats_give_same_partition():
    from scipy.sparse import coo_matrix, csc_matrix
    rng = np.random.default_rng(8)
    A = _random_signed_graph(30, 0.25, rng)
    nodes = [str(i) for i in range(30)]
    ref = run_pcd(A, nodes).partition
    for M in (csr_matrix(A), csc_matrix(A), coo_matrix(A), A.astype(int)):
        assert run_pcd(M, nodes).partition == ref


def test_invalid_inputs_raise():
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    with pytest.raises(ValueError):
        run_pcd(A, ["a", "b"])                       # asymmetric
    S = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        run_pcd(S, ["a"])                            # nodes vs shape
    with pytest.raises(ValueError):
        run_pcd(S, ["a", "b"], n_restarts=0)


def test_minfrust_ignores_self_loops_and_is_local_optimum():
    from signed_cleavage.detectors.minfrust import run_minfrust
    rng = np.random.default_rng(9)
    A = _random_signed_graph(40, 0.2, rng)
    B = A.copy(); np.fill_diagonal(B, rng.choice([-3.0, 3.0], size=40))
    nodes = [str(i) for i in range(40)]
    x = run_minfrust(A, nodes).x
    assert (x == run_minfrust(B, nodes).x).all()
    assert (x * (A @ x) >= 0).all()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("beta", [0.005, 0.01, 0.05, 0.3])
def test_assigned_nodes_clear_beta_threshold(seed, beta):
    """With alpha = 1, G_c(i) = p(i) - beta(2 s_c + 1), so at a local optimum
    every assigned node has p(i) = x_i (A x)_i >= beta (2 s_c + 1), where s_c
    is the size of its block without i (justification of beta, Cap 5)."""
    rng = np.random.default_rng(seed)
    A = _random_signed_graph(40, 0.2, rng)
    res = run_pcd(csr_matrix(A), [str(i) for i in range(40)], alpha=1.0,
                  beta=beta, n_restarts=3, seed=seed)
    x = np.asarray(res.x, dtype=float)
    p = x * (A @ x)
    for i in np.where(x != 0)[0]:
        s_c = int((x == x[i]).sum()) - 1
        assert p[i] >= beta * (2 * s_c + 1) - 1e-9


# ---- init_x (reinicio extra inicializado, p. ej. en sgn(v1)) --------------- #

def _planted(n_side, rng, p_in=0.6, p_out=0.6):
    """Dos bloques plantados: + dentro, - entre."""
    n = 2 * n_side
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < n_side) == (j < n_side)
            if rng.random() < (p_in if same else p_out):
                A[i, j] = A[j, i] = 1.0 if same else -1.0
    return A


@pytest.mark.parametrize("seed", range(3))
def test_init_x_none_is_default_behaviour(seed):
    rng = np.random.default_rng(200 + seed)
    A = csr_matrix(_random_signed_graph(25, 0.3, rng))
    nodes = [f"v{i}" for i in range(25)]
    a = run_pcd(A, nodes, n_restarts=4, seed=seed)
    b = run_pcd(A, nodes, n_restarts=4, seed=seed, init_x=None)
    assert np.array_equal(a.x, b.x) and a.objective == b.objective
    assert "init_x" not in a.params


@pytest.mark.parametrize("seed", range(3))
def test_init_x_never_worse_and_is_local_optimum(seed):
    rng = np.random.default_rng(300 + seed)
    n = 30
    A_d = _random_signed_graph(n, 0.25, rng)
    A = csr_matrix(A_d)
    nodes = [f"v{i}" for i in range(n)]
    init = rng.integers(-1, 2, size=n)
    base = run_pcd(A, nodes, n_restarts=3, seed=seed)
    res = run_pcd(A, nodes, n_restarts=3, seed=seed, init_x=init)
    assert res.objective >= base.objective - 1e-12
    assert res.params["init_x"] is True
    # Óptimo local de la misma f: ningún movimiento de un nodo la mejora.
    x = np.where(res.x == 1, 1, np.where(res.x == -1, 2, 0))
    f = _compute_objective(A, x, 2, 1.0, 0.01)
    assert f == pytest.approx(res.objective)
    for i in range(n):
        for c in range(3):
            assert _objective_with(A, x, i, c, 2, 1.0, 0.01) <= f + 1e-9


def test_init_x_at_planted_optimum_is_kept():
    rng = np.random.default_rng(7)
    A_d = _planted(10, rng)
    A = csr_matrix(A_d)
    nodes = [f"v{i}" for i in range(20)]
    truth = np.r_[np.ones(10, int), -np.ones(10, int)]
    res = run_pcd(A, nodes, n_restarts=1, max_iter=1, seed=0, init_x=truth)
    assert abs(int(res.x @ truth)) == 20


def test_init_x_validation():
    A = csr_matrix(_random_signed_graph(6, 0.5, np.random.default_rng(0)))
    nodes = [f"v{i}" for i in range(6)]
    with pytest.raises(ValueError):
        run_pcd(A, nodes, init_x=np.array([2, 0, 0, 0, 0, 0]))
    with pytest.raises(ValueError):
        run_pcd(A, nodes, init_x=np.zeros(5, int))
