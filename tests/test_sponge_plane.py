"""
tests/test_sponge_plane.py
==========================
SPONGE (detector de contraste para H01) y taxonomía del plano (grado, pureza)
aplicable a cualquier bipartición.
"""

import numpy as np

from signed_cleavage.core.plane import plane_roles
from signed_cleavage.detectors.sponge import run_sponge


def _planted(n_half=20, p=0.3, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    g = np.r_[np.ones(n_half), -np.ones(n_half)]
    n = len(g)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                s = g[i] * g[j] * (1 if rng.random() > noise else -1)
                A[i, j] = A[j, i] = s
    return A, g


def test_sponge_recovers_planted_bipartition():
    A, g = _planted()
    for variant in ("sym", "sponge"):
        x = run_sponge(A, list(range(len(A))), variant=variant).x
        assert set(np.unique(x)) <= {-1, 1}
        assert max((x == g).mean(), (x == -g).mean()) >= 0.95


def test_plane_roles_formula_and_quadrants():
    A, g = _planted()
    nodes = [f"n{i}" for i in range(len(A))]
    d = plane_roles(A, nodes, g, min_deg=1)
    p = g * (A @ g)
    nz = np.abs(A) > 0
    gi = nz @ (g != 0).astype(float)
    idx = {n: i for i, n in enumerate(nodes)}
    for _, r in d.iterrows():
        i = idx[r["actor"]]
        assert r["p_obs"] == p[i]
        assert abs(r["p_norm"] - p[i] / gi[i]) < 1e-12
    hi_deg = d["degree"] >= d["degree"].median()
    hi_pur = d["p_norm"] >= d["p_norm"].median()
    assert ((d["rol_plano"] == "nucleo_organizador") == (hi_deg & hi_pur)).all()


def test_plane_roles_excludes_neutrals_and_low_degree():
    A, g = _planted()
    x = g.copy()
    x[:3] = 0
    d = plane_roles(A, list(range(len(A))), x, min_deg=10_000)
    assert d.empty
    d = plane_roles(A, list(range(len(A))), x, min_deg=1)
    assert not set(d["actor"]) & {0, 1, 2}


def test_plane_roles_pnorm_uses_edges_to_assigned_nodes():
    """p_norm = p(i)/g(i): las aristas hacia neutrales no entran al denominador."""
    # 0-1 (+), 0-2 (-), 0-3 (+, 3 neutral). x = [1, 1, -1, 0]
    A = np.zeros((4, 4))
    for i, j, s in [(0, 1, 1), (0, 2, -1), (0, 3, 1)]:
        A[i, j] = A[j, i] = s
    x = np.array([1, 1, -1, 0])
    d = plane_roles(A, list(range(4)), x, min_deg=1).set_index("actor")
    assert d.loc[0, "degree"] == 3 and d.loc[0, "g"] == 2
    assert d.loc[0, "p_obs"] == 2 and d.loc[0, "p_norm"] == 1.0   # 2/2, no 2/3
