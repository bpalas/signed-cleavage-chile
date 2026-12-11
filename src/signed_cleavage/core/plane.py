"""
core/plane.py
=============
Taxonomía de roles en el plano (grado, pureza de alineación) — Apéndice del
núcleo, ec. (pnorm) y taxonomía de roles — para CUALQUIER bipartición
x ∈ {-1,0,+1}^n.

    p(i)      = x_i (A x)_i
    g(i)      = nº de aristas de i hacia nodos no neutrales (x_j != 0)
    p_norm(i) = p(i) / g(i)          (Ap. B; maths/derivaciones.md D4)
    nodos elegibles: x_i != 0, g(i) >= 1 y deg(i) >= min_deg
    El eje horizontal del plano sigue siendo el grado total deg(i).
   
    umbrales: mediana de grado y mediana de p_norm entre elegibles
      alto grado + alta pureza -> nucleo_organizador
      alto grado + baja pureza -> disputado
      bajo grado + alta pureza -> periferia_leal
      bajo grado + baja pureza -> marginal

Usada por scripts/core_persistence_pnorm.py (PCD) y por
scripts/analysis_core_detector_overlap.py (PCD vs Eigensign vs SPONGE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def edges_to_assigned(A, x) -> np.ndarray:
    """g(i): número de aristas de cada nodo hacia nodos no neutrales (x_j != 0)."""
    nz = abs(A) > 0
    return np.asarray(nz @ (np.asarray(x) != 0).astype(float)).ravel()


def plane_roles(A, nodes: list, x: np.ndarray, min_deg: int = 5,
                exclude: set | None = None) -> pd.DataFrame:
    """
    Parameters
    ----------
    A : matriz de adyacencia signada (densa o scipy.sparse), simétrica, {-1,0,+1}.
    nodes : nombres de nodo en el orden de las filas de A.
    x : asignación {-1, 0, +1} por nodo (0 = neutral).
    exclude : nodos que siguen contando en x (y en p(i) de sus vecinos) pero no
        son elegibles ni entran en las medianas (p. ej. actores basura "0").

    Returns
    -------
    DataFrame con actor, degree, g, p_obs, p_norm, block, core_score, rol_plano
    (solo nodos elegibles).
    """
    x = np.asarray(x, dtype=float)
    Ax = np.asarray(A @ x).ravel()
    p = x * Ax
    degree = np.asarray((abs(A) > 0).sum(axis=1)).ravel()
    g = edges_to_assigned(A, x)
    mask = (x != 0) & (g >= 1) & (degree >= min_deg)
    if exclude:
        mask &= ~np.isin(np.asarray(nodes, dtype=object).astype(str),
                         [str(e) for e in exclude])
    if mask.sum() == 0:
        return pd.DataFrame(columns=["actor", "degree", "g", "p_obs", "p_norm",
                                     "block", "core_score", "rol_plano"])
    d = pd.DataFrame({
        "actor": np.asarray(nodes, dtype=object)[mask],
        "degree": degree[mask],
        "g": g[mask],
        "p_obs": p[mask],
        "block": x[mask].astype(int),
    })
    d["p_norm"] = d["p_obs"] / d["g"]
    d["core_score"] = d["p_norm"] * np.log1p(d["degree"])
    hi_deg = d["degree"] >= d["degree"].median()
    hi_pur = d["p_norm"] >= d["p_norm"].median()
    d["rol_plano"] = np.select(
        [hi_deg & hi_pur, hi_deg & ~hi_pur, ~hi_deg & hi_pur],
        ["nucleo_organizador", "disputado", "periferia_leal"],
        default="marginal",
    )
    return d


def induced_subgraph_stats(A, idx, x: np.ndarray) -> dict:
    """
    Densidad y frustración (respecto de la partición global x, sin
    re-optimizar) del subgrafo inducido por los índices idx.
    Frustración = fracción de aristas con ambos extremos no neutrales que
    contradicen x (negativas intra-bloque o positivas inter-bloque).
    """
    from scipy.sparse import csr_matrix, issparse
    A = A.tocsr() if issparse(A) else csr_matrix(A)
    ii = np.array(sorted(idx))
    S = A[ii][:, ii].tocoo()
    n = len(ii)
    m = S.nnz // 2
    xg = np.asarray(x)[ii]
    mask = (S.row < S.col) & (xg[S.row] != 0) & (xg[S.col] != 0)
    viol = np.where(xg[S.row[mask]] == xg[S.col[mask]], S.data[mask] < 0, S.data[mask] > 0)
    return {"n": n, "m": m,
            "density": 2 * m / (n * (n - 1)) if n > 1 else float("nan"),
            "frust": float(viol.mean()) if mask.sum() else float("nan")}
